"""Tag survey: which plant tags can be read anywhere in a scan's panoramas?

Matching anchors on tags, so before relying on them it is worth knowing whether a site has legible
tag plates at all. This spreads a sample of panoramas over the site, renders level and down-tilted
pinhole views in six directions from each at the panorama's native resolution, and asks a model to
list every plant identification tag it can read, with where it is in the view so each claim can be
checked by eye (small text is where vision models invent things).

  python -m pidtwin.scan.survey scan.e57 -o tags.json [--panoramas 40] [--models sol]
"""
import argparse
import concurrent.futures as cf
import json
from pathlib import Path

import numpy as np

from .e57 import panoramas
from .photo import ensure_extracted, look_at

PROMPT = """These are __N__ photos taken from one spot inside an industrial process plant, looking in
different directions. List every plant identification tag you can actually read:
- tag plates, labels or stencils giving an item's ID, e.g. "P-101", "PSV-2301", "FT 3104", "V-12"
- line numbers on pipes, e.g. '6"-DW-1865'
Do NOT list manufacturer or brand names, model or serial numbers, warnings, safety signs, room
names, laser-scanner survey targets (black-and-white checkerboard markers with a number), or text you
cannot read character by character.

Answer with JSON only:
{"tags": [{"photo": photo number starting at 1, "text": exactly as printed, "kind": "equipment" |
"valve" | "instrument" | "line" | "electrical" | "other", "attached_to": what it is on, "x": 0-1000, "y": 0-1000
(centre of the text in that photo, from the top-left), "confidence": 0-1 that every character is
right}],
 "unreadable": [{"photo": n, "x": 0-1000, "y": 0-1000, "attached_to": what it is on}] for each thing that
   looks like a tag plate or label but cannot be read,
 "notes": one sentence}"""

DIRECTIONS = [(np.cos(a), np.sin(a)) for a in np.radians(np.arange(0, 360, 60))]


def spread(images, n):
    """n panoramas spread over the site: farthest-point sampling on camera positions."""
    pos = np.array([i["position"] for i in images])
    pick = [int(np.argmin(pos[:, 2]))]
    d = np.linalg.norm(pos - pos[pick[0]], axis=1)
    while len(pick) < min(n, len(images)):
        pick.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(pos - pos[pick[-1]], axis=1))
    return [images[i] for i in pick]


def view_cameras(img, fov=60.0):
    """(target, fov, size) of each survey view: six directions, level and tilted 30 degrees down,
    at native panorama resolution. Shared with tags.py, which turns pixels back into rays."""
    size = int(round(np.radians(fov) / img["camera"]["pixelWidth"]))
    p = np.asarray(img["position"], float)
    return [(p + [dx, dy, tilt], fov, size) for tilt in (0.0, -0.58) for dx, dy in DIRECTIONS]


def views(img, fov=60.0):
    from PIL import Image
    image = Image.open(img["path"])
    return [look_at(img, t, f, n, image=image) for t, f, n in view_cameras(img, fov)]


def survey(e57, model_id, out_dir, n=40, workers=4, per_call=6, box=None, log=print):
    """Survey n panoramas spread over the site, or over box (lo, hi) if given."""
    from ..digitize.pipeline import call_json
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = [i for i in panoramas(e57) if i.get("model") == "spherical"]
    if box is not None:
        lo, hi = (np.asarray(b, float) for b in box)
        pool = [i for i in pool if np.all(np.asarray(i["position"]) >= lo) and np.all(np.asarray(i["position"]) <= hi)]
    picked = spread(pool, n)
    ensure_extracted(e57, picked, out_dir / "pano")
    log(f"{len(picked)} panoramas, 12 views each, with {model_id}")

    def one(img):
        vs = views(img)
        paths = [out_dir / f"p{img['index']:03d}_{k + 1:02d}.jpg" for k in range(len(vs))]
        for v, path in zip(vs, paths):
            v.save(path, quality=92)
        tags, unreadable, notes, raw, usage = [], [], [], [], {}
        for b in range(0, len(vs), per_call):            # one request cannot hold all 12 views
            batch = vs[b:b + per_call]
            ans, text, u, _ = call_json(model_id, batch, PROMPT.replace("__N__", str(len(batch))))
            ans = ans if isinstance(ans, dict) else {}
            for t in ans.get("tags") or []:
                if isinstance(t, dict) and t.get("text"):
                    k = b + max(1, min(len(batch), int(t.get("photo") or 1))) - 1
                    tags.append({**t, "photo": k + 1, "view": str(paths[k]), "panorama": img["index"]})
            for t in ans.get("unreadable") or []:
                if isinstance(t, dict):
                    k = b + max(1, min(len(batch), int(t.get("photo") or 1))) - 1
                    unreadable.append({**t, "photo": k + 1, "view": str(paths[k])})
            notes.append(ans.get("notes"))
            raw.append(text)
            usage = {key: usage.get(key, 0) + u.get(key, 0) for key in set(usage) | set(u)}
        return img, tags, unreadable, notes, raw, usage

    report = []
    with cf.ThreadPoolExecutor(workers) as ex:
        for img, tags, unreadable, notes, raw, usage in ex.map(one, picked):
            report.append({"panorama": img["index"], "position": img["position"], "tags": tags,
                           "unreadable": unreadable, "notes": notes, "usage": usage, "raw": raw})
            log(f"  pano {img['index']:3d} at {np.round(img['position'][:2], 1).tolist()}: "
                f"{len(tags)} tags {[t['text'] for t in tags][:6]}, unreadable {len(unreadable)}")
    (out_dir / "tags.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def main(argv=None):
    from ..digitize.pipeline import DEFAULT_MODEL, MODELS, cost
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("e57"); ap.add_argument("-o", "--output", required=True, help="output directory")
    ap.add_argument("--panoramas", type=int, default=40); ap.add_argument("--models", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                    help="only panoramas taken inside this box")
    a = ap.parse_args(argv)
    name, model_id = next((n, m) for n, m in MODELS.items() if a.models.lower() in n.lower())
    rep = survey(a.e57, model_id, a.output, a.panoramas, a.workers,
                 box=(a.box[:3], a.box[3:]) if a.box else None)
    usage = {}
    for r in rep:
        for k, v in r["usage"].items():
            usage[k] = usage.get(k, 0) + v
    tags = [t for r in rep for t in r["tags"]]
    usd = cost(model_id, usage)
    print(f"{len(tags)} tags claimed across {len(rep)} panoramas ({name}); "
          f"cost " + (f"${usd:.2f}" if usd is not None else "unknown"))


if __name__ == "__main__":
    main()
