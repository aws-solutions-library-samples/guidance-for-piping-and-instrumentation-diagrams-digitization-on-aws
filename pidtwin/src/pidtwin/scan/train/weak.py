"""Weak per-point labels for training a point segmentation model, from two things that already work.

geometric: the primitive fitter (primitives.py) run tile by tile. Ground is ground; planes are
  structure (decks, walls, vessel sides seen flat); cylinders up to PIPE_RADIUS are pipe. Wider
  cylinders are left for the photos to name, since in a plant they are as often a vessel shell or
  exchanger as a pipe.
photo: a 2D detector run on every survey view of every panorama of an E57 scan. Each box is projected
  onto the cloud points that view actually shows (nearest-surface z-buffer), cut to a depth band
  around the box's foreground, and votes once per panorama. A point takes a valve or instrument label
  only if two panoramas or more voted for it, since one panorama's box also covers whatever sits behind
  a thin item, and the same holds for vessels. Pumps come from merged 3D items instead
  (equipment_items), labelling the points inside each item's footprint; vessel items add to the votes.
  The detector is yours to choose: "bedrock" asks a Bedrock vision model for boxes (as photo-first
  does, and priced per view), or "module:function" names a callable of your own that takes a list
  of VIEW x VIEW PIL images and returns, per image, a list of {"class", "box": [x0, y0, x1, y1], "score"}.

Precedence, in order: ground; then a photo class; then the geometric class. Small items (valves,
instruments) may claim only points the geometry left over, because their boxes overlap the pipe they
sit on. Equipment may also claim structure, wide cylinders and short ones, which is how a vessel shell
fitted as a cylinder becomes a vessel and a pump motor fitted as a short pipe becomes a pump. Points
neither source names are IGNORE: unlabelled, not "background".

  pidtwin scan train weak geometric site.npz -o DIR
  pidtwin scan train weak photo site.npz --e57 scan.e57 [--detector bedrock|module:function] -o DIR
  pidtwin scan train weak build site.npz -o DIR [--hold-out NAME=X0,Y0,X1,Y1 ...]
      -> DIR/labels.npz, DIR/scenes/ (for pidtwin scan train launch)

site.npz is a Cloud (pidtwin scan load ... --voxel 0.03) with colour and normals. Hold out an area or
two whose items you know, never trained on, to judge the model on.
"""
import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from . import CLASSES, IGNORE

GROUND, STRUCTURE, PIPE, VALVE, INSTRUMENT, PUMP, VESSEL = range(len(CLASSES))
WIDE = -2                      # internal: a cylinder too wide to call pipe on geometry alone
SHORT = -3                     # internal: a short pipe-sized cylinder - pipe, unless equipment claims it
SHORT_PIPE = 1.2               # metres; a pump motor or casing fits as a cylinder about this long
PIPE_RADIUS = 0.3              # metres; 24" pipe
GRADE_BAND = 0.25              # metres from the ground fit within which a level plane is ground
PHOTO = {"valve": VALVE, "gauge": INSTRUMENT, "instrument": INSTRUMENT, "pump": PUMP, "vessel": VESSEL}
VIEW = 1024                    # detector input size (boxes.SIZE)
MAX_SIZE = {"pump": 1.2, "vessel": 3.5}     # metres across; item footprints are clamped to this
DETECT_RANGE = {"valve": 4.0, "instrument": 4.0, "pump": 7.0, "vessel": 12.0}   # metres from the panorama


# ---------- geometric ----------

def tiles(xyz, tile, margin):
    """(core mask, context indices) for each tile x tile metre column of the site, full height."""
    lo, hi = xyz[:, :2].min(0), xyz[:, :2].max(0)
    for x in np.arange(lo[0], hi[0], tile):
        for y in np.arange(lo[1], hi[1], tile):
            core = (xyz[:, 0] >= x) & (xyz[:, 0] < x + tile) & (xyz[:, 1] >= y) & (xyz[:, 1] < y + tile)
            if not core.any():
                continue
            ctx = np.flatnonzero((xyz[:, 0] >= x - margin) & (xyz[:, 0] < x + tile + margin)
                                 & (xyz[:, 1] >= y - margin) & (xyz[:, 1] < y + tile + margin))
            yield core, ctx


def geometric(cloud, tile=10.0, margin=1.0, log=print):
    """Segment the site in tile x tile metre columns (full height), each with margin metres of
    context; a point takes the label from the tile whose core holds it."""
    from ..primitives import segment
    label = np.full(len(cloud), IGNORE, np.int8)
    radius = np.zeros(len(cloud), np.float32)
    for k, (core, ctx) in enumerate(tiles(cloud.xyz, tile, margin)):
        sub = cloud.take(ctx)
        if len(sub) < 5000:
            continue
        t0 = time.time()
        seg = segment(sub)
        kind = np.array([{"ground": GROUND, "plane": STRUCTURE}.get(p.kind, PIPE) for p in seg.primitives], np.int8)
        # a level plane at grade is more ground (paving, a slab edge), not a deck: the ground fit's
        # tolerance band is narrower than the steps between slabs
        grade = seg.primitives[0].point[2]
        for p in seg.of("plane"):
            if abs(p.axis[2]) > 0.95 and abs(p.point[2] - grade) < GRADE_BAND:
                kind[p.index] = GROUND
        rad = np.array([p.radius or 0 for p in seg.primitives], np.float32)
        length = np.array([p.length or 0 for p in seg.primitives], np.float32)
        lab = np.where(seg.label >= 0, kind[seg.label.clip(0)], IGNORE).astype(np.int8)
        r = np.where(seg.label >= 0, rad[seg.label.clip(0)], 0)
        ln = np.where(seg.label >= 0, length[seg.label.clip(0)], 0)
        lab[(lab == PIPE) & (ln < SHORT_PIPE)] = SHORT
        lab[np.isin(lab, [PIPE, SHORT]) & (r > PIPE_RADIUS)] = WIDE
        keep = core[ctx]
        label[ctx[keep]], radius[ctx[keep]] = lab[keep], r[keep]
        log(f"tile {k}: {len(sub):,} points, {seg.summary()['cylinder']} cylinders, {time.time() - t0:.0f} s")
    return label, radius


# ---------- photo ----------

def _zbuffer_visible(px, depth, cell=4, tol=0.04, rel=0.03):
    """Points that are the nearest surface (within tolerance) in their cell of the view."""
    cx, cy = (px[:, 0] // cell).astype(np.int64), (px[:, 1] // cell).astype(np.int64)
    key = cy * (VIEW // cell + 1) + cx
    order = np.lexsort((depth, key))                    # by cell, nearest first
    k = key[order]
    first = np.maximum.accumulate(np.where(np.r_[True, k[1:] != k[:-1]], np.arange(len(k)), 0))
    zmin = np.empty_like(depth)
    zmin[order] = depth[order][first]
    return depth <= zmin * (1 + rel) + tol


def view_points(img, target, fov, xyz):
    """Pixel (VIEW-sized), depth and visibility of xyz in the view look_at(img, target, fov) renders."""
    from ..photo import view_frame
    R, right, up, fwd, f = view_frame(img, target, fov, VIEW)
    c = ((xyz - np.asarray(img["position"])) @ R) @ np.column_stack([right, up, fwd])
    z = c[:, 2]
    ok = z > 0.3
    px = np.column_stack([VIEW / 2 + f * c[:, 0] / np.where(ok, z, 1), VIEW / 2 - f * c[:, 1] / np.where(ok, z, 1)])
    ok &= (px[:, 0] >= 0) & (px[:, 0] < VIEW) & (px[:, 1] >= 0) & (px[:, 1] < VIEW)
    idx = np.flatnonzero(ok)
    vis = np.zeros(len(xyz), bool)
    vis[idx[_zbuffer_visible(px[idx], z[idx])]] = True
    return px, z, vis, f


def box_points(det, px, depth, vis, f):
    """Visible points inside the box, within a depth band starting at the box's foreground."""
    x0, y0, x1, y1 = det["box"]
    inside = vis & (px[:, 0] >= x0) & (px[:, 0] <= x1) & (px[:, 1] >= y0) & (px[:, 1] <= y1)
    if inside.sum() < 5:
        return np.zeros(0, np.int64)
    w, h = x1 - x0, y1 - y0
    centre = inside & (np.abs(px[:, 0] - (x0 + x1) / 2) <= w / 4) & (np.abs(px[:, 1] - (y0 + y1) / 2) <= h / 4)
    d0 = np.percentile(depth[centre if centre.sum() >= 3 else inside], 20)
    size = max(w, h) * d0 / f                                   # metres across, at that depth
    band = (depth >= d0 - 0.3 * size - 0.05) & (depth <= d0 + size + 0.05)
    return np.flatnonzero(inside & band)


def load_detector(spec, log=print):
    """A callable images -> boxes per image (see the module docstring) from "bedrock[:MODEL]" or
    "module:function"."""
    if spec.startswith("bedrock"):
        return _bedrock_detector(spec.partition(":")[2] or None, log)
    import importlib
    mod, _, fn = spec.partition(":")
    if not fn:
        raise ValueError(f"detector {spec!r}: use bedrock[:MODEL] or module:function")
    return getattr(importlib.import_module(mod), fn)


def _bedrock_detector(model, log):
    """Boxes from a Bedrock vision model, with photo-first's prompt (boxes.py)."""
    from ..boxes import CLASSES as BOX_CLASSES, DRAFT_MODEL, DRAFT_PROMPT, SIZE, model_name
    from ...digitize.pipeline import MODELS, call_json
    name = model_name(model or DRAFT_MODEL)
    spent = {"usage": {}}

    def detect(images):
        out = []
        for im in images:
            ans, _, usage, _ = call_json(MODELS[name], [im], DRAFT_PROMPT)
            for k, v in (usage or {}).items():
                spent["usage"][k] = spent["usage"].get(k, 0) + v
            boxes = []
            for b in (ans or {}).get("boxes", []) if isinstance(ans, dict) else []:
                try:
                    x0, y0, x1, y1 = (float(c) / 1000 * VIEW for c in b["box"])
                except (KeyError, TypeError, ValueError):
                    continue
                if b.get("class") in BOX_CLASSES and b["class"] in PHOTO and x1 - x0 >= 4 and y1 - y0 >= 4:
                    boxes.append({"class": b["class"], "box": [round(min(x0, x1), 1), round(min(y0, y1), 1),
                                                               round(max(x0, x1), 1), round(max(y0, y1), 1)], "score": 1.0})
            out.append(boxes)
        return out
    detect.spent = spent
    assert SIZE == VIEW, "photo-first renders views at VIEW pixels"
    return detect


def detect_site(e57, detector, out_dir, threshold=0.5, pano_cache=None, log=print):
    """Detector boxes for every survey view of every panorama, cached one JSON per panorama, so an
    interrupted run resumes. detector: a callable (load_detector). Panoramas are extracted to a
    temporary folder one at a time and deleted after, unless already in pano_cache, since the whole
    set is several GB."""
    from PIL import Image
    from ..e57 import panoramas
    from ..photo import look_at
    from ..survey import view_cameras
    out = Path(out_dir) / "dets"
    out.mkdir(parents=True, exist_ok=True)
    images = [i for i in panoramas(e57) if i.get("model") == "spherical"]
    todo = [i for i in images if not (out / f"p{i['index']:03d}.json").exists()]
    if not todo:
        return images
    tmp = Path(tempfile.mkdtemp(prefix="pointseg-pano-"))
    t0 = time.time()
    try:
        for n, img in enumerate(todo):
            cached = Path(pano_cache or "/nonexistent") / f"{Path(e57).stem}_img{img['index']:03d}.jpg"
            if not cached.exists():
                panoramas(e57, tmp, only={img["index"]})
            path = cached if cached.exists() else tmp / cached.name
            pano = Image.open(path)
            views = [look_at(img, t, fov, size, image=pano).resize((VIEW, VIEW), Image.LANCZOS)
                     for t, fov, size in view_cameras(img)]
            dets = [[d for d in found if d.get("score", 1) >= threshold and d.get("class") in PHOTO]
                    for found in detector(views)]
            (out / f"p{img['index']:03d}.json").write_text(json.dumps(dets))
            if path.parent == tmp:
                path.unlink()
            if n % 20 == 0:
                log(f"panorama {n + 1}/{len(todo)}: {sum(map(len, dets))} boxes, "
                    f"{(time.time() - t0) / (n + 1):.1f} s each")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return images


def photo_votes(cloud, images, out_dir, log=print):
    """Per point and class: how many panoramas voted it, and how many saw the point from within the
    class's DETECT_RANGE. A valve is only boxed from a few metres, so counting the dozens of far
    panoramas that also see it would bury every valve vote."""
    from ..survey import view_cameras
    dets_dir = Path(out_dir) / "dets"
    votes = np.zeros((len(cloud), len(CLASSES)), np.uint8)
    seen = np.zeros((len(cloud), len(CLASSES)), np.uint8)
    xyz = cloud.xyz.astype(np.float64)
    reach = np.array([DETECT_RANGE.get(c, max(DETECT_RANGE.values())) for c in CLASSES])
    for n, img in enumerate(images):
        f = dets_dir / f"p{img['index']:03d}.json"
        if not f.exists():
            continue
        dets = json.loads(f.read_text())
        dist = np.linalg.norm(xyz - np.asarray(img["position"]), axis=1)
        near_idx = np.flatnonzero(dist <= reach.max())
        pts = xyz[near_idx]
        got = np.zeros((len(near_idx), len(CLASSES)), bool)
        saw = np.zeros(len(near_idx), bool)
        for (t, fov, _), view_dets in zip(view_cameras(img), dets):
            px, depth, vis, fpx = view_points(img, t, fov, pts)
            saw |= vis
            for d in view_dets:
                got[box_points(d, px, depth, vis, fpx), PHOTO[d["class"]]] = True
        within = dist[near_idx, None] <= reach[None]
        votes[near_idx] += got & within
        seen[near_idx] += saw[:, None] & within
        if n % 50 == 0:
            log(f"voted {n + 1}/{len(images)} panoramas")
    return votes, seen


def equipment_items(cloud, images, out_dir, tile=10.0, margin=1.5, log=print):
    """Pumps and vessels as items, the photo-first way: each box centre placed in 3D by the tag ray
    method, merged across panoramas, rarely-seen ones dropped (photofirst.support_filter). A machine is
    boxed from only a small fraction of the panoramas that see it, so per-point vote shares cannot find
    pumps, while merged items can. Run tile by tile, since the merge and the support filter compare
    items with their neighbours."""
    from scipy.spatial import cKDTree
    from ..photofirst import merge, place, support_filter
    dets_dir = Path(out_dir) / "dets"
    by = {i["index"]: i for i in images}
    tree = cKDTree(cloud.xyz[::2])
    placed = []
    for idx, img in by.items():
        f = dets_dir / f"p{idx:03d}.json"
        if not f.exists():
            continue
        for k, view_dets in enumerate(json.loads(f.read_text())):
            keep = [dict(d) for d in view_dets if d["class"] in ("pump", "vessel")]
            if keep:
                placed += place(keep, {"panorama": idx, "view": k}, img, tree, VIEW)
    log(f"{len(placed)} pump/vessel boxes placed")
    pos = np.array([d["position"] if d.get("position") is not None else [np.nan] * 3 for d in placed])
    lo, hi = np.nanmin(pos[:, :2], 0), np.nanmax(pos[:, :2], 0)
    items = []
    for x in np.arange(lo[0], hi[0] + tile, tile):
        for y in np.arange(lo[1], hi[1] + tile, tile):
            near = [d for d, p in zip(placed, pos) if np.all(np.abs(p[:2] - [x + tile / 2, y + tile / 2]) <= tile / 2 + margin)]
            if not near:
                continue
            core = (np.array([x, y, -np.inf]), np.array([x + tile, y + tile, np.inf]))
            found = [i for i in merge(near, box=core) if i["panoramas"] >= 2]
            found, _ = support_filter(found, images, tree, set(by))
            items += found
    log(f"{len(items)} items: " + str({c: sum(i["class"] == c for i in items) for c in ("pump", "vessel")}))
    return items


def item_labels(cloud, geo, items, pad=0.1):
    """Points inside each item's footprint (a vertical cylinder of its measured width and height,
    around its placed centre) that the geometry did not call ground or pipe."""
    out = np.full(len(cloud), IGNORE, np.int8)
    free = np.isin(geo, [IGNORE, STRUCTURE, WIDE, SHORT])
    for it in sorted(items, key=lambda i: i["class"] == "pump"):     # pumps last: they sit among vessels
        across, tall = it.get("size_m") or (0.6, 0.6)
        cap = MAX_SIZE[it["class"]]
        if across > 2 * cap:                     # a box round a wall or a doorway, not a machine
            continue
        across, tall = min(across, cap), min(tall, 2 * cap)
        c = np.asarray(it["position"])
        r = across / 2 + pad
        m = free & (np.abs(cloud.xyz[:, 2] - c[2]) <= tall / 2 + pad)
        m &= np.sum((cloud.xyz[:, :2] - c[:2]) ** 2, axis=1) <= r * r
        out[m] = PHOTO[it["class"]]
    return out


# ---------- combine and export ----------

def combine(geo, votes, seen, equipment=None, min_votes=2, min_share=0.3):
    """Final labels (see module docstring for precedence). equipment, from item_labels, decides pumps
    where given (pump votes are too thin a share to trust) and adds vessel points; vessel votes stay,
    because a tall tank is seen whole from many panoramas while an item's footprint covers only the
    height its boxes did."""
    label = np.select([geo == WIDE, geo == SHORT], [IGNORE, PIPE], geo).astype(np.int8)
    share = votes / np.maximum(seen, 1)
    ok = (votes >= min_votes) & (share >= min_share)
    if equipment is not None:
        ok[:, PUMP] = False
    photo_cls = np.where(ok.any(1), np.argmax(np.where(ok, votes, 0), axis=1), IGNORE)
    small = np.isin(photo_cls, [VALVE, INSTRUMENT]) & (geo == IGNORE)
    big = np.isin(photo_cls, [PUMP, VESSEL]) & np.isin(geo, [IGNORE, STRUCTURE, WIDE, SHORT])
    take = (small | big) & (geo != GROUND)
    label[take] = photo_cls[take]
    if equipment is not None:
        eq = (equipment != IGNORE) & (geo != GROUND) & ~small & ((equipment == PUMP) | (label == IGNORE))
        label[eq] = equipment[eq]
    return label


def held_out(xy, areas, margin=0.5):
    """Name of the held-out area (areas: {name: ((x0, y0), (x1, y1))}) each (x, y) falls in, with
    margin, or '' for none."""
    out = np.full(len(xy), "", dtype=object)
    for name, (lo, hi) in (areas or {}).items():
        m = np.all((xy >= np.asarray(lo) - margin) & (xy <= np.asarray(hi) + margin), axis=1)
        out[m & (out == "")] = name
    return out


def scenes(cloud, label, out_dir, hold_out=None, tile=8.0, val_every=7, min_points=20000):
    """Pointcept scene folders (coord, color, normal, segment .npy): train/val tiles from outside the
    held-out areas (hold_out, see held_out), one test scene per held-out area. Every val_every-th tile
    goes to val; a tile with fewer than min_points points, or under a fifth labelled, is skipped."""
    if cloud.normal is None:                       # estimated, as model.request does for the endpoint
        from ..primitives import estimate_normals
        cloud.normal = estimate_normals(cloud.xyz).astype(np.float32)
    if cloud.rgb is None:                          # neutral grey, as the endpoint assumes without colour
        cloud.rgb = np.full((len(cloud), 3), 128, np.uint8)
    # signs fixed by direction, so a model trained here works with any scan's normals, estimated or not
    from ..model import canonical_normals
    cloud.normal = canonical_normals(cloud.normal)
    out = Path(out_dir)
    area = held_out(cloud.xyz[:, :2], hold_out)
    split = {"train": [], "val": [], "test": []}

    def write(split_name, name, idx):                 # Pointcept DefaultDataset: root/split/scene/*.npy
        d = out / split_name / name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "coord.npy", cloud.xyz[idx].astype(np.float32))
        np.save(d / "color.npy", cloud.rgb[idx].astype(np.uint8))
        np.save(d / "normal.npy", cloud.normal[idx].astype(np.float32))
        np.save(d / "segment.npy", label[idx].astype(np.int16))

    free = area == ""
    k = 0
    for core, _ in tiles(cloud.xyz, tile, 0.0):
        idx = np.flatnonzero(core & free)
        if len(idx) < min_points or (label[idx] != IGNORE).mean() < 0.2:
            continue
        name, s = f"tile{k:03d}", "val" if k % val_every == val_every // 2 else "train"
        write(s, name, idx)
        split[s].append(name)
        k += 1
    for name in sorted(set(area) - {""}):
        write("test", name, np.flatnonzero(area == name))
        split["test"].append(name)
    (out / "split.json").write_text(json.dumps(split, indent=1))
    return split


def summary(label):
    n = len(label)
    out = {c: round(float((label == i).mean()), 4) for i, c in enumerate(CLASSES)}
    out["ignore"] = round(float((label == IGNORE).mean()), 4)
    out["points"] = n
    return out


def _area(text):
    name, _, box = text.partition("=")
    x0, y0, x1, y1 = (float(v) for v in box.split(","))
    return name, ((x0, y0), (x1, y1))


def add_commands(sub):
    """pidtwin scan train weak geometric|photo|build."""
    p = sub.add_parser("weak", help="weak per-point labels and Pointcept scenes for training")
    wsub = p.add_subparsers(dest="weak_cmd", required=True)
    for name, help_ in (("geometric", "labels from the primitive fitter, tile by tile"),
                        ("photo", "votes from a 2D detector on every panorama (E57)"),
                        ("build", "combine them, and write the training scenes")):
        q = wsub.add_parser(name, help=help_)
        q.add_argument("cloud", help="the site's cloud (npz), with colour and normals")
        q.add_argument("-o", "--out", required=True)
    wsub.choices["photo"].add_argument("--e57", required=True)
    wsub.choices["photo"].add_argument("--detector", default="bedrock", help="bedrock[:MODEL] or module:function")
    wsub.choices["photo"].add_argument("--pano-cache", help="extracted panoramas to reuse")
    wsub.choices["photo"].add_argument("--threshold", type=float, default=0.5)
    wsub.choices["build"].add_argument("--hold-out", action="append", type=_area, default=[], metavar="NAME=X0,Y0,X1,Y1",
                                       help="an area kept out of training, as a test scene; repeat for more")
    p.set_defaults(train_fn=run)


def run(a):
    from ..cloud import Cloud
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cloud = Cloud.load(a.cloud)
    if a.weak_cmd == "geometric":
        geo, radius = geometric(cloud)
        np.savez_compressed(out / "geometric.npz", label=geo, radius=radius)
        print(json.dumps(summary(np.select([geo == WIDE, geo == SHORT], [IGNORE, PIPE], geo)), indent=1))
    elif a.weak_cmd == "photo":
        images = detect_site(a.e57, load_detector(a.detector), out, a.threshold, pano_cache=a.pano_cache)
        if not (out / "photo.npz").exists():
            votes, seen = photo_votes(cloud, images, out)
            np.savez_compressed(out / "photo.npz", votes=votes, seen=seen)
        (out / "items.json").write_text(json.dumps(equipment_items(cloud, images, out), default=float))
    else:
        geo = np.load(out / "geometric.npz")["label"]
        if (out / "photo.npz").exists():
            ph = np.load(out / "photo.npz")
            equipment = item_labels(cloud, geo, json.loads((out / "items.json").read_text()))
            label = combine(geo, ph["votes"], ph["seen"], equipment)
        else:                                        # geometry only: ground, structure and pipe
            n = len(CLASSES)
            label = combine(geo, np.zeros((len(geo), n), np.uint8), np.zeros((len(geo), n), np.uint8))
        np.savez_compressed(out / "labels.npz", label=label)
        split = scenes(cloud, label, out / "scenes", hold_out=dict(a.hold_out))
        s = summary(label)
        (out / "labels.summary.json").write_text(json.dumps({"labels": s, "split": split, "classes": CLASSES}, indent=1))
        print(json.dumps(s, indent=1), {k: len(v) for k, v in split.items()})


def main(argv=None):

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_commands(ap.add_subparsers(dest="cmd", required=True))
    a = ap.parse_args(["weak", *(argv if argv is not None else __import__("sys").argv[1:])])
    a.train_fn(a)


if __name__ == "__main__":
    main()
