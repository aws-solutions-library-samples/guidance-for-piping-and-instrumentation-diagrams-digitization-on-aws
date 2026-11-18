"""Boxes around plant items in a scan's photos: the views to box, and an LLM to box them.

Photo-first scene graphs (photofirst.py) start here: each view is a pinhole picture rendered from a
panorama (survey.view_cameras), and a vision model draws a box round every valve, gauge, instrument,
pump and vessel in it. The boxes are later placed in 3D by the tag ray method and merged across
panoramas.
"""
import concurrent.futures as cf
from pathlib import Path

CLASSES = ["valve", "gauge", "instrument", "pump", "vessel"]
CLASS_HELP = {
    "valve": "a handwheel (round wheel) or lever (straight handle) on a pipe",
    "gauge": "a round dial",
    "instrument": "a transmitter, switch or sensor box on a pipe or vessel",
    "pump": "a pump with its motor",
    "vessel": "a tank, vessel or filter housing",
}

SIZE = 1024
DRAFT_MODEL = "Claude Sonnet 5.5"

DRAFT_PROMPT = """Photo from inside an industrial process plant. Draw a box around every item of these kinds:
""" + "\n".join(f"- {c}: {h}" for c, h in CLASS_HELP.items()) + """
Box each valve, gauge and instrument separately, even when they are small or close together. Skip
anything too blurred, too far or too cut off to recognise.
Answer with JSON only: {"boxes": [{"class": one of the kinds above, "box": [x0, y0, x1, y1]}]}
with coordinates 0-1000 across and down the image (0,0 is the top-left)."""


def render(e57, views, out_dir):
    """The chosen survey views, at SIZE pixels, written as JPEGs."""
    from PIL import Image
    from .e57 import panoramas
    from .photo import ensure_extracted, look_at
    from .survey import view_cameras
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    by = {i["index"]: i for i in panoramas(e57)}
    pano_dir = out_dir / "pano"
    need = [by[i] for i in sorted({v["panorama"] for v in views})]
    ensure_extracted(e57, need, pano_dir)
    cache = {}
    for v in views:
        img = by[v["panorama"]]
        if img["index"] not in cache:
            cache = {img["index"]: Image.open(img["path"])}
        t, fov, size = view_cameras(img)[v["view"]]
        im = look_at(img, t, fov, size, image=cache[img["index"]]).resize((SIZE, SIZE), Image.LANCZOS)
        v["file"] = f"p{v['panorama']:03d}_v{v['view']:02d}.jpg"
        im.save(out_dir / "images" / v["file"], quality=90)
    return views


def model_name(model):
    """The MODELS entry for a model id, a full name, or part of a name ("sonnet")."""
    from ..digitize.pipeline import MODELS
    for n, mid in MODELS.items():
        if model in (n, mid):
            return n
    found = [n for n in MODELS if model.lower() in n.lower()]
    if not found:
        raise ValueError(f"unknown model {model!r}; one of {sorted(MODELS)}")
    return found[0]


def draft(views, out_dir, model=DRAFT_MODEL, workers=6):
    """Draft boxes for each view with a vision model; the person corrects them on the page."""
    from PIL import Image
    from ..digitize.pipeline import MODELS, call_json
    name = model_name(model)
    out_dir = Path(out_dir)

    def one(v):
        ans, _, usage, _ = call_json(MODELS[name], [Image.open(out_dir / "images" / v["file"])], DRAFT_PROMPT)
        boxes = []
        for b in (ans or {}).get("boxes", []) if isinstance(ans, dict) else []:
            try:
                x0, y0, x1, y1 = (float(c) / 1000 * SIZE for c in b["box"])
            except (KeyError, TypeError, ValueError):
                continue
            if b.get("class") in CLASSES and x1 - x0 >= 4 and y1 - y0 >= 4:
                boxes.append({"class": b["class"], "box": [round(min(x0, x1)), round(min(y0, y1)),
                                                           round(max(x0, x1)), round(max(y0, y1))], "source": "draft"})
        return {**v, "boxes": boxes}, usage

    out, usage_all = [], {}
    with cf.ThreadPoolExecutor(workers) as ex:
        for v, usage in ex.map(one, views):
            out.append(v)
            for k, val in usage.items():
                usage_all[k] = usage_all.get(k, 0) + val
    return out, MODELS[name], usage_all
