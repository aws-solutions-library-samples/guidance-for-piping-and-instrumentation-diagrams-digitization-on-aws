"""Photo-first scene graph: items found in the scan's photos, joined up by the point cloud's pipes.

The geometry-first pipeline only asked about places the point cloud had found (pipe ends, gaps), so
whatever the fitting missed was never seen: on the hand-checked skid it found 3 of 5 pumps, while
items found in the photos and placed in 3D found all 5. So here the photos say what is where, and the
point cloud does what it is good at - pipe runs, sizes, and which item each pipe reaches:

- a valve on a pipe's body cuts the pipe and sits inline; a valve at a pipe end replaces the end;
- an instrument or gauge hangs off the nearest pipe by an impulse edge (the P&ID convention);
- equipment takes every pipe end inside its footprint as a connection, and absorbs a vessel shell
  the point cloud fitted inside it (the photo's type wins: it can tell a pump from a filter);
- items near no pipe are kept, marked unconnected, so the matcher and the reviewer still see them.

Order of the whole run (run_area): views of the area -> boxes (a vision LLM) -> each box
placed in 3D -> merged across panoramas -> support filter -> labelled shells -> items attached to
the pipes -> tags (distance, then one sign per item, then a photo check for what is still open).
"""
import numpy as np

from ..graph.build import dexpi_class
from ..graph.schema import Edge, Node

KIND = {"valve": "valve", "gauge": "instrument", "instrument": "instrument", "pump": "equipment", "vessel": "equipment"}
TYPE = {"gauge": "pressure gauge", "pump": "pump", "vessel": "vessel", "valve": "valve", "instrument": "instrument"}


def _pipe_geometry(n):
    e = np.asarray(n.attrs["ends"], float)
    return e[0], e[1], n.attrs.get("od_mm", 100) / 2000


def _on_segment(p, a, b):
    """(distance from the segment's axis, position along it 0-1)."""
    v = b - a
    L2 = float(v @ v)
    t = 0.0 if L2 == 0 else float(np.clip((p - a) @ v / L2, 0, 1))
    return float(np.linalg.norm(p - (a + t * v))), t


def _near_end(g, nid, point):
    """Distance from a neighbour of a pipe to one of that pipe's end points."""
    n = g.by_id()[nid]
    if n.category == "pipe" and "ends" in n.attrs:
        return min(float(np.linalg.norm(np.asarray(e) - point)) for e in n.attrs["ends"])
    return float(np.linalg.norm(np.asarray(n.position) - point)) if n.position else np.inf


def split_pipe(g, pid, t, item_id):
    """Cut pipe segment pid at fraction t and put item_id between the two halves."""
    by = g.by_id()
    p = by[pid]
    a, b, _ = _pipe_geometry(p)
    m = a + t * (b - a)
    nbrs = [e for e in g.edges if pid in (e.src, e.dst) and e.kind != "impulse"]
    other = lambda e: e.dst if e.src == pid else e.src
    # which neighbour meets which end of the pipe
    side = {other(e): (_near_end(g, other(e), a) <= _near_end(g, other(e), b)) for e in nbrs}
    ids = []
    for k, (s, f) in enumerate(((a, m), (m, b))):
        nid = f"{pid}{'ab'[k]}"
        g.nodes.append(Node(id=nid, category="pipe", nominal_size=p.nominal_size, dexpi_class=p.dexpi_class,
                            position=((s + f) / 2).round(3).tolist(), confidence=p.confidence,
                            attrs={**p.attrs, "ends": [s.round(3).tolist(), f.round(3).tolist()],
                                   "length_m": round(float(np.linalg.norm(f - s)), 3), "split_from": pid}))
        ids.append(nid)
    g.edges = [e for e in g.edges if pid not in (e.src, e.dst)]
    for nb, at_a in side.items():
        g.edges.append(Edge(src=ids[0] if at_a else ids[1], dst=nb))
    g.edges += [Edge(src=ids[0], dst=item_id), Edge(src=item_id, dst=ids[1])]
    g.nodes = [n for n in g.nodes if n.id != pid]
    return ids


def attach_items(g, items, min_panoramas=2, body_reach=0.25, end_reach=0.35, impulse_reach=0.6, box_pad=0.3):
    """Put photo items into the scene graph g (in place). Returns a per-item report, and sets each kept
    item's "node" to the node it became. Items from a point segmentation model (model.items, source
    "model") have no panoramas to count, and an equipment item's box_m, measured on its own points,
    is its box."""
    report, count = [], {}
    keep = [i for i in items if i["class"] in KIND
            and (i.get("source", "photo").startswith("model") or i["panoramas"] >= min_panoramas)]
    # big things first, so a pipe end inside a pump is the pump's before a valve claims it
    keep.sort(key=lambda i: KIND[i["class"]] != "equipment")
    for it in keep:
        cls, p = it["class"], np.asarray(it["position"], float)
        cat = KIND[cls]
        count[cat] = count.get(cat, 0) + 1
        nid = f"S{cat[0].upper()}{count[cat]}"
        node = Node(id=nid, category=cat, type=TYPE[cls], dexpi_class=dexpi_class(cat, TYPE[cls]),
                    position=p.round(3).tolist(),
                    attrs={"source": it.get("source", "photo"), "item": True, "panoramas": it["panoramas"],
                           "sightings": it["sightings"]})
        it["node"] = nid
        by = g.by_id()
        if cat == "equipment":
            if it.get("box_m"):                                    # measured on its points (model items)
                blo, bhi = (np.asarray(b, float) for b in it["box_m"])
            else:                                                 # a box width seen from some side
                size = np.asarray(it.get("size_m") or [0.8, 0.8], float)
                half = np.array([size[0], size[0], size[1]]) / 2
                blo, bhi = p - half, p + half
            lo, hi = blo - box_pad, bhi + box_pad
            node.attrs["box"] = [blo.round(3).tolist(), bhi.round(3).tolist()]
            g.nodes.append(node)
            inside = lambda q: q is not None and np.all(np.asarray(q) >= lo) and np.all(np.asarray(q) <= hi)
            ends = [n for n in g.nodes if n.category == "end" and inside(n.position)]
            # a labelled shell (tags.tags_to_shells) knows exactly what it is: never absorbed
            shells = [n for n in g.nodes if n.category == "equipment" and n.id != nid and not n.tag
                      and not n.attrs.get("item") and inside(n.position)]
            for e in ends:                                        # the pipe reaches this machine
                for ed in [x for x in g.edges if e.id in (x.src, x.dst)]:
                    g.edges.append(Edge(src=ed.src if ed.dst == e.id else ed.dst, dst=nid))
                g.edges = [x for x in g.edges if e.id not in (x.src, x.dst)]
                g.nodes = [x for x in g.nodes if x.id != e.id]
            for sh in shells:                                     # a vessel shell the cloud fitted inside it
                g.edges = [x.model_copy(update={"src": nid if x.src == sh.id else x.src,
                                                "dst": nid if x.dst == sh.id else x.dst}) for x in g.edges]
                g.nodes = [x for x in g.nodes if x.id != sh.id]
            g.edges = [x for x in g.edges if x.src != x.dst]
            report.append({"item": nid, "class": cls, "how": f"{len(ends)} pipe ends, {len(shells)} shells absorbed"})
            continue
        pipes = [n for n in by.values() if n.category == "pipe" and "ends" in n.attrs]
        ends = [n for n in by.values() if n.category == "end" and n.position]
        best_end = min(((float(np.linalg.norm(np.asarray(e.position) - p)), e.id) for e in ends), default=(np.inf, None))
        # alongside a pipe only: past a pipe's end is the end's business, not the body's
        best_body = min(((d - r, n.id, t) for n in pipes for (a, b, r) in [_pipe_geometry(n)]
                         for d, t in [_on_segment(p, a, b)] if 0.02 < t < 0.98), default=(np.inf, None, None))
        if cat == "valve" and best_end[0] <= end_reach and best_end[0] <= best_body[0] + 0.05:
            e = by[best_end[1]]                                   # the pipe stops at this valve
            e.category, e.type, e.dexpi_class = "valve", node.type, node.dexpi_class
            e.attrs.update(node.attrs, replaced_end=True)
            e.position = node.position
            it["node"] = e.id
            report.append({"item": e.id, "class": cls, "how": "replaced a pipe end"})
            continue
        g.nodes.append(node)
        if cat == "valve" and best_body[0] <= body_reach:
            split_pipe(g, best_body[1], best_body[2], nid)
            report.append({"item": nid, "class": cls, "how": f"inline on {best_body[1]}"})
        elif cat == "instrument" and best_body[0] <= impulse_reach:
            g.edges.append(Edge(src=best_body[1], dst=nid, kind="impulse"))
            report.append({"item": nid, "class": cls, "how": f"impulse to {best_body[1]}"})
        else:
            node.attrs["unconnected"] = True
            report.append({"item": nid, "class": cls, "how": "unconnected"})
    return report


def support_filter(items, images, tree, surveyed, classes=("pump", "vessel"), rel=0.5, near=6.0):
    """Drop equipment detected from far fewer of the panoramas that can see it than its peers are.

    A real machine is found in most views that show it; a misdetection - on the test skid, the switch
    box on each pump's sign post called a "pump" - in a few. Measured there: real pumps 0.67-1.1 of
    clear-view panoramas (LLM boxes) or 0.32-0.56 (a less sensitive box source), misdetections 0.08-0.24 and
    0.19. The cut is relative to the best item of the kind, so it follows each box source's own recall.
    Returns (kept items, dropped items with their share)."""
    from .photo import occluded
    share = {}
    for k, it in enumerate(items):
        if it["class"] not in classes:
            continue
        p = np.asarray(it["position"], float)
        vis = sum(1 for i in images if i["index"] in surveyed and i.get("model") == "spherical"
                  and np.linalg.norm(np.asarray(i["position"]) - p) <= near and occluded(tree, i["position"], p) <= 0.05)
        share[k] = it["panoramas"] / max(vis, 1)
    best = {c: max([s for k, s in share.items() if items[k]["class"] == c], default=0) for c in classes}
    kept, dropped = [], []
    for k, it in enumerate(items):
        if k in share and share[k] < rel * best[it["class"]]:
            dropped.append({**it, "share": round(share[k], 2)})
        else:
            kept.append(it)
    return kept, dropped


# ---------- photo detections -> items: views, placement in 3D, merging across panoramas ----------

def area_views(images, box, near=6.0):
    """Survey views from panoramas within `near` m of the area that look at it."""
    from .photo import view_frame
    from .survey import view_cameras
    lo, hi = (np.asarray(b, float) for b in box)
    centre = (lo + hi) / 2
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    out = []
    for img in images:
        if img.get("model") != "spherical" or np.linalg.norm(np.asarray(img["position"]) - centre) > near:
            continue
        for k, (t, fov, size) in enumerate(view_cameras(img)):
            R, right, up, fwd, f = view_frame(img, t, fov, size)
            c = ((np.vstack([corners, centre]) - img["position"]) @ R) @ np.column_stack([right, up, fwd])
            ok = c[:, 2] > 0.05
            if ok.any() and np.any((np.abs(f * c[ok, 0] / c[ok, 2]) < size / 2) & (np.abs(f * c[ok, 1] / c[ok, 2]) < size / 2)):
                out.append({"panorama": img["index"], "view": k})
    return out


def place(dets, view, img, tree, size):
    """3D position of each box centre, from the view's camera (survey.view_cameras)."""
    from .survey import view_cameras
    from .tags import locate
    t, fov, native = view_cameras(img)[view["view"]]
    f = (size / 2) / np.tan(np.radians(fov) / 2)           # focal length in pixels of the rendered view
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        # locate() takes 0-1000 coordinates in the native-size view
        d["position"] = locate({"photo": view["view"] + 1, "x": (x0 + x1) / 2 / size * 1000,
                                "y": (y0 + y1) / 2 / size * 1000}, img, tree)
        d["panorama"] = view["panorama"]
        if d["position"] is not None:                       # box size at that depth: (across, tall), metres
            depth = float(np.linalg.norm(np.asarray(d["position"]) - np.asarray(img["position"])))
            d["size_m"] = [round((x1 - x0) * depth / f, 3), round((y1 - y0) * depth / f, 3)]
    return dets


def merge(dets, reach={"pump": 0.7, "vessel": 0.8, "valve": 0.2, "gauge": 0.2, "instrument": 0.25}, box=None):
    """Detections of one item seen from different panoramas -> one item (same kind, close in 3D)."""
    items = []
    for d in sorted([d for d in dets if d.get("position") is not None], key=lambda d: -d.get("score", 1)):
        p = np.asarray(d["position"])
        for it in items:
            if it["class"] == d["class"] and np.linalg.norm(np.mean(it["points"], 0) - p) <= reach[d["class"]]:
                it["points"].append(p)
                it["panoramas"].add(d["panorama"])
                it["sizes"].append(d.get("size_m"))
                break
        else:
            items.append({"class": d["class"], "points": [p], "panoramas": {d["panorama"]}, "sizes": [d.get("size_m")]})
    items = _merge_overlapping_equipment(items)
    out = []
    lo, hi = (np.asarray(b, float) for b in box) if box is not None else (np.full(3, -np.inf), np.full(3, np.inf))
    for it in items:
        c = np.mean(it["points"], 0)
        if np.all(c >= lo) and np.all(c <= hi):
            sizes = [z for z in it["sizes"] if z is not None]
            out.append({"class": it["class"], "position": c.round(3).tolist(), "sightings": len(it["points"]),
                        "panoramas": len(it["panoramas"]),
                        "size_m": np.median(sizes, 0).round(3).tolist() if sizes else None})
    return out


def _merge_overlapping_equipment(items, pad=0.1):
    """Equipment detections whose 3D footprints overlap are one machine: a pump seen end-on from one
    panorama and side-on from another lands its box centre on the motor in one and the casing in the
    other, often more than the merge reach apart, though the boxes overlap."""
    eq = [i for i in items if i["class"] in ("pump", "vessel")]
    rest = [i for i in items if i["class"] not in ("pump", "vessel")]
    def half(i):
        z = [s for s in i["sizes"] if s is not None]
        across = np.median([s[0] for s in z]) if z else 0.6
        return across / 2
    merged = True
    while merged:
        merged = False
        for a in range(len(eq)):
            for b in range(a + 1, len(eq)):
                A, B = eq[a], eq[b]
                if A["class"] != B["class"]:
                    continue
                d = np.linalg.norm(np.mean(A["points"], 0)[:2] - np.mean(B["points"], 0)[:2])
                if d <= half(A) + half(B) + pad:
                    A["points"] += B["points"]; A["panoramas"] |= B["panoramas"]; A["sizes"] += B["sizes"]
                    del eq[b]
                    merged = True
                    break
            if merged:
                break
    return eq + rest


# ---------- the whole run for one area ----------

def crop_graph(g, box, pad=0.3):
    """The part of a scene graph inside box (plan view, plus pad), with the edges among it."""
    from ..graph.schema import Graph
    lo, hi = np.asarray(box[0], float)[:2] - pad, np.asarray(box[1], float)[:2] + pad
    keep = {n.id for n in g.nodes if n.position and np.all(np.asarray(n.position[:2]) >= lo)
            and np.all(np.asarray(n.position[:2]) <= hi)}
    by = g.by_id()
    nodes = [n.model_copy(deep=True) for n in g.nodes if n.id in keep]
    edges = [e for e in g.edges if e.src in keep and e.dst in keep]
    # a pipe cut by the box leaves the area: give it an end there, as the graph builder does at a crop box
    k = 0
    for e in g.edges:
        inside, outside = (e.src, e.dst) if e.src in keep and e.dst not in keep else (e.dst, e.src)
        if inside not in keep or outside in keep or by[inside].category != "pipe" or "ends" not in by[inside].attrs:
            continue
        far = by[outside]
        ref = np.asarray(far.position if far.position else np.mean(far.attrs.get("ends", [[0, 0, 0]]), 0), float)
        end = min((np.asarray(x, float) for x in by[inside].attrs["ends"]), key=lambda x: np.linalg.norm(x - ref))
        k += 1
        nodes.append(Node(id=f"XC{k}", category="end", position=end.round(3).tolist(), attrs={"reason": "crop"}))
        edges.append(Edge(src=inside, dst=f"XC{k}"))
    return Graph(source=g.source, nodes=nodes, edges=edges)


def run_area(scene, e57, cloud, box, out_dir, tags=None, survey=None, model="Claude Sonnet 5.5",
             threshold=0.5, photo_check=True, model_items=None, items_mode="pipeline", log=print):
    """Photo-first scene graph for one area. Boxes are cached in out_dir, so a rerun costs nothing.
    model_items are a point segmentation model's items for the area (model.items); items_mode says
    whose items go in (model.combine): "pipeline" (the photos'), "model" (no boxing at all) or
    "both" (model items a photo item confirms). Returns (graph, report)."""
    import json
    from pathlib import Path
    from scipy.spatial import cKDTree
    from ..digitize.pipeline import MODELS, cost
    from .boxes import draft, model_name, render
    from .e57 import panoramas
    from .tags import assign_signs, attach, place_unreadable, resolve_by_photo, tags_to_shells
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    images = panoramas(e57)
    by = {i["index"]: i for i in images}
    tree = cKDTree(cloud.xyz[::2])
    report = {"box": [list(map(float, b)) for b in box], "costs": {}}
    if items_mode != "pipeline" and model_items is None:
        raise ValueError(f"items {items_mode!r} needs a point segmentation model (scan.model)")
    cache = out / f"boxes.{model_name(model).lower().replace(' ', '-')}.json"
    if items_mode == "model":
        views = []
    elif cache.exists():
        views = json.loads(cache.read_text())
        log(f"{len(views)} views, boxes from {cache.name} (cached)")
    else:
        views = render(e57, area_views(images, box), out)
        views, mid, usage = draft(views, out, model=model)
        report["costs"]["boxes"] = cost(mid, usage)
        cache.write_text(json.dumps(views))
        log(f"{len(views)} views boxed ({model_name(model)})")
    dets = []
    for v in views:
        dets += place([dict(b) for b in v["boxes"] if b.get("score", 1) >= threshold], v, by[v["panorama"]], tree, 1024)
    items = merge(dets, box=box)
    items, dropped = support_filter(items, images, tree, {v["panorama"] for v in views})
    if model_items is not None:
        from .model import combine
        report["model_items"] = {c: sum(i["class"] == c for i in model_items) for c in ("pump", "vessel", "valve", "instrument")}
        items = combine(items, model_items, items_mode)
    report["items_mode"] = items_mode
    report["items"] = len(items)
    report["dropped_rarely_seen"] = [{"class": d["class"], "panoramas": d["panoramas"], "share": d["share"]} for d in dropped]
    g = crop_graph(scene, box)
    tags = tags or []
    report["shells"] = tags_to_shells(g, tags)
    report["attached"] = attach_items(g, items)
    res = attach(g, tags)
    if survey:
        assign_signs(g, tags, res, place_unreadable(survey, images, tree))
    if photo_check:
        mid = MODELS[model_name(model)]
        u = resolve_by_photo(g, tags, res, images, tree, e57, mid, out / "pano", out / "which", log=lambda *a: None)
        report["costs"]["tag_photo_check"] = cost(mid, u)
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    report["tags"] = [{"tag": r["tag"], "result": r["result"]} for t, r in zip(tags, res)
                      if t.get("status") == "confirmed" and np.all(np.asarray(t["position"][:2]) >= lo[:2] - 0.5)
                      and np.all(np.asarray(t["position"][:2]) <= hi[:2] + 0.5)]
    for s in report["shells"]:                            # shells were tagged before attach ran
        for r in report["tags"]:
            if r["tag"] == s["tag"] and r["result"].startswith(f"-> {s['node']}"):
                r["result"] += " (label on the shell)"
    return g, report
