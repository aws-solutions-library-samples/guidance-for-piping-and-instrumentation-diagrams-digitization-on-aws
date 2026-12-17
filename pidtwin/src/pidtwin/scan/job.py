"""One scan end to end: a scene graph, then a match against a plant graph if one is given. Used by
the scanner AgentCore Runtime entrypoint (cdk/scanner/main.py) with an S3Sink, and usable locally
with a LocalSink.

Two paths, picked by the input:
  geometry     any LAS/LAZ/PLY/E57: segment.py fits the whole cloud, classify.py names the leftover
               components from point renders (segment -> classify). With a point segmentation model
               (model.py) and items "model", the pipes come from primitive fitting, as in photo-first,
               and the items from the model; with "both", the model's items that segment -> classify
               confirms.
  photo-first  an E57 exported with its panoramas, when config photoFirst is enabled: one area (a box)
               of the scan, with items found in the photos and joined up by the fitted pipes, and tags
               read from the photos (photofirst.py), or from a model by items, as above. Asked for on a
               file without panoramas, the job runs the geometry path and says so in the summary.

Artifacts written to the sink:
  scene.graph.json   scene graph (source "scene"): components, pipes, positions in metres
  scene.points.npz   working points (indices into the cloud) and the node id of each (geometry)
  <name>.classified.laz
                     the whole scan, each point with its LAS class and item number (findings.py,
                     point_classes), for the Spatial Data Portal's point cloud viewer (geometry)
  issues.json        graph rule violations in the scene graph
  findings.geojson   the scene graph (and the match, when there is one) for the Spatial Data Portal's
                     point cloud viewer, which draws it when the scan's EPSG code is known (findings.py)
  classify.json      per-component model answers, token usage and cost (geometry, when classify ran)
  model.labels.npz   the point segmentation model's working points, labels and classes (with a model)
  photofirst.json    the photo-first report: items, attachments, tags, costs (photo-first)
  boxes.json         the boxed views the items came from (photo-first)
  tags.json          tag readings placed in 3D and their verification (photo-first, with tagSurvey)
  match.json         match report against the plant graph (when one was given)
  review.html        page to review the match and write fixes.json (when one was given)
"""
import io
import tempfile
import time
from pathlib import Path

import numpy as np

from ..graph.schema import Graph
from ..graph.validate import summary, validate
from .cloud import crs_vlrs, epsg as cloud_epsg, point_count, read_cloud, voxel_indices, write_las
from .findings import add_geometry, geojson, point_classes
from .segment import segment

USAGE_KEYS = ("inputTokens", "outputTokens", "cacheWriteInputTokens", "cacheReadInputTokens")


PHOTO_FIRST = {"enabled": False, "box": None, "boxModelId": "us.anthropic.claude-sonnet-5-5",
               "tagSurvey": True, "surveyModelId": "us.openai.gpt-6.1-sol", "surveyPanoramas": 15,
               "photoCheck": True, "voxel": 0.03, "margin": 2.0}


# Measured peaks (geometry path, 1 cm voxel, real E57 crops): 3.4M working points 2.1 GiB, 9.9M 3.9 GiB,
# 17.6M 3.6 GiB. Memory follows the working (voxelised) cloud; the raw read costs about 55 bytes per point
# (the Cloud plus a float64 copy) before thinning, so the raw guard is a multiple of the working limit.
RAW_PER_WORKING = 4


def _check_points(n, max_points, what, raw=False):
    limit = max_points * RAW_PER_WORKING if raw and max_points else max_points
    if limit and n and n > limit:
        kind = "points to read" if raw else "points after thinning to the working voxel"
        raise ValueError(f"{what} has {n:,} {kind}; this session handles about {limit:,}. "
                         "Use a smaller area, or raise scan.maxScanPoints once the session has more memory.")


def _geometry(cloud_path, sink, model_id, voxel, classify, workers, max_points, logger, name):
    t0 = time.time()
    _check_points(point_count(cloud_path), max_points, Path(cloud_path).name, raw=True)
    cloud = read_cloud(cloud_path)
    n_points = len(cloud["xyz"])
    logger(f"read {n_points:,} points from {Path(cloud_path).name}")
    _check_points(len(voxel_indices(cloud["xyz"], voxel)), max_points, Path(cloud_path).name)
    g, info = segment(cloud["xyz"], voxel=voxel)
    add_geometry(g, cloud["xyz"][info["index"]], info["labels"])
    seconds = {"segment": round(time.time() - t0)}
    logger(f"segmented in {seconds['segment']} s: {len(g.nodes)} nodes, {len(g.edges)} edges")

    usage, usd = dict.fromkeys(USAGE_KEYS, 0), 0.0
    if classify and model_id:
        from .classify import classify as run_classify
        from ..digitize.pipeline import cost
        t = time.time()
        idx = info["index"]
        rgb = cloud["rgb"][idx] if "rgb" in cloud else np.full((len(idx), 3), 200, np.uint8)
        results = run_classify(g, info["labels"], cloud["xyz"][idx], rgb, model_id=model_id, workers=workers,
                               logger=logger)
        for r in results.values():
            for k in USAGE_KEYS:
                usage[k] += (r.get("usage") or {}).get(k, 0)
        usd = cost(model_id, usage)
        sink.save("classify.json", {nid: {k: v for k, v in r.items() if k != "text"} for nid, r in results.items()})
        seconds["classify"] = round(time.time() - t)
    # after classify, so the classes are the final categories
    t = time.time()
    classes, items = point_classes(g, cloud["xyz"], info["index"], info["labels"], voxel)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "classified.laz"
        write_las(out, cloud["xyz"], cloud.get("rgb"), cloud.get("intensity"), classes, items, crs_vlrs(cloud_path))
        sink.save(f"{name}.classified.laz", out.read_bytes())
    seconds["classified"] = round(time.time() - t)
    del cloud, classes, items
    buf = io.BytesIO()
    np.savez_compressed(buf, index=info["index"], labels=info["labels"].astype(str))
    sink.save("scene.points.npz", buf.getvalue())
    return g, {"points": n_points, "working_points": int(len(info["index"])), "usage": usage, "usd": usd,
               "model_id": model_id if classify else None, "seconds": seconds}


def _model_geometry(cloud_path, sink, model, mode, own, max_points, logger, name):
    """The geometry path with a point segmentation model: pipes from primitive fitting (as photo-first,
    at the model's voxel), items from the model, or the model's items that own (the pipeline's items,
    model.own_items) confirms. Writes the classified copy with the model's classes."""
    from .cloud import load_cloud, voxel_downsample
    from .graph import build_scene
    from .findings import UNCLASSIFIED
    from .model import combine, drop_non_pipes, items as model_items, las_codes
    from .photofirst import attach_items
    from .primitives import segment as fit_primitives
    t0 = time.time()
    _check_points(point_count(cloud_path), max_points, Path(cloud_path).name, raw=True)
    cloud = load_cloud(cloud_path)
    work, inv = voxel_downsample(cloud, model.voxel, return_inverse=True)
    _check_points(len(work), max_points, Path(cloud_path).name)
    logger(f"read {len(cloud):,} points, {len(work):,} at the model's {model.voxel} m voxel")
    label, classes = model(work)
    seconds = {"model": round(time.time() - t0)}
    found = model_items(work.xyz, label, classes)
    t = time.time()
    seg = fit_primitives(work, cylinder_kw={"trials": 20000})
    g = build_scene(seg, cloud=work)
    # before the items attach, so pipe ends left inside an equipment box are absorbed by it
    not_pipe = drop_non_pipes(g, seg.label, work.xyz, label, classes)
    chosen = combine(own, found, mode)
    attached = attach_items(g, chosen)
    seconds["segment"] = round(time.time() - t)
    logger(f"model: {len(found)} items, {len(chosen)} kept ({mode}); {len(not_pipe)} fitted cylinders are not pipe "
           f"to the model; scene: {len(g.nodes)} nodes")
    # each working point's node: the item it is in, else nothing; boxes and pipe ends from those points
    node_of = np.full(len(work), "", dtype=object)
    for it in chosen:
        if it.get("node"):
            node_of[it["index"]] = it["node"]
    add_geometry(g, work.xyz, node_of)
    number = {n.id: i + 1 for i, n in enumerate(g.nodes)}
    item = np.array([number.get(n, 0) for n in node_of], np.uint16)
    codes = las_codes(classes)
    cls = np.where(label >= 0, codes[np.clip(label, 0, None)], UNCLASSIFIED).astype(np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, xyz=work.xyz, label=label.astype(np.int16), classes=np.array(classes))
    sink.save("model.labels.npz", buf.getvalue())
    t = time.time()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "classified.laz"
        write_las(out, cloud.xyz, cloud.rgb, cloud.intensity, cls[inv], item[inv], crs_vlrs(cloud_path))
        sink.save(f"{name}.classified.laz", out.read_bytes())
    seconds["classified"] = round(time.time() - t)
    counts = {c: sum(i["class"] == c for i in found) for c in ("pump", "vessel", "valve", "instrument", "gauge")}
    return g, {"points": len(cloud), "working_points": len(work), "usage": None, "usd": 0.0, "model_id": None,
               "model": {"endpoint": getattr(model, "name", "model"), "classes": classes, "items": counts,
                         "kept": len(chosen), "attached": len(attached),
                         "not_pipe": {c: sum(k == c for _, k in not_pipe) for c in sorted({k for _, k in not_pipe})}},
               "seconds": seconds}


def _photo_first(e57, sink, pf, max_points, logger, model=None, mode="pipeline"):
    """One area of an E57 scan with panoramas: pipes from the points, items and tags from the photos."""
    import json
    from scipy.spatial import cKDTree
    from ..digitize.pipeline import cost
    from .cloud import load_cloud, voxel_downsample
    from .e57 import panoramas
    from .graph import build_scene
    from .photofirst import run_area
    from .primitives import segment as fit_primitives
    if not pf.get("box") or len(pf["box"]) != 6:
        raise ValueError("photoFirst.box must be [xmin, ymin, zmin, xmax, ymax, zmax] in site metres")
    lo, hi = np.asarray(pf["box"][:3], float), np.asarray(pf["box"][3:], float)
    if np.any(hi <= lo):
        raise ValueError(f"photoFirst.box {pf['box']} is empty: each max must exceed its min")
    t0 = time.time()
    # pipes leaving the area are fitted a little beyond it, so their ends are not cut at the edge
    cloud = load_cloud(e57, bbox=(lo - pf["margin"], hi + pf["margin"]))
    area = f"photoFirst.box (with its {pf['margin']} m margin)"
    _check_points(len(cloud), max_points, area, raw=True)
    if not len(cloud):
        raise ValueError(f"no points in photoFirst.box {pf['box']}")
    logger(f"read {len(cloud):,} points around the area from {Path(e57).name}")
    work = voxel_downsample(cloud, pf["voxel"])
    _check_points(len(work), max_points, area)
    scene = build_scene(fit_primitives(work, cylinder_kw={"trials": 20000}), cloud=work)
    seconds = {"segment": round(time.time() - t0)}
    logger(f"pipes fitted in {seconds['segment']} s: {len(scene.nodes)} nodes")
    costs, tags, survey_rep = {}, None, None
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        if pf["tagSurvey"]:
            from .survey import survey
            from .tags import place, verify
            t = time.time()
            margin = np.array([1.0, 1.0, 50.0])            # every plate above or below the area too
            survey_rep = survey(e57, pf["surveyModelId"], d / "survey", n=pf["surveyPanoramas"],
                                box=((lo - margin).tolist(), (hi + margin).tolist()), log=logger)
            images, tree = panoramas(e57), cKDTree(cloud.xyz)
            tags, unplaced = place(survey_rep, images, tree)
            usage = verify(tags, images, tree, e57, pf["surveyModelId"], d / "pano", d / "verify", log=logger)
            survey_usage = {}
            for r in survey_rep:
                for k, v in r["usage"].items():
                    survey_usage[k] = survey_usage.get(k, 0) + v
            costs["tag_survey"] = cost(pf["surveyModelId"], survey_usage)
            costs["tag_verify"] = cost(pf["surveyModelId"], usage)
            sink.save("tags.json", json.dumps({"tags": tags, "unplaced": unplaced}, indent=2, default=str))
            seconds["tags"] = round(time.time() - t)
        t = time.time()
        found = None
        if mode != "pipeline":                        # the model's items for the area, at its voxel
            from .model import items as model_items
            mwork = voxel_downsample(work, model.voxel) if model.voxel > pf["voxel"] else work
            found = model_items(mwork.xyz, *model(mwork))
        g, rep = run_area(scene, e57, cloud, (lo, hi), d / "area", tags=tags, survey=survey_rep,
                          model_items=found, items_mode=mode,
                          model=pf["boxModelId"], photo_check=pf["photoCheck"] and bool(tags), log=logger)
        seconds["photos"] = round(time.time() - t)
        costs.update(rep["costs"])
        sink.save("photofirst.json", json.dumps(rep, indent=2, default=str))
        for f in (d / "area").glob("boxes.*.json"):
            sink.save("boxes.json", f.read_bytes())
    known = [v for v in costs.values() if v is not None]
    return g, {"points": len(cloud), "working_points": len(work), "usage": None,
               "usd": round(sum(known), 4) if len(known) == len(costs) else None, "costs": costs,
               "model_id": pf["boxModelId"], "box": pf["box"], "seconds": seconds}


def process_scan(cloud_path, sink, model_id=None, plant_graph=None, voxel=0.01, classify=True, workers=6,
                 photo_first=None, max_points=None, load_image=None, epsg=None, name=None, model=None, items=None,
                 logger=print):
    """cloud_path: local LAS/LAZ/PLY/E57 file. plant_graph: Graph to match against, or None.
    photo_first: the photoFirst config ({"enabled", "box", "boxModelId", ...}, see PHOTO_FIRST), or
    None. max_points: refuse a cloud (or a photo-first area) with more working points than this
    after thinning to the voxel, or more than RAW_PER_WORKING times as many raw points.
    load_image: uri -> bytes or None, embeds the plant graph's s3:// sheet images in review.html.
    epsg: EPSG code of the scan's coordinates when the file declares none (it wins otherwise); with
    neither, findings.geojson has no coordinate system. name: the scan's file name, which names the
    classified copy (<stem>.classified.laz); defaults to cloud_path's. model: a point segmentation
    model, a callable Cloud -> (label, classes) with a voxel attribute (model.AsyncEndpoint), or None.
    items: whose items the scene graph takes (model.ITEMS_MODES): "pipeline", "model" or "both";
    None means "model" with a model, else "pipeline".
    Returns a small summary (path, counts, issues, match summary, usage, cost) for the orchestrator."""
    t0 = time.time()
    from .model import ITEMS_MODES, own_items
    mode = items or ("model" if model is not None else "pipeline")
    if mode not in ITEMS_MODES:
        raise ValueError(f"items must be one of {', '.join(ITEMS_MODES)}, not {mode!r}")
    if mode != "pipeline" and model is None:
        raise ValueError(f"items {mode!r} needs a point segmentation model (scan.model)")
    path, note = "geometry", None
    pf = {**PHOTO_FIRST, **(photo_first or {})}
    if pf["enabled"]:
        if Path(cloud_path).suffix.lower() != ".e57":
            note = "photo-first needs an E57 file exported with its panoramas; ran the geometry path"
        else:
            from .e57 import panoramas
            if panoramas(cloud_path):
                path = "photo-first"
            else:
                note = "the E57 file has no panoramas, which photo-first needs; ran the geometry path"
    if note:
        logger(note)
    stem = Path(name or cloud_path).stem
    if path == "photo-first":
        g, out = _photo_first(cloud_path, sink, pf, max_points, logger, model=model, mode=mode)
    elif mode == "pipeline":
        g, out = _geometry(cloud_path, sink, model_id, voxel, classify, workers, max_points, logger, stem)
    else:
        own, own_out = [], None
        if mode == "both":                                  # the pipeline's items, to confirm the model's
            g_own, own_out = _geometry(cloud_path, sink, model_id, voxel, classify, workers, max_points, logger, stem)
            own = own_items(g_own)
        g, out = _model_geometry(cloud_path, sink, model, mode, own, max_points, logger, stem)
        if own_out:
            out.update(usage=own_out["usage"], usd=own_out["usd"], model_id=own_out["model_id"])
            out["seconds"] = {**{f"pipeline_{k}": v for k, v in own_out["seconds"].items()}, **out["seconds"]}
    out["items"] = mode
    seconds = out.pop("seconds")

    g.epsg = cloud_epsg(cloud_path) or epsg
    issues = validate(g)
    sink.save("scene.graph.json", g.model_dump_json(indent=2, exclude_none=True))
    sink.save("issues.json", [i.model_dump() for i in issues])

    match_summary, rep = None, None
    if plant_graph is not None:
        from ..match.matcher import match
        from ..match.review import build_page
        t = time.time()
        rep = match(g, plant_graph)
        sink.save("match.json", rep)
        with tempfile.TemporaryDirectory() as d:
            sink.save("review.html", build_page(rep, g, plant_graph, Path(d) / "review.html",
                                                load_image=load_image).read_bytes())
        match_summary = rep["summary"]
        seconds["match"] = round(time.time() - t)
    sink.save("findings.geojson", geojson(g, rep))
    if not g.epsg:
        logger("findings.geojson has no coordinate system: the scan declares no EPSG code, and the run names none")

    counts = {c: sum(n.category == c for n in g.nodes)
              for c in ("equipment", "valve", "instrument", "fitting", "tee", "pipe", "end")}
    return {"path": path, **({"note": note} if note else {}), **out, "counts": counts,
            "tags": sorted(n.tag for n in g.nodes if n.tag), "issues": summary(issues), "match": match_summary,
            "epsg": g.epsg,
            "seconds": {**seconds, "total": round(time.time() - t0)}}


def load_graph(raw):
    """Graph from JSON bytes or str."""
    return Graph.model_validate_json(raw)
