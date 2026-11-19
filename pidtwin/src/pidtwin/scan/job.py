"""One scan end to end: a scene graph, then a match against a plant graph if one is given. Used by
the scanner AgentCore Runtime entrypoint (cdk/scanner/main.py) with an S3Sink, and usable locally
with a LocalSink.

Two paths, picked by the input:
  geometry     any LAS/LAZ/PLY/E57: segment.py fits the whole cloud, classify.py names the leftover
               components from point renders (segment -> classify).
  photo-first  an E57 exported with its panoramas, when config photoFirst is enabled: one area (a box)
               of the scan, with items found in the photos and joined up by the fitted pipes, and tags
               read from the photos (photofirst.py). Asked for on a file without panoramas, the job
               runs the geometry path and says so in the summary.

Artifacts written to the sink:
  scene.graph.json   scene graph (source "scene"): components, pipes, positions in metres
  scene.points.npz   working points (indices into the cloud) and the node id of each (geometry)
  issues.json        graph rule violations in the scene graph
  classify.json      per-component model answers, token usage and cost (geometry, when classify ran)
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
from .cloud import point_count, read_cloud, voxel_indices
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


def _geometry(cloud_path, sink, model_id, voxel, classify, workers, max_points, logger):
    t0 = time.time()
    _check_points(point_count(cloud_path), max_points, Path(cloud_path).name, raw=True)
    cloud = read_cloud(cloud_path)
    n_points = len(cloud["xyz"])
    logger(f"read {n_points:,} points from {Path(cloud_path).name}")
    _check_points(len(voxel_indices(cloud["xyz"], voxel)), max_points, Path(cloud_path).name)
    g, info = segment(cloud["xyz"], voxel=voxel)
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
    del cloud
    buf = io.BytesIO()
    np.savez_compressed(buf, index=info["index"], labels=info["labels"].astype(str))
    sink.save("scene.points.npz", buf.getvalue())
    return g, {"points": n_points, "working_points": int(len(info["index"])), "usage": usage, "usd": usd,
               "model_id": model_id if classify else None, "seconds": seconds}


def _photo_first(e57, sink, pf, max_points, logger):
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
        g, rep = run_area(scene, e57, cloud, (lo, hi), d / "area", tags=tags, survey=survey_rep,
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
                 photo_first=None, max_points=None, load_image=None, logger=print):
    """cloud_path: local LAS/LAZ/PLY/E57 file. plant_graph: Graph to match against, or None.
    photo_first: the photoFirst config ({"enabled", "box", "boxModelId", ...}, see PHOTO_FIRST), or
    None. max_points: refuse a cloud (or a photo-first area) with more working points than this
    after thinning to the voxel, or more than RAW_PER_WORKING times as many raw points.
    load_image: uri -> bytes or None, embeds the plant graph's s3:// sheet images in review.html.
    Returns a small summary (path, counts, issues, match summary, usage, cost) for the orchestrator."""
    t0 = time.time()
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
    if path == "photo-first":
        g, out = _photo_first(cloud_path, sink, pf, max_points, logger)
    else:
        g, out = _geometry(cloud_path, sink, model_id, voxel, classify, workers, max_points, logger)
    seconds = out.pop("seconds")

    issues = validate(g)
    sink.save("scene.graph.json", g.model_dump_json(indent=2, exclude_none=True))
    sink.save("issues.json", [i.model_dump() for i in issues])

    match_summary = None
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

    counts = {c: sum(n.category == c for n in g.nodes)
              for c in ("equipment", "valve", "instrument", "fitting", "tee", "pipe", "end")}
    return {"path": path, **({"note": note} if note else {}), **out, "counts": counts,
            "tags": sorted(n.tag for n in g.nodes if n.tag), "issues": summary(issues), "match": match_summary,
            "seconds": {**seconds, "total": round(time.time() - t0)}}


def load_graph(raw):
    """Graph from JSON bytes or str."""
    return Graph.model_validate_json(raw)
