"""One scan end to end: segment, classify, and match against a plant graph if one is given. Used by
the scanner AgentCore Runtime entrypoint (cdk/scanner/main.py) with an S3Sink, and usable locally
with a LocalSink.

Artifacts written to the sink:
  scene.graph.json   scene graph (source "scene"): components, pipes, positions in metres
  scene.points.npz   working points (indices into the cloud) and the node id of each
  issues.json        graph rule violations in the scene graph
  classify.json      per-component model answers, token usage and cost (when classify ran)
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
from .cloud import read_cloud
from .segment import segment

USAGE_KEYS = ("inputTokens", "outputTokens", "cacheWriteInputTokens", "cacheReadInputTokens")


def process_scan(cloud_path, sink, model_id=None, plant_graph=None, voxel=0.01, classify=True, workers=6,
                 logger=print):
    """cloud_path: local LAS/LAZ/PLY/E57 file. plant_graph: Graph to match against, or None.
    Returns a small summary (counts, issues, match summary, usage, cost) for the orchestrator."""
    t0 = time.time()
    cloud = read_cloud(cloud_path)
    n_points = len(cloud["xyz"])
    logger(f"read {n_points:,} points from {Path(cloud_path).name}")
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

    issues = validate(g)
    sink.save("scene.graph.json", g.model_dump_json(indent=2, exclude_none=True))
    sink.save("issues.json", [i.model_dump() for i in issues])
    buf = io.BytesIO()
    np.savez_compressed(buf, index=info["index"], labels=info["labels"].astype(str))
    sink.save("scene.points.npz", buf.getvalue())

    match_summary = None
    if plant_graph is not None:
        from ..match.matcher import match
        from ..match.review import build_page
        t = time.time()
        rep = match(g, plant_graph)
        sink.save("match.json", rep)
        with tempfile.TemporaryDirectory() as d:
            sink.save("review.html", build_page(rep, g, plant_graph, Path(d) / "review.html").read_bytes())
        match_summary = rep["summary"]
        seconds["match"] = round(time.time() - t)

    counts = {c: sum(n.category == c for n in g.nodes)
              for c in ("equipment", "valve", "instrument", "fitting", "tee", "pipe", "end")}
    return {"points": n_points, "working_points": int(len(info["index"])), "counts": counts,
            "tags": sorted(n.tag for n in g.nodes if n.tag), "issues": summary(issues), "match": match_summary,
            "usage": usage, "usd": usd, "model_id": model_id if classify else None,
            "seconds": {**seconds, "total": round(time.time() - t0)}}


def load_graph(raw):
    """Graph from JSON bytes or str."""
    return Graph.model_validate_json(raw)
