"""SdmaPair: match an asset's scan to its P&ID once both graphs are there.

The pair connector (cdk/sdma/pair.template.json) runs on each plant.graph.json (from the P&ID
connector) and scene.graph.json (from the scan connector) attached to an asset. SDMA cannot wait for
two connectors (docs/SDMA_STAGES.md, "No fan-in"), so this function keeps its own index: it records
the graph it was started for under sdma-pairs/<assetId>/, and matches only when the asset has both
kinds. Until then it returns status PENDING and the connector ingests nothing. Whichever graph is
attached last starts the match, so the match is never missed; when both arrive within seconds, both
runs may match, with the same result.

The newest graph of each kind wins: re-running either connector re-matches against the other's
latest graph. An asset holds one plant (one drawing, of any number of sheets) and one scan.

The connector also runs on a fixes.json uploaded to the asset (the decisions saved from review.html).
Its content is kept under sdma-pairs/<assetId>/fixes.json and applied to this and every later match
of the asset, and the new review page starts from it. A newer upload replaces it.

Event (the connector's field mappings):
  {"invocationId": "<parameters.connectorInvocationId>", "assetId": "<file.assetId>",
   "s3Uri": "<file.s3Uri of the graph or fixes>"}
Each match also writes scan-match-ready.json with its counts. Its upload starts the review alert
(cdk/sdma/pair-alert.template.json): SDMA 1.7.0 raises no event for a connector's metadata write, so
the alert cannot trigger on the metadata. Not *.review.json, which starts the P&ID review alert.

A match started by the scene graph also writes findings.geojson (pidtwin.scan.findings): the scan's
items and pipes with their match status, which the Spatial Data Portal's point cloud viewer draws over
the scan. The viewer reads findings from the files derived from the point cloud, so a match started by
the plant graph, attached next to the drawing, writes none; run the connector on demand on the
scene.graph.json to get them.

Returns matchPrefix (always: the connector's output reads it, and its filters match nothing until
there is something to attach), status (PENDING or MATCHED), the match counts and fixes (decisions applied).
"""
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from pidtwin.graph.schema import Graph
from pidtwin.match.matcher import match
from pidtwin.match.review import build_page
from pidtwin.scan.findings import geojson
from pidtwin.solution import get_client

log = logging.getLogger()
log.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

s3 = get_client("s3")
OUTPUT_BUCKET = os.environ["OUTPUT_BUCKET"]
CONTENT_BUCKET = os.environ["CONTENT_BUCKET"]
SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
KINDS = {"pid": "plant", "scene": "scene"}  # Graph.source -> index entry
FIX_KINDS = ("match", "forbid", "extra", "missing")  # pidtwin.match.matcher reads these
READY = "scan-match-ready.json"  # starts the review alert


def _get(bucket, key):
    return s3.get_object(Bucket=bucket, Key=key)["Body"].read()


def _sheet_image(uri):
    """A sheet image of the plant graph, embedded in the review page; only from the output bucket."""
    u = re.match(r"^s3://([^/]+)/(.+)$", uri)
    if not u or u.group(1) != OUTPUT_BUCKET:
        return None
    try:
        return _get(OUTPUT_BUCKET, u.group(2))
    except s3.exceptions.NoSuchKey:
        log.warning("sheet image %s not found; the review page shows no crop for it", uri)
        return None


def _entry(asset, kind):
    try:
        return json.loads(_get(OUTPUT_BUCKET, f"sdma-pairs/{asset}/{kind}.json"))
    except s3.exceptions.NoSuchKey:
        return None


def _put_json(key, doc):
    s3.put_object(Bucket=OUTPUT_BUCKET, Key=key, Body=json.dumps(doc, indent=2, default=str),
                  ContentType="application/json")


def check_fixes(doc):
    """fixes.json as review.html saves it: pairs for match and forbid, ids for extra and missing."""
    if not isinstance(doc, dict) or not doc or set(doc) - set(FIX_KINDS):
        raise ValueError(f"not a fixes.json: expected an object with {', '.join(FIX_KINDS)}")
    for k in FIX_KINDS:
        v = doc.get(k, [])
        pairs = k in ("match", "forbid")
        if not isinstance(v, list) or not all(
                (isinstance(x, list) and len(x) == 2 and all(isinstance(i, str) for i in x)) if pairs
                else isinstance(x, str) for x in v):
            raise ValueError(f"fixes.json {k} must be a list of " + ("[scene id, P&ID id] pairs" if pairs else "ids"))
    return {k: doc.get(k, []) for k in FIX_KINDS}


def _graph(entry):
    u = re.match(r"^s3://([^/]+)/(.+)$", entry["s3Uri"])
    return Graph.model_validate_json(_get(u.group(1), u.group(2)))


def lambda_handler(event, context):
    invocation, asset = event.get("invocationId") or "", event.get("assetId") or ""
    for name, v in (("invocationId", invocation), ("assetId", asset)):
        if not SAFE_ID.match(v):
            raise ValueError(f"{name} {v!r} must be 1-128 letters, digits, '-' or '_'")
    m = re.match(r"^s3://([^/]+)/(.+)$", event.get("s3Uri") or "")
    if not m or m.group(1) != CONTENT_BUCKET:
        raise ValueError(f"s3Uri {event.get('s3Uri')!r} is not in the SDMA content bucket {CONTENT_BUCKET}")
    raw = _get(m.group(1), m.group(2))
    doc = json.loads(raw)
    entry = {"s3Uri": event["s3Uri"], "invocationId": invocation,
             "recorded": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    graphs = {}
    if isinstance(doc, dict) and "nodes" in doc:
        graph = Graph.model_validate_json(raw)  # source is "pid" or "scene"
        kind = KINDS[graph.source]
        graphs[kind] = graph
        _put_json(f"sdma-pairs/{asset}/{kind}.json", entry)
    else:
        kind = "fixes"
        # the content itself, not a pointer: the uploaded file may be replaced or deleted
        _put_json(f"sdma-pairs/{asset}/fixes.json", {**entry, "fixes": check_fixes(doc)})

    prefix = f"sdma-pairs/{asset}/{invocation}/"
    out = {"matchPrefix": f"s3://{OUTPUT_BUCKET}/{prefix}", "matched": 0, "pidComponents": 0,
           "sceneComponents": 0, "pidNotObserved": 0, "sceneUnmatched": 0, "fixes": 0}
    entries = {k: entry if k == kind else _entry(asset, k) for k in ("plant", "scene", "fixes")}
    waiting = [k for k in ("plant", "scene") if entries[k] is None]
    if waiting:
        log.info("asset %s: %s recorded, waiting for the %s graph", asset, kind, " and ".join(waiting))
        return {**out, "status": "PENDING"}

    plant = graphs.get("plant") or _graph(entries["plant"])
    scene = graphs.get("scene") or _graph(entries["scene"])
    fixes = (entries["fixes"] or {}).get("fixes") or (check_fixes(doc) if kind == "fixes" else None)
    rep = match(scene, plant, fixes)
    rep["inputs"] = {"scene": entries["scene"]["s3Uri"], "plant": entries["plant"]["s3Uri"],
                     **({"fixes": entries["fixes"]["s3Uri"]} if fixes else {})}
    _put_json(f"{prefix}match.json", rep)
    with tempfile.TemporaryDirectory() as d:
        page = build_page(rep, scene, plant, Path(d) / "review.html", fixes, load_image=_sheet_image)
        s3.put_object(Bucket=OUTPUT_BUCKET, Key=f"{prefix}review.html", Body=page.read_bytes(),
                      ContentType="text/html")
    if kind == "scene":
        s3.put_object(Bucket=OUTPUT_BUCKET, Key=f"{prefix}findings.geojson", ContentType="application/geo+json",
                      Body=json.dumps(geojson(scene, rep)).encode())
    s = rep["summary"]
    n_fixes = sum(len(v) for v in (fixes or {}).values())
    _put_json(f"{prefix}{READY}", {"asset": asset, "matched": s["matched"], "pidComponents": s["pid_components"],
                                   "pidNotObserved": s["pid_not_observed"], "sceneUnmatched": s["scene_unmatched"],
                                   "ambiguous": s["ambiguous"], "fixes": n_fixes,
                                   "match": f"s3://{OUTPUT_BUCKET}/{prefix}match.json"})
    log.info("asset %s: matched %d of %d P&ID components, %d fixes", asset, s["matched"], s["pid_components"], n_fixes)
    return {**out, "status": "MATCHED", "matched": s["matched"], "pidComponents": s["pid_components"],
            "sceneComponents": s["scene_components"], "pidNotObserved": s["pid_not_observed"],
            "sceneUnmatched": s["scene_unmatched"], "fixes": n_fixes}
