"""PrepareScan: first state of the scan-matching workflow.

Checks the uploaded point cloud, merges the per-execution config over the deployment defaults, and
resolves which plant graph the scan is matched against. The scan itself is not copied or opened
here: it can be gigabytes, and the agent session reads it straight from the input bucket.

Event (manual StartExecution, the S3 upload rule, or the SDMA connector):
  {"bucket": "<input bucket>", "key": "scans/area-7.laz", "config": {...optional overrides...},
   "fileName": "<optional; names the file when the key has no extension, as in SDMA's content store>",
   "executionName": "<from the state machine context>"}

config.plantGraph picks the P&ID side:
  "s3://bucket/key"  an explicit plant graph (must be in the output bucket)
  "<execution name>" a digitization run in the output bucket: <name>/plant.graph.json
  "latest"           the most recent plant.graph.json in the output bucket
  null               segment and classify only, no matching

config.photoFirst.enabled works one area of an E57 scan with panoramas from its photos; it needs
config.photoFirst.box, [xmin, ymin, zmin, xmax, ymax, zmax] in the scan's site metres.

config.epsg names the EPSG code of a scan that declares none, for findings.geojson (null: no findings
for such a scan). config.items picks whose items the scene graph takes (pidtwin.scan.model).
"""
import copy
import json
import logging
import os
from pathlib import Path
from urllib.parse import unquote_plus, urlparse

from botocore.exceptions import ClientError

from pidtwin.scan import SUFFIXES  # not pidtwin.scan.cloud: this bundle has no numpy
from pidtwin.solution import get_client

log = logging.getLogger()
log.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

s3 = get_client("s3")
INPUT_BUCKET = os.environ["INPUT_BUCKET"]
OUTPUT_BUCKET = os.environ["OUTPUT_BUCKET"]
SOURCE_BUCKETS = json.loads(os.environ.get("SOURCE_BUCKETS") or "[]") or [INPUT_BUCKET]
DEFAULT_CONFIG = json.loads(os.environ["DEFAULT_CONFIG"])
ALLOWED_MODEL_IDS = json.loads(os.environ["ALLOWED_MODEL_IDS"])
MODEL_ENDPOINT = os.environ.get("SCAN_MODEL_ENDPOINT", "")  # scan.model.endpointName, or none
MAX_INPUT_BYTES = int(os.environ.get("MAX_SCAN_MB", "4096")) * 1024 * 1024


class InputError(Exception):
    """Bad input or config: the workflow fails without retrying."""


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def check_config(cfg):
    if cfg.get("classify"):
        if cfg.get("modelId") not in ALLOWED_MODEL_IDS:
            raise InputError(f"modelId {cfg.get('modelId')!r} is not allowed; choose one of {ALLOWED_MODEL_IDS} "
                             "(the list is set by digitization.allowedModelIds in cdk/config.json)")
    elif not isinstance(cfg.get("classify"), bool):
        raise InputError("classify must be true or false")
    voxel = cfg.get("voxel")
    if not isinstance(voxel, (int, float)) or not 0.002 <= voxel <= 0.2:
        raise InputError("voxel must be a number of metres from 0.002 to 0.2")
    workers = cfg.get("workers")
    if not isinstance(workers, int) or not 1 <= workers <= 16:
        raise InputError("workers must be an integer from 1 to 16")
    pf = cfg.get("photoFirst") or {}
    if pf.get("enabled"):
        check_photo_first(pf)
    items = cfg.get("items")
    if items not in (None, "pipeline", "model", "both"):
        raise InputError('items must be null, "pipeline", "model" or "both"')
    if items in ("model", "both") and not MODEL_ENDPOINT:
        raise InputError(f'items "{items}" needs a point segmentation model: set scan.model.endpointName')
    epsg = cfg.get("epsg")
    if epsg is not None and (isinstance(epsg, bool) or not isinstance(epsg, int) or not 0 < epsg < 1_000_000):
        raise InputError("epsg must be null or an EPSG code, such as 32615")
    return cfg


def check_photo_first(pf):
    box = pf.get("box")
    if (not isinstance(box, list) or len(box) != 6 or not all(isinstance(v, (int, float)) for v in box)
            or any(box[i + 3] <= box[i] for i in range(3))):
        raise InputError("photoFirst.box must be [xmin, ymin, zmin, xmax, ymax, zmax] in site metres, "
                         "each max above its min")
    for k in ("boxModelId", "surveyModelId"):
        if pf.get(k) not in ALLOWED_MODEL_IDS:
            raise InputError(f"photoFirst.{k} {pf.get(k)!r} is not allowed; choose one of {ALLOWED_MODEL_IDS}")
    n = pf.get("surveyPanoramas")
    if not isinstance(n, int) or not 1 <= n <= 100:
        raise InputError("photoFirst.surveyPanoramas must be an integer from 1 to 100")


def head(bucket, key):
    """S3 event keys can arrive URL-encoded; try the key as given, then decoded."""
    for k in dict.fromkeys([key, unquote_plus(key)]):
        try:
            return k, s3.head_object(Bucket=bucket, Key=k)
        except ClientError as e:
            if e.response["Error"]["Code"] not in ("404", "NoSuchKey", "NotFound"):
                raise
    raise InputError(f"s3://{bucket}/{key} not found")


def latest_plant_graph():
    """The most recently modified <execution>/plant.graph.json in the output bucket."""
    best = None
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=OUTPUT_BUCKET):
        for o in page.get("Contents") or []:
            if o["Key"].endswith("plant.graph.json") and (best is None or o["LastModified"] > best["LastModified"]):
                best = o
    if best is None:
        raise InputError(f"no plant.graph.json in s3://{OUTPUT_BUCKET}: digitize the P&IDs first, "
                         "or set config.plantGraph to null to segment the scan only")
    return f"s3://{OUTPUT_BUCKET}/{best['Key']}"


def resolve_plant_graph(value):
    if value in (None, "", "none"):
        return None
    if value == "latest":
        return latest_plant_graph()
    uri = value if value.startswith("s3://") else f"s3://{OUTPUT_BUCKET}/{value.strip('/')}/plant.graph.json"
    u = urlparse(uri)
    if u.netloc != OUTPUT_BUCKET:
        raise InputError(f"config.plantGraph must name an object in the output bucket {OUTPUT_BUCKET}")
    try:
        s3.head_object(Bucket=u.netloc, Key=u.path.lstrip("/"))
    except ClientError as e:
        raise InputError(f"{uri} not found: digitize the P&IDs first, or use \"latest\"") from e
    return uri


def scan_id(stem):
    import re
    return re.sub(r"[^A-Za-z0-9._-]", "_", stem)[:80] or "scan"


def lambda_handler(event, context):
    bucket = event.get("bucket") or INPUT_BUCKET
    if bucket not in SOURCE_BUCKETS:
        raise InputError(f"scans must be uploaded to the input bucket {INPUT_BUCKET}")
    key, meta = head(bucket, event["key"])
    name = Path(event.get("fileName") or key).name
    ext = Path(name).suffix.lower()
    if ext not in SUFFIXES:
        raise InputError(f"unsupported file type {ext!r}; use one of {sorted(SUFFIXES)}")
    if meta["ContentLength"] > MAX_INPUT_BYTES:
        raise InputError(f"scan is {meta['ContentLength'] / 2**30:.1f} GiB; the limit is "
                         f"{MAX_INPUT_BYTES / 2**30:.1f} GiB (raise scan.maxScanMb in cdk/config.json)")
    cfg = check_config(merge(DEFAULT_CONFIG, event.get("config")))
    cfg["plantGraph"] = resolve_plant_graph(cfg.get("plantGraph"))
    prefix = f"{event['executionName']}/"
    sid = scan_id(Path(name).stem)

    log.info("s3://%s/%s (%.1f MiB) -> %s, model %s, plant graph %s", bucket, key,
             meta["ContentLength"] / 2 ** 20, prefix, cfg["modelId"] if cfg["classify"] else "no classify",
             cfg["plantGraph"] or "none")
    manifest = {"source": {"bucket": bucket, "key": key, "versionId": meta.get("VersionId"),
                           "bytes": meta["ContentLength"],
                           **({"fileName": name} if event.get("fileName") else {})},
                "config": cfg,
                # fileName carries the extension the agent reads the cloud by: SDMA's keys have none
                "scan": {"scanId": sid, "scanBucket": bucket, "scanKey": key, "fileName": name,
                         "outputPrefix": f"{prefix}scan/"}}
    s3.put_object(Bucket=OUTPUT_BUCKET, Key=f"{prefix}input.json", Body=json.dumps(manifest, indent=2),
                  ContentType="application/json")
    return {"bucket": OUTPUT_BUCKET, "prefix": prefix, **manifest}
