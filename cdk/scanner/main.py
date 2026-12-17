"""AgentCore Runtime entrypoint: process one 3D scan (scene graph -> match against a P&ID).

Invoked by the DispatchScan Lambda once per scan, with a Step Functions task token. The entrypoint
returns {"status": "accepted"} at once and works in a background thread; the session heartbeats the
task token and resumes the state machine with SendTaskSuccess / SendTaskFailure when done.

A scan is one session (unlike a drawing, whose sheets each get their own): segmentation holds the
whole cloud in memory, so splitting it would mean splitting the plant.

Payload:
  {"scanBucket": "...", "scanKey": "scans/area-7.laz", "fileName": "<optional; the name, with its extension,
   when the key has none, as in SDMA's content store>", "outputBucket": "...",
   "outputPrefix": "<exec>/scan/", "scanId": "area-7",
   "config": {"modelId": ..., "voxel": 0.01, "classify": true, "workers": 6,
              "plantGraph": "s3://bucket/key" | null,
              "photoFirst": {"enabled": false, "box": [xmin, ymin, zmin, xmax, ymax, zmax], ...}},
   "taskToken": "..."}
photoFirst (pidtwin.scan.job.PHOTO_FIRST) works one area of an E57 scan exported with its panoramas:
items and tags from the photos, pipes from the points. The point limit then applies to the area, not
the file - a whole-site export can hold far more points than one session segments.
Without taskToken the scan is processed synchronously and the summary returned (local testing only:
a long synchronous call blocks the ping endpoint).
"""
import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlparse

from bedrock_agentcore.runtime import BedrockAgentCoreApp

from pidtwin.digitize.artifacts import S3Sink
from pidtwin.scan.cloud import SUFFIXES, point_count
from pidtwin.scan.job import RAW_PER_WORKING, load_graph, process_scan
from pidtwin.solution import get_client

log = logging.getLogger("scanner")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))

app = BedrockAgentCoreApp()
s3 = get_client("s3")
sfn = get_client("stepfunctions")
HEARTBEAT_SECONDS = int(os.environ.get("HEARTBEAT_SECONDS", "60"))
ALLOWED_MODEL_IDS = set(json.loads(os.environ.get("ALLOWED_MODEL_IDS", "[]")))
OUTPUT_BUCKET = os.environ.get("OUTPUT_BUCKET")
# the input bucket, plus the SDMA content bucket when the connector is deployed
SOURCE_BUCKETS = set(json.loads(os.environ.get("SOURCE_BUCKETS") or "[]"))
MAX_BYTES = int(os.environ.get("MAX_SCAN_MB", "2048")) * 1024 ** 2
# points after thinning to the working voxel; the job also refuses more than 4x as many raw points
# (pidtwin.scan.job.RAW_PER_WORKING). 17.6M working points peaked at 3.6 GiB on a real scan, inside the
# session's 8 GB (the AgentCore default; CloudFormation does not expose resource configurations yet).
MAX_POINTS = int(os.environ.get("MAX_SCAN_POINTS", "20000000"))
# your own point segmentation model (scan.model): {"endpointName", "voxel", "timeoutMinutes"}, or {}
SCAN_MODEL = json.loads(os.environ.get("SCAN_MODEL") or "{}")


def _plant_graph(uri):
    """Load the plant graph a match runs against. PrepareScan resolved and checked the URI."""
    if not uri:
        return None
    u = urlparse(uri)
    if u.scheme != "s3" or (OUTPUT_BUCKET and u.netloc != OUTPUT_BUCKET):
        raise ValueError(f"config.plantGraph must be an s3:// URI in {OUTPUT_BUCKET}, got {uri!r}")
    return load_graph(s3.get_object(Bucket=u.netloc, Key=u.path.lstrip("/"))["Body"].read())


def _model(output_prefix):
    """The deployment's point segmentation model (scan.model), or None. Its request goes under
    model-io/<the scan's output prefix>, one per scan."""
    if not SCAN_MODEL.get("endpointName"):
        return None
    from pidtwin.scan.model import AsyncEndpoint
    return AsyncEndpoint(SCAN_MODEL["endpointName"], OUTPUT_BUCKET, f"model-io/{output_prefix}",
                         voxel=SCAN_MODEL.get("voxel", 0.03),
                         timeout_s=60 * SCAN_MODEL.get("timeoutMinutes", 60), s3=s3, logger=log.info)


def _sheet_image(uri):
    """A sheet image of the plant graph, embedded in review.html; only from the output bucket."""
    u = urlparse(uri)
    if u.scheme != "s3" or (OUTPUT_BUCKET and u.netloc != OUTPUT_BUCKET):
        return None
    try:
        return s3.get_object(Bucket=u.netloc, Key=u.path.lstrip("/"))["Body"].read()
    except Exception:  # a missing image only costs the page its crops
        log.warning("sheet image %s could not be read", uri, exc_info=True)
        return None


def process(payload):
    cfg = payload.get("config") or {}
    model_id = cfg.get("modelId")
    classify = bool(cfg.get("classify", True))
    if classify and model_id and ALLOWED_MODEL_IDS and model_id not in ALLOWED_MODEL_IDS:
        raise ValueError(f"model {model_id} is not in the allowed list {sorted(ALLOWED_MODEL_IDS)}")
    pf = cfg.get("photoFirst") or {}
    photo_first = bool(pf.get("enabled"))
    if photo_first:
        for k in ("boxModelId", "surveyModelId"):
            if pf.get(k) and ALLOWED_MODEL_IDS and pf[k] not in ALLOWED_MODEL_IDS:
                raise ValueError(f"photoFirst.{k} {pf[k]} is not in the allowed list {sorted(ALLOWED_MODEL_IDS)}")
    bucket, key = payload["scanBucket"], payload["scanKey"]
    out_bucket = payload.get("outputBucket") or OUTPUT_BUCKET
    if SOURCE_BUCKETS and bucket not in SOURCE_BUCKETS:
        raise ValueError(f"scan bucket {bucket} is not one of the pipeline's source buckets")
    if OUTPUT_BUCKET and out_bucket != OUTPUT_BUCKET:
        raise ValueError(f"output bucket {out_bucket} is not the pipeline's output bucket")
    suffix = Path(payload.get("fileName") or key).suffix.lower()
    if suffix not in SUFFIXES:
        raise ValueError(f"{payload.get('fileName') or key}: unsupported point cloud format {suffix!r}; use {', '.join(SUFFIXES)}")
    head = s3.head_object(Bucket=bucket, Key=key)
    if head["ContentLength"] > MAX_BYTES:
        raise ValueError(f"{key} is {head['ContentLength'] / 1024 ** 3:.1f} GiB; the limit is "
                         f"{MAX_BYTES / 1024 ** 3:.1f} GiB (raise scan.maxScanMb in cdk/config.json)")
    plant = _plant_graph(cfg.get("plantGraph"))
    # laspy and the E57 reader need a real file (seeks); the session filesystem is ephemeral
    with tempfile.TemporaryDirectory() as d:
        local = Path(d) / f"scan{suffix}"
        s3.download_file(bucket, key, str(local))
        n = point_count(local)
        # a cheap first guard on the file's raw points; the job checks the thinned cloud (or the
        # photo-first area) itself
        if n and n > MAX_POINTS * RAW_PER_WORKING and not (photo_first and suffix == ".e57"):
            raise ValueError(f"{key} has {n:,} points to read; this session handles about "
                             f"{MAX_POINTS * RAW_PER_WORKING:,}. Split the scan by area, or raise "
                             "scan.maxScanPoints once the session has more memory.")
        log.info("scan %s: %.1f MiB, %s points, model %s, plant graph %s", payload.get("scanId"),
                 head["ContentLength"] / 1024 ** 2, f"{n:,}" if n else "unknown", model_id,
                 cfg.get("plantGraph") or "none")
        result = process_scan(local, S3Sink(out_bucket, payload["outputPrefix"], s3), model_id=model_id,
                              plant_graph=plant, voxel=cfg.get("voxel", 0.01), classify=classify,
                              workers=cfg.get("workers", 6), photo_first=pf if photo_first else None,
                              max_points=MAX_POINTS, load_image=_sheet_image, epsg=cfg.get("epsg"),
                              name=payload.get("fileName") or Path(key).name, model=_model(payload["outputPrefix"]),
                              items=cfg.get("items"), logger=log.info)
    # matched and plantGraph are always set, so the SDMA connector can map them (match is null without a plant
    # graph); "none", not "": SDMA 1.7.0 drops empty attribute values on the next save, then rejects that version
    return {**result, "status": "SUCCEEDED", "scanId": payload.get("scanId"),
            "outputPrefix": payload["outputPrefix"], "scanKey": key,
            "plantGraph": cfg.get("plantGraph") or "none", "matched": (result.get("match") or {}).get("matched", 0)}


def _heartbeat(token, stop):
    while not stop.wait(HEARTBEAT_SECONDS):
        try:
            sfn.send_task_heartbeat(taskToken=token)
        except (sfn.exceptions.TaskTimedOut, sfn.exceptions.InvalidToken, sfn.exceptions.TaskDoesNotExist):
            log.warning("task token no longer valid (execution timed out or stopped)")
            return


def _background(payload, task_id):
    token, stop = payload["taskToken"], threading.Event()
    threading.Thread(target=_heartbeat, args=(token, stop), daemon=True).start()
    try:
        result = process(payload)
        sfn.send_task_success(taskToken=token, output=json.dumps(result, default=str))
    except Exception as e:  # report every failure to the state machine; it decides whether to retry
        log.exception("scan %s failed", payload.get("scanId"))
        try:
            sfn.send_task_failure(taskToken=token, error=type(e).__name__[:256], cause=str(e)[:32_000])
        except Exception:
            log.exception("could not report the failure to Step Functions")
    finally:
        stop.set()
        app.complete_async_task(task_id)


@app.entrypoint
def invoke(payload):
    if not payload.get("taskToken"):
        return process(payload)
    task_id = app.add_async_task("process_scan", {"scanId": payload.get("scanId")})
    threading.Thread(target=_background, args=(payload, task_id), daemon=True).start()
    return {"status": "accepted", "scanId": payload.get("scanId")}


if __name__ == "__main__":
    app.run()
