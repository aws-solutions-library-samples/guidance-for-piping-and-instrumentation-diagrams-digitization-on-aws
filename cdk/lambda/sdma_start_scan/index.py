"""SdmaStartScan: the SDMA scan connector's way into the scan-matching workflow.

The scan counterpart of SdmaStart (cdk/lambda/sdma_start). A scan is one execution and one agent
session, so one connector covers it: the lambdaInvoke step calls this function, which starts an
execution named after the connector invocation, and the wait step picks the results up under
s3://<output bucket>/<runId>/ (docs/SDMA_CONNECTOR.md#scan-connector). The scan is read in place from
SDMA's content store.

Event (the connector's field mappings):
  {"runId": "<parameters.connectorInvocationId>", "s3Uri": "<file.s3Uri>", "path": "<file.path>",
   "modelId": "", "plantGraph": "", "photoFirstBox": "", "epsg": "", "items": ""}   (empty = deployment default)
plantGraph: "latest", a digitization run (for SDMA drawings, the P&ID connector's invocation id), an
s3:// URI in the output bucket, or "none". Empty means none here, not the deployment default: in SDMA
the pair connector (cdk/lambda/sdma_pair) matches the scan to the P&ID in the same asset.
photoFirstBox: "xmin,ymin,zmin,xmax,ymax,zmax" in the scan's site metres turns on photo-first for that
area of an E57 scan with panoramas.
epsg: EPSG code of the scan's coordinates when the file declares none, for findings.geojson.
items: whose items the scene graph takes: pipeline, model or both (pidtwin.scan.model).
"""
import json
import logging
import os
import re
from pathlib import PurePosixPath

import boto3
from botocore.config import Config

log = logging.getLogger()
log.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

# bundled without pidtwin, like SdmaStart (pidtwin/src/pidtwin/solution.py explains the token)
sfn = boto3.client("stepfunctions", config=Config(user_agent_extra=os.environ.get("USER_AGENT_STRING", "")))
STATE_MACHINE_ARN = os.environ["STATE_MACHINE_ARN"]
CONTENT_BUCKET = os.environ["CONTENT_BUCKET"]
OUTPUT_BUCKET = os.environ["OUTPUT_BUCKET"]
EXTENSIONS = {".las", ".laz", ".ply", ".e57"}  # pidtwin.scan.SUFFIXES
RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")  # also a valid execution name


def run_config(event):
    """Per-run overrides from the trigger's parameters; PrepareScan validates them."""
    cfg = {}
    if event.get("modelId"):
        cfg["modelId"] = event["modelId"]
    pg = event.get("plantGraph") or "none"
    cfg["plantGraph"] = None if pg.lower() == "none" else pg
    if event.get("photoFirstBox"):
        try:
            box = [float(v) for v in event["photoFirstBox"].split(",")]
        except ValueError:
            box = None
        if not box or len(box) != 6:
            raise ValueError(f"photoFirstBox {event['photoFirstBox']!r} must be six numbers: "
                             "xmin,ymin,zmin,xmax,ymax,zmax")
        cfg["photoFirst"] = {"enabled": True, "box": box}
    if event.get("epsg"):
        code = str(event["epsg"]).strip().upper().removeprefix("EPSG:")
        if not code.isdigit():
            raise ValueError(f"epsg {event['epsg']!r} must be an EPSG code, such as 32615")
        cfg["epsg"] = int(code)
    if event.get("items"):
        cfg["items"] = event["items"].strip().lower()   # PrepareScan checks it against the deployment
    return cfg


def lambda_handler(event, context):
    run_id = event.get("runId") or ""
    if not RUN_ID.match(run_id):
        raise ValueError(f"runId {run_id!r} must be 1-80 letters, digits, '-' or '_'")
    m = re.match(r"^s3://([^/]+)/(.+)$", event.get("s3Uri") or "")
    if not m or m.group(1) != CONTENT_BUCKET:
        raise ValueError(f"s3Uri {event.get('s3Uri')!r} is not in the SDMA content bucket {CONTENT_BUCKET}")
    name = PurePosixPath(event.get("path") or "").name
    if PurePosixPath(name).suffix.lower() not in EXTENSIONS:
        raise ValueError(f"{name!r} is not a point cloud (LAS, LAZ, PLY or E57)")

    execution_input = {"bucket": m.group(1), "key": m.group(2), "fileName": name, "config": run_config(event)}
    # same name and input: Step Functions returns the existing execution, so a retried step starts nothing new
    resp = sfn.start_execution(stateMachineArn=STATE_MACHINE_ARN, name=run_id, input=json.dumps(execution_input))
    log.info("%s (%s) -> %s", name, m.group(2), resp["executionArn"])
    return {"executionArn": resp["executionArn"], "outputPrefix": f"s3://{OUTPUT_BUCKET}/{run_id}/"}
