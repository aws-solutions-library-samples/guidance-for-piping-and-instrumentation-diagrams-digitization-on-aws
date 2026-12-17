"""Classify segmented scene components with a Bedrock model: valve type, DEXPI class, tag text.

For every equipment, valve, instrument and fitting in the scene graph, three orthographic views
(top, front, side) of the component in its context are rendered and sent to a model in one
Converse call. The model returns a specific type (e.g. "gate valve"), a DEXPI 1.3 class
(e.g. "GateValve") and any readable tag text from a plate or stencil. The answers are written
back onto each Node so matching can anchor on the tags without --read-tags on the CLI.

Usage:
  pidtwin classify scene.graph.json scene.points.npz scan.laz \\
      [--model opus|sol|astra|terra|sonnet] [--workers 6]
"""
import concurrent.futures as cf
import io
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from botocore.config import Config
from PIL import Image

from ..graph.schema import Graph
from ..solution import get_client, solution_config
from .cloud import read_cloud
from .render import render

REGION = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
MODELS = {
    "opus": "global.anthropic.claude-opus-5-5",
    "sonnet": "us.anthropic.claude-sonnet-5-5",
    "sol": "us.openai.gpt-6.1-sol",
    "terra": "us.openai.gpt-6.1-terra",
    "astra": "us.openai.gpt-6-astra",
}
DEFAULT_MODEL = "sonnet"

CATEGORY_HINT = {
    "equipment": "A tank, pressure vessel, pump, heat exchanger, compressor, column or similar unit.",
    "valve": "A valve body. Kinds: gate, globe, ball, butterfly, check, control (globe body with an "
             "actuator yoke on top), safety / relief (block body with an angled discharge), plug.",
    "instrument": "A sensor or local indicator: a pressure/flow/level/temperature transmitter (small "
                  "box, sometimes with a gauge head), a local gauge (dial face), or a level gauge "
                  "(vertical column between two taps on a vessel).",
    "fitting": "A flange pair, a bolted flange joint on a run, a blind flange, a reducer, or an "
               "instrument tap (short branch off a pipe).",
}
EXAMPLES = """Common DEXPI classes for this task:
- equipment: Tank, Vessel, PressureVessel, CentrifugalPump, ReciprocatingPump, HeatExchanger,
  ShellAndTubeHeatExchanger, Column, Compressor, Mixer.
- valve: GateValve, GlobeValve, BallValve, ButterflyValve, CheckValve, OperatedValve (control
  valve with an actuator), SafetyValveOrFitting, PlugValve.
- instrument: ProcessInstrumentationFunction (any transmitter, indicator or controller sensor).
- fitting: Flange, BlindFlange, Reducer, Tee.
Prefix with "Custom" only when nothing above fits."""

PROMPT = """You are classifying a physical item seen in a 3D laser scan of a process plant. Each
image is an orthographic view of the item (coloured points) in its surroundings (lighter points).
Views: top (looking down), front (looking north, +z up) and side (looking east, +z up).

Segmentation already decided it is a __CATEGORY__. __HINT__

__EXAMPLES__

Return ONLY a JSON object, no prose:
{"type": str,         // short specific kind, e.g. "gate valve", "centrifugal pump",
                     // "pressure transmitter", "level gauge", "shell and tube exchanger",
                     // "flange", "instrument tap". Lower case.
 "dexpi_class": str,  // one of the DEXPI 1.3 class names above (or "Custom..." if none fits).
 "tag": str|null}     // tag text clearly readable on a plate or stencil, e.g. "HV-101",
                     // "V-101", "T-101"; null if nothing is readable. Do not guess."""

BOTO_CONFIG = solution_config(Config(read_timeout=600, retries={"max_attempts": 6, "mode": "adaptive"}))

# padding (m) around a component's bounding box when rendering; small items get a wider context
PAD = {"equipment": 1.0, "valve": 0.6, "instrument": 0.4, "fitting": 0.4}
VIEWS = ("top", "front", "left")
MIN_POINTS = 30  # skip components with fewer scan points than this


def render_views(P, rgb, keep, px_per_m=800, max_px=1200, pad=0.5):
    """Three orthographic views of the points in `keep` within a pad-metre context box around them.
    Context points are faded (highlight=True paints keep in red, False fades the rest)."""
    comp = P[keep]
    if not len(comp):
        return []
    lo, hi = comp.min(0) - pad, comp.max(0) + pad
    box = np.all((P >= lo) & (P <= hi), 1)
    return [render(P[box], rgb[box], v, px_per_m=px_per_m, max_px=max_px, splat=1, highlight=keep[box])[0]
            for v in VIEWS]


def image_block(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    data = buf.getvalue()
    if len(data) > 3_500_000:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=92)
        data = buf.getvalue()
        return {"image": {"format": "jpeg", "source": {"bytes": data}}}
    return {"image": {"format": "png", "source": {"bytes": data}}}


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def classify_one(brt, model_id, images, category):
    prompt = (PROMPT.replace("__CATEGORY__", category)
                    .replace("__HINT__", CATEGORY_HINT.get(category, ""))
                    .replace("__EXAMPLES__", EXAMPLES))
    content = [*(image_block(i) for i in images), {"text": prompt}]
    r = brt.converse(modelId=model_id, messages=[{"role": "user", "content": content}],
                     inferenceConfig={"maxTokens": 1024})
    text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
    return parse_json(text), text, r.get("usage", {})


def classify(graph, labels, P, rgb, model_id, workers=6, logger=print):
    """Fill in type, dexpi_class and tag on every classifiable node; returns per-node result info."""
    brt = get_client("bedrock-runtime", BOTO_CONFIG, region_name=REGION)
    by_id = graph.by_id()
    targets = [n for n in graph.nodes if n.category in CATEGORY_HINT]
    results = {}

    def work(n):
        keep = labels == n.id
        if keep.sum() < MIN_POINTS:
            return n.id, {"skipped": "too few points", "points": int(keep.sum())}
        pad = PAD.get(n.category, 0.4)
        views = render_views(P, rgb, keep, pad=pad)
        if not views:
            return n.id, {"skipped": "no views"}
        t = time.time()
        try:
            data, text, usage = classify_one(brt, model_id, views, n.category)
        except Exception as e:  # noqa: BLE001  (surface the error per node, keep going)
            return n.id, {"error": str(e)}
        return n.id, {"data": data, "usage": usage, "secs": round(time.time() - t, 1), "text": text}

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for nid, info in ex.map(work, targets):
            results[nid] = info
            n = by_id[nid]
            data = info.get("data") or {}
            if data.get("type"):
                n.type = data["type"]
            if data.get("dexpi_class"):
                n.dexpi_class = data["dexpi_class"]
            if data.get("tag"):
                n.tag = data["tag"]
            logger(f"  {nid:4s} {n.category:10s} -> type={n.type!r} dexpi={n.dexpi_class!r} tag={n.tag!r}"
                   + (f"  ({info['secs']}s)" if "secs" in info else "")
                   + (f"  SKIPPED: {info['skipped']}" if "skipped" in info else "")
                   + (f"  ERROR: {info['error']}" if "error" in info else ""))
    return results


def _cost(model_id, usage):
    from ..digitize.pipeline import PRICES, USAGE_KEYS
    p = PRICES.get(model_id)
    return None if not p else sum(usage.get(k, 0) * rate for k, rate in zip(USAGE_KEYS, p)) / 1e6


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("points", help="working points and per-point node ids (.npz from pidtwin segment --points)")
    ap.add_argument("cloud", help="original point cloud (same the scene was segmented from)")
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("-o", "--output", help="output graph (default: overwrite the input)")
    a = ap.parse_args(argv)

    g = Graph.load(a.scene)
    info = np.load(a.points, allow_pickle=True)
    cloud = read_cloud(a.cloud)
    idx = info["index"]
    P, rgb = cloud["xyz"][idx], cloud.get("rgb", np.full((len(cloud["xyz"]), 3), 200, np.uint8))[idx]
    labels = info["labels"]
    t = time.time()
    results = classify(g, labels, P, rgb, model_id=MODELS[a.model], workers=a.workers)
    g.save(a.output or a.scene)
    tagged = sum(1 for r in results.values() if (r.get("data") or {}).get("tag"))
    usage = {k: sum((r.get("usage") or {}).get(k, 0) for r in results.values())
             for k in ("inputTokens", "outputTokens", "cacheWriteInputTokens", "cacheReadInputTokens")}
    cost = _cost(MODELS[a.model], usage)
    print(f"\n{len(results)} components in {time.time() - t:.0f}s, {tagged} tags read; "
          + (f"${cost:.4f}" if cost is not None else "cost unknown"))


if __name__ == "__main__":
    main()
