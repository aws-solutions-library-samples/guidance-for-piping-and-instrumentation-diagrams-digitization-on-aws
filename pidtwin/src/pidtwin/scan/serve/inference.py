"""Inference for a Point Transformer V3 segmentation model (Pointcept, MIT), keeping the
request/response contract of pidtwin.scan.model: model_fn, input_fn, predict_fn and output_fn, which
serve_app.py's Ray Serve application calls. Runs inside the endpoint's Ray Serve image from
model.tar.gz (pidtwin.scan.serve.package): model.pth, model.json, config.yaml, and code/ with this
file, serve_app.py, requirements.txt, the torch_scatter and torch_cluster stand-ins and a Pointcept
snapshot. It imports nothing from pidtwin.

model.json: {"model": <Pointcept model config>, "classes": [...], "grid": 0.03,
             "tile": 12.0, "margin": 1.0, "rotations": 4, "normals": "canonical"}
"normals": "canonical" (pidtwin.scan.train's models) fixes each normal's sign by its direction, as the
model learned them (pidtwin.scan.model.canonical_normals); without it, normals are used as sent.

The transforms follow the training pipeline's test transforms (pidtwin.scan.train): centre the tile in x
and y with its lowest point at z = 0, sample the grid, colour / 255, features coord, colour, normal;
logits are averaged over rotations about z. A scan is predicted in tiles of tile metres with margin
metres of context around each, so memory stays bounded whatever the scan's size.
"""
import io
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "Pointcept"))


def model_fn(model_dir):
    from pointcept.models.builder import build_model
    import pointcept.models.default  # noqa: F401 (registers DefaultSegmentorV2)
    import pointcept.models.point_transformer_v3.point_transformer_v3m2_sonata  # noqa: F401 (registers PT-v3m2)
    cfg = json.load(open(os.path.join(model_dir, "model.json")))
    model = build_model(cfg["model"])
    # tensors and plain values only, so a checkpoint cannot run code; Pointcept also saves its best
    # metric as a numpy scalar, so those types are allowed too
    try:
        from numpy._core.multiarray import scalar
    except ImportError:                                   # numpy < 2
        from numpy.core.multiarray import scalar
    torch.serialization.add_safe_globals(
        [np.dtype, scalar] + [type(np.dtype(t)) for t in (np.float64, np.float32, np.int64, np.int32)])
    ckpt = torch.load(os.path.join(model_dir, "model.pth"), map_location="cpu", weights_only=True)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return {"model": model.to(device).eval(), "cfg": cfg, "device": device}


def input_fn(body, content_type):
    if content_type not in ("application/x-npz", "application/octet-stream"):
        raise ValueError(f"send application/x-npz, not {content_type}")
    z = np.load(io.BytesIO(body), allow_pickle=False)
    if "xyz" not in z.files or "normal" not in z.files:
        raise ValueError("the request needs xyz and normal (pidtwin.scan.model.request)")
    return {k: z[k] for k in z.files}


def _rotate_z(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return v @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], v.dtype)


def _logits(m, xyz, rgb, normal):
    """Class scores for every point of one tile, from one point per grid cell."""
    cfg, grid = m["cfg"], m["cfg"]["grid"]
    coord = xyz - [(xyz[:, 0].min() + xyz[:, 0].max()) / 2, (xyz[:, 1].min() + xyz[:, 1].max()) / 2, xyz[:, 2].min()]
    key = np.floor(coord / grid).astype(np.int64)
    key -= key.min(0)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    c, n, col = coord[first], normal[first], rgb[first] / 255.0
    total = None
    for k in range(cfg.get("rotations", 4)):
        a = k * np.pi / 2
        cr, nr = _rotate_z(c, a), _rotate_z(n, a)
        cr = cr - [(cr[:, 0].min() + cr[:, 0].max()) / 2, (cr[:, 1].min() + cr[:, 1].max()) / 2, 0]
        gc = np.floor((cr - cr.min(0)) / grid).astype(np.int64)
        feat = np.concatenate([cr, col, nr], 1).astype(np.float32)
        batch = {"coord": torch.from_numpy(cr.astype(np.float32)), "grid_coord": torch.from_numpy(gc),
                 "feat": torch.from_numpy(feat), "offset": torch.tensor([len(cr)])}
        batch = {key_: v.to(m["device"]) for key_, v in batch.items()}
        with torch.no_grad(), torch.autocast(m["device"], enabled=m["device"] == "cuda"):
            p = torch.softmax(m["model"](batch)["seg_logits"].float(), -1).cpu().numpy()
        total = p if total is None else total + p
    return total[inverse]


def canonical_normals(n):
    """The same rule as pidtwin.scan.model.canonical_normals (this file runs without pidtwin)."""
    n = n.copy()
    flip = np.where(np.abs(n[:, 2]) > 0.1, n[:, 2] < 0, np.where(np.abs(n[:, 0]) > 0.1, n[:, 0] < 0, n[:, 1] < 0))
    n[flip] *= -1
    return n


def predict_fn(data, m):
    cfg = m["cfg"]
    xyz = data["xyz"].astype(np.float64)
    normal = data["normal"].astype(np.float64)
    if cfg.get("normals") == "canonical":
        normal = canonical_normals(normal)
    rgb = data["rgb"].astype(np.float64) if "rgb" in data else np.full((len(xyz), 3), 128.0)
    tile, margin = cfg.get("tile", 12.0), cfg.get("margin", 1.0)
    label = np.full(len(xyz), -1, np.int16)
    lo = xyz[:, :2].min(0)
    cell = np.floor((xyz[:, :2] - lo) / tile).astype(np.int64)
    for cx, cy in np.unique(cell, axis=0):
        core = (cell[:, 0] == cx) & (cell[:, 1] == cy)
        t0 = lo + np.array([cx, cy]) * tile
        ctx = np.all((xyz[:, :2] >= t0 - margin) & (xyz[:, :2] < t0 + tile + margin), axis=1)
        idx = np.flatnonzero(ctx)
        scores = _logits(m, xyz[idx], rgb[idx], normal[idx])
        keep = core[idx]
        label[idx[keep]] = scores[keep].argmax(1)
    return {"label": label, "classes": np.array(cfg["classes"])}


def output_fn(prediction, accept):
    buf = io.BytesIO()
    np.savez_compressed(buf, label=prediction["label"], classes=prediction["classes"])
    return buf.getvalue()
