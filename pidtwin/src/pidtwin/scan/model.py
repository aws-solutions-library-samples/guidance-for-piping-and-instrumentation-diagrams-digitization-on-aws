"""Bring your own point segmentation model (docs/SCAN_MODEL.md): the contract between the scan job and a
model that labels points, the items its labels make, and the SageMaker asynchronous endpoint that
serves one. The Guidance ships no weights; a model trained with pidtwin.scan.train, or any other that
keeps the contract, plugs in.

Contract, one request per scan (or per photo-first area):
  request   npz: xyz (N, 3) float32, metres in the scan's frame, one point per voxel of the model's
            size (scan.model.voxel); normal (N, 3) float32, the scan's own or estimated; rgb (N, 3)
            uint8 and intensity (N,) float32 in [0, 1] when the scan has them.
  response  npz: label (N,) integer, an index into classes, -1 for no class; classes (C,) str.

Class names in KIND become items (see GROUPING); the others, such as ground and structure, only
colour the classified copy (LAS_CODES). Items join the scene graph through photofirst.attach_items,
on pipes from the geometric fitting, and combine with the pipeline's own items per run (ITEMS_MODES).

  request(cloud) / read_response(raw)    the npz bodies
  items(xyz, label, classes)             connected pieces of each item class -> items for attach_items
  combine(own, model, mode)              the items a run keeps
  AsyncEndpoint(name, bucket, prefix)    a callable cloud -> (label, classes) over SageMaker async inference
"""
import io
import time

import numpy as np

# class name -> the photo-first item class attach_items takes (photofirst.KIND)
KIND = {"pump": "pump", "vessel": "vessel", "equipment": "vessel", "valve": "valve", "instrument": "instrument",
        "gauge": "gauge"}
# (link distance m, minimum points) grouping a class's points into pieces, at about 3 cm spacing
GROUPING = {"valve": (0.06, 15), "instrument": (0.06, 15), "gauge": (0.06, 15), "pump": (0.1, 150),
            "vessel": (0.1, 300), "equipment": (0.1, 300)}
# (merge reach m, minimum points) turning small-item pieces into items: a network splits one valve
# into its handwheel and body, about 0.35 m apart, and scatters specks on fittings
MERGE = {"valve": (0.4, 40), "instrument": (0.3, 40), "gauge": (0.3, 40)}
# metres between a model item and a pipeline item of the same kind that confirms it ("both")
CONFIRM = {"pump": 0.7, "vessel": 0.8, "valve": 0.3, "instrument": 0.3, "gauge": 0.3}
# LAS classes for model classes in the classified copy, beside findings.CLASS_CODES; unlisted ones
# take 71 upwards in the model's order
LAS_CODES = {"ground": 2, "structure": 70, "pipe": 64, "valve": 65, "instrument": 66, "gauge": 66, "pump": 67,
             "vessel": 67, "equipment": 67, "fitting": 68}
ITEMS_MODES = ("pipeline", "model", "both")


def canonical_normals(normal):
    """Normals with their sign fixed by direction alone: up where they tilt from the horizontal, else
    towards +x, else +y. A scanner's normals follow its own convention and estimated ones point
    either way; a model that learns on canonical normals sees neither difference. The endpoint
    handler (serve/inference.py) applies the same rule to a model whose model.json says
    "normals": "canonical", as pidtwin.scan.train's do."""
    n = np.asarray(normal, np.float32).copy()
    flip = np.where(np.abs(n[:, 2]) > 0.1, n[:, 2] < 0, np.where(np.abs(n[:, 0]) > 0.1, n[:, 0] < 0, n[:, 1] < 0))
    n[flip] *= -1
    return n


def request(cloud):
    """The request body for a Cloud already thinned to the model's voxel."""
    from .primitives import estimate_normals
    normal = cloud.normal if cloud.normal is not None else estimate_normals(cloud.xyz)
    body = {"xyz": np.asarray(cloud.xyz, np.float32), "normal": np.asarray(normal, np.float32)}
    if cloud.rgb is not None:
        body["rgb"] = np.asarray(cloud.rgb, np.uint8)
    if cloud.intensity is not None:
        body["intensity"] = np.asarray(cloud.intensity, np.float32)
    buf = io.BytesIO()
    np.savez_compressed(buf, **body)
    return buf.getvalue()


def read_response(raw, n):
    """(label, classes) from a response body for n request points; raises on a malformed one."""
    z = np.load(io.BytesIO(raw), allow_pickle=False)
    if "label" not in z.files or "classes" not in z.files:
        raise ValueError("the model's response needs label and classes")
    label, classes = z["label"].astype(np.int32), [str(c) for c in z["classes"]]
    if label.shape != (n,):
        raise ValueError(f"the model labelled {label.shape} points; the request had {n}")
    if len(label) and (label.min() < -1 or label.max() >= len(classes)):
        raise ValueError("the model's labels must be -1 or an index into its classes")
    return label, classes


def _groups(xyz, reach):
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    t = cKDTree(xyz)
    return connected_components(t.sparse_distance_matrix(t, reach, output_type="coo_matrix"), directed=False)


def items(xyz, label, classes):
    """Connected pieces of each item class (KIND), with small items' pieces merged (MERGE), as items for
    photofirst.attach_items: {"class", "position", "points", "size_m", "box_m", "index", "source"}.
    index holds the item's points (indices into xyz); box_m the corners of its own points, untrimmed,
    since a piece is connected by construction."""
    xyz = np.asarray(xyz, float)
    out = []
    for c, name in enumerate(classes):
        if name not in KIND:
            continue
        link, min_points = GROUPING.get(name, (0.1, 150))
        idx = np.flatnonzero(label == c)
        if len(idx) < min_points:
            continue
        n, comp = _groups(xyz[idx], link)
        pieces = [idx[comp == k] for k in range(n) if (comp == k).sum() >= min_points]
        if name in MERGE and len(pieces) > 1:
            reach, keep = MERGE[name]
            _, grp = _groups(np.array([xyz[p].mean(0) for p in pieces]), reach)
            pieces = [np.concatenate([p for p, g in zip(pieces, grp) if g == k]) for k in range(grp.max() + 1)]
            pieces = [p for p in pieces if len(p) >= keep]
        for p in pieces:
            pts = xyz[p]
            lo, hi = pts.min(0), pts.max(0)
            ext = hi - lo
            out.append({"class": KIND[name], "position": pts.mean(0).round(3).tolist(), "points": int(len(p)),
                        "size_m": [round(float(ext[:2].max()), 3), round(float(ext[2]), 3)],
                        "box_m": [lo.round(3).tolist(), hi.round(3).tolist()], "index": p,
                        "source": "model", "panoramas": 0, "sightings": 0})
    return out


def drop_non_pipes(graph, primitive_label, xyz, label, classes, min_share=0.3):
    """Fitted pipes the model does not see as pipe, removed from graph (in place): a cylinder stays a pipe
    only if the model labels at least min_share of its points "pipe". Cylinder fitting also fits round
    steel, pump motors and vessel nozzles, which the model knows better. A pipe's points are its
    primitive's (primitive_label, the fitter's label per point of xyz) between its two ends. Ends,
    tees and fittings left with no connection go too. Returns [(pipe id, the model's main class)].
    A model without a "pipe" class decides nothing here."""
    if "pipe" not in classes:
        return []
    pipe = classes.index("pipe")
    xyz = np.asarray(xyz, float)
    dropped = []
    for n in [n for n in graph.nodes if n.category == "pipe" and "primitive" in n.attrs and n.attrs.get("ends")]:
        idx = np.flatnonzero(np.asarray(primitive_label) == n.attrs["primitive"])
        a, b = (np.asarray(e, float) for e in n.attrs["ends"])
        length = float(np.linalg.norm(b - a))
        if not len(idx) or length <= 0:
            continue
        t = (xyz[idx] - a) @ ((b - a) / length)
        lab = np.asarray(label)[idx[(t >= -0.02) & (t <= length + 0.02)]]
        if len(lab) and np.mean(lab == pipe) < min_share:
            counts = np.bincount(lab[lab >= 0], minlength=len(classes)) if (lab >= 0).any() else None
            dropped.append((n.id, str(classes[int(counts.argmax())]) if counts is not None else "none"))
    gone = {d for d, _ in dropped}
    graph.edges = [e for e in graph.edges if e.src not in gone and e.dst not in gone]
    linked = {x for e in graph.edges for x in (e.src, e.dst)}
    graph.nodes = [n for n in graph.nodes if n.id not in gone
                   and not (n.category in ("end", "tee", "fitting") and n.id not in linked)]
    return dropped


def own_items(graph):
    """A scene graph's items (equipment, valves, instruments) in the item form combine takes."""
    cls = {"equipment": "vessel", "valve": "valve", "instrument": "instrument"}
    return [{"class": "pump" if n.category == "equipment" and "pump" in (n.type or "").lower() else cls[n.category],
             "position": list(n.position), "panoramas": n.attrs.get("panoramas", 0),
             "sightings": n.attrs.get("sightings", 0)}
            for n in graph.nodes if n.category in cls and n.position]


def combine(own, model, mode):
    """The items a run keeps: its own (the pipeline's), the model's, or both - the model's items that
    an own item of the same kind confirms, within CONFIRM. Pumps and vessels confirm each other, since
    the two methods may name the same machine differently."""
    if mode not in ITEMS_MODES:
        raise ValueError(f"items must be one of {', '.join(ITEMS_MODES)}, not {mode!r}")
    if mode == "pipeline":
        return own
    if mode == "model":
        return model
    kind = lambda c: "equipment" if c in ("pump", "vessel") else "instrument" if c == "gauge" else c
    out = []
    for it in model:
        same = [o for o in own if kind(o["class"]) == kind(it["class"])
                and np.linalg.norm(np.asarray(o["position"]) - it["position"]) <= CONFIRM[it["class"]]]
        if same:
            best = max(same, key=lambda o: o.get("panoramas", 0))
            out.append({**it, "source": "model+pipeline", "panoramas": best.get("panoramas", 0),
                        "sightings": best.get("sightings", 0)})
    return out


def las_codes(classes):
    """The LAS class of each model class, for the classified copy."""
    out, extra = [], 71
    for name in classes:
        if name in LAS_CODES:
            out.append(LAS_CODES[name])
        else:
            out.append(min(extra, 255))
            extra += 1
    return np.array(out, np.uint8)


class AsyncEndpoint:
    """A SageMaker asynchronous inference endpoint that keeps the contract, as a callable
    cloud -> (label, classes). The request goes to s3://bucket/<prefix>request.npz - give each scan its own
    prefix, or concurrent scans overwrite each other's requests - and the endpoint
    writes its response where its async config says; this polls that until it appears, the endpoint
    reports a failure, or timeout_s passes. An endpoint that scales to zero takes minutes to wake."""

    def __init__(self, name, bucket, prefix, voxel=0.03, timeout_s=3600, poll_s=15, sagemaker=None, s3=None,
                 logger=print):
        from ..solution import get_client
        self.name, self.bucket, self.prefix, self.voxel = name, bucket, prefix, voxel
        self.timeout_s, self.poll_s, self.log = timeout_s, poll_s, logger
        if sagemaker is None:
            # fail in a minute, not after many retries, when the endpoint cannot be reached (a VPC with
            # no SageMaker Runtime endpoint): the error says so, where a silent wait does not
            from botocore.config import Config
            sagemaker = get_client("sagemaker-runtime", Config(connect_timeout=10, read_timeout=60,
                                                               retries={"max_attempts": 3, "mode": "standard"}))
        self.sm = sagemaker
        self.s3 = s3 or get_client("s3")

    def _read(self, uri):
        bucket, key = uri.removeprefix("s3://").split("/", 1)
        try:
            return self.s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        except self.s3.exceptions.NoSuchKey:
            return None

    def __call__(self, cloud):
        key = f"{self.prefix}request.npz"
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=request(cloud), ContentType="application/x-npz")
        resp = self.sm.invoke_endpoint_async(EndpointName=self.name, InputLocation=f"s3://{self.bucket}/{key}",
                                             ContentType="application/x-npz", Accept="application/x-npz",
                                             InvocationTimeoutSeconds=min(self.timeout_s, 3600))
        out, failed = resp["OutputLocation"], resp.get("FailureLocation")
        self.log(f"model {self.name}: {len(cloud):,} points sent, waiting for {out}")
        t0 = time.time()
        while time.time() - t0 < self.timeout_s:
            raw = self._read(out)
            if raw is not None:
                return read_response(raw, len(cloud))
            err = self._read(failed) if failed else None
            if err is not None:
                raise RuntimeError(f"model endpoint {self.name} failed: {err[:2000].decode('utf-8', 'replace')}")
            time.sleep(self.poll_s)
        raise TimeoutError(f"model endpoint {self.name} sent no labels in {self.timeout_s} s")
