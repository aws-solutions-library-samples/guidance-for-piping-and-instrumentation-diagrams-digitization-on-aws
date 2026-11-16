"""Read and write point clouds: LAS/LAZ (laspy), PLY (built in), E57 (pye57, optional).

Every reader returns a dict with "xyz" (n, 3) float64 metres and, when the file has them,
"rgb" (n, 3) uint8 and "intensity" (n,) float32 in [0, 1].
"""
import re
from pathlib import Path

import numpy as np

from . import SUFFIXES  # noqa: F401 (re-exported)


def read_cloud(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".las", ".laz"):
        return _read_las(path)
    if suffix == ".ply":
        return _read_ply(path)
    if suffix == ".e57":
        return _read_e57(path)
    raise ValueError(f"unsupported point cloud format {suffix!r}; use one of {', '.join(SUFFIXES)}")


def write_las(path, xyz, rgb=None, intensity=None):
    import laspy
    header = laspy.LasHeader(point_format=7 if rgb is not None else 6, version="1.4")
    header.offsets = np.floor(xyz.min(0))
    header.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if rgb is not None:
        las.red, las.green, las.blue = (rgb.astype(np.uint16).T * 257)
    if intensity is not None:
        las.intensity = np.clip(intensity * 65535, 0, 65535).astype(np.uint16)
    las.write(str(path))


def _read_las(path):
    import laspy
    las = laspy.read(str(path))
    out = {"xyz": np.stack([las.x, las.y, las.z], 1).astype(np.float64)}
    dims = set(las.point_format.dimension_names)
    if {"red", "green", "blue"} <= dims:
        rgb = np.stack([las.red, las.green, las.blue], 1)
        out["rgb"] = (rgb >> 8 if rgb.max() > 255 else rgb).astype(np.uint8)
    if "intensity" in dims and las.intensity.max() > 0:
        out["intensity"] = (las.intensity / 65535).astype(np.float32)
    return out


_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
              "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
              "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


def _read_ply(path):
    raw = path.read_bytes()
    end = raw.index(b"end_header") + len(b"end_header")
    end += 2 if raw[end:end + 2] == b"\r\n" else 1
    lines = raw[:end].decode("ascii", "replace").splitlines()
    fmt = next(l.split()[1] for l in lines if l.startswith("format"))
    elements, cur = [], None
    for l in lines:
        t = l.split()
        if t[:1] == ["element"]:
            cur = [t[1], int(t[2]), []]
            elements.append(cur)
        elif t[:1] == ["property"] and cur is not None:
            if t[1] == "list":
                raise ValueError("PLY list properties before the vertex element are not supported")
            cur[2].append((t[2], _PLY_TYPES[t[1]]))
    name, count, props = elements[0]
    if name != "vertex":
        raise ValueError("PLY file must start with the vertex element")
    if fmt == "ascii":
        v = np.loadtxt(raw[end:].decode("ascii").splitlines()[:count], ndmin=2)
        cols = {p: v[:, i] for i, (p, _) in enumerate(props)}
    else:
        order = "<" if fmt == "binary_little_endian" else ">"
        dt = np.dtype([(p, order + t) for p, t in props])
        a = np.frombuffer(raw, dt, count, end)
        cols = {p: a[p] for p, _ in props}
    out = {"xyz": np.stack([cols["x"], cols["y"], cols["z"]], 1).astype(np.float64)}
    keys = [k for k in (("red", "green", "blue"), ("r", "g", "b")) if all(c in cols for c in k)]
    if keys:
        out["rgb"] = np.stack([cols[c] for c in keys[0]], 1).astype(np.uint8)
    for k in ("intensity", "scalar_intensity", "scalar_Intensity"):
        if k in cols:
            i = cols[k].astype(np.float32)
            out["intensity"] = i / i.max() if i.max() > 1 else i
            break
    return out


def _read_e57(path):
    try:
        import pye57
    except ImportError as e:
        raise ImportError("reading E57 needs pye57: pip install 'pidtwin[scan]'") from e
    e57 = pye57.E57(str(path))
    parts = {"xyz": [], "rgb": [], "intensity": []}
    for i in range(e57.scan_count):
        d = e57.read_scan(i, ignore_missing_fields=True, colors=True, intensity=True, transform=True)
        parts["xyz"].append(np.stack([d["cartesianX"], d["cartesianY"], d["cartesianZ"]], 1))
        if "colorRed" in d:
            parts["rgb"].append(np.stack([d["colorRed"], d["colorGreen"], d["colorBlue"]], 1).astype(np.uint8))
        if "intensity" in d:
            parts["intensity"].append(np.asarray(d["intensity"], np.float32))
    out = {"xyz": np.vstack(parts["xyz"]).astype(np.float64)}
    n = len(out["xyz"])
    for k in ("rgb", "intensity"):
        if parts[k] and sum(len(p) for p in parts[k]) == n:
            out[k] = np.concatenate(parts[k])
    return out


def point_count(path):
    """Points in a cloud, from its header where the format has one (LAS/LAZ, PLY), else None.
    Cheap: no points are read, so a caller can refuse a file too big for its memory."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".las", ".laz"):
        import laspy
        with laspy.open(str(path)) as f:
            return int(f.header.point_count)
    if suffix == ".ply":
        with path.open("rb") as fh:
            head = fh.read(65536)
        m = re.search(rb"element\s+vertex\s+(\d+)", head)
        return int(m.group(1)) if m else None
    return None


def voxel_downsample(xyz, size):
    """Keep one point per voxel of edge `size` (the first one); returns the kept indices."""
    keys = np.floor((xyz - xyz.min(0)) / size).astype(np.int64)
    k = (keys[:, 0] * 2_000_003 + keys[:, 1]) * 2_000_003 + keys[:, 2]
    _, idx = np.unique(k, return_index=True)
    return np.sort(idx)

