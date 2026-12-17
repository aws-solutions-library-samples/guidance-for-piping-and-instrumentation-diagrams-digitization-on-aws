"""Point clouds: read and write LAS/LAZ (laspy), PLY (built in), E57 (e57.py, numpy only), and the
Cloud the scan pipeline works on.

read_cloud returns a dict with "xyz" (n, 3) float64 metres and, when the file has them, "rgb" (n, 3)
uint8 and "intensity" (n,) float32 in [0, 1] - the light interface the synthetic generator and the
scanner entrypoint use. load_cloud returns a Cloud: the same channels plus vendor normals and which
station each point came from, read in bounded memory for E57 (e57.py).

One Cloud holds points from one or more stations already placed in a common site frame, so a
multi-station cloud is just a concatenation. Stations are kept in metadata because occlusion
reasoning needs to know where each point was seen from.
"""
import re
from dataclasses import dataclass, field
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


def write_las(path, xyz, rgb=None, intensity=None, classification=None, point_source_id=None, vlrs=()):
    """vlrs: VLRs to copy into the file, such as a scan's coordinate system (crs_vlrs)."""
    import laspy
    header = laspy.LasHeader(point_format=7 if rgb is not None else 6, version="1.4")
    header.offsets = np.floor(xyz.min(0))
    header.scales = np.array([0.001, 0.001, 0.001])
    for v in vlrs:
        header.vlrs.append(v)
        if v.record_id == 2112:
            header.global_encoding.wkt = True
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if rgb is not None:
        las.red, las.green, las.blue = (rgb.astype(np.uint16).T * 257)
    if intensity is not None:
        las.intensity = np.clip(intensity * 65535, 0, 65535).astype(np.uint16)
    if classification is not None:
        las.classification = np.asarray(classification, np.uint8)
    if point_source_id is not None:
        las.point_source_id = np.asarray(point_source_id, np.uint16)
    las.write(str(path))


def crs_vlrs(path):
    """The VLRs that carry a LAS/LAZ file's coordinate system (WKT, GeoTIFF keys); [] for other formats."""
    path = Path(path)
    if path.suffix.lower() not in (".las", ".laz"):
        return []
    import laspy
    with laspy.open(str(path)) as f:
        return [v for v in f.header.vlrs if v.record_id in (2112, 34735, 34736, 34737)]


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
    c = load_cloud(path)
    out = {"xyz": c.xyz.astype(np.float64)}
    if c.rgb is not None:
        out["rgb"] = c.rgb
    if c.intensity is not None:
        out["intensity"] = c.intensity
    return out


def load_cloud(path, voxel=None, bbox=None, max_range=None):
    """Any supported file as a Cloud. E57 is read in chunks with its normals and stations; LAS/LAZ
    and PLY come through read_cloud."""
    path = Path(path)
    if path.suffix.lower() == ".e57":
        from .e57 import load_e57
        return load_e57(path, voxel=voxel, bbox=bbox, max_range=max_range)
    if path.suffix.lower() == ".npz":
        return Cloud.load(path)
    d = read_cloud(path)
    c = Cloud(d["xyz"].astype(np.float32), intensity=d.get("intensity"), rgb=d.get("rgb"),
              stations=[{"file": path.name, "origin": "registered"}])
    if bbox is not None:
        c = c.crop(*bbox)
    return voxel_downsample(c, voxel)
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
    if suffix == ".e57":
        from .e57 import stations
        return sum(s["point_count"] for s in stations(path))
    return None


# how the Spatial Data Portal reads a cloud's EPSG code from its WKT: the last EPSG authority
_EPSG_IN_WKT = re.compile(r'(?:AUTHORITY|ID)\[\s*"EPSG"\s*,\s*"?(\d+)"?\s*\]', re.I)


def epsg(path):
    """EPSG code of a LAS/LAZ file's coordinate system, from its WKT or else its GeoTIFF keys (projected,
    then geographic). None for other formats, or for a file that declares none."""
    path = Path(path)
    if path.suffix.lower() not in (".las", ".laz"):
        return None
    import laspy
    with laspy.open(str(path)) as f:
        vlrs = [*f.header.vlrs, *(getattr(f.header, "evlrs", None) or [])]
    for v in vlrs:
        wkt = getattr(v, "string", None)
        wkt = wkt.decode("utf-8", "replace") if isinstance(wkt, bytes) else wkt
        codes = _EPSG_IN_WKT.findall(wkt) if isinstance(wkt, str) else []
        if codes:
            return int(codes[-1])
    for key_id in (3072, 2048):  # ProjectedCSTypeGeoKey, GeographicTypeGeoKey
        for v in vlrs:
            for k in getattr(v, "geo_keys", None) or []:
                if k.id == key_id and k.value_offset not in (0, 32767):  # 32767: user-defined
                    return int(k.value_offset)
    return None


def voxel_indices(xyz, size):
    """Keep one point per voxel of edge `size` (the first one); returns the kept indices."""
    keys = np.floor((xyz - xyz.min(0)) / size).astype(np.int64)
    k = (keys[:, 0] * 2_000_003 + keys[:, 1]) * 2_000_003 + keys[:, 2]
    _, idx = np.unique(k, return_index=True)
    return np.sort(idx)


CHANNELS = ("intensity", "rgb", "normal", "station")


@dataclass
class Cloud:
    xyz: np.ndarray                                  # (N, 3) float32, metres, site frame
    intensity: np.ndarray | None = None              # (N,) float32, 0-1
    rgb: np.ndarray | None = None                    # (N, 3) uint8
    normal: np.ndarray | None = None                 # (N, 3) float32, unit, as exported by the vendor
    station: np.ndarray | None = None                # (N,) uint16 index into stations
    stations: list[dict] = field(default_factory=list)

    def __len__(self):
        return len(self.xyz)

    @property
    def bounds(self):
        return self.xyz.min(0), self.xyz.max(0)

    def channels(self):
        return {k: getattr(self, k) for k in CHANNELS if getattr(self, k) is not None}

    def take(self, idx):
        """Subset by index array or boolean mask, keeping the per-point channels aligned."""
        return Cloud(self.xyz[idx], stations=self.stations,
                     **{k: v[idx] for k, v in self.channels().items()})

    def crop(self, lo, hi):
        lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        return self.take(((self.xyz >= lo) & (self.xyz <= hi)).all(1))

    def station_origin(self, i):
        return np.asarray(self.stations[i]["position"], np.float32)

    def save(self, path):
        """npz (everything, for pidtwin); .ply (points, colour, intensity, normals) for viewers such
        as CloudCompare or MeshLab; .e57 (points, colour, intensity) for tools that take scans, such
        as Spatial Data Management on AWS."""
        import json
        if str(path).lower().endswith(".ply"):
            return write_ply(path, self)
        if str(path).lower().endswith(".e57"):
            from .e57 import write_e57
            return write_e57(path, self)
        np.savez_compressed(path, xyz=self.xyz, stations=np.array(json.dumps(self.stations)),
                            **self.channels())
        return path

    @classmethod
    def load(cls, path):
        import json
        z = np.load(path, allow_pickle=False)
        return cls(z["xyz"], stations=json.loads(str(z["stations"])),
                   **{k: z[k] for k in CHANNELS if k in z})

    @classmethod
    def concat(cls, clouds):
        clouds = [c for c in clouds if len(c)]
        if not clouds:
            return cls(np.empty((0, 3), np.float32))
        if len(clouds) == 1:
            return clouds[0]
        stations, offsets = [], []
        for c in clouds:
            offsets.append(len(stations))
            stations += c.stations
        shared = [k for k in CHANNELS if all(getattr(c, k) is not None for c in clouds)]
        out = cls(np.concatenate([c.xyz for c in clouds]), stations=stations,
                  **{k: np.concatenate([getattr(c, k) for c in clouds]) for k in shared})
        if out.station is not None:
            out.station = np.concatenate([c.station + o for c, o in zip(clouds, offsets)]).astype(np.uint16)
        return out


def write_ply(path, cloud):
    """Binary little-endian PLY. Coordinates stay in the site frame (metres), so several exports
    of one site line up when opened together."""
    fields = [("x", "<f4", cloud.xyz[:, 0]), ("y", "<f4", cloud.xyz[:, 1]), ("z", "<f4", cloud.xyz[:, 2])]
    if cloud.rgb is not None:
        fields += [(c, "u1", cloud.rgb[:, k]) for k, c in enumerate(("red", "green", "blue"))]
    if cloud.intensity is not None:
        fields.append(("intensity", "<f4", cloud.intensity))
    if cloud.normal is not None:
        fields += [(c, "<f4", cloud.normal[:, k]) for k, c in enumerate(("nx", "ny", "nz"))]
    rec = np.empty(len(cloud), dtype=[(n, t) for n, t, _ in fields])
    for n, _, v in fields:
        rec[n] = v
    ply = {"<f4": "float", "u1": "uchar"}
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(cloud)}"]
    header += [f"property {ply[t]} {n}" for n, t, _ in fields] + ["end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        f.write(rec.tobytes())
    return path


def voxel_downsample(cloud, voxel, return_inverse=False):
    """One point per `voxel`-metre cube: mean position, intensity and normal; colour of one member.
    With return_inverse, also the index of each input point's voxel in the output.

    Averaging inside the voxel is what makes millimetre-scale range noise harmless for cylinder
    fitting; picking a representative point instead would keep it.
    """
    if not voxel or not len(cloud):
        return (cloud, np.arange(len(cloud))) if return_inverse else cloud
    key = np.floor(cloud.xyz / voxel).astype(np.int64)
    key -= key.min(0)
    span = key.max(0) + 1
    flat = (key[:, 0] * span[1] + key[:, 1]) * span[2] + key[:, 2]
    uniq, first, inv, counts = np.unique(flat, return_index=True, return_inverse=True, return_counts=True)
    n = len(uniq)
    mean = lambda v: np.stack([np.bincount(inv, v[:, j], n) for j in range(v.shape[1])], 1) / counts[:, None]
    out = Cloud(mean(cloud.xyz).astype(np.float32), stations=cloud.stations,
                rgb=None if cloud.rgb is None else cloud.rgb[first],
                station=None if cloud.station is None else cloud.station[first])
    if cloud.intensity is not None:
        out.intensity = (np.bincount(inv, cloud.intensity, n) / counts).astype(np.float32)
    if cloud.normal is not None:
        nrm = mean(cloud.normal)
        out.normal = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)).astype(np.float32)
    return (out, inv.ravel()) if return_inverse else out
