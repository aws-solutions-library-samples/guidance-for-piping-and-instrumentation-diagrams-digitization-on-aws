"""Read ASTM E57 scanner files (Leica, Faro, Trimble, NavVis, ...) into a Cloud in the site frame.

Pure numpy: the XML section, the point records and the image blobs are all decoded here, so the
reader runs wherever numpy does (AgentCore runtimes are arm64 Linux, which pye57 ships no wheel
for). pye57 (MIT, wrapping libE57Format) is only used to write test files (write_e57).

The file format, as far as reading needs it:
- The file is paged: every 1024-byte page ends in a 4-byte CRC that is not part of the logical byte
  stream, so raw seeks into it return garbage unless the checksums are skipped.
- Each scan's points are a CompressedVector section: a 32-byte header, then data packets. Each data
  packet carries a slice of every field's bytestream, in prototype order; a field's bytestream is
  the concatenation of its slices across packets, and records may straddle packets.
- Float fields are raw little-endian IEEE values. Integer and ScaledInteger fields are bit-packed
  LSB first at ceil(log2(maximum - minimum + 1)) bits per value, stored as value - minimum; a field
  whose minimum equals its maximum takes no bits at all.

Quirks seen in real exports, all handled here:
- Points may be spherical (range/azimuth/elevation) rather than cartesian.
- The grid is stored complete, with non-returns as range 0 - and sphericalInvalidState may still
  say "valid" for them, so range, not the flag, decides.
- Range can be clipped by the export ("Compatibility Mode" caps a Leica station at 20 m), which
  makes each file a bubble around its station rather than a view of the whole site.
"""
import re
import struct
from pathlib import Path

import numpy as np
from defusedxml.ElementTree import fromstring as parse_xml   # an E57 is an upload: no entities, no DTDs

from .cloud import Cloud, voxel_downsample

PAGE, PAGE_DATA = 1024, 1020
BLOB_HEADER = 16  # sectionId + reserved + logical length, before the payload
E57_NS = "http://www.astm.org/COMMIT/E57/2010-e57-v1.0"


def _logical(f, phys, n):
    """Read n logical bytes from physical offset phys, skipping the per-page checksums."""
    out = bytearray()
    while n > 0:
        page, inpage = divmod(phys, PAGE)
        take = min(n, PAGE_DATA - inpage)
        f.seek(page * PAGE + inpage)
        out += f.read(take)
        n -= take
        phys = (page + 1) * PAGE
    return bytes(out)


def _xml(path):
    with open(path, "rb") as f:
        sig, major, minor, length, xmloff, xmllen = struct.unpack("<8sIIQQQ", _logical(f, 0, 40))
        if sig != b"ASTM-E57":
            raise ValueError(f"{path}: not an E57 file")
        text = _logical(f, xmloff, xmllen).decode("utf-8")
    # extension fields are named by their prefix (nor:normalX), which ElementTree does not keep
    prefixes = {uri: p for p, uri in re.findall(r'xmlns:([\w.-]+)="([^"]+)"', text)}
    return parse_xml(text), prefixes


def xml_root(path):
    return _xml(path)[0]


def _local(tag, prefixes):
    ns, _, name = tag[1:].partition("}") if tag.startswith("{") else ("", "", tag)
    return name if ns in ("", E57_NS) or ns not in prefixes else f"{prefixes[ns]}:{name}"


def quat_matrix(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _scans(path):
    """(XML element, prefixes) per scan."""
    root, prefixes = _xml(path)
    return root.findall("{*}data3D/{*}vectorChild"), prefixes


def stations(path):
    """Per-station metadata, without reading any points."""
    scans, prefixes = _scans(path)
    out = []
    for i, d in enumerate(scans):
        pts = d.find("{*}points")
        out.append({"file": Path(path).name, "scan": i, "guid": _xtext(d, "{*}guid"),
                    "name": _xtext(d, "{*}name") or f"{Path(path).stem}:{i}",
                    "point_count": int(pts.get("recordCount")),
                    "fields": [_local(c.tag, prefixes) for c in pts.find("{*}prototype")],
                    "position": [_xfloat(d, f"{{*}}pose/{{*}}translation/{{*}}{k}") for k in "xyz"],
                    "rotation": [_xfloat(d, f"{{*}}pose/{{*}}rotation/{{*}}{k}") if d.find("{*}pose") is not None
                                 else float(k == "w") for k in "wxyz"]})
    return out


CHUNK = 2_000_000           # points held in memory at once; ~100 MB of buffers
DTYPES = {"cartesianX": np.float64, "cartesianY": np.float64, "cartesianZ": np.float64,
          "sphericalRange": np.float64, "sphericalAzimuth": np.float64, "sphericalElevation": np.float64,
          "intensity": np.float32, "colorRed": np.uint8, "colorGreen": np.uint8, "colorBlue": np.uint8}
NORMALS = ("nor:normalX", "nor:normalY", "nor:normalZ")


def load_e57(path, scan=None, voxel=None, step=1, min_range=0.1, max_range=None, bbox=None,
             colors=True, intensity=True, normals=True, chunk=CHUNK):
    """Load one E57 file as a Cloud in the site frame (station pose applied).

    step decimates by taking every nth returned point - cheap, and enough to size up a file.
    voxel averages instead, which is what segmentation should use. max_range trims the sparse
    outer shell of a station, where a small pipe is only a few points across; it is a distance
    from the scanner, so it is ignored for a registered cloud (see _registered). bbox is
    (lo, hi) in site metres, for working one unit at a time out of a whole-site export.

    Points are read in chunks so a 100M-point merged export does not have to fit in memory. Each
    chunk is filtered and voxelised on the way in, then the result is voxelised once more to merge
    the chunk boundaries - so a voxel split across two chunks ends up at the mean of two means,
    which is off by well under one voxel.
    """
    opts = dict(voxel=voxel, step=step, min_range=min_range, max_range=max_range, bbox=bbox,
                colors=colors, intensity=intensity, normals=normals, chunk=chunk)
    meta = stations(path)
    want = range(len(meta)) if scan is None else [scan]
    return Cloud.concat([_scan(path, i, meta[i], opts) for i in want])


def _registered(meta, spherical):
    """True if the scan is a registered cloud rather than one station's own view.

    A merged export carries an identity pose at the site origin while its points sit hundreds of
    metres away, which makes distance-from-origin meaningless as a range. A station scan carries
    the pose where the scanner stood. (A station that really stood on the site origin would be
    misread here; pass max_range=None for it.)
    """
    r = meta["rotation"]
    return not spherical and not np.any(meta["position"]) and r[0] == 1 and not np.any(r[1:])


def _fields(have, colors, intensity, normals):
    have = set(have)
    want = [f for f in ("sphericalRange", "sphericalAzimuth", "sphericalElevation",
                        "cartesianX", "cartesianY", "cartesianZ") if f in have]
    if intensity and "intensity" in have:
        want.append("intensity")
    if colors and "colorRed" in have:
        want += ["colorRed", "colorGreen", "colorBlue"]
    if normals and all(n in have for n in NORMALS):
        want += list(NORMALS)
    return want


class _Field:
    """One prototype field: how its bytestream decodes."""

    def __init__(self, el, prefixes):
        self.name = _local(el.tag, prefixes)
        kind = el.get("type")
        if kind == "Float":
            self.float = np.dtype("<f4" if el.get("precision") == "single" else "<f8")
            self.bits = self.float.itemsize * 8
        elif kind in ("Integer", "ScaledInteger"):
            self.float = None
            self.min = int(el.get("minimum", 0))
            span = int(el.get("maximum", 0)) - self.min
            self.bits = max(span, 0).bit_length()          # = ceil(log2(span + 1))
            self.scale = float(el.get("scale", 1)) if kind == "ScaledInteger" else None
            self.offset = float(el.get("offset", 0)) if kind == "ScaledInteger" else 0.0
            if self.bits > 57 and self.bits != 64:
                raise NotImplementedError(f"{self.name}: {self.bits}-bit integers")
        else:
            raise ValueError(f"{self.name}: unsupported E57 point field type {kind!r}")
        self.buf, self.bit = bytearray(), 0       # undecoded bytes; bit offset into buf[0]

    def available(self):
        return (len(self.buf) * 8 - self.bit) // self.bits if self.bits else None

    def take(self, n):
        if self.float is not None:
            out = np.frombuffer(bytes(self.buf[:n * self.float.itemsize]), self.float)
            del self.buf[:n * self.float.itemsize]
            return out
        if not self.bits:
            v = np.zeros(n, np.int64)
        elif self.bit == 0 and self.bits in (8, 16, 32, 64):
            v = np.frombuffer(bytes(self.buf[:n * self.bits // 8]), f"<u{self.bits // 8}").astype(np.int64)
            del self.buf[:n * self.bits // 8]
        else:
            end = self.bit + n * self.bits
            a = np.frombuffer(bytes(self.buf[:(end + 7) // 8]) + bytes(8), np.uint8)
            pos = self.bit + self.bits * np.arange(n, dtype=np.int64)
            byte, shift = pos >> 3, (pos & 7).astype(np.uint64)
            word = np.zeros(n, np.uint64)
            for k in range(min(8, (self.bits + 7) // 8 + 1)):
                word |= a[byte + k].astype(np.uint64) << np.uint64(8 * k)
            v = ((word >> shift) & np.uint64((1 << self.bits) - 1)).astype(np.int64)
            del self.buf[:end // 8]
            self.bit = end % 8
        v = v + self.min
        return v * self.scale + self.offset if self.scale is not None else v


class _LogicalStream:
    """Sequential logical bytes from a physical offset, read a megabyte of pages at a time."""

    def __init__(self, f, phys, block=1024):
        self.f, self.block = f, block
        page, inpage = divmod(phys, PAGE)
        self.page, self.buf = page, bytearray()
        f.seek(page * PAGE)
        self._fill()
        del self.buf[:inpage]

    def _fill(self):
        self.f.seek(self.page * PAGE)
        raw = self.f.read(self.block * PAGE)
        whole = len(raw) // PAGE
        if not whole:
            raise EOFError("E57 file ends inside a compressed vector")
        pages = np.frombuffer(raw[:whole * PAGE], np.uint8).reshape(whole, PAGE)[:, :PAGE_DATA]
        self.buf += pages.tobytes()
        self.page += whole

    def read(self, n):
        while len(self.buf) < n:
            self._fill()
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out


def _reader(path, scan_index, fields, chunk):
    """Records of one scan's wanted fields, up to about `chunk` at a time."""
    scans, prefixes = _scans(path)
    pts = scans[scan_index].find("{*}points")
    proto = [_Field(c, prefixes) for c in pts.find("{*}prototype")]
    wanted = [p for p in proto if p.name in fields]
    total, done = int(pts.get("recordCount")), 0
    with open(path, "rb") as f:
        head = _LogicalStream(f, int(pts.get("fileOffset"))).read(32)
        section_id, data_phys = head[0], struct.unpack("<Q", head[16:24])[0]
        if section_id != 1:
            raise ValueError(f"{path}: scan {scan_index} points are not a compressed vector section")
        stream = _LogicalStream(f, data_phys)
        while done < total:
            ptype, _, lm1 = struct.unpack("<BBH", stream.read(4))
            body = stream.read(lm1 + 1 - 4)
            if ptype == 1:                                  # data; 0 = index, 2 = empty
                count = struct.unpack("<H", body[:2])[0]
                lengths = struct.unpack(f"<{count}H", body[2:2 + 2 * count])
                at = 2 + 2 * count
                for p, n in zip(proto, lengths):
                    if p in wanted:
                        p.buf += body[at:at + n]
                    at += n
            avail = [a for a in (p.available() for p in wanted) if a is not None]
            n = min(min(avail) if avail else total, total - done)
            if n >= chunk or (n and done + n == total):
                yield {p.name: p.take(n) for p in wanted}
                done += n
        # a field with no bits (constant) never limits the count above, so `total` closes the loop


def _scan(path, i, meta, opts):
    fields = _fields(meta["fields"], opts["colors"], opts["intensity"], opts["normals"])
    spherical = "sphericalRange" in fields
    registered = _registered(meta, spherical)
    step, bbox = opts["step"], opts["bbox"]
    rot, trans = quat_matrix(*meta["rotation"]), np.asarray(meta["position"], float)
    meta = dict(meta)
    if registered:
        meta["origin"] = "registered"
    parts, loaded, far, returns = [], 0, 0.0, 0
    for raw in _reader(path, i, fields, opts["chunk"]):
        if spherical:
            rng = raw["sphericalRange"]
        else:
            rng = np.linalg.norm(np.stack([raw["cartesianX"], raw["cartesianY"], raw["cartesianZ"]], 1), axis=1)
        mask = rng > 1e-6 if registered else rng > max(opts["min_range"], 1e-6)
        if opts["max_range"] and not registered:
            mask &= rng <= opts["max_range"]
        idx = np.flatnonzero(mask)
        if step > 1:                      # every nth return, counted across chunk boundaries
            idx = idx[-returns % step::step]
        returns += int(mask.sum())
        if not len(idx):
            continue
        part = _part(raw, idx, spherical, rot, trans)
        if bbox is not None:
            inside = ((part.xyz >= np.asarray(bbox[0], np.float32))
                      & (part.xyz <= np.asarray(bbox[1], np.float32))).all(1)
            idx, part = idx[inside], part.take(inside)
        loaded += len(part)
        if len(part):
            far = max(far, float(rng[idx].max()))
            parts.append(voxel_downsample(part, opts["voxel"]))
    meta["loaded"] = loaded
    if not registered:                # distance from the site origin is not a range
        meta["range_max"] = round(far, 3)
    out = voxel_downsample(Cloud.concat(parts), opts["voxel"])
    out.stations = [meta]             # one station per scan, however many chunks it took
    return out


def _part(raw, keep, spherical, rot, trans):
    if spherical:
        rng, az = raw["sphericalRange"][keep], raw["sphericalAzimuth"][keep]
        el = raw["sphericalElevation"][keep]
        hor = rng * np.cos(el)
        xyz = np.stack([hor * np.cos(az), hor * np.sin(az), rng * np.sin(el)], 1)
    else:
        xyz = np.stack([raw["cartesianX"][keep], raw["cartesianY"][keep], raw["cartesianZ"][keep]], 1)
    c = Cloud((xyz @ rot.T + trans).astype(np.float32), station=np.zeros(len(keep), np.uint16))
    if "intensity" in raw:
        c.intensity = raw["intensity"][keep].astype(np.float32)
    if "colorRed" in raw:
        c.rgb = np.stack([raw[k][keep] for k in ("colorRed", "colorGreen", "colorBlue")], 1).astype(np.uint8)
    if NORMALS[0] in raw:
        c.normal = (np.stack([raw[k][keep] for k in NORMALS], 1) @ rot.T).astype(np.float32)
    return c


def panoramas(path, dest=None, only=None):
    """The embedded camera images with their poses and camera models (used to read tag plates).

    Returns one dict per image; writes the JPEGs into dest if given - only the indices in `only`,
    if given, since a mobile-mapping export can carry several GB of them.
    """
    root, out = xml_root(path), []
    dest = Path(dest) if dest else None
    if dest:
        dest.mkdir(parents=True, exist_ok=True)
    with open(path, "rb") as f:
        for n, img in enumerate(root.findall("{*}images2D/{*}vectorChild")):
            blob = img.find(".//{*}jpegImage")
            if blob is None:
                continue
            off, length = int(blob.get("fileOffset")), int(blob.get("length"))
            rec = {"index": n, "name": _xtext(img, "{*}name"),
                   "data3d_guid": _xtext(img, "{*}associatedData3DGuid"),
                   "rotation": [_xfloat(img, f"{{*}}pose/{{*}}rotation/{{*}}{k}") for k in "wxyz"],
                   "position": [_xfloat(img, f"{{*}}pose/{{*}}translation/{{*}}{k}") for k in "xyz"],
                   "bytes": length}
            for rep in ("spherical", "pinhole"):
                el = img.find(f"{{*}}{rep}Representation")
                if el is not None:
                    rec["model"] = rep
                    rec["camera"] = {k: _xfloat(el, f"{{*}}{k}") for k in
                                     ("imageWidth", "imageHeight", "pixelWidth", "pixelHeight",
                                      "focalLength", "principalPointX", "principalPointY")
                                     if el.find(f"{{*}}{k}") is not None}
            if dest and (only is None or n in only):
                data = _logical(f, off, length + BLOB_HEADER)[BLOB_HEADER:]
                rec["path"] = str(dest / f"{Path(path).stem}_img{n:03d}.jpg")
                Path(rec["path"]).write_bytes(data)
            out.append(rec)
    return out


def _xtext(node, pathspec):
    el = node.find(pathspec)
    return None if el is None or el.text is None else el.text.strip()


def _xfloat(node, pathspec):
    el = node.find(pathspec)
    return 0.0 if el is None or not (el.text or "").strip() else float(el.text)


def write_e57(path, cloud, name=None):
    """One registered scan in the site frame (identity pose), with colour and intensity if present.

    pye57 writes no normals and no images, so those are left out; points are written as they are,
    without the station each came from.
    """
    import pye57
    data = {"cartesianX": cloud.xyz[:, 0].astype(np.float64), "cartesianY": cloud.xyz[:, 1].astype(np.float64),
            "cartesianZ": cloud.xyz[:, 2].astype(np.float64)}
    if cloud.intensity is not None:
        data["intensity"] = cloud.intensity.astype(np.float32)
    if cloud.rgb is not None:
        for k, c in enumerate(("colorRed", "colorGreen", "colorBlue")):
            data[c] = cloud.rgb[:, k].astype(np.uint8)
    f = pye57.E57(str(path), mode="w")
    f.write_scan_raw(data, name=name or Path(path).stem,
                     rotation=np.array([1.0, 0.0, 0.0, 0.0]), translation=np.zeros(3))
    f.close()
    return path
