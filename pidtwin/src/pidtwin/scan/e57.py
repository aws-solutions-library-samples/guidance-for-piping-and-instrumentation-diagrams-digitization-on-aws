"""Read ASTM E57 scanner files (Leica, Faro, Trimble, ...) into a Cloud in the site frame.

Points come from pye57 (MIT, wrapping libE57Format); the panorama images do not, so the XML
section and image blobs are read here directly. An E57 file is paged: every 1024-byte page ends
in a 4-byte CRC that is not part of the logical byte stream, so raw seeks into it return garbage
unless the checksums are skipped.

Quirks seen in real exports, all handled here:
- Points may be spherical (range/azimuth/elevation) rather than cartesian.
- The grid is stored complete, with non-returns as range 0 - and sphericalInvalidState may still
  say "valid" for them, so range, not the flag, decides.
- Range can be clipped by the export ("Compatibility Mode" caps a Leica station at 20 m), which
  makes each file a bubble around its station rather than a view of the whole site.
"""
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .cloud import Cloud, voxel_downsample

PAGE, PAGE_DATA = 1024, 1020
BLOB_HEADER = 16  # sectionId + reserved + logical length, before the payload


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


def xml_root(path):
    with open(path, "rb") as f:
        sig, major, minor, length, xmloff, xmllen = struct.unpack("<8sIIQQQ", _logical(f, 0, 40))
        if sig != b"ASTM-E57":
            raise ValueError(f"{path}: not an E57 file")
        return ET.fromstring(_logical(f, xmloff, xmllen).decode("utf-8"))


def stations(path):
    """Per-station metadata, without reading any points."""
    import pye57
    f = pye57.E57(str(path))
    out = []
    for i in range(f.scan_count):
        h = f.get_header(i)
        out.append({"file": Path(path).name, "scan": i, "guid": h.guid,
                    "name": _text(f.data3d[i], "name") or f"{Path(path).stem}:{i}",
                    "point_count": int(h.point_count), "fields": list(h.point_fields),
                    "position": [float(v) for v in h.translation],
                    "rotation": [float(v) for v in h.rotation]})
    return out


def _text(node, name):
    try:
        return node[name].value()
    except Exception:
        return None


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
    import pye57
    f = pye57.E57(str(path))
    opts = dict(voxel=voxel, step=step, min_range=min_range, max_range=max_range, bbox=bbox,
                colors=colors, intensity=intensity, normals=normals, chunk=chunk)
    want = range(f.scan_count) if scan is None else [scan]
    return Cloud.concat([_scan(f, i, path, opts) for i in want])


def _registered(h, spherical):
    """True if the scan is a registered cloud rather than one station's own view.

    A merged export carries an identity pose at the site origin while its points sit hundreds of
    metres away, which makes distance-from-origin meaningless as a range. A station scan carries
    the pose where the scanner stood. (A station that really stood on the site origin would be
    misread here; pass max_range=None for it.)
    """
    return not spherical and not np.any(h.translation) and h.rotation[0] == 1 and not np.any(h.rotation[1:])


def _fields(h, colors, intensity, normals):
    have = set(h.point_fields)
    want = [f for f in ("sphericalRange", "sphericalAzimuth", "sphericalElevation",
                        "cartesianX", "cartesianY", "cartesianZ") if f in have]
    if intensity and "intensity" in have:
        want.append("intensity")
    if colors and "colorRed" in have:
        want += ["colorRed", "colorGreen", "colorBlue"]
    if normals and all(n in have for n in NORMALS):
        want += list(NORMALS)
    return want


def _reader(f, h, fields, chunk):
    """Chunked point reader. Yields views into reused buffers, so consumers must copy."""
    from pye57 import libe57
    data, buffers = {}, libe57.VectorSourceDestBuffer()
    for name in fields:
        data[name] = np.empty(chunk, DTYPES.get(name, np.float32))
        buffers.append(libe57.SourceDestBuffer(f.image_file, name, data[name], chunk, True, True))
    reader = h.points.reader(buffers)
    try:
        while (n := reader.read()):
            yield {k: v[:n] for k, v in data.items()}
    finally:
        reader.close()


def _scan(f, i, path, opts):
    h = f.get_header(i)
    fields = _fields(h, opts["colors"], opts["intensity"], opts["normals"])
    spherical = "sphericalRange" in fields
    registered = _registered(h, spherical)
    step, bbox = opts["step"], opts["bbox"]
    rot, trans = np.asarray(h.rotation_matrix), np.asarray(h.translation)
    meta = stations(path)[i]
    if registered:
        meta["origin"] = "registered"
    parts, loaded, far, returns = [], 0, 0.0, 0
    for raw in _reader(f, h, fields, opts["chunk"]):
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
