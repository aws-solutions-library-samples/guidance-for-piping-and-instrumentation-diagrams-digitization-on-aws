"""Find the scan's own photos of a 3D place and render views of it, so a vision model can name it and read
its tag plate. A mobile-mapping export photographs everything from a metre or two away at ~1.5 mm a
pixel, which is far sharper than the points themselves.

Equirectangular panoramas follow the E57 sphericalRepresentation, with the axis convention fitted
on real data rather than assumed (the standard leaves it open): in the camera frame given by the
image pose, column = (pi - azimuth) / pixelWidth and row = (pi/2 - elevation) / pixelHeight, with
azimuth = atan2(y, x) and elevation measured up from the x-y plane. Fitted by projecting coloured
points into a panorama and keeping the mapping whose pixel colours agree with theirs: correlation
0.49 against 0.35 for the best alternative, and the azimuth offset came out within 2 px of zero.
"""
from pathlib import Path

import numpy as np


def quat_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def project(img, xyz):
    """Pixel (column, row) of site points in a spherical image record from e57.panoramas()."""
    cam = img["camera"]
    p = (np.atleast_2d(xyz) - np.asarray(img["position"])) @ quat_matrix(img["rotation"])
    az = np.arctan2(p[:, 1], p[:, 0])
    el = np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1]))
    col = ((np.pi - az) / cam["pixelWidth"]) % cam["imageWidth"]
    row = (np.pi / 2 - el) / cam["pixelHeight"]
    return np.column_stack([col, row])


def occluded(tree, origin, target, clearance=0.04, slack=0.25, step=0.02):
    """Fraction of the sight line from origin to target that passes through scanned surface.

    The last `slack` metres are ignored, since the line ends on the object itself.
    """
    v = np.asarray(target) - np.asarray(origin)
    dist = float(np.linalg.norm(v))
    if dist <= slack + step:
        return 0.0
    ts = np.arange(step, dist - slack, step)
    pts = np.asarray(origin) + np.outer(ts / dist, v)
    hit, _ = tree.query(pts, distance_upper_bound=clearance)
    return float(np.mean(np.isfinite(hit)))


def best_views(images, box, tree=None, k=2, max_dist=8.0, max_occlusion=0.05):
    """The k nearest spherical images with a clear line of sight to the middle of box."""
    centre = (np.asarray(box[0]) + np.asarray(box[1])) / 2
    out = []
    for img in images:
        if img.get("model") != "spherical":
            continue
        d = float(np.linalg.norm(np.asarray(img["position"]) - centre))
        if d > max_dist:
            continue
        occ = 0.0 if tree is None else occluded(tree, img["position"], centre)
        if occ <= max_occlusion:
            out.append((d, occ, img))
    out.sort(key=lambda o: o[0])
    return [dict(img, distance=round(d, 2), occlusion=round(o, 3)) for d, o, img in out[:k]]


def view_frame(img, target, fov_deg, size):
    """The virtual pinhole camera look_at renders with: pose rotation, then right, up and forward
    in the panorama's camera frame, and the focal length in pixels."""
    R = quat_matrix(img["rotation"])
    fwd = R.T @ (np.asarray(target, float) - np.asarray(img["position"]))
    fwd /= np.linalg.norm(fwd)
    up0 = np.array([0.0, 0, 1]) if abs(fwd[2]) < 0.95 else np.array([1.0, 0, 0])
    right = np.cross(fwd, up0)
    right /= np.linalg.norm(right)
    return R, right, np.cross(right, fwd), fwd, (size / 2) / np.tan(np.radians(fov_deg) / 2)


def pixel_ray(img, target, fov_deg, size, x, y):
    """Unit direction, in site coordinates, of pixel (x, y) in the view look_at(img, target, ...)
    renders - the inverse of drawing a point into that view."""
    R, right, up, fwd, f = view_frame(img, target, fov_deg, size)
    d = fwd * f + right * (x - size / 2) - up * (y - size / 2)
    d = R @ d
    return d / np.linalg.norm(d)


def look_at(img, target, fov_deg=45.0, size=1024, image=None, mark=None, lines=(), mark_width=3, marks=()):
    """A rectilinear (pinhole) view rendered from a panorama, centred on target.

    Cropping the equirectangular image directly bends anything more than a few degrees across;
    resampling into a virtual pinhole camera gives the straight-edged picture a vision model reads
    best. mark, if given, is a box (site metres) outlined in magenta, to say which object is meant;
    lines are (start, end) segments in site metres drawn in cyan, to show the pipes attached to it.
    marks are extra (box, rgb, label) outlines, each with its label written above it.
    """
    from PIL import Image, ImageDraw
    if image is None:
        image = Image.open(img["path"])
    pano = np.asarray(image.convert("RGB"))
    H, W = pano.shape[:2]
    cam = img["camera"]
    R, right, up, fwd, f = view_frame(img, target, fov_deg, size)
    u, v = np.meshgrid(np.arange(size) - size / 2 + 0.5, np.arange(size) - size / 2 + 0.5)
    rays = fwd[None, None] * f + right[None, None] * u[..., None] - up[None, None] * v[..., None]
    az = np.arctan2(rays[..., 1], rays[..., 0])
    el = np.arctan2(rays[..., 2], np.hypot(rays[..., 0], rays[..., 1]))
    col = (((np.pi - az) / cam["pixelWidth"]) % W).astype(np.int64).clip(0, W - 1)
    row = ((np.pi / 2 - el) / cam["pixelHeight"]).astype(np.int64).clip(0, H - 1)
    out = Image.fromarray(pano[row, col])
    view = np.column_stack([right, up, fwd])

    def to_px(pts):
        c = ((np.atleast_2d(pts) - np.asarray(img["position"])) @ R) @ view
        ok = c[:, 2] > 0.05
        return np.column_stack([size / 2 + f * c[:, 0] / np.where(ok, c[:, 2], 1),
                                size / 2 - f * c[:, 1] / np.where(ok, c[:, 2], 1)]), ok

    draw = ImageDraw.Draw(out)
    for a, b in lines:
        pts = np.linspace(np.asarray(a, float), np.asarray(b, float), 24)   # sampled: clip per point
        px, ok = to_px(pts)
        for k in range(len(pts) - 1):
            if ok[k] and ok[k + 1]:
                draw.line([tuple(px[k]), tuple(px[k + 1])], fill=(0, 230, 255), width=4)
    from PIL import ImageFont
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", max(18, size // 40))
    except OSError:
        font = ImageFont.load_default()
    for box, rgb, label in ([(mark, (255, 0, 255), None)] if mark is not None else []) + list(marks):
        lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        px, ok = to_px(corners)
        if ok.all():
            r = [px[:, 0].min(), px[:, 1].min(), px[:, 0].max(), px[:, 1].max()]
            draw.rectangle(r, outline=rgb, width=mark_width)
            if label:
                tb = draw.textbbox((r[0], r[1]), label, font=font)
                y = max(0, r[1] - (tb[3] - tb[1]) - 10)
                draw.rectangle([r[0], y, r[0] + tb[2] - tb[0] + 10, y + tb[3] - tb[1] + 8], fill=rgb)
                draw.text((r[0] + 5, y + 2), label, fill="white", font=font)
    return out


def view_of(img, box, margin=0.3, size=1024, image=None, fov_range=(25.0, 80.0), lines=(), mark_width=3):
    """look_at sized to show box plus margin metres around it, with the box outlined."""
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    centre = (lo + hi) / 2
    dist = float(np.linalg.norm(centre - np.asarray(img["position"])))
    half = np.linalg.norm(hi - lo) / 2 + margin
    fov = float(np.clip(2 * np.degrees(np.arctan2(half, dist)), *fov_range))
    return look_at(img, centre, fov, size, image, mark=box, lines=lines, mark_width=mark_width), fov


def ensure_extracted(e57_path, images, dest):
    """Write the JPEGs for these image records if not already on disk, and fill in their paths."""
    from .e57 import panoramas
    dest = Path(dest)
    missing = {i["index"] for i in images if not i.get("path") or not Path(i["path"]).exists()}
    if missing:
        done = {r["index"]: r["path"] for r in panoramas(e57_path, dest, only=missing) if "path" in r}
        for i in images:
            if i["index"] in done:
                i["path"] = done[i["index"]]
    return images
