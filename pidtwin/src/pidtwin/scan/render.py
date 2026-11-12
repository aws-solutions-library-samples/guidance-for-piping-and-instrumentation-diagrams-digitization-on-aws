"""Orthographic point splatting with a depth buffer: views of a cloud or of one component."""
import numpy as np

# view name -> (right, up, towards viewer)
VIEWS = {
    "front": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),   # looking north
    "back": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "left": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),   # looking east
    "right": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "top": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
}


def render(xyz, rgb, view="front", px_per_m=200, max_px=1600, splat=1, bg=(255, 255, 255), highlight=None):
    """Return a PIL image of the points seen from `view` (name or (right, up, towards) vectors).
    highlight: boolean mask of points to tint red (context points are drawn faded)."""
    from PIL import Image
    right, up, towards = (np.asarray(v, float) for v in (VIEWS[view] if isinstance(view, str) else view))
    u, v, d = xyz @ right, xyz @ up, xyz @ towards
    u0, v0 = u.min(), v.min()
    scale = min(px_per_m, max_px / max(u.max() - u0, v.max() - v0, 1e-6))
    W = int((u.max() - u0) * scale) + 1 + 2 * splat
    H = int((v.max() - v0) * scale) + 1 + 2 * splat
    x = ((u - u0) * scale).astype(np.int64) + splat
    y = H - 1 - splat - ((v - v0) * scale).astype(np.int64)
    col = np.asarray(rgb, float) if rgb is not None else np.full((len(xyz), 3), 90.0)
    if highlight is not None:
        col = col.copy()
        col[~highlight] = 255 - (255 - col[~highlight]) * 0.35
        col[highlight] = col[highlight] * 0.5 + np.array([230, 30, 30]) * 0.5
    # every splat offset of every point, then the nearest per pixel wins
    offs = [(dx, dy) for dx in range(-splat, splat + 1) for dy in range(-splat, splat + 1)]
    pix = np.concatenate([(y + dy) * W + (x + dx) for dx, dy in offs])
    dd = np.tile(d, len(offs))
    order = np.lexsort((-dd, pix))
    first = order[np.r_[True, pix[order][1:] != pix[order][:-1]]]
    img = np.empty((H * W, 3), np.uint8)
    img[:] = bg
    img[pix[first]] = col[first % len(xyz)]
    img = img.reshape(H, W, 3)
    return Image.fromarray(img), {"scale": scale, "u0": u0, "v0": v0, "H": H, "W": W}
