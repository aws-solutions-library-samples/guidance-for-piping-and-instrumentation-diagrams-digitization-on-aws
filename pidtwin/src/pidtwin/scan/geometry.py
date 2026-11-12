"""Surface primitives for building synthetic plant models, sampled as points with normals.

Every primitive returns (points, normals), both (n, 3) float arrays in metres, sampled uniformly
over its area at `density` points per square metre. Model collects primitives with a colour and a
label (the component they belong to), so a synthetic scan carries per-point ground truth.
"""
import numpy as np

TAU = 2 * np.pi


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def frame(w):
    """Two unit vectors u, v perpendicular to w (and to each other)."""
    w = unit(w)
    a = np.array([0.0, 0.0, 1.0]) if abs(w[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = unit(np.cross(w, a))
    return u, np.cross(w, u)


def _count(rng, area, density):
    return int(rng.poisson(area * density))


def cylinder(rng, density, p0, p1, r, caps=False):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    axis = p1 - p0
    length = np.linalg.norm(axis)
    w = axis / length
    u, v = frame(w)
    n = _count(rng, TAU * r * length, density)
    t, a = rng.random(n) * length, rng.random(n) * TAU
    nrm = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
    pts = p0 + t[:, None] * w + r * nrm
    if not caps:
        return pts, nrm
    c0, n0 = disc(rng, density, p0, -w, r)
    c1, n1 = disc(rng, density, p1, w, r)
    return np.vstack([pts, c0, c1]), np.vstack([nrm, n0, n1])


def disc(rng, density, c, normal, r_out, r_in=0.0):
    u, v = frame(normal)
    n = _count(rng, np.pi * (r_out ** 2 - r_in ** 2), density)
    rr = np.sqrt(r_in ** 2 + rng.random(n) * (r_out ** 2 - r_in ** 2))
    a = rng.random(n) * TAU
    pts = np.asarray(c, float) + (rr * np.cos(a))[:, None] * u + (rr * np.sin(a))[:, None] * v
    return pts, np.tile(unit(normal), (n, 1))


def ring(rng, density, c, axis, r_out, thickness, r_in):
    """A flange-like annular cylinder: outer rim plus both faces, centred on c."""
    w = unit(axis)
    c = np.asarray(c, float)
    p, n = cylinder(rng, density, c - w * thickness / 2, c + w * thickness / 2, r_out)
    f0, n0 = disc(rng, density, c - w * thickness / 2, -w, r_out, r_in)
    f1, n1 = disc(rng, density, c + w * thickness / 2, w, r_out, r_in)
    return np.vstack([p, f0, f1]), np.vstack([n, n0, n1])


def rect(rng, density, c, normal, up, w, h):
    """Flat rectangle; also returns (s, t) in [0, 1] across width and height for texturing."""
    nrm = unit(normal)
    up = unit(np.asarray(up, float) - np.dot(up, nrm) * nrm)
    right = np.cross(up, nrm)
    n = _count(rng, w * h, density)
    s, t = rng.random(n), rng.random(n)
    pts = np.asarray(c, float) + ((s - 0.5) * w)[:, None] * right + ((t - 0.5) * h)[:, None] * up
    return pts, np.tile(nrm, (n, 1)), s, t


def box(rng, density, c, size, axes=None):
    """Axis-aligned box (or oriented by the 3x3 `axes`, rows = local x, y, z)."""
    axes = np.eye(3) if axes is None else np.asarray(axes, float)
    c, size = np.asarray(c, float), np.asarray(size, float)
    out_p, out_n = [], []
    for i in range(3):
        j, k = [x for x in range(3) if x != i]
        for sgn in (-1, 1):
            p, n, _, _ = rect(rng, density, c + sgn * axes[i] * size[i] / 2, sgn * axes[i], axes[k],
                              size[j], size[k])
            out_p.append(p); out_n.append(n)
    return np.vstack(out_p), np.vstack(out_n)


def torus(rng, density, center, a, b, bend_r, r, angle):
    """Pipe bend: sweep a circle of radius r around center at bend radius bend_r, starting along
    unit vector a (centre -> start of the bend) and turning towards unit vector b by `angle`."""
    a, b = unit(a), unit(b)
    axis = unit(np.cross(a, b))
    n = _count(rng, TAU * r * bend_r * angle, density)
    # area element is proportional to (bend_r + r cos theta): rejection-sample theta
    th = np.empty(0)
    while th.size < n:
        cand = rng.random(2 * n + 16) * TAU
        keep = rng.random(cand.size) * (bend_r + r) < bend_r + r * np.cos(cand)
        th = np.concatenate([th, cand[keep]])
    th, ph = th[:n], rng.random(n) * angle
    radial = np.cos(ph)[:, None] * a + np.sin(ph)[:, None] * b
    nrm = np.cos(th)[:, None] * radial + np.sin(th)[:, None] * axis
    return np.asarray(center, float) + bend_r * radial + r * nrm, nrm


def head(rng, density, c, axis, r, depth):
    """Ellipsoidal vessel head (semi-axes r, r, depth) bulging along axis from c."""
    w = unit(axis)
    u, v = frame(w)
    area = TAU * r * r * (1 + (depth / r) ** 1.6) / 2  # rough, only sets the point count
    n = _count(rng, area, density)
    z = rng.random(n)
    a = rng.random(n) * TAU
    s = np.sqrt(1 - z ** 2)
    loc = np.stack([r * s * np.cos(a), r * s * np.sin(a), depth * z], 1)
    nl = loc / np.array([r * r, r * r, depth * depth])
    m = np.stack([u, v, w])
    nrm = nl @ m
    return np.asarray(c, float) + loc @ m, nrm / np.linalg.norm(nrm, axis=1, keepdims=True)


def cone(rng, density, p0, p1, r0, r1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    axis = p1 - p0
    length = np.linalg.norm(axis)
    w = axis / length
    u, v = frame(w)
    slant = np.hypot(length, r0 - r1)
    n = _count(rng, np.pi * (r0 + r1) * slant, density)
    # radius varies linearly; sample t with density proportional to radius
    q = rng.random(n)
    t = q if r0 == r1 else (np.sqrt(r0 ** 2 + q * (r1 ** 2 - r0 ** 2)) - r0) / (r1 - r0)
    rad = r0 + (r1 - r0) * t
    a = rng.random(n) * TAU
    radial = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
    nrm = radial * length / slant + w * (r0 - r1) / slant
    return p0 + (t * length)[:, None] * w + rad[:, None] * radial, nrm


class Model:
    """Points sampled from primitives, with colour and component label per point."""

    def __init__(self, seed=0, density=40_000):
        self.rng = np.random.default_rng(seed)
        self.density = density
        self.parts = []    # (points, normals, rgb (n, 3) uint8, label)
        self.labels = []   # label names; index 0 is "background"
        self.label_index = {"background": 0}
        self.labels.append("background")

    def label(self, name):
        if name not in self.label_index:
            self.label_index[name] = len(self.labels)
            self.labels.append(name)
        return self.label_index[name]

    def add(self, label, colour, prim, *args, density=None, **kw):
        p, n = prim(self.rng, density or self.density, *args, **kw)[:2]
        rgb = np.tile(np.asarray(colour, np.uint8), (len(p), 1))
        self.parts.append((p, n, rgb, self.label(label)))

    def add_textured(self, label, p, n, rgb):
        self.parts.append((p, n, rgb, self.label(label)))

    def arrays(self):
        p = np.vstack([x[0] for x in self.parts])
        n = np.vstack([x[1] for x in self.parts])
        rgb = np.vstack([x[2] for x in self.parts])
        lab = np.concatenate([np.full(len(x[0]), x[3], np.int32) for x in self.parts])
        return p, n, rgb, lab
