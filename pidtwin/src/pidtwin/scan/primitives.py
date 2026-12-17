"""Geometric primitives for photo-first scene graphs: point cloud -> ground, planes, cylinders, leftovers.

The pipe network under pidtwin.scan.photofirst (real scans with photos). For scans without photos,
segment.py builds the whole scene graph from geometry.

Deliberately no trained network, matching the digitizer's no-training-data approach. Plant piping
is overwhelmingly cylinders, and the things that are not cylinders are mostly big planes (grade,
decks, walls, vessel shells seen flat) - so fitting those two primitives and keeping whatever
survives gets most of the way, and the leftover clusters are what a vision model is asked about
later.

Order matters: ground and large planes come off first, because they are what a cylinder fitter
most often latches onto by mistake, and removing them leaves far fewer points to search. But they
are not allowed to take pipe with them. Measured on a real plant scan, ground and plane
fitting between them claimed 40% of the points whose own neighbourhood fits a cylinder - grade
tolerance swallowing pipe that runs near it, and planes sweeping along the flank of a wide pipe,
which is locally flat. So the local fit runs first and the points it calls cylindrical are held
back from both.

Fitting is seeded from point normals rather than from random triples. A plane needs one seed point
(the plane through it with its normal) and a cylinder needs one seed patch, so a surface holding a
few percent of the points is found in tens of trials instead of the tens of thousands that random
3-point RANSAC would need.
"""
from dataclasses import asdict, dataclass, field

import numpy as np

GROUND, PLANE, CYLINDER = "ground", "plane", "cylinder"


@dataclass
class Primitive:
    kind: str
    index: int
    n_points: int
    rms: float                               # metres from the fitted surface
    axis: list[float] | None = None          # cylinder axis, or plane normal
    point: list[float] | None = None         # a point on the axis, or on the plane
    radius: float | None = None
    length: float | None = None
    ends: list[list[float]] | None = None     # cylinder axis endpoints, in site metres
    coverage: float | None = None            # fraction of the circumference seen
    occupancy: float | None = None           # fraction of the surface grid holding a point
    extent: list[float] | None = None        # plane size, metres

    def dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class Segmentation:
    label: np.ndarray                        # (N,) int32 index into primitives, -1 = leftover
    primitives: list[Primitive] = field(default_factory=list)

    def of(self, kind):
        return [p for p in self.primitives if p.kind == kind]

    def leftover(self):
        return self.label < 0

    def summary(self):
        out = {k: len(self.of(k)) for k in (GROUND, PLANE, CYLINDER)}
        out["leftover_points"] = int(self.leftover().sum())
        out["assigned_fraction"] = round(float((self.label >= 0).mean()), 4)
        return out


def basis(axis):
    """Two unit vectors spanning the plane perpendicular to axis."""
    a = axis / np.linalg.norm(axis)
    tmp = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, tmp)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def estimate_normals(xyz, k=16, chunk=200_000):
    """Unit normals from the smallest principal direction of each point's k nearest neighbours.

    Only needed for files that ship without them; merged registered exports often carry vendor normals,
    and LAS/LAZ never do. Sign is arbitrary here, so every test on a normal uses its absolute value.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(xyz)
    out = np.empty((len(xyz), 3), np.float32)
    for i in range(0, len(xyz), chunk):
        _, idx = tree.query(xyz[i:i + chunk], k=k, workers=-1)
        p = xyz[idx] - xyz[idx].mean(1, keepdims=True)
        w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", p, p))
        out[i:i + chunk] = v[:, :, 0]
    return out


def fit_plane(xyz):
    c = xyz.mean(0)
    _, _, vt = np.linalg.svd(xyz - c, full_matrices=False)
    return vt[2], c


def fit_cylinder(xyz, nrm):
    """Axis from the normals, then a circle in the cross section.

    On a cylinder every normal is perpendicular to the axis, so the normals span a plane and the
    axis is the direction they leave empty - the smallest eigenvector of their scatter matrix. The
    two larger eigenvalues tell us whether this is really a cylinder: on a plane all normals are
    parallel, which leaves two directions empty instead of one.
    """
    w, v = np.linalg.eigh(nrm.T @ nrm)
    axis, spread = v[:, 0], (w[1] / w[2] if w[2] > 0 else 0.0)
    u, vv = basis(axis)
    p2 = np.column_stack([xyz @ u, xyz @ vv])
    # algebraic circle fit: |p - c|^2 = r^2  ->  2*cx*x + 2*cy*y + (r^2 - |c|^2) = x^2 + y^2
    A = np.column_stack([2 * p2[:, 0], 2 * p2[:, 1], np.ones(len(p2))])
    sol, *_ = np.linalg.lstsq(A, (p2 ** 2).sum(1), rcond=None)
    centre2 = sol[:2]
    radius = float(np.sqrt(max(sol[2] + centre2 @ centre2, 1e-12)))
    return axis, centre2[0] * u + centre2[1] * vv, radius, float(spread)


def _frames(axis):
    """Per-row orthonormal bases perpendicular to each axis in an (N, 3) array."""
    tmp = np.where(np.abs(axis[:, :1]) < 0.9, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    u = np.cross(axis, tmp)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    return u, np.cross(axis, u)


def local_fit(xyz, nrm, ks=(18, 40, 80), radius_range=(0.01, 0.8), chunk=100_000):
    """Per-point axis, radius, axis point and residual, from each point's nearest neighbours.

    This exists because seeding from a sphere patch does not survive clutter: a 0.3 m ball in a
    process unit holds a pipe, its support, its neighbour and a bit of grating, and the cylinder
    fitted to that mixture had 60-250 mm residuals on real data - so the grow step started from
    nonsense and the pipe was never found. A nearest-neighbour patch stays on one surface, so every
    point gets an honest local estimate and its residual says whether its own neighbourhood is
    cylindrical at all. Only points that pass that test are used as seeds.

    It is multi-scale because one neighbourhood size cannot see every pipe. Curvature only shows up
    once the patch's sagitta clears the thickness of the surface itself, which in a cloud merged
    from many viewpoints is 3-5 mm: an 18-neighbour patch spans about 7 cm at 3 cm spacing, where a
    400 mm pipe bows by 3 mm and so reads as flat, while an 80-neighbour patch spans 15 cm and
    bows by 12 mm. Large pipe needs the wide scale, small pipe needs the narrow one or the patch
    runs off onto its neighbours - so each point keeps whichever scale fitted it best.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(xyz)
    best = None
    for k in ks:
        got = _local_fit_k(xyz, nrm, tree, k, chunk)
        in_range = (got[1] >= radius_range[0]) & (got[1] <= radius_range[1])
        got[3][~in_range] = np.inf                       # an out-of-range radius is no estimate
        if best is None:
            best = got
            continue
        take = got[3] < best[3]
        for b, g in zip(best, got):
            b[take] = g[take]
    return best


def _local_fit_k(xyz, nrm, tree, k, chunk):
    n = len(xyz)
    axis = np.empty((n, 3))
    radius, resid = np.empty(n), np.empty(n)
    point = np.empty((n, 3))
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        _, idx = tree.query(xyz[s:e], k=k, workers=-1)
        nb = nrm[idx]
        _, vec = np.linalg.eigh(np.einsum("mki,mkj->mij", nb, nb))
        a = vec[:, :, 0]
        u, v = _frames(a)
        rel = xyz[idx] - xyz[s:e][:, None, :]
        x = np.einsum("mki,mi->mk", rel, u)
        y = np.einsum("mki,mi->mk", rel, v)
        # algebraic circle fit per point, solved as batched 3x3 normal equations
        A = np.stack([2 * x, 2 * y, np.ones_like(x)], -1)
        b = x ** 2 + y ** 2
        sol = np.linalg.solve(np.einsum("mki,mkj->mij", A, A) + 1e-9 * np.eye(3),
                              np.einsum("mki,mk->mi", A, b)[..., None])[..., 0]
        cx, cy = sol[:, 0], sol[:, 1]
        r = np.sqrt(np.maximum(sol[:, 2] + cx ** 2 + cy ** 2, 0.0))
        d = np.hypot(x - cx[:, None], y - cy[:, None])
        axis[s:e], radius[s:e] = a, r
        point[s:e] = xyz[s:e] + cx[:, None] * u + cy[:, None] * v
        resid[s:e] = np.sqrt(((d - r[:, None]) ** 2).mean(1))
    return [axis, radius, point, resid]


def _cylinder_frame(axis, point, xyz):
    """Distance from the axis, position along it, and angle around it."""
    u, v = basis(axis)
    d = xyz - point
    x, y = d @ u, d @ v
    return np.hypot(x, y), d @ axis, np.arctan2(y, x)


def _span(angle):
    """Rotate angles so the arc they cover is contiguous, and return that arc's width.

    Angles wrap at +-pi, so a pipe seen across that seam looks like two far-apart groups. The
    widest empty gap is the part nobody saw, and everything else is the arc that was.
    """
    s = np.sort(angle)
    gaps = np.diff(np.concatenate([s, s[:1] + 2 * np.pi]))
    k = int(np.argmax(gaps))
    return (angle - s[(k + 1) % len(s)]) % (2 * np.pi), float(2 * np.pi - gaps[k])


def _occupancy(t, angle, radius, cell=0.06):
    """Fraction of the cells on the cylinder's surface that actually hold a point.

    This is what separates pipe from a scatter of unrelated points that happen to fall inside the
    radius band: a real pipe surface fills its (along the axis, around the axis) grid, while a
    sparse shell of noise leaves most cells empty however good its circle residual looks.
    """
    rot, span = _span(angle)
    nt = max(1, int(np.ceil(np.ptp(t) / cell)))
    na = max(1, int(np.ceil(span * max(radius, 1e-3) / cell)))
    it = np.minimum((t - t.min()) / cell, nt - 1).astype(np.int64)
    ia = np.minimum(rot / max(span, 1e-9) * na, na - 1).astype(np.int64)
    return float(len(np.unique(it * na + ia)) / (nt * na)), span / (2 * np.pi)


def _runs(t, order, gap):
    """Split sorted axial positions into runs separated by more than gap."""
    cut = np.flatnonzero(np.diff(t[order]) > gap) + 1
    return np.split(order, cut)


def ground(cloud, band=1.0, tol=0.04, slope=0.3, refits=2, protect=None):
    """The walking surface: a plane fitted to the lowest band, kept only where the normal is up.

    Grade in a process unit is near flat but not level, so this fits a plane rather than slicing at
    a height. The normal test keeps the kerb and the bottom of a vessel skirt out of it - and it is
    applied before the first fit as well, because anything vertical standing on the grade reaches
    into the search band and would otherwise tilt the plane it is standing on.
    """
    z = cloud.xyz[:, 2]
    seed = z <= z.min() + band
    if protect is not None:
        seed = seed & ~protect
    up = None if cloud.normal is None else np.abs(cloud.normal[:, 2]) >= 1 - slope
    if up is not None and (seed & up).sum() >= 100:
        seed = seed & up
    if seed.sum() < 100:                         # an area above grade (a rack, a platform): no ground
        return np.zeros(len(z), bool), np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, float(z.min())]), 0.0
    normal, point = fit_plane(cloud.xyz[seed])
    for _ in range(refits):                      # tighten onto the surface it just found
        if normal[2] < 0:
            normal = -normal
        mask = np.abs((cloud.xyz - point) @ normal) <= tol
        if up is not None:
            mask &= np.abs(cloud.normal @ normal) >= 1 - slope
        if mask.sum() < 100:
            break
        normal, point = fit_plane(cloud.xyz[mask])
    if normal[2] < 0:
        normal = -normal
    dist = (cloud.xyz - point) @ normal
    mask = np.abs(dist) <= tol
    if up is not None:
        mask &= np.abs(cloud.normal @ normal) >= 1 - slope
    if protect is not None:
        mask &= ~protect
    return mask, normal, point, float(np.sqrt((dist[mask] ** 2).mean())) if mask.any() else 0.0


def extract_planes(xyz, nrm, free, min_points=2000, tol=0.03, max_planes=30, trials=400, rng=None):
    """Seeded RANSAC planes: a candidate is the plane through a seed point with its own normal."""
    rng = np.random.default_rng(0 if rng is None else rng)
    found = []
    for _ in range(max_planes):
        pool = np.flatnonzero(free)
        if len(pool) < min_points:
            break
        best = None
        for seed in rng.choice(pool, size=min(trials, len(pool)), replace=False):
            n = nrm[seed]
            inl = free & (np.abs((xyz - xyz[seed]) @ n) <= tol) & (np.abs(nrm @ n) >= 0.9)
            if best is None or inl.sum() > best[0].sum():
                best = (inl, n)
        inl = best[0]
        if inl.sum() < min_points:
            break
        n, c = fit_plane(xyz[inl])                       # refit on the inliers
        inl = free & (np.abs((xyz - c) @ n) <= tol) & (np.abs(nrm @ n) >= 0.9)
        if inl.sum() < min_points:
            break
        u, v = basis(n)
        d = xyz[inl] - c
        found.append((inl, n, c, float(np.sqrt((((xyz[inl] - c) @ n) ** 2).mean())),
                      [float(np.ptp(d @ u)), float(np.ptp(d @ v))]))
        free = free & ~inl
    return found, free


def extract_cylinders(xyz, nrm, free, local=None, seed_resid=0.0025, tol=0.008, ang_tol=0.35,
                      gap=0.25, min_points=150, min_length=0.3, radius_range=(0.01, 0.8),
                      min_coverage=0.18, min_occupancy=0.35, cell=0.06, max_rms=0.006,
                      min_spread=0.05, claim=2.5, trials=4000, refits=3, rng=None, on_reject=None):
    """Grow a cylinder from each seed patch, keep the ones that look like pipe.

    A seed patch is one point's neighbourhood; the fit is then grown over the whole free cloud -
    which is what lets a 12 m rack run come out as one primitive - and cut at axial gaps, so a
    flange or a valve interrupting the run ends the segment. That matches the graph convention,
    where a pipe segment runs between two adjacent non-pipe nodes.

    What separates pipe from coincidence here is occupancy, not the circle residual. In a cloud
    merged from many viewpoints a real pipe surface is a few millimetres thick, because each
    viewpoint's copy of it is registered slightly differently - measured at 3-5 mm rms on a real
    merged export. So the residual cap only has to be loose enough not to throw real pipe away,
    and the test that does the work is whether the points fill the surface they claim to lie on:
    along any 4 m line in a dense unit there are plenty of unrelated surfaces the right distance
    from some axis, but they cover that cylinder thinly and in patches.
    """
    found = []
    if local is None:
        local = local_fit(xyz, nrm)
    lax, lrad, lpt, lres = local
    ok = (free & (lres <= seed_resid) & (lrad >= radius_range[0]) & (lrad <= radius_range[1]))
    order = np.flatnonzero(ok)
    order = order[np.argsort(lres[order])]          # cleanest local neighbourhoods first
    for seed in order[:trials]:
        if not free[seed]:
            continue
        axis, point, radius = lax[seed], lpt[seed], lrad[seed]
        sel, spread, why = None, 0.0, None
        for _ in range(refits):
            d, t, _ = _cylinder_frame(axis, point, xyz)
            cand = free & (np.abs(d - radius) <= tol) & (np.abs(nrm @ axis) <= ang_tol)
            idx = np.flatnonzero(cand)
            if len(idx) < min_points:
                why = "points"
                break
            run = _runs(t, idx[np.argsort(t[idx])], gap)
            sel = next((r for r in run if seed in r), max(run, key=len))
            if len(sel) < min_points:
                why = "points"
                break
            axis, point, radius, spread = fit_cylinder(xyz[sel], nrm[sel])
            if not radius_range[0] <= radius <= radius_range[1]:
                why = "radius"
                break
        if sel is None or why in ("points", "radius"):
            if on_reject is not None:
                on_reject(dict(reason=why, radius=float(radius), length=0.0, coverage=0.0,
                               occupancy=0.0, rms=0.0, spread=spread, n=0 if sel is None else len(sel)))
            continue
        d, t, ang = _cylinder_frame(axis, point, xyz[sel])
        length, rms = float(np.ptp(t)), float(np.sqrt(((d - radius) ** 2).mean()))
        occ, cover = _occupancy(t, ang, radius, cell)
        why = ("length" if length < min_length else "coverage" if cover < min_coverage
                      else "occupancy" if occ < min_occupancy else "rms" if rms > max_rms
                      else "spread" if spread < min_spread else None)
        if why:
            if on_reject is not None:
                on_reject(dict(reason=why, radius=radius, length=length, coverage=cover,
                               occupancy=occ, rms=rms, spread=spread, n=len(sel)))
            continue
        # claim the halo too: a merged-cloud surface is a few mm thick, so points just outside the
        # fitting band belong to this pipe, and left free they seeded duplicate fits of it (27
        # coaxial overlapping pairs among 104 cylinders on the real block)
        dall, tall, _ = _cylinder_frame(axis, point, xyz)
        halo = free & (np.abs(dall - radius) <= claim * tol) & (tall >= t.min()) & (tall <= t.max())
        sel = np.union1d(sel, np.flatnonzero(halo))
        found.append((sel, axis, point + t.min() * axis, radius, length, cover, occ, rms,
                      [(point + t.min() * axis).tolist(), (point + t.max() * axis).tolist()]))
        free = free.copy()
        free[sel] = False
    return found, free


def segment(cloud, ground_kw=None, plane_kw=None, cylinder_kw=None, normals=True,
            protect_radius=(0.02, 0.35), seed_resid=0.0025):
    """Ground, then planes, then cylinders. Returns labels into a list of primitives."""
    xyz = cloud.xyz.astype(np.float64)
    nrm = cloud.normal if (normals and cloud.normal is not None) else estimate_normals(cloud.xyz)
    nrm = nrm.astype(np.float64)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    label, prims = np.full(len(xyz), -1, np.int32), []

    local = local_fit(xyz, nrm)
    lrad, lres = local[1], local[3]
    pipey = (lres <= seed_resid) & (lrad >= protect_radius[0]) & (lrad <= protect_radius[1])

    mask, n, c, rms = ground(cloud, protect=pipey, **(ground_kw or {}))
    free = ~mask
    label[mask] = 0
    prims.append(Primitive(GROUND, 0, int(mask.sum()), round(rms, 5),
                           axis=n.tolist(), point=c.tolist()))

    planes, _ = extract_planes(xyz, nrm, free & ~pipey, **(plane_kw or {}))
    for inl, n, c, rms, extent in planes:
        label[inl] = len(prims)
        free = free & ~inl
        prims.append(Primitive(PLANE, len(prims), int(inl.sum()), round(rms, 5),
                               axis=n.tolist(), point=c.tolist(),
                               extent=[round(e, 3) for e in extent]))

    cyls, free = extract_cylinders(xyz, nrm, free, local=local, **(cylinder_kw or {}))
    for sel, axis, base, radius, length, cover, occ, rms, ends in cyls:
        label[sel] = len(prims)
        prims.append(Primitive(CYLINDER, len(prims), len(sel), round(rms, 5),
                               axis=axis.tolist(), point=base.tolist(), radius=round(radius, 4),
                               length=round(length, 3), coverage=round(cover, 3),
                               occupancy=round(occ, 3),
                               ends=[[round(v, 3) for v in e] for e in ends]))
    return Segmentation(label, prims)
