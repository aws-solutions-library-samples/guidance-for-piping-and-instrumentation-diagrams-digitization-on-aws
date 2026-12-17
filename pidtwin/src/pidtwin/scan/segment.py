"""Segment a laser scan into a scene graph, from geometry alone (classify.py adds model labels and tags).

Works on a voxel-downsampled copy of the cloud (default 1 cm). Stages, in order:
1. floor      - the dominant low horizontal plane (RANSAC) is removed.
2. pipes      - every point estimates a local pipe axis (the direction its neighbours' normals are
                all perpendicular to) and fits a circle across it. Neighbours agreeing on axis,
                radius and centre grow into pipe pieces; growth follows long-radius bends. Pieces
                that are not round (box edges) are dropped; radii snap to standard pipe sizes. A
                spanning tree of each piece's axis points gives its centre line, and side branches.
3. rods/blobs - the rest splits into thin rods (tubing, stems, handwheels, rails) and blobs.
4. pipe ends  - attach to the blob they touch. Small blobs between pipe ends of one size are bends
                or tees; pipes inside a blob (bonnets, pump frames, support legs) join it; a short
                oversized pipe between two blobs is a valve body; a blob on a stub with nothing
                beyond (actuator, cap) is part of what it hangs off.
5. categories - equipment by size; a blob on two pipe ends is a valve, or a flange if thin; nozzle
                flanges join their equipment.
6. small bore - rods and the loose blobs they join form tubing networks: the instrument is the body
                on it, fed from equipment or from a tap on a pipe (the tap cuts the pipe).
7. graph      - pipe chains between components become pipe nodes; open ends become "end" nodes;
                networks with nothing but pipes on them (rails, frames) are dropped.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree

from ..graph.schema import Edge, Graph, Node
from .cloud import voxel_indices as voxel_downsample
from .sizes import PIPE_OD, nominal_size

DEFAULTS = {
    "voxel": 0.01,       # working resolution
    "k_normal": 16,      # neighbours for normals
    "k_axis": 40,        # neighbours for the local cylinder fit
    "r_min": 0.026,      # smallest pipe radius found as a cylinder (2"; smaller tubing is a rod)
    "r_max": 0.17,       # largest (12"); bigger shells are equipment
    "floor_tol": 0.025,  # points this close above the floor are floor
    "min_pipe_pts": 60,  # smallest pipe piece
}


@dataclass
class Pipe:
    idx: np.ndarray              # working-cloud point indices
    radius: float
    size: str | None
    poly: np.ndarray             # centre line, (n, 3)
    attach: list = field(default_factory=lambda: [None, None])  # per end: ("blob", b) / ("tee", t) / ("pipe", j, end)
    taps: list = field(default_factory=list)                   # (arc length, rod id)

    def end(self, k):
        """End point and outward direction of end k (0 = start, 1 = end)."""
        p = self.poly if k else self.poly[::-1]
        d = p[-1] - p[max(0, len(p) - 4)]
        n = np.linalg.norm(d)
        return p[-1], d / n if n > 0 else np.zeros(3)

    @property
    def length(self):
        return float(np.linalg.norm(np.diff(self.poly, axis=0), axis=1).sum())


# ---- 1. floor ----

def find_floor(P, tol, rng, iters=300):
    """Plane (n, d) with n.z > 0 of the dominant low horizontal surface, or None."""
    low = P[P[:, 2] <= np.percentile(P[:, 2], 30)]
    if len(low) < 100:
        return None
    sample = low[rng.choice(len(low), min(len(low), 30_000), replace=False)]
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n[2]) < 0.95:
            continue
        n = n if n[2] > 0 else -n
        cnt = int((np.abs(sample @ n - a @ n) < tol).sum())
        if cnt > best_n:
            best, best_n = (n, a @ n), cnt
    if best is None or best_n < 0.2 * len(sample):
        return None
    n, d = best
    inl = sample[np.abs(sample @ n - d) < tol]
    c = inl.mean(0)
    _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
    n = vt[2] if vt[2][2] > 0 else -vt[2]
    return n, c @ n


# ---- 2.-3. local geometry ----

def _frames(a):
    """Batched perpendicular unit vectors to the rows of a."""
    ref = np.where(np.abs(a[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    u = np.cross(a, ref)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return u, np.cross(a, u)


def _solve(A, b):
    return np.linalg.solve(A + 1e-12 * np.eye(A.shape[-1]), b[..., None])[..., 0]


def local_geometry(P, tree, cfg, chunk=100_000):
    """Normals (k_normal neighbours), position covariance eigenvalues and the local cylinder fit
    (k_axis neighbours) for every point."""
    n = len(P)
    normals = np.empty((n, 3))
    _, nb = tree.query(P, cfg["k_normal"], workers=-1)
    for s in range(0, n, chunk):
        X = P[nb[s:s + chunk]]
        X = X - X.mean(1, keepdims=True)
        normals[s:s + chunk] = np.linalg.eigh(np.einsum("ckj,ckl->cjl", X, X) / X.shape[1])[1][:, :, 0]
    _, nb2 = tree.query(P, cfg["k_axis"], workers=-1)
    axis, centre, evals_wide = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 3))
    radius, resid, curved = np.empty(n), np.empty(n), np.empty(n, bool)
    for s in range(0, n, chunk):
        idx = nb2[s:s + chunk]
        N = normals[idx]
        w, v = np.linalg.eigh(np.einsum("ckj,ckl->cjl", N, N) / N.shape[1])
        a = v[:, :, 0]
        curved[s:s + chunk] = (w[:, 1] > 0.04 * w[:, 2]) & (w[:, 0] < 0.35 * w[:, 1])
        u, vv = _frames(a)
        X = P[idx] - P[s:s + chunk, None]
        Xc = X - X.mean(1, keepdims=True)
        evals_wide[s:s + chunk] = np.linalg.eigvalsh(np.einsum("ckj,ckl->cjl", Xc, Xc) / Xc.shape[1])
        x, y = np.einsum("ckj,cj->ck", X, u), np.einsum("ckj,cj->ck", X, vv)
        # algebraic circle fit, then two Gauss-Newton steps on the geometric distance
        A = np.stack([x, y, np.ones_like(x)], 2)
        b = x * x + y * y
        sol = _solve(np.einsum("ckj,ckl->cjl", A, A), np.einsum("ckj,ck->cj", A, b))
        cx, cy = sol[:, 0] / 2, sol[:, 1] / 2
        r = np.sqrt(np.maximum(sol[:, 2] + cx * cx + cy * cy, 1e-12))
        for _ in range(2):
            dx, dy = x - cx[:, None], y - cy[:, None]
            d = np.maximum(np.hypot(dx, dy), 1e-9)
            e = d - r[:, None]
            J = np.stack([-dx / d, -dy / d, -np.ones_like(d)], 2)
            step = _solve(np.einsum("ckj,ckl->cjl", J, J), -np.einsum("ckj,ck->cj", J, e))
            cx, cy, r = cx + step[:, 0], cy + step[:, 1], np.abs(r + step[:, 2])
        e = np.hypot(x - cx[:, None], y - cy[:, None]) - r[:, None]
        axis[s:s + chunk], radius[s:s + chunk] = a, r
        resid[s:s + chunk] = np.sqrt((e * e).mean(1))
        centre[s:s + chunk] = P[s:s + chunk] + cx[:, None] * u + cy[:, None] * vv
    return {"normals": normals, "evals_wide": evals_wide, "nb": nb, "axis": axis, "centre": centre, "radius": radius,
            "resid": resid, "curved": curved}


# ---- 4. pipes ----

def grow_pipes(P, geo, cfg):
    """Connected pieces of points agreeing on a cylinder; returns a label per point (-1 = none)."""
    r, a, c = geo["radius"], geo["axis"], geo["centre"]
    cand = geo["curved"] & (r >= cfg["r_min"]) & (r <= cfg["r_max"]) & (geo["resid"] < np.maximum(0.004, 0.1 * r))
    nb = geo["nb"]
    i = np.repeat(np.arange(len(P)), nb.shape[1])
    j = nb.ravel()
    ok = cand[i] & cand[j] & (i != j)
    i, j = i[ok], j[ok]
    para = np.abs((a[i] * a[j]).sum(1)) > 0.97
    rmax = np.maximum(r[i], r[j])
    same_r = np.abs(r[i] - r[j]) < 0.12 * rmax + 0.002
    dc = c[i] - c[j]
    off = np.linalg.norm(dc - (dc * a[j]).sum(1, keepdims=True) * a[j], axis=1)
    keep = para & same_r & (off < 0.25 * rmax + 0.005)
    g = coo_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(len(P), len(P)))
    _, lab = connected_components(g, directed=False)
    lab = np.where(cand, lab, -1)
    ids, counts = np.unique(lab[lab >= 0], return_counts=True)
    big = ids[counts >= cfg["min_pipe_pts"]]
    remap = np.full(lab.max() + 2, -1)
    remap[big] = np.arange(len(big))
    return remap[lab]


def dist_to_poly(X, poly):
    """Distance of each point to a polyline, and the arc length of its nearest point on it."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    L = np.linalg.norm(ab, axis=1)
    cum = np.r_[0, np.cumsum(L)]
    best, arc = np.full(len(X), np.inf), np.zeros(len(X))
    for k in range(len(a)):
        t = np.clip(((X - a[k]) @ ab[k]) / max(L[k] ** 2, 1e-12), 0, 1)
        d = np.linalg.norm(X - (a[k] + t[:, None] * ab[k]), axis=1)
        m = d < best
        best[m], arc[m] = d[m], cum[k] + t[m] * L[k]
    return best, arc


def _components(X, radius, min_size=1):
    """Connected components of points closer than radius; label per point (-1 = too small)."""
    pairs = cKDTree(X).query_pairs(radius, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(X), len(X))) if len(pairs) \
        else coo_matrix((len(X), len(X)))
    _, lab = connected_components(g, directed=False)
    counts = np.bincount(lab)
    ok = counts >= min_size
    remap = np.full(len(counts), -1)
    remap[ok] = np.arange(ok.sum())
    return remap[lab]


def centre_line(C, r):
    """Longest path through a spanning tree of the voxelized axis points C; None if too short."""
    s = max(0.02, 0.6 * r)
    _, inv = np.unique(np.floor(C / s).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    nodes = np.zeros((inv.max() + 1, 3))
    np.add.at(nodes, inv, C)
    nodes /= np.bincount(inv)[:, None]
    if len(nodes) < 3:
        return None
    pairs = cKDTree(nodes).query_pairs(1.9 * s, output_type="ndarray")
    if not len(pairs):
        return None
    w = np.linalg.norm(nodes[pairs[:, 0]] - nodes[pairs[:, 1]], axis=1) + 1e-9
    T = minimum_spanning_tree(coo_matrix((w, (pairs[:, 0], pairs[:, 1])), shape=(len(nodes),) * 2))
    T = (T + T.T).tocsr()
    _, comp = connected_components(T, directed=False)
    start = int(np.nonzero(comp == np.bincount(comp).argmax())[0][0])

    def farthest(src):
        order, pred = breadth_first_order(T, src, directed=False)
        dist = np.zeros(len(nodes))
        for x in order[1:]:
            dist[x] = dist[pred[x]] + T[x, pred[x]]
        return int(order[np.argmax(dist[order])]), pred

    u, _ = farthest(start)
    v, pred = farthest(u)
    path = [v]
    while path[-1] != u:
        path.append(pred[path[-1]])
    poly = nodes[path[::-1]]
    if len(poly) < 2 or np.linalg.norm(np.diff(poly, axis=0), axis=1).sum() < max(2 * r, 0.06):
        return None
    return _smooth(poly)


def _smooth(poly, it=2):
    for _ in range(it):
        if len(poly) < 3:
            break
        poly = np.vstack([poly[:1], (poly[:-2] + 2 * poly[1:-1] + poly[2:]) / 4, poly[-1:]])
    return poly


def skeleton_paths(C, r, depth=0):
    """Centre lines of one pipe piece: the main path, then side branches (pipes joined at a tee).
    Returns [(poly, junction point on the parent path or None)]."""
    poly = centre_line(C, r)
    if poly is None:
        return []
    out = [(poly, None)]
    d, _ = dist_to_poly(C, poly)
    rest = C[d > 2.5 * r + 0.02]
    if depth < 3 and len(rest) > 30:
        lab = _components(rest, max(0.04, 1.5 * r), 30)
        for k in range(lab.max() + 1):
            for sub, _ in skeleton_paths(rest[lab == k], r, depth + 1)[:1]:
                ends = np.array([sub[0], sub[-1]])
                de, arc = dist_to_poly(ends, poly)
                near = int(de.argmin())
                if de[near] > 6 * r + 0.1:
                    continue
                sub = sub if near == 0 else sub[::-1]
                junction = _point_at(poly, arc[near])
                out.append((np.vstack([junction, sub]), junction))
    return out


def _point_at(poly, s):
    L = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(L)]
    k = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(L) - 1))
    t = (s - cum[k]) / max(L[k], 1e-12)
    return poly[k] + np.clip(t, 0, 1) * (poly[k + 1] - poly[k])


def _split_poly(poly, s):
    """Two polylines either side of arc length s."""
    L = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(L)]
    p = _point_at(poly, s)
    return np.vstack([poly[cum < s], p]), np.vstack([p, poly[cum > s]])


# ---- 6.-7. rods, blobs and the graph ----

class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def _extents(X):
    if len(X) < 3:
        return np.zeros(3), np.eye(3)
    c = X - X.mean(0)
    _, _, vt = np.linalg.svd(c[:: max(1, len(c) // 20_000)], full_matrices=False)
    proj = c @ vt.T
    return proj.max(0) - proj.min(0), vt


def _on_surface(P, part, host, tol):
    """Whether most points of `part` lie within tol of `host` (a piece of the same surface)."""
    near = P[host][np.all((P[host] > P[part].min(0) - 0.1) & (P[host] < P[part].max(0) + 0.1), 1)]
    if not len(near):
        return False
    d, _ = cKDTree(near).query(P[part])
    return (d < tol).mean() > 0.5


def segment(xyz, debug=False, **kw):
    """Scene graph from a point cloud (x, y, z in metres). Returns (Graph, info): info["index"] are the
    working-cloud points (indices into xyz) and info["labels"] the node id (or "") of each."""
    s = _Segmenter(xyz, {**DEFAULTS, **kw})
    s.fit_pipes()
    s.split_rest()
    s.attach_pipe_ends()
    s.junctions()
    s.absorb_internal_pipes()
    s.merge_bodies()
    s.categorize()
    s.nozzle_flanges()
    s.side_taps()
    s.small_bore()
    g, info = s.assemble()
    if debug:
        info["debug"] = s
    return g, info


class _Segmenter:
    """State shared by the stages of segment(): working points, pipes, blobs, tees."""

    def __init__(self, xyz, cfg):
        self.cfg, self.vox = cfg, cfg["voxel"]
        idx = voxel_downsample(xyz, self.vox)
        P = xyz[idx]
        self.floor = find_floor(P, cfg["floor_tol"], np.random.default_rng(0))
        if self.floor is not None:
            keep = P @ self.floor[0] - self.floor[1] > cfg["floor_tol"]
            idx, P = idx[keep], P[keep]
        self.floor_n, self.floor_d = self.floor if self.floor is not None else (np.array([0, 0, 1.0]), P[:, 2].min())
        self.height = P @ self.floor_n - self.floor_d
        self.idx, self.P = idx, P
        self.geo = local_geometry(P, cKDTree(P), cfg)
        self.owner = np.full(len(P), -1)  # pipe index per point
        self.pipes, self.tees, self.blobs, self.impulse = [], [], [], []
        self.uf = _UF()                   # pipe pieces joined end to end

    # ---- pipes ----

    def fit_pipes(self):
        P, geo, pipes = self.P, self.geo, self.pipes
        piece = grow_pipes(P, geo, self.cfg)
        for k in range(piece.max() + 1):
            m = np.nonzero(piece == k)[0]
            paths = skeleton_paths(geo["centre"][m], float(np.median(geo["radius"][m])))
            if not paths:
                continue
            dist = np.stack([dist_to_poly(P[m], p)[0] for p, _ in paths])
            near = dist.argmin(0)
            first = len(pipes)
            for pi, (poly, junction) in enumerate(paths):
                sel, d = m[near == pi], dist[pi][near == pi]
                if len(sel) < 10:
                    continue
                r = float(np.median(d))
                if np.median(np.abs(d - r)) > max(0.0028, 0.08 * r):
                    continue  # not round: box edges and corners fit small cylinders locally
                if np.linalg.norm(np.diff(poly, axis=0), axis=1).sum() < max(2 * r, 0.08):
                    continue
                pipes.append(Pipe(idx=sel, radius=r, size=nominal_size(r), poly=poly))
                self.owner[sel] = len(pipes) - 1
                if junction is not None and first < len(pipes) - 1:
                    self._branch(first, len(pipes) - 1, junction)
        self._absorb_cylinder_points()

    def _branch(self, main_i, branch_i, junction):
        """Side branch from pipe main_i: cut main at the junction and join all three at a tee."""
        t = len(self.tees)
        self.tees.append(junction)
        main = self.pipes[main_i]
        self.pipes[branch_i].attach[0] = ("tee", t)
        _, s = dist_to_poly(junction[None], main.poly)
        a, b = _split_poly(main.poly, s[0])
        if len(a) < 2 or len(b) < 2:
            return
        other = Pipe(idx=np.zeros(0, int), radius=main.radius, size=main.size, poly=b,
                     attach=[("tee", t), main.attach[1]])
        main.poly, main.attach[1] = a, ("tee", t)
        d2 = np.stack([dist_to_poly(self.P[main.idx], a)[0], dist_to_poly(self.P[main.idx], b)[0]])
        other.idx, main.idx = main.idx[d2[1] < d2[0]], main.idx[d2[1] >= d2[0]]
        self.pipes.append(other)
        self.owner[other.idx] = len(self.pipes) - 1

    def _absorb_cylinder_points(self):
        """Points the local fit missed (rims, ends, noisier patches) that lie on a pipe's cylinder."""
        rest = np.nonzero(self.owner < 0)[0]
        if not len(rest) or not self.pipes:
            return
        tree = cKDTree(self.P[rest])
        for pi, p in enumerate(self.pipes):
            cand = set()
            for x in p.poly:
                cand.update(tree.query_ball_point(x, p.radius + 0.03))
            cand = rest[np.array(sorted(cand), int)] if cand else np.zeros(0, int)
            cand = cand[self.owner[cand] < 0]
            if not len(cand):
                continue
            d, s = dist_to_poly(self.P[cand], p.poly)
            on = cand[(np.abs(d - p.radius) < max(0.008, 0.2 * p.radius)) & (s > 0) & (s < p.length)]
            self.owner[on] = pi
            p.idx = np.r_[p.idx, on]

    # ---- rods and blobs ----

    def split_rest(self):
        """Remaining points: thin rods (tubing, stems, handwheels) and blobs (everything else)."""
        P, vox = self.P, self.vox
        rest = np.nonzero(self.owner < 0)[0]
        w = self.geo["evals_wide"][rest]
        linear = ((w[:, 2] - w[:, 1]) > 0.75 * w[:, 2]) & (np.sqrt(np.maximum(w[:, 1], 0)) < 0.015)
        rod_pts, blob_pts = rest[linear], rest[~linear]
        blob_lab = _components(P[blob_pts], 1.8 * vox, 30)
        rod_lab = _components(P[rod_pts], 4 * vox, 5)
        self.blob_pts, self.blob_lab = blob_pts[blob_lab >= 0], blob_lab[blob_lab >= 0]
        self.rod_pts, self.rod_lab = rod_pts[rod_lab >= 0], rod_lab[rod_lab >= 0]
        n = int(self.blob_lab.max()) + 1 if len(self.blob_lab) else 0
        self.blobs = [{"idx": self.blob_pts[self.blob_lab == b], "ends": [], "merged": None, "cat": None}
                      for b in range(n)]
        self._split_at_rings()

    def _split_at_rings(self):
        """A ring-shaped blob around a pipe (a flange the pipe grew through, e.g. at a nozzle) cuts it."""
        for B in self.blobs:
            X = self.P[B["idx"]]
            if len(X) < 30 or _extents(X)[0][0] > 0.5:
                continue
            c = X.mean(0)
            for p in list(self.pipes):
                d, s = dist_to_poly(c[None], p.poly)
                if d[0] > 0.3 * p.radius or not (0.04 < s[0] < p.length - 0.04):
                    continue
                if np.percentile(dist_to_poly(X, p.poly)[0], 50) < 1.3 * p.radius:
                    continue  # hugs the pipe: not a ring around it
                a_poly, b_poly = _split_poly(p.poly, s[0])
                axis = _unit(a_poly[-1] - a_poly[-2])
                _, sp = dist_to_poly(self.P[p.idx], p.poly)
                in_ring = np.abs(sp - s[0]) < 0.6 * np.ptp(X @ axis) + 0.01
                q = Pipe(idx=p.idx[(sp > s[0]) & ~in_ring], radius=p.radius, size=p.size, poly=b_poly,
                         attach=[None, p.attach[1]])
                p.idx, p.poly, p.attach = p.idx[(sp <= s[0]) & ~in_ring], a_poly, [p.attach[0], None]
                self.owner[q.idx] = len(self.pipes)
                self.pipes.append(q)
                break

    def attach_pipe_ends(self):
        """Each free pipe end attaches to the blob it touches, else to another free end nearby."""
        pipes, blobs = self.pipes, self.blobs
        tree = cKDTree(self.P[self.blob_pts]) if len(self.blob_pts) else None
        for pi, p in enumerate(pipes):
            for k in (0, 1):
                if p.attach[k] is None and tree is not None:
                    hit = tree.query_ball_point(p.end(k)[0], p.radius + 0.05)
                    if len(hit) >= 5:
                        b = int(np.bincount(self.blob_lab[hit]).argmax())
                        p.attach[k] = ("blob", b)
                        blobs[b]["ends"].append((pi, k))
        for pi, p in enumerate(pipes):
            for k in (0, 1):
                if p.attach[k] is not None:
                    continue
                e = p.end(k)[0]
                for pj, q in enumerate(pipes):
                    if pj == pi or abs(q.radius - p.radius) > 0.25 * max(p.radius, q.radius):
                        continue
                    kk = next((kk for kk in (0, 1) if q.attach[kk] is None
                               and np.linalg.norm(q.end(kk)[0] - e) < 2 * p.radius + 0.04), None)
                    if kk is not None:
                        p.attach[k], q.attach[kk] = ("pipe", pj, kk), ("pipe", pi, k)
                        self.uf.union(pi, pj)
                        break

    def junctions(self):
        """Small blobs between pipe ends of one size: bends (two ends), tees (three or more)."""
        pipes = self.pipes
        for B in self.blobs:
            ends = B["ends"]
            if len(ends) < 2:
                continue
            rads = [pipes[pi].radius for pi, _ in ends]
            if max(rads) > 1.25 * min(rads):
                continue
            X = self.P[B["idx"]]
            ext, _ = _extents(X)
            od = 2 * max(rads)
            dirs = [pipes[pi].end(k)[1] for pi, k in ends]
            # pipe-like: every point lies on the extension of one of the pipes that end here
            off = np.full(len(X), np.inf)
            for (pi, k), t in zip(ends, dirs):
                v = X - pipes[pi].end(k)[0]
                off = np.minimum(off, np.linalg.norm(v - np.outer(v @ t, t), axis=1) - pipes[pi].radius)
            hugs = np.percentile(off, 95) < 0.4 * max(rads) + 0.01
            if not hugs and (ext[0] > 3.5 * od or ext[1] > (2.2 if len(ends) == 2 else 1.6) * od):
                continue  # a valve body with its flanges is wider than the pipe; a bend or tee is not
            if len(ends) == 2 and dirs[0] @ dirs[1] < -0.9 and not hugs:
                continue  # coaxial ends with something wider between them: a flange or valve
            if len(ends) == 2:
                (p0, k0), (p1, k1) = ends
                pipes[p0].attach[k0], pipes[p1].attach[k1] = ("pipe", p1, k1), ("pipe", p0, k0)
                self.uf.union(p0, p1)
                B["merged"] = ("pipe", p0)
            else:
                t = len(self.tees)
                self.tees.append(X.mean(0))
                for pi, k in ends:
                    pipes[pi].attach[k] = ("tee", t)
                B["merged"] = ("tee", t)

    def absorb_internal_pipes(self):
        """Pipes that are part of a blob: both ends on it (pump frame), short with the other end free
        (valve bonnet), or a vertical support leg from it down to the floor."""
        for pi, p in enumerate(self.pipes):
            on = [a for a in p.attach if a and a[0] == "blob"]
            host = on[0][1] if on else None
            free = any(a is None for a in p.attach)
            internal = (len(on) == 2 and on[0][1] == on[1][1]) or (len(on) == 1 and free and p.length < 0.5)
            low = [k for k in (0, 1) if p.end(k)[0] @ self.floor_n - self.floor_d < 0.15]
            if len(low) == 1 and abs(p.end(0)[1] @ self.floor_n) > 0.95:
                top = p.attach[1 - low[0]]
                if top and top[0] == "blob":
                    internal, host = True, top[1]
            if internal and host is not None and not self.blobs[host]["merged"]:
                self.blobs[host]["idx"] = np.r_[self.blobs[host]["idx"], p.idx]
                self._drop_pipe(pi)

    def _drop_pipe(self, pi):
        for a in self.pipes[pi].attach:
            if a and a != "absorbed" and a[0] == "blob":
                B = self.blobs[a[1]]
                B["ends"] = [(x, k) for x, k in B["ends"] if x != pi]
        self.pipes[pi].attach = ["absorbed", "absorbed"]

    def _merge(self, dst, src, via=None):
        """Merge blob src (and the pipe `via` between them) into blob dst."""
        D, S = self.blobs[dst], self.blobs[src]
        if via is not None:
            D["idx"] = np.r_[D["idx"], self.pipes[via].idx]
            self._drop_pipe(via)
        D["idx"] = np.r_[D["idx"], S["idx"]]
        for pi, k in S["ends"]:
            self.pipes[pi].attach[k] = ("blob", dst)
            D["ends"].append((pi, k))
        S["ends"], S["merged"] = [], ("blob", dst)

    def merge_bodies(self):
        """A short pipe between two blobs that is wider than the pipes either side is a valve body;
        a blob with nothing on its far side (bonnet + actuator, cap) is part of the other one."""
        changed = True
        while changed:
            changed = False
            for pi, p in enumerate(self.pipes):
                a0, a1 = p.attach
                if a0 == "absorbed" or not (a0 and a1 and a0[0] == a1[0] == "blob") or a0[1] == a1[1] \
                        or p.length > 0.6:
                    continue
                b0, b1 = a0[1], a1[1]
                ends0 = [x for x, _ in self.blobs[b0]["ends"] if x != pi]
                ends1 = [x for x, _ in self.blobs[b1]["ends"] if x != pi]
                others = [self.pipes[x].radius for x in ends0 + ends1]
                body = bool(ends0 and ends1) and p.radius > 1.15 * max(others)
                small = lambda b: len(self.blobs[b]["idx"]) < 3000
                appendage = (not ends1 and small(b1)) or (not ends0 and small(b0))
                if body or appendage:
                    dst, src = (b0, b1) if (body or not ends1) else (b1, b0)
                    self._merge(dst, src, via=pi)
                    changed = True

    def categorize(self):
        """Equipment by size; blobs on two or more pipe ends are valves, or flanges if thin; one end, a fitting."""
        for B in self.blobs:
            if B["merged"]:
                continue
            ext, _ = _extents(self.P[B["idx"]])
            if ext[1] > 0.4 and ext[2] > 0.3 and len(B["idx"]) > 3000:
                B["cat"] = "equipment"
            elif len(B["ends"]) >= 2:
                pi, k = B["ends"][0]
                along = self.P[B["idx"]] @ self.pipes[pi].end(k)[1]
                # flanges are a few cm thick; valve bodies are 18 cm or more face to face
                B["cat"] = "fitting" if np.percentile(along, 95) - np.percentile(along, 5) < 0.13 else "valve"
            elif len(B["ends"]) == 1:
                B["cat"] = "fitting"

    def nozzle_flanges(self):
        """A flange on equipment (joined by a short stub, or left with one pipe right next to it)
        is part of the equipment."""
        blobs, pipes = self.blobs, self.pipes
        for b, B in enumerate(blobs):
            if B["merged"] or B["cat"] != "fitting" or len(B["ends"]) != 2:
                continue
            for pi, k in list(B["ends"]):
                other = pipes[pi].attach[1 - k]
                if pipes[pi].length < 0.4 and other and other != "absorbed" and other[0] == "blob" \
                        and blobs[other[1]]["cat"] == "equipment":
                    self._merge(other[1], b, via=pi)
                    break
        eq = [b for b, B in enumerate(blobs) if B["cat"] == "equipment" and not B["merged"]]
        if not eq:
            return
        eq_pts = np.concatenate([blobs[b]["idx"] for b in eq])
        eq_of = np.concatenate([np.full(len(blobs[b]["idx"]), b) for b in eq])
        tree = cKDTree(self.P[eq_pts])
        for b, B in enumerate(blobs):
            if not B["merged"] and B["cat"] == "fitting" and len(B["ends"]) == 1:
                d, h = tree.query(self.P[B["idx"]])
                if d.min() < 0.35:
                    self._merge(int(eq_of[h[d.argmin()]]), b)

    def _live_pipe_points(self):
        pts = np.nonzero(self.owner >= 0)[0]
        return pts[[self.pipes[self.owner[x]].attach[0] != "absorbed" for x in pts]] if len(pts) else pts

    def side_taps(self):
        """An instrument on a tap: a small compact blob off the floor touching a pipe's side, away from its ends."""
        pts = self._live_pipe_points()
        if not len(pts):
            return
        tree = cKDTree(self.P[pts])
        for b, B in enumerate(self.blobs):
            if B["merged"] or B["cat"] or len(B["idx"]) < 60:
                continue
            ext, _ = _extents(self.P[B["idx"]])
            if ext[0] > 0.8 or ext[2] < 0.03 or self.height[B["idx"]].min() < 0.15:
                continue
            d, h = tree.query(self.P[B["idx"]], distance_upper_bound=1.8 * self.vox)
            hit = np.isfinite(d)
            if hit.sum() < 5:
                continue
            pi = int(np.bincount(self.owner[pts[h[hit]]]).argmax())
            s = float(np.median(dist_to_poly(self.P[B["idx"]][hit], self.pipes[pi].poly)[1]))
            if min(s, self.pipes[pi].length - s) >= 2 * self.pipes[pi].radius:
                B["cat"] = "instrument"
                self.pipes[pi].taps.append((s, b))

    def _root(self, b):
        while self.blobs[b]["merged"] and self.blobs[b]["merged"][0] == "blob":
            b = self.blobs[b]["merged"][1]
        return b

    def _rod_contacts(self):
        """Per rod: its points, the blobs it touches, and the pipes it touches with the contact points."""
        P, vox, blobs, pipes = self.P, self.vox, self.blobs, self.pipes
        point_blob = np.full(len(P), -1)
        for b, B in enumerate(blobs):
            if not B["merged"]:
                point_blob[B["idx"]] = b
        held = np.nonzero(point_blob >= 0)[0]
        tree = cKDTree(P[held]) if len(held) else None
        out = []
        for r in range(int(self.rod_lab.max()) + 1 if len(self.rod_lab) else 0):
            pts = self.rod_pts[self.rod_lab == r]
            R = P[pts]
            touch_b, touch_p = {}, {}
            if tree is not None:
                for hits in tree.query_ball_point(R, 3.5 * vox):
                    for h in hits:
                        touch_b[int(point_blob[held[h]])] = touch_b.get(int(point_blob[held[h]]), 0) + 1
            for pi, p in enumerate(pipes):  # close to a pipe's surface, by its centre line
                if p.attach[0] == "absorbed":
                    continue
                near = np.all((R > p.poly.min(0) - p.radius - 0.05) & (R < p.poly.max(0) + p.radius + 0.05), 1)
                if near.any():
                    close = dist_to_poly(R[near], p.poly)[0] < p.radius + 3 * vox
                    if close.sum() >= 2:
                        touch_p[pi] = R[near][close]
            out.append((pts, [b for b, n in touch_b.items() if n >= 2], touch_p))
        return out

    def small_bore(self):
        """Rods with the loose blobs they join (rings, bosses, instrument bodies) form small-bore
        networks, attached to hosts: equipment, valves, fittings, or taps on pipes."""
        blobs = self.blobs
        rods = self._rod_contacts()
        net = _UF()
        for r, (_, tb, _) in enumerate(rods):
            net.find(("rod", r))
            for b in tb:
                if blobs[self._root(b)]["cat"] is None:
                    net.union(("rod", r), ("blob", self._root(b)))
        networks = {}
        for r in range(len(rods)):
            networks.setdefault(net.find(("rod", r)), []).append(r)
        for members in networks.values():
            pts = np.concatenate([rods[r][0] for r in members])
            tb = sorted({self._root(b) for r in members for b in rods[r][1]})
            touch_p = {}
            for r in members:
                for pi, xs in rods[r][2].items():
                    touch_p.setdefault(pi, []).extend(xs)
            loose = [b for b in tb if blobs[b]["cat"] is None]
            fixed = [b for b in tb if blobs[b]["cat"] is not None]
            keeper = None
            inline = [b for b in fixed if blobs[b]["cat"] in ("valve", "fitting")]
            if loose and inline:
                for b in loose:  # actuator on a yoke, handwheel on a stem, the far side of a flange
                    blobs[b]["merged"] = ("blob", inline[0])
                keeper = inline[0]
            elif loose and (fixed or touch_p):
                keeper = self._instrument(loose, fixed, touch_p)
            elif len(fixed) >= 2:
                self.impulse += [(fixed[0], b) for b in fixed[1:]]
                keeper = fixed[0]
            elif len(tb) == 1:
                keeper = tb[0]
            if keeper is not None:
                blobs[keeper]["idx"] = np.r_[blobs[keeper]["idx"], pts]
        for b, B in enumerate(blobs):
            if B["merged"] and B["merged"][0] == "blob":
                tgt = self._root(b)
                blobs[tgt]["idx"] = np.r_[blobs[tgt]["idx"], B["idx"]]

    def _instrument(self, loose, fixed, touch_p):
        """The instrument(s) of a small-bore network; returns the blob that keeps the tubing points."""
        blobs = self.blobs
        host = next((b for b in fixed if blobs[b]["cat"] == "equipment"), None)
        bodies = []
        for b in loose:
            thin = _extents(self.P[blobs[b]["idx"]])[0][2] < 0.025
            if host is not None and (thin or _on_surface(self.P, blobs[b]["idx"], blobs[host]["idx"], 2.5 * self.vox)):
                blobs[b]["merged"] = ("blob", host)  # a sliver of the shell, cut off by an edge
            elif len(blobs[b]["idx"]) >= 400:
                bodies.append(b)
        rest = [b for b in loose if not blobs[b]["merged"] and b not in bodies]
        if not bodies and rest:
            bodies = [max(rest, key=lambda b: len(blobs[b]["idx"]))]
        if not bodies:
            return host
        main = max(bodies, key=lambda b: len(blobs[b]["idx"]))
        for b in rest:
            if b not in bodies:  # rings and bosses on the tubing belong to the instrument
                blobs[b]["merged"] = ("blob", main)
        for inst in bodies:
            blobs[inst]["cat"] = "instrument"
            self.impulse += [(b, inst) for b in fixed]
            for pi, xs in touch_p.items():
                s = float(np.median(dist_to_poly(np.array(xs), self.pipes[pi].poly)[1]))
                self.pipes[pi].taps.append((s, inst))
        return main

    # ---- graph ----

    def assemble(self):
        P, pipes, blobs = self.P, self.pipes, self.blobs
        nodes, edges, labels = [], [], np.full(len(P), "", dtype=object)
        count = {}

        def new(prefix, category, pts=None, pos=None, **kw):
            count[prefix] = count.get(prefix, 0) + 1
            nid = f"{prefix}{count[prefix]}"
            if pts is not None and len(pts):
                labels[pts] = nid
                pos = P[pts].mean(0)
            nodes.append(Node(id=nid, category=category, position=None if pos is None else np.round(pos, 3).tolist(), **kw))
            return nid

        blob_node = {}
        for b, B in enumerate(blobs):
            if not B["merged"] and B["cat"]:
                kw = {"type": "flange"} if B["cat"] == "fitting" and len(B["ends"]) >= 2 else {}
                blob_node[b] = new({"equipment": "E", "valve": "V", "fitting": "F", "instrument": "I"}[B["cat"]],
                                   B["cat"], B["idx"], attrs={"points": int(len(B["idx"]))}, **kw)
        tee_node = {t: new("T", "tee", pos=x) for t, x in enumerate(self.tees)}

        def target(a):
            if a and a != "absorbed" and a[0] in ("blob", "tee"):
                return blob_node.get(a[1]) if a[0] == "blob" else tee_node[a[1]]
            return None

        groups = {}
        for pi, p in enumerate(pipes):
            if p.attach[0] != "absorbed":
                groups.setdefault(self.uf.find(pi), []).append(pi)
        for members in groups.values():
            chain = self._chain(members)
            ends = [pipes[chain[0][0]].attach[chain[0][1]], pipes[chain[-1][0]].attach[1 - chain[-1][1]]]
            poly = np.vstack([pipes[pi].poly if k == 0 else pipes[pi].poly[::-1] for pi, k in chain])
            length = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())
            taps, offset = [], 0.0
            for pi, k in chain:
                p = pipes[pi]
                taps += [(offset + (s if k == 0 else p.length - s), inst) for s, inst in p.taps if inst in blob_node]
                offset += p.length
            taps.sort()
            a, b = target(ends[0]), target(ends[1])
            if not (a or b or taps):
                continue  # rails, frames, isolated runs: nothing on them
            size = next((pipes[pi].size for pi, _ in chain if pipes[pi].size), None)
            pts = np.concatenate([pipes[pi].idx for pi, _ in chain])
            arc = dist_to_poly(P[pts], poly)[1] if len(pts) else np.zeros(0)
            seq = [a or new("X", "end", pos=poly[0])]
            for s, inst in taps:
                tap = new("F", "fitting", type="instrument tap", pos=_point_at(poly, s))
                edges.append(Edge(src=tap, dst=blob_node[inst], kind="impulse"))
                seq.append(tap)
            seq.append(b or new("X", "end", pos=poly[-1]))
            cuts = [0.0] + [s for s, _ in taps] + [length + 1]
            for i, (u, v) in enumerate(zip(seq, seq[1:])):
                part = pts[(arc >= cuts[i]) & (arc < cuts[i + 1])]
                pipe = new("P", "pipe", part, pos=_point_at(poly, (cuts[i] + min(cuts[i + 1], length)) / 2),
                           nominal_size=size, attrs={"length_m": round(min(cuts[i + 1], length) - cuts[i], 2)})
                edges += [Edge(src=u, dst=pipe), Edge(src=pipe, dst=v)]
        for host, inst in self.impulse:
            if host in blob_node and inst in blob_node:
                edges.append(Edge(src=blob_node[host], dst=blob_node[inst], kind="impulse"))
        nodes, edges = _tidy(nodes, edges, labels)
        return Graph(source="scene", nodes=nodes, edges=edges), {"index": self.idx, "labels": labels, "points": P}

    def _chain(self, members):
        """Pipe pieces joined end to end, in order, as (piece, end it is entered at)."""
        pipes = self.pipes
        joined = lambda pi, k: pipes[pi].attach[k] and pipes[pi].attach[k] != "absorbed" and pipes[pi].attach[k][0] == "pipe"
        pi, k = next(((pi, k) for pi in members for k in (0, 1) if not joined(pi, k)), (members[0], 0))
        chain, seen = [], set()
        while pi not in seen:
            seen.add(pi)
            chain.append((pi, k))
            out = pipes[pi].attach[1 - k]
            if not (out and out != "absorbed" and out[0] == "pipe" and out[1] not in seen):
                break
            pi, k = out[1], out[2]
        return chain


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _tidy(nodes, edges, labels):
    """Drop tubing parts that came out as instruments, and networks with nothing on them."""
    for n in list(nodes):
        if n.category != "instrument" or (n.attrs.get("points") or 0) >= 200:
            continue
        links = [e for e in edges if n.id in (e.src, e.dst)]
        if not all(e.kind == "impulse" for e in links) or len(links) not in (1, 2):
            continue
        if len(links) == 1 and n.attrs["points"] >= 150:
            continue
        # one link: a nozzle or flange on what it hangs off; two: a fitting on the tubing between them
        edges = [e for e in edges if e not in links]
        if len(links) == 2:
            a, b = [e.dst if e.src == n.id else e.src for e in links]
            edges.append(Edge(src=a, dst=b, kind="impulse"))
        nodes.remove(n)
        labels[labels == n.id] = ""
    adj = {n.id: set() for n in nodes}
    for e in edges:
        adj[e.src].add(e.dst)
        adj[e.dst].add(e.src)
    cat = {n.id: n.category for n in nodes}
    drop, seen = set(), set()
    for n in nodes:
        if n.id in seen:
            continue
        comp, stack = [], [n.id]
        seen.add(n.id)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in adj[x] - seen:
                seen.add(y)
                stack.append(y)
        if not any(cat[x] in ("equipment", "valve", "instrument", "fitting") for x in comp):
            drop.update(comp)  # rails, frames: only pipes, bends, tees and ends
    labels[np.isin(labels, list(drop))] = ""
    return [n for n in nodes if n.id not in drop], [e for e in edges if e.src not in drop and e.dst not in drop]
