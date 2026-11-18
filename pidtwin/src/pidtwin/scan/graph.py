"""Segmentation -> scene graph, in the convention the matcher expects (see graph/schema.py).

Nodes are physical things and pipe segments; a pipe segment runs between two adjacent non-pipe
nodes. What the geometry alone can tell us about each place where pipe ends:

- end meets end, axes in line, same size  -> the same pipe interrupted. If something bulges out
  of the gap (flange, valve body) it is an inline item; if the gap is empty it is just a hole in
  the scan and the two pieces are joined directly.
- end meets end, axes in line, sizes differ -> a reducer.
- end meets end at an angle               -> an elbow. P&IDs do not draw elbows, so it is a direct
  pipe-to-pipe link here, recorded in the edge for the record.
- three or more ends meet                 -> a tee.
- end meets the side of another pipe      -> a tee on that pipe, which is cut in two there.
- end meets the side of a vessel           -> a nozzle: an edge to the equipment node.
- end meets nothing                       -> an open end, labelled with the likely reason (cut by
  the crop box, runs into unsegmented points, or really open).

Inline items and ends that run into unsegmented points are where a vision model is asked what is
there; each carries a box around it in attrs for that.
"""
from collections import defaultdict

import numpy as np

from ..graph.build import dexpi_class
from ..graph.schema import Edge, Graph, Node
from .primitives import CYLINDER

# nominal pipe size -> outside diameter, mm (ASME B36.10)
NPS = [('1/2"', 21.3), ('3/4"', 26.7), ('1"', 33.4), ('1-1/4"', 42.2), ('1-1/2"', 48.3), ('2"', 60.3),
       ('2-1/2"', 73.0), ('3"', 88.9), ('4"', 114.3), ('5"', 141.3), ('6"', 168.3), ('8"', 219.1),
       ('10"', 273.1), ('12"', 323.9), ('14"', 355.6), ('16"', 406.4), ('18"', 457.0), ('20"', 508.0),
       ('24"', 609.6)]


def nominal_size(od_mm, tol=0.08):
    """Nearest nominal size, or None if the measured diameter is not within tol of any.

    Insulated or lagged pipe measures as its cladding, which matches no nominal size; leaving it
    unsized is better than handing the matcher a confident wrong size.
    """
    name, od = min(NPS, key=lambda s: abs(s[1] - od_mm))
    return name if abs(od - od_mm) <= tol * od else None


class _Pipe:
    def __init__(self, i, p):
        self.i, self.prim = i, p
        self.e = np.array(p.ends, float)
        self.axis = (self.e[1] - self.e[0]) / max(np.linalg.norm(self.e[1] - self.e[0]), 1e-9)
        self.r, self.length = p.radius, p.length
        self.cuts = []                                   # (t, tee id) where a branch tees in

    def t(self, x):
        return float((np.asarray(x) - self.e[0]) @ self.axis)

    def at(self, t):
        return self.e[0] + t * self.axis

    def out(self, s):
        """Unit vector pointing out of the pipe through end s."""
        return self.axis if s else -self.axis

    def axis_dist(self, x):
        d = np.asarray(x) - self.e[0]
        return float(np.linalg.norm(d - (d @ self.axis) * self.axis))


def _same_size(a, b, rel=0.2):
    return abs(a - b) <= rel * max(a, b)


def build_scene(seg, cloud=None, bounds=None, equipment_od=0.65, join=0.6, elbow=1.0,
                in_line=np.cos(np.radians(12)), lateral=0.5, overlap=0.5, edge_margin=0.15, tee_reach=0.25,
                item_merge=0.4):
    """Scene graph from a Segmentation. cloud (the one that was segmented) lets inline items and
    open ends be checked against the unsegmented points around them; bounds is the crop box, so
    ends cut by it are not reported as open pipe."""
    pipes, vessels = [], []
    for i, p in enumerate(seg.primitives):
        if p.kind != CYLINDER:
            continue
        (vessels if 2 * p.radius >= equipment_od else pipes).append(_Pipe(i, p))
    leftover = None
    if cloud is not None:
        leftover = cloud.xyz[seg.label < 0].astype(np.float64)
    if bounds is None and cloud is not None:
        bounds = cloud.bounds
    nodes, edges = {}, []
    tee_n = defaultdict(int)

    def new(prefix, **kw):
        tee_n[prefix] += 1
        nid = f"{prefix}{tee_n[prefix]}"
        kw.setdefault("dexpi_class", dexpi_class(kw["category"], kw.get("type")))
        nodes[nid] = Node(id=nid, **kw)
        return nid

    vessel_id = {}
    for group in _vessel_groups(vessels, item_merge):
        main = max(group, key=lambda v: v.r * v.length)
        lo = np.min([v.e.min(0) - v.r for v in group], 0)
        hi = np.max([v.e.max(0) + v.r for v in group], 0)
        eid = new("E", category="equipment", type="vessel_shell", position=_r(main.e.mean(0)), confidence=0.4,
                  attrs={"primitives": sorted(v.i for v in group), "od_mm": round(2000 * main.r),
                         "length_m": main.length, "axis": _r(main.axis), "ends": [_r(x) for x in main.e],
                         "box": [_r(lo), _r(hi)]})
        vessel_id.update({v.i: eid for v in group})

    # 1. every candidate joint for every pipe end, scored by how far apart the two sides are
    cands = []                                           # (score, kind, (pi, s), other)
    for a, pa in enumerate(pipes):
        for s in (0, 1):
            x, d = pa.e[s], pa.out(s)
            for b, pb in enumerate(pipes):
                if b == a:
                    continue
                for s2 in (0, 1):
                    y = pb.e[s2]
                    gap = float(np.linalg.norm(y - x))
                    cosang = abs(float(pa.axis @ pb.axis))
                    if cosang >= in_line:
                        off = pa.axis_dist(y)
                        ahead = float((y - x) @ d)
                        # same-size pieces may overlap: the fit of one runs on into the other
                        back = overlap if _same_size(pa.r, pb.r) else 0.05
                        if gap <= join and off <= lateral * max(pa.r, pb.r) + 0.02 and ahead > -back:
                            cands.append((gap, "inline", (a, s), (b, s2)))
                    elif _same_size(pa.r, pb.r) and (
                            gap <= max(0.12, 1.2 * (pa.r + pb.r))          # fitted ends overshoot into the bend
                            or gap <= elbow * max(1.0, 3 * max(pa.r, pb.r))
                            and _meets(x, d, y, pb.out(s2), reach=gap + 3 * max(pa.r, pb.r))):
                        cands.append((gap + 0.05, "elbow", (a, s), (b, s2)))
                # side branch: this end stops on (or just short of) pb's surface, inside its length
                tb = pb.t(x)
                if 0.1 < tb < pb.length - 0.1 and abs(float(pa.axis @ pb.axis)) < 0.5 and pb.r > 0.6 * pa.r:
                    dist = pb.axis_dist(x)
                    gap = dist - pb.r
                    # heading toward the run's axis - unless the branch fit already runs into the
                    # run, where the end sits on that axis and the heading vector is ~zero
                    heads_in = dist <= pb.r + 0.02 or float((pb.at(tb) - x) @ d) > 0
                    if -pb.r <= gap <= tee_reach + pa.r and heads_in:
                        cands.append((max(gap, 0.0) + 0.02, "branch", (a, s), (b, tb)))
            for v in vessels:
                tv = v.t(x)
                gap = v.axis_dist(x) - v.r
                if -0.05 <= tv <= v.length + 0.05 and -0.1 <= gap <= tee_reach and float(d @ (v.at(tv) - x)) > 0:
                    cands.append((max(gap, 0.0) + 0.01, "nozzle", (a, s), v.i))

    # 2. greedy: closest joints first, each pipe end used once (a branch also uses the run's cut)
    used, joints = set(), []
    for score, kind, end, other in sorted(cands, key=lambda c: c[0]):
        if end in used:
            continue
        if kind in ("inline", "elbow"):
            if other in used:
                continue
            used.add(other)
        used.add(end)
        joints.append((kind, end, other))

    # 3. three or more ends meeting at one point are a tee, not a chain of two-way joints
    pt = lambda e: pipes[e[0]].e[e[1]]
    groups = _union([(e, o) for k, e, o in joints if k in ("inline", "elbow")])
    two_way, tee_groups = [], []
    for g in groups:
        (tee_groups if len(g) >= 3 else two_way).append(g)
    # ends that found nothing but sit right at a two-way joint join it as the third leg
    free_ends = [(a, s) for a in range(len(pipes)) for s in (0, 1) if (a, s) not in used]
    for g in list(two_way):
        c = np.mean([pt(e) for e in g], 0)
        extra = [e for e in free_ends if np.linalg.norm(pt(e) - c) <= max(0.15, 2 * pipes[e[0]].r)]
        if extra:
            two_way.remove(g)
            tee_groups.append(g | set(extra[:1]))
            used.add(extra[0])
            free_ends.remove(extra[0])

    # 4. segments: each pipe cut wherever a branch tees into it
    for kind, end, other in joints:
        if kind == "branch":
            b, tb = other
            tid = new("T", category="tee", position=_r(pipes[b].at(tb)), confidence=0.6,
                      attrs={"how": "branch", "run_od_mm": round(2000 * pipes[b].r),
                             "branch_od_mm": round(2000 * pipes[end[0]].r)})
            pipes[b].cuts.append((tb, tid))
    seg_of = {}                                          # (pipe, end) -> segment id at that end
    for a, p in enumerate(pipes):
        cuts = sorted(p.cuts)
        ts = [0.0] + [c[0] for c in cuts] + [p.length]
        ids = []
        for k in range(len(ts) - 1):
            od = 2000 * p.r
            sid = new("P", category="pipe", nominal_size=nominal_size(od),
                      position=_r(p.at((ts[k] + ts[k + 1]) / 2)), confidence=round(min(1.0, p.prim.occupancy or 0.5), 2),
                      attrs={"primitive": p.i, "od_mm": round(od, 1), "length_m": round(ts[k + 1] - ts[k], 3),
                             "axis": _r(p.axis), "ends": [_r(p.at(ts[k])), _r(p.at(ts[k + 1]))]})
            ids.append(sid)
        for k, (_, tid) in enumerate(cuts):
            edges.append(Edge(src=ids[k], dst=tid))
            edges.append(Edge(src=tid, dst=ids[k + 1]))
        seg_of[(a, 0)], seg_of[(a, 1)] = ids[0], ids[-1]

    # 5. joints -> edges and nodes
    for kind, end, other in joints:
        if kind == "branch":
            tid = next(t for tb, t in pipes[other[0]].cuts if tb == other[1])
            edges.append(Edge(src=seg_of[end], dst=tid))
        elif kind == "nozzle":
            edges.append(Edge(src=seg_of[end], dst=vessel_id[other]))
    for g in tee_groups:
        tid = new("T", category="tee", position=_r(np.mean([pt(e) for e in g], 0)), confidence=0.5,
                  attrs={"how": "ends_meet", "legs": len(g)})
        for e in g:
            edges.append(Edge(src=seg_of[e], dst=tid))
    for g in two_way:
        e1, e2 = sorted(g)
        p1, p2 = pipes[e1[0]], pipes[e2[0]]
        kind = next(k for k, e, o in joints if {e, o} == {e1, e2})
        x1, x2 = pt(e1), pt(e2)
        if kind == "elbow":
            _direct(nodes, edges, seg_of[e1], seg_of[e2], "elbow")
            continue
        if not _same_size(p1.r, p2.r):
            fid = new("F", category="fitting", type="reducer",
                      position=_r((x1 + x2) / 2), confidence=0.6,
                      attrs={"od_mm": sorted([round(2000 * p1.r), round(2000 * p2.r)])})
            edges += [Edge(src=seg_of[e1], dst=fid), Edge(src=fid, dst=seg_of[e2])]
            continue
        bulge = _bulge(leftover, x1, x2, p1.axis, max(p1.r, p2.r)) if leftover is not None else None
        if bulge:
            fid = new("F", category="fitting", type="inline_unknown", position=_r((x1 + x2) / 2),
                      confidence=0.3, attrs={"needs_classification": True, "gap_m": round(float(np.linalg.norm(x2 - x1)), 3),
                                             "od_mm": round(2000 * max(p1.r, p2.r)), **bulge})
            edges += [Edge(src=seg_of[e1], dst=fid), Edge(src=fid, dst=seg_of[e2])]
        else:
            _direct(nodes, edges, seg_of[e1], seg_of[e2], "gap")

    # 6. whatever is left is an open end
    for e in free_ends:
        p, x = pipes[e[0]], pt(e)
        why = "open"
        if bounds is not None and _near_box(x, bounds, edge_margin):
            why = "crop"
        elif leftover is not None and _count_near(leftover, x + p.out(e[1]) * (p.r + 0.1), p.r + 0.15) >= 30:
            why = "unsegmented"
        eid = new("X", category="end", position=_r(x), attrs={"reason": why, "od_mm": round(2000 * p.r),
                                                              "direction": _r(p.out(e[1]))})
        # every end inside the area is worth a look: on the test skid the only pipe fitted at two pumps
        # ended "open" (too few leftover points counted beside it), so the pumps were never seen
        if why != "crop":
            nodes[eid].attrs.update(needs_classification=True,
                                    box=[_r(x - p.r - 0.3), _r(x + p.r + 0.3)])
        edges.append(Edge(src=seg_of[e], dst=eid))

    g = Graph(source="scene", nodes=list(nodes.values()), edges=edges)
    g.warnings += [f"{len(pipes)} pipe cylinders, {len(vessels)} vessel shells; "
                   f"{len(tee_groups) + sum(k == 'branch' for k, _, _ in joints)} tees, "
                   f"{len(free_ends)} open ends"]
    return g


def _direct(nodes, edges, a, b, how):
    """Pipe straight to pipe, with no node between: an elbow, or a stretch the scan did not see."""
    edges.append(Edge(src=a, dst=b))
    for x, y in ((a, b), (b, a)):
        nodes[x].attrs.setdefault("joins", []).append({"to": y, "how": how})


def _vessel_groups(vessels, slack):
    """Vessel cylinders that are one item: shell and cladding fitted separately, a head or end door
    fitted as its own short cylinder. One belongs with another if its centre lies inside the other
    widened by slack metres - on the test block 6 vessel fits were 3 vessels."""
    pairs = [(a, a) for a in range(len(vessels))]
    for a, va in enumerate(vessels):
        for b, vb in enumerate(vessels):
            if a == b or va.r * va.length < vb.r * vb.length:
                continue
            c = vb.e.mean(0)
            if va.axis_dist(c) <= va.r + slack and -slack <= va.t(c) <= va.length + slack:
                pairs.append((a, b))
    return [[vessels[i] for i in sorted(g)] for g in _union(pairs)]


def _meets(x, dx, y, dy, reach):
    """Do two pipe ends heading out along dx and dy turn into each other, as at an elbow?

    The closest point between the two outward rays has to be ahead of both ends and close to both.
    """
    w = x - y
    a, b, c = dx @ dx, dx @ dy, dy @ dy
    den = a * c - b * b
    if den < 1e-9:
        return False
    s = (b * (dy @ w) - c * (dx @ w)) / den
    t = (a * (dy @ w) - b * (dx @ w)) / den
    if s < -0.05 or t < -0.05 or s > reach or t > reach:
        return False
    return float(np.linalg.norm((x + s * dx) - (y + t * dy))) <= 0.5 * reach


def _bulge(leftover, x1, x2, axis, r, min_points=25):
    """Unsegmented points in the gap between two pipe ends that stand out from the pipe surface."""
    hi = float((x2 - x1) @ axis)
    if hi < 0:
        x1, hi = x2, -hi
    d = leftover - x1
    t = d @ axis
    rad = np.linalg.norm(d - np.outer(t, axis), axis=1)
    m = (t >= -0.05) & (t <= hi + 0.05) & (rad <= 2.5 * r + 0.1)
    if m.sum() < min_points or rad[m].max() < 1.15 * r:
        return None
    p = leftover[m]
    return {"points": int(m.sum()), "max_radius_mm": round(1000 * float(np.percentile(rad[m], 95))),
            "needs_classification": True, "box": [_r(p.min(0)), _r(p.max(0))]}


def _count_near(xyz, c, r):
    return int((np.linalg.norm(xyz - c, axis=1) <= r).sum())


def _near_box(x, bounds, margin):
    lo, hi = bounds
    return bool(np.any(x - np.asarray(lo) <= margin) or np.any(np.asarray(hi) - x <= margin))


def _union(pairs):
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups = defaultdict(set)
    for a in parent:
        groups[find(a)].add(a)
    return list(groups.values())


def _r(v, nd=3):
    return [round(float(x), nd) for x in v]

