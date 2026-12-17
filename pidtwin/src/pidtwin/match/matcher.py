"""Match a scene graph (from the scan) to a P&ID graph.

Both graphs are first reduced to component graphs: pipe segments, off-page connectors, open ends
and instrument taps are folded into the edges between components (equipment, valves, instruments,
fittings, tees), so a pipe the scan split in two, a run that crosses sheets, or an instrument the
scan sees on a tap but the P&ID links to the next item, does not change the topology.

Matching is seed-and-grow, which stays local and so scales with the number of edges:
1. anchors  - tags read in the scan (OCR) that are unique on both sides, plus human fixes;
2. grow     - every unmatched scene component next to a matched one is scored against the P&ID
              components next to its neighbour's match (attributes + how many matched neighbours
              agree + degree + neighbour categories); mutual best pairs with a clear margin are
              accepted each round, then the best remaining pair if none is clear;
3. tolerate - a P&ID inline item the scan did not see (hidden, insulated) can be stepped over
              (MAX_SKIP); a scene inline item with no counterpart (extra flange, support) is
              bridged and reported;
4. reseed   - when growth stalls (disconnected parts without anchors), the most distinctive
              remaining pair by local structure seeds the next growth.
The reviewer-facing report follows Armangeon et al. 2026 ("An Industrial Dataset for Scene
Acquisitions and Functional Schematics Alignment", arXiv:2602.15584), which names three
inconsistency kinds: scene nodes paired with the same P&ID node, a P&ID node with no scene
counterpart, and an edge not preserved. The report also notes low-margin matches. Corrections
go back in via --fixes and the match is re-run.
"""
from collections import Counter, defaultdict

from ..common import norm
from ..graph.schema import PHYSICAL

TRANSPARENT = {"pipe", "offpage", "end"}
TAP = "instrument tap"  # a scan's branch for instrument tubing; P&IDs link the instrument to the item instead
SKIPPABLE = {"valve", "fitting", "instrument"}
MAX_SKIP = 2      # P&ID inline items a single scene connection may step over
MIN_SCORE = 1.0   # below this a candidate is not accepted
MARGIN = 0.3      # best minus second best needed for a clear match
SEED_MIN = 2.5
SEED_CAP = 4_000_000  # max candidate pairs per category for a global reseed


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def jaccard(a, b):
    union = sum((a | b).values())
    return sum((a & b).values()) / union if union else 1.0


class CompGraph:
    """Components and the pipe chains between them."""

    def __init__(self, g):
        self.g = g
        by_id = g.by_id()
        adj = g.adjacency(PHYSICAL)
        self.nodes = {i: n for i, n in by_id.items() if n.category not in TRANSPARENT and n.type != TAP}
        self.adj = defaultdict(dict)  # c -> {c2: [ {"chain": [ids], "sizes": set} ]}
        self.stubs = Counter()
        for c in self.nodes:
            self.adj[c]
            for nb in adj[c]:
                if nb in self.nodes and nb > c:
                    self._link(c, nb, [], set())
        seen = set()
        for start in by_id:
            if start in self.nodes or start in seen:
                continue
            region, todo = [], [start]
            seen.add(start)
            while todo:
                t = todo.pop()
                region.append(t)
                for nb in adj[t]:
                    if nb not in self.nodes and nb not in seen:
                        seen.add(nb)
                        todo.append(nb)
            boundary = sorted({b for t in region for b in adj[t] if b in self.nodes})
            sizes = {by_id[t].nominal_size for t in region if by_id[t].nominal_size}
            pipes = [t for t in region if by_id[t].category == "pipe"]
            if len(boundary) == 1:
                self.stubs[boundary[0]] += 1
            for i, a in enumerate(boundary):
                for b in boundary[i + 1:]:
                    self._link(a, b, pipes, sizes)

    def _link(self, a, b, chain, sizes):
        info = {"chain": chain, "sizes": sizes}
        self.adj[a].setdefault(b, []).append(info)
        self.adj[b].setdefault(a, []).append(info)

    def degree(self, c):
        return len(self.adj[c]) + self.stubs[c]

    def sig(self, c, hops=1):
        """Categories of the components around c (stubs count as 'stub')."""
        out = Counter({"stub": self.stubs[c]}) if hops == 1 else Counter()
        ring, seen = {c}, {c}
        for _ in range(hops):
            ring = {nb for x in ring for nb in self.adj[x]} - seen
            seen |= ring
        out.update(self.nodes[x].category for x in ring)
        return +out

    def bridge(self, s):
        """Remove a degree-2 component, joining its neighbours (an extra item with no counterpart)."""
        (a, ia), (b, ib) = [(nb, infos[0]) for nb, infos in self.adj[s].items()]
        for nb in (a, b):
            del self.adj[nb][s]
        del self.adj[s]
        self._link(a, b, ia["chain"] + [s] + ib["chain"], ia["sizes"] | ib["sizes"])


class Matcher:
    def __init__(self, scene, pid, fixes=None):
        self.S, self.P = CompGraph(scene), CompGraph(pid)
        self.m, self.minv, self.info = {}, {}, {}
        self.extra, self.skipped = set(), {}
        fixes = fixes or {}
        self.forbid = {tuple(x) for x in fixes.get("forbid", [])}
        self.missing = set(fixes.get("missing", []))
        self._sig = {}
        for s, p in fixes.get("match", []):
            if s in self.S.nodes and p in self.P.nodes:
                self._accept(s, p, 99.0, 99.0, "fixed")
        for s in fixes.get("extra", []):
            if s in self.S.nodes and s not in self.m:
                self.extra.add(s)
                if self.S.degree(s) == 2 and len(self.S.adj[s]) == 2:
                    self.S.bridge(s)

    # ---------- scoring ----------
    def sig(self, side, c, hops=1):
        k = (side, c, hops)
        if k not in self._sig:
            self._sig[k] = (self.S if side == "s" else self.P).sig(c, hops)
        return self._sig[k]

    def compatible(self, s, p):
        return (self.S.nodes[s].category == self.P.nodes[p].category and p not in self.minv
                and p not in self.missing and (s, p) not in self.forbid)

    def attr(self, s, p):
        a, b = self.S.nodes[s], self.P.nodes[p]
        sc = 0.0
        if a.tag and b.tag:
            ta, tb = norm(a.tag), norm(b.tag)
            sc += 3.0 if ta == tb else 1.5 if lev(ta, tb) <= 1 else -2.0
        ca, cb = a.dexpi_class or "", b.dexpi_class or ""
        if ca and cb and not ca.startswith("Custom") and not cb.startswith("Custom"):
            sc += 0.5 if ca == cb else -0.5
        if a.nominal_size and b.nominal_size:
            sc += 0.3 if norm(a.nominal_size) == norm(b.nominal_size) else -0.3
        return sc

    def local(self, s, p, hops=1):
        """Structure-only similarity that needs no matches: degree and neighbour categories."""
        sc = jaccard(self.sig("s", s), self.sig("p", p)) - 0.3 * abs(self.S.degree(s) - self.P.degree(p))
        if hops > 1:
            sc += jaccard(self.sig("s", s, 2), self.sig("p", p, 2))
        return sc

    def reach(self, p0):
        """P&ID components reachable from p0 stepping over at most MAX_SKIP unmatched inline items.
        Returns {p: (skips, [stepped-over ids])}."""
        out, ring = {}, [(nb, []) for nb in self.P.adj[p0]]
        for k in range(MAX_SKIP + 1):
            nxt = []
            for q, via in ring:
                if q in out or q == p0:
                    continue
                out[q] = (k, via)
                n = self.P.nodes[q]
                if (k < MAX_SKIP and q not in self.minv and n.category in SKIPPABLE
                        and len(self.P.adj[q]) == 2):
                    nxt += [(nb, via + [q]) for nb in self.P.adj[q]]
            ring = nxt
        return out

    def candidates(self, s, reach_cache):
        """Score every P&ID candidate next to the matches of s's matched neighbours."""
        nbrs = [n for n in self.S.adj[s] if n in self.m]
        support = defaultdict(list)  # p -> [(scene neighbour, skips, via)]
        for n in nbrs:
            pn = self.m[n]
            if pn not in reach_cache:
                reach_cache[pn] = self.reach(pn)
            for p, (k, via) in reach_cache[pn].items():
                if self.compatible(s, p):
                    support[p].append((n, k, via))
        scored = []
        for p, sup in support.items():
            sc = self.attr(s, p) + self.local(s, p)
            sc += 2.0 * len({n for n, _, _ in sup}) / len(nbrs) - 0.4 * sum(k for _, k, _ in sup)
            for n, k, _ in sup:
                if k == 0:
                    sa = set().union(*(i["sizes"] for i in self.S.adj[s][n]))
                    sb = set().union(*(i["sizes"] for i in self.P.adj[p][self.m[n]]))
                    if sa and sb:
                        sc += 0.3 if sa & sb else -0.5
            # matched P&ID neighbours of p whose scene twins are not next to s count against p
            sc -= 0.7 * sum(1 for q in self.P.adj[p] if q in self.minv and self.minv[q] not in self.S.adj[s])
            scored.append((round(sc, 3), p, sup))
        return sorted(scored, key=lambda x: -x[0])

    # ---------- matching ----------
    def _accept(self, s, p, score, margin, how, sup=()):
        self.m[s], self.minv[p] = p, s
        self.info[s] = {"scene": s, "pid": p, "category": self.S.nodes[s].category,
                        "score": score, "margin": margin, "how": how}
        for _, _, via in sup:
            for q in via:
                self.skipped.setdefault(q, s)

    def anchors(self):
        tags_s = Counter(norm(n.tag) for n in self.S.nodes.values() if n.tag)
        tags_p = Counter(norm(n.tag) for n in self.P.nodes.values() if n.tag)
        p_by_tag = {norm(n.tag): i for i, n in self.P.nodes.items() if n.tag}
        for s, n in self.S.nodes.items():
            t = norm(n.tag) if n.tag else None
            if t and tags_s[t] == 1 and tags_p.get(t) == 1 and s not in self.m:
                p = p_by_tag[t]
                if self.compatible(s, p):
                    self._accept(s, p, 3.0, 3.0, "anchor")

    def grow_round(self):
        frontier = [s for s in self.S.nodes if s not in self.m and s not in self.extra
                    and any(n in self.m for n in self.S.adj[s])]
        if not frontier:
            return 0, []
        cache, best = {}, {}
        for s in frontier:
            c = self.candidates(s, cache)
            if c:
                margin = c[0][0] - (c[1][0] if len(c) > 1 else 0.0)
                best[s] = (c[0][0], margin, c[0][1], c[0][2])
        claim = {}
        for s, (sc, mg, p, sup) in best.items():
            if p not in claim or sc > best[claim[p]][0]:
                claim[p] = s
        clear = [(s, best[s]) for p, s in claim.items() if best[s][0] >= MIN_SCORE and best[s][1] >= MARGIN]
        if not clear:
            top = max(((s, b) for s, b in best.items() if b[0] >= MIN_SCORE), key=lambda x: x[1][0], default=None)
            clear = [top] if top else []
        for s, (sc, mg, p, sup) in clear:
            self._accept(s, p, sc, round(mg, 3), "grow", sup)
        stuck = [s for s in frontier if s not in best or best[s][0] < 0]
        return len(clear), stuck

    def reseed(self):
        bycat = defaultdict(lambda: ([], []))
        for s, n in self.S.nodes.items():
            if s not in self.m and s not in self.extra and self.S.degree(s):
                bycat[n.category][0].append(s)
        for p, n in self.P.nodes.items():
            if p not in self.minv and p not in self.missing and self.P.degree(p):
                bycat[n.category][1].append(p)
        best = None
        for cat, (ss, ps) in bycat.items():
            if not ss or not ps or len(ss) * len(ps) > SEED_CAP:
                continue
            for s in ss:
                sc = sorted(((self.attr(s, p) + self.local(s, p, hops=2), p) for p in ps if self.compatible(s, p)),
                            reverse=True)
                if not sc:
                    continue
                mg = sc[0][0] - (sc[1][0] if len(sc) > 1 else 0.0)
                if sc[0][0] >= SEED_MIN and mg >= MARGIN and (not best or (mg, sc[0][0]) > (best[3], best[2])):
                    best = (s, sc[0][1], sc[0][0], mg)
        if best:
            self._accept(best[0], best[1], round(best[2], 3), round(best[3], 3), "seed")
        return bool(best)

    def run(self):
        self.anchors()
        while True:
            n, stuck = self.grow_round()
            if n:
                continue
            bridged = False
            for s in stuck:
                if (s not in self.m and self.S.nodes[s].category in SKIPPABLE and len(self.S.adj[s]) == 2
                        and s in self.S.adj and not self.S.stubs[s]):
                    self.extra.add(s)
                    self.S.bridge(s)
                    self._sig.clear()
                    bridged = True
            if bridged:
                continue
            if not self.reseed():
                break
        return self.report()

    # ---------- report ----------
    def report(self):
        S, P, m, minv = self.S, self.P, self.m, self.minv
        pipes, broken, seen = [], [], set()
        for a in S.nodes:
            for b, infos in S.adj.get(a, {}).items():
                if (b, a) in seen or a not in m or b not in m:
                    continue
                seen.add((a, b))
                r = self.reach(m[a])
                if m[b] not in r:
                    broken.append({"scene": [a, b], "pid": [m[a], m[b]],
                                   "message": f"scan connects {a}-{b}; P&ID has no connection {m[a]}-{m[b]}"})
                    continue
                k, via = r[m[b]]
                hops = [m[a], *via, m[b]]
                pid_pipes = []
                for x, y in zip(hops, hops[1:]):
                    pid_pipes += P.adj[x][y][0]["chain"]
                for info in infos:
                    if info["chain"] or pid_pipes:
                        pipes.append({"scene_pipes": info["chain"], "pid_pipes": pid_pipes, "between": [m[a], m[b]],
                                      **({"stepped_over": via} if via else {})})
        sseen = set()
        missing_conn = []
        for p in P.nodes:
            for q in P.adj[p]:
                if (q, p) in sseen or p not in minv or q not in minv:
                    continue
                sseen.add((p, q))
                if minv[q] not in S.adj.get(minv[p], {}):
                    missing_conn.append({"pid": [p, q], "scene": [minv[p], minv[q]],
                                         "message": f"P&ID connects {p}-{q}; scan does not join {minv[p]}-{minv[q]}"})
        not_seen = []
        for p, n in P.nodes.items():
            if p in minv:
                continue
            why = ("stepped over between matched neighbours - likely hidden in the scan" if p in self.skipped
                   else "marked missing by reviewer" if p in self.missing
                   else "no piping connection on the P&ID" if not P.degree(p) else "not reached")
            not_seen.append({"pid": p, "category": n.category, "tag": n.tag, "reason": why})
        # type 1: an unmatched scene component whose matched neighbours all point to one P&ID
        # item is likely another part of it (segmentation split it in two)
        extra = []
        for s, n in S.nodes.items():
            if s in m:
                continue
            pid_nbrs = {m[nb] for nb in S.adj.get(s, {}) if nb in m}
            if s in self.extra:
                reason = "bridged: inline item with no P&ID counterpart"
                suspected_part_of = None
            elif len(pid_nbrs) == 1 and P.nodes[next(iter(pid_nbrs))].category == n.category \
                    and n.category != "fitting":
                part = next(iter(pid_nbrs))
                reason = f"possibly another part of {part} (same category, no other P&ID neighbour)"
                suspected_part_of = part
            else:
                reason = "not matched"
                suspected_part_of = None
            row = {"scene": s, "category": n.category, "tag": n.tag, "reason": reason}
            if suspected_part_of:
                row["suspected_part_of"] = suspected_part_of
            extra.append(row)
        split_suggested = sum(1 for r in extra if "suspected_part_of" in r)
        ambiguous = [i for i in self.info.values() if i["how"] in ("grow", "seed") and i["margin"] < MARGIN]
        how = Counter(i["how"] for i in self.info.values())
        return {
            "summary": {"scene_components": len(S.nodes), "pid_components": len(P.nodes), "matched": len(m),
                        "by_method": dict(how), "pid_not_observed": len(not_seen), "scene_unmatched": len(extra),
                        "edges_not_preserved": len(broken), "pid_connections_missing": len(missing_conn),
                        "ambiguous": len(ambiguous), "split_suggested": split_suggested},
            "matches": sorted(self.info.values(), key=lambda i: i["scene"]),
            "pipes": pipes,
            "inconsistencies": {"pid_not_observed": not_seen, "scene_unmatched": extra,
                                "edges_not_preserved": broken, "pid_connections_missing": missing_conn,
                                "ambiguous": ambiguous},
        }


def match(scene, pid, fixes=None):
    return Matcher(scene, pid, fixes).run()


def evaluate(report, truth):
    """truth: {"map": {scene id: pid id}, "hidden": [pid ids], "extra": [scene ids]}."""
    gold = truth["map"]
    pred = {i["scene"]: i["pid"] for i in report["matches"]}
    tp = sum(1 for s, p in pred.items() if gold.get(s) == p)
    hidden = set(truth.get("hidden", []))
    flagged = {x["pid"] for x in report["inconsistencies"]["pid_not_observed"]}
    extra = set(truth.get("extra", []))
    flagged_x = {x["scene"] for x in report["inconsistencies"]["scene_unmatched"]}
    return {"precision": round(tp / len(pred), 3) if pred else 0.0,
            "recall": round(tp / len(gold), 3) if gold else 0.0,
            "wrong": sorted(f"{s}->{p} (is {gold.get(s)})" for s, p in pred.items() if gold.get(s) != p),
            "hidden_flagged": f"{len(hidden & flagged)}/{len(hidden)}",
            "extra_flagged": f"{len(extra & flagged_x)}/{len(extra)}"}
