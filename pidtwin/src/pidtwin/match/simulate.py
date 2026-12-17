"""Make a synthetic scene graph from a P&ID graph, with known ground truth, to test the matcher
before real scan data exists. Models what a scan-to-graph pipeline gets wrong or cannot know:
no line numbers or signal lines, few readable tags (some misread), detector classes sometimes
missing, inline items hidden (insulation, occlusion), extra items the P&ID omits (flanges),
and pipes split into several segments.
"""
import random
import string
from collections import defaultdict

from ..graph.schema import Edge, Graph

DEFAULTS = {"p_tag": 0.3, "p_ocr_error": 0.1, "p_class": 0.7, "p_size": 0.8,
            "p_hide": 0.05, "p_extra": 0.05, "p_split": 0.1}


def simulate(pid, seed=0, **kw):
    cfg = {**DEFAULTS, **kw}
    rnd = random.Random(seed)
    nodes = {n.id: n.model_copy(deep=True) for n in pid.nodes}
    nbrs, kinds = defaultdict(set), {}

    def link(a, b, kind="process"):
        nbrs[a].add(b); nbrs[b].add(a)
        kinds[frozenset((a, b))] = kind

    def remove(x):
        for y in nbrs.pop(x, set()):
            nbrs[y].discard(x)
            kinds.pop(frozenset((x, y)), None)
        del nodes[x]

    for e in pid.edges:
        if e.kind != "signal" and e.src != e.dst and e.src in nodes and e.dst in nodes:
            link(e.src, e.dst, e.kind)
    adj = lambda x: sorted(nbrs[x])

    def join(x):
        """Remove x and connect its neighbours pairwise."""
        nb = adj(x)
        remove(x)
        for i, a in enumerate(nb):
            for b in nb[i + 1:]:
                link(a, b)
        return nb

    def merge_pipes(a, b):
        for y in adj(b):
            if y != a:
                link(a, y)
        remove(b)

    # physical part only
    for x in [x for x in nodes if not adj(x)]:
        del nodes[x]
    for x in [x for x, n in nodes.items() if n.category in ("offpage", "end")]:
        join(x)
    for a in list(nodes):
        if a in nodes and nodes[a].category == "pipe":
            for b in [b for b in adj(a) if nodes[b].category == "pipe"]:
                if b in nodes:
                    merge_pipes(a, b)

    hidden, extra = [], []
    for x in [x for x, n in nodes.items() if n.category in ("valve", "fitting", "instrument")]:
        nb = adj(x)
        if len(nb) == 2 and all(nodes[y].category == "pipe" for y in nb) and rnd.random() < cfg["p_hide"]:
            hidden.append(x)
            join(x)
            merge_pipes(*nb)
    n_new = 0
    for x in [x for x, n in nodes.items() if n.category == "pipe"]:
        nb = adj(x)
        if len(nb) != 2:
            continue
        for what in ("extra", "split"):
            if rnd.random() >= cfg[f"p_{what}"]:
                continue
            n_new += 1
            far = adj(x)[-1]
            nbrs[x].discard(far); nbrs[far].discard(x); kinds.pop(frozenset((x, far)))
            new = f"_{what}{n_new}"
            if what == "extra":
                nodes[new] = nodes[x].model_copy(update={"id": new, "category": "fitting", "dexpi_class": "Flange",
                                                         "type": "flange", "tag": None, "line_number": None})
                p2 = f"_pipe{n_new}"
                nodes[p2] = nodes[x].model_copy(update={"id": p2})
                link(x, new); link(new, p2); link(p2, far)
                extra.append(new)
            else:
                nodes[new] = nodes[x].model_copy(update={"id": new})
                link(x, new); link(new, far)
            break

    # what a scan can observe
    ids = list(nodes)
    rnd.shuffle(ids)
    rename = {x: f"S{i + 1}" for i, x in enumerate(ids)}
    out = []
    for x in ids:
        n = nodes[x]
        tag = n.tag if n.tag and n.category != "pipe" and rnd.random() < cfg["p_tag"] else None
        if tag and rnd.random() < cfg["p_ocr_error"]:
            i = rnd.randrange(len(tag))
            tag = tag[:i] + rnd.choice(string.ascii_uppercase + string.digits) + tag[i + 1:]
        out.append(n.model_copy(update={
            "id": rename[x], "tag": tag, "text": None, "line_number": None, "service": None, "sheet": None,
            "bbox": None, "confidence": None, "attrs": {}, "type": None,
            "dexpi_class": n.dexpi_class if rnd.random() < cfg["p_class"] else None,
            "nominal_size": n.nominal_size if n.category == "pipe" and rnd.random() < cfg["p_size"] else None}))
    scene = Graph(source="scene", nodes=out,
                  edges=[Edge(src=rename[a], dst=rename[b], kind=kind)
                         for key, kind in kinds.items() for a, b in [sorted(key)]])
    truth = {"map": {rename[x]: x for x in ids if nodes[x].category not in ("pipe",) and not x.startswith("_")},
             "hidden": hidden, "extra": [rename[x] for x in extra], "config": {**cfg, "seed": seed}}
    return scene, truth
