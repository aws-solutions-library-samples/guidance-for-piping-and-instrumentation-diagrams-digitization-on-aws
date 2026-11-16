"""Score a segmented scene graph against a synthetic scan's ground truth.

Each predicted node is identified with the truth component most of its points belong to (the
per-point labels from `pidtwin.scan.synthetic --labels`). Reports, per truth component (pipes and
open ends excluded), whether it was found and with the right category, and returns the predicted ->
P&ID id map that `pidtwin match --truth` needs.

  pidtwin segment scan.laz -o scene.graph.json --points scene.points.npz
  python -m pidtwin.scan.evaluate scene.graph.json scene.points.npz samples/synthetic_scan_1001 \
      [--pid plant.graph.json --read-tags T-101,V-101]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..graph.schema import Graph


def identify(graph, point_nodes, point_truth, truth_graph):
    """Predicted node id -> (truth node id or None, purity)."""
    out = {}
    pairs = Counter(zip(point_nodes, point_truth))
    per_node = Counter(point_nodes)
    for n in graph.nodes:
        if n.id not in per_node:
            continue
        # most of its non-background points, if they are a fair share (equipment includes its
        # foundations, which are background)
        best = max(((t, c) for (p, t), c in pairs.items() if p == n.id and t in truth_graph),
                   key=lambda x: x[1], default=(None, 0))
        share = best[1] / per_node[n.id]
        out[n.id] = (best[0] if share >= 0.25 else None, share)
    # nodes with no points of their own (taps on a pipe): the nearest truth node of that kind
    for n in graph.nodes:
        if n.id in out or not n.position or n.category in ("pipe", "end"):
            continue
        cands = [(np.linalg.norm(np.subtract(t.position, n.position)), t.id) for t in truth_graph.values()
                 if t.category == n.category and t.type == n.type and t.position]
        d, tid = min(cands, default=(np.inf, None))
        if d < 0.3:
            out[n.id] = (tid, 1.0)
    return out


def evaluate(graph, point_nodes, point_truth, truth):
    tg = Graph.model_validate(truth["graph"])
    tby = tg.by_id()
    ident = identify(graph, point_nodes, point_truth, tby)
    by = graph.by_id()
    rows = []
    found = {}
    size = Counter(point_nodes)
    for pid, (tid, purity) in ident.items():
        if tid and by[pid].category != "pipe":
            found.setdefault(tid, []).append((pid, purity, size[pid]))
    comps = [n for n in tg.nodes if n.category not in ("pipe", "end")]
    for n in comps:
        hits = found.get(n.id, [])
        best = max(hits, key=lambda h: h[2], default=None)  # the largest piece
        rows.append({"truth": n.id, "tag": n.tag, "category": n.category, "type": n.type,
                     "found": best[0] if best else None,
                     "pred_category": by[best[0]].category if best else None,
                     "purity": round(best[1], 2) if best else None, "pieces": len(hits)})
    pred_comps = [n for n in graph.nodes if n.category not in ("pipe", "end")]
    spurious = [n.id for n in pred_comps if ident.get(n.id, (None,))[0] is None]
    found_n = sum(r["found"] is not None for r in rows)
    cat_ok = sum(r["found"] is not None and r["pred_category"] == r["category"] for r in rows)
    # predicted id -> P&ID id, for the matcher's evaluation
    pid_map = {p: truth["map"][t] for p, (t, _) in ident.items() if t in truth["map"] and by[p].category != "pipe"}
    # scene items with no P&ID counterpart (taps are folded away by the matcher, so not counted)
    extra = [p for p, (t, _) in ident.items() if by[p].category not in ("pipe", "end") and by[p].type != "instrument tap"
             and (t is None or t in truth.get("extra", []) or tby[t].category == "fitting")]
    summary = {"components": len(comps), "found": found_n, "category_ok": cat_ok,
               "predicted_components": len(pred_comps), "spurious": len(spurious)}
    return {"summary": summary, "rows": rows, "spurious": spurious,
            "match_truth": {"map": pid_map, "hidden": [], "extra": extra}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene"); ap.add_argument("info"); ap.add_argument("truth_prefix")
    ap.add_argument("--pid", help="P&ID graph: also run the matcher and score it")
    ap.add_argument("--read-tags", default="", help="comma-separated tags to treat as read in the scan "
                    "(stands in for tag reading until classify.py runs)")
    a = ap.parse_args(argv)
    g = Graph.load(a.scene)
    info = np.load(a.info, allow_pickle=True)
    lab = np.load(f"{a.truth_prefix}.labels.npz")
    truth = json.loads(Path(f"{a.truth_prefix}.truth.json").read_text())
    point_truth = lab["names"][lab["labels"][info["index"]]]
    ev = evaluate(g, info["labels"], point_truth, truth)
    for r in ev["rows"]:
        print(f"  {r['truth']:5s} {r['tag'] or r['type'] or '':16s} {r['category']:10s} -> "
              f"{r['found'] or '-':5s} {r['pred_category'] or '':10s} purity {r['purity']}  pieces {r['pieces']}")
    print(ev["summary"])
    if a.pid:
        from ..match.matcher import evaluate as match_eval, match
        tby = Graph.model_validate(truth["graph"]).by_id()
        read = set(filter(None, a.read_tags.split(",")))
        ident = identify(g, info["labels"], point_truth, tby)
        for n in g.nodes:
            t = ident.get(n.id, (None,))[0]
            if t and tby[t].tag in read and n.category != "pipe":
                n.tag = tby[t].tag
        pid = Graph.load(a.pid)
        # truth names P&ID items by tag; a merged plant graph prefixes ids with the sheet
        # ("sheet/T-101"), so resolve each tag to the plant graph's own id
        ids, by_tag = {n.id for n in pid.nodes}, {n.tag: n.id for n in pid.nodes if n.tag}
        mt = ev["match_truth"]
        mt = {**mt, "map": {s: t if t in ids else by_tag.get(t, t) for s, t in mt["map"].items()}}
        rep = match(g, pid)
        print("match:", match_eval(rep, mt), rep["summary"])


if __name__ == "__main__":
    main()
