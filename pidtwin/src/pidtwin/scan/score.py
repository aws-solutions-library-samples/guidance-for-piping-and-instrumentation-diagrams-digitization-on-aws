"""Score a scan's scene graph, and its match, against a hand-checked P&ID of the same area.

The truth comes from pidtwin.scan.truth: equipment carries its site position, while valves and
fittings are known only by which pump line they are on (the photos give their order, not their
place). So scoring is by what can be decided without guessing:

- equipment: a truth item is found if a scene node of a compatible kind is within `reach` metres of
  it; extra scene nodes on the same item are duplicates.
- tags: a scene node carrying a truth tag must be one of the nodes found for that item.
- valves: scene valves near each truth pump's nodes, against the truth count on its lines - per
  verification level, since the truth's own certainty differs (person-checked, models agreed, ...).
- matching: a pair is right if the scene node is one found for that truth item; a matched valve is
  right if it hangs off the same pump in both graphs.

  python -m pidtwin.scan.score scene.graph.json truth.graph.json match.json --box X0 Y0 X1 Y1
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..graph.schema import Graph

KIND_WORDS = {"pump": ("pump", "centrifugal")}


def _kind(n):
    t = (n.type or "").lower()
    return next((k for k, ws in KIND_WORDS.items() if any(w in t for w in ws)), n.category)


def _xy(n):
    return np.asarray((n.attrs.get("site_position_m") or n.position)[:2], float)


def _dist_to_item(xy, t):
    """Plan distance to a truth item: to its body-to-motor extent when the truth recorded the motor
    (a pump and its motor are ~1.2 m long; a scene node may sit at either end), else to its point."""
    a = _xy(t)
    m = t.attrs.get("site_motor_m")
    if not m:
        return float(np.linalg.norm(xy - a))
    b = np.asarray(m[:2], float)
    v = b - a
    k = float(np.clip((xy - a) @ v / max(v @ v, 1e-9), 0, 1))
    return float(np.linalg.norm(xy - (a + k * v)))


def owner_pump(g, nid, pumps, hops=6):
    """The pump a node hangs off: the nearest pump by graph distance through pipes, tees, valves and
    fittings (not through other pumps or headers' far side). None if none within hops."""
    adj, by = g.adjacency(("process", "impulse")), g.by_id()
    seen, frontier = {nid}, [nid]
    for _ in range(hops):
        nxt = []
        for x in frontier:
            for y in adj[x]:
                if y in seen:
                    continue
                if y in pumps:
                    return y
                seen.add(y)
                if by[y].category in ("pipe", "tee", "valve", "fitting", "instrument"):
                    nxt.append(y)
        frontier = nxt
    return None


def score(scene, truth, report=None, box=None, reach=0.6):
    by_s, by_t = scene.by_id(), truth.by_id()
    if box is not None:
        lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
        in_box = lambda n: n.position and np.all(_xy(n) >= lo) and np.all(_xy(n) <= hi)
    else:
        in_box = lambda n: bool(n.position)
    out = {}

    # equipment
    t_eq = [n for n in truth.nodes if n.category == "equipment"]
    s_eq = [n for n in scene.nodes if n.category == "equipment" and in_box(n)]
    found = {}
    for t in t_eq:
        found[t.id] = [s.id for s in s_eq if _kind(s) == _kind(t) and _dist_to_item(_xy(s), t) <= reach]
    claimed = {x for v in found.values() for x in v}
    out["equipment"] = {
        "truth": len(t_eq), "found": sum(1 for v in found.values() if v),
        "scene_nodes_on_truth_items": sum(len(v) for v in found.values()),
        "duplicates": sum(max(0, len(v) - 1) for v in found.values()),
        "per_item": {by_t[k].tag or k: v for k, v in found.items()},
        "scene_equipment_not_in_truth": sorted(f"{s.id} ({s.type})" for s in s_eq if s.id not in claimed)}

    # tags
    tags = []
    for t in t_eq:
        if not t.tag or t.tag.upper().startswith("PUMP-"):
            continue
        on = [s.id for s in scene.nodes if s.tag and s.tag.replace(" ", "").upper() == t.tag.replace(" ", "").upper()]
        tags.append({"tag": t.tag, "scene": on, "right": bool(on) and all(x in found[t.id] for x in on)})
    out["tags"] = {"truth": len(tags), "on_scene": sum(1 for x in tags if x["scene"]),
                   "right": sum(1 for x in tags if x["right"]), "detail": tags}

    # valves per pump line, by verification level
    t_pumps = {n.id for n in t_eq}
    t_valves = defaultdict(Counter)
    for n in truth.nodes:
        if n.category == "valve":
            t_valves[owner_pump(truth, n.id, t_pumps)][n.attrs.get("verified") or "unknown"] += 1
    s_pumps = {x for v in found.values() for x in v}
    s_owner = {}
    for n in scene.nodes:
        if n.category == "valve" and in_box(n):
            s_owner[n.id] = owner_pump(scene, n.id, s_pumps)
    rows = []
    for t in t_eq:
        mine = sum(1 for o in s_owner.values() if o in found[t.id])
        rows.append({"pump": t.tag or t.id, "truth_valves": sum(t_valves[t.id].values()),
                     "by_level": dict(t_valves[t.id]), "scene_valves": mine})
    out["valves"] = {"truth": sum(r["truth_valves"] for r in rows), "scene_on_truth_pumps": sum(r["scene_valves"] for r in rows),
                     "scene_in_area": len(s_owner), "per_pump": rows}

    # matching
    if report:
        right, wrong, valve_right, valve_wrong = [], [], 0, 0
        for m in report.get("matches", []):
            s, p = m["scene"], m["pid"]
            if p not in by_t or s not in by_s:
                continue
            if by_t[p].category == "equipment":
                (right if s in found.get(p, []) else wrong).append((s, p))
            elif by_t[p].category == "valve":
                tp = owner_pump(truth, p, t_pumps)
                sp = owner_pump(scene, s, s_pumps)
                ok = tp is not None and sp in found.get(tp, [])
                valve_right += ok
                valve_wrong += not ok
        cats = Counter(by_t[n].category for n in by_t if by_t[n].category in ("equipment", "valve", "fitting", "instrument", "tee"))
        out["matching"] = {"pid_components": sum(cats.values()), "matched": len(report.get("matches", [])),
                           "equipment_right": len(right), "equipment_wrong": len(wrong),
                           "valves_right": valve_right, "valves_wrong": valve_wrong,
                           "pairs": [(m["scene"], m["pid"], m.get("how")) for m in report.get("matches", [])]}
    return out


def print_score(s):
    e = s["equipment"]
    print(f"equipment: {e['found']}/{e['truth']} truth items found; {e['scene_nodes_on_truth_items']} scene nodes on them "
          f"({e['duplicates']} duplicates)")
    for k, v in e["per_item"].items():
        print(f"    {k:8s} <- {v if v else 'MISSED'}")
    if e["scene_equipment_not_in_truth"]:
        print(f"  scene equipment outside the truth's scope: {', '.join(e['scene_equipment_not_in_truth'])}")
    t = s["tags"]
    print(f"tags: {t['right']}/{t['truth']} on the right item ({t['on_scene']} present in the scene)")
    v = s["valves"]
    print(f"valves: {v['scene_on_truth_pumps']} found on the truth pumps' lines, of {v['truth']} in the truth "
          f"({v['scene_in_area']} scene valves in the area)")
    for r in v["per_pump"]:
        print(f"    {r['pump']:8s} truth {r['truth_valves']:2d} {r['by_level']}  scene {r['scene_valves']}")
    if "matching" in s:
        m = s["matching"]
        print(f"matching: {m['matched']} pairs for {m['pid_components']} P&ID components; equipment {m['equipment_right']} "
              f"right / {m['equipment_wrong']} wrong; valves {m['valves_right']} right / {m['valves_wrong']} wrong")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene"); ap.add_argument("truth"); ap.add_argument("match", nargs="?")
    ap.add_argument("--box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("-o", "--output")
    a = ap.parse_args(argv)
    rep = json.loads(Path(a.match).read_text()) if a.match else None
    s = score(Graph.load(a.scene), Graph.load(a.truth), rep, box=(a.box[:2], a.box[2:]) if a.box else None)
    print_score(s)
    if a.output:
        Path(a.output).write_text(json.dumps(s, indent=2, default=str))


if __name__ == "__main__":
    main()
