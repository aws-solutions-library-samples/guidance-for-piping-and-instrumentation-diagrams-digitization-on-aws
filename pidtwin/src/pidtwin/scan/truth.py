"""Validation kit: a ground-truth plant graph for one pump area of a scanned site, for scoring the
scan pipeline where no P&IDs exist.

It deliberately uses none of the segmentation (the answer key must not come from the system under
test), and it is built at two levels so a person with no piping background can stand behind it:

- what a person checks: the questions on check.html are answerable from photos - is this a pump,
  which pump a sign belongs to, do these pipes join, how many handwheels are on this pipe;
- what two models agree on: valve types and fittings come from two models tracing the same photos
  (Claude Opus and Claude Sonnet); only items both traced alike are kept, the rest are recorded.

  python -m pidtwin.scan.truth draft scan.e57 --cloud area.npz --box X0 Y0 Z0 X1 Y1 Z1 -o truth/
      pumps found in the photos -> each pump's lines traced by both models -> truth/check.html
  (open check.html, answer, download answers.json)
  python -m pidtwin.scan.truth build truth/skid.consensus.json --answers answers.json -o truth/skid
      -> skid.graph.json (score against it with 'pidtwin scan score'), skid.png (the drawn sheet)

Nothing here is ground truth until a person has answered the check page.
"""
import concurrent.futures as cf
import html
import json
import re
from pathlib import Path

import numpy as np

from .e57 import panoramas
from .photo import ensure_extracted
from .survey import spread, view_cameras, views
from .tags import locate, norm_tag

TRUTH_MODEL = "Claude Opus 5.5"     # not classify's default, so the answer key does not share its errors
KINDS = ("equipment", "valve", "instrument", "fitting")

INVENTORY_PROMPT = """These are __N__ photos taken from one spot inside an industrial process plant,
looking in different directions. We are drawing the P&ID for this area by hand, so we need every
process item you can see clearly:
- equipment: pumps, vessels, tanks, filters, exchangers, boilers, burners, softeners, membrane units
- valves: every manual or actuated valve (gate, globe, ball, butterfly, check, relief, control, solenoid)
- instruments: gauges, transmitters, switches, sensors, flow meters, analysers, sight glasses
- fittings: strainers, reducers that change line size, blinds, expansion joints (not plain flanges,
  elbows, tees or unions)
Skip electrical items (junction boxes, panels, conduit), structure, supports, and anything too far
or too blurred to identify.

Answer with JSON only:
{"items": [{"photo": photo number starting at 1, "x": 0-1000, "y": 0-1000 (centre of the item in
that photo, from the top-left), "kind": "equipment" | "valve" | "instrument" | "fitting",
"type": short specific type, e.g. "vertical multistage centrifugal pump", "gate valve",
"pressure gauge", "y-strainer", "tag": tag exactly as printed on or beside it, or null,
"size": nominal size if legible or obvious, or null,
"description": a few words that would let someone find it again, e.g. "blue motor, left pump
of the pair on the concrete plinth"}]}
List an item once per photo; it is fine to list the same item again in another photo."""


def _model(name):
    from ..digitize.pipeline import MODELS
    key = next(n for n in MODELS if name.lower() in n.lower())
    return key, MODELS[key]


def in_box(images, box, margin=0.0):
    lo, hi = (np.asarray(b, float) for b in box)
    return [i for i in images if i.get("model") == "spherical"
            and np.all(np.asarray(i["position"]) >= lo - margin) and np.all(np.asarray(i["position"]) <= hi + margin)]


def inventory(e57, box, tree, out_dir, n=12, model=TRUTH_MODEL, per_call=6, workers=3, log=print):
    """Stage 1. Returns (items, report): merged items, and the raw per-panorama answers."""
    from ..digitize.pipeline import call_json
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name, model_id = _model(model)
    picked = spread(in_box(panoramas(e57), box), n)
    ensure_extracted(e57, picked, out_dir / "pano")
    log(f"inventory: {len(picked)} panoramas x {len(view_cameras(picked[0]))} views with {name}")

    def one(img):
        vs = views(img)
        paths = [out_dir / f"inv_p{img['index']:03d}_{k + 1:02d}.jpg" for k in range(len(vs))]
        for v, path in zip(vs, paths):
            v.save(path, quality=92)
        found, usage = [], {}
        for b in range(0, len(vs), per_call):
            batch = vs[b:b + per_call]
            ans, _, u, _ = call_json(model_id, batch, INVENTORY_PROMPT.replace("__N__", str(len(batch))))
            for key in set(usage) | set(u):
                usage[key] = usage.get(key, 0) + u.get(key, 0)
            listed = ans.get("items") if isinstance(ans, dict) else None
            for it in listed or []:
                if not isinstance(it, dict) or it.get("kind") not in KINDS:
                    continue
                k = b + max(1, min(len(batch), int(it.get("photo") or 1))) - 1
                found.append({**it, "photo": k + 1, "view": str(paths[k]), "panorama": img["index"]})
        return img, found, usage

    report, usage_all = [], {}
    with cf.ThreadPoolExecutor(workers) as ex:
        for img, found, usage in ex.map(one, picked):
            for it in found:
                it["position"] = locate(it, img, tree)
            for key, val in usage.items():
                usage_all[key] = usage_all.get(key, 0) + val
            report.append({"panorama": img["index"], "position": img["position"], "items": found})
            log(f"  pano {img['index']:3d}: {len(found)} items")
    items = merge_sightings([it for r in report for it in r["items"]], box)
    (out_dir / "inventory.json").write_text(json.dumps({"items": items, "report": report, "model": model_id,
                                                        "usage": usage_all}, indent=2, default=str))
    return items, report, model_id, usage_all


def _close(a, b, kind):
    # sightings of one item land on different parts of it, so big things get a wider radius
    reach = {"equipment": 0.6, "valve": 0.25, "instrument": 0.25, "fitting": 0.3}[kind]
    return np.linalg.norm(np.asarray(a) - np.asarray(b)) <= reach


def merge_sightings(sightings, box, pad=0.3):
    """Sightings of one item from different panoramas -> one item. Same kind, close in 3D; a tag
    read on either side must not disagree. Sightings outside the area or not placed are dropped."""
    lo = np.asarray(box[0], float) - pad
    hi = np.asarray(box[1], float) + pad
    pts = [s for s in sightings if s.get("position") is not None
           and np.all(np.asarray(s["position"]) >= lo) and np.all(np.asarray(s["position"]) <= hi)]
    groups = []
    for s in sorted(pts, key=lambda s: (s["kind"], s["panorama"])):
        for g in groups:
            if g[0]["kind"] != s["kind"]:
                continue
            centre = np.mean([q["position"] for q in g], 0)
            tags = {norm_tag(q["tag"]) for q in g if q.get("tag")}
            if _close(centre, s["position"], s["kind"]) and not (s.get("tag") and tags and norm_tag(s["tag"]) not in tags):
                g.append(s)
                break
        else:
            groups.append([s])
    items = []
    counters = {k: 0 for k in KINDS}
    for g in groups:
        kind = g[0]["kind"]
        counters[kind] += 1
        types = [q.get("type") for q in g if q.get("type")]
        tags = [q["tag"] for q in g if q.get("tag")]
        items.append({"id": f"{kind[0].upper()}{counters[kind]}", "kind": kind,
                      "type": max(set(types), key=types.count) if types else None,
                      "tag": max(set(tags), key=tags.count) if tags else None,
                      "position": np.round(np.mean([q["position"] for q in g], 0), 3).tolist(),
                      "panoramas": sorted({q["panorama"] for q in g}), "sightings": len(g),
                      "descriptions": sorted({q.get("description") for q in g if q.get("description")})[:4],
                      "views": [{"view": q["view"], "x": q["x"], "y": q["y"]} for q in g][:4],
                      "review": "seen from one panorama" if len({q["panorama"] for q in g}) < 2 else None})
    return items


# ---------- one skid in full detail: pump chains -> skid spec -> (review) -> plant graph ----------

TRACE_PROMPT = """Photos from inside a process plant, from different positions. A MAGENTA box marks one pump (the pump
casing; its motor is beside it). We are drawing this pump's P&ID by hand. Trace its piping as far as you can see:

- suction: items on the suction (inlet) line in order, starting at the pump and moving away from it
- discharge: items on the discharge (outlet) line in order, starting at the pump and moving away from it
- other: instruments or valves on the pump itself, or on small branches (drains, vents, seal lines)

Count valves (gate, globe, ball, check, butterfly...), instruments (pressure gauge, transmitter, switch...),
and fittings that matter on a P&ID (strainers, reducers that change line size, flexible connectors).
Do not list elbows, plain flanges, unions or supports.

Answer JSON only:
{"suction": {"items": [{"kind": "valve"|"instrument"|"fitting", "type": "...", "tag": exact or null}],
             "size": nominal line size if you can judge it, or null,
             "goes_to": where the line goes after the last item, e.g. "joins a common suction header running
                        along the pad, shared with the other pumps" or "rises to the overhead rack",
             "shared_with_other_pumps": true | false | null},
 "discharge": {same fields},
 "other": [{"kind": ..., "type": ..., "tag": ..., "on": "pump casing" | "suction" | "discharge" | "..."}],
 "pump_type": "...", "pump_tag": exact or null, "confidence": 0-1, "notes": "anything unclear"}"""


def trace_pumps(pumps, e57, tree, out_dir, model=TRUTH_MODEL, k=3, views=None, workers=5):
    """Each pump's suction and discharge chains, traced by one model from close views of the pump.
    views ({pump id: [panorama index, ...]}) pins the panoramas, so a second model sees exactly the
    photos the first did. Returns (chains, model id, usage)."""
    from ..digitize.pipeline import call_json
    from .photo import best_views, view_of
    name, model_id = _model(model)
    out_dir = Path(out_dir)
    images = [i for i in panoramas(e57) if i.get("model") == "spherical"]
    by_index = {i["index"]: i for i in images}

    def one(item):
        n, p = item
        pid = p.get("id") or f"pump{n + 1}"
        c = np.asarray(p["casing"] if "casing" in p else p["position"], float)
        box = [(c - 0.25).tolist(), (c + 0.25).tolist()]
        vs = [by_index[i] for i in views[pid]] if views else best_views(images, box, tree=tree, k=k, max_dist=5.0)
        ensure_extracted(e57, vs, out_dir / "pano")
        ims = []
        for j, v in enumerate(vs):
            path = out_dir / f"chain_{pid}_{j}.jpg"
            im, _ = view_of(v, box, margin=0.9, size=1100)
            if not path.exists():
                im.save(path, quality=92)
            ims.append(im)
        ans, _, usage, _ = call_json(model_id, ims, TRACE_PROMPT)
        return {"pump": pid, "casing": c.tolist(), "motor": p.get("motor"), "views": [v["index"] for v in vs],
                "answer": ans if isinstance(ans, dict) else {}, "model": model_id}, usage

    usage_all, chains = {}, []
    with cf.ThreadPoolExecutor(workers) as ex:
        for chain, usage in ex.map(one, list(enumerate(pumps))):
            chains.append(chain)
            for key, val in usage.items():
                usage_all[key] = usage_all.get(key, 0) + val
    return chains, model_id, usage_all

SPEC_DOC = """Skid spec: the hand-checkable description of a pump skid that the plant graph is built from.
{"area": str, "pumps": [{"id", "tag", "type", "position": [x, y, z],
   "suction"/"discharge": {"items": [{"kind": "valve"|"instrument"|"fitting", "type", "tag"}],
                           "size", "goes_to", "shared": bool},
   "other": [{"kind", "type", "tag", "on"}], "notes"}],
 "groups": [[pump ids whose shared lines join one header, in order along the header], ...]}
Items are listed from the pump outward. Instruments hang off the item before them by an impulse
line (the P&ID convention in graph/build.py); a root valve listed just before an instrument is
recorded on the instrument rather than drawn."""

BRANCH = ("tap", "root", "vent", "drain", "sample")


def draft_spec(chains, area, tags=None):
    """Skid spec drafted from the model's pump traces (and confirmed tags placed near the pumps)."""
    pumps = []
    for c in chains:
        a = c.get("answer") or {}
        side = lambda s: {"items": [{"kind": i.get("kind"), "type": i.get("type"), "tag": i.get("tag")}
                                    for i in (a.get(s) or {}).get("items", []) if i.get("kind") in KINDS],
                          "size": (a.get(s) or {}).get("size"), "goes_to": (a.get(s) or {}).get("goes_to"),
                          "shared": bool((a.get(s) or {}).get("shared_with_other_pumps"))}
        pumps.append({"id": c["pump"], "tag": a.get("pump_tag"), "type": a.get("pump_type"),
                      "position": c["casing"], "motor": c.get("motor"), "views": c.get("views"),
                      "suction": side("suction"), "discharge": side("discharge"),
                      "other": [o for o in a.get("other") or [] if o.get("kind") in KINDS
                                and "flush" not in str(o.get("type")).lower()],
                      "notes": a.get("notes"), "model_confidence": a.get("confidence")})
    for p, t in _tag_pumps(pumps, tags or []).items():
        next(q for q in pumps if q["id"] == p)["tag"] = t
    # pumps sharing a header: adjacent along their row, both saying so
    groups, used = [], set()
    for p in pumps:
        if p["id"] in used or not (p["suction"]["shared"] or p["discharge"]["shared"]):
            continue
        mates = [q for q in pumps if q["id"] not in used and (q["suction"]["shared"] or q["discharge"]["shared"])
                 and np.linalg.norm(np.asarray(q["position"][:2]) - np.asarray(p["position"][:2])) < 2.5]
        mates.sort(key=lambda q: (q["position"][1], q["position"][0]))
        if len(mates) > 1:
            groups.append([q["id"] for q in mates])
            used |= {q["id"] for q in mates}
    return {"area": area, "doc": SPEC_DOC, "pumps": pumps, "groups": groups}


def _tag_pumps(pumps, tags, reach=1.5, margin=0.3):
    from ..graph.schema import Graph, Node
    from .tags import attach
    g = Graph(source="scene", nodes=[Node(id=p["id"], category="equipment", type="pump",
                                          position=p.get("motor") or p["position"]) for p in pumps])
    attach(g, [t for t in tags if t.get("status") == "confirmed"], reach=reach, margin=margin)
    return {n.id: n.tag for n in g.nodes if n.tag}


def spec_graph(spec):
    """Plant graph (source "pid") from a skid spec: each line is a chain of pipe segments and items,
    instruments and tap valves hang off tees, shared lines meet a header that leaves the skid."""
    from ..graph.build import dexpi_class
    from ..graph.schema import Edge, Graph, Node
    nodes, edges, count = {}, [], {}

    def new(prefix, category, pos, **kw):
        count[prefix] = count.get(prefix, 0) + 1
        nid = f"{prefix}{count[prefix]}"
        kw.setdefault("dexpi_class", dexpi_class(category, kw.get("type")))
        nodes[nid] = Node(id=nid, category=category, attrs={"site_position": list(pos)}, **kw)
        return nid

    def pipe(a, b, size=None):
        pa, pb = (np.asarray(nodes[x].attrs["site_position"], float) for x in (a, b))
        p = new("L", "pipe", (pa + pb) / 2, nominal_size=size)
        edges.extend([Edge(src=a, dst=p), Edge(src=p, dst=b)])
        return p

    def tag_for(item, prefix):
        return item.get("tag") or None

    def instrument_tag(t):
        t = (t or "").lower()
        code = "PI" if "gauge" in t else "PT" if "transmitter" in t else "PS" if "switch" in t else \
            "TI" if "temp" in t else "FI" if "flow" in t else "LI" if "level" in t else "XI"
        count[code] = count.get(code, 0) + 1
        return f"{code}-{count[code]}"

    ends = {}
    # schematic layout, as a P&ID draws a pump skid: one row per pump (grouped pumps adjacent),
    # suction to the left, discharge to the right, branches above. Site positions stay on the pumps.
    order = [pid for g in spec.get("groups", []) for pid in g]
    order += [q["id"] for q in sorted(spec["pumps"], key=lambda q: q["position"][1]) if q["id"] not in order]
    row = {pid: r for r, pid in enumerate(order)}
    for p in spec["pumps"]:
        pos = np.array([0.0, -3.0 * row[p["id"]], 0.0])
        pid = new("P", "equipment", pos, type=p.get("type") or "pump", tag=p.get("tag") or f"PUMP-{p['id'][-1]}")
        nodes[pid].attrs["site_position_m"] = p["position"]
        if p.get("motor"):
            nodes[pid].attrs["site_motor_m"] = p["motor"]
        nodes[pid].attrs["verified"] = "human" if spec.get("reviewed") and "shared_source" in p["suction"] else None
        for s, direction in (("suction", -1.0), ("discharge", 1.0)):
            line = dict(p[s], size=nominal(p[s].get("size")))
            prev, step, k = pid, np.array([direction * 1.6, 0, 0]), 0
            items = line["items"]
            i = 0
            while i < len(items):
                it = items[i]
                k += 1
                here = pos + step * k
                t = str(it.get("type") or "").lower()
                root = it["kind"] == "valve" and any(b in t for b in ("root", "gauge", "instrument")) \
                    and i + 1 < len(items) and items[i + 1]["kind"] == "instrument"
                if root:                        # an instrument's root valve: recorded on the instrument
                    i += 1
                    it, t = items[i], str(items[i].get("type") or "").lower()
                if it["kind"] == "instrument":
                    # the P&ID convention (graph/build.py): an impulse edge to the item it measures, no tee
                    ins = new("I", "instrument", here + [0, 1.3, 0], type=it.get("type"),
                              tag=it.get("tag") or instrument_tag(it.get("type")))
                    ins_node = nodes[ins]
                    ins_node.attrs["root_valve"] = root
                    ins_node.attrs["verified"] = it.get("verified")
                    edges.append(Edge(src=prev, dst=ins, kind="impulse"))
                elif any(b in t for b in BRANCH):
                    tee = new("T", "tee", here)
                    pipe(prev, tee, line.get("size"))
                    up = 1.0 if "vent" in t else -1.0
                    v = new("V", "valve", here + [0, 0.8 * up, 0], type=it.get("type"), tag=tag_for(it, "V"))
                    nodes[v].attrs["verified"] = it.get("verified")
                    e = new("X", "end", here + [0, 1.5 * up, 0], text="VENT" if "vent" in t else "DRAIN" if "drain" in t else "TAP")
                    edges.append(Edge(src=tee, dst=v))
                    edges.append(Edge(src=v, dst=e))
                    prev = tee
                else:
                    node = new("V" if it["kind"] == "valve" else "F", it["kind"], here, type=it.get("type"),
                               tag=tag_for(it, "V"))
                    nodes[node].attrs["verified"] = it.get("verified")
                    pipe(prev, node, line.get("size"))
                    prev = node
                i += 1
            ends[(p["id"], s)] = (prev, pos + step * (k + 1), line)
        for o in p.get("other") or []:
            t = str(o.get("type") or "").lower()
            if o["kind"] == "valve":
                v = new("V", "valve", pos + [0.5, -0.9, 0], type=o.get("type"), tag=o.get("tag"))
                e = new("X", "end", pos + [0.5, -1.6, 0], text="VENT" if "vent" in t else "DRAIN")
                edges.extend([Edge(src=pid, dst=v), Edge(src=v, dst=e)])
            elif o["kind"] == "instrument":
                ins = new("I", "instrument", pos + [-0.5, 1.3, 0], type=o.get("type"),
                          tag=o.get("tag") or instrument_tag(o.get("type")))
                edges.append(Edge(src=pid, dst=ins, kind="impulse"))
    for s in ("suction", "discharge"):
        done = set()
        for group in spec.get("groups", []):
            shared = [pid for pid in group if next(q for q in spec["pumps"] if q["id"] == pid)[s]["shared"]]
            if len(shared) < 2:
                continue
            prev = None
            column = direction_of(s) * 1.6 * (1 + max(len(next(q for q in spec["pumps"] if q["id"] == x)[s]["items"])
                                                      for x in shared) + 1)
            for pid in shared:
                last, pos, line = ends[(pid, s)]
                pos = np.array([column - direction_of(s) * 1.6, pos[1], 0])
                done.add(pid)
                if prev is None:                 # the header starts at the first pump's line: no tee
                    prev = last
                    continue
                tee = new("T", "tee", pos + [direction_of(s) * 0.4, 0, 0])
                pipe(last, tee, line.get("size"))
                pipe(prev, tee, line.get("size"))
                prev = tee
            out = new("X", "end", np.asarray(nodes[prev].attrs["site_position"]) + [0, 2.0, 0],
                      text=f"{s.upper()} HEADER")
            pipe(prev, out)
        for (pid, side), (last, pos, line) in ends.items():
            if side != s or pid in done:
                continue
            label = _short(line.get("goes_to")) or ("FROM" if s == "suction" else "TO") + " PROCESS"
            out = new("X", "end", pos, text=label)
            pipe(last, out, line.get("size"))
    return Graph(source="pid", nodes=list(nodes.values()), edges=edges)


def nominal(size):
    """A clean nominal size from the model's description ('2" (approx.)' -> '2"'), or None."""
    t = str(size or "")
    if re.search(r'\d(?:\.\d)?\s*-\s*\d+(?:\.\d)?\s*(?:"|in\b|inch)', t) and not re.search(r'\d-\d/\d', t):
        return None                          # a range ("about 2-3 in") means the size was not judged
    m = re.search(r'(\d+(?:-\d/\d)?|\d/\d)\s*(?:"|in\b|inch)', t)
    return f'{m.group(1)}"' if m else None


def direction_of(side):
    return -1.0 if side == "suction" else 1.0


def _short(text, n=18):
    """A few words for an off-skid label, from the model's description of where a line goes."""
    t = str(text or "").lower()
    for key, label in (("rack", "TO PIPE RACK"), ("overhead", "TO OVERHEAD"), ("header", "HEADER"),
                       ("vessel", "FROM VESSEL"), ("tank", "FROM TANK"), ("column", "FROM COLUMN"),
                       ("boiler", "TO BOILER")):
        if key in t:
            return label
    return t.upper()[:n] if t else None


REVIEW_HTML = """<!doctype html><meta charset="utf-8"><title>Skid review: __AREA__</title>
<style>
body{font:14px system-ui,sans-serif;margin:20px;max-width:1500px} h2{margin:28px 0 6px}
.card{border:1px solid #bbb;border-radius:8px;padding:12px;margin:14px 0}
.photos img{height:300px;margin:2px;border:1px solid #ddd} label{display:inline-block;width:110px;color:#555}
textarea{width:620px;height:92px;font:13px ui-monospace,monospace} input[type=text]{width:620px}
.side{display:inline-block;vertical-align:top;margin-right:22px} .hint{color:#777;font-size:12px}
button{font-size:15px;padding:8px 16px} .sheet img{max-width:100%;border:1px solid #ccc}
</style>
<h1>Pump skid ground truth: please check every pump</h1>
<p>This is a <b>draft</b> traced from the scan's photos by __MODEL__. Each card shows the photos it used; the magenta
box marks the pump. Correct anything wrong or missing, then press <b>Download skid.json</b> and send the file back.
Items are listed <b>from the pump outward</b>, one per line: <code>kind: type | tag</code>, where kind is
<code>valve</code>, <code>instrument</code> or <code>fitting</code> (tag optional). Leave elbows, flanges and supports out.</p>
<p class="hint">Shared header groups: pumps whose lines join one header, comma-separated, one group per line.</p>
<textarea id="groups" style="height:50px">__GROUPS__</textarea>
<div class="sheet"><h2>Draft drawing</h2><img src="__SHEET__"></div>
<div id="cards"></div>
<p><button onclick="save()">Download skid.json</button></p>
<script>
const spec = __SPEC__;
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const lines = items => items.map(i => `${i.kind}: ${i.type ?? ""}` + (i.tag ? ` | ${i.tag}` : "")).join("\\n");
const parse = text => text.split("\\n").map(l => l.trim()).filter(Boolean).map(l => {
  const [head, tag] = l.split("|").map(s => s.trim()); const k = head.indexOf(":");
  return {kind: (k > 0 ? head.slice(0, k) : "valve").trim(), type: (k > 0 ? head.slice(k + 1) : head).trim(), tag: tag || null};
});
function side(p, s) { const l = p[s]; return `<div class="side"><h3>${esc(s)}</h3>
  <textarea id="${esc(p.id)}-${s}-items">${esc(lines(l.items))}</textarea><br>
  <label>size</label><input type="text" id="${esc(p.id)}-${s}-size" value="${esc(l.size)}" style="width:120px">
  <label>shared header</label><input type="checkbox" id="${esc(p.id)}-${s}-shared" ${l.shared ? "checked" : ""}><br>
  <label>goes to</label><input type="text" id="${esc(p.id)}-${s}-goes" value="${esc(l.goes_to)}"></div>`; }
document.getElementById("cards").innerHTML = spec.pumps.map(p => `<div class="card"><h2>${esc(p.id)}</h2>
  <div class="photos">${(p.photos || []).map(f => `<img src="${esc(f)}">`).join("")}</div>
  <label>tag</label><input type="text" id="${esc(p.id)}-tag" value="${esc(p.tag)}" style="width:200px">
  <label>type</label><input type="text" id="${esc(p.id)}-type" value="${esc(p.type)}" style="width:400px">
  <span class="hint">model confidence ${esc(p.model_confidence ?? "?")} - ${esc(p.notes)}</span><br>
  ${side(p, "suction")}${side(p, "discharge")}
  <h3>on the pump itself</h3><textarea id="${esc(p.id)}-other">${esc(lines(p.other || []))}</textarea><br>
  <label>reviewer notes</label><input type="text" id="${esc(p.id)}-review" value="${esc(p.review)}"></div>`).join("");
function save() {
  const v = id => document.getElementById(id).value, c = id => document.getElementById(id).checked;
  for (const p of spec.pumps) {
    p.tag = v(`${p.id}-tag`) || null; p.type = v(`${p.id}-type`); p.review = v(`${p.id}-review`);
    for (const s of ["suction", "discharge"])
      p[s] = {...p[s], items: parse(v(`${p.id}-${s}-items`)), size: v(`${p.id}-${s}-size`) || null,
              goes_to: v(`${p.id}-${s}-goes`), shared: c(`${p.id}-${s}-shared`)};
    p.other = parse(v(`${p.id}-other`));
  }
  spec.groups = v("groups").split("\\n").map(l => l.split(",").map(s => s.trim()).filter(Boolean)).filter(g => g.length);
  spec.reviewed = new Date().toISOString();
  for (const p of spec.pumps) delete p.photos;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(spec, null, 1)], {type: "application/json"}));
  a.download = "skid.json"; a.click();
}
</script>"""


def _data_uri(path, max_side=1100, quality=85):
    """An image as a data: URI, so the page works wherever it is opened or sent."""
    import base64
    import io
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def review_page(spec, out_html, sheet, photos, model="the model"):
    """A page to check and correct the drafted skid spec; it downloads the corrected skid.json.
    Self-contained: the photos and the draft drawing are embedded, so it can be opened from
    anywhere or sent to a site engineer as one file."""
    out_html = Path(out_html)
    spec = json.loads(json.dumps(spec))
    for p in spec["pumps"]:
        p["photos"] = [_data_uri(f) for f in photos.get(p["id"], [])]
    page = (REVIEW_HTML.replace("__AREA__", html.escape(spec.get("area", ""))).replace("__MODEL__", html.escape(model))
            .replace("__SHEET__", _data_uri(sheet, max_side=2200, quality=90))
            .replace("__GROUPS__", html.escape("\n".join(", ".join(g) for g in spec.get("groups", []))))
            .replace("__SPEC__", json.dumps(spec).replace("</", "<\\/")))
    out_html.write_text(page)
    return out_html


def find_pumps(e57, box, tree, out_dir, n=8, model=TRUTH_MODEL):
    """Pumps in the area (find_equipment, pumps only), seen from two panoramas or more."""
    items, sightings, model_id, usage = find_equipment(e57, box, tree, out_dir, n=n, model=model)
    pumps = [{"id": f"pump{k + 1}", "position": it["position"], "type": it["type"], "panoramas": it["panoramas"]}
             for k, it in enumerate(i for i in items if _kindword(i["type"]) == "pump")]
    return pumps, items, model_id, usage


def draft(e57, cloud, box, out_dir, tags=None, area="", panoramas_n=8, log=print):
    """The machine half of the kit: pumps, both models' traces, the consensus spec and the check page.
    Returns the spec and the model cost in USD."""
    import glob
    from scipy.spatial import cKDTree
    from ..digitize.pipeline import cost
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tree = cKDTree(cloud.xyz[::4])
    pumps, items, mid, usage = find_pumps(e57, box, tree, out, n=panoramas_n)
    usd = cost(mid, usage) or 0.0
    (out / "equipment.json").write_text(json.dumps({"pumps": pumps, "equipment": items}, indent=1))
    log(f"{len(pumps)} pumps of {len(items)} equipment items")
    if not pumps:
        raise ValueError("no pump seen from two panoramas in the box; the kit traces pump lines, so pick a pump area")
    a, mid_a, ua = trace_pumps(pumps, e57, tree, out, model="Opus")
    b, mid_b, ub = trace_pumps(pumps, e57, tree, out, model="Sonnet", views={c["pump"]: c["views"] for c in a})
    usd += (cost(mid_a, ua) or 0.0) + (cost(mid_b, ub) or 0.0)
    (out / "chains.opus.json").write_text(json.dumps(a, indent=1))
    (out / "chains.sonnet.json").write_text(json.dumps(b, indent=1))
    spec = consensus_spec(sorted(a, key=lambda c: c["pump"]), sorted(b, key=lambda c: c["pump"]), area, tags)
    (out / "skid.consensus.json").write_text(json.dumps(spec, indent=1))
    photos = {p["id"]: sorted(glob.glob(str(out / f"chain_{p['id']}_*.jpg"))) for p in spec["pumps"]}
    simple_page(spec, out / "check.html", photos)
    log(f"wrote {out / 'check.html'}: {len(spec['pumps'])} pumps; model cost ${usd:.2f}")
    return spec, usd


def main(argv=None):
    """  python -m pidtwin.scan.truth draft scan.e57 --cloud area.npz --box X0 Y0 Z0 X1 Y1 Z1 -o truth/
           (pumps in the photos -> both models trace their lines -> truth/check.html for a person)
  python -m pidtwin.scan.truth build truth/skid.consensus.json --answers answers.json -o truth/skid
           (consensus spec + the person's answers -> graph, sheet, answer key)"""
    import argparse
    from ..graph.draw import draw
    from ..graph.validate import summary, validate
    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["draft", "build"])
    ap.add_argument("spec", help="build: the consensus spec; draft: the E57 file")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--title", default="PUMP SKID")
    ap.add_argument("--answers", help="answers.json from the check page, folded into a consensus spec")
    ap.add_argument("--cloud", help="draft: the area's points (pidtwin scan load ... -o area.npz)")
    ap.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    ap.add_argument("--tags", help="draft: placed.json from 'pidtwin scan tags', to name the pumps")
    ap.add_argument("--panoramas", type=int, default=8, help="draft: panoramas to look for pumps from")
    a = ap.parse_args(argv)
    if a.cmd == "draft":
        from .cloud import Cloud
        if not (a.cloud and a.box):
            ap.error("draft needs --cloud and --box")
        tags = json.loads(Path(a.tags).read_text())["tags"] if a.tags else None
        draft(a.spec, Cloud.load(a.cloud), (a.box[:3], a.box[3:]), a.output, tags=tags, area=a.title.lower(),
              panoramas_n=a.panoramas)
        return
    spec = json.loads(Path(a.spec).read_text())
    if a.answers:
        spec = apply_answers(spec, json.loads(Path(a.answers).read_text()))
        Path(f"{a.output}.spec.json").write_text(json.dumps(spec, indent=1))
    g = spec_graph(spec)
    out = Path(a.output)
    g.save(f"{out}.graph.json")
    im, key = draw(g, a.title + ("" if spec.get("reviewed") else " - DRAFT, NOT REVIEWED"))
    im.save(f"{out}.png")
    key["image"] = f"{out.name}.png"
    Path(f"{out}.truth.json").write_text(json.dumps(key, indent=2))
    print(f"wrote {out}.graph.json, {out}.png, {out}.truth.json: {len(key['equipment'])} equipment, "
          f"{len(key['valves'])} valves, {len(key['instruments'])} instruments, {len(key['connections'])} connections")
    print(f"  issues: {summary(validate(g)) or 'none'}" + ("" if spec.get("reviewed") else "  (spec not reviewed yet)"))


# ---------- two levels: what a person checks, what two models agree on ----------

PID_FITTINGS = ("strainer", "reducer", "blind", "expansion", "flexible", "orifice")
BASE_TYPES = ("gate", "globe", "ball", "check", "butterfly", "plug", "needle", "relief", "control",
              "strainer", "reducer", "gauge", "transmitter", "switch", "thermometer")


def _relevant(item):
    """Drop what the trace prompt asked to leave out but models list anyway (tees, spools, jackets)."""
    if item.get("kind") != "fitting":
        return item.get("kind") in ("valve", "instrument")
    return any(f in str(item.get("type") or "").lower() for f in PID_FITTINGS)


def _base(item):
    t = str(item.get("type") or "").lower()
    found = [b for b in BASE_TYPES if b in t]
    return found[0] if len(found) == 1 else None        # "globe/gate" names two: undecided


def agree_items(a, b):
    """Align two ordered item lists by kind (longest common subsequence). Returns (agreed, disputed):
    agreed items carry a type only when both models named the same basic type."""
    a, b = [i for i in a if _relevant(i)], [i for i in b if _relevant(i)]
    n, m = len(a), len(b)

    def score(x, y):                                  # same kind 1, and 0.5 more if the types agree too
        if x["kind"] != y["kind"]:
            return None
        return 1.5 if _base(x) and _base(x) == _base(y) else 1.0

    L = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            sc = score(a[i], b[j])
            L[i][j] = max(L[i + 1][j], L[i][j + 1], (L[i + 1][j + 1] + sc) if sc else 0.0)
    agreed, disputed, i, j = [], [], 0, 0
    while i < n and j < m:
        sc = score(a[i], b[j])
        if sc and L[i][j] == L[i + 1][j + 1] + sc:
            ba, bb = _base(a[i]), _base(b[j])
            agreed.append({"kind": a[i]["kind"], "type": ba if ba and ba == bb else None,
                           "tag": a[i].get("tag") if a[i].get("tag") == b[j].get("tag") else None,
                           "verified": "models", "said": [a[i].get("type"), b[j].get("type")]})
            i, j = i + 1, j + 1
        elif L[i + 1][j] >= L[i][j + 1]:
            disputed.append({**a[i], "only": "first"}); i += 1
        else:
            disputed.append({**b[j], "only": "second"}); j += 1
    disputed += [{**x, "only": "first"} for x in a[i:]] + [{**x, "only": "second"} for x in b[j:]]
    return agreed, disputed


def consensus_spec(chains_a, chains_b, area, tags=None):
    """Skid spec whose items are only those both traces agree on; the disputed ones are kept beside
    each line for the record. Header sharing and destinations are left for the person to answer."""
    spec = draft_spec(chains_a, area, tags)
    other = {c["pump"]: c.get("answer") or {} for c in chains_b}
    stats = {"agreed": 0, "disputed": 0, "typed": 0}
    for p in spec["pumps"]:
        a_ans = next(c for c in chains_a if c["pump"] == p["id"]).get("answer") or {}
        for side in ("suction", "discharge"):
            ag, dis = agree_items((a_ans.get(side) or {}).get("items", []), (other[p["id"]].get(side) or {}).get("items", []))
            p[side]["items"], p[side]["disputed"] = ag, dis
            sa, sb = (a_ans.get(side) or {}).get("shared_with_other_pumps"), (other[p["id"]].get(side) or {}).get("shared_with_other_pumps")
            p[side]["shared"] = bool(sa) and sa == sb
            p[side]["shared_models"] = [sa, sb]
            stats["agreed"] += len(ag)
            stats["disputed"] += len(dis)
            stats["typed"] += sum(1 for x in ag if x["type"])
        p["other"] = []                                   # pump-body drains and vents: not traced alike
    spec["consensus"] = {"models": [chains_a[0].get("model"), chains_b[0].get("model")], **stats}
    return spec


SIMPLE_HTML = """<!doctype html><meta charset="utf-8"><title>Pump skid check</title>
<style>
body{font:15px system-ui,sans-serif;margin:24px;max-width:1400px;line-height:1.45}
.card{border:1px solid #bbb;border-radius:8px;padding:14px;margin:18px 0}
.photos img{height:420px;margin:2px;border:1px solid #ddd;cursor:zoom-in} .q{margin:10px 0} .q b{display:inline-block;min-width:520px}
.hint{color:#666;font-size:13px;margin:2px 0 8px} input[type=number]{width:70px} input[type=text]{width:600px}
button{font-size:16px;padding:9px 18px} .help{background:#f4f6fa;padding:10px 14px;border-radius:6px}
</style>
<h1>Pump skid check</h1>
<div class="help">No piping knowledge needed: every question can be answered by looking at the photos.
<ul><li>Each card shows one pump from three positions. The pump the questions are about is outlined with a thick
<b style="color:#e0e">pink-purple (magenta) box</b>. Click a photo to open it full size.</li>
<li>These pumps have an <b>inlet</b> going into the front end of the pump body, and an <b>outlet</b> coming out of
its top. The motor sits behind the pump body.</li>
<li>A <b>handwheel</b> is a round wheel you turn (often green or red); a <b>lever</b> is a straight handle. Each is one valve.</li>
<li>Answer "can't tell" whenever the photos don't show it. That is a useful answer, not a failure.</li></ul>
When done, press <b>Download answers.json</b> at the bottom and send me the file.</div>
<div id="cards"></div>
<div class="card"><h2>The __SIGNTAG__ sign</h2><p class="hint">__SIGNHINT__</p>
<div class="photos">__SIGNPHOTOS__</div>
<div class="q"><b>__SIGNQ__</b> <span id="sign"></span></div>
<div class="q"><b>Are there pumps in this area that have no card above? How many?</b>
<input type="number" id="extra" min="0" value="0"></div>
<div class="q"><b>Anything else we should know?</b><br><input type="text" id="notes"></div></div>
<p><button onclick="save()">Download answers.json</button></p>
<script>
const pumps = __PUMPS__, signChoices = __SIGNCHOICES__;
// tags and types are model-read text: escaped before they reach markup or attributes
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const radios = (name, opts) => opts.map(o => `<label><input type="radio" name="${esc(name)}" value="${esc(o)}"> ${esc(o)}</label>`).join(" &nbsp; ");
document.getElementById("cards").innerHTML = pumps.map(p => `<div class="card"><h2>${esc(p.id)}${p.tag ? " - sign reads " + esc(p.tag) : ""}</h2>
 <div class="photos">${p.photos.map(f => `<img src="${esc(f)}" onclick="window.open().document.write('<img src=&quot;'+this.src+'&quot; style=&quot;max-width:100%&quot;>')">`).join("")}</div>
 <div class="q"><b>Is the magenta box on a pump?</b> ${radios(p.id + "-is", ["yes", "no", "can't tell"])}</div>
 ${p.tag ? `<div class="q"><b>Is the ${esc(p.tag)} sign on a post next to this pump?</b> ${radios(p.id + "-tagok", ["yes", "no", "can't tell"])}</div>` : ""}
 <div class="q"><b>Does the INLET pipe join a pipe shared with a neighbouring pump?</b> ${radios(p.id + "-sj", ["yes", "no", "can't tell"])}</div>
 <div class="q"><b>How many handwheels or levers are on the INLET pipe, from the pump to where it leaves the photos?</b>
   <input type="number" min="0" id="${esc(p.id)}-sh"> <label><input type="checkbox" id="${esc(p.id)}-shx"> can't tell</label></div>
 <div class="q"><b>Does the OUTLET pipe join a pipe shared with a neighbouring pump?</b> ${radios(p.id + "-dj", ["yes", "no", "can't tell"])}</div>
 <div class="q"><b>How many handwheels or levers are on the OUTLET pipe, from the pump to where it leaves the photos?</b>
   <input type="number" min="0" id="${esc(p.id)}-dh"> <label><input type="checkbox" id="${esc(p.id)}-dhx"> can't tell</label></div>
 <div class="q"><b>Notes</b><br><input type="text" id="${esc(p.id)}-notes"></div></div>`).join("");
document.getElementById("sign").innerHTML = radios("sign", signChoices);
function save() {
  const r = n => (document.querySelector(`input[name="${CSS.escape(n)}"]:checked`) || {}).value || null;
  const num = (id) => document.getElementById(id + "x").checked || document.getElementById(id).value === "" ? null : +document.getElementById(id).value;
  const out = {pumps: {}, sign: r("sign"), extra_pumps: +document.getElementById("extra").value,
               notes: document.getElementById("notes").value, answered: new Date().toISOString()};
  for (const p of pumps) out.pumps[p.id] = {is_pump: r(p.id + "-is"), tag_ok: p.tag ? r(p.id + "-tagok") : null,
    suction: {joins: r(p.id + "-sj"), handwheels: num(p.id + "-sh")},
    discharge: {joins: r(p.id + "-dj"), handwheels: num(p.id + "-dh")},
    notes: document.getElementById(p.id + "-notes").value};
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "answers.json"; a.click();
}
</script>"""


def simple_page(spec, out_html, photos, unassigned_sign=None, sign_photos=()):
    """Questions anyone can answer from the photos: is it a pump, whose sign, do pipes join, how many
    handwheels. Valve types and fittings are left to the two-model consensus."""
    pumps = [{"id": p["id"], "tag": p.get("tag"), "photos": [_data_uri(f) for f in photos.get(p["id"], [])]}
             for p in spec["pumps"]]
    if unassigned_sign:
        tag, choices = unassigned_sign
        q, opts = f"Which pump is the {tag} sign for?", choices + ["can't tell"]
    else:
        q, opts = "Is every sign accounted for?", ["yes", "no"]
    tag = unassigned_sign[0] if unassigned_sign else ""
    onclick = ('onclick="window.open().document.write(\'<img src=&quot;\'+this.src+\'&quot; '
               'style=&quot;max-width:100%&quot;>\')"')
    page = (SIMPLE_HTML.replace("__PUMPS__", json.dumps(pumps).replace("</", "<\\/"))
            .replace("__SIGNTAG__", html.escape(tag))
            .replace("__SIGNHINT__", html.escape(f"The magenta box is the {tag} sign. The pumps it could belong to are "
                     "boxed and named in other colours. A sign usually stands at the pump it names.") if sign_photos else "")
            .replace("__SIGNPHOTOS__", "".join(f'<img src="{_data_uri(f)}" {onclick}>' for f in sign_photos))
            .replace("__SIGNQ__", html.escape(q)).replace("__SIGNCHOICES__", json.dumps(opts).replace("</", "<\\/")))
    Path(out_html).write_text(page)
    return Path(out_html)


def pump_rows(pumps, across=0.4, along=1.6):
    """Pumps standing in one row: nearly the same position across the row, each within `along`
    metres of the next. The test skid's two rows were 0.8 m apart across and 1.25 m apart along."""
    rows = []
    for p in sorted(pumps, key=lambda q: (round(q["position"][0], 1), q["position"][1])):
        for row in rows:
            last = row[-1]["position"]
            if abs(p["position"][0] - last[0]) <= across and abs(p["position"][1] - last[1]) <= along:
                row.append(p)
                break
        else:
            rows.append([p])
    return [sorted(r, key=lambda q: q["position"][1]) for r in rows]


def apply_answers(spec, answers):
    """Fold the person's answers into the consensus spec. Their answers decide what is a pump, which
    sign is whose and which lines share a header; a handwheel count that disagrees with the models'
    agreed valves marks that line's valve detail as unconfirmed rather than overriding it."""
    spec = json.loads(json.dumps(spec))
    keep = []
    for p in spec["pumps"]:
        a = answers["pumps"].get(p["id"], {})
        if a.get("is_pump") == "no":
            continue
        if a.get("tag_ok") == "no":
            p["tag"] = None
        for side in ("suction", "discharge"):
            s, ans = p[side], a.get(side, {})
            if ans.get("joins") in ("yes", "no"):
                s["shared"], s["shared_source"] = ans["joins"] == "yes", "human"
            else:
                s["shared_source"] = "models" if s["shared"] else "none"
            valves = sum(1 for i in s["items"] if i["kind"] == "valve")
            count = ans.get("handwheels")
            s["handwheels_counted"] = count
            s["valves_confirmed"] = count is not None and count == valves
            for i in s["items"]:
                if i["kind"] != "valve":
                    i["verified"] = "models"
                elif s["valves_confirmed"]:
                    i["verified"] = "models+human"
                else:
                    i["verified"] = "models, person counted fewer" if count is not None and count < valves else "models"
            # valves the person counted but the models did not agree on: a fact without a type or place,
            # so untyped valves at the far end of the line
            if count is not None and count > valves:
                s["items"] += [{"kind": "valve", "type": None, "tag": None, "verified": "human"}] * (count - valves)
        p["review"] = a.get("notes")
        keep.append(p)
    spec["pumps"] = keep
    sign = answers.get("sign")
    if sign and sign.startswith("pump"):
        tag = spec.get("unassigned_sign")
        for p in spec["pumps"]:
            if p["id"] == sign and tag:
                p["tag"] = tag
    # which pumps can share a header: neighbours in one row. The person's "joins" answers then decide,
    # per line, which of them actually do (the draft's groups came from the models alone)
    spec["groups"] = [[q["id"] for q in row] for row in pump_rows(keep) if len(row) > 1]
    spec["reviewed"] = answers.get("answered")
    spec["extra_pumps_reported"] = answers.get("extra_pumps")
    spec["reviewer_notes"] = answers.get("notes")
    return spec




# ---------- an equipment-and-connections area (e.g. a packaged treatment skid) ----------

EQUIP_PROMPT = """Photo from inside an industrial process plant. List every piece of EQUIPMENT you can see:
pumps (with motor), vessels, tanks, filter or softener vessels, cartridge filter housings, membrane
vessels (each long tube separately if you can tell them apart), heat exchangers, boilers, blowers,
compressors, chemical dosing pumps. Not valves, gauges, instruments, pipes, electrical cabinets or
control panels, structure.
Answer with JSON only: {"items": [{"type": short specific type, "x": 0-1000, "y": 0-1000 (centre of
the item, from the top-left), "description": a few words to find it again}]}"""

CONNECT_PROMPT = """Photos of one area of an industrial plant from different positions. Each lettered box marks
one piece of equipment; the same letter is the same item in every photo. Which pairs of lettered
items are joined DIRECTLY by a pipe? A pipe may pass through valves, gauges, fittings or tees, but
not through another lettered item. Only list pairs you can actually see the pipe for.
Answer with JSON only: {"pairs": [{"a": letter, "b": letter, "confidence": 0-1, "how": "few words"}]}"""


def find_equipment(e57, box, tree, out_dir, n=8, model=TRUTH_MODEL, workers=4, size=1100, fov=80.0):
    """Equipment in an area, from views out of panoramas spread over it, placed in 3D and merged.
    Kept when seen from two panoramas or more."""
    from ..digitize.pipeline import call_json
    from .photo import look_at, pixel_ray
    from .tags import first_hit
    name, model_id = _model(model)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lo, hi = (np.asarray(b, float) for b in box)
    centre = (lo + hi) / 2
    picked = spread(in_box(panoramas(e57), [lo, hi]), n)
    ensure_extracted(e57, picked, out_dir / "pano")
    jobs = []
    for img in picked:
        p = np.asarray(img["position"], float)
        d = centre - p
        d[2] = 0
        base = np.arctan2(d[1], d[0]) if np.linalg.norm(d) > 0.5 else 0.0
        for k, a in enumerate((base - 0.9, base, base + 0.9)):        # three directions round the centre
            target = p + np.array([np.cos(a), np.sin(a), -0.45])
            jobs.append((img, target, k))

    def one(job):
        img, target, k = job
        im = look_at(img, target, fov, size)
        path = out_dir / f"eq_p{img['index']:03d}_{k}.jpg"
        im.save(path, quality=90)
        ans, _, usage, _ = call_json(model_id, [im], EQUIP_PROMPT)
        found = []
        for it in (ans.get("items") or []) if isinstance(ans, dict) else []:
            try:
                r = pixel_ray(img, target, fov, size, float(it["x"]) / 1000 * size, float(it["y"]) / 1000 * size)
            except (KeyError, TypeError, ValueError):
                continue
            t = first_hit(tree, np.asarray(img["position"], float), r)
            if t is not None:
                found.append({"type": it.get("type"), "description": it.get("description"), "panorama": img["index"],
                              "position": (np.asarray(img["position"]) + t * r).round(3).tolist(), "view": str(path)})
        return found, usage

    sightings, usage_all = [], {}
    with cf.ThreadPoolExecutor(workers) as ex:
        for found, usage in ex.map(one, jobs):
            sightings += found
            for key, val in usage.items():
                usage_all[key] = usage_all.get(key, 0) + val
    items = []
    for s in sightings:
        p = np.asarray(s["position"])
        if not (np.all(p[:2] >= lo[:2] - 0.3) and np.all(p[:2] <= hi[:2] + 0.3)):
            continue
        for it in items:
            if np.linalg.norm(np.mean(it["points"], 0) - p) <= 0.6 and _kindword(it["types"][0]) == _kindword(s["type"]):
                it["points"].append(p); it["types"].append(s["type"]); it["panoramas"].add(s["panorama"])
                break
        else:
            items.append({"points": [p], "types": [s["type"]], "panoramas": {s["panorama"]}})
    out = []
    for it in items:
        if len(it["panoramas"]) < 2:
            continue
        types = [t for t in it["types"] if t]
        out.append({"id": f"Q{len(out) + 1}", "type": max(set(types), key=types.count) if types else None,
                    "position": np.mean(it["points"], 0).round(3).tolist(), "panoramas": sorted(it["panoramas"]),
                    "sightings": len(it["points"])})
    return out, sightings, model_id, usage_all


def _kindword(t):
    t = str(t or "").lower()
    for w in ("pump", "membrane", "cartridge", "softener", "filter", "tank", "vessel", "boiler", "exchanger", "blower"):
        if w in t:
            return w
    return t.split()[-1] if t else ""


LETTER_COLOURS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 200, 200),
                  (240, 50, 230), (128, 128, 0), (0, 128, 128), (170, 110, 40), (128, 0, 0), (0, 0, 128)]


def _letters(items):
    abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return {it["id"]: abc[k] for k, it in enumerate(items)}


def lettered_views(e57, items, box, out_dir, n=4, half=0.3, size=1300, fov=95.0):
    """Overview views of the area from n panoramas spread over it, every item boxed and lettered."""
    from .photo import look_at
    out_dir = Path(out_dir)
    lo, hi = (np.asarray(b, float) for b in box)
    centre = (lo + hi) / 2
    letters = _letters(items)
    marks = [([(np.asarray(it["position"]) - half).tolist(), (np.asarray(it["position"]) + half).tolist()],
              LETTER_COLOURS[k % len(LETTER_COLOURS)], letters[it["id"]]) for k, it in enumerate(items)]
    picked = spread(in_box(panoramas(e57), [lo, hi], margin=1.0), n)
    ensure_extracted(e57, picked, out_dir / "pano")
    out = []
    for img in picked:
        im = look_at(img, centre + [0, 0, -0.3], fov, size, marks=marks, mark_width=3)
        path = out_dir / f"overview_p{img['index']:03d}.jpg"
        im.save(path, quality=90)
        out.append(str(path))
    return out, letters


def trace_connections(view_paths, letters, model=TRUTH_MODEL):
    """Pairs of lettered items a pipe joins, from all the overview views together."""
    from PIL import Image
    from ..digitize.pipeline import call_json
    name, model_id = _model(model)
    ans, _, usage, _ = call_json(model_id, [Image.open(p) for p in view_paths], CONNECT_PROMPT)
    back = {v: k for k, v in letters.items()}
    pairs = []
    for x in (ans.get("pairs") or []) if isinstance(ans, dict) else []:
        a, b = str(x.get("a", "")).strip().upper(), str(x.get("b", "")).strip().upper()
        if a in back and b in back and a != b:
            pairs.append({"a": back[a], "b": back[b], "confidence": x.get("confidence"), "how": x.get("how")})
    return pairs, model_id, usage


EQUIP_KINDS = ["pump", "tall vessel or tank", "small filter housing", "membrane tube", "not equipment", "can't tell"]

EQUIP_HTML = """<!doctype html><meta charset="utf-8"><title>Equipment check</title>
<style>body{font:15px system-ui,sans-serif;margin:24px;max-width:1400px;line-height:1.45}
.card{border:1px solid #bbb;border-radius:8px;padding:12px;margin:14px 0;display:flex;gap:16px}
.card img{height:360px;border:1px solid #ddd;cursor:zoom-in} .q{margin:8px 0} .help{background:#f4f6fa;padding:10px 14px;border-radius:6px}
button{font-size:16px;padding:9px 18px}</style>
<h1>Equipment check: __AREA__</h1>
<div class="help">Each card shows one candidate piece of equipment, boxed in <b style="color:#e0e">magenta</b>
(click the photo to enlarge). Say what is in the box, and if two cards show the <b>same</b> item, write the other
card's id in "same as". Kinds: <b>pump</b> (with a motor); <b>tall vessel or tank</b> (big closed container:
softener, tank, drum); <b>small filter housing</b> (short white or clear canister on a pipe); <b>membrane tube</b>
(long white tube lying horizontally in a rack); <b>not equipment</b> (a pipe, cabinet, valve, frame...).
Press <b>Download answers.json</b> at the end.</div>
<div id="cards"></div>
<div class="card" style="display:block"><div class="q"><b>How many pieces of equipment in this area have no card?</b>
<input type="number" id="missing" min="0" value="0"></div><div class="q"><b>Notes</b><br><input type="text" id="notes" style="width:800px"></div></div>
<p><button onclick="save()">Download answers.json</button></p>
<script>
const items = __ITEMS__, KINDS = __KINDS__;
// tags and types are model-read text: escaped before they reach markup or attributes
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const open_ = "window.open().document.write('<img src=&quot;'+this.src+'&quot; style=&quot;max-width:100%&quot;>')";
document.getElementById("cards").innerHTML = items.map(it => `<div class="card"><img src="${esc(it.photo)}" onclick="${open_}">
 <div><h2>${esc(it.id)}</h2><p style="color:#666">first guess: ${esc(it.type)}</p>
 <div class="q"><b>What is in the box?</b><br>${KINDS.map(k => `<label><input type="radio" name="${esc(it.id)}" value="${esc(k)}"> ${esc(k)}</label>`).join("<br>")}</div>
 <div class="q"><b>Same as card</b> <input type="text" id="${esc(it.id)}-same" style="width:80px" placeholder="e.g. Q3"></div></div></div>`).join("");
function save() {
  const out = {items: {}, missing: +document.getElementById("missing").value, notes: document.getElementById("notes").value,
               answered: new Date().toISOString()};
  for (const it of items) out.items[it.id] = {kind: (document.querySelector(`input[name="${CSS.escape(it.id)}"]:checked`) || {}).value || null,
                                              same_as: document.getElementById(it.id + "-same").value.trim().toUpperCase() || null};
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "answers.json"; a.click();
}
</script>"""


def equipment_page(e57, items, tree, out_html, area="", half=0.3):
    """A card per candidate item: the clearest close photo with the item boxed, and plain questions."""
    from .photo import best_views, view_of
    images = [i for i in panoramas(e57) if i.get("model") == "spherical"]
    cards = []
    for it in items:
        p = np.asarray(it["position"], float)
        box = [(p - half).tolist(), (p + half).tolist()]
        v = best_views(images, box, tree=tree, k=1, max_dist=4.0)
        if not v:
            continue
        ensure_extracted(e57, v, Path(out_html).parent / "pano")
        im, _ = view_of(v[0], box, margin=0.8, size=900, mark_width=6)
        path = Path(out_html).parent / f"card_{it['id']}.jpg"
        im.save(path, quality=88)
        cards.append({"id": it["id"], "type": it.get("type"), "photo": _data_uri(path, max_side=900)})
    page = (EQUIP_HTML.replace("__AREA__", html.escape(area)).replace("__KINDS__", json.dumps(EQUIP_KINDS))
            .replace("__ITEMS__", json.dumps(cards).replace("</", "<\\/")))
    Path(out_html).write_text(page)
    return Path(out_html), len(cards)


TAG_HTML = """<!doctype html><meta charset="utf-8"><title>Label check</title>
<style>body{font:15px system-ui,sans-serif;margin:24px;max-width:1400px;line-height:1.45}
.card{border:1px solid #bbb;border-radius:8px;padding:12px;margin:14px 0} .card img{height:380px;border:1px solid #ddd;margin:2px;cursor:zoom-in}
.q{margin:8px 0} .help{background:#f4f6fa;padding:10px 14px;border-radius:6px} button{font-size:16px;padding:9px 18px}</style>
<h1>Label check: __AREA__</h1>
<div class="help">Each card is one identification label (like <b>E802</b>) that the scan read. The <b style="color:#0a0">green
box</b> is where the label is; the <b style="color:#e0e">magenta box</b> is the item the pipeline thinks it belongs to.
Click a photo to enlarge it. No piping knowledge needed: just look where the label is painted or hung.
Press <b>Download answers.json</b> at the end.</div>
<div id="cards"></div><p><button onclick="save()">Download answers.json</button></p>
<script>
const cards = __CARDS__;
// tags and types are model-read text: escaped before they reach markup or attributes
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const open_ = "window.open().document.write('<img src=&quot;'+this.src+'&quot; style=&quot;max-width:100%&quot;>')";
const radios = (n, o) => o.map(x => `<label><input type="radio" name="${esc(n)}" value="${esc(x)}"> ${esc(x)}</label>`).join(" &nbsp; ");
document.getElementById("cards").innerHTML = cards.map(c => `<div class="card"><h2>${esc(c.tag)}</h2>
 ${c.photos.map(p => `<img src="${esc(p)}" onclick="${open_}">`).join("")}
 <div class="q"><b>Is the label in the green box painted on, or hung on, the item in the magenta box?</b><br>${radios(c.tag + "-on", ["yes", "no", "can't tell"])}</div>
 <div class="q"><b>How much of that item does the magenta box cover?</b><br>${radios(c.tag + "-cover", ["the whole item", "only part of it", "a different item", "can't tell"])}</div>
 <div class="q"><b>Notes</b> <input type="text" id="${esc(c.tag)}-notes" style="width:700px"></div></div>`).join("");
function save() {
  const r = n => (document.querySelector(`input[name="${CSS.escape(n)}"]:checked`) || {}).value || null;
  const out = {tags: {}, answered: new Date().toISOString()};
  for (const c of cards) out.tags[c.tag] = {on: r(c.tag + "-on"), cover: r(c.tag + "-cover"), notes: document.getElementById(c.tag + "-notes").value};
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "answers.json"; a.click();
}
</script>"""


def tag_page(e57, g, tags, tree, out_html, area=""):
    """A card per labelled item: the label boxed green, the item the pipeline gave it boxed magenta,
    from the panoramas that read the label (they face it) and one other close view."""
    from .photo import best_views, look_at
    from .tags import same_side_views
    images = [i for i in panoramas(e57) if i.get("model") == "spherical"]
    by_index = {i["index"]: i for i in images}
    cards = []
    for n in g.nodes:
        src = n.attrs.get("tag_source") or {}
        if not n.tag or "box" not in n.attrs or "position" not in src:
            continue
        t = next((x for x in tags if x["tag"] == n.tag and x.get("status") == "confirmed"), None)
        s = np.asarray(src["position"], float)
        label = [(s - 0.1).tolist(), (s + 0.1).tolist()]
        box = n.attrs["box"]
        read_from = [by_index[i] for i in (t["panoramas"] if t else [])]
        views = read_from[:2] + same_side_views(best_views(images, label, tree=tree, k=30, max_dist=5.0), s,
                                                [v["position"] for v in read_from] or [s + [0, 0, 1]],
                                                [v["index"] for v in read_from], 1)
        ensure_extracted(e57, views, Path(out_html).parent / "pano")
        centre = (np.asarray(box[0]) + np.asarray(box[1])) / 2
        photos = []
        for k, v in enumerate(views[:3]):
            span = np.linalg.norm(np.asarray(box[1]) - np.asarray(box[0])) / 2 + 0.6
            dist = np.linalg.norm(centre - np.asarray(v["position"]))
            fov = float(np.clip(2 * np.degrees(np.arctan2(span, dist)), 30, 90))
            im = look_at(v, (centre + s) / 2, fov, 1000, mark=box, marks=[(label, (0, 200, 0), None)], mark_width=6)
            path = Path(out_html).parent / f"tag_{re.sub(r'[^A-Za-z0-9_-]', '', n.tag)}_{k}.jpg"   # a tag is read text
            im.save(path, quality=88)
            photos.append(_data_uri(path, max_side=1000))
        cards.append({"tag": n.tag, "photos": photos})
    page = TAG_HTML.replace("__AREA__", html.escape(area)).replace("__CARDS__", json.dumps(cards).replace("</", "<\\/"))
    Path(out_html).write_text(page)
    return Path(out_html), len(cards)


def sign_photos(e57, sign_position, pumps, tree, out_dir, name, k=3, read_from=()):
    """Photos for "which pump is this sign for?": a close-up of the sign, then views with the sign
    boxed magenta and each candidate pump boxed and named in its own colour. Views come from the
    panoramas that read the sign (read_from) and others facing the same side: a plate is legible
    only from the side it faces."""
    from .photo import best_views, look_at
    from .tags import same_side_views
    images = [i for i in panoramas(e57) if i.get("model") == "spherical"]
    by_index = {i["index"]: i for i in images}
    s = np.asarray(sign_position, float)
    sbox = [(s - 0.12).tolist(), (s + 0.12).tolist()]
    colours = [(0, 140, 255), (255, 140, 0), (0, 190, 90), (200, 0, 200)]
    marks = [([(np.asarray(p["position"]) - 0.3).tolist(), (np.asarray(p["position"]) + 0.3).tolist()], c, p["id"])
             for p, c in zip(pumps, colours)]
    first = [by_index[i] for i in read_from if i in by_index]
    views = first + same_side_views(best_views(images, sbox, tree=tree, k=40, max_dist=5.0), s,
                                    [v["position"] for v in first] or [s + [0, 0, 1]], [v["index"] for v in first], k)
    ensure_extracted(e57, views, Path(out_dir) / "pano")
    out = []
    if views:
        close = look_at(views[0], s, 14, 700, mark=[(s - 0.16).tolist(), (s + 0.16).tolist()], mark_width=4)
        path = Path(out_dir) / f"sign_{name}_close.jpg"
        close.save(path, quality=92)
        out.append(str(path))
    target = (s + np.mean([np.asarray(p["position"]) for p in pumps], 0)) / 2
    for j, v in enumerate(views[:k]):
        im = look_at(v, target, 75, 1100, mark=sbox, marks=marks, mark_width=7)
        path = Path(out_dir) / f"sign_{name}_{j}.jpg"
        im.save(path, quality=92)
        out.append(str(path))
    return out


if __name__ == "__main__":
    main()
