"""Tags read in the panoramas -> tags placed in 3D -> tags attached to scene graph nodes.

A tag the model reads is a pixel in one view. The view's camera is known (survey.view_cameras), so
the pixel is a ray from the panorama's position; where that ray first meets the point cloud is
where the sign is. Each reading is placed that way, readings of the same text are grouped, and a
tag is only confirmed when two or more panoramas agree on both the text and the place.

Agreement matters more than the model's own confidence. On the test site the model reported wrong
or partial readings ("E16" for a half-hidden "E803", "JB-106" for "IJB-100") at 0.88-0.93
confidence, the same as its correct ones - but a misreading from one panorama is rarely repeated,
character for character and in the same place, from another.

Confirmed tags are then attached to the nearest scene node of a compatible kind. The sign is often
beside the item rather than on it (pump tags here are on signposts at the pump), so this searches
a reach around each node rather than requiring the sign to lie on it.
"""
import re
from collections import defaultdict

import numpy as np

from .photo import pixel_ray
from .survey import view_cameras

PLANT_KINDS = {"equipment", "valve", "instrument", "line"}
ELECTRICAL = re.compile(r"electric|junction box|control panel|motor control|switchgear|disconnect|lighting", re.I)
KIND_NODES = {"equipment": {"equipment"}, "valve": {"valve"}, "instrument": {"instrument"}}
# common equipment letter codes -> words the classified type should contain. Plants vary, so this
# only rules out the clear mismatches; a node whose type is unknown stays eligible, at a penalty.
PREFIX_TYPES = {"P": ("pump",), "E": ("exchanger", "heater", "cooler", "condenser", "reboiler"),
                "D": ("vessel", "drum", "tank", "separator", "filter", "softener", "housing"),
                "V": ("vessel", "drum", "tank", "separator", "filter", "softener", "housing"),
                "T": ("tank", "tower", "column", "vessel"), "TK": ("tank",), "B": ("boiler",),
                "C": ("compressor", "column"), "K": ("compressor",), "F": ("filter", "fan", "strainer")}
UNKNOWN_PENALTY = 0.5


def prefix(tag):
    """Letter code of a coded tag ("P" of P-201B, "TK" of TK-202B); "" for a description like
    "WASH TANK", whose first letter means nothing."""
    m = re.match(r"([A-Z]{1,4})-?\d", norm_tag(tag))
    return m.group(1) if m else ""


def compatible(tag, node):
    """0 penalty if the node's type fits the tag's letter code, a penalty if the node's type is
    unknown, None if it clearly does not fit (a P tag on a boiler)."""
    code = prefix(tag)
    words = (PREFIX_TYPES.get(code) or PREFIX_TYPES.get(code[:1])) if code else None
    if node.category != "equipment" or words is None:
        return 0.0
    t = (node.type or "").lower()
    if not t or t == "vessel_shell":
        return UNKNOWN_PENALTY
    return 0.0 if any(w in t for w in words) else None


def norm_tag(t):
    return re.sub(r"[\s\n]", "", str(t or "")).upper()


def first_hit(tree, origin, direction, max_range=15.0, near=0.3, step=0.01, clearance=0.03):
    """Distance along the ray to the first cloud point within clearance of it, or None."""
    ts = np.arange(near, max_range, step)
    pts = np.asarray(origin) + np.outer(ts, direction)
    d, _ = tree.query(pts, distance_upper_bound=clearance)
    hit = np.flatnonzero(np.isfinite(d))
    return float(ts[hit[0]]) if len(hit) else None


def locate(reading, img, tree, spread_px=6):
    """3D position of one reading: the median hit of a 3 x 3 bundle of rays around its pixel.

    The model's pixel is approximate, and a single ray through the edge of a sign can miss it and
    hit the wall behind, so the bundle's median depth is used.
    """
    cams = view_cameras(img)
    k = int(reading.get("photo") or 1) - 1
    if not 0 <= k < len(cams):
        return None
    target, fov, size = cams[k]
    x, y = float(reading["x"]) / 1000 * size, float(reading["y"]) / 1000 * size
    o = np.asarray(img["position"], float)
    hits = []
    for dx in (-spread_px, 0, spread_px):
        for dy in (-spread_px, 0, spread_px):
            r = pixel_ray(img, target, fov, size, x + dx, y + dy)
            t = first_hit(tree, o, r)
            if t is not None:
                hits.append(t)
    if len(hits) < 3:
        return None
    r = pixel_ray(img, target, fov, size, x, y)
    return (o + np.median(hits) * r).tolist()


def place(survey_report, images, tree, agree=0.75):
    """Group readings by text, place each, and confirm the tags seen alike from >= 2 panoramas.

    Readings of one text far apart (beyond agree metres) are different signs - or a misreading - and
    are split into separate candidates, each needing its own agreement.
    """
    by_index = {i["index"]: i for i in images}
    readings = []
    for rec in survey_report:
        img = by_index[rec["panorama"]]
        for t in rec["tags"]:
            pos = locate(t, img, tree)
            readings.append({**t, "panorama": rec["panorama"], "norm": norm_tag(t["text"]), "position": pos})
    groups = defaultdict(list)
    for r in readings:
        if r["position"] is not None:
            groups[r["norm"]].append(r)
    tags = []
    for text, rs in groups.items():
        clusters = []                                    # split one text into places
        for r in rs:
            p = np.asarray(r["position"])
            for c in clusters:
                if np.linalg.norm(np.mean([q["position"] for q in c], 0) - p) <= agree:
                    c.append(r)
                    break
            else:
                clusters.append([r])
        for c in clusters:
            pts = np.array([q["position"] for q in c])
            panos = sorted({q["panorama"] for q in c})
            kinds = [q.get("kind") for q in c]
            kind = max(set(kinds), key=kinds.count)
            tags.append({"tag": c[0]["text"].replace("\n", " ").strip(), "norm": text, "kind": kind,
                         "position": np.round(pts.mean(0), 3).tolist(),
                         "spread_m": round(float(np.linalg.norm(pts - pts.mean(0), axis=1).max()), 3),
                         "panoramas": panos, "readings": len(c),
                         "attached_to": c[0].get("attached_to"),
                         "status": "confirmed" if len(panos) >= 2 else "single_view",
                         "plant_tag": _plant_tag(c[0]["text"], kind, c[0].get("attached_to"))})
    unplaced = [r for r in readings if r["position"] is None]
    settle(tags, agree)
    return tags, unplaced


def _plant_tag(text, kind, attached_to):
    """A process-equipment code (P-101, E802...) is a plant tag wherever its plate hangs - pump tags are
    often on the pump's start/stop box, which a reader calls electrical. Otherwise electrical items
    (junction boxes, panels) are not."""
    code = prefix(text)
    if code and (code in PREFIX_TYPES or code[:1] in PREFIX_TYPES):
        return True
    return kind in PLANT_KINDS and not ELECTRICAL.search(str(attached_to or ""))


def settle(tags, agree=0.75):
    """Resolve readings that are about the same sign.

    A single-view reading where a confirmed tag stands, with different text, is a misreading of that
    sign ("E16" where E803 was confirmed). Two single-view readings of one place with different text
    contradict each other, and neither can be trusted until a third view decides.
    """
    confirmed = [t for t in tags if t["status"] == "confirmed"]
    for t in tags:
        if t["status"] != "single_view":
            continue
        p = np.asarray(t["position"])
        hit = next((c for c in confirmed if c["norm"] != t["norm"]
                    and np.linalg.norm(np.asarray(c["position"]) - p) <= agree / 2), None)
        if hit:
            t.update(status="misread", misread_of=hit["tag"])
    single = [t for t in tags if t["status"] == "single_view"]
    for i, a in enumerate(single):
        for b in single[i + 1:]:
            if a["norm"] != b["norm"] and np.linalg.norm(np.asarray(a["position"]) - np.asarray(b["position"])) <= 0.15:
                a.update(status="conflict", conflicts_with=b["tag"])
                b.update(status="conflict", conflicts_with=a["tag"])
    tags.sort(key=lambda t: (t["status"] != "confirmed", t["norm"]))


VERIFY_PROMPT = """This photo was taken inside an industrial process plant. A MAGENTA box marks one
sign, label or tag plate. Read exactly what it says, character by character, and say what it is on.
Answer with JSON only:
{"text": the text in the box exactly as printed, or null if you cannot read every character,
 "attached_to": what the sign is on or next to,
 "kind": "equipment" | "valve" | "instrument" | "line" | "electrical" | "other",
 "confidence": 0 to 1}"""


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def same_side_views(views, sign, read_from, exclude, k, max_angle=60.0):
    """Views of the sign from roughly the side it was read from. A sign plate reads only from the side
    it faces; on the test site the first verification views of P601B all saw the back of its post."""
    seen = [_unit(np.asarray(sign) - np.asarray(o)) for o in read_from]
    ok = lambda v: max(float(_unit(np.asarray(sign) - np.asarray(v["position"])) @ s) for s in seen)
    return [v for v in views if v["index"] not in exclude and ok(v) >= np.cos(np.radians(max_angle))][:k]


def verify(tags, images, tree, e57, model_id, pano_dir, out_dir, k=3, size=768, sign=0.25, same_side=60.0,
           log=print):
    """Re-read each single-view plant tag from up to k other panoramas with a clear line of sight,
    with a narrow view aimed at where it was placed. A matching read confirms it; reads that agree
    with each other on a different text overrule it."""
    import concurrent.futures as cf
    from pathlib import Path
    from ..digitize.pipeline import call_json
    from .photo import best_views, ensure_extracted, look_at
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_index = {i["index"]: i for i in images}
    jobs = []
    for n, t in enumerate(tags):
        if t["status"] not in ("single_view", "conflict") or not t["plant_tag"]:
            continue
        p = np.asarray(t["position"])
        box = [(p - sign / 2).tolist(), (p + sign / 2).tolist()]
        views = same_side_views(best_views(images, box, tree=tree, k=40, max_dist=6.0), p,
                                [by_index[i]["position"] for i in t["panoramas"]], t["panoramas"], k, same_side)
        ensure_extracted(e57, views, pano_dir)
        for v in views:
            fov = float(np.clip(2 * np.degrees(np.arctan2(0.6, v["distance"])), 8.0, 40.0))
            im = look_at(v, p, fov, size, mark=box)
            path = out_dir / f"{t['norm'][:20]}_{n}_{v['index']}.jpg"
            im.save(path, quality=92)
            jobs.append((n, v["index"], im, str(path)))

    def run(job):
        n, pano, im, path = job
        ans, _, usage, _ = call_json(model_id, [im], VERIFY_PROMPT)
        return n, pano, path, ans if isinstance(ans, dict) else {}, usage

    usage_all = {}
    with cf.ThreadPoolExecutor(6) as ex:
        results = list(ex.map(run, jobs))
    for n, pano, path, ans, usage in results:
        for key, val in usage.items():
            usage_all[key] = usage_all.get(key, 0) + val
        tags[n].setdefault("verify", []).append({"panorama": pano, "view": path, "text": ans.get("text"),
                                                 "kind": ans.get("kind"), "attached_to": ans.get("attached_to"),
                                                 "confidence": ans.get("confidence")})
    for t in tags:
        reads = [norm_tag(r["text"]) for r in t.get("verify", []) if r.get("text")]
        if not reads:
            continue
        kinds = [r.get("kind") for r in t["verify"] if r.get("text")]
        if t["norm"] in reads:
            agreeing = sorted({r["panorama"] for r in t["verify"] if norm_tag(r["text"]) == t["norm"]})
            t.update(status="confirmed", panoramas=sorted(set(t["panoramas"]) | set(agreeing)),
                     confirmed_by="verify")
        else:
            best = max(set(reads), key=reads.count)
            if reads.count(best) >= 2:
                t.update(status="overruled", read_instead=best)
                same = next((x for x in tags if x is not t and x["norm"] == best and x["status"] == "confirmed"
                             and np.linalg.norm(np.asarray(x["position"]) - np.asarray(t["position"])) <= 0.75), None)
                if same:                                  # a misreading of a sign confirmed in its own right
                    t.update(status="misread", misread_of=same["tag"])
        if "electrical" in kinds and not _plant_tag(t["tag"], t["kind"], None):
            t["plant_tag"] = False
        log(f"  {t['tag']:10s} -> {t['status']:10s} reads {reads}")
    return usage_all


def _dist_to_node(p, n):
    p = np.asarray(p, float)
    box = n.attrs.get("box")
    if box:
        lo, hi = (np.asarray(b, float) for b in box)
        return float(np.linalg.norm(p - np.clip(p, lo, hi)))
    return float(np.linalg.norm(p - np.asarray(n.position, float))) if n.position else np.inf


def attach(g, tags, reach=1.5, margin=0.3, confirmed_only=True):
    """Give each confirmed plant tag to the nearest compatible node within reach metres.

    Skipped when the second-nearest candidate is within margin metres of the nearest - two pumps
    side by side with one sign between them is a question for review, not a guess. A node keeps the
    nearer of two tags competing for it. Returns one record per tag.
    """
    out, pending = [], []
    for t in tags:
        rec = {"tag": t["tag"], "status": t["status"], "position": t["position"]}
        out.append(rec)
        if not t["plant_tag"]:
            rec["result"] = "not a plant tag"
            continue
        if confirmed_only and t["status"] != "confirmed":
            rec["result"] = "not confirmed (one panorama)"
            continue
        want = KIND_NODES.get(t["kind"])
        if want is None:
            rec["result"] = f"no node kind for {t['kind']} tags"
            continue
        cands = sorted((_dist_to_node(t["position"], n) + pen, n.id) for n in g.nodes if n.category in want
                       for pen in [compatible(t["tag"], n)] if pen is not None)
        near = cands[0] if cands else None
        cands = [c for c in cands if c[0] <= reach]
        if not cands:
            rec["result"] = f"no {t['kind']} within {reach} m - item missing from the scene?"
            if near:
                rec["nearest"] = {"node": near[1], "distance_m": round(near[0], 3)}
        elif len(cands) > 1 and cands[1][0] - cands[0][0] < margin:
            rec.update(result="ambiguous", candidates=[c[1] for c in cands[:3]])
        else:
            pending.append((cands[0][0], cands[0][1], rec))
    by, taken = g.by_id(), {}
    for d, nid, rec in sorted(pending, key=lambda x: x[0]):
        if nid in taken:
            rec["result"] = f"lost {nid} to nearer tag {taken[nid]}"
            continue
        taken[nid] = rec["tag"]
        by[nid].tag = rec["tag"]
        by[nid].attrs["tag_source"] = {"distance_m": round(d, 3), "position": rec["position"]}
        rec.update(result=f"-> {nid}", node=nid, distance_m=round(d, 3))
    return out


WHICH_PROMPT = """Photo inside an industrial process plant. The MAGENTA box marks an identification sign
reading "__TAG__". The coloured boxes labelled __LETTERS__ mark the items it might belong to. A sign like
this labels one item, usually the one it stands at or points to.
Which item does the sign label? Answer with JSON only:
{"choice": one of __CHOICES__ or "none", "confidence": 0 to 1, "why": one short sentence}"""


def resolve_by_photo(g, tags, results, images, tree, e57, model_id, pano_dir, out_dir, reach=2.2, k=3, log=print):
    """For confirmed plant tags that distance left ambiguous (or just out of reach), show the
    candidate items boxed and lettered in the photos that read the sign, and ask which one the sign
    labels. A choice is taken only if every view that answered agrees."""
    import concurrent.futures as cf
    from pathlib import Path
    from ..digitize.pipeline import call_json
    from .photo import ensure_extracted, look_at
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_index, by = {i["index"]: i for i in images}, g.by_id()
    colours = [(0, 140, 255), (255, 140, 0), (0, 190, 90)]
    jobs = []
    for t, r in zip(tags, results):
        if t.get("status") != "confirmed" or not t.get("plant_tag") or r.get("node"):
            continue
        want = KIND_NODES.get(t["kind"]) or set()
        # untyped shells are not offered: a big boiler shell's box drags the framing off the sign
        cands = sorted((_dist_to_node(t["position"], n), n.id) for n in g.nodes if n.category in want and n.tag is None
                       and compatible(t["tag"], n) == 0.0)
        cands = [c for c in cands if c[0] <= reach][:k]
        if not cands:
            continue
        s = np.asarray(t["position"], float)
        sbox = [(s - 0.12).tolist(), (s + 0.12).tolist()]
        letters = "ABC"[:len(cands)]
        marks = []
        for letter, (_, nid), col in zip(letters, cands, colours):
            n = by[nid]
            b = n.attrs.get("box") or [(np.asarray(n.position) - 0.3).tolist(), (np.asarray(n.position) + 0.3).tolist()]
            marks.append((b, col, letter))
        # the closest panoramas facing the sign: near views keep the sign and its pump apart in depth
        # (from a distance, a far pump can line up right behind the sign in the picture)
        from .photo import best_views
        views = same_side_views(best_views(images, sbox, tree=tree, k=40, max_dist=5.0), s,
                                [by_index[i]["position"] for i in t["panoramas"]], [], 2)
        if not views:
            views = [by_index[i] for i in t["panoramas"]][:2]
        ensure_extracted(e57, views, pano_dir)
        target = s                                        # the sign at the centre of the picture
        prompt = (WHICH_PROMPT.replace("__TAG__", t["tag"]).replace("__LETTERS__", ", ".join(letters))
                  .replace("__CHOICES__", ", ".join(f'"{x}"' for x in letters)))
        for v in views:
            im = look_at(v, target, 75, 1100, mark=sbox, marks=marks, mark_width=6)
            path = out_dir / f"which_{t['norm']}_{v['index']}.jpg"
            im.save(path, quality=90)
            jobs.append((id(t), r, dict(zip(letters, [c[1] for c in cands])), im, prompt, str(path)))

    def ask(job):
        key, r, letter_to_node, im, prompt, path = job
        ans, _, usage, _ = call_json(model_id, [im], prompt)
        return key, letter_to_node, (ans or {}).get("choice") if isinstance(ans, dict) else None, usage, path

    votes, usage_all = {}, {}
    with cf.ThreadPoolExecutor(6) as ex:
        for key, letter_to_node, choice, usage, path in ex.map(ask, jobs):
            votes.setdefault(key, []).append(letter_to_node.get(choice, "none"))
            for key, val in usage.items():
                usage_all[key] = usage_all.get(key, 0) + val
    for t, r in zip(tags, results):
        v = votes.get(id(t))
        if not v:
            continue
        if len(set(v)) == 1 and v[0] != "none" and by[v[0]].tag is None:
            by[v[0]].tag = t["tag"]
            by[v[0]].attrs["tag_source"] = {"by": "photo", "position": t["position"]}
            r.update(result=f"-> {v[0]} (chosen in the photos)", node=v[0])
        else:
            r["photo_votes"] = v
        log(f"  {t['tag']:8s} photo votes {v} -> {r['result']}")
    return usage_all


CODE_TYPES = {"E": "heat exchanger", "D": "vessel", "V": "vessel", "T": "tank", "TK": "tank", "C": "column",
              "F": "filter", "B": "boiler", "R": "reactor"}


def tags_to_shells(g, tags, gap=0.06, same_size=0.15, inline_gap=0.3):
    """An equipment tag painted on a fitted "pipe" makes it equipment.

    Exchangers, drums and small vessels are no wider than large pipes, so the point-cloud fit calls
    them pipe; their labels are painted on the shell. On the third test area all four labelled items
    (D801, E801-E803) were fitted as pipe, each label within 2 cm of the cylinder's surface. The
    labelled cylinder - every graph piece of it, with in-line neighbours of the same size (a shell
    split at a flange) - becomes one equipment node. Tees between its pieces are nozzles on the shell
    (E801's branch cut it into 0.3 m and 2.3 m pieces); its other pipe neighbours become nozzles too.
    """
    from ..graph.build import dexpi_class
    by, out = g.by_id(), []
    for t in tags:
        code = prefix(t["tag"])
        typ = CODE_TYPES.get(code) or CODE_TYPES.get(code[:1])
        if t.get("status") != "confirmed" or not typ or t.get("kind") not in ("equipment", None):
            continue
        s = np.asarray(t["position"], float)
        best = None
        for n in g.nodes:
            if n.category != "pipe" or "ends" not in n.attrs:
                continue
            a, b = (np.asarray(e, float) for e in n.attrs["ends"])
            v = b - a
            k = float(np.clip((s - a) @ v / max(v @ v, 1e-9), 0, 1))
            d = float(np.linalg.norm(s - (a + k * v))) - n.attrs.get("od_mm", 0) / 2000
            if abs(d) <= gap and 0.0 < k < 1.0 and (best is None or abs(d) < best[0]):
                best = (abs(d), n.id)
        if best is None:
            continue
        shell = [best[1]]
        od = by[best[1]].attrs["od_mm"]
        prim = by[best[1]].attrs.get("primitive")
        if prim is not None:                              # every piece of the one fitted cylinder
            shell += [n.id for n in g.nodes if n.category == "pipe" and n.id not in shell
                      and n.attrs.get("primitive") == prim]
        grew = True
        while grew:                                       # in-line neighbours of the same size: one shell
            grew = False
            for x in list(shell):
                for y in g.adjacency()[x]:
                    m = by[y]
                    if y in shell or m.category != "pipe" or "ends" not in m.attrs:
                        continue
                    if abs(m.attrs["od_mm"] - od) <= same_size * od and _inline(by[x], m, inline_gap):
                        shell.append(y)
                        grew = True
        # tees between two pieces of the shell are nozzles on it: absorbed, their branches kept
        adj = g.adjacency()
        nozzles = [t for t in {y for x in shell for y in adj[x]}
                   if by[t].category == "tee" and sum(1 for z in adj[t] if z in shell) >= 2]
        ends = np.array([e for x in shell for e in by[x].attrs["ends"]], float)
        r = od / 2000
        lo, hi = ends.min(0) - r, ends.max(0) + r
        keep = shell[0]
        n = by[keep]
        n.category, n.type, n.tag = "equipment", typ, t["tag"]
        n.dexpi_class = dexpi_class("equipment", typ)
        n.attrs.update({"box": [lo.round(3).tolist(), hi.round(3).tolist()], "from_pipes": shell,
                        "tag_source": {"by": "label on the shell", "position": t["position"]}})
        n.position = ((lo + hi) / 2).round(3).tolist()
        for x in shell[1:] + nozzles:
            g.edges = [e.model_copy(update={"src": keep if e.src == x else e.src, "dst": keep if e.dst == x else e.dst})
                       for e in g.edges]
            g.nodes = [m for m in g.nodes if m.id != x]
        g.edges = [e for e in g.edges if e.src != e.dst]
        seen, uniq = set(), []
        for e in g.edges:                                 # the shell's pieces may have shared neighbours
            k = (frozenset((e.src, e.dst)), e.kind)
            if k not in seen:
                seen.add(k)
                uniq.append(e)
        g.edges = uniq
        by = g.by_id()
        out.append({"tag": t["tag"], "node": keep, "pieces": len(shell), "nozzle_tees": len(nozzles), "od_mm": od,
                    "length_m": round(float(np.linalg.norm(hi - lo)), 2)})
    return out


def _inline(p, q, gap):
    a = np.asarray(p.attrs["ends"], float)
    b = np.asarray(q.attrs["ends"], float)
    ax = (a[1] - a[0]) / max(np.linalg.norm(a[1] - a[0]), 1e-9)
    bx = (b[1] - b[0]) / max(np.linalg.norm(b[1] - b[0]), 1e-9)
    close = min(np.linalg.norm(x - y) for x in a for y in b)
    return abs(float(ax @ bx)) > 0.97 and close <= gap


def place_unreadable(survey_report, images, tree):
    """3D positions of the plates the survey saw but could not read (same placement as readable tags)."""
    by_index = {i["index"]: i for i in images}
    out = []
    for rec in survey_report:
        img = by_index[rec["panorama"]]
        for u in rec.get("unreadable") or []:
            if isinstance(u, dict) and "x" in u:
                pos = locate(u, img, tree)
                if pos is not None:
                    out.append({"position": pos, "panorama": rec["panorama"], "attached_to": u.get("attached_to")})
    return out


def assign_signs(g, tags, results, plates, reach=2.2, group=2.0, height=0.3, same=0.15):
    """Signs to items one-to-one, for confirmed tags that distance alone left unassigned.

    Two signs often stand between two pumps (one per pump, side by side), so each looks equally close
    to both. Counting every sign there - readable or not - and giving each pump at most one, by least
    total distance, settles it. On the test skid the camera angle made every model put P601B on the
    wrong pump; the unreadable sign beside it, placed in 3D, belongs to the other one.
    """
    from scipy.optimize import linear_sum_assignment
    readable = [t for t in tags if t.get("status") == "confirmed" and t.get("plant_tag")]
    for t, r in zip(tags, results):
        if t not in readable or r.get("node"):
            continue
        want = KIND_NODES.get(t["kind"]) or set()
        s = np.asarray(t["position"], float)
        # every sign standing with this one: readable ones, and unreadable plates that are not one of them
        group_signs = [x for x in readable if np.linalg.norm(np.asarray(x["position"])[:2] - s[:2]) <= group
                       and abs(x["position"][2] - s[2]) <= height]
        others = []
        for p in plates:
            q = np.asarray(p["position"], float)
            if np.linalg.norm(q[:2] - s[:2]) > group or abs(q[2] - s[2]) > height:
                continue
            if any(np.linalg.norm(q - np.asarray(x["position"])) <= same for x in group_signs):
                continue                                  # a readable sign seen from a poor angle
            if any(np.linalg.norm(q - o) <= same for o in others):
                continue
            others.append(q)
        signs = [np.asarray(x["position"], float) for x in group_signs] + others
        names = [x["tag"] for x in group_signs] + [None] * len(others)
        cands = [n for n in g.nodes if n.category in want and compatible(t["tag"], n) is not None
                 and (n.tag is None or n.tag in names)
                 and np.linalg.norm(np.asarray(n.position[:2]) - s[:2]) <= reach]
        if not cands or len(signs) < 2:
            continue
        cost = np.array([[np.linalg.norm(np.asarray(n.position[:2]) - q[:2]) for n in cands] for q in signs])
        rows, cols = linear_sum_assignment(cost)
        mine = names.index(t["tag"])
        pick = dict(zip(rows, cols)).get(mine)
        if pick is None or cost[mine, pick] > reach:
            continue
        n = cands[pick]
        if n.tag and n.tag != t["tag"]:
            continue
        n.tag = t["tag"]
        n.attrs["tag_source"] = {"by": "one sign per item", "position": t["position"], "signs_in_group": len(signs)}
        r.update(result=f"-> {n.id} (one sign per item, {len(signs)} signs)", node=n.id)
    return results
