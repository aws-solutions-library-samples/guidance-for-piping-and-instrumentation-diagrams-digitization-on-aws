"""Draw a plant graph as a P&ID sheet, with an answer key for scoring the digitizer on it.

Meant for ground truth drafted from a scanned site (pidtwin.scan.truth), where there is no real
drawing: the sheet is laid out from the items' plan positions, so it reads like the plant, and
every item, line and connection drawn is recorded in the same answer-key format as
samples/synthetic_pid_1001.truth.json. Pipe segments, tees and ends are drawn as lines; everything
else gets an ISA-style symbol.

  python -m pidtwin.graph.draw plant.graph.json -o sheet.png     (+ sheet.truth.json)
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .schema import Graph

W, H = 2200, 1500
MARGIN, TITLE_H = 140, 170
INK = "black"


def _font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


FONT, SMALL, BIG = _font(18), _font(15), _font(24)


def site_xy(n):
    return (n.attrs.get("site_position") or n.position or [0, 0, 0])[:2]


def layout(g, min_gap=60):
    """Sheet position of every drawn node: plan position scaled to the sheet (north up), then pushed
    apart where symbols would overlap - a P&ID is not to scale, but should keep the plant's shape."""
    drawn = [n for n in g.nodes if n.category not in ("pipe",)]
    if not drawn:
        return {}
    xy = np.array([site_xy(n) for n in drawn], float)
    lo, hi = xy.min(0), xy.max(0)
    span = np.maximum(hi - lo, 1e-6)
    s = min((W - 2 * MARGIN) / span[0], (H - 2 * MARGIN - TITLE_H) / span[1])
    p = np.column_stack([MARGIN + (xy[:, 0] - lo[0]) * s, H - MARGIN - TITLE_H - (xy[:, 1] - lo[1]) * s])
    gap = np.array([_size(n) for n in drawn]) + min_gap / 2
    for _ in range(200):                                    # simple repulsion until nothing overlaps
        moved = False
        for i in range(len(p)):
            d = p - p[i]
            dist = np.hypot(d[:, 0], d[:, 1])
            need = (gap + gap[i]) / 2
            close = (dist < need) & (np.arange(len(p)) != i)
            for j in np.flatnonzero(close):
                v = d[j] / dist[j] if dist[j] > 1e-6 else np.array([1.0, 0.3])
                push = (need[j] - dist[j]) / 2
                p[j] += v * push
                p[i] -= v * push
                moved = True
        p[:, 0] = p[:, 0].clip(MARGIN, W - MARGIN)
        p[:, 1] = p[:, 1].clip(MARGIN, H - MARGIN - TITLE_H)
        if not moved:
            break
    return {n.id: (float(x), float(y)) for n, (x, y) in zip(drawn, p)}


def _size(n):
    return {"equipment": 130, "valve": 44, "instrument": 64, "fitting": 40, "tee": 10, "end": 30,
            "offpage": 60}.get(n.category, 30)


class Sheet:
    def __init__(self, title, size=(W, H)):
        self.im = Image.new("RGB", size, "white")
        self.d = ImageDraw.Draw(self.im)
        self.boxes = {}
        if title is None:
            return
        self.d.rectangle([20, 20, W - 20, H - 20], outline=INK, width=3)
        self.d.rectangle([W - 640, H - TITLE_H + 10, W - 20, H - 20], outline=INK, width=2)
        self.text(W - 330, H - TITLE_H + 50, title, BIG)
        self.text(W - 330, H - TITLE_H + 95, "DRAFTED FROM LASER SCAN - FOR VALIDATION ONLY", SMALL)

    def text(self, x, y, s, f=FONT):
        b = self.d.textbbox((0, 0), s, font=f)
        self.d.text((x - (b[2] - b[0]) / 2, y - (b[3] - b[1]) / 2), s, fill=INK, font=f)
        return [x - (b[2] - b[0]) / 2, y - (b[3] - b[1]) / 2, x + (b[2] - b[0]) / 2, y + (b[3] - b[1]) / 2]

    def label(self, x, y, s, f=SMALL):
        b = self.d.textbbox((0, 0), s, font=f)
        w = b[2] - b[0]
        self.d.rectangle([x - w / 2 - 4, y - 11, x + w / 2 + 4, y + 11], fill="white")
        return self.text(x, y, s, f)

    def line(self, pts, dashed=False, width=3):
        if not dashed:
            self.d.line(pts, fill=INK, width=width)
            return
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            n = max(2, int(max(abs(x2 - x1), abs(y2 - y1)) / 12))
            for i in range(0, n, 2):
                a, b = i / n, min((i + 1) / n, 1)
                self.d.line([(x1 + (x2 - x1) * a, y1 + (y2 - y1) * a),
                             (x1 + (x2 - x1) * b, y1 + (y2 - y1) * b)], fill=INK, width=2)

    # ---- symbols: each returns the item's bounding box ----
    def equipment(self, x, y, n):
        t = (n.type or "").lower()
        d = self.d
        if "pump" in t or "centrifugal" in t:
            r = 34
            d.ellipse([x - r, y - r, x + r, y + r], outline=INK, width=3, fill="white")
            d.line([(x, y - r), (x + r, y - r)], fill=INK, width=3)
            d.polygon([(x - 26, y + 46), (x + 26, y + 46), (x, y + 22)], outline=INK, width=2)
            box = [x - r, y - r, x + r, y + 46]
        elif "exchanger" in t or "heater" in t or "cooler" in t:
            d.ellipse([x - 55, y - 40, x + 55, y + 40], outline=INK, width=3, fill="white")
            d.line([(x - 38, y + 18), (x - 19, y - 18), (x, y + 18), (x + 19, y - 18), (x + 38, y + 18)], fill=INK, width=2)
            box = [x - 55, y - 40, x + 55, y + 40]
        elif "filter" in t or "strainer" in t or "softener" in t or "housing" in t:
            d.rectangle([x - 30, y - 50, x + 30, y + 50], outline=INK, width=3, fill="white")
            d.line([(x - 30, y + 50), (x + 30, y - 50)], fill=INK, width=2)
            box = [x - 30, y - 50, x + 30, y + 50]
        elif "boiler" in t or "burner" in t or "horizontal" in t:
            d.rounded_rectangle([x - 70, y - 38, x + 70, y + 38], radius=30, outline=INK, width=3, fill="white")
            box = [x - 70, y - 38, x + 70, y + 38]
        else:                                               # vessels, tanks, membranes, the rest
            d.rounded_rectangle([x - 38, y - 60, x + 38, y + 60], radius=26, outline=INK, width=3, fill="white")
            box = [x - 38, y - 60, x + 38, y + 60]
        if n.attrs.get("legend"):
            return box
        tag = n.tag or n.id
        lb = self.text(x, box[3] + 20, tag, FONT)
        if n.type:
            self.text(x, box[3] + 42, n.type.upper()[:28], SMALL)
        return [min(box[0], lb[0]), box[1], max(box[2], lb[2]), lb[3]]

    def valve(self, x, y, n):
        t = (n.type or "").lower()
        d, s = self.d, 16
        d.polygon([(x - s, y - 11), (x - s, y + 11), (x, y)], outline=INK, width=2, fill="white")
        d.polygon([(x + s, y - 11), (x + s, y + 11), (x, y)], outline=INK, width=2, fill="white")
        if "globe" in t:
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=INK)
        elif "ball" in t:
            d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=INK, width=2, fill="white")
        elif "check" in t:
            d.line([(x + s, y - 11), (x + s, y + 11)], fill=INK, width=4)
        elif "butterfly" in t:
            d.line([(x, y - 11), (x, y + 11)], fill=INK, width=2)
        if any(k in t for k in ("control", "actuat", "solenoid", "pneumatic", "motor")):
            d.line([(x, y), (x, y - 28)], fill=INK, width=2)
            d.chord([x - 14, y - 42, x + 14, y - 14], 180, 360, outline=INK, width=2, fill="white")
        if any(k in t for k in ("relief", "safety")):
            d.line([(x, y), (x, y - 26), (x + 10, y - 26)], fill=INK, width=2)
        if n.attrs.get("legend"):              # tight unless there is an actuator or relief arm above
            tall = any(k in t for k in ("control", "actuat", "solenoid", "pneumatic", "motor", "relief", "safety"))
            return [x - s, y - (42 if tall else 12), x + s, y + 12]
        lb = self.text(x, y + 26, n.tag or n.id, SMALL)
        return [min(x - s, lb[0]), y - 42, max(x + s, lb[2]), lb[3]]

    def instrument(self, x, y, n):
        r = 28
        self.d.ellipse([x - r, y - r, x + r, y + r], outline=INK, width=2, fill="white")
        tag = "PI-01" if n.attrs.get("legend") else (n.tag or n.id)
        letters, _, num = tag.partition("-")
        if num:
            self.text(x, y - 9, letters, SMALL)
            self.text(x, y + 10, num, SMALL)
        else:
            self.text(x, y, tag, SMALL)
        return [x - r, y - r, x + r, y + r]

    def fitting(self, x, y, n):
        t = (n.type or "").lower()
        if "reducer" in t:
            self.d.polygon([(x - 14, y - 12), (x + 14, y - 6), (x + 14, y + 6), (x - 14, y + 12)], outline=INK, width=2, fill="white")
        else:                                               # strainers and the rest
            self.d.line([(x - 14, y), (x + 14, y)], fill=INK, width=3)
            self.d.line([(x - 6, y), (x + 8, y + 18)], fill=INK, width=2)
            self.d.line([(x + 2, y + 22), (x + 14, y + 14)], fill=INK, width=2)
        if n.attrs.get("legend"):
            return [x - 14, y - 12, x + 14, y + 22]
        lb = self.text(x, y + 32, n.tag or n.id, SMALL)
        return [min(x - 14, lb[0]), y - 12, max(x + 14, lb[2]), lb[3]]

    def end(self, x, y, n):
        label = n.text or "OFF SKID"
        self.d.polygon([(x - 26, y - 12), (x + 10, y - 12), (x + 26, y), (x + 10, y + 12), (x - 26, y + 12)],
                       outline=INK, width=2, fill="white")
        if n.attrs.get("legend"):
            return [x - 26, y - 12, x + 26, y + 12]
        lb = self.text(x, y + 26, label[:16], SMALL)
        return [min(x - 26, lb[0]), y - 12, max(x + 26, lb[2]), lb[3]]


def legend_entry(n):
    """(label, kind, representative type) of the symbol n is drawn with; must mirror Sheet's branches."""
    t = (n.type or "").lower()
    if n.category == "equipment":
        if "pump" in t or "centrifugal" in t:
            return ("Pump", "equipment", "pump")
        if "exchanger" in t or "heater" in t or "cooler" in t:
            return ("Heat exchanger", "equipment", "exchanger")
        if "filter" in t or "strainer" in t or "softener" in t or "housing" in t:
            return ("Filter / softener", "equipment", "filter")
        if "boiler" in t or "burner" in t or "horizontal" in t:
            return ("Boiler / horizontal vessel", "equipment", "boiler")
        return ("Vessel / tank", "equipment", "vessel")
    if n.category == "valve":
        base = ("Globe valve", "globe") if "globe" in t else ("Ball valve", "ball") if "ball" in t else \
            ("Check valve", "check") if "check" in t else ("Butterfly valve", "butterfly") if "butterfly" in t else \
            ("Valve (gate / unspecified)", "gate")
        if any(k in t for k in ("control", "actuat", "solenoid", "pneumatic", "motor")):
            return ("Actuated " + base[0][0].lower() + base[0][1:], "valve", base[1] + " control")
        if any(k in t for k in ("relief", "safety")):
            return ("Relief valve", "valve", "relief")
        return (base[0], "valve", base[1])
    if n.category == "instrument":
        return ("Instrument (field mounted)", "instrument", "gauge")
    if n.category == "fitting":
        return ("Reducer", "fitting", "reducer") if "reducer" in t else ("Strainer / fitting", "fitting", "strainer")
    if n.category in ("end", "offpage"):
        return ("Off-sheet / open end", "end", None)
    return None


def draw_legend(sh, entries, lines, x0=40, y0=H - TITLE_H + 10, width=W - 700, height=TITLE_H - 30):
    """A legend box in the free strip left of the title block: each symbol used on the sheet,
    drawn by the same code, shrunk to fit, with its meaning."""
    from .schema import Node
    sh.d.rectangle([x0, y0, x0 + width, y0 + height], outline=INK, width=2)
    sh.d.text((x0 + 10, y0 + 6), "LEGEND", fill=INK, font=SMALL)
    cols, row_h, col_w, sym_w = 4, 34, (width - 20) // 4, 64
    items = list(entries) + [("Process line", "line", None), ("Impulse line", "impulse", None),
                             ("Tee (junction)", "tee", None)][: 3 if lines else 0]
    for k, (label, kind, typ) in enumerate(items):
        r, c = divmod(k, cols)
        cx, cy = x0 + 14 + c * col_w + sym_w // 2, y0 + 40 + r * row_h
        if cy + row_h / 2 > y0 + height:
            break
        if kind in ("line", "impulse"):
            sh.line([(cx - 28, cy), (cx + 28, cy)], dashed=kind == "impulse", width=2 if kind == "impulse" else 3)
        elif kind == "tee":
            sh.line([(cx - 28, cy), (cx + 28, cy)])
            sh.line([(cx, cy), (cx, cy - 14)])
            sh.d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=INK)
        else:
            scratch = Sheet(None, (260, 200))
            n = Node(id="", category=kind, type=typ, attrs={"legend": True})
            box = {"equipment": scratch.equipment, "valve": scratch.valve, "instrument": scratch.instrument,
                   "fitting": scratch.fitting, "end": scratch.end}[kind](130, 110, n)
            sym = scratch.im.crop([int(box[0]) - 3, int(box[1]) - 3, int(box[2]) + 3, int(box[3]) + 3])
            sym.thumbnail((sym_w, row_h - 4))
            sh.im.paste(sym, (int(cx - sym.width / 2), int(cy - sym.height / 2)))
        sh.d.text((cx + sym_w // 2 + 6, cy - 8), label, fill=INK, font=SMALL)


def _route(p, q, others, clear=28):
    """An orthogonal path from p to q that does not pass through other symbols: of the two L-shapes,
    the one with more clearance (a line through a valve reads as a connection to it), preferring the
    horizontal-first one when both are clear. A Z-shape through the midpoint is the fallback."""
    (x1, y1), (x2, y2) = p, q
    shapes = [[(x1, y1), (x2, y1), (x2, y2)], [(x1, y1), (x1, y2), (x2, y2)],
              [(x1, y1), ((x1 + x2) / 2, y1), ((x1 + x2) / 2, y2), (x2, y2)],
              [(x1, y1), (x1, (y1 + y2) / 2), (x2, (y1 + y2) / 2), (x2, y2)]]
    if abs(x2 - x1) < abs(y2 - y1):
        shapes[0], shapes[1] = shapes[1], shapes[0]

    def clearance(pts):
        best = np.inf
        for (ax, ay), (bx, by_) in zip(pts, pts[1:]):
            for ox, oy in others:
                t = 0.0 if (ax, ay) == (bx, by_) else np.clip(((ox - ax) * (bx - ax) + (oy - ay) * (by_ - ay)) /
                                                               ((bx - ax) ** 2 + (by_ - ay) ** 2), 0, 1)
                best = min(best, np.hypot(ox - (ax + t * (bx - ax)), oy - (ay + t * (by_ - ay))))
        return best

    for pts in shapes:
        if clearance(pts) >= clear:
            return pts
    return max(shapes, key=clearance)


def _components_between(g):
    """Each physical run between two drawn non-pipe nodes, with the pipe segments it passes."""
    by, adj = g.by_id(), g.adjacency()
    runs, seen = [], set()
    for n in g.nodes:
        if n.category == "pipe":
            continue
        for start in adj[n.id]:
            path, prev, cur = [], n.id, start
            while cur in by and by[cur].category == "pipe":
                path.append(cur)
                nxt = [x for x in adj[cur] if x != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
            if cur == n.id or cur not in by or by[cur].category == "pipe":
                continue
            key = frozenset((n.id, cur, *path))
            if key in seen:
                continue
            seen.add(key)
            runs.append((n.id, cur, path))
    return runs


def _name(n):
    return n.tag or (n.text if n.category in ("end", "offpage") and n.text else None) or n.id


def item_connections(g, pos):
    """Item-to-item connections in the answer-key convention: pipes and tees are not items. At a tee
    the two run legs connect to each other and the branch (the impulse or smaller leg) connects to
    the nearer run item - the key's convention is "the item upstream", and the scan gives no flow
    direction, so nearer on the sheet stands in for it."""
    by = g.by_id()
    runs = _components_between(g)
    legs = defaultdict(list)                             # tee -> [(item, impulse?, size)]
    out = set()
    for a, b, path in runs:
        segs = [by[p] for p in path]
        impulse = any(e.kind == "impulse" for e in g.edges if {e.src, e.dst} <= {a, b, *path})
        size = max((_inches(s.nominal_size) for s in segs if s.nominal_size), default=0.0)
        ta, tb = by[a].category == "tee", by[b].category == "tee"
        if not ta and not tb:
            out.add((a, b))
        elif ta and not tb:
            legs[a].append((b, impulse, size))
        elif tb and not ta:
            legs[b].append((a, impulse, size))
    for t, ls in legs.items():
        if len(ls) < 2:
            continue
        branch = max(ls, key=lambda l: (l[1], -l[2])) if len(ls) == 3 else None
        run = [l for l in ls if l is not branch]
        for i, x in enumerate(run):
            for y in run[i + 1:]:
                out.add((x[0], y[0]))
        if branch:
            bx = np.asarray(pos.get(branch[0], (0, 0)))
            # a real item beats an end of the drawing, then the nearer one
            near = min(run, key=lambda l: (by[l[0]].category in ("end", "offpage"),
                                           np.hypot(*(np.asarray(pos.get(l[0], (0, 0))) - bx))))
            out.add((branch[0], near[0]))
    return sorted(out)


def _inches(size):
    s = str(size).replace('"', "").strip()
    try:
        if "-" in s:
            whole, frac = s.split("-")
            n, d = frac.split("/")
            return float(whole) + float(n) / float(d)
        if "/" in s:
            n, d = s.split("/")
            return float(n) / float(d)
        return float(s)
    except ValueError:
        return 0.0


def draw(g, title="SCANNED AREA"):
    """Returns (PIL image, answer key dict). Node bboxes (sheet 0-1000) are written onto g."""
    pos = layout(g)
    by = g.by_id()
    sh = Sheet(title)
    # lines first, so symbols sit on top of them
    lines, line_boxes = [], {}
    for a, b, path in _components_between(g):
        (x1, y1), (x2, y2) = pos[a], pos[b]
        impulse = any(e.kind == "impulse" for e in g.edges if {e.src, e.dst} & {a, b, *path} and
                      {e.src, e.dst} <= {a, b, *path})
        pts = _route((x1, y1), (x2, y2), [xy for k, xy in pos.items() if k not in (a, b, *path)
                                           and by[k].category != "tee"])
        sh.line(pts, dashed=impulse, width=2 if impulse else 3)
        segs = [by[p] for p in path]
        ln = next((s.line_number for s in segs if s.line_number), None)
        size = next((s.nominal_size for s in segs if s.nominal_size), None)
        label = ln or (size if size else None)
        if label and not impulse:
            mx, my = pts[1]
            line_boxes[label] = sh.label((pts[0][0] + mx) / 2 if pts[0][1] == my else mx,
                                         my - 20 if pts[0][1] == my else (pts[0][1] + my) / 2, label)
            if ln:
                lines.append(ln)
    boxes, cats = {}, defaultdict(list)
    for n in g.nodes:
        if n.id not in pos or n.category == "tee":
            continue
        x, y = pos[n.id]
        fn = {"equipment": sh.equipment, "valve": sh.valve, "instrument": sh.instrument,
              "fitting": sh.fitting, "end": sh.end, "offpage": sh.end}.get(n.category)
        if fn is None:
            continue
        box = fn(x, y, n)
        name = _name(n)
        boxes[name] = [round(v) for v in box]
        n.bbox = [round(box[0] / W * 1000, 1), round(box[1] / H * 1000, 1),
                  round(box[2] / W * 1000, 1), round(box[3] / H * 1000, 1)]
        if n.category in ("equipment", "valve", "instrument"):
            cats[n.category].append(name)
    for t in [n for n in g.nodes if n.category == "tee" and n.id in pos]:
        x, y = pos[t.id]
        sh.d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=INK)
    used = []
    for n in g.nodes:
        e = legend_entry(n) if n.id in pos else None
        if e and e not in used:
            used.append(e)
    order = {"equipment": 0, "valve": 1, "fitting": 2, "instrument": 3, "end": 4}
    draw_legend(sh, sorted(used, key=lambda e: (order[e[1]], e[0])), lines=True)
    conns = sorted({tuple(sorted((_name(by[a]), _name(by[b])))) for a, b in item_connections(g, pos)})
    key = {"image_size": [W, H], "boxes": {**boxes, **{k: [round(v) for v in b] for k, b in line_boxes.items()}},
           "equipment": cats["equipment"], "valves": cats["valve"], "instruments": cats["instrument"],
           "lines": lines, "connections": [list(c) for c in conns],
           "offpage": [{"label": n.text or "OFF SKID", "bbox": n.bbox} for n in g.nodes if n.category in ("end", "offpage") and n.bbox]}
    return sh.im, key


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graph"); ap.add_argument("-o", "--output", required=True); ap.add_argument("--title", default="SCANNED AREA")
    a = ap.parse_args(argv)
    g = Graph.load(a.graph)
    im, key = draw(g, a.title)
    im.save(a.output)
    out = Path(a.output)
    key["image"] = out.name
    out.with_suffix("").with_suffix(".truth.json").write_text(json.dumps(key, indent=2))
    print(f"wrote {a.output} and its answer key: {len(key['equipment'])} equipment, {len(key['valves'])} valves, "
          f"{len(key['instruments'])} instruments, {len(key['connections'])} connections")


if __name__ == "__main__":
    main()
