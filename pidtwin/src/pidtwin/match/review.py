"""Static HTML page for reviewing a match report and writing fixes.json (no server needed).

Each inconsistency from the matcher is listed with the P&ID item cropped from its sheet image and
the scene item's attributes. Buttons record decisions; "Download fixes.json" saves them (merged with
any fixes passed in), ready for: pidtwin match ... --fixes fixes.json
"""
import base64
import json
import os
from pathlib import Path

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>pidtwin match review</title>
<style>
 body{font:14px system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
 header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;display:flex;gap:16px;align-items:center;z-index:1}
 header b{font-size:16px} .spacer{flex:1}
 button{font:inherit;padding:4px 10px;border:1px solid #bbb;border-radius:4px;background:#fff;cursor:pointer}
 button.on{background:#1f5fbf;color:#fff;border-color:#1f5fbf} button.primary{background:#1f5fbf;color:#fff;border-color:#1f5fbf}
 main{padding:12px 16px;max-width:1200px}
 h2{font-size:15px;margin:22px 0 4px} h2 small{color:#666;font-weight:normal}
 .row{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px;margin:8px 0;display:flex;gap:14px}
 .row.done{border-left:5px solid #2e8b57}
 canvas{border:1px solid #ccc;background:#fff;flex:none}
 .info{flex:1;min-width:0} .msg{font-weight:600;margin-bottom:6px}
 .kv{color:#444;font-size:13px;line-height:1.5} .kv code{background:#f0f0f0;padding:0 3px;border-radius:3px}
 .acts{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;align-items:center}
 input{font:inherit;width:110px;padding:3px 6px}
 .filter{display:flex;gap:6px}
</style></head><body>
<header><b>Match review</b><span id="sum"></span><span class="spacer"></span>
 <span class="filter"><button id="todo" class="on">Open only</button></span>
 <button class="primary" onclick="save()">Download fixes.json</button></header>
<main id="main"></main>
<script>
const D = __DATA__;
const fixes = {match: [], forbid: [], extra: [], missing: [], ...D.fixes};
const key = (k, v) => k + ":" + JSON.stringify(v);
const decided = new Set();
for (const k of ["match", "forbid", "extra", "missing"]) for (const v of fixes[k]) decided.add(key(k, v));
const imgs = {};
for (const [sheet, src] of Object.entries(D.images)) { const im = new Image(); im.src = src; imgs[sheet] = im; }

function toggle(kind, val, btn) {
  const k = key(kind, val), list = fixes[kind];
  const i = list.findIndex(v => key(kind, v) === k);
  if (i >= 0) { list.splice(i, 1); decided.delete(k); } else { list.push(val); decided.add(k); }
  render();
}
function btn(label, kind, val) {
  const b = document.createElement("button");
  b.textContent = label; if (decided.has(key(kind, val))) b.classList.add("on");
  b.onclick = () => toggle(kind, val, b); return b;
}
function input(placeholder, onset) {
  const i = document.createElement("input"); i.placeholder = placeholder;
  i.onkeydown = e => { if (e.key === "Enter" && i.value.trim()) onset(i.value.trim()); }; return i;
}
function crop(pid) {
  const c = document.createElement("canvas"); c.width = 240; c.height = 180;
  const n = D.pid[pid]; if (!n || !n.bbox || !imgs[n.sheet]) return c;
  const draw = () => {
    const im = imgs[n.sheet], W = im.naturalWidth, H = im.naturalHeight; if (!W) return;
    const [x0, y0, x1, y1] = n.bbox, cx = (x0 + x1) / 2000 * W, cy = (y0 + y1) / 2000 * H;
    const span = Math.max(320, 4 * Math.max((x1 - x0) / 1000 * W, (y1 - y0) / 1000 * H));
    const g = c.getContext("2d"), s = c.width / span;
    g.drawImage(im, cx - span / 2, cy - span * 0.375, span, span * 0.75, 0, 0, c.width, c.height);
    g.strokeStyle = "#e0007a"; g.lineWidth = 2;
    g.strokeRect((x0 / 1000 * W - cx + span / 2) * s, (y0 / 1000 * H - cy + span * 0.375) * s,
                 (x1 - x0) / 1000 * W * s, (y1 - y0) / 1000 * H * s);
  };
  imgs[n.sheet].complete ? draw() : imgs[n.sheet].addEventListener("load", draw); return c;
}
// tags, line numbers and reasons are model-read text: escaped before they reach any markup
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
function desc(side, id) {
  const n = (side === "pid" ? D.pid : D.scene)[id]; if (!n) return `<code>${esc(id)}</code>`;
  const bits = [n.category, n.dexpi_class, n.tag && "tag " + n.tag, n.nominal_size, n.line_number,
                n.position && "at (" + n.position.map(v => Number(v).toFixed(2)).join(", ") + ")"].filter(Boolean);
  return `<code>${esc(id)}</code> ${bits.map(esc).join(" · ")}`;
}
function row(msg, pidIds, sceneIds, actions, done) {
  const r = document.createElement("div"); r.className = "row" + (done() ? " done" : "");
  r.append(...pidIds.slice(0, 2).map(crop));
  const info = document.createElement("div"); info.className = "info";
  info.innerHTML = `<div class="msg">${esc(msg)}</div><div class="kv">` +
    pidIds.map(p => "P&ID " + desc("pid", p)).concat(sceneIds.map(s => "scan " + desc("scene", s))).join("<br>") + "</div>";
  const a = document.createElement("div"); a.className = "acts"; a.append(...actions); info.append(a);
  r.append(info); return r;
}
function section(title, items, make) {
  const open = document.getElementById("todo").classList.contains("on");
  const rows = items.map(make).filter(r => !open || !r.classList.contains("done"));
  const h = document.createElement("h2"), small = document.createElement("small");
  small.textContent = `${items.length} (${rows.length} shown)`; h.append(title + " ", small);
  const m = document.getElementById("main"); m.append(h, ...rows);
}
const has = (k, v) => decided.has(key(k, v));
function render() {
  const I = D.report.inconsistencies, main = document.getElementById("main"); main.innerHTML = "";
  const s = D.report.summary;
  document.getElementById("sum").textContent = `${s.matched} matched of ${s.scene_components} scan / ${s.pid_components} P&ID components · ${decided.size} decisions`;
  section("Low-margin matches", I.ambiguous, m => row(
    `scan ${m.scene} → P&ID ${m.pid} (score ${m.score}, margin ${m.margin})`, [m.pid], [m.scene],
    [btn("Confirm", "match", [m.scene, m.pid]), btn("Reject", "forbid", [m.scene, m.pid])],
    () => has("match", [m.scene, m.pid]) || has("forbid", [m.scene, m.pid])));
  section("Scan connections the P&ID does not have", I.edges_not_preserved, e => row(
    e.message, e.pid, e.scene,
    [btn(`Reject ${e.scene[0]}→${e.pid[0]}`, "forbid", [e.scene[0], e.pid[0]]),
     btn(`Reject ${e.scene[1]}→${e.pid[1]}`, "forbid", [e.scene[1], e.pid[1]]),
     btn("Both right", "match", [e.scene[0], e.pid[0]])],
    () => has("forbid", [e.scene[0], e.pid[0]]) || has("forbid", [e.scene[1], e.pid[1]]) || has("match", [e.scene[0], e.pid[0]])));
  section("P&ID connections the scan does not have", I.pid_connections_missing, e => row(
    e.message, e.pid, e.scene,
    [btn(`Reject ${e.scene[0]}→${e.pid[0]}`, "forbid", [e.scene[0], e.pid[0]]),
     btn(`Reject ${e.scene[1]}→${e.pid[1]}`, "forbid", [e.scene[1], e.pid[1]]),
     btn("Both right", "match", [e.scene[0], e.pid[0]])],
    () => has("forbid", [e.scene[0], e.pid[0]]) || has("forbid", [e.scene[1], e.pid[1]]) || has("match", [e.scene[0], e.pid[0]])));
  section("P&ID items not found in the scan", I.pid_not_observed, x => row(
    `${x.pid} (${x.category}${x.tag ? " " + x.tag : ""}): ${x.reason}`, [x.pid], [],
    [btn("Absent from scan", "missing", x.pid), input("scan id…", v => toggle("match", [v, x.pid]))],
    () => has("missing", x.pid) || fixes.match.some(m => m[1] === x.pid)));
  section("Scan items with no P&ID counterpart", I.scene_unmatched, x => row(
    `${x.scene} (${x.category}${x.tag ? " " + x.tag : ""}): ${x.reason}`, [], [x.scene],
    [btn("Not on P&ID", "extra", x.scene), input("P&ID id…", v => toggle("match", [x.scene, v]))],
    () => has("extra", x.scene) || fixes.match.some(m => m[0] === x.scene)));
}
document.getElementById("todo").onclick = e => { e.target.classList.toggle("on"); render(); };
function save() {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(fixes, null, 2)], {type: "application/json"}));
  a.download = "fixes.json"; a.click();
}
render();
</script></body></html>
"""

KEEP = ("category", "dexpi_class", "tag", "nominal_size", "line_number", "sheet", "bbox", "position")


def build_page(report, scene, pid, out, fixes=None, load_image=None):
    """Write the review page to out. Local sheet images are linked relative to it. load_image(uri) ->
    PNG bytes or None embeds the others (s3:// sheet images, for pages that are downloaded or opened
    away from the files)."""
    out = Path(out)
    images = {}
    for s in pid.sheets:
        src = s.get("image")
        if not src:
            continue
        if not src.startswith("s3://") and Path(src).exists():
            images[s["id"]] = os.path.relpath(Path(src).resolve(), out.parent.resolve())
        elif load_image and (data := load_image(src)):
            images[s["id"]] = "data:image/png;base64," + base64.b64encode(data).decode()
    nodes = lambda g: {n.id: {k: v for k, v in n.model_dump().items() if k in KEEP and v is not None} for n in g.nodes}
    pid_nodes = nodes(pid)
    for n in pid_nodes.values():  # single-sheet graphs carry the drawing number; images are keyed by sheet id
        if n.get("sheet") not in images and len(images) == 1:
            n["sheet"] = next(iter(images))
    data = {"report": {"summary": report["summary"], "inconsistencies": report["inconsistencies"]},
            "scene": nodes(scene), "pid": pid_nodes, "images": images, "fixes": fixes or {}}
    out.write_text(PAGE.replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
    return out
