"""Model-read text (tags, types, reasons) reaches the review and check pages' markup only escaped.

Each page's own script runs in Node against a small stand-in for the DOM that records every string
assigned to innerHTML; a tag that is an HTML payload must appear there escaped, never as markup.
"""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

PAYLOAD = '<img src=x onerror="alert(1)">'
ESCAPED = "&lt;img src=x onerror="

DOM = """
const sinks = [];
class El {
  constructor() { this.classList = {add() {}, contains() { return false; }, toggle() {}}; this.style = {}; this._h = ""; }
  set innerHTML(v) { sinks.push(String(v)); this._h = v; } get innerHTML() { return this._h; }
  append() {} addEventListener() {} getContext() { return {drawImage() {}, strokeRect() {}}; }
}
const els = {};
globalThis.document = {getElementById: id => (els[id] ||= new El()), createElement: () => new El(), querySelector: () => null};
globalThis.CSS = {escape: s => s}; globalThis.Image = class { addEventListener() {} };
globalThis.URL = {createObjectURL() {}}; globalThis.Blob = class {};
"""


def run_page(page):
    """The strings the page's script assigns to innerHTML when it loads."""
    script = page.rsplit("<script>", 1)[1].split("</script>", 1)[0]       # the page's own (last) script
    with tempfile.TemporaryDirectory() as d:
        js = Path(d) / "page.js"
        js.write_text(DOM + script + "\nconsole.log(JSON.stringify(sinks));\n")
        r = subprocess.run(["node", str(js)], capture_output=True, text=True)  # nosec B603 B607 (fixed program, temp file)
    if r.returncode:
        raise AssertionError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


@unittest.skipUnless(shutil.which("node"), "needs node")
class Escaping(unittest.TestCase):
    def check(self, page):
        sinks = "\n".join(run_page(page))
        self.assertNotIn("<img src=x", sinks)
        self.assertIn(ESCAPED, sinks)

    def test_match_review_page(self):
        from pidtwin.match.review import PAGE
        x = {"pid": "P1", "scene": "S1", "category": "valve", "tag": PAYLOAD, "reason": PAYLOAD}
        data = {"report": {"summary": {"matched": 0, "scene_components": 1, "pid_components": 1},
                           "inconsistencies": {"ambiguous": [], "edges_not_preserved": [], "pid_connections_missing": [],
                                               "pid_not_observed": [x], "scene_unmatched": [x]}},
                "pid": {"P1": {"category": "valve", "tag": PAYLOAD, "line_number": PAYLOAD}},
                "scene": {"S1": {"category": "valve", "tag": PAYLOAD}}, "images": {}, "fixes": {}}
        self.check(PAGE.replace("__DATA__", json.dumps(data).replace("</", "<\\/")))

    def test_skid_check_pages(self):
        from pidtwin.scan import truth
        pump = {"id": "P1", "tag": PAYLOAD, "type": PAYLOAD, "photos": [], "notes": PAYLOAD,
                "suction": {"items": [], "size": PAYLOAD}, "discharge": {"items": [], "goes_to": PAYLOAD}}
        pages = {
            "review": truth.REVIEW_HTML.replace("__SPEC__", json.dumps({"pumps": [pump]})),
            "simple": truth.SIMPLE_HTML.replace("__PUMPS__", json.dumps([pump])).replace("__SIGNCHOICES__", json.dumps([PAYLOAD])),
            "equipment": truth.EQUIP_HTML.replace("__ITEMS__", json.dumps([{"id": "Q1", "type": PAYLOAD, "photo": ""}]))
                                         .replace("__KINDS__", json.dumps(truth.EQUIP_KINDS)),
            "tags": truth.TAG_HTML.replace("__CARDS__", json.dumps([{"tag": PAYLOAD, "photos": []}])),
        }
        for name, page in pages.items():
            with self.subTest(page=name):
                self.check(page)


if __name__ == "__main__":
    unittest.main()
