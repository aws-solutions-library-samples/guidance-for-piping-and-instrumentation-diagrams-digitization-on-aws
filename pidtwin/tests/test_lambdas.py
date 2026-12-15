"""Lambda handlers in cdk/lambda/, run against an in-memory S3 (no AWS calls).

Run: python -m unittest discover tests
"""
import importlib
import importlib.util
import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

LAMBDA = Path(__file__).resolve().parents[2] / "cdk" / "lambda"
SHEET = json.loads((Path(__file__).parent / "data" / "synthetic.sonnet.digitized.json").read_text())
ALLOWED = ["us.anthropic.claude-sonnet-5-5", "us.openai.gpt-6.1-sol"]
DEFAULTS = {"modelId": ALLOWED[0], "detect": "tiled", "review": {"enabled": True, "maxViews": 40, "modelId": None},
            "dashedAsPiping": False,
            "pdf": {"dpi": 150, "maxPages": 5}}


class FakeS3:
    class exceptions:
        NoSuchKey = KeyError

    def __init__(self):
        self.objects = {}

    def head_object(self, Bucket, Key):
        from botocore.exceptions import ClientError
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"ContentLength": len(self.objects[Bucket, Key]), "VersionId": "v1"}

    def download_file(self, Bucket, Key, Filename):
        Path(Filename).write_bytes(self.objects[Bucket, Key])

    def upload_file(self, Filename, Bucket, Key):
        self.objects[Bucket, Key] = Path(Filename).read_bytes()

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.objects[Bucket, Key] = Body.encode() if isinstance(Body, str) else Body

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Bucket, Key])}

    def get_paginator(self, _name):
        objects = self.objects

        class Pager:
            def paginate(self, Bucket, **kw):
                import datetime
                items = [{"Key": k, "LastModified": datetime.datetime(2026, 1, 1) + datetime.timedelta(days=i)}
                         for i, (b, k) in enumerate(objects) if b == Bucket]
                return [{"Contents": items}]
        return Pager()

    def copy_object(self, Bucket, Key, CopySource):
        from botocore.exceptions import ClientError
        src = CopySource["Bucket"], CopySource["Key"]
        if src not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "CopyObject")
        self.objects[Bucket, Key] = self.objects[src]


def load(name, env):
    with mock.patch.dict(os.environ, {"AWS_DEFAULT_REGION": "us-east-1", **env}):
        spec = importlib.util.spec_from_file_location(f"lambda_{name}", LAMBDA / name / "index.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    mod.s3 = FakeS3()
    return mod


def png_bytes(size=(400, 300)):
    buf = io.BytesIO()
    Image.new("L", size, 255).save(buf, "PNG")
    return buf.getvalue()


class PrepareInput(unittest.TestCase):
    def setUp(self):
        self.mod = load("prepare_input", {"INPUT_BUCKET": "in", "OUTPUT_BUCKET": "out",
                                          "DEFAULT_CONFIG": json.dumps(DEFAULTS), "ALLOWED_MODEL_IDS": json.dumps(ALLOWED)})

    def test_image_becomes_one_page_with_merged_config(self):
        self.mod.s3.objects["in", "drawings/My Sheet 1.png"] = png_bytes()
        out = self.mod.lambda_handler({"bucket": "in", "key": "drawings/My+Sheet+1.png", "executionName": "ex1",
                                       "config": {"modelId": ALLOWED[1], "review": {"maxViews": 10}}}, None)
        self.assertEqual(out["config"]["modelId"], ALLOWED[1])
        self.assertEqual(out["config"]["review"], {"enabled": True, "maxViews": 10, "modelId": None})
        self.assertEqual(out["pages"], [{"sheetId": "My_Sheet_1", "pageKey": "ex1/pages/My_Sheet_1.png",
                                         "outputPrefix": "ex1/sheets/My_Sheet_1/"}])
        self.assertIn(("out", "ex1/pages/My_Sheet_1.png"), self.mod.s3.objects)
        self.assertIn(("out", "ex1/input.json"), self.mod.s3.objects)

    def test_pdf_pages_are_rendered(self):
        from PIL import JpegImagePlugin  # noqa: F401 (the PDF writer needs the JPEG encoder)
        buf = io.BytesIO()
        im = Image.new("RGB", (600, 400), "white")
        im.save(buf, "PDF", save_all=True, append_images=[im])
        self.mod.s3.objects["in", "drawings/plant.pdf"] = buf.getvalue()
        out = self.mod.lambda_handler({"bucket": "in", "key": "drawings/plant.pdf", "executionName": "ex2"}, None)
        self.assertEqual([p["sheetId"] for p in out["pages"]], ["plant.p1", "plant.p2"])

    def test_bad_input_is_rejected(self):
        self.mod.s3.objects["in", "a.png"] = png_bytes()
        self.mod.s3.objects["in", "a.docx"] = b"x"
        self.mod.s3.objects["in", "fake.png"] = b"not a png"
        bad = [({"key": "a.png", "config": {"modelId": "us.example.unlisted-model"}}, "not allowed"),
               ({"key": "a.png", "config": {"review": {"maxViews": 0}}}, "maxViews"),
               ({"key": "a.png", "config": {"detect": "fast"}}, "detect"),
               ({"key": "a.png", "config": {"review": {"modelId": "us.example.unlisted-model"}}}, "review.modelId"),
               ({"key": "a.docx"}, "unsupported"),
               ({"key": "missing.png"}, "not found"),
               ({"key": "a.png", "bucket": "elsewhere"}, "input bucket"),
               ({"key": "fake.png"}, "cannot read")]
        for event, msg in bad:
            with self.assertRaises(self.mod.InputError) as e:
                self.mod.lambda_handler({"bucket": "in", "executionName": "x", **event}, None)
            self.assertIn(msg, str(e.exception))

    def test_sdma_content_is_named_by_file_name(self):
        mod = load("prepare_input", {"INPUT_BUCKET": "in", "OUTPUT_BUCKET": "out", "SOURCE_BUCKETS": '["in", "sdma"]',
                                     "DEFAULT_CONFIG": json.dumps(DEFAULTS), "ALLOWED_MODEL_IDS": json.dumps(ALLOWED)})
        mod.s3.objects["sdma", "9f86d081884c7d65"] = png_bytes()
        out = mod.lambda_handler({"bucket": "sdma", "key": "9f86d081884c7d65", "fileName": "Area 1.png",
                                  "executionName": "run1"}, None)
        self.assertEqual(out["pages"][0]["sheetId"], "Area_1")
        self.assertEqual(out["source"]["fileName"], "Area 1.png")
        with self.assertRaises(mod.InputError):  # without the name there is no file type
            mod.lambda_handler({"bucket": "sdma", "key": "9f86d081884c7d65", "executionName": "run2"}, None)


class MergeSheets(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        self.mod = load("merge_sheets", {})

    def test_plant_outputs_and_partial_status(self):
        from pidtwin.graph.build import build_graph
        s3 = self.mod.s3
        for sid in ("a", "b"):
            s3.objects["out", f"ex/sheets/{sid}/graph.json"] = build_graph(SHEET, sheet=sid).model_dump_json().encode()
        s3.objects["out", "ex/sheets/a/overlay.png"] = b"png"
        usage = {"inputTokens": 10, "outputTokens": 5}
        # successes are the agent's sheet summary (sheet_id); failures come from the SheetFailed state (sheetId)
        results = [{"status": "SUCCEEDED", "sheet_id": s, "outputPrefix": f"ex/sheets/{s}/", "usage": usage, "usd": 0.5}
                   for s in ("a", "b")] + [{"status": "FAILED", "sheetId": "c", "error": "ThrottlingException"}]
        out = self.mod.lambda_handler({"bucket": "out", "prefix": "ex/", "results": results,
                                       "config": {"modelId": ALLOWED[0]}}, None)
        self.assertEqual(out["status"], "PARTIAL")
        self.assertEqual(out["sheets"], {"total": 3, "succeeded": 2})
        self.assertEqual(out["usd"], 1.0)
        for name in ("plant.graph.json", "plant.issues.json", "plant.dexpi.xml", "plant.dot", "summary.json"):
            self.assertIn(("out", f"ex/{name}"), s3.objects)
        self.assertEqual(s3.objects["out", "ex/overlays/a.overlay.png"], b"png")
        self.assertNotIn(("out", "ex/overlays/b.overlay.png"), s3.objects)  # b has no overlay: skipped, not fatal
        self.assertNotIn(("out", "ex/_FAILED.json"), s3.objects)
        summary = json.loads(s3.objects["out", "ex/summary.json"])
        self.assertEqual(summary["usage"]["inputTokens"], 20)

    def test_all_failed(self):
        out = self.mod.lambda_handler({"bucket": "out", "prefix": "ex/",
                                       "results": [{"status": "FAILED", "sheetId": "a"}]}, None)
        self.assertEqual(out["status"], "FAILED")
        self.assertEqual(list(out["outputs"]), ["summary"])
        self.assertIn("1 sheet", json.loads(self.mod.s3.objects["out", "ex/_FAILED.json"])["message"])
        review = json.loads(self.mod.s3.objects["out", "ex/summary.json"])["review"]
        self.assertEqual(review, {"needed": True, "reasons": ["1 sheet(s) failed: a"]})

    def test_review_reasons(self):
        from pidtwin.graph.schema import Graph, Node
        from pidtwin.graph.validate import Issue
        ok = {"status": "SUCCEEDED", "sheet_id": "a", "review": {"finished": True}}
        self.assertEqual(self.mod.review([ok]), {"needed": False, "reasons": []})
        routine = [Issue(level="warning", code="valve_degree", node="v1", message="")]
        self.assertFalse(self.mod.review([ok], issues=routine)["needed"])  # routine warnings alone: no review
        issues = routine + [Issue(level="warning", code="dangling_pipe", node=f"p{i}", message="") for i in range(2)]
        plant = Graph(source="pid", sheets=[{"id": "a"}, {"id": "b"}],
                      nodes=[Node(id="a/X", category="offpage", attrs={"stitched_to": "b/X"}),
                             Node(id="b/Y", category="offpage")])
        out = self.mod.review([ok, {**ok, "sheet_id": "b", "review": {"finished": False}}], plant, issues)
        self.assertEqual(out["reasons"], ["review stopped early on b", "2 dangling pipes",
                                          "1 off-page connector(s) not joined across sheets"])


class DispatchSheet(unittest.TestCase):
    def test_session_differs_per_retry_and_rejection_raises(self):
        mod = load("dispatch_sheet", {"AGENT_RUNTIME_ARN": "arn:aws:bedrock-agentcore:us-east-1:1:runtime/x"})
        calls = []

        class Agent:
            def invoke_agent_runtime(self, **kw):
                calls.append(kw)
                return {"response": io.BytesIO(json.dumps({"status": reply}).encode())}
        mod.agentcore = Agent()
        event = {"taskToken": "t", "execution": "arn:exec", "bucket": "out", "config": DEFAULTS,
                 "page": {"sheetId": "a", "pageKey": "ex/pages/a.png", "outputPrefix": "ex/sheets/a/"}}
        reply = "accepted"
        s0 = mod.lambda_handler({**event, "retryCount": 0}, None)["sessionId"]
        s1 = mod.lambda_handler({**event, "retryCount": 1}, None)["sessionId"]
        self.assertNotEqual(s0, s1)
        self.assertGreaterEqual(len(s0), 33)
        self.assertEqual(json.loads(calls[0]["payload"])["taskToken"], "t")
        reply = "busy"
        with self.assertRaises(RuntimeError):
            mod.lambda_handler(event, None)


class SdmaStart(unittest.TestCase):
    def setUp(self):
        self.mod = load("sdma_start", {"STATE_MACHINE_ARN": "arn:aws:states:us-east-1:1:stateMachine:sm",
                                       "CONTENT_BUCKET": "sdma", "OUTPUT_BUCKET": "out"})
        self.calls = []
        calls = self.calls

        class Sfn:
            def start_execution(self, **kw):
                calls.append(kw)
                return {"executionArn": f"arn:aws:states:us-east-1:1:execution:sm:{kw['name']}"}
        self.mod.sfn = Sfn()

    def test_starts_named_execution_with_overrides(self):
        out = self.mod.lambda_handler({"runId": "inv-1", "s3Uri": "s3://sdma/ab/cd", "path": "plans/Area 1.PDF",
                                       "modelId": ALLOWED[1], "detect": "", "reviewModelId": ALLOWED[0]}, None)
        self.assertEqual(out["outputPrefix"], "s3://out/inv-1/")
        self.assertEqual(self.calls[0]["name"], "inv-1")
        self.assertEqual(json.loads(self.calls[0]["input"]),
                         {"bucket": "sdma", "key": "ab/cd", "fileName": "Area 1.PDF",
                          "config": {"modelId": ALLOWED[1], "review": {"modelId": ALLOWED[0]}}})

    def test_rejects_bad_events(self):
        ok = {"runId": "inv-1", "s3Uri": "s3://sdma/ab", "path": "a.png"}
        for bad, msg in [({"runId": "a b"}, "runId"), ({"s3Uri": "s3://other/ab"}, "content bucket"),
                         ({"path": "model.ifc"}, "drawing")]:
            with self.assertRaises(ValueError) as e:
                self.mod.lambda_handler({**ok, **bad}, None)
            self.assertIn(msg, str(e.exception))
        self.assertEqual(self.calls, [])


class SdmaStartScan(unittest.TestCase):
    def setUp(self):
        self.mod = load("sdma_start_scan", {"STATE_MACHINE_ARN": "arn:aws:states:us-east-1:1:stateMachine:scan",
                                            "CONTENT_BUCKET": "sdma", "OUTPUT_BUCKET": "out"})
        self.calls = []
        calls = self.calls

        class Sfn:
            def start_execution(self, **kw):
                calls.append(kw)
                return {"executionArn": f"arn:aws:states:us-east-1:1:execution:scan:{kw['name']}"}
        self.mod.sfn = Sfn()

    def test_starts_named_execution_with_overrides(self):
        out = self.mod.lambda_handler({"runId": "inv-1", "s3Uri": "s3://sdma/ab/cd", "path": "site/Area 7.E57",
                                       "modelId": ALLOWED[1], "plantGraph": "inv-0",
                                       "photoFirstBox": "0, 0, 0, 5, 4.5, 3", "epsg": "EPSG:32615", "items": "Both"}, None)
        self.assertEqual(out["outputPrefix"], "s3://out/inv-1/")
        self.assertEqual(self.calls[0]["name"], "inv-1")
        self.assertEqual(json.loads(self.calls[0]["input"]),
                         {"bucket": "sdma", "key": "ab/cd", "fileName": "Area 7.E57",
                          "config": {"modelId": ALLOWED[1], "plantGraph": "inv-0",
                                     "photoFirst": {"enabled": True, "box": [0, 0, 0, 5, 4.5, 3]}, "epsg": 32615,
                                     "items": "both"}})

    def test_empty_parameters_keep_the_defaults_but_skip_matching(self):
        ok = {"runId": "inv-1", "s3Uri": "s3://sdma/ab", "path": "a.laz"}
        self.mod.lambda_handler({**ok, "modelId": "", "plantGraph": "", "photoFirstBox": "", "epsg": "", "items": ""}, None)
        # no plantGraph: no match in the scan run; the pair connector matches within the asset
        self.assertEqual(json.loads(self.calls[0]["input"])["config"], {"plantGraph": None})
        self.mod.lambda_handler({**ok, "plantGraph": "latest"}, None)
        self.assertEqual(json.loads(self.calls[1]["input"])["config"], {"plantGraph": "latest"})

    def test_rejects_bad_events(self):
        ok = {"runId": "inv-1", "s3Uri": "s3://sdma/ab", "path": "a.laz"}
        for bad, msg in [({"runId": "a b"}, "runId"), ({"s3Uri": "s3://other/ab"}, "content bucket"),
                         ({"path": "area-7.pdf"}, "point cloud"), ({"photoFirstBox": "0,0,0,5,4"}, "six numbers"),
                         ({"photoFirstBox": "a,b,c,d,e,f"}, "six numbers"), ({"epsg": "UTM 15N"}, "EPSG code")]:
            with self.assertRaises(ValueError) as e:
                self.mod.lambda_handler({**ok, **bad}, None)
            self.assertIn(msg, str(e.exception))
        self.assertEqual(self.calls, [])


class SdmaPair(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from pidtwin.graph.build import build_graph
        from pidtwin.match.simulate import simulate
        self.mod = load("sdma_pair", {"OUTPUT_BUCKET": "out", "CONTENT_BUCKET": "sdma"})
        plant = build_graph(SHEET, sheet="a")
        scene, _ = simulate(plant)
        self.assertEqual((plant.source, scene.source), ("pid", "scene"))
        self.mod.s3.objects["sdma", "p/Data/plant.xxh128"] = plant.model_dump_json().encode()
        self.mod.s3.objects["sdma", "p/Data/scene.xxh128"] = scene.model_dump_json().encode()

    def run_it(self, inv, key, asset="asset-1"):
        return self.mod.lambda_handler({"invocationId": inv, "assetId": asset, "s3Uri": f"s3://sdma/{key}"}, None)

    def test_matches_only_once_the_asset_has_both_graphs(self):
        from pidtwin.graph.schema import Graph
        objects = self.mod.s3.objects
        scene = Graph.model_validate_json(objects["sdma", "p/Data/scene.xxh128"])
        for i, n in enumerate(scene.nodes):  # a real scene graph places its items and pipes; simulate() does not
            n.position = [float(i), 0.0, 1.0]
            if n.category == "pipe":
                n.attrs["ends"] = [[float(i), 0.0, 1.0], [i + 0.5, 0.0, 1.0]]
        scene.epsg = 32615
        objects["sdma", "p/Data/scene.xxh128"] = scene.model_dump_json().encode()
        first = self.run_it("inv-1", "p/Data/plant.xxh128")
        self.assertEqual((first["status"], first["matched"]), ("PENDING", 0))
        self.assertEqual(first["matchPrefix"], "s3://out/sdma-pairs/asset-1/inv-1/")
        self.assertNotIn(("out", "sdma-pairs/asset-1/inv-1/match.json"), objects)
        self.assertEqual(self.run_it("inv-x", "p/Data/scene.xxh128", asset="asset-2")["status"], "PENDING")

        second = self.run_it("inv-2", "p/Data/scene.xxh128")
        self.assertEqual(second["status"], "MATCHED")
        self.assertGreater(second["matched"], 0)
        rep = json.loads(objects["out", "sdma-pairs/asset-1/inv-2/match.json"])
        self.assertEqual(rep["inputs"], {"scene": "s3://sdma/p/Data/scene.xxh128", "plant": "s3://sdma/p/Data/plant.xxh128"})
        self.assertEqual(rep["summary"]["matched"], second["matched"])
        self.assertIn(("out", "sdma-pairs/asset-1/inv-2/review.html"), objects)
        ready = json.loads(objects["out", "sdma-pairs/asset-1/inv-2/scan-match-ready.json"])  # starts the alert
        self.assertEqual((ready["matched"], ready["fixes"]), (second["matched"], 0))
        self.assertNotIn(("out", "sdma-pairs/asset-1/inv-1/scan-match-ready.json"), objects)  # pending: no alert
        self.assertNotIn(b"data:image/png", objects["out", "sdma-pairs/asset-1/inv-2/review.html"])  # no image yet
        # started by the scene graph: findings for the point cloud viewer, with each item's match
        findings = json.loads(objects["out", "sdma-pairs/asset-1/inv-2/findings.geojson"])
        matched = {f["properties"]["id"] for f in findings["features"] if f["properties"]["match"] == "matched"}
        self.assertTrue(matched)
        self.assertEqual({m["scene"] for m in rep["matches"]} - matched, set())  # every matched item, at least
        # a re-run of either side matches again, against the other's latest graph
        self.assertEqual(self.run_it("inv-3", "p/Data/plant.xxh128")["status"], "MATCHED")
        # started by the plant graph, attached next to the drawing: no findings, the viewer would not see them
        self.assertNotIn(("out", "sdma-pairs/asset-1/inv-3/findings.geojson"), objects)

    def test_uploaded_fixes_are_applied_now_and_to_later_matches(self):
        import re
        from pidtwin.graph.schema import Graph
        objects = self.mod.s3.objects
        scene = Graph.model_validate_json(objects["sdma", "p/Data/scene.xxh128"])
        plant = Graph.model_validate_json(objects["sdma", "p/Data/plant.xxh128"])
        s_id = next(n.id for n in scene.nodes if n.category == "valve")
        p_id = next(n.id for n in plant.nodes if n.category == "equipment")
        fixes = {"match": [[s_id, p_id]], "extra": [], "forbid": [], "missing": []}
        objects["sdma", "p/Data/fixes.xxh128"] = json.dumps(fixes).encode()

        early = self.run_it("inv-0", "p/Data/fixes.xxh128")      # before any graph: kept, nothing to match
        self.assertEqual(early["status"], "PENDING")
        self.run_it("inv-1", "p/Data/plant.xxh128")
        out = self.run_it("inv-2", "p/Data/scene.xxh128")
        self.assertEqual((out["status"], out["fixes"]), ("MATCHED", 1))
        rep = json.loads(objects["out", "sdma-pairs/asset-1/inv-2/match.json"])
        forced = {(m["scene"], m.get("pid")) for m in rep["matches"] if m["how"] == "fixed"}
        self.assertEqual(forced, {(s_id, p_id)})
        self.assertEqual(rep["inputs"]["fixes"], "s3://sdma/p/Data/fixes.xxh128")
        page = objects["out", "sdma-pairs/asset-1/inv-2/review.html"].decode()
        data = json.loads(re.search(r"const D = (.*?);\nconst fixes", page, re.S).group(1))
        self.assertEqual(data["fixes"]["match"], [[s_id, p_id]])  # the page starts from the decisions

        # a newer upload replaces the fixes, and matches at once
        objects["sdma", "p/Data/fixes2.xxh128"] = json.dumps({"missing": [p_id]}).encode()
        again = self.run_it("inv-3", "p/Data/fixes2.xxh128")
        self.assertEqual((again["status"], again["fixes"]), ("MATCHED", 1))
        rep = json.loads(objects["out", "sdma-pairs/asset-1/inv-3/match.json"])
        self.assertFalse([m for m in rep["matches"] if m["how"] == "fixed"])

    def test_bad_fixes_are_rejected(self):
        for doc in ([], {}, {"match": [["a"]]}, {"extra": "S1"}, {"other": []}):
            self.mod.s3.objects["sdma", "p/Data/bad.xxh128"] = json.dumps(doc).encode()
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                self.run_it("inv-1", "p/Data/bad.xxh128")
        self.assertNotIn(("out", "sdma-pairs/asset-1/fixes.json"), self.mod.s3.objects)

    def test_sheet_images_in_the_output_bucket_are_embedded(self):
        from pidtwin.graph.schema import Graph
        objects = self.mod.s3.objects
        plant = Graph.model_validate_json(objects["sdma", "p/Data/plant.xxh128"])
        sid = plant.sheets[0]["id"] if plant.sheets else "a"
        plant.sheets = [{"id": sid, "image": "s3://out/run/pages/a.png"}]
        objects["sdma", "p/Data/plant.xxh128"] = plant.model_dump_json().encode()
        objects["out", "run/pages/a.png"] = png_bytes()
        self.run_it("inv-1", "p/Data/plant.xxh128")
        self.run_it("inv-2", "p/Data/scene.xxh128")
        self.assertIn(b"data:image/png;base64,", objects["out", "sdma-pairs/asset-1/inv-2/review.html"])

    def test_imports_without_numpy(self):
        """The SdmaPair bundle has pidtwin but not the scan extra; importing numpy would fail the Lambda."""
        with mock.patch.dict(sys.modules, {"numpy": None, "scipy": None, "laspy": None}):
            for m in [m for m in sys.modules if m.startswith(("pidtwin.scan", "pidtwin.match"))]:
                sys.modules.pop(m)
            load("sdma_pair", {"OUTPUT_BUCKET": "out", "CONTENT_BUCKET": "sdma"})

    def test_rejects_bad_events(self):
        self.mod.s3.objects["sdma", "p/Data/other.xxh128"] = b'{"source": "dexpi", "nodes": [], "edges": []}'
        for kw, msg in [({"inv": "a b", "key": "p/Data/plant.xxh128"}, "invocationId"),
                        ({"inv": "i", "key": "p/Data/plant.xxh128", "asset": "a/b"}, "assetId"),
                        ({"inv": "i", "key": "p/Data/other.xxh128"}, "Input should be 'pid' or 'scene'")]:
            with self.assertRaises(Exception) as e:
                self.run_it(**kw)
            self.assertIn(msg, str(e.exception))
        with self.assertRaises(ValueError) as e:
            self.mod.lambda_handler({"invocationId": "i", "assetId": "a", "s3Uri": "s3://other/x"}, None)
        self.assertIn("content bucket", str(e.exception))
        self.assertFalse([k for b, k in self.mod.s3.objects if k.startswith("sdma-pairs/")])


def load_sdma(name, env):
    """The SDMA stage handler (sdma.py) next to a Lambda's index.py, which it imports."""
    sys.path.insert(0, str(LAMBDA / name))
    try:
        with mock.patch.dict(os.environ, {"AWS_DEFAULT_REGION": "us-east-1", **env}):
            sys.modules.pop("index", None)
            index = importlib.import_module("index")
            spec = importlib.util.spec_from_file_location(f"sdma_{name}", LAMBDA / name / "sdma.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(LAMBDA / name))
        sys.modules.pop("index", None)
    return mod, index


class SdmaStages(unittest.TestCase):
    def test_render_pages_names_each_page_for_stage_2(self):
        mod, index = load_sdma("prepare_input", {"INPUT_BUCKET": "out", "OUTPUT_BUCKET": "out", "SOURCE_BUCKETS": '["sdma"]',
                                                 "DEFAULT_CONFIG": json.dumps(DEFAULTS),
                                                 "ALLOWED_MODEL_IDS": json.dumps(ALLOWED)})
        index.s3 = FakeS3()
        index.s3.objects["sdma", "p/Data/ab.xxh128"] = png_bytes()
        out = mod.lambda_handler({"runId": "inv-1", "assetId": "asset-1", "s3Uri": "s3://sdma/p/Data/ab.xxh128",
                                  "path": "dir/Area 1.png", "modelId": ALLOWED[1], "detect": "", "reviewModelId": ""},
                                 None)
        self.assertEqual(out, {"runId": "inv-1", "pages": 1, "pagesPrefix": "s3://out/inv-1/sdma/pages/"})
        page = index.s3.objects["out", "inv-1/sdma/pages/Area_1.page.png"]
        # stage 2 finds the run by the page's xxh128, the hash SDMA gives the ingested page
        entry = json.loads(index.s3.objects["out", f"sdma-pages/asset-1/{mod.xxhash.xxh128(page).hexdigest()}.json"])
        self.assertEqual(entry, {"runId": "inv-1"})
        manifest = json.loads(index.s3.objects["out", "inv-1/input.json"])
        self.assertEqual(manifest["config"]["modelId"], ALLOWED[1])
        with self.assertRaises(index.InputError):
            mod.lambda_handler({"runId": "bad id", "assetId": "asset-1", "s3Uri": "s3://sdma/x", "path": "a.png"}, None)

    def test_digitize_sheet_starts_the_agent_in_export_mode(self):
        mod, index = load_sdma("dispatch_sheet", {"AGENT_RUNTIME_ARN": "arn:aws:bedrock-agentcore:us-east-1:1:runtime/x",
                                                  "OUTPUT_BUCKET": "out"})
        mod.s3 = FakeS3()
        mod.s3.objects["out", f"sdma-pages/asset-1/{'a' * 32}.json"] = b'{"runId": "inv-1"}'
        mod.s3.objects["out", "inv-1/input.json"] = json.dumps({"config": DEFAULTS, "pages": [
            {"sheetId": "Area_1", "pageKey": "inv-1/pages/Area_1.png", "outputPrefix": "inv-1/sheets/Area_1/"}]}).encode()
        calls = []

        class Agent:
            def invoke_agent_runtime(self, **kw):
                calls.append(kw)
                return {"response": io.BytesIO(b'{"status": "accepted"}')}
        index.agentcore = Agent()
        ok = {"invocationId": "inv-2", "assetId": "asset-1", "hash": "a" * 32, "path": "x/Area_1.page.png"}
        out = mod.lambda_handler(ok, None)
        self.assertEqual(out["exportPrefix"], "s3://out/sdma-sheets/inv-2/")
        payload = json.loads(calls[0]["payload"])
        self.assertEqual((payload["pageKey"], payload["outputPrefix"], payload["export"]),
                         ("inv-1/pages/Area_1.png", "inv-1/sheets/Area_1/", {"prefix": "sdma-sheets/inv-2/", "name": "Area_1"}))
        for bad, msg in [({"hash": "b" * 32}, "not a page rendered by stage 1"), ({"hash": "xyz"}, "xxh128"),
                         ({"assetId": ""}, "assetId"), ({"path": "x/overlay.png"}, "rendered page"),
                         ({"path": "x/B.page.png"}, "no sheet")]:
            with self.assertRaises(ValueError) as e:
                mod.lambda_handler({**ok, **bad}, None)
            self.assertIn(msg, str(e.exception))

    def test_merge_plant_waits_for_every_sheet_then_merges(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from pidtwin.graph.build import build_graph
        mod, index = load_sdma("merge_sheets", {"OUTPUT_BUCKET": "out", "CONTENT_BUCKET": "sdma"})
        index.s3 = s3 = FakeS3()
        pages = [{"sheetId": s, "pageKey": f"r1/pages/{s}.png", "outputPrefix": f"r1/sheets/{s}/"} for s in ("a", "b")]
        s3.objects["out", "r1/input.json"] = json.dumps({"source": {"fileName": "Area 7.pdf"},
                                                         "config": {"modelId": ALLOWED[0]}, "pages": pages}).encode()
        result_a = {"status": "SUCCEEDED", "sheet_id": "a", "outputPrefix": "r1/sheets/a/", "usage": {}, "usd": 0.2}
        s3.objects["out", "r1/sheets/a/graph.json"] = build_graph(SHEET, sheet="a").model_dump_json().encode()
        s3.objects["out", "r1/sheets/a/result.json"] = json.dumps(result_a).encode()
        s3.objects["sdma", "p/Data/h1.xxh128"] = json.dumps(result_a).encode()
        event = {"s3Uri": "s3://sdma/p/Data/h1.xxh128"}

        out = mod.lambda_handler(event, None)  # sheet b not done yet
        self.assertEqual((out["status"], out["sheetsDone"], out["sheets"]), ("PENDING", 1, 2))
        self.assertEqual((out["reviewNeeded"], out["reviewReasons"]), (False, "none"))
        self.assertEqual(out["plantPrefix"], "s3://out/r1/")
        self.assertNotIn(("out", "r1/plant.graph.json"), s3.objects)
        self.assertNotIn(("out", "r1/review/Area_7.review.json"), s3.objects)

        s3.objects["out", "r1/sheets/b/result.json"] = json.dumps(
            {"status": "FAILED", "sheet_id": "b", "outputPrefix": "r1/sheets/b/", "error": "TimeoutError"}).encode()
        out = mod.lambda_handler(event, None)  # the last sheet's run merges
        self.assertEqual((out["status"], out["sheetsDone"]), ("PARTIAL", 2))
        self.assertTrue(out["reviewNeeded"])
        self.assertIn("1 sheet(s) failed: b", out["reviewReasons"])
        self.assertEqual(out["reviewPrefix"], "s3://out/r1/review/")
        # the alert connector starts when this file is attached
        review_file = json.loads(s3.objects["out", "r1/review/Area_7.review.json"])
        self.assertEqual(review_file["status"], "PARTIAL")
        self.assertIn("1 sheet(s) failed: b", review_file["reasons"])
        self.assertGreater(out["nodes"], 0)
        for name in ("plant.graph.json", "plant.dexpi.xml", "plant.issues.json", "summary.json"):
            self.assertIn(("out", f"r1/{name}"), s3.objects)
        with self.assertRaises(ValueError):
            mod.lambda_handler({"s3Uri": "s3://other/x"}, None)


SCAN_DEFAULTS = {"modelId": ALLOWED[0], "classify": True, "voxel": 0.01, "workers": 6, "plantGraph": "latest",
                 "photoFirst": {"enabled": False, "box": None, "boxModelId": ALLOWED[0], "tagSurvey": True,
                                "surveyModelId": ALLOWED[1], "surveyPanoramas": 15, "photoCheck": True}, "epsg": None,
                 "items": None}


class PrepareScan(unittest.TestCase):
    def setUp(self):
        self.mod = load("prepare_scan", {"INPUT_BUCKET": "in", "OUTPUT_BUCKET": "out",
                                         "SOURCE_BUCKETS": json.dumps(["in", "sdma"]),
                                         "DEFAULT_CONFIG": json.dumps(SCAN_DEFAULTS),
                                         "ALLOWED_MODEL_IDS": json.dumps(ALLOWED), "MAX_SCAN_MB": "1"})
        self.mod.s3.objects["in", "scans/area-7.laz"] = b"x" * 1000
        self.mod.s3.objects["in", "scans/area-7.dwg"] = b"x" * 1000
        self.mod.s3.objects["out", "run-1/plant.graph.json"] = b'{"nodes": []}'

    def run_it(self, **over):
        return self.mod.lambda_handler({"bucket": "in", "key": "scans/area-7.laz", "config": {},
                                        "executionName": "ex", **over}, None)

    def test_resolves_latest_plant_graph_and_writes_the_manifest(self):
        out = self.run_it()
        self.assertEqual(out["scan"], {"scanId": "area-7", "scanBucket": "in", "scanKey": "scans/area-7.laz",
                                       "fileName": "area-7.laz", "outputPrefix": "ex/scan/"})
        self.assertEqual(out["config"]["plantGraph"], "s3://out/run-1/plant.graph.json")
        self.assertEqual(out["source"]["bytes"], 1000)
        self.assertIn(("out", "ex/input.json"), self.mod.s3.objects)

    def test_sdma_content_is_named_by_file_name(self):
        self.mod.s3.objects["sdma", "p/Data/ab.xxh128"] = b"x" * 1000
        out = self.run_it(bucket="sdma", key="p/Data/ab.xxh128", fileName="Area 7.E57")
        self.assertEqual((out["scan"]["scanId"], out["scan"]["fileName"]), ("Area_7", "Area 7.E57"))
        with self.assertRaises(self.mod.InputError):
            self.run_it(bucket="sdma", key="p/Data/ab.xxh128")

    def test_plant_graph_by_execution_name_or_uri_or_none(self):
        self.assertEqual(self.run_it(config={"plantGraph": "run-1"})["config"]["plantGraph"],
                         "s3://out/run-1/plant.graph.json")
        self.assertEqual(self.run_it(config={"plantGraph": "s3://out/run-1/plant.graph.json"})["config"]["plantGraph"],
                         "s3://out/run-1/plant.graph.json")
        self.assertIsNone(self.run_it(config={"plantGraph": None})["config"]["plantGraph"])

    def test_bad_input_and_config_are_rejected(self):
        bad = [
            ({"key": "scans/area-7.dwg"}, "unsupported file type"),
            ({"bucket": "elsewhere"}, "input bucket"),
            ({"key": "scans/missing.laz"}, "not found"),
            ({"config": {"voxel": 5}}, "voxel"),
            ({"config": {"workers": 0}}, "workers"),
            ({"config": {"modelId": "us.example.unlisted"}}, "not allowed"),
            ({"config": {"plantGraph": "s3://other/plant.graph.json"}}, "output bucket"),
            ({"config": {"plantGraph": "nope"}}, "not found"),
            ({"config": {"epsg": "32615"}}, "epsg"),
            ({"config": {"epsg": True}}, "epsg"),
            ({"config": {"items": "photo"}}, "items"),
            ({"config": {"items": "model"}}, "scan.model.endpointName"),   # this deployment has no model
        ]
        for over, msg in bad:
            with self.subTest(over=over), self.assertRaises(self.mod.InputError) as cm:
                self.run_it(**over)
            self.assertIn(msg, str(cm.exception))

    def test_items_from_a_model_need_one_deployed(self):
        self.assertEqual(self.run_it(config={"items": "pipeline"})["config"]["items"], "pipeline")
        self.mod.MODEL_ENDPOINT = "seg"
        try:
            self.assertEqual(self.run_it(config={"items": "both"})["config"]["items"], "both")
        finally:
            self.mod.MODEL_ENDPOINT = ""

    def test_epsg_takes_a_code_or_null(self):
        self.assertEqual(self.run_it(config={"epsg": 32615})["config"]["epsg"], 32615)
        self.assertIsNone(self.run_it()["config"].get("epsg"))

    def test_photo_first_takes_its_box_per_run_over_the_defaults(self):
        out = self.run_it(config={"photoFirst": {"enabled": True, "box": [0, 0, 0, 5, 4, 3]}})
        pf = out["config"]["photoFirst"]
        self.assertEqual((pf["box"], pf["boxModelId"], pf["surveyPanoramas"]), ([0, 0, 0, 5, 4, 3], ALLOWED[0], 15))

    def test_bad_photo_first_config_is_rejected(self):
        on = {"enabled": True, "box": [0, 0, 0, 5, 4, 3]}
        bad = [
            ({"enabled": True}, "photoFirst.box"),                                  # no area given
            ({**on, "box": [0, 0, 0, 5, 4]}, "photoFirst.box"),
            ({**on, "box": [5, 0, 0, 0, 4, 3]}, "each max above its min"),
            ({**on, "boxModelId": "us.example.unlisted"}, "photoFirst.boxModelId"),
            ({**on, "surveyPanoramas": 0}, "surveyPanoramas"),
        ]
        for pf, msg in bad:
            with self.subTest(pf=pf), self.assertRaises(self.mod.InputError) as cm:
                self.run_it(config={"photoFirst": pf})
            self.assertIn(msg, str(cm.exception))
        self.run_it(config={"photoFirst": {"box": [0, 0]}})                        # off: not checked

    def test_oversized_scan_is_rejected(self):
        self.mod.s3.objects["in", "scans/big.laz"] = b"x" * (2 * 1024 * 1024)
        with self.assertRaises(self.mod.InputError) as cm:
            self.run_it(key="scans/big.laz")
        self.assertIn("the limit is", str(cm.exception))

    def test_imports_without_numpy(self):
        """The PrepareScan bundle has pidtwin but not the scan extra; importing numpy would fail the Lambda."""
        with mock.patch.dict(sys.modules, {"numpy": None, "scipy": None, "laspy": None}):
            for m in [m for m in sys.modules if m.startswith("pidtwin.scan")]:
                sys.modules.pop(m)
            load("prepare_scan", {"INPUT_BUCKET": "in", "OUTPUT_BUCKET": "out",
                                  "DEFAULT_CONFIG": json.dumps(SCAN_DEFAULTS), "ALLOWED_MODEL_IDS": "[]"})

    def test_no_plant_graph_anywhere_is_an_error_for_latest(self):
        del self.mod.s3.objects["out", "run-1/plant.graph.json"]
        with self.assertRaises(self.mod.InputError) as cm:
            self.run_it()
        self.assertIn("digitize the P&IDs first", str(cm.exception))


class DispatchScan(unittest.TestCase):
    def test_session_differs_per_retry_and_rejection_raises(self):
        mod = load("dispatch_scan", {"AGENT_RUNTIME_ARN": "arn:aws:bedrock-agentcore:us-east-1:1:runtime/r"})
        sessions, payloads, reply = [], [], {"status": "accepted"}

        class Agent:
            def invoke_agent_runtime(self, **kw):
                sessions.append(kw["runtimeSessionId"])
                payloads.append(kw["payload"])
                return {"response": io.BytesIO(json.dumps(reply).encode())}
        mod.agentcore = Agent()
        scan = {"scanId": "a", "scanBucket": "in", "scanKey": "scans/a.laz", "outputPrefix": "ex/scan/"}
        event = {"taskToken": "t", "execution": "ex", "bucket": "out", "scan": scan, "config": {}}
        mod.lambda_handler(event, None)
        mod.lambda_handler({**event, "retryCount": 1}, None)
        self.assertEqual(len(set(sessions)), 2)
        self.assertIsNone(json.loads(payloads[0])["fileName"])
        mod.lambda_handler({**event, "scan": {**scan, "fileName": "a.laz"}}, None)
        self.assertEqual(json.loads(payloads[-1])["fileName"], "a.laz")
        reply = {"status": "rejected"}
        with self.assertRaises(RuntimeError):
            mod.lambda_handler(event, None)


if __name__ == "__main__":
    unittest.main()


class SdmaOutputFilters(unittest.TestCase):
    """SDMA applies fileNameRegex from the start of the name (re.match), so each connector's output
    filters must pick exactly the files the workflow writes."""

    def filters(self, name):
        doc = json.loads((Path(__file__).resolve().parents[2] / "cdk" / "sdma" / f"{name}.template.json").read_text())
        out = []
        for t in doc["triggers"]:
            for step in t.get("steps") or [t]:
                block = step.get("output") or (step.get("deadlineJob") or {}).get("output") or {}
                for key in ("derivedFiles", "siblingDerivedFiles"):
                    out += [e["filter"]["fileNameRegex"] for e in block.get(key) or []]
        return out

    def picked(self, name, files):
        import re
        return {f for f in files if any(re.match(rx, f) for rx in self.filters(name))}

    def test_scan_connector_ingests_each_scan_output(self):
        wanted = {"scene.graph.json", "issues.json", "classify.json", "match.json", "review.html",
                  "photofirst.json", "tags.json", "findings.geojson", "area-7.classified.laz"}
        self.assertEqual(self.picked("scan", wanted | {"scene.points.npz", "boxes.json"}), wanted)

    def test_copc_connector_converts_only_the_classified_copy(self):
        doc = json.loads((Path(__file__).resolve().parents[2] / "cdk" / "sdma" / "copc.template.json").read_text())
        import re
        rx = doc["triggers"][0]["filter"]["fileNameRegex"]
        self.assertEqual({f for f in ("area-7.laz", "area-7.classified.laz", "area-7.classified.copc.laz")
                          if re.match(rx, f)}, {"area-7.classified.laz"})
        self.assertEqual(self.picked("copc", {"area-7.classified.copc.laz", "area-7.laz"}), {"area-7.classified.copc.laz"})
        # a classified copy uploaded by hand converts too; the scan connector leaves it alone
        upload = next(t for t in doc["triggers"] if t["resources"] == ["file"])
        self.assertTrue(re.match(upload["filter"]["fileNameRegex"], "skid.network.classified.laz"))
        scan = json.loads((Path(__file__).resolve().parents[2] / "cdk" / "sdma" / "scan.template.json").read_text())
        rx = scan["triggers"][0]["filter"]["fileNameRegex"]
        self.assertEqual({f for f in ("skid.e57", "a.laz", "skid.network.classified.laz") if re.match(rx, f)},
                         {"skid.e57", "a.laz"})

    def test_pair_connector_attaches_its_findings(self):
        self.assertLessEqual({"match.json", "review.html", "scan-match-ready.json", "findings.geojson"},
                             self.picked("pair", {"match.json", "review.html", "scan-match-ready.json", "findings.geojson"}))
