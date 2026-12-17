"""pidtwin.scan.model: the bring-your-own point segmentation model contract, its items, and the async endpoint."""
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pidtwin.scan import model as M
from pidtwin.scan.cloud import Cloud

CLASSES = ["ground", "structure", "pipe", "valve", "instrument", "pump", "vessel"]


def body(label, classes=CLASSES):
    buf = io.BytesIO()
    np.savez(buf, label=np.asarray(label, np.int16), classes=np.array(classes))
    return buf.getvalue()


def blob(centre, n, spread, rng):
    return rng.normal(centre, spread, (n, 3))


class Contract(unittest.TestCase):
    def test_request_carries_normals_even_when_the_scan_has_none(self):
        rng = np.random.default_rng(0)
        c = Cloud(rng.uniform(0, 1, (500, 3)).astype(np.float32), rgb=np.full((500, 3), 7, np.uint8))
        z = np.load(io.BytesIO(M.request(c)))
        self.assertEqual(set(z.files), {"xyz", "normal", "rgb"})
        self.assertEqual(z["normal"].shape, (500, 3))

    def test_a_malformed_response_is_rejected(self):
        self.assertEqual(M.read_response(body([0, -1, 6]), 3)[1], CLASSES)
        for raw, n, msg in [(body([0, 1]), 3, "request had 3"), (body([0, 9, 1]), 3, "index into"),
                            (body([0, -2, 1]), 3, "index into")]:
            with self.assertRaises(ValueError) as e:
                M.read_response(raw, n)
            self.assertIn(msg, str(e.exception))


class Items(unittest.TestCase):
    def test_pieces_become_items_and_a_valves_two_pieces_merge(self):
        rng = np.random.default_rng(0)
        handwheel, body_ = blob([0, 0, 1.3], 60, 0.02, rng), blob([0, 0, 1.0], 80, 0.02, rng)   # 0.3 m apart
        pump = blob([3, 0, 0.4], 400, 0.08, rng)
        speck = blob([6, 0, 1], 20, 0.01, rng)                    # a valve-coloured speck on a fitting
        xyz = np.r_[handwheel, body_, pump, speck]
        label = np.r_[[3] * 140, [5] * 400, [3] * 20]
        found = M.items(xyz, label, CLASSES)
        self.assertEqual(sorted(i["class"] for i in found), ["pump", "valve"])
        valve = next(i for i in found if i["class"] == "valve")
        self.assertEqual(valve["points"], 140)                    # handwheel and body, one item
        self.assertEqual(len(valve["index"]), 140)

    def test_combine(self):
        model = [{"class": "pump", "position": [0, 0, 0]}, {"class": "valve", "position": [5, 0, 0]}]
        own = [{"class": "vessel", "position": [0.5, 0, 0], "panoramas": 3}, {"class": "valve", "position": [9, 0, 0]}]
        self.assertEqual(M.combine(own, model, "pipeline"), own)
        self.assertEqual(M.combine(own, model, "model"), model)
        both = M.combine(own, model, "both")                       # a pump confirmed by a vessel; the valve is not
        self.assertEqual([(i["class"], i["source"], i["panoramas"]) for i in both], [("pump", "model+pipeline", 3)])
        with self.assertRaises(ValueError):
            M.combine(own, model, "photo")

    def test_las_codes_extend_past_the_known_classes(self):
        self.assertEqual(M.las_codes(["ground", "pipe", "railing", "cable"]).tolist(), [2, 64, 71, 72])


class NotPipes(unittest.TestCase):
    def test_cylinders_the_model_calls_structure_are_dropped_with_their_loose_ends(self):
        from pidtwin.graph.schema import Edge, Graph, Node
        xyz = np.r_[np.c_[np.linspace(0, 1, 100), np.zeros(100), np.ones(100)],      # primitive 0: a pipe
                    np.c_[np.linspace(3, 4, 100), np.zeros(100), np.ones(100)]]     # primitive 1: a railing
        prim = np.r_[[0] * 100, [1] * 100]
        label = np.r_[[2] * 100, [1] * 90, [2] * 10]                                # pipe; structure (10% pipe)
        g = Graph(source="scene", nodes=[
            Node(id="P1", category="pipe", attrs={"primitive": 0, "ends": [[0, 0, 1], [1, 0, 1]]}),
            Node(id="P2", category="pipe", attrs={"primitive": 1, "ends": [[3, 0, 1], [4, 0, 1]]}),
            Node(id="X1", category="end", position=[4, 0, 1]), Node(id="X2", category="end", position=[0, 0, 1]),
            Node(id="V1", category="valve", position=[5, 0, 1])],
            edges=[Edge(src="P2", dst="X1"), Edge(src="P1", dst="X2")])
        dropped = M.drop_non_pipes(g, prim, xyz, label, CLASSES)
        self.assertEqual(dropped, [("P2", "structure")])
        self.assertEqual({n.id for n in g.nodes}, {"P1", "X2", "V1"})        # X1 went with P2; items stay
        self.assertEqual(M.drop_non_pipes(g, prim, xyz, label, ["ground", "vessel"]), [])   # no pipe class


class FakeS3:
    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, **_):
        self.objects[Bucket, Key] = Body

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise self.exceptions.NoSuchKey()
        return {"Body": io.BytesIO(self.objects[Bucket, Key])}


class FakeSageMaker:
    def __init__(self, s3, answer):
        self.s3, self.answer, self.calls = s3, answer, []

    def invoke_endpoint_async(self, **kw):
        self.calls.append(kw)
        n = len(np.load(io.BytesIO(self.s3.objects["io", kw["InputLocation"].split("/", 3)[3]]))["xyz"])
        if self.answer == "labels":
            self.s3.objects["io", "out/1.out"] = body(np.full(n, 2))
        elif self.answer == "failure":
            self.s3.objects["io", "out/1-error.out"] = b"CUDA out of memory"
        return {"OutputLocation": "s3://io/out/1.out", "FailureLocation": "s3://io/out/1-error.out"}


class Endpoint(unittest.TestCase):
    def endpoint(self, answer, timeout_s=5):
        s3 = FakeS3()
        return M.AsyncEndpoint("seg", "io", "model-io/inv-1/scan/", sagemaker=FakeSageMaker(s3, answer), s3=s3,
                               timeout_s=timeout_s, poll_s=0.01, logger=lambda *_: None)

    def cloud(self):
        return Cloud(np.random.default_rng(0).uniform(0, 1, (300, 3)).astype(np.float32))

    def test_labels_come_back_through_s3(self):
        ep = self.endpoint("labels")
        label, classes = ep(self.cloud())
        self.assertEqual((len(label), classes[2]), (300, "pipe"))
        self.assertEqual(ep.sm.calls[0]["InputLocation"], "s3://io/model-io/inv-1/scan/request.npz")
        self.assertEqual(ep.sm.calls[0]["EndpointName"], "seg")

    def test_a_failure_or_silence_is_an_error(self):
        with self.assertRaises(RuntimeError) as e:
            self.endpoint("failure")(self.cloud())
        self.assertIn("CUDA out of memory", str(e.exception))
        with self.assertRaises(TimeoutError):
            self.endpoint("nothing", timeout_s=0.05)(self.cloud())


class Job(unittest.TestCase):
    """The geometry path with a model: pipes from fitting, items from the model."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def scan(self):
        from pidtwin.scan import geometry as geo
        from pidtwin.scan.cloud import write_las
        from pidtwin.scan.synthetic import scan
        m = geo.Model(0, 20_000)
        m.add("p1", (150, 150, 150), geo.cylinder, (0, 0, 1), (3, 0, 1), 0.0445)
        m.add("tank", (90, 90, 200), geo.cylinder, (5, 0, 0), (5, 0, 2), 0.6)
        m.add("floor", (120, 120, 120), geo.rect, (2.5, 0.5, 0), (0, 0, 1), (0, 1, 0), 8.0, 4.0)
        pts, nrm, rgb, lab = m.arrays()
        s = scan(pts, nrm, rgb, lab, [(2.5, -2.0, 1.6)])
        path = Path(self.dir.name) / "scan.laz"
        write_las(path, s["xyz"], s["rgb"], s["intensity"])
        return path

    def test_model_items_replace_the_pipelines(self):
        from pidtwin.digitize.artifacts import LocalSink
        from pidtwin.scan.job import process_scan

        class Model:                                       # the tank's points are a vessel, the rest ground
            voxel, name = 0.03, "fake"

            def __call__(self, cloud):
                near = np.linalg.norm(cloud.xyz[:, :2] - [5, 0], axis=1) < 0.75
                return np.where(near & (cloud.xyz[:, 2] > 0.05), 6, 0), CLASSES

        out = Path(self.dir.name) / "out"
        r = process_scan(self.scan(), LocalSink(f"{out}/"), classify=False, model=Model(), logger=lambda *_: None)
        self.assertEqual((r["items"], r["model"]["items"]["vessel"]), ("model", 1))
        g = json.loads((out / "scene.graph.json").read_text())
        tank = [n for n in g["nodes"] if n.get("attrs", {}).get("source") == "model"]
        self.assertEqual([n["category"] for n in tank], ["equipment"])
        self.assertTrue((out / "scan.classified.laz").exists() and (out / "model.labels.npz").exists())
        import laspy
        codes = set(np.asarray(laspy.read(str(out / "scan.classified.laz")).classification).tolist())
        self.assertLessEqual({2, 67}, codes)                # ground and the vessel, in the model's classes

    def test_model_items_need_a_model(self):
        from pidtwin.digitize.artifacts import LocalSink
        from pidtwin.scan.job import process_scan
        for items in ("model", "both"):
            with self.assertRaises(ValueError):
                process_scan(self.scan(), LocalSink(f"{self.dir.name}/x/"), items=items, logger=lambda *_: None)


if __name__ == "__main__":
    unittest.main()


class Normals(unittest.TestCase):
    def test_canonical_normals_ignore_sign(self):
        rng = np.random.default_rng(0)
        n = rng.normal(size=(500, 3))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        self.assertTrue(np.allclose(M.canonical_normals(n), M.canonical_normals(-n)))
        c = M.canonical_normals(n)
        self.assertTrue(np.all((c[:, 2] >= 0) | (np.abs(c[:, 2]) <= 0.1)))
        self.assertTrue(np.allclose(np.abs(c), np.abs(n)))               # only signs change

    def test_the_handler_uses_the_same_rule(self):
        import importlib.util, sys, types
        from unittest import mock
        from pidtwin.scan import serve
        spec = importlib.util.spec_from_file_location("inference", Path(serve.__file__).with_name("inference.py"))
        mod = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"torch": types.ModuleType("torch")}):
            spec.loader.exec_module(mod)
        n = np.random.default_rng(1).normal(size=(200, 3))
        self.assertTrue(np.allclose(mod.canonical_normals(n), M.canonical_normals(n), atol=1e-6))
