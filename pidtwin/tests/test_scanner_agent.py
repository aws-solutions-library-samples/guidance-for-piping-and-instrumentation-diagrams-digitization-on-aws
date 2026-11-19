"""Scanner AgentCore entrypoint (cdk/scanner/main.py): task-token callbacks, with S3, Step Functions
and the segmenter replaced by fakes. Needs the test and scan extras:
pip install -e '.[test,scan]'

Run: python -m unittest discover tests
"""
import importlib.util
import json
import os
import unittest
from pathlib import Path
from unittest import mock

try:
    import laspy  # noqa: F401
    import numpy  # noqa: F401
except ImportError:  # pragma: no cover
    laspy = None

AGENT = Path(__file__).resolve().parents[2] / "cdk" / "scanner" / "main.py"
PAYLOAD = {"scanBucket": "in", "scanKey": "scans/area-7.laz", "outputBucket": "out",
           "outputPrefix": "ex/scan/", "scanId": "area-7",
           "config": {"modelId": "us.anthropic.claude-sonnet-5-5", "classify": True, "voxel": 0.01,
                      "workers": 4, "plantGraph": "s3://out/run-1/plant.graph.json"},
           "taskToken": "tok"}
PLANT = json.dumps({"source": "pid", "nodes": [{"id": "T-101", "category": "equipment"}], "edges": []})


def load(env=None):
    base = {"AWS_DEFAULT_REGION": "us-east-1", "OUTPUT_BUCKET": "out",
            "SOURCE_BUCKETS": json.dumps(["in", "sdma"]), "HEARTBEAT_SECONDS": "3600",
            "MAX_SCAN_MB": "2048", "MAX_SCAN_POINTS": "1000000",
            "ALLOWED_MODEL_IDS": json.dumps(["us.anthropic.claude-sonnet-5-5"])}
    with mock.patch.dict(os.environ, {**base, **(env or {})}):
        spec = importlib.util.spec_from_file_location("scanner_main", AGENT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    mod.s3 = mock.Mock()
    mod.s3.head_object.return_value = {"ContentLength": 50 * 1024 ** 2}
    mod.s3.get_object.return_value = {"Body": mock.Mock(read=lambda: PLANT.encode())}
    mod.s3.download_file.side_effect = lambda b, k, path: Path(path).write_bytes(b"not a real las")
    mod.sfn = mock.Mock()
    mod.point_count = mock.Mock(return_value=500_000)
    return mod


@unittest.skipIf(laspy is None, "needs pip install -e '.[test,scan]'")
class Callbacks(unittest.TestCase):
    def test_success_resumes_the_execution(self):
        mod = load()
        with mock.patch.object(mod, "process_scan", return_value={"counts": {}, "usd": 0.1}) as ps:
            mod._background(dict(PAYLOAD), mod.app.add_async_task("t"))
        kwargs = ps.call_args.kwargs
        self.assertEqual((kwargs["model_id"], kwargs["voxel"], kwargs["classify"], kwargs["workers"]),
                         ("us.anthropic.claude-sonnet-5-5", 0.01, True, 4))
        self.assertEqual(kwargs["plant_graph"].nodes[0].id, "T-101")
        out = json.loads(mod.sfn.send_task_success.call_args.kwargs["output"])
        self.assertEqual((out["status"], out["outputPrefix"], out["scanId"]),
                         ("SUCCEEDED", "ex/scan/", "area-7"))
        mod.sfn.send_task_failure.assert_not_called()

    def test_sdma_content_is_read_by_its_file_name(self):
        """SDMA's content store keys have no extension; the file name says what the cloud is."""
        mod = load()
        payload = {**PAYLOAD, "scanBucket": "sdma", "scanKey": "p/Data/ab.xxh128", "fileName": "Area 7.e57"}
        with mock.patch.object(mod, "process_scan", return_value={"match": {"matched": 12}}) as ps:
            mod._background(payload, mod.app.add_async_task("t"))
        self.assertEqual(ps.call_args.args[0].suffix, ".e57")
        out = json.loads(mod.sfn.send_task_success.call_args.kwargs["output"])
        self.assertEqual((out["matched"], out["plantGraph"]), (12, "s3://out/run-1/plant.graph.json"))

    def test_match_fields_are_set_without_a_plant_graph(self):
        """The SDMA connector maps matched and plantGraph, so they are never missing."""
        mod = load()
        payload = {**PAYLOAD, "config": {**PAYLOAD["config"], "plantGraph": None}}
        with mock.patch.object(mod, "process_scan", return_value={"match": None}):
            mod._background(payload, mod.app.add_async_task("t"))
        out = json.loads(mod.sfn.send_task_success.call_args.kwargs["output"])
        self.assertEqual((out["matched"], out["plantGraph"]), (0, "none"))

    def test_outputs_go_to_the_output_bucket_not_the_scan_bucket(self):
        mod = load()
        with mock.patch.object(mod, "process_scan", return_value={}) as ps:
            mod._background(dict(PAYLOAD), mod.app.add_async_task("t"))
        self.assertEqual(ps.call_args.args[1].bucket, "out")

    def test_no_plant_graph_means_no_matching(self):
        mod = load()
        payload = {**PAYLOAD, "config": {**PAYLOAD["config"], "plantGraph": None}}
        with mock.patch.object(mod, "process_scan", return_value={}) as ps:
            mod._background(payload, mod.app.add_async_task("t"))
        self.assertIsNone(ps.call_args.kwargs["plant_graph"])

    def test_failure_is_reported_with_the_exception_name(self):
        mod = load()
        with mock.patch.object(mod, "process_scan", side_effect=MemoryError("too many points")):
            mod._background(dict(PAYLOAD), mod.app.add_async_task("t"))
        kw = mod.sfn.send_task_failure.call_args.kwargs
        self.assertEqual((kw["taskToken"], kw["error"]), ("tok", "MemoryError"))

    def test_bad_input_fails_before_segmenting(self):
        cases = [
            ({"config": {**PAYLOAD["config"], "modelId": "us.example.unlisted"}}, "not in the allowed list"),
            ({"scanBucket": "someone-elses"}, "source buckets"),
            ({"outputBucket": "someone-elses"}, "output bucket"),
            ({"scanKey": "scans/area-7.dwg"}, "unsupported point cloud format"),
            ({"config": {**PAYLOAD["config"], "plantGraph": "s3://other/plant.graph.json"}}, "s3:// URI in out"),
        ]
        for change, msg in cases:
            mod = load()
            with self.subTest(change=change), mock.patch.object(mod, "process_scan") as ps:
                mod._background({**PAYLOAD, **change}, mod.app.add_async_task("t"))
                ps.assert_not_called()
            kw = mod.sfn.send_task_failure.call_args.kwargs
            self.assertEqual(kw["error"], "ValueError")
            self.assertIn(msg, kw["cause"])

    def test_too_many_points_is_refused(self):
        mod = load()
        mod.point_count = mock.Mock(return_value=50_000_000)
        with mock.patch.object(mod, "process_scan") as ps:
            mod._background(dict(PAYLOAD), mod.app.add_async_task("t"))
            ps.assert_not_called()
        self.assertIn("Split the scan by area", mod.sfn.send_task_failure.call_args.kwargs["cause"])

    def test_photo_first_on_e57_checks_its_area_not_the_whole_file(self):
        """A whole-site export holds far more points than one area; the job checks the area."""
        mod = load()
        mod.point_count = mock.Mock(return_value=100_000_000)
        pf = {"enabled": True, "box": [0, 0, 0, 5, 5, 3], "boxModelId": "us.anthropic.claude-sonnet-5-5",
              "surveyModelId": "us.anthropic.claude-sonnet-5-5"}
        payload = {**PAYLOAD, "scanKey": "scans/site.e57", "config": {**PAYLOAD["config"], "photoFirst": pf}}
        with mock.patch.object(mod, "process_scan", return_value={}) as ps:
            mod._background(payload, mod.app.add_async_task("t"))
        self.assertEqual(ps.call_args.kwargs["photo_first"], pf)
        self.assertEqual(ps.call_args.kwargs["max_points"], 1_000_000)
        mod.sfn.send_task_failure.assert_not_called()

    def test_photo_first_models_must_be_allowed(self):
        mod = load()
        pf = {"enabled": True, "box": [0, 0, 0, 5, 5, 3], "boxModelId": "us.example.unlisted"}
        payload = {**PAYLOAD, "scanKey": "scans/site.e57", "config": {**PAYLOAD["config"], "photoFirst": pf}}
        with mock.patch.object(mod, "process_scan") as ps:
            mod._background(payload, mod.app.add_async_task("t"))
            ps.assert_not_called()
        self.assertIn("photoFirst.boxModelId", mod.sfn.send_task_failure.call_args.kwargs["cause"])

    def test_oversized_file_is_refused(self):
        mod = load({"MAX_SCAN_MB": "10"})
        with mock.patch.object(mod, "process_scan") as ps:
            mod._background(dict(PAYLOAD), mod.app.add_async_task("t"))
            ps.assert_not_called()
        self.assertIn("the limit is", mod.sfn.send_task_failure.call_args.kwargs["cause"])

    def test_entrypoint_returns_at_once(self):
        mod = load()
        with mock.patch.object(mod.threading, "Thread") as thread:
            self.assertEqual(mod.invoke(dict(PAYLOAD))["status"], "accepted")
        thread.return_value.start.assert_called_once()


if __name__ == "__main__":
    unittest.main()
