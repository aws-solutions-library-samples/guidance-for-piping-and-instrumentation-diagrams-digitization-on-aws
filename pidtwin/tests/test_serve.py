"""pidtwin.scan.serve: packaging a model for the endpoint, and the handler's tiling (with the network stubbed)."""
import importlib.util
import io
import json
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from pidtwin.scan import serve


def fake_pointcept(path):
    """A GitHub-style tarball with the files package keeps and some it drops."""
    with tarfile.open(path, "w:gz") as tar:
        for name, body in {"Pointcept-abc/LICENSE": b"MIT", "Pointcept-abc/pointcept/models/builder.py": b"",
                           "Pointcept-abc/pointcept/models/__init__.py": b"from .octformer import *",
                           "Pointcept-abc/pointcept/models/default.py":
                               b"import torch\nfrom peft import LoraConfig, get_peft_model\nX = 1\n",
                           "Pointcept-abc/pointcept/models/point_transformer_v3/__init__.py": b"from .m3 import *",
                           "Pointcept-abc/libs/pointops/setup.py": b"", "Pointcept-abc/configs/x.py": b""}.items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))


class Package(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        fake_pointcept(self.dir / "pointcept.tar.gz")
        (self.dir / "model.pth").write_bytes(b"weights")

    def config(self, **cfg):
        p = self.dir / "model.json"
        p.write_text(json.dumps({"model": {"type": "DefaultSegmentorV2", "num_classes": 2}, "classes": ["ground", "pipe"],
                                 "grid": 0.03, **cfg}))
        return p

    def test_the_archive_holds_the_model_the_handler_and_trimmed_pointcept(self):
        out = serve.package(self.dir / "model.pth", self.config(), self.dir / "model.tar.gz",
                            pointcept_archive=self.dir / "pointcept.tar.gz")
        with tarfile.open(out) as tar:
            names = set(tar.getnames())
            init = tar.extractfile("code/Pointcept/pointcept/models/__init__.py").read().decode()
            default = tar.extractfile("code/Pointcept/pointcept/models/default.py").read().decode()
            reqs = tar.extractfile("code/requirements.txt").read().decode()
        self.assertLessEqual({"model.pth", "model.json", "config.yaml", "code/serve_app.py", "code/inference.py",
                              "code/requirements.txt", "code/torch_scatter.py", "code/torch_cluster.py",
                              "code/Pointcept/LICENSE", "code/Pointcept/pointcept/models/builder.py"}, names)
        self.assertFalse(any("libs/" in n or "configs/" in n for n in names))   # no native ops, no configs
        self.assertNotIn("octformer", init)
        self.assertNotIn("from peft import", default.split("def LoraConfig")[0])   # peft only inside LoRA
        self.assertIn("X = 1", default)
        self.assertNotIn("peft", reqs)
        self.assertNotIn("transformers", reqs)

    def test_a_config_must_name_its_classes_and_grid(self):
        with self.assertRaises(ValueError):
            serve.package(self.dir / "model.pth", self.config(classes=["ground", "pipe", "valve"]),
                          self.dir / "x.tar.gz", pointcept_archive=self.dir / "pointcept.tar.gz")
        bad = self.dir / "bad.json"
        bad.write_text(json.dumps({"model": {}}))
        with self.assertRaises(ValueError):
            serve.package(self.dir / "model.pth", bad, self.dir / "x.tar.gz", pointcept_archive=self.dir / "pointcept.tar.gz")


class Handler(unittest.TestCase):
    def load(self):
        spec = importlib.util.spec_from_file_location("inference", Path(serve.__file__).with_name("inference.py"))
        mod = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"torch": types.ModuleType("torch")}):
            spec.loader.exec_module(mod)
        return mod

    def test_every_point_is_labelled_once_by_its_own_tile(self):
        mod = self.load()
        seen = []

        def logits(m, xyz, rgb, normal):                  # class 1 where x > 15, else 0
            seen.append(len(xyz))
            return np.stack([xyz[:, 0] <= 15, xyz[:, 0] > 15], 1).astype(float)
        mod._logits = logits
        rng = np.random.default_rng(0)
        xyz = rng.uniform([0, 0, 0], [30, 5, 3], (4000, 3))
        body = io.BytesIO()
        np.savez(body, xyz=xyz.astype(np.float32), normal=np.tile([0, 0, 1.0], (4000, 1)).astype(np.float32))
        data = mod.input_fn(body.getvalue(), "application/x-npz")
        out = mod.predict_fn(data, {"cfg": {"classes": ["a", "b"], "grid": 0.03, "tile": 12.0, "margin": 1.0}})
        self.assertEqual(len(seen), 3)                     # 30 m in x: three 12 m tiles
        self.assertGreater(sum(seen), 4000)                # with their margins
        self.assertTrue(np.all(out["label"] == (xyz[:, 0] > 15)))
        z = np.load(io.BytesIO(mod.output_fn(out, "application/x-npz")))
        self.assertEqual((len(z["label"]), list(z["classes"])), (4000, ["a", "b"]))

    def test_a_request_without_normals_is_refused(self):
        mod = self.load()
        body = io.BytesIO()
        np.savez(body, xyz=np.zeros((3, 3), np.float32))
        with self.assertRaises(ValueError):
            mod.input_fn(body.getvalue(), "application/x-npz")


if __name__ == "__main__":
    unittest.main()


class Deploy(unittest.TestCase):
    """deploy against fake AWS clients: the async config, instance pools, and scaling to zero."""

    def session(self, reject_pools=False):
        calls = {}

        class ClientError(Exception):
            pass

        class Client:
            exceptions = types.SimpleNamespace(ClientError=ClientError)

            def __init__(self, svc):
                self.svc = svc

            def __getattr__(self, op):
                def call(*args, **kw):
                    calls.setdefault(op, []).append(kw or args)
                    if op == "describe_stacks":
                        return {"Stacks": [{"Outputs": [{"OutputKey": "ScanModelRoleArn", "OutputValue": "arn:role"},
                                                        {"OutputKey": "ScanModelIoUri", "OutputValue": "s3://out/model-io/"}]}]}
                    if op == "describe_endpoint":
                        raise ClientError("not found")
                    if op == "create_endpoint_config" and reject_pools and "InstancePools" in kw["ProductionVariants"][0]:
                        raise ClientError("ValidationException: InstancePools is not supported")
                    if op == "put_scaling_policy":
                        return {"PolicyARN": "arn:policy"}
                    if op == "get_waiter":
                        return types.SimpleNamespace(wait=lambda **_: None)
                    return {}
                return call

        s = types.SimpleNamespace(region_name="us-east-1", client=lambda svc: Client(svc))
        return s, calls

    def test_instance_pools_in_priority_order_with_scaling_to_zero(self):
        s, calls = self.session()
        serve.deploy("model.tar.gz", "seg", tags={"auto-delete": "no"}, session=s)
        for op in ("create_model", "create_endpoint_config", "create_endpoint"):
            self.assertEqual(calls[op][0]["Tags"], [{"Key": "auto-delete", "Value": "no"}], op)
        variant = calls["create_endpoint_config"][0]["ProductionVariants"][0]
        self.assertEqual([(p["InstanceType"], p["Priority"]) for p in variant["InstancePools"]],
                         [("ml.g5.xlarge", 1), ("ml.g6.xlarge", 2)])
        self.assertNotIn("InstanceType", variant)
        self.assertEqual(variant["InferenceAmiVersion"], serve.INFERENCE_AMI)          # CUDA 13 needs its driver
        container = calls["create_model"][0]["PrimaryContainer"]
        self.assertIn("/ray:serve-ml-sagemaker-cuda", container["Image"])
        self.assertEqual(container["Environment"]["RAYSERVE_BACKEND_TIMEOUT"], "3600")
        async_cfg = calls["create_endpoint_config"][0]["AsyncInferenceConfig"]["OutputConfig"]
        self.assertEqual(async_cfg["S3OutputPath"], "s3://out/model-io/out/")
        self.assertEqual(calls["register_scalable_target"][0]["MinCapacity"], 0)
        self.assertTrue(calls["upload_file"])

    def test_one_type_without_pools_and_a_fallback_where_pools_are_refused(self):
        s, calls = self.session()
        serve.deploy("model.tar.gz", "seg", instance="ml.g6.xlarge", session=s)
        self.assertEqual(calls["create_endpoint_config"][0]["ProductionVariants"][0]["InstanceType"], "ml.g6.xlarge")
        s, calls = self.session(reject_pools=True)
        serve.deploy("model.tar.gz", "seg", session=s)
        self.assertEqual(calls["create_endpoint_config"][-1]["ProductionVariants"][0]["InstanceType"], "ml.g5.xlarge")


class RayApp(unittest.TestCase):
    """serve_app.py as a Ray replica runs it: from an extracted model.tar.gz, in a fresh process state."""

    def test_the_replica_loads_inference_and_finds_pointcept(self):
        d = Path(tempfile.mkdtemp())
        fake_pointcept(d / "pointcept.tar.gz")
        (d / "model.pth").write_bytes(b"weights")
        cfg = d / "model.json"
        cfg.write_text(json.dumps({"model": {"type": "DefaultSegmentorV2", "num_classes": 2},
                                   "classes": ["ground", "pipe"], "grid": 0.03}))
        serve.package(d / "model.pth", cfg, d / "model.tar.gz", pointcept_archive=d / "pointcept.tar.gz")
        model_dir = d / "model"
        with tarfile.open(d / "model.tar.gz") as tar:
            tar.extractall(model_dir, filter="data")
        ray, ray_serve = types.ModuleType("ray"), types.ModuleType("ray.serve")
        ray_serve.deployment = lambda **_: (lambda cls: types.SimpleNamespace(cls=cls, bind=lambda: cls))
        ray.serve = ray_serve
        starlette = {n: types.ModuleType(n) for n in ("starlette", "starlette.requests", "starlette.responses")}
        starlette["starlette.requests"].Request = object
        starlette["starlette.responses"].PlainTextResponse = starlette["starlette.responses"].Response = object
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        saved = list(sys.path)
        try:
            with mock.patch.dict(sys.modules, {"ray": ray, "ray.serve": ray_serve, "torch": torch, **starlette}), \
                    mock.patch.dict("os.environ", {"SM_MODEL_DIR": str(model_dir)}):
                spec = importlib.util.spec_from_file_location("serve_app_test", model_dir / "code" / "serve_app.py")
                app = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(app)
                inference = app._inference()
                self.assertTrue(callable(inference.predict_fn))
                found = importlib.util.find_spec("pointcept")
                self.assertTrue(str(model_dir / "code" / "Pointcept") in str(found.submodule_search_locations))
                self.assertIsNotNone(importlib.util.find_spec("torch_scatter"))             # code/ stand-in
        finally:
            sys.path[:] = saved
            for name in [n for n in sys.modules if n == "pointcept" or n.startswith("pointcept.")]:
                del sys.modules[name]
