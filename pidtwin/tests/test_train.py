"""pidtwin.scan.train: weak labels, the training job's serving config, and the launch's source tarball."""
import importlib.util
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pidtwin.scan import serve
from pidtwin.scan.train import CLASSES, IGNORE, sm, weak



def fake_pointcept(path):
    """A GitHub-style Pointcept tarball, as in test_serve."""
    import io
    with tarfile.open(path, "w:gz") as tar:
        for name, body in {"Pointcept-abc/LICENSE": b"", "Pointcept-abc/pointcept/models/builder.py": b"",
                           "Pointcept-abc/pointcept/models/default.py": b"from peft import LoraConfig, get_peft_model\n",
                           "Pointcept-abc/libs/pointops/setup.py": b""}.items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))


def site():
    """A small plant: floor, a wall, two pipes, as a 3 cm Cloud with colour and normals."""
    from pidtwin.scan import geometry as geo
    from pidtwin.scan.cloud import Cloud, voxel_downsample
    m = geo.Model(0, 30_000)
    m.add("p1", (150, 150, 150), geo.cylinder, (0.5, 1, 1), (5.5, 1, 1), 0.0445)
    m.add("p2", (150, 150, 150), geo.cylinder, (0.5, 3, 1.5), (5.5, 3, 1.5), 0.0573)
    m.add("floor", (120, 120, 120), geo.rect, (3, 2, 0), (0, 0, 1), (0, 1, 0), 6.0, 4.0)
    m.add("wall", (200, 190, 180), geo.rect, (3, 4.2, 1.5), (0, -1, 0), (0, 0, 1), 6.0, 3.0)
    pts, nrm, rgb, _ = m.arrays()
    return voxel_downsample(Cloud(pts.astype(np.float32), rgb=rgb.astype(np.uint8), normal=nrm.astype(np.float32)), 0.03)


class Weak(unittest.TestCase):
    def test_geometric_labels_make_training_and_held_out_scenes(self):
        cloud = site()
        geo, _ = weak.geometric(cloud, tile=8.0, log=lambda *_: None)
        n = len(CLASSES)
        label = weak.combine(geo, np.zeros((len(geo), n), np.uint8), np.zeros((len(geo), n), np.uint8))
        found = {CLASSES[i] for i in np.unique(label) if i != IGNORE}
        self.assertLessEqual({"ground", "pipe"}, found)
        pipe = label == CLASSES.index("pipe")
        self.assertTrue(np.all(cloud.xyz[pipe, 2] > 0.5))                 # the pipes, not the floor
        with tempfile.TemporaryDirectory() as d:
            split = weak.scenes(cloud, label, Path(d) / "scenes", hold_out={"east": ((4.5, 0), (6, 5))}, tile=2.0,
                                 min_points=500)
            self.assertEqual(split["test"], ["east"])
            self.assertTrue(split["train"])
            for f in ("coord", "color", "normal", "segment"):
                self.assertTrue((Path(d) / "scenes" / "test" / "east" / f"{f}.npy").exists())
            train_xy = np.concatenate([np.load(Path(d) / "scenes" / s / t / "coord.npy")[:, :2]
                                       for s in ("train", "val") for t in split[s]])
            self.assertTrue(np.all(train_xy[:, 0] < 4.0))                # nothing from the held-out area (plus margin)

    def test_a_cloud_without_colour_or_normals_gets_them(self):
        from pidtwin.scan.cloud import Cloud
        c = Cloud(np.random.default_rng(0).uniform(0, 1, (4000, 3)).astype(np.float32))
        with tempfile.TemporaryDirectory() as d:
            weak.scenes(c, np.zeros(4000, np.int8), Path(d) / "scenes", tile=2.0, min_points=100)
            normal = np.load(Path(d) / "scenes" / "train" / "tile000" / "normal.npy")
            color = np.load(Path(d) / "scenes" / "train" / "tile000" / "color.npy")
        self.assertTrue(np.allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-3))
        self.assertTrue(np.all(color == 128))

    def test_detectors(self):
        self.assertIs(weak.load_detector("json:dumps"), json.dumps)
        with self.assertRaises(ValueError):
            weak.load_detector("my_detector")


class Job(unittest.TestCase):
    def job(self):
        spec = importlib.util.spec_from_file_location("job", Path(weak.__file__).with_name("job.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_the_jobs_model_json_packages_for_the_endpoint(self):
        job = self.job()
        cfg = job.serving_config()
        self.assertEqual(job.CLASSES, CLASSES)                            # job.py runs without pidtwin
        self.assertEqual(cfg["model"]["num_classes"], len(cfg["classes"]))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "model.json").write_text(json.dumps(cfg))
            (d / "model.pth").write_bytes(b"w")
            fake_pointcept(d / "pc.tar.gz")
            serve.package(d / "model.pth", d / "model.json", d / "model.tar.gz", pointcept_archive=d / "pc.tar.gz")

    def test_the_launch_ships_job_py_and_all_of_pointcept(self):
        with tempfile.TemporaryDirectory() as d:
            fake_pointcept(Path(d) / "pc.tar.gz")
            raw = sm._tar_source(Path(d) / "pc.tar.gz")
            (Path(d) / "src.tar.gz").write_bytes(raw)
            with tarfile.open(Path(d) / "src.tar.gz") as tar:
                names = set(tar.getnames())
        self.assertLessEqual({"job.py", "Pointcept/LICENSE", "Pointcept/libs/pointops/setup.py",
                              "compat/torch_scatter.py", "compat/torch_cluster.py"}, names)


if __name__ == "__main__":
    unittest.main()


class CopcJob(unittest.TestCase):
    """cdk/sdma/copc/template.yaml's HasCrs: standard library only, so the job's environment stays small."""

    def test_has_crs_reads_the_las_header(self):
        import ast
        import runpy
        import sys
        from unittest import mock
        import yaml
        import laspy
        from pidtwin.scan.cloud import write_las
        job = yaml.safe_load((Path(__file__).resolve().parents[2] / "cdk" / "sdma" / "copc" / "template.yaml").read_text())
        files = {f["name"]: f["data"] for f in job["steps"][0]["script"]["embeddedFiles"]}
        imported = {(n.module if isinstance(n, ast.ImportFrom) else a.name).split(".")[0]
                    for n in ast.walk(ast.parse(files["HasCrs"])) if isinstance(n, (ast.Import, ast.ImportFrom))
                    for a in n.names}
        self.assertLessEqual(imported, set(sys.stdlib_module_names))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "has_crs.py").write_text(files["HasCrs"])
            write_las(d / "plain.laz", np.random.default_rng(0).uniform(0, 1, (50, 3)))
            las = laspy.read(str(d / "plain.laz"))
            las.header.global_encoding.wkt = True
            las.vlrs.append(laspy.vlrs.known.WktCoordinateSystemVlr('PROJCS["x",AUTHORITY["EPSG","32615"]]'))
            las.write(str(d / "utm.laz"))
            def run(f):                                        # the script's exit status, run in-process
                with mock.patch.object(sys, "argv", [str(d / "has_crs.py"), str(d / f)]), self.assertRaises(SystemExit) as e:
                    runpy.run_path(str(d / "has_crs.py"), run_name="__main__")
                return e.exception.code
            self.assertEqual((run("utm.laz"), run("plain.laz")), (0, 1))
