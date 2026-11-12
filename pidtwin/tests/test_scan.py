"""Point cloud side: primitives, scan simulation, cloud I/O and the synthetic plant. Needs '.[scan]'."""
import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import laspy  # noqa: F401
except ImportError:  # pragma: no cover
    np = None

if np is not None:
    from pidtwin.graph.validate import validate
    from pidtwin.scan import geometry as geo
    from pidtwin.scan.cloud import read_cloud, voxel_downsample, write_las
    from pidtwin.scan.render import render
    from pidtwin.scan.synthetic import STATION_HEIGHT, STATIONS, build_plant, scan


@unittest.skipIf(np is None, "needs pip install -e '.[scan]'")
class Geometry(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_cylinder_points_lie_on_the_surface(self):
        p, n = geo.cylinder(self.rng, 20_000, (0, 0, 0), (2, 1, 0), 0.05)
        axis = geo.unit((2, 1, 0))
        radial = p - np.outer(p @ axis, axis)
        self.assertTrue(np.allclose(np.linalg.norm(radial, axis=1), 0.05))
        self.assertTrue(np.allclose((radial / 0.05 * n).sum(1), 1))
        self.assertAlmostEqual(len(p) / (2 * np.pi * 0.05 * np.sqrt(5) * 20_000), 1, delta=0.05)

    def test_bend_joins_its_legs(self):
        # 90 degree bend from +x to +z, centre at (0, 0, R): starts at origin, ends at (R, 0, R)
        R, r = 0.3, 0.05
        p, _ = geo.torus(self.rng, 50_000, (0, 0, R), (0, 0, -1), (1, 0, 0), R, r, np.pi / 2)
        ring = p - np.array([0, 0, R])
        ring[:, 1] = 0
        circle = ring / np.linalg.norm(ring, axis=1, keepdims=True) * R
        self.assertTrue(np.allclose(np.linalg.norm(p - np.array([0, 0, R]) - circle, axis=1), r))
        self.assertTrue((p[:, 0] > -r - 1e-9).all() and (p[:, 2] < R + r + 1e-9).all())


@unittest.skipIf(np is None, "needs pip install -e '.[scan]'")
class Scan(unittest.TestCase):
    def test_occluded_points_are_not_returned(self):
        rng = np.random.default_rng(0)
        wall, wn, _, _ = geo.rect(rng, 40_000, (2, 0, 0), (-1, 0, 0), (0, 0, 1), 1.0, 1.0)
        back, bn, _, _ = geo.rect(rng, 40_000, (4, 0, 0), (-1, 0, 0), (0, 0, 1), 3.0, 3.0)
        pts, nrm = np.vstack([wall, back]), np.vstack([wn, bn])
        lab = np.r_[np.ones(len(wall), int), np.full(len(back), 2)]
        s = scan(pts, nrm, np.full((len(pts), 3), 128, np.uint8), lab, [(0, 0, 0)])
        behind = s["labels"] == 2
        self.assertGreater((s["labels"] == 1).sum(), 1000)
        # the wall's shadow on the back plane (|y|, |z| < 1 there) is empty, the rest is seen
        yz = np.abs(s["xyz"][behind][:, 1:])
        self.assertEqual(((yz[:, 0] < 0.9) & (yz[:, 1] < 0.9)).sum(), 0)
        self.assertGreater(behind.sum(), 1000)

    def test_back_faces_are_not_returned(self):
        rng = np.random.default_rng(0)
        p, n, _, _ = geo.rect(rng, 40_000, (2, 0, 0), (1, 0, 0), (0, 0, 1), 1.0, 1.0)
        s = scan(p, n, np.zeros((len(p), 3), np.uint8), np.zeros(len(p), int), [(0, 0, 0)])
        self.assertEqual(len(s["xyz"]), 0)


@unittest.skipIf(np is None, "needs pip install -e '.[scan]'")
class Cloud(unittest.TestCase):
    def test_las_round_trip(self):
        rng = np.random.default_rng(0)
        xyz = rng.random((500, 3)) * 10
        rgb = rng.integers(0, 256, (500, 3)).astype(np.uint8)
        with tempfile.TemporaryDirectory() as d:
            write_las(Path(d) / "c.laz", xyz, rgb, np.full(500, 0.5))
            c = read_cloud(Path(d) / "c.laz")
        self.assertTrue(np.allclose(c["xyz"], xyz, atol=0.001))
        self.assertTrue((c["rgb"] == rgb).all())
        self.assertTrue(np.allclose(c["intensity"], 0.5, atol=1e-4))

    def test_ply_ascii_and_binary(self):
        xyz = np.array([[0, 0, 0], [1, 2, 3.5]], np.float32)
        head = "ply\nformat {}\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\n" \
               "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "a.ply"
            a.write_text(head.format("ascii 1.0") + "0 0 0 10 20 30\n1 2 3.5 40 50 60\n")
            b = Path(d) / "b.ply"
            rec = np.zeros(2, [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
            rec["x"], rec["y"], rec["z"] = xyz.T
            rec["r"], rec["g"], rec["b"] = [10, 40], [20, 50], [30, 60]
            b.write_bytes(head.format("binary_little_endian 1.0").encode() + rec.tobytes())
            for f in (a, b):
                c = read_cloud(f)
                self.assertTrue(np.allclose(c["xyz"], xyz))
                self.assertEqual(c["rgb"].tolist(), [[10, 20, 30], [40, 50, 60]])

    def test_voxel_downsample_keeps_one_point_per_voxel(self):
        xyz = np.array([[0.001, 0, 0], [0.002, 0, 0], [0.5, 0, 0]])
        self.assertEqual(voxel_downsample(xyz, 0.01).tolist(), [0, 2])

    def test_render_draws_the_nearest_point(self):
        xyz = np.array([[0, 0, 0], [0, -1, 0], [1, 0, 1]], float)
        rgb = np.array([[255, 0, 0], [0, 0, 255], [0, 255, 0]], np.uint8)
        img, _ = render(xyz, rgb, "front", px_per_m=10, splat=1)
        self.assertEqual(img.getpixel((1, img.height - 2)), (0, 0, 255))


@unittest.skipIf(np is None, "needs pip install -e '.[scan]'")
class SyntheticPlant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = build_plant(density=3_000)
        cls.graph, cls.rename = cls.plant.graph()

    def test_scene_graph_follows_the_convention(self):
        issues = [i for i in validate(self.graph) if i.level != "info"]
        self.assertEqual(issues, [])
        self.assertEqual(self.graph.source, "scene")

    def test_every_item_has_geometry_and_a_position(self):
        _, _, _, lab = self.plant.m.arrays()
        for nid, n in self.plant.nodes.items():
            if n["category"] != "end":
                k = self.plant.m.label_index[nid]
                self.assertGreater((lab == k).sum(), 0, nid)
        self.assertTrue(all(n.position for n in self.graph.nodes if n.category != "end"))

    def test_physical_items_of_the_sample_sheet_are_present(self):
        truth = json.loads((Path(__file__).parents[2] / "samples" / "synthetic_pid_1001.truth.json").read_text())
        physical = set(truth["equipment"] + truth["valves"] + truth["instruments"]) - {"LIC-101", "FIC-101", "TIC-101"}
        self.assertEqual({n.tag for n in self.graph.nodes if n.tag}, physical)

    def test_scan_sees_most_items_from_the_stations(self):
        pts, nrm, rgb, lab = self.plant.m.arrays()
        s = scan(pts, nrm, rgb, lab, [(x, y, STATION_HEIGHT) for x, y in STATIONS])
        seen = {self.plant.m.labels[i] for i in np.unique(s["labels"])}
        tagged = {x for x, n in self.plant.nodes.items() if n.get("tag")}
        self.assertEqual(tagged - seen, set())


if __name__ == "__main__":
    unittest.main()
