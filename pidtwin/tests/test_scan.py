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
    from pidtwin.graph.schema import Graph
    from pidtwin.graph.validate import validate
    from pidtwin.scan import geometry as geo
    from pidtwin.scan.cloud import read_cloud, voxel_indices, write_las
    from pidtwin.scan.render import render
    from pidtwin.scan.classify import classify, parse_json, render_views
    from pidtwin.scan.evaluate import evaluate
    from pidtwin.scan.segment import centre_line, find_floor, local_geometry, segment
    from pidtwin.scan.sizes import nominal_size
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
        self.assertEqual(voxel_indices(xyz, 0.01).tolist(), [0, 2])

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


@unittest.skipIf(np is None, "needs pip install -e '.[scan]'")
class SegmentParts(unittest.TestCase):
    def test_nominal_size_snaps_to_standard_pipe(self):
        self.assertEqual(nominal_size(0.0445), '3"')
        self.assertEqual(nominal_size(0.0572), '4"')
        self.assertIsNone(nominal_size(0.5))

    def test_floor_plane(self):
        rng = np.random.default_rng(0)
        floor = np.c_[rng.random((5000, 2)) * 10, rng.normal(0.3, 0.002, 5000)]
        stuff = rng.random((2000, 3)) * [10, 10, 3] + [0, 0, 0.4]
        n, d = find_floor(np.vstack([floor, stuff]), 0.02, rng)
        self.assertGreater(n[2], 0.999)
        self.assertAlmostEqual(d, 0.3, delta=0.005)

    def test_local_fit_finds_pipe_radius_and_axis(self):
        from scipy.spatial import cKDTree
        rng = np.random.default_rng(0)
        p, _ = geo.cylinder(rng, 60_000, (0, 0, 0), (1, 0, 0), 0.0445)
        p = p[p[:, 1] < 0.02]  # one side, as a scanner sees it
        p += rng.normal(0, 0.0015, p.shape)
        p = p[voxel_indices(p, 0.01)]
        from pidtwin.scan.segment import DEFAULTS
        g = local_geometry(p, cKDTree(p), DEFAULTS)
        mid = np.abs(p[:, 0] - 0.5) < 0.3
        self.assertAlmostEqual(float(np.median(g["radius"][mid])), 0.0445, delta=0.006)
        self.assertGreater(float(np.median(np.abs(g["axis"][mid][:, 0]))), 0.95)

    def test_centre_line_follows_a_bend(self):
        rng = np.random.default_rng(0)
        leg1 = np.c_[np.linspace(0, 1, 200), np.zeros(200), np.zeros(200)]
        a = np.linspace(0, np.pi / 2, 60)
        bend = np.c_[1 + 0.15 * np.sin(a), np.zeros(60), 0.15 - 0.15 * np.cos(a)]
        leg2 = np.c_[np.full(200, 1.15), np.zeros(200), np.linspace(0.15, 1.15, 200)]
        poly = centre_line(np.vstack([leg1, bend, leg2]) + rng.normal(0, 0.003, (460, 3)), 0.04)
        self.assertAlmostEqual(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum(), 2.24, delta=0.05)
        ends = sorted([poly[0], poly[-1]], key=lambda p: p[0])
        self.assertTrue(np.allclose(ends, [(0, 0, 0), (1.15, 0, 1.15)], atol=0.03), ends)


@unittest.skipIf(np is None, "needs pip install -e '.[scan]'")
class SegmentSyntheticScan(unittest.TestCase):
    """End to end on the synthetic scan of the sample plant (about 30 s)."""

    @classmethod
    def setUpClass(cls):
        plant = build_plant()
        pts, nrm, rgb, lab = plant.m.arrays()
        s = scan(pts, nrm, rgb, lab, [(x, y, STATION_HEIGHT) for x, y in STATIONS])
        cls.graph, info = segment(s["xyz"])
        g, rename = plant.graph()
        cls.truth = {"map": {rename[x]: x for x, n in plant.nodes.items() if n.get("tag")}, "hidden": [],
                     "extra": [rename[x] for x, n in plant.nodes.items() if n["category"] == "fitting"],
                     "graph": json.loads(g.model_dump_json(exclude_none=True))}
        names = np.array([rename.get(x, x) for x in plant.m.labels])
        cls.ev = evaluate(cls.graph, info["labels"], names[s["labels"][info["index"]]], cls.truth)

    def test_components_found_with_the_right_category(self):
        s = self.ev["summary"]
        self.assertGreaterEqual(s["category_ok"], s["components"] - 3, self.ev["rows"])
        self.assertLessEqual(s["spurious"], 1, self.ev["spurious"])

    def test_graph_follows_the_convention(self):
        self.assertEqual([i for i in validate(self.graph) if i.level != "info"], [])

    def test_matches_the_digitized_sheet(self):
        from pidtwin.graph.build import build_graph
        from pidtwin.match.matcher import evaluate as match_eval, match
        sheet = json.loads((Path(__file__).parent / "data" / "synthetic.sonnet.digitized.json").read_text())
        pid = build_graph(sheet)
        tags = {t: n["tag"] for t, n in ((n["id"], n) for n in self.truth["graph"]["nodes"]) if n.get("tag")}
        g = self.graph.model_copy(deep=True)
        ident = {p: tags.get(self.truth_id(p)) for p in g.by_id()}
        for n in g.nodes:  # the two stencilled vessel tags, as tag reading would give them
            if ident.get(n.id) in ("T-101", "V-101") and n.category == "equipment":
                n.tag = ident[n.id]
        ev = match_eval(match(g, pid), self.ev["match_truth"])
        # PT-101 and LG-101 both hang off V-101 by tubing: topology alone can swap them until
        # classification tells a transmitter from a gauge
        self.assertGreaterEqual(ev["precision"], 0.9, ev)
        self.assertGreaterEqual(ev["recall"], 0.8, ev)

    def truth_id(self, pid):
        inv = {r["found"]: r["truth"] for r in self.ev["rows"] if r["found"]}
        return inv.get(pid)


@unittest.skipIf(np is None, "needs pip install -e '.[scan]'")
class Classify(unittest.TestCase):
    def test_parse_json_extracts_json_from_prose(self):
        self.assertEqual(parse_json('ignore this {"type": "gate valve"} and more'),
                         {"type": "gate valve"})
        self.assertIsNone(parse_json("no json here"))

    def test_render_views_returns_three_images(self):
        rng = np.random.default_rng(0)
        P = np.r_[rng.random((500, 3)), [[0.5, 0.5, 0.5]] + rng.normal(0, 0.03, (200, 3))]
        rgb = np.full((len(P), 3), 150, np.uint8)
        keep = np.r_[np.zeros(500, bool), np.ones(200, bool)]
        views = render_views(P, rgb, keep, pad=0.3)
        self.assertEqual(len(views), 3)
        self.assertTrue(all(v.size[0] > 10 and v.size[1] > 10 for v in views))

    def test_classify_updates_node_fields(self):
        """classify() calls Bedrock Converse; here we mock it and check the nodes get updated."""
        from unittest.mock import patch, MagicMock
        from pidtwin.graph.schema import Graph, Node
        g = Graph(source="scene", nodes=[
            Node(id="V1", category="valve", position=[0, 0, 0]),
            Node(id="E1", category="equipment", position=[5, 0, 0]),
        ])
        rng = np.random.default_rng(0)
        P = np.r_[rng.normal([0, 0, 0], 0.1, (200, 3)), rng.normal([5, 0, 0], 0.5, (300, 3))]
        rgb = np.full((len(P), 3), 150, np.uint8)
        labels = np.array(["V1"] * 200 + ["E1"] * 300)
        replies = iter([
            '{"type": "gate valve", "dexpi_class": "GateValve", "tag": "HV-101"}',
            '{"type": "storage tank", "dexpi_class": "Tank", "tag": null}',
        ])
        mock_brt = MagicMock()
        mock_brt.converse = MagicMock(side_effect=lambda **kw: {
            "output": {"message": {"content": [{"text": next(replies)}]}},
            "usage": {"inputTokens": 100, "outputTokens": 20}})
        with patch("pidtwin.scan.classify.get_client", return_value=mock_brt):
            classify(g, labels, P, rgb, model_id="x", workers=1, logger=lambda *_: None)
        by = g.by_id()
        self.assertEqual(by["V1"].dexpi_class, "GateValve")
        self.assertEqual(by["V1"].tag, "HV-101")
        self.assertEqual(by["E1"].dexpi_class, "Tank")


@unittest.skipIf(np is None, "needs pip install -e '.[scan]'")
class Job(unittest.TestCase):
    """process_scan() wiring: artifacts written, summary shape, match only with a plant graph."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def _cloud(self, plant=True):
        """A scan of the sample plant, or (plant=False) of two bare pipes: fast, nothing to match."""
        from pidtwin.scan.cloud import write_las
        if plant:
            m = build_plant(density=3_000).m
            pts, nrm, rgb, lab = m.arrays()
            stations = [(x, y, STATION_HEIGHT) for x, y in STATIONS]
        else:
            m = geo.Model(0, 20_000)
            m.add("p1", (150, 150, 150), geo.cylinder, (0, 0, 1), (3, 0, 1), 0.0445)
            m.add("p2", (150, 150, 150), geo.cylinder, (0, 1, 1), (3, 1, 1), 0.0445)
            m.add("floor", (120, 120, 120), geo.rect, (1.5, 0.5, 0), (0, 0, 1), (0, 1, 0), 6.0, 4.0)
            pts, nrm, rgb, lab = m.arrays()
            stations = [(1.5, -2.0, 1.6)]
        s = scan(pts, nrm, rgb, lab, stations)
        path = Path(self.dir.name) / "scan.laz"
        write_las(path, s["xyz"], s["rgb"], s["intensity"])
        return path

    def run_job(self, cloud, plant_graph=None):
        from pidtwin.digitize.artifacts import LocalSink
        from pidtwin.scan.job import process_scan
        out = Path(self.dir.name) / "out"
        summary = process_scan(cloud, LocalSink(f"{out}/"), model_id=None, plant_graph=plant_graph,
                               classify=False, logger=lambda *_: None)
        return summary, out

    def test_segment_only_writes_the_scene_graph_and_points(self):
        summary, out = self.run_job(self._cloud(plant=False))
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["findings.geojson", "issues.json", "scan.classified.laz", "scene.graph.json", "scene.points.npz"])
        self.assertIsNone(summary["match"])
        # the test cloud declares no coordinate system and the run names none: findings without a crs
        self.assertIsNone(summary["epsg"])
        self.assertNotIn("crs", json.loads((out / "findings.geojson").read_text()))
        # the classified copy: every point of the scan; this bare scene has no items, so all unclassified
        import laspy
        from pidtwin.scan.findings import UNCLASSIFIED
        las = laspy.read(str(out / "scan.classified.laz"))
        self.assertEqual(len(las.points), summary["points"])
        self.assertEqual(set(np.asarray(las.classification).tolist()), {UNCLASSIFIED})
        self.assertEqual((summary["usd"], summary["model_id"]), (0.0, None))
        self.assertGreater(summary["points"], summary["working_points"])  # downsampled
        info = np.load(out / "scene.points.npz", allow_pickle=True)
        ids = {n.id for n in Graph.load(out / "scene.graph.json").nodes}
        self.assertTrue(set(info["labels"]) - {""} <= ids)

    def test_photo_first_on_a_file_without_photos_runs_the_geometry_path(self):
        from pidtwin.digitize.artifacts import LocalSink
        from pidtwin.scan.job import process_scan
        out = Path(self.dir.name) / "out"
        summary = process_scan(self._cloud(plant=False), LocalSink(f"{out}/"), classify=False,
                               photo_first={"enabled": True, "box": [0, 0, 0, 3, 1, 2]}, logger=lambda *_: None)
        self.assertEqual(summary["path"], "geometry")
        self.assertIn("needs an E57 file", summary["note"])
        self.assertIn("scene.graph.json", {p.name for p in out.iterdir()})

    def test_too_many_points_is_refused_before_reading(self):
        from pidtwin.digitize.artifacts import LocalSink
        from pidtwin.scan.job import process_scan
        with self.assertRaises(ValueError) as cm:
            process_scan(self._cloud(plant=False), LocalSink(f"{self.dir.name}/out/"), classify=False,
                         max_points=1000, logger=lambda *_: None)
        self.assertIn("points to read; this session handles about 4,000", str(cm.exception))

    def test_the_limit_counts_working_points_not_raw_points(self):
        """A dense scan with more raw points than the limit runs if its thinned cloud fits."""
        from pidtwin.digitize.artifacts import LocalSink
        from pidtwin.scan.cloud import read_cloud, voxel_indices
        from pidtwin.scan.job import process_scan
        path = self._cloud(plant=False)
        xyz = read_cloud(path)["xyz"]
        raw, working = len(xyz), len(voxel_indices(xyz, 0.01))
        self.assertLess(working, raw)
        limit = (working + raw) // 2                  # under raw, over working
        summary = process_scan(path, LocalSink(f"{self.dir.name}/ok/"), classify=False, max_points=limit,
                               logger=lambda *_: None)
        self.assertEqual(summary["points"], raw)
        with self.assertRaises(ValueError) as cm:      # under working, raw still within 4x
            process_scan(path, LocalSink(f"{self.dir.name}/no/"), classify=False,
                         max_points=max(working - 1, raw // 4 + 1), logger=lambda *_: None)
        self.assertIn("after thinning to the working voxel", str(cm.exception))

    def test_photo_first_fits_the_area_and_hands_it_to_the_photo_step(self):
        """The photo step itself (boxes, tags) needs real panoramas and Bedrock; here it is stubbed."""
        try:
            import pye57  # noqa: F401
        except ImportError:
            self.skipTest("writing a test E57 needs pye57")
        from unittest import mock
        from pidtwin.digitize.artifacts import LocalSink
        from pidtwin.scan import job
        from pidtwin.scan.cloud import Cloud
        from pidtwin.scan.e57 import write_e57
        m = geo.Model(0, 40_000)
        m.add("p1", (150, 150, 150), geo.cylinder, (0, 0, 1), (4, 0, 1), 0.0445)
        m.add("far", (150, 150, 150), geo.cylinder, (0, 30, 1), (4, 30, 1), 0.0445)    # outside the box
        pts = m.arrays()[0]
        e57 = write_e57(Path(self.dir.name) / "site.e57", Cloud(pts.astype(np.float32)))
        seen = {}

        def area(scene, e57, cloud, box, out_dir, **kw):
            seen.update(points=len(cloud), box=box, kw=kw, pipes=sum(n.category == "pipe" for n in scene.nodes))
            Path(out_dir).mkdir(parents=True)
            (Path(out_dir) / "boxes.claude-sonnet-5.5.json").write_text("[]")
            return scene, {"costs": {"boxes": 0.25}, "items": 0}

        out = Path(self.dir.name) / "out"
        pf = {**job.PHOTO_FIRST, "enabled": True, "box": [0, -1, 0, 4, 1, 2], "tagSurvey": False}
        with mock.patch("pidtwin.scan.e57.panoramas", return_value=[{"index": 0}]), \
                mock.patch("pidtwin.scan.photofirst.run_area", side_effect=area):
            summary = job.process_scan(e57, LocalSink(f"{out}/"), photo_first=pf, logger=lambda *_: None)
        self.assertEqual((summary["path"], summary["usd"], summary["box"]), ("photo-first", 0.25, pf["box"]))
        self.assertEqual(summary["points"], seen["points"])
        self.assertLess(seen["points"], len(pts))                  # the far pipe was not read
        self.assertGreaterEqual(seen["pipes"], 1)
        self.assertEqual(seen["kw"]["model"], "us.anthropic.claude-sonnet-5-5")
        self.assertFalse(seen["kw"]["photo_check"])                # no tags, nothing to check
        self.assertLessEqual({"scene.graph.json", "photofirst.json", "boxes.json"}, {p.name for p in out.iterdir()})

    def test_photo_first_box_must_be_a_real_box(self):
        from unittest import mock
        from pidtwin.digitize.artifacts import LocalSink
        from pidtwin.scan import job
        pf = {"enabled": True, "box": [4, -1, 0, 0, 1, 2]}
        with mock.patch("pidtwin.scan.e57.panoramas", return_value=[{"index": 0}]), \
                self.assertRaises(ValueError) as cm:
            job.process_scan(Path(self.dir.name) / "site.e57", LocalSink(f"{self.dir.name}/out/"), photo_first=pf,
                             logger=lambda *_: None)
        self.assertIn("is empty", str(cm.exception))

    def test_with_a_plant_graph_it_matches_and_writes_the_review_page(self):
        from pidtwin.graph.build import build_graph
        sheet = json.loads((Path(__file__).parent / "data" / "synthetic.sonnet.digitized.json").read_text())
        summary, out = self.run_job(self._cloud(), plant_graph=build_graph(sheet))
        self.assertLessEqual({"match.json", "review.html"}, {p.name for p in out.iterdir()})
        self.assertIn("const D = ", (out / "review.html").read_text())
        # classify=False, so no tags were read: the matcher has no anchor and reports the P&ID side
        # as not observed. Anchoring is covered by SegmentSyntheticScan.test_matches_the_digitized_sheet.
        m = summary["match"]
        self.assertGreater(m["scene_components"], 0)
        self.assertEqual(m["pid_components"], m["pid_not_observed"] + m["matched"])


if __name__ == "__main__":
    unittest.main()
