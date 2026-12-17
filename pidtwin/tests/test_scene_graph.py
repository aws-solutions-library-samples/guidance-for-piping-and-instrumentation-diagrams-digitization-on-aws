"""Run: .venv/bin/python -m unittest discover tests

Hand-placed primitives, one joint type per test, checked against the graph convention.
"""
import unittest

try:
    import numpy as np

    from pidtwin.graph.validate import validate
    from pidtwin.scan.cloud import Cloud
    from pidtwin.scan.graph import build_scene, nominal_size
    from pidtwin.scan.primitives import Primitive, Segmentation
except ImportError:  # pip install -e '.[scan]'
    raise unittest.SkipTest("scan extras not installed")

BOX = (np.array([-50.0, -50, -50]), np.array([50.0, 50, 50]))


def cyl(a, b, od_mm):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return Primitive("cylinder", 0, 1000, 0.003, axis=((b - a) / np.linalg.norm(b - a)).tolist(),
                     point=a.tolist(), radius=od_mm / 2000, length=float(np.linalg.norm(b - a)),
                     ends=[a.tolist(), b.tolist()], coverage=0.8, occupancy=0.7)


def scene(*prims, cloud=None, bounds=BOX):
    ps = [Primitive("ground", 0, 1, 0.0)] + list(prims)
    for i, p in enumerate(ps):
        p.index = i
    label = np.zeros(0 if cloud is None else len(cloud), np.int32) - 1
    return build_scene(Segmentation(label, ps), cloud=cloud, bounds=bounds)


def cats(g):
    out = {}
    for n in g.nodes:
        out[n.category] = out.get(n.category, 0) + 1
    return out


def neighbours(g, nid):
    return sorted(g.by_id()[x].category for x in g.adjacency()[nid])


class TestNominalSize(unittest.TestCase):
    def test_common_sizes(self):
        self.assertEqual(nominal_size(168), '6"')
        self.assertEqual(nominal_size(115), '4"')
        self.assertEqual(nominal_size(60), '2"')

    def test_insulated_pipe_stays_unsized(self):
        self.assertIsNone(nominal_size(140 * 1.3 + 60))   # cladding OD between sizes


class TestJoints(unittest.TestCase):
    def test_single_pipe_has_two_open_ends(self):
        g = scene(cyl([0, 0, 1], [4, 0, 1], 168))
        self.assertEqual(cats(g), {"pipe": 1, "end": 2})
        p = next(n for n in g.nodes if n.category == "pipe")
        self.assertEqual(p.nominal_size, '6"')
        self.assertEqual({n.attrs["reason"] for n in g.nodes if n.category == "end"}, {"open"})

    def test_elbow_is_a_direct_pipe_link(self):
        """P&IDs do not draw elbows, so a 90 degree turn must not become a node."""
        r = 0.084
        g = scene(cyl([0, 0, 1], [3, 0, 1], 168), cyl([3 + 1.5 * r * 2, 1.5 * r * 2, 1], [3 + 3 * r, 4, 1], 168))
        self.assertEqual(cats(g), {"pipe": 2, "end": 2})
        a, b = [n for n in g.nodes if n.category == "pipe"]
        self.assertIn(b.id, g.adjacency()[a.id])
        self.assertEqual(a.attrs["joins"][0]["how"], "elbow")

    def test_empty_gap_joins_the_pieces(self):
        g = scene(cyl([0, 0, 1], [2, 0, 1], 114), cyl([2.3, 0, 1], [5, 0, 1], 114))
        self.assertEqual(cats(g), {"pipe": 2, "end": 2})
        a = next(n for n in g.nodes if n.category == "pipe")
        self.assertEqual(a.attrs["joins"][0]["how"], "gap")

    def test_something_in_the_gap_is_an_inline_item(self):
        rng = np.random.default_rng(0)
        # a valve-sized lump of unsegmented points between the two pipe ends
        lump = np.column_stack([rng.uniform(2.05, 2.25, 300), rng.uniform(-0.15, 0.15, 300),
                                1 + rng.uniform(-0.15, 0.15, 300)]).astype(np.float32)
        g = scene(cyl([0, 0, 1], [2, 0, 1], 114), cyl([2.3, 0, 1], [5, 0, 1], 114), cloud=Cloud(lump))
        self.assertEqual(cats(g), {"pipe": 2, "end": 2, "fitting": 1})
        f = next(n for n in g.nodes if n.category == "fitting")
        self.assertTrue(f.attrs["needs_classification"])
        self.assertEqual(neighbours(g, f.id), ["pipe", "pipe"])
        self.assertEqual(len(f.attrs["box"]), 2)

    def test_size_change_in_line_is_a_reducer(self):
        g = scene(cyl([0, 0, 1], [2, 0, 1], 168), cyl([2.15, 0, 1], [5, 0, 1], 114))
        f = next(n for n in g.nodes if n.category == "fitting")
        self.assertEqual(f.type, "reducer")
        self.assertEqual(neighbours(g, f.id), ["pipe", "pipe"])

    def test_branch_into_the_side_of_a_run_cuts_it_at_a_tee(self):
        r = 0.084
        g = scene(cyl([0, 0, 1], [6, 0, 1], 168), cyl([3, r + 0.05, 1], [3, 3, 1], 114))
        self.assertEqual(cats(g), {"pipe": 3, "tee": 1, "end": 3})
        t = next(n for n in g.nodes if n.category == "tee")
        self.assertEqual(neighbours(g, t.id), ["pipe", "pipe", "pipe"])
        self.assertAlmostEqual(t.position[0], 3.0, places=2)
        run = sorted(n.attrs["length_m"] for n in g.nodes if n.category == "pipe" and n.attrs["od_mm"] > 150)
        self.assertEqual([round(x, 2) for x in run], [3.0, 3.0])

    def test_branch_whose_fit_runs_into_the_run_is_still_a_tee(self):
        """On real data the branch cylinder often extends to the run's axis, so its end sits inside
        the run and has no direction toward it; three such tees were missed on the test block."""
        g = scene(cyl([0, 0, 1], [6, 0, 1], 168), cyl([3, -0.03, 1], [3, 3, 1], 114))   # end just past the axis
        self.assertEqual(cats(g).get("tee"), 1)

    def test_elbow_whose_fitted_ends_overshoot(self):
        """Both straight fits run on into the bend, so the ends pass each other."""
        g = scene(cyl([0, 0, 1], [3.08, 0, 1], 114), cyl([3, -0.08, 1], [3, 3, 1], 114))
        self.assertEqual(cats(g), {"pipe": 2, "end": 2})

    def test_overlapping_pieces_of_one_pipe_are_joined(self):
        g = scene(cyl([0, 0, 1], [3, 0, 1], 477), cyl([2.67, 0, 1], [6, 0, 1], 477))
        self.assertEqual(cats(g), {"pipe": 2, "end": 2})

    def test_pipe_ending_on_a_vessel_is_a_nozzle(self):
        g = scene(cyl([0, 0, 0], [0, 0, 4], 1500), cyl([0.8, 0, 2], [4, 0, 2], 114))
        e = next(n for n in g.nodes if n.category == "equipment")
        self.assertEqual(neighbours(g, e.id), ["pipe"])
        self.assertEqual(cats(g), {"equipment": 1, "pipe": 1, "end": 1})

    def test_shell_cladding_and_end_door_are_one_vessel(self):
        """On the real block 6 vessel fits were 3 vessels: shell and cladding fitted separately,
        and a boiler's end door fitted as its own short cylinder across the end."""
        g = scene(cyl([0, 0, 1], [0, 3.7, 1], 1180),            # boiler shell
                  cyl([0, 0.2, 1], [0, 3.5, 1], 880),            # its inner shell, fitted again
                  cyl([-0.5, 4.0, 1.3], [0.5, 4.0, 1.3], 850),   # end door, 0.3 m past the end
                  cyl([5, 0, 0], [5, 0, 2], 900))                # a separate tank
        self.assertEqual(cats(g).get("equipment"), 2)
        boiler = max((n for n in g.nodes if n.category == "equipment"), key=lambda n: len(n.attrs["primitives"]))
        self.assertEqual(len(boiler.attrs["primitives"]), 3)
        self.assertEqual(boiler.attrs["od_mm"], 1180)

    def test_ends_at_the_crop_box_are_not_open_pipe(self):
        g = scene(cyl([0, 0, 1], [4, 0, 1], 114), bounds=(np.array([0.05, -5, 0]), np.array([10.0, 5, 5])))
        self.assertEqual(sorted(n.attrs["reason"] for n in g.nodes if n.category == "end"), ["crop", "open"])

    def test_parallel_neighbours_are_not_joined(self):
        """Two runs side by side on a rack: in line, close, but offset sideways by more than a radius."""
        g = scene(cyl([0, 0, 1], [3, 0, 1], 114), cyl([3.2, 0.3, 1], [6, 0.3, 1], 114))
        self.assertEqual(cats(g), {"pipe": 2, "end": 4})


class TestConvention(unittest.TestCase):
    def test_every_pipe_has_two_neighbours_and_validates(self):
        r = 0.084
        g = scene(cyl([0, 0, 1], [6, 0, 1], 168), cyl([3, r + 0.05, 1], [3, 3, 1], 114),
                  cyl([6.2, 0, 1], [9, 0, 1], 168), cyl([0, 0, -3], [0, 0, 0.2], 1500))
        self.assertEqual(g.source, "scene")
        adj = g.adjacency()
        for n in g.nodes:
            if n.category == "pipe":
                self.assertEqual(len(adj[n.id]), 2, n.id)
        errors = [i for i in validate(g) if i.level == "error"]
        self.assertEqual(errors, [])
        warn = {i.code for i in validate(g) if i.level == "warning"}
        self.assertNotIn("dangling_pipe", warn)
        self.assertNotIn("tee_degree", warn)


if __name__ == "__main__":
    unittest.main()
