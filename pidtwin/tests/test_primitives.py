"""Run: .venv/bin/python -m unittest discover tests

Synthetic surfaces with known parameters, so the fitters are checked against ground truth without
any private scan data.
"""
import unittest

try:
    import numpy as np

    from pidtwin.scan.cloud import Cloud, voxel_downsample
    from pidtwin.scan.primitives import (basis, estimate_normals, extract_cylinders, extract_planes,
                                      fit_cylinder, ground, segment)
except ImportError:  # pip install -e '.[scan]'
    raise unittest.SkipTest("scan extras not installed")


def pipe(axis, base, radius, length, n=6000, arc=2 * np.pi, noise=0.001, seed=0):
    """Points on a cylinder's surface, with their exact normals."""
    rng = np.random.default_rng(seed)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    u, v = basis(a)
    t = rng.uniform(0, length, n)
    th = rng.uniform(-arc / 2, arc / 2, n)
    radial = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
    p = np.asarray(base, float) + t[:, None] * a + radius * radial
    return p + noise * rng.standard_normal((n, 3)), radial


def slab(normal, point, size, n=8000, noise=0.001, seed=0):
    rng = np.random.default_rng(seed)
    nm = np.asarray(normal, float) / np.linalg.norm(normal)
    u, v = basis(nm)
    a, b = rng.uniform(-size / 2, size / 2, (2, n))
    p = np.asarray(point, float) + a[:, None] * u + b[:, None] * v
    return p + noise * rng.standard_normal((n, 3)), np.tile(nm, (n, 1))


def cloud_of(*parts):
    xyz = np.concatenate([p for p, _ in parts]).astype(np.float32)
    nrm = np.concatenate([n for _, n in parts]).astype(np.float32)
    return Cloud(xyz, normal=nrm)


class TestFitCylinder(unittest.TestCase):
    def test_recovers_axis_and_radius(self):
        p, n = pipe([0, 0, 1], [3, 4, 0], 0.1, 5.0)
        axis, point, radius, spread = fit_cylinder(p, n)
        self.assertAlmostEqual(abs(float(axis @ [0, 0, 1])), 1.0, places=3)
        self.assertAlmostEqual(radius, 0.1, places=3)
        self.assertGreater(spread, 0.5)                  # normals fan right round
        # point lies on the axis: its distance to the true axis line is ~0 in xy
        self.assertAlmostEqual(float(np.hypot(point[0] - 3, point[1] - 4)), 0.0, places=2)

    def test_recovers_a_tilted_pipe(self):
        axis_true = np.array([1.0, 2.0, 0.5]) / np.linalg.norm([1.0, 2.0, 0.5])
        p, n = pipe(axis_true, [1, 1, 1], 0.075, 4.0)
        axis, _, radius, _ = fit_cylinder(p, n)
        self.assertAlmostEqual(abs(float(axis @ axis_true)), 1.0, places=3)
        self.assertAlmostEqual(radius, 0.075, places=3)

    def test_a_plane_has_no_second_normal_direction(self):
        """The guard that stops a flat surface being fitted as a huge cylinder."""
        p, n = slab([0, 0, 1], [0, 0, 0], 4.0)
        _, _, _, spread = fit_cylinder(p, n)
        self.assertLess(spread, 0.02)

    def test_half_occluded_pipe_still_fits(self):
        p, n = pipe([1, 0, 0], [0, 0, 5], 0.05, 6.0, arc=np.pi)
        axis, _, radius, spread = fit_cylinder(p, n)
        self.assertAlmostEqual(abs(float(axis @ [1, 0, 0])), 1.0, places=3)
        self.assertAlmostEqual(radius, 0.05, places=3)
        self.assertGreater(spread, 0.1)


class TestGround(unittest.TestCase):
    def test_finds_a_sloped_grade_and_leaves_pipe_alone(self):
        g, gn = slab([0.05, 0, 1], [0, 0, 30], 12.0, n=20000)
        p, pn = pipe([1, 0, 0], [-3, 0, 32], 0.1, 6.0)
        c = cloud_of((g, gn), (p, pn))
        mask, normal, _, rms = ground(c)
        self.assertGreater(normal[2], 0.99)
        self.assertLess(rms, 0.01)
        self.assertGreater(mask[:len(g)].mean(), 0.97)   # nearly all of the grade
        self.assertEqual(mask[len(g):].sum(), 0)         # none of the pipe


class TestExtractPlanes(unittest.TestCase):
    def test_finds_two_walls_and_stops(self):
        a, an = slab([0, 0, 1], [0, 0, 0], 6.0)
        b, bn = slab([1, 0, 0], [3, 0, 2], 4.0)
        c = cloud_of((a, an), (b, bn))
        free = np.ones(len(c), bool)
        found, free = extract_planes(c.xyz.astype(np.float64), c.normal.astype(np.float64), free,
                                     min_points=1000, trials=60)
        self.assertEqual(len(found), 2)
        normals = sorted(abs(float(n[2])) for _, n, _, _, _ in found)
        self.assertAlmostEqual(normals[0], 0.0, places=2)
        self.assertAlmostEqual(normals[1], 1.0, places=2)
        self.assertLess(free.mean(), 0.02)

    def test_leaves_a_pipe_unassigned(self):
        a, an = slab([0, 0, 1], [0, 0, 0], 6.0, n=12000)
        p, pn = pipe([1, 0, 0], [-2, 0, 1], 0.08, 4.0, n=3000)
        c = cloud_of((a, an), (p, pn))
        found, free = extract_planes(c.xyz.astype(np.float64), c.normal.astype(np.float64),
                                     np.ones(len(c), bool), min_points=1000, trials=60)
        self.assertEqual(len(found), 1)
        self.assertGreater(free[len(a):].mean(), 0.95)   # the pipe survives


class TestExtractCylinders(unittest.TestCase):
    def fit(self, cloud, **kw):
        return extract_cylinders(cloud.xyz.astype(np.float64), cloud.normal.astype(np.float64),
                                 np.ones(len(cloud), bool), **kw)

    def test_finds_two_pipes_of_different_size(self):
        a, an = pipe([1, 0, 0], [0, 0, 0], 0.05, 5.0, seed=1)
        b, bn = pipe([0, 1, 0], [2, 0, 1], 0.15, 4.0, seed=2)
        found, free = self.fit(cloud_of((a, an), (b, bn)), trials=200)
        radii = sorted(round(f[3], 3) for f in found)
        self.assertEqual(len(found), 2)
        self.assertAlmostEqual(radii[0], 0.05, places=2)
        self.assertAlmostEqual(radii[1], 0.15, places=2)
        self.assertLess(free.mean(), 0.05)

    def test_an_axial_gap_splits_a_run(self):
        """A flange or a valve interrupting a run has to end the pipe segment, not bridge it."""
        a, an = pipe([1, 0, 0], [0, 0, 0], 0.06, 2.0, n=3000, seed=3)
        b, bn = pipe([1, 0, 0], [3.0, 0, 0], 0.06, 2.0, n=3000, seed=4)   # 1 m gap, same axis
        found, free = self.fit(cloud_of((a, an), (b, bn)), trials=200)
        self.assertEqual(len(found), 2)
        for f in found:
            self.assertAlmostEqual(f[4], 2.0, delta=0.15)                 # each ~2 m long
        self.assertLess(free.mean(), 0.05)

    def test_rejects_a_sparse_shell_that_is_not_a_surface(self):
        """The first run on real data produced 226 'pipes' like this: points scattered thinly
        through a radius band fit a circle well, but never fill the surface they claim to be on."""
        rng = np.random.default_rng(11)
        n = 1200
        th = rng.uniform(-np.pi, np.pi, n)
        r = 0.3 + rng.normal(0, 0.004, n)
        p = np.column_stack([rng.uniform(0, 6, n), r * np.cos(th), r * np.sin(th)])
        nm = np.column_stack([np.zeros(n), np.cos(th), np.sin(th)])
        found, free = self.fit(Cloud(p.astype(np.float32), normal=nm.astype(np.float32)), trials=200)
        self.assertEqual(found, [])
        self.assertTrue(free.all())

    def test_accepts_a_dense_pipe_of_the_same_size(self):
        """The counterpart: same radius and length, but the points actually cover the surface."""
        p, n = pipe([1, 0, 0], [0, 0, 0], 0.3, 6.0, n=30000, seed=12)
        found, _ = self.fit(cloud_of((p, n)), trials=200)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0][3], 0.3, places=2)

    def test_a_thick_surface_is_one_pipe_not_several(self):
        """A merged cloud's pipe surface is 3-5 mm thick; claiming only the fitting band left a
        halo that seeded coaxial duplicates of the same pipe."""
        p, n = pipe([1, 0, 0], [0, 0, 0], 0.1, 5.0, n=200000, noise=0.004, seed=13)
        c = voxel_downsample(cloud_of((p, n)), 0.03)       # the pipeline's own input
        found, free = self.fit(c, trials=400)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0][3], 0.1, delta=0.006)
        self.assertGreater(1 - free.mean(), 0.95)

    def test_does_not_fit_a_plane_as_a_cylinder(self):
        s, sn = slab([0, 0, 1], [0, 0, 0], 8.0, n=20000)
        found, free = self.fit(cloud_of((s, sn)), trials=200)
        self.assertEqual(found, [])
        self.assertTrue(free.all())

    def test_normals_can_be_estimated_when_the_file_has_none(self):
        p, _ = pipe([0, 0, 1], [0, 0, 0], 0.1, 4.0, n=8000)
        nrm = estimate_normals(p.astype(np.float32))
        radial = (p - np.array([0, 0, 0]))[:, :2]
        radial = radial / np.linalg.norm(radial, axis=1, keepdims=True)
        dot = np.abs(nrm[:, 0] * radial[:, 0] + nrm[:, 1] * radial[:, 1])
        self.assertGreater(float(np.median(dot)), 0.95)   # points outward, not along the pipe


class TestSegment(unittest.TestCase):
    def test_end_to_end_on_grade_a_wall_and_two_pipes(self):
        g, gn = slab([0, 0, 1], [0, 0, 30], 14.0, n=25000)
        w, wn = slab([0, 1, 0], [0, 5, 32], 6.0, n=12000)
        a, an = pipe([1, 0, 0], [-4, 0, 33], 0.1, 8.0, n=9000, seed=5)
        b, bn = pipe([1, 0, 0], [-4, 2, 34], 0.05, 8.0, n=7000, seed=6)
        seg = segment(cloud_of((g, gn), (w, wn), (a, an), (b, bn)),
                      plane_kw={"min_points": 2000, "trials": 60},
                      cylinder_kw={"trials": 300})
        s = seg.summary()
        self.assertEqual(s["ground"], 1)
        self.assertEqual(s["plane"], 1)
        self.assertEqual(s["cylinder"], 2)
        self.assertGreater(s["assigned_fraction"], 0.95)
        radii = sorted(p.radius for p in seg.of("cylinder"))
        self.assertAlmostEqual(radii[0], 0.05, places=2)
        self.assertAlmostEqual(radii[1], 0.10, places=2)
        for p in seg.of("cylinder"):
            self.assertAlmostEqual(p.length, 8.0, delta=0.3)
            self.assertLess(p.rms, 0.005)

    def test_ground_and_planes_do_not_swallow_pipe(self):
        """On the real block these two between them claimed 40% of the pipe-like points before the
        cylinder fitter ran: grade tolerance taking pipe routed near it, and planes sweeping along
        a wide pipe's flank, which is locally flat."""
        g, gn = slab([0, 0, 1], [0, 0, 30], 14.0, n=25000)
        low, ln_ = pipe([1, 0, 0], [-5, 1, 30.12], 0.08, 9.0, n=9000, seed=8)   # 4 cm clear of grade
        wide, wn = pipe([0, 1, 0], [3, -4, 31.5], 0.3, 8.0, n=20000, seed=9)
        seg = segment(cloud_of((g, gn), (low, ln_), (wide, wn)),
                      plane_kw={"min_points": 2000, "trials": 60}, cylinder_kw={"trials": 400})
        kind = np.array(["leftover"] + [p.kind for p in seg.primitives])[seg.label + 1]
        for name, s, e in [("near grade", len(g), len(g) + len(low)),
                           ("wide", len(g) + len(low), len(seg.label))]:
            part = kind[s:e]
            self.assertGreater((part == "cylinder").mean(), 0.9, name)
            self.assertLess((part == "ground").mean(), 0.05, name)
            self.assertEqual((part == "plane").sum(), 0, name)
        radii = sorted(round(p.radius, 2) for p in seg.of("cylinder"))
        self.assertIn(0.08, radii)
        self.assertIn(0.3, radii)

    def test_labels_point_at_their_primitive(self):
        g, gn = slab([0, 0, 1], [0, 0, 0], 10.0, n=15000)
        a, an = pipe([1, 0, 0], [-3, 0, 2], 0.1, 6.0, n=6000, seed=7)
        c = cloud_of((g, gn), (a, an))
        seg = segment(c, plane_kw={"min_points": 2000, "trials": 60}, cylinder_kw={"trials": 200})
        pipe_labels = seg.label[len(g):]
        kinds = {seg.primitives[i].kind for i in np.unique(pipe_labels) if i >= 0}
        self.assertEqual(kinds, {"cylinder"})
        self.assertEqual(seg.primitives[0].kind, "ground")
        self.assertGreater((seg.label[:len(g)] == 0).mean(), 0.95)


if __name__ == "__main__":
    unittest.main()
