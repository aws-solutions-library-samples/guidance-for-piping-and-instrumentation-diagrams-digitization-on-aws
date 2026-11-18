"""Run: .venv/bin/python -m unittest discover tests

The panorama camera convention and the virtual pinhole view. No Bedrock calls.
"""
import unittest

try:
    import numpy as np
    from PIL import Image

    from pidtwin.scan.photo import look_at, project
except ImportError:  # pip install -e '.[scan]'
    raise unittest.SkipTest("scan extras not installed")

W, H = 800, 400
PANO = {"position": [10.0, 20.0, 2.0], "rotation": [1.0, 0, 0, 0], "model": "spherical",
        "camera": {"imageWidth": W, "imageHeight": H, "pixelWidth": 2 * np.pi / W, "pixelHeight": np.pi / H}}


class TestProjection(unittest.TestCase):
    """Pins the convention fitted on the real panoramas: column = (pi - azimuth) / pixelWidth."""

    def px(self, d):
        return project(PANO, np.asarray(PANO["position"]) + np.asarray(d, float))[0]

    def test_forward_is_the_middle_column_on_the_horizon(self):
        c, r = self.px([1, 0, 0])
        self.assertAlmostEqual(c, W / 2, places=6)
        self.assertAlmostEqual(r, H / 2, places=6)

    def test_azimuth_runs_right_to_left(self):
        self.assertAlmostEqual(self.px([0, 1, 0])[0], W / 4, places=6)      # +y, azimuth +90
        self.assertAlmostEqual(self.px([0, -1, 0])[0], 3 * W / 4, places=6)

    def test_up_is_the_top_row(self):
        self.assertAlmostEqual(self.px([0.001, 0, 1])[1], 0, delta=1)

    def test_pose_rotation_is_applied(self):
        yawed = dict(PANO, rotation=[np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])   # 90 deg about z
        c = project(yawed, np.asarray(PANO["position"]) + [0, 1, 0])[0][0]
        self.assertAlmostEqual(c, W / 2, places=6)

    def test_look_at_centres_the_target(self):
        """A panorama with one red patch: the virtual camera aimed at it must show it mid-frame."""
        pano = np.zeros((H, W, 3), np.uint8)
        c, r = self.px([1, 1, 0.3])
        pano[int(r) - 3:int(r) + 4, int(c) - 3:int(c) + 4] = (255, 0, 0)
        view = np.asarray(look_at(PANO, np.asarray(PANO["position"]) + [1, 1, 0.3], fov_deg=20, size=101,
                                  image=Image.fromarray(pano)))
        ys, xs = np.nonzero(view[..., 0] > 128)
        self.assertAlmostEqual(xs.mean(), 50, delta=3)
        self.assertAlmostEqual(ys.mean(), 50, delta=3)


if __name__ == "__main__":
    unittest.main()
