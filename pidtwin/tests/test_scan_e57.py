"""Run: .venv/bin/python -m unittest discover tests

The real scans are private, so the E57 tests write their own file with pye57 and read it back
(reading needs only numpy; pye57 is the writer here, so those tests skip without it).
"""
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np

    from pidtwin.scan.cloud import Cloud, voxel_downsample
    from pidtwin.scan.e57 import load_e57, panoramas, stations
except ImportError:  # pip install -e '.[scan]'
    raise unittest.SkipTest("scan extras not installed")
try:
    import pye57
except ImportError:  # pip install -e '.[e57]'
    pye57 = None

POSE = {"rotation": np.array([0.0, 0.0, 0.0, 1.0]),            # w, x, y, z: 180 deg about z
        "translation": np.array([10.0, -5.0, 2.0])}
IDENTITY = {"rotation": np.array([1.0, 0.0, 0.0, 0.0]),        # what a merged export carries
            "translation": np.array([0.0, 0.0, 0.0])}


def write_e57(path, xyz, intensity=None, rgb=None, pose=POSE):
    f = pye57.E57(str(path), mode="w")
    data = {"cartesianX": xyz[:, 0].astype(np.float64),
            "cartesianY": xyz[:, 1].astype(np.float64),
            "cartesianZ": xyz[:, 2].astype(np.float64)}
    if intensity is not None:
        data["intensity"] = intensity.astype(np.float64)
    if rgb is not None:
        for k, j in (("colorRed", 0), ("colorGreen", 1), ("colorBlue", 2)):
            data[k] = rgb[:, j].astype(np.float64)
    f.write_scan_raw(data, name="test_station", rotation=pose["rotation"], translation=pose["translation"])
    del f
    return path


class TestCloud(unittest.TestCase):
    def test_voxel_downsample_averages_within_a_cube(self):
        xyz = np.array([[0.00, 0, 0], [0.02, 0, 0], [5.00, 0, 0]], np.float32)
        c = voxel_downsample(Cloud(xyz, intensity=np.array([0.0, 1.0, 0.5], np.float32)), 0.1)
        self.assertEqual(len(c), 2)
        near = c.xyz[np.argmin(c.xyz[:, 0])]
        self.assertAlmostEqual(float(near[0]), 0.01, places=5)          # mean, not a representative
        self.assertAlmostEqual(float(c.intensity.min()), 0.5, places=5)

    def test_voxel_downsample_keeps_normals_unit_length(self):
        n = np.array([[1.0, 0, 0], [0.8, 0.6, 0]], np.float32)   # same voxel, different normals
        c = voxel_downsample(Cloud(np.zeros((2, 3), np.float32), normal=n), 0.1)
        self.assertEqual(len(c), 1)
        self.assertAlmostEqual(float(np.linalg.norm(c.normal[0])), 1.0, places=5)

    def test_voxel_downsample_is_a_no_op_without_a_size(self):
        c = Cloud(np.zeros((4, 3), np.float32))
        self.assertIs(voxel_downsample(c, None), c)

    def test_concat_renumbers_stations(self):
        mk = lambda name, n: Cloud(np.zeros((n, 3), np.float32), station=np.zeros(n, np.uint16),
                                   stations=[{"name": name}])
        c = Cloud.concat([mk("a", 2), mk("b", 3)])
        self.assertEqual([s["name"] for s in c.stations], ["a", "b"])
        self.assertEqual(c.station.tolist(), [0, 0, 1, 1, 1])

    def test_crop_and_roundtrip(self):
        xyz = np.array([[0, 0, 0], [1, 1, 1], [9, 9, 9]], np.float32)
        c = Cloud(xyz, rgb=np.arange(9, dtype=np.uint8).reshape(3, 3), stations=[{"name": "a"}])
        self.assertEqual(len(c.crop([-1, -1, -1], [2, 2, 2])), 2)
        with tempfile.TemporaryDirectory() as d:
            back = Cloud.load(c.save(Path(d) / "c.npz"))
        self.assertTrue(np.array_equal(back.xyz, xyz))
        self.assertTrue(np.array_equal(back.rgb, c.rgb))
        self.assertEqual(back.stations, [{"name": "a"}])
        self.assertIsNone(back.intensity)


def pack(values, bits):
    """LSB-first bit packing, as an E57 writer stores Integer and ScaledInteger fields."""
    acc = sum(int(v) << (bits * i) for i, v in enumerate(values))
    return acc.to_bytes((bits * len(values) + 7) // 8, "little")


class TestDecoder(unittest.TestCase):
    """The bit-packed field types; real exports and pye57's writer mostly use whole bytes."""

    def field(self, **attrs):
        from defusedxml.ElementTree import fromstring
        from pidtwin.scan.e57 import _Field
        a = " ".join(f'{k}="{v}"' for k, v in attrs.items())
        return _Field(fromstring(f'<f xmlns="http://www.astm.org/COMMIT/E57/2010-e57-v1.0" {a}/>'), {})

    def test_scaled_integer_records_straddling_packets(self):
        f = self.field(type="ScaledInteger", minimum="-1000", maximum="1000", scale="0.001", offset="5")
        self.assertEqual(f.bits, 11)
        raw = np.array([0, 1, 2000, 999, 1500, 3, 77])           # stored as value - minimum
        data = pack(raw, 11)
        f.buf += data[:5]                                          # first packet ends mid-record
        n = f.available()
        got = list(f.take(n))
        f.buf += data[5:]
        got += list(f.take(len(raw) - n))
        self.assertTrue(np.allclose(got, (raw - 1000) * 0.001 + 5))

    def test_constant_integer_takes_no_bits(self):
        f = self.field(type="Integer", minimum="7", maximum="7")
        self.assertEqual((f.bits, f.available()), (0, None))
        self.assertEqual(f.take(3).tolist(), [7, 7, 7])

    def test_byte_aligned_integers(self):
        f = self.field(type="Integer", minimum="0", maximum="255")
        f.buf += bytes([0, 128, 255])
        self.assertEqual(f.take(3).tolist(), [0, 128, 255])


@unittest.skipIf(pye57 is None, "writing test files needs pye57")
class TestE57(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / "t.e57"

    def test_station_pose_is_applied(self):
        write_e57(self.path, np.array([[1.0, 0, 0], [0, 2.0, 0], [0, 0, 3.0]]))
        c = load_e57(self.path)
        self.assertEqual(len(c), 3)
        # 180 deg about z then translate: (1,0,0) -> (10-1, -5, 2)
        self.assertTrue(np.allclose(sorted(c.xyz[:, 2]), [2.0, 2.0, 5.0], atol=1e-5))
        self.assertTrue(np.allclose(c.xyz.min(0), [9.0, -7.0, 2.0], atol=1e-5))

    def test_non_returns_and_far_points_are_dropped(self):
        xyz = np.array([[0.0, 0, 0], [0.5, 0, 0], [30.0, 0, 0]])  # non-return, keeper, too far
        write_e57(self.path, xyz, intensity=np.array([0.1, 0.9, 0.5]))
        c = load_e57(self.path, max_range=20)
        self.assertEqual(len(c), 1)
        self.assertAlmostEqual(float(c.intensity[0]), 0.9, places=5)
        self.assertEqual(c.stations[0]["loaded"], 1)
        self.assertEqual(c.stations[0]["range_max"], 0.5)

    def test_many_packets_read_in_small_chunks(self):
        rng = np.random.default_rng(3)
        xyz, rgb = rng.uniform(-50, 50, (120_000, 3)), rng.integers(0, 256, (120_000, 3))
        write_e57(self.path, xyz, intensity=rng.uniform(0, 1, len(xyz)), rgb=rgb, pose=IDENTITY)
        c = load_e57(self.path, chunk=7_001)                     # records come back in file order
        self.assertEqual(len(c), len(xyz))
        self.assertLess(np.abs(c.xyz - xyz).max(), 1e-5)         # written as single precision
        self.assertEqual(c.rgb.tolist(), rgb.tolist())

    def test_step_decimates(self):
        write_e57(self.path, np.column_stack([np.arange(1.0, 11), np.zeros(10), np.zeros(10)]))
        self.assertEqual(len(load_e57(self.path, step=3)), 4)

    def test_colours_survive_and_can_be_skipped(self):
        rgb = np.array([[10, 20, 30], [40, 50, 60]])
        write_e57(self.path, np.array([[1.0, 0, 0], [2.0, 0, 0]]), rgb=rgb)
        self.assertEqual(load_e57(self.path).rgb.tolist(), rgb.tolist())
        self.assertIsNone(load_e57(self.path, colors=False).rgb)

    def test_stations_reads_metadata_without_points(self):
        write_e57(self.path, np.array([[1.0, 2, 3]]))
        s = stations(self.path)[0]
        self.assertEqual(s["point_count"], 1)
        self.assertEqual([round(v, 3) for v in s["position"]], POSE["translation"].tolist())
        self.assertNotIn("loaded", s)

    def test_panoramas_is_empty_when_a_file_has_no_images(self):
        write_e57(self.path, np.array([[1.0, 0, 0]]))
        self.assertEqual(panoramas(self.path), [])

    def test_chunking_does_not_change_the_result(self):
        """libE57 reads only as many points as the buffer capacity says, so a wrong capacity
        silently yields one point per call - slow, and wrong at every chunk boundary."""
        xyz = np.column_stack([np.arange(1.0, 101), np.zeros(100), np.zeros(100)])
        write_e57(self.path, xyz, intensity=np.linspace(0, 1, 100))
        whole = load_e57(self.path)
        for chunk in (1, 7, 100, 1000):
            part = load_e57(self.path, chunk=chunk)
            self.assertEqual(len(part), 100, f"chunk={chunk}")
            self.assertTrue(np.allclose(np.sort(part.xyz[:, 0]), np.sort(whole.xyz[:, 0])), f"chunk={chunk}")
            self.assertTrue(np.allclose(np.sort(part.intensity), np.sort(whole.intensity)), f"chunk={chunk}")

    def test_step_counts_returns_across_chunk_boundaries(self):
        xyz = np.column_stack([np.arange(1.0, 31), np.zeros(30), np.zeros(30)])
        write_e57(self.path, xyz)
        # 180 deg about z maps local x to 10 - x, so local 1, 5, 9 ... -> 9, 5, 1 ...
        expected = sorted(10 - np.arange(1.0, 31)[::4])
        for chunk in (4, 7, 30):
            got = sorted(load_e57(self.path, step=4, chunk=chunk).xyz[:, 0])
            self.assertEqual(len(got), len(expected), f"chunk={chunk}")
            self.assertTrue(np.allclose(got, expected), f"chunk={chunk}")

    def test_one_station_entry_however_many_chunks(self):
        write_e57(self.path, np.column_stack([np.arange(1.0, 21), np.zeros(20), np.zeros(20)]))
        c = load_e57(self.path, chunk=3)
        self.assertEqual(len(c.stations), 1)
        self.assertEqual(c.stations[0]["loaded"], 20)
        self.assertEqual(set(c.station.tolist()), {0})

    def test_registered_cloud_ignores_range_filters(self):
        """A merged export sits far from its own origin, so distance-from-origin is not a range."""
        xyz = np.array([[300.0, 290, 30], [301.0, 291, 31]])
        write_e57(self.path, xyz, pose=IDENTITY)
        c = load_e57(self.path, max_range=20)
        self.assertEqual(len(c), 2)
        self.assertEqual(c.stations[0]["origin"], "registered")
        self.assertNotIn("range_max", c.stations[0])

    def test_bbox_crops_in_site_coordinates(self):
        xyz = np.array([[300.0, 290, 30], [310.0, 290, 30], [320.0, 290, 30]])
        write_e57(self.path, xyz, pose=IDENTITY)
        c = load_e57(self.path, bbox=([305, 285, 25], [315, 295, 35]), chunk=2)
        self.assertEqual(len(c), 1)
        self.assertEqual(c.stations[0]["loaded"], 1)
        self.assertTrue(np.allclose(c.xyz[0], [310, 290, 30]))

    def test_cloud_round_trips_through_an_e57_with_colour_and_intensity(self):
        c = Cloud(np.array([[300.0, 290, 30], [301.5, 291, 31.25]], np.float32),
                  intensity=np.array([0.25, 0.75], np.float32), rgb=np.array([[10, 20, 30], [200, 100, 50]], np.uint8))
        c.save(self.path)
        back = load_e57(self.path)
        self.assertEqual(back.stations[0]["origin"], "registered")
        order = np.argsort(back.xyz[:, 0])
        self.assertTrue(np.allclose(back.xyz[order], c.xyz, atol=1e-4))
        self.assertEqual(back.rgb[order].tolist(), c.rgb.tolist())
        self.assertTrue(np.allclose(back.intensity[order], c.intensity, atol=1e-4))

    def test_rejects_a_non_e57_file(self):
        self.path.write_bytes(b"not an e57" * 200)
        with self.assertRaises(ValueError):
            panoramas(self.path)


if __name__ == "__main__":
    unittest.main()
