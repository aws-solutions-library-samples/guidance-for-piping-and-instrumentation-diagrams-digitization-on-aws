"""pidtwin.scan.findings: the scene graph as GeoJSON for the Spatial Data Portal's point cloud viewer."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pidtwin.graph.schema import Graph, Node
from pidtwin.scan.cloud import epsg, write_las
from pidtwin.scan.findings import CLASS_CODES, MATCH, UNCLASSIFIED, add_geometry, geojson, point_classes


def scene():
    rng = np.random.default_rng(0)
    pipe = np.c_[np.linspace(0, 2, 400), rng.normal(0, 0.02, 400), np.full(400, 1.0)]
    valve = rng.uniform([2.0, -0.1, 0.9], [2.2, 0.1, 1.2], (200, 3))
    stray = np.array([[9.0, 9.0, 9.0]])                    # one far point labelled with the valve
    xyz = np.r_[pipe, valve, stray]
    labels = np.r_[["P1"] * 400, ["V1"] * 201]
    g = Graph(source="scene", nodes=[Node(id="P1", category="pipe", nominal_size='4"', position=[1, 0, 1]),
                                     Node(id="V1", category="valve", type="gate valve", position=[2.1, 0, 1.05]),
                                     Node(id="E1", category="equipment", position=[5, 5, 1],
                                          attrs={"box": [[4, 4, 0], [6, 6, 2]]}),
                                     Node(id="X1", category="end", position=[0, 0, 1])])
    return g, xyz, labels


class Geometry(unittest.TestCase):
    def test_boxes_items_and_gives_pipes_their_ends(self):
        g, xyz, labels = scene()
        add_geometry(g, xyz, labels)
        by = g.by_id()
        (lo, hi) = np.array(by["V1"].attrs["box"])
        self.assertTrue(np.all(lo >= [1.99, -0.11, 0.89]) and np.all(hi <= [2.21, 0.11, 1.21]))  # the stray point is cut
        ends = np.array(by["P1"].attrs["ends"])
        self.assertAlmostEqual(abs(ends[0, 0] - ends[1, 0]), 2.0, delta=0.1)  # along the pipe's axis
        self.assertEqual(by["E1"].attrs["box"], [[4, 4, 0], [6, 6, 2]])     # segmentation's own box is kept
        self.assertNotIn("box", by["X1"].attrs)

    def test_features_in_the_scans_epsg_with_viewer_boxes(self):
        g, xyz, labels = scene()
        add_geometry(g, xyz, labels)
        g.epsg = 32615
        fc = geojson(g)
        self.assertEqual(fc["crs"]["properties"]["name"], "urn:ogc:def:crs:EPSG::32615")
        by = {f["properties"]["id"]: f for f in fc["features"]}
        self.assertEqual(set(by), {"P1", "V1", "E1"})                       # line ends are not items
        self.assertEqual(by["P1"]["geometry"]["type"], "LineString")
        self.assertEqual(by["E1"]["properties"]["box"], {"center": [5, 5, 1], "size": [2, 2, 2], "yaw_deg": 0})
        self.assertNotIn("match", by["V1"]["properties"])
        json.dumps(fc)

    def test_no_epsg_means_no_crs_so_the_viewer_says_why(self):
        g, _, _ = scene()
        self.assertNotIn("crs", geojson(g))

    def test_match_status_from_the_report(self):
        g, xyz, labels = scene()
        add_geometry(g, xyz, labels)
        g.epsg = 4978
        rep = {"matches": [{"scene": "V1", "pid": "a/HV-1"}], "pipes": [{"scene_pipes": ["P1"], "pid_pipes": []}],
               "inconsistencies": {"scene_unmatched": [{"scene": "E1"}]}}
        props = {f["properties"]["id"]: f["properties"] for f in geojson(g, rep)["features"]}
        self.assertEqual((props["V1"]["match"], props["V1"]["pid"]), (MATCH["matched"], "a/HV-1"))
        self.assertEqual(props["P1"]["match"], MATCH["extra"])
        self.assertEqual((props["E1"]["match"], props["E1"]["pid"]), (MATCH["extra"], "none"))


class PointClasses(unittest.TestCase):
    def test_every_point_takes_its_voxels_label(self):
        from pidtwin.scan.cloud import voxel_indices
        g, xyz, _ = scene()
        xyz = np.r_[xyz, xyz + 0.001]                          # a second point in (nearly) every voxel
        index = voxel_indices(xyz, 0.05)
        labels = np.where(xyz[index, 0] < 1.95, "P1", np.where(xyz[index, 0] < 2.3, "V1", ""))
        classes, items = point_classes(g, xyz, index, labels, 0.05)
        self.assertEqual(len(classes), len(xyz))
        pipe = xyz[:, 0] < 1.9                                  # clear of the voxels that straddle 1.95
        self.assertTrue(np.all(classes[pipe] == CLASS_CODES["pipe"]))
        self.assertTrue(np.all(items[pipe] == 1))              # P1 is node 1
        self.assertEqual(int(classes[np.argmax(xyz[:, 0])]), UNCLASSIFIED)  # the stray point at x = 9


class Epsg(unittest.TestCase):
    def test_reads_the_code_from_a_las_wkt(self):
        import laspy
        with tempfile.TemporaryDirectory() as d:
            plain = Path(d) / "plain.las"
            write_las(plain, np.random.default_rng(0).uniform(0, 1, (10, 3)))
            self.assertIsNone(epsg(plain))
            las = laspy.read(str(plain))
            wkt = ('PROJCS["WGS 84 / UTM zone 15N",GEOGCS["WGS 84",AUTHORITY["EPSG","4326"]],'
                   'UNIT["metre",1],AUTHORITY["EPSG","32615"]]')
            las.header.global_encoding.wkt = True
            las.vlrs.append(laspy.vlrs.known.WktCoordinateSystemVlr(wkt))
            las.write(str(Path(d) / "utm.las"))
            self.assertEqual(epsg(Path(d) / "utm.las"), 32615)              # the last EPSG authority, as the viewer reads it
            self.assertIsNone(epsg(Path(d) / "scan.e57"))


if __name__ == "__main__":
    unittest.main()
