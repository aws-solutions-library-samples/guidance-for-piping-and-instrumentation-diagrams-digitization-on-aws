"""Run: .venv/bin/python -m unittest discover tests"""
import unittest

try:
    from pidtwin.graph.schema import Edge, Graph, Node
    from pidtwin.graph.validate import validate
    from pidtwin.scan.photofirst import attach_items
except ImportError:  # pip install -e '.[scan]'
    raise unittest.SkipTest("scan extras not installed")


def pipe(nid, a, b, od=114):
    return Node(id=nid, category="pipe", position=[(x + y) / 2 for x, y in zip(a, b)],
                attrs={"ends": [a, b], "od_mm": od, "length_m": 1.0})


def run():
    """pump end X1 -- P1 -- tee T1 -- P2 -- open end X2 ; T1 -- P3 -- end X3"""
    g = Graph(source="scene", nodes=[
        Node(id="X1", category="end", position=[0, 0, 0]), pipe("P1", [0, 0, 0], [2, 0, 0]),
        Node(id="T1", category="tee", position=[2, 0, 0]), pipe("P2", [2, 0, 0], [4, 0, 0]),
        Node(id="X2", category="end", position=[4, 0, 0]), pipe("P3", [2, 0, 0], [2, 2, 0]),
        Node(id="X3", category="end", position=[2, 2, 0])],
        edges=[Edge(src=a, dst=b) for a, b in [("X1", "P1"), ("P1", "T1"), ("T1", "P2"), ("P2", "X2"), ("T1", "P3"), ("P3", "X3")]])
    return g


def item(cls, pos, panoramas=2, size=None):
    return {"class": cls, "position": pos, "panoramas": panoramas, "sightings": panoramas, "size_m": size}


class TestAttach(unittest.TestCase):
    def test_valve_on_a_pipe_body_cuts_it_and_sits_inline(self):
        g = run()
        rep = attach_items(g, [item("valve", [1.0, 0.05, 0])])
        v = next(n for n in g.nodes if n.category == "valve")
        nb = sorted(g.by_id()[x].id for x in g.adjacency()[v.id])
        self.assertEqual(nb, ["P1a", "P1b"])
        self.assertEqual(sorted(g.adjacency()["P1a"]), sorted({"X1", v.id}))      # halves joined the right ends
        self.assertEqual(sorted(g.adjacency()["P1b"]), sorted({"T1", v.id}))
        self.assertIn("inline", rep[0]["how"])
        self.assertEqual([i for i in validate(g) if i.level == "error"], [])

    def test_valve_at_a_pipe_end_replaces_the_end(self):
        g = run()
        attach_items(g, [item("valve", [4.1, 0, 0])])
        self.assertEqual(g.by_id()["X2"].category, "valve")

    def test_gauge_hangs_off_the_pipe_by_impulse(self):
        g = run()
        attach_items(g, [item("gauge", [3.0, 0.3, 0])])
        ins = next(n for n in g.nodes if n.category == "instrument")
        e = [x for x in g.edges if ins.id in (x.src, x.dst)]
        self.assertEqual([(x.kind, {x.src, x.dst} - {ins.id}) for x in e], [("impulse", {"P2"})])

    def test_pump_takes_the_pipe_ends_in_its_footprint_and_absorbs_a_shell(self):
        g = run()
        g.nodes.append(Node(id="E1", category="equipment", type="vessel_shell", position=[-0.2, 0, 0]))
        attach_items(g, [item("pump", [-0.3, 0, 0], size=[0.8, 0.6])])
        pump = next(n for n in g.nodes if n.attrs.get("source") == "photo")
        self.assertEqual(g.adjacency()[pump.id], {"P1"})
        self.assertNotIn("X1", g.by_id())
        self.assertNotIn("E1", g.by_id())

    def test_single_panorama_items_are_left_out(self):
        g = run()
        attach_items(g, [item("valve", [1.0, 0, 0], panoramas=1)])
        self.assertFalse(any(n.category == "valve" for n in g.nodes))

    def test_item_near_no_pipe_is_kept_unconnected(self):
        g = run()
        attach_items(g, [item("valve", [9, 9, 0])])
        v = next(n for n in g.nodes if n.category == "valve")
        self.assertTrue(v.attrs["unconnected"])



class TestSupport(unittest.TestCase):
    def test_rarely_seen_equipment_is_dropped_relative_to_its_peers(self):
        """On the skid the switch box on each pump's sign post was called a pump from a few views."""
        import numpy as np
        from scipy.spatial import cKDTree
        from pidtwin.scan.photofirst import support_filter
        images = [{"index": k, "model": "spherical", "position": [np.cos(a) * 3, np.sin(a) * 3, 1.5]}
                  for k, a in enumerate(np.linspace(0, 2 * np.pi, 10, endpoint=False))]
        tree = cKDTree(np.array([[50.0, 50, 50]]))                      # nothing in the way
        items = [item("pump", [0, 0, 1], panoramas=8), item("pump", [0.5, 0, 1], panoramas=7),
                 item("pump", [1.0, 0, 1], panoramas=2), item("valve", [0, 0.5, 1], panoramas=2)]
        kept, dropped = support_filter(items, images, tree, surveyed={i["index"] for i in images})
        self.assertEqual([d["panoramas"] for d in dropped], [2])
        self.assertEqual(len(kept), 3)                                    # valves are not filtered here


class TestCropAndMerge(unittest.TestCase):
    def test_crop_ends_pipes_cut_by_the_box(self):
        from pidtwin.scan.photofirst import crop_graph
        g = run()                                   # X1 - P1 - T1 - P2 - X2, T1 - P3 - X3; P2 runs to x = 4
        c = crop_graph(g, ([-0.5, -0.5, 0], [3.2, 2.5, 1]), pad=0.0)   # cuts P2's far end (X2 at x = 4)
        self.assertNotIn("X2", c.by_id())
        ends = [n for n in c.nodes if n.attrs.get("reason") == "crop"]
        self.assertEqual(len(ends), 1)
        self.assertEqual(c.adjacency()[ends[0].id], {"P2"})
        self.assertEqual(ends[0].position, [4, 0, 0])

    def test_merge_joins_sightings_and_crops_to_the_area(self):
        from pidtwin.scan.photofirst import merge
        d = lambda cls, p, pano: {"class": cls, "position": p, "panorama": pano, "size_m": [0.2, 0.2]}
        items = merge([d("valve", [1, 1, 1], 1), d("valve", [1.05, 1, 1], 2), d("valve", [9, 9, 1], 1)],
                      box=([0, 0, 0], [5, 5, 5]))
        self.assertEqual(len(items), 1)
        self.assertEqual((items[0]["sightings"], items[0]["panoramas"]), (2, 2))


if __name__ == "__main__":
    unittest.main()
