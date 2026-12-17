"""Run: .venv/bin/python -m unittest discover tests

Placing tags in 3D and attaching them to scene nodes, with synthetic panoramas and clouds.
No Bedrock calls.
"""
import unittest

try:
    import numpy as np
    from scipy.spatial import cKDTree

    from pidtwin.graph.schema import Edge, Graph, Node
    from pidtwin.scan.photo import look_at, pixel_ray, view_frame
    from pidtwin.scan.survey import view_cameras
    from pidtwin.scan.tags import (assign_signs, attach, compatible, first_hit, locate, place, same_side_views,
                                   tags_to_shells)
except ImportError:  # pip install -e '.[scan]'
    raise unittest.SkipTest("scan extras not installed")

W, H = 8192, 4096
PANO = {"index": 1, "position": [0.0, 0.0, 1.5], "rotation": [1.0, 0, 0, 0], "model": "spherical",
        "camera": {"imageWidth": W, "imageHeight": H, "pixelWidth": 2 * np.pi / W, "pixelHeight": np.pi / H}}


def wall(x=3.0, half=2.0, step=0.01):
    """A wall facing the camera at x metres: the cloud a sign sits on."""
    y, z = np.meshgrid(np.arange(-half, half, step), np.arange(0, 3, step))
    return np.column_stack([np.full(y.size, x), y.ravel(), z.ravel()])


def to_view_px(img, target, fov, size, p):
    R, right, up, fwd, f = view_frame(img, target, fov, size)
    c = ((np.asarray(p) - img["position"]) @ R) @ np.column_stack([right, up, fwd])
    return size / 2 + f * c[0] / c[2], size / 2 - f * c[1] / c[2]


class TestRays(unittest.TestCase):
    def test_pixel_ray_inverts_the_view(self):
        target, fov, size = view_cameras(PANO)[0]
        p = np.array([3.0, 0.4, 2.1])
        x, y = to_view_px(PANO, target, fov, size, p)
        d = pixel_ray(PANO, target, fov, size, x, y)
        expect = (p - PANO["position"]) / np.linalg.norm(p - PANO["position"])
        self.assertGreater(float(d @ expect), 0.999999)

    def test_first_hit_finds_the_near_surface(self):
        tree = cKDTree(np.vstack([wall(3.0), wall(5.0)]))
        t = first_hit(tree, np.array([0, 0, 1.5]), np.array([1.0, 0, 0]))
        self.assertAlmostEqual(t, 3.0, delta=0.04)
        self.assertIsNone(first_hit(tree, np.array([0, 0, 1.5]), np.array([-1.0, 0, 0])))

    def test_locate_places_a_reading_on_the_wall(self):
        tree = cKDTree(wall(3.0))
        sign = np.array([3.0, -0.5, 1.8])
        k = 0
        target, fov, size = view_cameras(PANO)[k]
        x, y = to_view_px(PANO, target, fov, size, sign)
        pos = locate({"photo": k + 1, "x": x / size * 1000, "y": y / size * 1000}, PANO, tree)
        self.assertLess(np.linalg.norm(np.asarray(pos) - sign), 0.05)

    def test_a_reading_at_a_signs_edge_stays_on_the_sign(self):
        """Some rays of the bundle slip past the sign's edge onto the wall behind it."""
        y, z = np.meshgrid(np.arange(-0.075, 0.075, 0.004), np.arange(1.725, 1.875, 0.004))
        plate = np.column_stack([np.full(y.size, 2.5), y.ravel(), z.ravel()])
        tree = cKDTree(np.vstack([plate, wall(3.5)]))
        edge = np.array([2.5, 0.05, 1.8])                   # 30 px ~ 6 cm: one side of the bundle misses
        target, fov, size = view_cameras(PANO)[0]
        x, yy = to_view_px(PANO, target, fov, size, edge)
        pos = locate({"photo": 1, "x": x / size * 1000, "y": yy / size * 1000}, PANO, tree, spread_px=30)
        self.assertAlmostEqual(pos[0], 2.5, delta=0.05)


def reading(text, sign, img, kind="equipment"):
    """A survey reading of `text` at site point `sign`, as seen from img."""
    for k, (target, fov, size) in enumerate(view_cameras(img)):
        x, y = to_view_px(img, target, fov, size, sign)
        if 0 <= x < size and 0 <= y < size and np.dot(np.asarray(sign) - img["position"], np.asarray(target) - img["position"]) > 0:
            return {"photo": k + 1, "x": x / size * 1000, "y": y / size * 1000, "text": text, "kind": kind}
    raise AssertionError("sign not in any view")


class TestPlace(unittest.TestCase):
    def setUp(self):
        self.tree = cKDTree(wall(3.0, half=4.0))
        self.a = PANO
        self.b = dict(PANO, index=2, position=[0.0, 1.5, 1.5])
        self.images = [self.a, self.b]

    def survey(self, *pairs):
        return [{"panorama": img["index"], "tags": [reading(t, s, img) for t, s in rs]} for img, rs in pairs]

    def test_two_panoramas_agreeing_confirm_a_tag(self):
        s = [3.0, 0.5, 1.6]
        tags, _ = place(self.survey((self.a, [("P-101", s)]), (self.b, [("P-101", s)])), self.images, self.tree)
        self.assertEqual([(t["norm"], t["status"]) for t in tags], [("P-101", "confirmed")])
        self.assertLess(tags[0]["spread_m"], 0.05)

    def test_a_partial_read_where_a_confirmed_tag_stands_is_a_misread(self):
        """'E16' where E803 was confirmed, on the real site."""
        s = [3.0, 0.5, 1.6]
        tags, _ = place(self.survey((self.a, [("E803", s), ("E16", [3.0, 0.52, 1.6])]),
                                    (self.b, [("E803", s)])), self.images, self.tree)
        st = {t["norm"]: t["status"] for t in tags}
        self.assertEqual(st, {"E803": "confirmed", "E16": "misread"})

    def test_same_text_in_two_places_is_two_candidates(self):
        tags, _ = place(self.survey((self.a, [("P-101", [3.0, -1.5, 1.6])]), (self.b, [("P-101", [3.0, 2.5, 1.6])])),
                        self.images, self.tree)
        self.assertEqual(sorted(t["status"] for t in tags), ["single_view", "single_view"])

    def test_two_texts_on_one_spot_conflict(self):
        tags, _ = place(self.survey((self.a, [("JB-100", [3.0, 0.5, 1.6])]), (self.b, [("JB-106", [3.0, 0.5, 1.6])])),
                        self.images, self.tree)
        self.assertEqual({t["status"] for t in tags}, {"conflict"})


class TestSameSide(unittest.TestCase):
    def test_views_from_behind_the_sign_are_skipped(self):
        sign = [3.0, 0.0, 1.5]
        front = {"index": 2, "position": [0.5, 1.0, 1.5]}
        behind = {"index": 3, "position": [6.0, 0.0, 1.5]}
        got = same_side_views([behind, front], sign, [[0.0, 0.0, 1.5]], exclude=[1], k=3)
        self.assertEqual([v["index"] for v in got], [2])


def eq(nid, pos, type_, **attrs):
    return Node(id=nid, category="equipment", type=type_, position=pos, attrs=attrs)


def tag(text, pos, status="confirmed", kind="equipment"):
    return {"tag": text, "norm": text, "kind": kind, "position": pos, "status": status, "plant_tag": True}


class TestAttach(unittest.TestCase):
    def test_pump_tag_skips_a_nearer_boiler(self):
        """On the real block P502B went to the boiler beside it before letter codes were checked."""
        g = Graph(source="scene", nodes=[eq("E1", [0, 0, 1], "boiler", box=[[-1, -1, 0], [0.3, 1, 2]]),
                                         eq("X1", [1.0, 0, 0.5], "centrifugal pump")])
        r = attach(g, [tag("P502B", [0.5, 0, 1.2])])
        self.assertEqual(r[0]["result"], "-> X1")
        self.assertEqual(g.by_id()["X1"].tag, "P502B")
        self.assertIsNone(g.by_id()["E1"].tag)

    def test_single_view_tags_are_not_attached(self):
        g = Graph(source="scene", nodes=[eq("X1", [0, 0, 0], "centrifugal pump")])
        r = attach(g, [tag("P1", [0.2, 0, 0], status="single_view")])
        self.assertIsNone(g.by_id()["X1"].tag)
        self.assertIn("not confirmed", r[0]["result"])

    def test_sign_between_two_pumps_is_left_for_review(self):
        g = Graph(source="scene", nodes=[eq("X1", [-0.6, 0, 0], "pump"), eq("X2", [0.65, 0, 0], "pump")])
        r = attach(g, [tag("P1", [0, 0, 0])])
        self.assertEqual(r[0]["result"], "ambiguous")
        self.assertIsNone(g.by_id()["X1"].tag)

    def test_nearer_tag_wins_a_node(self):
        g = Graph(source="scene", nodes=[eq("X1", [0, 0, 0], "pump")])
        r = attach(g, [tag("P1", [1.2, 0, 0]), tag("P2", [0.3, 0, 0])])
        self.assertEqual(g.by_id()["X1"].tag, "P2")
        self.assertIn("lost X1", r[0]["result"])

    def test_nothing_in_reach_names_the_nearest_for_review(self):
        g = Graph(source="scene", nodes=[eq("X1", [0, 0, 0], "pump")])
        r = attach(g, [tag("P1", [2.1, 0, 0])])
        self.assertEqual(r[0]["nearest"]["node"], "X1")

    def test_pump_code_on_a_control_station_is_still_a_plant_tag(self):
        from pidtwin.scan.tags import _plant_tag
        self.assertTrue(_plant_tag("P701B", "equipment", "plate above the pump control station"))
        self.assertTrue(_plant_tag("P701B", "electrical", None))
        self.assertFalse(_plant_tag("JB-100", "equipment", "large beige electrical junction box"))
        self.assertFalse(_plant_tag("MCP1", "equipment", "gray electrical control cabinet"))

    def test_letter_codes(self):
        self.assertEqual(compatible("P-101", eq("a", [0, 0, 0], "vertical multistage centrifugal pump")), 0.0)
        self.assertIsNone(compatible("P-101", eq("a", [0, 0, 0], "boiler")))
        self.assertGreater(compatible("P-101", eq("a", [0, 0, 0], "vessel_shell")), 0)    # unknown: allowed, later
        self.assertEqual(compatible("TK-202B", eq("a", [0, 0, 0], "vertical tank")), 0.0)
        self.assertEqual(compatible("WASH TANK", eq("a", [0, 0, 0], "cleaning tank")), 0.0)   # not a code


class TestOneSignPerItem(unittest.TestCase):
    def test_two_signs_between_two_pumps_each_take_their_own(self):
        """The test skid's blue pumps: P601B in front of pump 4, an unreadable sign in front of pump 5,
        both about equally far from both pumps' nodes - distance alone calls it a tie."""
        g = Graph(source="scene", nodes=[eq("A", [0.0, 0.0, 0], "pump"), eq("B", [0.0, 0.9, 0], "pump")])
        sign = tag("P601B", [0.6, 0.25, 1.0])
        res = attach(g, [sign])
        self.assertEqual(res[0]["result"], "ambiguous")
        assign_signs(g, [sign], res, plates=[{"position": [0.6, 1.2, 1.0]}])
        self.assertEqual(g.by_id()["A"].tag, "P601B")
        self.assertIsNone(g.by_id()["B"].tag)

    def test_an_unreadable_view_of_the_same_sign_is_not_a_second_sign(self):
        g = Graph(source="scene", nodes=[eq("A", [0.0, 0.0, 0], "pump"), eq("B", [0.0, 0.9, 0], "pump")])
        sign = tag("P601B", [0.6, 0.45, 1.0])
        res = attach(g, [sign])
        assign_signs(g, [sign], res, plates=[{"position": [0.6, 0.46, 1.0]}])    # 1 cm away: itself
        self.assertEqual(res[0].get("node"), None)                              # still a tie: left alone


class TestShells(unittest.TestCase):
    """Exchangers no wider than big pipes are fitted as pipe; the label painted on the shell fixes it."""

    def graph(self):
        pipe = lambda nid, a, b, od: Node(id=nid, category="pipe", position=[(x + y) / 2 for x, y in zip(a, b)],
                                          attrs={"ends": [a, b], "od_mm": od})
        g = Graph(source="scene", nodes=[
            Node(id="X1", category="end", position=[0, 0, 0]), pipe("P1", [0, 0, 0], [1, 0, 0], 60),
            pipe("S1", [1, 0, 0], [2.5, 0, 0], 270), pipe("S2", [2.6, 0, 0], [4, 0, 0], 276),   # one shell, two fits
            pipe("P2", [4, 0, 0], [5, 0, 0], 60), Node(id="X2", category="end", position=[5, 0, 0])],
            edges=[Edge(src=a, dst=b) for a, b in [("X1", "P1"), ("P1", "S1"), ("S1", "S2"), ("S2", "P2"), ("P2", "X2")]])
        return g

    def test_label_on_the_shell_makes_one_equipment_node(self):
        g = self.graph()
        out = tags_to_shells(g, [tag("E802", [2.0, 0, 0.137])])               # on the 270 mm surface
        self.assertEqual(out[0]["pieces"], 2)
        e = next(n for n in g.nodes if n.category == "equipment")
        self.assertEqual((e.tag, e.type, e.dexpi_class), ("E802", "heat exchanger", "HeatExchanger"))
        self.assertEqual(g.adjacency()[e.id], {"P1", "P2"})                   # its nozzles
        self.assertNotIn("S2", g.by_id())

    def test_branch_tee_on_the_shell_is_a_nozzle_not_the_end_of_it(self):
        """E801: one fitted cylinder cut into 0.3 m and 2.3 m pieces by a branch tee."""
        pipe = lambda nid, a, b, od, prim=None: Node(id=nid, category="pipe", position=[(x + y) / 2 for x, y in zip(a, b)],
                                                     attrs={"ends": [a, b], "od_mm": od, "primitive": prim})
        g = Graph(source="scene", nodes=[
            pipe("A", [0, 0, 0], [0.3, 0, 0], 354, prim=22), Node(id="T", category="tee", position=[0.3, 0, 0]),
            pipe("B", [0.3, 0, 0], [2.6, 0, 0], 354, prim=22), pipe("BR", [0.3, 0, 0], [0.3, 1, 0], 60),
            Node(id="X", category="end", position=[0.3, 1, 0])],
            edges=[Edge(src=a, dst=b) for a, b in [("A", "T"), ("T", "B"), ("T", "BR"), ("BR", "X")]])
        out = tags_to_shells(g, [tag("E801", [0.15, 0, 0.177])])        # label on the short piece
        self.assertEqual((out[0]["pieces"], out[0]["nozzle_tees"]), (2, 1))
        e = next(n for n in g.nodes if n.category == "equipment")
        self.assertEqual(g.adjacency()[e.id], {"BR"})                     # the branch is now a nozzle
        self.assertNotIn("T", g.by_id())

    def test_label_away_from_any_surface_converts_nothing(self):
        g = self.graph()
        self.assertEqual(tags_to_shells(g, [tag("E802", [2.0, 0, 0.6])]), [])

    def test_pump_codes_are_left_to_attach(self):
        g = self.graph()
        self.assertEqual(tags_to_shells(g, [tag("P501B", [2.0, 0, 0.137])]), [])


if __name__ == "__main__":
    unittest.main()
