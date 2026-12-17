"""Run: .venv/bin/python -m unittest discover tests"""
import unittest

try:
    from pidtwin.graph.schema import Edge, Graph, Node
    from pidtwin.scan.score import score
except ImportError:  # pip install -e '.[scan]'
    raise unittest.SkipTest("scan extras not installed")


def chain(*ids, kind="process"):
    return [Edge(src=a, dst=b, kind=kind) for a, b in zip(ids, ids[1:])]


TRUTH = Graph(source="pid", nodes=[
    Node(id="P1", category="equipment", type="pump", tag="P-1", attrs={"site_position_m": [0, 0, 0]}),
    Node(id="P2", category="equipment", type="pump", tag="PUMP-2", attrs={"site_position_m": [0, 2, 0]}),
    Node(id="L1", category="pipe"), Node(id="V1", category="valve", attrs={"verified": "human"}),
    Node(id="L2", category="pipe"), Node(id="X1", category="end")],
    edges=chain("P1", "L1", "V1", "L2", "X1"))


class TestScore(unittest.TestCase):
    def test_found_duplicates_tags_valves_and_matches(self):
        scene = Graph(source="scene", nodes=[
            Node(id="A", category="equipment", type="centrifugal pump", tag="P-1", position=[0.3, 0, 0]),
            Node(id="B", category="equipment", type="pump assembly", position=[-0.4, 0, 0]),     # same pump again
            Node(id="C", category="equipment", type="boiler", position=[5, 5, 0]),              # not in truth scope
            Node(id="p", category="pipe", position=[0.8, 0, 0]),
            Node(id="v", category="valve", position=[1.2, 0, 0])],
            edges=chain("A", "p", "v"))
        s = score(scene, TRUTH, {"matches": [{"scene": "A", "pid": "P1"}, {"scene": "v", "pid": "V1"},
                                             {"scene": "B", "pid": "P2"}]})
        e = s["equipment"]
        self.assertEqual((e["found"], e["duplicates"]), (1, 1))
        self.assertEqual(e["per_item"]["PUMP-2"], [])
        self.assertEqual(e["scene_equipment_not_in_truth"], ["C (boiler)"])
        self.assertEqual((s["tags"]["truth"], s["tags"]["right"]), (1, 1))      # placeholder tags not scored
        self.assertEqual(s["valves"]["per_pump"][0]["scene_valves"], 1)
        m = s["matching"]
        self.assertEqual((m["equipment_right"], m["equipment_wrong"]), (1, 1))  # B is P1's duplicate, not P2
        self.assertEqual((m["valves_right"], m["valves_wrong"]), (1, 0))

    def test_tag_on_the_wrong_item_is_wrong(self):
        scene = Graph(source="scene", nodes=[
            Node(id="A", category="equipment", type="pump", position=[0, 0, 0]),
            Node(id="B", category="equipment", type="pump", tag="P-1", position=[0, 2, 0])])
        self.assertEqual(score(scene, TRUTH)["tags"]["right"], 0)


if __name__ == "__main__":
    unittest.main()
