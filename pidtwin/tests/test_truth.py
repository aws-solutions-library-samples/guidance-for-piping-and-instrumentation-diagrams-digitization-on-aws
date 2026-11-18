"""Run: .venv/bin/python -m unittest discover tests

Skid spec -> plant graph -> drawn sheet and answer key. No Bedrock calls.
"""
import unittest

try:
    import numpy as np  # noqa: F401

    from pidtwin.graph.draw import draw, item_connections, layout
    from pidtwin.graph.schema import Edge, Graph, Node
    from pidtwin.graph.validate import validate
    from pidtwin.scan.truth import agree_items, apply_answers, nominal, spec_graph
except ImportError:  # pip install -e '.[scan]'
    raise unittest.SkipTest("scan extras not installed")


def line(*items, shared=False, goes_to=None, size=None):
    return {"items": [dict(zip(("kind", "type", "tag"), i + (None,) * (3 - len(i)))) for i in items],
            "shared": shared, "goes_to": goes_to, "size": size}


def pump(pid, y, suction, discharge, other=(), tag=None):
    return {"id": pid, "tag": tag, "type": "end-suction centrifugal pump", "position": [0, y, 0],
            "suction": suction, "discharge": discharge, "other": list(other)}


def by_tag(g, t):
    return next(n for n in g.nodes if n.tag == t)


class TestSpecGraph(unittest.TestCase):
    def setUp(self):
        self.spec = {"pumps": [
            pump("pump1", 0, line(("valve", "gate valve", "HV-1"), ("fitting", "y-strainer")),
                 line(("valve", "check valve"), ("valve", "gauge root valve"), ("instrument", "pressure gauge"),
                      ("valve", "vent valve"), goes_to="rises to the overhead rack"), tag="P501B"),
            pump("pump2", 1.2, line(("valve", "gate valve"), shared=True),
                 line(("valve", "check valve"), shared=True)),
            pump("pump3", 2.4, line(("valve", "gate valve"), shared=True),
                 line(("valve", "check valve"), shared=True))],
            "groups": [["pump2", "pump3"]]}
        self.g = spec_graph(self.spec)

    def test_validates_cleanly(self):
        self.assertEqual([i for i in validate(self.g) if i.level != "info"], [])

    def test_suction_chain_runs_from_the_pump_outward(self):
        adj, by = self.g.adjacency(), self.g.by_id()
        hv = by_tag(self.g, "HV-1")
        # HV-1 sits between the pump and the strainer, one pipe segment either side
        two_hops = {y for x in adj[hv.id] for y in adj[x] if y != hv.id}
        self.assertEqual({by[x].category for x in two_hops}, {"equipment", "fitting"})

    def test_gauge_hangs_off_the_line_by_impulse_with_its_root_valve_recorded(self):
        gauge = next(n for n in self.g.nodes if n.category == "instrument")
        self.assertTrue(gauge.attrs["root_valve"])
        e = [e for e in self.g.edges if gauge.id in (e.src, e.dst)]
        self.assertEqual([x.kind for x in e], ["impulse"])
        self.assertNotIn("gauge root valve", [n.type for n in self.g.nodes])

    def test_vent_valve_is_a_branch_to_an_open_end(self):
        vent = next(n for n in self.g.nodes if n.type == "vent valve")
        cats = sorted(self.g.by_id()[x].category for x in self.g.adjacency()[vent.id])
        self.assertEqual(cats, ["end", "tee"])

    def test_shared_header_joins_the_group_with_one_real_tee(self):
        tees = [n for n in self.g.nodes if n.category == "tee"]
        for t in tees:
            self.assertGreaterEqual(len(self.g.adjacency(("process",))[t.id]), 3, t.id)
        heads = sorted(n.text for n in self.g.nodes if n.category == "end" and "HEADER" in (n.text or ""))
        self.assertEqual(heads, ["DISCHARGE HEADER", "SUCTION HEADER"])

    def test_unshared_line_leaves_the_skid_with_its_destination(self):
        self.assertIn("TO PIPE RACK", {n.text for n in self.g.nodes if n.category == "end"})

    def test_reviewed_tag_survives_and_unread_pumps_get_a_drawing_tag(self):
        tags = sorted(n.tag for n in self.g.nodes if n.category == "equipment")
        self.assertEqual(tags, ["P501B", "PUMP-2", "PUMP-3"])

    def test_nominal_sizes(self):
        self.assertEqual(nominal('2" (approx.)'), '2"')
        self.assertEqual(nominal("1-1/2 in"), '1-1/2"')
        self.assertIsNone(nominal("about 2-3 in"))       # a range was not judged
        self.assertIsNone(nominal(None))


I = lambda k, t=None: {"kind": k, "type": t}


class TestConsensus(unittest.TestCase):
    def test_agreed_items_keep_a_type_only_when_both_name_it(self):
        ag, dis = agree_items([I("valve", "gate valve"), I("instrument", "pressure gauge")],
                              [I("valve", "globe valve"), I("instrument", "gauge")])
        self.assertEqual([(x["kind"], x["type"]) for x in ag], [("valve", None), ("instrument", "gauge")])
        self.assertEqual(dis, [])

    def test_alignment_prefers_matching_types(self):
        """Pairing the reducer with the strainer was the first version's mistake on pump 5."""
        ag, dis = agree_items([I("fitting", "concentric reducer"), I("fitting", "basket strainer"), I("valve", "ball valve")],
                              [I("fitting", "Y strainer"), I("valve", "isolation valve")])
        self.assertEqual([(x["kind"], x["type"]) for x in ag], [("fitting", "strainer"), ("valve", None)])
        self.assertEqual([d["type"] for d in dis], ["concentric reducer"])

    def test_non_pid_fittings_are_ignored(self):
        ag, dis = agree_items([I("fitting", "tee on the riser"), I("valve", "gate")], [I("fitting", "spool piece"), I("valve", "gate")])
        self.assertEqual(len(ag), 1)
        self.assertEqual(dis, [])


class TestAnswers(unittest.TestCase):
    def spec(self):
        side = lambda n, shared=False: {"items": [{"kind": "valve", "type": None, "verified": "models"}] * n,
                                        "shared": shared, "goes_to": None, "size": None}
        return {"pumps": [{"id": "pump1", "tag": None, "position": [0, 0, 0], "suction": side(1), "discharge": side(2)},
                          {"id": "pump2", "tag": None, "position": [0, 1, 0], "suction": side(1), "discharge": side(1)},
                          {"id": "pump3", "tag": None, "position": [0, 2, 0], "suction": side(1), "discharge": side(1)}],
                "groups": [], "unassigned_sign": "P601B"}

    def test_person_decides_pumps_signs_and_headers(self):
        ans = {"pumps": {"pump1": {"is_pump": "yes", "suction": {"joins": "no", "handwheels": 1},
                                   "discharge": {"joins": "yes", "handwheels": 3}},
                         "pump2": {"is_pump": "yes", "suction": {"joins": "can't tell"}, "discharge": {"joins": "yes"}},
                         "pump3": {"is_pump": "no"}},
               "sign": "pump2", "answered": "now"}
        out = apply_answers(self.spec(), ans)
        self.assertEqual([p["id"] for p in out["pumps"]], ["pump1", "pump2"])
        p1, p2 = out["pumps"]
        self.assertEqual(p2["tag"], "P601B")
        self.assertTrue(p1["discharge"]["shared"])
        self.assertEqual(p1["discharge"]["shared_source"], "human")
        self.assertTrue(p1["suction"]["valves_confirmed"])           # counted 1, models agreed on 1
        self.assertFalse(p1["discharge"]["valves_confirmed"])        # counted 3, models agreed on 2
        self.assertEqual(p1["suction"]["items"][0]["verified"], "models+human")
        self.assertEqual([i["verified"] for i in p1["discharge"]["items"]], ["models", "models", "human"])

    def test_person_counting_fewer_valves_keeps_the_models_but_says_so(self):
        ans = {"pumps": {"pump1": {"is_pump": "yes", "suction": {"handwheels": 1}, "discharge": {"handwheels": 0}},
                         "pump2": {"is_pump": "no"}, "pump3": {"is_pump": "no"}}, "answered": "now"}
        p1 = apply_answers(self.spec(), ans)["pumps"][0]
        self.assertEqual([i["verified"] for i in p1["discharge"]["items"]], ["models, person counted fewer"] * 2)

    def test_headers_come_from_the_persons_answers_not_the_draft(self):
        """The draft had no shared suction for the small pump row; the person said two of them share."""
        ans = {"pumps": {"pump1": {"is_pump": "yes", "suction": {"joins": "yes"}, "discharge": {"joins": "no"}},
                         "pump2": {"is_pump": "yes", "suction": {"joins": "yes"}, "discharge": {"joins": "no"}},
                         "pump3": {"is_pump": "yes", "suction": {"joins": "no"}, "discharge": {"joins": "no"}}},
               "answered": "now"}
        out = apply_answers(self.spec(), ans)
        self.assertEqual(out["groups"], [["pump1", "pump2", "pump3"]])
        g = spec_graph(out)
        self.assertEqual(sorted(n.text for n in g.nodes if n.category == "end" and "HEADER" in (n.text or "")),
                         ["SUCTION HEADER"])

    def test_graph_carries_the_verification_level(self):
        ans = {"pumps": {"pump1": {"is_pump": "yes", "suction": {"handwheels": 1}, "discharge": {"handwheels": 0}},
                         "pump2": {"is_pump": "no"}, "pump3": {"is_pump": "no"}}, "answered": "now"}
        g = spec_graph(apply_answers(self.spec(), ans))
        levels = sorted(str(n.attrs.get("verified")) for n in g.nodes if n.category == "valve")
        self.assertEqual(levels, ["models+human", "models, person counted fewer", "models, person counted fewer"])


class TestDraft(unittest.TestCase):
    """The draft command's wiring, with the model calls stubbed: pumps -> two traces -> check page."""

    def test_both_traces_see_the_same_photos_and_the_page_is_written(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        from pidtwin.scan import truth
        from pidtwin.scan.cloud import Cloud
        gate = {"kind": "valve", "type": "gate valve", "tag": None}
        answer = {"suction": {"items": [gate], "size": "4\"", "goes_to": "header"},
                  "discharge": {"items": [], "size": "3\"", "goes_to": "rack"}}
        calls = []

        def trace(pumps, e57, tree, out, model, views=None, **kw):
            calls.append((model, views))
            return ([{"pump": p["id"], "casing": p["position"], "motor": None, "views": [7, 9], "answer": answer,
                      "model": model} for p in pumps], model, {})

        pumps = [{"id": "pump1", "position": [1.0, 2.0, 0.5], "type": "pump", "panoramas": [7, 9]}]
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(truth, "find_pumps", return_value=(pumps, pumps, "m", {})), \
                mock.patch.object(truth, "trace_pumps", side_effect=trace), \
                mock.patch("pidtwin.digitize.pipeline.cost", return_value=0.1):
            spec, usd = truth.draft("site.e57", Cloud(np.zeros((8, 3), np.float32)), ([0, 0, 0], [3, 3, 2]), d,
                                    log=lambda *_: None)
            self.assertTrue((Path(d) / "check.html").exists())
            self.assertTrue((Path(d) / "skid.consensus.json").exists())
        self.assertEqual([m for m, _ in calls], ["Opus", "Sonnet"])
        self.assertEqual(calls[1][1], {"pump1": [7, 9]})            # the second model sees the first's photos
        self.assertEqual([i["type"] for i in spec["pumps"][0]["suction"]["items"]], ["gate"])   # agreed base type
        self.assertAlmostEqual(usd, 0.3)

    def test_no_pumps_is_an_error(self):
        import tempfile
        from unittest import mock
        from pidtwin.scan import truth
        from pidtwin.scan.cloud import Cloud
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(truth, "find_pumps", return_value=([], [], "m", {})), \
                mock.patch("pidtwin.digitize.pipeline.cost", return_value=0.0), self.assertRaises(ValueError):
            truth.draft("site.e57", Cloud(np.zeros((8, 3), np.float32)), ([0, 0, 0], [3, 3, 2]), d, log=lambda *_: None)


class TestDraw(unittest.TestCase):
    def test_answer_key_connects_items_through_tees_and_names_ends(self):
        N = lambda i, c, p, **k: Node(id=i, category=c, attrs={"site_position": p}, **k)
        g = Graph(nodes=[N("P1", "equipment", [0, 0], type="pump", tag="P-1"), N("a", "pipe", [1, 0]),
                         N("T1", "tee", [2, 0]), N("b", "pipe", [3, 0]), N("X1", "end", [4, 0], text="TO RACK"),
                         N("c", "pipe", [2, 1]), N("PI", "instrument", [2, 2], tag="PI-1")],
                  edges=[Edge(src="P1", dst="a"), Edge(src="a", dst="T1"), Edge(src="T1", dst="b"),
                         Edge(src="b", dst="X1"), Edge(src="T1", dst="c", kind="impulse"),
                         Edge(src="c", dst="PI", kind="impulse")])
        _, key = draw(g)
        self.assertEqual(sorted(map(tuple, key["connections"])), [("P-1", "PI-1"), ("P-1", "TO RACK")])
        self.assertEqual(key["equipment"], ["P-1"])
        self.assertEqual(key["instruments"], ["PI-1"])
        self.assertTrue(all(n.bbox for n in g.nodes if n.category in ("equipment", "instrument", "end")))

    def test_layout_keeps_symbols_apart(self):
        g = Graph(nodes=[Node(id=f"v{i}", category="valve", attrs={"site_position": [i * 0.01, 0]}) for i in range(6)])
        pos = layout(g)
        pts = list(pos.values())
        gaps = [((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for i, a in enumerate(pts) for b in pts[i + 1:]]
        self.assertGreater(min(gaps), 40)


if __name__ == "__main__":
    unittest.main()
