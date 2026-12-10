"""Integrity of the shipped 90 measured trips, 18 scenarios and 3 announcements."""
from __future__ import annotations

import json
import pathlib
import sys
import unittest
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"


def load(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


class TestShippedFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph_doc = load("demo_map.json")
        cls.trips = load("measured_trips.json")["trips"]
        cls.scenarios = load("scenarios.json")["scenarios"]
        cls.anns = load("announcements.json")["announcements"]

    def test_demo_map_shape(self):
        g = self.graph_doc
        self.assertEqual(g["format"], "tidalnet-graph/1")
        self.assertEqual(len(g["nodes"]), 54)
        self.assertEqual(len(g["edges"]), 186)
        self.assertEqual(len(g["stations"]), 14)
        self.assertEqual(float(g["flip_s"]), 27000.0)
        self.assertEqual(g["meta"].get("nx"), 9)
        self.assertEqual(g["meta"].get("ny"), 6)

    def test_ninety_trips_with_full_fields_and_span(self):
        self.assertEqual(len(self.trips), 90)
        required = {"trip_id", "origin", "destination", "origin_id", "destination_id",
                    "depart_s", "path_edges", "edge_times_s", "measured_duration_s",
                    "regime"}
        ids = set()
        for t in self.trips:
            self.assertTrue(required <= set(t), f"{t.get('trip_id')} missing fields")
            self.assertNotIn(t["trip_id"], ids)
            ids.add(t["trip_id"])
            self.assertEqual(len(t["path_edges"]), len(t["edge_times_s"]))
            self.assertGreater(len(t["path_edges"]), 0)
            self.assertGreater(t["measured_duration_s"], 0)
            # Stored path is a contiguous directed walk in the demo graph.
            edges = {e["id"]: e for e in self.graph_doc["edges"]}
            nodes = {n["id"]: n for n in self.graph_doc["nodes"]}
            cur = t["origin_id"]
            self.assertEqual(cur, t["path_nodes"][0])
            for eid in t["path_edges"]:
                e = edges[eid]
                self.assertEqual(e["u"], cur)
                cur = e["v"]
            self.assertEqual(cur, t["destination_id"])
            self.assertEqual(t["path_nodes"][-1], t["destination_id"])
        counts = Counter(t["regime"] for t in self.trips)
        self.assertEqual(counts["before"], 40)
        self.assertEqual(counts["after"], 40)
        self.assertEqual(counts["boundary"], 10)

    def test_ten_crossing_scenarios(self):
        xs = [s for s in self.scenarios if s["kind"] == "depart_legal_hit_reversal"]
        self.assertEqual([s["scenario_id"] for s in xs], [f"X{i:02d}" for i in range(1, 11)])
        for s in xs:
            self.assertLess(s["depart_s"], s["reversal_s"])
            self.assertTrue(s["expect"]["td_path_valid"])
            self.assertTrue(s["expect"]["frozen_path_invalid"])
            fb = s["frozen_baseline"]
            self.assertFalse(fb["valid_under_real_times"])
            self.assertTrue(fb["violations"])
            self.assertGreater(len(s["reference_td"]["edges"]), 0)
            self.assertTrue(all(s["reference_td"]["legal"]))

    def test_eight_missed_entrance_scenarios(self):
        ps = [s for s in self.scenarios if s["kind"] == "missed_entrance_parallel"]
        self.assertEqual([s["scenario_id"] for s in ps], [f"P{i:02d}" for i in range(1, 9)])
        edge_by_id = {e["id"]: e for e in self.graph_doc["edges"]}
        for s in ps:
            # Some controls depart before the flip but reach the nominal
            # entrance only after it (prefix travel propagates arrival times).
            self.assertGreater(s["direct_entrance_s"], s["reversal_s"])
            self.assertAlmostEqual(
                s["direct_entrance_s"], s["depart_s"] + s.get("prefix_travel_s", 0.0),
                delta=0.05)
            self.assertGreater(s["miss_delta_s"], 0)
            e = edge_by_id[s["entrance_edge_id"]]
            # The nominal entrance arc's role-0 window ended at the flip.
            self.assertEqual(e["segment"], s["segment"])
            self.assertFalse(any(lo <= s["direct_entrance_s"] < hi
                                 for lo, hi in e["windows"]))
            self.assertFalse(s["direct_intent"]["valid_under_real_times"])
            self.assertTrue(s["direct_intent"]["violations"])
            ref = s["reference_td"]
            self.assertTrue(all(ref["legal"]))
            self.assertNotIn(s["entrance_edge_id"], ref["edges"])
            self.assertTrue(s["expect"]["uses_alternative_route"])

    def test_three_announcements(self):
        self.assertEqual([a["id"] for a in self.anns],
                         ["ANN-001", "ANN-002", "ANN-003"])
        by_id = {a["id"]: a for a in self.anns}
        self.assertEqual(by_id["ANN-001"]["kind"], "window_override")
        self.assertEqual(set(by_id["ANN-001"]["edge_windows"]), {"44", "45"})
        self.assertEqual(by_id["ANN-001"]["effective_s"], 30600.0)
        self.assertEqual(by_id["ANN-002"]["kind"], "tidal_flip_shift")
        self.assertEqual(by_id["ANN-002"]["segment"], "C2-Midtown")
        self.assertEqual(by_id["ANN-002"]["new_flip_s"], 28800.0)
        self.assertEqual(by_id["ANN-003"]["kind"], "edge_add")
        self.assertEqual(len(by_id["ANN-003"]["new_edges"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
