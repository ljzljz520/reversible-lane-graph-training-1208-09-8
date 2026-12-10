"""Late announcements: patch merge, version counts and full re-verification."""
from __future__ import annotations

import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tidalnet.announcements import apply_announcements, reverify_routes  # noqa: E402
from tidalnet.model import GraphData  # noqa: E402
from tidalnet.router import PyRouter  # noqa: E402
from tidalnet.schedule import is_legal  # noqa: E402

DATA = ROOT / "data"


class TestAnnouncementMerge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = GraphData.read_json(DATA / "demo_map.json")
        cls.anns = json.loads((DATA / "announcements.json").read_text(
            encoding="utf-8"))["announcements"]
        cls.trips = json.loads((DATA / "measured_trips.json").read_text(
            encoding="utf-8"))["trips"]
        cls.scenarios = json.loads((DATA / "scenarios.json").read_text(
            encoding="utf-8"))["scenarios"]
        cls.v2 = apply_announcements(cls.graph, cls.anns)

    def test_patch_counts(self):
        v2 = self.v2
        # ANN-001 overrides 2 arcs; ANN-002 shifts 16 C2 arcs -> 18 changed.
        self.assertEqual(len(v2.changed_edge_ids), 18)
        self.assertIn(44, v2.changed_edge_ids)
        self.assertIn(45, v2.changed_edge_ids)
        # ANN-003 appends the bidirectional diagonal bypass.
        self.assertEqual(v2.added_edge_ids, [186, 187])
        self.assertEqual(len(v2.graph.edges), 188)
        self.assertEqual(len(v2.graph.nodes), 54)  # no new nodes
        self.assertEqual(len(v2.shifted_segments), 1)
        shift = v2.shifted_segments[0]
        self.assertEqual(shift["announcement"], "ANN-002")
        self.assertEqual(shift["segment"], "C2-Midtown")
        self.assertEqual(shift["new_flip_s"], 28800.0)
        self.assertEqual(shift["edges"], 16)

    def test_closure_windows_and_shifted_regime(self):
        e44 = self.v2.graph.edges[44]
        self.assertEqual(e44.windows, ((0.0, 30600.0),))
        self.assertEqual(self.v2.graph.edges[45].windows, ((0.0, 30600.0),))
        # C2 role-0 arcs now run until 08:00 (28800), role-1 from then on.
        c2_role0 = [e for e in self.v2.graph.edges
                    if e.segment == "C2-Midtown" and e.role == 0]
        c2_role1 = [e for e in self.v2.graph.edges
                    if e.segment == "C2-Midtown" and e.role == 1]
        self.assertTrue(c2_role0 and c2_role1)
        for e in c2_role0:
            self.assertEqual(e.windows, ((0.0, 28800.0),))
        for e in c2_role1:
            self.assertEqual(e.windows, ((28800.0, 86400.0),))
        # The new bypass is always open and connects the ANN-003 endpoints.
        bypass = self.v2.graph.edges[186]
        self.assertEqual((bypass.u, bypass.v), (12, 23))
        self.assertEqual(bypass.tt, 11.0)
        self.assertTrue(is_legal(bypass.windows, 40000.0))
        self.assertEqual(self.v2.graph.edges[187].u, 23)

    def test_base_graph_untouched_by_patch(self):
        self.assertEqual(self.graph.edges[44].windows,
                         self.graph.edges[44].windows)  # object intact
        self.assertEqual(len(self.graph.edges), 186)
        self.assertNotEqual(self.graph.edges[44].windows, ((0.0, 30600.0),))

    def test_reverify_110_routes_all_valid_under_v2(self):
        items = []
        for tr in self.trips:
            items.append({"trip_id": tr["trip_id"], "kind": "measured90",
                          "origin_id": tr["origin_id"],
                          "destination_id": tr["destination_id"],
                          "depart_s": tr["depart_s"]})
        for s in self.scenarios:
            items.append({"trip_id": s["scenario_id"], "kind": s["kind"],
                          "origin_id": s["origin_id"],
                          "destination_id": s["destination_id"],
                          "depart_s": s["depart_s"]})
        ann1 = self.anns[0]
        eff1 = float(ann1["effective_s"])
        for eid_str in ann1["edge_windows"]:
            e = self.graph.edges[int(eid_str)]
            items.append({"trip_id": f"ANN1-TARGET-{eid_str}",
                          "kind": "announcement-target",
                          "origin_id": e.u, "destination_id": e.v,
                          "depart_s": eff1 + 600})
        self.assertEqual(len(items), 110)

        py_old = PyRouter(self.graph)
        py_new = PyRouter(self.v2.graph)

        def route_fn(g, o, d, t):
            return py_new.route(o, d, t) if g is self.v2.graph else py_old.route(o, d, t)

        rep = reverify_routes(self.graph, self.v2, items, route_fn)
        self.assertEqual(rep["total_routes"], 110)
        self.assertEqual(rep["invalid_under_new_version"], 0)
        self.assertGreater(rep["affected"], 0)
        self.assertGreater(rep["replanned"], 0)
        # Every new-version answer is genuinely legal on its propagated entries.
        for row in rep["rows"]:
            self.assertTrue(row["new_valid_under_version"], row["ref"])
        targets = [r for r in rep["rows"] if str(r["ref"]).startswith("ANN1-TARGET")]
        self.assertEqual(len(targets), 2)
        for r in targets:
            self.assertTrue(r["route_changed"])
            self.assertTrue(r["new_valid_under_version"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
