"""Batch vs partition training: weighted-mean equivalence and 0.04 min gate."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tidalnet.model import GraphData  # noqa: E402
from tidalnet.schedule import is_legal  # noqa: E402
from tidalnet.training import (  # noqa: E402
    calibrate_pooled,
    compare_modes,
    train_batch,
    train_partition,
)


class TestTrainingConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ROOT / "data"
        cls.graph = GraphData.read_json(cls.data / "demo_map.json")
        import json

        cls.trips = json.loads(
            (cls.data / "measured_trips.json").read_text(encoding="utf-8")
        )["trips"]

    def test_pooled_calibration_counts(self):
        est = calibrate_pooled(self.trips)
        # Every measured edge observation contributes; weights are means.
        self.assertGreater(len(est.weights), 10)
        for eid, w in est.weights.items():
            self.assertGreater(w, 0)
            self.assertGreaterEqual(est.observations[eid], 1)

    def test_partition_weighted_merge_matches_pooled(self):
        batch = train_batch(self.graph, self.trips)
        part = train_partition(self.graph, self.trips, skews=(5.0, -3.0))
        self.assertEqual(len(part.seats), 2)
        total_records = sum(len(s.trip_ids) for s in part.seats)
        self.assertEqual(total_records, 90)
        seat_reports = part.schedule_merge_report["seats"]
        self.assertEqual(sum(s["records"] for s in seat_reports), 90)
        for eid, bw in batch.weights.items():
            pw = part.weights[eid]
            self.assertAlmostEqual(pw, bw, delta=1e-10)

    def test_compare_gate_zero_gap_and_0_04_min_tolerance(self):
        batch = train_batch(self.graph, self.trips)
        part = train_partition(self.graph, self.trips, skews=(5.0, -3.0))
        cmp = compare_modes(batch, part, tolerance_min=0.04)
        self.assertEqual(cmp["compared"], 90)
        self.assertTrue(cmp["pass"])
        self.assertLessEqual(cmp["max_gap_min"], 0.04)
        self.assertLessEqual(cmp["max_gap_s"], 2.4 + 1e-9)
        # Predictions are rounded to ms in the payload, so the algebraically
        # identical merges land on exactly the same reported durations.
        self.assertEqual(cmp["max_gap_s"], 0.0)
        self.assertTrue(all(r["gap_s"] == 0.0 for r in cmp["rows"]))

    def test_fit_quality_within_acceptance_thresholds(self):
        batch = train_batch(self.graph, self.trips)
        part = train_partition(self.graph, self.trips, skews=(5.0, -3.0))
        for outcome in (batch, part):
            self.assertLessEqual(outcome.fit["mae_s"], 3.0)
            self.assertLessEqual(outcome.fit["p95_abs_error_s"], 6.0)
            self.assertEqual(outcome.fit["n"], 90)
            self.assertGreaterEqual(outcome.fit["path_match_count"], 80)

    def test_skewed_seats_never_change_authoritative_windows(self):
        for skews in ((5.0, -3.0), (60.0, -60.0), (120.0, 120.0)):
            part = train_partition(self.graph, self.trips, skews=skews)
            for e in self.graph.edges:
                merged = part.graph.edges[e.id]
                self.assertEqual(tuple(merged.windows), tuple(e.windows),
                                 f"skew {skews} altered windows on edge {e.id}")
            # Second-by-second implication around the reversal.
            flip = float(self.graph.flip_s)
            for e in self.graph.edges:
                if e.segment is None:
                    continue
                mw = part.graph.edges[e.id].windows
                for t in range(int(flip) - 120, int(flip) + 121):
                    if is_legal(mw, float(t)):
                        self.assertTrue(is_legal(e.windows, float(t)))

    def test_conflicts_are_logged_not_applied(self):
        part = train_partition(self.graph, self.trips, skews=(60.0, -60.0))
        report = part.schedule_merge_report
        self.assertGreater(report["boundary_conflicts_rejected"], 0)
        self.assertIn("authoritative", report["policy"])
        for c in part.merge_conflicts:
            self.assertEqual(c["resolution"],
                             "authoritative base interval retained; claim logged")
            self.assertIn("seat", c)
            self.assertIn("edge_id", c)


if __name__ == "__main__":
    unittest.main(verbosity=2)
