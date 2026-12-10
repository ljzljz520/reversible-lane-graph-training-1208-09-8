"""Half-open legal intervals, boundary semantics and safe schedule merges."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tidalnet.model import Edge, GraphData  # noqa: E402
from tidalnet.schedule import (  # noqa: E402
    SeatClaim,
    conservative_merge,
    earliest_entry,
    is_legal,
    normalize_windows,
    resolve_authoritative,
    tidal_windows,
)
from tidalnet.training import build_seat_claims  # noqa: E402

FLIP = 27000.0


def tidal_edge(eid: int, role: int, flip: float = FLIP) -> Edge:
    return Edge(id=eid, u=0, v=1, tt=10.0, windows=tidal_windows(flip)[role],
                segment="C1", role=role)


class TestWindowSemantics(unittest.TestCase):
    def test_half_open_boundary_belongs_to_new_regime(self):
        w = tidal_windows(FLIP)
        self.assertEqual(w[0], ((0.0, FLIP),))
        self.assertEqual(w[1], ((FLIP, 86400.0),))
        self.assertTrue(is_legal(w[0], FLIP - 1e-6))
        self.assertFalse(is_legal(w[0], FLIP))
        self.assertFalse(is_legal(w[0], FLIP + 1))
        self.assertFalse(is_legal(w[1], FLIP - 1))
        self.assertTrue(is_legal(w[1], FLIP))  # exact reversal second
        self.assertTrue(is_legal(w[1], FLIP + 1))

    def test_earliest_entry_waiting(self):
        windows = ((0.0, 100.0), (200.0, 300.0))
        self.assertEqual(earliest_entry(windows, 50.0), 50.0)
        self.assertEqual(earliest_entry(windows, 150.0), 200.0)
        self.assertEqual(earliest_entry(windows, 100.0), 200.0)
        self.assertIsNone(earliest_entry(windows, 300.0))
        self.assertIsNone(earliest_entry(windows, 900.0))

    def test_normalize_merges_and_drops_empty(self):
        out = normalize_windows([(300, 400), (0, 100), (90, 200), (50, 50), (250, 350)])
        self.assertEqual(out, ((0.0, 200.0), (250.0, 400.0)))
        self.assertEqual(normalize_windows(None), ())

    def test_is_legal_requires_entry_at_requested_time(self):
        self.assertTrue(is_legal(((0.0, FLIP),), 26999.5))
        # A time that only becomes legal after waiting is not a legal entry now.
        self.assertFalse(is_legal(((100.0, 200.0),), 50.0))


class TestConservativeSafety(unittest.TestCase):
    """The hard invariant: merged legal => authoritative base legal."""

    def test_skewed_morning_seat_cannot_widen_role0_ban(self):
        e = tidal_edge(0, 0)  # legal [0, FLIP)
        claim = SeatClaim("seat-A", e.id, ((0.0, FLIP + 5.0),),
                          inferred_flip=FLIP + 5.0, clock_skew_s=5.0)
        merged, conflicts = conservative_merge(e.windows, [claim])
        self.assertEqual(merged, ((0.0, FLIP),))  # intersection keeps truth
        self.assertTrue(conflicts)
        for t in (FLIP + 0.5, FLIP + 2.0, FLIP + 4.5):
            self.assertTrue(is_legal(claim.claimed_windows, t))
            self.assertFalse(is_legal(e.windows, t))
            self.assertFalse(is_legal(merged, t), "merged schedule widened a ban")

    def test_skewed_afternoon_seat_cannot_widen_role1_ban(self):
        e = tidal_edge(1, 1)  # legal [FLIP, 86400)
        claim = SeatClaim("seat-B", e.id, ((FLIP - 3.0, 86400.0),),
                          inferred_flip=FLIP - 3.0, clock_skew_s=-3.0)
        merged, conflicts = conservative_merge(e.windows, [claim])
        self.assertEqual(merged, ((FLIP, 86400.0),))
        self.assertTrue(conflicts)
        for t in (FLIP - 2.5, FLIP - 1.0, FLIP - 0.5):
            self.assertTrue(is_legal(claim.claimed_windows, t))
            self.assertFalse(is_legal(e.windows, t))
            self.assertFalse(is_legal(merged, t))

    def test_scan_implication_under_extreme_skew(self):
        for role, skew in ((0, 60.0), (1, -60.0)):
            e = tidal_edge(role, role)
            claimed = tidal_windows(FLIP + skew)[role]
            claim = SeatClaim(f"seat-{role}", e.id, claimed,
                              inferred_flip=FLIP + skew, clock_skew_s=skew)
            merged, _ = conservative_merge(e.windows, [claim])
            for t in range(int(FLIP) - 180, int(FLIP) + 181):
                if is_legal(merged, float(t)):
                    self.assertTrue(
                        is_legal(e.windows, float(t)),
                        f"role {role}: merged marked {t} passable but base bans it",
                    )

    def test_resolve_authoritative_never_changes_windows(self):
        e = tidal_edge(0, 0)
        g = GraphData(edges=[e], flip_s=FLIP)
        claims = build_seat_claims(g, "seat-A-morning", FLIP + 5.0)
        self.assertEqual(len(claims), 1)
        base_out, conflicts = resolve_authoritative(e.windows, claims)
        self.assertEqual(tuple(base_out), tuple(e.windows))
        self.assertTrue(conflicts and conflicts[0]["widens_banned"])
        self.assertEqual(conflicts[0]["resolution"],
                         "authoritative base interval retained; claim logged")


if __name__ == "__main__":
    unittest.main(verbosity=2)
