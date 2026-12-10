"""Hand-built graphs proving per-edge propagated times and direction reversal."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tidalnet.model import Edge, GraphData, Node  # noqa: E402
from tidalnet.router import PyRouter  # noqa: E402
from tidalnet.schedule import is_legal, tidal_windows  # noqa: E402

F = 1000.0


def _nodes():
    return [Node(i, f"n{i}", 0.0, 0.0) for i in range(7)]


def _flip_corridor_graph() -> GraphData:
    """Corridor 0->1->2->3 is the pre-flip role-0 direction ([0, F)).

    A always-open parallel chain 0->4->5->3 (12s per edge) is the escape
    route once the corridor closes mid-trip. Reverse role-1 arcs 3->2->1->0
    open exactly at F.
    """
    w0 = tidal_windows(F)[0]
    w1 = tidal_windows(F)[1]
    always = ((0.0, 86400.0),)
    edges = [
        Edge(0, 0, 1, 10.0, w0, segment="C", role=0),
        Edge(1, 1, 2, 10.0, w0, segment="C", role=0),
        Edge(2, 2, 3, 10.0, w0, segment="C", role=0),
        Edge(3, 0, 4, 12.0, always),
        Edge(4, 4, 5, 12.0, always),
        Edge(5, 5, 3, 12.0, always),
        Edge(6, 3, 2, 10.0, w1, segment="C", role=1),
        Edge(7, 2, 1, 10.0, w1, segment="C", role=1),
        Edge(8, 1, 0, 10.0, w1, segment="C", role=1),
    ]
    return GraphData(_nodes(), edges, stations=[0, 3], name="hand-flip", flip_s=F)


class TestMidTripReversal(unittest.TestCase):
    def setUp(self):
        self.g = _flip_corridor_graph()
        self.r = PyRouter(self.g)

    def test_departure_legal_but_next_edge_closes_at_boundary(self):
        # Depart at 990: first corridor edge is entered legally, arrives node 1
        # exactly at F; the next corridor edge is already closed -> parallel.
        res = self.r.route(0, 3, 990.0)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.edges, [3, 4, 5])
        self.assertAlmostEqual(res.duration, 36.0, places=6)
        self.assertAlmostEqual(res.arrival, 1026.0, places=6)
        for eid, ent in zip(res.edges, res.entries):
            self.assertTrue(is_legal(self.g.edges[eid].windows, ent))

    def test_departure_five_seconds_before_flip_still_diverts(self):
        res = self.r.route(0, 3, 995.0)  # edge0 exit = 1005, corridor dead
        self.assertEqual(res.edges, [3, 4, 5])
        self.assertAlmostEqual(res.duration, 36.0, places=6)

    def test_exact_reversal_second_uses_new_regime(self):
        res = self.r.route(0, 3, F)
        self.assertEqual(res.edges, [3, 4, 5])
        # Reverse direction is now open for the opposite OD.
        rev = self.r.route(3, 0, F + 10.0)
        self.assertEqual(rev.status, "ok")
        self.assertEqual(rev.edges, [6, 7, 8])
        self.assertAlmostEqual(rev.duration, 30.0, places=6)
        for eid, ent in zip(rev.edges, rev.entries):
            self.assertGreaterEqual(ent, F - 1e-9)
            self.assertTrue(is_legal(self.g.edges[eid].windows, ent))

    def test_frozen_departure_direction_is_proven_invalid(self):
        frozen = self.r.frozen_route(0, 3, 990.0)
        self.assertEqual(frozen.status, "ok")
        # Static freeze picks the shorter all-role-0 corridor (30s).
        self.assertEqual(frozen.edges, [0, 1, 2])
        _, valid, violations = self.r.validate_edges(frozen.edges, 990.0)
        self.assertFalse(valid)
        self.assertTrue(any("edge 1" in v for v in violations))
        live = self.r.route(0, 3, 990.0)
        self.assertNotEqual(live.edges, frozen.edges)

    def test_route_that_never_crosses_uses_corridor(self):
        # Depart early enough that all three corridor entries precede F:
        # t=960 -> entries 960, 970, 980, arrival 990.
        res = self.r.route(0, 3, 960.0)
        self.assertEqual(res.edges, [0, 1, 2])
        self.assertAlmostEqual(res.duration, 30.0, places=6)
        for ent in res.entries:
            self.assertLess(ent, F)


class TestWaitingAndBasic(unittest.TestCase):
    def test_td_dijkstra_waits_for_next_window(self):
        g = GraphData(
            [Node(0, "s", 0, 0), Node(1, "d", 1, 0)],
            [Edge(0, 0, 1, 5.0, ((0.0, 100.0), (200.0, 300.0)))],
        )
        res = PyRouter(g).route(0, 1, 150.0)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.edges, [0])
        self.assertEqual(res.entries[0], 200.0)
        self.assertAlmostEqual(res.arrival, 205.0)
        self.assertAlmostEqual(res.duration, 55.0)  # includes 50s wait
        self.assertTrue(is_legal(g.edges[0].windows, res.entries[0]))

    def test_unreachable_when_no_window_ever(self):
        g = GraphData(
            [Node(0, "s", 0, 0), Node(1, "d", 1, 0)],
            [Edge(0, 0, 1, 5.0, ((0.0, 10.0),))],
        )
        res = PyRouter(g).route(0, 1, 500.0)
        self.assertEqual(res.status, "unreachable")

    def test_same_origin_destination_zero_duration(self):
        g = _flip_corridor_graph()
        res = PyRouter(g).route(0, 0, 123.0)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.edges, [])
        self.assertEqual(res.duration, 0.0)

    def test_bad_args(self):
        g = _flip_corridor_graph()
        self.assertEqual(PyRouter(g).route(99, 0, 1.0).status, "bad_args")


if __name__ == "__main__":
    unittest.main(verbosity=2)
