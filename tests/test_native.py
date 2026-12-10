"""Native C++ core: oracle parity, compact fast path, A* toggle, v1 binary."""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tidalnet.cext import NativeEngine, native_available  # noqa: E402
from tidalnet.model import BIN_MAGIC_V1, GraphData  # noqa: E402
from tidalnet.service import Engine  # noqa: E402

DATA = ROOT / "data"


@unittest.skipUnless(native_available(), "native core unavailable (g++ required)")
class TestNativeCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = GraphData.read_json(DATA / "demo_map.json")
        cls.trips = json.loads((DATA / "measured_trips.json").read_text(
            encoding="utf-8"))["trips"]
        cls.engine = Engine(cls.graph, use_native=True, label="unittest")
        assert cls.engine.native is not None  # native core must load in this env

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_native_exact_matches_python_oracle_on_all_90_trips(self):
        max_diff = 0.0
        for tr in self.trips:
            o, d, t = tr["origin_id"], tr["destination_id"], float(tr["depart_s"])
            rn = self.engine.query(o, d, t, exact=True)
            rp = self.engine.route_td_python(o, d, t)
            self.assertEqual(rn.status, "ok", tr["trip_id"])
            self.assertEqual(rp.status, "ok", tr["trip_id"])
            max_diff = max(max_diff, abs(rn.duration - rp.duration))
        self.assertLess(max_diff, 1e-6)

    def test_fast_matches_full_hybrid_query(self):
        checked = 0
        for tr in self.trips[::4]:  # 23 station-pair samples across regimes
            o, d, t = tr["origin_id"], tr["destination_id"], float(tr["depart_s"])
            fast = self.engine.native.fast(o, d, t)
            full = self.engine.query(o, d, t)
            self.assertEqual(fast["status"], "ok", tr["trip_id"])
            self.assertEqual(full.status, "ok", tr["trip_id"])
            self.assertAlmostEqual(fast["duration"], full.duration, delta=1e-6,
                                   msg=tr["trip_id"])
            self.assertAlmostEqual(fast["arrival"], full.arrival, delta=1e-6)
            checked += 1
        self.assertGreaterEqual(checked, 20)

    def test_astar_toggle_preserves_optimum(self):
        eng = self.engine.native
        self.assertEqual(eng.set_heuristic(True), 1)  # demo is a pure 9x6 grid
        probes = [(4, 40, 26700.0), (4, 40, 27000.0), (4, 40, 27600.0),
                  (0, 53, 26500.0), (53, 0, 27500.0), (1, 52, 26999.0),
                  (12, 30, 27001.0), (7, 47, 26000.0), (44, 9, 27100.0),
                  (2, 50, 26800.0), (33, 21, 27200.0), (10, 44, 26900.0)]
        for o, d, t in probes:
            off = eng.query_td(o, d, t)
            eng.set_heuristic(False)
            on_off = eng.query_td(o, d, t)
            eng.set_heuristic(True)
            on = eng.query_td(o, d, t)
            self.assertEqual(off["status"], "ok", (o, d, t))
            self.assertAlmostEqual(on_off["duration"], off["duration"], delta=1e-9,
                                   msg=f"heuristic off {o}->{d} @{t}")
            self.assertAlmostEqual(on["duration"], off["duration"], delta=1e-9,
                                   msg=f"heuristic on {o}->{d} @{t}")

    def test_v1_binary_still_readable(self):
        # Synthesize a TNBN0001 file (no trailing grid hint) and query it.
        g = self.graph
        with tempfile.NamedTemporaryFile(suffix=".tnb", delete=False) as f:
            path = f.name
            f.write(BIN_MAGIC_V1)
            f.write(struct.pack("<iii", g.n, g.m, len(g.stations)))
            for e in g.edges:
                f.write(struct.pack("<iidi", e.u, e.v, e.tt, len(e.windows)))
                for lo, hi in e.windows:
                    f.write(struct.pack("<dd", lo, hi))
            for sid in g.stations:
                f.write(struct.pack("<i", sid))
        try:
            old = NativeEngine(path)
            try:
                r = old.query_td(4, 40, 26700.0)
                ref = self.engine.query(4, 40, 26700.0, exact=True)
                self.assertEqual(r["status"], "ok")
                self.assertAlmostEqual(r["duration"], ref.duration, delta=1e-6)
                self.assertEqual(old.n_nodes, 54)
                self.assertEqual(old.n_edges, 186)
            finally:
                old.close()
        finally:
            pathlib.Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
