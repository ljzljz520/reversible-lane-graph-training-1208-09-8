"""Quick ABI/semantics smoke test for the native core (scratch)."""
import sys, tempfile, os
sys.path.insert(0, "/workspace")
from tidalnet.model import GraphData, Node, Edge
from tidalnet.cext import NativeEngine, result_to_route

T = 1000.0
g = GraphData(name="smoke", flip_s=T, nodes=[Node(0, "A", 0, 0), Node(1, "B", 100, 0), Node(2, "C", 200, 0)])
# A<->B tidal pair: 0->1 legal before T, 1->0 after T
g.edges = [
    Edge(0, 0, 1, 10.0, ((0.0, T),), segment="S1", role=0),
    Edge(1, 1, 0, 10.0, ((T, 86400.0),), segment="S1", role=1),
    # B->C always open parallel-ish
    Edge(2, 1, 2, 5.0, ((0.0, 86400.0),)),
    Edge(3, 2, 1, 5.0, ((0.0, 86400.0),)),
    # A->C direct slow all-day
    Edge(4, 0, 2, 60.0, ((0.0, 86400.0),)),
]
g.stations = [0, 2]
p = "/tmp/smoke.tnb"
g.write_binary(p)
eng = NativeEngine(p)
print("nodes/edges/stations:", eng.n_nodes, eng.n_edges, eng.n_stations)

for t in [900.0, 995.0, 1000.0, 1010.0, 5000.0]:
    r = eng.query(0, 2, t)
    rr = result_to_route(r, g)
    print(f"t={t:>7} hybrid status={r['status']} via={r.get('via_index')} "
          f"dur={rr.duration:.2f} edges={rr.edges} entries={[round(x,1) for x in rr.entries]} legal={rr.legal}")
    rt = eng.query_td(0, 2, t)
    print(f"        td      status={rt['status']} dur={rt.get('duration')} edges={rt.get('edges')}")

# Boundary exact second: at t=T the pre-flip arc must be banned
r = eng.query_td(0, 1, T)
print("at T exact 0->1 (pre-flip dir):", r["status"], r.get("edges"), "entries", r.get("entries"))
r = eng.query_td(1, 0, T)
print("at T exact 1->0 (post-flip dir):", r["status"], r.get("edges"), "entries", r.get("entries"))
eng.close()
print("SMOKE OK")
