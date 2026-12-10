import sys, time, json, random
sys.path.insert(0, "/workspace")
from tidalnet.cext import NativeEngine
from tidalnet.bench import build_workload
from pathlib import Path

binp = "/workspace/data/big_map_402x250.tnb"
meta = json.loads(Path(binp.replace(".tnb", ".meta.json")).read_text())
stations = meta["stations"]; flip = float(meta.get("flip_s", 27000))
wl = build_workload(stations, 5000, seed=777, flip_s=flip)
balanced = random.Random(878).sample(wl, len(wl))  # seed+101
chunk = balanced[0::4]

eng = NativeEngine(binp)
eng.query(stations[0], stations[1], flip - 1000)

idx_t = []; td_t = []
t_loop = time.perf_counter()
for o, d, t, reg in chunk:
    t0 = time.perf_counter_ns()
    r = eng.query(o, d, t)
    dt = (time.perf_counter_ns() - t0) / 1e6
    (idx_t if r.get("via_index") else td_t).append(dt)
wall = time.perf_counter() - t_loop
idx_t.sort(); td_t.sort()
print(f"balanced chunk N={len(chunk)} wall={wall:.3f}s")
print(f"INDEX n={len(idx_t)} sum={sum(idx_t)/1000:.3f}s avg={sum(idx_t)/len(idx_t):.4f}ms "
      f"p50={idx_t[len(idx_t)//2]:.4f} p95={idx_t[int(.95*len(idx_t))]:.4f} max={idx_t[-1]:.3f}")
print(f"TD    n={len(td_t)} sum={sum(td_t)/1000:.3f}s avg={sum(td_t)/len(td_t):.3f}ms "
      f"p50={td_t[len(td_t)//2]:.3f} p95={td_t[int(.95*len(td_t))]:.3f} max={td_t[-1]:.3f}")
# Now pure TD on the same fallback queries via exact entry
fb = [(o,d,t) for o,d,t,reg in chunk]  # rerun all through query_td for comparison
td2 = []
for o,d,t,reg in chunk:
    t0 = time.perf_counter_ns(); eng.query_td(o,d,t); td2.append((time.perf_counter_ns()-t0)/1e6)
td2.sort()
print(f"ALL-TD n={len(td2)} sum={sum(td2)/1000:.3f}s avg={sum(td2)/len(td2):.3f}ms p95={td2[int(.95*len(td2))]:.3f} max={td2[-1]:.3f}")
eng.close()
