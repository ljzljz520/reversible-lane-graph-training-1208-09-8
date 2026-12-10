import sys, time, json
sys.path.insert(0, "/workspace")
from tidalnet.cext import NativeEngine
from tidalnet.bench import build_workload
from pathlib import Path

binp = "/workspace/data/big_map_402x250.tnb"
meta = json.loads(Path(binp.replace(".tnb", ".meta.json")).read_text())
stations = meta["stations"]; flip = float(meta.get("flip_s", 27000))
wl = build_workload(stations, 5000, seed=777, flip_s=flip)
chunk = wl[0::4]  # same round-robin chunk as worker 0

eng = NativeEngine(binp)
# warm
eng.query(stations[0], stations[1], flip - 1000)

N = len(chunk)
t_loop = time.perf_counter()
sum_call_ns = 0
n_idx = n_td = 0
path_lens = []
for o, d, t, reg in chunk:
    t0 = time.perf_counter_ns()
    r = eng.query(o, d, t)
    sum_call_ns += time.perf_counter_ns() - t0
    if r["status"] == "ok":
        if r["via_index"]: n_idx += 1
        else: n_td += 1
        path_lens.append(len(r["edges"]))
t_wall = time.perf_counter() - t_loop
path_lens.sort()
print(f"chunk N={N} wall={t_wall:.3f}s sum_call={sum_call_ns/1e9:.3f}s "
      f"loop_overhead={(t_wall-sum_call_ns/1e9):.3f}s")
print(f"idx={n_idx} td={n_td} path_len p50={path_lens[len(path_lens)//2]} "
      f"p95={path_lens[int(0.95*len(path_lens))]} max={path_lens[-1]} mean={sum(path_lens)/len(path_lens):.1f}")
print(f"per-query wall avg={t_wall/N*1000:.3f}ms")
eng.close()
