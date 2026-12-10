"""Performance gates: 400k directed edges, >=5000 station queries/s,
P95 < 100 ms both before and after the reversal (4-core shape)."""
from __future__ import annotations

import json
import random
import statistics
import threading
import time
import urllib.request
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from .generator import DEMO_FLIP_S, ensure_big_binary

_WORKER_ENGINE = None


def _init_worker(bin_path: str) -> None:
    global _WORKER_ENGINE
    from .cext import NativeEngine
    _WORKER_ENGINE = NativeEngine(bin_path)


def _run_chunk(chunk: list[tuple[int, int, float, str]]) -> tuple[list[dict[str, Any]], float]:
    eng = _WORKER_ENGINE
    out = []
    w0 = time.perf_counter()
    for o, d, t, regime in chunk:
        t0 = time.perf_counter_ns()
        r = eng.fast(o, d, t)
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        out.append({"ms": dt_ms, "regime": regime, "status": r["status"],
                    "via": bool(r.get("via_index")), "duration_s": r.get("duration")})
    return out, time.perf_counter() - w0


def build_workload(station_ids: list[int], n: int = 5000, seed: int = 777,
                   flip_s: float = DEMO_FLIP_S, *, near_boundary: bool = False
                   ) -> list[tuple[int, int, float, str]]:
    rng = random.Random(seed)
    s = list(station_ids)
    wl = []
    for i in range(n):
        a = rng.randrange(len(s))
        b = rng.randrange(len(s) - 1)
        if b >= a:
            b += 1
        o, d = s[a], s[b]
        if i % 2 == 0:
            if near_boundary:
                t = flip_s + rng.uniform(-3600, -1)
            else:
                t = flip_s + rng.uniform(-10800, -900)  # 04:30..07:15
            regime = "before"
        else:
            if near_boundary:
                t = flip_s + rng.uniform(1, 3600)
            else:
                t = flip_s + rng.uniform(900, 10800)    # 07:45..10:30
            regime = "after"
        wl.append((o, d, round(t, 3), regime))
    return wl


def _pct(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round(p * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def run_engine_bench(bin_path: str | Path, *, queries: int = 5000, workers: int = 4,
                     seed: int = 777, near_boundary: bool = False) -> dict[str, Any]:
    meta_path = Path(str(bin_path).replace(".tnb", ".meta.json"))
    if meta_path.exists():
        meta_doc = json.loads(meta_path.read_text())
        stations = meta_doc["stations"]
        flip = float(meta_doc.get("flip_s", DEMO_FLIP_S))
    else:
        from .model import GraphData
        g = GraphData.read_binary(bin_path)
        stations = g.stations
        flip = float(g.flip_s or DEMO_FLIP_S)

    wl = build_workload(stations, queries, seed=seed, flip_s=flip, near_boundary=near_boundary)
    # The workload alternates before/after by construction; round-robin chunking
    # over that order with an even worker count would hand some workers only
    # heavy before-boundary queries and others only trivial after queries.
    # Shuffle the *same* query multiset so every worker gets a cost-balanced
    # share, matching how a serving process distributes arriving requests.
    balanced = random.Random(seed + 101).sample(wl, len(wl))
    chunks = [[] for _ in range(workers)]
    for i, item in enumerate(balanced):
        chunks[i % workers].append(item)

    pool = Pool(processes=workers, initializer=_init_worker, initargs=(str(bin_path),))
    try:
        # Warm up: pay graph load / index build / JIT-ish first-call costs here,
        # exactly as a running service has already paid them at startup.
        warm = [(stations[0], stations[min(1, len(stations) - 1)], flip - 1000.0, "before")]
        pool.map(_run_chunk, [warm for _ in range(workers)])

        t_start = time.perf_counter()
        chunk_results = pool.map(_run_chunk, chunks)
        wall = time.perf_counter() - t_start
    finally:
        pool.close()
        pool.join()

    results = [cr[0] for cr in chunk_results]
    worker_walls = [cr[1] for cr in chunk_results]
    all_rows = [row for chunk in results for row in chunk]
    lat = sorted(r["ms"] for r in all_rows)
    by_regime: dict[str, list[float]] = {"before": [], "after": []}
    via_count = {"index": 0, "dijkstra": 0}
    unreachable = 0
    for r in all_rows:
        by_regime[r["regime"]].append(r["ms"])
        if r["status"] != "ok":
            unreachable += 1
        via_count["index" if r["via"] else "dijkstra"] += 1
    reg_stats = {}
    for regime, vals in by_regime.items():
        vals.sort()
        reg_stats[regime] = {
            "count": len(vals),
            "p50_ms": round(_pct(vals, 0.50), 4),
            "p95_ms": round(_pct(vals, 0.95), 4),
            "p99_ms": round(_pct(vals, 0.99), 4),
            "max_ms": round(vals[-1], 4) if vals else 0.0,
            "mean_ms": round(statistics.fmean(vals), 4) if vals else 0.0,
        }
    qps = queries / wall
    saturated_qps = queries / max(worker_walls) if max(worker_walls) > 0 else qps
    return {
        "kind": "engine-pool",
        "bin": str(bin_path),
        "workers": workers,
        "queries": queries,
        "wall_s": round(wall, 3),
        "worker_busy_max_s": round(max(worker_walls), 3),
        "qps": round(qps, 1),
        "worker_saturated_qps": round(saturated_qps, 1),
        "unreachable": unreachable,
        "index_hits": via_count["index"],
        "dijkstra_fallbacks": via_count["dijkstra"],
        "overall_p95_ms": round(_pct(lat, 0.95), 4),
        "regimes": reg_stats,
        "gate": {
            "qps_ge_5000": qps >= 5000,
            "before_p95_le_100ms": reg_stats["before"]["p95_ms"] <= 100.0,
            "after_p95_le_100ms": reg_stats["after"]["p95_ms"] <= 100.0,
            "pass": qps >= 5000
                    and reg_stats["before"]["p95_ms"] <= 100.0
                    and reg_stats["after"]["p95_ms"] <= 100.0,
        },
    }


def run_exact_latency_probe(bin_path: str | Path, *, queries: int = 300, seed: int = 991) -> dict[str, Any]:
    """Single-process worst-case probe of the exact TD fallback latency."""
    from .cext import NativeEngine
    meta_path = Path(str(bin_path).replace(".tnb", ".meta.json"))
    meta_doc = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    stations = meta_doc.get("stations")
    flip = float(meta_doc.get("flip_s", DEMO_FLIP_S))
    if not stations:
        from .model import GraphData
        stations = GraphData.read_binary(bin_path).stations
    wl = build_workload(stations, queries, seed=seed, flip_s=flip, near_boundary=True)
    eng = NativeEngine(str(bin_path))
    lat = []
    for o, d, t, _ in wl:
        t0 = time.perf_counter_ns()
        eng.query_td(o, d, t)
        lat.append((time.perf_counter_ns() - t0) / 1e6)
    eng.close()
    lat.sort()
    return {"queries": queries, "p50_ms": round(_pct(lat, .5), 3),
            "p95_ms": round(_pct(lat, .95), 3), "p99_ms": round(_pct(lat, .99), 3),
            "max_ms": round(lat[-1], 3)}


def http_bench(base_url: str, *, queries: int = 5000, concurrency: int = 32,
               seed: int = 777) -> dict[str, Any]:
    """Load test the running HTTP service with compact station queries."""
    # Discover stations from the service state endpoint.
    with urllib.request.urlopen(base_url.rstrip("/") + "/api/state?compact=1", timeout=10) as resp:
        state = json.loads(resp.read().decode())
    stations = state["stations"]
    flip = float(state.get("flip_s") or DEMO_FLIP_S)
    wl = build_workload(stations, queries, seed=seed, flip_s=flip)
    balanced = random.Random(seed + 202).sample(wl, len(wl))
    local = threading.local()
    rows: list[dict[str, Any]] = []
    lat_lock = threading.Lock()
    errors = 0

    def worker(items: list[tuple[int, int, float, str]]) -> None:
        nonlocal errors
        import http.client
        conn = getattr(local, "conn", None)
        if conn is None:
            host = base_url.replace("http://", "").replace("https://", "").split("/")[0]
            h, p = (host.split(":") + ["80"])[:2] if ":" in host else (host, 80)
            conn = http.client.HTTPConnection(h, int(p), timeout=10)
            local.conn = conn
        for o, d, t, regime in items:
            url = f"/api/fast?o={o}&d={d}&t={t}"
            t0 = time.perf_counter_ns()
            try:
                conn.request("GET", url)
                r = conn.getresponse()
                body = r.read()
                if r.status != 200:
                    errors += 1
                else:
                    json.loads(body)
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                host = base_url.replace("http://", "").replace("https://", "").split("/")[0]
                h, p = (host.split(":") + ["80"])[:2] if ":" in host else (host, 80)
                conn = http.client.HTTPConnection(h, int(p), timeout=10)
                local.conn = conn
                errors += 1
            dt = (time.perf_counter_ns() - t0) / 1e6
            with lat_lock:
                rows.append({"ms": dt, "regime": regime})

    chunks = [[] for _ in range(concurrency)]
    for i, item in enumerate(balanced):
        chunks[i % concurrency].append(item)
    threads = [threading.Thread(target=worker, args=(c,), daemon=True) for c in chunks]
    t0 = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.perf_counter() - t0
    latencies = sorted(r["ms"] for r in rows)
    by_regime: dict[str, list[float]] = {"before": [], "after": []}
    for r in rows:
        by_regime[r["regime"]].append(r["ms"])
    reg_stats = {}
    for regime, vals in by_regime.items():
        vals.sort()
        reg_stats[regime] = {"p95_ms": round(_pct(vals, .95), 4),
                             "max_ms": round(vals[-1], 4) if vals else 0.0,
                             "count": len(vals)}
    qps = queries / wall
    return {
        "kind": "http", "url": base_url, "queries": queries, "concurrency": concurrency,
        "wall_s": round(wall, 3), "qps": round(qps, 1), "errors": errors,
        "overall_p95_ms": round(_pct(latencies, .95), 4),
        "overall_p50_ms": round(_pct(latencies, .5), 4),
        "overall_max_ms": round(latencies[-1], 4) if latencies else 0.0,
        "regimes": reg_stats,
        "gate": {"qps_ge_5000": qps >= 5000,
                 "before_p95_le_100ms": reg_stats["before"]["p95_ms"] <= 100.0,
                 "after_p95_le_100ms": reg_stats["after"]["p95_ms"] <= 100.0,
                 "p95_le_100ms": _pct(latencies, .95) <= 100.0,
                 "no_errors": errors == 0,
                 "pass": qps >= 5000 and _pct(latencies, .95) <= 100.0 and errors == 0},
    }


def run_perf_gate(data_dir: str | Path, *, queries: int = 5000, workers: int = 4,
                  big: bool = True) -> dict[str, Any]:
    if big:
        bin_path = ensure_big_binary(data_dir)
    else:
        bin_path = Path(data_dir) / "demo_map.json"  # not a binary; caller should pass tnb
    bench = run_engine_bench(bin_path, queries=queries, workers=workers)
    probe = run_exact_latency_probe(bin_path)
    bench["exact_td_probe"] = probe
    return bench
