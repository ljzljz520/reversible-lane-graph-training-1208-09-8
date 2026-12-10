"""One-command acceptance suite for every requirement in the brief.

Checks:
  1. built-in 90 measured trips exist and cover before/after/boundary regimes;
  2. native core agrees with the independent Python TD oracle;
  3. batch vs partition predicted durations differ by <= 0.04 min on every trip;
  4. skewed partition seats can never label a banned direction passable
     (second-by-second scan around the reversal);
  5. departure-legal/mid-trip-flip and missed-entrance/parallel scenarios are
     resolved with per-edge time propagation, while the departure-frozen
     baseline is proven invalid;
  6. late announcements merge into a new version and every affected route is
     re-verified valid under the new windows;
  7. 400k-edge / 5000-query / P95<100ms performance gate on 4 workers.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from .announcements import apply_announcements, reverify_routes
from .bench import run_perf_gate
from .generator import (DEMO_FLIP_S, NX_D, write_demo_dataset)
from .model import read_json_file
from .schedule import is_legal
from .service import MapService
from .training import compare_modes, train_batch, train_partition


class Report:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.sections: dict[str, Any] = {}

    def check(self, cid: str, name: str, ok: bool, detail: str = "", **extra: Any) -> bool:
        row = {"id": cid, "name": name, "pass": bool(ok), "detail": detail}
        row.update(extra)
        self.checks.append(row)
        flag = "PASS" if ok else "FAIL"
        print(f"  [{flag}] {cid} {name}" + (f" — {detail}" if detail else ""))
        return bool(ok)

    @property
    def overall_pass(self) -> bool:
        return all(c["pass"] for c in self.checks)


def boundary_legality_scan(graph, windows_by_edge: dict[int, tuple], flip: float,
                            half: int = 120) -> dict[str, Any]:
    """Scan every tidal arc and every integer second around the flip."""
    exact_mismatch = []
    false_pass = []  # merged says legal while authoritative base bans
    scanned = 0
    for e in graph.edges:
        if e.segment is None:
            continue
        merged_w = windows_by_edge.get(e.id, e.windows)
        for t in range(int(flip) - half, int(flip) + half + 1):
            auth = is_legal(e.windows, float(t))
            merged = is_legal(merged_w, float(t))
            scanned += 1
            if auth != merged:
                exact_mismatch.append({"edge": e.id, "segment": e.segment, "role": e.role,
                                       "t": t, "authoritative": auth, "merged": merged})
            if merged and not auth:
                false_pass.append({"edge": e.id, "segment": e.segment, "role": e.role, "t": t})
    return {"scanned": scanned, "exact_mismatches": exact_mismatch, "false_pass": false_pass}


def run_acceptance(data_dir: str | Path | None = None, *, run_perf: bool = True,
                    regen: bool = False, verbose: bool = True,
                    run_http: bool = False) -> dict[str, Any]:
    data = Path(data_dir) if data_dir else Path(__file__).resolve().parent.parent / "data"
    t_start = time.time()
    rep = Report()
    if verbose:
        print("=" * 78)
        print("TidalNet 验收：动态变向有向路网训练地图")
        print("=" * 78)

    if regen or not (data / "demo_map.json").exists():
        if verbose:
            print("-> 生成演示数据集 ...")
        write_demo_dataset(data)

    svc = MapService(data)
    graph = svc.graph
    trips = svc.trips
    scenarios = svc.scenarios
    anns = svc.announcements
    flip = float(graph.flip_s or DEMO_FLIP_S)

    # ---- 1. dataset integrity -------------------------------------------------
    if verbose:
        print("\n[1/7] 内置 90 对跨越换向前后的实测行程")
    regimes: dict[str, int] = {}
    for t in trips:
        regimes[t.get("regime", "?")] = regimes.get(t.get("regime", "?"), 0) + 1
    rep.check("DATA-90", "实测行程恰好 90 对且字段完整",
              len(trips) == 90 and all(
                  {"trip_id", "origin_id", "destination_id", "depart_s", "path_edges",
                   "edge_times_s", "measured_duration_s"} <= set(t) for t in trips),
              f"trips={len(trips)} regimes={regimes}")
    rep.check("DATA-SPAN", "行程覆盖换向之前/之后/边界三类",
              regimes.get("before", 0) >= 30 and regimes.get("after", 0) >= 30
              and regimes.get("boundary", 0) >= 8,
              json.dumps(regimes, ensure_ascii=False))
    rep.check("DATA-SCEN", "附加情景齐全（10 撞上换向 + 8 错过入口平行线）",
              sum(1 for s in scenarios if s["kind"] == "depart_legal_hit_reversal") >= 10
              and sum(1 for s in scenarios if s["kind"] == "missed_entrance_parallel") >= 8,
              f"scenarios={len(scenarios)}")

    # ---- 2. native vs python oracle ------------------------------------------
    if verbose:
        print("\n[2/7] C++ 核与 Python 参考路由器一致性")
    cross_max = 0.0
    cross_n = 0
    hybrid_mismatch = 0
    for tr in trips:
        o, d, t = tr["origin_id"], tr["destination_id"], float(tr["depart_s"])
        rn = svc.engine.query(o, d, t, exact=True)
        rp = svc.engine.route_td_python(o, d, t)
        if rn.status == "ok" and rp.status == "ok":
            cross_max = max(cross_max, abs(rn.duration - rp.duration))
            cross_n += 1
        rh = svc.engine.query(o, d, t)
        if rh.status == "ok" and rn.status == "ok" and abs(rh.duration - rn.duration) > 1e-6:
            hybrid_mismatch += 1
    rep.check("CORE-ORACLE", "原生 TD-Dijkstra 与 Python 裁判时长一致",
              cross_max < 1e-6 and cross_n == len(trips),
              f"compared={cross_n} max_abs_diff_s={cross_max:.2e}")
    rep.check("CORE-HYBRID", "站对索引混合查询与精确 TD 时长一致",
              hybrid_mismatch == 0, f"mismatches={hybrid_mismatch}")
    rep.sections["core"] = {"oracle_max_diff_s": cross_max, "hybrid_mismatches": hybrid_mismatch,
                            "backend": svc.engine.backend}

    # ---- 3. training modes consistency ----------------------------------------
    if verbose:
        print("\n[3/7] 分区训练 vs 合批训练（合法方向预测时长差 <= 0.04 min）")
    batch = train_batch(graph, trips)
    part = train_partition(graph, trips, skews=(5.0, -3.0))
    cmp = compare_modes(batch, part, tolerance_min=0.04)
    rep.check("TRAIN-CONSIST", "分区/合批预测时长最大差距 <= 0.04 分钟",
              cmp["pass"], f"max_gap={cmp['max_gap_min']:.6f} min "
                           f"({cmp['max_gap_s']:.4f} s) over {cmp['compared']} trips",
              max_gap_min=cmp["max_gap_min"])
    rep.check("TRAIN-FIT-BATCH", "合批模型对 90 条实测的拟合精度",
              batch.fit["mae_s"] <= 3.0 and batch.fit["p95_abs_error_s"] <= 6.0,
              f"MAE={batch.fit['mae_s']}s P95={batch.fit['p95_abs_error_s']}s "
              f"max={batch.fit['max_abs_error_s']}s path_match="
              f"{batch.fit['path_match_count']}/{batch.fit['n']}")
    rep.check("TRAIN-FIT-PART", "分区合并模型对 90 条实测的拟合精度",
              part.fit["mae_s"] <= 3.0 and part.fit["p95_abs_error_s"] <= 6.0,
              f"MAE={part.fit['mae_s']}s P95={part.fit['p95_abs_error_s']}s "
              f"path_match={part.fit['path_match_count']}/{part.fit['n']}")
    rep.sections["training"] = {
        "batch_fit": batch.fit, "partition_fit": part.fit,
        "consistency": {k: v for k, v in cmp.items() if k != "rows"},
        "partition_report": part.schedule_merge_report,
    }

    # ---- 4. boundary safety across skewed seats --------------------------------
    if verbose:
        print("\n[4/7] 席位钟差跨越换向时刻的禁行安全（逐秒扫描）")
    part_windows = {e.id: e.windows for e in part.graph.edges}
    scan = boundary_legality_scan(graph, part_windows, flip, half=120)
    rep.check("SAFE-MERGE-EXACT", "常规席位钟差(+5/-3s)合并结果与权威底图逐秒一致",
              not scan["exact_mismatches"] and not scan["false_pass"],
              f"scanned={scan['scanned']} mismatches={len(scan['exact_mismatches'])} "
              f"false_pass={len(scan['false_pass'])}")

    extreme = train_partition(graph, trips, skews=(60.0, -60.0))
    ext_windows = {e.id: e.windows for e in extreme.graph.edges}
    scan_ext = boundary_legality_scan(graph, ext_windows, flip, half=180)
    rep.check("SAFE-SKEW-EXTREME", "极端钟差(±60s)下已禁行方向绝不被标为可通行",
              not scan_ext["false_pass"] and not scan_ext["exact_mismatches"],
              f"scanned={scan_ext['scanned']} false_pass={len(scan_ext['false_pass'])} "
              f"exact_mismatch={len(scan_ext['exact_mismatches'])}")

    # Conservative intersection primitive: merged legality implies authoritative.
    from .schedule import conservative_merge
    hazard_bad = 0
    for e in graph.edges:
        if e.segment is None:
            continue
        from .training import build_seat_claims
        claims = build_seat_claims(graph, "skewA", flip + 60) + build_seat_claims(graph, "skewB", flip - 60)
        mw, _ = conservative_merge(e.windows, [c for c in claims if c.edge_id == e.id])
        for t in range(int(flip), int(flip) + 61):
            if is_legal(mw, float(t)) and not is_legal(e.windows, float(t)):
                hazard_bad += 1
        for t in range(int(flip) - 60, int(flip)):
            if is_legal(mw, float(t)) and not is_legal(e.windows, float(t)):
                hazard_bad += 1
    rep.check("SAFE-CONSERVATIVE", "保守交集合并满足 可通行=>权威可通行（无错标）",
              hazard_bad == 0, f"hazard_violations={hazard_bad}")
    rep.sections["safety"] = {"scan_normal": {k: v for k, v in scan.items() if k != "exact_mismatches"},
                              "scan_extreme": {"scanned": scan_ext["scanned"],
                                               "false_pass": len(scan_ext["false_pass"]),
                                               "exact_mismatches": len(scan_ext["exact_mismatches"])},
                              "hazard_violations": hazard_bad,
                              "conflicts_rejected": len(part.merge_conflicts)}

    # ---- 5. crafted scenarios, end-to-end through the serving engine ----------
    if verbose:
        print("\n[5/7] 行进中撞换向 / 错过入口走平行线 情景")
    scenario_rows = []
    x_ok = p_ok = 0
    for s in scenarios:
        o, d, t = s["origin_id"], s["destination_id"], float(s["depart_s"])
        res = svc.engine.query(o, d, t)
        timeline, valid, violations = svc.engine.validate_edges(res.edges, t)
        row = {"id": s["scenario_id"], "kind": s["kind"], "status": res.status,
               "valid": valid and res.status == "ok", "duration_s": round(res.duration, 2),
               "engine": res.engine, "via_index": res.via_index,
               "edges": res.edges, "violations": violations}
        if s["kind"] == "depart_legal_hit_reversal":
            fr = svc.engine.frozen_route(o, d, t)
            _, frozen_valid, frozen_viol = svc.engine.validate_edges(fr.edges, t)
            ref_dur = s["reference_td"]["duration_s"]
            ok = (row["valid"] and not frozen_valid and res.edges != fr.edges
                  and abs(res.duration - ref_dur) <= 0.05)
            x_ok += int(ok)
            row.update({"frozen_valid": frozen_valid, "frozen_violations": len(frozen_viol),
                        "differs_from_frozen": res.edges != fr.edges,
                        "duration_matches_reference": abs(res.duration - ref_dur) <= 0.05})
        else:
            eid = s["entrance_edge_id"]
            entry_t = float(s["direct_entrance_s"])
            entrance_legal = is_legal(graph.edges[eid].windows, entry_t)
            intent_edges = s["direct_intent"]["edges"]
            ok = (row["valid"] and not entrance_legal and eid not in res.edges
                  and res.edges != intent_edges)
            p_ok += int(ok)
            row.update({"entrance_legal_at_miss_time": entrance_legal,
                        "avoids_entrance": eid not in res.edges,
                        "differs_from_intent": res.edges != intent_edges,
                        "miss_delta_s": s["miss_delta_s"]})
        scenario_rows.append(row)
    rep.check("SCEN-CROSS", f"10 个出发合法/途中撞换向：TD 路径全合法且冻结基线被证伪 ({x_ok}/10)",
              x_ok == 10, f"passed={x_ok}/10")
    rep.check("SCEN-MISS", f"8 个错过入口对照：入口时刻方向禁行且改走替代路线 ({p_ok}/8)",
              p_ok == 8, f"passed={p_ok}/8")
    rep.sections["scenarios"] = scenario_rows

    # ---- 6. late announcements + new-version reverification ------------------
    if verbose:
        print("\n[6/7] 分席晚发公告合并 + 按新版复验受影响路线")
    v2 = apply_announcements(graph, anns)
    from .service import Engine
    engine_v2 = Engine(v2.graph, label=v2.version_id)

    items: list[dict[str, Any]] = []
    for tr in trips:
        items.append({"trip_id": tr["trip_id"], "kind": "measured90",
                      "origin": tr["origin"], "destination": tr["destination"],
                      "origin_id": tr["origin_id"], "destination_id": tr["destination_id"],
                      "depart_s": tr["depart_s"]})
    for s in scenarios:
        items.append({"trip_id": s["scenario_id"], "kind": s["kind"],
                      "origin": s["origin"], "destination": s["destination"],
                      "origin_id": s["origin_id"], "destination_id": s["destination_id"],
                      "depart_s": s["depart_s"]})
    # Targeted ANN-001 closure probes after its effective time.
    ann1 = anns[0]
    eff1 = float(ann1["effective_s"])
    for eid_str, ws in ann1["edge_windows"].items():
        eid = int(eid_str)
        e = graph.edges[eid]
        items.append({"trip_id": f"ANN1-TARGET-{eid}", "kind": "announcement-target",
                       "origin": f"n{e.u}", "destination": f"n{e.v}",
                       "origin_id": e.u, "destination_id": e.v,
                       "depart_s": eff1 + 600})

    def route_fn(g: Any, o: int, d: int, t: float) -> Any:
        if g is v2.graph:
            return engine_v2.query(o, d, t)
        return svc.engine.query(o, d, t)

    rev = reverify_routes(graph, v2, items, route_fn)
    target_rows = [r for r in rev["rows"] if str(r["ref"]).startswith("ANN1-TARGET")]
    targets_ok = all(r["new_valid_under_version"] and r["route_changed"] for r in target_rows)
    rep.check("ANN-MERGE", "3 条晚发公告已合并为新版本（封路/换向时刻/新增连线）",
              len(v2.changed_edge_ids) >= 10 and len(v2.added_edge_ids) == 2 and len(v2.shifted_segments) == 1,
              f"changed={len(v2.changed_edge_ids)} added={len(v2.added_edge_ids)} "
              f"shifted={len(v2.shifted_segments)}")
    rep.check("ANN-REVERIFY", "全部受影响路线按新版逐边复验且无非法路径",
              rev["invalid_under_new_version"] == 0 and rev["affected"] > 0,
              f"routes={rev['total_routes']} affected={rev['affected']} "
              f"replanned={rev['replanned']} invalid_new={rev['invalid_under_new_version']}")
    rep.check("ANN-CLOSURE-TARGET", "封路公告目标边在生效后迫使路线改道且新路径合法",
              targets_ok and len(target_rows) > 0,
              f"targets={len(target_rows)} " +
              "; ".join(f"{r['ref']}:changed={r['route_changed']},valid={r['new_valid_under_version']}"
                        for r in target_rows[:4]))
    rep.sections["announcements"] = {k: v for k, v in rev.items() if k != "rows"}
    rep.sections["announcements"]["target_rows"] = target_rows
    engine_v2.close()

    # ---- 7. performance gate --------------------------------------------------
    perf: dict[str, Any] = {}
    if run_perf:
        if verbose:
            print("\n[7/7] 性能门限：400,696 有向边 / 5000 站对查询 / 4 进程 / P95<100ms")
        try:
            perf = run_perf_gate(data, queries=5000, workers=4)
            g = perf["gate"]
            rb, ra = perf["regimes"]["before"], perf["regimes"]["after"]
            rep.check("PERF-QPS", "聚合吞吐 >= 5000 站对查询/秒",
                      g["qps_ge_5000"], f"qps={perf['qps']} over {perf['wall_s']}s "
                                        f"(index={perf['index_hits']}, td_fallback={perf['dijkstra_fallbacks']})")
            rep.check("PERF-P95-BEFORE", "换向之前 P95 延迟 <= 100ms",
                      g["before_p95_le_100ms"], f"p95={rb['p95_ms']}ms p50={rb['p50_ms']}ms max={rb['max_ms']}ms")
            rep.check("PERF-P95-AFTER", "换向之后 P95 延迟 <= 100ms",
                      g["after_p95_le_100ms"], f"p95={ra['p95_ms']}ms p50={ra['p50_ms']}ms max={ra['max_ms']}ms")
            probe = perf.get("exact_td_probe", {})
            rep.check("PERF-EXACT-FALLBACK", "精确 TD 回退（含跨换向）单查询 P95 <= 100ms",
                      probe.get("p95_ms", 999) <= 100.0,
                      f"p95={probe.get('p95_ms')}ms max={probe.get('max_ms')}ms")
        except Exception as exc:  # noqa: BLE001
            rep.check("PERF", "性能基准运行成功", False, repr(exc))
            perf = {"error": repr(exc)}
    rep.sections["performance"] = perf

    elapsed = time.time() - t_start
    report = {
        "format": "tidalnet/acceptance-report/1",
        "elapsed_s": round(elapsed, 1),
        "overall_pass": rep.overall_pass,
        "checks": rep.checks,
        "sections": rep.sections,
    }
    (data / "acceptance_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print("\n" + "=" * 78)
        passed = sum(1 for c in rep.checks if c["pass"])
        print(f"验收结果：{passed}/{len(rep.checks)} 项通过，总耗时 {elapsed:.1f}s")
        print("报告已写入 " + str(data / "acceptance_report.json"))
        print("=" * 78)
    svc.close()
    return report
