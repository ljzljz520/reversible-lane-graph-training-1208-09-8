"""Training modes: batch (合批) and partitioned seats (分区训练).

Calibration is edge-time estimation from measured per-edge observations.
Partition seats estimate from disjoint record shards; the partition merge
reduces seat means with observation counts, which is algebraically identical
to the pooled batch estimator. Schedule claims from skewed seats are merged
with the conservative rule in schedule.conservative_merge so a direction the
authoritative base map bans can never be widened back to passable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .model import GraphData
from .router import PyRouter, RouteResult
from .schedule import SeatClaim, resolve_authoritative


@dataclass
class WeightEstimate:
    weights: dict[int, float]
    observations: dict[int, int]


def calibrate_pooled(trips: list[dict[str, Any]]) -> WeightEstimate:
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for tr in trips:
        edges = tr["path_edges"]
        times = tr["edge_times_s"]
        if len(edges) != len(times):
            raise ValueError(f"{tr.get('trip_id')}: edge/time length mismatch")
        for eid, obs in zip(edges, times):
            sums[eid] = sums.get(eid, 0.0) + float(obs)
            counts[eid] = counts.get(eid, 0) + 1
    weights = {eid: sums[eid] / counts[eid] for eid in sums}
    return WeightEstimate(weights, counts)


@dataclass
class SeatResult:
    seat: str
    trip_ids: list[str]
    estimate: WeightEstimate
    clock_skew_s: float
    inferred_flip_s: float
    claims: list[SeatClaim] = field(default_factory=list)


def split_partitions(trips: list[dict[str, Any]], flip_s: float,
                      skews: tuple[float, float] = (5.0, -3.0)) -> list[dict[str, Any]]:
    """Two time shards around the reversal.

    Seat A owns records departing before the authoritative flip; seat B owns
    records at/after it. Each seat's reconstruction clock is skewed by
    ``skews[k]`` seconds, so the two seats cross the reversal at different
    seconds in their own view.
    """
    before = [t for t in trips if float(t["depart_s"]) < float(flip_s)]
    after = [t for t in trips if float(t["depart_s"]) >= float(flip_s)]
    # Balance shards if the generated split is lopsided (boundary records move).
    if not before or not after:
        half = len(trips) // 2
        before, after = trips[:half], trips[half:]
    return [
        {"seat": "seat-A-morning", "trips": before, "skew": skews[0],
         "inferred_flip": float(flip_s) + skews[0]},
        {"seat": "seat-B-afternoon", "trips": after, "skew": skews[1],
         "inferred_flip": float(flip_s) + skews[1]},
    ]


def build_seat_claims(graph: GraphData, seat_name: str, inferred_flip: float) -> list[SeatClaim]:
    """A seat reconstructs every tidal arc's intervals from its skewed flip."""
    claims: list[SeatClaim] = []
    for e in graph.edges:
        if e.segment is None or e.role is None:
            continue
        f = float(inferred_flip)
        if int(e.role) == 0:
            windows = ((0.0, f),)
        else:
            windows = ((f, 86400.0),)
        claims.append(SeatClaim(seat=seat_name, edge_id=e.id, claimed_windows=windows,
                               inferred_flip=float(inferred_flip),
                               clock_skew_s=float(inferred_flip - float(graph.flip_s or 0))))
    return claims


@dataclass
class TrainingOutcome:
    mode: str
    graph: GraphData
    weights: dict[int, float]
    predictions: list[dict[str, Any]]
    fit: dict[str, Any]
    seats: list[SeatResult] = field(default_factory=list)
    merge_conflicts: list[dict[str, Any]] = field(default_factory=list)
    schedule_merge_report: dict[str, Any] = field(default_factory=dict)


def _predict_all(graph: GraphData, trips: list[dict[str, Any]],
                  weights: dict[int, float]) -> list[dict[str, Any]]:
    trained = graph.with_weights(weights)
    router = PyRouter(trained)
    out = []
    for tr in trips:
        res: RouteResult = router.route(int(tr["origin_id"]), int(tr["destination_id"]),
                                       float(tr["depart_s"]))
        pred = res.duration if res.status == "ok" else None
        measured = float(tr["measured_duration_s"])
        err = (pred - measured) if pred is not None else None
        out.append({
            "trip_id": tr["trip_id"],
            "origin": tr["origin"],
            "destination": tr["destination"],
            "depart_s": tr["depart_s"],
            "regime": tr.get("regime"),
            "predicted_s": None if pred is None else round(pred, 3),
            "measured_s": measured,
            "abs_error_s": None if err is None else round(abs(err), 3),
            "error_s": None if err is None else round(err, 3),
            "predicted_edges": res.edges,
            "measured_edges": tr["path_edges"],
            "path_match": res.status == "ok" and res.edges == tr["path_edges"],
            "status": res.status,
        })
    return out


def _fit_stats(preds: list[dict[str, Any]]) -> dict[str, Any]:
    errs = [p["abs_error_s"] for p in preds if p["abs_error_s"] is not None]
    if not errs:
        return {"n": 0}
    errs_sorted = sorted(errs)
    p95 = errs_sorted[min(len(errs_sorted) - 1, int(0.95 * len(errs_sorted)))]
    return {
        "n": len(errs),
        "mae_s": round(sum(errs) / len(errs), 3),
        "rmse_s": round((sum(e * e for e in errs) / len(errs)) ** 0.5, 3),
        "max_abs_error_s": round(max(errs), 3),
        "p95_abs_error_s": round(p95, 3),
        "path_match_count": sum(1 for p in preds if p["path_match"]),
        "path_match_ratio": round(sum(1 for p in preds if p["path_match"]) / len(preds), 4),
    }


def train_batch(graph: GraphData, trips: list[dict[str, Any]]) -> TrainingOutcome:
    est = calibrate_pooled(trips)
    preds = _predict_all(graph, trips, est.weights)
    return TrainingOutcome(
        mode="batch", graph=graph.with_weights(est.weights), weights=est.weights,
        predictions=preds, fit=_fit_stats(preds),
    )


def train_partition(graph: GraphData, trips: list[dict[str, Any]],
                     skews: tuple[float, float] = (5.0, -3.0)) -> TrainingOutcome:
    flip = float(graph.flip_s or 27000)
    shards = split_partitions(trips, flip, skews)
    seats: list[SeatResult] = []
    merged_sums: dict[int, float] = {}
    merged_counts: dict[int, int] = {}
    all_claims: list[SeatClaim] = []
    claims_by_edge: dict[int, list[SeatClaim]] = {}

    for shard in shards:
        est = calibrate_pooled(shard["trips"])
        claims = build_seat_claims(graph, shard["seat"], shard["inferred_flip"])
        seats.append(SeatResult(
            seat=shard["seat"], trip_ids=[t["trip_id"] for t in shard["trips"]],
            estimate=est, clock_skew_s=shard["skew"],
            inferred_flip_s=shard["inferred_flip"], claims=claims,
        ))
        for eid, w in est.weights.items():
            # accumulate seat means weighted by observation counts
            for _ in range(est.observations[eid]):
                merged_sums[eid] = merged_sums.get(eid, 0.0) + w
            merged_counts[eid] = merged_counts.get(eid, 0) + est.observations[eid]
        for c in claims:
            all_claims.append(c)
            claims_by_edge.setdefault(c.edge_id, []).append(c)

    merged_weights = {eid: merged_sums[eid] / merged_counts[eid] for eid in merged_sums}

    # Schedule merge: the time-calibrated base map stays authoritative; skewed
    # seat reconstructions are conflict-checked but never widen a ban.
    merged_windows: dict[int, tuple] = {}
    conflicts: list[dict[str, Any]] = []
    for e in graph.edges:
        if e.id in claims_by_edge:
            mw, conf = resolve_authoritative(e.windows, claims_by_edge[e.id])
            merged_windows[e.id] = mw
            conflicts.extend(conf)
        else:
            merged_windows[e.id] = e.windows
    merged_graph = graph.with_weights(merged_weights).with_windows(merged_windows)

    preds = _predict_all(merged_graph, trips, merged_weights)
    report = {
        "seats": [
            {"seat": s.seat, "records": len(s.trip_ids),
             "clock_skew_s": s.clock_skew_s, "inferred_flip_s": s.inferred_flip_s,
             "edges_calibrated": len(s.estimate.weights)}
            for s in seats
        ],
        "boundary_conflicts_rejected": len(conflicts),
        "conflicts": conflicts,
        "policy": "time-calibrated base intervals authoritative; skewed seat "
                  "claims logged and never allowed to widen a ban",
    }
    return TrainingOutcome(
        mode="partition", graph=merged_graph, weights=merged_weights,
        predictions=preds, fit=_fit_stats(preds), seats=seats,
        merge_conflicts=conflicts, schedule_merge_report=report,
    )


def compare_modes(batch: TrainingOutcome, partition: TrainingOutcome,
                   tolerance_min: float = 0.04) -> dict[str, Any]:
    """Per-trip predicted-duration gap between the two training modes."""
    b = {p["trip_id"]: p for p in batch.predictions}
    rows = []
    max_gap_s = 0.0
    worst = None
    for p in partition.predictions:
        bp = b[p["trip_id"]]
        if p["predicted_s"] is None or bp["predicted_s"] is None:
            continue
        gap = abs(p["predicted_s"] - bp["predicted_s"])
        rows.append({"trip_id": p["trip_id"], "batch_s": bp["predicted_s"],
                     "partition_s": p["predicted_s"], "gap_s": round(gap, 6)})
        if gap > max_gap_s:
            max_gap_s = gap
            worst = p["trip_id"]
    tol_s = tolerance_min * 60.0
    return {
        "compared": len(rows),
        "max_gap_s": round(max_gap_s, 6),
        "max_gap_min": round(max_gap_s / 60.0, 6),
        "tolerance_min": tolerance_min,
        "pass": max_gap_s <= tol_s + 1e-9,
        "worst_trip": worst,
        "rows": rows,
    }
