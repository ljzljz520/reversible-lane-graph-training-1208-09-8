"""Legal-interval model for directed arcs.

A window ``[lo, hi)`` means the arc may be *entered* at any time ``t`` with
``lo <= t < hi``. Half-open boundaries make the exact reversal second belong
to the new regime, which is what the boundary-safety checks rely on.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .timeutil import DAY

Window = tuple[float, float]
Windows = tuple[Window, ...]


def normalize_windows(windows: Iterable[Window] | None) -> tuple[Window, ...]:
    if not windows:
        return ()
    ws = sorted((float(lo), float(hi)) for lo, hi in windows if hi > lo)
    merged: list[Window] = []
    for lo, hi in ws:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def always_open() -> tuple[Window]:
    return ((0.0, float(DAY)),)


def earliest_entry(windows: Sequence[Window], t: float) -> float | None:
    """Earliest entry time s >= t that lies in a legal window, or None."""
    for lo, hi in windows:
        if t < hi:
            s = t if t > lo else lo
            if s < hi:
                return s
    return None


def is_legal(windows: Sequence[Window], t: float, eps: float = 1e-9) -> bool:
    s = earliest_entry(windows, t)
    return s is not None and abs(s - t) <= eps


def tidal_windows(flip_s: float, *, first_dir: str = "before") -> dict[int, tuple[Window, ...]]:
    """Windows for a paired tidal segment.

    Returns mapping ``direction_role -> windows`` where role 0 is the direction
    that is legal before the flip and role 1 the direction legal from it on.
    """
    flip = float(flip_s)
    before = ((0.0, flip),)
    after = ((flip, float(DAY)),)
    if first_dir == "before":
        return {0: before, 1: after}
    return {0: after, 1: before}


def all_boundaries(all_windows: Iterable[Sequence[Window]]) -> list[float]:
    """Sorted unique regime boundaries: every window endpoint plus day edges."""
    pts = {0.0, float(DAY)}
    for ws in all_windows:
        for lo, hi in ws:
            pts.add(round(float(lo), 6))
            pts.add(round(float(hi), 6))
    return sorted(pts)


def regime_index(boundaries: Sequence[float], t: float) -> int:
    """Index k such that boundaries[k] <= t < boundaries[k+1]."""
    idx = 0
    for k in range(len(boundaries) - 1):
        if boundaries[k] <= t < boundaries[k + 1]:
            return k
    return max(0, len(boundaries) - 2)


def windows_cover_regime(windows: Sequence[Window], b_lo: float, b_hi: float) -> bool:
    """True if the arc is legal at the start of the regime (status constant
    between consecutive global boundaries)."""
    s = earliest_entry(windows, b_lo)
    return s is not None and abs(s - b_lo) < 1e-6 and b_hi > b_lo


@dataclass(frozen=True)
class SeatClaim:
    """A training seat's inferred schedule view for one directed arc.

    ``claimed_windows`` is the seat's own reconstruction (its clock may be
    skewed, so its flip estimate can land a few seconds off the truth).
    """

    seat: str
    edge_id: int
    claimed_windows: tuple[Window, ...]
    inferred_flip: float | None = None
    clock_skew_s: float = 0.0


def conservative_merge(base_windows: Sequence[Window], claims: Sequence[SeatClaim]) -> tuple[tuple[Window, ...], list[dict]]:
    """Merge authoritative base intervals with per-seat claims.

    Safety policy: seat evidence can only *tighten* legality relative to the
    time-calibrated base map; it can never widen a banned interval. Claims that
    would extend a direction past the authoritative flip are recorded as
    boundary conflicts and discarded for the merged schedule.

    The merged window set is the intersection (overlapping legal ranges) of the
    base windows and every claim's windows. Intersection of interval unions is
    computed on a fine sweep over endpoints; here claims are step schedules
    with few intervals, so we intersect pairwise via interval clipping.
    """
    conflicts: list[dict] = []
    merged = normalize_windows(base_windows)

    for claim in claims:
        cw = normalize_windows(claim.claimed_windows)
        intersect: list[Window] = []
        for blo, bhi in merged:
            for clo, chi in cw:
                lo = max(blo, clo)
                hi = min(bhi, chi)
                if hi > lo:
                    intersect.append((lo, hi))
        new_merged = normalize_windows(intersect)
        # Detect a claim that tried to keep an arc legal where the base bans it.
        base_legal_at_claim_edge = []
        for clo, chi in cw:
            for t in (clo + 0.5, chi - 0.5):
                if not is_legal(base_windows, t):
                    base_legal_at_claim_edge.append(round(t, 3))
        if base_legal_at_claim_edge:
            conflicts.append(
                {
                    "seat": claim.seat,
                    "edge_id": claim.edge_id,
                    "inferred_flip": claim.inferred_flip,
                    "clock_skew_s": claim.clock_skew_s,
                    "claim_windows": [list(w) for w in cw],
                    "times_claim_legal_but_base_banned": base_legal_at_claim_edge[:8],
                    "resolution": "rejected-widening; base interval retained",
                }
            )
        merged = new_merged

    return merged, conflicts


def resolve_authoritative(base_windows: Sequence[Window],
                           claims: Sequence[SeatClaim]) -> tuple[tuple[Window, ...], list[dict]]:
    """Merge seat claims against the authoritative time-calibrated base map.

    The base intervals are the ground truth for the training phase. Seat clocks
    can cross the reversal a few seconds early/late, so a seat claim may
    *widen* a banned interval (dangerous) or *tighten* an allowed one (skew
    artifact). Neither is applied to the merged schedule; both are recorded.
    Schedule changes only enter the map through explicit, provenanced
    announcements (see tidalnet.announcements).

    Returns the authoritative windows unchanged and a conflict log.
    """
    base = normalize_windows(base_windows)
    conflicts: list[dict] = []
    for claim in claims:
        cw = normalize_windows(claim.claimed_windows)
        widening_times: list[float] = []
        tightening_times: list[float] = []
        for lo, hi in cw:
            for t in (lo + 0.5, hi - 0.5):
                if t < 0 or t >= DAY:
                    continue
                base_allows = is_legal(base, t)
                if not base_allows:
                    widening_times.append(round(t, 3))
        # Tightening: times the base allows but the claim excludes. Sample the
        # claim's neighbours around its inferred flip instead of every second.
        if claim.inferred_flip is not None:
            for t in (claim.inferred_flip - 1.0, claim.inferred_flip + 1.0):
                t = float(t)
                if 0 <= t < DAY and is_legal(base, t) and not is_legal(cw, t):
                    tightening_times.append(round(t, 3))
        if widening_times or tightening_times:
            conflicts.append({
                "seat": claim.seat,
                "edge_id": claim.edge_id,
                "inferred_flip": claim.inferred_flip,
                "clock_skew_s": claim.clock_skew_s,
                "claim_windows": [list(w) for w in cw],
                "widens_banned": widening_times[:8],
                "tightens_allowed": sorted(set(tightening_times))[:8],
                "resolution": "authoritative base interval retained; claim logged",
            })
    return base, conflicts


def assert_path_timeline(timeline: Sequence[dict], t0: float, *, tol: float = 1e-6) -> list[str]:
    """Validate a recomputed per-edge timeline. Returns a list of violations."""
    violations: list[str] = []
    cur = float(t0)
    for i, step in enumerate(timeline):
        eid = step["edge_id"]
        entry = float(step["entry_s"])
        exit_t = float(step["exit_s"])
        if abs(entry - cur) > 1e-4:
            violations.append(f"edge {eid}: entry {entry} does not match propagated time {cur}")
        if entry < 0 or exit_t < entry:
            violations.append(f"edge {eid}: bad interval {entry}->{exit_t}")
        if not bool(step.get("legal", True)):
            violations.append(f"edge {eid}: entered at {entry} outside legal windows")
        if abs(exit_t - entry - float(step["tt_s"])) > 1e-4:
            violations.append(f"edge {eid}: exit/entry mismatch with calibrated tt")
        cur = exit_t
    return violations
