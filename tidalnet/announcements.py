"""Late road announcements: apply versioned patches and re-verify routes."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .model import Edge, GraphData
from .schedule import normalize_windows, tidal_windows
from .timeutil import DAY


@dataclass
class MapVersion:
    version_id: str
    graph: GraphData
    announcements: list[dict[str, Any]]
    changed_edge_ids: list[int] = field(default_factory=list)
    added_edge_ids: list[int] = field(default_factory=list)
    shifted_segments: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def apply_announcements(graph: GraphData, announcements: list[dict[str, Any]],
                        version_id: str = "v2-announced") -> MapVersion:
    """Apply announcement patches to a copy of the graph.

    Supported kinds:
      * window_override: ``edge_windows`` maps edge id -> new legal intervals.
      * tidal_flip_shift: move the flip instant of a whole tidal segment.
      * edge_add: append new directed edges (ids continue from current m).
    """
    windows_by_edge: dict[int, tuple[tuple[float, float], ...]] = {}
    changed: set[int] = set()
    added: list[int] = []
    shifted: list[dict[str, Any]] = []
    notes: list[str] = []
    new_edges: list[Edge] = []

    for ann in announcements:
        kind = ann.get("kind")
        if kind == "window_override":
            for k, ws in (ann.get("edge_windows") or {}).items():
                eid = int(k)
                windows_by_edge[eid] = normalize_windows(ws)
                changed.add(eid)
            notes.append(f"{ann['id']}: window override on {len(ann.get('edge_windows', {}))} edges")
        elif kind == "tidal_flip_shift":
            seg = ann["segment"]
            new_flip = float(ann["new_flip_s"])
            role_windows = tidal_windows(new_flip)
            n = 0
            for e in graph.edges:
                if e.segment == seg:
                    windows_by_edge[e.id] = role_windows[int(e.role or 0)]
                    changed.add(e.id)
                    n += 1
            shifted.append({"announcement": ann["id"], "segment": seg, "new_flip_s": new_flip,
                            "edges": n})
            notes.append(f"{ann['id']}: {seg} flip -> {new_flip:.0f}s ({n} arcs)")
        elif kind == "edge_add":
            next_id = graph.m + len(new_edges)
            for spec in ann.get("new_edges", []):
                eid = next_id + len([e for e in new_edges])
                new_edges.append(Edge(
                    id=eid,
                    u=int(spec["u"]), v=int(spec["v"]), tt=float(spec["tt"]),
                    windows=normalize_windows(spec.get("windows", ((0.0, DAY),))),
                    cls=spec.get("cls", "new"), segment=spec.get("segment"),
                    role=spec.get("role"),
                ))
                added.append(eid)
            notes.append(f"{ann['id']}: added {len(ann.get('new_edges', []))} directed edges")
        else:
            notes.append(f"{ann.get('id')}: unknown kind {kind!r} ignored")

    base = graph.with_windows(windows_by_edge) if windows_by_edge else graph
    if new_edges:
        merged_edges = list(base.edges) + new_edges
        g2 = GraphData(list(base.nodes), merged_edges, list(base.stations),
                       name=base.name, flip_s=base.flip_s, meta=dict(base.meta))
    else:
        g2 = base
    g2.meta["version"] = version_id
    g2.meta["announcements"] = [a.get("id") for a in announcements]
    return MapVersion(version_id, g2, list(announcements),
                      sorted(changed), sorted(added), shifted, notes)


RouteFn = Callable[[GraphData, int, int, float], Any]


def reverify_routes(old_version: GraphData, new_version: MapVersion,
                    items: list[dict[str, Any]], route_fn: RouteFn) -> dict[str, Any]:
    """Re-run every tracked route against the announced new version.

    An item is affected when its old-version path touches a patched edge or the
    new-version answer changes. Every new answer is checked edge-by-edge
    against the new windows.
    """
    patched = set(new_version.changed_edge_ids)
    rows: list[dict[str, Any]] = []
    n_affected = 0
    n_replanned = 0
    n_invalid_new = 0
    n_unchanged = 0
    for item in items:
        o = int(item["origin_id"])
        d = int(item["destination_id"])
        t = float(item["depart_s"])
        old_res = route_fn(old_version, o, d, t)
        new_res = route_fn(new_version.graph, o, d, t)
        old_edges = list(getattr(old_res, "edges", []) or [])
        new_edges = list(getattr(new_res, "edges", []) or [])
        touches_patch = any(e in patched for e in old_edges)
        changed = old_edges != new_edges or abs(
            float(getattr(new_res, "duration", 0) or 0) - float(getattr(old_res, "duration", 0) or 0)
        ) > 1e-6
        affected = touches_patch or changed
        new_valid = new_res.status == "ok" and all(bool(x) for x in (new_res.legal or []))
        if affected:
            n_affected += 1
            if changed:
                n_replanned += 1
        else:
            n_unchanged += 1
        if not new_valid:
            n_invalid_new += 1
        rows.append({
            "ref": item.get("trip_id") or item.get("scenario_id") or item.get("id"),
            "kind": item.get("kind", "trip"),
            "origin": item.get("origin"),
            "destination": item.get("destination"),
            "depart_s": t,
            "affected": affected,
            "touches_patched_edge": touches_patch,
            "route_changed": changed,
            "old_edges": old_edges,
            "new_edges": new_edges,
            "old_duration_s": None if old_res.status != "ok" else round(old_res.duration, 2),
            "new_duration_s": None if new_res.status != "ok" else round(new_res.duration, 2),
            "new_valid_under_version": new_valid,
            "new_status": new_res.status,
        })
    return {
        "version_id": new_version.version_id,
        "total_routes": len(items),
        "affected": n_affected,
        "replanned": n_replanned,
        "unchanged": n_unchanged,
        "invalid_under_new_version": n_invalid_new,
        "changed_edge_ids": new_version.changed_edge_ids,
        "added_edge_ids": new_version.added_edge_ids,
        "shifted_segments": new_version.shifted_segments,
        "notes": new_version.notes,
        "rows": rows,
    }
