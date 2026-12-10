"""Pure-Python reference router: exact time-dependent Dijkstra.

This is the independent oracle used to cross-check the native core and to
produce ground-truth measured trips. It is intentionally straightforward;
the throughput-critical path uses tidalnet.cext.NativeEngine.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any

from .model import GraphData
from .schedule import earliest_entry, is_legal


@dataclass
class RouteResult:
    status: str  # "ok" | "unreachable" | "bad_args"
    o: int
    d: int
    t0: float
    arrival: float = math.inf
    duration: float = math.inf
    nodes: list[int] = field(default_factory=list)
    edges: list[int] = field(default_factory=list)
    entries: list[float] = field(default_factory=list)
    exits: list[float] = field(default_factory=list)
    legal: list[bool] = field(default_factory=list)
    engine: str = "python-td"
    via_index: bool = False
    settled: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "origin": self.o,
            "destination": self.d,
            "depart_s": self.t0,
            "arrival_s": None if not math.isfinite(self.arrival) else round(self.arrival, 3),
            "duration_s": None if not math.isfinite(self.duration) else round(self.duration, 3),
            "duration_min": None if not math.isfinite(self.duration) else round(self.duration / 60, 4),
            "nodes": self.nodes,
            "edges": self.edges,
            "entries_s": [round(x, 3) for x in self.entries],
            "exits_s": [round(x, 3) for x in self.exits],
            "legal": self.legal,
            "engine": self.engine,
            "via_index": self.via_index,
            "settled": self.settled,
        }


class PyRouter:
    def __init__(self, graph: GraphData) -> None:
        self.graph = graph
        self.adj = graph.adjacency()

    def route(self, o: int, d: int, t0: float) -> RouteResult:
        g = self.graph
        if not (0 <= o < g.n and 0 <= d < g.n):
            return RouteResult("bad_args", o, d, t0)
        if o == d:
            return RouteResult("ok", o, d, t0, t0, 0.0, [o], [], [], [], [], engine="python-td")

        inf = math.inf
        dist = [inf] * g.n
        prev_node = [-1] * g.n
        prev_edge = [-1] * g.n
        dist[o] = t0
        pq: list[tuple[float, int]] = [(t0, o)]
        settled = 0
        while pq:
            cur_t, u = heapq.heappop(pq)
            if cur_t != dist[u]:
                continue
            settled += 1
            if u == d:
                break
            for eid in self.adj[u]:
                e = g.edges[eid]
                s = earliest_entry(e.windows, cur_t)
                if s is None:
                    continue
                nd = s + e.tt
                if nd < dist[e.v]:
                    dist[e.v] = nd
                    prev_node[e.v] = u
                    prev_edge[e.v] = eid
                    heapq.heappush(pq, (nd, e.v))

        if not math.isfinite(dist[d]):
            return RouteResult("unreachable", o, d, t0, settled=settled)

        nodes: list[int] = []
        edges: list[int] = []
        cur = d
        while cur != -1:
            nodes.append(cur)
            if cur == o:
                break
            edges.append(prev_edge[cur])
            cur = prev_node[cur]
        nodes.reverse()
        edges.reverse()

        entries: list[float] = []
        exits: list[float] = []
        legal: list[bool] = []
        t = t0
        for eid in edges:
            e = g.edges[eid]
            s = earliest_entry(e.windows, t)
            ok = s is not None and abs(s - t) < 1e-9 and is_legal(e.windows, t)
            entries.append(t if s is not None and abs(s - t) < 1e-9 else (s if s is not None else math.nan))
            exits.append((s if s is not None else t) + e.tt if s is not None else math.nan)
            legal.append(bool(ok))
            t = (s if s is not None else t) + e.tt
        return RouteResult(
            "ok", o, d, t0,
            arrival=t, duration=t - t0,
            nodes=nodes, edges=edges, entries=entries, exits=exits, legal=legal,
            engine="python-td", settled=settled,
        )

    def validate_edges(self, edges: list[int], t0: float) -> tuple[list[dict[str, Any]], bool, list[str]]:
        """Propagate time along a fixed edge sequence and check every window."""
        g = self.graph
        timeline: list[dict[str, Any]] = []
        violations: list[str] = []
        t = float(t0)
        for eid in edges:
            e = g.edges[eid]
            s = earliest_entry(e.windows, t)
            legal_now = s is not None and abs(s - t) < 1e-9
            entry = s if s is not None else math.nan
            exit_t = entry + e.tt if s is not None else math.nan
            timeline.append(
                {
                    "edge_id": eid,
                    "u": e.u,
                    "v": e.v,
                    "entry_s": entry,
                    "exit_s": exit_t,
                    "tt_s": e.tt,
                    "legal": bool(legal_now),
                    "windows": [[lo, hi] for lo, hi in e.windows],
                }
            )
            if not legal_now:
                violations.append(
                    f"edge {eid} ({e.u}->{e.v}) at t={t:.1f}: no legal entry in {e.windows}"
                )
            t = exit_t if s is not None else t
        return timeline, not violations, violations

    def frozen_route(self, o: int, d: int, t0: float) -> RouteResult:
        """Naive baseline: freeze the direction set legal at departure time and
        run static Dijkstra, ignoring later reversal crossings."""
        g = self.graph
        legal_edges = [e for e in g.edges if is_legal(e.windows, t0)]
        adj: list[list[tuple[int, float]]] = [[] for _ in g.nodes]
        for e in legal_edges:
            adj[e.u].append((e.id, e.v, e.tt))
        inf = math.inf
        dist = [inf] * g.n
        prev = [-1] * g.n
        prev_e = [-1] * g.n
        dist[o] = 0.0
        pq = [(0.0, o)]
        while pq:
            du, u = heapq.heappop(pq)
            if du != dist[u]:
                continue
            if u == d:
                break
            for eid, v, tt in adj[u]:
                nd = du + tt
                if nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u
                    prev_e[v] = eid
                    heapq.heappush(pq, (nd, v))
        if not math.isfinite(dist[d]):
            return RouteResult("unreachable", o, d, t0, engine="python-frozen")
        nodes, edges = [], []
        cur = d
        while cur != -1:
            nodes.append(cur)
            if cur == o:
                break
            edges.append(prev_e[cur])
            cur = prev[cur]
        nodes.reverse()
        edges.reverse()
        timeline, valid, violations = self.validate_edges(edges, t0)
        entries = [step["entry_s"] for step in timeline]
        exits = [step["exit_s"] for step in timeline]
        legal = [step["legal"] for step in timeline]
        arrival = exits[-1] if exits else t0
        return RouteResult(
            "ok", o, d, t0, arrival=arrival, duration=arrival - t0,
            nodes=nodes, edges=edges, entries=entries, exits=exits, legal=legal,
            engine="python-frozen",
        )
