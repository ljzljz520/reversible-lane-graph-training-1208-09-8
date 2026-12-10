"""Deterministic world generation.

Produces:
  * a small demo city with reversible tidal corridors and parallel roads,
  * the built-in 90 measured trips spanning the reversal,
  * crafted boundary scenarios (departure-legal / mid-trip flip and
    just-missed-entrance parallel controls),
  * late seat announcements,
  * a 400k-directed-edge stress graph for the performance gate.

Everything is seeded so acceptance runs are reproducible.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .model import Edge, GraphData, Node, write_json_file
from .router import PyRouter
from .schedule import earliest_entry, is_legal
from .timeutil import DAY

DEMO_SEED = 20261210
DEMO_FLIP_S = 7 * 3600 + 30 * 60  # 07:30:00 = 27000

# Demo grid: 9 columns x 6 rows, uniform 150 m blocks.
COLS_X = [0, 150, 300, 450, 600, 750, 900, 1050, 1200]
ROWS_Y = [100, 250, 400, 550, 700, 850]
NX_D, NY_D = len(COLS_X), len(ROWS_Y)

TIDAL_COL = 4   # x=600 Central Blvd, north-south tidal corridor C1
TIDAL_ROW = 2   # y=400 Midtown Ave, east-west tidal corridor C2
PARALLEL_COLS = (2, 6)  # x=300 West Parallel, x=900 East Parallel
ARTERIAL_ROWS = (0, 4)


def node_id(i: int, j: int, nx: int = NX_D) -> int:
    return j * nx + i


def _factor(seed: int) -> float:
    z = (seed * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z ^= z >> 31
    return 0.92 + 0.16 * (z / 2**64)


def _speed_for(i: int, j: int, horizontal: bool, tidal: bool) -> float:
    if tidal:
        return 17.0 if not horizontal else 16.0
    if horizontal and j in ARTERIAL_ROWS:
        return 14.0
    if not horizontal and i in PARALLEL_COLS:
        return 15.0
    if not horizontal and i == TIDAL_COL:
        return 15.0
    return 9.0


STATION_SPECS: list[tuple[str, int, int]] = [
    ("ST_PORT", 0, 0),
    ("ST_WEST_GATE", 0, 2),
    ("ST_SOUTH_WEST", 2, 0),
    ("ST_WEST_MID", 2, 2),
    ("ST_NORTH_WEST", 2, 4),
    ("ST_SOUTH_HUB", 4, 0),
    ("ST_CENTRAL", 4, 2),
    ("ST_NORTH_HUB", 4, 4),
    ("ST_NORTH_GATE", 4, 5),
    ("ST_SOUTH_EAST", 6, 0),
    ("ST_EAST_MID", 6, 2),
    ("ST_NORTH_EAST", 6, 4),
    ("ST_EAST_GATE", 8, 2),
    ("ST_AIRPORT", 8, 5),
]


def build_demo_graph(flip_s: float = DEMO_FLIP_S) -> GraphData:
    nodes: list[Node] = []
    station_ids: list[int] = []
    station_pos: dict[str, tuple[int, int]] = {name: (i, j) for name, i, j in STATION_SPECS}
    station_node_by_pos: dict[tuple[int, int], int] = {}
    for j, y in enumerate(ROWS_Y):
        for i, x in enumerate(COLS_X):
            nid = node_id(i, j)
            name = f"J_{i}_{j}"
            kind = "junction"
            for sname, si, sj in STATION_SPECS:
                if si == i and sj == j:
                    name = sname
                    kind = "station"
                    station_ids.append(nid)
                    station_node_by_pos[(i, j)] = nid
            nodes.append(Node(nid, name, float(x), float(y), kind))

    edges: list[Edge] = []
    eid_counter = 0

    def add(u: int, v: int, length: float, speed: float, windows, cls: str,
            segment: str | None = None, role: int | None = None) -> None:
        nonlocal eid_counter
        tt = length / speed * _factor(eid_counter + 1009)
        edges.append(Edge(eid_counter, u, v, tt, tuple(windows), cls, segment, role))
        eid_counter += 1

    before = ((0.0, float(flip_s)),)
    after = ((float(flip_s), float(DAY)),)
    allday = ((0.0, float(DAY)),)

    for j in range(NY_D):
        for i in range(NX_D):
            u = node_id(i, j)
            if i + 1 < NX_D:
                v = node_id(i + 1, j)
                length = abs(COLS_X[i + 1] - COLS_X[i])
                tidal = j == TIDAL_ROW
                speed = _speed_for(i, j, True, tidal)
                if tidal:
                    add(u, v, length, speed, before, "tidal", "C2-Midtown", 0)
                    add(v, u, length, speed, after, "tidal", "C2-Midtown", 1)
                else:
                    add(u, v, length, speed, allday, "arterial" if j in ARTERIAL_ROWS else "local")
                    add(v, u, length, speed, allday, "arterial" if j in ARTERIAL_ROWS else "local")
            if j + 1 < NY_D:
                u = node_id(i, j)
                v = node_id(i, j + 1)
                length = abs(ROWS_Y[j + 1] - ROWS_Y[j])
                tidal = i == TIDAL_COL
                speed = _speed_for(i, j, False, tidal)
                if tidal:
                    add(u, v, length, speed, before, "tidal", "C1-Central", 0)
                    add(v, u, length, speed, after, "tidal", "C1-Central", 1)
                else:
                    cls = "arterial" if i in PARALLEL_COLS else "local"
                    add(u, v, length, speed, allday, cls)
                    add(v, u, length, speed, allday, cls)

    g = GraphData(nodes, edges, station_ids, name="tidal-demo-city", flip_s=float(flip_s),
                  meta={"seed": DEMO_SEED, "demo": True, "nx": NX_D, "ny": NY_D,
                        "tidal_segments": ["C1-Central", "C2-Midtown"]})
    g.meta["station_positions"] = {name: list(pos) for name, pos in station_pos.items()}
    return g


# ---------------------------------------------------------------------------
# 90 measured trips
# ---------------------------------------------------------------------------

CORRIDOR_OD_POOL: list[tuple[str, str]] = [
    ("ST_SOUTH_HUB", "ST_NORTH_HUB"),
    ("ST_NORTH_HUB", "ST_SOUTH_HUB"),
    ("ST_SOUTH_HUB", "ST_NORTH_GATE"),
    ("ST_NORTH_GATE", "ST_SOUTH_HUB"),
    ("ST_SOUTH_WEST", "ST_NORTH_HUB"),
    ("ST_SOUTH_EAST", "ST_NORTH_HUB"),
    ("ST_SOUTH_WEST", "ST_NORTH_EAST"),
    ("ST_SOUTH_EAST", "ST_NORTH_WEST"),
    ("ST_WEST_MID", "ST_EAST_MID"),
    ("ST_EAST_MID", "ST_WEST_MID"),
    ("ST_WEST_GATE", "ST_EAST_GATE"),
    ("ST_PORT", "ST_AIRPORT"),
    ("ST_CENTRAL", "ST_NORTH_HUB"),
    ("ST_SOUTH_HUB", "ST_CENTRAL"),
    ("ST_NORTH_WEST", "ST_EAST_MID"),
    ("ST_WEST_MID", "ST_NORTH_EAST"),
]


def build_measured_trips(graph: GraphData, count: int = 90, seed: int = DEMO_SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed + 1)
    router = PyRouter(graph)
    names = [graph.nodes[sid].name for sid in graph.stations]
    flip = float(graph.flip_s or DEMO_FLIP_S)
    trips: list[dict[str, Any]] = []
    idx = 0

    def add_trip(o_name: str, d_name: str, t: float, regime: str) -> None:
        nonlocal idx
        o = graph.station_id_by_name(o_name)
        d = graph.station_id_by_name(d_name)
        if o == d:
            return
        res = router.route(o, d, t)
        if res.status != "ok":
            return
        edge_times = []
        for eid in res.edges:
            obs = graph.edges[eid].tt + rng.gauss(0.0, 0.35)
            edge_times.append(round(max(1.0, obs), 1))
        measured_duration = round(sum(edge_times), 1)
        tidal_edges = [eid for eid in res.edges if graph.edges[eid].segment is not None]
        trips.append({
            "trip_id": f"M{idx:03d}",
            "batch": "measured90",
            "regime": regime,
            "origin": o_name,
            "destination": d_name,
            "origin_id": o,
            "destination_id": d,
            "depart_s": round(t, 1),
            "reversal_s": flip,
            "path_edges": res.edges,
            "path_nodes": res.nodes,
            "entry_times_s": [round(x, 2) for x in res.entries],
            "true_duration_s": round(res.duration, 2),
            "edge_times_s": edge_times,
            "measured_duration_s": measured_duration,
            "uses_tidal": bool(tidal_edges),
            "tidal_segments": sorted({graph.edges[e].segment for e in tidal_edges}),
        })
        idx += 1

    # 40 before the flip, 40 after, 10 straddling the boundary window.
    for k in range(40):
        t = rng.uniform(flip - 10800, flip - 1200)
        if rng.random() < 0.6:
            o, d = rng.choice(CORRIDOR_OD_POOL)
        else:
            o, d = rng.sample(names, 2)
        add_trip(o, d, t, "before")
    for k in range(40):
        t = rng.uniform(flip + 1200, flip + 10800)
        if rng.random() < 0.6:
            o, d = rng.choice(CORRIDOR_OD_POOL)
        else:
            o, d = rng.sample(names, 2)
        add_trip(o, d, t, "after")
    for k in range(10):
        t = rng.uniform(flip - 900, flip + 900)
        o, d = rng.choice(CORRIDOR_OD_POOL[:14])
        add_trip(o, d, t, "boundary")

    # Trim/pad to exactly `count` (add_trip skips degenerate pairs).
    while len(trips) < count:
        o, d = rng.sample(names, 2)
        add_trip(o, d, rng.uniform(flip - 3600, flip + 3600), "pad")
    return trips[:count]


# ---------------------------------------------------------------------------
# Crafted boundary scenarios
# ---------------------------------------------------------------------------

def _edge_by_endpoints(graph: GraphData, u: int, v: int, segment: str | None = None) -> Edge | None:
    for e in graph.edges:
        if e.u == u and e.v == v and (segment is None or e.segment == segment):
            return e
    return None


def craft_scenarios(graph: GraphData) -> list[dict[str, Any]]:
    """Search departure seconds that force the two required phenomena."""
    router = PyRouter(graph)
    flip = float(graph.flip_s or DEMO_FLIP_S)
    scenarios: list[dict[str, Any]] = []

    def name_to_id(n: str) -> int:
        return graph.station_id_by_name(n)

    # --- Group A: departure legal, but the trip hits the reversal mid-route --
    crossing_ods = [
        ("ST_SOUTH_HUB", "ST_NORTH_HUB", "C1-Central"),
        ("ST_SOUTH_HUB", "ST_NORTH_GATE", "C1-Central"),
        ("ST_SOUTH_WEST", "ST_NORTH_HUB", "C1-Central"),
        ("ST_SOUTH_EAST", "ST_NORTH_HUB", "C1-Central"),
        ("ST_PORT", "ST_NORTH_HUB", "C1-Central"),
        ("ST_SOUTH_HUB", "ST_NORTH_EAST", "C1-Central"),
        ("ST_SOUTH_WEST", "ST_NORTH_GATE", "C1-Central"),
        ("ST_SOUTH_EAST", "ST_NORTH_GATE", "C1-Central"),
        ("ST_WEST_MID", "ST_EAST_MID", "C2-Midtown"),
        ("ST_WEST_GATE", "ST_EAST_GATE", "C2-Midtown"),
    ]
    for k, (oname, dname, seg) in enumerate(crossing_ods):
        o, d = name_to_id(oname), name_to_id(dname)
        chosen = None
        for t in range(int(flip) - 45, int(flip) - 0):
            fr = router.frozen_route(o, d, float(t))
            if fr.status != "ok" or fr.legal and all(fr.legal):
                # frozen path must look valid at departure but violate later windows
                _, valid, violations = router.validate_edges(fr.edges, float(t))
                if valid:
                    continue
            td = router.route(o, d, float(t))
            if td.status != "ok" or not all(td.legal):
                continue
            if td.edges == fr.edges:
                continue
            chosen = (float(t), fr, td)
            break
        if chosen is None:
            # widened search
            for t in range(int(flip) - 120, int(flip) + 1):
                fr = router.frozen_route(o, d, float(t))
                if fr.status != "ok":
                    continue
                _, valid, _ = router.validate_edges(fr.edges, float(t))
                td = router.route(o, d, float(t))
                if not valid and td.status == "ok" and all(td.legal) and td.edges != fr.edges:
                    chosen = (float(t), fr, td)
                    break
        if chosen is None:
            continue
        t, fr, td = chosen
        _, fr_valid, fr_viol = router.validate_edges(fr.edges, t)
        scenarios.append({
            "scenario_id": f"X{k+1:02d}",
            "kind": "depart_legal_hit_reversal",
            "segment": seg,
            "origin": oname,
            "destination": dname,
            "origin_id": o,
            "destination_id": d,
            "depart_s": t,
            "reversal_s": flip,
            "reference_td": {
                "edges": td.edges,
                "nodes": td.nodes,
                "duration_s": round(td.duration, 2),
                "entries_s": [round(x, 2) for x in td.entries],
                "legal": td.legal,
            },
            "frozen_baseline": {
                "edges": fr.edges,
                "duration_s": round(fr.duration, 2),
                "valid_under_real_times": fr_valid,
                "violations": fr_viol,
            },
            "expect": {
                "td_path_valid": True,
                "frozen_path_invalid": True,
                "td_differs_from_frozen": True,
            },
        })

    # --- Group B: just missed the tidal entrance, parallel road still works ---
    # Every OD is oriented along the segment's role-0 (pre-flip legal) direction.
    miss_ods = [
        ("ST_SOUTH_HUB", "ST_NORTH_HUB", "C1-Central"),    # mouth origin
        ("ST_SOUTH_HUB", "ST_NORTH_GATE", "C1-Central"),    # mouth origin, longer
        ("ST_WEST_MID", "ST_EAST_MID", "C2-Midtown"),       # on C2 at i=2
        ("ST_WEST_GATE", "ST_EAST_MID", "C2-Midtown"),     # C2 mouth at i=0
        ("ST_SOUTH_WEST", "ST_NORTH_HUB", "C1-Central"),    # approach via south row
        ("ST_SOUTH_EAST", "ST_NORTH_HUB", "C1-Central"),    # approach via south row
        ("ST_PORT", "ST_NORTH_HUB", "C1-Central"),          # long approach
        ("ST_SOUTH_HUB", "ST_EAST_MID", "C2-Midtown"),      # C1 then C2 approach
    ]
    for k, (oname, dname, seg) in enumerate(miss_ods):
        o, d = name_to_id(oname), name_to_id(dname)
        intent = router.frozen_route(o, d, float(flip) - 300.0)
        first_idx = next(
            i for i, eid in enumerate(intent.edges)
            if graph.edges[eid].segment == seg and graph.edges[eid].role == 0
        )
        entrance_eid = intent.edges[first_idx]
        prefix_tt = sum(graph.edges[eid].tt for eid in intent.edges[:first_idx])

        chosen = None
        chosen_delta = None
        for delta in (4.0, 7.0, 10.0, 14.0, 18.0, 22.0, 27.0):
            t = flip + delta - prefix_tt
            timeline, intent_valid, intent_viol = router.validate_edges(intent.edges, t)
            td = router.route(o, d, t)
            if td.status != "ok" or not all(td.legal):
                continue
            if entrance_eid in td.edges:
                continue
            if td.edges == intent.edges:
                continue
            chosen = (t, td, intent_valid, intent_viol)
            chosen_delta = delta
            break
        if chosen is None:  # pragma: no cover - topology guarantees alternatives
            continue
        t, td, intent_valid, intent_viol = chosen
        nominal_entrance = t + prefix_tt  # time the naive intent would reach the mouth
        scenarios.append({
            "scenario_id": f"P{k+1:02d}",
            "kind": "missed_entrance_parallel",
            "segment": seg,
            "origin": oname,
            "destination": dname,
            "origin_id": o,
            "destination_id": d,
            "depart_s": round(t, 1),
            "reversal_s": flip,
            "miss_delta_s": round(chosen_delta, 1),
            "direct_entrance_s": round(nominal_entrance, 1),
            "entrance_edge_id": entrance_eid,
            "prefix_travel_s": round(prefix_tt, 2),
            "direct_intent": {
                "edges": intent.edges,
                "valid_under_real_times": intent_valid,
                "violations": intent_viol,
            },
            "reference_td": {
                "edges": td.edges,
                "nodes": td.nodes,
                "duration_s": round(td.duration, 2),
                "entries_s": [round(x, 2) for x in td.entries],
                "legal": td.legal,
            },
            "expect": {
                "td_path_valid": True,
                "direct_role0_rejected_at_entrance": True,
                "td_avoids_entrance_edge": True,
                "td_differs_from_direct_intent": True,
                "uses_alternative_route": True,
            },
        })
    return scenarios


# ---------------------------------------------------------------------------
# Late announcements (fixture specs; applied by tidalnet.announcements)
# ---------------------------------------------------------------------------

def build_announcements(graph: GraphData) -> list[dict[str, Any]]:
    flip = float(graph.flip_s or DEMO_FLIP_S)
    # ANN-001: construction closes the West Parallel segment between y=250 and
    # y=400 (column i=2, rows j=1->2) from 09:00 onward, both directions.
    close_edges: list[int] = []
    for e in graph.edges:
        if e.segment is None and (e.u % NX_D) == 2 and (e.v % NX_D) == 2:
            uj = e.u // NX_D
            vj = e.v // NX_D
            if {uj, vj} == {1, 2}:
                close_edges.append(e.id)
    eff1 = flip + 3600  # 08:30
    ann1 = {
        "id": "ANN-001",
        "seat": "seat-A",
        "kind": "window_override",
        "title": "West Parallel construction closure (j1<->j2)",
        "effective_s": eff1,
        "description": "Both directions of x=300 between y=250 and y=400 closed from effective time.",
        "edge_windows": {str(eid): [[0.0, eff1]] for eid in close_edges},
    }
    # ANN-002: C2 reversal moved 07:30 -> 08:00 by a late seat announcement.
    t2 = flip + 1800
    ann2 = {
        "id": "ANN-002",
        "seat": "seat-B",
        "kind": "tidal_flip_shift",
        "segment": "C2-Midtown",
        "new_flip_s": t2,
        "title": "C2 Midtown reversal delayed to 08:00",
        "description": "Late announcement extends the eastbound morning phase by 30 minutes.",
    }
    # ANN-003: a new directed bypass link opens (two directed arcs).
    u = node_id(3, 1)  # (450,250)
    v = node_id(5, 2)  # (750,400)
    ann3 = {
        "id": "ANN-003",
        "seat": "seat-A",
        "kind": "edge_add",
        "title": "New diagonal bypass link opened",
        "description": "Adds a fast two-way connector between the southwest and northeast grid.",
        "new_edges": [
            {"u": u, "v": v, "tt": 11.0, "windows": [[0.0, DAY]], "cls": "bypass", "segment": "BYPASS-1", "role": None},
            {"u": v, "v": u, "tt": 11.0, "windows": [[0.0, DAY]], "cls": "bypass", "segment": "BYPASS-1", "role": None},
        ],
    }
    return [ann1, ann2, ann3]


def write_demo_dataset(data_dir: str | Path) -> dict[str, Path]:
    from .handover import build_handover_fixture
    data = Path(data_dir)
    data.mkdir(parents=True, exist_ok=True)
    graph = build_demo_graph()
    trips = build_measured_trips(graph)
    scenarios = craft_scenarios(graph)
    anns = build_announcements(graph)
    handover = build_handover_fixture(graph)
    paths = {
        "graph": data / "demo_map.json",
        "trips": data / "measured_trips.json",
        "scenarios": data / "scenarios.json",
        "announcements": data / "announcements.json",
        "handover": data / "handover_fixture.json",
        "manifest": data / "manifest.json",
    }
    graph.write_json(paths["graph"])
    write_json_file(paths["trips"], {"format": "tidalnet/trips/1", "count": len(trips), "trips": trips})
    write_json_file(paths["scenarios"], {"format": "tidalnet/scenarios/1", "count": len(scenarios), "scenarios": scenarios})
    write_json_file(paths["announcements"], {"format": "tidalnet/announcements/1", "count": len(anns), "announcements": anns})
    write_json_file(paths["handover"], handover)
    write_json_file(paths["manifest"], {
        "seed": DEMO_SEED,
        "flip_s": DEMO_FLIP_S,
        "flip_clock": "07:30:00",
        "nodes": graph.n,
        "edges": graph.m,
        "stations": len(graph.stations),
        "measured_trips": len(trips),
        "crossing_scenarios": sum(1 for s in scenarios if s["kind"] == "depart_legal_hit_reversal"),
        "miss_scenarios": sum(1 for s in scenarios if s["kind"] == "missed_entrance_parallel"),
        "handover_posts": len(handover["posts"]),
        "delayed_junctions": len(handover["delayed_junctions"]),
    })
    return paths


# ---------------------------------------------------------------------------
# 400k-edge stress graph
# ---------------------------------------------------------------------------

def build_big_graph(nx: int = 402, ny: int = 250, flip_s: float = DEMO_FLIP_S) -> GraphData:
    """400,696 directed edges on a 402x250 grid (100,500 nodes)."""
    n = nx * ny
    nodes = [Node(i, f"n{i}", float((i % nx) * 100), float((i // nx) * 100)) for i in range(n)]
    tidal_cols = {40, 110, 180, 250, 320, 380}
    tidal_rows = {40, 100, 160, 220}
    before = ((0.0, float(flip_s)),)
    after = ((float(flip_s), float(DAY)),)
    allday = ((0.0, float(DAY)),)
    edges: list[Edge] = []
    eid = 0

    def nid(i: int, j: int) -> int:
        return j * nx + i

    for j in range(ny):
        for i in range(nx):
            u = nid(i, j)
            if i + 1 < nx:
                v = nid(i + 1, j)
                tidal = j in tidal_rows
                base = 6.25 if tidal else 8.333
                f1 = 0.85 + 0.30 * _factor(eid + 1)
                f2 = 0.85 + 0.30 * _factor(eid + 2)
                if tidal:
                    edges.append(Edge(eid, u, v, base * f1, before, "tidal", f"BR{j}", 0)); eid += 1
                    edges.append(Edge(eid, v, u, base * f2, after, "tidal", f"BR{j}", 1)); eid += 1
                else:
                    edges.append(Edge(eid, u, v, base * f1, allday, "road")); eid += 1
                    edges.append(Edge(eid, v, u, base * f2, allday, "road")); eid += 1
            if j + 1 < ny:
                v = nid(i, j + 1)
                tidal = i in tidal_cols
                base = 6.25 if tidal else 10.0
                f1 = 0.85 + 0.30 * _factor(eid + 3)
                f2 = 0.85 + 0.30 * _factor(eid + 4)
                if tidal:
                    edges.append(Edge(eid, u, v, base * f1, before, "tidal", f"BC{i}", 0)); eid += 1
                    edges.append(Edge(eid, v, u, base * f2, after, "tidal", f"BC{i}", 1)); eid += 1
                else:
                    edges.append(Edge(eid, u, v, base * f1, allday, "road")); eid += 1
                    edges.append(Edge(eid, v, u, base * f2, allday, "road")); eid += 1

    stations = [nid(c, r) for r in (0, 83, 166, 249) for c in (0, 67, 134, 201, 268, 335, 401)]
    return GraphData(nodes, edges, stations, name="tidal-big-400k", flip_s=float(flip_s),
                     meta={"nx": nx, "ny": ny, "tidal_cols": sorted(tidal_cols),
                           "tidal_rows": sorted(tidal_rows)})


def ensure_big_binary(data_dir: str | Path, *, nx: int = 402, ny: int = 250,
                      force: bool = False) -> Path:
    data = Path(data_dir)
    data.mkdir(parents=True, exist_ok=True)
    bin_path = data / f"big_map_{nx}x{ny}.tnb"
    meta_path = data / f"big_map_{nx}x{ny}.meta.json"
    if bin_path.exists() and meta_path.exists() and not force:
        return bin_path
    g = build_big_graph(nx, ny)
    g.write_binary(bin_path)
    write_json_file(meta_path, {"nodes": g.n, "edges": g.m, "stations": g.stations,
                                 "flip_s": g.flip_s, "nx": nx, "ny": ny})
    return bin_path
