"""Graph data model and serialization for the tidal road network."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .schedule import Window, always_open, normalize_windows

BIN_MAGIC = b"TNBN0002"
BIN_MAGIC_V1 = b"TNBN0001"


@dataclass
class Node:
    id: int
    name: str
    x: float
    y: float
    kind: str = "junction"  # "station" | "junction"

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "x": self.x, "y": self.y, "kind": self.kind}


@dataclass
class Edge:
    id: int
    u: int
    v: int
    tt: float  # calibrated free-flow traversal seconds
    windows: tuple[Window, ...] = field(default_factory=always_open)
    cls: str = "local"
    segment: str | None = None  # physical road segment id (tidal pairs share one)
    role: int | None = None  # 0/1 role inside a tidal segment pair

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "u": self.u,
            "v": self.v,
            "tt": round(self.tt, 6),
            "windows": [[lo, hi] for lo, hi in self.windows],
            "cls": self.cls,
            "segment": self.segment,
            "role": self.role,
        }


class GraphData:
    """Directed graph. Node ids and edge ids are dense zero-based indices."""

    def __init__(
        self,
        nodes: list[Node] | None = None,
        edges: list[Edge] | None = None,
        stations: list[int] | None = None,
        name: str = "tidalnet",
        flip_s: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.nodes: list[Node] = nodes or []
        self.edges: list[Edge] = edges or []
        self.stations: list[int] = stations or []
        self.name = name
        self.flip_s = flip_s
        self.meta: dict[str, Any] = meta or {}

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def m(self) -> int:
        return len(self.edges)

    def node(self, node_id: int) -> Node:
        return self.nodes[node_id]

    def edge(self, edge_id: int) -> Edge:
        return self.edges[edge_id]

    def station_name(self, node_id: int) -> str:
        return self.nodes[node_id].name

    def station_id_by_name(self, name: str) -> int:
        for nd in self.nodes:
            if nd.name == name or nd.id == name:
                return nd.id
        raise KeyError(f"unknown station/node: {name!r}")

    def adjacency(self) -> list[list[int]]:
        adj: list[list[int]] = [[] for _ in self.nodes]
        for e in self.edges:
            adj[e.u].append(e.id)
        return adj

    def with_weights(self, weights: dict[int, float] | list[float]) -> "GraphData":
        """Return a copy whose edge traversal times are replaced by trained ones."""
        edges = [
            Edge(
                id=e.id,
                u=e.u,
                v=e.v,
                tt=float(weights[e.id]) if isinstance(weights, list) else float(weights.get(e.id, e.tt)),
                windows=e.windows,
                cls=e.cls,
                segment=e.segment,
                role=e.role,
            )
            for e in self.edges
        ]
        return GraphData(list(self.nodes), edges, list(self.stations), self.name, self.flip_s, dict(self.meta))

    def with_windows(self, windows_by_edge: dict[int, tuple[Window, ...]], *, flip_s: float | None = None) -> "GraphData":
        edges = []
        for e in self.edges:
            w = windows_by_edge.get(e.id, e.windows)
            edges.append(
                Edge(e.id, e.u, e.v, e.tt, normalize_windows(w), e.cls, e.segment, e.role)
            )
        return GraphData(list(self.nodes), edges, list(self.stations), self.name,
                         self.flip_s if flip_s is None else flip_s, dict(self.meta))

    # ---------- JSON (demo / UI / fixtures) ----------

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "tidalnet-graph/1",
            "name": self.name,
            "flip_s": self.flip_s,
            "meta": self.meta,
            "nodes": [nd.to_dict() for nd in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "stations": self.stations,
        }

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GraphData":
        nodes = [Node(**{k: v for k, v in nd.items()}) for nd in d["nodes"]]
        edges = []
        for ed in d["edges"]:
            edges.append(
                Edge(
                    id=ed["id"],
                    u=ed["u"],
                    v=ed["v"],
                    tt=float(ed["tt"]),
                    windows=normalize_windows(ed.get("windows", [])),
                    cls=ed.get("cls", "local"),
                    segment=ed.get("segment"),
                    role=ed.get("role"),
                )
            )
        return cls(nodes, edges, list(d.get("stations", [])), d.get("name", "tidalnet"),
                   d.get("flip_s"), d.get("meta", {}))

    @classmethod
    def read_json(cls, path: str | Path) -> "GraphData":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---------- compact binary for the native core ----------

    def write_binary(self, path: str | Path) -> None:
        grid_nx = int(self.meta.get("nx", 0) or 0)
        grid_ny = int(self.meta.get("ny", 0) or 0)
        with open(path, "wb") as f:
            f.write(BIN_MAGIC)
            f.write(struct.pack("<iii", self.n, self.m, len(self.stations)))
            for e in self.edges:
                f.write(struct.pack("<iidi", e.u, e.v, e.tt, len(e.windows)))
                for lo, hi in e.windows:
                    f.write(struct.pack("<dd", lo, hi))
            for sid in self.stations:
                f.write(struct.pack("<i", sid))
            # v2 trailing grid hint: 0,0 means an unstructured graph; the native
            # core uses a direction-aware Manhattan A* heuristic only when the
            # whole graph is a pure unit-step grid.
            f.write(struct.pack("<ii", grid_nx, grid_ny))

    @classmethod
    def read_binary(cls, path: str | Path) -> "GraphData":
        data = Path(path).read_bytes()
        if data[:8] not in (BIN_MAGIC, BIN_MAGIC_V1):
            raise ValueError("bad tidalnet binary magic")
        off = 8
        n, m, s = struct.unpack_from("<iii", data, off)
        off += 12
        nodes = [Node(i, f"n{i}", 0.0, 0.0) for i in range(n)]
        edges: list[Edge] = []
        for eid in range(m):
            u, v, tt, nw = struct.unpack_from("<iidi", data, off)
            off += 20
            wins = []
            for _ in range(nw):
                lo, hi = struct.unpack_from("<dd", data, off)
                off += 16
                wins.append((lo, hi))
            edges.append(Edge(eid, u, v, tt, tuple(wins)))
        stations = list(struct.unpack_from(f"<{s}i", data, off)) if s else []
        off += 4 * s
        meta: dict[str, Any] = {}
        if data[:8] == BIN_MAGIC and off + 8 <= len(data):
            nx, ny = struct.unpack_from("<ii", data, off)
            meta = {"nx": nx, "ny": ny}
        return cls(nodes, edges, stations, meta=meta)


def write_json_file(path: str | Path, obj: Any) -> None:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json_file(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
