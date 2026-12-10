"""Unified routing facade: native C++ core when available, pure-Python oracle
as fallback and as the independent cross-check."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from .cext import NativeEngine, result_to_route
from .model import GraphData, read_json_file
from .router import PyRouter, RouteResult


class Engine:
    def __init__(self, graph: GraphData, *, use_native: bool = True, label: str = "") -> None:
        self.graph = graph
        self.label = label
        self.py = PyRouter(graph)
        self.native: NativeEngine | None = None
        self.native_error: str | None = None
        if use_native:
            tmp_path = None
            try:
                fd, tmp_path = tempfile.mkstemp(suffix=".tnb", prefix="tidalnet_")
                os.close(fd)
                graph.write_binary(tmp_path)
                self.native = NativeEngine(tmp_path)
            except Exception as exc:  # pragma: no cover - environment dependent
                self.native_error = repr(exc)
                self.native = None
            finally:
                if tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

    @property
    def backend(self) -> str:
        return "native-hybrid" if self.native is not None else "python-td"

    def query(self, o: int, d: int, t0: float, *, exact: bool = False) -> RouteResult:
        if self.native is not None:
            raw = self.native.query_td(o, d, t0) if exact else self.native.query(o, d, t0)
            name = "native-td" if exact else ("native-index" if raw.get("via_index") else "native-td-fallback")
            return result_to_route(raw, self.graph, engine_name=name)
        return self.py.route(o, d, t0)

    def validate_edges(self, edges: list[int], t0: float):
        return self.py.validate_edges(edges, t0)

    def frozen_route(self, o: int, d: int, t0: float) -> RouteResult:
        return self.py.frozen_route(o, d, t0)

    def route_td_python(self, o: int, d: int, t0: float) -> RouteResult:
        return self.py.route(o, d, t0)

    def close(self) -> None:
        if self.native is not None:
            self.native.close()
            self.native = None

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class MapService:
    """Loads the demo dataset and owns the active graph/engine lifecycle."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.graph = GraphData.read_json(self.data_dir / "demo_map.json")
        self.trips_doc = read_json_file(self.data_dir / "measured_trips.json")
        self.scenarios_doc = read_json_file(self.data_dir / "scenarios.json")
        self.ann_doc = read_json_file(self.data_dir / "announcements.json")
        hf_path = self.data_dir / "handover_fixture.json"
        self.handover_fixture = read_json_file(hf_path) if hf_path.exists() else None
        self.trips = self.trips_doc["trips"]
        self.scenarios = self.scenarios_doc["scenarios"]
        self.announcements = self.ann_doc["announcements"]
        self.engine = Engine(self.graph, label="base")
        self.v2: Any = None
        self.engine_v2: Engine | None = None
        self.active_version = "v1-base"
        self.handover_board: Any = None

    def get_handover_board(self, *, version: str = "active"):
        """惰性创建执勤移交看板；严格绑定当前生效版图。"""
        from .handover import HandoverBoard, load_posts

        if self.handover_fixture is None:
            raise KeyError("handover_fixture.json missing; regenerate the dataset")
        if version == "v2":
            if self.v2 is None:
                raise KeyError("v2 not applied; POST /api/announce first")
            graph, version_id = self.v2.graph, self.v2.version_id
        else:
            graph, version_id = self.graph, self.active_version
        if self.handover_board is None or self.handover_board.map_version_id != version_id:
            posts = load_posts(self.handover_fixture)
            self.handover_board = HandoverBoard(posts, graph, self.trips,
                                                map_version_id=version_id)
        return self.handover_board

    def set_global_reversal(self, flip_s: float) -> GraphData:
        """Rebuild the base schedule with one configurable reversal instant."""
        from .schedule import tidal_windows
        wmap: dict[int, tuple] = {}
        for e in self.graph.edges:
            if e.segment is not None and e.role is not None:
                rw = tidal_windows(float(flip_s))
                wmap[e.id] = rw[int(e.role)]
        new_graph = self.graph.with_windows(wmap, flip_s=float(flip_s))
        self.graph = new_graph
        self.engine.close()
        self.engine = Engine(new_graph, label=f"flip-{flip_s:.0f}")
        self.active_version = f"flip-{flip_s:.0f}"
        # 换向时刻重配后，顺延计划与交接单都要按新时刻重建。
        self._rebuild_handover_fixture(new_graph)
        self.handover_board = None
        return new_graph

    def _rebuild_handover_fixture(self, graph: GraphData) -> None:
        from .handover import build_handover_fixture
        if self.handover_fixture is not None:
            seed = int(self.handover_fixture.get("seed", 20261210))
            self.handover_fixture = build_handover_fixture(graph, seed=seed)

    def apply_announcements(self):
        from .announcements import apply_announcements
        self.v2 = apply_announcements(self.graph, self.announcements)
        if self.engine_v2 is not None:
            self.engine_v2.close()
        self.engine_v2 = Engine(self.v2.graph, label=self.v2.version_id)
        self.active_version = self.v2.version_id
        # 生效版图换版，旧交接单作废，看板在下次请求时按 v2 重建。
        self.handover_board = None
        return self.v2

    def query(self, o: int | str, d: int | str, t0: float, *, version: str = "v1",
              exact: bool = False) -> RouteResult:
        if isinstance(o, str):
            o = self.graph.station_id_by_name(o) if version == "v1" else self.v2.graph.station_id_by_name(o)
        if isinstance(d, str):
            d = self.graph.station_id_by_name(d) if version == "v1" else self.v2.graph.station_id_by_name(d)
        if version == "v2" and self.engine_v2 is not None:
            return self.engine_v2.query(o, d, t0, exact=exact)
        return self.engine.query(o, d, t0, exact=exact)

    def close(self) -> None:
        self.engine.close()
        if self.engine_v2 is not None:
            self.engine_v2.close()
