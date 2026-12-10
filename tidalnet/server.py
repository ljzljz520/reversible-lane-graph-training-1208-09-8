"""Stdlib HTTP API + static web UI for the TidalNet training map.

Endpoints
---------
GET  /                        web/index.html (dependency-free canvas UI)
GET  /api/state[?compact=1]   full demo graph for the canvas / compact station list
GET  /api/trips               the built-in 90 measured trips
GET  /api/scenarios           the 18 crafted boundary/miss scenarios
GET  /api/announcements       the three late-announcement fixtures
GET  /api/fast?o=&d=&t=       compact station-pair answer (throughput endpoint)
POST /api/query               full time-aware route with per-edge timeline
POST /api/reversal            set the global reversal instant (interactive mode)
POST /api/train               batch / partition training + 0.04-min comparison
POST /api/announce            merge announcements into v2 and re-verify routes

``workers > 1`` runs one process per worker with SO_REUSEPORT; the read-only
query surface is then horizontally scaled. Control-plane mutations (reversal,
training, announcements) are process-local, so the interactive UI defaults to
``--workers 1``; the multi-worker mode is used for the load test.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import time
import multiprocessing as mp
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .announcements import apply_announcements, reverify_routes
from .service import MapService
from .timeutil import parse_clock
from .handover import (
    HandoverError,
    load_posts,
    predict_pressure_batch,
    static_regime_snapshot,
)

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_BODY = 2 * 1024 * 1024


class ReusePortThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def server_bind(self) -> None:  # pragma: no cover - platform specific
        if hasattr(socket, "SO_REUSEPORT"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        super().server_bind()


def _compact_state(svc: MapService) -> dict[str, Any]:
    g = svc.graph
    return {
        "format": "tidalnet/state-compact/1",
        "name": g.name,
        "flip_s": float(g.flip_s or 0.0),
        "flip_clock": _clock(g.flip_s),
        "n_nodes": g.n,
        "n_edges": g.m,
        "stations": list(g.stations),
        "station_names": {str(sid): g.nodes[sid].name for sid in g.stations},
        "active_version": svc.active_version,
        "v2_available": svc.engine_v2 is not None,
    }


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return ""
    s = int(round(float(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def _full_state(svc: MapService, version: str = "v1") -> dict[str, Any]:
    if version == "v2":
        if svc.v2 is None:
            raise KeyError("v2 not applied; POST /api/announce first")
        doc = svc.v2.graph.to_dict()
        doc["version_id"] = svc.v2.version_id
        doc["announcement_summary"] = {
            "changed_edge_ids": svc.v2.changed_edge_ids,
            "added_edge_ids": svc.v2.added_edge_ids,
            "shifted_segments": svc.v2.shifted_segments,
            "notes": svc.v2.notes,
        }
        return doc
    doc = svc.graph.to_dict()
    doc["version_id"] = svc.active_version
    doc["v2_available"] = svc.engine_v2 is not None
    return doc


def _version_engine(svc: MapService, version: str):
    if version == "v2":
        if svc.engine_v2 is None:
            raise KeyError("v2 not applied; POST /api/announce first")
        return svc.v2.graph, svc.engine_v2
    return svc.graph, svc.engine


def _build_reverify_items(svc: MapService) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for tr in svc.trips:
        items.append({"trip_id": tr["trip_id"], "kind": "measured90",
                      "origin": tr["origin"], "destination": tr["destination"],
                      "origin_id": tr["origin_id"], "destination_id": tr["destination_id"],
                      "depart_s": tr["depart_s"]})
    for s in svc.scenarios:
        items.append({"trip_id": s["scenario_id"], "kind": s["kind"],
                      "origin": s["origin"], "destination": s["destination"],
                      "origin_id": s["origin_id"], "destination_id": s["destination_id"],
                      "depart_s": s["depart_s"]})
    ann1 = svc.announcements[0]
    eff1 = float(ann1["effective_s"])
    for eid_str in ann1["edge_windows"]:
        eid = int(eid_str)
        e = svc.graph.edges[eid]
        items.append({"trip_id": f"ANN1-TARGET-{eid}", "kind": "announcement-target",
                      "origin": f"n{e.u}", "destination": f"n{e.v}",
                      "origin_id": e.u, "destination_id": e.v,
                      "depart_s": eff1 + 600})
    return items


def _train_payload(svc: MapService, mode: str, skews: tuple[float, float]) -> dict[str, Any]:
    from .training import compare_modes, train_batch, train_partition

    if mode == "batch":
        b = train_batch(svc.graph, svc.trips)
        return {"mode": "batch", "fit": b.fit,
                "predictions": b.predictions,
                "graph_flip_s": svc.graph.flip_s}
    if mode == "partition":
        p = train_partition(svc.graph, svc.trips, skews=skews)
        return {"mode": "partition", "fit": p.fit, "predictions": p.predictions,
                "seats": p.schedule_merge_report["seats"],
                "boundary_conflicts_rejected": p.schedule_merge_report["boundary_conflicts_rejected"],
                "conflicts": p.merge_conflicts,
                "policy": p.schedule_merge_report["policy"],
                "graph_flip_s": svc.graph.flip_s}
    b = train_batch(svc.graph, svc.trips)
    p = train_partition(svc.graph, svc.trips, skews=skews)
    cmp = compare_modes(b, p, tolerance_min=0.04)
    return {
        "mode": "compare",
        "tolerance_min": 0.04,
        "compare": {k: v for k, v in cmp.items() if k != "rows"},
        "gap_rows": cmp["rows"],
        "batch_fit": b.fit,
        "partition_fit": p.fit,
        "seats": p.schedule_merge_report["seats"],
        "boundary_conflicts": p.schedule_merge_report["boundary_conflicts_rejected"],
        "conflicts": p.merge_conflicts[:40],
        "policy": p.schedule_merge_report["policy"],
        "graph_flip_s": svc.graph.flip_s,
    }


def _json_safe(obj: Any) -> Any:
    """Convert non-finite floats (Python json emits bare NaN/Infinity) to None
    so every API response is strict JSON parseable by browsers."""
    import math
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


class TidalHandler(BaseHTTPRequestHandler):
    server_version = "TidalNet/1.0"
    protocol_version = "HTTP/1.1"

    @property
    def svc(self) -> MapService:
        return self.server.svc  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        if os.environ.get("TN_HTTP_LOG"):
            super().log_message(fmt, *args)

    def setup(self) -> None:
        super().setup()
        # Keep-alive small JSON replies must not wait on Nagle/delayed-ACK:
        # the client already sets TCP_NODELAY; enable it on the accepted side
        # too so the HTTP throughput gate is not capped by a ~40ms stall.
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    # ---- helpers -----------------------------------------------------------
    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(_json_safe(obj), ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._send_json({"error": message, "status": status}, status=status)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length <= 0:
            return {}
        if length > MAX_BODY:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _parse_time(self, value: Any) -> float:
        if value is None:
            raise ValueError("missing depart time")
        if isinstance(value, (int, float)):
            return float(value)
        return parse_clock(str(value))

    # ---- GET ---------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            q = parse_qs(parsed.query)
            if path in ("/", "/index.html"):
                self._serve_index()
                return
            if path.startswith("/web/"):
                self._serve_static(path[len("/web/"):])
                return
            if path == "/api/state":
                compact = q.get("compact", ["0"])[0] in ("1", "true", "yes")
                version = q.get("version", ["v1"])[0]
                if compact:
                    self._send_json(_compact_state(self.svc))
                else:
                    self._send_json(_full_state(self.svc, version))
                return
            if path == "/api/trips":
                self._send_json({"count": len(self.svc.trips), "trips": self.svc.trips})
                return
            if path == "/api/scenarios":
                self._send_json({"count": len(self.svc.scenarios), "scenarios": self.svc.scenarios})
                return
            if path == "/api/announcements":
                self._send_json({"count": len(self.svc.announcements),
                                 "announcements": self.svc.announcements,
                                 "v2": None if self.svc.v2 is None else {
                                     "version_id": self.svc.v2.version_id,
                                     "changed_edge_ids": self.svc.v2.changed_edge_ids,
                                     "added_edge_ids": self.svc.v2.added_edge_ids,
                                     "shifted_segments": self.svc.v2.shifted_segments}})
                return
            if path == "/api/fast":
                self._handle_fast(q)
                return
            if path == "/api/handover/pressure":
                self._handle_handover_pressure(q)
                return
            if path == "/api/handover/orders":
                self._send_json(self.svc.get_handover_board().snapshot())
                return
            if path == "/api/handover/vacant":
                at_s = self._parse_time(q.get("at", [None])[0])
                self._send_json({"at_s": at_s, "at_clock": _clock(at_s),
                                 "vacant": self.svc.get_handover_board().vacant_posts(at_s)})
                return
            if path == "/api/handover/order":
                key = q.get("post", [""])[0]
                if not key:
                    raise KeyError("post (post_id or display name)")
                self._send_json(self.svc.get_handover_board().order(key))
                return
            if path == "/api/handover/trace":
                key = q.get("post", [""])[0]
                if not key:
                    raise KeyError("post (post_id or display name)")
                self._send_json(self.svc.get_handover_board().trace(key))
                return
            if path == "/api/health":
                self._send_json({"ok": True, "active_version": self.svc.active_version,
                                 "backend": self.svc.engine.backend})
                return
            self._error(404, f"unknown path {path}")
        except HandoverError as exc:
            self._send_json({"error": exc.message, "code": exc.code, "status": 409},
                            status=409)
        except KeyError as exc:
            self._error(400, str(exc).strip("'"))
        except Exception as exc:  # noqa: BLE001
            self._error(500, f"{type(exc).__name__}: {exc}")

    def _handle_fast(self, q: dict[str, list[str]]) -> None:
        try:
            o = int(q.get("o", [""])[0])
            d = int(q.get("d", [""])[0])
            t = float(q.get("t", ["0"])[0])
        except (ValueError, TypeError):
            self._error(400, "o, d must be station ids and t seconds")
            return
        version = q.get("version", ["v1"])[0]
        _, eng = _version_engine(self.svc, version)
        t0 = time.perf_counter_ns()
        if eng.native is not None:
            r = eng.native.fast(o, d, t)
        else:  # pragma: no cover - native build always present in shipped env
            res = eng.query(o, d, t)
            r = {"status": res.status, "duration": res.duration, "arrival": res.arrival,
                 "via_index": res.via_index}
        ms = (time.perf_counter_ns() - t0) / 1e6
        r["query_ms"] = round(ms, 4)
        r["backend"] = eng.backend
        self._send_json(r)

    def _serve_index(self) -> None:
        idx = WEB_DIR / "index.html"
        if not idx.exists():
            self._error(404, "web/index.html missing")
            return
        self._send_bytes(idx.read_bytes(), "text/html; charset=utf-8")

    def _serve_static(self, name: str) -> None:
        if not name or "/" in name or ".." in name:
            self._error(404, "bad static path")
            return
        f = (WEB_DIR / name).resolve()
        try:
            f.relative_to(WEB_DIR.resolve())
        except ValueError:
            self._error(404, "bad static path")
            return
        if not f.is_file():
            self._error(404, "asset not found")
            return
        ctype = "text/javascript; charset=utf-8" if f.suffix == ".js" else \
                "text/css; charset=utf-8" if f.suffix == ".css" else \
                "image/svg+xml" if f.suffix == ".svg" else "application/octet-stream"
        self._send_bytes(f.read_bytes(), ctype)

    # ---- POST --------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        try:
            path = urlparse(self.path).path
            body = self._read_json()
            if path == "/api/query":
                self._handle_query(body)
            elif path == "/api/reversal":
                self._handle_reversal(body)
            elif path == "/api/train":
                self._handle_train(body)
            elif path == "/api/announce":
                self._handle_announce(body)
            elif path == "/api/handover/light":
                self._handle_handover_sign(body, "light")
            elif path == "/api/handover/handoff":
                self._handle_handover_sign(body, "handoff")
            elif path == "/api/handover/accept":
                self._handle_handover_sign(body, "accept")
            elif path == "/api/handover/reassign":
                self._handle_handover_reassign(body)
            else:
                self._error(404, f"unknown path {path}")
        except HandoverError as exc:
            self._send_json({"error": exc.message, "code": exc.code, "status": 409},
                            status=409)
        except json.JSONDecodeError as exc:
            self._error(400, f"invalid JSON: {exc}")
        except KeyError as exc:
            self._error(400, f"missing field {exc}")
        except Exception as exc:  # noqa: BLE001
            self._error(500, f"{type(exc).__name__}: {exc}")

    def _handle_query(self, body: dict[str, Any]) -> None:
        o = body.get("o", body.get("origin"))
        d = body.get("d", body.get("destination"))
        if o is None or d is None:
            raise KeyError("o/d (or origin/destination)")
        t = self._parse_time(body.get("depart", body.get("t", body.get("depart_s"))))
        version = str(body.get("version", "v1"))
        exact = bool(body.get("exact", False))
        res = self.svc.query(o, d, t, version=version, exact=exact)
        out = res.to_dict()
        out["clock_depart"] = _clock(t)
        out["clock_arrival"] = _clock(res.arrival) if res.status == "ok" else None
        self._send_json(out)

    def _handle_reversal(self, body: dict[str, Any]) -> None:
        value = body.get("flip", body.get("flip_s", body.get("reversal")))
        if value is None:
            raise KeyError("flip (seconds or HH:MM:SS)")
        flip = parse_clock(value) if not isinstance(value, (int, float)) else float(value)
        g = self.svc.set_global_reversal(flip)
        self._send_json({"ok": True, "flip_s": g.flip_s, "flip_clock": _clock(g.flip_s),
                        "active_version": self.svc.active_version,
                        "n_edges": g.m, "backend": self.svc.engine.backend})

    def _handle_train(self, body: dict[str, Any]) -> None:
        mode = str(body.get("mode", "compare"))
        skews_raw = body.get("skews", [5.0, -3.0])
        try:
            skews = (float(skews_raw[0]), float(skews_raw[1]))
        except (TypeError, IndexError, ValueError):
            skews = (5.0, -3.0)
        self._send_json(_train_payload(self.svc, mode, skews))

    def _handle_announce(self, body: dict[str, Any]) -> None:
        v2 = self.svc.apply_announcements()
        items = _build_reverify_items(self.svc)
        svc = self.svc

        def route_fn(g: Any, o: int, d: int, t: float) -> Any:
            if g is v2.graph:
                return svc.engine_v2.query(o, d, t)
            return svc.engine.query(o, d, t)

        report = reverify_routes(svc.graph, v2, items, route_fn)
        self._send_json({"ok": True,
                         "version": {"version_id": v2.version_id,
                                     "changed_edge_ids": v2.changed_edge_ids,
                                     "added_edge_ids": v2.added_edge_ids,
                                     "shifted_segments": v2.shifted_segments,
                                     "notes": v2.notes},
                         "reverify": report})

    # ---- 执勤移交 -----------------------------------------------------------
    def _handle_handover_pressure(self, q: dict[str, list[str]]) -> None:
        svc = self.svc
        board = svc.get_handover_board(version=q.get("version", ["active"])[0])
        posts = board.posts
        graph = board.graph
        flip = float(graph.flip_s or 0.0)
        old_snapshot = static_regime_snapshot(graph, max(0.0, flip - 1.0))
        new_snapshot = static_regime_snapshot(graph, flip + 1.0)
        batch = predict_pressure_batch(old_snapshot, new_snapshot, svc.trips, posts,
                                       flip_s=flip)
        self._send_json({"map_version_id": board.map_version_id, **batch})

    def _handover_common(self, body: dict[str, Any]) -> tuple[Any, str, str, float, str, str]:
        key = str(body.get("post") or body.get("post_id") or "")
        if not key:
            raise KeyError("post (post_id or display name)")
        officer = str(body.get("officer") or "")
        if not officer and body.get("_kind") != "light":
            raise KeyError("officer")
        at_s = self._parse_time(body.get("at") or body.get("at_s"))
        operator = str(body.get("operator") or "指挥席-1")
        note = str(body.get("note") or "")
        board = self.svc.get_handover_board()
        board.assert_version(str(body.get("map_version_id", board.map_version_id)))
        return board, key, officer, at_s, operator, note

    def _handle_handover_sign(self, body: dict[str, Any], kind: str) -> None:
        body = dict(body)
        body["_kind"] = kind
        board, key, officer, at_s, operator, note = self._handover_common(body)
        if kind == "light":
            out = board.sign_light_effective(key, at_s, operator=operator, note=note)
        elif kind == "handoff":
            out = board.sign_handoff(key, officer, at_s, operator=operator, note=note)
        else:
            out = board.sign_accept(key, officer, at_s, operator=operator, note=note)
        self._send_json({"ok": True, "order": out})

    def _handle_handover_reassign(self, body: dict[str, Any]) -> None:
        board, key, officer, at_s, operator, note = self._handover_common(body)
        out = board.reassign(key, officer, at_s, operator=operator, note=note)
        self._send_json({"ok": True, **out})


def build_server(svc: MapService, host: str, port: int, *, reuse_port: bool = False
                 ) -> ThreadingHTTPServer:
    cls = ReusePortThreadingHTTPServer if reuse_port else ThreadingHTTPServer
    httpd = cls((host, port), TidalHandler)
    httpd.svc = svc  # type: ignore[attr-defined]
    return httpd


def _serve_worker(host: str, port: int, data_dir: str, worker_id: int) -> None:
    # The parent installs a group-shutdown handler; reset dispositions in the
    # forked worker so a group signal terminates the worker directly instead of
    # running the parent's Process-list handler with copied mp.Process objects.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    svc = MapService(data_dir)
    httpd = build_server(svc, host, port, reuse_port=True)
    print(f"[tidalnet] worker {worker_id} listening on http://{host}:{port} "
          f"(graph {svc.graph.n} nodes / {svc.graph.m} edges, backend={svc.engine.backend})",
          flush=True)
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        svc.close()


def serve(host: str = "127.0.0.1", port: int = 18080, data_dir: str | Path | None = None,
          workers: int = 1) -> int:
    data = str(data_dir or (Path(__file__).resolve().parent.parent / "data"))
    workers = max(1, int(workers))
    if workers == 1:
        svc = MapService(data)
        httpd = build_server(svc, host, port)
        print(f"[tidalnet] TidalNet training map on http://{host}:{port}")
        print(f"[tidalnet] demo graph: {svc.graph.n} nodes / {svc.graph.m} edges / "
              f"{len(svc.graph.stations)} stations; reversal {_clock(svc.graph.flip_s)}; "
              f"backend={svc.engine.backend}")
        print("[tidalnet] open the URL in a browser; Ctrl+C to stop")
        try:
            httpd.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            print("\n[tidalnet] shutting down")
        finally:
            httpd.server_close()
            svc.close()
        return 0

    ctx = mp.get_context("fork")
    procs: list[mp.Process] = []

    def _shutdown(signum: int, frame: Any) -> None:  # noqa: ARG001
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=5)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    for wid in range(workers):
        p = ctx.Process(target=_serve_worker, args=(host, port, data, wid),
                        name=f"tidalnet-worker-{wid}", daemon=False)
        p.start()
        procs.append(p)
    print(f"[tidalnet] {workers} SO_REUSEPORT workers on http://{host}:{port}")
    try:
        while True:
            for p in procs:
                p.join(timeout=1.0)
                if p.exitcode is not None and p.exitcode != 0:
                    print(f"[tidalnet] worker {p.name} exited code {p.exitcode}", flush=True)
            if not any(p.is_alive() for p in procs):
                break
    except SystemExit:
        raise
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=5)
    return 0
