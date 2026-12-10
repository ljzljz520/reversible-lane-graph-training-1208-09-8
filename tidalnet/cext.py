"""ctypes binding for the C++ routing core, with an automatic g++ build."""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from .router import RouteResult

NATIVE_SRC = Path(__file__).parent / "native" / "tncore.cpp"
NATIVE_LIB = Path(__file__).parent / "_tncore.so"


def build_native(force: bool = False) -> Path:
    if NATIVE_LIB.exists() and not force:
        return NATIVE_LIB
    gxx = shutil.which("g++") or shutil.which("c++") or "g++"
    cmd = [
        gxx, "-O3", "-std=c++17", "-shared", "-fPIC",
        "-o", str(NATIVE_LIB), str(NATIVE_SRC),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"native core build failed:\n{proc.stderr}")
    return NATIVE_LIB


def native_available() -> bool:
    try:
        build_native()
        return NATIVE_LIB.exists()
    except Exception:
        return False


class NativeEngine:
    """Loaded graph handle; safe for concurrent calls (read-only graph state)."""

    def __init__(self, bin_path: str | Path, *, auto_build: bool = True) -> None:
        if not NATIVE_LIB.exists() and auto_build:
            build_native()
        if not NATIVE_LIB.exists():
            raise RuntimeError("native core library missing; run scripts/build_native.sh")
        self._lib = ctypes.CDLL(str(NATIVE_LIB))
        self._configure()
        raw = str(Path(bin_path).resolve()).encode("utf-8")
        self._h = self._lib.tn_load_bin(raw)
        if not self._h:
            err = self._lib.tn_last_error(None)
            raise RuntimeError(f"tn_load_bin failed: {err!r}")
        self.n_nodes = int(self._lib.tn_n_nodes(self._h))
        self.n_edges = int(self._lib.tn_n_edges(self._h))
        self.n_stations = int(self._lib.tn_n_stations(self._h))
        self._local = threading.local()

    def _configure(self) -> None:
        L = self._lib
        L.tn_load_bin.restype = ctypes.c_void_p
        L.tn_load_bin.argtypes = [ctypes.c_char_p]
        L.tn_free.argtypes = [ctypes.c_void_p]
        L.tn_last_error.restype = ctypes.c_char_p
        L.tn_last_error.argtypes = [ctypes.c_void_p]
        L.tn_n_nodes.restype = ctypes.c_int
        L.tn_n_nodes.argtypes = [ctypes.c_void_p]
        L.tn_n_edges.restype = ctypes.c_int
        L.tn_n_edges.argtypes = [ctypes.c_void_p]
        L.tn_n_stations.restype = ctypes.c_int
        L.tn_n_stations.argtypes = [ctypes.c_void_p]
        out_sig = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.tn_query.argtypes = out_sig
        L.tn_query.restype = ctypes.c_int
        td_sig = out_sig[:-1]
        L.tn_query_td.argtypes = td_sig
        L.tn_query_td.restype = ctypes.c_int
        L.tn_fast.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.tn_fast.restype = ctypes.c_int
        L.tn_set_heuristic.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.tn_set_heuristic.restype = ctypes.c_int

    def _buffers(self) -> tuple[Any, Any, Any, int]:
        buf = getattr(self._local, "buf", None)
        if buf is None:
            n = self.n_nodes + 1
            nodes = (ctypes.c_int * n)()
            edges = (ctypes.c_int * n)()
            entry = (ctypes.c_double * n)()
            buf = (nodes, edges, entry, n)
            self._local.buf = buf
        return buf

    def _call(self, exact: bool, o: int, d: int, t0: float) -> dict[str, Any]:
        nodes, edges, entry, cap = self._buffers()
        nn = ctypes.c_int(0)
        ne = ctypes.c_int(0)
        arrival = ctypes.c_double(0.0)
        duration = ctypes.c_double(0.0)
        via = ctypes.c_int(0)
        if exact:
            rc = self._lib.tn_query_td(
                self._h, int(o), int(d), float(t0),
                nodes, cap, ctypes.byref(nn),
                edges, cap, ctypes.byref(ne),
                entry, cap,
                ctypes.byref(arrival), ctypes.byref(duration),
            )
            via_value = 0
        else:
            rc = self._lib.tn_query(
                self._h, int(o), int(d), float(t0),
                nodes, cap, ctypes.byref(nn),
                edges, cap, ctypes.byref(ne),
                entry, cap,
                ctypes.byref(arrival), ctypes.byref(duration), ctypes.byref(via),
            )
            via_value = int(via.value)
        if rc == 1:
            return {"status": "unreachable", "o": o, "d": d, "t0": t0, "via_index": via_value}
        if rc != 0:
            err = self._lib.tn_last_error(self._h)
            raise RuntimeError(f"native query rc={rc}: {err.decode() if err else ''}")
        nnv, nev = nn.value, ne.value
        return {
            "status": "ok",
            "o": o,
            "d": d,
            "t0": float(t0),
            "nodes": [int(nodes[i]) for i in range(nnv)],
            "edges": [int(edges[i]) for i in range(nev)],
            "entries": [float(entry[i]) for i in range(nev)],
            "arrival": float(arrival.value),
            "duration": float(duration.value),
            "via_index": bool(via_value),
        }

    def query(self, o: int, d: int, t0: float) -> dict[str, Any]:
        return self._call(False, o, d, t0)

    def query_td(self, o: int, d: int, t0: float) -> dict[str, Any]:
        return self._call(True, o, d, t0)

    def fast(self, o: int, d: int, t0: float) -> dict[str, Any]:
        """Compact station-pair answer: duration/arrival/via, no path arrays."""
        arrival = ctypes.c_double(0.0)
        duration = ctypes.c_double(0.0)
        via = ctypes.c_int(0)
        rc = self._lib.tn_fast(
            self._h, int(o), int(d), float(t0),
            ctypes.byref(duration), ctypes.byref(arrival), ctypes.byref(via),
        )
        if rc == 1:
            return {"status": "unreachable", "o": o, "d": d, "t0": t0, "via_index": False}
        if rc != 0:
            err = self._lib.tn_last_error(self._h)
            raise RuntimeError(f"native fast rc={rc}: {err.decode() if err else ''}")
        return {
            "status": "ok", "o": o, "d": d, "t0": float(t0),
            "arrival": float(arrival.value), "duration": float(duration.value),
            "via_index": bool(via.value),
        }

    def set_heuristic(self, enabled: bool) -> int:
        """Toggle the grid A* heuristic (returns 1 if a grid heuristic exists)."""
        return int(self._lib.tn_set_heuristic(self._h, 1 if enabled else 0))

    def close(self) -> None:
        if getattr(self, "_h", None):
            self._lib.tn_free(self._h)
            self._h = None

    def __enter__(self) -> "NativeEngine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def result_to_route(res: dict[str, Any], graph: Any, engine_name: str = "native-hybrid") -> RouteResult:
    if res["status"] != "ok":
        return RouteResult(res["status"], res["o"], res["d"], res["t0"], engine=engine_name)
    exits = []
    legal = []
    for i, eid in enumerate(res["edges"]):
        e = graph.edges[eid]
        ent = res["entries"][i]
        exits.append(ent + e.tt)
        from .schedule import is_legal
        legal.append(is_legal(e.windows, ent))
    return RouteResult(
        status="ok",
        o=res["o"], d=res["d"], t0=res["t0"],
        arrival=res["arrival"], duration=res["duration"],
        nodes=res["nodes"], edges=res["edges"],
        entries=res["entries"], exits=exits, legal=legal,
        engine=engine_name, via_index=res.get("via_index", False),
    )
