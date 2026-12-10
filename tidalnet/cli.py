"""Command line entry point: python -m tidalnet <command>."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import __version__

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO_ROOT / "data"
WEB_DIR = Path(__file__).resolve().parent / "web"


def cmd_generate(args: argparse.Namespace) -> int:
    from .generator import write_demo_dataset, ensure_big_binary
    paths = write_demo_dataset(args.data_dir)
    for k, p in paths.items():
        print(f"  {k:12s} {p}")
    if args.big:
        bp = ensure_big_binary(args.data_dir, force=args.regen)
        print(f"  big_binary  {bp}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from .verify import run_acceptance
    report = run_acceptance(Path(args.data_dir), run_perf=not args.no_perf,
                            regen=args.regen, verbose=True)
    return 0 if report["overall_pass"] else 1


def cmd_bench(args: argparse.Namespace) -> int:
    from .bench import run_engine_bench, run_exact_latency_probe, http_bench
    from .generator import ensure_big_binary
    if args.http:
        report = http_bench(args.http, queries=args.queries, concurrency=args.concurrency)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["gate"]["pass"] else 1
    bp = Path(args.binary) if args.binary else ensure_big_binary(args.data_dir)
    report = run_engine_bench(bp, queries=args.queries, workers=args.workers,
                              near_boundary=args.near_boundary)
    if not args.no_probe:
        report["exact_td_probe"] = run_exact_latency_probe(bp)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["gate"]["pass"] else 1


def cmd_build_native(args: argparse.Namespace) -> int:
    from .cext import build_native
    p = build_native(force=args.force)
    print(f"native core built: {p}")
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    tests_dir = REPO_ROOT / "tests"
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(tests_dir), "-v"]
    return subprocess.run(cmd).returncode


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve
    return serve(host=args.host, port=args.port, data_dir=Path(args.data_dir),
                 workers=args.workers)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tidalnet",
                                description="Tidal lane dynamic-direction road training map")
    p.add_argument("--version", action="version", version=f"tidalnet {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pg = sub.add_parser("generate", help="generate demo dataset and optional 400k graph")
    pg.add_argument("--data-dir", default=str(DEFAULT_DATA))
    pg.add_argument("--big", action="store_true", help="also build the 400k-edge binary")
    pg.add_argument("--regen", action="store_true")
    pg.set_defaults(func=cmd_generate)

    pv = sub.add_parser("verify", help="run the full acceptance suite")
    pv.add_argument("--data-dir", default=str(DEFAULT_DATA))
    pv.add_argument("--no-perf", action="store_true")
    pv.add_argument("--regen", action="store_true")
    pv.set_defaults(func=cmd_verify)

    pb = sub.add_parser("bench", help="performance benchmark")
    pb.add_argument("--data-dir", default=str(DEFAULT_DATA))
    pb.add_argument("--binary", default=None)
    pb.add_argument("--queries", type=int, default=5000)
    pb.add_argument("--workers", type=int, default=4)
    pb.add_argument("--concurrency", type=int, default=32)
    pb.add_argument("--near-boundary", action="store_true")
    pb.add_argument("--no-probe", action="store_true")
    pb.add_argument("--http", default=None, help="benchmark a running server URL")
    pb.set_defaults(func=cmd_bench)

    pn = sub.add_parser("build-native", help="compile the C++ routing core")
    pn.add_argument("--force", action="store_true")
    pn.set_defaults(func=cmd_build_native)

    pt = sub.add_parser("test", help="run unittest suite")
    pt.set_defaults(func=cmd_test)

    ps = sub.add_parser("serve", help="start the map API + web UI")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=18080)
    ps.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ps.add_argument("--workers", type=int, default=1,
                    help="SO_REUSEPORT worker processes (use 4 on a 4-core box)")
    ps.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
