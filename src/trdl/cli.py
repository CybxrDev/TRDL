"""`trdl` command-line interface (spec §14).

Exit codes: 0 ok, 2 usage / not implemented, 3 holdout refused, 4 integrity error, 1 other.
Never prints secret values: `config show` uses `Settings.describe()` (set/missing only).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

from trdl.config import ConfigError, load_settings

EXIT_OK = 0
EXIT_OTHER = 1
EXIT_USAGE = 2
EXIT_HOLDOUT = 3
EXIT_INTEGRITY = 4

Handler = Callable[[argparse.Namespace], int]


def _not_implemented(args: argparse.Namespace) -> int:
    print(f"trdl {args.cmd_path}: not implemented", file=sys.stderr)
    return EXIT_USAGE


def _config_show(args: argparse.Namespace) -> int:
    try:
        settings = load_settings()
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return EXIT_OTHER
    for key, value in settings.describe().items():
        if isinstance(value, list):
            print(f"{key}:")
            for v in value:
                print(f"  - {v}")
        else:
            print(f"{key}: {value}")
    return EXIT_OK


def _add(
    sub: argparse._SubParsersAction,  # type: ignore[type-arg]
    name: str,
    path: str,
    handler: Handler = _not_implemented,
    help: str | None = None,
) -> argparse.ArgumentParser:
    p = sub.add_parser(name, help=help)
    p.set_defaults(handler=handler, cmd_path=path)
    return p


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trdl", description="TRDL backtesting toolkit")
    top = parser.add_subparsers(dest="command", required=True)

    config = top.add_parser("config", help="settings").add_subparsers(dest="sub", required=True)
    _add(config, "show", "config show", _config_show, "show settings (secrets as set/missing)")

    ingest = top.add_parser("ingest", help="ingest data").add_subparsers(dest="sub", required=True)
    bars = _add(ingest, "bars", "ingest bars")
    bars.add_argument("--year", type=int, action="append")
    bars.add_argument("--force", action="store_true")
    _add(ingest, "reference", "ingest reference")

    build = top.add_parser("build", help="build derived data").add_subparsers(
        dest="sub", required=True
    )
    _add(build, "identity", "build identity")
    _add(build, "all", "build all")

    quality = top.add_parser("quality", help="data quality").add_subparsers(
        dest="sub", required=True
    )
    _add(quality, "report", "quality report")

    backtest = top.add_parser("backtest", help="run a backtest").add_subparsers(
        dest="sub", required=True
    )
    sma = _add(backtest, "sma-dip", "backtest sma-dip")
    sma.add_argument("--period", choices=["dev", "val", "holdout"])
    sma.add_argument("--start")
    sma.add_argument("--end")
    sma.add_argument("--family")
    sma.add_argument("--no-costs", action="store_true")

    strategy = top.add_parser("strategy", help="strategy utilities").add_subparsers(
        dest="sub", required=True
    )
    shash = strategy.add_parser("hash", help="print strategy hash").add_subparsers(
        dest="name", required=True
    )
    _add(shash, "sma-dip", "strategy hash sma-dip")

    holdout = top.add_parser("holdout", help="holdout lock").add_subparsers(
        dest="sub", required=True
    )
    unlock = _add(holdout, "unlock", "holdout unlock")
    unlock.add_argument("--strategy-hash", required=True)
    unlock.add_argument("--reason", required=True)
    _add(holdout, "status", "holdout status")

    runs = top.add_parser("runs", help="run log").add_subparsers(dest="sub", required=True)
    rlist = _add(runs, "list", "runs list")
    rlist.add_argument("--family")
    rshow = _add(runs, "show", "runs show")
    rshow.add_argument("run_id")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:  # argparse exits 2 on usage errors, 0 on --help
        return int(e.code) if isinstance(e.code, int) else EXIT_USAGE
    handler: Handler = args.handler
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
