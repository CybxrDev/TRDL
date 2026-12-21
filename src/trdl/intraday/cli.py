"""CLI for the development-only V2 intraday path."""

import argparse
import datetime as dt
import sys
from pathlib import Path

from trdl.config import ConfigError, load_settings
from trdl.intraday.signals import UNIVERSES
from trdl.safeguards.holdout import HoldoutError


def register(top: argparse._SubParsersAction) -> None:
    root = top.add_parser("intraday", help="minute-bar research (development only)")
    root.set_defaults(handler=dispatch)
    group = root.add_subparsers(dest="action", required=True)
    build = group.add_parser("build", help="prepare prior-day universe and minute files")
    build.add_argument("--from", dest="start", type=dt.date.fromisoformat)
    build.add_argument("--to", dest="end", type=dt.date.fromisoformat)
    build.add_argument("--universe", choices=UNIVERSES, default="liquid")
    build.add_argument("--workers", type=int, choices=[1, 2], default=1)
    features = group.add_parser("features", help="print a completed snapshot as CSV")
    features.add_argument("session", type=dt.date.fromisoformat)
    features.add_argument("--at", required=True, help="exclusive cutoff, HH:MM Eastern")
    features.add_argument("--ticker")
    features.add_argument("--universe", choices=UNIVERSES, default="liquid")
    for cmd in ("check", "screen"):
        p = group.add_parser(cmd, help="validate rule" if cmd == "check" else "counted dev screen")
        p.add_argument("file", type=Path)
        if cmd == "screen":
            p.add_argument("--seeds", type=int, default=50)


def dispatch(args: argparse.Namespace) -> int:
    from trdl.data.store import StoreError
    from trdl.intraday.data import build, build_inplay
    from trdl.intraday.panel import features
    from trdl.intraday.screen import run, strategy_hash
    from trdl.intraday.signals import Rule, offset
    from trdl.safeguards.runlog import RunLogError

    try:
        if args.action == "build":
            make = build if args.universe == "liquid" else build_inplay
            n = make(load_settings(), start=args.start, end=args.end, workers=args.workers)
            print(f"{n} minute sessions ready")
        elif args.action == "features":
            frame = features(load_settings(), args.session, offset(args.at), args.universe)
            if args.ticker:
                frame = frame.filter(frame["ticker"] == args.ticker.upper())
            print(frame.write_csv(), end="")
        else:
            rule = Rule.load(args.file)
            print(f"{rule.name} rule_body_hash {rule.digest}\nstrategy_hash {strategy_hash(rule)}")
            if args.action == "screen":
                res = run(load_settings(), rule, args.seeds)
                print(res["screen_id"], res["one_line"])
                for r in res["results"]:
                    print(r["id"], r["status"], r["value"], r["threshold"])
                return 0 if res["verdict"] == "PASS" else 5
    except HoldoutError as exc:
        print(exc, file=sys.stderr)
        return 3
    except (ValueError, OSError, ConfigError, StoreError, RunLogError) as exc:
        print(f"intraday: {exc}", file=sys.stderr)
        return 1
    return 0
