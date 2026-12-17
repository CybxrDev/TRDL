"""`trdl` command-line interface (spec §14).

Exit codes: 0 ok, 2 usage / not implemented, 3 holdout refused, 4 integrity error, 1 other.
Never prints secret values: `config show` uses `Settings.describe()` (set/missing only).
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Callable, Sequence

from trdl.config import ConfigError, load_settings
from trdl.safeguards.runlog import RunLog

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


def _ingest_bars(args: argparse.Namespace) -> int:
    import logging

    from trdl.data.calendar import IngestIntegrityError
    from trdl.data.ingest import ingest_bars, summarize

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        settings = load_settings()
        res = ingest_bars(settings, years=args.year, force=args.force)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return EXIT_OTHER
    except IngestIntegrityError as e:
        print(f"integrity error: {e}", file=sys.stderr)
        return EXIT_INTEGRITY
    for line in summarize(res):
        print(line)
    return EXIT_OK


def _ingest_reference(args: argparse.Namespace) -> int:
    from trdl.data.calendar import IngestIntegrityError
    from trdl.data.reference import ingest_reference, summarize

    try:
        res = ingest_reference(load_settings(), legacy_check=args.legacy_cross_check)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return EXIT_OTHER
    except IngestIntegrityError as e:
        print(f"integrity error: {e}", file=sys.stderr)
        return EXIT_INTEGRITY
    for line in summarize(res):
        print(line)
    return EXIT_OK


def _runlog() -> RunLog | None:
    try:
        return RunLog.from_settings(load_settings())
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return None


def _runs_list(args: argparse.Namespace) -> int:
    log = _runlog()
    if log is None:
        return EXIT_OTHER
    runs = log.list_runs(family=args.family)
    if not runs:
        print("no runs")
        return EXIT_OK
    header = ("run_id", "status", "family", "trial", "strategy", "period", "n_trades")
    rows = [
        (
            r.run_id,
            r.status,
            r.research_family,
            str(r.trial_number),
            r.strategy_name,
            r.period_name,
            "" if r.n_trades is None else str(r.n_trades),
        )
        for r in runs
    ]
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(header)]
    for row in (header, *rows):
        print("  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)).rstrip())
    return EXIT_OK


def _runs_show(args: argparse.Namespace) -> int:
    log = _runlog()
    if log is None:
        return EXIT_OTHER
    run = log.get_run(args.run_id)
    if run is None:
        print(f"run not found: {args.run_id}", file=sys.stderr)
        return EXIT_OTHER
    for f in dataclasses.fields(run):
        value = getattr(run, f.name)
        print(f"{f.name}: {'' if value is None else value}")
    return EXIT_OK


def _runs_verify(args: argparse.Namespace) -> int:
    from trdl.safeguards.runlog import RunLogError

    log = _runlog()
    if log is None:
        return EXIT_OTHER
    try:
        rep = log.verify(deep=args.deep)
    except RunLogError as e:
        print(f"run log integrity error: {e}", file=sys.stderr)
        return EXIT_INTEGRITY
    if not rep.chains:
        print("no run log")
        return EXIT_OK
    print(f"chain migrated at: {rep.chain_migrated_at_utc}")
    for c in rep.chains:
        state = "ok" if c.problem is None else f"BROKEN at seq {c.first_broken_seq}: {c.problem}"
        print(f"{c.table}: {c.n_rows} rows ({c.n_pre_chain} predate the chain) {state}")
    for w in rep.deep_warnings:
        print(f"warning: {w}")
    for p in rep.deep_problems:
        print(f"MISMATCH: {p}")
    print("verify: ok" if rep.ok else "verify: FAILED")
    return EXIT_OK if rep.ok else EXIT_INTEGRITY


def _holdout_unlock(args: argparse.Namespace) -> int:
    from trdl.safeguards.holdout import HoldoutError, HoldoutLock

    log = _runlog()
    if log is None:
        return EXIT_OTHER
    try:
        u = HoldoutLock(log).unlock(args.strategy_hash, args.reason, args.strategy_name)
    except HoldoutError as e:
        print(f"holdout: {e}", file=sys.stderr)
        return EXIT_HOLDOUT
    print(f"unlocked {u.strategy_hash} ({u.strategy_name}) as {u.unlock_id} at {u.unlocked_at_utc}")
    return EXIT_OK


def _holdout_status(args: argparse.Namespace) -> int:
    from trdl.data.paths import DataPaths
    from trdl.safeguards.holdout import HoldoutLock
    from trdl.safeguards.periods import PeriodError, effective_periods, holdout_lock_start
    from trdl.safeguards.periods import latest_calendar_session as latest

    try:
        settings = load_settings()
        periods, reason = effective_periods()
    except (ConfigError, PeriodError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return EXIT_OTHER
    try:
        latest_session: object = latest(DataPaths.from_settings(settings).calendar)
    except PeriodError as e:
        latest_session = f"unknown ({e})"
    for name, (start, end) in periods.items():
        print(f"{name}: {start} .. {end if end is not None else f'latest ({latest_session})'}")
    print(f"holdout locked from: {holdout_lock_start(periods)}")
    print(f"period override reason: {reason if reason is not None else '(none)'}")
    unlocks = HoldoutLock(RunLog.from_settings(settings)).unlocks()
    print(f"unlocks: {len(unlocks)}")
    for u in unlocks:
        print(f"  {u.unlock_id}  {u.strategy_hash}  {u.strategy_name}  {u.unlocked_at_utc}")
        print(f"    reason: {u.reason}")
    return EXIT_OK


def _strategy_hash(args: argparse.Namespace) -> int:
    from trdl.config import EngineConfig
    from trdl.strategies import REGISTRY, strategy_hash

    strategy = REGISTRY[args.name]()
    cfg = EngineConfig()
    strategy.validate(cfg)
    print(strategy_hash(strategy, cfg))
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


def _build_identity(args: argparse.Namespace) -> int:
    import logging

    from trdl.data.identity import IdentityValidationError, build_identity, summarize

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        res = build_identity(load_settings())
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return EXIT_OTHER
    except FileNotFoundError as e:
        print(f"missing input (run `trdl ingest bars` / `trdl ingest reference`): {e}",
              file=sys.stderr)  # fmt: skip
        return EXIT_OTHER
    except IdentityValidationError as e:
        print(f"identity validation failed: {e}", file=sys.stderr)
        return EXIT_INTEGRITY
    for line in summarize(res):
        print(line)
    return EXIT_OK


def _build_all(args: argparse.Namespace) -> int:
    """calendar + bars -> reference -> identity -> manifest check (spec §14)."""
    import logging

    from trdl.data import identity, ingest, reference
    from trdl.data.calendar import IngestIntegrityError
    from trdl.data.identity import IdentityValidationError
    from trdl.data.paths import DataPaths
    from trdl.data.store import snapshot_hash, verify_manifest

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        settings = load_settings()
        print("== calendar + bars")
        for line in ingest.summarize(ingest.ingest_bars(settings)):
            print(line)
        print("== reference")
        for line in reference.summarize(reference.ingest_reference(settings)):
            print(line)
        print("== identity")
        for line in identity.summarize(identity.build_identity(settings)):
            print(line)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return EXIT_OTHER
    except (IngestIntegrityError, IdentityValidationError) as e:
        print(f"integrity error: {e}", file=sys.stderr)
        return EXIT_INTEGRITY
    print("== manifest")
    paths = DataPaths.from_settings(settings)
    problems = verify_manifest(paths)
    for p in problems:
        print(f"manifest: {p}", file=sys.stderr)
    if problems:
        return EXIT_INTEGRITY
    print(f"snapshot_hash: {snapshot_hash(paths)}")
    return EXIT_OK


def _quality_report(args: argparse.Namespace) -> int:
    import logging
    from pathlib import Path

    from trdl.data.quality import build_report

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        settings = load_settings()
        res = build_report(
            settings,
            vintage=not args.no_vintage,
            docs_out=Path(args.docs_out).resolve() if args.docs_out else None,
        )
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return EXIT_OTHER
    except FileNotFoundError as e:
        print(f"missing input (run `trdl build all` first): {e}", file=sys.stderr)
        return EXIT_OTHER
    print(f"quality report: {res.out_dir}")
    for k, v in res.headline.items():
        print(f"  {k}: {v}")
    return EXIT_OK


def _fmt_pct(v: object) -> str:
    return "n/a" if not isinstance(v, int | float) else f"{v * 100:.2f}%"


def _backtest_sma_dip(args: argparse.Namespace) -> int:
    """Run sma_dip on a named period or a custom range; print run_id, run dir, headline metrics.

    Exit 3 on any holdout refusal (the refused row is logged by `run_backtest`, T-HO-1)."""
    import logging

    from trdl.config import EngineConfig
    from trdl.data.store import StoreError
    from trdl.engine.engine import run_backtest
    from trdl.safeguards.holdout import HoldoutError
    from trdl.safeguards.periods import PeriodError
    from trdl.strategies.sma_dip import SmaDip

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if (args.period is None) == (args.start is None):
        print("give either --period or --start [--end]", file=sys.stderr)
        return EXIT_USAGE
    if args.period is not None and args.end is not None:
        print("--end is only valid with --start", file=sys.stderr)
        return EXIT_USAGE
    period = args.period if args.period is not None else (args.start, args.end)
    cfg = EngineConfig(costs_enabled=not args.no_costs)
    try:
        settings = load_settings()
        res = run_backtest(SmaDip(), period, cfg, settings, family=args.family)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return EXIT_OTHER
    except HoldoutError as e:
        print(f"holdout refused: {e}", file=sys.stderr)
        return EXIT_HOLDOUT
    except PeriodError as e:
        print(f"period error: {e}", file=sys.stderr)
        return EXIT_USAGE
    except StoreError as e:
        print(f"data error: {e}", file=sys.stderr)
        return EXIT_OTHER
    m = res.metrics
    r = res.run
    print(f"run_id: {r.run_id}")
    print(f"run_dir: {res.run_dir}")
    print(f"period: {r.period_name} {r.start_date}..{r.end_date}  run_kind: {r.run_kind}")
    print(f"family: {r.research_family}  trial: {r.trial_number}")
    print(f"results_hash: {res.results_hash}")
    print(f"trades: {m['n_trades']}  win_rate: {_fmt_pct(m['win_rate'])}")
    print(f"total_return: {_fmt_pct(m['total_return'])}  cagr: {_fmt_pct(m['cagr'])}")
    sharpe = m["sharpe_daily_ann"]
    print(f"sharpe: {'n/a' if sharpe is None else f'{sharpe:.2f}'}  "
          f"max_drawdown: {_fmt_pct(m['max_drawdown'])}")  # fmt: skip
    print(f"costs_usd: {m['costs_usd']['total']:.2f}{'' if cfg.costs_enabled else ' (DISABLED)'}")
    reasons = ", ".join(f"{k}={v['count']}" for k, v in m["exits_by_reason"].items())
    print(f"exits: {reasons or '-'}")
    print(f"delist/stale: {m['delist_stale']['count']}")
    return EXIT_OK


def _register_trials(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl trials status` (M3 §5): N_raw (global, D-023), N_eff, V[SR] and the SR0 hurdle."""

    def status(args: argparse.Namespace) -> int:
        from trdl.data.paths import DataPaths
        from trdl.eval.trials import research_sessions, trial_status
        from trdl.safeguards.periods import PeriodError, effective_periods

        try:
            settings = load_settings()
            periods, _ = effective_periods()
        except (ConfigError, PeriodError) as e:
            print(f"config error: {e}", file=sys.stderr)
            return EXIT_OTHER
        paths = DataPaths.from_settings(settings)
        r_start, r_end = periods["dev"][0], periods["val"][1]
        assert r_end is not None  # validated by effective_periods
        if not paths.calendar.is_file():
            print(f"calendar not built (run `trdl build all`): {paths.calendar}", file=sys.stderr)
            return EXIT_OTHER
        t = research_sessions(paths.calendar, r_start, r_end)
        if t < 2:
            print(f"R ({r_start}..{r_end}) has {t} calendar sessions", file=sys.stderr)
            return EXIT_OTHER
        st = trial_status(RunLog.from_settings(settings).list_runs(), paths.runs, r_start, r_end, t)
        fams = ", ".join(f"{k}={v}" for k, v in st.by_family.items()) or "-"
        ne = st.n_eff
        print(f"R: {r_start}..{r_end}  T={st.t_sessions} sessions")
        print(f"N_raw: {st.n_raw} (global, D-023; by family: {fams})")
        n_eff = "n/a" if ne.value is None else f"{ne.value:.2f}"
        print(f"N_eff: {n_eff} (informational; {ne.n_used} used, {ne.n_excluded} excluded, "
              f"{st.n_equity_missing} missing equity.csv)")  # fmt: skip
        floored = " (floored at 1/T)" if st.var_floored else ""
        print(f"V[SR]: {st.var_sr:.6g}{floored}  floor={st.var_floor:.6g}  "
              f"sharpe missing: {st.n_sharpe_missing}")  # fmt: skip
        print(f"SR0 hurdle (annualised, N=N_raw): {st.sr0_ann:.3f}  (per-session {st.sr0:.5f})")
        return EXIT_OK

    trials = top.add_parser("trials", help="trial registry").add_subparsers(
        dest="sub", required=True
    )
    _add(trials, "status", "trials status", status, "N_raw, N_eff, V[SR], SR0 hurdle for R")


def _register_dashboard(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl dashboard [--port N] [--no-browser]`: local UI on 127.0.0.1 only (no --host)."""

    def run(args: argparse.Namespace) -> int:
        from trdl.dashboard.app import serve
        from trdl.dashboard.security import BindRefused

        try:
            settings = load_settings()
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            return EXIT_OTHER
        try:
            serve(settings, port=args.port, open_browser=not args.no_browser)
        except BindRefused as e:
            print(f"refused: {e}", file=sys.stderr)
            return EXIT_USAGE
        return EXIT_OK

    p = top.add_parser("dashboard", help="local web dashboard (127.0.0.1 only)")
    p.set_defaults(handler=run, cmd_path="dashboard")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trdl", description="TRDL backtesting toolkit")
    top = parser.add_subparsers(dest="command", required=True)

    config = top.add_parser("config", help="settings").add_subparsers(dest="sub", required=True)
    _add(config, "show", "config show", _config_show, "show settings (secrets as set/missing)")

    ingest = top.add_parser("ingest", help="ingest data").add_subparsers(dest="sub", required=True)
    bars = _add(ingest, "bars", "ingest bars", _ingest_bars, "day flat files -> bars_raw")
    bars.add_argument("--year", type=int, action="append")
    bars.add_argument("--force", action="store_true")
    ref = _add(ingest, "reference", "ingest reference", _ingest_reference, "API pages -> reference")
    ref.add_argument(
        "--legacy-cross-check",
        action="store_true",
        help="also compare the legacy API cache with the built tables (D-036; never merged)",
    )

    build = top.add_parser("build", help="build derived data").add_subparsers(
        dest="sub", required=True
    )
    _add(build, "identity", "build identity", _build_identity, "reference + bars -> identity")
    _add(build, "all", "build all", _build_all, "calendar, bars, reference, identity, manifest")

    quality = top.add_parser("quality", help="data quality").add_subparsers(
        dest="sub", required=True
    )
    qrep = _add(quality, "report", "quality report", _quality_report, "data quality report")
    qrep.add_argument("--no-vintage", action="store_true", help="skip the D-027 vintage diff")
    qrep.add_argument("--docs-out", help="also copy quality.md here (e.g. reports/data_quality.md)")

    backtest = top.add_parser("backtest", help="run a backtest").add_subparsers(
        dest="sub", required=True
    )
    sma = _add(backtest, "sma-dip", "backtest sma-dip", _backtest_sma_dip, "run the M1 rule")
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
    _add(shash, "sma-dip", "strategy hash sma-dip", _strategy_hash, "hash with default config")

    holdout = top.add_parser("holdout", help="holdout lock").add_subparsers(
        dest="sub", required=True
    )
    unlock = _add(holdout, "unlock", "holdout unlock", _holdout_unlock, "unlock one strategy hash")
    unlock.add_argument("--strategy-hash", required=True)
    unlock.add_argument("--reason", required=True)
    unlock.add_argument("--strategy-name", default="unspecified")
    _add(holdout, "status", "holdout status", _holdout_status, "periods and unlocks")

    runs = top.add_parser("runs", help="run log").add_subparsers(dest="sub", required=True)
    rlist = _add(runs, "list", "runs list", _runs_list, "list logged runs")
    rlist.add_argument("--family")
    rshow = _add(runs, "show", "runs show", _runs_show, "show one run")
    rshow.add_argument("run_id")
    rverify = _add(runs, "verify", "runs verify", _runs_verify, "check run-log hash chains")
    rverify.add_argument("--deep", action="store_true", help="also re-hash run dirs and reports")
    _register_trials(top)
    _register_dashboard(top)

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
