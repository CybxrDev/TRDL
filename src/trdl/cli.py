"""`trdl` command-line interface (spec §14).

Exit codes: 0 ok, 2 usage / not implemented, 3 holdout refused, 4 integrity error, 1 other.
Never prints secret values: `config show` uses `Settings.describe()` (set/missing only).
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Callable, Sequence
from typing import Any

from trdl.config import ConfigError, load_settings
from trdl.safeguards.runlog import RunLog

EXIT_OK = 0
EXIT_OTHER = 1
EXIT_USAGE = 2
EXIT_HOLDOUT = 3
EXIT_INTEGRITY = 4
EXIT_VERDICT = 5  # M3 §11: verdict REJECT / PENDING (the evaluation itself succeeded)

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
    """M3 §10 step 2: needs a valid frozen record (`trdl rule freeze`) and a clean tree; the
    strategy name is the frozen rule's display name (`--strategy-name` is ignored)."""
    from trdl.eval.holdout_flow import unlock
    from trdl.safeguards.holdout import HoldoutError

    log = _runlog()
    if log is None:
        return EXIT_OTHER
    try:
        u = unlock(load_settings(), args.strategy_hash, args.reason, runlog=log)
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


def _ingest_short_interest(args: argparse.Namespace) -> int:
    from trdl.data.calendar import IngestIntegrityError
    from trdl.data.short_interest import ingest_short_interest

    try:
        info = ingest_short_interest(load_settings())
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return EXIT_OTHER
    except IngestIntegrityError as e:
        print(f"integrity error: {e}", file=sys.stderr)
        return EXIT_INTEGRITY
    print(", ".join(f"{k} {v}" for k, v in info.items()))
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
    """Run sma_dip on a named period or a custom range (see `_run_backtest`)."""
    from trdl.strategies.sma_dip import SmaDip

    return _run_backtest(SmaDip(), args, args.family)


def _run_backtest(
    strategy: object,
    args: argparse.Namespace,
    family: str | None,
    after: Callable[[object], None] | None = None,
) -> int:
    """Run `strategy` on `--period` or `--start [--end]`; print run_id, run dir, headline
    metrics. `after(result)` runs once the run dir exists (e.g. to add the rule source).

    Exit 3 on any holdout refusal (the refused row is logged by `run_backtest`, T-HO-1)."""
    import logging

    from trdl.config import EngineConfig
    from trdl.data.store import StoreError
    from trdl.engine.engine import run_backtest
    from trdl.safeguards.holdout import HoldoutError
    from trdl.safeguards.periods import PeriodError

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
        kw: dict[str, Any] = {}
        if getattr(args, "fill_model", "daily") == "minute":
            from trdl.data.store import Store
            from trdl.minute.cli import minute_mode

            kw["store"] = Store(settings)
            kw["minute"] = minute_mode(settings, kw["store"])
        res = run_backtest(strategy, period, cfg, settings, family=family, **kw)  # type: ignore[arg-type]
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
    if after is not None:
        after(res)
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


def _keeper(text: str, cs: object) -> Callable[[object], None]:
    """`after` hook writing the rule source and `canonical_full` into a run dir."""

    def keep_source(res: object) -> None:
        from trdl.data.paths import atomic_write_bytes

        settings = load_settings()
        run_dir = res.run_dir  # type: ignore[attr-defined]
        atomic_write_bytes(run_dir / "rule.trdl", text.encode("utf-8"), settings)
        full = cs.canonical_full.encode("utf-8")  # type: ignore[attr-defined]
        atomic_write_bytes(run_dir / "rule.canonical.trdl", full, settings)

    return keep_source


def _compare_fills(
    strategy: object, args: argparse.Namespace, family: str | None, after: Callable[[object], None]
) -> int:
    """Run `compare_fills` on `--period` or `--start [--end]`; print run ids, report path,
    headline differences and timings. Exit 3 on a holdout refusal."""
    import logging

    from trdl.config import EngineConfig
    from trdl.data.store import StoreError
    from trdl.minute.cli import compare_fills
    from trdl.safeguards.holdout import HoldoutError
    from trdl.safeguards.periods import PeriodError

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
        res = compare_fills(strategy, period, cfg, load_settings(), family=family, after=after)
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
    rep = res.report
    print(f"daily_run_id: {res.daily.run.run_id}")
    print(f"minute_run_id: {res.minute.run.run_id}  run_kind: {res.minute.run.run_kind}")
    print(f"report: {res.out_dir}")
    t = rep["trades"]
    print(f"trades: daily {t['daily']}  minute {t['minute']}  matched {t['matched']}")
    e = rep["entry_diff_bps_all"]
    mean = "n/a" if e["mean"] is None else f"{e['mean']:.2f}"
    print(f"entry_diff_bps_mean: {mean}")
    print(f"daily_stop_minute_target: {rep['daily_stop_minute_target']}  "
          f"daily_target_minute_stop: {rep['daily_target_minute_stop']}")  # fmt: skip
    n = rep["net_pnl"]
    print(f"net_pnl: daily {n['daily']:.2f}  minute {n['minute']:.2f}  "
          f"difference {n['difference']:.2f}")  # fmt: skip
    fb = ", ".join(f"{k}={v}" for k, v in rep["minute_fallback"].items()) or "-"
    print(f"minute_fallback: {fb}")
    print("timings: " + "  ".join(f"{k}={v}" for k, v in res.timings.items()))
    print(f"verdict: {'INVESTIGATE' if rep['investigate'] else 'ok'}")
    return EXIT_OK


def _period_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--period", choices=["dev", "val", "holdout"])
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--family")
    p.add_argument("--no-costs", action="store_true")
    p.add_argument("--fill-model", choices=["daily", "minute"], default="daily",
                   help="intraday fill model (M5 §6; minute reads the minute cache)")  # fmt: skip


def _register_trials(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl trials status` (M3 §5): N_raw (global, D-023), N_eff, V[SR] and the SR0 hurdle."""

    def status(args: argparse.Namespace) -> int:
        from trdl.data.paths import DataPaths
        from trdl.eval.trials import external_hashes, research_sessions, trial_status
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
        st = trial_status(RunLog.from_settings(settings).list_runs(), paths.runs, r_start, r_end, t,
                          external_hashes(paths.runs))  # fmt: skip
        fams = ", ".join(f"{k}={v}" for k, v in st.by_family.items()) or "-"
        ne = st.n_eff
        print(f"R: {r_start}..{r_end}  T={st.t_sessions} sessions")
        print(f"N_raw: {st.n_raw} (global, D-023; by family: {fams})")
        if st.n_external:
            print(f"  of which {st.n_external} ran on another installation (D-090)")
        n_eff = "n/a" if ne.value is None else f"{ne.value:.2f}"
        print(f"N_eff: {n_eff} (informational; {ne.n_used} used, {ne.n_excluded} excluded, "
              f"{st.n_equity_missing} missing equity.csv)")  # fmt: skip
        floored = " (floored at 1/T)" if st.var_floored else ""
        print(f"V[SR] (robust, D-063): {st.var_sr:.6g}{floored}  floor={st.var_floor:.6g}  "
              f"sharpe missing: {st.n_sharpe_missing}")  # fmt: skip
        print(f"SR0 hurdle (annualised, N=N_raw): {st.sr0_ann:.3f}  (per-session {st.sr0:.5f})")
        print(f"raw V[SR] (sample variance, informational): {st.var_sr_raw:.6g}  "
              f"raw SR0 hurdle (annualised): {st.sr0_raw_ann:.3f}")  # fmt: skip
        return EXIT_OK

    def import_cmd(args: argparse.Namespace) -> int:
        from pathlib import Path

        from trdl.data.paths import DataPaths
        from trdl.eval.trials import merge_external

        try:
            settings = load_settings()
            runs = settings.ensure_writable(DataPaths.from_settings(settings).runs)
            added, total = merge_external(Path(args.file), runs)
        except (ConfigError, ValueError, KeyError, OSError) as e:
            print(f"import refused: {e}", file=sys.stderr)
            return EXIT_OTHER
        print(f"{added} external trials added, {total} in the ledger")
        return EXIT_OK

    trials = top.add_parser("trials", help="trial registry").add_subparsers(
        dest="sub", required=True
    )
    _add(trials, "status", "trials status", status, "N_raw, N_eff, V[SR], SR0 hurdle for R")
    p = _add(trials, "import", "trials import", import_cmd,
             "count trials another installation ran on the same data (D-090)")  # fmt: skip
    p.add_argument("file")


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


def _register_cache(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl cache status|clear [--kind inputs|panel]`: the evaluator cache."""

    def _cache() -> object:
        from trdl.eval.cache import DiskCache

        return DiskCache.from_settings(load_settings())

    def status(args: argparse.Namespace) -> int:
        from trdl.eval.cache import KINDS

        try:
            c = _cache()
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            return EXIT_OTHER
        print(f"root: {c.root}  cap: {c.max_bytes / 2**30:.2f} GiB")  # type: ignore[attr-defined]
        for k in KINDS:
            ents = c.entries(k)  # type: ignore[attr-defined]
            print(f"{k}: {len(ents)} entries, {sum(e[1] for e in ents) / 2**20:.1f} MiB")
        return EXIT_OK

    def clear(args: argparse.Namespace) -> int:
        try:
            c = _cache()
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            return EXIT_OTHER
        print(f"removed {c.clear(args.kind)} entries")  # type: ignore[attr-defined]
        return EXIT_OK

    cache = top.add_parser("cache", help="evaluator cache").add_subparsers(
        dest="sub", required=True
    )
    _add(cache, "status", "cache status", status, "entries and size per kind")
    p = _add(cache, "clear", "cache clear", clear, "delete cache entries")
    p.add_argument("--kind", choices=("inputs", "panel"), default=None)


def _register_baselines(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl eval baselines FILE [--param K=V] [--seeds K] [--period dev|val | --start --end]
    [--validate N]`: SPY, EW-universe and random-entry baselines (run_kind=baseline).
    Reuses an existing `eval` command group if one is already registered."""

    def run(args: argparse.Namespace) -> int:
        from pathlib import Path

        from trdl.dsl.errors import RuleErrors
        from trdl.eval.baselines import format_report, run_baselines
        from trdl.eval.runner import Evaluator
        from trdl.safeguards.holdout import HoldoutError

        params: dict[str, str] = {}
        for item in args.param or ():
            key, sep, value = item.partition("=")
            if not sep or not key.strip() or not value.strip():
                print(f"--param {item!r}: expected k=v", file=sys.stderr)
                return EXIT_USAGE
            params[key.strip()] = value.strip()
        period: object = args.period or "dev"
        if args.start or args.end:
            if not (args.start and args.end):
                print("--start and --end go together", file=sys.stderr)
                return EXIT_USAGE
            period = (args.start, args.end)
        try:
            ev = Evaluator(Path(args.file), load_settings())
            rep = run_baselines(ev, params, period, seeds=args.seeds, validate=args.validate)
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            return EXIT_OTHER
        except RuleErrors as e:
            print(str(e), file=sys.stderr)
            return EXIT_USAGE
        except HoldoutError as e:
            print(f"refused: {e}", file=sys.stderr)
            return EXIT_HOLDOUT
        print(format_report(rep))
        return EXIT_OK

    group = top.choices.get("eval") if hasattr(top, "choices") else None
    sub = None
    if group is not None:
        sub = next((a for a in group._actions if isinstance(a, argparse._SubParsersAction)), None)
    if sub is None:
        sub = top.add_parser("eval", help="evaluation (M3)").add_subparsers(
            dest="sub", required=True
        )
    p = _add(sub, "baselines", "eval baselines", run, "SPY / EW / random-entry baselines")
    p.add_argument("file")
    p.add_argument("--param", action="append", metavar="K=V", help="param override")
    p.add_argument("--seeds", type=int, default=200)
    p.add_argument("--validate", type=int, default=0,
                   help="also run the first N seeds per kind through the full engine")  # fmt: skip
    p.add_argument("--period", choices=["dev", "val", "research"])
    p.add_argument("--start")
    p.add_argument("--end")


def _register_rule(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl rule check|fmt|hash|explain|backtest FILE` (M2 §13).

    Diagnostics (errors and warnings, M2 §7 format) go to stderr; rule errors, malformed
    `--param`, and `EventDataUnavailable` exit 2. `backtest` writes the source text
    (`rule.trdl`) and `canonical_full` (`rule.canonical.trdl`) into the run dir."""

    def _overrides(args: argparse.Namespace) -> dict[str, str] | None:
        out: dict[str, str] = {}
        for item in args.param or ():
            key, sep, value = item.partition("=")
            if not sep or not key.strip() or not value.strip():
                print(f"--param {item!r}: expected k=v", file=sys.stderr)
                return None
            out[key.strip()] = value.strip()
        return out

    def _source(args: argparse.Namespace) -> str | None:
        from pathlib import Path

        from trdl.dsl.lexer import decode_source

        try:
            return decode_source(Path(args.file).read_bytes())
        except OSError as e:
            print(f"cannot read {args.file}: {e.strerror or e}", file=sys.stderr)
            return None
        except UnicodeDecodeError as e:
            print(f"{args.file}: not UTF-8 ({e})", file=sys.stderr)
            return None

    def _events_available() -> bool:
        """EDGAR event tables exist: W104 is then not emitted."""
        from trdl.edgar.provider import edgar_events_available

        try:
            return edgar_events_available(load_settings())
        except ConfigError:
            return False

    def _load(args: argparse.Namespace) -> tuple[str, object] | None:
        """(source, CompiledStrategy) with diagnostics on stderr, or None (exit 2)."""
        from trdl.dsl import errors as E
        from trdl.dsl.check import check_source
        from trdl.dsl.compile import CompileError
        from trdl.dsl.strategy import CompiledStrategy

        text, overrides = _source(args), _overrides(args)
        if text is None or overrides is None:
            return None
        report = check_source(
            text, overrides=overrides, off_grid=args.off_grid, events_available=_events_available()
        )
        rendered = E.render(text, args.file, report.diagnostics)
        if rendered:
            print(rendered, file=sys.stderr, end="")
        if not report.ok:
            n = len(report.errors)
            print(f"{args.file}: {n} error{'s' if n != 1 else ''}", file=sys.stderr)
            return None
        from trdl.dsl.parser import parse

        try:
            return text, CompiledStrategy(parse(text), report, text)
        except CompileError as e:
            print(f"{args.file}: compile error: {e}", file=sys.stderr)
            return None

    def _hashes(cs: object) -> tuple[str, str]:
        from trdl.config import EngineConfig
        from trdl.strategies import strategy_hash

        return cs.rule_body_hash, strategy_hash(cs, EngineConfig())  # type: ignore[attr-defined,arg-type]

    def check(args: argparse.Namespace) -> int:
        got = _load(args)
        if got is None:
            return EXIT_USAGE
        _, cs = got
        body, shash = _hashes(cs)
        rep = cs.report  # type: ignore[attr-defined]
        print(f"name: {cs.display_name}")  # type: ignore[attr-defined]
        print(f"rule_body_hash: {body}")
        print(f"strategy_hash: {shash}")
        print(f"warmup: {rep.warmup_bars} bars, {cs.warmup_sessions} sessions")  # type: ignore[attr-defined]
        grid = 1
        for name, p in sorted(rep.params.items()):
            grid *= len(p.grid)
            print(f"param {name} = {p.value} (grid {len(p.grid)}{'' if p.ranged else ', fixed'}"
                  f"{', OFF-GRID' if p.off_grid else ''})")  # fmt: skip
        print(f"grid_size: {grid}")
        print(f"ok ({len(rep.warnings)} warning{'s' if len(rep.warnings) != 1 else ''})")
        return EXIT_OK

    def fmt(args: argparse.Namespace) -> int:
        from pathlib import Path

        from trdl.dsl import errors as E
        from trdl.dsl.canonical import fmt as canonical_fmt
        from trdl.dsl.errors import RuleErrors

        text = _source(args)
        if text is None:
            return EXIT_USAGE
        try:
            out = canonical_fmt(text)
        except RuleErrors as e:
            print(E.render(text, args.file, e.diagnostics), file=sys.stderr, end="")
            return EXIT_USAGE
        if args.write:
            if out != text:
                path = Path(args.file)
                tmp = path.with_name(f".{path.name}.fmt.tmp")
                tmp.write_text(out, encoding="utf-8")
                tmp.replace(path)
            print(f"formatted {args.file}" if out != text else f"unchanged {args.file}")
        else:
            sys.stdout.write(out)
        return EXIT_OK

    def hash_(args: argparse.Namespace) -> int:
        got = _load(args)
        if got is None:
            return EXIT_USAGE
        body, shash = _hashes(got[1])
        print(f"rule_body_hash: {body}")
        print(f"strategy_hash: {shash}")
        return EXIT_OK

    def explain(args: argparse.Namespace) -> int:
        got = _load(args)
        if got is None:
            return EXIT_USAGE
        print(got[1].explain())  # type: ignore[attr-defined]
        return EXIT_OK

    def backtest(args: argparse.Namespace) -> int:
        from trdl.dsl.indicators.events import EventDataUnavailable

        got = _load(args)
        if got is None:
            return EXIT_USAGE
        text, cs = got

        keep_source = _keeper(text, cs)

        try:
            import contextlib

            from trdl.edgar.provider import attach_provider

            # event rules read the EDGAR tables; a config error surfaces below
            with contextlib.suppress(ConfigError):
                attach_provider(cs, load_settings())
            return _run_backtest(cs, args, args.family or cs.display_name, keep_source)  # type: ignore[attr-defined]
        except EventDataUnavailable as e:
            print(f"event data unavailable: {e}", file=sys.stderr)
            return EXIT_USAGE

    def compare_fills(args: argparse.Namespace) -> int:
        """`trdl compare-fills FILE` (M5 §7): daily run + minute `variant` run + report."""
        from trdl.dsl.indicators.events import EventDataUnavailable

        got = _load(args)
        if got is None:
            return EXIT_USAGE
        text, cs = got
        try:
            import contextlib

            from trdl.edgar.provider import attach_provider

            with contextlib.suppress(ConfigError):
                attach_provider(cs, load_settings())
            return _compare_fills(cs, args, args.family or cs.display_name, _keeper(text, cs))  # type: ignore[attr-defined]
        except EventDataUnavailable as e:
            print(f"event data unavailable: {e}", file=sys.stderr)
            return EXIT_USAGE

    rule = top.add_parser("rule", help="TRDL rule files").add_subparsers(dest="sub", required=True)
    specs: list[tuple[str, Handler, str, bool]] = [
        ("check", check, "diagnostics, hashes, warmup, param grid", True),
        ("fmt", fmt, "canonical form to stdout (or --write)", False),
        ("hash", hash_, "rule_body_hash and strategy_hash", True),
        ("explain", explain, "compiled plan", True),
        ("backtest", backtest, "backtest a rule file", True),
    ]
    for name, handler, help_, takes_params in specs:
        p = _add(rule, name, f"rule {name}", handler, help_)
        p.add_argument("file")
        if takes_params:
            p.add_argument("--param", action="append", metavar="K=V", help="param override")
            p.add_argument("--off-grid", action="store_true",
                           help="allow off-grid overrides (recorded as _off_grid)")  # fmt: skip
        if name == "fmt":
            p.add_argument("--write", action="store_true", help="rewrite the file in place")
        if name == "backtest":
            _period_args(p)
    p = _add(top, "compare-fills", "compare-fills", compare_fills,
             "run a rule in daily and minute fill mode and compare (M5 §7)")  # fmt: skip
    p.add_argument("file")
    p.add_argument("--param", action="append", metavar="K=V", help="param override")
    p.add_argument("--off-grid", action="store_true",
                   help="allow off-grid overrides (recorded as _off_grid)")  # fmt: skip
    _period_args(p)


def _positive_float(text: str) -> float:
    import math

    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not (math.isfinite(v) and v > 0):
        raise argparse.ArgumentTypeError(f"must be a positive finite number: {text!r}")
    return v


def _sleeve_capital_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--sleeve-capital", type=_positive_float, default=None, metavar="USD",
        help="ensembles only (D-075): initial capital of EVERY sleeve, also the ensemble's "
        "starting equity (default: the engine's initial_cash, $100k); enters the strategy hash",
    )  # fmt: skip


def _ensemble_cfg(args: argparse.Namespace) -> object | None:
    """`EngineConfig` with `initial_cash = --sleeve-capital` (None when not given). Exits via
    `ValueError` when given for a plain rule (the flag is ensemble-only)."""
    cap = getattr(args, "sleeve_capital", None)
    if cap is None:
        return None
    if not str(args.file).endswith(".trdl-ens"):
        raise ValueError("--sleeve-capital applies to ensemble files (.trdl-ens) only")
    from trdl.config import EngineConfig

    return EngineConfig(initial_cash=cap)


def _register_ensemble(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl ensemble check|hash|register|run|screen|eval FILE` (M7 §7a, ensemble registry).

    Member paths resolve against the project root (cwd when no settings). `register` appends
    the canonical text to the chained `ensembles` table once per `ensemble_hash` (a second
    register of the same hash exits 2). Diagnostics go to stderr; rule errors exit 2."""
    from pathlib import Path

    def _root() -> Path:
        try:
            return load_settings().project_root
        except ConfigError:
            return Path.cwd()

    def _load(args: argparse.Namespace) -> tuple[object | None, bool]:
        """(loaded, compiled). L2: when the only errors are member compile refusals (E604),
        the ensemble is re-loaded with every validation but the compile, so `ensemble_hash`
        (compile-independent) can still be printed; `compiled` is then False."""
        from trdl.dsl import errors as E
        from trdl.dsl.ensemble import load_ensemble
        from trdl.dsl.lexer import decode_source

        try:
            text = decode_source(Path(args.file).read_bytes())
        except (OSError, E.RuleError) as e:
            print(f"cannot read {args.file}: {e}", file=sys.stderr)
            return None, False
        try:
            return load_ensemble(text, root=_root()), True
        except E.RuleErrors as e:
            print(E.render(text, args.file, e.diagnostics), file=sys.stderr, end="")
            n = len(e.diagnostics)
            print(f"{args.file}: {n} error{'s' if n != 1 else ''}", file=sys.stderr)
            if e.diagnostics and all(d.code == E.E604 for d in e.diagnostics):
                return load_ensemble(text, root=_root(), compile_members=False), False
            return None, False

    def _cfg(args: argparse.Namespace) -> object:
        from trdl.config import EngineConfig

        cap = getattr(args, "sleeve_capital", None)
        return EngineConfig() if cap is None else EngineConfig(initial_cash=cap)

    def _print_hashes(loaded: object, compiled: bool, args: argparse.Namespace) -> None:
        from trdl.dsl.ensemble import ensemble_strategy_hash

        print(f"ensemble_hash: {loaded.ensemble_hash}")  # type: ignore[attr-defined]
        if compiled:
            print(f"strategy_hash: {ensemble_strategy_hash(loaded, _cfg(args))}")  # type: ignore[arg-type]
        else:
            print("strategy_hash: n/a (a member's compile is refused, see stderr)")

    def check(args: argparse.Namespace) -> int:
        loaded, compiled = _load(args)
        if loaded is None:
            return EXIT_USAGE
        ens = loaded.ensemble  # type: ignore[attr-defined]
        print(f"name: {ens.name}")
        _print_hashes(loaded, compiled, args)
        for m in ens.members:
            ps = ", ".join(f"{k}={v}" for k, v in m.params)
            print(f"member {m.id}: {m.path} ({ps or 'no params'})")
        w = ens.weights
        detail = {"inverse_vol": f" using {w.lookback}", "fixed": f" {dict(w.fixed)}"}
        print(f"weights: {w.kind}{detail.get(w.kind, '')}")
        print(f"rebalance: {ens.rebalance}")
        if not compiled:
            print("not ok: member compile refused (E604)")
            return EXIT_USAGE
        print("ok")
        return EXIT_OK

    def hash_(args: argparse.Namespace) -> int:
        loaded, compiled = _load(args)
        if loaded is None:
            return EXIT_USAGE
        _print_hashes(loaded, compiled, args)
        return EXIT_OK if compiled else EXIT_USAGE

    def register(args: argparse.Namespace) -> int:
        import datetime as dt

        from trdl.safeguards.runlog import DuplicateEnsembleError, code_git_sha

        loaded, compiled = _load(args)
        if loaded is None or not compiled:
            return EXIT_USAGE
        log = _runlog()
        if log is None:
            return EXIT_OTHER
        sha = code_git_sha(_root()).sha
        try:
            rec = log.append_ensemble(
                loaded.ensemble_hash,  # type: ignore[attr-defined]
                loaded.canonical_text,  # type: ignore[attr-defined]
                dt.datetime.now(dt.UTC),
                sha,
            )
        except DuplicateEnsembleError as e:
            print(f"refused: {e}", file=sys.stderr)
            return EXIT_USAGE
        print(f"registered ensemble {rec.ensemble_hash} (seq {rec.seq}, code {rec.code_git_sha})")
        return EXIT_OK

    def run_(args: argparse.Namespace) -> int:
        from trdl.dsl.errors import RuleErrors
        from trdl.eval.ensemble import EnsembleEvaluator
        from trdl.safeguards.holdout import HoldoutError

        try:
            settings = load_settings()
            ev = EnsembleEvaluator(Path(args.file), settings, root=_root(),
                                   sleeve_capital=args.sleeve_capital)  # fmt: skip
            out = ev.run({}, args.period)
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            return EXIT_OTHER
        except RuleErrors as e:
            print(str(e), file=sys.stderr)
            return EXIT_USAGE
        except HoldoutError as e:
            print(f"refused: {e}", file=sys.stderr)
            return EXIT_HOLDOUT
        except OSError as e:
            print(f"cannot read {args.file}: {e}", file=sys.stderr)
            return EXIT_USAGE
        m = out.metrics
        print(f"run {out.run_id} ({out.run_kind}, counted trial)  results {out.results_hash}")
        print(f"{out.period.name} {out.period.start}..{out.period.end}: sharpe "
              f"{_fmt_num(m.sharpe)}  cagr {_fmt_pct(m.cagr)}  trades {m.trades.n}")  # fmt: skip
        print(f"components: {', '.join(out.component_run_ids)}")
        print(f"run dir: {out.run_dir}")
        return EXIT_OK

    def _cap_argv(args: argparse.Namespace) -> list[str]:
        cap = args.sleeve_capital
        return [] if cap is None else ["--sleeve-capital", repr(float(cap))]

    def screen_(args: argparse.Namespace) -> int:
        argv = ["eval", "screen", args.file, "--seeds", str(args.seeds), *_cap_argv(args)]
        return main(argv + ["--fail-fast" if args.fail_fast else "--no-fail-fast"])

    def eval_(args: argparse.Namespace) -> int:
        argv = ["eval", "full", args.file, "--seeds", str(args.seeds), *_cap_argv(args)]
        argv += ["--minute"] if args.minute else []
        argv += ["--skip", args.skip] if args.skip else []
        return main(argv)

    ens = top.add_parser("ensemble", help="pre-registered ensembles (.trdl-ens)")
    sub = ens.add_subparsers(dest="sub", required=True)
    for name, handler, help_ in (
        ("check", check, "validate members, params and weights; print hashes"),
        ("hash", hash_, "ensemble_hash and strategy_hash"),
        ("register", register, "register once in the run log (one trial when run)"),
        ("run", run_, "run a registered ensemble (one counted trial; sleeves = components)"),
        ("screen", screen_, "= `trdl eval screen FILE` (D-065 stage 1)"),
        ("eval", eval_, "= `trdl eval full FILE` (C7/C8 N/A: no params)"),
    ):
        p = _add(sub, name, f"ensemble {name}", handler, help_)
        p.add_argument("file")
        if name != "register":
            _sleeve_capital_arg(p)
        if name == "run":
            p.add_argument("--period", default="dev", choices=("dev", "val", "research"))
        if name in ("screen", "eval"):
            p.add_argument("--seeds", type=int, default=200)
        if name == "screen":
            _fail_fast_arg(p)
        if name == "eval":
            p.add_argument("--minute", action="store_true")
            p.add_argument("--skip", default="", help="comma list (baselines, regimes)")


def _register_edgar(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl edgar sync|ingest|status|show` (M4 spec §10); see `trdl.edgar.cli`."""
    from trdl.edgar.cli import register

    register(top, _add)


def _register_walkforward(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl walkforward FILE [--mode rolling|anchored]` (eval CLI may move it under
    `trdl eval`). Walk-forward inside R with in-sample grid selection; prints the fold table."""

    def run(args: argparse.Namespace) -> int:
        from trdl.eval.runner import Evaluator
        from trdl.eval.walkforward import WFConfig, walk_forward
        from trdl.safeguards.holdout import HoldoutError

        try:
            ev = Evaluator(args.file, load_settings(), eval_id=args.eval_id)
            res = walk_forward(
                ev,
                WFConfig(mode=args.mode, min_is_trades=args.min_is_trades),
                workers=args.workers,
            )
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            return EXIT_OTHER
        except HoldoutError as e:
            print(f"holdout: {e}", file=sys.stderr)
            return EXIT_HOLDOUT
        for r in res.fold_rows():
            print(
                f"OOS {r['oos_year']}  IS {r['is_start']}..{r['is_end']}  "
                f"chosen={r['chosen'] or 'CASH'}  IS sharpe={r['is_sharpe']}  "
                f"OOS sharpe={r['oos_sharpe']} return={r['oos_return']:.4f} "
                f"trades={r['oos_trades']}"
            )
        print(
            f"wf_sharpe={res.wf_sharpe}  wf_efficiency={res.wf_efficiency}  "
            f"positive_folds={res.positive_folds}/{len(res.folds)}  "
            f"summary_run={res.summary_run.run_id if res.summary_run else None}  "
            f"{res.seconds:.0f}s"
        )
        return EXIT_OK

    for group, path in ((top, "walkforward"), (_eval_group(top), "eval walkforward")):
        p = _add(group, "walkforward", path, run, "walk-forward inside R (M3 §8.2)")
        p.add_argument("file")
        p.add_argument("--mode", choices=("rolling", "anchored"), default="rolling")
        p.add_argument("--min-is-trades", type=int, default=30)
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--eval-id", default=None)


def _register_stability_regimes(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl eval stability FILE [--param K=V] [--workers N]` (neighbourhood sweep on R,
    every point a counted `sweep` trial) and `trdl eval regimes FILE [--param K=V] [--period]`
    (one logged run + PIT regime / per-year tables). Both print markdown."""

    def common(args: argparse.Namespace) -> tuple[object, dict[str, str]] | int:
        from pathlib import Path

        from trdl.eval.runner import Evaluator

        params: dict[str, str] = {}
        for item in args.param or ():
            key, sep, value = item.partition("=")
            if not sep or not key.strip() or not value.strip():
                print(f"--param {item!r}: expected k=v", file=sys.stderr)
                return EXIT_USAGE
            params[key.strip()] = value.strip()
        return Evaluator(Path(args.file), load_settings(), eval_id=args.eval_id), params

    def guarded(body: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
        def run(args: argparse.Namespace) -> int:
            from trdl.dsl.errors import RuleErrors
            from trdl.safeguards.holdout import HoldoutError

            try:
                return body(args)
            except ConfigError as e:
                print(f"config error: {e}", file=sys.stderr)
                return EXIT_OTHER
            except RuleErrors as e:
                print(str(e), file=sys.stderr)
                return EXIT_USAGE
            except HoldoutError as e:
                print(f"refused: {e}", file=sys.stderr)
                return EXIT_HOLDOUT

        return run

    def stability_cmd(args: argparse.Namespace) -> int:
        from trdl.eval.stability import stability

        got = common(args)
        if isinstance(got, int):
            return got
        ev, params = got
        res = stability(ev, params, workers=args.workers)  # type: ignore[arg-type]
        print(res.markdown())
        return EXIT_OK

    def regimes_cmd(args: argparse.Namespace) -> int:
        from trdl.eval.regimes import evaluate_regimes

        got = common(args)
        if isinstance(got, int):
            return got
        ev, params = got
        out = ev.run(params, args.period)  # type: ignore[attr-defined]
        print(evaluate_regimes(ev, out).markdown())  # type: ignore[arg-type]
        return EXIT_OK

    group = top.choices.get("eval") if hasattr(top, "choices") else None
    sub = None
    if group is not None:
        sub = next((a for a in group._actions if isinstance(a, argparse._SubParsersAction)), None)
    if sub is None:
        sub = top.add_parser("eval", help="evaluation (M3)").add_subparsers(
            dest="sub", required=True
        )
    p = _add(sub, "stability", "eval stability", guarded(stability_cmd),
             "parameter-neighbourhood stability on R")  # fmt: skip
    p.add_argument("file")
    p.add_argument("--param", action="append", metavar="K=V", help="centre param override")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--eval-id", default=None)
    r = _add(sub, "regimes", "eval regimes", guarded(regimes_cmd), "PIT regime / per-year split")
    r.add_argument("file")
    r.add_argument("--param", action="append", metavar="K=V", help="param override")
    r.add_argument("--period", choices=["dev", "val", "research"], default="research")
    r.add_argument("--eval-id", default=None)


def _register_eval_full(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl eval full FILE [--param K=V] [--seeds K] [--workers N] [--minute]
    [--skip wf,anchored,stability,baselines,regimes]`: every M3 component on R,
    criteria C1..C13, `data/evals/<eval_id>/report.{md,json}` + csvs, one `evals` row; prints a
    one-line verdict. Exit 0 = PROMISING, 5 = REJECT / PENDING (spec §11)."""

    def run(args: argparse.Namespace) -> int:
        import time
        from functools import partial
        from pathlib import Path

        from trdl.dsl.errors import RuleErrors
        from trdl.eval.full import COMPONENTS, FullConfig, run_full
        from trdl.eval.report import evals_dir_of, record_eval, write_report
        from trdl.eval.verdict import PROMISING
        from trdl.safeguards.holdout import HoldoutError
        from trdl.safeguards.runlog import code_git_sha

        params: dict[str, str] = {}
        for item in args.param or ():
            key, sep, value = item.partition("=")
            if not sep or not key.strip() or not value.strip():
                print(f"--param {item!r}: expected k=v", file=sys.stderr)
                return EXIT_USAGE
            params[key.strip()] = value.strip()
        skip = frozenset(x.strip() for x in (args.skip or "").split(",") if x.strip())
        if skip - set(COMPONENTS):
            print(f"--skip: unknown {sorted(skip - set(COMPONENTS))}; known {COMPONENTS}",
                  file=sys.stderr)  # fmt: skip
            return EXIT_USAGE
        try:
            cfg: Any = _ensemble_cfg(args)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return EXIT_USAGE
        t0 = time.perf_counter()
        try:
            settings = load_settings()
            cv = partial(code_git_sha, settings.project_root)
            conf = FullConfig(params=params, seeds=args.seeds, workers=args.workers,
                              minute=args.minute, skip=skip)  # fmt: skip

            def say(m: str) -> None:
                print(f"  {m}", file=sys.stderr, flush=True)

            fe = run_full(Path(args.file), settings, conf, cfg=cfg, code_version=cv,
                          progress=say)  # fmt: skip
            log = RunLog.from_settings(settings)
            out = evals_dir_of(log) / fe.eval_id
            sha = write_report(fe, out)
            record_eval(log, fe, sha, cv)
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            return EXIT_OTHER
        except RuleErrors as e:
            print(str(e), file=sys.stderr)
            return EXIT_USAGE
        except HoldoutError as e:
            print(f"refused: {e}", file=sys.stderr)
            return EXIT_HOLDOUT
        except OSError as e:
            print(f"cannot read rule: {e}", file=sys.stderr)
            return EXIT_USAGE
        print(f"report: {out / 'report.md'}  (report_sha256 {sha[:16]}…, "
              f"{time.perf_counter() - t0:.0f}s)")  # fmt: skip
        print(f"verdict: {fe.verdict.one_line()}")
        return EXIT_OK if fe.verdict.verdict == PROMISING else EXIT_VERDICT

    group = top.choices.get("eval") if hasattr(top, "choices") else None
    sub = None
    if group is not None:
        sub = next((a for a in group._actions if isinstance(a, argparse._SubParsersAction)), None)
    if sub is None:
        sub = top.add_parser("eval", help="evaluation (M3)").add_subparsers(
            dest="sub", required=True
        )
    for name in ("full", "run"):  # `eval run` = spec §11 name, same command
        p = _add(sub, name, f"eval {name}", run, "full research evaluation + verdict (C1..C13)")
        p.add_argument("file")
        p.add_argument("--param", action="append", metavar="K=V", help="param override")
        p.add_argument("--seeds", type=int, default=200)
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--minute", action="store_true",
                       help="also run the D-059 minute-mode check (C13), else pending")  # fmt: skip
        p.add_argument("--skip", default="", help="comma list of " + ",".join(
            ("baselines", "wf", "anchored", "stability", "regimes")))  # fmt: skip
        _sleeve_capital_arg(p)


def _eval_group(top: argparse._SubParsersAction) -> argparse._SubParsersAction:  # type: ignore[type-arg]
    group = top.choices.get("eval") if hasattr(top, "choices") else None
    sub = None
    if group is not None:
        sub = next((a for a in group._actions if isinstance(a, argparse._SubParsersAction)), None)
    if sub is None:
        sub = top.add_parser("eval", help="evaluation (M3)").add_subparsers(
            dest="sub", required=True
        )
    return sub


def _register_freeze_holdout_eval(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """holdout-flow (spec §10): `trdl rule freeze FILE [--param K=V] --eval EVAL_ID [--force-reason
    TEXT]`, `trdl eval holdout STRATEGY_HASH [--seeds K]` (the single holdout evaluation of a
    frozen, unlocked strategy; never reads the live rule file) and `trdl eval final H [H …]`
    (final report + Holm/Bonferroni across the candidates). Refusals exit 3; FAILED_HOLDOUT
    (or any candidate not CONFIRMED in `eval final`) exits 5."""

    def guarded(body: Handler) -> Handler:
        def run(args: argparse.Namespace) -> int:
            from trdl.dsl.errors import RuleErrors
            from trdl.eval.holdout_flow import FreezeError
            from trdl.safeguards.holdout import HoldoutError

            try:
                return body(args)
            except ConfigError as e:
                print(f"config error: {e}", file=sys.stderr)
                return EXIT_OTHER
            except RuleErrors as e:
                print(str(e), file=sys.stderr)
                return EXIT_USAGE
            except (FreezeError, HoldoutError) as e:
                print(f"refused: {e}", file=sys.stderr)
                return EXIT_HOLDOUT
            except OSError as e:
                print(f"error: {e}", file=sys.stderr)
                return EXIT_OTHER

        return run

    def freeze_cmd(args: argparse.Namespace) -> int:
        from pathlib import Path

        from trdl.eval.holdout_flow import freeze

        params: dict[str, str] = {}
        for item in args.param or ():
            key, sep, value = item.partition("=")
            if not sep or not key.strip() or not value.strip():
                print(f"--param {item!r}: expected k=v", file=sys.stderr)
                return EXIT_USAGE
            params[key.strip()] = value.strip()
        fr, path = freeze(Path(args.file), load_settings(), args.eval_id, params,
                          force_reason=args.force_reason, allow_off_grid=args.off_grid)  # fmt: skip
        print(f"frozen: {path}")
        print(f"strategy_hash: {fr.strategy_hash}")
        print(f"rule_body_hash: {fr.rule_body_hash}")
        print(f"code_git_sha: {fr.code_git_sha}  eval: {fr.eval_id}  verdict: {fr.verdict}"
              + (f"  (FORCED: {fr.force_reason})" if fr.forced else ""))  # fmt: skip
        print(f"trials at freeze (N_raw): {fr.n_trials_raw_at_freeze}")
        return EXIT_OK

    def holdout_cmd(args: argparse.Namespace) -> int:
        from trdl.eval.holdout_flow import CONFIRMED, run_holdout, write_holdout

        settings = load_settings()
        log = RunLog.from_settings(settings)

        def say(m: str) -> None:
            print(f"  {m}", file=sys.stderr, flush=True)

        res = run_holdout(settings, args.strategy_hash, seeds=args.seeds, runlog=log,
                          progress=say)  # fmt: skip
        out, sha = write_holdout(res, log, settings)
        print(f"holdout run: {res.main.run_id}  eval: {res.eval_id}")
        print(f"final report: {out / 'final.md'}  (report_sha256 {sha[:16]}…)")
        print(f"holdout verdict: {res.verdict.one_line()}")
        return EXIT_OK if res.verdict.verdict == CONFIRMED else EXIT_VERDICT

    def final_cmd(args: argparse.Namespace) -> int:
        from trdl.eval.holdout_flow import CONFIRMED, final_report

        try:
            out, cands = final_report(load_settings(), args.strategy_hash)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return EXIT_USAGE
        print(f"final report: {out / 'final.md'}")
        ok = True
        for c in cands:
            v = c.holdout_eval.verdict if c.holdout_eval else "holdout not run"
            ok &= v == CONFIRMED
            print(f"{c.frozen.display_name} {c.frozen.strategy_hash[:12]}: research "
                  f"{c.frozen.verdict}, holdout {v}")  # fmt: skip
        return EXIT_OK if ok else EXIT_VERDICT

    rule_group = top.choices["rule"]
    rule = next(a for a in rule_group._actions if isinstance(a, argparse._SubParsersAction))
    p = _add(rule, "freeze", "rule freeze", guarded(freeze_cmd),
             "freeze a rule evaluated PROMISING (M3 §10)")  # fmt: skip
    p.add_argument("file")
    p.add_argument("--param", action="append", metavar="K=V", help="param override")
    p.add_argument("--off-grid", action="store_true", help="allow off-grid overrides")
    p.add_argument("--eval", dest="eval_id", required=True, help="research eval id")
    p.add_argument("--force-reason", default=None,
                   help="freeze despite a REJECT verdict (recorded; PENDING never)")  # fmt: skip
    sub = _eval_group(top)
    p = _add(sub, "holdout", "eval holdout", guarded(holdout_cmd),
             "single holdout evaluation of a frozen, unlocked strategy")  # fmt: skip
    p.add_argument("strategy_hash")
    p.add_argument("--seeds", type=int, default=200, help="random_select seeds (H3 needs 200)")
    p = _add(sub, "final", "eval final", guarded(final_cmd),
             "final report + Holm/Bonferroni across candidates")  # fmt: skip
    p.add_argument("strategy_hash", nargs="+")


def _register_batch(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl batch FILE [--check]`: a pre-registered block of screens, run unattended (D-091)."""

    def batch_cmd(args: argparse.Namespace) -> int:
        from pathlib import Path

        from trdl.eval.batch import Batch, preflight, run_batch

        try:
            settings = load_settings()
            batch = Batch.load(Path(args.file), settings.project_root)
            if args.check:
                todo = preflight(batch, settings, RunLog.from_settings(settings))
                print(f"{batch.name}: ok, {len(todo)} of {len(batch.items)} would run")
            else:
                run_batch(batch, settings, say=lambda m: print(m, flush=True))
        except (ConfigError, ValueError, KeyError, OSError) as e:
            print(f"batch stopped: {e}", file=sys.stderr)
            return EXIT_OTHER
        return EXIT_OK

    p = top.add_parser("batch", help="run a pre-registered block of screens unattended")
    p.set_defaults(handler=batch_cmd, cmd_path="batch")
    p.add_argument("file")
    p.add_argument("--check", action="store_true", help="only check it; spends no trials")


def _fail_fast_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--fail-fast",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="default: skip the random baselines (slow) when S1-S4/S6 already fail; the verdict is "
        "FAIL either way and S5 is reported as not run (D-081)",
    )


def _register_eval(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl eval screen FILE [--param K=V] [--seeds K]` (D-065 stage 1: dev backtest — a
    counted trial — + 2x costs + random baselines; PASS/FAIL on `ScreenCriteria`; exit 0 =
    PASS, 5 = FAIL). `eval run` / `eval walkforward` / `eval stability` / `eval baselines` are
    registered next to their implementations (spec §11)."""

    def screen_cmd(args: argparse.Namespace) -> int:
        import time
        from pathlib import Path

        from trdl.dsl.errors import RuleErrors
        from trdl.eval.screen import SCREEN_PASS, run_screen, write_screen
        from trdl.safeguards.holdout import HoldoutError

        params: dict[str, str] = {}
        for item in args.param or ():
            key, sep, value = item.partition("=")
            if not sep or not key.strip() or not value.strip():
                print(f"--param {item!r}: expected k=v", file=sys.stderr)
                return EXIT_USAGE
            params[key.strip()] = value.strip()
        try:
            cfg: Any = _ensemble_cfg(args)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return EXIT_USAGE
        t0 = time.perf_counter()
        try:
            settings = load_settings()
            log = RunLog.from_settings(settings)

            def say(m: str) -> None:
                print(f"  {m}", file=sys.stderr, flush=True)

            res = run_screen(Path(args.file), settings, params, seeds=args.seeds, runlog=log,
                             progress=say, cfg=cfg, fail_fast=args.fail_fast)  # fmt: skip
            out, _ = write_screen(res, log, settings)
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            return EXIT_OTHER
        except RuleErrors as e:
            print(str(e), file=sys.stderr)
            return EXIT_USAGE
        except HoldoutError as e:
            print(f"refused: {e}", file=sys.stderr)
            return EXIT_HOLDOUT
        m = res.main.metrics
        print(f"screen: {out / 'screen.md'}  ({time.perf_counter() - t0:.0f}s)")
        print(f"dev: sharpe {_fmt_num(m.sharpe)}  cagr {_fmt_pct(m.cagr)}  trades {m.trades.n}"
              f"  2x-costs sharpe {_fmt_num(res.cost2.metrics.sharpe)}")  # fmt: skip
        for r in res.results:
            print(f"  {r.id} {r.status:<12} {r.value}  [{r.threshold}]")
        print(f"screen verdict: {res.one_line()}")
        return EXIT_OK if res.verdict == SCREEN_PASS else EXIT_VERDICT

    p = _add(_eval_group(top), "screen", "eval screen", screen_cmd,
             "cheap stage-1 screen on dev (D-065)")  # fmt: skip
    p.add_argument("file")
    p.add_argument("--param", action="append", metavar="K=V", help="param override")
    p.add_argument("--seeds", type=int, default=200, help="random seeds per kind (S3 needs 200)")
    _sleeve_capital_arg(p)
    _fail_fast_arg(p)


def _fmt_num(v: object) -> str:
    return "n/a" if not isinstance(v, int | float) else f"{v:.2f}"


def _register_minutes(top: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """`trdl minutes cache [--from D --to D] [--workers N] [--status] [--prune]` (per-day
    cache) and `trdl minutes rth-verify [--force]` (minute-rebuilt RTH bars + seam check;
    a verification artefact only since D-055). Delegates to the module entry points."""

    def cache(args: argparse.Namespace) -> int:
        from trdl.minute.cache import main as cache_main

        argv = [*(["--from", args.lo] if args.lo else []), *(["--to", args.hi] if args.hi else [])]
        argv += ["--workers", str(args.workers)] if args.workers is not None else []
        argv += ["--status"] * args.status + ["--prune"] * args.prune
        return cache_main(argv)

    def rth_verify(args: argparse.Namespace) -> int:
        from trdl.minute.rth_bars import main as rth_main

        return rth_main(["--force"] if args.force else [])

    minutes = top.add_parser("minutes", help="minute bars (M5)").add_subparsers(
        dest="sub", required=True
    )
    p = _add(minutes, "cache", "minutes cache", cache, "prefill / status / prune the cache")
    p.add_argument("--from", dest="lo", help="prefill from session (YYYY-MM-DD)")
    p.add_argument("--to", dest="hi", help="prefill to session (YYYY-MM-DD)")
    p.add_argument("--workers", type=int)
    p.add_argument("--status", action="store_true")
    p.add_argument("--prune", action="store_true")
    p = _add(minutes, "rth-verify", "minutes rth-verify", rth_verify,
             "rebuild RTH bars from minutes and run the seam check")  # fmt: skip
    p.add_argument("--force", action="store_true")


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

    _add(ingest, "short-interest", "ingest short-interest", _ingest_short_interest,
         "FINRA short interest -> short_interest.parquet (D-097)")  # fmt: skip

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
    _period_args(sma)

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
    _register_cache(top)
    _register_dashboard(top)
    _register_rule(top)
    _register_ensemble(top)
    _register_edgar(top)
    _register_minutes(top)
    _register_batch(top)
    from trdl.intraday.cli import register as register_intraday

    register_intraday(top)
    _register_baselines(top)
    _register_walkforward(top)
    _register_stability_regimes(top)
    _register_eval_full(top)
    _register_freeze_holdout_eval(top)
    _register_eval(top)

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
