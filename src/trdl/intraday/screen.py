"""Development-only minute screens with ordinary TRDL results and trial accounting."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import tempfile
from pathlib import Path

import polars as pl

from trdl.config import Settings
from trdl.data.paths import DataPaths, atomic_write_bytes
from trdl.eval.baselines import percentile_of, period_key, seed_of
from trdl.eval.factors import attribution
from trdl.eval.regimes import BenchmarkStore, load_benchmark
from trdl.eval.screen import (
    SCREEN_PASS,
    ScreenCriteria,
    evals_dir,
    judge_screen,
    leak_flag,
    new_screen_id,
    screen_evidence,
)
from trdl.eval.trials import count_raw, counted_trials, external_hashes
from trdl.hashing import canonical_json, sha256_json
from trdl.intraday.data import FORMAT, guard
from trdl.intraday.engine import (
    CFG,
    INPLAY_COSTS,
    Result,
    Session,
    UnresolvedExit,
    market,
    simulate,
)
from trdl.intraday.panel import load_panel
from trdl.intraday.signals import Rule, clock
from trdl.safeguards.periods import resolve_period
from trdl.safeguards.run_kinds import admit_run_kind
from trdl.safeguards.runlog import RunInput, RunLog, RunRecord, code_git_sha, results_hash_of

VERSION = "intraday-v1"
TRIAL_CAP = 200


def strategy_hash(rule: Rule) -> str:
    parts = [VERSION, FORMAT, rule.body, CFG.to_dict()]
    if rule.universe == "inplay":  # D-095; pilot hashes do not change
        parts.append(INPLAY_COSTS)
    return sha256_json(parts)


def benchmark(settings: Settings, days: list[dt.date]) -> pl.DataFrame:
    frame, breaks = load_benchmark(BenchmarkStore(settings, "SPY"), days[0], days[-1])
    frame = frame.filter(pl.col("session") >= days[0])
    if breaks or frame["session"].to_list() != days:
        raise ValueError("incomplete SPY benchmark")
    return frame


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _save(
    settings: Settings, log: RunLog, base: RunInput, result: Result, sources: dict, multiplier: int
) -> RunRecord:
    stats = result.stats()
    stats["total_return_mtm"] = stats["total_return"]
    stats["win_rate"] = (
        sum(t["net_pnl"] > 0 for t in result.trades) / len(result.trades) if result.trades else None
    )
    if result.trades:
        trades = pl.DataFrame(result.trades, infer_schema_length=None).write_csv().encode()
    else:
        trades = b"trade_id,sid,ticker_entry,signal_session,entry_session,exit_session,net_pnl\n"
    equity = result.equity.drop("ret").write_csv().encode()
    cfg = CFG.to_dict() | dict(fill_model=dict(model=VERSION, cost_multiplier=multiplier))
    if json.loads(base.rule_text).get("universe") == "inplay":
        cfg["inplay_costs"] = INPLAY_COSTS
    base = dataclasses.replace(base, engine_config_json=canonical_json(cfg))
    kind, note = admit_run_kind(base, log.list_runs())
    if kind != base.run_kind:
        raise ValueError("missing counted parent for intraday cost stress")
    paths = DataPaths.from_settings(settings)
    runs = settings.ensure_writable(paths.runs)
    runs.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=runs, prefix=".intraday-"))
    for name, data in [
        ("trades.csv", trades),
        ("equity.csv", equity),
        ("sources.json", canonical_json(sources).encode()),
    ]:
        atomic_write_bytes(staging / name, data, settings)
    text = (
        f"# {base.research_family} • intraday development run\n\n"
        f"{len(result.trades)} trades at {multiplier}× estimated costs. "
        "All times are Eastern. Source hashes and paths are in sources.json.\n\n"
        f"~~~json\n{canonical_json(stats)}\n~~~\n"
    )
    atomic_write_bytes(staging / "summary.md", text.encode(), settings)
    record = log.append_run(
        dataclasses.replace(
            base,
            status="ok",
            finished_at_utc=_now(),
            results_hash=results_hash_of(trades, equity),
            data_snapshot_hash=sha256_json(sources),
            n_trades=len(result.trades),
            metrics_json=canonical_json(stats | note),
        )
    )
    staging.rename(settings.ensure_writable(paths.run_dir(record.run_id)))
    return record


def _random(tape: list[Session], rule: Rule, seeds: int) -> tuple[list[float], dict[int, str]]:
    key = period_key(tape[0].day, tape[-1].day)
    identity = strategy_hash(rule)
    distribution = []
    errors = {}
    for i in range(seeds):
        seed = seed_of(identity, key, "random_select", i)
        try:
            other = simulate(tape, rule, seed=seed)
        except UnresolvedExit as error:
            errors[i] = str(error)
            continue
        value = other.stats()["sharpe_daily_ann"]
        if value is not None:
            distribution.append(value)
        else:
            errors[i] = "undefined baseline Sharpe"
    return distribution, errors


def run(settings: Settings, rule: Rule, seeds: int = 50) -> dict:
    if not 50 <= seeds <= 1000:
        raise ValueError("use 50 to 1000 random selection seeds")
    log = RunLog.from_settings(settings)
    trials = counted_trials(log.list_runs())
    identity = strategy_hash(rule)
    external = external_hashes(log.path.parent)
    known = external | {t.strategy_hash for t in trials}
    if count_raw(trials, external) >= TRIAL_CAP and identity not in known:
        raise ValueError("global research trial cap reached")
    spec = resolve_period("dev")
    guard(spec.start)
    guard(spec.end)
    cv = code_git_sha(settings.project_root)
    now = _now()
    sid = new_screen_id(now)
    base = RunInput(
        started_at_utc=now,
        finished_at_utc=now,
        status="error",
        research_family=rule.name,
        strategy_name=VERSION,
        strategy_hash=identity,
        rule_body_hash=rule.digest,
        rule_text=canonical_json(rule.body),
        params_json=canonical_json(rule.body),
        engine_config_json=canonical_json(CFG),
        period_name="dev",
        start_date=spec.start,
        end_date=spec.end,
        period_override_reason=spec.override_reason,
        code_git_sha=cv.sha,
        code_dirty=cv.dirty,
        eval_id=sid,
    )
    try:
        days, frame, sources = load_panel(settings, rule)
        guard(days[-1])
        bench = benchmark(settings, days)
        tape = market(frame, days, rule)
        result = simulate(tape, rule)
        main = _save(settings, log, base, result, sources, 1)
    except Exception as exc:
        log.append_run(dataclasses.replace(base, finished_at_utc=_now(), error=str(exc)))
        raise
    variant = dataclasses.replace(base, started_at_utc=_now(), run_kind="variant")
    try:
        cost = simulate(tape, rule, multiplier=2)
        stress = _save(settings, log, variant, cost, sources, 2)
    except Exception as exc:
        log.append_run(dataclasses.replace(variant, finished_at_utc=_now(), error=str(exc)))
        raise
    m = result.stats()
    m2 = cost.stats()
    sr = m["sharpe_daily_ann"]
    dist, errors = _random(tape, rule, seeds) if sr is not None else ([], {})
    pct = percentile_of(sr, dist) if dist and not errors else None
    ev = screen_evidence(
        daily=result.equity,
        bench=bench,
        trades=((t["exit_session"], t["net_pnl"]) for t in result.trades),
        sharpe=sr,
        cagr=m["cagr"],
        sharpe_2x=m2["sharpe_daily_ann"],
        cagr_2x=m2["cagr"],
        random_select=(pct, len(dist)),
    )
    verdict, results = judge_screen(ev)
    failed = ", ".join(r.id for r in results if r.status != "pass")
    description = "PASS" if verdict == SCREEN_PASS else "FAIL: " + failed
    if leak_flag(ev):
        verdict = "REVIEW"
        description = "REVIEW for lookahead before interpreting any results"
    record = dict(
        screen_id=sid,
        kind="intraday",
        display_name=rule.name,
        strategy_hash=identity,
        rule_body_hash=rule.digest,
        params=rule.body,
        entry_time=clock(rule.enter),
        period=dataclasses.asdict(spec),
        verdict=verdict,
        one_line=description,
        leak_protocol=leak_flag(ev),
        criteria=ScreenCriteria().to_dict(),
        results=results,
        evidence=ev,
        main_run_id=main.run_id,
        main_results_hash=main.results_hash,
        cost2_run_id=stress.run_id,
        baseline_run_ids=[],
        random_sharpes=dist,
        random_errors={str(k): v for k, v in errors.items()},
        seeds=seeds,
        spy=dict(total_return=math.prod(1 + r for r in bench["ret"].drop_nulls()) - 1),
        metrics=m
        | dict(
            sharpe=sr,
            max_dd=m["max_drawdown"],
            win_rate=(
                sum(t["net_pnl"] > 0 for t in result.trades) / len(result.trades)
                if result.trades
                else None
            ),
            exposure_gross=None,
            turnover_ann=None,
        ),
    )
    factors = attribution(settings, result.equity)
    if factors is not None:
        record["factors"] = factors
    out = settings.ensure_writable(evals_dir(log) / sid)
    text = (
        f"# {rule.name} • {description}\n\nDevelopment only. "
        f"Signal {rule.signal} ET, exit scheduled for {rule.exit} ET.\n\n"
        f"Main `{main.run_id}`, doubled costs `{stress.run_id}`.\n\n"
        + "\n".join(f"- {r.id} {r.status} — {r.value} ({r.threshold})" for r in results)
        + (f"\n\n{factors.line()}" if factors is not None else "")
        + "\n\nVWAP and fills are estimates from minute OHLCV. "
        "Short availability is unverified. A screen cannot confirm an edge.\n"
    )
    atomic_write_bytes(out / "screen.md", text.encode(), settings)
    data = canonical_json(record)
    atomic_write_bytes(out / "screen.json", data.encode(), settings)
    return json.loads(data)
