"""Full research evaluation of one rule (M3 spec §9): gathers the evidence for
criteria C1..C13 from the M3 components, judges it (`eval.verdict`) and returns everything the
report (`eval.report`) writes.

Invariants.

* Research sample only: every run goes through one `Evaluator` (holdout refused before any
  read), all rows share this evaluation's `eval_id`.
* Order: main run + variants (cost ×0/×2, delisting) → baselines → walk-forward (rolling, then
  anchored) → stability (centre = the main run) → regimes → optional minute run → trial count.
  `N_raw` is read **after** the sweeps / walk-forward so the DSR hurdle includes the trials this
  evaluation itself added (D-023/D-037).
* dev / val metrics are slices of the R run (same equity path; returns of sessions in the
  slice; trades counted by exit session, as `metrics.per_year`).
* D-044: trades flagged `suspect_corporate_action` are reported; "without suspect trades"
  subtracts each such trade's net P&L from equity from its exit session on (realised-basis
  approximation, informational).
* D-059 minute mode (C13) runs only with `minute=True` (a `variant` run on R, i.e. dev+val,
  same strategy hash); otherwise C13 is `pending`.
* D-065 funnel: an existing stage-1 screen record (`eval.screen.find_screen`, verified against
  the run log) for the same strategy hash is reused — attached to the report (dev-period
  screen verdict, run ids) instead of being recomputed; the panel / input cache it warmed
  serves the dev years of the R run. No screen ⇒ a note (not a refusal).
* ensemble runner / ensemble verdict: a registered ensemble file (`.trdl-ens`) runs through
  `eval.ensemble`:
  main + variants as ensemble rows (one counted `backtest`; sleeves logged as `component`),
  union random baselines (D-070). The rule walk-forward and the ensemble's own stability are
  not run (no grid); instead (D-070) C7 = OOS consistency over `FullConfig.ensemble_folds`
  (default yearly 2020–2024, ≥ 3 positive net) sliced from the R run, and C8 = no member
  fragile in its own stability sweep (reused, else swept as counted trials — before `N_raw`
  is read).
* A component that cannot run (e.g. R too short for walk-forward folds) leaves its inputs
  None ⇒ the criterion is `insufficient` (a fail), with the reason in `notes`.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from trdl.config import EngineConfig, Settings
from trdl.engine.portfolio import TradeRecord
from trdl.eval import metrics as em
from trdl.eval import stats as st
from trdl.eval.baselines import BaselineReport, period_key, run_baselines
from trdl.eval.ensemble import (
    EnsembleEvaluator,
    Fold,
    c7_oos_consistency,
    c8_members,
    ensemble_baselines,
    ensemble_verdict,
    is_ensemble_file,
    member_stability,
    oos_folds,
    yearly_folds,
)
from trdl.eval.factors import FactorResult, attribution
from trdl.eval.metrics import read_equity_csv
from trdl.eval.regimes import (
    BenchmarkStore,
    RegimeConfig,
    RegimeReport,
    label_sessions,
    load_benchmark,
    regime_report,
)
from trdl.eval.runner import RESEARCH, Evaluator, PeriodArg, RunOutcome
from trdl.eval.screen import find_screen
from trdl.eval.stability import StabilityResult, stability
from trdl.eval.trials import TrialStatus, external_hashes, trial_status
from trdl.eval.verdict import Evidence, MinuteEvidence, Verdict, VerdictCriteria, judge
from trdl.eval.walkforward import WFConfig, WFResult, walk_forward
from trdl.safeguards.periods import effective_periods
from trdl.safeguards.runlog import CodeVersion
from trdl.strategies import strategy_hash as strategy_hash_of

COMPONENTS = ("baselines", "wf", "anchored", "stability", "regimes")


@dataclasses.dataclass(frozen=True)
class FullConfig:
    params: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    seeds: int = 200
    workers: int = 1
    research: PeriodArg = RESEARCH
    wf: WFConfig = WFConfig()
    minute: bool = False
    skip: frozenset[str] = frozenset()
    criteria: VerdictCriteria = VerdictCriteria()
    regimes: RegimeConfig = RegimeConfig()
    ensemble_folds: tuple[Fold, ...] = yearly_folds()  # D-070 C7 (ensembles only)


@dataclasses.dataclass(frozen=True)
class PeriodRow:
    name: str
    start: dt.date
    end: dt.date
    sessions: int
    total_return: float | None
    cagr: float | None
    sharpe: float | None
    max_dd: float | None
    n_trades: int
    net_pnl: float


@dataclasses.dataclass(frozen=True)
class SuspectSplit:
    """D-044: metrics with and without `suspect_corporate_action` trades."""

    n_suspect: int
    pnl_suspect: float
    sharpe_ex: float | None
    cagr_ex: float | None
    n_trades_ex: int
    net_pnl_ex: float
    top10_share_ex: float | None


@dataclasses.dataclass(frozen=True)
class FullEval:
    eval_id: str
    rule_path: Path | None
    source: str
    canonical_full: str
    display_name: str
    strategy_hash: str
    rule_body_hash: str | None
    params: Mapping[str, Any]
    main: RunOutcome
    variants: Mapping[str, RunOutcome]
    periods: tuple[PeriodRow, ...]
    trials: TrialStatus
    dsr: float | None
    dsr_neff: float | None
    dsr_raw: float | None  # with the raw (sample) V[SR], informational (D-063)
    boot: st.BootstrapCI | None
    alpha: st.AlphaResult | None
    baselines: BaselineReport | None
    wf: WFResult | None
    wf_anchored: WFResult | None
    stability: StabilityResult | None
    regimes: RegimeReport | None
    minute: MinuteEvidence | None
    suspect: SuspectSplit
    evidence: Evidence
    verdict: Verdict
    cfg: EngineConfig
    notes: tuple[str, ...]
    timings: Mapping[str, float]
    screen: Mapping[str, Any] | None = None  # D-065 stage-1 screen record, if one exists
    ensemble: Mapping[str, Any] | None = None  # D-070 C7 folds / C8 member stability
    factors: FactorResult | None = None  # D-098, informational


def new_eval_id(now: dt.datetime | None = None) -> str:
    now = now or dt.datetime.now(dt.UTC)
    return f"ev-{now:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


# --------------------------------------------------------------------------- pure helpers


def slice_period(
    name: str,
    daily: pl.DataFrame,
    trades: Sequence[TradeRecord],
    initial_cash: float,
    start: dt.date,
    end: dt.date,
) -> PeriodRow:
    """Metrics of the sessions `start..end` of one run's daily frame (session, equity, ret)."""
    sess = daily.get_column("session").to_list()
    eq = daily.get_column("equity").to_list()
    idx = [i for i, d in enumerate(sess) if start <= d <= end]
    sel = [t for t in trades if start <= t.exit_session <= end]
    pnl = math.fsum(t.net_pnl for t in sel)
    if not idx:
        return PeriodRow(name, start, end, 0, None, None, None, None, len(sel), pnl)
    base = eq[idx[0] - 1] if idx[0] > 0 else initial_cash
    e = [eq[i] for i in idx]
    r = em.daily_returns(e, base)
    dd, _ = em.drawdown(e, base)
    return PeriodRow(
        name,
        sess[idx[0]],
        sess[idx[-1]],
        len(idx),
        em.total_return(e, base),
        em.cagr(e, base),
        em.sharpe(r),
        dd,
        len(sel),
        pnl,
    )


def suspect_split(
    daily: pl.DataFrame, trades: Sequence[TradeRecord], initial_cash: float
) -> SuspectSplit:
    """D-044 with/without view (module doc)."""
    sus = [t for t in trades if getattr(t, "suspect_corporate_action", False)]
    rest = [t for t in trades if not getattr(t, "suspect_corporate_action", False)]
    sess = daily.get_column("session").to_list()
    eq = np.asarray(daily.get_column("equity").to_list(), dtype=float)
    adj = eq.copy()
    for t in sus:
        adj[np.asarray([d >= t.exit_session for d in sess], dtype=bool)] -= t.net_pnl
    ex = adj.tolist()
    ts = em.trade_stats(rest)
    return SuspectSplit(
        n_suspect=len(sus),
        pnl_suspect=math.fsum(t.net_pnl for t in sus),
        sharpe_ex=em.sharpe(em.daily_returns(ex, initial_cash)) if ex else None,
        cagr_ex=em.cagr(ex, initial_cash) if ex else None,
        n_trades_ex=ts.n,
        net_pnl_ex=ts.net_pnl,
        top10_share_ex=ts.top10_share,
    )


def concentration(per_year: Sequence[em.YearRow]) -> tuple[float | None, float | None]:
    """(max calendar-year share of net P&L, fraction of years with positive net P&L)."""
    if not per_year:
        return None, None
    shares = [y.pnl_share for y in per_year]
    mx = None if any(s is None for s in shares) else max(s for s in shares if s is not None)
    pos = sum(1 for y in per_year if y.net_pnl > 0) / len(per_year)
    return mx, pos


def alpha_vs(daily: pl.DataFrame, bench: pl.DataFrame) -> st.AlphaResult | None:
    """NW alpha of the run's daily returns on the benchmark's (sessions with both)."""
    j = daily.select("session", "ret").join(
        bench.select("session", pl.col("ret").alias("b")), on="session", how="inner"
    )
    j = j.drop_nulls()
    if j.height < 3:
        return None
    return st.alpha_newey_west(j.get_column("ret").to_numpy(), j.get_column("b").to_numpy())


def _f(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


# --------------------------------------------------------------------------- minute (D-059)


def run_minute(ev: Evaluator, params: Mapping[str, Any], period: PeriodArg) -> RunOutcome:
    """The rule with the minute fill model on `period` (logged as a `variant`)."""
    return ev.run(params, period, run_kind="variant", minute=True)


# --------------------------------------------------------------------------- driver


def run_full(
    rule: str | Path,
    settings: Settings,
    config: FullConfig = FullConfig(),
    *,
    cfg: EngineConfig | None = None,
    eval_id: str | None = None,
    code_version: Callable[[], CodeVersion] | None = None,
    progress: Callable[[str], None] | None = None,
) -> FullEval:
    """Run every component on R and judge it (module doc)."""
    say = progress or (lambda _m: None)
    eval_id = eval_id or new_eval_id()
    timings: dict[str, float] = {}
    notes: list[str] = []
    # ensemble runner: a registered `.trdl-ens` (C7/C8 N/A, no WF/stability)
    ens = is_ensemble_file(rule)
    ev: Any = (EnsembleEvaluator if ens else Evaluator)(
        rule, settings, cfg, eval_id=eval_id, code_version=code_version
    )
    params = dict(config.params)
    spec = ev.resolve(config.research)  # HoldoutError before any read
    r_end = min(spec.end, ev._store(ev.cfg).latest_session())
    research: PeriodArg = (spec.start, r_end)
    init = float(ev.cfg.initial_cash)
    strategy = ev.load(params)

    def timed(name: str, fn: Callable[[], Any]) -> Any:
        say(f"{name} …")
        t0 = time.perf_counter()
        try:
            return fn()
        finally:
            timings[name] = time.perf_counter() - t0
            say(f"{name} done in {timings[name]:.0f}s")

    shash = ev.strategy_hash() if ens else strategy_hash_of(strategy, ev.cfg)
    screen = find_screen(ev.runlog, shash)
    if screen is not None:
        say(f"stage-1 screen {screen['screen_id']}: {screen['one_line']} (reused: dev "
            "results shown in the report; the evaluator cache it warmed is reused)")  # fmt: skip
    else:
        notes.append("no stage-1 screen record for this strategy hash (D-065: `trdl eval "
                     "screen` first)")  # fmt: skip
    main, variants = timed("main+variants", lambda: ev.evaluate(params, research))
    m = main.metrics

    periods, _ = effective_periods(ev.override_reason)
    rows = []
    for name in ("dev", "val"):
        lo, hi = periods[name]
        hi = hi or r_end
        lo, hi = max(lo, spec.start), min(hi, r_end)
        rows.append(slice_period(name, main.daily, main.trades, init, lo, hi))
    rows.append(slice_period("R", main.daily, main.trades, init, spec.start, r_end))
    val = rows[1]

    pkey = period_key(spec.start, r_end)
    boot = None
    if main.daily.height >= 2:
        boot = st.bootstrap_ci(main.returns.to_numpy(), st.bootstrap_seed(main.strategy_hash, pkey))

    bench, breaks = timed(
        "benchmark",
        lambda: load_benchmark(
            BenchmarkStore(settings, config.regimes.benchmark, code_version=code_version),
            spec.start,
            r_end,
            config.regimes,
        ),
    )
    alpha = alpha_vs(main.daily, bench)
    if alpha is None:
        notes.append("alpha: fewer than 3 sessions with benchmark returns")

    base = None
    if "baselines" not in config.skip:
        base = timed(
            "baselines",
            lambda: (
                ensemble_baselines(ev, main, seeds=config.seeds)
                if ens
                else run_baselines(ev, params, research, main=main, seeds=config.seeds)
            ),
        )

    def wf_run(mode: str) -> WFResult | None:
        try:
            return walk_forward(
                ev, dataclasses.replace(config.wf, mode=mode, research=research),
                workers=config.workers,
            )  # fmt: skip
        except ValueError as e:
            notes.append(f"walk-forward {mode}: {e}")
            return None

    skip = config.skip
    ens_info: dict[str, Any] | None = None
    ens_c: list[Any] = []
    if ens:  # no grid → no IS selection / own stability surface; D-070 C7/C8 instead
        skip = skip | {"wf", "anchored", "stability"}
        folds = oos_folds(main.daily, init, config.ensemble_folds)
        ens_c.append(c7_oos_consistency(folds, config.criteria.c7_min_positive_folds))
        ms = timed("member_stability", lambda: member_stability(
            ev, (spec.start, r_end), workers=config.workers, say=say))  # fmt: skip
        ens_c.append(c8_members(ms))
        swept = [m for m in ms if m.source == "swept"]
        names = ", ".join(f.name for f in folds)
        notes.append(f"ensemble (D-070): C7 = OOS consistency over folds {names}; "
                     "C8 = members' own stability")  # fmt: skip
        if swept:
            notes.append("ensemble C8: member stability SWEPT in this evaluation (counted sweep "
                         "trials): " + ", ".join(f"{m.id} ({len(m.run_ids)} runs)"
                                                 for m in swept))  # fmt: skip
        ens_info = {
            "folds": [dataclasses.asdict(f) for f in folds],
            "members_stability": [dataclasses.asdict(m) for m in ms],
        }
    wf = timed("walkforward_rolling", lambda: wf_run("rolling")) if "wf" not in skip else None
    wfa = (
        timed("walkforward_anchored", lambda: wf_run("anchored"))
        if "anchored" not in skip
        else None
    )
    stab = (
        timed(
            "stability",
            lambda: stability(ev, params, period=research, centre=main, workers=config.workers),
        )
        if "stability" not in skip
        else None
    )
    reg = None
    if "regimes" not in config.skip:
        series = em.equity_series(read_equity_csv(main.run_dir / "equity.csv"))
        labels = label_sessions(series.sessions, bench, config.regimes)
        reg = regime_report(series, init, labels, m.per_year, breaks=breaks, cfg=config.regimes)

    minute = None
    if config.minute:
        mo = timed("minute", lambda: run_minute(ev, params, research))
        lo, hi = periods["val"]
        mval = slice_period("val", mo.daily, mo.trades, init, max(lo, spec.start),
                            min(hi or r_end, r_end))  # fmt: skip
        minute = MinuteEvidence(mo.metrics.sharpe, mo.metrics.cagr, mval.sharpe,
                                len(mo.trades), mo.run_id)  # fmt: skip

    # Trials last: this evaluation's sweeps / WF summaries are counted (D-023/D-037).
    paths_runs = ev.runlog.path.parent
    t_sessions = max(main.daily.height, 2)
    trials = trial_status(ev.runlog.list_runs(), paths_runs, spec.start, r_end, t_sessions,
                          external_hashes(paths_runs))  # fmt: skip
    dsr = dsr_neff = dsr_raw = None
    if m.sharpe_daily is not None and m.skew is not None and m.kurt is not None:
        try:
            # verdict: robust V[SR] (D-063); all SRs per-session, T = sessions of R
            dsr = st.dsr(m.sharpe_daily, m.T, m.skew, m.kurt, max(trials.n_raw, 1), trials.var_sr)
            dsr_raw = st.dsr(m.sharpe_daily, m.T, m.skew, m.kurt, max(trials.n_raw, 1),
                             trials.var_sr_raw)  # fmt: skip
            if trials.n_eff.value is not None:
                dsr_neff = st.dsr(m.sharpe_daily, m.T, m.skew, m.kurt,
                                  max(trials.n_eff.value, 1.0), trials.var_sr)  # fmt: skip
        except ValueError as e:
            notes.append(f"DSR: {e}")

    max_year, pos_years = concentration(m.per_year)
    dists = base.distributions if base is not None else {}
    rs, rt = dists.get("random_select"), dists.get("random_timing")
    ev_ = Evidence(
        n_trades_r=len(main.trades),
        n_trades_val=val.n_trades,
        sharpe_r=_f(m.sharpe),
        cagr_r=_f(m.cagr),
        sharpe_val=_f(val.sharpe),
        dsr=dsr,
        n_trials_raw=trials.n_raw,
        boot_sharpe_lo=_f(boot.sharpe[0]) if boot else None,
        random_select_pct=rs.sharpe_pct if rs else None,
        random_select_k=rs.k if rs else None,
        random_timing_pct=rt.sharpe_pct if rt else None,
        random_timing_k=rt.k if rt else None,
        alpha_ann=_f(alpha.alpha_ann) if alpha else None,
        t_alpha=_f(alpha.t_alpha) if alpha else None,
        wf_sharpe=_f(wf.wf_sharpe) if wf else None,
        wf_efficiency=_f(wf.wf_efficiency) if wf else None,
        wf_positive_folds=wf.positive_folds if wf else None,
        wf_n_folds=len(wf.folds) if wf else None,
        stability_applicable=stab.applicable if stab else None,
        stability_fragile=stab.fragile if stab and stab.applicable else None,
        stability_reasons=tuple(stab.assessment.reasons) if stab else (),
        sharpe_2x=_f(m.cost_2x.sharpe) if m.cost_2x else None,
        cagr_2x=_f(m.cost_2x.cagr) if m.cost_2x else None,
        sharpe_delist=_f(m.delist_sens.sharpe),
        max_year_share=max_year,
        top10_share=m.trades.top10_share,
        positive_year_frac=pos_years,
        net_pnl=m.trades.net_pnl,
        regime_warnings=tuple(reg.warnings) if reg else (),
        minute=minute,
    )
    verdict = judge(ev_, config.criteria)
    if ens:
        verdict = ensemble_verdict(verdict, *ens_c)
    return FullEval(
        eval_id=eval_id,
        rule_path=ev.rule_path,
        source=ev.source,
        canonical_full=strategy.canonical_full,
        display_name=strategy.display_name,
        strategy_hash=main.strategy_hash,
        rule_body_hash=strategy.rule_body_hash,
        params=params,
        main=main,
        variants=variants,
        periods=tuple(rows),
        trials=trials,
        dsr=dsr,
        dsr_neff=dsr_neff,
        dsr_raw=dsr_raw,
        boot=boot,
        alpha=alpha,
        baselines=base,
        wf=wf,
        wf_anchored=wfa,
        stability=stab,
        regimes=reg,
        minute=minute,
        suspect=suspect_split(main.daily, main.trades, init),
        evidence=ev_,
        verdict=verdict,
        cfg=ev.cfg,
        notes=tuple(notes),
        timings=timings,
        screen=screen,
        ensemble=ens_info,
        factors=attribution(settings, main.daily),
    )


__all__ = [
    "COMPONENTS",
    "FullConfig",
    "FullEval",
    "PeriodRow",
    "SuspectSplit",
    "alpha_vs",
    "concentration",
    "new_eval_id",
    "read_equity_csv",
    "run_full",
    "run_minute",
    "slice_period",
    "suspect_split",
]
