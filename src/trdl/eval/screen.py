"""Stage-1 screen of the D-065 strategy-search funnel (`trdl eval screen FILE`).

A registered ensemble file (`.trdl-ens`) is screened the same way through
`eval.ensemble.EnsembleEvaluator`: one counted ensemble `backtest`, its `component` sleeves,
and baselines combined from the members' random seeds.

A cheap first look on the **development period only**: one strategy backtest (`run_kind =
backtest`, so the rule counts as a trial — D-065: every screened rule does), its 2× cost
variant, the random-entry baselines (`random_select` + `random_timing`, K seeds each via the
fast simulator, logged as `baseline`) and the SPY benchmark returns (read, not logged). PASS
iff every **pre-registered** criterion of specs/STRATEGY_SEARCH.md §4.2 passes (D-074: the
tool implements exactly S1–S6; nothing else decides):

| id | criterion | threshold (`ScreenCriteria`) |
|---|---|---|
| S1 | sample size | ≥ 60 round trips in dev (rebalance rules: entries) |
| S2 | performance | net Sharpe(dev) ≥ 0.5 |
| S3 | alpha | Newey-West (10 lags) alpha t vs SPY daily returns ≥ 1.5 (dev) |
| S4 | costs ×2 | Sharpe(dev) > 0 at 2× costs |
| S5 | random entries | `random_select` Sharpe percentile ≥ 90 % (≥ 50 seeds) |
| S6 | concentration | no calendar year > 60 % of book P&L (equity, D-079); net P&L ≤ 0 fails |

`random_timing` and the CAGRs are reported for information only. A screen Sharpe > 2.5 sets
`leak_protocol` in the record (§4.2: stop and run the leak protocol) — a flag, not a criterion.

A screen PASS is NOT evidence of an edge: it only selects rules for the full research
evaluation (`trdl eval full`, criteria C1..C13 on dev+val). The thresholds live only in the
frozen `ScreenCriteria` (serialised into the record).

Invariants.

* Development period only; validation and holdout are never read (the evaluator refuses the
  holdout before any read).
* Record `data/evals/<screen_id>/screen.json` (canonical JSON) + `screen.md`. `find_screen`
  returns the newest record for a strategy hash whose main run is still in the run log with
  the same `results_hash` and whose `criteria` equal the current `ScreenCriteria` (a record
  that does not match the log, or was judged under other thresholds — e.g. the pre-D-074
  tool criteria — is ignored: its verdict is not the pre-registered one).
* Fail-fast (`fail_fast=True`, D-081): the benchmark runs before the baselines and S1–S4/S6
  are judged first; if any of them is not a PASS, the baselines (the slow step) are skipped,
  S5 is reported as `not_run` ("not run (fail-fast: S<x> failed)") and the verdict is FAIL —
  as it would be with the baselines (all six must pass). A verdict can only go FAIL → FAIL;
  a fail-fast PASS is impossible (`ScreenResult` refuses it). The record then carries
  `baselines_skipped: true`, `fail_fast_failed`, `baseline_run_ids: []` and `spy: null`.
  Otherwise the screen is judged exactly as without fail-fast. Without fail-fast, records are
  byte-identical to before.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import secrets
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import EngineConfig, Settings
from trdl.eval.verdict import FAIL, INSUFFICIENT, PASS, CriterionResult, fmt
from trdl.hashing import canonical_json, sha256_bytes
from trdl.safeguards.runlog import CodeVersion, RunLog

SCREEN_FILE = "screen.json"
SCREEN_PREFIX = "sc-"
SCREEN_PASS, SCREEN_FAIL = "PASS", "FAIL"
NOT_RUN = "not_run"  # S5 status when fail-fast skipped the baselines (never a pass)
NON_BASELINE = ("S1", "S2", "S3", "S4", "S6")  # criteria judged without the baselines


@dataclasses.dataclass(frozen=True)
class ScreenCriteria:
    """Stage-1 thresholds — exactly STRATEGY_SEARCH.md §4.2 S1–S6 (pre-registered, D-065;
    D-074: a tool/pre-registration mismatch is a bug)."""

    s1_min_trades: int = 60  # ≥ dev round trips (rebalance rules: entries)
    s2_min_sharpe: float = 0.5  # ≥ net Sharpe(dev)
    s3_min_alpha_t: float = 1.5  # ≥ Newey-West alpha t vs SPY (10 lags, dev)
    s4_min_sharpe_2x: float = 0.0  # > Sharpe(dev) at 2× costs
    s5_min_percentile: float = 0.90  # ≥ random_select Sharpe percentile
    s5_min_seeds: int = 50  # "50 quick seeds"
    s6_max_year_share: float = 0.60  # no calendar year (by exit year) > this share of net P&L
    leak_sharpe: float = 2.5  # screen Sharpe > this ⇒ leak protocol (a flag, not a criterion)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ScreenEvidence:
    """Inputs of S1–S6. `random_timing_*` and the CAGRs are reported, never judged (they are
    not in the pre-registration). `net_pnl` = Σ trade net P&L; `max_year_share` = the largest
    calendar-year (exit year) share of it, None when `net_pnl` ≤ 0 (S6 then fails)."""

    n_trades: int | None
    sharpe: float | None
    cagr: float | None
    alpha_t: float | None
    alpha_ann: float | None
    beta: float | None
    sharpe_2x: float | None
    cagr_2x: float | None
    random_select_pct: float | None
    random_select_k: int | None
    random_timing_pct: float | None
    random_timing_k: int | None
    net_pnl: float | None
    max_year: int | None
    max_year_share: float | None


def year_concentration(
    trades: Iterable[tuple[dt.date, float]],
) -> tuple[float, int | None, float | None]:
    """(net P&L, year with the largest share, that share) over `(exit_session, net_pnl)`
    pairs, bucketed by exit year. The share is None when net P&L ≤ 0 (no meaningful share)."""
    by: dict[int, list[float]] = {}
    for exit_session, pnl in trades:
        by.setdefault(exit_session.year, []).append(float(pnl))
    sums = {y: math.fsum(v) for y, v in by.items()}
    total = math.fsum(sums.values())
    if total <= 0 or not sums:
        return total, None, None
    year = max(sums, key=lambda y: (sums[y], -y))
    return total, year, sums[year] / total


def book_pnl(daily: pl.DataFrame) -> list[tuple[dt.date, float]]:
    """D-079 (M-3): per-session book P&L `(session, Δequity)` from a run's `daily` (session,
    equity, ret) — hedge P&L, borrow, costs and ensemble transfer costs included, unlike
    trade P&L. The first session's P&L is vs the equity before it, `equity/(1 + ret)`."""
    if daily.height == 0:
        return []
    sess = daily.get_column("session").to_list()
    eq = [float(x) for x in daily.get_column("equity").to_list()]
    r0 = float(daily.get_column("ret")[0])
    prev = eq[0] / (1.0 + r0) if math.isfinite(r0) and r0 != -1.0 else eq[0]
    out = []
    for d, e in zip(sess, eq, strict=True):
        out.append((d, e - prev))
        prev = e
    return out


def _fin(x: float | int | None) -> bool:
    return x is not None and math.isfinite(x)


def _st(*conds: bool | None) -> str:
    if any(c is None for c in conds):
        return INSUFFICIENT
    return PASS if all(conds) else FAIL


def _pct(x: float | None) -> str:
    return "n/a" if not _fin(x) else f"{100 * x:.1f}%"  # type: ignore[operator]


def judge_screen(
    e: ScreenEvidence, c: ScreenCriteria = ScreenCriteria()
) -> tuple[str, tuple[CriterionResult, ...]]:
    """(`PASS` | `FAIL`, S1..S6); `insufficient` (missing input / too few seeds) fails."""

    def ge(x: float | int | None, t: float) -> bool | None:
        return x >= t if _fin(x) else None  # type: ignore[operator]

    def gt(x: float | int | None, t: float) -> bool | None:
        return x > t if _fin(x) else None  # type: ignore[operator]

    s5 = _st(ge(e.random_select_pct, c.s5_min_percentile))
    if s5 != FAIL and (e.random_select_k or 0) < c.s5_min_seeds:
        s5 = INSUFFICIENT
    if e.net_pnl is None:
        s6, s6v = INSUFFICIENT, "n/a"
    elif e.net_pnl <= 0 or not _fin(e.max_year_share):
        s6, s6v = FAIL, f"net P&L {e.net_pnl:,.0f} ≤ 0 (no share)"
    else:
        s6 = PASS if e.max_year_share <= c.s6_max_year_share else FAIL  # type: ignore[operator]
        s6v = f"{e.max_year}: {_pct(e.max_year_share)} of net P&L {e.net_pnl:,.0f}"
    res = (
        CriterionResult(
            "S1", "sample size (dev)", _st(ge(e.n_trades, c.s1_min_trades)),
            f"{fmt(e.n_trades)} round trips", f"≥ {c.s1_min_trades}",
        ),
        CriterionResult(
            "S2", "performance (dev, net)", _st(ge(e.sharpe, c.s2_min_sharpe)),
            f"Sharpe {fmt(e.sharpe, 2)} (CAGR {_pct(e.cagr)})", f"Sharpe ≥ {c.s2_min_sharpe}",
        ),
        CriterionResult(
            "S3", "NW alpha vs SPY (dev)", _st(ge(e.alpha_t, c.s3_min_alpha_t)),
            f"t {fmt(e.alpha_t, 2)} (alpha {_pct(e.alpha_ann)}/yr, beta {fmt(e.beta, 2)})",
            f"t ≥ {c.s3_min_alpha_t}",
        ),
        CriterionResult(
            "S4", "costs ×2 (dev)", _st(gt(e.sharpe_2x, c.s4_min_sharpe_2x)),
            f"Sharpe {fmt(e.sharpe_2x, 2)} (CAGR {_pct(e.cagr_2x)})",
            f"Sharpe > {c.s4_min_sharpe_2x:g}",
        ),
        CriterionResult(
            "S5", "random_select (dev)", s5,
            f"{_pct(e.random_select_pct)} (K={fmt(e.random_select_k)}); random_timing "
            f"{_pct(e.random_timing_pct)} (info)",
            f"percentile ≥ {c.s5_min_percentile:.0%}, ≥ {c.s5_min_seeds} seeds",
        ),
        CriterionResult(
            "S6", "single-year concentration (dev)", s6, s6v,
            f"no calendar year > {c.s6_max_year_share:.0%} of net P&L",
        ),
    )  # fmt: skip
    return (SCREEN_PASS if all(r.status == PASS for r in res) else SCREEN_FAIL), res


def leak_flag(e: ScreenEvidence, c: ScreenCriteria = ScreenCriteria()) -> bool:
    """§4.2: a screen Sharpe > 2.5 ⇒ stop and run the leak protocol."""
    return _fin(e.sharpe) and e.sharpe > c.leak_sharpe  # type: ignore[operator]


def screen_evidence(
    *,
    daily: pl.DataFrame,
    bench: pl.DataFrame | None,
    trades: Iterable[tuple[dt.date, float]],
    sharpe: float | None,
    cagr: float | None,
    sharpe_2x: float | None,
    cagr_2x: float | None,
    random_select: tuple[float | None, int | None] = (None, None),
    random_timing: tuple[float | None, int | None] = (None, None),
) -> ScreenEvidence:
    """Evidence from a run's `daily` (session, equity, ret), the benchmark's (session, ret),
    and its trades as `(exit_session, net_pnl)` — the same inputs whether from a live run or a
    run directory's `equity.csv` / `trades.csv`. Trades give S1's count only; S6 uses the
    calendar-year book P&L of the equity curve (D-079, `book_pnl`)."""
    from trdl.eval.full import alpha_vs

    tr = list(trades)
    alpha = alpha_vs(daily, bench) if bench is not None else None
    net, year, share = year_concentration(book_pnl(daily))
    return ScreenEvidence(
        n_trades=len(tr),
        sharpe=sharpe,
        cagr=cagr,
        alpha_t=alpha.t_alpha if alpha else None,
        alpha_ann=alpha.alpha_ann if alpha else None,
        beta=alpha.beta if alpha else None,
        sharpe_2x=sharpe_2x,
        cagr_2x=cagr_2x,
        random_select_pct=random_select[0],
        random_select_k=random_select[1],
        random_timing_pct=random_timing[0],
        random_timing_k=random_timing[1],
        net_pnl=net,
        max_year=year,
        max_year_share=share,
    )


@dataclasses.dataclass(frozen=True)
class ScreenResult:
    screen_id: str
    display_name: str
    strategy_hash: str
    rule_body_hash: str | None
    params: Mapping[str, Any]
    main: Any  # RunOutcome (dev backtest, a counted trial)
    cost2: Any  # RunOutcome (variant)
    baselines: Any  # BaselineReport; None iff fail-fast skipped it (the verdict is then FAIL)
    evidence: ScreenEvidence
    verdict: str
    results: tuple[CriterionResult, ...]
    criteria: ScreenCriteria
    timings: Mapping[str, float]
    factors: Any = None  # eval.factors.FactorResult (D-098), informational

    def __post_init__(self) -> None:
        if self.baselines is None and self.verdict != SCREEN_FAIL:
            raise ValueError("a fail-fast screen (baselines skipped) can only FAIL")

    @property
    def baselines_skipped(self) -> bool:
        return self.baselines is None

    def fail_fast_failed(self) -> list[str]:
        return [r.id for r in self.results if r.id in NON_BASELINE and r.status != PASS]

    def one_line(self) -> str:
        if self.baselines_skipped:
            return f"FAIL: {', '.join(self.fail_fast_failed())} (S5 not run: fail-fast)"
        bad = [r.id for r in self.results if r.status != PASS]
        return SCREEN_PASS if self.verdict == SCREEN_PASS else f"FAIL: {', '.join(bad)}"

    def record(self) -> dict[str, Any]:
        from trdl.eval.report import plain

        m = self.main.metrics
        skipped = self.baselines_skipped
        rec: dict[str, Any] = {
            "screen_id": self.screen_id,
            "kind": "screen",
            "display_name": self.display_name,
            "strategy_hash": self.strategy_hash,
            "rule_body_hash": self.rule_body_hash,
            "params": dict(self.params),
            "period": {
                "name": self.main.period.name,
                "start": self.main.period.start,
                "end": self.main.period.end,
            },
            "verdict": self.verdict,
            "one_line": self.one_line(),
            "leak_protocol": leak_flag(self.evidence, self.criteria),
            "criteria": self.criteria.to_dict(),
            "results": [dataclasses.asdict(r) for r in self.results],
            "evidence": self.evidence,
            "main_run_id": self.main.run_id,
            "main_results_hash": self.main.results_hash,
            "cost2_run_id": self.cost2.run_id,
            "baseline_run_ids": [] if skipped else list(self.baselines.run_ids),
            "metrics": {
                "sharpe": m.sharpe,
                "cagr": m.cagr,
                "total_return": m.total_return,
                "max_dd": m.max_dd,
                "n_trades": m.trades.n,
                "win_rate": m.trades.win_rate,
                "expectancy": m.trades.expectancy,
                "exposure_gross": m.exposure_gross,
                "turnover_ann": m.turnover_ann,
            },
            "spy": None if skipped else self.baselines.summary()["spy"],
            "timings_s": dict(self.timings),
        }
        if self.factors is not None:
            rec["factors"] = self.factors
        if skipped:  # keys only on skipped records: default records stay byte-identical
            rec["baselines_skipped"] = True
            rec["fail_fast_failed"] = self.fail_fast_failed()
        return plain(rec)

    def markdown(self) -> str:
        r = self.record()
        m = r["metrics"]
        spy = (
            f"SPY buy & hold total return {_pct(r['spy']['total_return'])}"
            if r["spy"] is not None
            else "SPY buy & hold n/a (baselines skipped)"
        )
        lines = [
            f"# Screen {self.screen_id} — {self.display_name}",
            "",
            f"**Screen: {self.one_line()}** (stage 1 of the D-065 funnel; a PASS only "
            "selects the rule for `trdl eval full`, it is not evidence of an edge)",
            "",
            f"- strategy_hash `{self.strategy_hash}`; params "
            f"{canonical_json(dict(self.params)) if self.params else '(defaults)'}",
            f"- dev = {r['period']['start']}..{r['period']['end']}; main run "
            f"`{self.main.run_id}` (counted trial); 2× costs run `{self.cost2.run_id}`",
            f"- Sharpe {fmt(m['sharpe'], 2)}, CAGR {_pct(m['cagr'])}, total return "
            f"{_pct(m['total_return'])}, max DD {_pct(m['max_dd'])}, trades {m['n_trades']}, "
            f"win rate {_pct(m['win_rate'])}, exposure {_pct(m['exposure_gross'])}; {spy}",
            *([f"- {self.factors.line()}"] if self.factors is not None else []),
            "",
            "| id | criterion | status | value | threshold |",
            "|---|---|---|---|---|",
        ]
        for x in self.results:
            lines.append(f"| {x.id} | {x.name} | {x.status} | {x.value} | {x.threshold} |")
        if self.baselines_skipped:
            lines += [
                "",
                f"**Fail-fast: baselines skipped** ({', '.join(r['fail_fast_failed'])} failed, so "
                "the verdict is FAIL whatever S5 says; S5 was not run).",
            ]
        if r["leak_protocol"]:
            lines += [
                "",
                f"**Sharpe > {self.criteria.leak_sharpe}: stop and run the leak "
                "protocol (STRATEGY_SEARCH.md §4.2) before anything else.**",
            ]
        t = ", ".join(f"{k} {v:.0f}s" for k, v in self.timings.items())
        return "\n".join([*lines, "", f"Timings: {t}", ""])


def _benchmark(
    settings: Settings, main: Any, code_version: Callable[[], CodeVersion] | None
) -> tuple[pl.DataFrame, int]:
    """SPY daily returns on the main run's period (the loader `eval full` uses for C-alpha)."""
    from trdl.eval.regimes import BenchmarkStore, RegimeConfig, load_benchmark

    rc = RegimeConfig()
    store = BenchmarkStore(settings, rc.benchmark, code_version=code_version)
    return load_benchmark(store, main.period.start, main.period.end, rc)


def new_screen_id(now: dt.datetime | None = None) -> str:
    now = now or dt.datetime.now(dt.UTC)
    return f"{SCREEN_PREFIX}{now:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


def run_screen(
    rule: str | Path,
    settings: Settings,
    params: Mapping[str, Any] | None = None,
    *,
    seeds: int = 200,
    criteria: ScreenCriteria = ScreenCriteria(),
    cfg: EngineConfig | None = None,
    screen_id: str | None = None,
    code_version: Callable[[], CodeVersion] | None = None,
    runlog: RunLog | None = None,
    progress: Callable[[str], None] | None = None,
    fail_fast: bool = False,
) -> ScreenResult:
    """Screen one rule/param point on the development period (module doc). `fail_fast`: skip
    the baselines when S1–S4/S6 already fail (the verdict is FAIL either way; D-081)."""
    from trdl.eval.baselines import run_baselines
    from trdl.eval.ensemble import EnsembleEvaluator, ensemble_baselines, is_ensemble_file
    from trdl.eval.factors import attribution
    from trdl.eval.runner import VARIANTS, Evaluator

    say = progress or (lambda _m: None)
    screen_id = screen_id or new_screen_id()
    ens = is_ensemble_file(rule)  # ensemble runner: a registered `.trdl-ens` = one trial
    ev: Any = (EnsembleEvaluator if ens else Evaluator)(
        rule, settings, cfg, eval_id=screen_id, runlog=runlog, code_version=code_version
    )
    params = dict(params or {})
    timings: dict[str, float] = {}

    def timed(name: str, fn: Callable[[], Any]) -> Any:
        say(f"{name} …")
        t0 = time.perf_counter()
        out = fn()
        timings[name] = time.perf_counter() - t0
        return out

    main = timed("dev backtest", lambda: ev.run(params, "dev"))
    cost2 = timed(
        "dev 2x costs",
        lambda: ev.run(params, main.period, run_kind="variant", variant=VARIANTS["cost2"]),
    )

    def baselines() -> Any:
        return timed(
            "baselines",
            lambda: (
                ensemble_baselines(ev, main, seeds=seeds)
                if ens
                else run_baselines(ev, params, main.period, main=main, seeds=seeds)
            ),
        )

    def benchmark() -> pl.DataFrame:
        return timed("benchmark", lambda: _benchmark(settings, main, code_version))[0]

    m = main.metrics

    def evidence(base: Any) -> ScreenEvidence:
        rs = base.distributions.get("random_select") if base is not None else None
        rt = base.distributions.get("random_timing") if base is not None else None
        return screen_evidence(
            daily=main.daily,
            bench=bench,
            trades=[(t.exit_session, t.net_pnl) for t in main.trades],
            sharpe=m.sharpe,
            cagr=m.cagr,
            sharpe_2x=cost2.metrics.sharpe,
            cagr_2x=cost2.metrics.cagr,
            random_select=(rs.sharpe_pct, rs.k) if rs else (None, None),
            random_timing=(rt.sharpe_pct, rt.k) if rt else (None, None),
        )

    base: Any = None
    if fail_fast:
        bench = benchmark()
        e = evidence(None)
        _, pre = judge_screen(e, criteria)
        failed = [r.id for r in pre if r.id in NON_BASELINE and r.status != PASS]
        if failed:
            say(f"fail-fast: {', '.join(failed)} failed; baselines skipped")
            note = f"not run (fail-fast: {', '.join(failed)} failed)"
            results = tuple(
                dataclasses.replace(r, status=NOT_RUN, value=note) if r.id == "S5" else r
                for r in pre
            )
            verdict = SCREEN_FAIL
        else:
            base = baselines()
            e = evidence(base)
            verdict, results = judge_screen(e, criteria)
    else:
        base = baselines()
        bench = benchmark()
        e = evidence(base)
        verdict, results = judge_screen(e, criteria)
    strategy = ev.load(params)
    return ScreenResult(
        screen_id=screen_id,
        display_name=strategy.display_name,
        strategy_hash=main.strategy_hash,
        rule_body_hash=getattr(strategy, "rule_body_hash", None),
        params=params,
        main=main,
        cost2=cost2,
        baselines=base,
        evidence=e,
        verdict=verdict,
        results=results,
        criteria=criteria,
        timings=timings,
        factors=attribution(settings, main.daily),
    )


def evals_dir(runlog: RunLog) -> Path:
    return runlog.path.parent.parent / "evals"


def write_screen(res: ScreenResult, runlog: RunLog, settings: Settings) -> tuple[Path, str]:
    """`data/evals/<screen_id>/{screen.json,screen.md}`; returns (dir, sha256 of screen.json)."""
    out = settings.ensure_writable(evals_dir(runlog) / res.screen_id)
    out.mkdir(parents=True, exist_ok=False)
    data = canonical_json(res.record()).encode()
    (out / SCREEN_FILE).write_bytes(data)
    (out / "screen.md").write_text(res.markdown(), encoding="utf-8")
    return out, sha256_bytes(data)


def find_screen(runlog: RunLog, strategy_hash: str) -> dict[str, Any] | None:
    """Newest screen record of `strategy_hash` whose main run row is in the run log with the
    recorded `results_hash` (module doc); `None` if there is none."""
    root = evals_dir(runlog)
    if not root.is_dir():
        return None
    found: list[dict[str, Any]] = []
    for p in sorted(root.glob(f"{SCREEN_PREFIX}*/{SCREEN_FILE}")):
        try:
            rec = json.loads(p.read_bytes())
        except ValueError:
            continue
        if rec.get("strategy_hash") != strategy_hash:
            continue
        row = runlog.get_run(str(rec.get("main_run_id")))
        if row is None or row.results_hash != rec.get("main_results_hash"):
            continue
        if row.strategy_hash != strategy_hash or row.status != "ok":
            continue
        if rec.get("criteria") != ScreenCriteria().to_dict():
            continue
        found.append(rec)
    return max(found, key=lambda r: r["screen_id"]) if found else None


__all__ = [
    "NOT_RUN",
    "SCREEN_FAIL",
    "SCREEN_PASS",
    "ScreenCriteria",
    "ScreenEvidence",
    "ScreenResult",
    "find_screen",
    "judge_screen",
    "leak_flag",
    "new_screen_id",
    "run_screen",
    "screen_evidence",
    "write_screen",
    "year_concentration",
    "book_pnl",
]
