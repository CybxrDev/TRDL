"""Stage-1 screen of the D-065 strategy-search funnel (`trdl eval screen FILE`).

A registered ensemble file (`.trdl-ens`) is screened the same way through
`eval.ensemble.EnsembleEvaluator`: one counted ensemble `backtest`, its `component` sleeves,
and baselines combined from the members' random seeds.

A cheap first look on the **development period only**: one strategy backtest (`run_kind =
backtest`, so the rule counts as a trial — D-065: every screened rule does), its 2× cost
variant, and the random-entry baselines (`random_select` + `random_timing`, K seeds each via
the fast simulator, logged as `baseline`). PASS iff every screen criterion passes:

| id | criterion | threshold (`ScreenCriteria`) |
|---|---|---|
| S1 | sample size | ≥ 100 round trips in dev |
| S2 | performance | Sharpe(dev, net of default costs) > 0.3 |
| S3 | random entries | Sharpe pct ≥ 90 % vs random_select AND random_timing (≥ 200 seeds each) |
| S4 | costs ×2 | Sharpe(dev) > 0 and CAGR(dev) > 0 at 2× costs |

A screen PASS is NOT evidence of an edge: it only selects rules for the full research
evaluation (`trdl eval full`, criteria C1..C13 on dev+val). The thresholds are looser than
C2/C5 on purpose and live only in the frozen `ScreenCriteria` (serialised into the record).

Invariants.

* Development period only; validation and holdout are never read (the evaluator refuses the
  holdout before any read).
* Record `data/evals/<screen_id>/screen.json` (canonical JSON) + `screen.md`. `find_screen`
  returns the newest record for a strategy hash whose main run is still in the run log with
  the same `results_hash` (a record that does not match the log is ignored).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import secrets
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from trdl.config import EngineConfig, Settings
from trdl.eval.verdict import FAIL, INSUFFICIENT, PASS, CriterionResult, fmt
from trdl.hashing import canonical_json, sha256_bytes
from trdl.safeguards.runlog import CodeVersion, RunLog

SCREEN_FILE = "screen.json"
SCREEN_PREFIX = "sc-"
SCREEN_PASS, SCREEN_FAIL = "PASS", "FAIL"


@dataclasses.dataclass(frozen=True)
class ScreenCriteria:
    """Stage-1 thresholds (D-065)."""

    s1_min_trades: int = 100  # ≥ dev round trips
    s2_min_sharpe: float = 0.3  # > dev Sharpe, net
    s3_min_percentile: float = 0.90  # ≥ vs random_select AND random_timing
    s3_min_seeds: int = 200
    s4_min_sharpe_2x: float = 0.0  # >
    s4_min_cagr_2x: float = 0.0  # >

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ScreenEvidence:
    n_trades: int | None
    sharpe: float | None
    cagr: float | None
    random_select_pct: float | None
    random_select_k: int | None
    random_timing_pct: float | None
    random_timing_k: int | None
    sharpe_2x: float | None
    cagr_2x: float | None


def _fin(x: float | int | None) -> bool:
    import math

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
    """(`PASS` | `FAIL`, S1..S4); `insufficient` (missing input / too few seeds) fails."""

    def ge(x: float | int | None, t: float) -> bool | None:
        return x >= t if _fin(x) else None  # type: ignore[operator]

    def gt(x: float | int | None, t: float) -> bool | None:
        return x > t if _fin(x) else None  # type: ignore[operator]

    s3 = _st(ge(e.random_select_pct, c.s3_min_percentile),
             ge(e.random_timing_pct, c.s3_min_percentile))  # fmt: skip
    seeds_ok = (e.random_select_k or 0) >= c.s3_min_seeds and (
        e.random_timing_k or 0
    ) >= c.s3_min_seeds
    if s3 != FAIL and not seeds_ok:
        s3 = INSUFFICIENT
    res = (
        CriterionResult(
            "S1", "sample size (dev)", _st(ge(e.n_trades, c.s1_min_trades)),
            f"{fmt(e.n_trades)} round trips", f"≥ {c.s1_min_trades}",
        ),
        CriterionResult(
            "S2", "performance (dev, net)", _st(gt(e.sharpe, c.s2_min_sharpe)),
            f"Sharpe {fmt(e.sharpe, 2)} (CAGR {_pct(e.cagr)})", f"Sharpe > {c.s2_min_sharpe}",
        ),
        CriterionResult(
            "S3", "random entries (dev)", s3,
            f"select {_pct(e.random_select_pct)} (K={fmt(e.random_select_k)}), "
            f"timing {_pct(e.random_timing_pct)} (K={fmt(e.random_timing_k)})",
            f"Sharpe percentile ≥ {c.s3_min_percentile:.0%} vs both, ≥ {c.s3_min_seeds} seeds",
        ),
        CriterionResult(
            "S4", "costs ×2 (dev)",
            _st(gt(e.sharpe_2x, c.s4_min_sharpe_2x), gt(e.cagr_2x, c.s4_min_cagr_2x)),
            f"Sharpe {fmt(e.sharpe_2x, 2)}, CAGR {_pct(e.cagr_2x)}",
            f"Sharpe > {c.s4_min_sharpe_2x:g} and CAGR > {c.s4_min_cagr_2x:g}",
        ),
    )  # fmt: skip
    return (SCREEN_PASS if all(r.status == PASS for r in res) else SCREEN_FAIL), res


@dataclasses.dataclass(frozen=True)
class ScreenResult:
    screen_id: str
    display_name: str
    strategy_hash: str
    rule_body_hash: str | None
    params: Mapping[str, Any]
    main: Any  # RunOutcome (dev backtest, a counted trial)
    cost2: Any  # RunOutcome (variant)
    baselines: Any  # BaselineReport
    evidence: ScreenEvidence
    verdict: str
    results: tuple[CriterionResult, ...]
    criteria: ScreenCriteria
    timings: Mapping[str, float]

    def one_line(self) -> str:
        bad = [r.id for r in self.results if r.status != PASS]
        return SCREEN_PASS if self.verdict == SCREEN_PASS else f"FAIL: {', '.join(bad)}"

    def record(self) -> dict[str, Any]:
        from trdl.eval.report import plain

        m = self.main.metrics
        return plain(
            {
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
                "criteria": self.criteria.to_dict(),
                "results": [dataclasses.asdict(r) for r in self.results],
                "evidence": self.evidence,
                "main_run_id": self.main.run_id,
                "main_results_hash": self.main.results_hash,
                "cost2_run_id": self.cost2.run_id,
                "baseline_run_ids": list(self.baselines.run_ids),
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
                "spy": self.baselines.summary()["spy"],
                "timings_s": dict(self.timings),
            }
        )

    def markdown(self) -> str:
        r = self.record()
        m = r["metrics"]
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
            f"win rate {_pct(m['win_rate'])}, exposure {_pct(m['exposure_gross'])}; SPY buy & "
            f"hold total return {_pct(r['spy']['total_return'])}",
            "",
            "| id | criterion | status | value | threshold |",
            "|---|---|---|---|---|",
        ]
        for x in self.results:
            lines.append(f"| {x.id} | {x.name} | {x.status} | {x.value} | {x.threshold} |")
        t = ", ".join(f"{k} {v:.0f}s" for k, v in self.timings.items())
        return "\n".join([*lines, "", f"Timings: {t}", ""])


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
) -> ScreenResult:
    """Screen one rule/param point on the development period (module doc)."""
    from trdl.eval.baselines import run_baselines
    from trdl.eval.ensemble import EnsembleEvaluator, ensemble_baselines, is_ensemble_file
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
    base = timed(
        "baselines",
        lambda: (
            ensemble_baselines(ev, main, seeds=seeds)
            if ens
            else run_baselines(ev, params, main.period, main=main, seeds=seeds)
        ),
    )
    rs = base.distributions.get("random_select")
    rt = base.distributions.get("random_timing")
    m = main.metrics
    e = ScreenEvidence(
        n_trades=len(main.trades),
        sharpe=m.sharpe,
        cagr=m.cagr,
        random_select_pct=rs.sharpe_pct if rs else None,
        random_select_k=rs.k if rs else None,
        random_timing_pct=rt.sharpe_pct if rt else None,
        random_timing_k=rt.k if rt else None,
        sharpe_2x=cost2.metrics.sharpe,
        cagr_2x=cost2.metrics.cagr,
    )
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
        found.append(rec)
    return max(found, key=lambda r: r["screen_id"]) if found else None


__all__ = [
    "SCREEN_FAIL",
    "SCREEN_PASS",
    "ScreenCriteria",
    "ScreenEvidence",
    "ScreenResult",
    "find_screen",
    "judge_screen",
    "new_screen_id",
    "run_screen",
    "write_screen",
]
