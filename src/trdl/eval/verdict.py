"""Research verdict: criteria C1..C13 on the research sample R (M3 spec §9).

Pure functions of an `Evidence` record (numbers gathered by `eval.full`); no I/O.

Invariants.

* Thresholds live only in the frozen `VerdictCriteria` (serialised into the report and, via
  `report_sha256`, the `evals` row). Changing them needs a new decision entry.
* Each criterion is `pass`, `fail`, `insufficient` (an input is missing or too small; counts as
  a fail), `pending` (C13 only: the D-059 minute-mode check was not run) or `info` (C12).
* Verdict: `PROMISING` iff every non-informational criterion passes; `PENDING` iff the only
  non-passing criteria are `pending` (not `PROMISING`, so a freeze refuses it); else `REJECT`.
* Criteria are listed failing first (fail / insufficient, then pending, pass, info; id order
  inside each group).
* "≥" thresholds are inclusive, ">" / "<" strict, exactly as written in spec §9.
* Too-good banner: shown whenever Sharpe(R) > `too_good_sharpe` (spec: "passes everything with
  Sharpe(R) > 3"; shown regardless of the verdict here — stricter).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

PASS, FAIL, INSUFFICIENT, PENDING, INFO = "pass", "fail", "insufficient", "pending", "info"
FAILING = (FAIL, INSUFFICIENT)
PROMISING, REJECT, PENDING_VERDICT = "PROMISING", "REJECT", "PENDING"

# Lookahead tests to re-run when the too-good banner fires (D-065).
T_LA_TESTS: tuple[str, ...] = (
    "tests/test_bars.py -k 'lookahead or T_LA or truncat'",
    "tests/test_sma_dip.py -k 'post or truncat'",
    "tests/test_ind_timeseries.py -k truncat",
    "tests/test_review_wave3.py",
    "tests/test_engine_minute_mode.py -k t_la",
    "tests/test_eval_walkforward.py -k 'never_reads or truncat'",
    "tests/test_eval_regimes.py -k t_reg_1",
)


@dataclasses.dataclass(frozen=True)
class VerdictCriteria:
    """Spec §9 thresholds (+ C13 = D-059 minute mode, same bars as C2)."""

    c1_min_trades_r: int = 100
    c1_min_trades_val: int = 25
    c2_min_sharpe_r: float = 0.5  # ≥
    c2_min_cagr_r: float = 0.0  # >
    c2_min_sharpe_val: float = 0.0  # >
    c3_min_dsr: float = 0.95  # ≥
    c4_min_boot_sharpe_lo: float = 0.0  # >
    c5_min_percentile: float = 0.95  # ≥, vs random_select AND random_timing
    c5_min_seeds: int = 200
    c6_min_alpha_ann: float = 0.0  # >
    c6_min_t_alpha: float = 2.0  # ≥
    c7_min_wf_sharpe: float = 0.3  # ≥
    c7_min_wf_efficiency: float = 0.5  # ≥
    c7_min_positive_folds: int = 3  # ≥ (of the rolling OOS folds)
    c9_min_sharpe_2x: float = 0.0  # >
    c9_min_cagr_2x: float = 0.0  # >
    c10_min_sharpe_delist: float = 0.0  # >
    c11_max_year_share: float = 0.5  # no year > this
    c11_max_top10_share: float = 0.5  # <
    c11_min_positive_year_frac: float = 0.5  # ≥
    too_good_sharpe: float = 3.0  # banner iff Sharpe(R) > this

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class MinuteEvidence:
    """D-059: the rule re-run with the minute fill model on dev+val (= R)."""

    sharpe_r: float | None
    cagr_r: float | None
    sharpe_val: float | None
    n_trades: int
    run_id: str | None = None


@dataclasses.dataclass(frozen=True)
class Evidence:
    """Every number the criteria read. None = not computed (⇒ insufficient)."""

    n_trades_r: int | None = None
    n_trades_val: int | None = None
    sharpe_r: float | None = None
    cagr_r: float | None = None
    sharpe_val: float | None = None
    dsr: float | None = None
    n_trials_raw: int | None = None
    boot_sharpe_lo: float | None = None
    random_select_pct: float | None = None
    random_select_k: int | None = None
    random_timing_pct: float | None = None
    random_timing_k: int | None = None
    alpha_ann: float | None = None
    t_alpha: float | None = None
    wf_sharpe: float | None = None
    wf_efficiency: float | None = None
    wf_positive_folds: int | None = None
    wf_n_folds: int | None = None
    stability_applicable: bool | None = None
    stability_fragile: bool | None = None
    stability_reasons: tuple[str, ...] = ()
    sharpe_2x: float | None = None
    cagr_2x: float | None = None
    sharpe_delist: float | None = None
    max_year_share: float | None = None
    top10_share: float | None = None
    positive_year_frac: float | None = None
    net_pnl: float | None = None
    regime_warnings: tuple[str, ...] = ()
    minute: MinuteEvidence | None = None  # None ⇒ C13 pending


@dataclasses.dataclass(frozen=True)
class CriterionResult:
    id: str
    name: str
    status: str
    value: str
    threshold: str
    detail: str = ""

    @property
    def failing(self) -> bool:
        return self.status in FAILING


@dataclasses.dataclass(frozen=True)
class Verdict:
    verdict: str
    results: tuple[CriterionResult, ...]  # failing first
    too_good: bool
    criteria: VerdictCriteria

    @property
    def failing(self) -> tuple[str, ...]:
        return tuple(r.id for r in self.results if r.failing)

    @property
    def pending(self) -> tuple[str, ...]:
        return tuple(r.id for r in self.results if r.status == PENDING)

    def one_line(self) -> str:
        """`PASS`, `FAIL: C2, C3 …` or `PENDING: C13` (+ the too-good flag)."""
        if self.verdict == PROMISING:
            line = "PASS (PROMISING)"
        elif self.verdict == PENDING_VERDICT:
            line = "PENDING (all else passes): " + ", ".join(self.pending)
        else:
            line = "FAIL (REJECT): " + ", ".join(self.failing + self.pending)
        return line + (" [TOO GOOD — check for a leak]" if self.too_good else "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "one_line": self.one_line(),
            "failing": list(self.failing),
            "pending": list(self.pending),
            "too_good": self.too_good,
            "t_la_tests": list(T_LA_TESTS) if self.too_good else [],
            "criteria": self.criteria.to_dict(),
            "results": [dataclasses.asdict(r) for r in self.results],
        }


# --------------------------------------------------------------------------- helpers


def _ok(x: float | int | None) -> bool:
    return x is not None and not (isinstance(x, float) and not math.isfinite(x))


def fmt(x: float | int | bool | None, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    if isinstance(x, bool | int):
        return str(x)
    return f"{x:.{nd}f}"


def _pct(x: float | None) -> str:
    return "n/a" if not _ok(x) else f"{100 * x:.1f}%"  # type: ignore[operator]


def _status(*conds: bool | None) -> str:
    """`insufficient` if any condition is None (missing input), else pass iff all true."""
    if any(c is None for c in conds):
        return INSUFFICIENT
    return PASS if all(conds) else FAIL


def _ge(x: float | int | None, t: float) -> bool | None:
    return None if not _ok(x) else x >= t  # type: ignore[operator]


def _gt(x: float | int | None, t: float) -> bool | None:
    return None if not _ok(x) else x > t  # type: ignore[operator]


def _lt(x: float | int | None, t: float) -> bool | None:
    return None if not _ok(x) else x < t  # type: ignore[operator]


def _le(x: float | int | None, t: float) -> bool | None:
    return None if not _ok(x) else x <= t  # type: ignore[operator]


# --------------------------------------------------------------------------- criteria


def evaluate_criteria(e: Evidence, c: VerdictCriteria = VerdictCriteria()) -> list[CriterionResult]:
    """C1..C13 in id order."""
    out: list[CriterionResult] = []
    add = out.append

    add(CriterionResult(
        "C1", "sample size",
        _status(_ge(e.n_trades_r, c.c1_min_trades_r), _ge(e.n_trades_val, c.c1_min_trades_val)),
        f"R {fmt(e.n_trades_r)}, val {fmt(e.n_trades_val)} round trips",
        f"R ≥ {c.c1_min_trades_r} and val ≥ {c.c1_min_trades_val}",
    ))  # fmt: skip
    add(CriterionResult(
        "C2", "performance",
        _status(_ge(e.sharpe_r, c.c2_min_sharpe_r), _gt(e.cagr_r, c.c2_min_cagr_r),
                _gt(e.sharpe_val, c.c2_min_sharpe_val)),
        f"Sharpe(R) {fmt(e.sharpe_r, 2)}, CAGR(R) {_pct(e.cagr_r)}, "
        f"Sharpe(val) {fmt(e.sharpe_val, 2)}",
        f"Sharpe(R) ≥ {c.c2_min_sharpe_r}, CAGR(R) > {c.c2_min_cagr_r:g}, "
        f"Sharpe(val) > {c.c2_min_sharpe_val:g}",
    ))  # fmt: skip
    add(CriterionResult(
        "C3", "deflated Sharpe",
        _status(_ge(e.dsr, c.c3_min_dsr)),
        f"DSR {fmt(e.dsr)} (N_raw {fmt(e.n_trials_raw)})",
        f"DSR ≥ {c.c3_min_dsr}",
    ))  # fmt: skip
    add(CriterionResult(
        "C4", "bootstrap",
        _status(_gt(e.boot_sharpe_lo, c.c4_min_boot_sharpe_lo)),
        f"Sharpe CI lower {fmt(e.boot_sharpe_lo, 2)}",
        f"lower 2.5 % bound > {c.c4_min_boot_sharpe_lo:g}",
    ))  # fmt: skip
    pcts = (_ge(e.random_select_pct, c.c5_min_percentile),
            _ge(e.random_timing_pct, c.c5_min_percentile))  # fmt: skip
    seeds_ok = (_ge(e.random_select_k, c.c5_min_seeds), _ge(e.random_timing_k, c.c5_min_seeds))
    st5 = _status(*pcts)
    if st5 != FAIL and not all(seeds_ok):  # a clear fail stays a fail
        st5 = INSUFFICIENT
    add(CriterionResult(
        "C5", "random entries", st5,
        f"select {_pct(e.random_select_pct)} (K={fmt(e.random_select_k)}), "
        f"timing {_pct(e.random_timing_pct)} (K={fmt(e.random_timing_k)})",
        f"Sharpe percentile ≥ {c.c5_min_percentile:.0%} vs both, ≥ {c.c5_min_seeds} seeds each",
    ))  # fmt: skip
    add(CriterionResult(
        "C6", "not just beta",
        _status(_gt(e.alpha_ann, c.c6_min_alpha_ann), _ge(e.t_alpha, c.c6_min_t_alpha)),
        f"α {_pct(e.alpha_ann)}/yr, NW t(α) {fmt(e.t_alpha, 2)}",
        f"α > {c.c6_min_alpha_ann:g} and t(α) ≥ {c.c6_min_t_alpha}",
    ))  # fmt: skip
    add(CriterionResult(
        "C7", "walk-forward (rolling)",
        _status(_ge(e.wf_sharpe, c.c7_min_wf_sharpe), _ge(e.wf_efficiency, c.c7_min_wf_efficiency),
                _ge(e.wf_positive_folds, c.c7_min_positive_folds)),
        f"wf_sharpe {fmt(e.wf_sharpe, 2)}, efficiency {fmt(e.wf_efficiency, 2)}, "
        f"positive folds {fmt(e.wf_positive_folds)}/{fmt(e.wf_n_folds)}",
        f"wf_sharpe ≥ {c.c7_min_wf_sharpe}, efficiency ≥ {c.c7_min_wf_efficiency}, "
        f"≥ {c.c7_min_positive_folds} positive folds",
    ))  # fmt: skip
    if e.stability_applicable is None:
        st8 = INSUFFICIENT
    elif not e.stability_applicable:
        st8 = FAIL
    else:
        st8 = _status(None if e.stability_fragile is None else not e.stability_fragile)
    add(CriterionResult(
        "C8", "stability", st8,
        "no declared param range" if e.stability_applicable is False
        else ("n/a" if e.stability_fragile is None
              else ("fragile" if e.stability_fragile else "not fragile")),
        "≥ 1 declared param range, not fragile (§8.3)",
        "; ".join(e.stability_reasons),
    ))  # fmt: skip
    add(CriterionResult(
        "C9", "costs ×2",
        _status(_gt(e.sharpe_2x, c.c9_min_sharpe_2x), _gt(e.cagr_2x, c.c9_min_cagr_2x)),
        f"Sharpe {fmt(e.sharpe_2x, 2)}, CAGR {_pct(e.cagr_2x)}",
        f"Sharpe(R) > {c.c9_min_sharpe_2x:g} and CAGR(R) > {c.c9_min_cagr_2x:g}",
    ))  # fmt: skip
    add(CriterionResult(
        "C10", "delisting sensitivity",
        _status(_gt(e.sharpe_delist, c.c10_min_sharpe_delist)),
        f"Sharpe {fmt(e.sharpe_delist, 2)} (unknown delistings −100 %, shorts ×2)",
        f"Sharpe(R) > {c.c10_min_sharpe_delist:g}",
    ))  # fmt: skip
    pnl_pos = None if e.net_pnl is None else e.net_pnl > 0
    year_ok = _le(e.max_year_share, c.c11_max_year_share)
    top_ok = _lt(e.top10_share, c.c11_max_top10_share)
    if pnl_pos is False:  # shares of a loss are undefined; a losing rule fails C11
        st11 = FAIL
    else:
        st11 = _status(pnl_pos, year_ok, top_ok,
                       _ge(e.positive_year_frac, c.c11_min_positive_year_frac))  # fmt: skip
    add(CriterionResult(
        "C11", "concentration", st11,
        f"max year {_pct(e.max_year_share)}, top-10 trades {_pct(e.top10_share)}, "
        f"positive years {_pct(e.positive_year_frac)}"
        + (" (net P&L ≤ 0)" if pnl_pos is False else ""),
        f"no year > {c.c11_max_year_share:.0%}; top-10 < {c.c11_max_top10_share:.0%}; "
        f"positive years ≥ {c.c11_min_positive_year_frac:.0%}",
    ))  # fmt: skip
    add(CriterionResult(
        "C12", "regimes (informational)", INFO,
        f"{len(e.regime_warnings)} warning(s)", "warnings only",
        "; ".join(e.regime_warnings),
    ))  # fmt: skip
    m = e.minute
    if m is None:
        add(CriterionResult(
            "C13", "minute mode (D-059)", PENDING, "not run",
            f"minute fills on dev+val: C2 bars (Sharpe(R) ≥ {c.c2_min_sharpe_r}, CAGR > 0, "
            "Sharpe(val) > 0)",
            "required before any holdout unlock; rerun with --minute",
        ))  # fmt: skip
    else:
        add(CriterionResult(
            "C13", "minute mode (D-059)",
            _status(_ge(m.sharpe_r, c.c2_min_sharpe_r), _gt(m.cagr_r, c.c2_min_cagr_r),
                    _gt(m.sharpe_val, c.c2_min_sharpe_val)),
            f"Sharpe(R) {fmt(m.sharpe_r, 2)}, CAGR(R) {_pct(m.cagr_r)}, "
            f"Sharpe(val) {fmt(m.sharpe_val, 2)}, {m.n_trades} trades",
            f"Sharpe(R) ≥ {c.c2_min_sharpe_r}, CAGR(R) > {c.c2_min_cagr_r:g}, "
            f"Sharpe(val) > {c.c2_min_sharpe_val:g}",
        ))  # fmt: skip
    return out


_ORDER = {FAIL: 0, INSUFFICIENT: 0, PENDING: 1, PASS: 2, INFO: 3}


def order_results(results: Sequence[CriterionResult]) -> tuple[CriterionResult, ...]:
    """Failing first, then pending, pass, info; stable (id order) inside each group."""
    return tuple(sorted(results, key=lambda r: _ORDER[r.status]))


def judge(e: Evidence, c: VerdictCriteria = VerdictCriteria()) -> Verdict:
    results = evaluate_criteria(e, c)
    if any(r.failing for r in results):
        v = REJECT
    elif any(r.status == PENDING for r in results):
        v = PENDING_VERDICT
    else:
        v = PROMISING
    too_good = _ok(e.sharpe_r) and e.sharpe_r > c.too_good_sharpe  # type: ignore[operator]
    return Verdict(v, order_results(results), bool(too_good), c)


__all__ = [
    "CriterionResult",
    "Evidence",
    "MinuteEvidence",
    "PENDING_VERDICT",
    "PROMISING",
    "REJECT",
    "T_LA_TESTS",
    "Verdict",
    "VerdictCriteria",
    "evaluate_criteria",
    "judge",
    "order_results",
]
