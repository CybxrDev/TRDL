"""Pure performance metrics over a run's equity curve and closed trades (M3 spec §4).

Invariants:
- Pure and deterministic: every function depends only on its arguments; no I/O, no RNG.
- No lookahead concerns: metrics are computed after the run on realised equity/trades only.
- Equity is the engine's mark-to-market at raw closes (`EquityRow.equity`); no adjusted prices.
- Daily simple returns `r_t = E_t/E_{t-1} - 1`; the first session's return is vs
  `initial_cash`. Annualisation factor 252. Risk-free rate = 0 (labelled assumption: no T-bill
  data yet).
- Null-safety: any metric whose definition is undefined (empty run, zero trades, zero
  variance, zero drawdown, non-positive equity base) is `None`, never NaN/inf, so
  `Metrics.to_json()` always produces canonical JSON accepted by the run log.
- `max_dd` is reported as a non-positive fraction (e.g. -0.25 for a 25 % drawdown).
- Variant fields (`cost_drag_ann`, `cost_2x`, `delist_sens` Sharpe/CAGR) come from variant runs
  supplied by the caller (the M3 runner); this module never runs the engine.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from trdl.engine.portfolio import EquityRow, TradeRecord
from trdl.hashing import canonical_json

ANN = 252
TOP_N_TRADES = 10


# --- equity input ------------------------------------------------------------------------------


@dataclass(frozen=True)
class EquitySeries:
    """Column view of a run's equity curve, one entry per session in session order.

    `gross_value`/`net_value` come from the engine (`EquityRow.gross_value/net_value`,
    or the `equity.csv` columns written once a short was held); they default to
    `|positions_value|`/`positions_value` when absent (correct for a long-only book).
    """

    sessions: tuple[dt.date, ...]
    equity: tuple[float, ...]
    gross_value: tuple[float, ...]
    net_value: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.sessions)


def equity_series(equity: pl.DataFrame | Sequence[EquityRow] | EquitySeries) -> EquitySeries:
    """Normalise an equity frame / `EquityRow` list into an `EquitySeries` (sorted by session)."""
    if isinstance(equity, EquitySeries):
        return equity
    if isinstance(equity, pl.DataFrame):
        df = equity.sort("session")
        pv = df["positions_value"].to_list() if "positions_value" in df.columns else None
        gross = (
            df["gross_value"].to_list()
            if "gross_value" in df.columns
            else [abs(x) for x in (pv or [0.0] * df.height)]
        )
        net = df["net_value"].to_list() if "net_value" in df.columns else (pv or [0.0] * df.height)
        return EquitySeries(
            tuple(df["session"].to_list()),
            tuple(float(x) for x in df["equity"].to_list()),
            tuple(float(x) for x in gross),
            tuple(float(x) for x in net),
        )
    rows = sorted(equity, key=lambda r: r.session)
    return EquitySeries(
        tuple(r.session for r in rows),
        tuple(float(r.equity) for r in rows),
        tuple(
            abs(float(r.positions_value)) if r.gross_value is None else float(r.gross_value)
            for r in rows
        ),
        tuple(
            float(r.positions_value) if r.net_value is None else float(r.net_value) for r in rows
        ),
    )


def read_equity_csv(path: Path) -> pl.DataFrame:
    """A run's `equity.csv` with `session` as Date and every value column as Float64.

    Schema is forced (no inference): a long run can start with integer-looking values (e.g.
    `positions_value` 0) and switch to floats after the inference window."""
    df = pl.read_csv(path, infer_schema=False)
    return df.with_columns(
        pl.col("session").str.to_date(),
        *(pl.col(c).cast(pl.Float64) for c in df.columns if c != "session"),
    )


# --- return-series metrics ----------------------------------------------------------------------


def daily_returns(equity: Sequence[float], initial_cash: float) -> list[float]:
    """`r_t = E_t/E_{t-1} - 1` with `E_{-1} = initial_cash`. Empty if any base is <= 0."""
    out: list[float] = []
    prev = float(initial_cash)
    for e in equity:
        if not prev > 0:
            return []
        out.append(e / prev - 1.0)
        prev = e
    return out


def _mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def _std(xs: Sequence[float], ddof: int = 1) -> float | None:
    n = len(xs)
    if n - ddof <= 0:
        return None
    m = _mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (n - ddof))


def _nz(x: float | None) -> float | None:
    """None for None/NaN/inf/zero-ish denominators handled by callers; finite floats pass."""
    if x is None or not math.isfinite(x):
        return None
    return x


def total_return(equity: Sequence[float], initial_cash: float) -> float | None:
    """`E_T/E_0 - 1`; None on an empty run or non-positive `E_0`."""
    if not equity or not initial_cash > 0:
        return None
    return equity[-1] / initial_cash - 1.0


def cagr(equity: Sequence[float], initial_cash: float, periods: int = ANN) -> float | None:
    """`(E_T/E_0)^(252/T) - 1`, T = number of sessions. None if empty or `E_T < 0`."""
    if not equity or not initial_cash > 0:
        return None
    growth = equity[-1] / initial_cash
    if growth < 0:
        return None
    return _nz(growth ** (periods / len(equity)) - 1.0)


def vol_ann(returns: Sequence[float]) -> float | None:
    """`std(r, ddof=1)·√252`; None with fewer than 2 returns."""
    s = _std(returns)
    return None if s is None else s * math.sqrt(ANN)


def sharpe_daily(returns: Sequence[float]) -> float | None:
    """`mean(r)/std(r, ddof=1)` (rf = 0); None if T < 2 or std == 0."""
    s = _std(returns)
    if s is None or s == 0.0:
        return None
    return _nz(_mean(returns) / s)


def sharpe(returns: Sequence[float]) -> float | None:
    """Annualised Sharpe `sharpe_daily·√252`."""
    sd = sharpe_daily(returns)
    return None if sd is None else sd * math.sqrt(ANN)


def _central_moments(returns: Sequence[float]) -> tuple[float, float, float] | None:
    if len(returns) < 2:
        return None
    m = _mean(returns)
    d = [x - m for x in returns]
    m2 = math.fsum(x * x for x in d) / len(d)
    if m2 == 0.0:
        return None
    m3 = math.fsum(x**3 for x in d) / len(d)
    m4 = math.fsum(x**4 for x in d) / len(d)
    return m2, m3, m4


def skew(returns: Sequence[float]) -> float | None:
    """Population skewness `m3/m2^1.5` (biased moments, as in the PSR formula)."""
    cm = _central_moments(returns)
    return None if cm is None else _nz(cm[1] / cm[0] ** 1.5)


def kurt(returns: Sequence[float]) -> float | None:
    """Population kurtosis `m4/m2²`, NON-excess (normal = 3)."""
    cm = _central_moments(returns)
    return None if cm is None else _nz(cm[2] / cm[0] ** 2)


def sortino(returns: Sequence[float]) -> float | None:
    """`mean(r)/sqrt(mean(min(r,0)²))·√252`; None if no downside (denominator 0) or empty."""
    if not returns:
        return None
    dd = math.sqrt(_mean([min(r, 0.0) ** 2 for r in returns]))
    if dd == 0.0:
        return None
    return _nz(_mean(returns) / dd * math.sqrt(ANN))


def drawdown(equity: Sequence[float], initial_cash: float) -> tuple[float | None, int]:
    """(max_dd, max_dd_sessions) on E with `initial_cash` as the starting high-water mark.

    `max_dd = min_t (E_t/peak_t - 1)` (≤ 0); `max_dd_sessions` = longest run of consecutive
    sessions with `E_t < peak_t` (an unrecovered drawdown at the end counts). None/0 if empty.
    """
    if not equity or not initial_cash > 0:
        return None, 0
    peak = float(initial_cash)
    worst = 0.0
    run = longest = 0
    for e in equity:
        if e >= peak:
            peak = e
            run = 0
        else:
            run += 1
            longest = max(longest, run)
            worst = min(worst, e / peak - 1.0)
    return worst, longest


def calmar(cagr_value: float | None, max_dd: float | None) -> float | None:
    """`cagr/|max_dd|`; None when either is None or max_dd == 0."""
    if cagr_value is None or max_dd is None or max_dd == 0.0:
        return None
    return cagr_value / abs(max_dd)


def exposure(values: Sequence[float], equity: Sequence[float]) -> float | None:
    """Mean of `value_t/E_t` over sessions with `E_t > 0`; None if there are none."""
    ratios = [v / e for v, e in zip(values, equity, strict=True) if e > 0]
    return _mean(ratios) if ratios else None


def turnover_ann(trades: Sequence[TradeRecord], equity: Sequence[float]) -> float | None:
    """Σ traded notional (entries + exits of closed trades) / (2·mean E) × 252/T.

    Entry notional = `shares_entry·entry_fill`, exit notional = `shares_exit·exit_fill`.
    Positions still open at run end contribute nothing (only closed trades are known here).
    """
    if not equity:
        return None
    mean_e = _mean(equity)
    if not mean_e > 0:
        return None
    notional = math.fsum(
        abs(t.shares_entry * t.entry_fill) + abs(t.shares_exit * t.exit_fill) for t in trades
    )
    return notional / (2.0 * mean_e) * ANN / len(equity)


# --- trade statistics ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TradeStats:
    """Closed-trade statistics on `net_pnl` (dollars). Wins: net_pnl > 0; losses: < 0;
    breakeven trades count in `n` (and win-rate denominator) but are neither."""

    n: int
    n_wins: int
    n_losses: int
    win_rate: float | None
    avg_win: float | None
    avg_loss: float | None  # negative
    payoff: float | None  # avg_win / |avg_loss|
    profit_factor: float | None  # Σwins / |Σlosses|
    expectancy: float | None  # mean net_pnl per trade
    net_pnl: float
    median_hold_sessions: float | None
    mean_hold_sessions: float | None
    max_consecutive_losses: int
    top10_share: float | None  # Σ top-10 net_pnl / Σ net_pnl; None if Σ net_pnl ≤ 0


def _median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    return float(s[mid]) if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def trade_stats(trades: Sequence[TradeRecord]) -> TradeStats:
    """Trade statistics; trades ordered by (exit_session, trade_id) for loss streaks."""
    ordered = sorted(trades, key=lambda t: (t.exit_session, t.trade_id))
    pnl = [t.net_pnl for t in ordered]
    n = len(pnl)
    wins = [p for p in pnl if p > 0]
    losses = [p for p in pnl if p < 0]
    total = math.fsum(pnl)
    streak = longest = 0
    for p in pnl:
        streak = streak + 1 if p < 0 else 0
        longest = max(longest, streak)
    avg_win = _mean(wins) if wins else None
    avg_loss = _mean(losses) if losses else None
    holds = [float(t.holding_sessions) for t in ordered]
    top = math.fsum(sorted(pnl, reverse=True)[:TOP_N_TRADES])
    return TradeStats(
        n=n,
        n_wins=len(wins),
        n_losses=len(losses),
        win_rate=len(wins) / n if n else None,
        avg_win=avg_win,
        avg_loss=avg_loss,
        payoff=avg_win / abs(avg_loss) if avg_win is not None and avg_loss is not None else None,
        profit_factor=math.fsum(wins) / abs(math.fsum(losses)) if losses else None,
        expectancy=total / n if n else None,
        net_pnl=total,
        median_hold_sessions=_median(holds) if holds else None,
        mean_hold_sessions=_mean(holds) if holds else None,
        max_consecutive_losses=longest,
        top10_share=top / total if total > 0 else None,
    )


# --- variants (supplied by the runner) ----------------------------------------------------------


@dataclass(frozen=True)
class VariantOutcome:
    """Headline numbers of a variant run (e.g. `cost_multiplier=2`), computed by the runner."""

    sharpe: float | None
    cagr: float | None


@dataclass(frozen=True)
class DelistSensitivity:
    """D-019d sensitivity: variant with `haircut_unknown = 1.0` (shorts: cover ×2.0), plus the
    trades affected (`delist_class == "unknown"`) and their P&L as run vs under full loss."""

    sharpe: float | None
    cagr: float | None
    n_affected: int
    pnl_affected: float
    pnl_affected_full_loss: float


def delist_sensitivity(
    trades: Sequence[TradeRecord], variant: VariantOutcome | None
) -> DelistSensitivity:
    """Affected-trade count/P&L from `trades`; Sharpe/CAGR from the runner's variant (or None)."""
    unk = [t for t in trades if t.delist_class == "unknown"]
    return DelistSensitivity(
        sharpe=variant.sharpe if variant else None,
        cagr=variant.cagr if variant else None,
        n_affected=len(unk),
        pnl_affected=math.fsum(t.net_pnl for t in unk),
        pnl_affected_full_loss=math.fsum(t.net_pnl_unknown_full_loss for t in unk),
    )


# --- per year -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class YearRow:
    """One calendar year. `ret` chains from the prior year's last equity (or initial_cash);
    `max_dd` uses that same base as the starting high-water mark; trades are bucketed by
    `exit_session` year; `pnl_share` = year net P&L / run net P&L (None if run net P&L == 0)."""

    year: int
    sessions: int
    ret: float | None
    sharpe: float | None
    max_dd: float | None
    n_trades: int
    net_pnl: float
    pnl_share: float | None


def per_year(
    series: EquitySeries, initial_cash: float, trades: Sequence[TradeRecord]
) -> list[YearRow]:
    """Per-calendar-year table over the run's sessions (years with trades but no sessions are
    impossible in a consistent run and are ignored)."""
    total_pnl = math.fsum(t.net_pnl for t in trades)
    by_year_pnl: dict[int, list[float]] = {}
    for t in trades:
        by_year_pnl.setdefault(t.exit_session.year, []).append(t.net_pnl)
    out: list[YearRow] = []
    base = float(initial_cash)
    i = 0
    n = len(series)
    while i < n:
        year = series.sessions[i].year
        j = i
        while j < n and series.sessions[j].year == year:
            j += 1
        eq = series.equity[i:j]
        r = daily_returns(eq, base)
        mdd, _ = drawdown(eq, base)
        pnls = by_year_pnl.get(year, [])
        ypnl = math.fsum(pnls)
        out.append(
            YearRow(
                year=year,
                sessions=j - i,
                ret=total_return(eq, base),
                sharpe=sharpe(r),
                max_dd=mdd,
                n_trades=len(pnls),
                net_pnl=ypnl,
                pnl_share=ypnl / total_pnl if total_pnl != 0 else None,
            )
        )
        base = eq[-1]
        i = j
    return out


# --- aggregate ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Metrics:
    """All §4 metrics for one run. `to_json()` is the canonical `metrics_json` payload."""

    T: int
    total_return: float | None
    cagr: float | None
    vol_ann: float | None
    sharpe: float | None
    sharpe_daily: float | None
    skew: float | None
    kurt: float | None
    sortino: float | None
    max_dd: float | None
    max_dd_sessions: int
    calmar: float | None
    exposure_gross: float | None
    exposure_net: float | None
    turnover_ann: float | None
    trades: TradeStats
    cost_drag_ann: float | None
    cost_2x: VariantOutcome | None
    delist_sens: DelistSensitivity
    per_year: tuple[YearRow, ...]
    risk_free: float = 0.0
    annualisation: int = ANN

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        """Canonical JSON (sorted keys, repr floats, no NaN) for `runs.metrics_json`."""
        return canonical_json(self.to_dict())


def compute_metrics(
    equity: pl.DataFrame | Sequence[EquityRow] | EquitySeries,
    trades: Sequence[TradeRecord],
    initial_cash: float,
    *,
    gross_variant: VariantOutcome | None = None,
    cost_2x_variant: VariantOutcome | None = None,
    delist_variant: VariantOutcome | None = None,
) -> Metrics:
    """Compute every §4 metric. Variant outcomes are optional and filled by the runner:
    `gross_variant` = `cost_multiplier=0`, `cost_2x_variant` = `cost_multiplier=2`,
    `delist_variant` = `haircut_unknown=1.0`."""
    s = equity_series(equity)
    eq = s.equity
    r = daily_returns(eq, initial_cash)
    c = cagr(eq, initial_cash)
    mdd, mdd_sessions = drawdown(eq, initial_cash)
    drag = (
        gross_variant.cagr - c
        if gross_variant is not None and gross_variant.cagr is not None and c is not None
        else None
    )
    return Metrics(
        T=len(s),
        total_return=total_return(eq, initial_cash),
        cagr=c,
        vol_ann=vol_ann(r),
        sharpe=sharpe(r),
        sharpe_daily=sharpe_daily(r),
        skew=skew(r),
        kurt=kurt(r),
        sortino=sortino(r),
        max_dd=mdd,
        max_dd_sessions=mdd_sessions,
        calmar=calmar(c, mdd),
        exposure_gross=exposure(s.gross_value, eq),
        exposure_net=exposure(s.net_value, eq),
        turnover_ann=turnover_ann(trades, eq),
        trades=trade_stats(trades),
        cost_drag_ann=drag,
        cost_2x=cost_2x_variant,
        delist_sens=delist_sensitivity(trades, delist_variant),
        per_year=tuple(per_year(s, initial_cash, trades)),
    )
