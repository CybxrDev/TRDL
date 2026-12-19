"""Finite-window exponential smoothers and derived indicators (spec M2 §5, §6, P-3).

Same frame contract as `timeseries`: sorted by (`sid`, `session`), one row per (sid, session),
`_sidx` attached, `engine.bars.adjust` columns present. Every window goes through
`timeseries.windowed`, so the P-3 staleness rule is applied in exactly one place.

Invariants.

* **Finite EW windows (P-3).** An exponential smoother with factor α uses the last
  `W(α) = ceil(ln(0.001)/ln(1−α))` values (residual weight of the infinite EW < 0.1 %), weights
  `(1−α)^k` for lag k = 0..W−1, normalised to sum 1, applied with a weighted `rolling_sum`
  (each window is a fresh dot product → deterministic, no recursive state). A null anywhere in
  the window nulls the result. Hence exact left-truncation invariance like every other window.
* **Windows of derived series.** Indicators built on one-bar changes (`rsi`, `atr`,
  `volatility`, `beta`) form the change with a plain per-sid `shift(1)` and window the whole
  computation over `m + 1` bars, where m is the number of changes; staleness is judged on that
  (m+1)-bar window. Warmup is therefore m bars (§5 table: `rsi/atr` W, `volatility/beta` n).
* **No lookahead / price space (§6).** Inputs are adjusted values dated ≤ t. `ema`, `atr` return
  adjusted-space price levels (convert with `timeseries.to_asof_price`); `rsi`, `volatility`,
  `zscore`, `beta` are ratios of adjusted values and therefore unchanged when later corporate
  actions are loaded (up to float round-off, D-026).
* **Nulls.** Non-finite results are null; elementwise functions propagate nulls
  (`min/max` of a null is null, `if_else` with a null condition is null).
"""

from __future__ import annotations

import math

import polars as pl

from trdl.dsl.indicators.timeseries import (
    SIDX,
    _check_window,
    _finite,
    _per_row,
    adj_close,
    adj_high,
    adj_low,
    sma,
    stdev,
    windowed,
)

TRADING_DAYS = 252
BETA_MIN_WINDOW = 20

# --------------------------------------------------------------------------- EW core


def ew_window(alpha: float) -> int:
    """`W(α) = ceil(ln(0.001)/ln(1−α))`, the finite window of an EW smoother; α = 1 → 1."""
    if isinstance(alpha, bool) or not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
    if alpha == 1.0:
        return 1
    return max(1, math.ceil(math.log(0.001) / math.log(1.0 - alpha)))


def ew_weights(alpha: float) -> list[float]:
    """Normalised weights, oldest first (Polars `rolling_*(weights=…)` order): `(1−α)^k / Σ`."""
    w = ew_window(alpha)
    raw = [(1.0 - alpha) ** (w - 1 - i) for i in range(w)]
    total = math.fsum(raw)
    return [r / total for r in raw]


def _ew_mean(x: pl.Expr, alpha: float) -> pl.Expr:
    """Per-series finite EW mean over `W(α)` values (no `.over`, no staleness: callers window).

    Polars weighted rolling ops reject nulls, so nulls are zero-filled and a null count masks the
    result instead.
    """
    weights = ew_weights(alpha)
    w = len(weights)
    nulls = x.is_null().cast(pl.Float64).rolling_sum(w, min_samples=w)
    val = x.fill_null(0.0).cast(pl.Float64).rolling_sum(w, weights=weights, min_samples=w)
    return pl.when(nulls == 0.0).then(val).otherwise(None)


def _change(x: pl.Expr) -> pl.Expr:
    """One-bar change `x(t) − x(prev bar)` within a sid (caller supplies `.over` via windowed)."""
    return x - x.shift(1)


# --------------------------------------------------------------------------- smoothers


def ema(x: pl.Expr, n: int) -> pl.Expr:
    """Finite EW mean, α = 2/(n+1), window W(α) bars (warmup W−1)."""
    _check_window(n)
    alpha = 2.0 / (n + 1)
    return _finite(windowed(_ew_mean(_per_row(x), alpha), ew_window(alpha)))


def rsi(n: int) -> pl.Expr:
    """Wilder RSI on `close_tr` changes, α = 1/n, W(α) changes (W+1 bars, warmup W).

    `100·G/(G+L)` with G, L the EW means of gains and losses; all-flat window → null.
    Changes are differences of adjusted closes: a later corporate action scales G and L alike.
    """
    _check_window(n)
    alpha = 1.0 / n
    d = _change(adj_close())
    gain = _ew_mean(d.clip(lower_bound=0.0), alpha)
    loss = _ew_mean((-d).clip(lower_bound=0.0), alpha)
    return _finite(windowed(100.0 * gain / (gain + loss), ew_window(alpha) + 1))


def true_range() -> pl.Expr:
    """Adjusted true range `max(H, C_prev) − min(L, C_prev)` (per-series; needs `.over`)."""
    prev = adj_close().shift(1)
    hi = pl.when(adj_high() >= prev).then(adj_high()).otherwise(prev)
    lo = pl.when(adj_low() <= prev).then(adj_low()).otherwise(prev)
    return hi - lo


def atr(n: int) -> pl.Expr:
    """Wilder ATR: finite EW mean (α = 1/n) of the adjusted true range; W+1 bars, warmup W.

    Returns an adjusted-space price level (convert with `to_asof_price`).
    """
    _check_window(n)
    alpha = 1.0 / n
    return _finite(windowed(_ew_mean(true_range(), alpha), ew_window(alpha) + 1))


# --------------------------------------------------------------------------- dispersion


def _daily_return() -> pl.Expr:
    return adj_close() / adj_close().shift(1) - 1.0


def volatility(n: int) -> pl.Expr:
    """Annualised stdev (ddof 1) of the last n daily total returns × √252; n+1 bars, n ≥ 2."""
    _check_window(n, 2)
    sd = _daily_return().rolling_std(n, min_samples=n, ddof=1)
    return _finite(windowed(sd, n + 1) * math.sqrt(TRADING_DAYS))


def zscore(x: pl.Expr, n: int) -> pl.Expr:
    """`(x − sma(x, n)) / stdev(x, n)`, n ≥ 2; stdev 0 → null."""
    _check_window(n, 2)
    sd = stdev(x, n)
    return _finite(pl.when(sd > 0).then((x - sma(x, n)) / sd).otherwise(None))


def beta(n: int, bench_return: pl.Expr) -> pl.Expr:
    """OLS slope of sid daily total returns on benchmark daily total returns, last n returns.

    `bench_return` is the benchmark's daily total return at the row's session (a per-row column,
    e.g. the benchmark's `return(1)` broadcast by session). Alignment by session: a sid return
    counts only if the sid's previous bar is the previous calendar session (so both returns
    cover the same session) and both are non-null and finite. Window = the sid's last n+1 bars
    (P-3 staleness on n+1); null if fewer than `ceil(n/2)` aligned pairs or zero benchmark
    variance. n ≥ 20.
    """
    _check_window(n, BETA_MIN_WINDOW)
    sidx = pl.col(SIDX).cast(pl.Int64)
    y = _daily_return()
    x = _per_row(bench_return).cast(pl.Float64)
    ok = ((sidx - sidx.shift(1)) == 1) & y.is_finite() & x.is_finite()
    ok = ok.fill_null(False)
    xm = pl.when(ok).then(x).otherwise(0.0)
    ym = pl.when(ok).then(y).otherwise(0.0)

    def rs(e: pl.Expr) -> pl.Expr:
        return e.rolling_sum(n, min_samples=n)

    cnt, sx, sy = rs(ok.cast(pl.Float64)), rs(xm), rs(ym)
    sxy, sxx = rs(xm * ym), rs(xm * xm)
    var = cnt * sxx - sx * sx
    slope = (cnt * sxy - sx * sy) / var
    est = pl.when((cnt >= math.ceil(n / 2)) & (var > 0)).then(slope).otherwise(None)
    return _finite(windowed(est, n + 1))


# --------------------------------------------------------------------------- elementwise


def abs_(x: pl.Expr) -> pl.Expr:
    """`abs(x)`."""
    return x.abs()


def min_(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """Elementwise min; null if either is null (unlike `pl.min_horizontal`)."""
    return pl.when(a.is_null() | b.is_null()).then(None).when(a <= b).then(a).otherwise(b)


def max_(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """Elementwise max; null if either is null."""
    return pl.when(a.is_null() | b.is_null()).then(None).when(a >= b).then(a).otherwise(b)


def log(x: pl.Expr) -> pl.Expr:
    """Natural log; x ≤ 0 → null."""
    return _finite(pl.when(x > 0).then(x.log()).otherwise(None))


def sqrt(x: pl.Expr) -> pl.Expr:
    """Square root; x < 0 → null."""
    return _finite(pl.when(x >= 0).then(x.sqrt()).otherwise(None))


def sign(x: pl.Expr) -> pl.Expr:
    """−1, 0 or 1 (Float64)."""
    return pl.when(x > 0).then(1.0).when(x < 0).then(-1.0).when(x == 0).then(0.0)


def if_else(cond: pl.Expr, a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """`a` where cond is true, `b` where false, null where cond is null (never decide on null)."""
    return pl.when(cond.is_null()).then(None).when(cond).then(a).otherwise(b)


def coalesce(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    """`x` where `x` is not null, else `y` (elementwise; null only if both are null)."""
    return pl.when(x.is_null()).then(y).otherwise(x)


__all__ = [
    "BETA_MIN_WINDOW",
    "abs_",
    "coalesce",
    "atr",
    "beta",
    "ema",
    "ew_weights",
    "ew_window",
    "if_else",
    "log",
    "max_",
    "min_",
    "rsi",
    "sign",
    "sqrt",
    "true_range",
    "volatility",
    "zscore",
]
