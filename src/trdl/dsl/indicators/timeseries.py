"""Per-sid time-series window primitives for the DSL (spec M2 §5, §6).

Every function maps `pl.Expr` inputs to a `pl.Expr` evaluated over a frame that is

* sorted by (`sid`, `session`) with one row per (sid, session) — windows run in frame order;
* carries `_sidx`, the session's index in the data calendar (see `with_session_index`);
* carries the `engine.bars.adjust` columns (`open..volume` raw, `S`, `D`, `*_sa`, `close_tr`,
  `volume_sa`).

Invariants.

* **No lookahead.** Windows are the sid's last `w` bars incl. t (`rolling_*`, `shift(n ≥ 0)`);
  nothing reads a later row. Absolute adjusted levels change when later corporate actions are
  loaded, but every value returned here is either a ratio of adjusted values dated ≤ t, a raw
  value at t, or an adjusted-space price level that the compiler only uses in ratios or after
  `to_asof_price` (D-025). Truncating the data after t leaves values at t unchanged up to float
  round-off of the common factor (D-026).
* **Staleness (P-3).** `windowed(expr, w)` is the single place that applies the rule: the value
  is null unless the sid's w-th most recent bar has `_sidx > _sidx(t) − ceil(1.5·w)`. A lag
  `x[n]` is a window of n+1 bars. This gives exact left-truncation invariance: a chunk with
  `ceil(1.5·(warmup+1))` sessions prepended equals the full-history computation.
* **Nulls.** A window containing a null is null (`min_samples = w`); non-finite float results
  are null; boolean windows (`count/any/all`) count null as false.
* **Price space (§6).** Price nodes are computed in total-return-adjusted space
  (`open/high/low_tr = *_sa·D`, `close_tr`). `to_asof_price` converts an adjusted level to as-of-t
  raw units (`x·close/close_tr`, same operation order as M1 `point_in_time`, so `sma(close, 20)`
  equals M1 `sma20` bit for bit). Shares are restated with `to_asof_shares` (`volume_sa·S(t)`).
  Dollar volume is raw and needs no restating.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence

import polars as pl

SID = "sid"
SIDX = "_sidx"

# --------------------------------------------------------------------------- session index


def with_session_index(df: pl.DataFrame, sessions: pl.Series | Sequence[dt.date]) -> pl.DataFrame:
    """Attach `_sidx` (0-based index of the session in the calendar) and sort by (sid, session).

    Raises `ValueError` if a bar's session is missing from `sessions`.
    """
    cal = pl.DataFrame({"session": pl.Series(list(sessions), dtype=pl.Date)})
    cal = cal.unique().sort("session").with_row_index(SIDX)
    out = df.join(cal.with_columns(pl.col(SIDX).cast(pl.Int64)), on="session", how="left")
    if out.select(pl.col(SIDX).is_null().any()).item():
        raise ValueError("bar session missing from the session calendar")
    return out.sort([SID, "session"])


# --------------------------------------------------------------------------- staleness core


def max_span(w: int) -> int:
    """Sessions a window of `w` bars may span: `ceil(1.5·w)` (P-3; w=20 → 30 as in M1)."""
    _check_window(w)
    return math.ceil(1.5 * w)


def fresh(w: int) -> pl.Expr:
    """True iff the sid has ≥ w bars and its w-th most recent bar is within `max_span(w)` sessions.

    Never null (missing history → False).
    """
    sidx = pl.col(SIDX).cast(pl.Int64)
    span = sidx - sidx.shift(w - 1).over(SID)
    return span.lt(max_span(w)).fill_null(False)


def windowed(expr: pl.Expr, w: int) -> pl.Expr:
    """Evaluate a per-sid window expression of `w` bars, applying the staleness rule once.

    `expr` is written for a single sid's series (e.g. `x.rolling_mean(w, min_samples=w)`); this
    helper adds `.over("sid")` and nulls the result when the window is stale (P-3).
    """
    return pl.when(fresh(w)).then(expr.over(SID)).otherwise(None)


def _check_window(n: int, minimum: int = 1) -> None:
    if isinstance(n, bool) or not isinstance(n, int) or n < minimum:
        raise ValueError(f"window must be an integer ≥ {minimum}, got {n!r}")


def _per_row(x: pl.Expr) -> pl.Expr:
    """Broadcast `x` to one value per row, so a literal input (e.g. `pl.lit(2.5)`) can be
    shifted/rolled like a column instead of collapsing to a length-1 series."""
    return pl.when(pl.col(SIDX).is_not_null()).then(x)


def _finite(expr: pl.Expr) -> pl.Expr:
    """Non-finite float → null (§6)."""
    return pl.when(expr.is_finite()).then(expr).otherwise(None)


# --------------------------------------------------------------------------- price space


def adj_close() -> pl.Expr:
    """Total-return-adjusted close `close_tr` (adjusted price space)."""
    return pl.col("close_tr")


def adj_open() -> pl.Expr:
    """Adjusted open `open_sa·D`."""
    return pl.col("open_sa") * pl.col("D")


def adj_high() -> pl.Expr:
    """Adjusted high `high_sa·D`."""
    return pl.col("high_sa") * pl.col("D")


def adj_low() -> pl.Expr:
    """Adjusted low `low_sa·D`."""
    return pl.col("low_sa") * pl.col("D")


def adj_volume() -> pl.Expr:
    """Split-adjusted share volume `volume_sa` (adjusted share space)."""
    return pl.col("volume_sa")


def dollar_volume() -> pl.Expr:
    """Raw dollar volume `close·volume` at t (dollars need no restating)."""
    return pl.col("close") * pl.col("volume")


def k_factor() -> pl.Expr:
    """`k(t) = close/close_tr`: adjusted price → as-of-t raw units."""
    return pl.col("close") / pl.col("close_tr")


def to_asof_price(adjusted: pl.Expr) -> pl.Expr:
    """Adjusted price level → as-of-t raw units: `x·close/close_tr` (M1 `point_in_time` order)."""
    return _finite(adjusted * pl.col("close") / pl.col("close_tr"))


def to_asof_shares(adjusted: pl.Expr) -> pl.Expr:
    """Adjusted share quantity (`volume_sa` space) → today's raw share units: `x·S(t)`."""
    return _finite(adjusted * pl.col("S"))


# --------------------------------------------------------------------------- window functions


def lag(x: pl.Expr, n: int) -> pl.Expr:
    """`x[n]`: value n bars back (window of n+1 bars, so stale across long halts). n ≥ 1."""
    _check_window(n)
    return windowed(_per_row(x).shift(n), n + 1)


def sma(x: pl.Expr, n: int) -> pl.Expr:
    """Mean of the last n bars."""
    _check_window(n)
    return _finite(windowed(_per_row(x).rolling_mean(n, min_samples=n), n))


def stdev(x: pl.Expr, n: int) -> pl.Expr:
    """Sample standard deviation (ddof 1) of the last n bars, n ≥ 2."""
    _check_window(n, 2)
    return _finite(windowed(_per_row(x).rolling_std(n, min_samples=n, ddof=1), n))


def highest(x: pl.Expr, n: int) -> pl.Expr:
    """Max of the last n bars (DSL default x = adjusted high)."""
    _check_window(n)
    return windowed(_per_row(x).rolling_max(n, min_samples=n), n)


def lowest(x: pl.Expr, n: int) -> pl.Expr:
    """Min of the last n bars (DSL default x = adjusted low)."""
    _check_window(n)
    return windowed(_per_row(x).rolling_min(n, min_samples=n), n)


def total_return(n: int) -> pl.Expr:
    """`return(n)`: `close_tr(t)/close_tr(t−n) − 1`; n = 0 → 0 (null where close_tr is null).

    n = 0 is allowed because a swept lookback may reach 0 (e.g. `return(lookback) −
    return(skip)` with `skip` in 0..42, spec §12).
    """
    if n == 0:
        return _finite(adj_close() / adj_close() - 1.0)
    return _finite(adj_close() / lag(adj_close(), n) - 1.0)


def log_return(n: int) -> pl.Expr:
    """`ln(close_tr(t)/close_tr(t−n))`; non-positive ratio → null; n = 0 → 0."""
    ratio = adj_close() / (adj_close() if n == 0 else lag(adj_close(), n))
    return _finite(pl.when(ratio > 0).then(ratio.log()).otherwise(None))


def avg_dollar_volume(n: int) -> pl.Expr:
    """Mean raw `close·volume` over n bars (n=20 ≡ M1 `adv20_usd`, bit-identical)."""
    _check_window(n)
    return windowed(dollar_volume().rolling_mean(n, min_samples=n), n)


def median_dollar_volume(n: int) -> pl.Expr:
    """Median raw `close·volume` over n bars (n=20 ≡ M1 `mdv20_usd`)."""
    _check_window(n)
    return windowed(dollar_volume().rolling_median(n, min_samples=n), n)


def avg_volume(n: int) -> pl.Expr:
    """Mean volume over n bars in today's share units (`mean(volume_sa)·S(t)`)."""
    _check_window(n)
    return to_asof_shares(windowed(adj_volume().rolling_mean(n, min_samples=n), n))


def gap() -> pl.Expr:
    """`open_tr(t)/close_tr(t−1) − 1` (adjusted, so an ex-div day is no fake gap)."""
    return _finite(adj_open() / lag(adj_close(), 1) - 1.0)


def range_pct() -> pl.Expr:
    """`(high − low)/close` at t (raw; a same-bar ratio needs no adjustment)."""
    return _finite((pl.col("high") - pl.col("low")) / pl.col("close"))


def count(cond: pl.Expr, n: int) -> pl.Expr:
    """Number of bars where `cond` is true among the last n (null counts as false). Float64."""
    _check_window(n)
    hits = _per_row(cond).fill_null(False).cast(pl.Float64)
    return windowed(hits.rolling_sum(n, min_samples=n), n)


def any_(cond: pl.Expr, n: int) -> pl.Expr:
    """`count(cond, n) ≥ 1`."""
    return count(cond, n) >= 1.0


def all_(cond: pl.Expr, n: int) -> pl.Expr:
    """`count(cond, n) == n`."""
    return count(cond, n) == float(n)


def crosses_above(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """`a > b and a[1] <= b[1]` (Kleene: null if undecidable)."""
    return (a > b) & (lag(a, 1) <= lag(b, 1))


def crosses_below(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """`a < b and a[1] >= b[1]`."""
    return (a < b) & (lag(a, 1) >= lag(b, 1))


def days_since(cond: pl.Expr, max_bars: int = 252) -> pl.Expr:
    """Sessions (calendar index) since `cond` was last true, incl. t (0 if true at t). Float64.

    D-039 (looser rule, replaces the full-window staleness of P-3 for this function): looks at
    the sid's last `max_bars` bars **that exist** (a short history is fine) and, of those, only
    bars within `max_span(max_bars)` sessions of t. Null iff no such bar has `cond` true.
    Left-truncation invariant: every bar it may read lies within `ceil(1.5·max_bars)` sessions
    of t, which the inferred warmup (`max_bars` bars) always includes.
    """
    _check_window(max_bars)
    sidx = pl.col(SIDX).cast(pl.Float64)
    hit_sidx = pl.when(_per_row(cond).fill_null(False)).then(sidx).otherwise(None)
    last = hit_sidx.rolling_max(max_bars, min_samples=1).over(SID)
    recent = last > sidx - float(max_span(max_bars))
    return pl.when(recent).then(sidx - last).otherwise(None)


# --------------------------------------------------------------------------- calendar months

MONTH_RETURN_MAX = 24


def _month_index(d: pl.Expr) -> pl.Expr:
    return d.dt.year().cast(pl.Int64) * 12 + d.dt.month().cast(pl.Int64) - 1


def month_return(frame: pl.DataFrame, k: int, sessions: pl.Series | Sequence[dt.date]) -> pl.Series:
    """`month_return(k)` (spec M7 §9, P-M7-9): total return of calendar month `m = M(t) − k`,
    `close_tr(e(m)) / close_tr(e(m−1)) − 1`, one Float64 value per `frame` row (frame order).

    `e(m)` is the last data-calendar session of month m. Because k ≥ 1, month m ended before
    M(t) began: every session of month m is < t, so `e(m)` is decided by sessions ≤ t only
    (truncation-invariant; no future calendar). Null when the sid has no bar exactly on `e(m)`
    or `e(m−1)` (strict anchors, no fill-in), when the calendar has no session in month m or
    m−1 (incl. `e(m−1)` before the frame's history), or when the ratio is not finite. Both
    anchors are adjusted closes dated < t, so later corporate actions scale them alike
    (D-026). Implemented with joins on (sid, anchor session); `frame` needs `sid`, `session`,
    `close_tr`.
    """
    _check_window(k)
    if k > MONTH_RETURN_MAX:
        raise ValueError(f"month_return window must be ≤ {MONTH_RETURN_MAX}, got {k!r}")
    cal = pl.DataFrame({"session": pl.Series(list(sessions), dtype=pl.Date)}).unique()
    ends = cal.group_by(_month_index(pl.col("session")).alias("_mi")).agg(
        pl.col("session").max().alias("_end")
    )
    rows = frame.select(
        pl.col(SID).cast(pl.Utf8),
        (_month_index(pl.col("session").cast(pl.Date)) - k).alias("_m1"),
    ).with_columns((pl.col("_m1") - 1).alias("_m0"))
    px = frame.select(
        pl.col(SID).cast(pl.Utf8), pl.col("session").cast(pl.Date), pl.col("close_tr")
    )
    for leg in ("1", "0"):
        rows = rows.join(
            ends.rename({"_mi": f"_m{leg}", "_end": f"_e{leg}"}),
            on=f"_m{leg}",
            how="left",
            maintain_order="left",
        ).join(
            px.rename({"session": f"_e{leg}", "close_tr": f"_c{leg}"}),
            on=[SID, f"_e{leg}"],
            how="left",
            maintain_order="left",
        )
    out = rows.select(_finite(pl.col("_c1") / pl.col("_c0") - 1.0).alias("month_return"))
    return out.to_series().cast(pl.Float64)


__all__ = [
    "adj_close",
    "adj_high",
    "adj_low",
    "adj_open",
    "adj_volume",
    "all_",
    "any_",
    "avg_dollar_volume",
    "avg_volume",
    "count",
    "crosses_above",
    "crosses_below",
    "days_since",
    "dollar_volume",
    "fresh",
    "gap",
    "highest",
    "k_factor",
    "lag",
    "log_return",
    "lowest",
    "max_span",
    "median_dollar_volume",
    "month_return",
    "range_pct",
    "sma",
    "stdev",
    "to_asof_price",
    "to_asof_shares",
    "total_return",
    "windowed",
    "with_session_index",
]
