"""Per-session cross-sectional primitives and the `of()` broadcast (spec M2 §5, §6).

Frame contract: same as `timeseries` — one row per (sid, session) **for which the sid has a bar**,
sorted by (`sid`, `session`) (`timeseries.with_session_index`), with raw `close` present.

The *set* of a session is the rows of that session where

* `mask` is true (null ⇒ false). The caller passes the point-in-time set: the rule's universe
  inside `entry`/`exit`/`size`, the base set inside `universe.where`. The mask itself must be
  built from data dated ≤ t only (D-031 `securities_asof`, price/liquidity filters at t);
* the sid has a bar at t (`close` not null) — enforced here as well, so a row of a dense grid for
  a security that is not yet listed or already delisted can never join the set even if the mask
  is sloppy.

Invariants.

* **No lookahead / PIT universe.** Every statistic is `.over("session")`: the value at t reads
  only rows of session t, i.e. only securities that are members at t. Securities that list later
  or delisted earlier have no member row at t and cannot influence it. Truncating the data after
  t leaves values at t unchanged (exactly, given the same input values at t).
* **Nulls.** A member whose `x` is null or non-finite is excluded from the statistic (`m` counts
  only finite values) and its own per-row result (`rank`, `percentile`, `xs_zscore`,
  `winsorize`) is null.
  Rows outside the set get null per-row results. Non-finite results → null.
* **Determinism / ties.** `rank` is the ascending *average* rank (ties share the mean of their
  ordinal positions), which does not depend on row order, so no arbitrary tie-break exists.
  Sums (mean, stdev) are taken in frame order, which the contract fixes to sid order; results are
  therefore bit-reproducible run to run (and equal to any permutation up to float round-off).
* **Broadcasts** (`xs_mean`, `xs_median`, `universe_count`) put the session's value on every
  row of the session, members or not (the compiler only reads member rows).
* **Groups** (`by`). Partition `(session, round(g))`; `g` is itself a value at (sid, t)
  computed before the statistic, so grouping reads nothing outside session t either. A row whose
  key is null is in no group and gets null; group-size rules apply per group.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from trdl.data.identity import map_dates

SESSION = "session"
SID = "sid"


# --------------------------------------------------------------------------- set helpers


def _mask(mask: str | pl.Expr) -> pl.Expr:
    m = pl.col(mask) if isinstance(mask, str) else mask
    return m.fill_null(False) & pl.col("close").is_not_null()


def _member_values(x: pl.Expr, mask: str | pl.Expr) -> pl.Expr:
    """`x` (Float64) on members with a finite value, null elsewhere."""
    xf = x.cast(pl.Float64)
    return pl.when(_mask(mask) & xf.is_finite()).then(xf).otherwise(None)


def _finite(expr: pl.Expr) -> pl.Expr:
    return pl.when(expr.is_finite()).then(expr).otherwise(None)


def group_key(g: pl.Expr) -> pl.Expr:
    """Integer group key ``round(g)`` (Int64); null/non-finite/out-of-range `g` → null."""
    gf = g.cast(pl.Float64)
    return pl.when(gf.is_finite()).then(gf.round(0)).otherwise(None).cast(pl.Int64, strict=False)


def _part(by: pl.Expr | None) -> list[str | pl.Expr]:
    """Window partition: the session, plus the group key when grouped."""
    return [SESSION] if by is None else [SESSION, group_key(by)]


def _grouped(out: pl.Expr, by: pl.Expr | None) -> pl.Expr:
    """Null where the group key is null (a row without a group gets no value)."""
    return out if by is None else pl.when(group_key(by).is_null()).then(None).otherwise(out)


def _m(v: pl.Expr, by: pl.Expr | None = None) -> pl.Expr:
    """Number of members with a finite value in the session (group) (Float64)."""
    return v.count().over(_part(by)).cast(pl.Float64)


# --------------------------------------------------------------------------- functions
#
# Every function takes an optional ``by``: the statistic is then computed within each
# group of equal ``round(by)`` of the session, over the same set; rows with a null key → null.
# ``by=None`` is exactly the ungrouped M2 expression (no extra partition column).


def rank(x: pl.Expr, mask: str | pl.Expr, by: pl.Expr | None = None) -> pl.Expr:
    """Ascending average rank among the session's set (1 = smallest; ties share the mean rank)."""
    out = _member_values(x, mask).rank("average").over(_part(by)).cast(pl.Float64)
    return _grouped(out, by)


def percentile(x: pl.Expr, mask: str | pl.Expr, by: pl.Expr | None = None) -> pl.Expr:
    """`(rank_avg − 1)/(m − 1)` in [0, 1]; m = finite members in the session; m = 1 → 0.5."""
    v = _member_values(x, mask)
    r = v.rank("average").over(_part(by)).cast(pl.Float64)
    m = _m(v, by)
    out = (
        pl.when(r.is_null())
        .then(None)
        .when(m == 1.0)
        .then(pl.lit(0.5))
        .otherwise((r - 1.0) / (m - 1.0))
    )
    return _grouped(out, by)


def xs_mean(x: pl.Expr, mask: str | pl.Expr, by: pl.Expr | None = None) -> pl.Expr:
    """Mean of `x` over the session's finite members, broadcast to every row of the session."""
    return _grouped(_finite(_member_values(x, mask).mean().over(_part(by))), by)


def xs_median(x: pl.Expr, mask: str | pl.Expr, by: pl.Expr | None = None) -> pl.Expr:
    """Median of `x` over the session's finite members, broadcast to every row of the session."""
    return _grouped(_finite(_member_values(x, mask).median().over(_part(by))), by)


def xs_zscore(x: pl.Expr, mask: str | pl.Expr, by: pl.Expr | None = None) -> pl.Expr:
    """`(x − mean)/stdev` (ddof 1) across the session's finite members; m < 3 or stdev 0 → null."""
    v = _member_values(x, mask)
    mean = v.mean().over(_part(by))
    sd = v.std(ddof=1).over(_part(by))
    z = pl.when((_m(v, by) >= 3.0) & (sd > 0.0)).then((v - mean) / sd).otherwise(None)
    return _grouped(_finite(z), by)


WINSOR_P_MIN = 0.0  # exclusive
WINSOR_P_MAX = 0.5  # exclusive


def winsorize(x: pl.Expr, mask: str | pl.Expr, by: pl.Expr | None = None, *, p: float) -> pl.Expr:
    """`x` clipped to `[q(p), q(1 − p)]` of the session's (group's) finite members (L4).

    `q` is the *linear-interpolation* quantile of the m finite member values sorted ascending
    (Polars ``quantile(·, "linear")``, = numpy's default / Hyndman–Fan type 7): position
    ``h = (m − 1)·q`` (0-based), value ``v[⌊h⌋] + (h − ⌊h⌋)·(v[⌊h⌋+1] − v[⌊h⌋])``. Order-free,
    hence deterministic. No minimum group size: m = 1 returns the value itself, m = 2 pulls
    both ends towards each other by p of their gap. ``0 < p < 0.5`` (checked by the DSL
    checker, E309; re-checked here). Output has `x`'s dimension; non-members, null/non-finite
    `x` and null group keys → null. Same-session only, so truncation after t leaves t unchanged.
    """
    if not WINSOR_P_MIN < p < WINSOR_P_MAX:
        raise ValueError(f"winsorize: p must be in (0, 0.5), got {p}")
    v = _member_values(x, mask)
    lo = v.quantile(p, "linear").over(_part(by))
    hi = v.quantile(1.0 - p, "linear").over(_part(by))
    return _grouped(_finite(v.clip(lo, hi)), by)


def universe_count(mask: str | pl.Expr, by: pl.Expr | None = None) -> pl.Expr:
    """Size of the session's set (members with a bar), broadcast to every row. Float64."""
    return _grouped(_mask(mask).cast(pl.Float64).sum().over(_part(by)), by)


# --------------------------------------------------------------------------- of() broadcast


def resolve_ticker(
    ticker_map: pl.DataFrame, ticker: str, sessions: pl.Series | list[dt.date]
) -> pl.DataFrame:
    """(`session`, `sid`) — the sid that carries `ticker` at each session (null if none).

    Uses the date-ranged identity `ticker_map` (D-004): each session gets its own sid, so a
    ticker that was re-assigned to another security switches sid on the re-assignment date.
    """
    s = pl.Series(SESSION, list(sessions), dtype=pl.Date).unique().sort()
    df = pl.DataFrame({SESSION: s, "ticker": pl.Series([ticker] * s.len(), dtype=pl.String)})
    return map_dates(ticker_map, df, SESSION, SID).select(SESSION, SID)


def broadcast_of(
    frame: pl.DataFrame,
    ticker: str,
    value_col: str,
    ticker_map: pl.DataFrame,
    out: str | None = None,
) -> pl.DataFrame:
    """`of("TICKER", expr)`: add column `out` (default `of_<ticker>_<value_col>`) holding, on every
    row of session t, `value_col` of the sid that has PIT ticker `ticker` at t.

    Null when no sid carries the ticker at t or that sid has no row at t. `value_col` must already
    be computed on `frame` (the inner expression, evaluated per sid with its own staleness), and
    `frame` must contain the target sid's rows — pass the base frame, not a universe-filtered one.
    Same-session only: nothing dated ≠ t is read. Row order of `frame` is preserved.
    """
    name = out or f"of_{ticker}_{value_col}"
    target = resolve_ticker(ticker_map, ticker, frame.get_column(SESSION))
    vals = target.join(frame.select(SID, SESSION, value_col), on=[SID, SESSION], how="left").select(
        SESSION, pl.col(value_col).alias(name)
    )
    return (
        frame.with_row_index("_row_of")
        .join(vals, on=SESSION, how="left")
        .sort("_row_of")
        .drop("_row_of")
    )


__all__ = [
    "broadcast_of",
    "group_key",
    "percentile",
    "rank",
    "resolve_ticker",
    "universe_count",
    "winsorize",
    "xs_mean",
    "xs_median",
    "xs_zscore",
]
