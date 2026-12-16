"""Split/dividend adjustment factors and per-bar features as of the close of t (spec §6, D-012).

Pure functions on Polars frames; no I/O, no clocks, deterministic.

Conventions (per `sid`, sorted by `session`):

* split ratio `r_E = split_to / split_from` (new shares per old share), ex-date `E`;
* split factor `S(d) = Π_{E > d} 1/r_E`; `x_sa = x·S` for O/H/L/C; `volume_sa = volume / S`;
* dividend factor `f_X = 1 − c / (close(p)·S(p)/S(X))` for cash `c` (raw basis at X) and the
  sid's previous bar `p < X`; `D(d) = Π_{X > d} f_X`; `close_tr = close_sa·D`.

Raw vs adjusted. `open, high, low, close, volume` stay RAW (as traded); universe filters such
as `price > 5` and dollar-volume features (`adv20_usd`, `mdv20_usd`) use raw values only and are
therefore exactly point-in-time. `*_sa`, `close_tr`, `sma20_tr`, `adv20_sh_sa` are
back-adjusted to the *last* session of the loaded window.

Why the back-adjustment is lookahead-safe. An event dated `E > t` multiplies `S` (or `D`) of
*every* date `d ≤ t` by the same constant `1/r_E` (or `f_E`). Hence any ratio of adjusted
values whose dates are all ≤ t (`close_tr(t)/sma20_tr(t)`, `close_tr(t)/close_tr(t−1)`,
`adv20_sh_sa(t)/volume_sa(t)`, …) is identical whether or not data after t is loaded. The
inputs of `f_X` for `X ≤ t` are `close(p)` with `p < X` and `S(p)/S(X) = Π_{p < E ≤ X} 1/r_E`,
both known by X. Absolute adjusted levels (`close_sa`, `S`, `sma20_tr`, …) DO depend on later
events: strategy logic may use only raw values and such ratios. `test_bars.py` T-LA-1 enforces
this (truncation invariance) and shows the absolute levels really do move.
Equality is exact in real arithmetic; in floats ratios agree to ~1e-12 relative, so a signal
lying within that distance of a threshold may flip — not a lookahead.

Rolling windows run over the sid's own bars (backward-looking, include t); with
`warmup_sessions ≥ max_span_sessions − 1` sessions prepended, a year chunk yields the same
features as the full history (left-truncation invariance, also tested).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import NamedTuple

import polars as pl

from trdl.config import EngineConfig

_DEFAULTS = EngineConfig()

FEATURE_COLUMNS: tuple[str, ...] = (
    "sid",
    "session",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "S",
    "D",
    "close_sa",
    "close_tr",
    "sma20_tr",
    "adv20_usd",
    "mdv20_usd",
    "adv20_sh_sa",
)

FLAG_SCHEMA: dict[str, pl.DataType] = {
    "kind": pl.Utf8(),  # "split" | "dividend"
    "sid": pl.Utf8(),
    "date": pl.Date(),  # execution_date / ex_date
    "value": pl.Float64(),  # ratio / cash_amount
    "factor": pl.Float64(),  # f_X when it could be computed
    "reason": pl.Utf8(),
}
"""Reasons — split: `bad_ratio` (null/≤0/non-finite), `duplicate` (same sid, date, ratio; one
copy applied), `conflict` (same sid+date, different ratios; none applied). Dividend:
`non_usd`, `bad_amount` (null/≤0), `duplicate` (same sid, ex_date, amount; one applied),
`no_prev_bar` (no bar of the sid before X), `factor_le_min` (f_X ≤ min_factor)."""


APPLIED_SCHEMA: dict[str, pl.DataType] = {
    "kind": pl.Utf8(),  # "split" | "dividend"
    "sid": pl.Utf8(),
    "date": pl.Date(),  # execution_date / ex_date
    "value": pl.Float64(),  # split ratio r / total USD cash per share on that ex-date
    "factor": pl.Float64(),  # 1/r / f_X
}
"""D-034: the corporate actions `adjust` actually used (single source of truth for the
portfolio). One row per (kind, sid, date): duplicate splits appear once, distinct dividends
on one ex-date are summed. Only sids present in `bars`."""


class Adjusted(NamedTuple):
    """`bars`: input bars + `S, D, open_sa, high_sa, low_sa, close_sa, close_tr, volume_sa`,
    sorted by (sid, session). `flags`: corporate actions NOT applied (schema `FLAG_SCHEMA`).
    `applied`: corporate actions applied (schema `APPLIED_SCHEMA`, D-034)."""

    bars: pl.DataFrame
    flags: pl.DataFrame
    applied: pl.DataFrame


# --------------------------------------------------------------------------- helpers


def to_raw_shares[T: (float, pl.Expr, pl.Series)](adj: T, S_f: T | float) -> T:  # noqa: N803
    """Adjusted share quantity → raw shares on session f: `adj · S(f)` (§6)."""
    return adj * S_f  # type: ignore[return-value,operator]


def to_raw_price[T: (float, pl.Expr, pl.Series)](adj: T, S_f: T | float) -> T:  # noqa: N803
    """Adjusted price → raw price on session f: `adj / S(f)` (§6)."""
    return adj / S_f  # type: ignore[return-value,operator]


def drop_bad_bars(bars: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """Drop rows with null/non-positive O/H/L/C or `high < low` (§4) -> (kept, n_dropped)."""
    px = ("open", "high", "low", "close")
    ok = pl.all_horizontal([pl.col(c).is_not_null() & (pl.col(c) > 0) for c in px]) & (
        pl.col("high") >= pl.col("low")
    )
    kept = bars.filter(ok)
    return kept, bars.height - kept.height


def _flags(df: pl.DataFrame, kind: str, date: str, value: str, reason: str) -> pl.DataFrame:
    factor = pl.col("f") if "f" in df.columns else pl.lit(None, pl.Float64)
    return df.select(
        pl.lit(kind).alias("kind"),
        pl.col("sid").cast(pl.Utf8),
        pl.col(date).cast(pl.Date).alias("date"),
        pl.col(value).cast(pl.Float64).alias("value"),
        factor.cast(pl.Float64).alias("factor"),
        pl.lit(reason).alias("reason"),
    )


def _reverse_cumprod(events: pl.DataFrame, date: str, factor: str) -> pl.DataFrame:
    """Per sid: `cum = Π factor over events with date ≥ this event's date`."""
    return (
        events.sort(["sid", date], descending=[False, True])
        .with_columns(pl.col(factor).cum_prod().over("sid").alias("cum"))
        .select("sid", date, "cum")
        .sort(["sid", date])
    )


def _factor_after(
    left: pl.DataFrame, left_on: str, cum: pl.DataFrame, cum_on: str, out: str
) -> pl.DataFrame:
    """Attach `out = Π factor over events strictly after left_on` (1 if none)."""
    joined = left.sort(["sid", left_on]).join_asof(
        cum.rename({cum_on: "_ev"}),
        left_on=left_on,
        right_on="_ev",
        by="sid",
        strategy="forward",
        allow_exact_matches=False,
        check_sortedness=False,
    )
    return joined.with_columns(pl.col("cum").fill_null(1.0).alias(out)).drop("cum", "_ev")


# --------------------------------------------------------------------------- splits


def _clean_splits(splits: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    s = splits.filter(pl.col("sid").is_not_null())
    if "ratio" not in s.columns:
        s = s.with_columns((pl.col("split_to") / pl.col("split_from")).alias("ratio"))
    s = s.select(
        pl.col("sid").cast(pl.Utf8),
        pl.col("execution_date").cast(pl.Date),
        pl.col("ratio").cast(pl.Float64),
    )
    good = pl.col("ratio").is_not_null() & pl.col("ratio").is_finite() & (pl.col("ratio") > 0)
    flags = [_flags(s.filter(~good), "split", "execution_date", "ratio", "bad_ratio")]
    s = s.filter(good).with_columns(
        pl.len().over("sid", "execution_date", "ratio").alias("_n_same"),
        pl.col("ratio").n_unique().over("sid", "execution_date").alias("_n_ratios"),
    )
    conflict = s.filter(pl.col("_n_ratios") > 1)
    flags.append(_flags(conflict, "split", "execution_date", "ratio", "conflict"))
    s = s.filter(pl.col("_n_ratios") == 1)
    dup = s.filter(pl.col("_n_same") > 1).unique(["sid", "execution_date"], keep="first")
    flags.append(_flags(dup, "split", "execution_date", "ratio", "duplicate"))
    s = s.unique(["sid", "execution_date"], keep="first").drop("_n_same", "_n_ratios")
    s = s.with_columns((1.0 / pl.col("ratio")).alias("inv"))
    return s.sort(["sid", "execution_date"]), pl.concat(flags)


# --------------------------------------------------------------------------- dividends


def _dividend_factors(
    dividends: pl.DataFrame,
    bars_s: pl.DataFrame,
    split_cum: pl.DataFrame,
    min_factor: float,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    v = dividends.filter(pl.col("sid").is_not_null())
    if "currency" not in v.columns:
        v = v.with_columns(pl.lit("USD").alias("currency"))
    v = v.select(
        pl.col("sid").cast(pl.Utf8),
        pl.col("ex_date").cast(pl.Date),
        pl.col("cash_amount").cast(pl.Float64),
        pl.col("currency").cast(pl.Utf8),
    )
    flags = []
    usd = pl.col("currency").str.to_uppercase() == "USD"
    flags.append(
        _flags(v.filter(~usd.fill_null(False)), "dividend", "ex_date", "cash_amount", "non_usd")
    )
    v = v.filter(usd.fill_null(False))
    good = pl.col("cash_amount").is_not_null() & pl.col("cash_amount").is_finite()
    good = good & (pl.col("cash_amount") > 0)
    flags.append(_flags(v.filter(~good), "dividend", "ex_date", "cash_amount", "bad_amount"))
    v = v.filter(good).with_columns(pl.len().over("sid", "ex_date", "cash_amount").alias("_n"))
    dup = v.filter(pl.col("_n") > 1).unique(["sid", "ex_date", "cash_amount"], keep="first")
    flags.append(_flags(dup, "dividend", "ex_date", "cash_amount", "duplicate"))
    v = v.unique(["sid", "ex_date", "cash_amount"], keep="first").drop("_n")
    # Distinct dividends on one ex-date (e.g. regular + special) combine: f = 1 − Σc / P.
    v = v.group_by("sid", "ex_date").agg(pl.col("cash_amount").sum()).sort(["sid", "ex_date"])

    prev = bars_s.select("sid", pl.col("session").alias("_p"), pl.col("close").alias("_cp"), "S")
    v = v.join_asof(
        prev.sort(["sid", "_p"]),
        left_on="ex_date",
        right_on="_p",
        by="sid",
        strategy="backward",
        allow_exact_matches=False,
        check_sortedness=False,
    ).rename({"S": "_Sp"})
    v = _factor_after(v, "ex_date", split_cum, "execution_date", "_Sx")
    # Previous close expressed in X's raw basis: close(p)·S(p)/S(X).
    v = v.with_columns(
        (1.0 - pl.col("cash_amount") / (pl.col("_cp") * pl.col("_Sp") / pl.col("_Sx"))).alias("f")
    )
    flags.append(
        _flags(
            v.filter(pl.col("_p").is_null()), "dividend", "ex_date", "cash_amount", "no_prev_bar"
        )
    )
    v = v.filter(pl.col("_p").is_not_null())
    low = v.filter(pl.col("f") <= min_factor)
    flags.append(_flags(low, "dividend", "ex_date", "cash_amount", "factor_le_min"))
    v = v.filter(pl.col("f") > min_factor).select("sid", "ex_date", "cash_amount", "f")
    return v.sort(["sid", "ex_date"]), pl.concat(flags)


# --------------------------------------------------------------------------- public API


def adjust(
    bars: pl.DataFrame,
    splits: pl.DataFrame,
    dividends: pl.DataFrame,
    *,
    min_factor: float = _DEFAULTS.dividend_min_factor,
) -> Adjusted:
    """Add split/dividend factors and adjusted columns to raw bars (§6).

    `bars`: one row per (sid, session) with raw `open, high, low, close, volume` (> 0; clean
    with `drop_bad_bars` first); extra columns pass through. `splits`: `sid, execution_date`
    and `ratio` (or `split_from, split_to`). `dividends`: `sid, ex_date, cash_amount` and
    optional `currency` (default USD). Rows with null `sid` are ignored (unmapped; reported
    by identity). Factors use only events of the same sid, over the loaded window.
    """
    if bars.select(pl.struct("sid", "session").is_duplicated().any()).item():
        raise ValueError("bars must have one row per (sid, session)")
    if bars.select((pl.col("close").is_null() | (pl.col("close") <= 0)).any()).item():
        raise ValueError("bars contain null/non-positive close; use drop_bad_bars first")

    sp, split_flags = _clean_splits(splits)
    split_cum = _reverse_cumprod(sp, "execution_date", "inv")
    b = bars.with_columns(pl.col("sid").cast(pl.Utf8), pl.col("session").cast(pl.Date))
    b = _factor_after(b, "session", split_cum, "execution_date", "S")

    dv, div_flags = _dividend_factors(dividends, b, split_cum, min_factor)
    div_cum = _reverse_cumprod(dv, "ex_date", "f")
    b = _factor_after(b, "session", div_cum, "ex_date", "D")

    b = b.with_columns(
        *((pl.col(c) * pl.col("S")).alias(f"{c}_sa") for c in ("open", "high", "low", "close"))
    )
    b = b.with_columns(
        (pl.col("close_sa") * pl.col("D")).alias("close_tr"),
        (pl.col("volume") / pl.col("S")).alias("volume_sa"),
    )
    lead = list(bars.columns)
    tail = ["S", "D", "open_sa", "high_sa", "low_sa", "close_sa", "close_tr", "volume_sa"]
    out = b.select(*lead, *tail).sort(["sid", "session"])
    flags = pl.concat([split_flags, div_flags]).cast(FLAG_SCHEMA)  # type: ignore[arg-type]
    present = b.select(pl.col("sid").unique())
    applied = pl.concat(
        [
            sp.select(
                pl.lit("split").alias("kind"),
                "sid",
                pl.col("execution_date").alias("date"),
                pl.col("ratio").alias("value"),
                pl.col("inv").alias("factor"),
            ),
            dv.select(
                pl.lit("dividend").alias("kind"),
                "sid",
                pl.col("ex_date").alias("date"),
                pl.col("cash_amount").alias("value"),
                pl.col("f").alias("factor"),
            ),
        ]  # fmt: skip
    ).cast(APPLIED_SCHEMA)  # type: ignore[arg-type]
    applied = applied.join(present, on="sid", how="semi").sort(["kind", "sid", "date"])
    return Adjusted(out, flags.sort(["kind", "sid", "date", "reason"]), applied)


def features(
    adjusted: pl.DataFrame,
    sessions: pl.Series | Sequence[dt.date],
    *,
    window_bars: int = _DEFAULTS.feature_window_bars,
    max_span_sessions: int = _DEFAULTS.feature_max_span_sessions,
) -> pl.DataFrame:
    """Features as of the close of each bar's session t (§6), columns `FEATURE_COLUMNS`.

    Windows are the sid's last `window_bars` bars incl. t (never later bars). Rolling features
    are null unless the `window_bars`-th most recent bar lies within the last
    `max_span_sessions` sessions of the calendar `sessions` (i.e. its session index is
    > idx(t) − max_span_sessions). Every bar session must be in `sessions`.
    """
    cal = pl.DataFrame({"session": pl.Series(list(sessions), dtype=pl.Date)})
    cal = cal.unique().sort("session").with_row_index("_sidx")
    df = adjusted.join(cal, on="session", how="left")
    if df.select(pl.col("_sidx").is_null().any()).item():
        raise ValueError("bar session missing from the session calendar")
    w = window_bars
    df = df.sort(["sid", "session"]).with_columns(
        (pl.col("_sidx").cast(pl.Int64) - pl.col("_sidx").cast(pl.Int64).shift(w - 1).over("sid"))
        .lt(max_span_sessions)
        .fill_null(False)
        .alias("_ok"),
        (pl.col("close") * pl.col("volume")).alias("_dv"),
    )

    def roll(expr: pl.Expr, name: str) -> pl.Expr:
        return pl.when(pl.col("_ok")).then(expr.over("sid")).otherwise(None).alias(name)

    df = df.with_columns(
        roll(pl.col("close_tr").rolling_mean(w, min_samples=w), "sma20_tr"),
        roll(pl.col("_dv").rolling_mean(w, min_samples=w), "adv20_usd"),
        roll(pl.col("_dv").rolling_median(w, min_samples=w), "mdv20_usd"),
        roll(pl.col("volume_sa").rolling_mean(w, min_samples=w), "adv20_sh_sa"),
    )
    return df.select(FEATURE_COLUMNS)
