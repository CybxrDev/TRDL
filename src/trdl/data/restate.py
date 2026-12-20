"""Split restatement of share counts and per-share values into t's units (spec M7 §8, G8).

A share count (or per-share value) refers to its fact date `ref_date`. Its value in the units
of session t is

    value_t = value_ref · Π r_j   (mode "mul", share counts)
    value_t = value_ref / Π r_j   (mode "div", per-share values)

over the splits j of the row's sid with `ref_date < ex_date_j ≤ t`, where `r_j` is the share
ratio (2-for-1 → 2; reverse splits < 1; D-029 stock dividends included) of the APPLIED split
table (D-034: what `bars.adjust` applied, D-043 mismatches already excluded).

Invariants:
- **No lookahead.** Only splits with `ex_date ≤ t` enter row t, even when the table holds
  later splits (D-034 hands every chunk the full table): each row takes a backward as-of of
  the cumulative log ratio at its own `session`. Truncating the table after t never changes
  row t.
- **Suspects (D-044).** A missed-split candidate of any sid on the row's chain in
  `(ref_date, t]` makes the value null (`restate_suspect_null`). Never guessed.
- **Sid continuity (D-032).** `ref_sid` (optional column: the sid holding the CIK at
  `ref_date`) different from `sid` uses the splits of every sid on the successor chain
  `ref_sid → … → sid`; with no such chain the value is null (`restate_unlinked_null`).
- Pure and deterministic; the output is aligned with the input rows.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Literal

import polars as pl

Mode = Literal["mul", "div"]

MAX_CHAIN = 16
"""Longest successor chain followed (cycle/garbage guard)."""

NOTE_SUSPECT = "restate_suspect_null"
NOTE_UNLINKED = "restate_unlinked_null"
NOTE_FUTURE_REF = "restate_future_ref_null"


def _chain(start: str, end: str, successors: Mapping[str, str]) -> list[str] | None:
    """Sids from `start` to `end` following D-032 successor links, or None if not linked."""
    out, cur = [start], start
    while cur != end:
        nxt = successors.get(cur)
        if nxt is None or nxt in out or len(out) >= MAX_CHAIN:
            return None
        out.append(nxt)
        cur = nxt
    return out


def _cum_log(splits: pl.DataFrame) -> pl.DataFrame:
    """`sid, ex_date, cum`: cumulative log share ratio per sid over ex-dates (inclusive)."""
    if splits.select((~pl.col("ratio").is_finite() | (pl.col("ratio") <= 0)).any()).item():
        raise ValueError("split ratios must be finite and > 0")
    return (
        splits.select(
            pl.col("sid").cast(pl.Utf8),
            pl.col("ex_date").cast(pl.Date),
            pl.col("ratio").cast(pl.Float64).log().alias("lr"),
        )
        .group_by("sid", "ex_date")
        .agg(pl.col("lr").sum())
        .sort("sid", "ex_date")
        .with_columns(pl.col("lr").cum_sum().over("sid").alias("cum"))
        .select("sid", "ex_date", "cum")
    )


def _asof(rows: pl.DataFrame, cum: pl.DataFrame, on: str, name: str) -> pl.DataFrame:
    """Backward as-of of `cum` at `rows[on]` per `_csid` (0 when no split ≤ that date)."""
    right = cum.rename({"sid": "_csid", "ex_date": "_ex", "cum": name}).sort("_ex")
    return (
        rows.sort(on)
        .join_asof(
            right,
            left_on=on,
            right_on="_ex",
            by="_csid",
            strategy="backward",
            check_sortedness=False,
        )
        .drop("_ex")
        .with_columns(pl.col(name).fill_null(0.0))
    )


def restate(
    values: pl.DataFrame,
    splits: pl.DataFrame,
    suspects: pl.DataFrame | None,
    successors: Mapping[str, str] | None = None,
    mode: Mode = "mul",
    *,
    notes: Counter[str] | None = None,
    count_by: str | None = None,
) -> pl.Series:
    """Restate `values` (`sid, session, ref_date, value`; optional `ref_sid`; extra columns
    ignored) into each row's `session` units. `splits`: `sid, ex_date, ratio` (the applied
    table); `suspects`: `sid, session` (D-044 candidates) or None. Returns a Float64 Series
    named `value`, aligned with `values`. Null value/session/ref_date → null (not counted);
    nulls for a reason are added to `notes` (`restate_suspect_null`, `restate_unlinked_null`,
    `restate_future_ref_null` for a fact dated after its session). `count_by`: a column of
    `values` grouping several rows into one counted item (the parts of one summed value,
    D-079): a reason then counts the distinct groups with that reason, not rows."""
    if mode not in ("mul", "div"):
        raise ValueError(f"mode must be 'mul' or 'div', got {mode!r}")
    succ = dict(successors or {})
    n = values.height
    has_ref_sid = "ref_sid" in values.columns
    base = values.select(
        pl.int_range(0, n, dtype=pl.Int64).alias("_i"),
        pl.col("sid").cast(pl.Utf8),
        pl.col("session").cast(pl.Date),
        pl.col("ref_date").cast(pl.Date),
        pl.col("value").cast(pl.Float64),
        (pl.col("ref_sid") if has_ref_sid else pl.col("sid")).cast(pl.Utf8).alias("ref_sid"),
        (pl.col(count_by) if count_by else pl.int_range(0, n, dtype=pl.Int64)).alias("_grp"),
    )
    if n == 0:
        return pl.Series("value", [], dtype=pl.Float64)

    # successor chains: one row per (row, chain sid)
    pairs = base.select("ref_sid", "sid").unique().drop_nulls()
    chains = pl.DataFrame(
        {
            "ref_sid": pairs["ref_sid"],
            "sid": pairs["sid"],
            "_chain": [_chain(a, b, succ) for a, b in pairs.iter_rows()],
        },
        schema={"ref_sid": pl.Utf8, "sid": pl.Utf8, "_chain": pl.List(pl.Utf8)},
    )
    rows = base.join(chains, on=["ref_sid", "sid"], how="left")
    usable = (
        pl.col("value").is_not_null()
        & pl.col("session").is_not_null()
        & pl.col("ref_date").is_not_null()
    )
    unlinked = usable & pl.col("_chain").is_null()
    future = usable & pl.col("_chain").is_not_null() & (pl.col("ref_date") > pl.col("session"))
    flags = rows.select("_i", unlinked.alias("_unl"), future.alias("_fut"))
    live = rows.filter(usable & pl.col("_chain").is_not_null() & ~future)

    expl = live.select("_i", "session", "ref_date", pl.col("_chain").alias("_csid")).explode(
        "_csid"
    )
    cum = _cum_log(splits)
    expl = _asof(expl, cum, "session", "_c_t")
    expl = _asof(expl, cum, "ref_date", "_c_ref")
    if suspects is not None and suspects.height:
        sus = suspects.select(
            pl.col("sid").cast(pl.Utf8).alias("_csid"), pl.col("session").cast(pl.Date)
        ).unique()
        # count suspects per sid ≤ date; the interval count is the difference
        sc = (
            sus.sort("_csid", "session")
            .with_columns(pl.int_range(1, pl.len() + 1).over("_csid").alias("_k"))
            .rename({"_csid": "sid", "session": "ex_date", "_k": "cum"})
            .with_columns(pl.col("cum").cast(pl.Float64))
        )
        expl = _asof(expl, sc, "session", "_s_t")
        expl = _asof(expl, sc, "ref_date", "_s_ref")
        sus_expr = pl.col("_s_t") - pl.col("_s_ref")
    else:
        sus_expr = pl.lit(0.0)
    per_row = expl.group_by("_i").agg(
        (pl.col("_c_t") - pl.col("_c_ref")).sum().alias("_lr"),
        (sus_expr > 0).any().alias("_sus"),
    )
    sign = 1.0 if mode == "mul" else -1.0
    out = (
        base.select("_i", "_grp", "value")
        .join(per_row, on="_i", how="left")
        .join(flags, on="_i", how="left")
        .sort("_i")
        .with_columns(
            pl.when(pl.col("_lr").is_null() | pl.col("_sus"))
            .then(None)
            .otherwise(pl.col("value") * (sign * pl.col("_lr")).exp())
            .alias("value")
        )
    )
    if notes is not None:
        counts = out.select(
            pl.col("_grp").filter(pl.col(f).fill_null(False)).n_unique().alias(name)
            for f, name in (("_sus", NOTE_SUSPECT), ("_unl", NOTE_UNLINKED),
                            ("_fut", NOTE_FUTURE_REF))
        ).row(0, named=True)  # fmt: skip
        for k, v in counts.items():
            if v:
                notes[k] += int(v)
    return out.get_column("value")
