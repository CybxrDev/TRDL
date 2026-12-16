"""Calendar fields (spec M2 §5).

Every field is a function of the session date t and, for `session_of_month`, of the data
calendar's sessions ≤ t. **No future calendar is needed or read:**

* `day_of_week`, `month`, `day_of_month` use the date only.
* `session_of_month` counts data-calendar sessions in t's month that are ≤ t; sessions after t
  never change it (a missing/holiday session is simply not counted).
* `days_to_month_end` cannot be known exactly without the future exchange calendar (a holiday
  later in the month would change it), so it is defined by weekday arithmetic: the number of
  weekdays (Mon–Fri) strictly after t up to the last calendar day of t's month. Holidays are
  ignored (documented approximation). 0 on the last weekday of the month.

All values are Float64 ("number" in the DSL); the frame needs a `session` (Date) column.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import polars as pl

SESSION = "session"


def day_of_week() -> pl.Expr:
    """1 = Monday … 5 = Friday (ISO weekday)."""
    return pl.col(SESSION).dt.weekday().cast(pl.Float64)


def month() -> pl.Expr:
    """1..12."""
    return pl.col(SESSION).dt.month().cast(pl.Float64)


def day_of_month() -> pl.Expr:
    """1..31."""
    return pl.col(SESSION).dt.day().cast(pl.Float64)


def session_of_month(sessions: pl.Series | Sequence[dt.date]) -> pl.Expr:
    """1-based count of data-calendar sessions in t's month with session ≤ t.

    `sessions` is the data calendar (dates with a day file). A row whose session is not in the
    calendar raises on evaluation (same rule as `timeseries.with_session_index`).
    """
    cal = pl.DataFrame({SESSION: pl.Series(list(sessions), dtype=pl.Date)}).unique().sort(SESSION)
    cal = cal.with_columns(
        pl.int_range(1, pl.len() + 1)
        .over(pl.col(SESSION).dt.year(), pl.col(SESSION).dt.month())
        .cast(pl.Float64)
        .alias("_som")
    )
    return pl.col(SESSION).replace_strict(cal[SESSION], cal["_som"], return_dtype=pl.Float64)


def days_to_month_end() -> pl.Expr:
    """Weekdays (Mon–Fri) after t through the last calendar day of t's month; holidays ignored."""
    one = pl.duration(days=1)
    s = pl.col(SESSION)
    return pl.business_day_count(s + one, s.dt.month_end() + one).cast(pl.Float64)


__all__ = ["day_of_month", "day_of_week", "days_to_month_end", "month", "session_of_month"]
