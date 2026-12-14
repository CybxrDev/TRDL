"""Research periods (spec §11, D-005).

Invariants:
- The default boundaries live in `PERIODS` and are fixed in code. They can only be changed via
  the `TRDL_PERIODS_OVERRIDE` env JSON *plus* a non-empty reason; the reason is carried on every
  resolved `PeriodSpec` so the run log records it.
- The holdout's end is the latest calendar session (open-ended), never a hard-coded date.
- The holdout lock boundary is `min(default holdout start, overridden holdout start)`: an
  override may move the lock earlier but never later, so overrides cannot unlock holdout data.
- `touches_holdout` is true iff the resolved `end >= lock boundary`. Warm-up reads before
  `start` are a store concern (allowed); nothing here permits reads after `end`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

OVERRIDE_ENV = "TRDL_PERIODS_OVERRIDE"
PERIOD_NAMES = ("dev", "val", "holdout")
CUSTOM = "custom"

Bounds = tuple[dt.date, dt.date | None]

PERIODS: Mapping[str, Bounds] = {
    "dev": (dt.date(2016, 12, 8), dt.date(2022, 12, 31)),
    "val": (dt.date(2023, 1, 1), dt.date(2024, 12, 31)),
    "holdout": (dt.date(2025, 1, 1), None),  # None = latest calendar session
}


class PeriodError(ValueError):
    """Invalid period request or override. Never carries env values other than dates/names."""


@dataclass(frozen=True)
class PeriodSpec:
    """A resolved, closed date interval `[start, end]` (both inclusive)."""

    name: str
    start: dt.date
    end: dt.date
    touches_holdout: bool
    override_reason: str | None = None


def _parse_date(value: object, what: str) -> dt.date:
    if isinstance(value, dt.datetime):  # a datetime is a date subclass; reject, don't truncate
        raise PeriodError(f"{what}: expected a date, got a datetime")
    if isinstance(value, dt.date):
        return value
    if not isinstance(value, str):
        raise PeriodError(f"{what}: expected ISO date string")
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        raise PeriodError(f"{what}: not an ISO date: {value!r}") from None


def _load_override(environ: Mapping[str, str]) -> tuple[dict[str, Bounds], str | None] | None:
    """Parse `TRDL_PERIODS_OVERRIDE`.

    Format: `{"dev": ["YYYY-MM-DD", "YYYY-MM-DD"], "holdout": ["YYYY-MM-DD", null],
    "reason": "..."}`. Periods not listed keep their defaults. `reason` is optional here (it
    may be passed to `resolve_period` instead).
    """
    raw = environ.get(OVERRIDE_ENV)
    if not raw:
        return None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        raise PeriodError(f"{OVERRIDE_ENV} is not valid JSON") from None
    if not isinstance(obj, dict):
        raise PeriodError(f"{OVERRIDE_ENV} must be a JSON object")
    reason = obj.pop("reason", None)
    if reason is not None and not isinstance(reason, str):
        raise PeriodError(f"{OVERRIDE_ENV}.reason must be a string")
    out: dict[str, Bounds] = {}
    for name, bounds in obj.items():
        if name not in PERIOD_NAMES:
            raise PeriodError(f"{OVERRIDE_ENV}: unknown period {name!r}")
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise PeriodError(f"{OVERRIDE_ENV}.{name} must be [start, end]")
        start = _parse_date(bounds[0], f"{OVERRIDE_ENV}.{name}[0]")
        end_raw = bounds[1]
        end = None if end_raw is None else _parse_date(end_raw, f"{OVERRIDE_ENV}.{name}[1]")
        out[name] = (start, end)
    if not out:
        raise PeriodError(f"{OVERRIDE_ENV} overrides no period")
    return out, reason


def _validate(periods: Mapping[str, Bounds]) -> None:
    for name in PERIOD_NAMES:
        start, end = periods[name]
        if end is not None and end < start:
            raise PeriodError(f"period {name!r}: end before start")
    if periods["holdout"][1] is not None:
        raise PeriodError("holdout end must be null (latest session)")
    for a, b in zip(PERIOD_NAMES, PERIOD_NAMES[1:], strict=False):
        a_end = periods[a][1]
        if a_end is None or a_end >= periods[b][0]:
            raise PeriodError(f"periods {a!r} and {b!r} overlap or are out of order")


def effective_periods(
    override_reason: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[dict[str, Bounds], str | None]:
    """Return `(periods, reason)` after applying any env override.

    Raises `PeriodError` if an override is present without a non-empty reason, or a reason is
    given without an override.
    """
    env = os.environ if environ is None else environ
    loaded = _load_override(env)
    periods = dict(PERIODS)
    if loaded is None:
        if override_reason is not None:
            raise PeriodError(f"override reason given but {OVERRIDE_ENV} is not set")
        return periods, None
    overrides, env_reason = loaded
    reason = override_reason if override_reason is not None else env_reason
    if reason is None or not reason.strip():
        raise PeriodError(f"{OVERRIDE_ENV} requires a non-empty reason")
    periods.update(overrides)
    _validate(periods)
    return periods, reason.strip()


def holdout_lock_start(periods: Mapping[str, Bounds] | None = None) -> dt.date:
    """First locked date: the earlier of the default and the (overridden) holdout start."""
    default = PERIODS["holdout"][0]
    if periods is None:
        return default
    return min(default, periods["holdout"][0])


def resolve_period(
    name: str | None = None,
    start: dt.date | str | None = None,
    end: dt.date | str | None = None,
    *,
    latest_session: dt.date | None = None,
    override_reason: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> PeriodSpec:
    """Resolve a named period (`dev|val|holdout`) or a custom `start..end` range.

    Exactly one of `name` or `start` must be given. An open end (holdout, or custom without
    `end`) resolves to `latest_session`, which must then be provided.
    """
    periods, reason = effective_periods(override_reason, environ)
    if (name is None) == (start is None):
        raise PeriodError("give either a period name or a start date (not both)")
    if name is not None:
        if end is not None:
            raise PeriodError("end may only be given with a custom start")
        if name not in PERIOD_NAMES:
            raise PeriodError(f"unknown period {name!r}; expected one of {PERIOD_NAMES}")
        p_start, p_end = periods[name]
        label = name
    else:
        p_start = _parse_date(start, "start")
        p_end = None if end is None else _parse_date(end, "end")
        label = CUSTOM
    if p_end is None:
        if latest_session is None:
            raise PeriodError(f"period {label!r} is open-ended: latest_session is required")
        p_end = latest_session
    if p_end < p_start:
        raise PeriodError(f"period {label!r} is empty: end {p_end} < start {p_start}")
    touches = label == "holdout" or p_end >= holdout_lock_start(periods)
    return PeriodSpec(label, p_start, p_end, touches, reason)


def latest_calendar_session(calendar_path: Path) -> dt.date:
    """Max `session` in `calendar.parquet` (spec §4). Raises `PeriodError` if empty/missing."""
    import polars as pl

    if not calendar_path.is_file():
        raise PeriodError(f"calendar not built: {calendar_path}")
    latest = pl.scan_parquet(calendar_path).select(pl.col("session").max()).collect().item()
    if latest is None:
        raise PeriodError("calendar is empty")
    return latest
