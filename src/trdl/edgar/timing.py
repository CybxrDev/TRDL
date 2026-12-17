"""EDGAR acceptance time → first usable session (M4 spec §3; data rule 4).

Invariants (no lookahead):
- `acceptance_utc` from submissions JSON is genuine UTC; header `ACCEPTANCE-DATETIME` is
  America/New_York local time. Conversions use the tz database, never a fixed offset.
- `cutoff(t) = close_et(t) − buffer_min`; an event is usable at session t iff
  `acceptance < cutoff(t)` (strict). `available_session = min{t : acceptance < cutoff(t)}`.
- `ts_basis == "filing_date_only"` ⇒ first session strictly after `filing_date`.
- Events after the last session's cutoff ⇒ null (the caller counts and drops them).
- `reportDate` / `periodOfReport` / `TRANS_DATE` are never inputs here.
- Session *existence* comes from the data calendar; `exchange_calendars` supplies only close
  times (P-M4-1, D-053).
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import asdict, dataclass
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl

from trdl.hashing import sha256_json

log = logging.getLogger(__name__)

ET = "America/New_York"
TS_BASES = ("submissions", "header", "filing_date_only")


@dataclass(frozen=True)
class TimingConfig:
    """Availability parameters; callers hash `to_dict()` into event-using snapshots."""

    buffer_min: int = 15  # config `event_cutoff_buffer_min`
    rule: str = "close_minus_buffer_strict/v1"

    def __post_init__(self) -> None:
        if not isinstance(self.buffer_min, int) or self.buffer_min < 0:
            raise ValueError("buffer_min must be an int >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return sha256_json(self.to_dict())


def parse_submissions_ts(s: pl.Series) -> pl.Series:
    """`"2011-08-11T20:24:32.000Z"` strings → `Datetime(us, UTC)` (null stays null)."""
    return s.str.to_datetime("%Y-%m-%dT%H:%M:%S%.fZ", time_zone="UTC", time_unit="us")


def parse_header_ts(s: pl.Series) -> pl.Series:
    """`.hdr.sgml` `YYYYMMDDHHMMSS` (ET wall time) → `Datetime(us, America/New_York)`.

    Ambiguous fall-back hour resolves to the later instant (conservative); non-existent
    spring-forward times become null (EDGAR does not accept filings at 02:xx ET).
    """
    naive = s.str.strip_chars().str.to_datetime("%Y%m%d%H%M%S", time_unit="us")
    return naive.dt.replace_time_zone(ET, ambiguous="latest", non_existent="null")


def to_et(s: pl.Series) -> pl.Series:
    """Any tz-aware datetime series → America/New_York."""
    _require_aware(s, "timestamps")
    return s.dt.convert_time_zone(ET)


def xnys_close_times(sessions: pl.Series) -> pl.Series:
    """Close instant (America/New_York) per data-calendar session.

    Uses the shared P-M4-1 helper `trdl.minute.sessions.close_et` (XNYS close times via
    `exchange_calendars`; 16:00 for dates XNYS does not know), so M4 and M5 agree.
    """
    from trdl.minute.sessions import close_et

    tz = ZoneInfo(ET)
    out = [dt.datetime.combine(d, close_et(d), tzinfo=tz) for d in sessions.cast(pl.Date)]
    return pl.Series("close_et", out, dtype=pl.Datetime("us", "UTC")).dt.convert_time_zone(ET)


def _require_aware(s: pl.Series, what: str) -> None:
    dtype = s.dtype
    if not isinstance(dtype, pl.Datetime) or dtype.time_zone is None:
        raise ValueError(f"{what} must be a timezone-aware Datetime series")


def available_sessions(
    acceptance_et: pl.Series,
    ts_basis: pl.Series,
    filing_date: pl.Series,
    sessions: pl.Series,
    close_times: pl.Series,
    buffer_min: int,
) -> pl.Series:
    """First session at whose close a decision may use each event (spec §3.2). Vectorised.

    `sessions`: strictly increasing `Date` (data calendar); `close_times`: tz-aware close per
    session (e.g. `xnys_close_times(sessions)`). Returns `Date` named `available_session`; null
    when the event falls after the last session (caller counts these).
    """
    TimingConfig(buffer_min=buffer_min)  # validates
    n_ev = acceptance_et.len()
    if not (ts_basis.len() == filing_date.len() == n_ev):
        raise ValueError("acceptance_et, ts_basis and filing_date must have equal length")
    if sessions.len() != close_times.len():
        raise ValueError("sessions and close_times must have equal length")
    _require_aware(acceptance_et, "acceptance_et")
    _require_aware(close_times, "close_times")
    sessions = sessions.cast(pl.Date)
    if sessions.null_count() or close_times.null_count():
        raise ValueError("sessions and close_times must not contain nulls")
    if sessions.len() > 1 and not (sessions.diff().drop_nulls().dt.total_days() > 0).all():
        raise ValueError("sessions must be strictly increasing")
    if not (close_times.dt.convert_time_zone(ET).dt.date() == sessions).all():
        raise ValueError("each close time must fall on its session's ET date")
    bad = set(ts_basis.drop_nulls().unique().to_list()) - set(TS_BASES)
    if bad or ts_basis.null_count():
        raise ValueError(f"ts_basis must be one of {TS_BASES}")

    fdo = ts_basis == "filing_date_only"
    if (~fdo & acceptance_et.is_null()).any():
        raise ValueError("timestamped events (ts_basis != filing_date_only) need acceptance_et")
    if (fdo & filing_date.is_null()).any():
        raise ValueError("filing_date_only events need filing_date")

    close_us = close_times.dt.convert_time_zone("UTC").dt.cast_time_unit("us").dt.epoch("us")
    cutoff_us = close_us - buffer_min * 60_000_000
    if cutoff_us.len() > 1 and not (cutoff_us.diff().drop_nulls() > 0).all():
        raise ValueError("cutoffs must be strictly increasing")
    acc_us = acceptance_et.dt.convert_time_zone("UTC").dt.cast_time_unit("us").dt.epoch("us")
    # first index with cutoff > acceptance  (strict: acceptance == cutoff ⇒ next session)
    idx_acc = cutoff_us.search_sorted(acc_us.fill_null(0), side="right")
    # first session strictly after filing_date
    sess_days = sessions.cast(pl.Int32)
    idx_fd = sess_days.search_sorted(filing_date.cast(pl.Date).cast(pl.Int32).fill_null(0), "right")

    n = sessions.len()
    idx = (
        pl.DataFrame({"fdo": fdo, "ia": idx_acc.cast(pl.Int64), "ifd": idx_fd.cast(pl.Int64)})
        .select(pl.when(pl.col("fdo")).then(pl.col("ifd")).otherwise(pl.col("ia")))
        .to_series()
    )
    valid = idx < n
    if n:
        picked = sessions.gather(idx.clip(upper_bound=n - 1))
    else:
        picked = pl.Series([None] * n_ev, dtype=pl.Date)
    result = (
        pl.DataFrame({"v": valid, "s": picked})
        .select(pl.when(pl.col("v")).then(pl.col("s")).alias("available_session"))
        .to_series()
    )
    dropped = int((~valid).sum())
    if dropped:
        log.info("%d events after the last session's cutoff -> available_session null", dropped)
    return result.cast(pl.Date)
