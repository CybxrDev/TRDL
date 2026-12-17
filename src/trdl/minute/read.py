"""Read one day's minute flat file (M5 spec §1, §2, §4).

Invariants:
- Roots are searched in order `data/flatfiles` (current vintage) then `raw_root`; files are
  only ever read (never written) and their sha256 is returned with the frame.
- Times: `window_start` (epoch ns UTC, minute start) -> `ts_utc` -> `ts_et` through the tz
  database; never a fixed offset. A regular minute satisfies
  `ts_et.date() == session and 09:30 <= ts_et.time() < close_et(session)`; this excludes
  pre-market, after-hours and the overnight session (21:00 ET of the previous evening, in
  files from 2026-12-07 on).
- Prices are raw (unadjusted), exactly as in the file. Volume is Float64 (fractional volume
  exists). Output is sorted by (ticker, minute_idx).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from trdl.config import Settings
from trdl.data.paths import DataPaths
from trdl.hashing import sha256_file
from trdl.minute.sessions import RTH_OPEN, close_et

MINUTE_AGGS_SUBDIR = Path("us_stocks_sip/minute_aggs_v1")

CSV_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.Utf8(),
    "volume": pl.Float64(),
    "open": pl.Float64(),
    "close": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "window_start": pl.Int64(),
    "transactions": pl.Int64(),
}

OUT_COLUMNS = (
    "ticker",
    "minute_idx",
    "ts_utc",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "transactions",
)

_OPEN_MIN = RTH_OPEN.hour * 60 + RTH_OPEN.minute


class MinuteFileMissing(FileNotFoundError):
    """No minute file for the requested session in any root."""


@dataclass(frozen=True)
class MinuteDay:
    session: dt.date
    frame: pl.DataFrame
    src_path: Path
    src_sha256: str


def minute_roots(settings: Settings) -> tuple[Path, ...]:
    """`data/flatfiles` first (if present), then the read-only raw archive."""
    extra = DataPaths.from_settings(settings).flatfiles
    return (extra, settings.raw_root) if extra.is_dir() else (settings.raw_root,)


def minute_relpath(session: dt.date) -> Path:
    return MINUTE_AGGS_SUBDIR / f"{session:%Y}" / f"{session:%m}" / f"{session:%Y-%m-%d}.csv.gz"


def find_minute_file(session: dt.date, roots: Sequence[Path]) -> Path:
    rel = minute_relpath(session)
    for root in roots:
        p = root / rel
        if p.is_file():
            return p
    raise MinuteFileMissing(f"no minute file for {session.isoformat()}")


def read_minute_file(path: Path, tickers: Iterable[str] | None = None) -> pl.DataFrame:
    """All rows of one minute file (any time of day) with `ts_utc` and `ts_et` added.

    Columns: ticker, volume, open, close, high, low, window_start, transactions, ts_utc,
    ts_et, et_minute (minutes since ET midnight, Int16), et_date (Date)."""
    lf = pl.scan_csv(path, schema=CSV_SCHEMA)
    if tickers is not None:
        lf = lf.filter(pl.col("ticker").is_in(sorted(set(tickers))))
    ts_utc = pl.from_epoch(pl.col("window_start"), time_unit="ns").dt.replace_time_zone("UTC")
    lf = lf.with_columns(ts_utc.alias("ts_utc")).with_columns(
        pl.col("ts_utc").dt.convert_time_zone("America/New_York").alias("ts_et")
    )
    lf = lf.with_columns(
        (
            pl.col("ts_et").dt.hour().cast(pl.Int16) * 60
            + pl.col("ts_et").dt.minute().cast(pl.Int16)
        ).alias("et_minute"),
        pl.col("ts_et").dt.date().alias("et_date"),
    )
    return lf.collect()


def regular_filter(session: dt.date) -> pl.Expr:
    """Predicate on a `read_minute_file` frame selecting the regular minutes of `session`."""
    c = close_et(session)
    close_min = c.hour * 60 + c.minute
    return (
        (pl.col("et_date") == session)
        & (pl.col("et_minute") >= _OPEN_MIN)
        & (pl.col("et_minute") < close_min)
    )


def regular_minutes(raw: pl.DataFrame, session: dt.date) -> pl.DataFrame:
    """Regular minutes of `session` from a `read_minute_file` frame, spec §4 columns."""
    return (
        raw.filter(regular_filter(session))
        .with_columns((pl.col("et_minute") - _OPEN_MIN).cast(pl.Int16).alias("minute_idx"))
        .select(OUT_COLUMNS)
        .sort("ticker", "minute_idx")
    )


def read_day(
    session: dt.date,
    settings: Settings,
    tickers: Iterable[str] | None = None,
    roots: Sequence[Path] | None = None,
) -> MinuteDay:
    """Regular-session minutes of `session` (all tickers or `tickers`), with source sha256."""
    path = find_minute_file(session, roots if roots is not None else minute_roots(settings))
    sha = sha256_file(path)
    frame = regular_minutes(read_minute_file(path, tickers), session)
    return MinuteDay(session=session, frame=frame, src_path=path, src_sha256=sha)
