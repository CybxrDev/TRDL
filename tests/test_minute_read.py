"""T-MIN-1: minute reader (synthetic files only)."""

from __future__ import annotations

import datetime as dt
import gzip
from pathlib import Path

import polars as pl
import pytest

from trdl.config import Settings
from trdl.hashing import sha256_file
from trdl.minute.read import (
    MinuteFileMissing,
    find_minute_file,
    minute_relpath,
    minute_roots,
    read_day,
)
from trdl.minute.sessions import ET, close_et, is_early_close, n_regular_minutes

HEADER = "ticker,volume,open,close,high,low,window_start,transactions"


def ns(day: dt.date, hh: int, mm: int) -> int:
    """Epoch ns of an ET wall time (tz database, so DST-correct)."""
    t = dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=ET)
    return int(t.timestamp()) * 1_000_000_000


def write_minutes(root: Path, session: dt.date, rows: list[tuple]) -> Path:
    p = root / minute_relpath(session)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [HEADER] + [",".join(str(x) for x in r) for r in rows]
    with gzip.open(p, "wt") as f:
        f.write("\n".join(lines) + "\n")
    return p


def row(tk: str, day: dt.date, hh: int, mm: int, px: float = 10.0, vol: float = 100) -> tuple:
    return (tk, vol, px, px, px + 0.01, px - 0.01, ns(day, hh, mm), 3)


# -- sessions -------------------------------------------------------------------------


def test_close_times_normal_and_early() -> None:
    assert close_et(dt.date(2025, 6, 2)) == dt.time(16, 0)
    assert close_et(dt.date(2025, 11, 28)) == dt.time(13, 0)
    assert close_et(dt.date(2025, 12, 24)) == dt.time(13, 0)
    assert is_early_close(dt.date(2024, 7, 3))
    assert not is_early_close(dt.date(2025, 3, 10))
    assert n_regular_minutes(dt.date(2025, 11, 28)) == 210
    assert n_regular_minutes(dt.date(2025, 11, 26)) == 390


# -- reader ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("session", "open_utc_hour"),
    [
        (dt.date(2025, 3, 7), 14),  # EST (Fri before DST start)
        (dt.date(2025, 3, 10), 13),  # EDT (Mon after DST start)
        (dt.date(2025, 10, 31), 13),  # EDT
        (dt.date(2025, 11, 3), 14),  # EST
    ],
)
def test_dst_conversion_regular_window(
    settings: Settings, raw_root: Path, session: dt.date, open_utc_hour: int
) -> None:
    rows = [
        row("AAA", session, 4, 0),
        row("AAA", session, 9, 29),
        row("AAA", session, 9, 30, px=11.0),
        row("AAA", session, 12, 0),
        row("AAA", session, 15, 59, px=12.0),
        row("AAA", session, 16, 0),
        row("AAA", session, 19, 59),
    ]
    write_minutes(raw_root, session, rows)
    md = read_day(session, settings)
    f = md.frame
    assert f["minute_idx"].to_list() == [0, 150, 389]
    assert f["open"].to_list() == [11.0, 10.0, 12.0]
    assert f["ts_utc"][0] == dt.datetime(
        session.year, session.month, session.day, open_utc_hour, 30, tzinfo=dt.UTC
    )
    assert f.columns == [
        "ticker",
        "minute_idx",
        "ts_utc",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "transactions",
    ]
    assert f.schema["minute_idx"] == pl.Int16
    assert f.schema["volume"] == pl.Float64


def test_early_close_drops_after_13(settings: Settings, raw_root: Path) -> None:
    s = dt.date(2025, 11, 28)
    rows = [row("AAA", s, 12, 59), row("AAA", s, 13, 0), row("AAA", s, 15, 59)]
    write_minutes(raw_root, s, rows)
    f = read_day(s, settings).frame
    assert f["minute_idx"].to_list() == [209]


def test_overnight_session_rows_excluded(settings: Settings, raw_root: Path) -> None:
    s = dt.date(2026, 12, 8)
    prev = s - dt.timedelta(days=1)
    rows = [
        row("AAA", prev, 21, 0),  # overnight session, previous evening
        row("AAA", prev, 23, 59),
        row("AAA", s, 0, 30),  # overnight after midnight
        row("AAA", s, 3, 59),
        row("AAA", s, 9, 30),
        row("AAA", s, 15, 59),
    ]
    write_minutes(raw_root, s, rows)
    f = read_day(s, settings).frame
    assert f["minute_idx"].to_list() == [0, 389]


def test_fractional_volume_missing_minutes_sort_and_ticker_filter(
    settings: Settings, raw_root: Path
) -> None:
    s = dt.date(2025, 6, 2)
    rows = [
        row("ZZZ", s, 10, 0, vol=0.5),
        row("BBB", s, 11, 0, vol=12.25),
        row("BBB", s, 9, 45),
        row("AAA", s, 9, 31),
    ]
    write_minutes(raw_root, s, rows)
    f = read_day(s, settings).frame
    assert f.select("ticker", "minute_idx").rows() == [
        ("AAA", 1),
        ("BBB", 15),
        ("BBB", 90),
        ("ZZZ", 30),
    ]
    assert f.filter(pl.col("ticker") == "ZZZ")["volume"].item() == 0.5
    g = read_day(s, settings, tickers=["BBB"]).frame
    assert g["ticker"].unique().to_list() == ["BBB"]
    assert g["volume"].to_list() == [100.0, 12.25]
    assert read_day(s, settings, tickers=[]).frame.is_empty()


def test_root_order_and_sha(settings: Settings, raw_root: Path, data_dir: Path) -> None:
    s = dt.date(2025, 6, 2)
    raw_path = write_minutes(raw_root, s, [row("RAW", s, 10, 0)])
    md = read_day(s, settings)
    assert md.src_path == raw_path
    assert md.src_sha256 == sha256_file(raw_path)
    flat = data_dir / "flatfiles"
    flat_path = write_minutes(flat, s, [row("NEW", s, 10, 0)])
    assert minute_roots(settings) == (flat, settings.raw_root)
    md2 = read_day(s, settings)
    assert md2.src_path == flat_path
    assert md2.frame["ticker"].to_list() == ["NEW"]
    assert md2.src_sha256 == sha256_file(flat_path) != md.src_sha256


def test_missing_file(settings: Settings) -> None:
    with pytest.raises(MinuteFileMissing):
        find_minute_file(dt.date(2025, 6, 2), minute_roots(settings))


def test_reader_never_writes_raw_root(settings: Settings, raw_root: Path) -> None:
    s = dt.date(2025, 6, 2)
    write_minutes(raw_root, s, [row("AAA", s, 10, 0)])
    before = sorted((p, p.stat().st_mtime_ns) for p in raw_root.rglob("*"))
    read_day(s, settings)
    assert sorted((p, p.stat().st_mtime_ns) for p in raw_root.rglob("*")) == before
