"""T-RTH-1: regular-session bars from minutes, seam check, store serving (synthetic)."""

from __future__ import annotations

import datetime as dt
import gzip
from pathlib import Path

import polars as pl
import pytest
from test_store import H, _write, clean, store_data, unlock  # noqa: F401  (fixture)

from trdl.config import Settings
from trdl.data.calendar import CALENDAR_SCHEMA
from trdl.data.ingest import BARS_SCHEMA
from trdl.data.paths import DataPaths, read_manifest
from trdl.data.store import DAILY_DATA_END, Store, StoreError, effective_daily_end, snapshot_hash
from trdl.minute.read import minute_relpath, read_minute_file
from trdl.minute.rth_bars import (
    BARS_RTH_SCHEMA,
    aggregate_minutes,
    build_rth_bars,
    rth_rows,
    seam_frame,
)
from trdl.minute.sessions import ET

D = dt.date
HEADER = "ticker,volume,open,close,high,low,window_start,transactions"
SEAM = [D(2026, 12, 1), D(2026, 12, 2), D(2026, 12, 3), D(2026, 12, 4)]
AFTER = [D(2026, 12, 7), D(2026, 12, 8)]


def ns(day: dt.date, hh: int, mm: int) -> int:
    return int(dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=ET).timestamp()) * 10**9


def mrow(tk: str, day: dt.date, hh: int, mm: int, o: float, h: float, lo: float, c: float,
         v: float = 100.0, n: int = 5) -> str:  # fmt: skip
    return f"{tk},{v},{o},{c},{h},{lo},{ns(day, hh, mm)},{n}"


def write_minutes(root: Path, session: dt.date, lines: list[str]) -> None:
    p = root / minute_relpath(session)
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wt") as f:
        f.write("\n".join([HEADER, *lines]) + "\n")


def aaa_minutes(s: dt.date, p: float, overnight: bool) -> list[str]:
    prev = s - dt.timedelta(days=1 if s.weekday() else 3)
    out = []
    if overnight:
        out += [mrow("AAA", prev, 21, 0, p - 5, p - 5, p - 5, p - 5, v=50, n=2),
                mrow("AAA", s, 3, 59, p - 5, p - 5, p - 5, p - 5, v=30, n=1)]  # fmt: skip
    out += [
        mrow("AAA", s, 8, 0, p + 7, p + 7, p + 7, p + 7, v=20, n=1),  # pre-market
        mrow("AAA", s, 9, 30, p, p + 0.1, p - 0.1, p, v=1000, n=10),
        mrow("AAA", s, 12, 0, p, p + 1, p - 1, p, v=1000, n=10),
        mrow("AAA", s, 15, 59, p + 0.2, p + 0.2, p + 0.2, p + 0.2, v=1000, n=10),
        mrow("AAA", s, 16, 0, p + 0.25, p + 3, p + 0.25, p + 3, v=500, n=3),  # auction+AH
        mrow("AAA", s, 19, 0, p + 9, p + 9, p + 9, p + 9, v=10, n=1),
    ]
    return out


def day_row(s: dt.date, tk: str, o: float, h: float, lo: float, c: float, v: float, n: int):
    return (s, tk, o, h, lo, c, v, n, 0, f"day/{s}")


# --------------------------------------------------------------------------- pure


def test_rth_rows_definitions(settings: Settings, raw_root: Path) -> None:
    s = D(2026, 12, 8)
    lines = aaa_minutes(s, 20.0, overnight=True)
    lines += [mrow("CCC", s, 10, 0, 5, 5, 5, 5)]  # minutes but no day row
    write_minutes(raw_root, s, lines)
    raw = read_minute_file(raw_root / minute_relpath(s))
    agg = aggregate_minutes(raw, s)
    day = pl.DataFrame(
        [
            day_row(s, "AAA", 15.0, 21.0, 19.0, 20.25, 5000.0, 60),
            day_row(s, "BBB", 1.0, 1.0, 1.0, 1.0, 10.0, 1),
        ],  # fmt: skip
        schema=BARS_SCHEMA,
        orient="row",
    )
    rows, c = rth_rows(agg, day, s, "sha")
    assert rows.schema == pl.Schema(BARS_RTH_SCHEMA)
    r = rows.row(0, named=True)
    assert (r["open"], r["high"], r["low"], r["close"]) == (20.0, 21.0, 19.0, 20.25)
    assert r["volume"] == 5000.0 - 80.0  # day − overnight (21:00 prev + 03:59)
    assert r["transactions"] == 60 - 3
    assert r["src"] == "minute_rth" and r["src_sha256"] == "sha"
    assert r["window_start_ns"] == 0
    assert (c.rows, c.no_rth, c.minute_only, c.volume_floored) == (1, 1, 1, 0)


def test_close_widens_range_and_volume_floor(settings: Settings, raw_root: Path) -> None:
    s = D(2026, 12, 9)
    write_minutes(raw_root, s, [
        mrow("AAA", s, 9, 30, 10, 10.5, 9.9, 10.2, v=900),
        mrow("AAA", s, 16, 0, 10.8, 10.8, 10.8, 10.8, v=5),  # auction above regular high
        mrow("AAA", s, 1, 0, 10, 10, 10, 10, v=400),  # overnight
    ])  # fmt: skip
    agg = aggregate_minutes(read_minute_file(raw_root / minute_relpath(s)), s)
    day = pl.DataFrame([day_row(s, "AAA", 10, 10.8, 9.9, 10.8, 1000.0, 9)],
                       schema=BARS_SCHEMA, orient="row")  # fmt: skip
    rows, c = rth_rows(agg, day, s, "x")
    assert rows["high"].item() == 10.8 and rows["close"].item() == 10.8
    assert rows["volume"].item() == 900.0  # 1000 − 400 < regular 900 -> floored
    assert c.volume_floored == 1


def test_early_close_uses_1300_bar(settings: Settings, raw_root: Path) -> None:
    s = D(2025, 11, 28)
    write_minutes(raw_root, s, [
        mrow("AAA", s, 9, 30, 10, 10, 10, 10),
        mrow("AAA", s, 12, 59, 11, 11, 11, 11),
        mrow("AAA", s, 13, 0, 11.1, 12, 11.1, 12),  # early-close auction bar
        mrow("AAA", s, 15, 0, 30, 30, 30, 30),  # after hours on an early close
    ])  # fmt: skip
    agg = aggregate_minutes(read_minute_file(raw_root / minute_relpath(s)), s)
    a = agg.row(0, named=True)
    assert a["n_reg"] == 2 and a["h_reg"] == 11 and a["o_close"] == 11.1


# --------------------------------------------------------------------------- build + store


def _extend(settings: Settings, raw_root: Path, seam_close_shift: float = 0.0) -> None:
    """Add 2026 sessions (calendar, bars_raw, minute files) to the test_store fixture."""
    p = DataPaths.from_settings(settings)
    old = pl.read_parquet(p.calendar)
    new = pl.DataFrame([(d, "f", 1, f"h{d}", 3) for d in SEAM + AFTER],
                       schema=CALENDAR_SCHEMA, orient="row")  # fmt: skip
    _write(settings, p.calendar, pl.concat([old, new]), "calendar.parquet")
    rows = []
    for i, s in enumerate(SEAM + AFTER):
        px = 30.0 + i
        after = s >= D(2026, 12, 7)
        lines = aaa_minutes(s, px, overnight=after)
        shift = seam_close_shift if not after else 0.0
        rows.append(day_row(s, "AAA", px, px + 1, px - 1, px + 0.25 + shift, 3600.0 + 80 * after,
                            40))  # fmt: skip
        rows.append(day_row(s, "BBB", 50, 51, 49, 50, 2e6, 9))
        if not after:  # BBB trades RTH on seam days only
            lines += [mrow("BBB", s, 9, 30, 50, 51, 49, 50), mrow("BBB", s, 16, 0, 50, 50, 50, 50)]
        write_minutes(raw_root, s, lines)
    bars = pl.DataFrame(rows, schema=BARS_SCHEMA, orient="row").sort("session", "ticker")
    _write(settings, p.bars_raw_year(2026), bars, "bars_raw/year=2026/data.parquet")


def test_store_serves_bars_rth_after_seam(store_data: Settings, raw_root: Path) -> None:  # noqa: F811
    _extend(store_data, raw_root)
    p = DataPaths.from_settings(store_data)
    before = Store(store_data, code_version=clean)
    assert before.latest_session() == DAILY_DATA_END
    old_chunk = next(before.iter_chunks(SEAM[0], SEAM[-1], 3, unlock(), H))
    h0 = snapshot_hash(p)

    res = build_rth_bars(store_data)
    assert res.served == AFTER and res.info["lift_ok"]
    assert res.info["counts"]["2026-12-08"]["no_rth"] == 1  # BBB: day row, no RTH minute
    assert "bars_rth/year=2026/data.parquet" in read_manifest(p)["files"]
    h1 = snapshot_hash(p)
    assert h1 != h0
    assert effective_daily_end(p) == AFTER[-1]
    sf = seam_frame(p)
    assert sf.height == 8 and sf["close_ok"].all()

    s = Store(store_data, code_version=clean)
    assert s.latest_session() == AFTER[-1] and s.sessions()[-2:] == tuple(AFTER)
    (ch,) = s.iter_chunks(SEAM[0], AFTER[-1], 3, unlock(), H)
    b = ch.bars.sort("sid", "session")
    a = b.filter(pl.col("sid") == "S_A")
    assert a["src"].to_list()[-2:] == ["minute_rth", "minute_rth"]
    last = a.filter(pl.col("session") == AFTER[-1]).row(0, named=True)
    assert last["open"] == 35.0 and last["close"] == 35.25 and last["volume"] == 3600.0
    assert b.filter((pl.col("sid") == "S_B") & (pl.col("session") >= AFTER[0])).height == 0
    # day-file path unchanged for sessions <= 2026-12-04
    seam_part = ch.bars.filter(pl.col("session") <= SEAM[-1]).select(old_chunk.bars.columns)
    assert seam_part.select("sid", "session", "open", "high", "low", "close", "volume", "src") \
        .sort("sid", "session").equals(
            old_chunk.bars.select("sid", "session", "open", "high", "low", "close", "volume",
                                  "src").sort("sid", "session"))  # fmt: skip

    again = build_rth_bars(store_data)  # incremental: nothing rebuilt, same hash
    assert again.built == [] and len(again.reused) == 6
    assert snapshot_hash(p) == h1


def test_seam_failure_blocks_lift(store_data: Settings, raw_root: Path) -> None:  # noqa: F811
    _extend(store_data, raw_root, seam_close_shift=5.0)  # day close far outside minute range
    res = build_rth_bars(store_data)
    assert not res.info["lift_ok"] and res.served == []
    assert "seam check failed" in res.info["blocked_reason"]
    p = DataPaths.from_settings(store_data)
    assert effective_daily_end(p) == DAILY_DATA_END
    s = Store(store_data, code_version=clean)
    assert s.latest_session() == DAILY_DATA_END
    with pytest.raises(StoreError, match="seam check failed"):
        list(s.iter_chunks(SEAM[0], AFTER[-1], 0, unlock(), H))
