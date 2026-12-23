"""T-MIN-2: per-day minute cache (synthetic minute files only)."""

from __future__ import annotations

import datetime as dt
import gzip
import json
import multiprocessing as mp
import os
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from trdl.config import Settings
from trdl.data.paths import DataPaths
from trdl.minute.cache import (
    CACHE_FORMAT,
    GIB,
    MinuteCache,
    MinuteSource,
    main,
    prefill,
)
from trdl.minute.read import minute_relpath, read_day
from trdl.minute.sessions import ET

HEADER = "ticker,volume,open,close,high,low,window_start,transactions"
D = dt.date
S1, S2, S3 = D(2025, 3, 7), D(2025, 3, 10), D(2025, 3, 11)  # DST switch between S1 and S2
BIG_FREE = 500 * GIB


def ns(day: dt.date, hh: int, mm: int) -> int:
    return int(dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=ET).timestamp()) * 10**9


def write_day(root: Path, session: dt.date, tickers: tuple[str, ...] = ("AAA", "BBB")) -> Path:
    rows = [HEADER]
    for k, tk in enumerate(tickers):
        for hh, mm in ((8, 0), (9, 30), (9, 31), (12, 0), (15, 59), (16, 0)):
            px = 10.0 + k + mm / 100
            rows.append(f"{tk},100.5,{px},{px},{px + 0.01},{px - 0.01},{ns(session, hh, mm)},3")
    p = root / minute_relpath(session)
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wt") as f:
        f.write("\n".join(rows) + "\n")
    return p


def cache(settings: Settings, **kw: object) -> MinuteCache:
    kw.setdefault("free_bytes", lambda p: BIG_FREE)
    return MinuteCache(settings, **kw)  # type: ignore[arg-type]


def test_miss_then_hit_equals_reader(settings: Settings, raw_root: Path) -> None:
    write_day(raw_root, S1)
    c = cache(settings)
    cold, sha = c.get(S1)
    ref = read_day(S1, settings)
    assert sha == ref.src_sha256
    assert_frame_equal(cold, ref.frame)
    assert c.file_path(S1).is_file()
    assert c.file_path(S1).parent == DataPaths.from_settings(settings).minute_cache / "2025"
    e = c.entries()[S1.isoformat()]
    assert e["src_sha256"] == sha and e["format"] == CACHE_FORMAT
    warm, sha2 = c.get(S1)
    assert sha2 == sha
    assert_frame_equal(warm, ref.frame)  # ts_utc recomputed identically (DST-correct)
    assert c.entries()[S1.isoformat()]["last_access"] > e["last_access"]
    assert warm["ticker"].is_sorted()


def test_source_change_invalidates(settings: Settings, raw_root: Path) -> None:
    write_day(raw_root, S1)
    c = cache(settings)
    _, sha1 = c.get(S1)
    write_day(raw_root, S1, tickers=("CCC",))
    os.utime(raw_root / minute_relpath(S1), ns=(1, 1))  # size/mtime differ -> sha recomputed
    f, sha2 = c.get(S1)
    assert sha2 != sha1
    assert f["ticker"].unique().to_list() == ["CCC"]
    assert c.entries()[S1.isoformat()]["src_sha256"] == sha2


@pytest.mark.parametrize("damage", ["truncate", "delete", "garbage"])
def test_corrupt_cache_file_rebuilt(settings: Settings, raw_root: Path, damage: str) -> None:
    write_day(raw_root, S1)
    c = cache(settings)
    good, _ = c.get(S1)
    p = c.file_path(S1)
    if damage == "truncate":
        p.write_bytes(p.read_bytes()[:100])
    elif damage == "delete":
        p.unlink()
    else:
        n = p.stat().st_size
        p.write_bytes(b"x" * n)  # same size, unparseable
    again, _ = c.get(S1)
    assert_frame_equal(again, good)
    assert c.file_path(S1).stat().st_size == c.entries()[S1.isoformat()]["bytes"]


def test_corrupt_index_rebuilt(settings: Settings, raw_root: Path) -> None:
    write_day(raw_root, S1)
    c = cache(settings)
    good, _ = c.get(S1)
    c.index_path.write_text("{not json")
    again, _ = c.get(S1)
    assert_frame_equal(again, good)
    assert list(c.entries()) == [S1.isoformat()]


def test_lru_eviction_order_and_cap(settings: Settings, raw_root: Path) -> None:
    for s in (S1, S2, S3):
        write_day(raw_root, s)
    probe = cache(settings)
    probe.get(S1)
    one = probe.entries()[S1.isoformat()]["bytes"]
    c = cache(settings, cap_bytes=int(one * 2.5))  # room for two days
    c.get(S2)
    c.get(S1)  # S1 now most recent, S2 least recent
    c.get(S3)  # over cap -> evict S2 (oldest last_access)
    assert sorted(c.entries()) == [S1.isoformat(), S3.isoformat()]
    assert not c.file_path(S2).exists()
    assert c.status().bytes <= c.cap_bytes


def test_disk_floor_eviction(settings: Settings, raw_root: Path) -> None:
    for s in (S1, S2):
        write_day(raw_root, s)
    free = {"v": BIG_FREE}
    c = MinuteCache(settings, free_bytes=lambda p: free["v"])
    c.get(S1)
    one = c.entries()[S1.isoformat()]["bytes"]
    # free disk just at the floor: adding S2 needs S1 evicted (we model eviction as freeing).
    floor = int(settings.min_free_gib * GIB)

    def free_now(p: Path) -> int:
        on_disk = sum(f.stat().st_size for f in c.dir.glob("*/*.parquet"))
        return floor + one - on_disk + one // 2

    c._free_bytes = free_now
    c.get(S2)
    assert list(c.entries()) == [S2.isoformat()]
    # floor impossible even when empty: served, not cached
    c._free_bytes = lambda p: floor
    f, _ = c.get(S1)
    assert f.height > 0
    assert S1.isoformat() not in c.entries()
    assert not c.file_path(S1).exists()


def test_prune_and_status(settings: Settings, raw_root: Path) -> None:
    for s in (S1, S2):
        write_day(raw_root, s)
    c = cache(settings)
    c.get(S1)
    c.get(S2)
    stray = c.dir / "2025" / "2025-01-02.parquet"
    stray.write_bytes(b"junk")
    c.file_path(S1).unlink()
    gone = c.prune()
    assert gone == [S1.isoformat()]
    assert not stray.exists()
    st = c.status()
    assert st.sessions == 1 and st.bytes == c.entries()[S2.isoformat()]["bytes"]
    small = cache(settings, cap_bytes=1)
    assert small.prune() == [S2.isoformat()]
    assert small.status().sessions == 0


def _worker(settings: Settings, session: dt.date, q: mp.Queue) -> None:  # type: ignore[type-arg]
    try:
        c = MinuteCache(settings, free_bytes=lambda p: BIG_FREE)
        for _ in range(3):
            c.get(session)
        q.put("ok")
    except Exception as e:  # pragma: no cover - reported to the parent
        q.put(repr(e))


def test_concurrent_writers_leave_valid_index(settings: Settings, raw_root: Path) -> None:
    for s in (S1, S2, S3):
        write_day(raw_root, s)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(settings, s, q)) for s in (S1, S2, S3, S1)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    assert sorted(q.get() for _ in procs) == ["ok"] * 4
    idx = json.loads(cache(settings).index_path.read_text())
    assert sorted(idx["entries"]) == [S1.isoformat(), S2.isoformat(), S3.isoformat()]
    for k, e in idx["entries"].items():
        assert cache(settings).file_path(D.fromisoformat(k)).stat().st_size == e["bytes"]
    assert not list(cache(settings).dir.glob("*/.*.part"))


def test_prefill_two_workers(settings: Settings, raw_root: Path) -> None:
    for s in (S1, S2):
        write_day(raw_root, s)
    settings = replace(settings, min_free_gib=0.0)  # worker processes see the real disk
    res = prefill(settings, [S1, S2, S3], workers=8)  # capped at 2; S3 has no file
    assert res == {S1.isoformat(): "ok", S2.isoformat(): "ok", S3.isoformat(): "missing"}
    assert sorted(cache(settings).entries()) == [S1.isoformat(), S2.isoformat()]


def test_for_session_pit_mapping(settings: Settings, raw_root: Path) -> None:
    write_day(raw_root, S2, tickers=("AAA", "BBB", "CCC", "OLD"))
    far = D(2030, 1, 1)
    tm = pl.DataFrame(
        {
            "ticker": ["AAA", "BBB", "OLD", "CCC", "CCC2"],
            "sid": ["S_A", "S_B", "S_B", "S_C", "S_C"],
            "start": [D(2020, 1, 1), D(2020, 1, 1), D(2020, 1, 1), D(2020, 1, 1), S2],
            "end": [far, far, S1, far, far],  # OLD -> S_B ended before S2
        }
    )
    src = MinuteSource(cache(settings))
    out = src.for_session(S2, ["S_A", "S_B", "S_C", "S_Z"], tm)
    # S_C is reached by two tickers on S2 (D-042 violation) -> omitted; S_Z unknown
    assert sorted(out) == ["S_A", "S_B"]
    assert out["S_B"]["ticker"].unique().to_list() == ["BBB"]
    assert out["S_A"]["minute_idx"].to_list() == [0, 1, 150, 389]
    assert len(src.read_log) == 1 and src.read_log[0][0] == S2
    assert src.for_session(S1, ["S_A"], tm) == {}  # no minute file for S1 -> nothing
    assert src.for_session(S2, [], tm) == {}


def test_cli_status_and_prefill(
    settings: Settings, raw_root: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from trdl.data.calendar import CALENDAR_SCHEMA
    from trdl.data.ingest import parquet_bytes

    write_day(raw_root, S1)
    p = DataPaths.from_settings(settings)
    p.parquet.mkdir(parents=True)
    cal = pl.DataFrame([(S1, "f", 1, "h", 3)], schema=CALENDAR_SCHEMA, orient="row")
    p.calendar.write_bytes(parquet_bytes(cal))
    monkeypatch.setattr("trdl.minute.cache.load_settings", lambda: settings)
    assert main(["--from", "2025-03-01", "--to", "2025-03-31", "--workers", "1"]) == 0
    assert main(["--status"]) == 0
    out = capsys.readouterr().out
    assert "prefill: 1 ok, 0 missing" in out and "sessions=1" in out
