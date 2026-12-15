"""Day flat files -> calendar + bars_raw (T-ING-1..3, multi-root, guards)."""

from __future__ import annotations

import datetime as dt
import gzip
import json
import os
import shutil
from pathlib import Path

import polars as pl
import pytest
from synth import Bar, SynthMarket, window_start_ns

from trdl.cli import main
from trdl.config import RawRootWriteError, Settings
from trdl.data.calendar import IngestIntegrityError, resolve_src
from trdl.data.ingest import BARS_SCHEMA, conflicts_path, ingest_bars
from trdl.data.paths import DataPaths, read_manifest
from trdl.hashing import sha256_file

D = dt.date


def _market() -> SynthMarket:
    # spans a year boundary: 2016-12-27 .. 2017-01-10, with a holiday hole on 2017-01-02
    m = SynthMarket(D(2016, 12, 27), D(2017, 1, 10), holes=frozenset({D(2017, 1, 2)}))
    m.add_ticker("ZZZ", [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0])
    m.add_ticker("AAA", [5.0, 5.5, 6.0], start=2)
    return m


@pytest.fixture
def built(settings: Settings, raw_root: Path) -> SynthMarket:
    m = _market()
    m.write_raw_root(raw_root)
    return m


def _year_file(settings: Settings, year: int) -> Path:
    return DataPaths.from_settings(settings).bars_raw_year(year)


def test_t_ing_1_flat_files_to_bars_raw(settings: Settings, built: SynthMarket) -> None:
    res = ingest_bars(settings)
    assert res.years_built == [2016, 2017]
    b16 = pl.read_parquet(_year_file(settings, 2016))
    b17 = pl.read_parquet(_year_file(settings, 2017))
    assert dict(b16.schema) == BARS_SCHEMA
    sess16 = [d for d in built.sessions if d.year == 2016]
    assert b16.height == sum(len(built.rows_for(d)) for d in sess16)
    assert b17.height == sum(len(built.rows_for(d)) for d in built.sessions if d.year == 2017)
    assert b16["session"].dt.year().unique().to_list() == [2016]
    # sorted (session, ticker)
    both = pl.concat([b16, b17])
    assert both.equals(both.sort(["session", "ticker"]))
    # values + src verbatim
    d = built.session(3)
    row = both.filter((pl.col("session") == d) & (pl.col("ticker") == "AAA")).row(0, named=True)
    bar = built.bar("AAA", d)
    assert (row["open"], row["high"], row["low"], row["close"]) == (
        bar.open,
        bar.high,
        bar.low,
        bar.close,
    )
    assert row["window_start_ns"] == window_start_ns(d)
    assert row["src"] == f"us_stocks_sip/day_aggs_v1/{d:%Y/%m}/{d.isoformat()}.csv.gz"
    assert resolve_src(row["src"], settings).is_file()
    # calendar
    paths = DataPaths.from_settings(settings)
    cal = pl.read_parquet(paths.calendar)
    assert cal["session"].to_list() == built.sessions
    assert D(2017, 1, 2) not in cal["session"].to_list()
    assert cal["n_rows"].to_list() == [len(built.rows_for(d)) for d in built.sessions]
    first = cal.row(0, named=True)
    f = resolve_src(first["src"], settings)
    assert first["src_sha256"] == sha256_file(f)
    assert first["src_bytes"] == f.stat().st_size
    # manifest entries for written files
    files = read_manifest(paths)["files"]
    assert files["bars_raw/year=2016/data.parquet"] == sha256_file(_year_file(settings, 2016))
    assert files["calendar.parquet"] == sha256_file(paths.calendar)


def test_t_ing_2_incremental(
    settings: Settings, built: SynthMarket, raw_root: Path, tmp_path: Path
) -> None:
    ingest_bars(settings)
    p16, p17 = _year_file(settings, 2016), _year_file(settings, 2017)
    paths = DataPaths.from_settings(settings)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (p16, p17, paths.calendar)}

    res = ingest_bars(settings)  # unchanged rerun: no-op
    assert res.years_built == [] and res.years_skipped == [2016, 2017]
    assert not res.calendar_written
    for p, (data, mtime) in before.items():
        assert p.read_bytes() == data and p.stat().st_mtime_ns == mtime

    res = ingest_bars(settings, force=True)  # forced rebuild is byte-identical
    assert res.years_built == [2016, 2017]
    for p, (data, _) in before.items():
        assert p.read_bytes() == data

    # change one 2017 file -> only 2017 rebuilt
    d = built.session(6)
    built.set_bar("AAA", d, Bar(7.0, 8.0, 6.5, 7.5))
    built.write_raw_root(tmp_path / "rewrite")
    rel = f"us_stocks_sip/day_aggs_v1/2017/01/{d.isoformat()}.csv.gz"
    shutil.copyfile(tmp_path / "rewrite" / rel, raw_root / rel)
    res = ingest_bars(settings)
    assert res.years_built == [2017] and res.years_skipped == [2016]
    assert p16.read_bytes() == before[p16][0]
    b17 = pl.read_parquet(p17)
    assert b17.filter((pl.col("session") == d) & (pl.col("ticker") == "AAA"))["close"][0] == 7.5

    # mtime-only touch -> year rebuilt, output byte-identical
    data17 = p17.read_bytes()
    f = raw_root / f"us_stocks_sip/day_aggs_v1/2017/01/{d.isoformat()}.csv.gz"
    os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 10**9))
    res = ingest_bars(settings)
    assert res.years_built == [2017]
    assert p17.read_bytes() == data17

    # --year restricts
    res = ingest_bars(settings, years=[2016], force=True)
    assert res.years_built == [2016]


def test_t_ing_3_fractional_volume_and_ws_mismatch(settings: Settings, raw_root: Path) -> None:
    m = SynthMarket(D(2026, 2, 20), D(2026, 2, 25))
    m.add_ticker("FRAC", [10.0, 10.0, 10.0, 10.0])
    d = m.session(1)
    m.set_bar("FRAC", d, Bar(10.0, 10.5, 9.5, 10.25, volume=1234.5678, transactions=None))
    wrong = window_start_ns(d - dt.timedelta(days=1))
    m.set_bar("FRAC", m.session(2), Bar(10, 11, 9, 10, window_start_ns=wrong))
    m.write_raw_root(raw_root)
    ingest_bars(settings)
    b = pl.read_parquet(_year_file(settings, 2026))
    r1 = b.filter(pl.col("session") == d).row(0, named=True)
    assert r1["volume"] == 1234.5678 and r1["transactions"] is None
    r2 = b.filter(pl.col("session") == m.session(2)).row(0, named=True)
    assert r2["window_start_ns"] == wrong  # preserved, flagged later by quality
    assert r2["session"] == m.session(2)


def test_duplicate_rows_kept_verbatim(settings: Settings, raw_root: Path) -> None:
    m = SynthMarket(D(2020, 3, 2), D(2020, 3, 4))
    m.add_ticker("DUP", [1.0, 2.0, 3.0])
    m.duplicate_rows.append(("DUP", m.session(1)))
    m.write_raw_root(raw_root)
    ingest_bars(settings)
    b = pl.read_parquet(_year_file(settings, 2020))
    assert b.height == 4


def test_multi_root_extra_dates_identical_and_conflict(
    settings: Settings, built: SynthMarket, raw_root: Path, tmp_path: Path
) -> None:
    extra = tmp_path / "extra"
    # identical copy of the raw files
    shutil.copytree(raw_root / "us_stocks_sip", extra / "us_stocks_sip")
    # an extra later date only in `extra`
    later = SynthMarket(D(2017, 1, 11), D(2017, 1, 11))
    later.add_ticker("NEW", [3.0])
    later.write_raw_root(extra)
    # a conflicting file for an existing date
    clash_day = built.session(2)
    clash = extra / f"us_stocks_sip/day_aggs_v1/2016/12/{clash_day.isoformat()}.csv.gz"
    clash.write_bytes(
        gzip.compress(b"ticker,volume,open,close,high,low,window_start,transactions\n")
    )
    raw_before = sha256_file(raw_root / f"us_stocks_sip/day_aggs_v1/2016/12/{clash_day}.csv.gz")

    res = ingest_bars(settings, roots=[raw_root, extra])
    assert res.conflicts == 1
    assert res.identical_duplicates == len(built.sessions) - 1
    paths = DataPaths.from_settings(settings)
    cal = pl.read_parquet(paths.calendar)
    assert cal["session"].to_list() == [*built.sessions, D(2017, 1, 11)]
    # conflict: raw root kept
    row = cal.filter(pl.col("session") == clash_day).row(0, named=True)
    assert row["src_sha256"] == raw_before and not row["src"].startswith("/")
    doc = json.loads(conflicts_path(paths).read_text())
    assert doc[0]["session"] == clash_day.isoformat()
    assert doc[0]["rejected"] == clash.resolve().as_posix()
    # extra-root src is absolute and resolvable
    new = cal.filter(pl.col("session") == D(2017, 1, 11)).row(0, named=True)
    assert new["src"].startswith("/") and resolve_src(new["src"], settings).is_file()
    b17 = pl.read_parquet(_year_file(settings, 2017))
    assert "NEW" in b17["ticker"].to_list()
    assert read_manifest(paths)["build"]["bars"]["source_conflicts"] == 1


def test_default_roots_include_data_flatfiles(
    settings: Settings, built: SynthMarket, data_dir: Path
) -> None:
    later = SynthMarket(D(2017, 1, 11), D(2017, 1, 12))
    later.add_ticker("NEW", [3.0, 4.0])
    later.write_raw_root(data_dir / "flatfiles")
    res = ingest_bars(settings)
    assert res.n_sessions == len(built.sessions) + 2


def test_default_roots_prefer_data_flatfiles(
    settings: Settings, built: SynthMarket, data_dir: Path, raw_root: Path
) -> None:
    """D-035: `data/flatfiles` (current vintage) wins a clash; the raw archive fills gaps."""
    clash_day = built.session(2)
    reissue = SynthMarket(clash_day, clash_day)
    reissue.add_ticker("RE", [7.0])
    reissue.write_raw_root(data_dir / "flatfiles")
    ingest_bars(settings)
    cal = pl.read_parquet(DataPaths.from_settings(settings).calendar)
    row = cal.filter(pl.col("session") == clash_day).row(0, named=True)
    assert row["src"].startswith(str((data_dir / "flatfiles").resolve()))
    other = cal.filter(pl.col("session") == built.session(0)).row(0, named=True)
    assert not other["src"].startswith("/")  # raw archive fallback
    b = pl.read_parquet(_year_file(settings, clash_day.year))
    assert b.filter(pl.col("session") == clash_day)["ticker"].to_list() == ["RE"]


def test_sidecar_mismatch_raises(settings: Settings, built: SynthMarket, raw_root: Path) -> None:
    f = next((raw_root / "us_stocks_sip/day_aggs_v1").rglob("*.csv.gz"))
    f.with_name(f.name + ".sha256").write_text("0" * 64 + "  x\n")
    with pytest.raises(IngestIntegrityError):
        ingest_bars(settings)


def test_bad_header_raises(settings: Settings, raw_root: Path) -> None:
    p = raw_root / "us_stocks_sip/day_aggs_v1/2020/01/2020-01-02.csv.gz"
    p.parent.mkdir(parents=True)
    p.write_bytes(gzip.compress(b"ticker,open,close\nA,1,2\n"))
    with pytest.raises(IngestIntegrityError):
        ingest_bars(settings)


def test_never_writes_under_raw_root(settings: Settings, built: SynthMarket) -> None:
    bad = Settings(**{**settings.__dict__, "data_dir": settings.raw_root / "derived"})
    with pytest.raises(RawRootWriteError):
        ingest_bars(bad)
    assert not (settings.raw_root / "derived" / "parquet").exists()


def test_cli_ingest_bars(
    settings: Settings, built: SynthMarket, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    assert main(["ingest", "bars", "--year", "2017"]) == 0
    assert _year_file(settings, 2017).is_file() and not _year_file(settings, 2016).exists()
    assert main(["ingest", "bars", "--force"]) == 0
    assert "2016" in capsys.readouterr().out
