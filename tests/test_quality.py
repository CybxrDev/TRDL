"""Data quality report (T-Q-1) on a synthetic market."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl
import pytest
from synth import Bar, Split, SynthMarket, TickerRef, delisting, split_2_for_1, ticker_reuse

from trdl.cli import main
from trdl.config import Settings
from trdl.data.identity import build_identity
from trdl.data.ingest import ingest_bars
from trdl.data.quality import build_report
from trdl.data.reference import ingest_reference

D = dt.date
HOLE = D(2020, 1, 15)  # a real XNYS session left out of the flat files
NOW = dt.datetime(2026, 12, 18, 12, 0, 0, tzinfo=dt.UTC)


def _flat(n: int, px: float) -> list[float]:
    return [px] * n


@pytest.fixture
def market(settings: Settings, raw_root: Path) -> SynthMarket:
    m = SynthMarket(D(2020, 1, 2), D(2020, 4, 30), holes=frozenset({HOLE}))
    n = len(m.sessions)
    m.add_ticker("AAA", _flat(n, 20.0), volume=5_000_000)
    m.ref(m.session(0), TickerRef("AAA", "BBGAAA000001", "0000000001"))
    m.duplicate_rows.append(("AAA", m.session(5)))
    split_2_for_1(m)  # recorded split with its jump: must not be flagged
    # planted missed 2:1 split (no record), liquid
    path = _flat(30, 100.0) + _flat(n - 30, 50.0)
    m.add_ticker("MISS", path, opens=path, volume=2_000_000)
    m.ref(m.session(0), TickerRef("MISS", "BBGMISS00001", "0000000002"))
    # recorded split without a price jump
    days = m.add_ticker("SWJ", _flat(n, 40.0))
    m.splits.append(Split("SWJ", days[30], 1, 2))
    m.ref(m.session(0), TickerRef("SWJ", "BBGSWJ000001", "0000000003"))
    # high < low row
    m.add_ticker("BADB", _flat(n, 10.0))
    m.set_bar("BADB", m.session(10), Bar(10.0, 9.0, 11.0, 10.0))
    m.ref(m.session(0), TickerRef("BADB", "BBGBADB00001", "0000000004"))
    ticker_reuse(m)
    delisting(m)  # delisted with reference date
    m.add_ticker("GONE", _flat(20, 8.0))  # stops printing, no delisted date
    m.ref(m.session(0), TickerRef("GONE", "BBGGONE00001", "0000000005"))
    m.add_ticker("NOREF", _flat(n, 3.0))  # no reference -> uncertain identity
    m.write_raw_root(raw_root)
    m.write_api_source(settings.data_dir / "raw_api")
    ingest_bars(settings)
    ingest_reference(settings, sources=[settings.data_dir / "raw_api"])
    build_identity(settings)
    return m


def test_t_q_1_detects_planted_problems(settings: Settings, market: SynthMarket) -> None:
    before = {p: p.stat().st_mtime_ns for p in settings.raw_root.rglob("*")}
    res = build_report(settings, NOW)
    c = res.counts
    assert res.out_dir.name == "20261218T120000Z"
    assert c["sessions"]["missing_list"] == [HOLE.isoformat()]
    assert "2020-01-20" in c["sessions"]["extra_list"]  # MLK day is in the synthetic files
    assert c["bar_sanity"]["duplicate"] == 2
    assert c["bar_sanity"]["high_lt_low"] == 1

    miss = pl.read_csv(res.out_dir / "jumps_probable_missed_split.csv")
    assert miss["ticker"].to_list() == ["MISS"]
    assert miss["matched_k"].to_list() == [2.0] and miss["direction"].to_list() == ["forward"]
    assert miss["high_confidence"].to_list() == [True]
    assert c["jumps"]["probable_missed_split_high_confidence"] == 1
    assert c["jumps"]["explained_by_split"] >= 1  # SPLT's recorded split
    sc = pl.read_csv(res.out_dir / "split_checks.csv")
    swj = sc.filter(pl.col("status") == "split_without_jump")
    assert swj["ticker"].to_list() == ["SWJ"]
    assert c["jumps"]["recorded_splits_split_without_jump"] == 1

    idn = c["identity"]
    assert idn["tickers_reused"] == 1
    reuse = pl.read_csv(res.out_dir / "ticker_reuse.csv")
    assert set(reuse["ticker"]) == {"REUS"} and reuse.height == 2
    gone = pl.read_csv(res.out_dir / "delisted_sids.csv")
    no_date = gone.filter(pl.col("delisted_date").is_null())["last_ticker"].to_list()
    assert "GONE" in no_date
    assert "DLST" in gone.filter(pl.col("delisted_date").is_not_null())["last_ticker"].to_list()
    assert idn["identity_uncertain"] >= 1
    unc = pl.read_csv(res.out_dir / "identity_uncertain_by_dollar_volume.csv")
    assert "NOREF" in unc["last_ticker"].to_list()

    md = (res.out_dir / "quality.md").read_text()
    for heading in ("## 1. Sessions", "## 2. Bar sanity", "## 3. Suspicious jumps",
                    "## 4. Splits and dividends", "## 5. Ticker reuse",
                    "## 6. Delisted coverage", "## 7. Identity", "## 8. Day-bar vintage",
                    "## 9. Legacy reference"):  # fmt: skip
        assert heading in md
    assert str(settings.data_dir) not in md and str(settings.raw_root) not in md
    doc = json.loads((res.out_dir / "quality.json").read_text())
    assert doc["headline"]["probable_missed_splits"] == 1
    assert before == {p: p.stat().st_mtime_ns for p in settings.raw_root.rglob("*")}


def test_vintage_diff_counts_changed_rows(
    settings: Settings, market: SynthMarket, raw_root: Path
) -> None:
    # second root = "current vintage" with one changed close and one extra row on one date
    m2 = market
    s = m2.session(3)
    m2.set_bar("AAA", s, Bar(20.0, 21.0, 19.0, 20.5, 5_000_000))
    m2.add_ticker("NEWV", [1.0], start=3)
    flat = settings.data_dir / "flatfiles"
    m2.write_raw_root(flat)
    # remove other dates from the flatfiles root so they fall back to the archive
    for p in flat.rglob("*.csv.gz"):
        if p.name != f"{s.isoformat()}.csv.gz":
            p.unlink()
    ingest_bars(settings, force=True)
    build_identity(settings)
    res = build_report(settings, NOW)
    v = res.counts["vintage"]
    assert v["dates_compared"] == 1
    assert v["only_current"] == 1 and v["changed_ohlcv"] == 1 and v["only_backup"] == 0
    assert v["archive_only_sessions"] == len(m2.sessions) - 1


def test_cli_quality_report(
    settings: Settings, market: SynthMarket, monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    docs = tmp_path / "docs_out.md"
    assert main(["quality", "report", "--docs-out", str(docs)]) == 0
    out = capsys.readouterr().out
    assert "quality report:" in out and "probable_missed_splits: 1" in out
    assert docs.read_text().startswith("# TRDL data quality report")
