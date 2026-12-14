"""Self-tests for tests/synth.py: everything written is read back and checked."""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import polars as pl
import pytest
from synth import (
    HEADER,
    Bar,
    Split,
    SynthMarket,
    TickerRef,
    business_days,
    decode_cursor,
    delisting,
    dividend,
    gap_through_stop,
    rename_same_figi,
    split_2_for_1,
    ticker_reuse,
    window_start_ns,
)

D = dt.date


def _market() -> SynthMarket:
    m = SynthMarket(D(2020, 1, 1), D(2020, 6, 30), holes=frozenset({D(2020, 1, 20)}))
    split_2_for_1(m)
    dividend(m)
    delisting(m)
    ticker_reuse(m)
    rename_same_figi(m)
    gap_through_stop(m)
    return m


def _read_day(p: Path) -> pl.DataFrame:
    return pl.read_csv(gzip.decompress(p.read_bytes()), schema_overrides={"volume": pl.Float64})


def test_sessions_business_days_with_holes() -> None:
    s = business_days(D(2020, 1, 17), D(2020, 1, 22), [D(2020, 1, 20)])
    assert s == [D(2020, 1, 17), D(2020, 1, 21), D(2020, 1, 22)]


def test_window_start_dst() -> None:
    assert window_start_ns(D(2020, 1, 2)) == 1577941200000000000  # 05:00Z
    assert window_start_ns(D(2020, 3, 9)) == 1583726400000000000  # 04:00Z (after DST)


def test_raw_root_layout_header_and_values(tmp_path: Path) -> None:
    m = _market()
    files = m.write_raw_root(tmp_path)
    assert len(files) == len(m.sessions)
    assert D(2020, 1, 20) not in m.sessions
    assert not (tmp_path / "us_stocks_sip/day_aggs_v1/2020/01/2020-01-20.csv.gz").exists()
    for day in (m.session(10), m.session(60)):  # winter (05:00Z) and summer (04:00Z)
        p = tmp_path / f"us_stocks_sip/day_aggs_v1/{day:%Y/%m}/{day.isoformat()}.csv.gz"
        assert p in files
        assert gzip.decompress(p.read_bytes()).decode().splitlines()[0] == HEADER
        df = _read_day(p)
        assert df.columns == HEADER.split(",") and df.height > 0
        assert df["window_start"].unique().to_list() == [window_start_ns(day)]
        assert df["ticker"].to_list() == sorted(df["ticker"].to_list())
        assert set(df["ticker"]) == {t for t, b in m.bars.items() if day in b}
        for row in df.iter_rows(named=True):
            b = m.bar(row["ticker"], day)
            assert (row["open"], row["high"], row["low"], row["close"]) == (
                b.open,
                b.high,
                b.low,
                b.close,
            )
            assert row["volume"] == b.volume and row["transactions"] == b.transactions


def test_overrides_fractional_volume_null_tx_duplicates(tmp_path: Path) -> None:
    m = SynthMarket(D(2026, 2, 23), D(2026, 2, 24))
    day = m.sessions[0]
    m.set_bar(
        "AAA", day, Bar(1.5, 2.0, 1.0, 1.25, volume=10.5, transactions=None, window_start_ns=123)
    )
    m.duplicate_rows.append(("AAA", day))
    m.write_raw_root(tmp_path)
    df = _read_day(tmp_path / "us_stocks_sip/day_aggs_v1/2026/02/2026-02-23.csv.gz")
    assert df.height == 2
    assert df["volume"].to_list() == [10.5, 10.5]
    assert df["transactions"].null_count() == 2
    assert df["window_start"].to_list() == [123, 123]
    empty = _read_day(tmp_path / "us_stocks_sip/day_aggs_v1/2026/02/2026-02-24.csv.gz")
    assert empty.height == 0 and empty.columns == HEADER.split(",")


def test_deterministic_bytes(tmp_path: Path) -> None:
    for sub in ("a", "b"):
        m = _market()
        m.write_raw_root(tmp_path / sub / "raw")
        m.write_api_source(tmp_path / sub / "api", layout="manifest")
        m.write_api_source(tmp_path / sub / "legacy", layout="legacy")

    def digest(root: Path) -> dict[str, str]:
        return {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    assert digest(tmp_path / "a") == digest(tmp_path / "b")
    f = next((tmp_path / "a/raw").rglob("*.csv.gz")).read_bytes()
    assert f[4:8] == b"\0\0\0\0"  # gzip mtime field


def _read_manifest(src: Path) -> list[dict]:
    name = "manifest.jsonl" if (src / "manifest.jsonl").exists() else "urls.jsonl"
    return [json.loads(line) for line in (src / name).read_text().splitlines()]


@pytest.mark.parametrize("layout", ["manifest", "legacy"])
def test_api_source_reads_back(tmp_path: Path, layout: str) -> None:
    m = _market()
    pages = m.write_api_source(tmp_path, layout=layout)
    recs = _read_manifest(tmp_path)
    assert len(recs) == len(pages)
    if layout == "legacy":
        assert not (tmp_path / "manifest.jsonl").exists()
        assert all(set(r) == {"url", "file"} for r in recs)
    else:
        assert all({"url", "file", "sha256", "endpoint"} <= set(r) for r in recs)
    by_url = {}
    for r in recs:
        f = tmp_path / r["file"]
        data = f.read_bytes()
        expected = (
            r["sha256"] if layout == "manifest" else (Path(f"{f}.sha256").read_text().split()[0])
        )
        assert hashlib.sha256(data).hexdigest() == expected
        assert f.name == hashlib.sha256(r["url"].encode()).hexdigest() + ".json"
        by_url[r["url"]] = json.loads(data)

    # every chain followed via next_url reaches a terminal page; all rows recovered
    def collect(path: str) -> list[list[dict]]:
        chains = []
        for url, body in by_url.items():
            if urlsplit(url).path == path and "cursor=" not in url:
                rows = []
                while True:
                    rows += body["results"]
                    if "next_url" not in body:
                        break
                    body = by_url[body["next_url"]]
                chains.append(rows)
        return chains

    (splits,) = collect("/v3/reference/splits")
    assert {(s["ticker"], s["split_from"], s["split_to"]) for s in splits} == {("SPLT", 1, 2)}
    (divs,) = collect("/v3/reference/dividends")
    assert divs[0]["ticker"] == "DIVY" and divs[0]["cash_amount"] == 1.0
    tick = collect("/v3/reference/tickers")
    assert sum(len(c) for c in tick) == sum(len(v) for v in m.snapshots.values())
    events = [b for u, b in by_url.items() if "/events" in u]
    assert events[0]["results"]["composite_figi"] == "BBGRENM00001"


def test_cursor_carries_date_and_chain_is_paginated(tmp_path: Path) -> None:
    m = SynthMarket(D(2020, 1, 1), D(2020, 1, 31))
    day = m.sessions[3]
    m.ref(day, *(TickerRef(f"T{i}", f"BBG{i:09d}") for i in range(5)))
    pages = m.write_api_source(tmp_path, page_size=2)
    tick = [p for p in pages if p.endpoint == "/v3/reference/tickers"]
    assert len(tick) == 3
    assert [p.next_url is None for p in tick] == [False, False, True]
    for p in tick:
        assert p.query["date"] == day.isoformat()
    later = dict(parse_qsl(urlsplit(tick[1].url).query))
    assert set(later) == {"cursor"}
    assert "=" not in later["cursor"]
    assert decode_cursor(later["cursor"])["date"] == day.isoformat()
    assert tick[0].next_url == tick[1].url


def test_incomplete_chain_and_api_key(tmp_path: Path) -> None:
    m = SynthMarket(D(2020, 1, 1), D(2020, 1, 31))
    day = m.sessions[0]
    m.ref(day, *(TickerRef(f"T{i}") for i in range(3)))
    pages = m.write_api_source(tmp_path, drop_last_page=[day], api_key="SYNTHKEY")
    tick = [p for p in pages if p.endpoint == "/v3/reference/tickers"]
    assert len(tick) == 1 and tick[0].next_url is not None
    assert all("apiKey=SYNTHKEY" in r["url"] for r in _read_manifest(tmp_path))
    body = json.loads(tick[0].file.read_bytes())
    assert "SYNTHKEY" not in body["next_url"]


def test_presets_shape() -> None:
    m = SynthMarket(D(2020, 1, 1), D(2020, 12, 31))
    ex = split_2_for_1(m)
    prev = m.sessions[m.sessions.index(ex) - 1]
    assert m.bar("SPLT", prev).close == 100 and m.bar("SPLT", ex).close == 50
    assert m.splits == [Split("SPLT", ex, 1, 2)]
    ex = dividend(m, amount=2.0)
    assert m.bar("DIVY", ex).close == 48 and m.dividends[0].ex_date == ex
    last = delisting(m)
    assert max(m.bars["DLST"]) == last
    (gone,) = m.snapshots[None]
    assert gone.active is False and gone.delisted_utc.startswith(
        (last + dt.timedelta(days=1)).isoformat()
    )
    a, b = ticker_reuse(m)
    figis = {r.composite_figi for v in m.snapshots.values() for r in v if r.ticker == "REUS"}
    assert len(figis) == 2
    reus = sorted(m.bars["REUS"])
    assert m.sessions.index(b) - m.sessions.index(reus[14]) == 41
    new_start = rename_same_figi(m)
    assert max(m.bars["OLDN"]) < new_start == min(m.bars["NEWN"])
    g = gap_through_stop(m)
    prev = m.sessions[m.sessions.index(g) - 1]
    assert m.bar("GAPS", g).high < m.bar("GAPS", prev).close


def test_refuses_real_raw_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRDL_RAW_ROOT", str(tmp_path))
    m = SynthMarket(D(2020, 1, 1), D(2020, 1, 3))
    with pytest.raises(RuntimeError):
        m.write_raw_root(tmp_path / "x")
    with pytest.raises(RuntimeError):
        m.write_api_source(tmp_path / "y")
