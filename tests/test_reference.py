"""Reference ingest (spec §4, §5.1): T-REF-1..3 plus the acquisition layout of
docs/DATA.md §2.2. All data synthetic."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import polars as pl
import pytest
from synth import Dividend, Split, SynthMarket, TickerEvent, TickerRef, encode_cursor

from trdl.config import Settings
from trdl.data.paths import DataPaths, read_manifest
from trdl.data.reference import (
    SCHEMAS,
    SORT_KEYS,
    IntegrityError,
    cross_check_path,
    decode_cursor,
    ingest_reference,
    iter_pages,
    load_reference,
    report_path,
    strip_secrets,
    summarize,
    template_endpoint,
)

D = dt.date
KEY = "SENTINELKEY123"


def _market() -> SynthMarket:
    m = SynthMarket(D(2020, 1, 1), D(2020, 3, 31))
    s = m.sessions
    m.splits += [Split("AAA", s[10], 1, 2, id="S1"), Split("BBB", s[20], 10, 1, id="S2")]
    m.dividends += [
        Dividend("AAA", s[5], 0.5, id="V1", pay_date=s[9]),
        Dividend("CCC", s[6], 1.25, currency="CAD", id="V2"),
    ]
    m.ref(
        s[0],
        TickerRef("AAA", "BBGAAA000001", "1234"),
        TickerRef("BBB", cik="0000000002"),
        TickerRef("CCC"),
    )
    m.ref(s[21], TickerRef("AAA", "BBGAAA000001", "1234"), TickerRef("DDD", "BBGDDD000001"))
    m.ref(
        None,
        TickerRef("ZZZ", "BBGZZZ000001", active=False, delisted_utc="2020-02-03T05:00:00Z"),
    )
    m.events.append(TickerEvent("BBGAAA000001", s[0], "AAA"))
    return m


# --------------------------------------------------------------------------- acquisition layout


def _write(path: Path, body: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()
    path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n")
    return digest


def write_acquisition_source(
    project: Path,
    splits: list[dict],
    tickers: dict[tuple[str | None, str], list[dict]],
    events: dict[str, dict | None],
    page_size: int = 2,
    truncate: set[tuple[str | None, str]] = frozenset(),  # type: ignore[assignment]
) -> Path:
    """Mimic scripts/acquire/reference_sync.py: data/raw_api/<slice>/page_NNNNN.json,
    manifest `path` relative to the project root, opaque cursors, page-1 `params`."""
    src = project / "data" / "raw_api"
    lines: list[dict] = []

    def chain(slice_: str, endpoint: str, params: dict, rows: list[dict]) -> None:
        chunks = [rows[i : i + page_size] for i in range(0, len(rows), page_size)] or [[]]
        for k, chunk in enumerate(chunks, 1):
            body: dict = {"results": chunk, "status": "OK", "request_id": f"{slice_}{k}"}
            if k < len(chunks):
                body["next_url"] = f"https://api.massive.com{endpoint}?cursor=OPAQUE{k}%3D%3D"
            p = src / slice_ / f"page_{k:05d}.json"
            digest = _write(p, json.dumps(body).encode())
            url = f"https://api.massive.com{endpoint}?" + (
                "&".join(f"{a}={b}" for a, b in params.items())
                if k == 1
                else f"cursor=OPAQUE{k - 1}"
            )
            lines.append(
                {
                    "endpoint": endpoint,
                    "url": url + f"&apiKey={KEY}",
                    "params": params if k == 1 else {},
                    "fetched_at": "2026-12-18T09:00:00+00:00",
                    "path": str(p.relative_to(project)),
                    "sha256": digest,
                    "bytes": 1,
                    "http_status": 200,
                    "slice": slice_,
                    "page": k,
                }
            )

    chain("splits/all", "/stocks/v1/splits", {"execution_date.gte": "2016-12-01"}, splits)
    for (date, active), rows in tickers.items():
        name = (
            f"ticker_snapshots/date={date}/active={active}"
            if date
            else f"tickers/all_active={active}"
        )
        params = {"market": "stocks", "active": active, **({"date": date} if date else {})}
        before = len(lines)
        chain(name, "/v3/reference/tickers", params, rows)
        if (date, active) in truncate:
            last = lines.pop()
            assert len(lines) > before - 1
            (project / last["path"]).unlink()  # in progress: file not yet written either
    for figi, res in events.items():
        p = src / "ticker_events" / f"{figi}.json"
        status = 200 if res is not None else 404
        body = {"results": res, "status": "OK"} if res else {"status": "NOT_FOUND"}
        digest = _write(p, json.dumps(body).encode())
        lines.append(
            {
                "endpoint": "/vX/reference/tickers/{id}/events",
                "url": f"https://api.massive.com/vX/reference/tickers/{figi}/events?types=ticker_change",
                "params": {"types": "ticker_change"},
                "fetched_at": "2026-12-18T10:00:00+00:00",
                "path": str(p.relative_to(project)),
                "sha256": digest,
                "bytes": 1,
                "http_status": status,
                "composite_figi": figi,
            }
        )
    (src / "manifest.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return src


def _tick(t: str, figi: str | None = None, cik: str | None = None, **kw: object) -> dict:
    return {"ticker": t, "name": t, "type": "CS", "active": True, "composite_figi": figi,
            "cik": cik, **kw}  # fmt: skip


def _real_splits() -> list[dict]:
    return [
        {"id": "S1", "execution_date": "2020-01-15", "split_from": 1.0, "split_to": 4.0,
         "ticker": "AAA", "adjustment_type": "stock_dividend"},
        {"id": "S9", "execution_date": "2027-02-08", "split_from": 10.0, "split_to": 1.0,
         "ticker": "EEE", "adjustment_type": "reverse_split", "historical_adjustment_factor": 10},
        {"id": "S3", "execution_date": "2020-01-20", "split_from": 2.0, "split_to": 3.0,
         "ticker": "FFF", "adjustment_type": "forward_split", "historical_adjustment_factor": 0.6},
    ]  # fmt: skip


# --------------------------------------------------------------------------- T-REF-1


@pytest.mark.parametrize("layout", ["manifest", "legacy"])
def test_ref1_pages_from_both_layouts(tmp_path: Path, layout: str) -> None:
    m = _market()
    written = m.write_api_source(tmp_path / "src", layout=layout, api_key=KEY)
    pages = list(iter_pages([tmp_path / "src"]))
    assert len(pages) == len(written)
    assert [p.seq for p in pages] == sorted(p.seq for p in pages)
    for p, w in zip(pages, written, strict=True):
        assert (
            p.file == w.file
            and p.sha256 == w.sha256
            and p.endpoint == template_endpoint(w.endpoint)
        )
        assert KEY not in p.url and "apiKey" not in p.url
        assert p.query == w.query  # cursor decoded
    dated = [p for p in pages if p.endpoint == "/v3/reference/tickers" and "cursor=" in p.url]
    assert dated and all(p.query.get("date") for p in dated if p.query.get("active") != "false")
    events = [p for p in pages if p.dataset == "ticker_events"]
    assert events[0].endpoint == "/vX/reference/tickers/{id}/events"


def test_ref1_cursor_and_key_helpers() -> None:
    q = {"date": "2020-01-02", "market": "stocks", "ap": "2", "as": ""}
    assert decode_cursor(encode_cursor(q)) == q
    assert decode_cursor("AQQJ--CFAgEAAQQAAAH7iBMAAgEJ-2qTAQ8EQVRJRg%3D%3D") == {}
    assert decode_cursor("not base64!!") == {}
    u = strip_secrets("https://x/v3/a?apiKey=K&b=1&API_KEY=K2&apikey=K3")
    assert u == "https://x/v3/a?b=1"


def test_ref1_acquisition_layout(tmp_path: Path) -> None:
    src = write_acquisition_source(
        tmp_path,
        _real_splits(),
        {("2020-01-01", "true"): [_tick("AAA", "BBGAAA000001", "1234"), _tick("BBB")] * 2},
        {"BBGAAA000001": {"composite_figi": "BBGAAA000001", "cik": "0000001234",
                          "events": [{"type": "ticker_change", "date": "2019-01-02",
                                      "ticker_change": {"ticker": "AAA"}}]},
         "BBGNONE00001": None},
    )  # fmt: skip
    pages = list(iter_pages([src]))
    assert all(KEY not in p.url for p in pages)
    tick = [p for p in pages if p.dataset == "tickers"]
    assert [p.page for p in tick] == [1, 2]
    assert all(p.query["date"] == "2020-01-01" and p.query["active"] == "true" for p in tick)
    tables, report = load_reference([src])
    sp = tables["splits"]
    assert sp["split_id"].to_list() == ["S1", "S3", "S9"]  # future-dated split kept
    assert sp["ratio"].to_list() == [4.0, 1.5, 0.1]
    assert sp["adjustment_type"].to_list() == ["stock_dividend", "forward_split", "reverse_split"]
    assert sp["src_file"][0] == "raw_api/splits/all/page_00001.json"
    ev = tables["ticker_events"]
    assert ev.rows() == [
        ("BBGAAA000001", "0000001234", D(2019, 1, 2), "ticker_change", "AAA",
         "raw_api/ticker_events/BBGAAA000001.json")
    ]  # fmt: skip
    assert report["ticker_events"]["figis_not_found"] == 1
    assert report["incomplete_chains"] == []


def test_dividends_real_fields(tmp_path: Path) -> None:
    src = tmp_path / "data" / "raw_api"
    body = {"results": [
        {"id": "V1", "ticker": "AAA", "ex_dividend_date": "2020-01-02", "pay_date": "2020-01-10",
         "declaration_date": "2019-12-20", "frequency": 4, "cash_amount": 0.5, "currency": "CAD",
         "distribution_type": "special", "split_adjusted_cash_amount": 0.5}]}  # fmt: skip
    p = src / "dividends/x/page_00001.json"
    digest = _write(p, json.dumps(body).encode())
    rec = {"url": "https://api.massive.com/stocks/v1/dividends?limit=5000", "path":
           "data/raw_api/dividends/x/page_00001.json", "sha256": digest, "slice": "dividends/x",
           "page": 1, "http_status": 200, "params": {"limit": 5000}, "fetched_at": "t"}  # fmt: skip
    (src / "manifest.jsonl").write_text(json.dumps(rec) + "\n")
    tables, _ = load_reference([src])
    row = tables["dividends"].row(0, named=True)
    assert row["dividend_type"] == "special" and row["currency"] == "CAD"
    assert row["record_date"] is None and row["declaration_date"] == D(2019, 12, 20)
    assert row["frequency"] == 4 and row["cash_amount"] == 0.5


# --------------------------------------------------------------------------- T-REF-2


@pytest.mark.parametrize("layout", ["manifest", "legacy"])
def test_ref2_sha_mismatch(tmp_path: Path, layout: str) -> None:
    pages = _market().write_api_source(tmp_path / "src", layout=layout)
    target = next(p for p in pages if "/dividends" in p.endpoint)
    target.file.write_bytes(target.file.read_bytes().replace(b"1.25", b"9.25"))
    with pytest.raises(IntegrityError):
        load_reference([tmp_path / "src"])


def test_ref2_missing_checksum(tmp_path: Path) -> None:
    pages = _market().write_api_source(tmp_path / "src", layout="legacy")
    Path(str(pages[0].file) + ".sha256").unlink()
    with pytest.raises(IntegrityError):
        load_reference([tmp_path / "src"])


# --------------------------------------------------------------------------- T-REF-3


def test_ref3_dedup_first_source_wins_and_no_snapshot_mixing(tmp_path: Path) -> None:
    s = SynthMarket(D(2020, 1, 1), D(2020, 3, 31)).sessions
    a, b = SynthMarket(s[0], s[-1]), SynthMarket(s[0], s[-1])
    a.splits.append(Split("AAA", s[10], 1, 2, id="S1"))
    b.splits += [
        Split("AAA", s[10], 1, 3, id="S1"),  # same id, different content: A wins
        Split("AAA", s[10], 1, 2, id="S1-legacy"),  # same (ticker, date), other id: dropped
        Split("BBB", s[11], 1, 2, id="S2"),  # only in B: kept
    ]
    a.dividends.append(Dividend("AAA", s[5], 0.5, id="V1"))
    b.dividends += [Dividend("AAA", s[5], 0.7, id="V1"), Dividend("CCC", s[5], 1.0, id="V3")]
    a.ref(s[0], TickerRef("AAA", "BBGA"), TickerRef("BBB", "BBGB"))
    b.ref(s[0], TickerRef("AAA", "BBGX"), TickerRef("BBB"), TickerRef("ZZZ", "BBGZ"))
    b.ref(s[1], TickerRef("QQQ", "BBGQ"))  # date only in B: used
    a.write_api_source(tmp_path / "a")
    b.write_api_source(tmp_path / "b", layout="legacy")
    tables, report = load_reference([tmp_path / "a", tmp_path / "b"])
    sp = tables["splits"]
    assert sp.select("split_id", "ticker", "ratio").rows() == [
        ("S1", "AAA", 2.0),
        ("S2", "BBB", 2.0),
    ]
    assert sp["src_file"][0].startswith("a/") and sp["src_file"][1].startswith("b/")
    assert report["splits"]["dup_id"] == 1 and report["splits"]["secondary_same_ticker_date"] == 1
    dv = tables["dividends"]
    assert dv.select("dividend_id", "cash_amount").rows() == [("V1", 0.5), ("V3", 1.0)]
    snap = tables["ticker_snapshots"]
    day0 = snap.filter(pl.col("snapshot_date") == s[0])
    assert day0.select("ticker", "composite_figi").rows() == [("AAA", "BBGA"), ("BBB", "BBGB")]
    assert set(day0["src_file"].str.split("/").list.first()) == {"a"}
    assert snap.filter(pl.col("snapshot_date") == s[1])["ticker"].to_list() == ["QQQ"]
    unused = [c for c in report["chains"] if not c["used"]]
    assert [c["problem"] for c in unused] == ["superseded_by_earlier_source"]


def test_ref3_incomplete_chain_detected_and_complete_source_preferred(tmp_path: Path) -> None:
    s = SynthMarket(D(2020, 1, 1), D(2020, 3, 31)).sessions
    a, b = SynthMarket(s[0], s[-1]), SynthMarket(s[0], s[-1])
    refs = [TickerRef(f"T{i}", f"BBG{i:09d}") for i in range(5)]
    a.ref(s[0], *refs)
    a.ref(s[3], *refs)
    b.ref(s[0], *refs)
    a.write_api_source(tmp_path / "a", drop_last_page=[s[0], s[3]])
    b.write_api_source(tmp_path / "b")
    tables, report = load_reference([tmp_path / "a", tmp_path / "b"])
    inc = {
        (c["source"].rsplit("/", 1)[-1], c["key"].get("date")) for c in report["incomplete_chains"]
    }
    assert inc == {("a", s[0].isoformat()), ("a", s[3].isoformat())}
    snap = tables["ticker_snapshots"]
    d0 = snap.filter(pl.col("snapshot_date") == s[0])
    assert d0.height == 5 and set(d0["src_file"].str.slice(0, 2)) == {"b/"}
    d3 = snap.filter(pl.col("snapshot_date") == s[3])  # only source: used although incomplete
    assert d3.height == 4 and set(d3["src_file"].str.slice(0, 2)) == {"a/"}


def test_acquisition_in_progress_and_restarted_slices(tmp_path: Path) -> None:
    rows = [_tick(f"T{i}", f"BBG{i:09d}") for i in range(5)]
    src = write_acquisition_source(
        tmp_path,
        [],
        {("2020-01-01", "true"): rows, ("2020-02-01", "true"): rows},
        {},
        truncate={("2020-02-01", "true")},
    )
    # a stale line from an earlier, abandoned attempt of the Jan slice (older fetched_at)
    man = src / "manifest.jsonl"
    lines = [json.loads(x) for x in man.read_text().splitlines()]
    stale = dict(next(x for x in lines if x["slice"].endswith("2020-01-01/active=true")))
    stale.update(fetched_at="2026-12-01T00:00:00+00:00", page=4,
                 path=stale["path"].replace("page_00001", "page_00004"))  # fmt: skip
    gone = dict(stale, path="data/raw_api/ticker_snapshots/date=2020-03-01/x/page_00001.json",
                slice="ticker_snapshots/date=2020-03-01/x", fetched_at="z")  # fmt: skip
    other = src / "other" / "x.json"
    other_sha = _write(other, b"{}")
    unknown = dict(stale, url="https://api.massive.com/v9/other", slice=None, page=None,
                   endpoint="/v9/other", path="data/raw_api/other/x.json",
                   sha256=other_sha)  # fmt: skip
    man.write_text(
        "".join(json.dumps(x) + "\n" for x in [stale, *lines, gone, unknown]) + "this is not json\n"
    )
    stats: list = []
    list(iter_pages([src], stats))
    st = stats[0]
    assert st.missing_files == 1 and st.bad_lines == 1 and st.superseded_lines >= 1
    assert dict(st.unknown_endpoints) == {"/v9/other": 1}
    tables, report = load_reference([src])
    assert report["unknown_endpoints"] == {"/v9/other": 1}
    snap = tables["ticker_snapshots"]
    assert snap.filter(pl.col("snapshot_date") == D(2020, 1, 1)).height == 5
    assert snap.filter(pl.col("snapshot_date") == D(2020, 2, 1)).height == 4
    (inc,) = report["incomplete_chains"]
    assert inc["key"]["date"] == "2020-02-01" and inc["problem"] == "last_page_has_next_url"


def test_events_progress_reported(tmp_path: Path) -> None:
    src = write_acquisition_source(
        tmp_path, [], {}, {"BBGA": {"composite_figi": "BBGA", "events": []}, "BBGB": None}
    )
    (src / "ticker_events" / "_FIGIS_REQUESTED.txt").write_text("BBGA\nBBGB\nBBGC\n")
    _, report = load_reference([src])
    ev = report["ticker_events"]
    assert (ev["figis_requested"], ev["figis_missing"], ev["complete"]) == (3, 1, False)


# --------------------------------------------------------------------------- outputs


def test_ingest_writes_exact_schemas_sorted_and_is_rerunnable(
    tmp_path: Path, settings: Settings
) -> None:
    m = _market()
    legacy = settings.raw_root / "legacy/massive-api"
    m.write_api_source(legacy, layout="legacy", api_key=KEY)
    raw_api = DataPaths.from_settings(settings).raw_api
    write_acquisition_source(settings.data_dir.parent, _real_splits(), {}, {})
    assert raw_api.is_dir()
    before = {p: p.stat().st_mtime_ns for p in settings.raw_root.rglob("*")}
    srcs = (raw_api, legacy)  # explicit opt-in merge (default is raw_api only, D-036)
    res = ingest_reference(settings, srcs)
    paths = DataPaths.from_settings(settings)
    for table, schema in SCHEMAS.items():
        df = pl.read_parquet(paths.reference(table))
        assert dict(df.schema) == schema
        assert df.equals(df.sort(SORT_KEYS[table], nulls_last=False, maintain_order=True))
    assert res.rows["splits"] == 4  # S1 (raw_api, ratio 4) + S2 (legacy only) + S3 + S9
    sp = pl.read_parquet(paths.reference("splits"))
    assert sp.filter(pl.col("split_id") == "S1")["ratio"].item() == 4.0
    snap = pl.read_parquet(paths.reference("ticker_snapshots"))
    zzz = snap.filter(pl.col("ticker") == "ZZZ").row(0, named=True)
    assert zzz["listing_kind"] == "all" and zzz["snapshot_date"] is None
    assert zzz["delisted_date"] == D(2020, 2, 3) and zzz["active"] is False
    aaa = snap.filter(pl.col("ticker") == "AAA").row(0, named=True)
    assert aaa["cik"] == "0000001234" and aaa["listing_kind"] == "dated"
    rp = report_path(paths)
    report = json.loads(rp.read_text())
    assert {s["source"] for s in report["sources"]} == {
        "$TRDL_DATA_DIR/raw_api",
        "$TRDL_RAW_ROOT/legacy/massive-api",
    }
    man = read_manifest(paths)
    assert "reference/splits.parquet" in man["files"] and "reference" in man["build"]
    snapshot1 = {t: paths.reference(t).read_bytes() for t in SCHEMAS}
    res2 = ingest_reference(settings, srcs)
    assert not any(res2.written.values())
    assert snapshot1 == {t: paths.reference(t).read_bytes() for t in SCHEMAS}
    assert rp.read_text() == json.dumps(report, indent=1, sort_keys=True) + "\n"
    assert before == {p: p.stat().st_mtime_ns for p in settings.raw_root.rglob("*")}
    blob = b"".join(snapshot1.values()) + rp.read_bytes() + paths.manifest.read_bytes()
    assert KEY.encode() not in blob


def test_legacy_cache_is_cross_check_only(settings: Settings) -> None:
    """D-036: the legacy cache is compared, never merged; tables equal the default build."""
    _market().write_api_source(
        settings.raw_root / "legacy/massive-api", layout="legacy", api_key=KEY
    )
    write_acquisition_source(settings.data_dir.parent, _real_splits(), {}, {})
    paths = DataPaths.from_settings(settings)
    ingest_reference(settings)
    plain = paths.reference("splits").read_bytes()
    sp = pl.read_parquet(paths.reference("splits"))
    assert sp["split_id"].to_list() == ["S1", "S3", "S9"]  # legacy-only S2 not merged
    report = json.loads(report_path(paths).read_text())
    assert [s["source"] for s in report["sources"]] == ["$TRDL_DATA_DIR/raw_api"]
    before = {p: p.stat().st_mtime_ns for p in settings.raw_root.rglob("*")}
    res = ingest_reference(settings, legacy_check=True)
    assert paths.reference("splits").read_bytes() == plain
    check = json.loads(cross_check_path(paths).read_text())
    assert check["available"] is True
    assert check["legacy_sources"] == ["$TRDL_RAW_ROOT/legacy/massive-api"]
    # legacy S1 shares the id with raw_api's S1; S2 (BBB) is legacy-only
    assert check["splits"]["legacy_only"] == 1
    assert check["splits"]["legacy_only_non_fund"] == 1
    assert check["splits"]["sample_non_fund"][0]["ticker"] == "BBB"
    assert res.report["legacy_cross_check"] == check
    assert any("legacy cross-check splits: 1" in line for line in summarize(res))
    assert before == {p: p.stat().st_mtime_ns for p in settings.raw_root.rglob("*")}


def test_cli_ingest_reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from trdl.cli import main

    raw, data = tmp_path / "raw", tmp_path / "data"
    raw.mkdir()
    _market().write_api_source(data / "raw_api", api_key=KEY)
    monkeypatch.setenv("TRDL_RAW_ROOT", str(raw))
    monkeypatch.setenv("TRDL_DATA_DIR", str(data))
    assert main(["ingest", "reference"]) == 0
    out = capsys.readouterr().out
    assert "splits: 2 rows" in out and KEY not in out
    pages = next(iter((data / "raw_api").glob("pages/*.json")))
    pages.write_bytes(b"{}")
    assert main(["ingest", "reference"]) == 4
