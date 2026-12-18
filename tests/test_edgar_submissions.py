"""T-FIL-1: submissions.zip -> filings / companies (M4 spec §4, §6.1).

Synthetic zip and mirror built in the test; no network."""

from __future__ import annotations

import datetime as dt
import json
import zipfile
from pathlib import Path

import polars as pl
import pytest

from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, read_manifest
from trdl.edgar.submissions import (
    availability_calendar,
    classify_member,
    filing_arrays,
    harmonise_acceptance,
    ingest_submissions,
    parse_items,
    report_path,
)
from trdl.hashing import sha256_bytes

D = dt.date


def main_doc(cik: str, rows: list[dict], **extra) -> dict:
    keys = sorted({k for r in rows for k in r})
    recent = {k: [r.get(k) for r in rows] for k in keys}
    return {
        "cik": cik,
        "name": extra.get("name", f"Co {cik}"),
        "entityType": "operating",
        "sic": "3720",
        "tickers": extra.get("tickers", ["XYZ"]),
        "exchanges": ["NYSE"],
        "formerNames": extra.get("former", []),
        "filings": {"recent": recent, "files": []},
    }


def cont_doc(rows: list[dict]) -> dict:
    keys = sorted({k for r in rows for k in r})
    return {k: [r.get(k) for r in rows] for k in keys}


def row(acc, form, fd, ts="", items="", **kw) -> dict:
    r = {
        "accessionNumber": acc,
        "form": form,
        "filingDate": fd,
        "reportDate": kw.get("rd", ""),
        "acceptanceDateTime": ts,
        "items": items,
        "fileNumber": "001-1",
        "isXBRL": kw.get("xbrl", 0),
        "primaryDocument": "doc.htm",
    }
    for k in kw.get("drop", ()):
        r.pop(k)
    return r


A = "0000000001"
B = "0000000002"


def build_zip(path: Path) -> None:
    docs = {
        f"CIK{A}.json": main_doc(
            A,
            [
                # 2024-03-05 Tue: 14:00 UTC = 09:00 ET -> same day
                row(
                    "0000000001-24-000001",
                    "8-K",
                    "2024-03-05",
                    "2024-03-05T14:00:00.000Z",
                    "2.2, 9.01",
                ),
                # 20:50 UTC = 15:50 ET (EST) >= 15:45 cutoff -> next session
                row(
                    "0000000001-24-000002", "10-Q", "2024-03-05", "2024-03-05T20:50:00.000Z", xbrl=1
                ),
                # multi-CIK accession (Form 4 under issuer A and owner B)
                row("0000000003-24-000009", "4", "2024-03-06", "2024-03-06T12:00:00.000Z"),
                # no acceptance -> filing_date_only -> first session strictly after
                row("0000000001-24-000003", "8-K", "2024-03-08", "", ""),
            ],
            former=[
                {
                    "name": "Old Co",
                    "from": "2001-01-01T00:00:00.000Z",
                    "to": "2019-05-01T00:00:00.000Z",
                }
            ],
        ),  # fmt: skip
        f"CIK{A}-submissions-001.json": cont_doc(
            [
                # duplicate of a main row: kept once
                row(
                    "0000000001-24-000001",
                    "8-K",
                    "2024-03-05",
                    "2024-03-05T14:00:00.000Z",
                    "2.2, 9.01",
                ),
                # pre-2015: dropped
                row("0000000001-14-000001", "10-K", "2014-12-31", "2014-12-31T15:00:00.000Z"),
                # missing optional keys (items, reportDate, isXBRL, primaryDocument)
                row(
                    "0000000001-15-000001",
                    "10-K",
                    "2015-03-02",
                    "2015-03-02T15:00:00.000Z",
                    drop=("items", "reportDate", "isXBRL", "primaryDocument"),
                ),
            ]
        ),  # fmt: skip
        f"CIK{B}.json": main_doc(
            B,
            [row("0000000003-24-000009", "4", "2024-03-06", "2024-03-06T12:00:00.000Z")],
            tickers=[],
        ),  # fmt: skip
    }
    with zipfile.ZipFile(path, "w") as zf:
        for name in sorted(docs, reverse=True):  # unsorted write order on purpose
            zf.writestr(name, json.dumps(docs[name]))
        zf.writestr("placeholder.txt", "x")


@pytest.fixture
def env(settings, tmp_path):
    paths = DataPaths.from_settings(settings)
    zp = tmp_path / "in" / "submissions.zip"
    zp.parent.mkdir()
    build_zip(zp)
    sess = [D(2024, 3, 4) + dt.timedelta(days=i) for i in range(14)]
    sess = [d for d in sess if d.weekday() < 5]
    cal = pl.DataFrame({"session": sess}, schema={"session": pl.Date})
    paths.calendar.parent.mkdir(parents=True, exist_ok=True)
    paths.calendar.write_bytes(parquet_bytes(cal))
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    # mirror: same 10-Q with a different acceptance (re-issued vintage), plus mirror-only row
    mdoc = main_doc(
        A,
        [
            row("0000000001-24-000002", "10-Q", "2024-03-05", "2024-03-05T20:51:00.000Z"),
            row("0000000001-24-000001", "8-K", "2024-03-05", "2024-03-05T14:00:00.000Z"),
            row("0000000001-24-000777", "8-K", "2024-03-01", "2024-03-01T14:00:00.000Z"),
        ],
    )
    (mirror / f"CIK{A}.json").write_text(json.dumps(mdoc))
    return paths, zp, mirror


def filings(paths: DataPaths) -> pl.DataFrame:
    return pl.read_parquet(paths.edgar / "filings" / "year=*" / "data.parquet").sort(
        "accession", "cik"
    )


def test_member_classification_and_arrays() -> None:
    assert classify_member("CIK0000000001.json") == ("main", "0000000001")
    assert classify_member("CIK0000000001-submissions-012.json") == ("cont", "0000000001")
    assert classify_member("placeholder.txt") is None
    arr = filing_arrays(cont_doc([row("a", "4", "2020-01-01", drop=("items",))]), "cont")
    assert arr["items"] == [None] and arr["form"] == ["4"]
    with pytest.raises(ValueError):
        filing_arrays({"accessionNumber": ["a", "b"], "form": ["4"]}, "cont")


def test_parse_items() -> None:
    items, n = parse_items(
        pl.Series(["2.2, 9.01", "", None, "5.02,7.01", "1.01"]),
        pl.Series(["8-K", "8-K", "8-K/A", "8-K/A", "10-K"]),
    )
    assert items.to_list() == [["2.02", "9.01"], [], [], ["5.02", "7.01"], None]
    assert n == 1


def test_ingest_end_to_end(settings, env) -> None:
    paths, zp, mirror = env
    rep = ingest_submissions(settings, zip_path=zp, mirror_dir=mirror, flush_rows=2)
    f = filings(paths)
    assert f.columns == [
        "accession", "cik", "form", "filing_date", "report_date", "acceptance_utc",
        "acceptance_et", "ts_basis", "items", "file_number", "primary_doc", "is_xbrl",
        "available_session", "src_file", "src_sha256",
    ]  # fmt: skip
    # pre-2015 dropped, duplicate dropped, multi-CIK accession kept under both CIKs
    assert f.height == 6
    assert rep["duplicate_rows_dropped"] == 1
    assert f.filter(pl.col("accession") == "0000000003-24-000009")["cik"].to_list() == [A, B]
    by = {r["accession"]: r for r in f.filter(pl.col("cik") == A).iter_rows(named=True)}
    r1 = by["0000000001-24-000001"]
    assert r1["items"] == ["2.02", "9.01"] and r1["available_session"] == D(2024, 3, 5)
    assert r1["acceptance_et"].hour == 9 and r1["ts_basis"] == "submissions"
    assert by["0000000001-24-000002"]["available_session"] == D(2024, 3, 6)
    assert by["0000000001-24-000002"]["is_xbrl"] is True
    assert by["0000000001-24-000002"]["items"] is None
    r3 = by["0000000001-24-000003"]
    assert r3["ts_basis"] == "filing_date_only" and r3["acceptance_utc"] is None
    assert r3["available_session"] == D(2024, 3, 11)  # strictly after Fri 2024-03-08
    old = by["0000000001-15-000001"]
    assert old["report_date"] is None and old["primary_doc"] is None and old["is_xbrl"] is None
    # 2015 filing precedes the data calendar: real XNYS session, not the first data session
    assert old["available_session"] == D(2015, 3, 2)  # Mon 15:00 UTC = 10:00 EST -> same day
    assert rep["by_year"]["2015"]["pre_data_calendar"] == 1
    assert f["src_file"].str.contains("!CIK").all()
    assert f["src_sha256"].unique().to_list() == [sha256_bytes(zp.read_bytes())]
    # companies with former names; tickers_current is labelled hindsight in the report
    c = pl.read_parquet(paths.edgar / "companies.parquet")
    assert c["cik"].to_list() == [A, B]
    assert c.filter(pl.col("cik") == A)["former_names"].to_list()[0][0]["name"] == "Old Co"
    assert "hindsight" in rep["tickers_current"]
    assert rep["skipped_members"] == ["placeholder.txt"]
    # cross-check: one acceptance mismatch on a shared accession; mirror-only row not a mismatch
    x = rep["mirror_cross_check"]
    assert x["shared"] == 2 and x["mismatches"] == 1 and x["mirror_only"] == 1
    assert x["listed"][0]["accession"] == "0000000001-24-000002"
    # harmonised to the later (mirror) acceptance: 20:51 UTC, still the next session
    assert by["0000000001-24-000002"]["acceptance_utc"].minute == 51
    assert rep["acceptance_harmonised_rows"] == 1
    assert json.loads(report_path(paths).read_text())["rows"] == 6
    # manifest registration
    files = read_manifest(paths)["files"]
    assert "edgar/companies.parquet" in files
    assert {k for k in files if k.startswith("edgar/filings/")} == {
        "edgar/filings/year=2015/data.parquet",
        "edgar/filings/year=2024/data.parquet",
    }


def test_idempotent_byte_identical_regardless_of_flush(settings, env) -> None:
    paths, zp, mirror = env
    ingest_submissions(settings, zip_path=zp, mirror_dir=mirror, flush_rows=1)
    snap = {p: p.read_bytes() for p in sorted(paths.edgar.rglob("*.parquet"))}
    rep1 = report_path(paths).read_bytes()
    ingest_submissions(settings, zip_path=zp, mirror_dir=mirror, flush_rows=1000)
    assert {p: p.read_bytes() for p in sorted(paths.edgar.rglob("*.parquet"))} == snap
    assert report_path(paths).read_bytes() == rep1


def test_mirror_never_written(settings, env) -> None:
    paths, zp, mirror = env
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in mirror.iterdir()}
    mirror.chmod(0o555)
    try:
        ingest_submissions(settings, zip_path=zp, mirror_dir=mirror)
    finally:
        mirror.chmod(0o755)
    assert {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in mirror.iterdir()} == before


def test_availability_calendar_prepends_xnys_before_data() -> None:
    s = availability_calendar([D(2017, 1, 3), D(2017, 1, 4)], D(2016, 12, 28))
    assert s.to_list() == [D(2016, 12, 28), D(2016, 12, 29), D(2016, 12, 30),
                           D(2017, 1, 3), D(2017, 1, 4)]  # fmt: skip


def test_harmonise_acceptance_takes_latest_across_ciks_and_mirror() -> None:
    utc = pl.Datetime("us", "UTC")
    t = dt.datetime(2024, 6, 6, 18, 51, 27, tzinfo=dt.UTC)
    four_h = dt.timedelta(hours=4)
    df = pl.DataFrame(
        {
            "accession": ["a", "a", "b", "c"],
            "cik": ["1", "2", "1", "1"],
            "acceptance_utc": [t, t + four_h, t, None],
        },
        schema={"accession": pl.String, "cik": pl.String, "acceptance_utc": utc},
    )
    mirror = pl.DataFrame(
        {"accession": ["b"], "cik": ["1"], "year": [2024], "form_m": ["8-K"],
         "acc_m": [t + four_h]},
        schema={"accession": pl.String, "cik": pl.String, "year": pl.Int32,
                "form_m": pl.String, "acc_m": utc},
    )  # fmt: skip
    out, n = harmonise_acceptance(df, mirror)
    # ET-labelled-Z copy under CIK 1 is replaced by the later value; never moved earlier
    assert out["acceptance_utc"].to_list() == [t + four_h, t + four_h, t + four_h, None]
    assert n == 2 and out.columns == df.columns
