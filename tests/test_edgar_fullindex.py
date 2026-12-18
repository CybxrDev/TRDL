"""Full-index diff (T-FIL-1 part), header parser, gap rows, D-056 audit. Synthetic only;
the HTTP layer is a fake `get` returning files written under tmp."""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path

import polars as pl
import pytest

from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, read_manifest
from trdl.edgar.cikmap import build_cik_sid
from trdl.edgar.client import FetchResult
from trdl.edgar.filing_events import write_filing_events
from trdl.edgar.fullindex import (
    diff_quarter,
    hash_order,
    header_url,
    master_url,
    parse_header,
    parse_master,
    quarters,
    report_path,
    run_fullindex,
    wilson,
)
from trdl.edgar.submissions import FILINGS_SCHEMA

D = dt.date
UTC = dt.UTC
X = "0000000001"
FUND = "0000000002"

MASTER_HEAD = (
    "Description:           Master Index of EDGAR Dissemination Feed\n"
    "Last Data Received:    March 31, 2024\n\n"
    "CIK|Company Name|Form Type|Date Filed|Filename\n"
    "--------------------------------------------------------------------------------\n"
)


def master(rows: list[tuple[str, str, str, str, str]]) -> bytes:
    body = "".join(f"{int(c)}|{n}|{f}|{d}|edgar/data/{int(c)}/{a}.txt\n" for c, n, f, d, a in rows)
    return gzip.compress((MASTER_HEAD + body).encode("latin-1"), mtime=0)


def header(acc: str, ts: str, form: str, items=(), companies=()) -> bytes:
    lines = [f"<SEC-HEADER>{acc}.hdr.sgml : 20240305", f"<ACCEPTANCE-DATETIME>{ts}",
             f"<ACCESSION-NUMBER>{acc}", f"<TYPE>{form}", "<PUBLIC-DOCUMENT-COUNT>2"]  # fmt: skip
    lines += [f"<ITEMS>{i}" for i in items]
    lines.append("<FILING-DATE>20240305")
    for role, cik, fn in companies:
        lines += [f"<{role}>", "<COMPANY-DATA>", "<CONFORMED-NAME>Co", f"<CIK>{cik}",
                  "</COMPANY-DATA>"]  # fmt: skip
        if fn:
            lines += ["<FILING-VALUES>", f"<FORM-TYPE>{form}", f"<FILE-NUMBER>{fn}",
                      "</FILING-VALUES>"]  # fmt: skip
        lines.append(f"</{role}>")
    lines.append("</SEC-HEADER>")
    return ("\n".join(lines) + "\n").encode()


class FakeClient:
    def __init__(self, root: Path, bodies: dict[str, bytes]) -> None:
        self.root, self.bodies, self.calls = root, bodies, []

    def get(self, url: str, *, refresh: bool = False) -> FetchResult:
        self.calls.append((url, refresh))
        body = self.bodies.get(url)
        if body is None and url.endswith("master.gz"):
            body = master([])
        p = self.root / hashlib.sha256(url.encode()).hexdigest()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body or b"not found")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        return FetchResult(url, 200 if body else 404, p, "network", sha, p.stat().st_size)


def test_quarters_and_urls() -> None:
    assert quarters(D(2015, 1, 1), D(2015, 8, 3)) == [(2015, 1), (2015, 2), (2015, 3)]
    assert quarters(D(2015, 11, 1), D(2016, 1, 3)) == [(2015, 4), (2016, 1)]
    assert master_url(2024, 1).endswith("/full-index/2024/QTR1/master.gz")
    assert header_url("0000000042", "0000950170-24-070068").endswith(
        "/data/42/000095017024070068/0000950170-24-070068.hdr.sgml"
    )


def test_parse_master_accession_from_filename() -> None:
    df = parse_master(
        master([("42", "ACME CORP", "8-K", "2024-03-05", "0000000042-24-000001"),
                ("7", "B", "SC 13G", "2024-03-06", "0000000007-24-000009"),
                ("8", "C", "SCHEDULE 13G", "2025-08-26", "0002075614-25-199450")])
    )  # fmt: skip
    assert df.rows() == [
        ("0000000042", "ACME CORP", "8-K", D(2024, 3, 5), "0000000042-24-000001"),
        ("0000000007", "B", "SC 13G", D(2024, 3, 6), "0000000007-24-000009"),
        ("0000000008", "C", "SCHEDULE 13G", D(2025, 8, 26), "0002075614-25-199450"),
    ]
    # plain (uncompressed) idx works too
    assert parse_master(gzip.decompress(master([]))).height == 0
    with pytest.raises(ValueError):
        parse_master(b"no separator here\n")
    with pytest.raises(ValueError, match="without an accession"):
        parse_master((MASTER_HEAD + "1|A|8-K|2024-01-02|edgar/data/1/x.txt\n").encode())


def test_diff_quarter_counts_and_missing() -> None:
    idx = pl.DataFrame(
        {"cik": [X, FUND, X, X], "company": ["a"] * 4, "form": ["8-K", "SC 13G", "SC 13G", "10-Q"],
         "date_filed": [D(2024, 3, 5)] * 4, "accession": ["a1", "g1", "g1", "q1"]}
    )  # fmt: skip
    fil = pl.DataFrame({"accession": ["a1", "z9"], "cik": [X, X], "form": ["8-K", "8-K"]})
    counts, missing = diff_quarter(idx, fil)
    c = {
        r[0]: r[1:]
        for r in counts.select("form", "index", "filings", "missing", "not_in_index").rows()
    }
    assert c == {"10-Q": (1, 0, 1, 0), "8-K": (1, 2, 0, 1), "SC 13G": (1, 0, 1, 0)}
    assert missing.select("accession", "cik").rows() == [("g1", X), ("g1", FUND), ("q1", X)]


def test_header_parser_multiple_items_and_companies() -> None:
    h = parse_header(
        header("0000000001-24-000001", "20240305163000", "8-K", items=["2.02", "9.1"],
               companies=[("FILER", "1", "001-5")])
    )  # fmt: skip
    assert (h.acceptance, h.form, h.items) == ("20240305163000", "8-K", ["2.02", "9.01"])
    assert h.companies == [("FILER", X, "001-5")]
    g = parse_header(
        header("0000000002-24-000002", "20240305090000", "SC 13G",
               companies=[("SUBJECT-COMPANY", "1", "005-77"), ("FILED-BY", "2", None)])
    )  # fmt: skip
    assert g.items == [] and g.subject_ciks() == [X]
    assert g.file_number(X) == "005-77" and g.file_number(FUND) is None


def test_wilson_and_hash_order() -> None:
    lo, hi = wilson(0, 2000)
    assert lo == 0.0 and 0 < hi < 0.003
    lo, hi = wilson(10, 100)
    assert lo < 0.1 < hi
    a = [f"acc-{i}" for i in range(50)]
    assert hash_order(a) == hash_order(list(reversed(a)))


def _u(day: int, hour: int) -> dt.datetime:
    return dt.datetime(2024, 3, day, hour, 0, tzinfo=UTC)


def _filings(rows: list[tuple]) -> pl.DataFrame:
    recs = [
        {"accession": a, "cik": c, "form": f, "filing_date": fd, "report_date": None,
         "acceptance_utc": ts, "acceptance_et": None, "ts_basis": "submissions",
         "items": it, "file_number": fn, "primary_doc": None, "is_xbrl": False,
         "available_session": None, "src_file": "zip", "src_sha256": "ab"}
        for a, c, f, fd, ts, it, fn in rows
    ]  # fmt: skip
    return pl.DataFrame(recs, schema=FILINGS_SCHEMA)


@pytest.fixture
def env(settings, tmp_path):
    paths = DataPaths.from_settings(settings)
    sess = [D(2024, 3, 4) + dt.timedelta(days=i) for i in range(21)]
    sess = [d for d in sess if d.weekday() < 5]
    paths.calendar.parent.mkdir(parents=True, exist_ok=True)
    paths.calendar.write_bytes(parquet_bytes(pl.DataFrame({"session": sess})))
    f = _filings([
        # in submissions; zip 14:00 UTC == header 09:00 ET (EST) -> correct
        ("0000000001-24-000001", X, "8-K", D(2024, 3, 5), _u(5, 14), ["2.02"], "001-5"),
        # ET-labelled-Z bug: zip 11:00 "UTC" while header 11:00 ET (= 16:00 UTC)
        ("0000000001-24-000002", X, "8-K", D(2024, 3, 6), _u(6, 11), ["8.01"], "001-5"),
        # mirror-verified accession
        ("0000000001-24-000003", X, "10-Q", D(2024, 3, 7), _u(7, 21), None, "001-5"),
    ])  # fmt: skip
    t = paths.edgar / "filings" / "year=2024" / "data.parquet"
    t.parent.mkdir(parents=True)
    t.write_bytes(parquet_bytes(f))
    sec = pl.DataFrame(
        [("X", X, "CS", D(2020, 1, 2), D(2026, 1, 2)),
         ("Y", FUND, "CS", D(2020, 1, 2), D(2026, 1, 2))],
        schema={"sid": pl.String, "cik": pl.String, "type": pl.String,
                "first_bar": pl.Date, "last_bar": pl.Date}, orient="row",
    )  # fmt: skip
    attrs = pl.DataFrame(
        [("X", D(2020, 1, 1), X, "CS"), ("Y", D(2020, 1, 1), FUND, "CS")],
        schema={"sid": pl.String, "as_of": pl.Date, "cik": pl.String, "type": pl.String},
        orient="row",
    )
    (paths.edgar / "cik_sid.parquet").write_bytes(parquet_bytes(build_cik_sid(sec, attrs)))
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    mdoc = {"cik": X, "filings": {"recent": {
        "accessionNumber": ["0000000001-24-000003"], "filingDate": ["2024-03-07"],
        "form": ["10-Q"], "acceptanceDateTime": ["2024-03-07T21:00:00.000Z"]}}}  # fmt: skip
    (mirror / f"CIK{X}.json").write_text(json.dumps(mdoc))
    a1, a2, a3 = "0000000001-24-000001", "0000000001-24-000002", "0000000001-24-000003"
    g1, g2, p1, f4 = (
        "0000000002-24-000010", "0000000002-24-000011", "0000000009-24-000001",
        "0000000002-24-000012",
    )  # fmt: skip
    bodies = {
        master_url(2024, 1): master([
            ("1", "X", "8-K", "2024-03-05", a1), ("1", "X", "8-K", "2024-03-06", a2),
            ("1", "X", "10-Q", "2024-03-07", a3),
            # missing from submissions: SC 13G by Y about X (both listings)
            ("2", "Y", "SC 13G", "2024-03-08", g1), ("1", "X", "SC 13G", "2024-03-08", g1),
            # missing 8-K of X; beyond the cap when cap=1 (hash order decides)
            ("1", "X", "8-K", "2024-03-11", g2),
            # missing, unmappable (private filer) -> no header fetch
            ("9", "P", "8-K", "2024-03-11", p1),
            # missing Form 4 -> not an event form here
            ("1", "X", "4", "2024-03-11", f4),
        ]),
        header_url(X, a1): header(a1, "20240305090000", "8-K", ["2.02"], [("FILER", "1", "001-5")]),
        header_url(X, a2): header(a2, "20240306110000", "8-K", ["8.01"], [("FILER", "1", "001-5")]),
        header_url(X, a3): header(a3, "20240307160000", "10-Q", [], [("FILER", "1", "001-5")]),
        header_url(X, g1): header(g1, "20240308100000", "SC 13G", [],
                                  [("SUBJECT-COMPANY", "1", "005-77"), ("FILED-BY", "2", None)]),
        header_url(X, g2): header(g2, "20240311093000", "8-K", ["1.01", "9.01"],
                                  [("FILER", "1", "001-5")]),
    }  # fmt: skip
    client = FakeClient(tmp_path / "net", bodies)
    return paths, client, mirror, (a1, a2, a3, g1, g2, p1, f4)


def test_run_fullindex_end_to_end(settings, env) -> None:
    paths, client, mirror, (a1, a2, a3, g1, g2, p1, f4) = env
    rep = run_fullindex(settings, client, today=D(2024, 3, 20), mirror_dir=mirror)
    # current quarter fetched as a refresh slice, older ones normally
    q_calls = [c for c in client.calls if c[0].endswith("master.gz")]
    assert len(q_calls) == len(quarters(D(2015, 1, 1), D(2024, 3, 20)))
    assert q_calls[-1] == (master_url(2024, 1), True) and q_calls[0][1] is False
    assert rep["quarters"]["2024Q1"]["missing"] == 4
    c = rep["completeness_by_year_form"]["2024"]
    assert c["SC 13G"] == {"index": 1, "filings": 0, "missing": 1, "not_in_index": 0}
    assert rep["gaps"]["mappable_accessions"] == 2 and rep["gaps"]["headers_fetched"] == 2
    hdr_urls = {u for u, _ in client.calls if u.endswith(".hdr.sgml")}
    assert header_url(X, p1) not in hdr_urls and header_url(X, f4) not in hdr_urls

    extra = pl.read_parquet(paths.edgar / "filings_extra.parquet")
    assert extra.select("accession", "cik", "ts_basis", "file_number").rows() == [
        (g1, X, "header", "005-77"), (g1, FUND, "header", None), (g2, X, "header", "001-5"),
    ]  # fmt: skip
    assert extra.filter(pl.col("accession") == g2)["items"].to_list() == [["1.01", "9.01"]]

    au = rep["audit"]
    assert au["header_ok"] == 3
    assert au["unverified"]["n"] == 2 and au["unverified"]["submissions_too_early"] == 1
    assert au["unverified"]["max_early_hours"] == pytest.approx(5.0)
    assert au["unverified"]["covered_by_5h_delay"] == 1
    assert au["mirror_verified"]["n"] == 1 and au["mirror_verified"]["submissions_too_early"] == 0
    assert au["items_8k"] == {"n": 2, "equal": 2}

    ver = pl.read_parquet(paths.edgar / "acceptance_verified.parquet")
    assert dict(ver.select("accession", "source").rows())[a2] == "header"
    assert set(ver["accession"]) == {a1, a2, a3, g1, g2}
    m = read_manifest(paths)
    assert "edgar/acceptance_verified.parquet" in m["files"]
    assert "edgar/filings_extra.parquet" in m["files"]

    # filing_events picks up the header-corrected time and the supplement
    write_filing_events(settings)
    ev = pl.read_parquet(paths.edgar / "filing_events" / "year=*" / "data.parquet")
    cols = ev.select("accession", "sid", "available_session", "ts_verified")
    got = {(a, s): (str(d), v) for a, s, d, v in cols.iter_rows()}
    a2_row = ev.filter(pl.col("accession") == a2).row(0, named=True)
    assert a2_row["acceptance_et"].hour == 11  # header time, not the zip's 06:00 ET
    assert got[(a2, "X")] == ("2024-03-06", True)
    assert got[(g1, "X")] == ("2024-03-08", True) and (g1, "Y") not in got
    assert got[(g2, "X")] == ("2024-03-11", True)

    # idempotent
    b = report_path(paths).read_bytes()
    run_fullindex(settings, client, today=D(2024, 3, 20), mirror_dir=mirror)
    assert report_path(paths).read_bytes() == b


def test_gap_cap_falls_back_to_filing_date_only(settings, env) -> None:
    paths, client, mirror, (a1, a2, a3, g1, g2, p1, f4) = env
    rep = run_fullindex(settings, client, today=D(2024, 3, 20), mirror_dir=mirror, gap_cap=1,
                        audit_n=0)  # fmt: skip
    assert rep["gaps"]["headers_fetched"] == 1 and rep["audit"]["requested"] == 0
    extra = pl.read_parquet(paths.edgar / "filings_extra.parquet")
    assert sorted(set(extra["ts_basis"])) == ["filing_date_only", "header"]
    fdo = extra.filter(pl.col("ts_basis") == "filing_date_only")
    assert fdo["acceptance_utc"].null_count() == fdo.height
    assert fdo["src_file"].unique().to_list() == ["full-index"]
