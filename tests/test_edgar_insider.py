"""T-INS-1: insider data set parsing (synthetic zips built in code; no network, no real data)."""

from __future__ import annotations

import datetime as dt
import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pytest

from trdl.config import Settings
from trdl.data.paths import DataPaths
from trdl.edgar.insider import (
    DATASET_PAGE,
    MIRROR_SUBDIR,
    InsiderSourceError,
    build_insider_tx,
    candidate_new_quarters,
    fetch_missing,
    find_sources,
    insider_tx_dir,
    parse_quarter_zip,
    published_urls,
    quarter_end,
    year_summary,
)

SUB_COLS = [
    "ACCESSION_NUMBER",
    "FILING_DATE",
    "PERIOD_OF_REPORT",
    "DATE_OF_ORIG_SUB",
    "NO_SECURITIES_OWNED",
    "NOT_SUBJECT_SEC16",
    "FORM3_HOLDINGS_REPORTED",
    "FORM4_TRANS_REPORTED",
    "DOCUMENT_TYPE",
    "ISSUERCIK",
    "ISSUERNAME",
    "ISSUERTRADINGSYMBOL",
    "REMARKS",
]
RO_COLS = [
    "ACCESSION_NUMBER",
    "RPTOWNERCIK",
    "RPTOWNERNAME",
    "RPTOWNER_RELATIONSHIP",
    "RPTOWNER_TITLE",
    "RPTOWNER_TXT",
    "RPTOWNER_STREET1",
    "RPTOWNER_STREET2",
    "RPTOWNER_CITY",
    "RPTOWNER_STATE",
    "RPTOWNER_ZIPCODE",
    "RPTOWNER_STATE_DESC",
    "FILE_NUMBER",
]
ND_COLS = [
    "ACCESSION_NUMBER",
    "NONDERIV_TRANS_SK",
    "SECURITY_TITLE",
    "SECURITY_TITLE_FN",
    "TRANS_DATE",
    "TRANS_DATE_FN",
    "DEEMED_EXECUTION_DATE",
    "DEEMED_EXECUTION_DATE_FN",
    "TRANS_FORM_TYPE",
    "TRANS_CODE",
    "EQUITY_SWAP_INVOLVED",
    "EQUITY_SWAP_TRANS_CD_FN",
    "TRANS_TIMELINESS",
    "TRANS_TIMELINESS_FN",
    "TRANS_SHARES",
    "TRANS_SHARES_FN",
    "TRANS_PRICEPERSHARE",
    "TRANS_PRICEPERSHARE_FN",
    "TRANS_ACQUIRED_DISP_CD",
    "TRANS_ACQUIRED_DISP_CD_FN",
    "SHRS_OWND_FOLWNG_TRANS",
    "SHRS_OWND_FOLWNG_TRANS_FN",
    "VALU_OWND_FOLWNG_TRANS",
    "VALU_OWND_FOLWNG_TRANS_FN",
    "DIRECT_INDIRECT_OWNERSHIP",
    "DIRECT_INDIRECT_OWNERSHIP_FN",
    "NATURE_OF_OWNERSHIP",
    "NATURE_OF_OWNERSHIP_FN",
]
DE_COLS = [
    "ACCESSION_NUMBER",
    "DERIV_TRANS_SK",
    "SECURITY_TITLE",
    "SECURITY_TITLE_FN",
    "CONV_EXERCISE_PRICE",
    "CONV_EXERCISE_PRICE_FN",
    "TRANS_DATE",
    "TRANS_DATE_FN",
    "DEEMED_EXECUTION_DATE",
    "DEEMED_EXECUTION_DATE_FN",
    "TRANS_FORM_TYPE",
    "TRANS_CODE",
    "EQUITY_SWAP_INVOLVED",
    "EQUITY_SWAP_TRANS_CD_FN",
    "TRANS_TIMELINESS",
    "TRANS_TIMELINESS_FN",
    "TRANS_SHARES",
    "TRANS_SHARES_FN",
    "TRANS_TOTAL_VALUE",
    "TRANS_TOTAL_VALUE_FN",
    "TRANS_PRICEPERSHARE",
    "TRANS_PRICEPERSHARE_FN",
    "TRANS_ACQUIRED_DISP_CD",
    "TRANS_ACQUIRED_DISP_CD_FN",
    "EXCERCISE_DATE",
    "EXCERCISE_DATE_FN",
    "EXPIRATION_DATE",
    "EXPIRATION_DATE_FN",
    "UNDLYNG_SEC_TITLE",
    "UNDLYNG_SEC_TITLE_FN",
    "UNDLYNG_SEC_SHARES",
    "UNDLYNG_SEC_SHARES_FN",
    "UNDLYNG_SEC_VALUE",
    "UNDLYNG_SEC_VALUE_FN",
    "SHRS_OWND_FOLWNG_TRANS",
    "SHRS_OWND_FOLWNG_TRANS_FN",
    "VALU_OWND_FOLWNG_TRANS",
    "VALU_OWND_FOLWNG_TRANS_FN",
    "DIRECT_INDIRECT_OWNERSHIP",
    "DIRECT_INDIRECT_OWNERSHIP_FN",
    "NATURE_OF_OWNERSHIP",
    "NATURE_OF_OWNERSHIP_FN",
]


def tsv(cols: list[str], rows: list[dict[str, str]]) -> str:
    lines = ["\t".join(cols)] + ["\t".join(r.get(c, "") for c in cols) for r in rows]
    return "\n".join(lines) + "\n"


def sub(acc: str, filed: str, doc: str = "4", issuer: str = "0000001750", **kw: str) -> dict:
    return {
        "ACCESSION_NUMBER": acc,
        "FILING_DATE": filed,
        "PERIOD_OF_REPORT": kw.pop("period", filed),
        "DOCUMENT_TYPE": doc,
        "ISSUERCIK": issuer,
        "ISSUERNAME": "Synth Corp",
        "ISSUERTRADINGSYMBOL": "syn",
        "REMARKS": 'free "text" with a quote',
        "AFF10B5ONE": kw.pop("aff", ""),
        **kw,
    }


def nd(acc: str, sk: str, code: str, ad: str, shares: str, price: str, **kw: str) -> dict:
    return {
        "ACCESSION_NUMBER": acc,
        "NONDERIV_TRANS_SK": sk,
        "SECURITY_TITLE": "Common Stock",
        "TRANS_DATE": kw.pop("date", "02-JAN-2024"),
        "TRANS_FORM_TYPE": "4",
        "TRANS_CODE": code,
        "EQUITY_SWAP_INVOLVED": kw.pop("swap", "0"),
        "TRANS_SHARES": shares,
        "TRANS_PRICEPERSHARE": price,
        "TRANS_ACQUIRED_DISP_CD": ad,
        "DIRECT_INDIRECT_OWNERSHIP": "D",
        **kw,
    }


def make_zip(
    path: Path,
    subs: list[dict],
    owners: list[dict],
    nds: list[dict],
    des: list[dict] | None = None,
    aff: bool = False,
    sidecar: bool = True,
) -> Path:
    cols = SUB_COLS + (["AFF10B5ONE"] if aff else [])
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("SUBMISSION.tsv", tsv(cols, subs))
        zf.writestr("REPORTINGOWNER.tsv", tsv(RO_COLS, owners))
        zf.writestr("NONDERIV_TRANS.tsv", tsv(ND_COLS, nds))
        zf.writestr("DERIV_TRANS.tsv", tsv(DE_COLS, des or []))
    if sidecar:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_name(path.name + ".sha256").write_text(f"{sha}  {path.name}\n")
    return path


def owner(acc: str, cik: str, rel: str, title: str = "") -> dict:
    return {
        "ACCESSION_NUMBER": acc,
        "RPTOWNERCIK": cik,
        "RPTOWNERNAME": "X",
        "RPTOWNER_RELATIONSHIP": rel,
        "RPTOWNER_TITLE": title,
    }


@pytest.fixture
def q1(tmp_path: Path) -> Path:
    return make_zip(
        tmp_path / "2024q1_form345.zip",
        [
            sub("A-1", "03-JAN-2024", aff="1"),
            sub("A-2", "04-jan-2024", doc="4/A", aff="false"),
            sub("A-3", "bogus", aff=""),
        ],
        [
            owner("A-1", "0000000011", "Director,Officer", "CEO"),
            owner("A-1", "0000000012", "TenPercentOwner"),
            owner("A-2", "0000000013", "Other"),
        ],
        [
            nd("A-1", "1", "P", "A", "1000", "10.5", TRANS_SHARES_FN="F1"),
            nd("A-1", "2", "S", "D", "200", "0", swap="true"),
            nd("A-2", "3", "A", "A", "50", ""),
            nd("A-3", "4", "M", "A", "5", "-1", date="31-XYZ-2024"),
            nd("ORPHAN", "5", "P", "A", "1", "1"),
        ],
        [
            {
                "ACCESSION_NUMBER": "A-1",
                "DERIV_TRANS_SK": "1",
                "SECURITY_TITLE": "Option",
                "CONV_EXERCISE_PRICE": "5",
                "TRANS_DATE": "02-JAN-2024",
                "TRANS_CODE": "M",
                "TRANS_SHARES": "100",
                "TRANS_PRICEPERSHARE": "0",
                "TRANS_ACQUIRED_DISP_CD": "D",
                "UNDLYNG_SEC_SHARES": "100",
            }
        ],
        aff=True,
    )


def test_parse_joins_roles_values_dates(q1: Path) -> None:
    df, st = parse_quarter_zip(q1, "2024q1")
    assert st.lines_without_submission == 1 and "ORPHAN" not in df["accession"].to_list()
    assert st.has_aff10b5one and st.lines == 5 and st.nonderiv == 4 and st.deriv == 1
    r = df.filter(
        (pl.col("accession") == "A-1") & (pl.col("line_sk") == 1) & (pl.col("table") == "nonderiv")
    ).row(0, named=True)
    assert r["filing_date"] == dt.date(2024, 1, 3) and r["trans_date"] == dt.date(2024, 1, 2)
    assert r["value"] == pytest.approx(10500.0) and r["trans_code"] == "P"
    assert r["owner_ciks"] == [11, 12] and r["n_owners"] == 2
    assert r["is_director"] and r["is_officer"] and r["is_ten_pct"] and not r["is_other"]
    assert r["officer_title"] == "CEO" and r["issuer_cik"] == 1750 and r["issuer_ticker"] == "SYN"
    assert r["aff10b5one"] is True and r["has_footnotes"] is True and r["equity_swap"] is False
    s = df.filter((pl.col("accession") == "A-1") & (pl.col("line_sk") == 2)).row(0, named=True)
    assert s["value"] is None and s["equity_swap"] is True  # price 0 -> value null
    a2 = df.filter(pl.col("accession") == "A-2").row(0, named=True)
    assert a2["document_type"] == "4/A" and a2["filing_date"] == dt.date(2024, 1, 4)
    assert a2["aff10b5one"] is False and a2["value"] is None and a2["officer_title"] is None
    assert a2["is_other"] and not a2["is_director"]
    a3 = df.filter(pl.col("accession") == "A-3").row(0, named=True)
    assert a3["filing_date"] is None and a3["trans_date"] is None and a3["aff10b5one"] is None
    assert a3["owner_ciks"] is None and st.accessions_without_owner == 1
    assert a3["value"] is None  # negative price
    d = df.filter(pl.col("table") == "deriv").row(0, named=True)
    assert d["conv_exercise_price"] == 5.0 and d["underlying_shares"] == 100.0
    assert st.p_lines == 1 and st.s_lines == 1 and st.price_null_or_nonpos == 4


def test_aff10b5one_null_when_column_absent(tmp_path: Path) -> None:
    z = make_zip(
        tmp_path / "2016q1_form345.zip",
        [sub("B-1", "05-FEB-2016")],
        [owner("B-1", "1", "Officer", "CFO")],
        [nd("B-1", "1", "P", "A", "10", "2")],
    )
    df, st = parse_quarter_zip(z, "2016q1")
    assert not st.has_aff10b5one and df["aff10b5one"].null_count() == 1
    assert df.schema["aff10b5one"] == pl.Boolean


def test_sources_verify_sha(tmp_path: Path) -> None:
    d = tmp_path / "m"
    make_zip(d / "2014q4_form345.zip", [], [], [])  # before first quarter: ignored
    make_zip(d / "2015q2_form345.zip", [], [], [])
    make_zip(d / "2015q1_form345.zip", [], [], [])
    srcs = find_sources([(d, "local_mirror")])
    assert [s.quarter for s in srcs] == ["2015q1", "2015q2"]
    (d / "2015q2_form345.zip.sha256").write_text("0" * 64 + "\n")
    with pytest.raises(InsiderSourceError, match="mismatch"):
        find_sources([(d, "local_mirror")])
    make_zip(d / "2015q3_form345.zip", [], [], [], sidecar=False)
    (d / "2015q2_form345.zip.sha256").unlink()
    with pytest.raises(InsiderSourceError, match="sidecar"):
        find_sources([(d, "local_mirror")])


def test_quarter_helpers() -> None:
    assert quarter_end("2026q4") == dt.date(2026, 12, 31)
    assert quarter_end("2024q1") == dt.date(2024, 3, 31)
    assert candidate_new_quarters("2026q3", dt.date(2026, 12, 18)) == []
    assert candidate_new_quarters("2026q2", dt.date(2027, 1, 5)) == ["2026q3", "2026q4"]


PAGE = (
    '<a href="/files/structureddata/data/insider-transactions-data-sets/2026q1_form345.zip">'
    '<a href="/files/datastandardsinnovation/data/'
    'insider-transactions-data-sets/2026q3_form345.zip">'
)


@dataclass
class _Res:
    status: int
    path: Path


class FakeClient:
    def __init__(self, tmp: Path, page: str, status: int = 200) -> None:
        self.page = tmp / "page.html"
        self.page.write_text(page)
        self.status = status
        self.calls: list[tuple[str, bool]] = []

    def get(self, url: str, *, refresh: bool = False) -> _Res:
        self.calls.append((url, refresh))
        return _Res(self.status, self.page)


def test_published_urls_from_page() -> None:
    urls = published_urls(PAGE)
    assert urls["2026q3"] == (
        "https://www.sec.gov/files/datastandardsinnovation/data/"
        "insider-transactions-data-sets/2026q3_form345.zip"
    )
    assert set(urls) == {"2026q1", "2026q3"}


def test_fetch_missing_uses_page_and_stops_at_unlisted(tmp_path: Path) -> None:
    c = FakeClient(tmp_path, PAGE)
    assert fetch_missing(c, "2026q2", dt.date(2027, 1, 5)) == ["2026q3"]
    assert c.calls == [(DATASET_PAGE, True), (published_urls(PAGE)["2026q3"], False)]
    c2 = FakeClient(tmp_path, PAGE)
    assert fetch_missing(c2, "2026q3", dt.date(2026, 12, 18)) == [] and c2.calls == []
    with pytest.raises(InsiderSourceError):
        fetch_missing(FakeClient(tmp_path, PAGE, status=404), "2026q2", dt.date(2027, 1, 5))


def test_build_dedups_latest_wins_and_no_raw_writes(settings: Settings) -> None:
    mirror = settings.raw_root / MIRROR_SUBDIR
    make_zip(
        mirror / "2024q1_form345.zip",
        [sub("D-1", "29-MAR-2024"), sub("K-1", "01-FEB-2024")],
        [owner("D-1", "1", "Officer"), owner("K-1", "2", "Director")],
        [nd("D-1", "1", "P", "A", "1", "1"), nd("K-1", "1", "P", "A", "3", "3")],
    )
    make_zip(
        mirror / "2024q2_form345.zip",
        [sub("D-1", "01-APR-2024", aff="1")],
        [owner("D-1", "1", "Officer")],
        [nd("D-1", "1", "P", "A", "2", "2"), nd("D-1", "2", "S", "D", "1", "1")],
        aff=True,
    )
    before = sorted(p.name for p in mirror.iterdir())
    res = build_insider_tx(settings)
    assert sorted(p.name for p in mirror.iterdir()) == before
    out = res.out_dir
    assert out == insider_tx_dir(DataPaths.from_settings(settings))
    all_ = pl.read_parquet(out / "*.parquet")
    d1 = all_.filter(pl.col("accession") == "D-1")
    assert d1["quarter"].unique().to_list() == ["2024q2"] and d1.height == 2
    st = {s.quarter: s for s in res.quarters}
    assert st["2024q1"].dup_accessions_dropped == 1 and st["2024q1"].dup_lines_dropped == 1
    assert st["2024q1"].lines == 1 and st["2024q2"].dup_accessions_dropped == 0
    assert res.first_aff10b5one_quarter == "2024q2"
    assert set(res.files) == {"edgar/insider_tx/2024q1.parquet", "edgar/insider_tx/2024q2.parquet"}
    ys = year_summary(out).row(0, named=True)
    assert ys["year"] == 2024 and ys["rows"] == 3 and ys["p_buy"] == 2 and ys["s_sell"] == 1
    # idempotent: same bytes on rebuild
    res2 = build_insider_tx(settings)
    assert res2.files == res.files


def test_build_refuses_without_sources(settings: Settings) -> None:
    with pytest.raises(InsiderSourceError):
        build_insider_tx(settings)
