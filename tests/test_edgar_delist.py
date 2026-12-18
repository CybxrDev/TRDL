"""T-DEL-1: delisting classification from structured filings (M4 spec §6.4).
Synthetic data only."""

from __future__ import annotations

import datetime as dt
from typing import Any

import polars as pl
import pytest

from trdl.config import Settings
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, read_manifest
from trdl.data.store import Store
from trdl.edgar.delist import (
    CANDIDATE_SCHEMA,
    build_delist_classes,
    candidates,
    classes_path,
    classes_table,
    classify,
    evidence_filings,
    merge_classes,
    read_classes,
)

D = dt.date
LAST = D(2020, 6, 1)
CIK = "0000000001"


def cand(sid: str = "A", **kw: Any) -> dict[str, Any]:
    row = {
        "sid": sid, "type": "CS", "last_bar": LAST, "delisted_date": LAST + dt.timedelta(days=1),
        "basis": "delisted_date", "ciks": [CIK], "cik_basis": "cik_sid", "successor": False,
        "cik_continues": False, "last_close": 5.0,
    }  # fmt: skip
    row.update(kw)
    return row


def cands(*rows: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=CANDIDATE_SCHEMA, orient="row")


_ACC = iter(range(1, 10**6))


def fil(form: str, days: int, items: list[str] | None = None, cik: str = CIK,
        file_number: str | None = "001-1") -> dict[str, Any]:  # fmt: skip
    return {
        "accession": f"0000000000-20-{next(_ACC):06d}", "cik": cik, "form": form,
        "filing_date": LAST + dt.timedelta(days=days),
        "acceptance_utc": None, "ts_basis": "submissions",
        "items": items if form.startswith("8-K") else None, "file_number": file_number,
        "src_file": "x", "src_sha256": "h",
    }  # fmt: skip


FILINGS_SCHEMA = {
    "accession": pl.String, "cik": pl.String, "form": pl.String, "filing_date": pl.Date,
    "acceptance_utc": pl.Datetime("us", "UTC"), "ts_basis": pl.String,
    "items": pl.List(pl.String), "file_number": pl.String, "src_file": pl.String,
    "src_sha256": pl.String,
}  # fmt: skip


def filings(*rows: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=FILINGS_SCHEMA, orient="row")


def run(rows: list[dict[str, Any]], **kw: Any) -> tuple[str, str]:
    c = cands(cand(**kw))
    ev = evidence_filings(filings(*rows).lazy(), [CIK])
    d = classify(c, ev).row(0, named=True)
    return d["outcome"], d["rule_id"]


# ---- rules -----------------------------------------------------------------------------------


def test_r1_tender_plus_completion_is_cash_buyout() -> None:
    rows = [fil("SC TO-T", -40), fil("SC 14D9", -39), fil("8-K", 0, ["2.01", "3.01", "5.01"])]
    assert run(rows) == ("cash_buyout", "R1")
    # tender alone (offer not completed) => unknown
    assert run([fil("SC TO-T", -40)]) == ("unknown", "no_evidence")


def test_r2_proxy_plus_completion_or_dereg_after_last_bar() -> None:
    assert run([fil("DEFM14A", -60), fil("25-NSE", -5)]) == ("stock_merger", "R2")
    assert run([fil("425", -60), fil("15-12B", 10)]) == ("stock_merger", "R2")
    # 15-12B before the last bar does not complete R2
    assert run([fil("PREM14A", -60), fil("15-12B", -10)]) == ("unknown", "no_evidence")
    # R1 wins over R2 (both haircut 0)
    rows = [fil("DEFM14A", -90), fil("SC TO-T", -40), fil("8-K", 1, ["2.01"])]
    assert run(rows) == ("cash_buyout", "R1")


def test_r3_bankruptcy_and_conflict_with_merger() -> None:
    assert run([fil("8-K", -20, ["1.03", "9.01"])]) == ("failure", "R3")
    rows = [fil("8-K", -100, ["1.03"]), fil("DEFM14A", -60), fil("8-K", 0, ["2.01"])]
    assert run(rows) == ("unknown", "conflict")


def test_r4_notice_plus_delisting_needs_last_close_below_1() -> None:
    rows = [fil("8-K", -30, ["3.01"]), fil("25-NSE", 2)]
    assert run(rows, last_close=0.42) == ("failure", "R4")
    assert run(rows, last_close=3.0) == ("unknown", "r4_price_not_below_1")
    assert run(rows, last_close=None) == ("unknown", "r4_no_last_close")
    # merger evidence makes 3.01 an ordinary merger delisting notice (no R4)
    rows2 = [*rows, fil("425", -50)]
    assert run(rows2, last_close=0.42) == ("stock_merger", "R2")


def test_window_bounds_point_in_time() -> None:
    # filings dated after last_bar + 30 d or before last_bar - 180 d are never read
    assert run([fil("8-K", 31, ["1.03"])]) == ("unknown", "no_evidence")
    assert run([fil("8-K", 30, ["1.03"])]) == ("failure", "R3")
    assert run([fil("8-K", -181, ["1.03"])]) == ("unknown", "no_evidence")
    assert run([fil("8-K", -180, ["1.03"])]) == ("failure", "R3")


def test_subject_forms_only_from_subject_listing() -> None:
    # the bidder's own listing of SC TO-T has no file number => not evidence for its sid
    rows = [fil("SC TO-T", -40, file_number=None), fil("8-K", 0, ["2.01"])]
    assert run(rows) == ("unknown", "no_evidence")
    # 8-K without an item of interest is ignored; amendments count by base form
    assert run([fil("8-K", -5, ["8.01"])]) == ("unknown", "no_evidence")
    assert run([fil("DEFM14A/A", -60), fil("8-K/A", 0, ["2.01"])]) == ("stock_merger", "R2")


def test_successor_cik_continues_and_no_cik_stay_unknown() -> None:
    merger = [fil("DEFM14A", -60), fil("8-K", 0, ["2.01"])]
    assert run(merger, successor=True) == ("unknown", "successor")
    assert run(merger, cik_continues=True) == ("unknown", "cik_continues")
    # bankruptcy ignores the cik_continues guard (old equity cancelled, new shares same CIK)
    assert run([fil("8-K", -5, ["1.03"])], cik_continues=True) == ("failure", "R3")
    assert run([], ciks=[], cik_basis="none") == ("unknown", "no_cik")


def test_evidence_and_rule_stored_and_unknown_not_written() -> None:
    c = cands(cand("A"), cand("B", ciks=["0000000002"]))
    rows = [fil("SC TO-T", -40), fil("8-K", 2, ["2.01"]), fil("8-K", 0, ["5.02"], cik="0000000002")]
    ev = evidence_filings(filings(*rows).lazy(), [CIK, "0000000002"])
    t = classes_table(classify(c, ev))
    assert t["sid"].to_list() == ["A"]
    r = t.row(0, named=True)
    assert (r["class"], r["rule_id"], r["confidence"]) == ("cash_buyout", "R1", "high")
    assert [e["form"] for e in r["evidence"]] == ["SC TO-T", "8-K"]
    assert r["evidence"][1]["items"] == ["2.01"]


# ---- candidates ------------------------------------------------------------------------------


def _sec(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"sid": pl.String, "cik": pl.String, "type": pl.String, "first_bar": pl.Date,
                "last_bar": pl.Date, "delisted_date": pl.Date},
        orient="row",
    )  # fmt: skip


def _cik_sid(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"cik": pl.String, "sid": pl.String, "start": pl.Date, "end": pl.Date,
                "type": pl.String, "basis": pl.String, "share_class_count": pl.Int32},
        orient="row",
    )  # fmt: skip


def test_candidates_pit_cik_stale_successor_and_continuing_cik() -> None:
    end = D(2024, 12, 31)
    sec = _sec([
        ("A", "0000000009", "CS", D(2017, 1, 3), LAST, LAST + dt.timedelta(days=1)),
        ("B", "0000000002", "CS", D(2017, 1, 3), D(2019, 1, 2), None),  # stale
        ("C", "0000000003", "CS", D(2017, 1, 3), end, None),  # still trading
        ("W", "0000000002", "WARRANT", D(2017, 1, 3), D(2019, 1, 2), None),  # not event type
        ("B2", "0000000002", "CS", D(2017, 1, 3), end, None),  # B's CIK keeps trading
        ("S", None, "CS", D(2017, 1, 3), D(2018, 1, 2), None),
    ])  # fmt: skip
    cs = _cik_sid([
        # A's PIT CIK at its last bar is ...1 (the static securities.cik ...9 is hindsight)
        ("0000000001", "A", D(2016, 1, 1), LAST, "CS", "security_attrs", 1),
        ("0000000002", "B", D(2016, 1, 1), D(2019, 1, 2), "CS", "security_attrs", 2),
        ("0000000002", "B2", D(2016, 1, 1), end, "CS", "security_attrs", 2),
        ("0000000003", "C", D(2016, 1, 1), end, "CS", "security_attrs", 1),
    ])  # fmt: skip
    succ = pl.DataFrame({"sid": ["S"], "successor_sid": ["S2"]})
    c = candidates(sec, cs, succ, end).sort("sid")
    assert c["sid"].to_list() == ["A", "B", "S"]
    a, b, s = c.iter_rows(named=True)
    assert (a["ciks"], a["cik_basis"], a["basis"]) == (["0000000001"], "cik_sid", "delisted_date")
    assert (b["basis"], b["cik_continues"]) == ("stale", True)
    assert (s["cik_basis"], s["successor"], s["ciks"]) == ("none", True, [])


# ---- store merge -----------------------------------------------------------------------------


def test_merge_manual_wins_and_conflicts_listed() -> None:
    merged, conflicts = merge_classes(
        {"A": "cash_buyout", "B": "failure"}, {"B": "stock_merger", "C": "failure"}
    )
    assert merged == {"A": "cash_buyout", "B": "stock_merger", "C": "failure"}
    assert conflicts == [("B", "failure", "stock_merger")]


def _w(path, df: pl.DataFrame) -> None:  # noqa: ANN001
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(parquet_bytes(df))


def test_build_end_to_end_store_merge_and_idempotent(settings: Settings) -> None:
    p = DataPaths.from_settings(settings)
    end = D(2020, 12, 31)
    sec = _sec([
        ("A", CIK, "CS", D(2017, 1, 3), LAST, LAST + dt.timedelta(days=1)),
        ("P", "0000000005", "CS", D(2017, 1, 3), LAST, None),  # penny failure (R4)
        ("Z", "0000000006", "CS", D(2017, 1, 3), LAST, None),  # no evidence
    ]).with_columns(pl.lit(None, pl.String).alias("name"))  # fmt: skip
    _w(p.identity("securities"), sec)
    _w(p.identity("successors"), pl.DataFrame(schema={"sid": pl.String,
                                                        "successor_sid": pl.String}))  # fmt: skip
    _w(p.edgar / "cik_sid.parquet", _cik_sid([
        (CIK, "A", D(2016, 1, 1), LAST, "CS", "security_attrs", 1),
        ("0000000005", "P", D(2016, 1, 1), LAST, "CS", "security_attrs", 1),
        ("0000000006", "Z", D(2016, 1, 1), LAST, "CS", "security_attrs", 1),
    ]))  # fmt: skip
    _w(p.identity("ticker_map"), pl.DataFrame(
        {"ticker": ["AA", "PP", "ZZ"], "sid": ["A", "P", "Z"],
         "start": [D(2017, 1, 3)] * 3, "end": [end] * 3}))  # fmt: skip
    _w(p.calendar, pl.DataFrame({"session": [D(2020, 5, 29), LAST, end]}))
    closes = {"session": [LAST] * 3, "ticker": ["AA", "PP", "ZZ"], "close": [20.0, 0.31, 4.0]}
    _w(p.bars_raw_year(2020), pl.DataFrame(closes))
    rows = [
        fil("DEFM14A", -60), fil("8-K", 0, ["2.01"]),
        fil("8-K", -20, ["3.01"], cik="0000000005"), fil("25-NSE", 5, cik="0000000005"),
        fil("8-K", 45, ["1.03"], cik="0000000006"),  # after the window
    ]  # fmt: skip
    _w(p.edgar / "filings" / "year=2020" / "data.parquet", filings(*rows))

    rep = build_delist_classes(settings)
    assert rep["by_class"] == {"failure": 1, "stock_merger": 1}
    assert rep["by_rule"] == {"R2": 1, "R4": 1, "no_evidence": 1}
    b1 = classes_path(p).read_bytes()
    assert "edgar/delist_classes.parquet" in read_manifest(p)["files"]
    build_delist_classes(settings)
    assert classes_path(p).read_bytes() == b1
    assert read_classes(classes_path(p)) == {"A": "stock_merger", "P": "failure"}

    # store: generated UNDER the manual CSV (manual wins; conflicts reported)
    store = Store(settings)
    assert store.delisting_classes() == {"A": "stock_merger", "P": "failure"}
    p.delisting_classifications.parent.mkdir(parents=True, exist_ok=True)
    p.delisting_classifications.write_text(
        "sid,class,evidence_url,note\nA,cash_buyout,u,n\nQ,failure,u,n\n"
    )
    merged, conflicts = store.delisting_classes_merged()
    assert merged == {"A": "cash_buyout", "P": "failure", "Q": "failure"}
    assert conflicts == [("A", "stock_merger", "cash_buyout")]
    assert build_delist_classes(settings)["manual_conflicts"] == [
        ["A", "stock_merger", "cash_buyout"]
    ]


def test_read_classes_rejects_invalid_class(tmp_path) -> None:  # noqa: ANN001
    f = tmp_path / "d.parquet"
    f.write_bytes(parquet_bytes(pl.DataFrame({"sid": ["A"], "class": ["unknown"]})))
    with pytest.raises(ValueError, match="invalid class"):
        read_classes(f)
    assert read_classes(tmp_path / "missing.parquet") == {}
