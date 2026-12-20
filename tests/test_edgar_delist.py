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


# delisting classifier follow-up (D-074): long-review mergers, SPAC liquidations, CIK check


def test_r5_change_of_control_signature_and_long_deal_window() -> None:
    # MON/PX-style: proxy 1.5 years before closing (outside the 180 d window), completion 8-K
    # with 2.01 + 3.01 + 5.01 and a 25-NSE at the last bar
    close = [fil("8-K", 1, ["2.01", "3.01", "3.03", "5.01"]), fil("25-NSE", 1)]
    assert run([fil("DEFM14A", -550), *close]) == ("stock_merger", "R5")
    assert run(close) == ("stock_merger", "R5")
    assert run([fil("SC TO-T", -400), *close]) == ("cash_buyout", "R5")  # label only
    # 2.01 + 3.01 without 5.01 also counts; 5.01 alone too
    assert run([fil("8-K", 0, ["2.01", "3.01"]), fil("15-12B", 10)]) == ("stock_merger", "R5")
    assert run([fil("8-K", -3, ["5.01"]), fil("25", 2)]) == ("stock_merger", "R5")
    # not R5: completion far from the last bar, no delisting form, reverse merger (5.06),
    # penny close, or 2.01 alone (an asset sale)
    assert run([fil("8-K", -60, ["2.01", "3.01", "5.01"]), fil("25-NSE", 1)])[0] == "unknown"
    assert run([fil("8-K", 1, ["2.01", "5.01"])]) == ("unknown", "no_evidence")
    assert run([fil("8-K", 0, ["2.01", "5.01", "5.06"]), fil("25-NSE", 1)])[0] == "unknown"
    assert run(close, last_close=0.5) == ("failure", "R4")
    assert run([fil("8-K", 0, ["2.01"]), fil("25-NSE", 1)]) == ("unknown", "no_evidence")
    # an early proxy is not R2 evidence (R2 keeps the 180 d window) and is never read
    # beyond the deal window
    assert run([fil("DEFM14A", -550), fil("25-NSE", 1)]) == ("unknown", "no_evidence")
    assert run([fil("SC TO-T", -731), *close]) == ("stock_merger", "R5")
    # guards: bankruptcy conflict, continuing CIK, successor
    assert run([fil("8-K", -100, ["1.03"]), *close]) == ("unknown", "conflict")
    assert run(close, cik_continues=True) == ("unknown", "cik_continues")


def test_r5_evidence_lists_early_deal_forms_only_for_r5() -> None:
    c = cands(cand("A"), cand("B", last_close=0.2))
    rows = [fil("DEFM14A", -550), fil("8-K", 1, ["2.01", "3.01", "5.01"]), fil("25-NSE", 1)]
    dec = classify(c, evidence_filings(filings(*rows).lazy(), [CIK]))
    a, b = dec.iter_rows(named=True)
    assert a["rule_id"] == "R5" and [e["form"] for e in a["evidence"]][0] == "DEFM14A"
    assert b["rule_id"] == "R4" and "DEFM14A" not in [e["form"] for e in b["evidence"]]


def test_r6_blank_check_trust_redemption() -> None:
    gone = [fil("25-NSE", 1), fil("15-12G", 12)]
    assert run(gone, blank_check=True, last_close=10.1) == ("cash_buyout", "R6")
    assert run(gone, blank_check=False, last_close=10.1) == ("unknown", "no_evidence")
    assert run(gone, blank_check=True, last_close=4.0) == ("unknown", "no_evidence")
    # de-SPAC signatures: completion 8-K (→ R5 merger) or a registered business combination
    assert run([*gone, fil("8-K", 0, ["2.01", "5.01"])], blank_check=True)[1] == "R5"
    assert run([*gone, fil("S-4/A", -50)], blank_check=True) == ("unknown", "no_evidence")
    assert run(gone, blank_check=True, cik_continues=True) == ("unknown", "cik_continues")
    # exchange-forced delisting (3.01 notice, 25-NSE) without deregistration: the SPAC keeps
    # its trust and trades OTC — not a redemption
    forced = [fil("8-K", -20, ["3.01"]), fil("25-NSE", 1)]
    assert run(forced, blank_check=True, last_close=11.1)[0] == "unknown"


def test_unambiguous_successors_mirror_engine() -> None:
    from trdl.edgar.delist import unambiguous_successors

    s = pl.DataFrame({
        "sid": ["A", "B", "C", "C"], "successor_sid": ["A2", "B2", "C2", "C3"],
        "ambiguous": [False, True, False, False],
    })  # fmt: skip
    assert unambiguous_successors(s) == {"A"}
    assert unambiguous_successors(s.drop("ambiguous")) == {"A", "B"}
    assert unambiguous_successors(pl.DataFrame({"sid": []})) == set()


def test_name_normalisation_and_matching() -> None:
    from trdl.edgar.delist import names_match as m
    from trdl.edgar.delist import normalize_name as n

    assert n("Scripps Networks Interactive, Inc Common Class A") == n(
        "Scripps Networks Interactive, Inc."
    )
    assert n("MONSANTO CO /NEW/") == n("Monsanto Co") == "monsanto"
    assert n("W.R. Grace & Co.") == n("W R GRACE & CO") == "w r grace"
    assert n("Twelve Seas Investment Company II Class A") == n("Twelve Seas Investment Co. II")
    assert n("HMG / Courtland Properties Inc") == "hmg courtland properties"
    assert n(None) == n("") == ""
    assert m(n("The L.S. Starrett Company"), n("STARRETT L S CO"), loose=False)  # word order
    loose = [
        ("Maiden Hldgs Ltd", "Maiden Holdings, Ltd."), ("Cenevo, Inc.", "CENVEO, INC"),
        ("PHI, Inc.", "PHI Group, Inc./DE"), ("Michaels Stores, Inc", "Michaels Companies"),
        ("OTI On Track Innovations Ltd", "ON TRACK INNOVATIONS LTD"),
        ("Alum Corp of China Limited", "ALUMINUM CORP OF CHINA LTD"),
    ]  # fmt: skip
    for a, b in loose:
        assert m(n(a), n(b), loose=True), (a, b)
        assert not m(n(a), n(b), loose=False) or n(a) == n(b), (a, b)
    unrelated = [
        ("Scripps Networks Interactive", "ENERGY FOCUS, INC/DE"),
        ("Alexion Pharmaceuticals Inc", "Vanda Pharmaceuticals Inc."),
        ("Level 3 Communications Inc", "EXPEDITORS INTERNATIONAL OF WASHINGTON INC"),
        ("Stamps.com, Inc.", "RENAISSANCE TECHNOLOGIES LLC"),
        ("American Outdoor Brands", "AMERICAN SUPERCONDUCTOR CORP /DE/"),
    ]  # fmt: skip
    for a, b in unrelated:
        assert not m(n(a), n(b), loose=True), (a, b)


def _companies(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        [{"cik": c, "name": nm, "former_names": [{"name": f, "from": lo, "to": hi}
                                                 for f, lo, hi in fn], "sic": sic}
         for c, nm, fn, sic in rows],
        schema={"cik": pl.String, "name": pl.String,
                "former_names": pl.List(pl.Struct({"name": pl.String, "from": pl.String,
                                                   "to": pl.String})),
                "sic": pl.String},
    )  # fmt: skip


def _check(c: pl.DataFrame, comp: pl.DataFrame, sid_names: dict, act: dict,
           others: pl.DataFrame | None = None) -> list[dict[str, Any]]:  # fmt: skip
    from trdl.edgar.delist import check_ciks, name_index, normalize_name, sec_names

    names = sec_names(comp)
    want = {normalize_name(v).replace(" ", "") for v in sid_names.values()}
    others = others if others is not None else pl.DataFrame(
        schema={"cik": pl.String, "sid": pl.String, "end": pl.Date})  # fmt: skip
    return list(check_ciks(c, sid_names, names, name_index(names, want), act, others)
                .iter_rows(named=True))  # fmt: skip


def test_check_ciks_validates_and_resolves_by_name() -> None:
    wrong, right, other = "0000000901", "0000000902", "0000000903"
    comp = _companies([
        (wrong, "ENERGY FOCUS, INC/DE", [], None),
        (right, "Scripps Networks Interactive, Inc.", [], None),
        (other, "Level 3 Parent, LLC",
         [("LEVEL 3 COMMUNICATIONS INC", "1998-05-05T00:00:00.000Z", "2020-07-01T00:00:00Z")],
         None),
        ("0000000904", "Level 3 Communications, LLC", [], None),
        ("0000000905", "SEALED AIR CORP/DE",
         [("WR GRACE & CO/DE", "1996-11-19T00:00:00Z", "1998-03-30T00:00:00Z")], None),
        ("0000000906", "W R GRACE & CO", [], None),
    ])  # fmt: skip
    recent = [LAST - dt.timedelta(days=20)]
    act = {k: recent for k in (wrong, right, other, "0000000904", "0000000905", "0000000906")}
    c = cands(
        cand("SNI", ciks=[wrong]), cand("LVLT", ciks=[wrong]), cand("GRA", ciks=[wrong]),
        cand("OK", ciks=[right]), cand("X", ciks=[wrong]), cand("N", ciks=[], cik_basis="none"),
    )  # fmt: skip
    names = {"SNI": "Scripps Networks Interactive, Inc Common Class A",
             "LVLT": "Level 3 Communications Inc", "GRA": "W.R. Grace & Co.",
             "OK": "Scripps Networks Interactive", "X": "Nothing Like It Corp",
             "N": "Scripps Networks Interactive"}  # fmt: skip
    r = {x["sid"]: x for x in _check(c, comp, names, act)}
    assert (r["SNI"]["ciks"], r["SNI"]["cik_basis"], r["SNI"]["cik_check"]) == (
        [right], "name", "resolved")  # fmt: skip
    # a dated former name in use at the last bar beats an undated current name
    assert r["LVLT"]["ciks"] == [other]
    # a former name that ended decades ago is not in use: Sealed Air is not W.R. Grace
    assert r["GRA"]["ciks"] == ["0000000906"]
    assert (r["OK"]["ciks"], r["OK"]["cik_check"]) == ([right], "ok")
    assert (r["X"]["ciks"], r["X"]["cik_basis"], r["X"]["cik_check"]) == ([], "none", "mismatch")
    assert r["N"]["ciks"] == [right]  # no vendor CIK: found by name
    # the replacement must be active in the window; then the wrong CIK is just dropped
    r2 = _check(cands(cand("SNI", ciks=[wrong])), comp, {"SNI": names["SNI"]}, {wrong: recent})
    assert (r2[0]["ciks"], r2[0]["cik_check"]) == ([], "mismatch")
    d = classify(cands(*[{**x} for x in r2]), evidence_filings(filings().lazy(), []))
    assert d.row(0, named=True)["rule_id"] == "cik_mismatch"
    # no name on the sid or no SEC names for the CIK: unchanged ("unchecked")
    r3 = _check(cands(cand("Z", ciks=["0000000999"])), comp, {"Z": "Zeta Corp"}, {})
    assert (r3[0]["ciks"], r3[0]["cik_check"]) == (["0000000999"], "unchecked")


def test_check_ciks_inactive_vendor_cik_and_continuation() -> None:
    old, new = "0000000911", "0000000912"
    comp = _companies([
        (old, "Williams Partners L.P.", [], None),
        (new, "Williams Partners L.P.",
         [("ACCESS MIDSTREAM PARTNERS LP", "2012-01-01T00:00:00Z", "2015-02-02T00:00:00Z")],
         None),
        ("0000000913", "Cornerstone OnDemand Inc", [], None),
    ])  # fmt: skip
    act = {new: [LAST - dt.timedelta(days=5)], "0000000913": [LAST]}
    c = cands(cand("WPZ", ciks=[old]), cand("CSOD", ciks=["0000000913"], cik_continues=True))
    others = pl.DataFrame({
        "cik": ["0000000913"], "sid": ["AGC"], "end": [LAST + dt.timedelta(days=90)],
    })  # fmt: skip
    names = {"WPZ": "Williams Partners LP", "CSOD": "Cornerstone OnDemand, Inc.",
             "AGC": "Altimeter Growth Corp. Class A"}  # fmt: skip
    r = {x["sid"]: x for x in _check(c, comp, names, act, others)}
    # the vendor CIK matches by name but filed nothing near the last bar; the unique active
    # registrant of that name replaces it
    assert (r["WPZ"]["ciks"], r["WPZ"]["cik_check"]) == ([new], "resolved")
    # another sid mapped to the CIK whose name is unrelated does not count as continuing
    assert r["CSOD"]["cik_continues"] is False
    names["AGC"] = "Cornerstone OnDemand Class B"
    r = {x["sid"]: x for x in _check(c, comp, names, act, others)}
    assert r["CSOD"]["cik_continues"] is True


def test_blank_check_flag_is_point_in_time() -> None:
    from trdl.edgar.delist import attach_blank_check, blank_check_ciks, sic_at

    hist = pl.DataFrame({
        "cik": [CIK, CIK], "sic": [6770, 7372],
        "available_session": [D(2019, 1, 2), LAST + dt.timedelta(days=60)],
    })  # fmt: skip
    comp = _companies([("0000000002", "Some SPAC Corp", [], "6770")])
    sics = blank_check_ciks(hist, comp)
    assert sic_at(sics[CIK], LAST) == "6770"  # de-SPAC SIC change after the last bar ignored
    assert sic_at(sics[CIK], LAST + dt.timedelta(days=61)) == "7372"
    assert sic_at(sics["0000000002"], D(2000, 1, 1)) == "6770"  # companies fallback
    c = attach_blank_check(cands(cand("A"), cand("B", ciks=["0000000003"])), sics)
    assert c["blank_check"].to_list() == [True, False]


def test_generic_words_do_not_make_a_match() -> None:
    from trdl.edgar.delist import names_match as m
    from trdl.edgar.delist import normalize_name as n

    assert not m(n("First National Bank Alaska"), n("First National Bank of Omaha"), loose=True)
    assert not m(n("American Capital Ltd"), n("American Capital Agency Corp"), loose=True)
