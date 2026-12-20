"""D-076: vendor CIKs validated against SEC names + filing activity (shared `data.cikcheck`),
applied to `securities` / `security_attrs`, so `cik_sid`, EDGAR events and D-032 rename links
use validated CIKs."""

from __future__ import annotations

import datetime as dt

import polars as pl
from test_identity import S, bars_df, monthly, run

from trdl.data.cikcheck import (
    CIK_CHECK_SCHEMA,
    names_match,
    normalize_name,
    sec_names,
    validate_sid_ciks,
)
from trdl.data.identity import (
    CikInputs,
    _successors,
    apply_cik_check,
    check_ciks,
    restore_vendor_ciks,
    successor_of,
)
from trdl.edgar.cikmap import build_cik_sid

D = dt.date


def companies(rows: list[tuple[str, str, list[tuple[str, str, str]]]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            (cik, name, [{"name": n, "from": f, "to": t} for n, f, t in former])
            for cik, name, former in rows
        ],
        schema={
            "cik": pl.String(),
            "name": pl.String(),
            "former_names": pl.List(
                pl.Struct({"name": pl.String(), "from": pl.String(), "to": pl.String()})
            ),
        },
        orient="row",
    )


def pairs(rows: list[tuple[str, str, str | None]]) -> pl.DataFrame:
    return pl.DataFrame(
        [(s, c, D(2018, 1, 2), D(2020, 6, 30), live) for s, c, live in rows],
        schema={
            "sid": pl.String(),
            "cik_vendor": pl.String(),
            "first_bar": pl.Date(),
            "last_bar": pl.Date(),
            "live_ticker": pl.String(),
        },
        orient="row",
    )


def by_key(df: pl.DataFrame) -> dict[tuple[str, str], tuple[str | None, str]]:
    return {(s, v): (c, k) for s, v, c, k in df.select("sid", "cik_vendor", "cik", "check").rows()}


def test_names_match_d076_rules() -> None:
    def m(a: str, b: str) -> bool:
        return names_match(normalize_name(a), normalize_name(b), loose=True)

    assert m("CR Bard Inc.", "BARD C R INC (PRED)")  # words concatenated in another order
    assert m("JB Hunt Transport Services Inc", "HUNT J B TRANSPORT SERVICES INC")
    assert m("Du Pont De Nemours E I", "DU PONT E I DE NEMOURS & CO")
    assert m(  # contiguous run of distinctive words
        "PT Telekomunikasi Indonesia",
        "Perusahaan Perseroan Persero PT Telekomunikasi Indonesia Tbk",
    )
    assert not m("Alexion Pharmaceuticals", "Vanda Pharmaceuticals")
    assert not m("Towne Bank", "Whirlpool Corp")
    assert not m("First Citizens BancShares", "First Bancorp /PR/")
    assert not names_match(normalize_name("CR Bard"), normalize_name("Bard C R"), loose=False)


def test_validate_sid_ciks_verdicts() -> None:
    comp = companies([
        ("0000000001", "FIELD OIL CORP", []),  # unrelated company (the vendor error)
        ("0000000002", "ALTABA INC", [("YAHOO INC", "1996-01-01", "2017-06-15")]),
        ("0000000003", "GOOD CO INC", []),
        ("0000000004", "TWIN CORP", []),  # two active exact "Twin Corp" => ambiguous
        ("0000000005", "TWIN CORP", []),
        ("0000000006", "BANK OF CHILE", []),  # English translation of a foreign name
        ("0000000007", "SLEEPY CO", []),  # name matches, never files
        ("0000000008", "WHIRLPOOL CORP", []),
    ])  # fmt: skip
    act = {k: [D(2019, 3, 1)] for k in ("0000000001", "0000000002", "0000000003", "0000000004",
                                         "0000000005", "0000000006", "0000000008")}  # fmt: skip
    names = {
        "YHOO": [("Yahoo Inc", D(2017, 6, 1))],
        "GOOD": [("Good Co", D(2019, 1, 1))],
        "TWIN": [("Twin Corp", D(2019, 1, 1))],
        "BCH": [("Banco de Chile ADS", D(2019, 1, 1))],
        "DEAD": [("Banco de Chile ADS", D(2019, 1, 1))],
        "SLPY": [("Sleepy Co", D(2019, 1, 1))],
        "FLIP": [("Good Holdings", D(2019, 1, 1))],
    }
    p = pairs([
        ("YHOO", "0000000001", None), ("GOOD", "0000000003", None),
        ("TWIN", "0000000008", None), ("BCH", "0000000006", "BCH"),
        ("DEAD", "0000000006", None), ("SLPY", "0000000007", None),
        ("FLIP", "0000000003", None), ("FLIP", "0000000008", None),
        ("GOOD", "0000000099", None),  # no SEC names for this CIK: unverifiable
    ])  # fmt: skip
    ticks = {"0000000006": ["BCH"], "0000000008": ["WHR"]}
    out = validate_sid_ciks(p, names, sec_names(comp), act, ticks)
    assert dict(out.schema) == CIK_CHECK_SCHEMA
    v = by_key(out)
    assert v[("YHOO", "0000000001")] == ("0000000002", "resolved")  # by the former name
    assert v[("GOOD", "0000000003")] == ("0000000003", "ok")
    assert v[("GOOD", "0000000099")] == ("0000000099", "unchecked")
    assert v[("TWIN", "0000000008")] == (None, "mismatch")  # ambiguous replacement: null
    assert v[("BCH", "0000000006")] == ("0000000006", "ok_ticker")
    assert v[("DEAD", "0000000006")] == (None, "mismatch")  # dead sid: ticker not used
    assert v[("SLPY", "0000000007")] == ("0000000007", "inactive")
    assert v[("FLIP", "0000000008")] == ("0000000003", "sibling")
    # deterministic
    assert out.equals(validate_sid_ciks(p, names, sec_names(comp), act, ticks))


def test_wrong_vendor_cik_fixed_cik_sid_and_rename_link_added() -> None:
    """YHOO -> AABA: the vendor maps YHOO to an unrelated CIK, so the same-CIK rename link
    (D-032) to AABA is missing. After the check YHOO carries Altaba's CIK and the existing rule
    links it; cik_sid / events follow the corrected CIK."""
    wrong, right = "0000000111", "0000000222"
    bars = bars_df({"YHOO": [(0, 119)], "AABA": [(120, 261)]})
    snaps = monthly("YHOO", 1, 6, cik=wrong, name="Yahoo Inc")
    snaps += monthly("AABA", 6, 12, "BBGAABA", right, name="Altaba Inc. Common Stock")
    res = run(bars, snaps)
    yhoo = "CIK:0000000111:YHOO"
    assert successor_of(res.successors, yhoo) is None
    comp = companies([
        (wrong, "FIELDPOINT PETROLEUM CORP", []),
        (right, "ALTABA INC.", [("YAHOO INC", "1996-08-14", "2020-06-15")]),
    ])  # fmt: skip
    inputs = CikInputs(sec_names(comp), {wrong: [S[10]], right: [S[10], S[200]]})
    dec = check_ciks(res.securities, res.security_attrs, inputs)
    assert by_key(dec)[(yhoo, wrong)] == (right, "resolved")
    sec, attrs, audit = apply_cik_check(res.securities, res.security_attrs, dec)
    assert sec.columns == res.securities.columns and attrs.columns == res.security_attrs.columns
    assert sec.filter(pl.col("sid") == yhoo)["cik"].to_list() == [right]
    assert set(attrs.filter(pl.col("sid") == yhoo)["cik"]) == {right}
    assert sec["sid"].to_list() == res.securities["sid"].to_list()  # sids never renamed
    succ = _successors(sec, res.ticker_map, None, S)
    assert successor_of(succ, yhoo) == "BBGAABA"
    cs = build_cik_sid(sec, attrs)
    assert wrong not in set(cs["cik"])
    assert yhoo in set(cs.filter(pl.col("cik") == right)["sid"])
    # the audit restores the vendor values exactly; re-applying is idempotent
    s0, a0 = restore_vendor_ciks(sec, attrs, audit)
    assert s0.equals(res.securities) and a0.equals(res.security_attrs)
    dec2 = check_ciks(s0, a0, inputs)
    s2, a2, audit2 = apply_cik_check(s0, a0, dec2)
    assert s2.equals(sec) and a2.equals(attrs) and audit2.equals(audit)


def test_unmatched_cik_is_nulled_and_other_types_untouched() -> None:
    bars = bars_df({"TOWN": [(0, 261)], "TOWNW": [(0, 261)]})
    snaps = monthly("TOWN", 1, 12, "BBGTOWN", "0000000008", name="Towne Bank")
    snaps += monthly("TOWNW", 1, 12, "BBGTW", "0000000008", type="WARRANT", name="Whatever W")
    res = run(bars, snaps)
    comp = companies([("0000000008", "WHIRLPOOL CORP", [])])
    inputs = CikInputs(sec_names(comp), {"0000000008": [S[5]]})
    dec = check_ciks(res.securities, res.security_attrs, inputs)
    assert by_key(dec) == {("BBGTOWN", "0000000008"): (None, "mismatch")}  # warrant unchecked
    sec, attrs, audit = apply_cik_check(res.securities, res.security_attrs, dec)
    assert sec.filter(pl.col("sid") == "BBGTOWN")["cik"].to_list() == [None]
    assert sec.filter(pl.col("sid") == "BBGTW")["cik"].to_list() == ["0000000008"]
    assert audit.filter(pl.col("sid") == "BBGTW").height == 0
    cs = build_cik_sid(sec, attrs)
    assert "BBGTOWN" not in set(cs["sid"])  # no CIK => no EDGAR events, never guessed
