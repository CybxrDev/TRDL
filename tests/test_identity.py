"""Security identity (T-ID-1..5, D-004, D-031 PIT attributes, D-032 successors)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest
from synth import SynthMarket, business_days

from trdl.cli import main
from trdl.config import Settings
from trdl.data.identity import (
    ATTRS_SCHEMA,
    SECURITIES_SCHEMA,
    SUCCESSORS_SCHEMA,
    TICKER_MAP_SCHEMA,
    IdentityValidationError,
    build_identity,
    closes_from_frame,
    map_actions,
    pairs_from_frame,
    pit_attributes,
    report_path,
    resolve,
    securities_asof,
    successor_of,
    validate_ticker_map,
)
from trdl.data.ingest import ingest_bars, parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, read_manifest
from trdl.data.reference import SCHEMAS

D = dt.date
S = business_days(D(2020, 1, 1), D(2020, 12, 31))  # 262 sessions


def first_of_months(lo: int, hi: int, year: int = 2020) -> list[dt.date]:
    return [D(year, m, 1) for m in range(lo, hi + 1)]


def snap(
    date: dt.date | None,
    ticker: str,
    figi: str | None = None,
    cik: str | None = None,
    *,
    active: bool = True,
    kind: str = "dated",
    type: str | None = "CS",
    name: str | None = None,
    delisted: dt.date | None = None,
) -> dict:
    return {
        "snapshot_date": date,
        "listing_kind": kind,
        "ticker": ticker,
        "name": name or f"{ticker} Inc",
        "type": type,
        "active": active,
        "primary_exchange": "XNAS",
        "cik": cik,
        "composite_figi": figi,
        "share_class_figi": None,
        "list_date": None,
        "delisted_date": delisted,
        "src_file": "test",
    }


def monthly(ticker: str, lo: int, hi: int, figi=None, cik=None, **kw) -> list[dict]:
    return [snap(d, ticker, figi, cik, **kw) for d in first_of_months(lo, hi)]


def snaps_df(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=SCHEMAS["ticker_snapshots"], orient="row")


def events_df(rows: list[tuple[str, dt.date, str]], cik: str | None = None) -> pl.DataFrame:
    return pl.DataFrame(
        [(f, cik, d, "ticker_change", t, "test") for f, d, t in rows],
        schema=SCHEMAS["ticker_events"],
        orient="row",
    )


def bars_df(spec: dict[str, list[tuple[int, int]]], holes: dict[str, set[int]] | None = None):
    holes = holes or {}
    rows = [
        (t, S[i])
        for t, ranges in spec.items()
        for lo, hi in ranges
        for i in range(lo, hi + 1)
        if i not in holes.get(t, set())
    ]
    return pl.DataFrame(rows, schema={"ticker": pl.String(), "session": pl.Date()}, orient="row")


def run(bars: pl.DataFrame, snaps: list[dict], events: pl.DataFrame | None = None):
    res = resolve(pairs_from_frame(bars, S), snaps_df(snaps), events)
    validate_ticker_map(res.ticker_map, [bars])
    assert dict(res.securities.schema) == SECURITIES_SCHEMA
    assert dict(res.ticker_map.schema) == TICKER_MAP_SCHEMA
    assert dict(res.security_attrs.schema) == ATTRS_SCHEMA
    assert dict(res.successors.schema) == SUCCESSORS_SCHEMA
    return res


def sec(res, sid: str) -> dict:
    return res.securities.filter(pl.col("sid") == sid).row(0, named=True)


def sid_on(res, ticker: str, i: int) -> str | None:
    tm = res.ticker_map.filter(
        (pl.col("ticker") == ticker) & (pl.col("start") <= S[i]) & (pl.col("end") >= S[i])
    )
    assert tm.height <= 1
    return tm["sid"].item() if tm.height else None


# --------------------------------------------------------------------------- T-ID-1


def test_t_id_1_rename_same_figi_is_one_sid() -> None:
    bars = bars_df({"OLD": [(0, 99)], "NEW": [(100, 261)]})
    rename = S[100]
    snaps = monthly("OLD", 1, 5, "BBGF") + monthly("NEW", 6, 12, "BBGF")
    snaps.append(snap(None, "OLD", "BBGF", kind="all", active=False, delisted=rename))
    ev = events_df([("BBGF", D(2010, 1, 4), "OLD"), ("BBGF", rename, "NEW")])
    res = run(bars, snaps, ev)
    assert res.securities["sid"].to_list() == ["BBGF"]
    s = sec(res, "BBGF")
    assert (s["first_ticker"], s["last_ticker"], s["sid_kind"]) == ("OLD", "NEW", "figi")
    assert (s["first_bar"], s["last_bar"]) == (S[0], S[261])
    assert s["delisted_date"] is None  # the OLD row's delisting is the rename, not the sid's
    assert not s["identity_uncertain"]
    assert sid_on(res, "OLD", 99) == sid_on(res, "NEW", 100) == "BBGF"
    assert res.successors.height == 0  # same sid: no continuation needed


def test_rename_where_old_ticker_had_no_figi_is_joined_by_event() -> None:
    """Event evidence attaches the FIGI to the old ticker even when its snapshots lack it."""
    bars = bars_df({"OLD": [(0, 99)], "NEW": [(100, 261)]})
    snaps = monthly("OLD", 1, 5, cik="0000000077") + monthly("NEW", 6, 12, "BBGF", "0000000077")
    ev = events_df([("BBGF", D(2010, 1, 4), "OLD"), ("BBGF", S[100], "NEW")], cik="0000000077")
    res = run(bars, snaps, ev)
    assert res.securities["sid"].to_list() == ["BBGF"]
    assert "figi_backfilled" in sec(res, "BBGF")["uncertainty"]


# --------------------------------------------------------------------------- T-ID-2


def test_t_id_2_ticker_reuse_after_gap_two_sids() -> None:
    bars = bars_df({"XYZ": [(0, 60), (150, 261)]})
    snaps = monthly("XYZ", 1, 3, "BBGA") + monthly("XYZ", 8, 12, "BBGB")
    # long-dead incarnation repeated in later dated inactive listings: not trading evidence
    snaps += monthly("XYZ", 4, 12, "BBGA", active=False, delisted=S[61])
    res = run(bars, snaps)
    assert set(res.securities["sid"]) == {"BBGA", "BBGB"}
    tm = res.ticker_map.filter(pl.col("ticker") == "XYZ").sort("start")
    assert tm["sid"].to_list() == ["BBGA", "BBGB"]
    assert tm["end"][0] < tm["start"][1]
    assert tm["end"][0] == S[60 + 30]
    assert not tm["boundary_uncertain"].any()
    a, b = sec(res, "BBGA"), sec(res, "BBGB")
    assert a["delisted_date"] == S[61] and b["delisted_date"] is None
    assert "ticker_reused" in a["uncertainty"] and not a["identity_uncertain"]
    assert res.report["tickers_reused"] == 1


# --------------------------------------------------------------------------- T-ID-3


def test_t_id_3_reuse_without_gap_splits_at_boundary_uncertain() -> None:
    bars = bars_df({"ABC": [(0, 261)]})
    snaps = monthly("ABC", 1, 6, "BBGA") + monthly("ABC", 7, 12, "BBGB")
    res = run(bars, snaps)
    tm = res.ticker_map.sort("start")
    assert tm["sid"].to_list() == ["BBGA", "BBGB"]
    assert tm["start"][1] == D(2020, 7, 1)  # first session >= B's first observation
    assert tm["boundary_uncertain"].all()
    for sid in ("BBGA", "BBGB"):
        s = sec(res, sid)
        assert s["identity_uncertain"] and "boundary_uncertain" in s["uncertainty"]


def test_t_id_3_boundary_after_largest_gap() -> None:
    hole_start = S.index(D(2020, 6, 15))
    bars = bars_df({"ABC": [(0, 261)]}, holes={"ABC": {hole_start, hole_start + 1}})
    snaps = monthly("ABC", 1, 6, "BBGA") + monthly("ABC", 7, 12, "BBGB")
    res = run(bars, snaps)
    assert res.ticker_map.sort("start")["start"][1] == S[hole_start + 2]


def test_t_id_3_event_gives_exact_certain_boundary() -> None:
    bars = bars_df({"ABC": [(0, 261)]})
    snaps = monthly("ABC", 1, 6, "BBGA") + monthly("ABC", 7, 12, "BBGB")
    ev = events_df([("BBGB", D(2020, 6, 15), "ABC")])
    res = run(bars, snaps, ev)
    tm = res.ticker_map.sort("start")
    assert tm["start"][1] == D(2020, 6, 15)
    assert not tm["boundary_uncertain"].any()
    assert not res.securities["identity_uncertain"].any()


def test_snapshot_conflict_keeps_smallest_figi_and_flags() -> None:
    bars = bars_df({"DUP": [(0, 261)]})
    snaps = monthly("DUP", 1, 12, "BBGA") + [snap(D(2020, 5, 1), "DUP", "BBGZ")]
    res = run(bars, snaps)
    assert res.securities["sid"].to_list() == ["BBGA"]
    assert "snapshot_conflict" in sec(res, "BBGA")["uncertainty"]


# --------------------------------------------------------------------------- T-ID-4


def test_t_id_4_no_reference_cik_only_and_absorption() -> None:
    bars = bars_df({"NOID": [(10, 50)], "CIKO": [(0, 261)], "MIX": [(0, 261)]})
    snaps = monthly("CIKO", 1, 12, cik="0000000042")
    snaps += monthly("MIX", 1, 4, cik="0000000099") + monthly("MIX", 5, 12, "BBGM", "0000000099")
    res = run(bars, snaps)
    tkr = f"TKR:NOID:{S[10].isoformat()}"
    assert set(res.securities["sid"]) == {tkr, "CIK:0000000042:CIKO", "BBGM"}
    t = sec(res, tkr)
    assert t["sid_kind"] == "tkr" and t["identity_uncertain"] and t["type"] is None
    assert t["uncertainty"] == ["no_reference"]
    assert res.ticker_map.filter(pl.col("sid") == tkr)["basis"].item() == "bars_only"
    c = sec(res, "CIK:0000000042:CIKO")
    assert c["sid_kind"] == "cik" and not c["identity_uncertain"] and c["cik"] == "0000000042"
    m = sec(res, "BBGM")
    assert m["uncertainty"] == ["figi_backfilled"] and not m["identity_uncertain"]
    assert m["cik"] == "0000000099"


def test_cik_conflicting_with_figi_is_not_absorbed() -> None:
    bars = bars_df({"MIX": [(0, 261)]})
    snaps = monthly("MIX", 1, 4, cik="0000000001") + monthly("MIX", 5, 12, "BBGM", "0000000002")
    res = run(bars, snaps)
    assert set(res.securities["sid"]) == {"CIK:0000000001:MIX", "BBGM"}


# --------------------------------------------------------------------------- D-032 successors


def test_cik_only_rename_gets_successor_link() -> None:
    bars = bars_df({"OLDC": [(0, 119)], "NEWC": [(120, 261)], "UNT": [(0, 119)]})
    snaps = monthly("OLDC", 1, 6, cik="0000000005") + monthly("NEWC", 6, 12, cik="0000000005")
    snaps += monthly("UNT", 1, 6, cik="0000000005", type="UNIT")
    res = run(bars, snaps)
    old, new = "CIK:0000000005:OLDC", "CIK:0000000005:NEWC"
    assert {old, new} <= set(res.securities["sid"])
    assert successor_of(res.successors, old) == new
    row = res.successors.filter(pl.col("sid") == old).row(0, named=True)
    assert (row["basis"], row["gap_sessions"], row["ambiguous"]) == ("cik", 1, False)
    # a unit of the same issuer that stops on the same day is not "renamed" into common stock
    assert successor_of(res.successors, "CIK:0000000005:UNT") is None
    assert res.report["rename_links"] == 1


def test_successor_ambiguous_when_two_candidates() -> None:
    bars = bars_df({"OLDC": [(0, 119)], "NEWA": [(120, 261)], "NEWB": [(121, 261)]})
    snaps = monthly("OLDC", 1, 6, cik="0000000005")
    snaps += monthly("NEWA", 6, 12, cik="0000000005") + monthly("NEWB", 6, 12, cik="0000000005")
    res = run(bars, snaps)
    assert res.successors.filter(pl.col("sid") == "CIK:0000000005:OLDC").height == 2
    assert successor_of(res.successors, "CIK:0000000005:OLDC") is None


def test_cik_successor_ambiguous_when_issuer_has_same_type_siblings() -> None:
    """A bank's preferred series B redeemed, series D listed next day: not a rename."""
    bars = bars_df({"BKpB": [(0, 119)], "BKpD": [(120, 261)], "BKpC": [(0, 261)]})
    cik = "0000000070"
    snaps = monthly("BKpB", 1, 6, "BBGPB", cik, type="PFD")
    snaps += monthly("BKpD", 6, 12, "BBGPD", cik, type="PFD")
    snaps += monthly("BKpC", 1, 12, "BBGPC", cik, type="PFD")
    res = run(bars, snaps)
    row = res.successors.filter(pl.col("sid") == "BBGPB").row(0, named=True)
    assert (row["siblings"], row["same_ticker"], row["ambiguous"]) == (1, False, True)
    assert successor_of(res.successors, "BBGPB") is None


def test_d038_contiguous_figi_reassignment_is_merged() -> None:
    i = S.index(D(2020, 6, 1))
    bars = bars_df({"RS": [(0, 261)], "RSB": [(0, 261)]})
    cik = "0000000071"
    snaps = monthly("RS", 1, 5, "BBGOLD", cik) + monthly("RS", 6, 12, "BBGNEW", cik)
    snaps += monthly("RSB", 1, 12, "BBGCLB", cik)
    res = run(bars, snaps)
    assert set(res.securities["sid"]) == {"BBGOLD", "BBGCLB"}
    assert sid_on(res, "RS", i - 1) == sid_on(res, "RS", i) == "BBGOLD"
    assert res.ticker_map.filter(pl.col("ticker") == "RS").height == 1
    m = res.sid_merges.row(0, named=True)
    assert (m["merged_sid"], m["into_sid"], m["ticker"]) == ("BBGNEW", "BBGOLD", "RS")
    assert m["merged_first_bar"] == D(2020, 6, 1) and m["boundary_uncertain"]
    s = sec(res, "BBGOLD")
    assert "figi_merged" in s["uncertainty"] and not s["identity_uncertain"]
    assert s["last_bar"] == S[261] and res.successors.height == 0
    assert res.report["sid_merges"] == 1
    # PIT attrs after the switch still resolve (rows carry the new FIGI, mapped via ticker_map)
    day = securities_asof(res.security_attrs, D(2020, 7, 10))
    assert ("BBGOLD", "CS", False) in day.rows()


def test_d038_gap_is_linked_not_merged() -> None:
    i = S.index(D(2020, 6, 1))
    bars = bars_df({"RS": [(0, i - 3), (i, 261)]})  # two missing sessions before the switch
    cik = "0000000071"
    snaps = monthly("RS", 1, 5, "BBGOLD", cik) + monthly("RS", 6, 12, "BBGNEW", cik)
    res = run(bars, snaps)
    assert set(res.securities["sid"]) == {"BBGOLD", "BBGNEW"}
    assert res.sid_merges.height == 0
    row = res.successors.row(0, named=True)
    assert (row["sid"], row["successor_sid"], row["same_ticker"]) == ("BBGOLD", "BBGNEW", True)
    assert successor_of(res.successors, "BBGOLD") == "BBGNEW"


def test_d038_conflicting_cik_is_not_merged() -> None:
    bars = bars_df({"RS": [(0, 261)]})
    snaps = monthly("RS", 1, 5, "BBGOLD", "0000000071") + monthly(
        "RS", 6, 12, "BBGNEW", "0000000072"
    )
    res = run(bars, snaps)
    assert set(res.securities["sid"]) == {"BBGOLD", "BBGNEW"}
    assert res.sid_merges.height == 0


def test_one_snapshot_blip_is_ignored() -> None:
    bars = bars_df({"UH": [(0, 261)]})
    snaps = monthly("UH", 1, 12, "BBGUH")
    snaps = [r for r in snaps if r["snapshot_date"] != D(2020, 6, 1)]
    snaps.append(snap(D(2020, 6, 1), "UH", "BBGBLIP"))
    res = run(bars, snaps)
    assert res.securities["sid"].to_list() == ["BBGUH"]
    assert res.ticker_map.height == 1
    assert "snapshot_conflict" in sec(res, "BBGUH")["uncertainty"]


def test_figi_event_successor_link() -> None:
    """Old ticker's snapshots carry another FIGI (and CIK); the event still links the two."""
    monday = D(2020, 6, 15)
    i = S.index(monday)
    bars = bars_df({"OLDX": [(0, i - 1)], "NEWX": [(i, 261)]})
    snaps = monthly("OLDX", 1, 6, "BBGO", "0000000011")
    snaps += monthly("NEWX", 7, 12, "BBGN", "0000000012")
    ev = events_df([("BBGN", D(2015, 1, 5), "OLDX"), ("BBGN", monday, "NEWX")])
    res = run(bars, snaps, ev)
    assert set(res.securities["sid"]) == {"BBGO", "BBGN"}
    assert successor_of(res.successors, "BBGO") == "BBGN"
    assert res.successors["basis"].to_list() == ["figi_event"]


def test_event_attaches_figi_to_cik_only_old_ticker() -> None:
    """Event says BBGN was OLDX until the rename: the CIK-only old ticker joins the FIGI sid
    (no successor hop needed)."""
    monday = D(2020, 6, 15)
    i = S.index(monday)
    bars = bars_df({"OLDX": [(0, i - 1)], "NEWX": [(i, 261)]})
    snaps = monthly("OLDX", 1, 6, cik="0000000011") + monthly("NEWX", 7, 12, "BBGN")
    ev = events_df([("BBGN", D(2015, 1, 5), "OLDX"), ("BBGN", monday, "NEWX")])
    res = run(bars, snaps, ev)
    assert res.securities["sid"].to_list() == ["BBGN"]


# --------------------------------------------------------------------------- D-031 PIT attrs


def test_point_in_time_attributes_use_only_past_snapshots() -> None:
    bars = bars_df({"PIT": [(0, 261)], "XYZ": [(0, 60), (150, 261)]})
    snaps = monthly("PIT", 1, 3, type=None) + monthly("PIT", 4, 12, "BBGP", type="CS")
    snaps += monthly("XYZ", 1, 3, "BBGA") + monthly("XYZ", 8, 12, "BBGB", type="ETF")
    res = run(bars, snaps)
    q = pl.DataFrame(
        {
            "sid": ["BBGP", "BBGP", "BBGP", "BBGA"],
            "session": [D(2019, 12, 31), D(2020, 2, 10), D(2020, 4, 10), D(2020, 2, 10)],
        }  # fmt: skip
    )
    got = pit_attributes(res.security_attrs, q)
    assert got["identity_uncertain"].to_list() == [True, True, False, False]
    assert got["type"].to_list() == [None, None, "CS", "CS"]
    assert sec(res, "BBGP")["type"] == "CS" and not sec(res, "BBGP")["identity_uncertain"]
    # hindsight: BBGA's ticker is reused later -> reporting flag only, PIT attrs unaffected
    assert "ticker_reused" in sec(res, "BBGA")["uncertainty"]
    day = securities_asof(res.security_attrs, D(2020, 2, 10))
    assert day.sort("sid").rows() == [("BBGA", "CS", False), ("BBGP", None, True)]
    # no lookahead: attributes on t equal those computed from snapshots dated <= t
    cut = D(2020, 3, 15)
    early = [r for r in snaps if r["snapshot_date"] <= cut]
    res2 = resolve(pairs_from_frame(bars, S), snaps_df(early))
    q2 = q.filter(pl.col("session") <= cut)
    cols = ["sid", "session", "type", "identity_uncertain"]
    assert (
        pit_attributes(res2.security_attrs, q2)
        .select(cols)
        .equals(pit_attributes(res.security_attrs, q2).select(cols))
    )


# --------------------------------------------------------------------------- T-ID-5


def test_t_id_5_corporate_actions_mapped_to_sid() -> None:
    bars = bars_df({"Q": [(0, 50)], "R": [(0, 261)]})
    snaps = monthly("Q", 1, 3, "BBGQ") + monthly("R", 1, 12, "BBGR")
    res = run(bars, snaps)
    sp = pl.DataFrame(
        {
            "ticker": ["R", "Q", "Q", "NONE"],
            "execution_date": [S[10], S[50 + 31], S[50 + 60], S[10]],
        }  # fmt: skip
    )
    out = map_actions(res.ticker_map, sp, "execution_date", S)
    assert out["sid"].to_list() == ["BBGR", "BBGQ", None, None]
    assert out["map_note"].to_list() == ["direct", "prev_session", "unmapped", "unmapped"]


def test_validate_rejects_unmapped_bar_and_overlap() -> None:
    bars = bars_df({"R": [(0, 20)]})
    res = run(bars, monthly("R", 1, 2, "BBGR"))
    with pytest.raises(IdentityValidationError):
        validate_ticker_map(res.ticker_map, [bars_df({"R": [(0, 20)], "ZZ": [(0, 1)]})])
    dup = pl.concat([res.ticker_map, res.ticker_map])
    with pytest.raises(IdentityValidationError):
        validate_ticker_map(dup, [bars])


# --------------------------------------------------------------------------- D-042


def multi_ticker_sid_sessions(res, bars: pl.DataFrame) -> int:
    """(sid, session) pairs that more than one ticker maps to."""
    from trdl.data.identity import map_dates

    m = map_dates(res.ticker_map, bars, "session")
    return (
        m.group_by("sid", "session")
        .agg(pl.col("ticker").n_unique().alias("n"))
        .filter(pl.col("n") > 1)
        .height
    )


def test_d042_warrant_sharing_cik_with_common_gets_own_sid() -> None:
    # de-SPAC on S[100]: the warrant COMW starts trading; reference data tags a ticker-change
    # event "COM" on the WARRANT's FIGI (seen in real data: NUKK/NUKKW), and both share a CIK
    bars = bars_df({"COM": [(0, 261)], "COMW": [(100, 261)]})
    cik = "0000000042"
    snaps = monthly("COM", 1, 12, "BBGCOM", cik)
    snaps += monthly("COMW", 6, 12, "BBGWAR", cik, type="WARRANT")
    ev = events_df([("BBGWAR", S[100], "COM")], cik=cik)
    res = run(bars, snaps, ev)
    assert multi_ticker_sid_sessions(res, bars) == 0
    assert {sid_on(res, "COM", i) for i in range(262)} == {"BBGCOM"}
    assert {sid_on(res, "COMW", i) for i in range(100, 262)} == {"BBGWAR"}
    assert sec(res, "BBGWAR")["first_ticker"] == sec(res, "BBGWAR")["last_ticker"] == "COMW"
    assert "ticker_conflict" in sec(res, "BBGWAR")["uncertainty"]
    assert res.report["ticker_conflicts"]["sid_sessions"] > 0


def test_d042_merging_pair_trading_same_day_get_distinct_sids() -> None:
    # STAR/SAFE: STR (BBGSTR) takes over ticker SFE; the event dates the rename 2 sessions
    # before STR's last bar, while the old SFE (BBGSFE) still prints
    bars = bars_df({"STR": [(0, 150)], "SFE": [(0, 261)]})
    snaps = monthly("STR", 1, 7, "BBGSTR", "0000000001")
    snaps.append(snap(None, "STR", "BBGSTR", "0000000001", kind="all", active=False,
                      delisted=S[151]))  # fmt: skip
    snaps += monthly("SFE", 1, 7, "BBGSFE", "0000000002")
    snaps += monthly("SFE", 8, 12, "BBGSTR", "0000000001")
    ev = events_df([("BBGSTR", S[148], "SFE")])
    res = run(bars, snaps, ev)
    assert multi_ticker_sid_sessions(res, bars) == 0
    assert [sid_on(res, "STR", i) for i in (147, 148, 150)] == ["BBGSTR"] * 3
    assert [sid_on(res, "SFE", i) for i in (147, 148, 150)] == ["BBGSFE"] * 3
    assert sid_on(res, "SFE", 151) == sid_on(res, "SFE", 261) == "BBGSTR"


def test_d042_when_issued_ticker_on_parent_figi_is_split_off() -> None:
    # "HLTw" (when-issued) is listed with HLT's FIGI while HLT keeps trading
    bars = bars_df({"HLT": [(0, 261)], "HLTw": [(45, 60)]})
    snaps = monthly("HLT", 1, 12, "BBGH") + monthly("HLTw", 3, 3, "BBGH")
    res = run(bars, snaps)
    assert multi_ticker_sid_sessions(res, bars) == 0
    assert {sid_on(res, "HLT", i) for i in range(262)} == {"BBGH"}
    w = sid_on(res, "HLTw", 45)
    assert w == f"TKR:HLTw:{S[45].isoformat()}" and sid_on(res, "HLTw", 60) == w
    s = sec(res, w)
    assert s["sid_kind"] == "tkr" and s["identity_uncertain"]
    assert "conflict_split" in s["uncertainty"]


def test_d042_resolution_is_deterministic() -> None:
    bars = bars_df({"COM": [(0, 261)], "COMW": [(100, 261)], "COMX": [(100, 261)]})
    snaps = monthly("COM", 1, 12, "BBGCOM") + monthly("COMW", 6, 12, "BBGWAR", type="WARRANT")
    snaps += monthly("COMX", 6, 12, "BBGWAR", type="WARRANT")
    ev = events_df([("BBGWAR", S[100], "COM")])
    a, b = run(bars, snaps, ev), run(bars, snaps, ev)
    assert a.ticker_map.equals(b.ticker_map) and a.securities.equals(b.securities)
    assert multi_ticker_sid_sessions(a, bars) == 0


def test_validate_rejects_two_tickers_on_one_sid_same_session() -> None:
    bars = bars_df({"A": [(0, 20)], "B": [(10, 20)]})
    tm = pl.DataFrame(
        [("A", "BBGX", S[0], S[40], "reference", False),
         ("B", "BBGX", S[10], S[40], "reference", False)],
        schema=TICKER_MAP_SCHEMA,
        orient="row",
    )  # fmt: skip
    with pytest.raises(IdentityValidationError, match="sid_sessions_multi_ticker"):
        validate_ticker_map(tm, [bars])
    ok = tm.with_columns(pl.Series("sid", ["BBGX", "BBGY"]))
    assert validate_ticker_map(ok, [bars])["sid_sessions_multi_ticker"] == 0


# --------------------------------------------------------------------------- build + CLI


def _write(settings: Settings, table: str, rows: list, schema: dict) -> None:
    paths = DataPaths.from_settings(settings)
    df = pl.DataFrame(rows, schema=schema, orient="row")
    atomic_write_bytes(paths.reference(table), parquet_bytes(df), settings)


@pytest.fixture
def built(settings: Settings, raw_root: Path) -> SynthMarket:
    m = SynthMarket(D(2020, 1, 2), D(2020, 3, 31))
    n = len(m.sessions)
    m.add_ticker("AAA", [10.0] * n)
    m.add_ticker("OLD", [5.0] * 20)
    m.add_ticker("NEW", [5.0] * (n - 20), start=20)
    m.add_ticker("ZZZ", [1.0] * 5, start=3)
    m.write_raw_root(raw_root)
    ingest_bars(settings)
    snaps = [snap(d, "AAA", "BBGAAA", "0000000001") for d in first_of_months(1, 3)]
    snaps += [snap(D(2020, 1, 1), "OLD", "BBGREN"), snap(D(2020, 2, 1), "NEW", "BBGREN")]
    _write(settings, "ticker_snapshots", snaps, SCHEMAS["ticker_snapshots"])
    evs = [("BBGREN", None, m.session(20), "ticker_change", "NEW", "t")]
    _write(settings, "ticker_events", evs, SCHEMAS["ticker_events"])
    sp = [("s1", "AAA", m.session(5), 1.0, 2.0, 2.0, "forward_split", "f", "h")]
    _write(settings, "splits", sp, SCHEMAS["splits"])
    dv = [("d1", "OLD", m.session(19), None, None, None, 0.5, "USD", "CD", 4, "f", "h")]
    _write(settings, "dividends", dv, SCHEMAS["dividends"])
    return m


def test_build_identity_end_to_end_deterministic(settings: Settings, built: SynthMarket) -> None:
    before = {p: p.stat().st_mtime_ns for p in settings.raw_root.rglob("*")}
    res = build_identity(settings)
    paths = DataPaths.from_settings(settings)
    secs = pl.read_parquet(paths.identity("securities"))
    assert secs["sid"].to_list() == ["BBGAAA", "BBGREN", f"TKR:ZZZ:{built.session(3)}"]
    assert res.report["validation"]["bar_rows_unmapped"] == 0
    sp = pl.read_parquet(paths.identity("splits_sid"))
    assert sp["sid"].to_list() == ["BBGAAA"] and sp["map_note"].to_list() == ["direct"]
    dv = pl.read_parquet(paths.identity("dividends_sid"))
    assert dv["sid"].to_list() == ["BBGREN"]
    files = {t: paths.identity(t).read_bytes() for t in ("securities", "ticker_map",
             "security_attrs", "successors", "splits_sid", "dividends_sid")}  # fmt: skip
    rep = report_path(paths).read_bytes()
    res2 = build_identity(settings)
    assert not any(res2.written.values())
    assert files == {t: paths.identity(t).read_bytes() for t in files}
    assert rep == report_path(paths).read_bytes()
    man = read_manifest(paths)
    assert "identity/securities.parquet" in man["files"] and "identity" in man["build"]
    assert before == {p: p.stat().st_mtime_ns for p in settings.raw_root.rglob("*")}


def test_cli_build_identity(
    settings: Settings, built: SynthMarket, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    assert main(["build", "identity"]) == 0
    out = capsys.readouterr().out
    assert "sids: 3" in out and "unmapped: 0" in out


# --------------------------------------------------------------------------- D-045


def priced(bars: pl.DataFrame, jumps: dict[str, list[tuple[int, float]]]) -> pl.DataFrame:
    """Add a `close`: 100 per ticker, multiplied by f from session index i on."""
    idx = {d: i for i, d in enumerate(S)}
    rows = []
    for t, d in bars.select("ticker", "session").rows():
        c = 100.0
        for i, f in jumps.get(t, []):
            if idx[d] >= i:
                c *= f
        rows.append(c)
    return bars.with_columns(pl.Series("close", rows))


def run_px(bars: pl.DataFrame, snaps: list[dict], events=None, splits=None):
    res = resolve(pairs_from_frame(bars, S), snaps_df(snaps), events, closes_from_frame(bars),
                  splits)  # fmt: skip
    validate_ticker_map(res.ticker_map, [bars])
    return res


def test_d045_ticker_swap_boundary_placed_at_price_break() -> None:
    """IR 2020-03-02: snapshots say old key until 03-01 and new key from 04-01; the ticker
    changed hands on 03-02 (close 129 -> 33). Without prices the boundary sits at the snapshot
    (uncertain); with prices it sits on the break and neither sid is uncertain."""
    bars = bars_df({"IR": [(0, 261)]})
    snaps = monthly("IR", 1, 3, cik="0000000011") + monthly("IR", 4, 12, "BBGNEW", "0000000022")
    i_swap = next(i for i, d in enumerate(S) if d >= D(2020, 3, 2))
    px = priced(bars, {"IR": [(i_swap, 0.254)]})
    old = run(bars, snaps)
    assert sid_on(old, "IR", i_swap) == "CIK:0000000011:IR"  # mixed: the jump inside one sid
    assert sec(old, "BBGNEW")["identity_uncertain"]
    res = run_px(px, snaps)
    assert sid_on(res, "IR", i_swap - 1) == "CIK:0000000011:IR"
    assert sid_on(res, "IR", i_swap) == "BBGNEW"
    for sid in ("BBGNEW", "CIK:0000000011:IR"):
        s = sec(res, sid)
        assert "boundary_by_price" in s["uncertainty"] and not s["identity_uncertain"]
    assert not res.ticker_map["boundary_uncertain"].any()


def test_d045_continuous_reorg_is_not_uncertain() -> None:
    """AVGO 2018 / BLK 2024: a holding-company FIGI re-issue on the same ticker, prices
    continuous: the label switch date is approximate, the identity of every bar is not."""
    bars = bars_df({"AVGO": [(0, 261)]})
    snaps = monthly("AVGO", 1, 4, cik="0000000033") + monthly("AVGO", 5, 12, "BBGAV", "0000000044")
    res = run_px(priced(bars, {"AVGO": [(50, 1.1), (100, 0.95)]}), snaps)
    assert sid_on(res, "AVGO", 0) == "CIK:0000000033:AVGO" and sid_on(res, "AVGO", 261) == "BBGAV"
    for sid in ("BBGAV", "CIK:0000000033:AVGO"):
        s = sec(res, sid)
        assert "boundary_approx" in s["uncertainty"] and not s["identity_uncertain"]
    assert res.report["boundaries_judged_on_prices"] == {"approx": 1}


def test_d045_reissued_equity_after_price_break_not_merged_and_link_ambiguous() -> None:
    """WOLF 2025-09-29: same CIK, new FIGI after Chapter 11, close 1.21 -> 22.1. Not merged
    (D-038 would glue two equities into one series); the rename link is ambiguous so a
    position is not carried 1:1 into the new shares."""
    bars = bars_df({"WOLF": [(0, 261)]})
    cik = "0000000055"
    snaps = monthly("WOLF", 1, 6, "BBGOLD", cik) + monthly("WOLF", 7, 12, "BBGNEW", cik)
    i = next(i for i, d in enumerate(S) if d >= D(2020, 6, 15))
    res = run_px(priced(bars, {"WOLF": [(i, 18.26)]}), snaps)
    assert res.sid_merges.height == 0
    assert sid_on(res, "WOLF", i - 1) == "BBGOLD" and sid_on(res, "WOLF", i) == "BBGNEW"
    assert "merge_blocked_price_break" in sec(res, "BBGOLD")["uncertainty"]
    link = res.successors.filter(pl.col("sid") == "BBGOLD")
    assert link["successor_sid"].to_list() == ["BBGNEW"] and link["ambiguous"].item()
    assert successor_of(res.successors, "BBGOLD") is None
    # without the jump (or with it explained by a recorded 1:10 reverse split) it merges
    assert run_px(priced(bars, {}), snaps).sid_merges.height == 1
    sp = pl.DataFrame({"ticker": ["WOLF"], "execution_date": [S[i]], "ratio": [0.1]})
    res2 = run_px(priced(bars, {"WOLF": [(i, 10.0)]}), snaps, splits=sp)
    assert res2.sid_merges.height == 1
    assert res2.sid_merges["merged_first_bar"].item() == S[i]  # switch placed on the split


def test_d045_event_contradicted_by_snapshots_does_not_flag_holder() -> None:
    """OXY: the warrant FIGI's ticker-change event says it became "OXY"; dated snapshots list
    OXY with OXY's own FIGI throughout. Only the event's FIGI is event_conflict."""
    bars = bars_df({"OXY": [(0, 261)], "OXYW": [(100, 261)]})
    snaps = monthly("OXY", 1, 12, "BBGOXY", "0000000066")
    snaps += monthly("OXYW", 6, 12, "BBGWT", "0000000066", type="WARRANT")
    ev = events_df([("BBGWT", S[100], "OXY")])  # real: OXY.WS FIGI "became OXY" 2020-07-30
    res = run_px(priced(bars, {}), snaps, ev)
    assert {sid_on(res, "OXY", i) for i in range(262)} == {"BBGOXY"}
    oxy = sec(res, "BBGOXY")
    assert "event_contradicted" in oxy["uncertainty"] and not oxy["identity_uncertain"]
    assert "event_conflict" in sec(res, "BBGWT")["uncertainty"]


def test_d045_fox_old_key_continuing_under_new_ticker_ends_its_piece() -> None:
    """FOX 2019-03-19: snapshots say old 21CF (CIK only) on FOX until 03-01 and Fox Corp's FIGI
    from 04-01. On 03-19 the old company starts printing as TFCF (same CIK key) and FOX moves
    only −23 % (below the price-break threshold). FOX must switch to the new sid on 03-19,
    a date known that day (TFCF's first print), not on the 04-01 snapshot."""
    i = next(i for i, d in enumerate(S) if d >= D(2020, 3, 19))
    bars = bars_df({"FOX": [(0, 261)], "TFCF": [(i, i + 2)]})
    cik = "0000000077"
    snaps = monthly("FOX", 1, 3, cik=cik) + monthly("FOX", 4, 12, "BBGFOXCORP", "0000000088")
    snaps.append(snap(D(2020, 4, 1), "TFCF", cik=cik, active=False, delisted=S[i + 3]))
    res = run_px(priced(bars, {"FOX": [(i, 0.775)]}), snaps)
    assert sid_on(res, "FOX", i - 1) == f"CIK:{cik}:FOX"
    assert sid_on(res, "FOX", i) == "BBGFOXCORP"
    assert sid_on(res, "TFCF", i) == f"CIK:{cik}:TFCF"
    assert "boundary_by_bars" in sec(res, "BBGFOXCORP")["uncertainty"]
    link = res.successors.filter(pl.col("sid") == f"CIK:{cik}:FOX")
    assert link["successor_sid"].to_list() == [f"CIK:{cik}:TFCF"]
    # without prices (old behaviour) the boundary stays on the snapshot: the bug
    assert sid_on(run(bars, snaps), "FOX", i) == f"CIK:{cik}:FOX"
