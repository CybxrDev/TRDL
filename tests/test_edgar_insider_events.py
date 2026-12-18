"""Insider events (spec §4, §6.3; T-INS-1 aggregation parts). Synthetic data only."""

from __future__ import annotations

import datetime as dt

import polars as pl

from trdl.edgar.cikmap import build_cik_sid
from trdl.edgar.insider import SCHEMA as TX_SCHEMA
from trdl.edgar.insider_events import (
    EVENTS_SCHEMA,
    accession_acceptance,
    adv20,
    adv_at,
    build_insider_events,
)
from trdl.edgar.timing import TimingConfig

D = dt.date
UTC = dt.UTC
ISSUER = 1  # issuer CIK (Int64 in insider_tx)
OTHER = 2
SESS = [D(2024, 3, 4) + dt.timedelta(days=i) for i in range(28)]
SESS = [d for d in SESS if d.weekday() < 5]
SESSIONS = pl.Series("session", SESS, dtype=pl.Date)


def tx(rows: list[dict]) -> pl.DataFrame:
    base = {
        "quarter": "2024q1", "table": "nonderiv", "document_type": "4", "issuer_cik": ISSUER,
        "aff10b5one": None, "owner_ciks": [101], "n_owners": 1, "is_director": False,
        "is_officer": True, "is_ten_pct": False, "is_other": False, "officer_title": "VP",
        "trans_code": "P", "acq_disp": "A", "shares": 100.0, "price": 10.0,
        "filing_date": D(2024, 3, 5), "trans_date": D(2024, 3, 1),
    }  # fmt: skip
    recs = []
    for i, r in enumerate(rows):
        x = {**base, "line_sk": i, **r}
        if "value" not in r:
            p = x["price"]
            x["value"] = x["shares"] * p if p is not None and p > 0 else None
        recs.append(x)
    return pl.DataFrame(recs).select(
        [
            pl.col(c).cast(t) if c in recs[0] else pl.lit(None, t).alias(c)
            for c, t in TX_SCHEMA.items()
        ]
    )


def listings(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        [(a, ts, "submissions") for a, ts in rows],
        schema={"accession": pl.String, "acceptance_utc": pl.Datetime("us", "UTC"),
                "ts_basis": pl.String},
        orient="row",
    )  # fmt: skip


def verified(accs: list[str], ts: list[dt.datetime]) -> pl.DataFrame:
    return pl.DataFrame(
        {"accession": accs, "source": ["mirror"] * len(accs), "acceptance_utc": ts},
        schema={"accession": pl.String, "source": pl.String,
                "acceptance_utc": pl.Datetime("us", "UTC")},
    )  # fmt: skip


def cik_sid() -> pl.DataFrame:
    sec = pl.DataFrame(
        [("X", "0000000001", "CS", D(2020, 1, 2), D(2026, 1, 2)),
         ("XB", "0000000001", "CS", D(2020, 1, 2), D(2026, 1, 2)),
         ("Y", "0000000002", "CS", D(2020, 1, 2), D(2026, 1, 2))],
        schema={"sid": pl.String, "cik": pl.String, "type": pl.String,
                "first_bar": pl.Date, "last_bar": pl.Date},
        orient="row",
    )  # fmt: skip
    attrs = pl.DataFrame(
        [("X", D(2020, 1, 1), "0000000001", "CS"), ("XB", D(2020, 1, 1), "0000000001", "CS"),
         ("Y", D(2020, 1, 1), "0000000002", "CS")],
        schema={"sid": pl.String, "as_of": pl.Date, "cik": pl.String, "type": pl.String},
        orient="row",
    )  # fmt: skip
    return build_cik_sid(sec, attrs)


def et(y, m, d, hh, mm) -> dt.datetime:
    """ET wall time -> UTC (March 2024 before the 10th is EST, after is EDT)."""
    off = 5 if D(y, m, d) < D(2024, 3, 10) else 4
    return dt.datetime(y, m, d, hh + off, mm, tzinfo=UTC)


def test_t_ins_1_classification_aggregation_and_roles() -> None:
    t = tx([
        # a1: joint filing, 2 owners (director + CEO officer), two P lines + one grant (A code)
        {"accession": "a1", "owner_ciks": [101, 102], "is_director": True,
         "officer_title": "Chief Executive Officer", "shares": 100.0, "price": 10.0},
        {"accession": "a1", "owner_ciks": [101, 102], "is_director": True,
         "officer_title": "Chief Executive Officer", "shares": 50.0, "price": None},
        {"accession": "a1", "owner_ciks": [101, 102], "trans_code": "A", "shares": 999.0},
        # a1 also has a sale -> separate sell event of the same filing
        {"accession": "a1", "owner_ciks": [101, 102], "trans_code": "S", "acq_disp": "D",
         "shares": 10.0, "price": 20.0},
        # derivative P line never counts
        {"accession": "a2", "table": "deriv"},
        # amendment excluded by default
        {"accession": "a3", "document_type": "4/A"},
        # S with acq_disp A is not a sell (inconsistent code), P with D not a buy
        {"accession": "a4", "trans_code": "S", "acq_disp": "A"},
        {"accession": "a4", "trans_code": "P", "acq_disp": "D"},
        # 10b5-1 planned sell by a CFO of another issuer
        {"accession": "a5", "issuer_cik": OTHER, "trans_code": "S", "acq_disp": "D",
         "aff10b5one": True, "officer_title": "CFO", "owner_ciks": [103]},
    ])  # fmt: skip
    lst = listings([(a, et(2024, 3, 5, 10, 0)) for a in ("a1", "a2", "a3", "a4", "a5")])
    ev, c = build_insider_events(t, lst, cik_sid(), SESSIONS)
    assert list(ev.columns) == list(EVENTS_SCHEMA)
    rows = ev.select("accession", "sid", "side").rows()
    # a1 maps to both share classes of issuer 1 (P-M4-3); a2/a3/a4 produce nothing
    assert rows == [("a1", "X", "buy"), ("a1", "X", "sell"), ("a1", "XB", "buy"),
                    ("a1", "XB", "sell"), ("a5", "Y", "sell")]  # fmt: skip
    b = ev.filter(
        (pl.col("accession") == "a1") & (pl.col("sid") == "X") & (pl.col("side") == "buy")
    ).row(0, named=True)
    assert b["value"] == 1000.0  # null-price line excluded from value
    assert b["shares"] == 150.0 and b["n_lines"] == 2 and b["n_value_null"] == 1
    assert b["n_owners"] == 2 and b["owner_ciks"] == ["0000000101", "0000000102"]
    assert b["any_director"] and b["any_officer"] and b["ceo_cfo"]
    assert b["roles"] == ["director", "officer"]
    assert b["planned"] is None  # column absent that quarter -> null, never false
    assert b["available_session"] == D(2024, 3, 5)
    assert b["issuer_cik"] == "0000000001" and b["share_class_count"] == 2
    s = ev.filter(pl.col("accession") == "a5").row(0, named=True)
    assert s["planned"] is True and s["ceo_cfo"] and s["value"] == 1000.0
    assert c["amendments_excluded"] == {"lines": 1, "accessions": 1}
    # with amendments included the 4/A buy appears
    ev2, _ = build_insider_events(t, lst, cik_sid(), SESSIONS, include_amendments=True)
    assert "a3" in ev2["accession"].to_list()


def test_acceptance_from_index_not_transaction_date() -> None:
    """Availability comes from the accession's acceptance (cutoff 15:45 ET), never trans_date."""
    t = tx([
        {"accession": "early", "trans_date": D(2024, 3, 1)},
        {"accession": "late", "trans_date": D(2024, 3, 1)},
        {"accession": "nofile", "filing_date": D(2024, 3, 12)},
        {"accession": "unver", "trans_date": D(2024, 3, 1)},
    ])  # fmt: skip
    lst = listings([
        ("early", et(2024, 3, 12, 15, 44)), ("late", et(2024, 3, 12, 15, 46)),
        ("unver", et(2024, 3, 12, 11, 0)),
    ])  # fmt: skip
    ver = verified(["early", "late"], [et(2024, 3, 12, 15, 44), et(2024, 3, 12, 15, 46)])
    ev, c = build_insider_events(t, lst, cik_sid(), SESSIONS, verified=ver)
    got = dict(ev.filter(pl.col("sid") == "X").select("accession", "available_session").rows())
    assert got["early"] == D(2024, 3, 12)
    assert got["late"] == D(2024, 3, 13)
    assert got["nofile"] == D(2024, 3, 13)  # filing_date_only: first session after filing date
    # unverified: +5 h delay (D-056): 11:00 -> 16:00 > 15:45 cutoff -> next session
    assert got["unver"] == D(2024, 3, 13)
    basis = dict(ev.select("accession", "ts_basis").unique().rows())
    assert basis["nofile"] == "filing_date_only" and basis["early"] == "submissions"
    jr = c["acceptance_join_by_filing_year"]["2024"]
    assert jr["accessions"] == 4 and jr["in_index"] == 3 and jr["verified"] == 2


def test_acceptance_latest_listing_wins() -> None:
    acc = pl.DataFrame({"accession": ["a"], "filing_date": [D(2024, 3, 5)]})
    lst = listings([("a", et(2024, 3, 5, 9, 0)), ("a", et(2024, 3, 5, 16, 0))])
    out = accession_acceptance(acc, lst, verified(["a"], [et(2024, 3, 5, 9, 0)]), SESSIONS,
                               TimingConfig())  # fmt: skip
    r = out.row(0, named=True)
    assert r["available_session"] == D(2024, 3, 6) and r["ts_verified"] and r["in_index"]


def test_value_suspect_uses_adv_at_or_before_available_session() -> None:
    days = SESS[:20]
    # ADV of X: 20 bars of $1k dollar volume, then a huge bar AFTER the event's session
    bars = pl.DataFrame({
        "sid": ["X"] * 20, "session": days, "close": [10.0] * 20,
        "volume": [100.0] * 19 + [1e9],
    })  # fmt: skip
    a = adv20(bars)
    assert a["adv20"].null_count() == 19  # min 20 bars
    t = tx([
        {"accession": "big", "issuer_cik": ISSUER, "shares": 6000.0, "price": 10.0},  # $60k
        {"accession": "ok", "issuer_cik": ISSUER, "shares": 4000.0, "price": 10.0},  # $40k
    ])  # fmt: skip
    # available on days[18] (19 bars only: ADV unknown -> never suspect) and days[19]
    lst = listings(
        [
            ("big", et(days[18].year, days[18].month, days[18].day, 10, 0)),
            ("ok", et(days[18].year, days[18].month, days[18].day, 10, 0)),
        ]
    )
    ver = verified(["big", "ok"], lst["acceptance_utc"].to_list())
    cs = cik_sid().filter(pl.col("sid") == "X")
    ev, c = build_insider_events(t, lst, cs, SESSIONS, verified=ver, bars_adv=a)
    assert sorted(ev["accession"].to_list()) == ["big", "ok"] and c["value_suspect_lines"] == 0
    # same filings one session earlier but with a full 20-bar ADV of $1k (no future bar)
    bars2 = bars.with_columns(pl.lit(100.0).alias("volume"))
    lst2 = listings(
        [
            ("big", et(days[19].year, days[19].month, days[19].day, 10, 0)),
            ("ok", et(days[19].year, days[19].month, days[19].day, 10, 0)),
        ]
    )
    ver2 = verified(["big", "ok"], lst2["acceptance_utc"].to_list())
    ev2, c2 = build_insider_events(t, lst2, cs, SESSIONS, verified=ver2, bars_adv=adv20(bars2))
    assert ev2["accession"].to_list() == ["ok"] and c2["value_suspect_lines"] == 1
    # the giant future bar (days[19]) must not enter ADV for an event available on days[18]
    k = pl.DataFrame({"sid": ["X"], "available_session": [days[18]]})
    assert adv_at(k, a)["adv20"].to_list() == [None]


def test_unmapped_issuer_and_after_last_session_counted() -> None:
    t = tx([{"accession": "u", "issuer_cik": 999}, {"accession": "z"}])
    lst = listings([("u", et(2024, 3, 5, 10, 0)), ("z", dt.datetime(2030, 1, 2, 15, tzinfo=UTC))])
    ev, c = build_insider_events(t, lst, cik_sid(), SESSIONS)
    assert ev.height == 0
    assert c["after_last_session_lines"] == 1
    assert sum(c["map"]["unmapped"].values()) == 1


def test_deterministic_output() -> None:
    rows = [{"accession": f"a{i}", "shares": float(i + 1)} for i in range(5)]
    t = tx(rows)
    lst = listings([(f"a{i}", et(2024, 3, 5 + i, 10, 0)) for i in range(5)])
    e1, _ = build_insider_events(t, lst, cik_sid(), SESSIONS)
    e2, _ = build_insider_events(t.reverse(), lst.reverse(), cik_sid(), SESSIONS)
    assert e1.equals(e2)
