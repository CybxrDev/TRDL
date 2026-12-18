"""Filing events (spec §4, §5, §6.1; D-056) incl. T-MAP-1 subject-company / owner cases.

Synthetic data only, built in code."""

from __future__ import annotations

import datetime as dt
import json

import polars as pl
import pytest

from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, read_manifest
from trdl.edgar.cikmap import build_cik_sid
from trdl.edgar.filing_events import (
    EVENTS_SCHEMA,
    apply_subject_rule,
    build_filing_events,
    form_base_expr,
    is_event_form,
    report_path,
    write_filing_events,
)
from trdl.edgar.submissions import FILINGS_SCHEMA

D = dt.date
UTC = dt.UTC

ISSUER = "0000000001"  # listed company X (sid X)
FUND = "0000000002"  # listed company Y (sid Y) that also files SC 13G / Form 144 about X
PRIVATE = "0000000009"  # unlisted filer

SESS = [D(2024, 3, 4) + dt.timedelta(days=i) for i in range(21)]
SESS = [d for d in SESS if d.weekday() < 5]
SESSIONS = pl.Series("session", SESS, dtype=pl.Date)


def utc(y, m, d, hh, mm) -> dt.datetime:
    return dt.datetime(y, m, d, hh, mm, tzinfo=UTC)


def filings(rows: list[tuple]) -> pl.DataFrame:
    """rows: (accession, cik, form, filing_date, acceptance_utc|None, items|None, file_number)."""
    recs = []
    for acc, cik, form, fd, ts, items, fn in rows:
        recs.append(
            {
                "accession": acc, "cik": cik, "form": form, "filing_date": fd,
                "report_date": None, "acceptance_utc": ts, "acceptance_et": None,
                "ts_basis": "submissions" if ts is not None else "filing_date_only",
                "items": items, "file_number": fn, "primary_doc": "d.htm", "is_xbrl": False,
                "available_session": None, "src_file": "zip!CIK.json", "src_sha256": "ab",
            }
        )  # fmt: skip
    return pl.DataFrame(recs, schema=FILINGS_SCHEMA)


def cik_sid() -> pl.DataFrame:
    sec = pl.DataFrame(
        [("X", ISSUER, "CS", D(2020, 1, 2), D(2026, 1, 2)),
         ("Y", FUND, "CS", D(2020, 1, 2), D(2026, 1, 2))],
        schema={"sid": pl.String, "cik": pl.String, "type": pl.String,
                "first_bar": pl.Date, "last_bar": pl.Date},
        orient="row",
    )  # fmt: skip
    attrs = pl.DataFrame(
        [("X", D(2020, 1, 1), ISSUER, "CS"), ("Y", D(2020, 1, 1), FUND, "CS")],
        schema={"sid": pl.String, "as_of": pl.Date, "cik": pl.String, "type": pl.String},
        orient="row",
    )
    return build_cik_sid(sec, attrs)


def ev_of(ev: pl.DataFrame, acc: str) -> list[tuple]:
    return ev.filter(pl.col("accession") == acc).select("sid", "cik").rows()


def test_form_base_and_event_forms() -> None:
    forms = ["8-K", "8-K/A", "SCHEDULE 13G/A", "SC 13D", "424B2", "424B", "424B2X", "4", "4/A",
             "3", "5/A", "10-K405", "S-3ASR", "S-1/A", "13F-HR"]  # fmt: skip
    df = pl.DataFrame({"form": forms}).with_columns(form_base_expr().alias("b"))
    assert df["b"].to_list()[:5] == ["8-K", "8-K", "SC 13G", "SC 13D", "424B2"]
    keep = df.filter(is_event_form(pl.col("b")))["form"].to_list()
    # Form 3/4/5 excluded here (insider path); S-1/A follows its base; 424B<n> only
    assert keep == ["8-K", "8-K/A", "SCHEDULE 13G/A", "SC 13D", "424B2", "S-1/A"]


def test_subject_rule_keeps_listing_with_file_number() -> None:
    f = filings([
        ("a1", FUND, "SC 13G", D(2024, 3, 5), None, None, None),       # filer listing
        ("a1", ISSUER, "SC 13G", D(2024, 3, 5), None, None, "005-1"),  # subject listing
        ("a2", PRIVATE, "SC TO-T", D(2024, 3, 5), None, None, None),   # no subject listing
        ("a3", ISSUER, "8-K", D(2024, 3, 5), None, [], None),          # not a subject form
    ]).with_columns(form_base_expr().alias("form_base"))  # fmt: skip
    kept, dropped = apply_subject_rule(f)
    assert kept.select("accession", "cik").rows() == [("a1", ISSUER), ("a3", ISSUER)]
    assert dropped.select("accession", "drop_reason").rows() == [
        ("a1", "non_subject_listing"),
        ("a2", "no_subject_listing"),
    ]


def test_t_map_1_subject_company_and_owner_listed_cases() -> None:
    f = filings([
        # listed fund Y files SC 13G about X: event on X only, never on Y
        ("g1", FUND, "SC 13G", D(2024, 3, 5), utc(2024, 3, 5, 14, 0), None, None),
        ("g1", ISSUER, "SC 13G", D(2024, 3, 5), utc(2024, 3, 5, 14, 0), None, "005-77"),
        # 2025-style structured name maps to the same base form
        ("g2", FUND, "SCHEDULE 13G/A", D(2024, 3, 6), utc(2024, 3, 6, 14, 0), None, None),
        ("g2", ISSUER, "SCHEDULE 13G/A", D(2024, 3, 6), utc(2024, 3, 6, 14, 0), None, "005-77"),
        # owner-listed Form 144 (Y sells X shares): event on X only
        ("h1", FUND, "144", D(2024, 3, 7), utc(2024, 3, 7, 14, 0), None, None),
        ("h1", ISSUER, "144", D(2024, 3, 7), utc(2024, 3, 7, 14, 0), None, "001-5"),
        # owner-listed Form 4: excluded entirely (insider path maps via ISSUERCIK)
        ("f4", FUND, "4", D(2024, 3, 7), utc(2024, 3, 7, 14, 0), None, None),
        ("f4", ISSUER, "4", D(2024, 3, 7), utc(2024, 3, 7, 14, 0), None, "001-5"),
        # joint 8-K of two registrants: both filers keep the event
        ("k1", ISSUER, "8-K", D(2024, 3, 8), utc(2024, 3, 8, 14, 0), ["2.02", "9.01"], "001-5"),
        ("k1", FUND, "8-K", D(2024, 3, 8), utc(2024, 3, 8, 14, 0), ["2.02", "9.01"], "001-6"),
        # private filer: unmapped, counted
        ("p1", PRIVATE, "8-K", D(2024, 3, 8), utc(2024, 3, 8, 14, 0), ["8.01"], "001-9"),
    ])  # fmt: skip
    ev, counts = build_filing_events(f, cik_sid(), SESSIONS)
    assert ev_of(ev, "g1") == [("X", ISSUER)]
    assert ev_of(ev, "g2") == [("X", ISSUER)]
    assert ev.filter(pl.col("accession") == "g2").select("form", "form_base", "amended").row(0) == (
        "SCHEDULE 13G/A", "SC 13G", True
    )  # fmt: skip
    assert ev_of(ev, "h1") == [("X", ISSUER)]
    assert ev_of(ev, "f4") == []
    assert sorted(ev_of(ev, "k1")) == [("X", ISSUER), ("Y", FUND)]
    assert ev.filter(pl.col("accession") == "k1")["items"].to_list()[0] == ["2.02", "9.01"]
    assert ev_of(ev, "p1") == []
    assert counts["map"]["unmapped"] == {"8-K": 1}
    assert counts["subject_rule_dropped"]["non_subject_listing"] == {"144": 1, "SC 13G": 2}
    assert "4" not in counts["listings"]
    assert list(ev.columns) == list(EVENTS_SCHEMA)


def test_d056_unverified_delay_and_latest_acceptance() -> None:
    # Tue 2024-03-05. 10:00 ET = 15:00 UTC (EST).
    f = filings([
        # unverified 10:00 ET -> +5h = 15:00 < 15:45 -> same day
        ("u1", ISSUER, "8-K", D(2024, 3, 5), utc(2024, 3, 5, 15, 0), [], "001-5"),
        # unverified 11:00 ET -> 16:00 >= cutoff -> next session
        ("u2", ISSUER, "8-K", D(2024, 3, 5), utc(2024, 3, 5, 16, 0), [], "001-5"),
        # verified 11:00 ET -> same day
        ("v1", ISSUER, "8-K", D(2024, 3, 5), utc(2024, 3, 5, 16, 0), [], "001-5"),
        # two listings disagree (ET-labelled-Z bug): latest wins (16:30 ET -> next day)
        ("m1", ISSUER, "8-K", D(2024, 3, 5), utc(2024, 3, 5, 16, 30), [], "001-5"),
        ("m1", FUND, "8-K", D(2024, 3, 5), utc(2024, 3, 5, 21, 30), [], "001-6"),
        # verified table later than the listing: verified value used
        ("v2", ISSUER, "8-K", D(2024, 3, 5), utc(2024, 3, 5, 14, 0), [], "001-5"),
        # no timestamp: first session strictly after filing_date (no extra delay)
        ("n1", ISSUER, "8-K", D(2024, 3, 5), None, None, "001-5"),
    ])  # fmt: skip
    verified = pl.DataFrame(
        {"accession": ["v1", "v2"], "source": ["mirror", "header"],
         "acceptance_utc": [utc(2024, 3, 5, 16, 0), utc(2024, 3, 5, 21, 0)]},
        schema={"accession": pl.String, "source": pl.String,
                "acceptance_utc": pl.Datetime("us", "UTC")},
    )  # fmt: skip
    ev, _ = build_filing_events(f, cik_sid(), SESSIONS, verified=verified)
    got = {
        (a, s): (str(av), v, b)
        for a, s, av, v, b in ev.select(
            "accession", "sid", "available_session", "ts_verified", "ts_basis"
        ).iter_rows()
    }
    assert got[("u1", "X")] == ("2024-03-05", False, "submissions")
    assert got[("u2", "X")] == ("2024-03-06", False, "submissions")
    assert got[("v1", "X")] == ("2024-03-05", True, "submissions")
    assert got[("m1", "X")][0] == got[("m1", "Y")][0] == "2024-03-06"
    assert got[("v2", "X")] == ("2024-03-06", True, "submissions")  # 16:00 ET verified value
    assert got[("n1", "X")] == ("2024-03-06", False, "filing_date_only")
    m1 = ev.filter(pl.col("accession") == "m1")["acceptance_et"].unique().to_list()
    assert len(m1) == 1 and m1[0].hour == 16 and m1[0].minute == 30  # undelayed, latest
    # deterministic order
    assert ev.rows() == ev.sort("available_session", "sid", "accession").rows()


def test_delay_never_advances_availability() -> None:
    rows = [
        (f"a{h:02d}{m:02d}", ISSUER, "8-K", D(2024, 3, 5), utc(2024, 3, 5, h, m), [], "001-5")
        for h in range(0, 24)
        for m in (0, 44, 45)
    ]
    f = filings(rows)
    ev_u, _ = build_filing_events(f, cik_sid(), SESSIONS)
    ver = f.select("accession", pl.lit("mirror").alias("source"), "acceptance_utc")
    ev_v, _ = build_filing_events(f, cik_sid(), SESSIONS, verified=ver)
    j = ev_u.join(ev_v, on=["accession", "sid"], suffix="_v")
    assert j.height == len(rows)
    assert (j["available_session"] >= j["available_session_v"]).all()
    assert (j["available_session"] > j["available_session_v"]).any()


@pytest.fixture
def env(settings):
    paths = DataPaths.from_settings(settings)
    paths.calendar.parent.mkdir(parents=True, exist_ok=True)
    paths.calendar.write_bytes(parquet_bytes(pl.DataFrame({"session": SESSIONS})))
    f = filings([
        ("e1", ISSUER, "8-K", D(2024, 3, 5), utc(2024, 3, 5, 14, 0), ["2.02"], "001-5"),
        ("e2", ISSUER, "10-K", D(2024, 3, 6), utc(2024, 3, 6, 21, 0), None, "001-5"),
        ("e3", ISSUER, "4", D(2024, 3, 6), utc(2024, 3, 6, 21, 0), None, "001-5"),
        ("e4", ISSUER, "8-K", D(2024, 3, 29), utc(2024, 3, 29, 23, 0), ["5.02"], "001-5"),
    ])  # fmt: skip
    t = paths.edgar / "filings" / "year=2024" / "data.parquet"
    t.parent.mkdir(parents=True)
    t.write_bytes(parquet_bytes(f))
    (paths.edgar / "cik_sid.parquet").write_bytes(parquet_bytes(cik_sid()))
    return paths


def test_write_partitions_manifest_idempotent(settings, env) -> None:
    paths = env
    rep = write_filing_events(settings)
    files = sorted((paths.edgar / "filing_events").glob("year=*/data.parquet"))
    assert [p.parent.name for p in files] == ["year=2024"]
    ev = pl.read_parquet(files[0])
    assert ev["accession"].to_list() == ["e1", "e2"]  # e3 Form 4 excluded; e4 after last
    assert rep["after_last_session"] == {"8-K": 1}
    assert rep["items_8k_all_filings"]["by_item_per_year"]["2024"] == {"2.02": 1, "5.02": 1}
    assert rep["items_8k_mapped_events"]["2024"]["items"] == {"2.02": 1}
    assert rep["available_lag_sessions"]["unverified_+5h"] == {"0": 1, "1": 1}
    m = read_manifest(paths)
    assert "edgar/filing_events/year=2024/data.parquet" in m["files"]
    assert m["build"]["edgar_filing_events"]["events"] == 2
    b1 = files[0].read_bytes()
    r1 = report_path(paths).read_bytes()
    write_filing_events(settings)
    assert files[0].read_bytes() == b1 and report_path(paths).read_bytes() == r1
    assert json.loads(r1)["verified_table"] is False


def test_supplement_and_verified_tables_are_used(settings, env) -> None:
    paths = env
    extra = filings(
        [
            ("x1", ISSUER, "8-K", D(2024, 3, 7), None, None, "001-5"),
        ]
    ).with_columns(
        pl.lit(dt.datetime(2024, 3, 7, 14, 0, tzinfo=UTC)).alias("acceptance_utc"),
        pl.lit("header").alias("ts_basis"),
        pl.lit(["1.01"]).alias("items"),
    )
    (paths.edgar / "filings_extra.parquet").write_bytes(parquet_bytes(extra))
    ver = pl.DataFrame(
        {"accession": ["e1"], "source": ["header"],
         "acceptance_utc": [dt.datetime(2024, 3, 5, 14, 0, tzinfo=UTC)]},
        schema={"accession": pl.String, "source": pl.String,
                "acceptance_utc": pl.Datetime("us", "UTC")},
    )  # fmt: skip
    (paths.edgar / "acceptance_verified.parquet").write_bytes(parquet_bytes(ver))
    write_filing_events(settings)
    ev = pl.read_parquet(paths.edgar / "filing_events" / "year=*" / "data.parquet")
    x1 = ev.filter(pl.col("accession") == "x1").row(0, named=True)
    assert (x1["ts_basis"], x1["ts_verified"], x1["items"]) == ("header", True, ["1.01"])
    assert x1["available_session"] == D(2024, 3, 7)  # 09:00 ET header time, no delay
    e1 = ev.filter(pl.col("accession") == "e1").row(0, named=True)
    assert e1["ts_verified"] is True
