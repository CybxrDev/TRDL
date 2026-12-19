"""XBRL fundamentals (spec M4 §6.5, §7): T-XBRL-1 (as-of value with a restatement,
TTM with Q4 derivation, missing quarter ⇒ null), availability from the filing's acceptance
(D-056, never the period end), truncation invariance, provider lookup, DSL functions, and the
`build_xbrl` driver on a synthetic companyfacts.zip. Synthetic data only."""

from __future__ import annotations

import datetime as dt
import json
import random
import zipfile
from pathlib import Path

import polars as pl
import pytest

from trdl.config import Settings
from trdl.data.calendar import CALENDAR_SCHEMA
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, read_manifest
from trdl.dsl.check import check_source
from trdl.edgar.provider import EdgarEventProvider
from trdl.edgar.submissions import FILINGS_SCHEMA
from trdl.edgar.timing import TimingConfig
from trdl.edgar.xbrl import (
    RAW_SCHEMA,
    accession_availability,
    attach_availability,
    build_xbrl,
    facts_path,
    flow_values,
    instant_values,
    lookup_values,
    parse_member,
    pit_values,
    quarters_and_years,
    select_versions,
    values_path,
)

D = dt.date
UTC = dt.UTC
CIK = "0000000042"
SESS = [D(2023, 1, 2) + dt.timedelta(days=i) for i in range(800)]
SESS = [d for d in SESS if d.weekday() < 5]
SESSIONS = pl.Series("session", SESS, dtype=pl.Date)


def nxt(d: dt.date) -> dt.date:
    """First session strictly after d."""
    return next(s for s in SESS if s > d)


# --------------------------------------------------------------------------- pure periods


def test_q4_derived_from_fy_minus_9m_and_ttm() -> None:
    p = {
        (D(2023, 1, 1), D(2023, 3, 31)): 10.0,  # Q1
        (D(2023, 4, 1), D(2023, 6, 30)): 11.0,  # Q2 direct
        (D(2023, 1, 1), D(2023, 6, 30)): 21.0,  # H1 YTD
        (D(2023, 1, 1), D(2023, 9, 30)): 33.0,  # 9M YTD -> Q3 = 12
        (D(2023, 1, 1), D(2023, 12, 31)): 50.0,  # FY -> Q4 = 17
    }
    q, fy = quarters_and_years(p)
    assert q[D(2023, 9, 30)] == (D(2023, 7, 1), 12.0)
    assert q[D(2023, 12, 31)] == (D(2023, 10, 1), 17.0)
    assert fy == {D(2023, 12, 31): 50.0}
    v = flow_values(p)
    assert v[("q", 0)] == (17.0, D(2023, 12, 31))
    assert v[("ttm", 0)] == (50.0, D(2023, 12, 31)) and v[("fy", 0)] == (50.0, D(2023, 12, 31))
    # next year Q1 known: TTM = Q2+Q3+Q4 (2023) + Q1 (2024) via the 4-quarter chain
    p[(D(2024, 1, 1), D(2024, 3, 31))] = 15.0
    v = flow_values(p)
    assert v[("ttm", 0)] == (11.0 + 12.0 + 17.0 + 15.0, D(2024, 3, 31))
    assert v[("q", 1)] == (10.0, D(2024, 3, 31))  # same quarter one year earlier
    assert v[("fy", 0)] == (50.0, D(2023, 12, 31))


def test_cash_flow_ytd_only_and_missing_quarter_is_null() -> None:
    ytd = {
        (D(2023, 1, 1), D(2023, 3, 31)): 5.0,
        (D(2023, 1, 1), D(2023, 6, 30)): 9.0,  # Q2 = 4
        (D(2023, 1, 1), D(2023, 9, 30)): 15.0,  # Q3 = 6
        (D(2023, 1, 1), D(2023, 12, 31)): 20.0,
        (D(2024, 1, 1), D(2024, 3, 31)): 7.0,
    }
    assert flow_values(ytd)[("ttm", 0)] == (4.0 + 6.0 + 5.0 + 7.0, D(2024, 3, 31))
    gap = dict(ytd)
    del gap[(D(2023, 1, 1), D(2023, 6, 30))]  # H1 missing: Q2 and Q3 not derivable
    assert flow_values(gap)[("ttm", 0)] == (None, D(2024, 3, 31))
    assert flow_values({})[("ttm", 0)] == (None, None)


def test_instant_latest_and_year_ago() -> None:
    pts = {D(2023, 3, 31): 100.0, D(2023, 12, 31): 120.0, D(2024, 3, 30): 130.0}
    v = instant_values(pts)
    assert v[("instant", 0)] == (130.0, D(2024, 3, 30))
    assert v[("instant", 1)] == (100.0, D(2024, 3, 30))  # 2023-03-31 within ±20 days


# --------------------------------------------------------------------------- parse / versions


def member(facts: dict) -> dict:
    return {"cik": int(CIK), "entityName": "X", "facts": facts}


def u(rows: list[dict], unit: str = "USD") -> dict:
    return {"units": {unit: rows}}


def r(end: str, val: float, accn: str, filed: str, start: str | None = None) -> dict:
    x = {"end": end, "val": val, "accn": accn, "fy": 2023, "fp": "Q1", "form": "10-Q",
         "filed": filed}  # fmt: skip
    if start:
        x["start"] = start
    return x


def test_parse_member_priority_shares_sum_and_filters() -> None:
    doc = member({
        "us-gaap": {
            "Revenues": u([r("2023-03-31", 100, "A1", "2023-05-01", "2023-01-01")]),
            "SalesRevenueNet": u([r("2023-03-31", 99, "A1", "2023-05-01", "2023-01-01"),
                                  r("2023-06-30", 98, "A2", "2023-08-01", "2023-04-01")]),
            "Assets": u([r("2023-03-31", 500, "A1", "2023-05-01"),
                         r("2010-03-31", 1, "OLD", "2010-05-01"),  # filed before MIN_FILED
                         r("2023-03-31", 7, "", "2023-05-01")]),  # no accession
            "NetIncomeLoss": u([r("2023-03-31", 3, "A1", "2023-05-01")]),  # flow w/o start
        },
        "dei": {"EntityCommonStockSharesOutstanding": u(
            [r("2023-04-20", 60, "A1", "2023-05-01"), r("2023-04-20", 40, "A1", "2023-05-01")],
            "shares")},
    })  # fmt: skip
    raw = parse_member(doc)
    assert raw.schema == pl.Schema(RAW_SCHEMA)
    assert sorted(raw["key"].unique().to_list()) == ["revenue", "shares_outstanding",
                                                     "total_assets"]  # fmt: skip
    v = select_versions(raw).sort("key", "end")
    rev = v.filter(pl.col("key") == "revenue").select("end", "value", "concept").rows()
    assert rev == [
        (D(2023, 3, 31), 100.0, "us-gaap:Revenues"),  # priority 0 wins in A1
        (D(2023, 6, 30), 98.0, "us-gaap:SalesRevenueNet"),
    ]  # fallback in A2
    sh = v.filter(pl.col("key") == "shares_outstanding")
    assert sh["value"].to_list() == [100.0]  # two classes summed
    assert v.filter(pl.col("key") == "total_assets")["value"].to_list() == [500.0]


# --------------------------------------------------------------------------- availability


def filings_df(rows: list[tuple]) -> pl.DataFrame:
    """rows: (accession, filing_date, acceptance_utc | None)."""
    recs = [{"accession": a, "cik": CIK, "form": "10-Q", "filing_date": fd, "report_date": None,
             "acceptance_utc": ts, "acceptance_et": None,
             "ts_basis": "submissions" if ts else "filing_date_only", "items": None,
             "file_number": "001-1", "primary_doc": None, "is_xbrl": True,
             "available_session": None, "src_file": "zip", "src_sha256": "ab"}
            for a, fd, ts in rows]  # fmt: skip
    return pl.DataFrame(recs, schema=FILINGS_SCHEMA).drop(
        "report_date", "acceptance_et", "primary_doc", "is_xbrl", "available_session"
    )


def test_availability_from_acceptance_d056_and_filing_date_fallback() -> None:
    f = filings_df([
        ("V1", D(2023, 5, 1), dt.datetime(2023, 5, 1, 14, 0, tzinfo=UTC)),  # 10:00 ET
        ("V2", D(2023, 5, 1), dt.datetime(2023, 5, 1, 16, 0, tzinfo=UTC)),  # 12:00 ET +5h
    ])  # fmt: skip
    verified = pl.DataFrame(
        {"accession": ["V1"], "source": ["header"],
         "acceptance_utc": [dt.datetime(2023, 5, 1, 14, 0, tzinfo=UTC)]},
        schema={"accession": pl.String, "source": pl.String,
                "acceptance_utc": pl.Datetime("us", "UTC")},
    )  # fmt: skip
    acc = accession_availability(pl.Series(["V1", "V2", "NOPE"]), f, verified, SESSIONS,
                                 TimingConfig())  # fmt: skip
    got = dict(acc.select("accn", "available_session").iter_rows())
    assert got == {"V1": D(2023, 5, 1), "V2": D(2023, 5, 2)}  # unverified: 17:00 ET > cutoff
    raw = pl.DataFrame(
        [(CIK, "total_assets", 0, "us-gaap:Assets", None, D(2023, 3, 31), 1.0, a, 2023, "Q1",
          "10-Q", D(2023, 5, 1)) for a in ("V1", "V2", "NOPE")],
        schema=RAW_SCHEMA, orient="row",
    )  # fmt: skip
    facts = attach_availability(select_versions(raw), acc, SESSIONS)
    by = {a: (s, b) for a, s, b in facts.select("accn", "available_session", "ts_basis").rows()}
    assert by["NOPE"] == (D(2023, 5, 2), "filing_date_only")  # first session after `filed`
    assert by["V1"][0] == D(2023, 5, 1)
    # availability never comes from the period end (2023-03-31)
    assert facts["available_session"].min() > D(2023, 3, 31)


# --------------------------------------------------------------------------- T-XBRL-1


def facts_frame(rows: list[tuple]) -> pl.DataFrame:
    """rows: (key, start, end, value, accn, available_session) → attach_availability-like."""
    df = pl.DataFrame(
        rows, orient="row",
        schema={"key": pl.String, "start": pl.Date, "end": pl.Date, "value": pl.Float64,
                "accn": pl.String, "available_session": pl.Date},
    )  # fmt: skip
    return df.with_columns(
        pl.lit(CIK).alias("cik"), pl.lit(None, pl.Datetime("us", "America/New_York"))
        .alias("acceptance_et"),
    ).sort("cik", "key", "available_session", "acceptance_et", "accn", "end")  # fmt: skip


def keys(sessions: list[dt.date], sid: str = "X") -> pl.DataFrame:
    return pl.DataFrame({"sid": [sid] * len(sessions), "session": sessions},
                        schema={"sid": pl.String, "session": pl.Date})  # fmt: skip


def cik_rows(k: pl.DataFrame) -> pl.DataFrame:
    return k.with_row_index("_row").select("_row", pl.lit(CIK).alias("cik"))


Q = [(D(2023, 1, 1), D(2023, 3, 31)), (D(2023, 4, 1), D(2023, 6, 30)),
     (D(2023, 7, 1), D(2023, 9, 30)), (D(2023, 10, 1), D(2023, 12, 31)),
     (D(2024, 1, 1), D(2024, 3, 31))]  # fmt: skip
A1, A2, A3, A4, A5 = D(2023, 5, 3), D(2023, 8, 2), D(2023, 11, 1), D(2024, 2, 28), D(2024, 5, 1)


def t_xbrl_facts() -> pl.DataFrame:
    s = D(2023, 1, 1)
    return facts_frame([
        ("net_income", *Q[0], 10.0, "Q1", A1),
        ("net_income", s, Q[1][1], 21.0, "Q2", A2), ("net_income", *Q[1], 11.0, "Q2", A2),
        ("net_income", s, Q[2][1], 33.0, "Q3", A3),
        ("net_income", s, Q[3][1], 50.0, "K", A4),  # FY → Q4 = 17
        ("net_income", *Q[0], 8.0, "K", A4),  # 10-K restates Q1 (10 → 8)
        ("net_income", *Q[4], 15.0, "Q5", A5),
        ("operating_cash_flow", s, Q[3][1], 60.0, "K", A4),
        ("total_assets", None, Q[2][1], 900.0, "Q3", A3),
        ("total_assets", None, Q[3][1], 1000.0, "K", A4),
    ])  # fmt: skip


def lookup(vals: pl.DataFrame, sessions: list[dt.date], key: str, basis: str, ago: int = 0):
    k = keys(sessions)
    return lookup_values(vals, k, cik_rows(k), key, basis, ago).to_list()


def test_t_xbrl_1_restatement_q4_ttm_accruals() -> None:
    vals = pit_values(t_xbrl_facts())
    day_before = [A1 - dt.timedelta(days=1), A1, A2, A3]
    assert lookup(vals, day_before, "net_income", "q") == [None, 10.0, 11.0, 12.0]
    # TTM null until four quarters are known; on A4 the FY gives TTM 50
    assert lookup(vals, [A3, A4], "net_income", "ttm") == [None, 50.0]
    # Q1 restated (10 → 8) by the 10-K: visible only from A4 on; Q4 = FY − 9M = 17
    assert lookup(vals, [A4], "net_income", "q") == [17.0]
    # A5: TTM = Q2 11 + Q3 12 + Q4 17 + Q1'24 15 (restated Q1'23 not in the window)
    assert lookup(vals, [A5 - dt.timedelta(days=1), A5], "net_income", "ttm") == [50.0, 55.0]
    # year-ago quarter uses the RESTATED Q1 value (as known at A5)
    assert lookup(vals, [A5], "net_income", "q", 1) == [8.0]
    # accruals = NI − OCF only when both end on the same date (FY 2023 on A4)
    assert lookup(vals, [A4], "accruals", "fy") == [50.0 - 60.0]
    assert lookup(vals, [A5], "accruals", "ttm") == [None]  # OCF has no 2024-03-31 value
    assert lookup(vals, [A3, A4], "total_assets", "instant") == [900.0, 1000.0]


def test_stale_values_are_null() -> None:
    vals = pit_values(t_xbrl_facts())
    far = A4 + dt.timedelta(days=600)
    assert lookup(vals, [A4, far], "total_assets", "instant") == [1000.0, None]


def test_unmapped_rows_null_and_key_order_kept() -> None:
    vals = pit_values(t_xbrl_facts())
    k = keys([A4, A3, A4])
    cik_of = pl.DataFrame({"_row": [0, 1], "cik": [CIK, CIK]},
                          schema={"_row": pl.UInt32, "cik": pl.String})  # fmt: skip
    got = lookup_values(vals, k, cik_of, "total_assets", "instant", 0).to_list()
    assert got == [1000.0, 900.0, None]


# --------------------------------------------------------------------------- truncation


def random_facts(seed: int) -> pl.DataFrame:
    rng = random.Random(seed)
    rows = []
    for y in (2023, 2024):
        start = D(y, 1, 1)
        for qi, end in enumerate((D(y, 3, 31), D(y, 6, 30), D(y, 9, 30), D(y, 12, 31))):
            avail = end + dt.timedelta(days=rng.randint(25, 70))
            accn = f"{y}-{qi}"
            for key in ("net_income", "operating_cash_flow", "revenue"):
                ytd = float(rng.randint(1, 100) * (qi + 1))
                rows.append((key, start, end, ytd, accn, avail))
                if rng.random() < 0.6:
                    q0 = end.replace(day=1, month=end.month - 2)
                    rows.append((key, q0, end, float(rng.randint(1, 50)), accn, avail))
                if rng.random() < 0.3:  # later restatement of this period
                    late = avail + dt.timedelta(days=rng.randint(1, 200))
                    rows.append((key, start, end, ytd + 1.0, f"R{accn}{key}", late))
            rows.append(("total_assets", None, end, float(rng.randint(500, 900)), accn, avail))
            rows.append(("shares_outstanding", None, avail, 1e6 + rng.randint(0, 99), accn,
                         avail))  # fmt: skip
    return facts_frame(rows)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_truncation_invariance(seed: int) -> None:
    """Facts available after T never change any value at sessions ≤ T (build and lookup)."""
    full = random_facts(seed)
    vals_full = pit_values(full)
    probe = [s for s in SESS if s <= D(2025, 6, 30)][::7]
    for cut in (D(2023, 8, 15), D(2024, 2, 1), D(2024, 9, 1)):
        trunc = pit_values(full.filter(pl.col("available_session") <= cut))
        assert vals_full.filter(pl.col("available_session") <= cut).equals(trunc)
        early = [s for s in probe if s <= cut]
        for key, basis in (
            ("net_income", "ttm"),
            ("operating_cash_flow", "q"),
            ("revenue", "fy"),
            ("accruals", "ttm"),
            ("total_assets", "instant"),
            ("shares_outstanding", "instant"),
        ):
            for ago in (0, 1):
                a = lookup(vals_full, early, key, basis, ago)
                b = lookup(trunc, early, key, basis, ago)
                assert a == b, (key, basis, ago, cut)


def test_key_order_invariance() -> None:
    vals = pit_values(random_facts(4))
    sess = [s for s in SESS if s.day in (1, 15)]
    fwd = lookup(vals, sess, "net_income", "ttm")
    rev = lookup(vals, sess[::-1], "net_income", "ttm")
    assert fwd == rev[::-1]


# --------------------------------------------------------------------------- provider + DSL


def write_edgar(tmp: Path, vals: pl.DataFrame) -> Path:
    edgar = tmp / "edgar"
    edgar.mkdir(parents=True)
    (edgar / "xbrl_values.parquet").write_bytes(parquet_bytes(vals))
    cs = pl.DataFrame(
        [(CIK, "X", D(2020, 1, 1), D(2030, 1, 1), "CS", "security_attrs", 1),
         (CIK, "F", D(2020, 1, 1), D(2030, 1, 1), "ETF", "security_attrs", 1)],
        schema={"cik": pl.String, "sid": pl.String, "start": pl.Date, "end": pl.Date,
                "type": pl.String, "basis": pl.String, "share_class_count": pl.Int32},
        orient="row",
    )  # fmt: skip
    (edgar / "cik_sid.parquet").write_bytes(parquet_bytes(cs))
    return edgar


def test_provider_values_kinds(tmp_path: Path) -> None:
    prov = EdgarEventProvider(write_edgar(tmp_path, pit_values(t_xbrl_facts())), SESSIONS)
    k = pl.DataFrame({"sid": ["X", "X", "F", "Z"], "session": [A3, A4, A4, A4]},
                     schema={"sid": pl.String, "session": pl.Date})  # fmt: skip
    ta = prov.values("balance", {"concept": "total_assets"}, k).to_list()
    assert ta == [900.0, 1000.0, None, None]  # ETF type / unknown sid ⇒ null
    ni = prov.values("fundamental", {"concept": "net_income", "basis": "ttm"}, k).to_list()
    assert ni == [None, 50.0, None, None]
    with pytest.raises(ValueError, match="unknown concept"):
        prov.values("balance", {"concept": "net_income"}, k)


def test_provider_without_table_raises_unavailable(tmp_path: Path) -> None:
    from trdl.dsl.indicators.events import EventDataUnavailable

    prov = EdgarEventProvider(tmp_path, SESSIONS)
    with pytest.raises(EventDataUnavailable, match="--what xbrl"):
        prov.values("shares_outstanding", {}, keys([A4]))


RULE = """name: value_quality
universe: price > 5
entry: fundamental("net_income") / (close * shares_outstanding()) > 0.05 \\
  and balance("book_equity") / (close * shares_outstanding()) > 0.5 \\
  and fundamental("gross_profit", "ttm") / balance("total_assets") > 0.3 \\
  and balance("total_assets") / balance("total_assets", years_ago=1) < 1.2 \\
  and fundamental("accruals") / balance("total_assets") < 0
exit: held >= 20d
size: 10% of equity
"""


def test_dsl_fundamental_functions_check_clean() -> None:
    rep = check_source(RULE.replace("\\\n  ", ""), events_available=True)
    assert rep.ok, [d.message for d in rep.errors]
    bad = check_source(RULE.replace('balance("book_equity")', 'balance("net_income")')
                       .replace("\\\n  ", ""), events_available=True)  # fmt: skip
    assert not bad.ok and any("must be one of" in d.message for d in bad.errors)
    dims = check_source(RULE.replace("> 0.05", "> close").replace("\\\n  ", ""),
                        events_available=True)  # fmt: skip
    assert not dims.ok  # a number compared with a price: dimension error


# --------------------------------------------------------------------------- build driver


def _cf_zip(path: Path) -> None:
    doc = member({
        "us-gaap": {
            "Assets": u([r("2023-03-31", 500, "0000000042-23-000001", "2023-05-01"),
                         r("2023-06-30", 520, "0000000042-23-000002", "2023-08-01")]),
            "NetIncomeLoss": u([r("2023-03-31", 5, "0000000042-23-000001", "2023-05-01",
                                  "2023-01-01")]),
        }
    })  # fmt: skip
    other = {"cik": 7, "entityName": "unmapped", "facts": doc["facts"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"CIK{CIK}.json", json.dumps(doc))
        z.writestr("CIK0000000007.json", json.dumps(other))


def test_build_xbrl_driver_idempotent(settings: Settings) -> None:
    paths = DataPaths.from_settings(settings)
    cal = pl.DataFrame([(d, "f", 1, "h", 1) for d in SESS], schema=CALENDAR_SCHEMA, orient="row")
    paths.calendar.parent.mkdir(parents=True, exist_ok=True)
    paths.calendar.write_bytes(parquet_bytes(cal))
    write_edgar(paths.parquet, pl.DataFrame())  # cik_sid (+ an empty values file, replaced)
    f = filings_df(
        [("0000000042-23-000001", D(2023, 5, 1), dt.datetime(2023, 5, 1, 21, 0, tzinfo=UTC))]
    )  # 17:00 ET → next session
    et = pl.Datetime("us", "America/New_York")
    full = f.with_columns(
        pl.lit(None, pl.Date).alias("report_date"),
        pl.lit(None, et).alias("acceptance_et"),
        pl.lit(None, pl.String).alias("primary_doc"),
        pl.lit(True).alias("is_xbrl"),
        pl.lit(None, pl.Date).alias("available_session"),
    )
    fp = paths.edgar / "filings" / "year=2023" / "data.parquet"
    fp.parent.mkdir(parents=True)
    fp.write_bytes(parquet_bytes(full.select(list(FILINGS_SCHEMA))))
    zp = paths.data_dir / "cf" / "companyfacts.zip"
    _cf_zip(zp)
    rep = build_xbrl(settings, zip_path=zp)
    assert rep["ciks_with_facts"] == 1 and rep["facts"] == 3
    assert rep["ts_basis"] == {"filing_date_only": 1, "submissions": 2}
    facts = pl.read_parquet(facts_path(paths))
    by = dict(facts.select("accn", "available_session").unique().iter_rows())
    assert by["0000000042-23-000001"] == D(2023, 5, 2)  # acceptance 17:00 ET (+5 h) → next
    assert by["0000000042-23-000002"] == D(2023, 8, 2)  # not indexed: day after `filed`
    man = read_manifest(paths)["files"]
    assert "edgar/xbrl_values.parquet" in man and "edgar/xbrl_facts.parquet" in man
    before = values_path(paths).read_bytes()
    build_xbrl(settings, zip_path=zp)
    assert values_path(paths).read_bytes() == before
