"""More XBRL concepts (spec M7 §10, P-M7-8): tag priority of the new concepts,
`gross_profit_full` (same accession only), EPS per-share rules (no derived quarters; ttm from
FY or 4 direct quarters), restatements only from their session, M4 rows unchanged, and
truncation invariance of the new keys. Synthetic data only."""

from __future__ import annotations

import datetime as dt
import random

import polars as pl
import pytest

from trdl.edgar.xbrl import (
    FUNDAMENTAL_CONCEPTS,
    LEGACY_KEYS,
    PER_SHARE_CONCEPTS,
    RAW_SCHEMA,
    derive_facts,
    flow_values,
    lookup_values,
    parse_member,
    pit_values,
    select_versions,
)

D = dt.date
CIK = "0000000042"
SESS = [d for d in (D(2023, 1, 2) + dt.timedelta(days=i) for i in range(900)) if d.weekday() < 5]
Q = [(D(2023, 1, 1), D(2023, 3, 31)), (D(2023, 4, 1), D(2023, 6, 30)),
     (D(2023, 7, 1), D(2023, 9, 30)), (D(2023, 10, 1), D(2023, 12, 31)),
     (D(2024, 1, 1), D(2024, 3, 31))]  # fmt: skip
A1, A2, A3, A4, A5 = D(2023, 5, 3), D(2023, 8, 2), D(2023, 11, 1), D(2024, 2, 28), D(2024, 5, 1)


def member(facts: dict) -> dict:
    return {"cik": int(CIK), "entityName": "X", "facts": facts}


def u(rows: list[dict], unit: str = "USD") -> dict:
    return {"units": {unit: rows}}


def r(end: str, val: float, accn: str, start: str | None = "2023-01-01") -> dict:
    x = {"end": end, "val": val, "accn": accn, "fy": 2023, "fp": "Q1", "form": "10-Q",
         "filed": "2023-05-01"}  # fmt: skip
    if start:
        x["start"] = start
    return x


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


def lookup(vals: pl.DataFrame, sessions: list[dt.date], key: str, basis: str, ago: int = 0):
    k = pl.DataFrame({"sid": ["X"] * len(sessions), "session": sessions},
                     schema={"sid": pl.String, "session": pl.Date})  # fmt: skip
    cik_of = k.with_row_index("_row").select("_row", pl.lit(CIK).alias("cik"))
    return lookup_values(vals, k, cik_of, key, basis, ago).to_list()


# --------------------------------------------------------------------------- registry


def test_concept_lists() -> None:
    assert FUNDAMENTAL_CONCEPTS[:5] == (
        "revenue", "gross_profit", "net_income", "operating_cash_flow", "accruals",
    )  # fmt: skip  # M4 order unchanged
    for k in ("cost_of_revenue", "gross_profit_full", "buybacks", "rnd"):
        assert k in FUNDAMENTAL_CONCEPTS
    assert PER_SHARE_CONCEPTS == ("eps_diluted",)
    assert "eps_diluted" not in FUNDAMENTAL_CONCEPTS


# --------------------------------------------------------------------------- tag priority


def test_tag_priority_new_concepts_and_eps_unit() -> None:
    doc = member({
        "us-gaap": {
            "CostOfGoodsSold": u([r("2023-03-31", 30, "A")]),
            "CostOfRevenue": u([r("2023-03-31", 40, "A")]),
            "CostOfGoodsAndServicesSold": u([r("2023-03-31", 35, "A"), r("2023-06-30", 36, "B")]),
            "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost": u([
                r("2023-03-31", 7, "A")]),
            "ResearchAndDevelopmentExpense": u([r("2023-03-31", 8, "A")]),
            "PaymentsForRepurchaseOfCommonStock": u([r("2023-03-31", 5, "A")]),
            "EarningsPerShareDiluted": u([r("2023-03-31", 1.25, "A")], unit="USD/shares"),
            "EarningsPerShareBasic": u([r("2023-03-31", 1.30, "A")], unit="USD/shares"),
        }
    })  # fmt: skip
    raw = parse_member(doc)
    v = select_versions(raw)
    got = {(k, e, a): (c, x) for k, e, a, c, x in v.select("key", "end", "accn", "concept",
                                                         "value").rows()}  # fmt: skip
    assert got[("cost_of_revenue", D(2023, 3, 31), "A")] == ("us-gaap:CostOfRevenue", 40.0)
    assert got[("cost_of_revenue", D(2023, 6, 30), "B")] == (
        "us-gaap:CostOfGoodsAndServicesSold", 36.0)  # fmt: skip
    assert got[("rnd", D(2023, 3, 31), "A")] == ("us-gaap:ResearchAndDevelopmentExpense", 8.0)
    assert got[("buybacks", D(2023, 3, 31), "A")][1] == 5.0
    assert got[("eps_diluted", D(2023, 3, 31), "A")] == ("us-gaap:EarningsPerShareDiluted", 1.25)
    assert not any(c.endswith("Basic") for c in v["concept"].to_list())


def test_eps_needs_duration_and_usd_per_share_unit() -> None:
    doc = member({"us-gaap": {"EarningsPerShareDiluted": {"units": {
        "USD/shares": [r("2023-03-31", 1.0, "A"), r("2023-03-31", 9.0, "I", start=None)],
        "USD": [r("2023-03-31", 2.0, "U")],
    }}}})  # fmt: skip
    raw = parse_member(doc)
    assert raw["accn"].to_list() == ["A"]  # instant fact and wrong unit dropped


# --------------------------------------------------------------------------- gross_profit_full


def raw_frame(rows: list[tuple]) -> pl.DataFrame:
    """rows: (key, concept, start, end, value, accn)."""
    recs = [{"cik": CIK, "key": k, "prio": 0, "concept": c, "start": s, "end": e, "value": v,
             "accn": a, "fy": 2023, "fp": "Q1", "form": "10-Q", "filed": D(2023, 5, 1)}
            for k, c, s, e, v, a in rows]  # fmt: skip
    return pl.DataFrame(recs, schema=RAW_SCHEMA)


def test_gross_profit_full_same_accession_only() -> None:
    s, e1, e2, e3 = D(2023, 1, 1), D(2023, 3, 31), D(2023, 6, 30), D(2023, 9, 30)
    raw = raw_frame([
        # A: GrossProfit reported → used as is (not rev − cor)
        ("gross_profit", "us-gaap:GrossProfit", s, e1, 55.0, "A"),
        ("revenue", "us-gaap:Revenues", s, e1, 100.0, "A"),
        ("cost_of_revenue", "us-gaap:CostOfRevenue", s, e1, 40.0, "A"),
        # B: no GrossProfit → rev − cor of the same accession and period
        ("revenue", "us-gaap:Revenues", s, e2, 210.0, "B"),
        ("cost_of_revenue", "us-gaap:CostOfRevenue", s, e2, 90.0, "B"),
        # mixed accessions for period e3 → null (no fact)
        ("revenue", "us-gaap:Revenues", s, e3, 300.0, "C"),
        ("cost_of_revenue", "us-gaap:CostOfRevenue", s, e3, 120.0, "D"),
        # same accession, different periods → no fact either
        ("revenue", "us-gaap:Revenues", D(2023, 4, 1), e2, 110.0, "E"),
        ("cost_of_revenue", "us-gaap:CostOfRevenue", s, e2, 91.0, "E"),
    ])  # fmt: skip
    f = derive_facts(select_versions(raw))
    g = f.filter(pl.col("key") == "gross_profit_full")
    got = {(a, e): (v, c) for a, e, v, c in g.select("accn", "end", "value", "concept").rows()}
    assert got == {
        ("A", e1): (55.0, "us-gaap:GrossProfit"),
        ("B", e2): (120.0, "derived:revenue-cost_of_revenue"),
    }
    # gross_profit itself stays tag-only
    gp = f.filter(pl.col("key") == "gross_profit")
    assert gp["accn"].to_list() == ["A"]
    assert derive_facts(select_versions(raw_frame([]))).height == 0


# --------------------------------------------------------------------------- EPS rules


def test_eps_no_derived_quarters_ttm_from_direct_quarters_or_fy() -> None:
    s = D(2023, 1, 1)
    p = {
        Q[0]: 1.0,  # direct Q1
        (s, Q[1][1]): 2.1,  # H1 YTD only → Q2 NOT derived for per-share
        (s, Q[2][1]): 3.3,  # 9M YTD
        (s, Q[3][1]): 5.0,  # FY
    }
    v = flow_values(p, derive=False)
    assert v[("q", 0)] == (1.0, D(2023, 3, 31))  # latest *direct* quarter
    assert v[("ttm", 0)] == (5.0, D(2023, 12, 31))  # FY at fiscal-year end
    assert flow_values(p)[("q", 0)][0] == pytest.approx(1.7)  # flows would derive Q4
    # next year Q1 direct: ttm needs 4 contiguous direct quarters → null (Q2..Q4 missing)
    p[Q[4]] = 1.5
    assert flow_values(p, derive=False)[("ttm", 0)] == (None, D(2024, 3, 31))
    # with direct Q2..Q4: ttm = sum of the 4 direct quarters
    p.update({Q[1]: 1.1, Q[2]: 1.2, Q[3]: 1.4})
    v = flow_values(p, derive=False)
    assert v[("ttm", 0)][0] == pytest.approx(1.1 + 1.2 + 1.4 + 1.5)
    assert v[("q", 1)] == (1.0, D(2024, 3, 31))


def test_eps_pit_values_raw_with_period_end_and_restatement_from_its_session() -> None:
    facts = facts_frame([
        ("eps_diluted", *Q[0], 1.0, "a1", A1),
        ("eps_diluted", *Q[1], 1.1, "a2", A2),
        ("eps_diluted", *Q[2], 1.2, "a3", A3),
        ("eps_diluted", *Q[3], 1.4, "a4", A4),
        ("eps_diluted", *Q[1], 0.9, "r2", A5),  # later filing restates Q2
        ("rnd", *Q[0], 10.0, "a1", A1),
        ("rnd", *Q[0], 12.0, "r1", A3),  # rnd Q1 restated
    ])  # fmt: skip
    vals = pit_values(facts)
    assert lookup(vals, [A1, A4], "eps_diluted", "q") == [1.0, 1.4]
    assert lookup(vals, [A4 - dt.timedelta(days=1), A4, A5 - dt.timedelta(days=1), A5],
                  "eps_diluted", "ttm") == [None, pytest.approx(4.7), pytest.approx(4.7),
                                            pytest.approx(4.5)]  # fmt: skip
    pe = vals.filter((pl.col("key") == "eps_diluted") & (pl.col("basis") == "q"))
    assert pe["period_end"].to_list()[-1] == D(2023, 12, 31)
    assert lookup(vals, [A1, A3 - dt.timedelta(days=1), A3], "rnd", "q") == [10.0, 10.0, 12.0]


# --------------------------------------------------------------------------- M4 rows unchanged


def random_facts(seed: int, keys: tuple[str, ...]) -> pl.DataFrame:
    rng = random.Random(seed)
    rows = []
    for y in (2023, 2024):
        start = D(y, 1, 1)
        for qi, end in enumerate((D(y, 3, 31), D(y, 6, 30), D(y, 9, 30), D(y, 12, 31))):
            avail = end + dt.timedelta(days=rng.randint(25, 70))
            accn = f"{y}-{qi}"
            for key in keys:
                ytd = float(rng.randint(1, 100) * (qi + 1))
                if key != "eps_diluted":
                    rows.append((key, start, end, ytd, accn, avail))
                if key == "eps_diluted" or rng.random() < 0.6:
                    q0 = end.replace(day=1, month=end.month - 2)
                    rows.append((key, q0, end, float(rng.randint(1, 50)), accn, avail))
                if rng.random() < 0.3:  # later restatement of this period (other filing)
                    late = avail + dt.timedelta(days=rng.randint(1, 200))
                    rows.append((key, start, end, ytd + 1.0, f"R{accn}{key}", late))
            rows.append(("total_assets", None, end, float(rng.randint(500, 900)), accn, avail))
            if rng.random() < 0.5:  # a lone new-concept filing in its own session
                rows.append(("rnd", end.replace(day=1, month=end.month - 2), end, 3.0,
                             f"X{accn}", avail + dt.timedelta(days=1)))  # fmt: skip
    return facts_frame(rows)


OLD = ("net_income", "operating_cash_flow", "revenue", "gross_profit")
NEW = ("cost_of_revenue", "rnd", "buybacks", "eps_diluted")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_m4_rows_unchanged_with_new_concepts(seed: int) -> None:
    allf = random_facts(seed, OLD + NEW)
    old_only = allf.filter(pl.col("key").is_in(sorted(LEGACY_KEYS)))
    old_vals = pit_values(old_only)  # what the M4 builder produced (no M7 keys existed)
    new_vals = pit_values(allf)
    legacy = [*LEGACY_KEYS, "accruals"]
    assert new_vals.filter(pl.col("key").is_in(legacy)).equals(old_vals)
    assert set(new_vals["key"].unique()) >= {"rnd", "eps_diluted", "cost_of_revenue"}
    gp = pl.col("key") == "gross_profit"
    assert new_vals.filter(gp).equals(old_vals.filter(gp))


# --------------------------------------------------------------------------- truncation


@pytest.mark.parametrize("seed", [4, 5])
def test_truncation_invariance_new_keys(seed: int) -> None:
    raw_like = random_facts(seed, ("revenue", "cost_of_revenue", "gross_profit", *NEW[1:]))
    full = raw_like
    vals_full = pit_values(full)
    probe = [s for s in SESS if s <= D(2025, 6, 30)][::7]
    for cut in (D(2023, 8, 15), D(2024, 2, 1), D(2024, 9, 1)):
        trunc = pit_values(full.filter(pl.col("available_session") <= cut))
        assert vals_full.filter(pl.col("available_session") <= cut).equals(trunc)
        early = [s for s in probe if s <= cut]
        for key in ("cost_of_revenue", "rnd", "buybacks", "eps_diluted"):
            for basis in ("q", "ttm", "fy"):
                for ago in (0, 1):
                    a = lookup(vals_full, early, key, basis, ago)
                    b = lookup(trunc, early, key, basis, ago)
                    assert a == b, (key, basis, ago, cut)


def test_truncation_invariance_gross_profit_full() -> None:
    rows = []
    for i, (s, e) in enumerate(Q):
        av = e + dt.timedelta(days=35)
        rows += [
            ("revenue", "us-gaap:Revenues", s, e, 100.0 + i, f"a{i}"),
            ("cost_of_revenue", "us-gaap:CostOfRevenue", s, e, 40.0 + i, f"a{i}"),
        ]
        if i == 2:
            rows.append(("gross_profit", "us-gaap:GrossProfit", s, e, 61.0, f"a{i}"))
    f = derive_facts(select_versions(raw_frame(rows)))
    av = {f"a{i}": e + dt.timedelta(days=35) for i, (_, e) in enumerate(Q)}
    f = f.with_columns(
        pl.col("accn").replace_strict(av, return_dtype=pl.Date).alias("available_session"),
        pl.lit(None, pl.Datetime("us", "America/New_York")).alias("acceptance_et"),
    ).sort("cik", "key", "available_session", "acceptance_et", "accn", "end")
    vals = pit_values(f)
    sess = [s for s in SESS if s <= D(2024, 12, 31)][::5]
    got = lookup(vals, sess, "gross_profit_full", "q")
    assert set(got) == {None, 60.0, 61.0}  # GP tag wins in a2; else rev − cor (= 60)
    for cut in (D(2023, 8, 1), D(2023, 12, 1), D(2024, 3, 1)):
        trunc = pit_values(f.filter(pl.col("available_session") <= cut))
        early = [s for s in sess if s <= cut]
        assert lookup(vals, early, "gross_profit_full", "q") == lookup(
            trunc, early, "gross_profit_full", "q"
        )


# --------------------------------------------------------------------------- quality coverage


def test_xbrl_coverage_share_of_dollar_volume(tmp_path) -> None:
    from trdl.data.ingest import parquet_bytes
    from trdl.data.paths import DataPaths
    from trdl.edgar.quality import xbrl_coverage
    from trdl.edgar.xbrl import VALUES_SCHEMA

    paths = DataPaths(tmp_path)
    assert xbrl_coverage(paths).height == 0  # nothing built
    sess = [D(2023, 6, 29), D(2023, 6, 30)]  # 06-30 is the month-end session
    bars = pl.DataFrame({
        "session": sess * 3, "ticker": ["AAA"] * 2 + ["BBB"] * 2 + ["ETF"] * 2,
        "close": [10.0] * 6, "volume": [100.0, 300.0, 100.0, 100.0, 100.0, 100.0],
    })  # fmt: skip
    p = paths.bars_raw_year(2023)
    p.parent.mkdir(parents=True)
    p.write_bytes(parquet_bytes(bars))
    tm = pl.DataFrame({"ticker": ["AAA", "BBB", "ETF"], "sid": ["SA", "SB", "SE"],
                       "start": [D(2020, 1, 1)] * 3, "end": [None] * 3},
                      schema_overrides={"end": pl.Date})  # fmt: skip
    p = paths.identity("ticker_map")
    p.parent.mkdir(parents=True)
    p.write_bytes(parquet_bytes(tm))
    cs = pl.DataFrame({"cik": ["0000000001", "0000000002", "0000000003"],
                       "sid": ["SA", "SB", "SE"], "start": [D(2020, 1, 1)] * 3,
                       "end": [None] * 3, "type": ["CS", "CS", "ETF"]},
                      schema_overrides={"end": pl.Date})  # fmt: skip
    paths.edgar.mkdir(parents=True)
    (paths.edgar / "cik_sid.parquet").write_bytes(parquet_bytes(cs))
    vals = pl.DataFrame(
        [("0000000001", "rnd", "ttm", 0, D(2023, 5, 1), 5.0, D(2023, 3, 31), "a"),
         ("0000000002", "rnd", "ttm", 0, D(2023, 7, 3), 5.0, D(2023, 6, 30), "b"),  # too late
         ("0000000002", "eps_diluted", "ttm", 0, D(2023, 5, 1), 1.0, D(2023, 3, 31), "b")],
        schema=VALUES_SCHEMA, orient="row",
    )  # fmt: skip
    (paths.edgar / "xbrl_values.parquet").write_bytes(parquet_bytes(vals))
    cov = xbrl_coverage(paths)
    got = {r["concept"]: r["dv_share_pct"] for r in cov.to_dicts()}
    # month-end universe: AAA dv 3000, BBB dv 1000 (ETF type excluded)
    assert got["rnd"] == 75.0 and got["eps_diluted"] == 25.0 and got["buybacks"] == 0.0


def test_attach_availability_order_is_total_so_values_are_deterministic() -> None:
    """Regression: rows differing only in `start` (YTD vs since-inception) used to tie in the
    sort, so the derived quarter depended on group_by order (seen on real data, 40 CIKs)."""
    from trdl.edgar.xbrl import AVAIL_SCHEMA, attach_availability

    s = D(2014, 1, 1)
    raw = raw_frame([
        ("operating_cash_flow", "c", s, D(2014, 3, 31), -1.0e6, "A"),
        ("operating_cash_flow", "c", s, D(2014, 6, 30), -2.28e6, "B"),
        ("operating_cash_flow", "c", D(2010, 8, 5), D(2014, 6, 30), -9.5e6, "B"),
        ("operating_cash_flow", "c", D(2010, 8, 5), D(2014, 3, 31), -8.2e6, "A"),
    ])  # fmt: skip
    sess = pl.Series("session", SESS[:400], dtype=pl.Date)
    acc = pl.DataFrame(schema=AVAIL_SCHEMA)
    outs = set()
    for seed in range(8):
        shuffled = select_versions(raw).sample(fraction=1.0, shuffle=True, seed=seed)
        f = attach_availability(shuffled, acc, sess)
        outs.add(pit_values(f).write_csv())
    assert len(outs) == 1
