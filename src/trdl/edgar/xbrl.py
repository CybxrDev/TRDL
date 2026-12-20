"""Point-in-time XBRL fundamentals from `companyfacts.zip` (M4 spec §6.5, §7).

Build (`build_xbrl(settings)`, `trdl edgar ingest --what xbrl`):

1. `companyfacts.zip` (downloaded by `trdl edgar sync --what companyfacts`, disk-guarded by the
   Client) is read **member by member** (never extracted); only CIKs present in
   `edgar/cik_sid.parquet` and only the configured `CONCEPTS` are kept, from filings filed on
   or after `MIN_FILED` (warm-up for TTM at the first data session).
2. Every fact is keyed by its filing (`accn`). Availability is the filing's acceptance → the
   D-056 `available_session` (latest acceptance over the accession's listings in
   `edgar/filings` (+ supplement), +5 h when not verified, close − buffer cutoff); accessions
   missing from the filing index fall back to `filing_date_only` on the fact's `filed` date
   (first session strictly after it). **Period end / fiscal dates never set availability.**
3. `xbrl_facts.parquet`: one row per (cik, key, start, end, accn) with the chosen concept
   (first configured concept present in that filing for that period), value, period,
   `available_session`, `first_reported`.
4. `xbrl_values.parquet`: the point-in-time series per (cik, key, basis, years_ago): a row at
   every `available_session` where the as-of value (or its period end) changes.

As-of rules (normative):
- The value of a period (start, end) at t is the version from the **latest** filing with
  `available_session ≤ t` (ties: later acceptance, then accession). Restatements therefore
  appear only from the restating filing's session on.
- Quarters: a 80–100-day duration fact, or derived from two cumulative (YTD) facts with the
  same start whose ends are 80–100 days apart (e.g. Q2 = H1 − Q1, Q4 = FY − 9M). A direct
  quarter wins over a derived one.
- `q` = latest quarter; `fy` = latest 350–380-day period; `ttm` = the FY value when the latest
  period end is a fiscal-year end, else the sum of the 4 contiguous quarters ending there
  (each ≤ 7 days from its successor's start); null if any is missing.
- `instant` (balance sheet, shares) = latest end. Shares (`dei` cover page) are summed over
  the values one filing reports for one date (multi-class issuers; company-level total).
- `years_ago = k`: the same basis for the period ending k years before the latest period end
  (±20 days), using what is known at t; null if not known.
- `accruals` = net income − operating cash flow, per basis, only when both end on the same
  date.
- Readers null a value whose period end is more than `MAX_AGE_DAYS` before t (stale filer).

M7 additions (M7 spec §10; P-M7-8):
- New flows `cost_of_revenue`, `buybacks`, `rnd` (same rules as the M4 flows).
- `gross_profit_full` (derived **fact**): per (cik, start, end, accn) the `GrossProfit` value
  if that filing reports it for that period, else `revenue − cost_of_revenue` of the **same
  accession and period** (both present), else no fact. It then follows the flow rules.
  `gross_profit` keeps its tag-only meaning (pre-registered H05/H06 stay reproducible).
- `eps_diluted` (kind `per_share`, unit `USD/shares`): quarters only from direct 80–100-day
  facts (never derived by subtraction); `ttm` = FY value at a fiscal-year end, else the sum of
  4 contiguous direct quarters (ignores share-count changes within the year). Stored raw
  (unrestated, split restatement happens at read time, M7 §8) with `period_end`.
  `pit_parts` (read side, from `xbrl_facts`) lists the facts summed into each per-share value
  with the session of the filing each came from, so a TTM summed over filings on both sides
  of a split is restated quarter by quarter (D-079).
- The M4 (`LEGACY_KEYS`) and M7 keys are folded by `pit_values` in two independent passes, so
  every M4 row of `xbrl_values` (including its informational `accn`) is unchanged.

No lookahead: every row of `xbrl_values` is computed only from facts with
`available_session ≤` that row's session (truncation invariance is tested).
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import logging
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, update_manifest
from trdl.edgar.timing import TimingConfig
from trdl.hashing import sha256_bytes

log = logging.getLogger(__name__)

COMPANYFACTS_URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
CF_RELPATH = Path("www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip")
MIN_FILED = dt.date(2014, 1, 1)
MAX_AGE_DAYS = 500
Q_DAYS = (80, 100)
FY_DAYS = (350, 380)
CHAIN_TOL_DAYS = 7
AGO_TOL_DAYS = 20
YEARS_AGO = (0, 1)
MAX_YEARS_AGO = YEARS_AGO[-1]


@dataclass(frozen=True)
class Concept:
    key: str
    kind: str  # flow | instant | per_share
    unit: str
    tags: tuple[tuple[str, str], ...]  # (taxonomy, tag) in priority order


CONCEPTS: tuple[Concept, ...] = (
    Concept("revenue", "flow", "USD", (("us-gaap", "Revenues"),
            ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
            ("us-gaap", "SalesRevenueNet"))),
    Concept("gross_profit", "flow", "USD", (("us-gaap", "GrossProfit"),)),
    Concept("net_income", "flow", "USD", (("us-gaap", "NetIncomeLoss"),)),
    Concept("operating_cash_flow", "flow", "USD", (
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"))),
    Concept("total_assets", "instant", "USD", (("us-gaap", "Assets"),)),
    Concept("total_liabilities", "instant", "USD", (("us-gaap", "Liabilities"),)),
    Concept("book_equity", "instant", "USD", (
        ("us-gaap", "StockholdersEquity"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"))),
    Concept("shares_outstanding", "instant", "shares", (
        ("dei", "EntityCommonStockSharesOutstanding"),
        ("us-gaap", "CommonStockSharesOutstanding"))),
    # ---- XBRL concept (spec M7 §10): appended, so the M4 keys keep their order
    Concept("cost_of_revenue", "flow", "USD", (("us-gaap", "CostOfRevenue"),
            ("us-gaap", "CostOfGoodsAndServicesSold"), ("us-gaap", "CostOfGoodsSold"))),
    Concept("buybacks", "flow", "USD", (("us-gaap", "PaymentsForRepurchaseOfCommonStock"),)),
    Concept("rnd", "flow", "USD", (("us-gaap", "ResearchAndDevelopmentExpense"),
            ("us-gaap", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"))),
    Concept("eps_diluted", "per_share", "USD/shares", (("us-gaap", "EarningsPerShareDiluted"),)),
)  # fmt: skip
# Derived per filing and period from other facts (no tags of its own; see `derive_facts`).
GROSS_PROFIT_FULL = Concept("gross_profit_full", "flow", "USD", ())
BY_KEY = {c.key: c for c in (*CONCEPTS, GROSS_PROFIT_FULL)}
LEGACY_KEYS = frozenset(
    {"revenue", "gross_profit", "net_income", "operating_cash_flow", "total_assets",
     "total_liabilities", "book_equity", "shares_outstanding"}
)  # fmt: skip  # XBRL concepts: folded exactly as before M7
FLOW_KEYS = tuple(c.key for c in CONCEPTS if c.kind == "flow")
DERIVED_FLOW = {"accruals": ("net_income", "operating_cash_flow")}
DURATION_KINDS = frozenset({"flow", "per_share"})
# DSL `fundamental(concept, basis)`: the M4 list first (unchanged order), then the M7 flows.
FUNDAMENTAL_CONCEPTS = (
    "revenue", "gross_profit", "net_income", "operating_cash_flow", "accruals",
    "cost_of_revenue", "gross_profit_full", "buybacks", "rnd",
)  # fmt: skip
PER_SHARE_CONCEPTS = ("eps_diluted",)  # DSL `eps(...)` (M7 §8.3)
BALANCE_CONCEPTS = ("total_assets", "total_liabilities", "book_equity")  # DSL `balance()`
FLOW_BASES = ("ttm", "q", "fy")
SUMMED_TAGS = frozenset({("dei", "EntityCommonStockSharesOutstanding")})

RAW_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.String(), "key": pl.String(), "prio": pl.Int8(), "concept": pl.String(),
    "start": pl.Date(), "end": pl.Date(), "value": pl.Float64(), "accn": pl.String(),
    "fy": pl.Int32(), "fp": pl.String(), "form": pl.String(), "filed": pl.Date(),
}  # fmt: skip
AVAIL_SCHEMA: dict[str, pl.DataType] = {
    "accn": pl.String(), "acceptance_et": pl.Datetime("us", "America/New_York"),
    "ts_basis": pl.String(), "available_session": pl.Date(),
}  # fmt: skip
VALUES_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.String(), "key": pl.String(), "basis": pl.String(), "years_ago": pl.Int8(),
    "available_session": pl.Date(), "value": pl.Float64(), "period_end": pl.Date(),
    "accn": pl.String(),
}  # fmt: skip


def find_companyfacts(paths: DataPaths) -> Path | None:
    """Canonical `companyfacts.zip` or the newest `as_of_*` slice; None if not downloaded."""
    canonical = paths.sec_raw / CF_RELPATH
    for p in [canonical, *sorted(canonical.parent.glob("as_of_*/companyfacts.zip"), reverse=True)]:
        if p.is_file():
            return p
    return None


def facts_path(paths: DataPaths) -> Path:
    return paths.edgar / "xbrl_facts.parquet"


def values_path(paths: DataPaths) -> Path:
    return paths.edgar / "xbrl_values.parquet"


def report_path(paths: DataPaths) -> Path:
    return paths.data_dir / "reports" / "edgar" / "xbrl.json"


# ---- 1. parse ---------------------------------------------------------------------------------


def _date(s: Any) -> dt.date | None:
    return dt.date.fromisoformat(s) if isinstance(s, str) and s else None


def parse_member(doc: Mapping[str, Any], min_filed: dt.date = MIN_FILED) -> pl.DataFrame:
    """Configured facts of one `CIK##########.json` companyfacts document (`RAW_SCHEMA`)."""
    cik = f"{int(doc.get('cik', 0)):010d}"
    facts = doc.get("facts") or {}
    cols: dict[str, list[Any]] = {k: [] for k in RAW_SCHEMA}
    for c in CONCEPTS:
        for prio, (tax, tag) in enumerate(c.tags):
            rows = (((facts.get(tax) or {}).get(tag) or {}).get("units") or {}).get(c.unit) or ()
            for r in rows:
                filed, end, val = _date(r.get("filed")), _date(r.get("end")), r.get("val")
                if filed is None or end is None or filed < min_filed or val is None:
                    continue
                if not r.get("accn"):
                    continue
                start = _date(r.get("start"))
                if (c.kind in DURATION_KINDS) != (start is not None):
                    continue
                for k, v in (
                    ("cik", cik),
                    ("key", c.key),
                    ("prio", prio),
                    ("concept", f"{tax}:{tag}"),
                    ("start", start),
                    ("end", end),
                    ("value", float(val)),
                    ("accn", r["accn"]),
                    ("fy", r.get("fy")),
                    ("fp", r.get("fp")),
                    ("form", r.get("form")),
                    ("filed", filed),
                ):
                    cols[k].append(v)  # fmt: skip
    return pl.DataFrame(cols, schema=RAW_SCHEMA)


def read_companyfacts(
    zip_path: Path, ciks: Iterable[str] | None = None, min_filed: dt.date = MIN_FILED
) -> Iterator[pl.DataFrame]:
    """Stream `parse_member` frames (batched) for the members of `ciks` (None = all)."""
    want = None if ciks is None else {f"CIK{c}.json" for c in ciks}
    batch: list[pl.DataFrame] = []
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if want is not None and info.filename not in want:
                continue
            df = parse_member(json.loads(z.read(info)), min_filed)
            if df.height:
                batch.append(df)
            if len(batch) >= 500:
                yield pl.concat(batch)
                batch = []
    if batch:
        yield pl.concat(batch)


# ---- 2. availability + versions ---------------------------------------------------------------


def accession_availability(
    accns: pl.Series,
    filings: pl.DataFrame,
    verified: pl.DataFrame | None,
    sessions: pl.Series,
    timing: TimingConfig,
) -> pl.DataFrame:
    """`accn, acceptance_et, ts_basis, available_session` per accession present in `filings`
    (`_FILING_COLS` rows of `filing_events.load_filings`), with the D-056 rules."""
    from trdl.edgar.filing_events import delayed_available_sessions, resolve_acceptance

    f = filings.filter(pl.col("accession").is_in(accns.unique().implode()))
    if f.height == 0:
        return pl.DataFrame(schema=AVAIL_SCHEMA)
    f = resolve_acceptance(f, verified)
    f = (
        f.sort("accession", "filing_date")
        .group_by("accession", maintain_order=True)
        .agg(
            pl.col("acceptance_utc").first(),
            pl.col("ts_basis").first(),
            pl.col("ts_verified").first(),
            pl.col("filing_date").min(),
        )  # fmt: skip
    )
    avail = delayed_available_sessions(
        f["acceptance_utc"], f["ts_basis"], f["ts_verified"], f["filing_date"], sessions,
        timing.buffer_min,
    )  # fmt: skip
    return f.select(
        pl.col("accession").alias("accn"),
        pl.col("acceptance_utc").dt.convert_time_zone("America/New_York").alias("acceptance_et"),
        "ts_basis",
        avail.alias("available_session"),
    )


def first_session_after(dates: pl.Series, sessions: pl.Series) -> pl.Series:
    """First session strictly after each date (filing_date_only rule); null after the last."""
    days = sessions.cast(pl.Date).cast(pl.Int32)
    idx = days.search_sorted(dates.cast(pl.Date).cast(pl.Int32), "right")
    n = sessions.len()
    return pl.Series(
        "available_session",
        [sessions[i] if i < n else None for i in idx.to_list()],
        dtype=pl.Date,
    )


def select_versions(raw: pl.DataFrame) -> pl.DataFrame:
    """One row per (cik, key, start, end, accn): the highest-priority concept the filing
    reports for that period; `dei` share counts summed over the filing's values for one date
    (one value per share class), other duplicates → the smallest value (deterministic)."""
    best = raw.group_by("cik", "key", "start", "end", "accn").agg(pl.col("prio").min())
    r = raw.join(
        best, on=["cik", "key", "start", "end", "accn", "prio"], how="semi", nulls_equal=True
    )
    summed = pl.col("concept").is_in([f"{t}:{g}" for t, g in SUMMED_TAGS])
    return (
        r.group_by("cik", "key", "start", "end", "accn", "prio", "concept")
        .agg(
            pl.when(summed.first())
            .then(pl.col("value").sum())
            .otherwise(pl.col("value").min())
            .alias("value"),
            pl.col("fy").min(),
            pl.col("fp").min(),
            pl.col("form").min(),
            pl.col("filed").min(),
        )  # fmt: skip
        .drop("prio")
    )


def derive_facts(facts: pl.DataFrame) -> pl.DataFrame:
    """`facts` (`select_versions` output) plus `gross_profit_full` rows: per (cik, start, end,
    accn) the filing's `GrossProfit`, else its `revenue − cost_of_revenue` for the same
    period (both from that accession), else nothing. Mixed accessions never combine."""
    k = ["cik", "start", "end", "accn"]
    meta = ["fy", "fp", "form", "filed"]
    gp = facts.filter(pl.col("key") == "gross_profit").select(
        *k, pl.lit("gross_profit_full").alias("key"), "concept", "value", *meta
    )
    rev = facts.filter(pl.col("key") == "revenue").select(*k, pl.col("value").alias("_r"), *meta)
    cor = facts.filter(pl.col("key") == "cost_of_revenue").select(*k, pl.col("value").alias("_c"))
    diff = (
        rev.join(cor, on=k, how="inner", nulls_equal=True)
        .join(gp.select(k), on=k, how="anti", nulls_equal=True)
        .select(
            *k, pl.lit("gross_profit_full").alias("key"),
            pl.lit("derived:revenue-cost_of_revenue").alias("concept"),
            (pl.col("_r") - pl.col("_c")).alias("value"), *meta,
        )
    )  # fmt: skip
    extra = pl.concat([gp, diff]).select(facts.columns).cast(facts.schema)  # type: ignore[arg-type]
    return pl.concat([facts, extra])


def attach_availability(
    facts: pl.DataFrame, acc: pl.DataFrame, sessions: pl.Series
) -> pl.DataFrame:
    """Join `accession_availability`; accessions not in the index → `filing_date_only` on
    the fact's `filed` date. Facts without a session (after the last) are dropped."""
    out = facts.join(acc, on="accn", how="left")
    miss = out["available_session"].is_null() & out["ts_basis"].is_null()
    fallback = first_session_after(out["filed"], sessions)
    out = out.with_columns(
        pl.when(pl.Series(miss)).then(fallback).otherwise(pl.col("available_session"))
        .alias("available_session"),
        pl.when(pl.Series(miss)).then(pl.lit("filing_date_only")).otherwise(pl.col("ts_basis"))
        .alias("ts_basis"),
    )  # fmt: skip
    out = out.filter(pl.col("available_session").is_not_null())
    first = (
        out.sort("available_session", "acceptance_et", "accn", nulls_last=False)
        .group_by("cik", "key", "start", "end", maintain_order=True)
        .agg(pl.col("accn").first().alias("_first"))
    )
    return (
        out.join(first, on=["cik", "key", "start", "end"], how="left", nulls_equal=True)
        .with_columns((pl.col("accn") == pl.col("_first")).alias("first_reported"))
        .drop("_first")
        .sort(  # total order (one row per cik, key, start, end, accn): `pit_values` and the
            # YTD-difference quarters depend on row order, so ties must not exist (D-047)
            "cik",
            "key",
            "available_session",
            "acceptance_et",
            "accn",
            "end",
            "start",
            nulls_last=False,
            maintain_order=True,
        )  # fmt: skip
    )


# ---- 3. point-in-time values ------------------------------------------------------------------

Period = tuple[dt.date | None, dt.date]
Valued = dict[tuple[str, int], tuple[float | None, dt.date | None]]


def _near(ends: Iterable[dt.date], target: dt.date, tol: int) -> dt.date | None:
    best: tuple[int, dt.date] | None = None
    for e in ends:
        d = abs((e - target).days)
        if d <= tol and (best is None or (d, e) < best):
            best = (d, e)
    return None if best is None else best[1]


def _years_back(d: dt.date, k: int) -> dt.date:
    try:
        return d.replace(year=d.year - k)
    except ValueError:  # Feb 29
        return d.replace(year=d.year - k, day=28)


def quarters_and_years(
    periods: Mapping[Period, float], derive: bool = True
) -> tuple[dict[dt.date, tuple[dt.date, float]], dict[dt.date, float]]:
    """(`{quarter_end: (quarter_start, value)}`, `{fy_end: value}`) from duration periods;
    direct quarters win over YTD-difference ones. `derive=False` (per-share concepts): direct
    80–100-day quarters only, never a YTD difference."""
    q: dict[dt.date, tuple[dt.date, float]] = {}
    fy: dict[dt.date, float] = {}
    by_start: dict[dt.date, list[tuple[dt.date, float]]] = {}
    for (s, e), v in periods.items():
        if s is None:
            continue
        n = (e - s).days + 1
        if Q_DAYS[0] <= n <= Q_DAYS[1]:
            q[e] = (s, v)
        elif FY_DAYS[0] <= n <= FY_DAYS[1]:
            fy[e] = v
        by_start.setdefault(s, []).append((e, v))
    if not derive:
        return q, fy
    for lst in by_start.values():
        lst.sort()
        for (e1, v1), (e2, v2) in zip(lst, lst[1:], strict=False):
            if Q_DAYS[0] <= (e2 - e1).days <= Q_DAYS[1] and e2 not in q:
                q[e2] = (e1 + dt.timedelta(days=1), v2 - v1)
    return q, fy


def _ttm_chain(
    e: dt.date, q: Mapping[dt.date, tuple[dt.date, float]], fy: Mapping[dt.date, float]
) -> list[dt.date] | None:
    """Quarter ends whose sum is the TTM ending at `e` (newest first), `[]` when `e` is a
    fiscal-year end (the FY value is used), None when the chain is incomplete."""
    if e in fy:
        return []
    out: list[dt.date] = []
    end = e
    for _ in range(4):
        if end not in q:
            return None
        out.append(end)
        s, _v = q[end]
        prev = _near(q.keys(), s - dt.timedelta(days=1), CHAIN_TOL_DAYS)
        if prev is None and _ < 3:
            return None
        end = prev  # type: ignore[assignment]
    return out


def _ttm_at(e: dt.date, q: Mapping[dt.date, tuple[dt.date, float]], fy: Mapping[dt.date, float]):
    chain = _ttm_chain(e, q, fy)
    if chain is None:
        return None
    if not chain:
        return fy[e]
    total = 0.0
    for end in chain:
        total += q[end][1]
    return total


def _basis_end(
    q: Mapping[dt.date, Any], fy: Mapping[dt.date, Any], basis: str, k: int
) -> tuple[dt.date | None, dt.date | None]:
    """(period end used for `basis`/`years_ago = k`, anchor = latest end of the basis)."""
    latest_q = max(q) if q else None
    latest_fy = max(fy) if fy else None
    if basis == "q":
        ends, anchor = q.keys(), latest_q
    elif basis == "fy":
        ends, anchor = fy.keys(), latest_fy
    else:
        ends = set(q) | set(fy)
        anchor = max((d for d in (latest_q, latest_fy) if d is not None), default=None)
    if anchor is None:
        return None, None
    e = anchor if k == 0 else _near(ends, _years_back(anchor, k), AGO_TOL_DAYS)
    return e, anchor


def flow_values(periods: Mapping[Period, float], derive: bool = True) -> Valued:
    """`{(basis, years_ago): (value, period_end)}` for one flow concept's known periods
    (`derive=False`: per-share rules, direct quarters only)."""
    q, fy = quarters_and_years(periods, derive)
    out: Valued = {}
    for k in YEARS_AGO:
        for basis in ("q", "fy", "ttm"):
            e, anchor = _basis_end(q, fy, basis, k)
            if e is None:
                out[(basis, k)] = (None, anchor)
                continue
            v = q[e][1] if basis == "q" else fy[e] if basis == "fy" else _ttm_at(e, q, fy)
            out[(basis, k)] = (v, anchor)
    return out


Parts = dict[tuple[str, int], tuple[tuple[float, dt.date], ...] | None]


def per_share_parts(periods: Mapping[Period, float], src: Mapping[Period, dt.date]) -> Parts:
    """`{(basis, years_ago): ((value, source_session), …) | None}` of one per-share concept:
    the facts whose sum is `flow_values(periods, derive=False)[(basis, years_ago)]` (same
    order, so the sum is bit-identical), each with the `available_session` of the filing that
    supplied it (`src`). `q`/`fy` and a fiscal-year `ttm` have one part; a quarter-sum `ttm`
    has four, possibly from different filings (D-079)."""
    q: dict[dt.date, tuple[dt.date, float]] = {}
    fy: dict[dt.date, float] = {}
    qs: dict[dt.date, dt.date] = {}
    fys: dict[dt.date, dt.date] = {}
    for (s, e), v in periods.items():  # mirrors `quarters_and_years(derive=False)`
        if s is None:
            continue
        n = (e - s).days + 1
        if Q_DAYS[0] <= n <= Q_DAYS[1]:
            q[e], qs[e] = (s, v), src[(s, e)]
        elif FY_DAYS[0] <= n <= FY_DAYS[1]:
            fy[e], fys[e] = v, src[(s, e)]
    out: Parts = {}
    for k in YEARS_AGO:
        for basis in ("q", "fy", "ttm"):
            e, _anchor = _basis_end(q, fy, basis, k)
            if e is None:
                out[(basis, k)] = None
            elif basis == "q":
                out[(basis, k)] = ((q[e][1], qs[e]),)
            elif basis == "fy":
                out[(basis, k)] = ((fy[e], fys[e]),)
            else:
                chain = _ttm_chain(e, q, fy)
                out[(basis, k)] = (
                    None if chain is None
                    else ((fy[e], fys[e]),) if not chain
                    else tuple((q[x][1], qs[x]) for x in chain)
                )  # fmt: skip
    return out


def instant_values(points: Mapping[dt.date, float]) -> Valued:
    if not points:
        return {("instant", k): (None, None) for k in YEARS_AGO}
    e0 = max(points)
    out = {}
    for k in YEARS_AGO:
        e = e0 if k == 0 else _near(points.keys(), _years_back(e0, k), AGO_TOL_DAYS)
        out[("instant", k)] = (None if e is None else points[e], e0)
    return out


def _key_values(key: str, state: Mapping[Any, float]) -> Valued:
    kind = BY_KEY[key].kind
    if kind == "instant":
        return instant_values(state)  # type: ignore[arg-type]
    return flow_values(state, derive=kind == "flow")  # type: ignore[arg-type]


def pit_values(facts: pl.DataFrame) -> pl.DataFrame:
    """`xbrl_values` rows from `attach_availability` output. Within one (cik, session) the
    rows are applied in the input order (key, acceptance, accession), so a later filing's
    version of a period wins. The M4 keys (`LEGACY_KEYS`, + `accruals`) and the M7 keys are
    folded in two independent passes (M4 rows stay byte-identical); output order is
    (cik, available_session, key, basis, years_ago)."""
    legacy = pl.col("key").is_in(sorted(LEGACY_KEYS))
    parts = [
        _pit_pass(facts.filter(legacy), DERIVED_FLOW),
        _pit_pass(facts.filter(~legacy), {}),
    ]
    out = pl.concat(parts)
    return out.sort("cik", "available_session", "key", "basis", "years_ago", maintain_order=True)


def _pit_pass(facts: pl.DataFrame, derived: Mapping[str, tuple[str, str]]) -> pl.DataFrame:
    """One pass of `pit_values` over the given facts. Pure Python over the rows."""
    cols: dict[str, list[Any]] = {k: [] for k in VALUES_SCHEMA}
    f = facts.select("cik", "available_session", "key", "start", "end", "value", "accn").sort(
        "cik", "available_session", maintain_order=True
    )
    rows = f.iter_rows()
    for cik, by_cik in itertools.groupby(rows, key=lambda r: r[0]):
        state: dict[str, dict[Any, float]] = {}
        last: dict[tuple[str, str, int], tuple[float | None, dt.date | None]] = {}
        for sess, day in itertools.groupby(by_cik, key=lambda r: r[1]):
            touched: set[str] = set()
            accn = ""
            for _, _, key, s, e, v, a in day:
                dur = BY_KEY[key].kind in DURATION_KINDS
                state.setdefault(key, {})[(s, e) if dur else e] = v
                touched.add(key)
                accn = a  # last filing applied this session (informational)
            current: dict[str, Valued] = {}
            for key in sorted(touched):
                current[key] = _key_values(key, state[key])
            for dkey, (a, b) in derived.items():
                if a in touched or b in touched:
                    va = current.get(a) or flow_values(state.get(a, {}))
                    vb = current.get(b) or flow_values(state.get(b, {}))
                    cur: Valued = {}
                    for bk in va:
                        (x, ex), (y, ey) = va[bk], vb[bk]
                        both = x is not None and y is not None and ex == ey
                        cur[bk] = (x - y if both else None, ex if ex == ey else None)  # type: ignore[operator]
                    current[dkey] = cur
            for key in sorted(current):
                for (basis, k), (v, pe) in sorted(current[key].items()):
                    if last.get((key, basis, k)) == (v, pe):
                        continue
                    last[(key, basis, k)] = (v, pe)
                    for name, x in (("cik", cik), ("key", key), ("basis", basis), ("years_ago", k),
                                    ("available_session", sess), ("value", v), ("period_end", pe),
                                    ("accn", accn)):  # fmt: skip
                        cols[name].append(x)
    return pl.DataFrame(cols, schema=VALUES_SCHEMA)


PARTS_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.String(), "key": pl.String(), "basis": pl.String(), "years_ago": pl.Int8(),
    "available_session": pl.Date(), "part_values": pl.List(pl.Float64()),
    "part_sessions": pl.List(pl.Date()),
}  # fmt: skip


def pit_parts(facts: pl.DataFrame) -> pl.DataFrame:
    """Per-share (`kind == "per_share"`) companion of `pit_values` (D-079):
    for every (cik, key, basis, years_ago) a row at each `available_session` where the
    supplying facts of the as-of value change, `part_values` / `part_sessions` = the facts
    summed into the value (`per_share_parts`) and the session of the filing each came from
    (null lists when the value is null). Same replay order as `pit_values`, so at every t the
    parts sum to the `xbrl_values` value. Built from `xbrl_facts` rows (`attach_availability`
    output); only facts with `available_session ≤` a row's session enter it."""
    cols: dict[str, list[Any]] = {k: [] for k in PARTS_SCHEMA}
    keys = sorted(k for k, c in BY_KEY.items() if c.kind == "per_share")
    f = (
        facts.filter(pl.col("key").is_in(keys))
        .select("cik", "available_session", "key", "start", "end", "value")
        .sort("cik", "available_session", maintain_order=True)
    )
    for cik, by_cik in itertools.groupby(f.iter_rows(), key=lambda r: r[0]):
        state: dict[str, dict[Period, float]] = {}
        src: dict[str, dict[Period, dt.date]] = {}
        last: dict[tuple[str, str, int], Any] = {}
        for sess, day in itertools.groupby(by_cik, key=lambda r: r[1]):
            touched: set[str] = set()
            for _, _, key, s, e, v in day:
                state.setdefault(key, {})[(s, e)] = v
                src.setdefault(key, {})[(s, e)] = sess
                touched.add(key)
            for key in sorted(touched):
                for (basis, k), parts in sorted(per_share_parts(state[key], src[key]).items()):
                    if last.get((key, basis, k), ()) == parts:
                        continue
                    last[(key, basis, k)] = parts
                    pv = None if parts is None else [x for x, _ in parts]
                    ps = None if parts is None else [d for _, d in parts]
                    for name, x in (("cik", cik), ("key", key), ("basis", basis),
                                    ("years_ago", k), ("available_session", sess),
                                    ("part_values", pv), ("part_sessions", ps)):  # fmt: skip
                        cols[name].append(x)
    return pl.DataFrame(cols, schema=PARTS_SCHEMA)


# ---- 4. reader (provider side) ----------------------------------------------------------------


def lookup_values(
    values: pl.DataFrame,
    keys: pl.DataFrame,
    cik_of: pl.DataFrame,
    key: str,
    basis: str,
    years_ago: int,
    max_age_days: int = MAX_AGE_DAYS,
) -> pl.Series:
    """As-of value per key row (`sid, session`), aligned to `keys`. `cik_of` = keys rows with
    their point-in-time `cik` (`_row, cik`; unmapped rows absent ⇒ null). A value needs
    `available_session ≤ session` (backward as-of) and a period end at most `max_age_days`
    before the session."""
    k = keys.select("session").with_row_index("_row").join(cik_of, on="_row", how="left")
    v = values.filter(
        (pl.col("key") == key) & (pl.col("basis") == basis) & (pl.col("years_ago") == years_ago)
    ).select("cik", "available_session", "value", "period_end")
    mapped = k.filter(pl.col("cik").is_not_null()).sort("session")
    j = mapped.join_asof(
        v.sort("available_session"), left_on="session", right_on="available_session",
        by="cik", strategy="backward", check_sortedness=False,
    )  # fmt: skip
    stale = (pl.col("session") - pl.col("period_end")).dt.total_days() > max_age_days
    j = j.select("_row", pl.when(stale).then(None).otherwise(pl.col("value")).alias("v"))
    out = k.select("_row").join(j, on="_row", how="left").sort("_row")
    return out["v"].cast(pl.Float64).rename(key)


def _counts(df: pl.DataFrame, col: str) -> dict[str, int]:
    return {str(k): int(v) for k, v in sorted(df.group_by(col).len().rows(), key=str)}


# ---- 5. driver --------------------------------------------------------------------------------


def build_xbrl(
    settings: Settings,
    *,
    timing: TimingConfig | None = None,
    zip_path: Path | None = None,
) -> dict[str, Any]:
    """Build `xbrl_facts.parquet`, `xbrl_values.parquet` and `reports/edgar/xbrl.json`,
    register them in the manifest. Idempotent (byte-identical outputs on the same inputs)."""
    from trdl.edgar.filing_events import load_filings, verified_path
    from trdl.edgar.submissions import availability_calendar

    timing = timing or TimingConfig()
    paths = DataPaths.from_settings(settings)
    zp = zip_path or find_companyfacts(paths)
    if zp is None:
        raise FileNotFoundError(
            "companyfacts.zip missing (run `trdl edgar sync --what companyfacts`)"
        )
    cik_sid = pl.read_parquet(paths.edgar / "cik_sid.parquet", columns=["cik"])
    ciks = sorted(set(cik_sid["cik"].to_list()))
    parts = [*read_companyfacts(zp, ciks)] if ciks else []
    raw = pl.concat(parts) if parts else pl.DataFrame(schema=RAW_SCHEMA)
    n_raw = raw.height
    facts = derive_facts(select_versions(raw))
    del raw
    data_sessions = pl.read_parquet(paths.calendar, columns=["session"])["session"].to_list()
    sessions = availability_calendar(data_sessions, MIN_FILED)
    filings = (
        load_filings(paths).filter(pl.col("cik").is_in(facts["cik"].unique().implode())).collect()
    )
    vp = verified_path(paths)
    verified = pl.read_parquet(vp) if vp.is_file() else None
    acc = accession_availability(facts["accn"], filings, verified, sessions, timing)
    del filings
    facts = attach_availability(facts, acc, sessions)
    values = pit_values(facts)
    out: dict[str, str] = {}
    for p, df in ((facts_path(paths), facts), (values_path(paths), values)):
        data = parquet_bytes(df)
        if not (p.is_file() and p.read_bytes() == data):
            atomic_write_bytes(p, data, settings)
        out[p.relative_to(paths.parquet).as_posix()] = sha256_bytes(data)
    report = {
        "source": zp.name,
        "timing": timing.to_dict(),
        "ciks_requested": len(ciks),
        "ciks_with_facts": facts["cik"].n_unique(),
        "raw_facts": n_raw,
        "facts": facts.height,
        "values_rows": values.height,
        "ts_basis": _counts(facts, "ts_basis"),
        "by_key": _counts(facts, "key"),
        "concepts": [
            {"key": c.key, "kind": c.kind, "tags": [f"{t}:{g}" for t, g in c.tags]}
            for c in CONCEPTS
        ],  # fmt: skip
    }
    doc = (json.dumps(report, indent=1, sort_keys=True) + "\n").encode()
    rp = report_path(paths)
    if not (rp.is_file() and rp.read_bytes() == doc):
        atomic_write_bytes(rp, doc, settings)
    from trdl.edgar.coverage import iso_data_end

    info = {"timing": timing.to_dict(), "data_end": iso_data_end(values)}  # D-069 M-3
    update_manifest(paths, settings, out, builder="edgar_xbrl", build_info=info)
    return report


__all__ = [
    "BALANCE_CONCEPTS",
    "LEGACY_KEYS",
    "PER_SHARE_CONCEPTS",
    "COMPANYFACTS_URL",
    "CONCEPTS",
    "FLOW_BASES",
    "FUNDAMENTAL_CONCEPTS",
    "accession_availability",
    "attach_availability",
    "build_xbrl",
    "derive_facts",
    "find_companyfacts",
    "flow_values",
    "instant_values",
    "lookup_values",
    "parse_member",
    "per_share_parts",
    "pit_parts",
    "pit_values",
    "quarters_and_years",
    "read_companyfacts",
    "select_versions",
]
