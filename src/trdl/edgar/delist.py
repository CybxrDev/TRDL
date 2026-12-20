"""Delisting classification from structured filings (M4 spec §6.4; D-011,
D-019d, D-046).

`classify(candidates, filings)` decides, per delisted sid, `cash_buyout | stock_merger |
failure` (or not written => `unknown`) from the issuer CIK's filings in the window
`[last_bar - 180 d, last_bar + 30 d]` (filing dates, calendar days). `build_delist_classes`
writes `edgar/delist_classes.parquet` (registered in `_manifest.json`, so it enters the data
snapshot hash) and `data/reports/edgar/delist.json`.

Rules (structured metadata only: form type, 8-K item numbers, filing date; data rule 6):

- R1 `cash_buyout`: a tender (`SC TO-T`/`SC 14D9`) AND completion.
- R2 `stock_merger` (consideration type unknown): a merger proxy/communication
  (`DEFM14A`/`PREM14A`/`425`) AND (completion, or a `15-12B/G`/`15-15D` filed in
  `[last_bar, last_bar + 30 d]`).
- R3 `failure`: 8-K item `1.03` (bankruptcy), no R1/R2 match.
- R4 `failure`: 8-K item `3.01` AND (`25`/`25-NSE` or `15-12B/G`/`15-15D`), no R1/R2/R5
  match, last raw close < $1.
- R5 merger completion signature (delisting classifier follow-up, D-074): an 8-K within ±30 d of
  the last
  bar with item `5.01` (change in control) or items `2.01`+`3.01`, without `5.06` (shell
  status change = reverse merger), AND a `25`/`25-NSE`/`15-*` filed in
  `[last_bar - 30 d, last_bar + 30 d]`, last raw close ≥ $1. Class `cash_buyout` if a tender
  form exists in the long deal window `[last_bar - 730 d, last_bar + 30 d]` (deals with long
  regulatory reviews file their proxy/tender 1–2 years before closing), else `stock_merger`
  (consideration unknown; both haircut 0).
- R6 `cash_buyout` (blank-check trust redemption): the CIK's SIC (point-in-time
  `sic_history`, else `companies.sic`) is 6770, a `15-12B/G`/`15-15D` deregistration within
  ±30 d of the last bar (an exchange-forced delisting of a SPAC that keeps its trust and
  trades OTC files no `15`), no 8-K `2.01`/`5.01` and no `S-4`/`F-4` in the window (no
  de-SPAC), last raw close ≥ $5. A liquidating SPAC pays the trust value, which its shares
  trade at.

completion = 8-K item `2.01`/`5.01`/`3.03`, or `25-NSE`/`25`. R1 wins over R2 (both haircut
0); R1/R2 win over R5/R6. Not written (=> `unknown`): no CIK; no evidence; a merger rule
together with `1.03` (conflict); an unambiguous D-032 successor link (the position continues
under the successor — exactly the engine's rule: one non-ambiguous successor; an ambiguous
link does not continue the position, so the sid is classified like any other delisting); and
for R1/R2/R5/R6, another event-type sid of the same CIK (whose name matches the CIK) that keeps
trading past `last_bar + 30 d` (the company did not disappear: class collapse, re-listing).
Bankruptcy (R3) ignores that guard (old equity is cancelled even when new shares list under
the same CIK).

CIK check (delisting classifier follow-up, D-074). The vendor's point-in-time CIK is wrong for some
delisted names (a dead ticker mapped to a live company's CIK: SNI → Energy Focus, LVLT →
Expeditors, ALXN → Vanda, STMP → Renaissance Technologies, YHOO → FieldPoint). Before
classifying, each candidate's CIKs are checked against the SEC registrant names (current +
former, `companies.parquet`) and the CIK's filing activity:
- `ok`: a vendor CIK whose SEC names match the sid's name (normalised, legal suffixes and
  share-class descriptors dropped; equal or prefix) and that filed something in
  `[last_bar - 180 d, last_bar + 30 d]` is kept (the others are dropped);
- `resolved`: otherwise, the unique CIK whose SEC name equals the sid's name exactly
  (normalised) and that filed in that window replaces them (`cik_basis = name`);
- `inactive`: name matches but no filing in the window and no unique replacement: kept;
- `mismatch`: the vendor CIKs have SEC names and none matches, no replacement: dropped
  (unknown `cik_mismatch` — a wrong CIK's filings are never used as evidence);
- `unchecked`: no sid name or no SEC names for the CIK: kept as before.
Names are hindsight reference data; they only pick whose filings value a payout (D-064).
`cik_sid` (used by signals) is not changed here.

Invariants
- The class is used only for the exit price of a position already held when its bars stop
  (never for signals). Filings up to 30 days after the last bar are allowed: a holder learns
  the merger consideration / bankruptcy outcome at that time (same argument as D-038b).
  Filings dated after `last_bar + 30 d` are never read for that sid.
- Subject-company forms (`SC TO-T`, `SC 14D9`, `425`, `25-NSE`; filing-events `SUBJECT_FORMS`) count
  only from the listing that carries an SEC `file_number` (the subject's listing), so a bidder's
  own sid never picks up a tender it launched.
- Issuer CIKs = the sid's point-in-time `cik_sid` CIKs on intervals overlapping
  `[last_bar - 180 d, last_bar]` (fallback `securities.cik`, flagged `cik_basis=static`).
- `Store.delisting_classes()` merges this table UNDER the hand-curated
  `reference_manual/delisting_classifications.csv` (manual wins; conflicts are reported).
- Deterministic: rows sorted by sid; same inputs => byte-identical file.
"""

from __future__ import annotations

import bisect
import datetime as dt
import difflib
import json
import logging
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, update_manifest
from trdl.edgar.cikmap import DEFAULT_EVENT_TYPES
from trdl.edgar.filing_events import SUBJECT_FORMS, form_base_expr, load_filings
from trdl.hashing import sha256_bytes

log = logging.getLogger(__name__)

WINDOW_BEFORE_DAYS = 180
WINDOW_AFTER_DAYS = 30
NEAR_DAYS = 30  # completion within +-30 d of the last bar => confidence "high"
DEAL_LOOKBACK_DAYS = 730  # R5: tender/proxy of a long-review deal (class label only)
PENNY = 1.0
SPAC_MIN_CLOSE = 5.0
BLANK_CHECK_SIC = "6770"

TENDER_FORMS = frozenset({"SC TO-T", "SC 14D9"})
PROXY_FORMS = frozenset({"DEFM14A", "PREM14A", "425"})
DELIST_FORMS = frozenset({"25", "25-NSE"})
DEREG_FORMS = frozenset({"15-12B", "15-12G", "15-15D"})
COMPLETION_ITEMS = frozenset({"2.01", "5.01", "3.03"})
ITEMS_OF_INTEREST = frozenset({"1.03", "2.01", "3.01", "3.03", "5.01", "5.06"})
MERGER_REG_FORMS = frozenset({"S-4", "F-4"})  # securities registered for a business combination
FORMS_OF_INTEREST = (
    TENDER_FORMS | PROXY_FORMS | DELIST_FORMS | DEREG_FORMS | MERGER_REG_FORMS | {"8-K"}
)
CLASSES = ("cash_buyout", "stock_merger", "failure")

EVIDENCE = pl.Struct(
    {"accession": pl.String(), "form": pl.String(), "filing_date": pl.Date(),
     "items": pl.List(pl.String())}
)  # fmt: skip
CLASSES_SCHEMA: dict[str, pl.DataType] = {
    "sid": pl.String(),
    "class": pl.String(),
    "rule_id": pl.String(),
    "confidence": pl.String(),  # high | medium
    "last_bar": pl.Date(),
    "ciks": pl.List(pl.String()),
    "evidence": pl.List(EVIDENCE),
}
CANDIDATE_SCHEMA: dict[str, pl.DataType] = {
    "sid": pl.String(),
    "type": pl.String(),
    "last_bar": pl.Date(),
    "delisted_date": pl.Date(),
    "basis": pl.String(),  # delisted_date | stale
    "ciks": pl.List(pl.String()),
    "cik_basis": pl.String(),  # cik_sid | static | name | none
    "successor": pl.Boolean(),
    "cik_continues": pl.Boolean(),
    "last_close": pl.Float64(),
    "cik_check": pl.String(),  # see `check_ciks`; null = not checked
    "blank_check": pl.Boolean(),  # SIC 6770 at the last bar (R6)
}


def classes_path(paths: DataPaths) -> Path:
    return paths.edgar / "delist_classes.parquet"


def report_path(paths: DataPaths) -> Path:
    return paths.data_dir / "reports" / "edgar" / "delist.json"


# ---- candidates ------------------------------------------------------------------------------


def candidates(
    securities: pl.DataFrame,
    cik_sid: pl.DataFrame,
    successors: pl.DataFrame,
    last_session: dt.date,
    event_types: Iterable[str] = DEFAULT_EVENT_TYPES,
) -> pl.DataFrame:
    """Delisted sids of `event_types`: `delisted_date` set, or bars stop before `last_session`
    (the engine's stale rule). `last_close` is left null (see `attach_last_close`)."""
    types = sorted(set(event_types))
    sec = securities.filter(
        pl.col("type").is_in(types)
        & (pl.col("delisted_date").is_not_null() | (pl.col("last_bar") < last_session))
    ).select(
        "sid", "type", "last_bar", "delisted_date", pl.col("cik").alias("static_cik"),
        basis=pl.when(pl.col("delisted_date").is_not_null())
        .then(pl.lit("delisted_date")).otherwise(pl.lit("stale")),
    )  # fmt: skip
    lo = pl.col("last_bar") - pl.duration(days=WINDOW_BEFORE_DAYS)
    iv = (
        sec.select("sid", "last_bar")
        .join(cik_sid.select("sid", "cik", "start", "end"), on="sid")
        .filter(
            (pl.col("start").is_null() | (pl.col("start") <= pl.col("last_bar")))
            & (pl.col("end").is_null() | (pl.col("end") >= lo))
        )
        .group_by("sid")
        .agg(pl.col("cik").unique().sort().alias("pit_ciks"))
    )
    succ = unambiguous_successors(successors)
    # another event-type sid of the same CIK still mapped well after this sid's last bar
    ev = cik_sid.filter(pl.col("type").is_in(types)).select("cik", "sid", "end")
    out = sec.join(iv, on="sid", how="left").with_columns(
        ciks=pl.when(pl.col("pit_ciks").is_not_null())
        .then(pl.col("pit_ciks"))
        .when(pl.col("static_cik").is_not_null())
        .then(pl.concat_list(pl.col("static_cik")))
        .otherwise(pl.lit([], dtype=pl.List(pl.String()))),
        cik_basis=pl.when(pl.col("pit_ciks").is_not_null())
        .then(pl.lit("cik_sid"))
        .when(pl.col("static_cik").is_not_null())
        .then(pl.lit("static"))
        .otherwise(pl.lit("none")),
        successor=pl.col("sid").is_in(sorted(succ)),
    )
    cont = (
        out.select("sid", "last_bar", "ciks")
        .explode("ciks")
        .rename({"ciks": "cik"})
        .join(ev.rename({"sid": "other"}), on="cik")
        .filter(
            (pl.col("other") != pl.col("sid"))
            & (pl.col("end") > pl.col("last_bar") + pl.duration(days=WINDOW_AFTER_DAYS))
        )
        .select("sid")
        .unique()
    )
    return (
        out.with_columns(
            cik_continues=pl.col("sid").is_in(cont["sid"].implode()),
            last_close=pl.lit(None, dtype=pl.Float64()),
            cik_check=pl.lit(None, dtype=pl.String()),
            blank_check=pl.lit(False),
        )
        .select(list(CANDIDATE_SCHEMA))
        .cast(CANDIDATE_SCHEMA)  # type: ignore[arg-type]
        .sort("sid")
    )


def unambiguous_successors(successors: pl.DataFrame) -> set[str]:
    """Sids the engine continues under a successor (D-032): exactly one link, not flagged
    `ambiguous` (same filter as `engine.successor_map`)."""
    if not successors.height:
        return set()
    ok = successors
    if "ambiguous" in ok.columns:
        ok = ok.filter(~pl.col("ambiguous").fill_null(True))
    ok = ok.filter(pl.len().over("sid") == 1)
    return set(ok["sid"].to_list())


def last_raw_closes(paths: DataPaths, keys: pl.DataFrame, ticker_map: pl.DataFrame) -> pl.DataFrame:
    """`sid, last_bar, last_close`: raw close on each sid's `last_bar` from `bars_raw`, sids
    mapped point-in-time via `ticker_map`; ambiguous (duplicate) bars give null.

    Accepted holdout-read exception (D-064): reads `bars_raw` directly,
    outside `Store._guard`, including holdout years, only to classify delistings. Never reuse
    it for signals."""
    tm = ticker_map.select("ticker", "sid", "start", "end").sort("ticker", "start")
    out = []
    for (y,), k in keys.group_by(pl.col("last_bar").dt.year()):
        f = paths.bars_raw_year(int(y))
        if not f.is_file():
            continue
        days = k["last_bar"].unique().implode()
        bars = (
            pl.scan_parquet(f)
            .filter(pl.col("session").is_in(days))
            .select("session", "ticker", "close")
            .collect()
            .sort("ticker", "session")
            .join_asof(tm, left_on="session", right_on="start", by="ticker",
                       strategy="backward", check_sortedness=False)
            .filter(pl.col("sid").is_not_null() & (pl.col("session") <= pl.col("end")))
            .filter(~pl.struct("sid", "session").is_duplicated())
        )  # fmt: skip
        out.append(
            k.select("sid", "last_bar").join(
                bars.select(
                    "sid", pl.col("session").alias("last_bar"), pl.col("close").alias("last_close")
                ),
                on=["sid", "last_bar"],
                how="inner",
            )  # fmt: skip
        )
    if not out:
        return pl.DataFrame(
            schema={"sid": pl.String, "last_bar": pl.Date, "last_close": pl.Float64}
        )
    return pl.concat(out).cast({"last_close": pl.Float64})


def attach_last_close(cands: pl.DataFrame, closes: pl.DataFrame) -> pl.DataFrame:
    return (
        cands.drop("last_close")
        .join(closes.select("sid", "last_bar", "last_close"), on=["sid", "last_bar"], how="left")
        .select(list(CANDIDATE_SCHEMA))
    )


# ---- CIK check (names + activity) -------------------------------------------------------------

_LEGAL = frozenset({
    "inc", "incorporated", "corp", "corporation", "co", "company", "cos", "companies", "ltd",
    "limited", "plc", "lp", "llc", "lc", "sa", "nv", "ag", "se", "the", "new", "de", "md",
    "del", "and", "of", "sab", "cv",
})  # fmt: skip
_DESCRIPTOR = frozenset({
    "common", "class", "ordinary", "depositary", "depository", "shares", "share", "stock",
    "units", "unit", "ads", "adr", "sponsored", "series", "cl", "com", "sub", "voting",
    "pred", "ex", "when", "issued",
})  # fmt: skip
_CANON = {
    "hldgs": "holdings", "hldg": "holdings", "hld": "holdings", "holding": "holdings",
    "intl": "international", "internatl": "international", "int": "international",
    "mgmt": "management", "mgt": "management", "natl": "national", "bncp": "bancorp",
    "ptr": "partners", "ptrs": "partners", "partrs": "partners", "ptnrs": "partners",
    "parters": "partners", "engy": "energy", "ins": "insurance", "grp": "group",
    "tr": "trust", "trst": "trust", "fd": "fund", "fnd": "fund", "svcs": "services",
    "bros": "brothers", "tech": "technologies", "technology": "technologies",
    "acquisiton": "acquisition", "acquistion": "acquisition", "aquisition": "acquisition",
    "fin": "financial", "finl": "financial", "pharma": "pharmaceuticals",
}  # fmt: skip
_GENERIC = frozenset({
    "american", "first", "china", "global", "united", "national", "international", "general",
    "new", "great", "north", "south", "east", "west", "western", "eastern", "southern",
    "northern", "pacific", "atlantic", "us", "usa", "community", "capital", "bank", "energy",
    "acquisition", "health", "royal", "financial", "investment", "trust", "fund", "group",
})  # fmt: skip
_STATE_TAG = re.compile(r"[/\\][a-z.]{1,6}(?:/|$)")  # SEC "/DE/", "INC/DE", "\\NEW"
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
MIN_PREFIX_CHARS = 6
MIN_FUZZY_RATIO = 0.8
MIN_FUZZY_FIRST = 0.7
MIN_TOKEN_JACCARD = 0.6


def normalize_name(name: str | None) -> str:
    """Comparable form of a company name (space-separated tokens): lower case, SEC `/DE/`
    tags removed, share-class descriptors (from the first descriptor word on) cut, common
    abbreviations expanded (`_CANON`), legal-form words (`_LEGAL`) dropped after the first
    token. `""` if nothing is left."""
    if not name:
        return ""
    s = _STATE_TAG.sub(" ", name.lower().replace("&", " and ").replace("'", ""))
    s = s.replace("l.p.", "lp").replace("n.v.", "nv").replace("s.a.", "sa")
    toks = [t for t in _NON_ALNUM.split(s) if t]
    for i, t in enumerate(toks):
        if i > 0 and (t in _DESCRIPTOR or (t == "american" and i + 1 < len(toks)
                                           and toks[i + 1] in _DESCRIPTOR)):  # fmt: skip
            toks = toks[:i]
            break
    while toks and toks[0] == "the":
        toks.pop(0)
    toks = [_CANON.get(t, t) for t in toks]
    return " ".join(t for i, t in enumerate(toks) if i == 0 or t not in _LEGAL)


def _compact(n: str) -> str:
    return n.replace(" ", "")


def names_match(a: str, b: str, *, loose: bool) -> bool:
    """Same company name? Strict: equal compact normalised names or the same words in another
    order (used to *find* a CIK by name). `loose` (used to *validate* a vendor CIK, where a
    wrong pairing is an unrelated company), on the distinctive words only (`_GENERIC`
    dropped; none left => no match): also one compact name a prefix of the other
    (shorter ≥ `MIN_PREFIX_CHARS`), each word of the shorter list a prefix of the other's
    word at the same place (first word ≥ 3 letters), word-set Jaccard ≥ `MIN_TOKEN_JACCARD`,
    a `difflib` ratio ≥ `MIN_FUZZY_RATIO` with similar first words (≥ `MIN_FUZZY_FIRST`;
    typos, abbreviations; "Alexion Pharmaceuticals" ≠ "Vanda Pharmaceuticals"), or the same
    first word (≥ 4 letters: renames such as "Michaels Stores" → "Michaels
    Companies")."""
    if not a or not b:
        return False
    ca, cb = _compact(a), _compact(b)
    ta, tb = a.split(), b.split()
    if ca == cb or sorted(ta) == sorted(tb):  # word order: "L S Starrett" / "Starrett L S"
        return True
    if not loose:
        return False
    # the loose rules compare only distinctive (non-generic) words: "First National Bank
    # Alaska" vs "… Omaha" or "American Capital" vs "American Capital Agency" must not match
    ta = [t for t in ta if t not in _GENERIC]
    tb = [t for t in tb if t not in _GENERIC]
    if not ta or not tb:
        return False
    ca, cb = "".join(ta), "".join(tb)
    short, long_ = sorted((ca, cb), key=len)
    if len(short) >= MIN_PREFIX_CHARS and long_.startswith(short):
        return True
    st, lt = sorted((ta, tb), key=len)
    if len(st[0]) >= 3 and all(y.startswith(x) for x, y in zip(st, lt, strict=False)):
        return True  # word-wise prefix / abbreviation: "PHI" ~ "PHI Group", "Alum" ~ "Aluminum"
    sa, sb = set(ta), set(tb)
    if min(len(sa), len(sb)) >= 2 and len(sa & sb) / len(sa | sb) >= MIN_TOKEN_JACCARD:
        return True
    fa, fb = ta[0], tb[0]
    if difflib.SequenceMatcher(None, ca, cb).ratio() >= MIN_FUZZY_RATIO and (
        difflib.SequenceMatcher(None, fa, fb).ratio() >= MIN_FUZZY_FIRST
        or (min(len(fa), len(fb)) >= 3 and (fa.startswith(fb) or fb.startswith(fa)))
    ):  # a shared tail ("… pharmaceuticals") alone is not enough
        return True
    return fa == fb and len(fa) >= 4


NameSpan = tuple[str, dt.date | None, dt.date | None]
"""(normalised name, valid from, valid to); `None` = open / unknown."""


def _day(x: str | None) -> dt.date | None:
    return dt.date.fromisoformat(x[:10]) if x else None


def sec_names(companies: pl.DataFrame) -> dict[str, list[NameSpan]]:
    """`{cik: [(name, from, to), …]}`: former names with their SEC dates; the current name
    from the last former name's end (open if none). Empty names dropped."""
    out: dict[str, list[NameSpan]] = {}
    for cik, name, former in companies.select("cik", "name", "former_names").iter_rows():
        spans: list[NameSpan] = []
        ends = []
        for f in former or ():
            n, lo, hi = normalize_name(f["name"]), _day(f["from"]), _day(f["to"])
            if hi is not None:
                ends.append(hi)
            if n:
                spans.append((n, lo, hi))
        n = normalize_name(name)
        if n:
            spans.append((n, max(ends) if ends else None, None))
        if spans:
            out[cik] = sorted(set(spans), key=lambda t: (t[0], t[1] or dt.date.min))
    return out


def name_index(
    names: Mapping[str, Iterable[NameSpan]], wanted: Iterable[str]
) -> dict[str, list[tuple[str, dt.date | None, dt.date | None]]]:
    """`{compact normalised name: [(cik, from, to), …]}` restricted to `wanted` (compact)
    names."""
    want = set(wanted)
    idx: dict[str, set[tuple[str, dt.date | None, dt.date | None]]] = {}
    for cik, spans in names.items():
        for n, lo, hi in spans:
            if _compact(n) in want:
                idx.setdefault(_compact(n), set()).add((cik, lo, hi))
    return {k: sorted(v, key=lambda t: (t[0], t[1] or dt.date.min)) for k, v in idx.items()}


def resolve_by_name(
    hits: Iterable[tuple[str, dt.date | None, dt.date | None]],
    last: dt.date,
    active: Callable[[str], bool],
) -> str | None:
    """The unique active CIK whose exactly-matching name was in use at `last`: first among
    names with a dated SEC interval covering `last` (± `NEAR_DAYS`), then among names in use
    since a date ≤ `last` (an open current name). `None` if neither tier has exactly one."""
    slack = dt.timedelta(days=NEAR_DAYS)
    dated: set[str] = set()
    open_: set[str] = set()
    for cik, lo, hi in hits:
        if not active(cik):
            continue
        if hi is not None and (lo is None or lo - slack <= last) and last <= hi + slack:
            dated.add(cik)
        elif hi is None and (lo is None or lo - slack <= last):
            open_.add(cik)
    for tier in (dated, open_ | dated):
        if len(tier) == 1:
            return next(iter(tier))
        if tier:
            return None
    return None


def _filed_in(dates: list[dt.date] | None, lo: dt.date, hi: dt.date) -> bool:
    if not dates:
        return False
    i = bisect.bisect_left(dates, lo)
    return i < len(dates) and dates[i] <= hi


def check_ciks(
    cands: pl.DataFrame,
    sid_names: Mapping[str, str | None],
    names: Mapping[str, Sequence[NameSpan]],
    index: Mapping[str, Sequence[tuple[str, dt.date | None, dt.date | None]]],
    activity: Mapping[str, list[dt.date]],
    others: pl.DataFrame,
) -> pl.DataFrame:
    """Validate / resolve each candidate's CIKs (module doc, "CIK check") and recompute
    `cik_continues` on the final CIKs. `activity[cik]`: sorted filing dates (any form);
    `others`: `cik, sid, end` of event-type `cik_sid` rows (continuation guard), whose sids
    count only when their own name matches the CIK (or either side has no name)."""
    by_cik: dict[str, list[tuple[str, dt.date | None]]] = {}
    for cik, sid, end in others.select("cik", "sid", "end").iter_rows():
        by_cik.setdefault(cik, []).append((sid, end))

    def matches(cik: str, n: str) -> bool | None:
        ns = names.get(cik)
        if not ns or not n:
            return None
        return any(names_match(n, x, loose=True) for x, _lo, _hi in ns)

    rows = []
    for c in cands.iter_rows(named=True):
        last: dt.date = c["last_bar"]
        lo = last - dt.timedelta(days=WINDOW_BEFORE_DAYS)
        hi = last + dt.timedelta(days=WINDOW_AFTER_DAYS)
        n = normalize_name(sid_names.get(c["sid"]))
        vendor = list(c["ciks"] or ())
        ciks, basis, check = vendor, c["cik_basis"], "unchecked"
        verdict = {k: matches(k, n) for k in vendor}
        if n and any(v is not None for v in verdict.values()) or (n and not vendor):
            matched = [k for k in vendor if verdict[k]]
            active = [k for k in matched if _filed_in(activity.get(k), lo, hi)]
            alt = resolve_by_name(
                index.get(_compact(n), ()),
                last,
                lambda k, lo=lo, hi=hi: _filed_in(activity.get(k), lo, hi),
            )
            if active:
                ciks, check = active, "ok"
            elif alt is not None:
                ciks, basis, check = [alt], "name", "resolved"
            elif matched:
                ciks, check = matched, "inactive"
            elif vendor:
                keep = [k for k in vendor if verdict[k] is None]  # no SEC names: unverifiable
                if keep:
                    ciks = keep
                else:
                    ciks, basis, check = [], "none", "mismatch"
        cont = c["cik_continues"]
        if check != "unchecked":
            cut = last + dt.timedelta(days=WINDOW_AFTER_DAYS)
            cont = any(
                o != c["sid"] and end is not None and end > cut
                and matches(k, normalize_name(sid_names.get(o))) is not False
                for k in ciks for o, end in by_cik.get(k, ())
            )  # fmt: skip
        rows.append({**c, "ciks": ciks, "cik_basis": basis, "cik_check": check,
                     "cik_continues": cont})  # fmt: skip
    return pl.DataFrame(rows, schema=CANDIDATE_SCHEMA, orient="row")


def blank_check_ciks(
    sic_history: pl.DataFrame | None, companies: pl.DataFrame | None
) -> dict[str, list[tuple[dt.date | None, str]]]:
    """`{cik: [(available_session, sic), …]}` sorted; `None` date = `companies.sic` fallback."""
    out: dict[str, list[tuple[dt.date | None, str]]] = {}
    if sic_history is not None and sic_history.height:
        h = sic_history.select("cik", "available_session", pl.col("sic").cast(pl.String))
        for cik, d, sic in h.sort("cik", "available_session").iter_rows():
            if sic is not None:
                out.setdefault(cik, []).append((d, sic))
    if companies is not None:
        for cik, sic in companies.select("cik", "sic").iter_rows():
            if sic is not None and cik not in out:
                out[cik] = [(None, sic)]
    return out


def sic_at(hist: Sequence[tuple[dt.date | None, str]], day: dt.date) -> str | None:
    """Latest SIC available on or before `day` (a `None`-dated fallback applies always)."""
    cur = None
    for d, sic in hist:
        if d is None or d <= day:
            cur = sic
    return cur


def attach_blank_check(
    cands: pl.DataFrame, sics: Mapping[str, Sequence[tuple[dt.date | None, str]]]
) -> pl.DataFrame:
    flags = [
        any(sic_at(sics.get(k, ()), last) == BLANK_CHECK_SIC for k in ciks or ())
        for ciks, last in cands.select("ciks", "last_bar").iter_rows()
    ]
    return cands.with_columns(blank_check=pl.Series(flags, dtype=pl.Boolean))


# ---- evidence --------------------------------------------------------------------------------


def evidence_filings(filings: pl.LazyFrame, ciks: Iterable[str]) -> pl.DataFrame:
    """Listings of `ciks` whose base form is of interest (8-K only with an item of interest);
    subject forms only from the subject listing (`file_number` set). One row per (cik,
    accession)."""
    base = form_base_expr()
    return (
        filings.filter(pl.col("cik").is_in(sorted(set(ciks))))
        .with_columns(form_base=base)
        .filter(pl.col("form_base").is_in(sorted(FORMS_OF_INTEREST)))
        .filter(
            ~pl.col("form_base").is_in(sorted(SUBJECT_FORMS)) | pl.col("file_number").is_not_null()
        )
        .with_columns(items=pl.col("items").fill_null(pl.lit([], dtype=pl.List(pl.String()))))
        .filter(
            (pl.col("form_base") != "8-K")
            | pl.col("items").list.eval(pl.element().is_in(sorted(ITEMS_OF_INTEREST))).list.any()
        )
        .select("cik", "accession", "form", "form_base", "filing_date", "items")
        .unique(["cik", "accession"])
        .collect()
        .sort("cik", "filing_date", "accession")
    )


def _decide(rows: list[dict[str, Any]], c: Mapping[str, Any]) -> tuple[str | None, str, str]:
    """(class or None, rule_id or unknown-reason, confidence) for one candidate."""
    last: dt.date = c["last_bar"]

    def items(r: dict[str, Any]) -> set[str]:
        return set(r["items"] or ()) if r["form_base"] == "8-K" else set()

    def near(r: dict[str, Any]) -> bool:
        return abs((r["filing_date"] - last).days) <= NEAR_DAYS

    deal = rows  # incl. tender/proxy forms of the long deal window (R5 label only)
    rows = [r for r in rows if not r.get("_early")]
    tender = [r for r in rows if r["form_base"] in TENDER_FORMS]
    proxy = [r for r in rows if r["form_base"] in PROXY_FORMS]
    completion = [r for r in rows if items(r) & COMPLETION_ITEMS or r["form_base"] in DELIST_FORMS]
    dereg_after = [r for r in rows if r["form_base"] in DEREG_FORMS and r["filing_date"] >= last]
    dereg = [r for r in rows if r["form_base"] in DEREG_FORMS]
    bankrupt = [r for r in rows if "1.03" in items(r)]
    notice = [r for r in rows if "3.01" in items(r)]
    gone = [r for r in rows if r["form_base"] in DELIST_FORMS | DEREG_FORMS and near(r)]
    lc = c["last_close"]

    def change_of_control(r: dict[str, Any]) -> bool:
        it = items(r)
        return near(r) and "5.06" not in it and ("5.01" in it or {"2.01", "3.01"} <= it)

    merger: tuple[str, str] | None = None
    if tender and completion:
        merger = ("cash_buyout", "R1")
    elif proxy and (completion or dereg_after):
        merger = ("stock_merger", "R2")
    elif gone and lc is not None and lc >= PENNY and any(change_of_control(r) for r in rows):
        cash = any(r["form_base"] in TENDER_FORMS for r in deal)
        merger = ("cash_buyout" if cash else "stock_merger", "R5")
    elif (
        c.get("blank_check") and gone and lc is not None and lc >= SPAC_MIN_CLOSE
        and any(r["form_base"] in DEREG_FORMS and near(r) for r in rows)
        and not any(items(r) & {"2.01", "5.01"} for r in rows)
        and not any(r["form_base"] in MERGER_REG_FORMS for r in rows)
    ):  # fmt: skip
        merger = ("cash_buyout", "R6")
    conf_m = "high" if any(near(r) for r in completion + dereg_after + gone) else "medium"

    if c["successor"]:
        return None, "successor", ""
    if merger is not None and bankrupt:
        return None, "conflict", ""
    if merger is not None:
        if c["cik_continues"]:
            return None, "cik_continues", ""
        return merger[0], merger[1], conf_m
    if bankrupt:
        return "failure", "R3", "medium"
    if notice and (dereg or [r for r in rows if r["form_base"] in DELIST_FORMS]):
        if lc is not None and lc < PENNY:
            return "failure", "R4", "medium"
        return None, "r4_price_not_below_1" if lc is not None else "r4_no_last_close", ""
    if not c["ciks"]:
        return None, "cik_mismatch" if c.get("cik_check") == "mismatch" else "no_cik", ""
    return None, "no_evidence", ""


def classify(cands: pl.DataFrame, filings: pl.DataFrame) -> pl.DataFrame:
    """One row per candidate: `sid, outcome` (class or `unknown`), `rule_id` (R1..R4 or the
    unknown reason), `confidence`, `evidence` (filings used, all in the sid's window)."""
    by_cik: dict[str, list[dict[str, Any]]] = {}
    for r in filings.iter_rows(named=True):
        by_cik.setdefault(r["cik"], []).append(r)
    out: list[dict[str, Any]] = []
    for c in cands.sort("sid").iter_rows(named=True):
        lo = c["last_bar"] - dt.timedelta(days=WINDOW_BEFORE_DAYS)
        lo_deal = c["last_bar"] - dt.timedelta(days=DEAL_LOOKBACK_DAYS)
        hi = c["last_bar"] + dt.timedelta(days=WINDOW_AFTER_DAYS)
        seen: set[str] = set()
        rows = []
        for cik in c["ciks"] or ():
            for r in by_cik.get(cik, ()):
                if r["accession"] in seen or not lo_deal <= r["filing_date"] <= hi:
                    continue
                early = r["filing_date"] < lo
                if early and r["form_base"] not in TENDER_FORMS | PROXY_FORMS:
                    continue
                seen.add(r["accession"])
                rows.append({**r, "_early": early})
        rows.sort(key=lambda r: (r["filing_date"], r["accession"]))
        cls, rule, conf = _decide(rows, c)
        if rule != "R5":  # early deal forms are evidence only for R5's class label
            rows = [r for r in rows if not r["_early"]]
        out.append(
            {
                "sid": c["sid"],
                "outcome": cls or "unknown",
                "rule_id": rule,
                "confidence": conf or None,
                "last_bar": c["last_bar"],
                "basis": c["basis"],
                "cik_basis": c["cik_basis"],
                "ciks": list(c["ciks"] or ()),
                "evidence": [
                    {
                        "accession": r["accession"],
                        "form": r["form"],
                        "filing_date": r["filing_date"],
                        "items": list(r["items"] or ()),
                    }
                    for r in rows
                ],  # fmt: skip
            }
        )
    schema = {
        "sid": pl.String(), "outcome": pl.String(), "rule_id": pl.String(),
        "confidence": pl.String(), "last_bar": pl.Date(), "basis": pl.String(),
        "cik_basis": pl.String(), "ciks": pl.List(pl.String()), "evidence": pl.List(EVIDENCE),
    }  # fmt: skip
    return pl.DataFrame(out, schema=schema, orient="row")


def classes_table(decisions: pl.DataFrame) -> pl.DataFrame:
    """The written table: classified sids only (`unknown` is never written)."""
    return (
        decisions.filter(pl.col("outcome") != "unknown")
        .rename({"outcome": "class"})
        .select(list(CLASSES_SCHEMA))
        .cast(CLASSES_SCHEMA)  # type: ignore[arg-type]
        .sort("sid")
    )


# ---- store merge -----------------------------------------------------------------------------


def read_classes(path: Path) -> dict[str, str]:
    """`{sid: class}` from `delist_classes.parquet` (missing file => `{}`); validates classes."""
    if not path.is_file():
        return {}
    df = pl.read_parquet(path, columns=["sid", "class"])
    bad = df.filter(~pl.col("class").is_in(list(CLASSES)))
    if bad.height:
        raise ValueError(f"{path.name}: invalid class {bad['class'][0]!r}")
    if df["sid"].is_duplicated().any():
        raise ValueError(f"{path.name}: duplicate sid")
    return dict(df.select("sid", "class").iter_rows())


def merge_classes(
    generated: Mapping[str, str], manual: Mapping[str, str]
) -> tuple[dict[str, str], list[tuple[str, str, str]]]:
    """Manual (hand-curated CSV) wins over generated; returns (merged, conflicts as
    `(sid, generated, manual)` sorted by sid)."""
    conflicts = sorted(
        (s, generated[s], m) for s, m in manual.items() if s in generated and generated[s] != m
    )
    return {**generated, **manual}, conflicts


# ---- build -----------------------------------------------------------------------------------


def _counts(df: pl.DataFrame, key: str) -> dict[str, int]:
    return {str(k): int(v) for k, v in sorted(df.group_by(key).len().rows())}


def decide_all(
    paths: DataPaths, event_types: Iterable[str] = DEFAULT_EVENT_TYPES
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(checked candidates, `classify` decisions) for every delisted event-type sid; reads
    only, writes nothing."""
    sec = pl.read_parquet(paths.identity("securities"))
    cik_sid = pl.read_parquet(paths.edgar / "cik_sid.parquet")
    succ_p = paths.identity("successors")
    succ = pl.read_parquet(succ_p) if succ_p.is_file() else pl.DataFrame({"sid": []})
    cal = pl.read_parquet(paths.calendar, columns=["session"])["session"]
    cands = candidates(sec, cik_sid, succ, cal.max(), event_types)  # type: ignore[arg-type]
    tm = pl.read_parquet(paths.identity("ticker_map"))
    cands = attach_last_close(cands, last_raw_closes(paths, cands, tm))
    filings = load_filings(paths)
    cp = paths.edgar / "companies.parquet"
    companies = (
        pl.read_parquet(cp, columns=["cik", "name", "former_names", "sic"])
        if cp.is_file()
        else None
    )
    if companies is not None and "name" in sec.columns:
        sid_names = dict(sec.select("sid", "name").iter_rows())
        names = sec_names(companies)
        want = {_compact(normalize_name(sid_names.get(s))) for s in cands["sid"].to_list()}
        want.discard("")
        index = name_index(names, want)
        look = {c for cs in cands["ciks"].to_list() for c in cs} | {
            h[0] for hs in index.values() for h in hs
        }
        act = (
            filings.filter(pl.col("cik").is_in(sorted(look)))
            .select("cik", "filing_date")
            .unique()
            .sort("cik", "filing_date")
            .collect()
        )
        activity = {
            k: g["filing_date"].to_list() for (k,), g in act.group_by("cik", maintain_order=True)
        }
        types = sorted(set(event_types))
        others = cik_sid.filter(pl.col("type").is_in(types)).select("cik", "sid", "end")
        cands = check_ciks(cands, sid_names, names, index, activity, others)
    sh_p = paths.edgar / "sic_history.parquet"
    sic_h = pl.read_parquet(sh_p) if sh_p.is_file() else None
    cands = attach_blank_check(cands, blank_check_ciks(sic_h, companies))
    ciks = {c for cs in cands["ciks"].to_list() for c in cs}
    ev = evidence_filings(filings, ciks)
    return cands, classify(cands, ev)


def build_delist_classes(
    settings: Settings, event_types: Iterable[str] = DEFAULT_EVENT_TYPES
) -> dict[str, Any]:
    """Classify every delisted event-type sid, write `edgar/delist_classes.parquet` and
    `data/reports/edgar/delist.json`, register the table in the manifest. Idempotent."""
    from trdl.engine.portfolio import load_delisting_classes

    paths = DataPaths.from_settings(settings)
    cands, dec = decide_all(paths, event_types)
    table = classes_table(dec)

    data = parquet_bytes(table)
    target = classes_path(paths)
    if not (target.is_file() and target.read_bytes() == data):
        atomic_write_bytes(target, data, settings)
    manual = load_delisting_classes(paths.delisting_classifications)
    _, conflicts = merge_classes(read_classes(target), manual)
    report: dict[str, Any] = {
        "window_days": [-WINDOW_BEFORE_DAYS, WINDOW_AFTER_DAYS],
        "event_types": sorted(set(event_types)),
        "candidates": dec.height,
        "candidates_by_basis": _counts(dec, "basis"),
        "candidates_by_cik_basis": _counts(dec, "cik_basis"),
        "candidates_by_cik_check": _counts(
            cands.with_columns(pl.col("cik_check").fill_null("n/a")), "cik_check"
        ),
        "classified": table.height,
        "by_class": _counts(table, "class"),
        "by_rule": _counts(dec, "rule_id"),
        "by_confidence": _counts(table, "confidence"),
        "by_year_class": {
            str(y): _counts(g, "outcome")
            for (y,), g in sorted(dec.group_by(pl.col("last_bar").dt.year()), key=lambda t: t[0])
        },
        "manual_rows": len(manual),
        "manual_conflicts": [list(c) for c in conflicts],
    }
    doc = (json.dumps(report, indent=1, sort_keys=True, default=str) + "\n").encode()
    rp = report_path(paths)
    if not (rp.is_file() and rp.read_bytes() == doc):
        atomic_write_bytes(rp, doc, settings)
    update_manifest(
        paths,
        settings,
        {target.relative_to(paths.parquet).as_posix(): sha256_bytes(data)},
        builder="edgar_delist_classes",
        build_info={k: report[k] for k in ("candidates", "classified", "by_class", "by_rule")},
    )
    return report


__all__ = [
    "CLASSES_SCHEMA",
    "attach_last_close",
    "attach_blank_check",
    "blank_check_ciks",
    "build_delist_classes",
    "candidates",
    "check_ciks",
    "classes_path",
    "classes_table",
    "classify",
    "decide_all",
    "evidence_filings",
    "last_raw_closes",
    "merge_classes",
    "name_index",
    "names_match",
    "normalize_name",
    "read_classes",
    "resolve_by_name",
    "sec_names",
    "sic_at",
    "unambiguous_successors",
]
