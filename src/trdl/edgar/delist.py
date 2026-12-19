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
- R4 `failure`: 8-K item `3.01` AND (`25`/`25-NSE` or `15-12B/G`/`15-15D`), no R1/R2 match,
  last raw close < $1.

completion = 8-K item `2.01`/`5.01`/`3.03`, or `25-NSE`/`25`. R1 wins over R2 (both haircut
0). Not written (=> `unknown`): no CIK; no evidence; R1/R2 together with `1.03` (conflict); a
D-032 successor link (the position continues under the successor); and for R1/R2 only, another
event-type sid of the same CIK that keeps trading past `last_bar + 30 d` (the company did not
disappear: class collapse, re-listing). Bankruptcy (R3) ignores that guard (old equity is
cancelled even when new shares list under the same CIK).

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

import datetime as dt
import json
import logging
from collections.abc import Iterable, Mapping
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
PENNY = 1.0

TENDER_FORMS = frozenset({"SC TO-T", "SC 14D9"})
PROXY_FORMS = frozenset({"DEFM14A", "PREM14A", "425"})
DELIST_FORMS = frozenset({"25", "25-NSE"})
DEREG_FORMS = frozenset({"15-12B", "15-12G", "15-15D"})
COMPLETION_ITEMS = frozenset({"2.01", "5.01", "3.03"})
ITEMS_OF_INTEREST = frozenset({"1.03", "2.01", "3.01", "3.03", "5.01"})
FORMS_OF_INTEREST = TENDER_FORMS | PROXY_FORMS | DELIST_FORMS | DEREG_FORMS | {"8-K"}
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
    "cik_basis": pl.String(),  # cik_sid | static | none
    "successor": pl.Boolean(),
    "cik_continues": pl.Boolean(),
    "last_close": pl.Float64(),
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
    succ = set(successors["sid"].to_list()) if successors.height else set()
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
        )
        .select(list(CANDIDATE_SCHEMA))
        .cast(CANDIDATE_SCHEMA)  # type: ignore[arg-type]
        .sort("sid")
    )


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

    tender = [r for r in rows if r["form_base"] in TENDER_FORMS]
    proxy = [r for r in rows if r["form_base"] in PROXY_FORMS]
    completion = [r for r in rows if items(r) & COMPLETION_ITEMS or r["form_base"] in DELIST_FORMS]
    dereg_after = [r for r in rows if r["form_base"] in DEREG_FORMS and r["filing_date"] >= last]
    dereg = [r for r in rows if r["form_base"] in DEREG_FORMS]
    bankrupt = [r for r in rows if "1.03" in items(r)]
    notice = [r for r in rows if "3.01" in items(r)]

    merger: tuple[str, str] | None = None
    if tender and completion:
        merger = ("cash_buyout", "R1")
    elif proxy and (completion or dereg_after):
        merger = ("stock_merger", "R2")
    conf_m = "high" if any(near(r) for r in completion + dereg_after) else "medium"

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
        lc = c["last_close"]
        if lc is not None and lc < PENNY:
            return "failure", "R4", "medium"
        return None, "r4_price_not_below_1" if lc is not None else "r4_no_last_close", ""
    if not c["ciks"]:
        return None, "no_cik", ""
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
        hi = c["last_bar"] + dt.timedelta(days=WINDOW_AFTER_DAYS)
        seen: set[str] = set()
        rows = []
        for cik in c["ciks"] or ():
            for r in by_cik.get(cik, ()):
                if lo <= r["filing_date"] <= hi and r["accession"] not in seen:
                    seen.add(r["accession"])
                    rows.append(r)
        rows.sort(key=lambda r: (r["filing_date"], r["accession"]))
        cls, rule, conf = _decide(rows, c)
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


def build_delist_classes(
    settings: Settings, event_types: Iterable[str] = DEFAULT_EVENT_TYPES
) -> dict[str, Any]:
    """Classify every delisted event-type sid, write `edgar/delist_classes.parquet` and
    `data/reports/edgar/delist.json`, register the table in the manifest. Idempotent."""
    from trdl.engine.portfolio import load_delisting_classes

    paths = DataPaths.from_settings(settings)
    sec = pl.read_parquet(paths.identity("securities"))
    cik_sid = pl.read_parquet(paths.edgar / "cik_sid.parquet")
    succ_p = paths.identity("successors")
    succ = pl.read_parquet(succ_p) if succ_p.is_file() else pl.DataFrame({"sid": []})
    cal = pl.read_parquet(paths.calendar, columns=["session"])["session"]
    cands = candidates(sec, cik_sid, succ, cal.max(), event_types)  # type: ignore[arg-type]
    tm = pl.read_parquet(paths.identity("ticker_map"))
    cands = attach_last_close(cands, last_raw_closes(paths, cands, tm))
    ciks = {c for cs in cands["ciks"].to_list() for c in cs}
    ev = evidence_filings(load_filings(paths), ciks)
    dec = classify(cands, ev)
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
    "build_delist_classes",
    "candidates",
    "classes_path",
    "classes_table",
    "classify",
    "evidence_filings",
    "last_raw_closes",
    "merge_classes",
    "read_classes",
]
