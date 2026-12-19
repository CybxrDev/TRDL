"""sid-keyed filing events (M4 spec §4, §5, §6.1–6.2; D-056).

`build_filing_events(filings, cik_sid, sessions, ...)` -> `filing_events` rows keyed by
`(accession, sid)`; `write_filing_events(settings)` reads `edgar/filings/` (+ the full-index
supplement `edgar/filings_extra.parquet` and `edgar/acceptance_verified.parquet` when present)
and writes `edgar/filing_events/year=YYYY/data.parquet` (year of `available_session`), plus
`data/reports/edgar/filing_events.json`, registered in `_manifest.json`.

Invariants
- Only forms whose `form_base` is in `EVENT_FORMS` (`424B*` = any `424B<n>`) are kept. Form
  3/4/5 (and amendments) are excluded here: the insider path maps them by
  `ISSUERCIK`. `form_base` strips one trailing `/A` (`amended = true`) and maps the 2024+
  structured names `SCHEDULE 13D|13G` to `SC 13D|SC 13G` so rules see one form across time.
- Subject-company rule (spec §5): a `SUBJECT_FORMS` filing (filed *about* a company) is listed
  under both the filer/owner and the subject. Only listings that carry an SEC `file_number`
  are kept: in the submissions data exactly the subject's listing carries the subject's file
  number (005-/001-…), the filer's/owner's/exchange's listing has none (checked on the full
  index: never more than one per accession; header audit in full-index cross-checks the subject
  CIK). A subject-form accession without any such listing is dropped and counted. A listed
  company filing an SC 13G about another company therefore never gets an event on its own sid.
- Acceptance (D-056): `acceptance_utc` per accession = the LATEST value over all its listings
  and the verified table. An accession is `ts_verified` when it was verified against a header
  or the per-CIK mirror (`acceptance_verified.parquet`) or came from a header (`ts_basis =
  header`). For unverified timestamped accessions availability is computed from
  `acceptance + UNVERIFIED_DELAY_H` (5 h) before the close − buffer cutoff; this can only
  delay. `acceptance_et` keeps the undelayed (latest) value. `filing_date_only` rows use the
  first session strictly after `filing_date`. `reportDate` is never used.
- Mapping is point-in-time via `cikmap.map_events` on `available_session` (never tickers);
  events without a session (after the last session) or without a sid are dropped, counted.
- Output sorted by `(available_session, sid, accession)`; same inputs => byte-identical files.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, read_manifest, update_manifest
from trdl.edgar.cikmap import DEFAULT_EVENT_TYPES, map_events
from trdl.edgar.coverage import iso_data_end
from trdl.edgar.submissions import MIN_FILING_DATE, availability_calendar
from trdl.edgar.timing import TimingConfig, available_sessions, xnys_close_times
from trdl.hashing import sha256_bytes

log = logging.getLogger(__name__)

# spec §6.1 EVENT_FORMS by base form (amendments follow their base); Form 3/4/5 are listed
# in the spec but handled by the insider path, see INSIDER_FORMS.
EVENT_FORMS: tuple[str, ...] = (
    "8-K", "6-K", "10-K", "10-Q", "20-F", "40-F", "S-1", "S-3", "S-4", "424B*",
    "SC 13D", "SC 13G", "SC TO-T", "SC TO-I", "SC 14D9", "DEFM14A", "PREM14A", "DEF 14A",
    "425", "25", "25-NSE", "15-12B", "15-12G", "15-15D", "NT 10-K", "NT 10-Q",
    "3", "4", "5", "144",
)  # fmt: skip
INSIDER_FORMS: frozenset[str] = frozenset({"3", "4", "5"})
# spec §5 list, plus 144 (filed by the seller about the
# issuer) and 25-NSE (filed by the exchange about the issuer): same listing pattern.
SUBJECT_FORMS: frozenset[str] = frozenset(
    {"SC 13D", "SC 13G", "SC TO-T", "SC 14D9", "425", "144", "25-NSE"}
)
FORM_ALIASES: dict[str, str] = {"SCHEDULE 13D": "SC 13D", "SCHEDULE 13G": "SC 13G"}
UNVERIFIED_DELAY_H = 5  # D-056

EVENTS_SCHEMA: dict[str, pl.DataType] = {
    "accession": pl.String(),
    "sid": pl.String(),
    "cik": pl.String(),
    "form": pl.String(),
    "form_base": pl.String(),
    "amended": pl.Boolean(),
    "items": pl.List(pl.String()),
    "filing_date": pl.Date(),
    "acceptance_et": pl.Datetime("us", "America/New_York"),
    "ts_basis": pl.String(),
    "ts_verified": pl.Boolean(),
    "available_session": pl.Date(),
    "map_basis": pl.String(),
    "share_class_count": pl.Int32(),
    "src_file": pl.String(),
    "src_sha256": pl.String(),
}
_FILING_COLS = (
    "accession", "cik", "form", "filing_date", "acceptance_utc", "ts_basis", "items",
    "file_number", "src_file", "src_sha256",
)  # fmt: skip
VERIFIED_SCHEMA: dict[str, pl.DataType] = {
    "accession": pl.String(),
    "source": pl.String(),  # header | mirror
    "acceptance_utc": pl.Datetime("us", "UTC"),
}


# ---- forms -----------------------------------------------------------------------------------


def form_base_expr(col: str = "form") -> pl.Expr:
    """`8-K/A` -> `8-K`; `SCHEDULE 13G/A` -> `SC 13G`."""
    base = pl.col(col).str.strip_chars().str.replace(r"/A$", "")
    return base.replace(FORM_ALIASES)


def is_event_form(base: pl.Expr, event_forms: Iterable[str] = EVENT_FORMS) -> pl.Expr:
    forms = set(event_forms) - INSIDER_FORMS
    exact = sorted(f for f in forms if not f.endswith("*"))
    prefixes = sorted(f[:-1] for f in forms if f.endswith("*"))
    e = base.is_in(exact)
    for p in prefixes:
        e = e | (base.str.starts_with(p) & base.str.slice(len(p)).str.contains(r"^\d+$"))
    return e


# ---- subject rule ----------------------------------------------------------------------------


def apply_subject_rule(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Keep only subject listings of SUBJECT_FORMS accessions (rows with a `file_number`).

    Returns (kept rows, dropped rows with `drop_reason` in {`non_subject_listing`,
    `no_subject_listing`})."""
    subj = pl.col("form_base").is_in(sorted(SUBJECT_FORMS))
    has_fn = pl.col("file_number").is_not_null() & (pl.col("file_number") != "")
    any_fn = has_fn.any().over("accession")
    df = df.with_columns(
        pl.when(~subj | has_fn)
        .then(pl.lit(None, pl.String))
        .when(any_fn)
        .then(pl.lit("non_subject_listing"))
        .otherwise(pl.lit("no_subject_listing"))
        .alias("drop_reason")
    )
    return (
        df.filter(pl.col("drop_reason").is_null()).drop("drop_reason"),
        df.filter(pl.col("drop_reason").is_not_null()),
    )


# ---- acceptance / availability (D-056) -------------------------------------------------------


def resolve_acceptance(df: pl.DataFrame, verified: pl.DataFrame | None) -> pl.DataFrame:
    """Latest acceptance per accession over its listings and the verified table (D-056);
    adds `ts_verified`. `ts_basis` per accession: `submissions` if any listing came from
    submissions, else `header` if any came from a header, else `filing_date_only`; an
    accession with a verified (header/mirror) time but no listed time keeps `header`."""
    v = verified if verified is not None else pl.DataFrame(schema=VERIFIED_SCHEMA)
    va = v.group_by("accession").agg(pl.col("acceptance_utc").max().alias("_v"))
    acc = pl.col("accession")
    out = df.join(va, on="accession", how="left").with_columns(
        pl.max_horizontal(
            pl.col("acceptance_utc").max().over(acc), pl.col("_v").max().over(acc)
        ).alias("_acc"),
        (pl.col("_v").is_not_null() | (pl.col("ts_basis") == "header"))
        .any()
        .over(acc)
        .alias("ts_verified"),
        (pl.col("ts_basis") == "submissions").any().over(acc).alias("_sub"),
    )
    return out.with_columns(
        pl.col("_acc").alias("acceptance_utc"),
        pl.when(pl.col("_acc").is_null())
        .then(pl.lit("filing_date_only"))
        .when(pl.col("_sub"))
        .then(pl.lit("submissions"))
        .otherwise(pl.lit("header"))
        .alias("ts_basis"),
    ).drop("_v", "_acc", "_sub")


def delayed_available_sessions(
    acceptance_utc: pl.Series,
    ts_basis: pl.Series,
    ts_verified: pl.Series,
    filing_date: pl.Series,
    sessions: pl.Series,
    buffer_min: int,
    delay_h: int = UNVERIFIED_DELAY_H,
) -> pl.Series:
    """`available_sessions` on `acceptance (+ delay_h if not verified)` (D-056)."""
    delay = pl.DataFrame({"a": acceptance_utc, "v": ts_verified}).select(
        pl.when(pl.col("v").fill_null(False))
        .then(pl.col("a"))
        .otherwise(pl.col("a") + pl.duration(hours=delay_h))
    )
    eff = delay.to_series().dt.convert_time_zone("America/New_York")
    return available_sessions(
        eff, ts_basis, filing_date, sessions, xnys_close_times(sessions), buffer_min
    )


# ---- build -----------------------------------------------------------------------------------


def _per(df: pl.DataFrame, key: str) -> dict[str, int]:
    if df.height == 0:
        return {}
    return {str(k): int(v) for k, v in sorted(df.group_by(key).len().rows(), key=str)}


def build_filing_events(
    filings: pl.DataFrame,
    cik_sid: pl.DataFrame,
    sessions: pl.Series,
    *,
    verified: pl.DataFrame | None = None,
    timing: TimingConfig | None = None,
    event_forms: Iterable[str] = EVENT_FORMS,
    event_types: Iterable[str] = DEFAULT_EVENT_TYPES,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """filings rows (FILINGS_SCHEMA subset `_FILING_COLS`) -> (filing_events, counts)."""
    timing = timing or TimingConfig()
    df = (
        filings.select(_FILING_COLS)
        .with_columns(
            form_base_expr().alias("form_base"),
            pl.col("form").str.strip_chars().str.ends_with("/A").alias("amended"),
        )
        .filter(is_event_form(pl.col("form_base"), event_forms))
    )
    n_listings = _per(df, "form_base")
    df, dropped = apply_subject_rule(df)
    df = resolve_acceptance(df, verified)
    df = df.with_columns(
        delayed_available_sessions(
            df["acceptance_utc"], df["ts_basis"], df["ts_verified"], df["filing_date"],
            sessions, timing.buffer_min,
        ).alias("available_session")
    )  # fmt: skip
    no_session = df.filter(pl.col("available_session").is_null())
    res = map_events(
        df.rename({"form": "form_filed"}).with_columns(pl.col("form_base").alias("form")),
        cik_sid,
        event_types,
    )
    ev = (
        res.events.drop("form")
        .rename({"form_filed": "form"})
        .with_columns(pl.col("acceptance_utc").dt.convert_time_zone("America/New_York").alias("acceptance_et"))
        .sort("available_session", "sid", "accession", "cik")
        .unique(["accession", "sid"], keep="first", maintain_order=True)
        .select([pl.col(c).cast(t) for c, t in EVENTS_SCHEMA.items()])
    )  # fmt: skip
    first = res.events.unique("accession")
    counts: dict[str, Any] = {
        "listings": n_listings,
        "subject_rule_dropped": {
            r: _per(dropped.filter(pl.col("drop_reason") == r).unique("accession"), "form_base")
            for r in ("non_subject_listing", "no_subject_listing")
        },
        "after_last_session": _per(no_session.unique("accession"), "form_base"),
        "map": res.summary(),
        "accessions_mapped": _per(first, "form"),
        "events": ev.height,
        "events_by_form": _per(ev, "form_base"),
        "ts_verified_events": int(ev["ts_verified"].sum() or 0),
    }
    return ev, counts


# ---- reporting -------------------------------------------------------------------------------


def lag_distribution(ev: pl.DataFrame, sessions: pl.Series) -> dict[str, dict[str, int]]:
    """Sessions from the first session >= filing_date to available_session, by
    `ts_basis`/`ts_verified` bucket (0 = available on the filing day's session)."""
    s = sessions.cast(pl.Date).cast(pl.Int32)
    d = ev.unique("accession").select("filing_date", "available_session", "ts_basis", "ts_verified")
    i0 = s.search_sorted(d["filing_date"].cast(pl.Int32), side="left")
    i1 = s.search_sorted(d["available_session"].cast(pl.Int32), side="left")
    lag = (i1.cast(pl.Int64) - i0.cast(pl.Int64)).clip(upper_bound=5)
    b = d.with_columns(
        lag.alias("lag"),
        pl.when(pl.col("ts_basis") == "filing_date_only")
        .then(pl.lit("filing_date_only"))
        .when(pl.col("ts_verified"))
        .then(pl.lit("verified"))
        .otherwise(pl.lit("unverified_+5h"))
        .alias("bucket"),
    )
    out: dict[str, dict[str, int]] = {}
    for (bucket,), g in b.group_by("bucket"):
        out[str(bucket)] = {
            (f"{k}" if k < 5 else "5+"): int(v) for k, v in sorted(g.group_by("lag").len().rows())
        }
    return dict(sorted(out.items()))


def items_report(filings: pl.LazyFrame) -> dict[str, Any]:
    """8-K (incl. 8-K/A) item counts per filing year (accession level) and coverage."""
    k = (
        filings.filter(pl.col("form").is_in(["8-K", "8-K/A"]))
        .select("accession", pl.col("filing_date").dt.year().alias("year"), "items")
        .unique("accession", keep="first")
        .collect()
    )
    cov = (
        k.group_by("year")
        .agg(
            pl.len().alias("n"),
            (pl.col("items").list.len().fill_null(0) > 0).sum().alias("with_items"),
        )
        .sort("year")
    )
    by = (
        k.explode("items").drop_nulls("items").group_by("year", "items").len().sort("year", "items")
    )
    per_year: dict[str, dict[str, int]] = {}
    for y, it, n in by.iter_rows():
        per_year.setdefault(str(y), {})[str(it)] = int(n)
    return {
        "coverage": {str(y): {"accessions": int(n), "with_items": int(w)}
                     for y, n, w in cov.iter_rows()},
        "by_item_per_year": per_year,
    }  # fmt: skip


# ---- driver ----------------------------------------------------------------------------------


def verified_path(paths: DataPaths) -> Path:
    return paths.edgar / "acceptance_verified.parquet"


def extra_path(paths: DataPaths) -> Path:
    return paths.edgar / "filings_extra.parquet"


def report_path(paths: DataPaths) -> Path:
    return paths.data_dir / "reports" / "edgar" / "filing_events.json"


def load_filings(paths: DataPaths) -> pl.LazyFrame:
    """`filings` + full-index supplement rows not already listed under the same CIK."""
    base = pl.scan_parquet(paths.edgar / "filings" / "year=*" / "data.parquet").select(_FILING_COLS)
    ep = extra_path(paths)
    if not ep.is_file():
        return base
    extra = pl.scan_parquet(ep).select(_FILING_COLS)
    extra = extra.join(base.select("accession", "cik"), on=["accession", "cik"], how="anti")
    return pl.concat([base, extra])


def write_filing_events(
    settings: Settings,
    *,
    timing: TimingConfig | None = None,
    event_forms: Iterable[str] = EVENT_FORMS,
    event_types: Iterable[str] = DEFAULT_EVENT_TYPES,
) -> dict[str, Any]:
    """Build and write `edgar/filing_events/` + report (module docstring). Idempotent."""
    timing = timing or TimingConfig()
    paths = DataPaths.from_settings(settings)
    lf = load_filings(paths)
    base = form_base_expr()
    filings = lf.filter(is_event_form(base, event_forms)).collect()
    cik_sid = pl.read_parquet(paths.edgar / "cik_sid.parquet")
    vp = verified_path(paths)
    verified = pl.read_parquet(vp) if vp.is_file() else None
    data_sessions = pl.read_parquet(paths.calendar, columns=["session"])["session"].to_list()
    sessions = availability_calendar(data_sessions, dt.date.fromisoformat(MIN_FILING_DATE))
    ev, counts = build_filing_events(
        filings, cik_sid, sessions, verified=verified, timing=timing,
        event_forms=event_forms, event_types=event_types,
    )  # fmt: skip
    del filings

    out_dir = paths.edgar / "filing_events"
    updates: dict[str, str | None] = {}
    by_year: dict[str, Any] = {}
    years = sorted({d.year for d in ev["available_session"].unique().to_list()})
    for y in years:
        part = ev.filter(pl.col("available_session").dt.year() == y)
        target = out_dir / f"year={y:04d}" / "data.parquet"
        data = parquet_bytes(part)
        if not (target.is_file() and target.read_bytes() == data):
            atomic_write_bytes(target, data, settings)
        updates[target.relative_to(paths.parquet).as_posix()] = sha256_bytes(data)
        by_year[str(y)] = {
            "events": part.height,
            "accessions": part["accession"].n_unique(),
            "sids": part["sid"].n_unique(),
            "by_form": _per(part, "form_base"),
        }
    for old in sorted(out_dir.glob("year=*/data.parquet")):
        rel = old.relative_to(paths.parquet).as_posix()
        if rel not in updates:
            settings.ensure_writable(old).unlink()
            updates[rel] = None
    for rel in read_manifest(paths)["files"]:
        if rel.startswith("edgar/filing_events/") and rel not in updates:
            updates[rel] = None

    first_data = dt.date.fromisoformat(str(data_sessions[0])) if data_sessions else None
    in_data = ev.filter(pl.col("available_session") >= first_data) if first_data else ev
    report: dict[str, Any] = {
        "timing": timing.to_dict(),
        "unverified_delay_h": UNVERIFIED_DELAY_H,
        "verified_table": vp.is_file(),
        "verified_accessions": 0 if verified is None else verified["accession"].n_unique(),
        "event_forms": list(event_forms),
        "subject_forms": sorted(SUBJECT_FORMS),
        "event_types": sorted(set(event_types)),
        **counts,
        "by_year": by_year,
        "items_8k_all_filings": items_report(lf),
        "items_8k_mapped_events": _mapped_items(in_data),
        "available_lag_sessions": lag_distribution(in_data, sessions),
        "ts_basis_events": _per(ev, "ts_basis"),
    }
    doc = (json.dumps(report, indent=1, sort_keys=True, default=str) + "\n").encode()
    rp = report_path(paths)
    if not (rp.is_file() and rp.read_bytes() == doc):
        atomic_write_bytes(rp, doc, settings)
    summary = {
        "events": ev.height,
        "years": len(years),
        "timing": timing.to_dict(),
        "unverified_delay_h": UNVERIFIED_DELAY_H,
        "verified_accessions": report["verified_accessions"],
        "events_by_form": counts["events_by_form"],
        "data_end": iso_data_end(ev),  # D-069 M-3: coverage end (edgar.coverage)
    }
    update_manifest(paths, settings, updates, builder="edgar_filing_events", build_info=summary)
    return report


def _mapped_items(ev: pl.DataFrame) -> dict[str, Any]:
    """8-K item counts per available_session year over mapped (accession, sid) events."""
    k = (
        ev.filter(pl.col("form_base") == "8-K")
        .select(
            "accession", pl.col("available_session").dt.year().alias("year"), "items", "amended"
        )
        .unique("accession")
    )
    out: dict[str, Any] = {}
    for (y,), g in sorted(k.group_by("year"), key=lambda t: t[0][0]):
        items = g.explode("items").drop_nulls("items")
        out[str(y)] = {
            "accessions": g.height,
            "with_items": int((g["items"].list.len().fill_null(0) > 0).sum()),
            "amended": int(g["amended"].sum()),
            "items": {str(i): int(n) for i, n in sorted(items.group_by("items").len().rows())},
        }
    return out
