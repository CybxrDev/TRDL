"""Per-filing insider buy/sell events keyed by sid (M4 spec §4, §5, §6.3; D-056).

`build_insider_events(tx, listings, cik_sid, sessions, ...)` turns `insider_tx` lines into
`insider_events` rows keyed by (`accession`, `sid`, `side`); `write_insider_events(settings)`
reads the insider ingest table and writes `edgar/insider_events/year=YYYY/data.parquet` (year of
`available_session`) plus `data/reports/edgar/insider_events.json`, registered in the manifest.

Invariants
- **Availability = the Form 4's acceptance time, never `TRANS_DATE`/`PERIOD_OF_REPORT`.** The
  acceptance comes from the EDGAR filing index by accession (`filings` + full-index supplement, any
  CIK listing; latest value over listings and `acceptance_verified.parquet`, D-056 +5 h for
  unverified times, via `filing_events.resolve_acceptance`/`delayed_available_sessions`). An
  accession absent from the index uses `ts_basis = filing_date_only` on the data set's
  `FILING_DATE` (first session strictly after it).
- Buy line = non-derivative `trans_code P` with `acq_disp A`; sell = `S` with `D`. Derivative
  lines and every other code are never events. Amendments (`document_type` ending `/A`) are
  excluded by default (P-M4-4).
- Mapping uses the issuer CIK (`ISSUERCIK`), point-in-time via `cikmap.map_events` on
  `available_session`; never the reporting owner's CIK, never tickers.
- `value_suspect`: a line with `value > SUSPECT_ADV_MULT × ADV20` of the sid, where ADV20 is
  the 20-bar mean raw dollar volume of the sid's last bar **≤ available_session** (no later
  data). Suspect lines are excluded from events (counted). A missing ADV never flags.
- Line `value` is null when the price is null/≤0; the event `value` sums the non-null
  values (null if all are null); `n_value_null` counts such lines.
- Output sorted by (`available_session`, `sid`, `accession`, `side`); same inputs => same bytes.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, read_manifest, update_manifest
from trdl.edgar.cikmap import DEFAULT_EVENT_TYPES, map_events
from trdl.edgar.coverage import iso_data_end
from trdl.edgar.filing_events import (
    delayed_available_sessions,
    extra_path,
    resolve_acceptance,
    verified_path,
)
from trdl.edgar.submissions import MIN_FILING_DATE, availability_calendar
from trdl.edgar.timing import TimingConfig
from trdl.hashing import sha256_bytes

log = logging.getLogger(__name__)

SUSPECT_ADV_MULT = 50.0
ADV_WINDOW = 20
CEO_CFO_RE = r"(?i)\b(CEO|chief executive|CFO|chief financial)\b"

LINE_COLS = (
    "quarter", "accession", "table", "line_sk", "filing_date", "document_type", "issuer_cik",
    "aff10b5one", "owner_ciks", "is_director", "is_officer", "is_ten_pct", "is_other",
    "officer_title", "trans_code", "acq_disp", "shares", "value",
)  # fmt: skip

EVENTS_SCHEMA: dict[str, pl.DataType] = {
    "accession": pl.String(),
    "sid": pl.String(),
    "side": pl.String(),  # buy | sell
    "issuer_cik": pl.String(),  # 10-digit
    "document_type": pl.String(),
    "value": pl.Float64(),
    "shares": pl.Float64(),
    "n_lines": pl.Int32(),
    "n_value_null": pl.Int32(),
    "n_owners": pl.Int32(),
    "owner_ciks": pl.List(pl.String()),
    "roles": pl.List(pl.String()),
    "any_officer": pl.Boolean(),
    "any_director": pl.Boolean(),
    "is_ten_pct": pl.Boolean(),
    "ceo_cfo": pl.Boolean(),
    "planned": pl.Boolean(),
    "filing_date": pl.Date(),
    "acceptance_et": pl.Datetime("us", "America/New_York"),
    "ts_basis": pl.String(),
    "ts_verified": pl.Boolean(),
    "available_session": pl.Date(),
    "map_basis": pl.String(),
    "share_class_count": pl.Int32(),
    "src_file": pl.String(),
}
LISTING_SCHEMA: dict[str, pl.DataType] = {
    "accession": pl.String(),
    "acceptance_utc": pl.Datetime("us", "UTC"),
    "ts_basis": pl.String(),
}


# ---- lines -----------------------------------------------------------------------------------


def side_expr() -> pl.Expr:
    nd = pl.col("table") == "nonderiv"
    code, ad = pl.col("trans_code"), pl.col("acq_disp")
    return (
        pl.when(nd & (code == "P") & (ad == "A"))
        .then(pl.lit("buy"))
        .when(nd & (code == "S") & (ad == "D"))
        .then(pl.lit("sell"))
        .otherwise(None)
    )


def classify_lines(
    tx: pl.LazyFrame | pl.DataFrame, include_amendments: bool = False
) -> pl.LazyFrame:
    """Buy/sell lines only (with `side`, `amended`); amendments dropped unless asked for."""
    lf = (
        tx.lazy()
        .select(LINE_COLS)
        .with_columns(
            side_expr().alias("side"),
            pl.col("document_type").str.strip_chars().str.ends_with("/A").alias("amended"),
        )
    )
    lf = lf.filter(pl.col("side").is_not_null())
    if not include_amendments:
        lf = lf.filter(~pl.col("amended"))
    return lf


# ---- acceptance ------------------------------------------------------------------------------


def accession_acceptance(
    accessions: pl.DataFrame,
    listings: pl.DataFrame,
    verified: pl.DataFrame | None,
    sessions: pl.Series,
    timing: TimingConfig,
) -> pl.DataFrame:
    """`accessions[accession, filing_date]` -> + `acceptance_utc, acceptance_et, ts_basis,
    ts_verified, available_session, in_index` (one row per accession).

    `listings`: filing-index rows `accession, acceptance_utc, ts_basis` (any CIK). Missing
    accessions get `filing_date_only` on the data set's filing date."""
    li = listings.select([pl.col(c).cast(t) for c, t in LISTING_SCHEMA.items()])
    df = (
        accessions.select("accession", "filing_date")
        .unique("accession")
        .join(li, on="accession", how="left")
    )
    df = df.with_columns(
        pl.col("ts_basis").is_not_null().any().over("accession").alias("in_index"),
        pl.col("ts_basis").fill_null("filing_date_only"),
    )
    df = resolve_acceptance(df, verified).unique("accession", keep="first").sort("accession")
    df = df.with_columns(
        delayed_available_sessions(
            df["acceptance_utc"], df["ts_basis"], df["ts_verified"], df["filing_date"],
            sessions, timing.buffer_min,
        ).alias("available_session"),
        pl.col("acceptance_utc").dt.convert_time_zone("America/New_York").alias("acceptance_et"),
    )  # fmt: skip
    return df.select(
        "accession", "acceptance_utc", "acceptance_et", "ts_basis", "ts_verified",
        "available_session", "in_index",
    )  # fmt: skip


# ---- ADV guard -------------------------------------------------------------------------------


def adv20(bars: pl.DataFrame, window: int = ADV_WINDOW) -> pl.DataFrame:
    """`bars[sid, session, close, volume]` -> `sid, session, adv20`: mean raw dollar volume of
    the sid's last `window` bars ending at `session` (null with fewer bars). Uses bars ≤ t only."""
    return (
        bars.select("sid", "session", (pl.col("close") * pl.col("volume")).alias("_dv"))
        .sort("sid", "session")
        .with_columns(
            pl.col("_dv").rolling_mean(window, min_samples=window).over("sid").alias("adv20")
        )
        .select("sid", "session", "adv20")
    )


def adv_at(keys: pl.DataFrame, adv: pl.DataFrame) -> pl.DataFrame:
    """ADV20 of each `keys[sid, available_session]` from the sid's last bar ≤ that session."""
    k = keys.select("sid", "available_session").unique().sort("available_session")
    a = adv.drop_nulls("adv20").sort("session")
    return k.join_asof(
        a,
        left_on="available_session",
        right_on="session",
        by="sid",
        strategy="backward",
        check_sortedness=False,
    ).select("sid", "available_session", "adv20")


# ---- build -----------------------------------------------------------------------------------


def _cik10(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.String).str.zfill(10)


def prepare_lines(
    tx: pl.LazyFrame | pl.DataFrame,
    listings: pl.DataFrame,
    cik_sid: pl.DataFrame,
    sessions: pl.Series,
    *,
    verified: pl.DataFrame | None = None,
    timing: TimingConfig | None = None,
    event_types: tuple[str, ...] = DEFAULT_EVENT_TYPES,
    include_amendments: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Buy/sell lines with acceptance, `available_session` and `sid` (one row per line × sid)."""
    timing = timing or TimingConfig()
    tx_lf = tx.lazy()
    all_lines = tx_lf.select(LINE_COLS).with_columns(
        side_expr().alias("side"),
        pl.col("document_type").str.strip_chars().str.ends_with("/A").alias("amended"),
    )
    lines = classify_lines(tx_lf, include_amendments).collect()
    excluded_amend = (
        all_lines.filter(pl.col("side").is_not_null() & pl.col("amended"))
        .select(pl.len(), pl.col("accession").n_unique())
        .collect()
        .row(0)
    )
    acc = accession_acceptance(
        lines.select("accession", "filing_date"), listings, verified, sessions, timing
    )
    lines = lines.join(acc, on="accession", how="left")
    acc_y = acc.join(
        lines.select("accession", "filing_date").unique("accession"), on="accession"
    ).with_columns(pl.col("filing_date").dt.year().alias("year"))
    join_rate = {
        str(y): {
            "accessions": int(n),
            "in_index": int(i),
            "rate": round(i / n, 5) if n else None,
            "verified": int(v),
        }
        for y, n, i, v in acc_y.group_by("year")
        .agg(pl.len(), pl.col("in_index").sum(), pl.col("ts_verified").sum())
        .sort("year")
        .iter_rows()
    }
    no_session = lines.filter(pl.col("available_session").is_null())
    per_acc = (
        lines.filter(pl.col("available_session").is_not_null())
        .select(
            "accession",
            _cik10("issuer_cik").alias("cik"),
            "available_session",
            pl.col("document_type").alias("form"),
        )  # fmt: skip
        .unique("accession", keep="first")
        .sort("accession")
    )
    res = map_events(per_acc, cik_sid, event_types)
    mapped = res.events.select("accession", "sid", "map_basis", "share_class_count")
    out = lines.join(mapped, on="accession", how="inner")
    counts: dict[str, Any] = {
        "lines_buy_sell": lines.height,
        "lines_by_side": dict(sorted(lines.group_by("side").len().rows())),
        "amendments_excluded": {
            "lines": int(excluded_amend[0]),
            "accessions": int(excluded_amend[1]),
        },
        "acceptance_join_by_filing_year": join_rate,
        "after_last_session_lines": no_session.height,
        "map": res.summary(),
        "accessions_mapped": mapped["accession"].n_unique(),
    }  # fmt: skip
    return out, counts


def aggregate_events(
    lines: pl.DataFrame, adv: pl.DataFrame | None, mult: float = SUSPECT_ADV_MULT
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Lines (from `prepare_lines`) + `adv[sid, available_session, adv20]` -> events."""
    if adv is None:
        adv = pl.DataFrame(
            schema={"sid": pl.String, "available_session": pl.Date, "adv20": pl.Float64}
        )
    df = lines.join(adv, on=["sid", "available_session"], how="left").with_columns(
        (pl.col("value").is_not_null() & pl.col("adv20").is_not_null()
         & (pl.col("value") > mult * pl.col("adv20"))).alias("value_suspect")
    )  # fmt: skip
    suspect = df.filter(pl.col("value_suspect"))
    df = df.filter(~pl.col("value_suspect"))
    ev = (
        df.group_by("accession", "sid", "side")
        .agg(
            pl.col("issuer_cik").first(),
            pl.col("document_type").first(),
            pl.when(pl.col("value").is_not_null().any())
            .then(pl.col("value").sum())
            .otherwise(None)
            .alias("value"),
            pl.col("shares").sum(),
            pl.len().alias("n_lines"),
            pl.col("value").is_null().sum().alias("n_value_null"),
            pl.col("owner_ciks").first(),
            pl.col("is_officer").first().fill_null(False).alias("any_officer"),
            pl.col("is_director").first().fill_null(False).alias("any_director"),
            pl.col("is_ten_pct").first().fill_null(False),
            pl.col("is_other").first().fill_null(False).alias("_other"),
            pl.col("officer_title").first(),
            pl.col("aff10b5one").first().alias("planned"),
            pl.col("filing_date").first(),
            pl.col("acceptance_et").first(),
            pl.col("ts_basis").first(),
            pl.col("ts_verified").first(),
            pl.col("available_session").first(),
            pl.col("map_basis").first(),
            pl.col("share_class_count").first(),
            pl.col("quarter").first(),
        )
        .with_columns(
            _cik10("issuer_cik").alias("issuer_cik"),
            pl.col("owner_ciks").list.eval(pl.element().cast(pl.String).str.zfill(10)),
            pl.col("officer_title").fill_null("").str.contains(CEO_CFO_RE).alias("ceo_cfo"),
            pl.concat_list(
                pl.when(pl.col("any_director")).then(pl.lit("director")),
                pl.when(pl.col("any_officer")).then(pl.lit("officer")),
                pl.when(pl.col("is_ten_pct")).then(pl.lit("ten_pct")),
                pl.when(pl.col("_other")).then(pl.lit("other")),
            )
            .list.drop_nulls()
            .alias("roles"),
            ("insider_tx/" + pl.col("quarter") + ".parquet").alias("src_file"),
        )
        .with_columns(pl.col("owner_ciks").list.len().alias("n_owners"))
        .sort("available_session", "sid", "accession", "side")
        .select([pl.col(c).cast(t) for c, t in EVENTS_SCHEMA.items()])
    )
    counts = {
        "value_suspect_lines": suspect.height,
        "value_suspect_accessions": suspect["accession"].n_unique(),
        "value_null_lines": int(df["value"].null_count()),
        "adv_missing_lines": int(df["adv20"].null_count()),
        "events": ev.height,
        "events_by_side": dict(sorted(ev.group_by("side").len().rows())),
    }
    return ev, counts


def build_insider_events(
    tx: pl.LazyFrame | pl.DataFrame,
    listings: pl.DataFrame,
    cik_sid: pl.DataFrame,
    sessions: pl.Series,
    *,
    verified: pl.DataFrame | None = None,
    bars_adv: pl.DataFrame | None = None,
    timing: TimingConfig | None = None,
    event_types: tuple[str, ...] = DEFAULT_EVENT_TYPES,
    include_amendments: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Whole pipeline in memory (tests / small inputs). `bars_adv` = `adv20(bars)` output."""
    lines, c1 = prepare_lines(
        tx, listings, cik_sid, sessions, verified=verified, timing=timing,
        event_types=event_types, include_amendments=include_amendments,
    )  # fmt: skip
    adv = adv_at(lines, bars_adv) if bars_adv is not None else None
    ev, c2 = aggregate_events(lines, adv)
    return ev, {**c1, **c2}


# ---- driver ----------------------------------------------------------------------------------


def report_path(paths: DataPaths) -> Path:
    return paths.data_dir / "reports" / "edgar" / "insider_events.json"


def events_dir(paths: DataPaths) -> Path:
    return paths.edgar / "insider_events"


def _listings(paths: DataPaths, accessions: pl.Series) -> pl.DataFrame:
    cols = ["accession", "acceptance_utc", "ts_basis"]
    acc = accessions.unique().implode()
    lfs = [pl.scan_parquet(paths.edgar / "filings" / "year=*" / "data.parquet")]
    if extra_path(paths).is_file():
        lfs.append(pl.scan_parquet(extra_path(paths)))
    return pl.concat(
        [lf.filter(pl.col("accession").is_in(acc)).select(cols) for lf in lfs]
    ).collect()


def bars_adv_at(
    paths: DataPaths, keys: pl.DataFrame, ticker_map: pl.DataFrame, window: int = ADV_WINDOW
) -> pl.DataFrame:
    """ADV20 at `keys[sid, available_session]` from `bars_raw`, one year at a time (+ a 60-day
    warm-up), sids mapped point-in-time via `ticker_map`; duplicate (sid, session) bars are
    dropped (both) rather than guessed.

    Accepted holdout-read exception: this scans `bars_raw` directly,
    outside `Store._guard`, including holdout years, only to derive the `value_suspect`
    attribute of events at their own `available_session`. Never reuse it for signals."""
    tm = ticker_map.select("ticker", "sid", "start", "end").sort("ticker", "start")
    sids = keys["sid"].unique().implode()
    out = []
    for (y,), k in keys.group_by(pl.col("available_session").dt.year()):
        f = paths.bars_raw_year(int(y))
        if not f.is_file():
            continue
        files = [f] + (
            [paths.bars_raw_year(int(y) - 1)] if paths.bars_raw_year(int(y) - 1).is_file() else []
        )
        lo = dt.date(int(y), 1, 1) - dt.timedelta(days=60)
        bars = (
            pl.scan_parquet(files)
            .filter(pl.col("session") >= lo, pl.col("session") <= dt.date(int(y), 12, 31))
            .select("session", "ticker", "close", "volume")
            .collect()
            .sort("ticker", "session")
            .join_asof(tm, left_on="session", right_on="start", by="ticker",
                       strategy="backward", check_sortedness=False)
            .filter(pl.col("sid").is_not_null() & (pl.col("session") <= pl.col("end")))
            .filter(pl.col("sid").is_in(sids))
            .filter(~pl.struct("sid", "session").is_duplicated())
        )  # fmt: skip
        out.append(adv_at(k, adv20(bars, window)))
        del bars
    if not out:
        return pl.DataFrame(
            schema={"sid": pl.String, "available_session": pl.Date, "adv20": pl.Float64}
        )
    return pl.concat(out)


def write_insider_events(
    settings: Settings,
    *,
    timing: TimingConfig | None = None,
    event_types: tuple[str, ...] = DEFAULT_EVENT_TYPES,
    include_amendments: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build and write `edgar/insider_events/` + report (module docstring). Idempotent."""
    timing = timing or TimingConfig()
    paths = DataPaths.from_settings(settings)
    say = progress or (lambda m: log.info(m))
    tx = pl.scan_parquet(paths.edgar / "insider_tx" / "*.parquet")
    pre = classify_lines(tx, include_amendments).select("accession").collect()["accession"]
    listings = _listings(paths, pre)
    vp = verified_path(paths)
    verified = None
    if vp.is_file():
        verified = (
            pl.scan_parquet(vp).filter(pl.col("accession").is_in(pre.unique().implode())).collect()
        )
    cik_sid = pl.read_parquet(paths.edgar / "cik_sid.parquet")
    data_sessions = pl.read_parquet(paths.calendar, columns=["session"])["session"].sort().to_list()
    sessions = availability_calendar(data_sessions, dt.date.fromisoformat(MIN_FILING_DATE))
    say(f"insider lines: {pre.len()} buy/sell; listings {listings.height}")
    lines, c1 = prepare_lines(
        tx, listings, cik_sid, sessions, verified=verified, timing=timing,
        event_types=event_types, include_amendments=include_amendments,
    )  # fmt: skip
    del listings, verified
    tmap = pl.read_parquet(paths.identity("ticker_map"))
    adv = bars_adv_at(paths, lines.select("sid", "available_session").unique(), tmap)
    say(f"adv keys: {adv.height}")
    ev, c2 = aggregate_events(lines, adv)
    del lines

    out_dir = events_dir(paths)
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
            "by_side": dict(sorted(part.group_by("side").len().rows())),
            "sids": part["sid"].n_unique(),
            "ts_verified": int(part["ts_verified"].sum() or 0),
            "filing_date_only": int((part["ts_basis"] == "filing_date_only").sum()),
            "planned_set": int(part["planned"].is_not_null().sum()),
        }
    for old in sorted(out_dir.glob("year=*/data.parquet")):
        rel = old.relative_to(paths.parquet).as_posix()
        if rel not in updates:
            settings.ensure_writable(old).unlink()
            updates[rel] = None
    for rel in read_manifest(paths)["files"]:
        if rel.startswith("edgar/insider_events/") and rel not in updates:
            updates[rel] = None
    report: dict[str, Any] = {
        "timing": timing.to_dict(),
        "suspect_adv_mult": SUSPECT_ADV_MULT,
        "adv_window": ADV_WINDOW,
        "include_amendments": include_amendments,
        "event_types": sorted(set(event_types)),
        **c1,
        **c2,
        "by_year": by_year,
    }
    doc = (json.dumps(report, indent=1, sort_keys=True, default=str) + "\n").encode()
    rp = report_path(paths)
    if not (rp.is_file() and rp.read_bytes() == doc):
        atomic_write_bytes(rp, doc, settings)
    summary = {
        "events": ev.height,
        "years": len(years),
        "timing": timing.to_dict(),
        "data_end": iso_data_end(ev),  # D-069 M-3: coverage end (edgar.coverage)
    }
    update_manifest(paths, settings, updates, builder="edgar_insider_events", build_info=summary)
    return report


__all__ = [
    "EVENTS_SCHEMA",
    "accession_acceptance",
    "adv20",
    "adv_at",
    "aggregate_events",
    "build_insider_events",
    "classify_lines",
    "prepare_lines",
    "write_insider_events",
]
