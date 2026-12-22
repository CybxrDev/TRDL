"""FINRA short interest: raw API files -> `short_interest.parquet`, and the as-of lookup (D-097).

Invariants
- **Publication lag.** FINRA publishes a report on the 7th business day after its settlement date,
  in the evening. A report is usable from the `LAG_SESSIONS`-th (10th) session after settlement;
  the margin covers holidays on which markets trade but nothing settles, and late releases.
- **Point-in-time identity.** Tickers map to sids at the settlement date.
- **Units.** A count is in the share units of its settlement date (a split with that ex-date is
  already in it), so it is restated by splits with `settlement < ex_date <= t` (`data.restate`).
- A value is null when the sid's newest usable report settled more than `STALE_DAYS` before t.
- FINRA may revise reports; the vendor keeps one version and no revision date.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings
from trdl.data.calendar import IngestIntegrityError
from trdl.data.paths import DataPaths, atomic_write_bytes, update_manifest
from trdl.hashing import sha256_bytes

LAG_SESSIONS = 10
STALE_DAYS = 45
TABLE = "short_interest.parquet"
KINDS = ("short_interest", "days_to_cover")
SCHEMA = {"sid": pl.String, "settlement_date": pl.Date, "available_session": pl.Date,
          "short_interest": pl.Float64, "days_to_cover": pl.Float64}  # fmt: skip
_RAW = {"settlement_date": pl.String, "ticker": pl.String, "short_interest": pl.Float64,
        "days_to_cover": pl.Float64}  # fmt: skip


def derive(raw: pl.DataFrame, ticker_map: pl.DataFrame, calendar: pl.Series) -> pl.DataFrame:
    """`raw` (`_RAW` columns, settlement_date as Date) with sids and `available_session`; reports
    not yet usable on the last calendar session, and unmapped tickers, are dropped. So are all
    reports of a sid with several for one date (a warrant mapped to its stock): unknown, not
    guessed."""
    cal = calendar.cast(pl.Date).unique().sort()
    dates = raw.select(pl.col("settlement_date").unique().sort())
    first_after = cal.search_sorted(dates["settlement_date"], side="right").cast(pl.Int64)
    when = dates.with_columns((first_after + LAG_SESSIONS - 1).alias("_i")).join(
        pl.DataFrame({"available_session": cal}).with_row_index("_i").cast({"_i": pl.Int64}),
        on="_i",
    )
    out = (
        raw.join(when, on="settlement_date")
        .join(ticker_map.select("ticker", "sid", "start", "end"), on="ticker")
        .filter(pl.col("settlement_date").is_between("start", "end"))
        .select(*SCHEMA)
        .sort("sid", "settlement_date")
    )
    return out.filter(~pl.struct("sid", "settlement_date").is_duplicated())


def ingest_short_interest(settings: Settings) -> dict[str, Any]:
    paths = DataPaths.from_settings(settings)
    files = sorted((paths.raw_api / "short_interest").glob("settlement_date=*.json"))
    if not files:
        raise IngestIntegrityError("no raw short interest (run scripts/acquire/free_sync.py)")
    frames = []
    for f in files:
        body = f.read_bytes()
        if f.with_name(f.name + ".sha256").read_text().split()[0] != sha256_bytes(body):
            raise IngestIntegrityError(f"sha256 mismatch: {f.name}")
        frames.append(pl.DataFrame(json.loads(body)["results"], schema=_RAW))
    raw = pl.concat(frames).with_columns(pl.col("settlement_date").str.to_date())
    out = derive(raw, pl.read_parquet(paths.identity("ticker_map")),
                 pl.read_parquet(paths.calendar)["session"])  # fmt: skip
    if out.is_empty():
        raise IngestIntegrityError("short interest: no usable rows")
    from trdl.data.ingest import parquet_bytes

    data = parquet_bytes(out)
    atomic_write_bytes(paths.parquet / TABLE, data, settings)
    info = {"rows_raw": raw.height, "rows": out.height, "reports": len(files),
            "sids": out["sid"].n_unique(), "first_available": str(out["available_session"].min()),
            "data_end": str(out["available_session"].max())}  # fmt: skip
    update_manifest(paths, settings, {TABLE: sha256_bytes(data)}, "short_interest", info)
    return info


def load(path: Path, keys: pl.DataFrame) -> pl.DataFrame:
    """Table rows that can matter to `keys` (`sid`, `session`)."""
    sids = keys.get_column("sid").cast(pl.String).unique().implode()
    lf = pl.scan_parquet(path).filter(pl.col("sid").is_in(sids))
    return lf.filter(pl.col("available_session") <= keys["session"].max()).collect()


def lookup(table: pl.DataFrame, keys: pl.DataFrame) -> pl.DataFrame:
    """`short_interest, days_to_cover, ref_date` (settlement) per key row, aligned with `keys`:
    the newest report with `available_session <= session`, null when missing or stale."""
    k = keys.select(pl.col("sid").cast(pl.String), pl.col("session").cast(pl.Date))
    j = (
        k.with_row_index("_row")
        .sort("session")
        .join_asof(
            table.select(*SCHEMA).sort("available_session", "settlement_date"),
            left_on="session",
            right_on="available_session",
            by="sid",
            strategy="backward",
            check_sortedness=False,
        )
        .sort("_row")
    )
    fresh = (pl.col("session") - pl.col("settlement_date")).dt.total_days() <= STALE_DAYS
    return j.select(
        pl.when(fresh).then(pl.col(c)).alias(a)
        for c, a in ((KINDS[0], KINDS[0]), (KINDS[1], KINDS[1]), ("settlement_date", "ref_date"))
    )


def dated(table: pl.DataFrame, keys: pl.DataFrame) -> pl.DataFrame:
    """`short_interest` in the provider's `values_dated` form (own sid, exact fact date)."""
    v = lookup(table, keys)
    return v.select(
        pl.col("short_interest").alias("value"),
        "ref_date",
        pl.when(pl.col("ref_date").is_not_null())
        .then(keys.get_column("sid").cast(pl.String))
        .alias("ref_sid"),
        pl.lit(0, pl.Int32).alias("ref_tol_days"),
    )
