"""Coverage end of the EDGAR event / fundamental tables (D-069 M-3).

Invariants.

* `data_end(edgar_dir, table)`: the last session `table` covers — `build[<builder>].data_end`
  in `<parquet>/_manifest.json` when the builder recorded it, else the table's max
  `available_session` (conservative: sessions after the last observed event are unknown).
  None when the table is missing or empty.
* `null_after(out, keys, end)`: `out` with every row whose key session is after `end` set to
  null. Providers apply it to every flag and value, so a session past a table's coverage
  reads as *unknown*, never as "no events" (0 / false). Example: the insider data sets end at
  the last published quarter (2026q3 ⇒ 2026-10-01) while prices run to December.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl

TABLES = ("filing_events", "insider_events", "xbrl_values")
BUILDER = {
    "filing_events": "edgar_filing_events",
    "insider_events": "edgar_insider_events",
    "xbrl_values": "edgar_xbrl",
}


def table_files(edgar_dir: Path, table: str) -> list[Path]:
    if table not in TABLES:
        raise ValueError(f"unknown EDGAR table {table!r}; expected one of {TABLES}")
    if table == "xbrl_values":
        p = edgar_dir / "xbrl_values.parquet"
        return [p] if p.is_file() else []
    return sorted((edgar_dir / table).glob("year=*/data.parquet"))


def data_end(edgar_dir: Path, table: str) -> dt.date | None:
    """Module doc."""
    files = table_files(Path(edgar_dir), table)
    manifest = Path(edgar_dir).parent / "_manifest.json"
    if manifest.is_file():
        build = json.loads(manifest.read_bytes()).get("build", {})
        v = (build.get(BUILDER[table]) or {}).get("data_end")
        if isinstance(v, str):
            return dt.date.fromisoformat(v)
    if not files:
        return None
    hi = pl.scan_parquet(files).select(pl.col("available_session").max()).collect().item()
    return hi if isinstance(hi, dt.date) else None


def iso_data_end(df: pl.DataFrame) -> str | None:
    """`max(available_session)` of a built table as an ISO date (the builders' manifest
    `data_end`); None when empty."""
    if df.height == 0 or "available_session" not in df.columns:
        return None
    hi = df.get_column("available_session").max()
    return hi.isoformat() if isinstance(hi, dt.date) else None


def null_after(out: pl.Series, keys: pl.DataFrame, end: dt.date | None) -> pl.Series:
    """Module doc. `keys` has a `session` column aligned with `out`."""
    if end is None or keys.height == 0:
        return out
    after = keys.get_column("session") > end
    if not after.any():
        return out
    return pl.select(pl.when(after).then(None).otherwise(out).alias(out.name)).to_series()


__all__ = ["BUILDER", "TABLES", "data_end", "iso_data_end", "null_after", "table_files"]
