"""Every derived-data path in one place (spec §3). No I/O at import time.

Invariant: all paths live under `Settings.data_dir`, never under `raw_root`. Writers must go
through `atomic_write_bytes` (or call `Settings.ensure_writable` themselves) so the raw-root
guard is applied on every write.
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from pathlib import Path

from trdl.config import Settings

REFERENCE_TABLES = ("splits", "dividends", "ticker_snapshots", "ticker_events")
IDENTITY_TABLES = ("securities", "ticker_map", "splits_sid", "dividends_sid")


@dataclass(frozen=True)
class DataPaths:
    """Derived-data layout rooted at `data_dir`."""

    data_dir: Path

    @classmethod
    def from_settings(cls, settings: Settings) -> DataPaths:
        return cls(settings.data_dir)

    @property
    def raw_api(self) -> Path:
        return self.data_dir / "raw_api"

    @property
    def parquet(self) -> Path:
        return self.data_dir / "parquet"

    @property
    def calendar(self) -> Path:
        return self.parquet / "calendar.parquet"

    @property
    def bars_raw(self) -> Path:
        return self.parquet / "bars_raw"

    def bars_raw_year(self, year: int) -> Path:
        return self.bars_raw / f"year={year:04d}" / "data.parquet"

    def reference(self, table: str) -> Path:
        if table not in REFERENCE_TABLES:
            raise ValueError(f"unknown reference table: {table!r}")
        return self.parquet / "reference" / f"{table}.parquet"

    def identity(self, table: str) -> Path:
        if table not in IDENTITY_TABLES:
            raise ValueError(f"unknown identity table: {table!r}")
        return self.parquet / "identity" / f"{table}.parquet"

    @property
    def manifest(self) -> Path:
        return self.parquet / "_manifest.json"

    @property
    def reports_quality(self) -> Path:
        return self.data_dir / "reports" / "quality"

    def quality_report_dir(self, at_utc: dt.datetime) -> Path:
        return self.reports_quality / utc_stamp(at_utc)

    @property
    def runs(self) -> Path:
        return self.data_dir / "runs"

    @property
    def runlog(self) -> Path:
        return self.runs / "runlog.duckdb"

    def run_dir(self, run_id: str) -> Path:
        if not run_id or "/" in run_id or run_id in (".", ".."):
            raise ValueError(f"invalid run_id: {run_id!r}")
        return self.runs / run_id

    @property
    def reference_manual(self) -> Path:
        return self.data_dir / "reference_manual"

    @property
    def delisting_classifications(self) -> Path:
        return self.reference_manual / "delisting_classifications.csv"


def utc_stamp(at_utc: dt.datetime) -> str:
    """`YYYYMMDDTHHMMSSZ` for an aware datetime (converted to UTC)."""
    if at_utc.tzinfo is None:
        raise ValueError("utc_stamp requires a timezone-aware datetime")
    return at_utc.astimezone(dt.UTC).strftime("%Y%m%dT%H%M%SZ")


def atomic_write_bytes(path: Path, data: bytes, settings: Settings) -> Path:
    """Write `data` to `<path>.part`, fsync, then `os.replace` onto `path`.

    Raises `RawRootWriteError` (before touching disk) if `path` is under `raw_root`.
    """
    target = settings.ensure_writable(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with open(part, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, target)
    return target
