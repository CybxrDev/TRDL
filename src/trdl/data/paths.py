"""Every derived-data path in one place (spec §3). No I/O at import time.

Invariant: all paths live under `Settings.data_dir`, never under `raw_root`. Writers must go
through `atomic_write_bytes` (or call `Settings.ensure_writable` themselves) so the raw-root
guard is applied on every write.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trdl.config import Settings

REFERENCE_TABLES = ("splits", "dividends", "ticker_snapshots", "ticker_events")
IDENTITY_TABLES = (
    "securities",
    "ticker_map",
    "splits_sid",
    "dividends_sid",
    "security_attrs",  # point-in-time attributes (D-031)
    "successors",  # rename continuation links (D-032)
    "sid_merges",  # same-ticker FIGI re-assignments merged into one sid (D-038)
    "cik_check",  # D-076 vendor CIK -> validated CIK audit
)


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
    def sec_raw(self) -> Path:
        """Verbatim SEC responses (M4 spec §1 rule 4): `<host>/<url path>` + `manifest.jsonl`."""
        return self.raw_api / "sec"

    @property
    def fsds_raw(self) -> Path:
        """FSDS `sub.txt` kept verbatim (gzip) per quarter: `<q>/sub.txt.gz` (P-M7-2)."""
        return self.sec_raw / "fsds"

    @property
    def flatfiles(self) -> Path:
        """Extra flat-file root written by the download scripts (same layout as raw_root)."""
        return self.data_dir / "flatfiles"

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

    @property
    def bars_rth(self) -> Path:
        """Regular-session daily bars rebuilt from minutes (sessions >= 2026-12-07)."""
        return self.parquet / "bars_rth"

    def bars_rth_year(self, year: int) -> Path:
        return self.bars_rth / f"year={year:04d}" / "data.parquet"

    @property
    def minute_cache(self) -> Path:
        """Per-day regular-minute Parquet cache: `YYYY/YYYY-MM-DD.parquet` + index."""
        return self.data_dir / "cache" / "minutes"

    def reference(self, table: str) -> Path:
        if table not in REFERENCE_TABLES:
            raise ValueError(f"unknown reference table: {table!r}")
        return self.parquet / "reference" / f"{table}.parquet"

    def identity(self, table: str) -> Path:
        if table not in IDENTITY_TABLES:
            raise ValueError(f"unknown identity table: {table!r}")
        return self.parquet / "identity" / f"{table}.parquet"

    @property
    def edgar(self) -> Path:
        """Derived EDGAR tables (M4 spec §4): `filings/`, `companies.parquet`, `cik_sid.parquet`."""
        return self.parquet / "edgar"

    @property
    def manifest(self) -> Path:
        return self.parquet / "_manifest.json"

    @property
    def state(self) -> Path:
        """Builder bookkeeping (input fingerprints, conflict logs); not part of the snapshot."""
        return self.parquet / "_state"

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


def read_manifest(paths: DataPaths) -> dict[str, Any]:
    """`_manifest.json` as `{"files": {relpath: sha256}, "build": {builder: info}}`."""
    if not paths.manifest.is_file():
        return {"files": {}, "build": {}}
    m = json.loads(paths.manifest.read_text())
    m.setdefault("files", {})
    m.setdefault("build", {})
    return m


def update_manifest(
    paths: DataPaths,
    settings: Settings,
    files: Mapping[str, str | None],
    builder: str | None = None,
    build_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge `files` (path relative to `paths.parquet` -> sha256; None removes the entry) and
    optional `build_info` under `build[builder]` into `_manifest.json`, atomically.

    Output is deterministic (sorted keys, no timestamps), so the snapshot hash
    (`sha256(canonical_json(files))`) depends only on the derived file contents.
    """
    m = read_manifest(paths)
    for rel, sha in files.items():
        if sha is None:
            m["files"].pop(rel, None)
        else:
            m["files"][rel] = sha
    if builder is not None and build_info is not None:
        m["build"][builder] = dict(build_info)
    data = (json.dumps(m, sort_keys=True, indent=2) + "\n").encode()
    atomic_write_bytes(paths.manifest, data, settings)
    return m
