"""Day flat files -> `bars_raw/year=YYYY/data.parquet` + `calendar.parquet` (spec §3, §4).

Invariants:
- Prices are raw, as traded; rows are kept verbatim (no dropping, no de-duplication; bad rows
  are flagged by the quality report). `session` is the file-name date, never `window_start`.
- Streams one file at a time and holds at most one year of bars in memory.
- Incremental: a year is rebuilt only if the (src, size, mtime, sha256) fingerprint of its
  input files changed, its output is missing/altered, or `force`. Unchanged inputs give
  byte-identical Parquet (fixed sort, zstd, statistics, no timestamps in files).
- All writes are atomic (`.part` + `os.replace`) via `atomic_write_bytes`, which refuses any
  path under `raw_root`. Source roots are only read.
"""

from __future__ import annotations

import gzip
import io
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import polars as pl

from trdl.config import Settings
from trdl.data.calendar import (
    DayFile,
    DayFileSet,
    IngestIntegrityError,
    build_calendar,
    discover_day_files,
)
from trdl.data.paths import DataPaths, atomic_write_bytes, read_manifest, update_manifest
from trdl.hashing import canonical_json, sha256_bytes, sha256_file

log = logging.getLogger(__name__)

CSV_HEADER = ("ticker", "volume", "open", "close", "high", "low", "window_start", "transactions")
_CSV_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.String(),
    "volume": pl.Float64(),
    "open": pl.Float64(),
    "close": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "window_start": pl.Int64(),
    "transactions": pl.Int64(),
}
BARS_SCHEMA: dict[str, pl.DataType] = {
    "session": pl.Date(),
    "ticker": pl.String(),
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Float64(),
    "transactions": pl.Int64(),
    "window_start_ns": pl.Int64(),
    "src": pl.String(),
}


@dataclass
class IngestResult:
    years_built: list[int] = field(default_factory=list)
    years_skipped: list[int] = field(default_factory=list)
    years_removed: list[int] = field(default_factory=list)
    rows_by_year: dict[int, int] = field(default_factory=dict)
    n_sessions: int = 0
    calendar_written: bool = False
    conflicts: int = 0
    identical_duplicates: int = 0


def parquet_bytes(df: pl.DataFrame) -> bytes:
    """Deterministic Parquet encoding used by every derived table."""
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd", statistics=True)
    return buf.getvalue()


def read_day_file(f: DayFile) -> pl.DataFrame:
    """One day flat file -> bars_raw rows (unsorted, file order)."""
    with gzip.open(f.path, "rb") as gz:
        data = gz.read()
    first = data.split(b"\n", 1)[0].strip().decode()
    if tuple(first.split(",")) != CSV_HEADER:
        raise IngestIntegrityError(f"unexpected header in {f.src}: {first!r}")
    df = pl.read_csv(
        data,
        schema=_CSV_SCHEMA,
        has_header=True,
        raise_if_empty=False,
        null_values=[""],
        quote_char='"',
    )
    return df.select(
        pl.lit(f.session, pl.Date()).alias("session"),
        "ticker",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "transactions",
        pl.col("window_start").alias("window_start_ns"),
        pl.lit(f.src, pl.String()).alias("src"),
    )


def build_year(files: Sequence[DayFile]) -> tuple[pl.DataFrame, dict[str, int]]:
    """Concatenate one year's files, sorted by (session, ticker), file order on ties."""
    parts, counts = [], {}
    for f in files:
        df = read_day_file(f)
        counts[f.sha256] = df.height
        parts.append(df)
    out = pl.concat(parts) if parts else pl.DataFrame(schema=BARS_SCHEMA)
    out = out.sort(["session", "ticker"], maintain_order=True, nulls_last=True)
    return out, counts


def _fingerprint(files: Iterable[DayFile]) -> list[dict[str, object]]:
    return [
        {"src": f.src, "size": f.size, "mtime_ns": f.mtime_ns, "sha256": f.sha256} for f in files
    ]


def _state_path(paths: DataPaths, year: int) -> Path:
    return paths.state / "bars_raw" / f"year={year:04d}.json"


def conflicts_path(paths: DataPaths) -> Path:
    return paths.state / "bars_source_conflicts.json"


def _rel(paths: DataPaths, p: Path) -> str:
    return p.relative_to(paths.parquet).as_posix()


def _root_label(root: Path, settings: Settings) -> str:
    return "$TRDL_RAW_ROOT" if root.resolve() == settings.raw_root.resolve() else root.as_posix()


def _write_if_changed(path: Path, data: bytes, settings: Settings) -> bool:
    if path.is_file() and path.read_bytes() == data:
        return False
    atomic_write_bytes(path, data, settings)
    return True


def ingest_bars(
    settings: Settings,
    years: Iterable[int] | None = None,
    force: bool = False,
    roots: Sequence[Path] | None = None,
) -> IngestResult:
    """Build calendar.parquet and bars_raw per year from day flat files under `roots`
    (default per D-035: `data/flatfiles`, then the raw root). `years` limits which bar years
    are considered; the calendar always covers every file found."""
    paths = DataPaths.from_settings(settings)
    found: DayFileSet = discover_day_files(settings, roots)
    res = IngestResult(
        n_sessions=len(found.files),
        conflicts=len(found.conflicts),
        identical_duplicates=found.identical_duplicates,
    )
    by_year: dict[int, list[DayFile]] = {}
    for f in found.files:
        by_year.setdefault(f.session.year, []).append(f)
    wanted = set(years) if years is not None else None
    manifest_files = read_manifest(paths)["files"]
    updates: dict[str, str | None] = {}
    n_rows: dict[str, int] = {}

    existing = {
        int(p.parent.name.removeprefix("year=")) for p in paths.bars_raw.glob("year=*/data.parquet")
    }
    for year in sorted(set(by_year) | existing):
        if wanted is not None and year not in wanted:
            continue
        out = paths.bars_raw_year(year)
        rel = _rel(paths, out)
        state_p = _state_path(paths, year)
        if year not in by_year:  # every source file for this year vanished
            settings.ensure_writable(out).unlink(missing_ok=True)
            settings.ensure_writable(state_p).unlink(missing_ok=True)
            updates[rel] = None
            res.years_removed.append(year)
            continue
        fp = canonical_json(_fingerprint(by_year[year]))
        up_to_date = (
            not force
            and out.is_file()
            and state_p.is_file()
            and state_p.read_text() == fp
            and manifest_files.get(rel) == sha256_file(out)
        )
        if up_to_date:
            res.years_skipped.append(year)
            continue
        df, counts = build_year(by_year[year])
        n_rows.update(counts)
        data = parquet_bytes(df)
        del df
        _write_if_changed(out, data, settings)
        updates[rel] = sha256_bytes(data)
        atomic_write_bytes(state_p, fp.encode(), settings)
        res.years_built.append(year)
        res.rows_by_year[year] = sum(counts.values())
        log.info("bars_raw %d: %d files, %d rows", year, len(counts), res.rows_by_year[year])

    previous = pl.read_parquet(paths.calendar) if paths.calendar.is_file() else None
    cal = build_calendar(found.files, n_rows, previous)
    cal_bytes = parquet_bytes(cal)
    res.calendar_written = _write_if_changed(paths.calendar, cal_bytes, settings)
    updates[_rel(paths, paths.calendar)] = sha256_bytes(cal_bytes)

    conflict_doc = (
        json.dumps(
            [{**asdict(c), "session": c.session.isoformat()} for c in found.conflicts],
            indent=2,
        )
        + "\n"
    ).encode()
    _write_if_changed(conflicts_path(paths), conflict_doc, settings)

    used = {f.root_index for f in found.files}
    info = {
        "n_sessions": len(found.files),
        "first_session": found.files[0].session.isoformat() if found.files else None,
        "last_session": found.files[-1].session.isoformat() if found.files else None,
        "roots": [
            {"root": _root_label(r, settings), "used": i in used} for i, r in enumerate(found.roots)
        ],
        "source_conflicts": len(found.conflicts),
        "identical_duplicates": found.identical_duplicates,
    }
    update_manifest(paths, settings, updates, builder="bars", build_info=info)
    return res


def summarize(res: IngestResult) -> list[str]:
    lines = [
        f"sessions: {res.n_sessions}",
        f"years built: {res.years_built or '-'}",
        f"years unchanged: {res.years_skipped or '-'}",
    ]
    if res.years_removed:
        lines.append(f"years removed: {res.years_removed}")
    for y, n in sorted(res.rows_by_year.items()):
        lines.append(f"  {y}: {n} rows")
    lines.append(f"calendar: {'written' if res.calendar_written else 'unchanged'}")
    lines.append(
        f"source conflicts: {res.conflicts} (kept earlier root; see _state/), "
        f"identical duplicates: {res.identical_duplicates}"
    )
    return lines
