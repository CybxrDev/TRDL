"""Session calendar from day flat-file dates (spec §4 calendar, D-019e).

Invariants:
- A session is a date for which a day flat file exists (data-driven calendar); the date comes
  from the file name `YYYY-MM-DD.csv.gz`, which must sit under `YYYY/MM/`.
- Several source roots may hold the same layout. They are searched in order (default, D-035:
  `data/flatfiles` = current Massive vintage first, raw archive fallback); the first root
  holding a date wins. A later root's file for the same date is accepted as a
  harmless duplicate only if its bytes are identical; otherwise it is a *conflict*: the earlier
  file is kept, nothing is overwritten, and the conflict is reported.
- `src` is the path relative to `raw_root` for raw-root files and the absolute POSIX path for
  files from any other root, so `raw_root / src` always resolves to the file read.
- Read-only on every source root.
"""

from __future__ import annotations

import datetime as dt
import gzip
import io
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from trdl.config import Settings
from trdl.data.paths import DataPaths
from trdl.hashing import sha256_file

log = logging.getLogger(__name__)

DAY_AGGS_SUBDIR = Path("us_stocks_sip/day_aggs_v1")
_NAME = re.compile(r"^(\d{4})-(\d{2})-(\d{2})\.csv\.gz$")

CALENDAR_SCHEMA: dict[str, pl.DataType] = {
    "session": pl.Date(),
    "src": pl.String(),
    "src_bytes": pl.Int64(),
    "src_sha256": pl.String(),
    "n_rows": pl.Int64(),
}


class IngestIntegrityError(Exception):
    """A source file is malformed or fails its sha256 sidecar check."""


@dataclass(frozen=True)
class DayFile:
    session: dt.date
    path: Path  # absolute
    src: str
    root_index: int
    size: int
    mtime_ns: int
    sha256: str


@dataclass(frozen=True)
class SourceConflict:
    session: dt.date
    kept: str  # src of the file used
    kept_sha256: str
    rejected: str  # src of the differing file (not used)
    rejected_sha256: str


@dataclass(frozen=True)
class DayFileSet:
    roots: tuple[Path, ...]  # searched, in precedence order
    files: tuple[DayFile, ...]  # one per session, sorted by session
    conflicts: tuple[SourceConflict, ...]
    identical_duplicates: int


def default_roots(settings: Settings) -> tuple[Path, ...]:
    """`data/flatfiles` (current vintage) first if it exists, then the raw archive (D-027/D-035).

    The raw archive is only used for dates missing from `data/flatfiles` (2016-12-08..16)."""
    extra = DataPaths.from_settings(settings).flatfiles
    return (extra, settings.raw_root) if extra.is_dir() else (settings.raw_root,)


def src_for(path: Path, settings: Settings) -> str:
    p = path.resolve()
    root = settings.raw_root.resolve()
    return p.relative_to(root).as_posix() if p.is_relative_to(root) else p.as_posix()


def resolve_src(src: str, settings: Settings) -> Path:
    """Inverse of `src_for`."""
    return settings.raw_root / src


def _verify_sidecar(path: Path, sha: str) -> None:
    side = path.with_name(path.name + ".sha256")
    if side.is_file():
        tokens = side.read_text().split()
        if not tokens or tokens[0].lower() != sha:
            raise IngestIntegrityError(f"sha256 sidecar mismatch: {path}")


def _scan_root(root: Path) -> list[tuple[dt.date, Path]]:
    base = root / DAY_AGGS_SUBDIR
    out = []
    if not base.is_dir():
        return out
    for p in base.glob("*/*/*.csv.gz"):
        m = _NAME.match(p.name)
        if m is None:
            continue
        y, mo, d = m.groups()
        if p.parent.name != mo or p.parent.parent.name != y:
            raise IngestIntegrityError(f"flat file in wrong directory: {p}")
        out.append((dt.date(int(y), int(mo), int(d)), p))
    return sorted(out)


def discover_day_files(settings: Settings, roots: Sequence[Path] | None = None) -> DayFileSet:
    """Find, hash and de-duplicate day flat files across `roots` (precedence order)."""
    roots = tuple(roots) if roots is not None else default_roots(settings)
    chosen: dict[dt.date, DayFile] = {}
    conflicts: list[SourceConflict] = []
    identical = 0
    for i, root in enumerate(roots):
        for session, path in _scan_root(root):
            st = path.stat()
            sha = sha256_file(path)
            _verify_sidecar(path, sha)
            f = DayFile(session, path.resolve(), src_for(path, settings), i, st.st_size,
                        st.st_mtime_ns, sha)  # fmt: skip
            kept = chosen.get(session)
            if kept is None:
                chosen[session] = f
            elif kept.sha256 == sha:
                identical += 1
            else:
                c = SourceConflict(session, kept.src, kept.sha256, f.src, sha)
                log.debug("flat-file conflict on %s: keeping %s, ignoring %s", session,
                          kept.src, f.src)  # fmt: skip
                conflicts.append(c)
    if conflicts:
        log.warning(
            "%d flat-file date(s) differ between roots (%s .. %s); earlier root kept",
            len(conflicts), conflicts[0].session, conflicts[-1].session,
        )  # fmt: skip
    files = tuple(chosen[d] for d in sorted(chosen))
    return DayFileSet(roots, files, tuple(conflicts), identical)


def count_rows(path: Path) -> int:
    """Data rows in a gzipped CSV (lines after the header, ignoring blank lines)."""
    n = 0
    with gzip.open(path, "rb") as f:
        for line in io.BufferedReader(f):  # type: ignore[arg-type]
            if line.strip():
                n += 1
    return max(n - 1, 0)


def build_calendar(
    files: Sequence[DayFile],
    n_rows: dict[str, int] | None = None,
    previous: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Calendar frame for `files`. Row counts come from `n_rows` (keyed by sha256), else from
    `previous` (same src and sha256), else by counting the file."""
    known = dict(n_rows or {})
    prev: dict[tuple[str, str], int] = {}
    if previous is not None:
        for r in previous.iter_rows(named=True):
            prev[(r["src"], r["src_sha256"])] = r["n_rows"]
    rows = []
    for f in files:
        n = known.get(f.sha256)
        if n is None:
            n = prev.get((f.src, f.sha256))
        if n is None:
            n = count_rows(f.path)
        rows.append((f.session, f.src, f.size, f.sha256, n))
    return pl.DataFrame(rows, schema=CALENDAR_SCHEMA, orient="row").sort("session")
