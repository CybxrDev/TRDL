"""Read-only run-log access for dashboard pages (M6 spec §4 "Read access to DuckDB").

Invariants:
- Every read opens the DuckDB file with `read_only=True` for the duration of one call and
  closes it; the dashboard never writes the run log (writes happen in the worker through the
  library). No lock file is taken, so a page never waits on the writer for long.
- If the file is held by a writer, the open is retried `RETRIES` times with `BACKOFF_S`
  between attempts, then `RunLogBusy` is raised and pages render "run log busy".
- A snapshot is cached per app, keyed by the file's (mtime_ns, size): pages reuse it until the
  file changes. The cache never outlives a change to the file.
- Rows are returned as the library's own record types (`RunRecord`, `EvalRecord`,
  `UnlockRecord`); columns missing from an old (pre-M3) file read as None.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import duckdb

from trdl.safeguards.runlog import EvalRecord, RunRecord, UnlockRecord

RETRIES = 3
BACKOFF_S = 0.2


class RunLogBusy(Exception):
    """The run log could not be opened read-only (held by a writer)."""


@dataclass(frozen=True)
class Snapshot:
    runs: tuple[RunRecord, ...]
    evals: tuple[EvalRecord, ...]
    unlocks: tuple[UnlockRecord, ...]
    key: tuple[int, int] | None  # (mtime_ns, size) of the file; None = no run log yet

    def run(self, run_id: str) -> RunRecord | None:
        for r in self.runs:
            if r.run_id == run_id:
                return r
        return None


EMPTY = Snapshot((), (), (), None)


def _aware(v: Any) -> Any:
    if isinstance(v, dt.datetime) and v.tzinfo is None:
        return v.replace(tzinfo=dt.UTC)
    return v


def _rows[T](con: duckdb.DuckDBPyConnection, table: str, cls: type[T], order: str) -> list[T]:
    present = {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}
    names = [f.name for f in fields(cls)]  # type: ignore[arg-type]
    sel = ", ".join(n if n in present else f"NULL AS {n}" for n in names)
    rows = con.execute(f"SELECT {sel} FROM {table} ORDER BY {order}").fetchall()
    return [cls(**{n: _aware(v) for n, v in zip(names, row, strict=True)}) for row in rows]


def _tables(con: duckdb.DuckDBPyConnection) -> set[str]:
    return {r[0] for r in con.execute("SHOW TABLES").fetchall()}


def with_read_only[T](
    path: Path,
    fn: Callable[[duckdb.DuckDBPyConnection], T],
    *,
    retries: int = RETRIES,
    backoff_s: float = BACKOFF_S,
    connect: Callable[..., duckdb.DuckDBPyConnection] = duckdb.connect,
) -> T:
    """Run `fn` on a read-only connection; retry on lock errors, then `RunLogBusy`."""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            con = connect(str(path), read_only=True)
        except (duckdb.IOException, duckdb.ConnectionException) as e:
            last = e
            if attempt < retries:
                time.sleep(backoff_s)
            continue
        try:
            return fn(con)
        finally:
            con.close()
    raise RunLogBusy("run log busy") from last


def _file_key(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return (st.st_mtime_ns, st.st_size)


def load_snapshot(path: Path, **kw: Any) -> Snapshot:
    """All runs (insertion order), evals and unlocks from `path` (read-only)."""
    key = _file_key(path)
    if key is None:
        return EMPTY

    def read(con: duckdb.DuckDBPyConnection) -> Snapshot:
        tables = _tables(con)
        runs = _rows(con, "runs", RunRecord, "rowid") if "runs" in tables else []
        evals = _rows(con, "evals", EvalRecord, "seq") if "evals" in tables else []
        unlocks = (
            _rows(con, "holdout_unlocks", UnlockRecord, "rowid")
            if "holdout_unlocks" in tables
            else []
        )
        return Snapshot(tuple(runs), tuple(evals), tuple(unlocks), key)

    return with_read_only(path, read, **kw)


class Reader:
    """Per-app cached reader. Thread-safe; `snapshot()` raises `RunLogBusy`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._cached: Snapshot | None = None
        self.derived: dict[str, tuple[Any, Any]] = {}  # name -> (key, value) for callers

    def snapshot(self) -> Snapshot:
        key = _file_key(self.path)
        with self._lock:
            if self._cached is not None and self._cached.key == key:
                return self._cached
        snap = load_snapshot(self.path)
        with self._lock:
            self._cached = snap
        return snap

    def memo[V](self, name: str, key: Any, compute: Callable[[], V]) -> V:
        """Cache a value derived from a snapshot under `name` until `key` changes."""
        with self._lock:
            hit = self.derived.get(name)
            if hit is not None and hit[0] == key:
                return hit[1]
        value = compute()
        with self._lock:
            self.derived[name] = (key, value)
        return value


class SnapshotLog:
    """A read-only stand-in for `RunLog`, backed by one `Snapshot`, so pages can call the
    library's read functions (`holdout_flow.load_candidate`, `research_report`,
    `screen.find_screen`, `HoldoutLock.get`) without ever opening the run log for writing.
    Only the read API exists here; any write attempt is an AttributeError."""

    def __init__(self, path: Path, snap: Snapshot) -> None:
        self.path = path
        self._snap = snap

    def list_runs(self, family: str | None = None) -> list[RunRecord]:
        return [r for r in self._snap.runs if family is None or r.research_family == family]

    def get_run(self, run_id: str) -> RunRecord | None:
        return self._snap.run(run_id)

    def list_evals(self) -> list[EvalRecord]:
        return list(self._snap.evals)

    def get_eval(self, eval_id: str) -> EvalRecord | None:
        return next((e for e in self._snap.evals if e.eval_id == eval_id), None)

    def get_unlock(self, strategy_hash: str) -> UnlockRecord | None:
        return next((u for u in self._snap.unlocks if u.strategy_hash == strategy_hash), None)

    def list_unlocks(self) -> list[UnlockRecord]:
        return list(self._snap.unlocks)
