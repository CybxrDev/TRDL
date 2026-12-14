"""Append-only DuckDB run log (spec §11, D-007).

Invariants:
- The public API only appends and reads (`append_run`, `list_runs`, `get_run`, `append_unlock`,
  `get_unlock`, `list_unlocks`). There is no update or delete path.
- Every database access happens while holding an exclusive `fcntl` lock on `<db>.lock`, so
  concurrent processes serialize; `trial_number` and unlock-uniqueness are decided inside that
  lock and are therefore race-free.
- `trial_number` = 1 + number of prior `ok` runs in the same `research_family`.
- JSON columns must already be canonical (`hashing.canonical_json`); anything else is rejected.
- Timestamps must be timezone-aware; they are stored as naive UTC `TIMESTAMP` and read back as
  aware UTC datetimes.
- Error text is scrubbed of any known secret value and truncated before it is stored.
- The log never lives under `raw_root` (checked by `from_settings` / `raw_root=`).
"""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import secrets
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import duckdb

from trdl.config import Settings, ensure_writable
from trdl.data.paths import DataPaths, utc_stamp
from trdl.hashing import canonical_json

RUN_STATUSES = ("ok", "error", "refused_holdout")
MAX_ERROR_CHARS = 4000
_REDACTED = "***"

# Exact §11 schemas (column order is part of the contract).
RUNS_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    # (name, duckdb type, nullable)
    ("run_id", "VARCHAR", False),
    ("started_at_utc", "TIMESTAMP", False),
    ("finished_at_utc", "TIMESTAMP", False),
    ("status", "VARCHAR", False),
    ("research_family", "VARCHAR", False),
    ("trial_number", "INTEGER", False),
    ("strategy_name", "VARCHAR", False),
    ("strategy_hash", "VARCHAR", False),
    ("rule_text", "VARCHAR", False),
    ("params_json", "VARCHAR", False),
    ("engine_config_json", "VARCHAR", False),
    ("period_name", "VARCHAR", False),
    ("start_date", "DATE", True),
    ("end_date", "DATE", True),
    ("period_override_reason", "VARCHAR", True),
    ("holdout_unlock_id", "VARCHAR", True),
    ("data_snapshot_hash", "VARCHAR", True),
    ("code_git_sha", "VARCHAR", False),
    ("code_dirty", "BOOLEAN", False),
    ("results_hash", "VARCHAR", True),
    ("n_trades", "INTEGER", True),
    ("metrics_json", "VARCHAR", True),
    ("error", "VARCHAR", True),
)
UNLOCK_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("unlock_id", "VARCHAR", False),
    ("strategy_hash", "VARCHAR", False),
    ("strategy_name", "VARCHAR", False),
    ("reason", "VARCHAR", False),
    ("unlocked_at_utc", "TIMESTAMP", False),
    ("code_git_sha", "VARCHAR", False),
)


class RunLogError(Exception):
    """Invalid run-log input or an on-disk schema that does not match §11."""


class DuplicateUnlockError(RunLogError):
    """A holdout unlock for this strategy hash already exists (D-006: once per hash)."""


@dataclass(frozen=True)
class RunInput:
    """Everything the caller supplies for one run; `run_id`/`trial_number` are assigned."""

    started_at_utc: dt.datetime
    finished_at_utc: dt.datetime
    status: str
    research_family: str
    strategy_name: str
    strategy_hash: str
    rule_text: str
    params_json: str
    engine_config_json: str
    period_name: str
    code_git_sha: str
    code_dirty: bool
    start_date: dt.date | None = None
    end_date: dt.date | None = None
    period_override_reason: str | None = None
    holdout_unlock_id: str | None = None
    data_snapshot_hash: str | None = None
    results_hash: str | None = None
    n_trades: int | None = None
    metrics_json: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class RunRecord:
    """One stored row of `runs` (field order == column order)."""

    run_id: str
    started_at_utc: dt.datetime
    finished_at_utc: dt.datetime
    status: str
    research_family: str
    trial_number: int
    strategy_name: str
    strategy_hash: str
    rule_text: str
    params_json: str
    engine_config_json: str
    period_name: str
    start_date: dt.date | None
    end_date: dt.date | None
    period_override_reason: str | None
    holdout_unlock_id: str | None
    data_snapshot_hash: str | None
    code_git_sha: str
    code_dirty: bool
    results_hash: str | None
    n_trades: int | None
    metrics_json: str | None
    error: str | None


class UnlockLike(Protocol):
    """Anything carrying the `holdout_unlocks` columns (e.g. `holdout.HoldoutUnlock`)."""

    @property
    def unlock_id(self) -> str: ...
    @property
    def strategy_hash(self) -> str: ...
    @property
    def strategy_name(self) -> str: ...
    @property
    def reason(self) -> str: ...
    @property
    def unlocked_at_utc(self) -> dt.datetime: ...
    @property
    def code_git_sha(self) -> str: ...


@dataclass(frozen=True)
class UnlockRecord:
    """One stored row of `holdout_unlocks`."""

    unlock_id: str
    strategy_hash: str
    strategy_name: str
    reason: str
    unlocked_at_utc: dt.datetime
    code_git_sha: str


class CodeVersion(NamedTuple):
    sha: str
    dirty: bool


def code_git_sha(repo_root: Path) -> CodeVersion:
    """`git rev-parse HEAD` (or `"nogit"`) and whether `src/` has uncommitted changes.

    No git binary, not a repository, or no commits yet -> sha `"nogit"`. Dirty is `True` when
    `git status --porcelain -- src` reports anything (untracked included) or cannot be run,
    because an unknown state must never be logged as clean.
    """

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout if out.returncode == 0 else None

    head = git("rev-parse", "--verify", "-q", "HEAD")
    sha = head.strip() if head and head.strip() else "nogit"
    status = git("status", "--porcelain", "--untracked-files=all", "--", "src")
    dirty = True if status is None or sha == "nogit" else bool(status.strip())
    return CodeVersion(sha, dirty)


def _require_canonical(name: str, value: str | None, nullable: bool) -> None:
    if value is None:
        if nullable:
            return
        raise RunLogError(f"{name} is required")
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        raise RunLogError(f"{name} is not valid JSON") from None
    if canonical_json(parsed) != value:
        raise RunLogError(f"{name} is not canonical JSON (use hashing.canonical_json)")


def _to_naive_utc(name: str, value: dt.datetime) -> dt.datetime:
    if not isinstance(value, dt.datetime) or value.tzinfo is None:
        raise RunLogError(f"{name} must be a timezone-aware datetime")
    return value.astimezone(dt.UTC).replace(tzinfo=None)


def _from_db_ts(value: dt.datetime) -> dt.datetime:
    return value.replace(tzinfo=dt.UTC)


def _ddl(table: str, cols: Sequence[tuple[str, str, bool]]) -> str:
    body = ", ".join(f"{n} {t}{'' if nullable else ' NOT NULL'}" for n, t, nullable in cols)
    return f"CREATE TABLE IF NOT EXISTS {table} ({body})"


class RunLog:
    """Append-only run log at `path` (default `data/runs/runlog.duckdb`)."""

    def __init__(
        self,
        path: Path,
        *,
        raw_root: Path | None = None,
        redact: Sequence[str] = (),
    ) -> None:
        if raw_root is not None:
            ensure_writable(path, raw_root)
        self.path = Path(path)
        self._lock_path = self.path.with_name(self.path.name + ".lock")
        self._redact = tuple(s for s in redact if s)

    @classmethod
    def from_settings(cls, settings: Settings) -> RunLog:
        secret_values = [
            s.reveal()
            for s in (
                settings.massive_api_key,
                settings.massive_s3_access_key,
                settings.massive_s3_secret_key,
            )
            if s
        ]
        return cls(
            DataPaths.from_settings(settings).runlog,
            raw_root=settings.raw_root,
            redact=secret_values,
        )

    def __repr__(self) -> str:
        return f"RunLog({str(self.path)!r})"

    # -- connection management ------------------------------------------------------------

    @contextmanager
    def _locked(self, *, create: bool) -> Iterator[duckdb.DuckDBPyConnection | None]:
        """Exclusive cross-process lock, then a connection (None if no db and not `create`)."""
        if not create and not self.path.exists():
            yield None
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            con = duckdb.connect(str(self.path))
            try:
                self._ensure_schema(con)
                yield con
            finally:
                con.close()
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    @staticmethod
    def _ensure_schema(con: duckdb.DuckDBPyConnection) -> None:
        for table, cols in (("runs", RUNS_COLUMNS), ("holdout_unlocks", UNLOCK_COLUMNS)):
            con.execute(_ddl(table, cols))
            actual = con.execute(
                "SELECT column_name, data_type, is_nullable = 'YES' "
                "FROM information_schema.columns WHERE table_name = ? ORDER BY ordinal_position",
                [table],
            ).fetchall()
            if [tuple(r) for r in actual] != [tuple(c) for c in cols]:
                raise RunLogError(f"run log table {table!r} does not match the §11 schema")

    # -- runs -------------------------------------------------------------------------------

    def _scrub(self, text: str | None) -> str | None:
        if text is None:
            return None
        for s in self._redact:
            text = text.replace(s, _REDACTED)
        if len(text) > MAX_ERROR_CHARS:
            text = text[:MAX_ERROR_CHARS] + "…[truncated]"
        return text

    @staticmethod
    def _validate(run: RunInput) -> None:
        if run.status not in RUN_STATUSES:
            raise RunLogError(f"status must be one of {RUN_STATUSES}, got {run.status!r}")
        for name in ("research_family", "strategy_name", "strategy_hash", "code_git_sha"):
            if not getattr(run, name):
                raise RunLogError(f"{name} must be non-empty")
        _require_canonical("params_json", run.params_json, nullable=False)
        _require_canonical("engine_config_json", run.engine_config_json, nullable=False)
        _require_canonical("metrics_json", run.metrics_json, nullable=True)
        if run.status == "ok" and run.results_hash is None:
            raise RunLogError("ok runs need a results_hash")
        started = _to_naive_utc("started_at_utc", run.started_at_utc)
        if _to_naive_utc("finished_at_utc", run.finished_at_utc) < started:
            raise RunLogError("finished_at_utc is before started_at_utc")

    def append_run(self, run: RunInput) -> RunRecord:
        """Append one run; assigns `run_id` and `trial_number` under the file lock."""
        self._validate(run)
        started = _to_naive_utc("started_at_utc", run.started_at_utc)
        finished = _to_naive_utc("finished_at_utc", run.finished_at_utc)
        stamp = utc_stamp(run.started_at_utc)
        with self._locked(create=True) as con:
            assert con is not None
            prior_ok = con.execute(
                "SELECT count(*) FROM runs WHERE research_family = ? AND status = 'ok'",
                [run.research_family],
            ).fetchone()
            trial = 1 + (int(prior_ok[0]) if prior_ok else 0)
            suffix = (run.results_hash or "")[:8] or secrets.token_hex(4)
            run_id = f"{stamp}-{suffix}"
            while con.execute("SELECT 1 FROM runs WHERE run_id = ?", [run_id]).fetchone():
                run_id = f"{stamp}-{secrets.token_hex(4)}"
            values = {f.name: getattr(run, f.name) for f in fields(RunInput)}
            values.update(
                run_id=run_id,
                trial_number=trial,
                started_at_utc=started,
                finished_at_utc=finished,
                error=self._scrub(run.error),
            )
            names = [c[0] for c in RUNS_COLUMNS]
            con.execute(
                f"INSERT INTO runs ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
                [values[n] for n in names],
            )
            con.commit()
        stored = self.get_run(run_id)
        assert stored is not None
        return stored

    @staticmethod
    def _run_from_row(row: Sequence[Any]) -> RunRecord:
        rec = dict(zip((c[0] for c in RUNS_COLUMNS), row, strict=True))
        rec["started_at_utc"] = _from_db_ts(rec["started_at_utc"])
        rec["finished_at_utc"] = _from_db_ts(rec["finished_at_utc"])
        return RunRecord(**rec)

    def list_runs(self, family: str | None = None) -> list[RunRecord]:
        """All runs (optionally one family) in insertion order."""
        cols = ", ".join(c[0] for c in RUNS_COLUMNS)
        with self._locked(create=False) as con:
            if con is None:
                return []
            sql = f"SELECT {cols}, rowid FROM runs"
            params: list[Any] = []
            if family is not None:
                sql += " WHERE research_family = ?"
                params.append(family)
            rows = con.execute(sql + " ORDER BY rowid", params).fetchall()
        return [self._run_from_row(r[:-1]) for r in rows]

    def get_run(self, run_id: str) -> RunRecord | None:
        cols = ", ".join(c[0] for c in RUNS_COLUMNS)
        with self._locked(create=False) as con:
            if con is None:
                return None
            row = con.execute(f"SELECT {cols} FROM runs WHERE run_id = ?", [run_id]).fetchone()
        return self._run_from_row(row) if row else None

    # -- holdout unlocks --------------------------------------------------------------------

    def append_unlock(self, unlock: UnlockLike) -> UnlockRecord:
        """Append a holdout unlock; raises `DuplicateUnlockError` if the hash has one already."""
        rec = UnlockRecord(
            unlock_id=unlock.unlock_id,
            strategy_hash=unlock.strategy_hash,
            strategy_name=unlock.strategy_name,
            reason=unlock.reason,
            unlocked_at_utc=unlock.unlocked_at_utc,
            code_git_sha=unlock.code_git_sha,
        )
        for name in ("unlock_id", "strategy_hash", "strategy_name", "code_git_sha"):
            if not getattr(rec, name):
                raise RunLogError(f"{name} must be non-empty")
        if not rec.reason.strip():
            raise RunLogError("unlock reason must be non-empty")
        at = _to_naive_utc("unlocked_at_utc", rec.unlocked_at_utc)
        with self._locked(create=True) as con:
            assert con is not None
            dup = con.execute(
                "SELECT 1 FROM holdout_unlocks WHERE strategy_hash = ? OR unlock_id = ?",
                [rec.strategy_hash, rec.unlock_id],
            ).fetchone()
            if dup:
                raise DuplicateUnlockError("holdout already unlocked for this strategy hash")
            con.execute(
                "INSERT INTO holdout_unlocks VALUES (?, ?, ?, ?, ?, ?)",
                [
                    rec.unlock_id,
                    rec.strategy_hash,
                    rec.strategy_name,
                    rec.reason,
                    at,
                    rec.code_git_sha,
                ],
            )
            con.commit()
        return rec

    @staticmethod
    def _unlock_from_row(row: Sequence[Any]) -> UnlockRecord:
        rec = dict(zip((c[0] for c in UNLOCK_COLUMNS), row, strict=True))
        rec["unlocked_at_utc"] = _from_db_ts(rec["unlocked_at_utc"])
        return UnlockRecord(**rec)

    def get_unlock(self, strategy_hash: str) -> UnlockRecord | None:
        cols = ", ".join(c[0] for c in UNLOCK_COLUMNS)
        with self._locked(create=False) as con:
            if con is None:
                return None
            row = con.execute(
                f"SELECT {cols} FROM holdout_unlocks WHERE strategy_hash = ?", [strategy_hash]
            ).fetchone()
        return self._unlock_from_row(row) if row else None

    def list_unlocks(self) -> list[UnlockRecord]:
        cols = ", ".join(c[0] for c in UNLOCK_COLUMNS)
        with self._locked(create=False) as con:
            if con is None:
                return []
            rows = con.execute(f"SELECT {cols} FROM holdout_unlocks ORDER BY rowid").fetchall()
        return [self._unlock_from_row(r) for r in rows]
