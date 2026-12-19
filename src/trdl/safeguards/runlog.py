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

Hash chain (M3 §3, D-024):
- `runs`, `holdout_unlocks` and `evals` each carry `seq` (1, 2, ... assigned as max+1 inside
  the lock), `prev_row_hash` and `row_hash = sha256(canonical_json({every column except
  row_hash}))` (timestamps ISO-8601 UTC, dates ISO). Genesis `prev_row_hash` is `"0"*64`.
  The latest `(seq, row_hash)` per table is also kept in `meta` so tail deletion is visible.
- A pre-M3 database is migrated once, idempotently, under the lock: missing columns are added,
  existing rows are chained in `(timestamp, id)` order and `meta.chain_migrated_at_utc` is set.
  Content of rows that predate the migration cannot be proven; `verify` reports their count.
- `counts_as_trial` is derived from `run_kind` here (never supplied by callers): true only for
  `backtest | sweep | wf_summary` runs that are not bound to a holdout unlock.

M7 (spec §7a.2):
- `run_kind = component` (a member sleeve run inside an ensemble run) is never a trial; such a
  row carries `parent_run_id` = the ensemble run's id (a nullable column added by the same
  idempotent ALTER migration). `parent_run_id` is set only on component rows.
- `row_hash` omits M7 columns whose value is null (`_HASH_OMIT_IF_NULL`), so the hash of every
  row written before M7 (and of every non-component row) is unchanged by the new column.
- `ensembles` is a fourth chained, append-only table (same seq/prev_row_hash/row_hash rules);
  an `ensemble_hash` registers once (`append_ensemble` raises `DuplicateEnsembleError`).
"""

from __future__ import annotations

import csv
import datetime as dt
import fcntl
import io
import json
import os
import re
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
from trdl.hashing import canonical_json, sha256_bytes, sha256_file, sha256_json

RUN_STATUSES = ("ok", "error", "refused_holdout")
RUN_KINDS = (
    "backtest",
    "sweep",
    "wf_is",
    "wf_oos",
    "wf_summary",
    "variant",
    "baseline",
    "holdout",
    "holdout_baseline",
    "component",
)
TRIAL_RUN_KINDS = frozenset({"backtest", "sweep", "wf_summary"})
EVAL_KINDS = ("research", "holdout")
GENESIS_HASH = "0" * 64
SCHEMA_VERSION = "3"
CHAINED_TABLES = ("runs", "holdout_unlocks", "evals", "ensembles")
EVAL_REPORT_FILE = "report.json"  # data/evals/<eval_id>/<this> is what report_sha256 covers
MAX_ERROR_CHARS = 4000
_REDACTED = "***"

# Exact §11 schemas (column order is part of the contract); M3 columns are appended after them.
# M3 columns are nullable in the DDL so a freshly created table and a migrated (ALTERed) one
# have identical schemas; the API always fills them.
RUNS_BASE_COLUMNS: tuple[tuple[str, str, bool], ...] = (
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
_CHAIN_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("prev_row_hash", "VARCHAR", True),
    ("row_hash", "VARCHAR", True),
)
RUNS_M3_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("seq", "BIGINT", True),
    ("run_kind", "VARCHAR", True),
    ("eval_id", "VARCHAR", True),
    ("counts_as_trial", "BOOLEAN", True),
    ("rule_body_hash", "VARCHAR", True),
    *_CHAIN_COLUMNS,
)
RUNS_M7_COLUMNS: tuple[tuple[str, str, bool], ...] = (("parent_run_id", "VARCHAR", True),)
RUNS_COLUMNS = RUNS_BASE_COLUMNS + RUNS_M3_COLUMNS + RUNS_M7_COLUMNS
#: M7 columns left out of `row_hash` while null, so pre-M7 row hashes stay valid.
_HASH_OMIT_IF_NULL = frozenset({"parent_run_id"})
UNLOCK_BASE_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("unlock_id", "VARCHAR", False),
    ("strategy_hash", "VARCHAR", False),
    ("strategy_name", "VARCHAR", False),
    ("reason", "VARCHAR", False),
    ("unlocked_at_utc", "TIMESTAMP", False),
    ("code_git_sha", "VARCHAR", False),
)
UNLOCK_M3_COLUMNS: tuple[tuple[str, str, bool], ...] = (("seq", "BIGINT", True), *_CHAIN_COLUMNS)
UNLOCK_COLUMNS = UNLOCK_BASE_COLUMNS + UNLOCK_M3_COLUMNS
EVALS_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("seq", "BIGINT", False),
    ("eval_id", "VARCHAR", False),
    ("created_at_utc", "TIMESTAMP", False),
    ("eval_kind", "VARCHAR", False),
    ("strategy_hash", "VARCHAR", False),
    ("rule_body_hash", "VARCHAR", True),
    ("display_name", "VARCHAR", False),
    ("verdict", "VARCHAR", False),
    ("report_sha256", "VARCHAR", True),
    ("n_trials_raw", "BIGINT", True),
    ("code_git_sha", "VARCHAR", False),
    ("code_dirty", "BOOLEAN", False),
    ("prev_row_hash", "VARCHAR", False),
    ("row_hash", "VARCHAR", False),
)
ENSEMBLES_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("seq", "BIGINT", False),
    ("ensemble_hash", "VARCHAR", False),
    ("canonical_text", "VARCHAR", False),
    ("registered_at_utc", "TIMESTAMP", False),
    ("code_git_sha", "VARCHAR", False),
    ("prev_row_hash", "VARCHAR", False),
    ("row_hash", "VARCHAR", False),
)
META_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("key", "VARCHAR", False),
    ("value", "VARCHAR", False),
)
_TABLES: dict[str, tuple[tuple[tuple[str, str, bool], ...], tuple[tuple[str, str, bool], ...]]] = {
    # table -> (base columns that must already exist, columns appended by the M3 migration)
    "runs": (RUNS_BASE_COLUMNS, RUNS_M3_COLUMNS + RUNS_M7_COLUMNS),
    "holdout_unlocks": (UNLOCK_BASE_COLUMNS, UNLOCK_M3_COLUMNS),
    "evals": (EVALS_COLUMNS, ()),
    "ensembles": (ENSEMBLES_COLUMNS, ()),
    "meta": (META_COLUMNS, ()),
}
_CHAIN_ORDER = {  # migration order for rows that predate the chain
    "runs": "started_at_utc, run_id",
    "holdout_unlocks": "unlocked_at_utc, unlock_id",
    "evals": "created_at_utc, eval_id",
}
_PK = {
    "runs": "run_id",
    "holdout_unlocks": "unlock_id",
    "evals": "eval_id",
    "ensembles": "ensemble_hash",
}


class RunLogError(Exception):
    """Invalid run-log input or an on-disk schema that does not match §11."""


class DuplicateUnlockError(RunLogError):
    """A holdout unlock for this strategy hash already exists (D-006: once per hash)."""


class DuplicateEnsembleError(RunLogError):
    """This ensemble hash is already registered (M7 §7a.2: an ensemble registers once)."""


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
    run_kind: str = "backtest"
    eval_id: str | None = None
    rule_body_hash: str | None = None
    parent_run_id: str | None = None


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
    seq: int
    run_kind: str
    eval_id: str | None
    counts_as_trial: bool
    rule_body_hash: str | None
    prev_row_hash: str
    row_hash: str
    parent_run_id: str | None = None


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


@dataclass(frozen=True)
class EvalInput:
    """One evaluation summary row (M3 §3); `seq` and the chain hashes are assigned."""

    eval_id: str
    created_at_utc: dt.datetime
    eval_kind: str
    strategy_hash: str
    display_name: str
    verdict: str
    code_git_sha: str
    code_dirty: bool
    rule_body_hash: str | None = None
    report_sha256: str | None = None
    n_trials_raw: int | None = None


@dataclass(frozen=True)
class EvalRecord:
    """One stored row of `evals` (field order == column order)."""

    seq: int
    eval_id: str
    created_at_utc: dt.datetime
    eval_kind: str
    strategy_hash: str
    rule_body_hash: str | None
    display_name: str
    verdict: str
    report_sha256: str | None
    n_trials_raw: int | None
    code_git_sha: str
    code_dirty: bool
    prev_row_hash: str
    row_hash: str


@dataclass(frozen=True)
class EnsembleRecord:
    """One stored row of `ensembles` (field order == column order)."""

    seq: int
    ensemble_hash: str
    canonical_text: str
    registered_at_utc: dt.datetime
    code_git_sha: str
    prev_row_hash: str
    row_hash: str


@dataclass(frozen=True)
class ChainStatus:
    """Verification result for one chained table."""

    table: str
    n_rows: int
    n_pre_chain: int  # rows that predate the migration (content before it is unprovable)
    first_broken_seq: int | None  # None = intact; 0 = a row without a seq
    problem: str | None


@dataclass(frozen=True)
class VerifyReport:
    chains: tuple[ChainStatus, ...]
    deep_problems: tuple[str, ...] = ()
    deep_warnings: tuple[str, ...] = ()
    chain_migrated_at_utc: str | None = None

    @property
    def ok(self) -> bool:
        return not self.deep_problems and all(c.problem is None for c in self.chains)


_FLOAT_CELL = re.compile(r"-?(?:\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)")
RESULTS_HASH_SIG_DIGITS = 10


def _canon_cell(cell: str) -> str:
    """D-047: a float-looking cell (has `.` or an exponent) is rounded to 10 significant digits;
    integers, dates, text, `inf`/`nan` and empty cells pass through unchanged. `-0` -> `0`."""
    if not _FLOAT_CELL.fullmatch(cell):
        return cell
    out = f"{float(cell):.{RESULTS_HASH_SIG_DIGITS}g}"
    return "0" if out == "-0" else out


def canonical_results_csv(csv_bytes: bytes) -> bytes:
    """The layout-invariant form of a results CSV hashed by `results_hash_of` (D-047): parsed
    as CSV, every float cell rounded to 10 significant digits, re-serialized with `\n`."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    for row in csv.reader(io.StringIO(csv_bytes.decode("utf-8"), newline="")):
        w.writerow([_canon_cell(c) for c in row])
    return buf.getvalue().encode("utf-8")


def results_hash_of(trades_csv: bytes, equity_csv: bytes) -> str:
    """Canonical `results_hash` of a run: sha256 over the sha256 of the canonical forms of
    `trades.csv`/`equity.csv` (`canonical_results_csv`: floats rounded to 10 significant
    digits, D-047). Chunk layouts that differ only at ULP level give
    the same hash; a float that straddles a 10th-digit rounding boundary still can differ.

    The run pipeline must use this function so `trdl runs verify --deep` can recompute it.
    """
    return sha256_json(
        {
            "equity_csv_sha256": sha256_bytes(canonical_results_csv(equity_csv)),
            "float_sig_digits": RESULTS_HASH_SIG_DIGITS,
            "trades_csv_sha256": sha256_bytes(canonical_results_csv(trades_csv)),
        }
    )


def counts_as_trial(run_kind: str, holdout_unlock_id: str | None) -> bool:
    """D-023 / M3 §5: only research runs of a distinct strategy count toward N."""
    return run_kind in TRIAL_RUN_KINDS and holdout_unlock_id is None


def _hash_value(value: Any) -> Any:
    if isinstance(value, dt.datetime):
        aware = value if value.tzinfo is not None else value.replace(tzinfo=dt.UTC)
        return aware.astimezone(dt.UTC).isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    return value


def row_hash(values: dict[str, Any]) -> str:
    """sha256 of the canonical JSON of every column except `row_hash` (and except M7 columns
    that are null, `_HASH_OMIT_IF_NULL`, so pre-M7 rows hash exactly as before)."""
    return sha256_json(
        {
            k: _hash_value(v)
            for k, v in values.items()
            if k != "row_hash" and not (v is None and k in _HASH_OMIT_IF_NULL)
        }
    )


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
    def _columns(con: duckdb.DuckDBPyConnection, table: str) -> list[tuple[str, str, bool]]:
        rows = con.execute(
            "SELECT column_name, data_type, is_nullable = 'YES' "
            "FROM information_schema.columns WHERE table_name = ? ORDER BY ordinal_position",
            [table],
        ).fetchall()
        return [(str(r[0]), str(r[1]), bool(r[2])) for r in rows]

    @classmethod
    def _ensure_schema(cls, con: duckdb.DuckDBPyConnection) -> None:
        """Create/validate tables and run the one-time, idempotent M3 chain migration."""
        con.execute("BEGIN TRANSACTION")
        try:
            for table, (base, extra) in _TABLES.items():
                con.execute(_ddl(table, base + extra))
                actual = cls._columns(con, table)
                full = [tuple(c) for c in base + extra]
                if actual[: len(base)] != [tuple(c) for c in base] or actual != full[: len(actual)]:
                    raise RunLogError(f"run log table {table!r} does not match the §11/M3 schema")
                for name, typ, _ in extra[len(actual) - len(base) :]:
                    con.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {name} {typ}")
                if cls._columns(con, table) != full:
                    raise RunLogError(f"run log table {table!r} does not match the §11/M3 schema")
            if cls._meta(con, "chain_migrated_at_utc") is None:
                cls._migrate_chain(con)
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise

    @staticmethod
    def _meta(con: duckdb.DuckDBPyConnection, key: str) -> str | None:
        row = con.execute("SELECT value FROM meta WHERE key = ?", [key]).fetchone()
        return None if row is None else str(row[0])

    @staticmethod
    def _set_meta(con: duckdb.DuckDBPyConnection, key: str, value: str) -> None:
        con.execute("DELETE FROM meta WHERE key = ?", [key])
        con.execute("INSERT INTO meta VALUES (?, ?)", [key, value])

    @classmethod
    def _migrate_chain(cls, con: duckdb.DuckDBPyConnection) -> None:
        """Chain every pre-M3 row once, in `(timestamp, id)` order (caller holds lock + txn)."""
        con.execute(
            "UPDATE runs SET run_kind = CASE WHEN holdout_unlock_id IS NULL "
            "THEN 'backtest' ELSE 'holdout' END WHERE run_kind IS NULL"
        )
        con.execute(
            "UPDATE runs SET counts_as_trial = (run_kind IN ('backtest', 'sweep', 'wf_summary') "
            "AND holdout_unlock_id IS NULL) WHERE counts_as_trial IS NULL"
        )
        for table in ("runs", "holdout_unlocks"):
            cols = [c[0] for c in _TABLES[table][0] + _TABLES[table][1]]
            # Rows that already carry a seq are never rewritten: if any exist here, `meta` was
            # removed after an earlier migration, which `verify` must flag rather than hide.
            chained = con.execute(
                f"SELECT seq, row_hash FROM {table} WHERE seq IS NOT NULL ORDER BY seq DESC"
            ).fetchall()
            if chained:
                cls._set_meta(con, f"migration_anomaly.{table}", f"{len(chained)} chained rows")
            prev, seq = (GENESIS_HASH, 0) if not chained else (chained[0][1], chained[0][0])
            rows = con.execute(
                f"SELECT {', '.join(cols)} FROM {table} WHERE seq IS NULL "
                f"ORDER BY {_CHAIN_ORDER[table]}"
            ).fetchall()
            for row in rows:
                seq += 1
                values = dict(zip(cols, row, strict=True))
                values.update(seq=seq, prev_row_hash=prev)
                values["row_hash"] = prev = row_hash(values)
                con.execute(
                    f"UPDATE {table} SET seq = ?, prev_row_hash = ?, row_hash = ? "
                    f"WHERE {_PK[table]} = ?",
                    [seq, values["prev_row_hash"], prev, values[_PK[table]]],
                )
            cls._set_meta(con, f"pre_chain_rows.{table}", str(len(rows)))
            if seq:
                cls._set_meta(con, f"head.{table}", f"{seq}:{prev}")
        cls._set_meta(con, "pre_chain_rows.evals", "0")
        cls._set_meta(con, "schema_version", SCHEMA_VERSION)
        cls._set_meta(con, "chain_migrated_at_utc", dt.datetime.now(dt.UTC).isoformat())

    @classmethod
    def _chain_insert(
        cls, con: duckdb.DuckDBPyConnection, table: str, values: dict[str, Any]
    ) -> dict[str, Any]:
        """Assign seq/prev_row_hash/row_hash, insert, advance the head (caller holds lock)."""
        head = cls._meta(con, f"head.{table}")
        seq, prev = (0, GENESIS_HASH) if head is None else head.split(":", 1)
        last = con.execute(f"SELECT max(seq) FROM {table}").fetchone()
        seq = max(int(seq), int(last[0]) if last and last[0] is not None else 0) + 1
        values.update(seq=seq, prev_row_hash=prev)
        values["row_hash"] = row_hash(values)
        cols = [c[0] for c in _TABLES[table][0] + _TABLES[table][1]]
        con.execute("BEGIN TRANSACTION")
        try:
            con.execute(
                f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [values[c] for c in cols],
            )
            cls._set_meta(con, f"head.{table}", f"{seq}:{values['row_hash']}")
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
        return values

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
        if run.run_kind not in RUN_KINDS:
            raise RunLogError(f"run_kind must be one of {RUN_KINDS}, got {run.run_kind!r}")
        if (run.run_kind == "component") != bool(run.parent_run_id):
            raise RunLogError("parent_run_id is required for, and only for, component runs")
        if run.status == "ok" and run.results_hash is None:
            raise RunLogError("ok runs need a results_hash")
        started = _to_naive_utc("started_at_utc", run.started_at_utc)
        if _to_naive_utc("finished_at_utc", run.finished_at_utc) < started:
            raise RunLogError("finished_at_utc is before started_at_utc")

    def append_run(self, run: RunInput) -> RunRecord:
        """Append one run; assigns `run_id`, `trial_number`, `seq`, `counts_as_trial` and the
        chain hashes under the file lock."""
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
                counts_as_trial=counts_as_trial(run.run_kind, run.holdout_unlock_id),
            )
            self._chain_insert(con, "runs", values)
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
            values: dict[str, Any] = {f.name: getattr(rec, f.name) for f in fields(UnlockRecord)}
            values["unlocked_at_utc"] = at
            self._chain_insert(con, "holdout_unlocks", values)
        return rec

    @staticmethod
    def _unlock_from_row(row: Sequence[Any]) -> UnlockRecord:
        rec = dict(zip((c[0] for c in UNLOCK_BASE_COLUMNS), row, strict=True))
        rec["unlocked_at_utc"] = _from_db_ts(rec["unlocked_at_utc"])
        return UnlockRecord(**rec)

    def get_unlock(self, strategy_hash: str) -> UnlockRecord | None:
        cols = ", ".join(c[0] for c in UNLOCK_BASE_COLUMNS)
        with self._locked(create=False) as con:
            if con is None:
                return None
            row = con.execute(
                f"SELECT {cols} FROM holdout_unlocks WHERE strategy_hash = ?", [strategy_hash]
            ).fetchone()
        return self._unlock_from_row(row) if row else None

    def list_unlocks(self) -> list[UnlockRecord]:
        cols = ", ".join(c[0] for c in UNLOCK_BASE_COLUMNS)
        with self._locked(create=False) as con:
            if con is None:
                return []
            rows = con.execute(f"SELECT {cols} FROM holdout_unlocks ORDER BY rowid").fetchall()
        return [self._unlock_from_row(r) for r in rows]

    # -- evals ------------------------------------------------------------------------------

    def append_eval(self, ev: EvalInput) -> EvalRecord:
        """Append one evaluation row (append-only; `eval_id` must be new)."""
        if ev.eval_kind not in EVAL_KINDS:
            raise RunLogError(f"eval_kind must be one of {EVAL_KINDS}, got {ev.eval_kind!r}")
        for name in ("eval_id", "strategy_hash", "display_name", "verdict", "code_git_sha"):
            if not getattr(ev, name):
                raise RunLogError(f"{name} must be non-empty")
        values: dict[str, Any] = {f.name: getattr(ev, f.name) for f in fields(EvalInput)}
        values["created_at_utc"] = _to_naive_utc("created_at_utc", ev.created_at_utc)
        with self._locked(create=True) as con:
            assert con is not None
            if con.execute("SELECT 1 FROM evals WHERE eval_id = ?", [ev.eval_id]).fetchone():
                raise RunLogError(f"eval_id already logged: {ev.eval_id}")
            self._chain_insert(con, "evals", values)
        stored = self.get_eval(ev.eval_id)
        assert stored is not None
        return stored

    @staticmethod
    def _eval_from_row(row: Sequence[Any]) -> EvalRecord:
        rec = dict(zip((c[0] for c in EVALS_COLUMNS), row, strict=True))
        rec["created_at_utc"] = _from_db_ts(rec["created_at_utc"])
        return EvalRecord(**rec)

    def get_eval(self, eval_id: str) -> EvalRecord | None:
        cols = ", ".join(c[0] for c in EVALS_COLUMNS)
        with self._locked(create=False) as con:
            if con is None:
                return None
            row = con.execute(f"SELECT {cols} FROM evals WHERE eval_id = ?", [eval_id]).fetchone()
        return self._eval_from_row(row) if row else None

    def list_evals(self) -> list[EvalRecord]:
        cols = ", ".join(c[0] for c in EVALS_COLUMNS)
        with self._locked(create=False) as con:
            if con is None:
                return []
            rows = con.execute(f"SELECT {cols} FROM evals ORDER BY seq").fetchall()
        return [self._eval_from_row(r) for r in rows]

    # -- ensembles (M7 §7a.2) ---------------------------------------------------------------

    def append_ensemble(
        self,
        ensemble_hash: str,
        canonical_text: str,
        registered_at_utc: dt.datetime,
        code_git_sha: str,
    ) -> EnsembleRecord:
        """Register an ensemble once; raises `DuplicateEnsembleError` if the hash exists."""
        if not re.fullmatch(r"[0-9a-f]{64}", ensemble_hash or ""):
            raise RunLogError("ensemble_hash must be 64 lowercase hex characters")
        if not canonical_text.strip():
            raise RunLogError("canonical_text must be non-empty")
        if not code_git_sha:
            raise RunLogError("code_git_sha must be non-empty")
        values: dict[str, Any] = {
            "ensemble_hash": ensemble_hash,
            "canonical_text": canonical_text,
            "registered_at_utc": _to_naive_utc("registered_at_utc", registered_at_utc),
            "code_git_sha": code_git_sha,
        }
        with self._locked(create=True) as con:
            assert con is not None
            dup = con.execute(
                "SELECT 1 FROM ensembles WHERE ensemble_hash = ?", [ensemble_hash]
            ).fetchone()
            if dup:
                raise DuplicateEnsembleError(f"ensemble already registered: {ensemble_hash}")
            self._chain_insert(con, "ensembles", values)
        stored = self.get_ensemble(ensemble_hash)
        assert stored is not None
        return stored

    @staticmethod
    def _ensemble_from_row(row: Sequence[Any]) -> EnsembleRecord:
        rec = dict(zip((c[0] for c in ENSEMBLES_COLUMNS), row, strict=True))
        rec["registered_at_utc"] = _from_db_ts(rec["registered_at_utc"])
        return EnsembleRecord(**rec)

    def get_ensemble(self, ensemble_hash: str) -> EnsembleRecord | None:
        cols = ", ".join(c[0] for c in ENSEMBLES_COLUMNS)
        with self._locked(create=False) as con:
            if con is None:
                return None
            row = con.execute(
                f"SELECT {cols} FROM ensembles WHERE ensemble_hash = ?", [ensemble_hash]
            ).fetchone()
        return self._ensemble_from_row(row) if row else None

    def list_ensembles(self) -> list[EnsembleRecord]:
        cols = ", ".join(c[0] for c in ENSEMBLES_COLUMNS)
        with self._locked(create=False) as con:
            if con is None:
                return []
            rows = con.execute(f"SELECT {cols} FROM ensembles ORDER BY seq").fetchall()
        return [self._ensemble_from_row(r) for r in rows]

    # -- verification -----------------------------------------------------------------------

    @classmethod
    def _verify_table(cls, con: duckdb.DuckDBPyConnection, table: str) -> ChainStatus:
        cols = [c[0] for c in _TABLES[table][0] + _TABLES[table][1]]
        rows = con.execute(
            f"SELECT {', '.join(cols)} FROM {table} ORDER BY seq NULLS LAST, rowid"
        ).fetchall()
        pre = int(cls._meta(con, f"pre_chain_rows.{table}") or 0)

        def status(broken: int | None, problem: str | None) -> ChainStatus:
            return ChainStatus(table, len(rows), pre, broken, problem)

        anomaly = cls._meta(con, f"migration_anomaly.{table}")
        if anomaly is not None:
            return status(1, f"chain metadata was rebuilt over existing chained rows ({anomaly})")
        prev, expected = GENESIS_HASH, 1
        for row in rows:
            values = dict(zip(cols, row, strict=True))
            seq = values["seq"]
            if seq is None:
                return status(0, f"row {values[_PK[table]]!r} has no seq (inserted outside API)")
            if seq != expected:
                return status(expected, f"seq {expected} missing (found {seq}): row deleted?")
            if values["prev_row_hash"] != prev:
                return status(seq, f"seq {seq}: prev_row_hash does not link to seq {seq - 1}")
            if row_hash(values) != values["row_hash"]:
                return status(seq, f"seq {seq}: row content does not match row_hash")
            prev, expected = values["row_hash"], expected + 1
        head = cls._meta(con, f"head.{table}")
        last = f"{expected - 1}:{prev}" if rows else None
        if head != last:
            return status(expected, f"chain head is {head!r} but rows end at {last!r}: tail edited")
        return status(None, None)

    def verify(
        self, *, deep: bool = False, runs_dir: Path | None = None, evals_dir: Path | None = None
    ) -> VerifyReport:
        """Recompute every row hash and link; `deep` also re-hashes run dirs and eval reports.

        `runs_dir` defaults to the run log's directory (`data/runs`), `evals_dir` to its
        sibling `evals` (`data/evals`). Missing artifact files are warnings, not mismatches.
        """
        with self._locked(create=False) as con:
            if con is None:
                return VerifyReport(chains=())
            chains = tuple(self._verify_table(con, t) for t in CHAINED_TABLES)
            migrated = self._meta(con, "chain_migrated_at_utc")
        if not deep:
            return VerifyReport(chains, chain_migrated_at_utc=migrated)
        runs_dir = runs_dir or self.path.parent
        evals_dir = evals_dir or self.path.parent.parent / "evals"
        problems: list[str] = []
        warnings: list[str] = []
        for run in self.list_runs():
            if run.status != "ok" or run.results_hash is None:
                continue
            d = runs_dir / run.run_id
            trades, equity = d / "trades.csv", d / "equity.csv"
            if not (trades.is_file() and equity.is_file()):
                warnings.append(f"run {run.run_id}: trades.csv/equity.csv missing")
                continue
            if results_hash_of(trades.read_bytes(), equity.read_bytes()) != run.results_hash:
                problems.append(f"run {run.run_id}: results_hash does not match run dir")
        for ev in self.list_evals():
            if ev.report_sha256 is None:
                continue
            report = evals_dir / ev.eval_id / EVAL_REPORT_FILE
            if not report.is_file():
                warnings.append(f"eval {ev.eval_id}: {EVAL_REPORT_FILE} missing")
            elif sha256_file(report) != ev.report_sha256:
                problems.append(f"eval {ev.eval_id}: report_sha256 does not match")
        return VerifyReport(chains, tuple(problems), tuple(warnings), migrated)
