"""Background jobs: records, validation, FIFO queue, one worker process (M6 spec §3).

Invariants:
- One heavy job at a time (8 GB RAM): `ProcessPoolExecutor(max_workers=1, mp_context=spawn)`;
  FIFO queue in the server process; at most `MAX_QUEUE` jobs *waiting* (more ⇒ `QueueFull`,
  HTTP 429).
- Job records live in `<data_dir>/dashboard/jobs/<job_id>.json`, written atomically (tmp +
  `os.replace`). While a job runs only the worker writes its record (progress); the server
  writes before dispatch and after the worker returns, so writes never interleave.
- Holdout: a request naming `holdout`, or dates reaching the holdout lock start, is refused
  (`HoldoutRefused`, HTTP 403) **before** anything is queued. `holdout_eval` cannot be
  submitted through `submit`/`build_record` at all: it exists only as the job
  `JobManager.submit_holdout_eval` creates, which only the holdout unlock view
  (`views/holdout.py`) calls right after a successful holdout-flow `unlock` — at most one
  such job per strategy hash, ever. The library (`run_holdout`) refuses without an unlock or
  on a second attempt, and the evaluator's holdout guard refuses as well.
- `screen` (D-065 stage 1, `trdl eval screen`) runs on the development period only.
- Cancel: a flag file `<job_id>.cancel`, checked by the worker's progress hook (⇒
  `JobCancelled`). If the worker has not returned `CANCEL_GRACE_S` after the request, its
  process is terminated, the pool recreated and the job marked `cancelled`. A cancelled job
  never deletes or fabricates run-log rows; whatever the library already logged stays.
- Server start marks records left `queued`/`running` as `interrupted`.
- Error messages are scrubbed (`Scrubber`) before they are stored.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import os
import re
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from trdl.config import Secret, Settings
from trdl.safeguards.periods import PeriodError, effective_periods, holdout_lock_start

KINDS = (
    "check_data",
    "backtest",
    "eval",
    "screen",
    "holdout_eval",
    "runs_verify",
    "quality_report",
)
RULE_KINDS = frozenset({"backtest", "eval", "screen"})
STATUSES = ("queued", "running", "done", "failed", "cancelled", "interrupted")
TERMINAL = frozenset({"done", "failed", "cancelled", "interrupted"})
PERIOD_ALIASES = {"dev": "dev", "val": "val", "validation": "val", "research": "research"}
MAX_QUEUE = 5
THROTTLE_S = 0.5
CANCEL_GRACE_S = 10.0
JOB_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$")
_DATE_RANGE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})$")
MAX_PARAMS = 64

# --------------------------------------------------------------------------------- errors


class JobError(Exception):
    """Base for request errors; `status` is the HTTP status the API returns."""

    status = 400


class InvalidJob(JobError):
    status = 422


class HoldoutRefused(JobError):
    status = 403


class QueueFull(JobError):
    status = 429


class JobNotFound(JobError):
    status = 404


# --------------------------------------------------------------------------------- records


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def new_job_id() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(4)


class JobStore:
    """`<dir>/<job_id>.json` records + `<job_id>.cancel` flags. Ids are validated (no paths)."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory

    def path(self, job_id: str) -> Path:
        if not JOB_ID_RE.fullmatch(job_id):
            raise JobNotFound("unknown job")
        return self.dir / f"{job_id}.json"

    def cancel_flag(self, job_id: str) -> Path:
        self.path(job_id)
        return self.dir / f"{job_id}.cancel"

    def read(self, job_id: str) -> dict[str, Any]:
        p = self.path(job_id)
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise JobNotFound("unknown job") from None

    def write(self, rec: Mapping[str, Any]) -> None:
        p = self.path(str(rec["job_id"]))
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(rec, indent=1, sort_keys=True, default=str), encoding="utf-8")
        os.replace(tmp, p)

    def update(self, job_id: str, **fields: Any) -> dict[str, Any]:
        rec = self.read(job_id)
        rec.update(fields)
        self.write(rec)
        return rec

    def list(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Newest first (ids sort by creation time)."""
        if not self.dir.is_dir():
            return []
        ids = sorted(
            (p.stem for p in self.dir.glob("*.json") if JOB_ID_RE.fullmatch(p.stem)),
            reverse=True,
        )
        out = []
        for i in ids[:limit] if limit else ids:
            try:
                out.append(self.read(i))
            except (JobNotFound, ValueError):
                continue
        return out


def public(rec: Mapping[str, Any]) -> dict[str, Any]:
    """The record as shown by the API (without the rule source snapshot)."""
    return {k: v for k, v in rec.items() if k != "rule_source"}


# --------------------------------------------------------------------------------- validation


def _parse_date(s: str) -> dt.date:
    try:
        return dt.date.fromisoformat(s)
    except ValueError:
        raise InvalidJob(f"invalid date {s!r}") from None


def check_period(period: Any, environ: Mapping[str, str] | None = None) -> str:
    """Canonical period (`dev`, `val`, `research` or `YYYY-MM-DD..YYYY-MM-DD`).

    Raises `HoldoutRefused` for `holdout` or any range reaching the holdout lock start, and
    `InvalidJob` for anything else that is not a valid period."""
    try:
        periods, _ = effective_periods(environ=environ)
    except PeriodError as e:
        raise InvalidJob(f"period configuration error: {type(e).__name__}") from None
    lock = holdout_lock_start(periods)
    if isinstance(period, Mapping):
        start, end = period.get("start"), period.get("end")
        if not isinstance(start, str) or not isinstance(end, str):
            raise InvalidJob("period range needs 'start' and 'end' dates")
        period = f"{start}..{end}"
    if not isinstance(period, str) or not period:
        raise InvalidJob("missing period")
    p = period.strip().lower()
    if "holdout" in p:
        raise HoldoutRefused(
            "holdout periods cannot be run from here; holdout evaluation exists only through "
            "the holdout unlock flow (D-006)"
        )
    if p in PERIOD_ALIASES:
        name = PERIOD_ALIASES[p]
        end = periods["val" if name == "research" else name][1]
        if end is None or end >= lock:
            raise HoldoutRefused(f"period {name} reaches the holdout (from {lock})")
        return name
    m = _DATE_RANGE.fullmatch(p)
    if not m:
        raise InvalidJob("period must be dev, validation, research or YYYY-MM-DD..YYYY-MM-DD")
    start, end = _parse_date(m.group(1)), _parse_date(m.group(2))
    if end < start:
        raise InvalidJob("period end is before its start")
    if end >= lock or start >= lock:
        raise HoldoutRefused(f"dates {start}..{end} touch the holdout (from {lock})")
    return f"{start.isoformat()}..{end.isoformat()}"


def _check_params(params: Any) -> dict[str, str]:
    if params is None or params == "":
        return {}
    from trdl.dashboard.views.rules import parse_params

    if not isinstance(params, str | Mapping):
        raise InvalidJob("'params' must be an object or 'k=v, ...' text")
    out, bad = parse_params(params)
    if bad:
        raise InvalidJob("; ".join(d.message for d in bad))
    if len(out) > MAX_PARAMS or any(len(k) > 64 or len(v) > 64 for k, v in out.items()):
        raise InvalidJob("too many or too long params")
    return out


def build_record(
    settings: Settings,
    kind: Any,
    rule_name: Any = None,
    params: Any = None,
    period: Any = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate a submission and return the new `queued` record (not yet stored)."""
    if kind == "holdout_eval":
        raise HoldoutRefused("holdout_eval jobs are created only by the holdout unlock flow")
    if kind not in KINDS:
        raise InvalidJob(f"kind must be one of {[k for k in KINDS if k != 'holdout_eval']}")
    rec: dict[str, Any] = {
        "job_id": new_job_id(),
        "kind": kind,
        "status": "queued",
        "created_utc": utc_now(),
        "started_utc": None,
        "finished_utc": None,
        "rule_name": None,
        "rule_sha256": None,
        "params": {},
        "period": None,
        "progress": {"phase": "queued", "done": 0, "total": 0, "message": ""},
        "result": None,
        "error": None,
    }
    if kind in RULE_KINDS:
        # Period first: a holdout request is refused before anything else is looked at.
        rec["period"] = check_period(period, environ)
        if kind == "eval" and rec["period"] != "research":
            raise InvalidJob("eval jobs run on the research period (dev + validation)")
        if kind == "screen" and rec["period"] != "dev":
            raise InvalidJob("screen jobs run on the development period only (D-065)")
        from trdl.dashboard.views.rules import find_rule, valid_name

        if not isinstance(rule_name, str) or not valid_name(rule_name):
            raise InvalidJob("missing or invalid rule_name")
        rule = find_rule(settings, rule_name)
        if rule is None:
            raise InvalidJob(f"rule {rule_name} not found")
        source = rule.text if rule.text.endswith("\n") else rule.text + "\n"
        rec.update(
            rule_name=rule_name,
            rule_sha256=hashlib.sha256(source.encode("utf-8")).hexdigest(),
            rule_source=source,
            params=_check_params(params),
        )
    elif period not in (None, ""):
        raise InvalidJob(f"{kind} jobs take no period")
    elif kind == "runs_verify":
        rec["params"] = {"deep": "true"} if str(_check_params(params).get("deep")) == "true" else {}
    return rec


# --------------------------------------------------------------------------------- manager


def settings_spec(settings: Settings) -> dict[str, Any]:
    """Picklable settings for the worker: secrets are never sent (the worker reloads them)."""
    return {
        f.name: (
            None if isinstance(getattr(settings, f.name), Secret) else getattr(settings, f.name)
        )
        for f in dataclasses.fields(settings)
    }


@dataclasses.dataclass
class _Running:
    job_id: str
    future: Future[dict[str, Any]]
    cancel_at: float | None = None


class JobManager:
    """FIFO queue + one spawned worker process. Thread-safe; call `shutdown()` when done.

    `handlers` (tests) maps a kind to a ``"module:function"`` reference the worker imports in
    place of the built-in handler."""

    def __init__(
        self,
        settings: Settings,
        store: JobStore,
        *,
        environ: Mapping[str, str] | None = None,
        scrub: Callable[[Any], str] = str,
        handlers: Mapping[str, str] | None = None,
        max_queue: int = MAX_QUEUE,
        cancel_grace: float = CANCEL_GRACE_S,
        throttle: float = THROTTLE_S,
        poll: float = 0.05,
    ) -> None:
        self.settings = settings
        self.store = store
        self.environ = environ
        self.scrub = scrub
        self.handlers = dict(handlers or {})
        self.max_queue = max_queue
        self.cancel_grace = cancel_grace
        self.throttle = throttle
        self.poll = poll
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._queue: deque[str] = deque()
        self._running: _Running | None = None
        self._pool: ProcessPoolExecutor | None = None
        self._thread: threading.Thread | None = None
        self.interrupted = self.recover()

    @classmethod
    def for_settings(cls, settings: Settings, **kw: Any) -> JobManager:
        d = settings.ensure_writable(settings.data_dir / "dashboard" / "jobs")
        return cls(settings, JobStore(d), **kw)

    # ------------------------------------------------------------------ public
    def recover(self) -> list[str]:
        """Mark records left `queued`/`running` (a previous server) as `interrupted`."""
        out = []
        for rec in self.store.list():
            if rec.get("status") in ("queued", "running"):
                rec.update(status="interrupted", finished_utc=utc_now())
                self.store.write(rec)
                out.append(rec["job_id"])
        return out

    def submit(
        self, kind: Any, rule_name: Any = None, params: Any = None, period: Any = None
    ) -> dict[str, Any]:
        rec = build_record(self.settings, kind, rule_name, params, period, self.environ)
        with self._lock:
            if len(self._queue) >= self.max_queue:
                raise QueueFull(f"queue full ({self.max_queue} jobs waiting); try again later")
            self.store.write(rec)
            self._queue.append(rec["job_id"])
            self._ensure_thread()
        self._wake.set()
        return public(rec)

    def submit_holdout_eval(
        self, strategy_hash: str, unlock_id: str, display_name: str = ""
    ) -> dict[str, Any]:
        """Queue THE holdout evaluation of a just-unlocked strategy.

        Called only by the holdout unlock view after the holdout-flow `unlock` succeeded. Refuses
        (`HoldoutRefused`) if any `holdout_eval` job for this hash was ever created, so a
        successful unlock yields exactly one job. Not subject to the queue limit (the unlock
        has already been recorded; it must not be left without its job). The worker re-checks
        the unlock and `run_holdout` refuses second attempts."""
        from trdl.safeguards.holdout import HoldoutError, validate_strategy_hash

        try:
            validate_strategy_hash(strategy_hash)
        except HoldoutError as e:
            raise InvalidJob(str(e)) from None
        if not isinstance(unlock_id, str) or not unlock_id:
            raise InvalidJob("missing unlock id")
        rec: dict[str, Any] = {
            "job_id": new_job_id(),
            "kind": "holdout_eval",
            "status": "queued",
            "created_utc": utc_now(),
            "started_utc": None,
            "finished_utc": None,
            "rule_name": None,
            "display_name": display_name or None,
            "rule_sha256": None,
            "params": {},
            "period": "holdout",
            "strategy_hash": strategy_hash,
            "unlock_id": unlock_id,
            "progress": {"phase": "queued", "done": 0, "total": 0, "message": ""},
            "result": None,
            "error": None,
        }
        with self._lock:
            if self.holdout_jobs(strategy_hash):
                raise HoldoutRefused(
                    f"a holdout evaluation job for {strategy_hash} already exists "
                    "(one per unlock, D-022)"
                )
            self.store.write(rec)
            self._queue.append(rec["job_id"])
            self._ensure_thread()
        self._wake.set()
        return public(rec)

    def holdout_jobs(self, strategy_hash: str) -> list[dict[str, Any]]:
        """Every `holdout_eval` job record ever created for `strategy_hash` (newest first)."""
        return [
            public(r)
            for r in self.store.list()
            if r.get("kind") == "holdout_eval" and r.get("strategy_hash") == strategy_hash
        ]

    def get(self, job_id: str) -> dict[str, Any]:
        return public(self.store.read(job_id))

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        return [public(r) for r in self.store.list(limit)]

    def queued(self) -> list[str]:
        with self._lock:
            return list(self._queue)

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Cancel a queued job at once; flag a running one (hard stop after the grace)."""
        with self._lock:
            rec = self.store.read(job_id)
            if rec["status"] in TERMINAL:
                return public(rec)
            if job_id in self._queue:
                self._queue.remove(job_id)
                rec.update(status="cancelled", finished_utc=utc_now())
                self.store.write(rec)
                return public(rec)
            if self._running is not None and self._running.job_id == job_id:
                self.store.cancel_flag(job_id).touch()
                if self._running.cancel_at is None:
                    self._running.cancel_at = time.monotonic()
            self._wake.set()
            return public(self.store.read(job_id))

    def shutdown(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        with self._lock:
            self._kill_pool()

    def wait(self, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
        """Block until the job is terminal (tests, CLI)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rec = self.store.read(job_id)
            if rec["status"] in TERMINAL:
                return public(rec)
            time.sleep(0.02)
        raise TimeoutError(f"job {job_id} not finished after {timeout}s")

    # ------------------------------------------------------------------ internals
    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="trdl-jobs", daemon=True)
            self._thread.start()

    def _pool_get(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
        return self._pool

    def _kill_pool(self) -> None:
        pool, self._pool = self._pool, None
        if pool is None:
            return
        procs = list(getattr(pool, "_processes", {}).values())
        for p in procs:
            if p.is_alive():
                p.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
        for p in procs:
            p.join(timeout=5)

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                self._tick()
            self._wake.wait(self.poll)
            self._wake.clear()

    def _tick(self) -> None:
        r = self._running
        if r is not None:
            if r.future.done():
                self._finish(r)
            elif r.cancel_at is not None and time.monotonic() - r.cancel_at >= self.cancel_grace:
                self._kill_pool()
                self._finalise(r.job_id, {"status": "cancelled", "forced": True})
            return
        if self._queue:
            self._start(self._queue.popleft())

    def _start(self, job_id: str) -> None:
        from trdl.dashboard.worker import run_job

        rec = self.store.update(
            job_id,
            status="running",
            started_utc=utc_now(),
            progress={"phase": "starting", "done": 0, "total": 0, "message": ""},
        )
        try:
            fut = self._pool_get().submit(
                run_job,
                str(self.store.dir),
                job_id,
                settings_spec(self.settings),
                self.handlers.get(rec["kind"]),
                self.throttle,
            )
        except Exception as e:  # noqa: BLE001 - broken pool: recreate next time
            self._kill_pool()
            self._finalise(job_id, {"status": "failed", "error": _err(e)})
            return
        self._running = _Running(job_id, fut)

    def _finish(self, r: _Running) -> None:
        try:
            out = r.future.result()
        except BrokenProcessPool as e:
            self._kill_pool()
            out = {"status": "cancelled"} if r.cancel_at else {"status": "failed", "error": _err(e)}
        except Exception as e:  # noqa: BLE001
            out = {"status": "failed", "error": _err(e)}
        self._finalise(r.job_id, out)

    def _finalise(self, job_id: str, out: Mapping[str, Any]) -> None:
        self._running = None
        rec = self.store.read(job_id)
        status = out.get("status", "failed")
        rec.update(status=status if status in TERMINAL else "failed", finished_utc=utc_now())
        if out.get("result") is not None:
            rec["result"] = out["result"]
        if out.get("error"):
            e = out["error"]
            rec["error"] = {
                "type": str(e.get("type", "Error")),
                "message": self.scrub(e.get("message", "")),
            }
        if out.get("forced"):
            rec["progress"] = {
                **rec.get("progress", {}),
                "message": "worker terminated after cancel",
            }
        self.store.write(rec)
        flag = self.store.cancel_flag(job_id)
        flag.unlink(missing_ok=True)


def _err(e: BaseException) -> dict[str, str]:
    return {"type": type(e).__name__, "message": str(e)}


__all__ = [
    "CANCEL_GRACE_S",
    "KINDS",
    "MAX_QUEUE",
    "TERMINAL",
    "HoldoutRefused",
    "InvalidJob",
    "JobError",
    "JobManager",
    "JobNotFound",
    "JobStore",
    "QueueFull",
    "build_record",
    "check_period",
]
