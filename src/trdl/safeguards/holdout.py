"""Holdout lock (spec §11, D-006).

Invariants:
- A strategy hash may be unlocked at most once; unlocks are only ever appended (run log
  `holdout_unlocks` table), never removed.
- `HoldoutLock.require` is the single gate the engine calls before running: a period that
  touches the holdout without an unlock row for *exactly* the running strategy hash raises
  `HoldoutError` and appends a `refused_holdout` run row. Any change to rule text, params or
  engine config changes the hash and so needs a new unlock.
- `assert_read_allowed` is the store's independent (defense-in-depth) check on read ranges.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from trdl.data.paths import utc_stamp
from trdl.safeguards.periods import PeriodSpec, holdout_lock_start
from trdl.safeguards.runlog import DuplicateUnlockError, RunInput, UnlockLike

_HASH_RE = re.compile(r"[0-9a-f]{64}")
REFUSED = "refused_holdout"


class HoldoutError(Exception):
    """Holdout access refused, or an invalid/duplicate unlock."""


@dataclass(frozen=True)
class HoldoutUnlock:
    """One `holdout_unlocks` row."""

    unlock_id: str
    strategy_hash: str
    strategy_name: str
    reason: str
    unlocked_at_utc: dt.datetime
    code_git_sha: str

    @classmethod
    def from_row(cls, row: UnlockLike) -> HoldoutUnlock:
        return cls(
            unlock_id=row.unlock_id,
            strategy_hash=row.strategy_hash,
            strategy_name=row.strategy_name,
            reason=row.reason,
            unlocked_at_utc=row.unlocked_at_utc,
            code_git_sha=row.code_git_sha,
        )


class HoldoutStore(Protocol):
    """The slice of `runlog.RunLog` the lock needs (lets tests use an in-memory fake)."""

    def append_unlock(self, unlock: UnlockLike) -> UnlockLike: ...
    def get_unlock(self, strategy_hash: str) -> UnlockLike | None: ...
    def list_unlocks(self) -> list[UnlockLike]: ...
    def append_run(self, run: RunInput) -> object: ...


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _default_git_sha() -> str:
    from trdl.config import find_project_root
    from trdl.safeguards.runlog import code_git_sha

    return code_git_sha(find_project_root()).sha


def validate_strategy_hash(strategy_hash: str) -> str:
    """Return the hash if it is 64 lowercase hex chars (sha256), else raise `HoldoutError`."""
    if not isinstance(strategy_hash, str) or not _HASH_RE.fullmatch(strategy_hash):
        raise HoldoutError("strategy hash must be 64 lowercase hex characters (sha256)")
    return strategy_hash


class HoldoutLock:
    """Unlock and gate holdout access through an append-only store."""

    def __init__(
        self,
        runlog: HoldoutStore,
        *,
        clock: Callable[[], dt.datetime] = _utcnow,
        git_sha: Callable[[], str] = _default_git_sha,
    ) -> None:
        self._log = runlog
        self._clock = clock
        self._git_sha = git_sha

    def unlock(
        self, strategy_hash: str, reason: str, strategy_name: str = "unspecified"
    ) -> HoldoutUnlock:
        """Append an unlock for `strategy_hash`. Raises `HoldoutError` if already unlocked."""
        validate_strategy_hash(strategy_hash)
        if not isinstance(reason, str) or not reason.strip():
            raise HoldoutError("unlock reason must be non-empty")
        if not strategy_name or not strategy_name.strip():
            raise HoldoutError("strategy name must be non-empty")
        if self._log.get_unlock(strategy_hash) is not None:
            raise HoldoutError(f"holdout already unlocked for strategy hash {strategy_hash}")
        now = self._clock()
        unlock = HoldoutUnlock(
            unlock_id=f"HU-{utc_stamp(now)}-{strategy_hash[:8]}",
            strategy_hash=strategy_hash,
            strategy_name=strategy_name.strip(),
            reason=reason.strip(),
            unlocked_at_utc=now,
            code_git_sha=self._git_sha(),
        )
        try:
            stored = self._log.append_unlock(unlock)
        except DuplicateUnlockError:
            raise HoldoutError(
                f"holdout already unlocked for strategy hash {strategy_hash}"
            ) from None
        return HoldoutUnlock.from_row(stored)

    def get(self, strategy_hash: str) -> HoldoutUnlock | None:
        row = self._log.get_unlock(strategy_hash)
        return HoldoutUnlock.from_row(row) if row is not None else None

    def unlocks(self) -> list[HoldoutUnlock]:
        return [HoldoutUnlock.from_row(r) for r in self._log.list_unlocks()]

    def require(
        self, period: PeriodSpec, strategy_hash: str, run: RunInput
    ) -> HoldoutUnlock | None:
        """Gate a run. Returns the unlock (or `None` if the period does not touch holdout).

        `run` describes the attempted run (strategy, params, config, code version); on refusal
        it is logged with `status="refused_holdout"`, the period fields of `period`, and an
        error message, then `HoldoutError` is raised.
        """
        if run.strategy_hash != strategy_hash:
            raise HoldoutError("run.strategy_hash does not match the strategy hash being gated")
        if not period.touches_holdout:
            return None
        unlock = self.get(strategy_hash) if _HASH_RE.fullmatch(strategy_hash) else None
        if unlock is not None:
            return unlock
        msg = (
            f"period {period.name!r} ({period.start}..{period.end}) touches the holdout and "
            f"strategy hash {strategy_hash} has no holdout unlock"
        )
        now = self._clock()
        self._log.append_run(
            dataclasses.replace(
                run,
                status=REFUSED,
                started_at_utc=min(run.started_at_utc, now),
                finished_at_utc=now,
                period_name=period.name,
                start_date=period.start,
                end_date=period.end,
                period_override_reason=period.override_reason,
                holdout_unlock_id=None,
                results_hash=None,
                n_trades=None,
                metrics_json=None,
                error=msg,
            )
        )
        raise HoldoutError(msg)


def assert_read_allowed(
    end: dt.date,
    unlock: HoldoutUnlock | UnlockLike | None,
    strategy_hash: str | None,
    lock_start: dt.date | None = None,
) -> None:
    """Store-side check: reads up to `end` may include holdout dates only with a matching unlock.

    `lock_start` (e.g. an overridden, earlier holdout start) can only move the boundary
    earlier: the effective boundary is `min(lock_start, default holdout start)`, so passing a
    later date cannot open holdout data. Raises `HoldoutError` if `end >= boundary` and
    `unlock` is missing or was issued for a different strategy hash. `end` must be a
    `datetime.date`, not a `datetime`.
    """
    if isinstance(end, dt.datetime) or not isinstance(end, dt.date):
        raise HoldoutError(f"read end must be a datetime.date, got {type(end).__name__}")
    boundary = holdout_lock_start()
    if lock_start is not None:
        boundary = min(boundary, lock_start)
    if end < boundary:
        return
    if unlock is None:
        raise HoldoutError(f"read through {end} reaches the holdout ({boundary}) without unlock")
    if strategy_hash is None or unlock.strategy_hash != strategy_hash:
        raise HoldoutError("holdout unlock was issued for a different strategy hash")
