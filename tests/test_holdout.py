"""Periods + holdout lock (spec §11; T-HO-1 library level, T-HO-3)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path

import polars as pl
import pytest

from trdl import cli
from trdl.config import EngineConfig
from trdl.hashing import canonical_json, sha256_json
from trdl.safeguards.holdout import (
    HoldoutError,
    HoldoutLock,
    HoldoutUnlock,
    assert_read_allowed,
    validate_strategy_hash,
)
from trdl.safeguards.periods import (
    OVERRIDE_ENV,
    PERIODS,
    PeriodError,
    holdout_lock_start,
    latest_calendar_session,
    resolve_period,
)
from trdl.safeguards.runlog import DuplicateUnlockError, RunInput, RunLog, UnlockLike

LATEST = dt.date(2026, 12, 17)
T0 = dt.datetime(2026, 12, 18, 12, 0, tzinfo=dt.UTC)


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


class FakeLog:
    """In-memory stand-in for `RunLog` (the `HoldoutStore` protocol)."""

    def __init__(self) -> None:
        self.unlocks: list[UnlockLike] = []
        self.runs: list[RunInput] = []

    def append_unlock(self, unlock: UnlockLike) -> UnlockLike:
        if any(u.strategy_hash == unlock.strategy_hash for u in self.unlocks):
            raise DuplicateUnlockError("dup")
        self.unlocks.append(unlock)
        return unlock

    def get_unlock(self, strategy_hash: str) -> UnlockLike | None:
        return next((u for u in self.unlocks if u.strategy_hash == strategy_hash), None)

    def list_unlocks(self) -> list[UnlockLike]:
        return list(self.unlocks)

    def append_run(self, run: RunInput) -> RunInput:
        self.runs.append(run)
        return run


def shash(params: dict | None = None, cfg: EngineConfig | None = None) -> str:
    """Spec §9 formula: sha256(canonical_json({name, version, rule_text, params, engine_cfg}))."""
    return sha256_json(
        {
            "name": "sma-dip",
            "version": 1,
            "rule_text": "buy dips below sma20",
            "params": params if params is not None else {"take_profit": 0.06, "stop_loss": 0.03},
            "engine_cfg": (cfg or EngineConfig()).to_dict(),
        }
    )


def run_input(strategy_hash: str) -> RunInput:
    return RunInput(
        started_at_utc=T0,
        finished_at_utc=T0,
        status="ok",
        research_family="sma-dip",
        strategy_name="sma-dip",
        strategy_hash=strategy_hash,
        rule_text="buy dips below sma20",
        params_json=canonical_json({"take_profit": 0.06}),
        engine_config_json=canonical_json({"initial_cash": 100000.0}),
        period_name="pending",
        code_git_sha="nogit",
        code_dirty=True,
    )


def lock(log: object) -> HoldoutLock:
    return HoldoutLock(log, clock=lambda: T0, git_sha=lambda: "deadbeef")  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------
# periods
# --------------------------------------------------------------------------------------------


def test_named_periods_match_d005() -> None:
    dev = resolve_period("dev", latest_session=LATEST)
    assert (dev.start, dev.end, dev.touches_holdout) == (
        dt.date(2016, 12, 8),
        dt.date(2022, 12, 31),
        False,
    )
    val = resolve_period("val")  # closed period: no latest_session needed
    assert (val.start, val.end, val.touches_holdout) == (
        dt.date(2023, 1, 1),
        dt.date(2024, 12, 31),
        False,
    )
    assert dev.override_reason is None


def test_holdout_end_is_latest_session() -> None:
    p = resolve_period("holdout", latest_session=LATEST)
    assert (p.start, p.end, p.touches_holdout) == (dt.date(2025, 1, 1), LATEST, True)
    with pytest.raises(PeriodError, match="latest_session"):
        resolve_period("holdout")


def test_custom_range_touches_holdout_by_end() -> None:
    before = resolve_period(start="2020-01-01", end="2024-12-31")
    assert before.name == "custom" and not before.touches_holdout
    edge = resolve_period(start="2020-01-01", end="2025-01-01")
    assert edge.touches_holdout
    open_end = resolve_period(start=dt.date(2024, 6, 1), latest_session=LATEST)
    assert open_end.end == LATEST and open_end.touches_holdout


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"name": "dev", "start": "2020-01-01"},
        {"name": "dev", "end": "2020-01-01"},
        {"name": "nope"},
        {"start": "2020-02-01", "end": "2020-01-01"},
        {"start": "2020-13-01", "end": "2021-01-01"},
    ],
)
def test_bad_period_requests(kwargs: dict) -> None:
    with pytest.raises(PeriodError):
        resolve_period(**kwargs, latest_session=LATEST)


def test_holdout_empty_when_data_ends_before_it() -> None:
    with pytest.raises(PeriodError, match="empty"):
        resolve_period("holdout", latest_session=dt.date(2020, 1, 1))


def test_override_requires_reason_and_is_carried() -> None:
    env = {OVERRIDE_ENV: json.dumps({"dev": ["2017-01-01", "2021-12-31"]})}
    with pytest.raises(PeriodError, match="reason"):
        resolve_period("dev", environ=env)
    with pytest.raises(PeriodError, match="reason"):
        resolve_period("dev", environ=env, override_reason="   ")
    p = resolve_period("dev", environ=env, override_reason="shorter dev for test")
    assert (p.start, p.end) == (dt.date(2017, 1, 1), dt.date(2021, 12, 31))
    assert p.override_reason == "shorter dev for test"
    # reason may also live in the JSON itself; every resolved period carries it
    env2 = {OVERRIDE_ENV: json.dumps({"dev": ["2017-01-01", "2021-12-31"], "reason": "r1"})}
    assert resolve_period("val", environ=env2).override_reason == "r1"


def test_reason_without_override_rejected() -> None:
    with pytest.raises(PeriodError, match="not set"):
        resolve_period("dev", environ={}, override_reason="why")


def test_override_reads_process_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        OVERRIDE_ENV, json.dumps({"val": ["2023-02-01", "2024-12-31"], "reason": "x"})
    )
    assert resolve_period("val").start == dt.date(2023, 2, 1)


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "[1, 2]",
        "{}",
        json.dumps({"bogus": ["2017-01-01", "2018-01-01"]}),
        json.dumps({"dev": ["2017-01-01"]}),
        json.dumps({"dev": ["2018-01-01", "2017-01-01"]}),
        json.dumps({"dev": ["2016-12-08", "2023-06-30"]}),  # overlaps val
        json.dumps({"holdout": ["2025-01-01", "2026-01-01"]}),  # holdout end must be open
        json.dumps({"dev": [20170101, "2018-01-01"]}),
    ],
)
def test_bad_overrides_rejected(payload: str) -> None:
    with pytest.raises(PeriodError):
        resolve_period("dev", environ={OVERRIDE_ENV: payload}, override_reason="r")


def test_override_cannot_move_holdout_lock_later() -> None:
    env = {
        OVERRIDE_ENV: json.dumps(
            {"val": ["2023-01-01", "2025-06-30"], "holdout": ["2025-07-01", None], "reason": "r"}
        )
    }
    val = resolve_period("val", environ=env)
    assert val.end == dt.date(2025, 6, 30)
    assert val.touches_holdout  # still locked from the default 2025-01-01
    earlier = {OVERRIDE_ENV: json.dumps({"holdout": ["2024-12-31", None], "reason": "r"})}
    with pytest.raises(PeriodError):  # overlaps val's default end
        resolve_period("val", environ=earlier)
    assert holdout_lock_start() == PERIODS["holdout"][0]


def test_override_moving_holdout_earlier_extends_lock() -> None:
    env = {
        OVERRIDE_ENV: json.dumps(
            {"val": ["2023-01-01", "2024-06-30"], "holdout": ["2024-07-01", None], "reason": "r"}
        )
    }
    p = resolve_period(start="2024-01-01", end="2024-08-01", environ=env)
    assert p.touches_holdout


def test_latest_calendar_session(tmp_path: Path) -> None:
    path = tmp_path / "calendar.parquet"
    with pytest.raises(PeriodError, match="not built"):
        latest_calendar_session(path)
    pl.DataFrame({"session": [dt.date(2025, 3, 3), dt.date(2025, 3, 4)]}).write_parquet(path)
    assert latest_calendar_session(path) == dt.date(2025, 3, 4)
    pl.DataFrame({"session": pl.Series([], dtype=pl.Date)}).write_parquet(path)
    with pytest.raises(PeriodError, match="empty"):
        latest_calendar_session(path)


# --------------------------------------------------------------------------------------------
# holdout lock (fake store)
# --------------------------------------------------------------------------------------------


def test_ho1_refused_without_unlock_logs_row() -> None:
    log = FakeLog()
    h = shash()
    period = resolve_period("holdout", latest_session=LATEST)
    with pytest.raises(HoldoutError, match="no holdout unlock"):
        lock(log).require(period, h, run_input(h))
    assert len(log.runs) == 1
    row = log.runs[0]
    assert row.status == "refused_holdout"
    assert (row.period_name, row.start_date, row.end_date) == ("holdout", period.start, LATEST)
    assert row.strategy_hash == h and row.error and row.results_hash is None


def test_ho1_custom_range_into_holdout_refused() -> None:
    log = FakeLog()
    h = shash()
    with pytest.raises(HoldoutError):
        lock(log).require(resolve_period(start="2024-01-01", end="2025-01-02"), h, run_input(h))
    assert [r.status for r in log.runs] == ["refused_holdout"]


def test_non_holdout_period_passes_without_logging() -> None:
    log = FakeLog()
    h = shash()
    assert lock(log).require(resolve_period("val"), h, run_input(h)) is None
    assert log.runs == []


def test_unlocked_hash_allowed() -> None:
    log = FakeLog()
    h = shash()
    u = lock(log).unlock(h, "final check of frozen sma-dip", "sma-dip")
    got = lock(log).require(resolve_period("holdout", latest_session=LATEST), h, run_input(h))
    assert got == u
    assert log.runs == []


def test_require_rejects_mismatched_run_hash() -> None:
    with pytest.raises(HoldoutError, match="does not match"):
        lock(FakeLog()).require(resolve_period("val"), shash(), run_input("0" * 64))


def test_ho3_unlock_twice_rejected_and_logged_with_reason() -> None:
    log = FakeLog()
    h = shash()
    u = lock(log).unlock(h, "  frozen after val  ", "sma-dip")
    assert u.reason == "frozen after val"
    assert u.strategy_hash == h and u.code_git_sha == "deadbeef" and u.unlocked_at_utc == T0
    assert u.unlock_id == f"HU-20261218T120000Z-{h[:8]}"
    with pytest.raises(HoldoutError, match="already unlocked"):
        lock(log).unlock(h, "again", "sma-dip")
    assert len(log.unlocks) == 1


def test_ho3_store_level_duplicate_maps_to_holdout_error() -> None:
    """Race: get_unlock saw nothing but the store refuses the append."""

    class Racy(FakeLog):
        def get_unlock(self, strategy_hash: str) -> UnlockLike | None:
            return None

    log = Racy()
    h = shash()
    lock(log).unlock(h, "first")
    with pytest.raises(HoldoutError, match="already unlocked"):
        lock(log).unlock(h, "second")


def test_ho3_any_param_or_engine_change_needs_new_unlock() -> None:
    log = FakeLog()
    base = shash()
    lock(log).unlock(base, "frozen")
    holdout = resolve_period("holdout", latest_session=LATEST)
    variants = [
        shash(params={"take_profit": 0.07, "stop_loss": 0.03}),
        shash(cfg=EngineConfig(max_participation=0.02)),
        shash(cfg=EngineConfig(costs_enabled=False)),
    ]
    assert len({base, *variants}) == 4
    for h in variants:
        with pytest.raises(HoldoutError):
            lock(log).require(holdout, h, run_input(h))
    assert len(log.runs) == 3
    assert lock(log).require(holdout, base, run_input(base)) is not None


@pytest.mark.parametrize("bad", ["", "abc", "A" * 64, "g" * 64, "0" * 63])
def test_unlock_rejects_bad_hash(bad: str) -> None:
    with pytest.raises(HoldoutError, match="64 lowercase hex"):
        validate_strategy_hash(bad)
    with pytest.raises(HoldoutError):
        lock(FakeLog()).unlock(bad, "reason")


@pytest.mark.parametrize("reason", ["", "   "])
def test_unlock_requires_reason(reason: str) -> None:
    with pytest.raises(HoldoutError, match="reason"):
        lock(FakeLog()).unlock(shash(), reason)


def test_assert_read_allowed() -> None:
    h = shash()
    u = HoldoutUnlock("HU-x", h, "sma-dip", "r", T0, "nogit")
    assert_read_allowed(dt.date(2024, 12, 31), None, h)  # before holdout: fine
    with pytest.raises(HoldoutError):
        assert_read_allowed(dt.date(2025, 1, 1), None, h)
    with pytest.raises(HoldoutError, match="different strategy"):
        assert_read_allowed(dt.date(2025, 1, 1), u, shash(params={}))
    with pytest.raises(HoldoutError, match="different strategy"):
        assert_read_allowed(dt.date(2025, 1, 1), u, None)
    assert_read_allowed(dt.date(2026, 1, 1), u, h)
    with pytest.raises(HoldoutError):
        assert_read_allowed(dt.date(2024, 8, 1), None, h, lock_start=dt.date(2024, 7, 1))


# --------------------------------------------------------------------------------------------
# real RunLog + CLI
# --------------------------------------------------------------------------------------------


def test_with_real_runlog(tmp_path: Path) -> None:
    log = RunLog(tmp_path / "runs" / "runlog.duckdb")
    h = shash()
    holdout = resolve_period("holdout", latest_session=LATEST)
    with pytest.raises(HoldoutError):
        lock(log).require(holdout, h, run_input(h))
    (row,) = log.list_runs()
    assert row.status == "refused_holdout" and row.period_name == "holdout"
    assert row.end_date == LATEST and row.error
    u = lock(log).unlock(h, "frozen", "sma-dip")
    with pytest.raises(HoldoutError, match="already unlocked"):
        lock(log).unlock(h, "again", "sma-dip")
    assert lock(log).require(holdout, h, run_input(h)) == u
    assert lock(log).unlocks() == [u]


@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch, raw_root: Path, data_dir: Path) -> Path:
    monkeypatch.setenv("TRDL_RAW_ROOT", str(raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(data_dir))
    return data_dir


def test_cli_unlock_and_status(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    h = shash()
    assert cli.main(["holdout", "status"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "holdout: 2025-01-01 .. latest (unknown" in out and "unlocks: 0" in out

    argv = ["holdout", "unlock", "--strategy-hash", h, "--reason", "frozen after val"]
    # The CLI unlock needs a frozen record (`trdl rule freeze`); full CLI flow in
    # tests/test_holdout_flow.py. The append-only lock API itself is unchanged:
    assert cli.main([*argv, "--strategy-name", "sma-dip"]) == cli.EXIT_HOLDOUT
    assert "no frozen rule" in capsys.readouterr().err
    log = RunLog(cli_env / "runs" / "runlog.duckdb")
    HoldoutLock(log, git_sha=lambda: "c0ffee").unlock(h, "frozen after val", "sma-dip")
    assert cli.main(argv) == cli.EXIT_HOLDOUT

    cal = cli_env / "parquet" / "calendar.parquet"
    cal.parent.mkdir(parents=True)
    pl.DataFrame({"session": [LATEST]}).write_parquet(cal)
    assert cli.main(["holdout", "status"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert f"latest ({LATEST})" in out and "unlocks: 1" in out and "frozen after val" in out
    unlocks = RunLog(cli_env / "runs" / "runlog.duckdb").list_unlocks()
    assert [u.strategy_name for u in unlocks] == ["sma-dip"]


def test_cli_unlock_bad_hash(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["holdout", "unlock", "--strategy-hash", "xyz", "--reason", "r"])
    assert rc == cli.EXIT_HOLDOUT
    assert "64 lowercase hex" in capsys.readouterr().err


def test_cli_status_bad_override(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(OVERRIDE_ENV, json.dumps({"dev": ["2017-01-01", "2021-12-31"]}))
    assert cli.main(["holdout", "status"]) == cli.EXIT_OTHER
    assert "reason" in capsys.readouterr().err


def test_holdout_unlock_dataclass_replace_is_frozen() -> None:
    u = HoldoutUnlock("HU-x", shash(), "s", "r", T0, "nogit")
    with pytest.raises(dataclasses.FrozenInstanceError):
        u.reason = "changed"  # type: ignore[misc]


def test_review_read_check_lock_start_cannot_move_later() -> None:
    # a later lock_start must not open holdout dates (bypass route).
    h = shash()
    with pytest.raises(HoldoutError):
        assert_read_allowed(dt.date(2025, 6, 1), None, h, lock_start=dt.date(2026, 1, 1))


def test_review_datetimes_rejected_not_truncated() -> None:
    with pytest.raises(HoldoutError):
        assert_read_allowed(dt.datetime(2025, 6, 1), None, shash())  # type: ignore[arg-type]
    with pytest.raises(PeriodError):
        resolve_period(start="2024-01-01", end=dt.datetime(2025, 6, 1), environ={})
