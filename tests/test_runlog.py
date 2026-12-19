"""T-RL-1 and run log acceptance tests for the append-only DuckDB run log."""

from __future__ import annotations

import dataclasses
import datetime as dt
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import duckdb
import pytest

from trdl import cli
from trdl.config import RawRootWriteError, Settings, load_settings
from trdl.data.paths import DataPaths
from trdl.hashing import canonical_json
from trdl.safeguards.runlog import (
    RUNS_COLUMNS,
    UNLOCK_COLUMNS,
    CodeVersion,
    DuplicateUnlockError,
    RunInput,
    RunLog,
    RunLogError,
    RunRecord,
    UnlockRecord,
    code_git_sha,
)

T0 = dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.UTC)
SECRET = "SENTINEL-runlog-s3cr3t-77"


def make_run(**over: object) -> RunInput:
    base: dict[str, object] = dict(
        started_at_utc=T0,
        finished_at_utc=T0 + dt.timedelta(seconds=7),
        status="ok",
        research_family="sma_dip",
        strategy_name="sma_dip",
        strategy_hash="h" * 64,
        rule_text="buy when close < 0.9 * sma20",
        params_json=canonical_json({"dip": 0.1, "sma": 20}),
        engine_config_json=canonical_json({"costs_enabled": True}),
        period_name="dev",
        code_git_sha="nogit",
        code_dirty=True,
        start_date=dt.date(2016, 12, 8),
        end_date=dt.date(2022, 12, 31),
        data_snapshot_hash="d" * 64,
        results_hash="abcdef0123456789" + "0" * 48,
        n_trades=12,
        metrics_json=canonical_json({"sharpe": 0.5}),
    )
    base.update(over)
    return RunInput(**base)  # type: ignore[arg-type]


@dataclasses.dataclass(frozen=True)
class FakeUnlock:
    unlock_id: str = "U1"
    strategy_hash: str = "h" * 64
    strategy_name: str = "sma_dip"
    reason: str = "final evaluation"
    unlocked_at_utc: dt.datetime = T0
    code_git_sha: str = "nogit"


@pytest.fixture
def log(tmp_path: Path) -> RunLog:
    return RunLog(tmp_path / "runs" / "runlog.duckdb")


# --- T-RL-1 -----------------------------------------------------------------------------------


def test_t_rl_1_every_status_appended_with_all_columns(log: RunLog) -> None:
    ok = log.append_run(make_run())
    err = log.append_run(
        make_run(status="error", results_hash=None, n_trades=None, metrics_json=None, error="boom")
    )
    ref = log.append_run(
        make_run(
            status="refused_holdout",
            period_name="holdout",
            start_date=dt.date(2025, 1, 1),
            end_date=dt.date(2026, 12, 17),
            results_hash=None,
            n_trades=None,
            metrics_json=None,
        )
    )
    runs = log.list_runs()
    assert [r.run_id for r in runs] == [ok.run_id, err.run_id, ref.run_id]
    assert [r.status for r in runs] == ["ok", "error", "refused_holdout"]
    assert runs[0] == ok
    assert ok.run_id == "20260102T030405Z-abcdef01"
    assert ok.started_at_utc == T0 and ok.started_at_utc.tzinfo is not None
    assert ok.params_json == canonical_json({"dip": 0.1, "sma": 20})
    assert ok.start_date == dt.date(2016, 12, 8) and ok.code_dirty is True
    assert err.error == "boom" and err.run_id.startswith("20260102T030405Z-")
    assert len(err.run_id.split("-")[1]) == 8
    # Every §11 column is present on the record.
    assert [f.name for f in dataclasses.fields(RunRecord)] == [c[0] for c in RUNS_COLUMNS]


def test_t_rl_1_trial_number_counts_prior_ok_runs_per_family(log: RunLog) -> None:
    trials = [log.append_run(make_run(results_hash=f"{i:064x}")).trial_number for i in range(3)]
    assert trials == [1, 2, 3]
    # error/refused runs don't advance the count but are numbered as the next trial
    e = log.append_run(make_run(status="error", results_hash=None, error="x"))
    assert e.trial_number == 4
    assert log.append_run(make_run(results_hash="f" * 64)).trial_number == 4
    other = log.append_run(make_run(research_family="other", results_hash="e" * 64))
    assert other.trial_number == 1
    assert [r.trial_number for r in log.list_runs(family="other")] == [1]
    assert len(log.list_runs(family="sma_dip")) == 5


def test_t_rl_1_no_update_or_delete_api() -> None:
    public = {n for n in dir(RunLog) if not n.startswith("_")}
    assert public == {
        "append_run",
        "list_runs",
        "get_run",
        "append_unlock",
        "get_unlock",
        "list_unlocks",
        "from_settings",
        "append_eval",  # run-log chain
        "get_eval",
        "list_evals",
        "verify",
        "append_ensemble",  # ensemble registry
        "get_ensemble",
        "list_ensembles",
    }
    for n in public:
        assert not n.startswith(("update", "delete", "remove", "set", "clear", "drop"))


# --- schema -------------------------------------------------------------------------------


def test_tables_created_idempotently_with_exact_columns(log: RunLog) -> None:
    log.append_run(make_run())
    log.append_run(make_run(results_hash="1" * 64))  # reopen: CREATE IF NOT EXISTS is a no-op
    RunLog(log.path).list_runs()
    con = duckdb.connect(str(log.path), read_only=True)
    try:
        for table, cols in (("runs", RUNS_COLUMNS), ("holdout_unlocks", UNLOCK_COLUMNS)):
            got = con.execute(
                "SELECT column_name, data_type, is_nullable = 'YES' FROM information_schema.columns"
                " WHERE table_name = ? ORDER BY ordinal_position",
                [table],
            ).fetchall()
            assert got == [tuple(c) for c in cols]
        assert con.execute("SELECT count(*) FROM runs").fetchone() == (2,)
    finally:
        con.close()


def test_exact_spec_column_names() -> None:
    assert [c[0] for c in RUNS_COLUMNS] == [
        "run_id", "started_at_utc", "finished_at_utc", "status", "research_family",
        "trial_number", "strategy_name", "strategy_hash", "rule_text", "params_json",
        "engine_config_json", "period_name", "start_date", "end_date",
        "period_override_reason", "holdout_unlock_id", "data_snapshot_hash", "code_git_sha",
        "code_dirty", "results_hash", "n_trades", "metrics_json", "error",
        # run-log chain (M3 spec §3): appended after the §11 columns
        "seq", "run_kind", "eval_id", "counts_as_trial", "rule_body_hash",
        "prev_row_hash", "row_hash",
        "parent_run_id",  # ensemble registry
    ]  # fmt: skip
    assert [c[0] for c in UNLOCK_COLUMNS] == [
        "unlock_id", "strategy_hash", "strategy_name", "reason", "unlocked_at_utc",
        "code_git_sha", "seq", "prev_row_hash", "row_hash",
    ]  # fmt: skip


def test_mismatched_existing_schema_rejected(tmp_path: Path) -> None:
    p = tmp_path / "runlog.duckdb"
    con = duckdb.connect(str(p))
    con.execute("CREATE TABLE runs (run_id VARCHAR)")
    con.close()
    with pytest.raises(RunLogError, match="schema"):
        RunLog(p).list_runs()


def test_reads_on_missing_db_create_nothing(tmp_path: Path) -> None:
    log = RunLog(tmp_path / "nope" / "runlog.duckdb")
    assert log.list_runs() == [] and log.get_run("x") is None
    assert log.get_unlock("h") is None and log.list_unlocks() == []
    assert not (tmp_path / "nope").exists()


# --- validation -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "over",
    [
        {"status": "weird"},
        {"params_json": '{"sma": 20, "dip": 0.1}'},
        {"engine_config_json": "not json"},
        {"metrics_json": '{ "a":1}'},
        {"started_at_utc": dt.datetime(2026, 1, 1)},
        {"finished_at_utc": T0 - dt.timedelta(seconds=1)},
        {"research_family": ""},
        {"results_hash": None},  # ok run without results
    ],
)
def test_invalid_input_rejected_and_nothing_written(log: RunLog, over: dict) -> None:
    with pytest.raises(RunLogError):
        log.append_run(make_run(**over))
    assert log.list_runs() == []


def test_non_utc_timestamps_normalized(log: RunLog) -> None:
    est = dt.timezone(dt.timedelta(hours=-5))
    r = log.append_run(make_run(started_at_utc=T0.astimezone(est)))
    assert r.started_at_utc == T0 and r.run_id.startswith("20260102T030405Z")


def test_run_id_collision_gets_random_suffix(log: RunLog) -> None:
    a = log.append_run(make_run())
    b = log.append_run(make_run())  # same second, same results_hash
    assert a.run_id != b.run_id and b.run_id.startswith("20260102T030405Z-")


def test_error_text_scrubbed_and_truncated(tmp_path: Path, raw_root: Path) -> None:
    settings = load_settings(
        env_file=tmp_path / "missing.env",
        environ={
            "TRDL_RAW_ROOT": str(raw_root),
            "TRDL_DATA_DIR": str(tmp_path / "data"),
            "MASSIVE_API_KEY": SECRET,
        },
    )
    log = RunLog.from_settings(settings)
    assert log.path == DataPaths.from_settings(settings).runlog
    assert SECRET not in repr(log)
    r = log.append_run(
        make_run(status="error", results_hash=None, error=f"GET ?apiKey={SECRET} 401" + "x" * 9000)
    )
    assert r.error is not None and SECRET not in r.error and "apiKey=***" in r.error
    assert len(r.error) < 4100


def test_refuses_path_under_raw_root(raw_root: Path) -> None:
    with pytest.raises(RawRootWriteError):
        RunLog(raw_root / "runs" / "runlog.duckdb", raw_root=raw_root)
    assert list(raw_root.iterdir()) == []


# --- holdout unlocks ----------------------------------------------------------------------


def test_unlock_append_get_and_once_per_hash(log: RunLog) -> None:
    assert log.get_unlock("h" * 64) is None
    rec = log.append_unlock(FakeUnlock())
    assert isinstance(rec, UnlockRecord)
    assert log.get_unlock("h" * 64) == rec
    with pytest.raises(DuplicateUnlockError):
        log.append_unlock(FakeUnlock(unlock_id="U2"))
    log.append_unlock(FakeUnlock(unlock_id="U3", strategy_hash="g" * 64))
    assert [u.unlock_id for u in log.list_unlocks()] == ["U1", "U3"]
    assert log.list_runs() == []


@pytest.mark.parametrize(
    "over",
    [{"reason": "  "}, {"strategy_hash": ""}, {"unlocked_at_utc": dt.datetime(2026, 1, 1)}],
)
def test_unlock_validation(log: RunLog, over: dict) -> None:
    with pytest.raises(RunLogError):
        log.append_unlock(FakeUnlock(**over))  # type: ignore[arg-type]
    assert log.list_unlocks() == []


# --- concurrency --------------------------------------------------------------------------

_CHILD = textwrap.dedent(
    """
    import datetime as dt, sys
    from pathlib import Path
    from trdl.hashing import canonical_json
    from trdl.safeguards.runlog import RunInput, RunLog
    log = RunLog(Path(sys.argv[1]))
    worker = int(sys.argv[2])
    t = dt.datetime(2026, 1, 2, tzinfo=dt.UTC)
    for i in range(5):
        log.append_run(RunInput(
            started_at_utc=t, finished_at_utc=t, status="ok", research_family="fam",
            strategy_name="s", strategy_hash="h", rule_text="r", params_json="{}",
            engine_config_json="{}", period_name="dev", code_git_sha="nogit", code_dirty=True,
            results_hash=f"{worker:02d}{i:02d}" + "0" * 60, n_trades=0,
        ))
    """
)


def test_concurrent_process_appends_are_serialized(log: RunLog) -> None:
    procs = [
        subprocess.Popen([sys.executable, "-c", _CHILD, str(log.path), str(w)]) for w in range(4)
    ]
    assert all(p.wait(timeout=120) == 0 for p in procs)
    runs = log.list_runs(family="fam")
    assert len(runs) == 20
    assert sorted(r.trial_number for r in runs) == list(range(1, 21))
    assert len({r.run_id for r in runs}) == 20


# --- code_git_sha -------------------------------------------------------------------------


def test_code_git_sha_no_git(tmp_path: Path) -> None:
    assert code_git_sha(tmp_path) == CodeVersion("nogit", True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_code_git_sha_clean_and_dirty(tmp_path: Path) -> None:
    def git(*a: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=bot", "-c", "user.email=example@example.com", *a],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    assert code_git_sha(tmp_path) == CodeVersion("nogit", True)  # repo without commits
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    sha, dirty = code_git_sha(tmp_path)
    assert len(sha) == 40 and dirty is False
    (tmp_path / "notes.txt").write_text("outside src")  # changes outside src/ don't count
    assert code_git_sha(tmp_path).dirty is False
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    assert code_git_sha(tmp_path) == CodeVersion(sha, True)
    git("checkout", "--", "src/a.py")
    (tmp_path / "src" / "new.py").write_text("")  # untracked in src counts
    assert code_git_sha(tmp_path).dirty is True


# --- CLI ----------------------------------------------------------------------------------


@pytest.fixture
def cli_env(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> RunLog:
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    return RunLog.from_settings(settings)


def test_cli_runs_list_and_show(cli_env: RunLog, capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["runs", "list"]) == 0
    assert "no runs" in capsys.readouterr().out
    a = cli_env.append_run(make_run())
    b = cli_env.append_run(make_run(research_family="other", results_hash="9" * 64))
    assert cli.main(["runs", "list"]) == 0
    out = capsys.readouterr().out
    assert a.run_id in out and b.run_id in out and out.splitlines()[0].startswith("run_id")
    assert cli.main(["runs", "list", "--family", "other"]) == 0
    out = capsys.readouterr().out
    assert b.run_id in out and a.run_id not in out
    assert cli.main(["runs", "show", a.run_id]) == 0
    out = capsys.readouterr().out
    assert f"run_id: {a.run_id}" in out and "trial_number: 1" in out and "error: \n" in out


def test_cli_runs_show_missing_and_config_error(
    cli_env: RunLog, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cli.main(["runs", "show", "nope"]) == 1
    assert "run not found" in capsys.readouterr().err
    monkeypatch.delenv("TRDL_RAW_ROOT")
    assert cli.main(["runs", "list"]) == 1
    assert "TRDL_RAW_ROOT" in capsys.readouterr().err
