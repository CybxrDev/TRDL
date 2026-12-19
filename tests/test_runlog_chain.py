"""T-RL-CHAIN-1 / T-RL-CHAIN-2 (M3 spec §3, D-024): run-log hash chain, migration, verify."""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

import duckdb
import pytest

from trdl import cli
from trdl.config import Settings
from trdl.hashing import canonical_json, sha256_bytes
from trdl.safeguards.runlog import (
    GENESIS_HASH,
    RUN_KINDS,
    RUNS_BASE_COLUMNS,
    RUNS_COLUMNS,
    UNLOCK_BASE_COLUMNS,
    EvalInput,
    RunInput,
    RunLog,
    RunLogError,
    counts_as_trial,
    results_hash_of,
    row_hash,
)

T0 = dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.UTC)


def make_run(i: int = 0, **over: object) -> RunInput:
    base: dict[str, object] = dict(
        started_at_utc=T0 + dt.timedelta(minutes=i),
        finished_at_utc=T0 + dt.timedelta(minutes=i, seconds=7),
        status="ok",
        research_family="fam",
        strategy_name="sma_dip",
        strategy_hash=f"{i:064x}",
        rule_text="buy dips",
        params_json=canonical_json({"dip": 0.1}),
        engine_config_json=canonical_json({"costs": True}),
        period_name="dev",
        code_git_sha="nogit",
        code_dirty=True,
        start_date=dt.date(2017, 1, 3),
        end_date=dt.date(2022, 12, 30),
        results_hash=f"{i + 1:08x}" + "0" * 56,
        n_trades=10 + i,
    )
    base.update(over)
    return RunInput(**base)  # type: ignore[arg-type]


@dataclasses.dataclass(frozen=True)
class Unlock:
    unlock_id: str
    strategy_hash: str
    strategy_name: str = "sma_dip"
    reason: str = "final"
    unlocked_at_utc: dt.datetime = T0
    code_git_sha: str = "abc"


def make_eval(eid: str = "E1", **over: object) -> EvalInput:
    base: dict[str, object] = dict(
        eval_id=eid,
        created_at_utc=T0,
        eval_kind="research",
        strategy_hash="a" * 64,
        display_name="sma dip",
        verdict="PROMISING",
        code_git_sha="abc",
        code_dirty=False,
        report_sha256="f" * 64,
        n_trials_raw=3,
    )
    base.update(over)
    return EvalInput(**base)  # type: ignore[arg-type]


@pytest.fixture
def log(tmp_path: Path) -> RunLog:
    return RunLog(tmp_path / "runs" / "runlog.duckdb")


def sql(log: RunLog, query: str, params: list[object] | None = None) -> list[tuple]:
    con = duckdb.connect(str(log.path))
    try:
        return con.execute(query, params or []).fetchall()
    finally:
        con.close()


def chain(log: RunLog, table: str):  # -> status of that table
    return {c.table: c for c in log.verify().chains}[table]


# --- T-RL-CHAIN-1: chain built on append ------------------------------------------------------


def test_chain_built_on_append_for_every_table(log: RunLog) -> None:
    runs = [log.append_run(make_run(i)) for i in range(3)]
    assert [r.seq for r in runs] == [1, 2, 3]
    assert runs[0].prev_row_hash == GENESIS_HASH
    assert [r.prev_row_hash for r in runs[1:]] == [r.row_hash for r in runs[:-1]]
    rec = dataclasses.asdict(runs[1])
    rec["started_at_utc"] = rec["started_at_utc"].replace(tzinfo=None)  # stored naive UTC
    assert row_hash(rec) == runs[1].row_hash  # hash = every column except row_hash
    log.append_unlock(Unlock("U1", "1" * 64))
    log.append_unlock(Unlock("U2", "2" * 64))
    e1, e2 = log.append_eval(make_eval("E1")), log.append_eval(make_eval("E2"))
    assert (e1.seq, e1.prev_row_hash, e2.seq, e2.prev_row_hash) == (1, GENESIS_HASH, 2, e1.row_hash)
    assert [e.eval_id for e in log.list_evals()] == ["E1", "E2"]
    assert sql(log, "SELECT seq FROM holdout_unlocks ORDER BY seq") == [(1,), (2,)]
    rep = log.verify()
    assert rep.ok and [c.n_rows for c in rep.chains] == [3, 2, 2, 0]  # + ensembles
    assert all(c.first_broken_seq is None and c.n_pre_chain == 0 for c in rep.chains)
    assert rep.chain_migrated_at_utc is not None


_EDITS = {  # column -> SQL expression producing a different value
    "VARCHAR": "coalesce({c}, '') || 'x'",
    "TIMESTAMP": "{c} + INTERVAL 1 SECOND",
    "DATE": "coalesce({c}, DATE '2000-01-01') + 1",
    "BOOLEAN": "NOT coalesce({c}, false)",
    "INTEGER": "coalesce({c}, 0) + 1",
    "BIGINT": "coalesce({c}, 0) + 100",
}


@pytest.mark.parametrize("col,typ", [(c, t) for c, t, _ in RUNS_COLUMNS])
def test_editing_any_runs_column_breaks_chain_at_that_seq(log: RunLog, col: str, typ: str) -> None:
    for i in range(3):
        log.append_run(make_run(i))
    sql(log, f"UPDATE runs SET {col} = {_EDITS[typ].format(c=col)} WHERE seq = 2")
    st = chain(log, "runs")
    assert st.problem is not None and st.first_broken_seq == 2
    assert not log.verify().ok


@pytest.mark.parametrize(
    "table,col", [("holdout_unlocks", "reason"), ("holdout_unlocks", "strategy_hash"),
                  ("evals", "verdict"), ("evals", "n_trials_raw")]
)  # fmt: skip
def test_editing_unlocks_and_evals_detected(log: RunLog, table: str, col: str) -> None:
    log.append_unlock(Unlock("U1", "1" * 64))
    log.append_unlock(Unlock("U2", "2" * 64))
    log.append_eval(make_eval("E1"))
    log.append_eval(make_eval("E2"))
    expr = f"{col} || 'x'" if col != "n_trials_raw" else f"{col} + 1"
    sql(log, f"UPDATE {table} SET {col} = {expr} WHERE seq = 1")
    assert chain(log, table).first_broken_seq == 1


def test_deleting_middle_and_tail_rows_detected(log: RunLog, tmp_path: Path) -> None:
    for i in range(4):
        log.append_run(make_run(i))
    sql(log, "DELETE FROM runs WHERE seq = 2")
    st = chain(log, "runs")
    assert st.first_broken_seq == 2 and "missing" in (st.problem or "")
    other = RunLog(tmp_path / "b" / "runlog.duckdb")
    for i in range(3):
        other.append_run(make_run(i))
    sql(other, "DELETE FROM runs WHERE seq = 3")
    st = chain(other, "runs")
    assert st.first_broken_seq == 3 and "tail" in (st.problem or "")


def test_appends_after_tail_deletion_do_not_heal_the_gap(log: RunLog) -> None:
    for i in range(3):
        log.append_run(make_run(i))
    sql(log, "DELETE FROM runs WHERE seq = 3")
    assert log.append_run(make_run(9)).seq == 4
    assert chain(log, "runs").first_broken_seq == 3


def test_row_inserted_outside_api_detected(log: RunLog) -> None:
    rec = log.append_run(make_run(0))
    names = [c[0] for c in RUNS_BASE_COLUMNS]
    row = sql(log, f"SELECT {', '.join(names)} FROM runs")[0]
    vals = dict(zip(names, row, strict=True)) | {"run_id": rec.run_id + "-forged"}
    sql(log, f"INSERT INTO runs ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
        [vals[n] for n in names])  # fmt: skip
    assert chain(log, "runs").first_broken_seq == 0


def test_forged_chain_continuation_is_caught_by_head(log: RunLog) -> None:
    """Re-hashing an edited tail row correctly still disagrees with the stored head."""
    for i in range(2):
        log.append_run(make_run(i))
    cols = [c[0] for c in RUNS_COLUMNS]
    row = dict(zip(cols, sql(log, f"SELECT {', '.join(cols)} FROM runs WHERE seq = 2")[0],
                   strict=True))  # fmt: skip
    row["n_trades"] = 999
    sql(log, "UPDATE runs SET n_trades = 999, row_hash = ? WHERE seq = 2", [row_hash(row)])
    st = chain(log, "runs")
    assert st.first_broken_seq == 3 and "head" in (st.problem or "")


# --- T-RL-CHAIN-1: migration of a pre-M3 database ---------------------------------------------


def _ddl(table: str, cols: tuple[tuple[str, str, bool], ...]) -> str:
    body = ", ".join(f"{n} {t}{'' if null else ' NOT NULL'}" for n, t, null in cols)
    return f"CREATE TABLE {table} ({body})"


def build_pre_m3_db(path: Path) -> None:
    """Exactly the run log schema (§11 columns only, no meta/evals) with 3 runs + 1 unlock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(_ddl("runs", RUNS_BASE_COLUMNS))
    con.execute(_ddl("holdout_unlocks", UNLOCK_BASE_COLUMNS))
    t = T0.replace(tzinfo=None)
    n = len(RUNS_BASE_COLUMNS)
    for rid, minutes, unlock_id, status in (
        ("r-c", 5, None, "ok"),  # inserted first but started last
        ("r-a", 0, None, "ok"),
        ("r-b", 0, "U1", "ok"),  # same start as r-a -> ordered by run_id
    ):
        start = t + dt.timedelta(minutes=minutes)
        con.execute(
            f"INSERT INTO runs VALUES ({', '.join('?' * n)})",
            [rid, start, start, status, "fam", 1, "s", "h" * 64, "r", "{}", "{}", "dev",
             None, None, None, unlock_id, None, "nogit", True, "0" * 64, 1, None, None],
        )  # fmt: skip
    con.execute("INSERT INTO holdout_unlocks VALUES ('U1', ?, 's', 'why', ?, 'abc')", ["h" * 64, t])
    con.close()


def test_migration_chains_existing_rows_once(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "runlog.duckdb"
    build_pre_m3_db(path)
    log = RunLog(path)
    runs = {r.run_id: r for r in log.list_runs()}
    assert {k: r.seq for k, r in runs.items()} == {"r-a": 1, "r-b": 2, "r-c": 3}
    assert runs["r-a"].prev_row_hash == GENESIS_HASH
    assert runs["r-b"].prev_row_hash == runs["r-a"].row_hash
    assert (runs["r-a"].run_kind, runs["r-a"].counts_as_trial) == ("backtest", True)
    assert (runs["r-b"].run_kind, runs["r-b"].counts_as_trial) == ("holdout", False)
    rep = log.verify()
    assert rep.ok and rep.chain_migrated_at_utc is not None
    assert {c.table: c.n_pre_chain for c in rep.chains} == {
        "runs": 3, "holdout_unlocks": 1, "evals": 0, "ensembles": 0,
    }  # fmt: skip
    meta = dict(sql(log, "SELECT key, value FROM meta"))
    assert meta["schema_version"] == "3" and "chain_migrated_at_utc" in meta

    snapshot = sql(log, "SELECT run_id, seq, row_hash FROM runs ORDER BY seq")
    RunLog(path).list_runs()  # idempotent: second open changes nothing
    assert sql(log, "SELECT run_id, seq, row_hash FROM runs ORDER BY seq") == snapshot
    assert dict(sql(log, "SELECT key, value FROM meta")) == meta
    new = log.append_run(make_run(0))
    assert (new.seq, new.prev_row_hash) == (4, runs["r-c"].row_hash)
    assert log.append_unlock(Unlock("U2", "2" * 64)) and chain(log, "holdout_unlocks").n_rows == 2
    assert log.verify().ok


def test_removing_meta_does_not_allow_silent_rechain(log: RunLog) -> None:
    for i in range(2):
        log.append_run(make_run(i))
    sql(log, "DROP TABLE meta")
    st = chain(log, "runs")
    assert st.problem is not None and "rebuilt" in st.problem


def test_incompatible_existing_schema_still_rejected(tmp_path: Path) -> None:
    p = tmp_path / "runlog.duckdb"
    con = duckdb.connect(str(p))
    con.execute(_ddl("runs", RUNS_BASE_COLUMNS))
    con.execute("ALTER TABLE runs ADD COLUMN bogus VARCHAR")
    con.close()
    with pytest.raises(RunLogError, match="schema"):
        RunLog(p).list_runs()


# --- T-RL-CHAIN-2: counts_as_trial derived from run_kind ----------------------------------------


def test_counts_as_trial_derived_from_run_kind(log: RunLog) -> None:
    expected = {"backtest": True, "sweep": True, "wf_summary": True}
    for i, kind in enumerate(RUN_KINDS):
        # ensemble registry: component runs need a parent
        parent = "R0" if kind == "component" else None
        rec = log.append_run(make_run(i, run_kind=kind, eval_id="E1", parent_run_id=parent))
        assert rec.run_kind == kind and rec.eval_id == "E1"
        assert rec.counts_as_trial is expected.get(kind, False)
        assert counts_as_trial(kind, None) is expected.get(kind, False)
    bound = log.append_run(make_run(50, holdout_unlock_id="U1"))  # holdout-bound: never a trial
    assert bound.run_kind == "backtest" and bound.counts_as_trial is False
    assert log.verify().ok


def test_callers_cannot_set_counts_as_trial_or_bad_kind(log: RunLog) -> None:
    assert "counts_as_trial" not in {f.name for f in dataclasses.fields(RunInput)}
    with pytest.raises(TypeError):
        make_run(0, counts_as_trial=False)
    with pytest.raises(RunLogError, match="run_kind"):
        log.append_run(make_run(0, run_kind="research"))
    assert log.list_runs() == []


def test_rule_body_hash_and_default_kind(log: RunLog) -> None:
    rec = log.append_run(make_run(0, rule_body_hash="b" * 64))
    assert (rec.run_kind, rec.rule_body_hash, rec.counts_as_trial) == ("backtest", "b" * 64, True)


# --- evals -------------------------------------------------------------------------------------


def test_append_eval_validation_and_append_only(log: RunLog) -> None:
    log.append_eval(make_eval("E1"))
    with pytest.raises(RunLogError, match="already"):
        log.append_eval(make_eval("E1"))
    with pytest.raises(RunLogError, match="eval_kind"):
        log.append_eval(make_eval("E2", eval_kind="final"))
    with pytest.raises(RunLogError, match="verdict"):
        log.append_eval(make_eval("E3", verdict=""))
    with pytest.raises(RunLogError, match="timezone"):
        log.append_eval(make_eval("E4", created_at_utc=dt.datetime(2026, 1, 1)))
    assert [e.eval_id for e in log.list_evals()] == ["E1"]
    assert log.get_eval("nope") is None


# --- verify --deep and CLI ---------------------------------------------------------------------


def test_deep_verify_rehashes_artifacts(log: RunLog, tmp_path: Path) -> None:
    trades, equity = b"trade_id,x\n1,2\n", b"date,equity\n2017-01-03,100000.0\n"
    run = log.append_run(make_run(0, results_hash=results_hash_of(trades, equity)))
    missing = log.append_run(make_run(1))
    log.append_run(make_run(2, status="error", results_hash=None, error="boom"))
    d = log.path.parent / run.run_id
    d.mkdir()
    (d / "trades.csv").write_bytes(trades)
    (d / "equity.csv").write_bytes(equity)
    report = b'{"verdict":"PROMISING"}'
    log.append_eval(make_eval("E1", report_sha256=sha256_bytes(report)))
    (tmp_path / "evals" / "E1").mkdir(parents=True)
    (tmp_path / "evals" / "E1" / "report.json").write_bytes(report)
    rep = log.verify(deep=True)
    assert rep.ok and rep.deep_problems == ()
    assert any(missing.run_id in w for w in rep.deep_warnings)
    (d / "equity.csv").write_bytes(equity + b"2017-01-04,1.0\n")
    (tmp_path / "evals" / "E1" / "report.json").write_bytes(report + b" ")
    rep = log.verify(deep=True)
    assert not rep.ok and len(rep.deep_problems) == 2
    assert log.verify().ok  # shallow verify only checks the chains


def test_verify_on_missing_db(tmp_path: Path) -> None:
    log = RunLog(tmp_path / "none" / "runlog.duckdb")
    assert log.verify().ok and log.verify().chains == ()
    assert not log.path.exists()


@pytest.fixture
def cli_log(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> RunLog:
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    return RunLog.from_settings(settings)


def test_cli_runs_verify(cli_log: RunLog, capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["runs", "verify"]) == 0
    assert "no run log" in capsys.readouterr().out
    for i in range(3):
        cli_log.append_run(make_run(i))
    assert cli.main(["runs", "verify"]) == 0
    out = capsys.readouterr().out
    assert "runs: 3 rows" in out and "verify: ok" in out
    assert cli.main(["runs", "verify", "--deep"]) == 0  # run dirs missing -> warnings only
    assert "warning:" in capsys.readouterr().out
    sql(cli_log, "UPDATE runs SET n_trades = 0 WHERE seq = 2")
    assert cli.main(["runs", "verify"]) == 4
    out = capsys.readouterr().out
    assert "BROKEN at seq 2" in out and "verify: FAILED" in out
