"""`component` run kind, `parent_run_id`, the chained `ensembles` table, migration and
the `trdl ensemble check|hash|register` CLI (spec M7 §7a.2, T-ENS)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import duckdb
import pytest
from test_runlog_chain import T0, build_pre_m3_db, make_run

import trdl.safeguards.runlog as rl
from trdl import cli
from trdl.config import Settings
from trdl.dsl.canonical import rule_body_hash
from trdl.dsl.parser import parse
from trdl.eval.trials import counted_trials
from trdl.safeguards.runlog import (
    RUN_KINDS,
    RUNS_BASE_COLUMNS,
    RUNS_M3_COLUMNS,
    TRIAL_RUN_KINDS,
    DuplicateEnsembleError,
    RunLog,
    RunLogError,
    counts_as_trial,
)

H1, H2 = "1" * 64, "2" * 64


@pytest.fixture
def log(tmp_path: Path) -> RunLog:
    return RunLog(tmp_path / "runs" / "runlog.duckdb")


def sql(path: Path, query: str, params: list[object] | None = None) -> list[tuple]:
    con = duckdb.connect(str(path))
    try:
        return con.execute(query, params or []).fetchall()
    finally:
        con.close()


def chains(log: RunLog) -> dict:
    return {c.table: c for c in log.verify().chains}


# --------------------------------------------------------------------------- component runs


def test_component_is_not_a_trial() -> None:
    assert "component" in RUN_KINDS and "component" not in TRIAL_RUN_KINDS
    assert counts_as_trial("component", None) is False
    assert counts_as_trial("component", "U1") is False


def test_component_runs_carry_parent_and_do_not_count(log: RunLog) -> None:
    parent = log.append_run(make_run(0))
    comps = [
        log.append_run(
            make_run(
                i, run_kind="component", parent_run_id=parent.run_id, strategy_hash=f"{i:064x}"
            )
        )
        for i in (1, 2)
    ]
    assert all(c.parent_run_id == parent.run_id and not c.counts_as_trial for c in comps)
    assert parent.parent_run_id is None and parent.counts_as_trial
    assert [t.strategy_hash for t in counted_trials(log.list_runs())] == [parent.strategy_hash]
    assert log.verify().ok


@pytest.mark.parametrize(
    "over",
    [{"run_kind": "component"}, {"run_kind": "backtest", "parent_run_id": "R1"}],
)
def test_parent_run_id_only_with_component(log: RunLog, over: dict) -> None:
    with pytest.raises(RunLogError, match="parent_run_id"):
        log.append_run(make_run(0, **over))
    assert log.list_runs() == []


def test_parent_run_id_is_hashed_when_set(log: RunLog) -> None:
    log.append_run(make_run(0, run_kind="component", parent_run_id="P1"))
    sql(log.path, "UPDATE runs SET parent_run_id = 'P2'")
    assert chains(log)["runs"].first_broken_seq == 1


# --------------------------------------------------------------------------- migration


def test_migration_on_pre_m7_db_keeps_row_hashes(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "runlog.duckdb"
    build_pre_m3_db(path)
    # open it once with the M3 schema (no parent_run_id, no ensembles): M3 code chains the rows

    m3_tables = dict(rl._TABLES)
    m3_tables["runs"] = (RUNS_BASE_COLUMNS, RUNS_M3_COLUMNS)
    del m3_tables["ensembles"]
    mp = pytest.MonkeyPatch()
    mp.setattr(rl, "_TABLES", m3_tables)
    mp.setattr(rl, "RUNS_COLUMNS", RUNS_BASE_COLUMNS + RUNS_M3_COLUMNS)
    mp.setattr(rl, "CHAINED_TABLES", ("runs", "holdout_unlocks", "evals"))
    old = RunLog(path)
    old.verify()  # migrates to the M3 schema and chains the rows
    before = sql(path, "SELECT run_id, seq, row_hash FROM runs ORDER BY seq")
    head = sql(path, "SELECT value FROM meta WHERE key = 'head.runs'")
    mp.undo()
    assert "parent_run_id" not in [r[0] for r in sql(path, "DESCRIBE runs")]
    assert sql(path, "SELECT count(*) FROM information_schema.tables "
                     "WHERE table_name = 'ensembles'") == [(0,)]  # fmt: skip

    log = RunLog(path)
    rep = log.verify()
    assert rep.ok, rep
    assert "parent_run_id" in [r[0] for r in sql(path, "DESCRIBE runs")]
    assert sql(path, "SELECT run_id, seq, row_hash FROM runs ORDER BY seq") == before
    assert sql(path, "SELECT value FROM meta WHERE key = 'head.runs'") == head
    n_trials = len(counted_trials(log.list_runs()))
    RunLog(path).verify()  # idempotent
    assert sql(path, "SELECT run_id, seq, row_hash FROM runs ORDER BY seq") == before
    assert len(counted_trials(log.list_runs())) == n_trials == 1  # r-a/r-c share one hash
    new = log.append_run(make_run(9))
    assert new.prev_row_hash == before[-1][2] and log.verify().ok


def test_fresh_db_has_ensembles_table(log: RunLog) -> None:
    log.append_run(make_run(0))
    cols = [r[0] for r in sql(log.path, "DESCRIBE ensembles")]
    assert cols == [
        "seq", "ensemble_hash", "canonical_text", "registered_at_utc", "code_git_sha",
        "prev_row_hash", "row_hash",
    ]  # fmt: skip
    assert chains(log)["ensembles"].n_rows == 0


# --------------------------------------------------------------------------- ensembles table


def test_register_once_and_chain(log: RunLog) -> None:
    a = log.append_ensemble(H1, "name: a\n", T0, "abc")
    b = log.append_ensemble(H2, "name: b\n", T0 + dt.timedelta(minutes=1), "abc")
    assert (a.seq, b.seq) == (1, 2) and b.prev_row_hash == a.row_hash
    assert log.get_ensemble(H1) == a and log.get_ensemble("f" * 64) is None
    assert [e.ensemble_hash for e in log.list_ensembles()] == [H1, H2]
    assert a.registered_at_utc == T0 and a.canonical_text == "name: a\n"
    with pytest.raises(DuplicateEnsembleError):
        log.append_ensemble(H1, "name: a\n", T0, "def")
    assert len(log.list_ensembles()) == 2
    assert log.verify().ok


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (("abc", "x", T0, "abc"), "64"),
        ((H1, " ", T0, "abc"), "canonical_text"),
        ((H1, "x", T0, ""), "code_git_sha"),
        ((H1, "x", T0.replace(tzinfo=None), "abc"), "timezone"),
    ],
)
def test_register_validation(log: RunLog, args: tuple, match: str) -> None:
    with pytest.raises(RunLogError, match=match):
        log.append_ensemble(*args)


@pytest.mark.parametrize("col", ["canonical_text", "code_git_sha", "ensemble_hash"])
def test_tamper_detected(log: RunLog, col: str) -> None:
    log.append_ensemble(H1, "name: a\n", T0, "abc")
    log.append_ensemble(H2, "name: b\n", T0, "abc")
    sql(log.path, f"UPDATE ensembles SET {col} = '{'9' * 64}' WHERE seq = 1")
    st = chains(log)["ensembles"]
    assert st.first_broken_seq == 1 and not log.verify().ok


def test_tail_deletion_detected(log: RunLog) -> None:
    log.append_ensemble(H1, "name: a\n", T0, "abc")
    log.append_ensemble(H2, "name: b\n", T0, "abc")
    sql(log.path, "DELETE FROM ensembles WHERE seq = 2")
    assert chains(log)["ensembles"].problem is not None


# --------------------------------------------------------------------------- CLI

RULE = """name: m
params:
  n = 20 range 10..30 step 10
universe: price > 5
entry: close < sma(n)
exit: held >= 5d
size: 10% of equity
"""


@pytest.fixture
def cli_env(settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    rule = tmp_path / "m.trdl"
    rule.write_text(RULE)
    h = rule_body_hash(parse(RULE), RULE)
    f = tmp_path / "pair.trdl-ens"
    f.write_text(
        f'name: one\nmembers:\n  m = "{rule}" hash "{h}" params (n = 30)\n'
        "weights: equal\nrebalance: never\n"
    )
    return f


def test_cli_check_hash_register(
    cli_env: Path, settings: Settings, capsys: pytest.CaptureFixture
) -> None:
    f = str(cli_env)
    assert cli.main(["ensemble", "check", f]) == 0
    out = capsys.readouterr().out
    assert "ensemble_hash: " in out and "member m:" in out and out.strip().endswith("ok")
    assert cli.main(["ensemble", "hash", f]) == 0
    hashes = capsys.readouterr().out
    eh = hashes.split("ensemble_hash: ")[1].split()[0]
    assert cli.main(["ensemble", "register", f]) == 0
    assert eh in capsys.readouterr().out
    assert cli.main(["ensemble", "register", f]) == 2
    assert "already registered" in capsys.readouterr().err
    rec = RunLog.from_settings(settings).get_ensemble(eh)
    assert rec is not None and "params (n = 30)" in rec.canonical_text
    assert cli.main(["runs", "verify"]) == 0
    assert "ensembles: 1 rows" in capsys.readouterr().out


def test_cli_rejects_bad_file(cli_env: Path, capsys: pytest.CaptureFixture) -> None:
    cli_env.write_text(cli_env.read_text().replace("(n = 30)", "(n = 25)"))
    assert cli.main(["ensemble", "check", str(cli_env)]) == 2
    assert "E601" in capsys.readouterr().err
    assert cli.main(["ensemble", "register", str(cli_env)]) == 2
