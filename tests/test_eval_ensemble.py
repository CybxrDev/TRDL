"""Ensemble runner: combination arithmetic, inverse-vol (past only), registration gate,
trial accounting (one counted trial; sleeves = `component` rows), screen integration,
holdout unlock binding. D-070 verdict, union baselines and the holdout flow:
test_eval_ensemble_verdict.py. Synthetic data only."""

from __future__ import annotations

import datetime as dt
import json
import math
import random
import statistics
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_engine import HO_SESS, LA_SESS, SHA, START, build, clean, random_mkt
from test_eval_runner import SMA_DIP

from trdl import cli
from trdl.config import Settings
from trdl.dsl.canonical import rule_body_hash
from trdl.dsl.errors import RuleErrors
from trdl.dsl.parser import parse
from trdl.eval.ensemble import (
    DEFAULT_TRANSFER_BPS,
    EnsembleEvaluator,
    combine,
    inverse_vol_weights,
    realised_cost_bps,
    rebalance_due,
    replay,
)
from trdl.eval.trials import counted_trials
from trdl.safeguards.holdout import HoldoutError, HoldoutLock
from trdl.safeguards.runlog import RunLog

D = dt.date
SMA_DIP_B = SMA_DIP.replace("name: sma_dip_test", "name: sma_dip_b").replace(
    "size: 10% of equity", "size: 5% of equity"
)

# --------------------------------------------------------------------------- pure combination


def test_three_sleeve_hand_computed_combination() -> None:
    s = [D(2024, 1, 30), D(2024, 1, 31), D(2024, 2, 1), D(2024, 2, 2)]
    ra = [0.01, 0.02, -0.01, 0.0]
    rb = [0.0, 0.0, 0.05, 0.0]
    rc = [-0.02, 0.01, 0.0, 0.03]
    trades = {
        0: [SimpleNamespace(exit_session=s[0], entry_cost_bps=20.0, exit_cost_bps=30.0)],
        1: [],  # no trades yet -> default 10 bps
        2: [SimpleNamespace(exit_session=s[3], entry_cost_bps=50.0, exit_cost_bps=50.0)],
    }

    def bps(k: int, i: int) -> float:
        c = realised_cost_bps(trades[k], s[i])
        return DEFAULT_TRANSFER_BPS if c is None else c

    eq3 = (1 / 3, 1 / 3, 1 / 3)
    comb = combine(s, [ra, rb, rc], 300.0, start_weights=eq3, rebalance="monthly",
                   target=lambda _i: eq3, cost_bps=bps)  # fmt: skip
    # by hand: drift through January (no reset on Jan 30/31), reset after Feb 1's returns
    a, b, c = 100 * 1.01 * 1.02, 100.0, 100 * 0.98 * 1.01
    assert comb.equity[0] == pytest.approx(101 + 100 + 98)
    assert comb.equity[1] == pytest.approx(a + b + c)
    a, b = a * 0.99, b * 1.05
    e = a + b + c
    cost = (abs(e / 3 - a) * 25 + abs(e / 3 - b) * 10 + abs(e / 3 - c) * 10) / 1e4
    assert comb.costs[2][0] == pytest.approx(cost)
    assert comb.costs[2][1] == (25.0, 10.0, 10.0)
    assert comb.equity[2] == pytest.approx(e - cost)
    post = (e - cost) / 3
    assert comb.equity[3] == pytest.approx(post * (1 + 1 + 1.03))
    assert sorted(comb.weights) == [-1, 2] and sorted(comb.costs) == [2]
    assert comb.capital[1][2] == pytest.approx(b)  # pre-reset capital at the reset session
    # replaying the same returns along the plan reproduces it exactly
    assert replay(comb, [ra, rb, rc], 300.0, "monthly").equity == comb.equity
    # never: pure drift, no costs
    nev = combine(s, [ra, rb, rc], 300.0, start_weights=eq3, rebalance="never",
                  target=lambda _i: eq3, cost_bps=bps)  # fmt: skip
    assert not nev.costs and nev.equity[3] == pytest.approx(100 * (
        1.01 * 1.02 * 0.99 + 1.05 + 0.98 * 1.01 * 1.03))  # fmt: skip


def test_rebalance_sessions() -> None:
    assert rebalance_due(D(2024, 1, 31), D(2024, 2, 1), "monthly")
    assert not rebalance_due(D(2024, 1, 30), D(2024, 1, 31), "monthly")
    assert not rebalance_due(None, D(2024, 2, 1), "monthly")
    assert rebalance_due(D(2024, 3, 28), D(2024, 4, 1), "quarterly")
    assert not rebalance_due(D(2024, 1, 31), D(2024, 2, 1), "quarterly")
    assert not rebalance_due(D(2024, 3, 28), D(2024, 4, 1), "never")


def test_inverse_vol_truncation_invariance_and_warmup() -> None:
    rng = random.Random(3)
    rets = [[rng.gauss(0, sd) for _ in range(60)] for sd in (0.01, 0.02, 0.04)]
    n = 20
    for i in range(60):
        full = inverse_vol_weights(rets, i, n)
        cut = inverse_vol_weights([r[: i + 1] for r in rets], i, n)
        assert full == cut  # only returns <= t are read
        assert math.isclose(sum(full), 1.0)
    assert inverse_vol_weights(rets, 8, n) == (1 / 3, 1 / 3, 1 / 3)  # 9 obs < N/2
    w = inverse_vol_weights(rets, 9, n)  # 10 obs = N/2 -> inverse vol
    sig = [statistics.stdev(r[0:10]) for r in rets]
    inv = [1 / x for x in sig]
    assert w == pytest.approx(tuple(x / sum(inv) for x in inv))
    assert w[0] > w[1] > w[2]
    flat = [[0.0] * 30, *rets[:2]]
    assert inverse_vol_weights(flat, 29, n) == (1 / 3, 1 / 3, 1 / 3)  # sigma 0 -> equal


# --------------------------------------------------------------------------- synthetic world


def _write_rules(tmp: Path) -> dict[str, Path]:
    out = {}
    for name, text in (("a", SMA_DIP), ("b", SMA_DIP_B)):
        p = tmp / f"{name}.trdl"
        p.write_text(text)
        out[name] = p
    return out


def _ens_text(rules: dict[str, Path], weights: str = "equal", rebalance: str = "monthly") -> str:
    lines = ["name: test_pair", "members:"]
    for mid, dip in (("a", "0.95"), ("b", "0.93")):
        text = rules[mid].read_text()
        h = rule_body_hash(parse(text), text)
        lines.append(f'  {mid} = "{rules[mid]}" hash "{h}" params (dip = {dip}, sl = 3%, tp = 6%)')
    return "\n".join([*lines, f"weights: {weights}", f"rebalance: {rebalance}", ""])


def _register(log: RunLog, path: Path, settings: Settings) -> None:
    from trdl.dsl.ensemble import load_ensemble

    le = load_ensemble(path.read_text(), root=settings.project_root)
    log.append_ensemble(le.ensemble_hash, le.canonical_text, dt.datetime.now(dt.UTC), SHA)


@pytest.fixture
def world(settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    m = random_mkt(LA_SESS, seed=11)
    build(settings, m)
    monkeypatch.setenv(
        "TRDL_PERIODS_OVERRIDE",
        json.dumps({"dev": [str(m.d(START)), "2024-03-28"], "val": ["2024-04-01", "2024-12-31"],
                    "reason": "synthetic ensemble test"}),
    )  # fmt: skip
    rules = _write_rules(tmp_path)
    ens = tmp_path / "pair.trdl-ens"
    ens.write_text(_ens_text(rules))
    log = RunLog.from_settings(settings)
    return m, rules, ens, log


def test_unregistered_or_edited_file_refused(settings: Settings, world, tmp_path: Path) -> None:
    _m, rules, ens, log = world
    with pytest.raises(RuleErrors, match="E602.*not registered"):
        EnsembleEvaluator(ens, settings, runlog=log, code_version=clean)
    _register(log, ens, settings)
    EnsembleEvaluator(ens, settings, runlog=log, code_version=clean)  # ok now
    edited = tmp_path / "edited.trdl-ens"
    edited.write_text(_ens_text(rules, weights="fixed (a = 60%, b = 40%)"))
    with pytest.raises(RuleErrors, match="E602.*not registered"):
        EnsembleEvaluator(edited, settings, runlog=log, code_version=clean)
    rules["b"].write_text(SMA_DIP_B.replace("held >= 5d", "held >= 6d"))  # member edited
    with pytest.raises(RuleErrors, match="E602"):
        EnsembleEvaluator(ens, settings, runlog=log, code_version=clean)
    assert log.list_runs() == []  # nothing ran


def test_run_one_trial_components_and_deterministic(settings: Settings, world) -> None:
    _m, _rules, ens, log = world
    _register(log, ens, settings)
    ev = EnsembleEvaluator(ens, settings, runlog=log, code_version=clean, eval_id="ev-x")
    out = ev.run({}, "dev")
    rows = log.list_runs()
    assert [r.run_kind for r in rows] == ["backtest", "component", "component"]
    main, comps = rows[0], rows[1:]
    assert main.run_id == out.run_id and main.counts_as_trial
    assert (
        main.strategy_hash == ev.strategy_hash() and main.rule_body_hash == ev.loaded.ensemble_hash
    )
    assert len(counted_trials(rows)) == 1
    for c in comps:
        assert c.parent_run_id == out.run_id and not c.counts_as_trial and c.eval_id == "ev-x"
        assert json.loads(c.engine_config_json)["initial_cash"] == pytest.approx(100_000.0)  # D-075
    assert out.component_run_ids == tuple(c.run_id for c in comps)
    for f in ("equity.csv", "trades.csv", "sleeves.csv", "weights.csv", "rebalance_costs.csv"):
        assert (out.run_dir / f).is_file()
    assert (out.run_dir / "trades.csv").read_text().startswith("sleeve,")
    assert out.metrics.trades.n == sum(len(s.trades) for s in out.sleeves)
    assert out.combination is not None and len(out.combination.costs) >= 2  # monthly resets
    assert out.daily["equity"].to_list() == list(out.combination.equity)
    again = ev.run({}, "dev")
    assert again.results_hash == out.results_hash  # deterministic
    trials = counted_trials(log.list_runs())  # same hash = the same trial (deduplicated)
    assert len(trials) == 1 and trials[0].sharpe_daily is not None
    assert log.verify().ok


def test_screen_counts_one_trial(settings: Settings, world) -> None:
    from trdl.eval.screen import find_screen, run_screen, write_screen

    _m, _rules, ens, log = world
    _register(log, ens, settings)
    res = run_screen(ens, settings, seeds=20, code_version=clean, runlog=log)
    rows = log.list_runs()
    kinds = [r.run_kind for r in rows]
    assert kinds.count("backtest") == 1 and kinds.count("variant") == 1
    assert kinds.count("component") == 4 and "baseline" in kinds
    assert len(counted_trials(rows)) == 1  # the ensemble only; components never
    var = next(r for r in rows if r.run_kind == "variant")
    assert "requested" not in json.loads(var.metrics_json).get("run_kind_admission", {})
    assert res.baselines.distributions["random_select"].k == 20
    assert res.display_name == "ensemble test_pair"
    assert res.rule_body_hash == rows[0].rule_body_hash  # = ensemble_hash
    write_screen(res, log, settings)
    assert find_screen(log, res.strategy_hash)["screen_id"] == res.screen_id
    with pytest.raises(RuleErrors, match="E601"):
        run_screen(ens, settings, {"dip": "0.9"}, seeds=5, code_version=clean, runlog=log)


def test_holdout_unlock_bound_to_ensemble_hash(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = random_mkt(HO_SESS, n=12, seed=7)
    build(settings, m)
    rules = _write_rules(tmp_path)
    ens = tmp_path / "pair.trdl-ens"
    ens.write_text(_ens_text(rules))
    log = RunLog.from_settings(settings)
    _register(log, ens, settings)
    ev = EnsembleEvaluator(ens, settings, runlog=log, code_version=clean, allow_holdout=True)
    period = (m.d(START), m.d(-1))
    with pytest.raises(HoldoutError):  # no unlock yet
        ev.run({}, period, run_kind="holdout")
    assert [r.status for r in log.list_runs()] == ["refused_holdout"]
    lock = HoldoutLock(log, git_sha=lambda: SHA)
    assert log.list_runs()[0].strategy_hash == ev.strategy_hash()  # gated on the ensemble
    u = lock.unlock(ev.strategy_hash(), "ensemble holdout test", "test_pair")
    out = ev.run({}, period, run_kind="holdout")
    rows = [r for r in log.list_runs() if r.status == "ok"]
    assert [r.run_kind for r in rows] == ["holdout", "component", "component"]
    assert all(r.holdout_unlock_id == u.unlock_id for r in rows)
    assert all(r.parent_run_id == out.run_id for r in rows[1:])
    with pytest.raises(HoldoutError, match="already has an ok holdout run"):
        ev.run({}, period, run_kind="holdout")


def test_cli_ensemble_run(
    settings: Settings, world, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _m, _rules, ens, _log = world
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    monkeypatch.setattr("trdl.safeguards.runlog.code_git_sha", lambda _root: clean())
    monkeypatch.setattr("trdl.eval.ensemble.code_git_sha", lambda _root: clean())
    assert cli.main(["ensemble", "run", str(ens)]) == cli.EXIT_USAGE  # unregistered
    assert "not registered" in capsys.readouterr().err
    assert cli.main(["ensemble", "register", str(ens)]) == cli.EXIT_OK
    assert cli.main(["ensemble", "run", str(ens)]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "counted trial" in out and "components:" in out


def test_cli_ensemble_screen_fail_fast_skips_ensemble_baselines(
    settings: Settings, world, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`ensemble screen --fail-fast` passes the flag through; the synthetic market has no SPY
    (S3 insufficient) so `ensemble_baselines` is never called and the verdict is FAIL."""

    def boom(*_a, **_kw):
        raise AssertionError("ensemble baselines must not run")

    _m, _rules, ens, log = world
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    monkeypatch.setattr("trdl.safeguards.runlog.code_git_sha", lambda _root: clean())
    monkeypatch.setattr("trdl.eval.ensemble.code_git_sha", lambda _root: clean())
    monkeypatch.setattr("trdl.eval.ensemble.ensemble_baselines", boom)
    assert cli.main(["ensemble", "register", str(ens)]) == cli.EXIT_OK
    rc = cli.main(["ensemble", "screen", str(ens), "--seeds", "20", "--fail-fast"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_VERDICT
    assert "not run (fail-fast: " in out and "S5 not run: fail-fast" in out
    assert "baseline" not in {r.run_kind for r in log.list_runs()}
