"""D-065 stage-1 screen (`trdl eval screen`): thresholds, logging (counted trial + variant +
baselines), the record, and its reuse by `eval full`. Synthetic data only."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path

import pytest
from test_engine import LA_SESS, START, build, clean, random_mkt
from test_eval_runner import SMA_DIP

from trdl import cli
from trdl.config import Settings
from trdl.eval.screen import (
    SCREEN_FAIL,
    SCREEN_PASS,
    ScreenCriteria,
    ScreenEvidence,
    find_screen,
    judge_screen,
    run_screen,
    write_screen,
)
from trdl.eval.verdict import INSUFFICIENT, PASS
from trdl.safeguards.runlog import RunLog

D = dt.date
GOOD = ScreenEvidence(150, 0.8, 0.1, 0.95, 200, 0.93, 200, 0.4, 0.05)


def _st(e: ScreenEvidence) -> dict[str, str]:
    return {r.id: r.status for r in judge_screen(e)[1]}


def test_screen_thresholds() -> None:
    rep = dataclasses.replace
    assert judge_screen(GOOD)[0] == SCREEN_PASS
    assert judge_screen(GOOD, ScreenCriteria(s2_min_sharpe=0.9))[0] == SCREEN_FAIL
    assert _st(rep(GOOD, n_trades=100))["S1"] == PASS
    assert _st(rep(GOOD, n_trades=99))["S1"] == "fail"
    assert _st(rep(GOOD, sharpe=0.3))["S2"] == "fail"  # strict >
    assert _st(rep(GOOD, sharpe=0.3001))["S2"] == PASS
    assert _st(rep(GOOD, sharpe=None))["S2"] == INSUFFICIENT
    assert _st(rep(GOOD, random_select_pct=0.90))["S3"] == PASS  # ≥
    assert _st(rep(GOOD, random_timing_pct=0.8999))["S3"] == "fail"
    assert _st(rep(GOOD, random_timing_k=199))["S3"] == INSUFFICIENT
    assert _st(rep(GOOD, random_timing_k=199, random_select_pct=0.1))["S3"] == "fail"
    assert _st(rep(GOOD, sharpe_2x=0.0))["S4"] == "fail"
    assert _st(rep(GOOD, cagr_2x=-0.01))["S4"] == "fail"
    v, res = judge_screen(rep(GOOD, n_trades=5, cagr_2x=None))
    assert v == SCREEN_FAIL and [r.status for r in res] == ["fail", PASS, PASS, INSUFFICIENT]


@pytest.fixture
def mkt(settings: Settings, monkeypatch: pytest.MonkeyPatch):
    # synthetic market inside "dev": shift dev to the synthetic sessions
    m = random_mkt(LA_SESS, seed=11)
    build(settings, m)
    monkeypatch.setenv(
        "TRDL_PERIODS_OVERRIDE",
        json.dumps({"dev": [str(m.d(START)), "2024-03-28"], "val": ["2024-04-01", "2024-12-31"],
                    "reason": "synthetic screen test"}),
    )  # fmt: skip
    return m


def test_run_screen_logs_trial_variant_baselines_and_record(settings: Settings, mkt) -> None:
    log = RunLog.from_settings(settings)
    res = run_screen(SMA_DIP, settings, seeds=200, code_version=clean, runlog=log)
    rows = log.list_runs()
    kinds = sorted(r.run_kind for r in rows)
    assert kinds.count("backtest") == 1 and kinds.count("variant") == 1
    assert {"baseline"} <= set(kinds)
    main = next(r for r in rows if r.run_kind == "backtest")
    assert main.counts_as_trial and main.eval_id == res.screen_id  # every screen is a trial
    assert main.period_name == "dev" and main.end_date <= D(2024, 3, 28)
    assert all(not r.counts_as_trial for r in rows if r.run_kind != "backtest")
    assert res.baselines.distributions["random_select"].k == 200
    assert res.baselines.distributions["random_timing"].k == 200
    assert res.evidence.n_trades == len(res.main.trades)
    assert res.evidence.sharpe_2x == res.cost2.metrics.sharpe
    assert res.cost2.metrics.cagr is None or res.cost2.metrics.cagr <= res.main.metrics.cagr
    assert res.verdict in (SCREEN_PASS, SCREEN_FAIL)
    out, _ = write_screen(res, log, settings)
    rec = json.loads((out / "screen.json").read_text())
    assert rec["strategy_hash"] == res.strategy_hash and rec["verdict"] == res.verdict
    assert rec["criteria"]["s2_min_sharpe"] == 0.3
    assert "S3" in (out / "screen.md").read_text()
    assert find_screen(log, res.strategy_hash)["screen_id"] == res.screen_id
    assert find_screen(log, "0" * 64) is None
    # a record that no longer matches the run log is ignored
    rec["main_results_hash"] = "x"
    (out / "screen.json").write_text(json.dumps(rec))
    assert find_screen(log, res.strategy_hash) is None


def test_eval_full_reuses_screen_record(settings: Settings, mkt) -> None:
    from trdl.eval.full import FullConfig, run_full
    from trdl.eval.report import render_markdown, report_dict

    log = RunLog.from_settings(settings)
    res = run_screen(SMA_DIP, settings, seeds=20, code_version=clean, runlog=log)
    write_screen(res, log, settings)
    conf = FullConfig(seeds=10, skip=frozenset({"wf", "anchored", "stability", "regimes"}))
    fe = run_full(SMA_DIP, settings, conf, code_version=clean)
    assert fe.screen is not None and fe.screen["screen_id"] == res.screen_id
    assert report_dict(fe)["screen"]["main_run_id"] == res.main.run_id
    assert res.screen_id in render_markdown(fe)
    assert not any("no stage-1 screen" in n for n in fe.notes)


def test_cli_screen(
    settings: Settings, mkt, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    monkeypatch.setattr("trdl.engine.engine.code_git_sha", lambda _root: clean())
    rule = Path(settings.data_dir).parent / "r.trdl"
    rule.write_text(SMA_DIP)
    rc = cli.main(["eval", "screen", str(rule), "--seeds", "20"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_VERDICT  # 20 seeds < 200 ⇒ S3 cannot pass ⇒ FAIL
    assert "screen verdict: FAIL" in out and "S3" in out.split("screen verdict:")[1]
    assert cli.main(["eval", "screen", str(rule), "--param", "bad"]) == cli.EXIT_USAGE
    assert cli.main(["eval", "screen", str(rule), "--param", "nope=1"]) == cli.EXIT_USAGE
