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
    leak_flag,
    run_screen,
    screen_evidence,
    write_screen,
    year_concentration,
)
from trdl.eval.verdict import INSUFFICIENT, PASS
from trdl.safeguards.runlog import RunLog

D = dt.date
GOOD = ScreenEvidence(
    n_trades=150, sharpe=0.8, cagr=0.1, alpha_t=2.0, alpha_ann=0.05, beta=0.6,
    sharpe_2x=0.4, cagr_2x=0.05, random_select_pct=0.95, random_select_k=50,
    random_timing_pct=0.10, random_timing_k=50, net_pnl=50_000.0, max_year=2021,
    max_year_share=0.4,
)  # fmt: skip


def _st(e: ScreenEvidence) -> dict[str, str]:
    return {r.id: r.status for r in judge_screen(e)[1]}


def test_screen_criteria_are_the_preregistered_s1_s6() -> None:
    """STRATEGY_SEARCH.md §4.2 (D-074): S1 ≥ 60, S2 ≥ 0.5, S3 NW t ≥ 1.5, S4 2× Sharpe > 0,
    S5 random_select ≥ 90 % (50 seeds), S6 no year > 60 %; leak protocol at Sharpe > 2.5."""
    assert ScreenCriteria().to_dict() == {
        "s1_min_trades": 60, "s2_min_sharpe": 0.5, "s3_min_alpha_t": 1.5,
        "s4_min_sharpe_2x": 0.0, "s5_min_percentile": 0.9, "s5_min_seeds": 50,
        "s6_max_year_share": 0.6, "leak_sharpe": 2.5,
    }  # fmt: skip
    assert [r.id for r in judge_screen(GOOD)[1]] == ["S1", "S2", "S3", "S4", "S5", "S6"]


def test_screen_thresholds() -> None:
    rep = dataclasses.replace
    assert judge_screen(GOOD)[0] == SCREEN_PASS
    assert judge_screen(GOOD, ScreenCriteria(s2_min_sharpe=0.9))[0] == SCREEN_FAIL
    assert _st(rep(GOOD, n_trades=60))["S1"] == PASS
    assert _st(rep(GOOD, n_trades=59))["S1"] == "fail"
    assert _st(rep(GOOD, sharpe=0.5))["S2"] == PASS  # ≥
    assert _st(rep(GOOD, sharpe=0.4999))["S2"] == "fail"
    assert _st(rep(GOOD, sharpe=None))["S2"] == INSUFFICIENT
    assert _st(rep(GOOD, alpha_t=1.5))["S3"] == PASS  # ≥
    assert _st(rep(GOOD, alpha_t=1.49))["S3"] == "fail"
    assert _st(rep(GOOD, alpha_t=None))["S3"] == INSUFFICIENT
    assert _st(rep(GOOD, sharpe_2x=0.0))["S4"] == "fail"  # strict >
    assert _st(rep(GOOD, cagr_2x=-0.01))["S4"] == PASS  # CAGR is not pre-registered
    assert _st(rep(GOOD, random_select_pct=0.90))["S5"] == PASS  # ≥
    assert _st(rep(GOOD, random_select_pct=0.8999))["S5"] == "fail"
    assert _st(rep(GOOD, random_select_k=49))["S5"] == INSUFFICIENT
    assert _st(rep(GOOD, random_select_k=49, random_select_pct=0.1))["S5"] == "fail"
    assert _st(rep(GOOD, random_timing_pct=0.0, random_timing_k=0))["S5"] == PASS  # info only
    assert _st(rep(GOOD, max_year_share=0.6))["S6"] == PASS  # "no year > 60 %"
    assert _st(rep(GOOD, max_year_share=0.6001))["S6"] == "fail"
    assert _st(rep(GOOD, net_pnl=-1.0, max_year=None, max_year_share=None))["S6"] == "fail"
    assert _st(rep(GOOD, net_pnl=None))["S6"] == INSUFFICIENT
    v, res = judge_screen(rep(GOOD, n_trades=5, alpha_t=None))
    assert v == SCREEN_FAIL
    assert [r.status for r in res] == ["fail", PASS, INSUFFICIENT, PASS, PASS, PASS]


def test_leak_flag() -> None:
    assert not leak_flag(GOOD)
    assert not leak_flag(dataclasses.replace(GOOD, sharpe=2.5))
    assert leak_flag(dataclasses.replace(GOOD, sharpe=2.51))


def test_year_concentration_by_exit_year() -> None:
    tr = [(D(2020, 12, 31), 100.0), (D(2021, 1, 4), 300.0), (D(2021, 6, 1), -50.0),
          (D(2022, 3, 1), 50.0)]  # fmt: skip
    assert year_concentration(tr) == (400.0, 2021, 250.0 / 400.0)
    assert year_concentration([(D(2021, 1, 4), 10.0), (D(2022, 1, 4), -20.0)]) == (
        -10.0, None, None,
    )  # fmt: skip
    assert year_concentration([]) == (0.0, None, None)
    # a year above 100 % (other years lose) is the max share and fails S6
    tot, y, sh = year_concentration([(D(2020, 1, 2), 115.0), (D(2021, 1, 4), -15.0)])
    assert (tot, y) == (100.0, 2020) and sh == pytest.approx(1.15)


def test_screen_evidence_alpha_matches_stats() -> None:
    import numpy as np
    import polars as pl

    from trdl.eval.stats import alpha_newey_west

    rng = np.random.default_rng(3)
    days = [D(2020, 1, 1) + dt.timedelta(days=i) for i in range(300)]
    b = rng.normal(0, 0.01, 300)
    r = 0.0004 + 0.7 * b + rng.normal(0, 0.005, 300)
    daily = pl.DataFrame({"session": days, "equity": 1e5 * np.cumprod(1 + r), "ret": r})
    bench = pl.DataFrame({"session": days[5:], "ret": b[5:]})  # inner join on sessions
    e = screen_evidence(daily=daily, bench=bench, trades=[(days[-1], 1.0)], sharpe=1.0,
                        cagr=0.1, sharpe_2x=0.5, cagr_2x=0.05)  # fmt: skip
    ref = alpha_newey_west(r[5:], b[5:])
    assert e.alpha_t == pytest.approx(ref.t_alpha) and e.beta == pytest.approx(ref.beta)
    assert e.n_trades == 1 and e.max_year_share == 1.0
    assert screen_evidence(daily=daily, bench=None, trades=[], sharpe=None, cagr=None,
                           sharpe_2x=None, cagr_2x=None).alpha_t is None  # fmt: skip


def test_find_screen_ignores_records_judged_under_other_criteria(settings: Settings, mkt) -> None:
    log = RunLog.from_settings(settings)
    res = run_screen(SMA_DIP, settings, seeds=50, code_version=clean, runlog=log)
    out, _ = write_screen(res, log, settings)
    assert find_screen(log, res.strategy_hash) is not None
    rec = json.loads((out / "screen.json").read_text())
    rec["criteria"] = {"s1_min_trades": 100, "s2_min_sharpe": 0.3}  # pre-D-074 tool record
    (out / "screen.json").write_text(json.dumps(rec))
    assert find_screen(log, res.strategy_hash) is None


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
    assert rec["criteria"]["s2_min_sharpe"] == 0.5 and rec["leak_protocol"] is False
    assert [r["id"] for r in rec["results"]] == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert rec["evidence"]["alpha_t"] == res.evidence.alpha_t
    assert "S6" in (out / "screen.md").read_text()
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
    assert rc == cli.EXIT_VERDICT  # 20 seeds < 50 ⇒ S5 cannot pass ⇒ FAIL
    assert "screen verdict: FAIL" in out and "S5" in out.split("screen verdict:")[1]
    assert cli.main(["eval", "screen", str(rule), "--param", "bad"]) == cli.EXIT_USAGE
    assert cli.main(["eval", "screen", str(rule), "--param", "nope=1"]) == cli.EXIT_USAGE


def test_d079_m3_s6_uses_book_pnl_not_trade_pnl() -> None:
    """M-3: S6 is judged on calendar-year equity P&L (hedge P&L, borrow, transfer costs
    included). Trades say all P&L came in 2021; the book (a hedge lost 2021's gain back and
    earned in 2020) is evenly split."""
    import polars as pl

    from trdl.eval.screen import book_pnl

    days = [D(2020, 6, 1), D(2020, 12, 31), D(2021, 6, 1), D(2021, 12, 31)]
    eq = [100_000.0, 101_000.0, 101_500.0, 102_000.0]
    daily = pl.DataFrame({"session": days, "equity": eq,
                          "ret": [0.0] + [eq[i] / eq[i - 1] - 1 for i in range(1, 4)]})  # fmt: skip
    assert book_pnl(daily) == [(days[0], 0.0), (days[1], 1000.0), (days[2], 500.0),
                               (days[3], 500.0)]  # fmt: skip
    e = screen_evidence(daily=daily, bench=None, trades=[(D(2021, 12, 31), 2000.0)],
                        sharpe=1.0, cagr=0.1, sharpe_2x=0.5, cagr_2x=0.05)  # fmt: skip
    assert e.n_trades == 1
    assert e.net_pnl == pytest.approx(2000.0)
    assert e.max_year_share == pytest.approx(0.5)
    # first-session P&L is measured against the equity before it (initial cash)
    d1 = pl.DataFrame({"session": [D(2020, 1, 2)], "equity": [101_000.0], "ret": [0.01]})
    assert book_pnl(d1)[0][1] == pytest.approx(1000.0)


# --- fail-fast (skip the random baselines when S1–S4/S6 already fail) -------------------------

LOOSE = ScreenCriteria(s1_min_trades=0, s2_min_sharpe=-99.0, s3_min_alpha_t=-99.0,
                       s4_min_sharpe_2x=-99.0, s6_max_year_share=99.0)  # fmt: skip


def _only_criteria_decide(monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic market has no SPY (S3 insufficient) and its P&L may be ≤ 0 (S6 fails
    whatever the threshold): give the real evidence an alpha t and a positive book so only
    the test's criteria decide S1–S4/S6."""
    from trdl.eval import screen as S

    real = S.screen_evidence
    monkeypatch.setattr(
        S, "screen_evidence",
        lambda **kw: dataclasses.replace(real(**kw), alpha_t=2.0, net_pnl=1.0, max_year=2020,
                                         max_year_share=0.5),
    )  # fmt: skip


def _no_baselines(*_a, **_kw):
    raise AssertionError("baselines must not run")


def test_fail_fast_skips_baselines_on_s2_fail(
    settings: Settings, mkt, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trdl.eval.screen import NOT_RUN

    monkeypatch.setattr("trdl.eval.baselines.run_baselines", _no_baselines)
    _only_criteria_decide(monkeypatch)
    log = RunLog.from_settings(settings)
    crit = dataclasses.replace(LOOSE, s2_min_sharpe=99.0)
    res = run_screen(SMA_DIP, settings, seeds=50, criteria=crit, code_version=clean,
                     runlog=log, fail_fast=True)  # fmt: skip
    st = {r.id: r for r in res.results}
    assert res.verdict == SCREEN_FAIL and res.baselines is None
    assert st["S2"].status == "fail"
    assert st["S5"].status == NOT_RUN and st["S5"].value == "not run (fail-fast: S2 failed)"
    assert res.one_line() == "FAIL: S2 (S5 not run: fail-fast)"
    assert list(res.timings) == ["dev backtest", "dev 2x costs", "benchmark"]
    assert "baseline" not in {r.run_kind for r in log.list_runs()}
    # record + markdown render without a baselines report
    out, _ = write_screen(res, log, settings)
    rec = json.loads((out / "screen.json").read_text())
    assert rec["baselines_skipped"] is True and rec["fail_fast_failed"] == ["S2"]
    assert rec["baseline_run_ids"] == [] and rec["spy"] is None and rec["verdict"] == "FAIL"
    md = (out / "screen.md").read_text()
    assert "not run (fail-fast: S2 failed)" in md and "baselines skipped" in md
    assert find_screen(log, res.strategy_hash) is None  # non-default criteria (as always)


def test_fail_fast_record_found_as_fail(settings: Settings, mkt, monkeypatch) -> None:
    """Default criteria: the synthetic market has no SPY ⇒ S3 insufficient ⇒ skipped. The
    stored record is found by `find_screen` (cache / `eval full`) and stays a FAIL."""
    monkeypatch.setattr("trdl.eval.baselines.run_baselines", _no_baselines)
    log = RunLog.from_settings(settings)
    res = run_screen(SMA_DIP, settings, seeds=50, code_version=clean, runlog=log, fail_fast=True)
    assert res.baselines is None and "S3" in res.record()["fail_fast_failed"]
    write_screen(res, log, settings)
    rec = find_screen(log, res.strategy_hash)
    assert rec["screen_id"] == res.screen_id and rec["verdict"] == "FAIL"


def test_fail_fast_pass_is_impossible() -> None:
    from trdl.eval.screen import ScreenResult

    with pytest.raises(ValueError, match="fail-fast"):
        ScreenResult(screen_id="sc-x", display_name="x", strategy_hash="h", rule_body_hash=None,
                     params={}, main=None, cost2=None, baselines=None, evidence=GOOD,
                     verdict=SCREEN_PASS, results=(), criteria=ScreenCriteria(),
                     timings={})  # fmt: skip


def test_fail_fast_runs_baselines_when_others_pass(
    settings: Settings, mkt, monkeypatch: pytest.MonkeyPatch
) -> None:
    _only_criteria_decide(monkeypatch)
    log = RunLog.from_settings(settings)
    ff = run_screen(SMA_DIP, settings, seeds=50, criteria=LOOSE, code_version=clean,
                    runlog=log, fail_fast=True)  # fmt: skip
    ref = run_screen(SMA_DIP, settings, seeds=50, criteria=LOOSE, code_version=clean,
                     runlog=log)  # fmt: skip
    assert ff.baselines is not None and ff.baselines.distributions["random_select"].k == 50
    assert [r.id for r in ff.results if r.status != PASS] in ([], ["S5"])
    assert ff.verdict == ref.verdict and ff.results == ref.results
    assert ff.evidence == ref.evidence
    assert list(ff.timings) == ["dev backtest", "dev 2x costs", "benchmark", "baselines"]
    assert "baselines_skipped" not in ff.record()


def test_default_path_unchanged(settings: Settings, mkt, monkeypatch: pytest.MonkeyPatch) -> None:
    """fail_fast=False: same step order and record keys as before (byte-identical records)."""
    from trdl.eval import screen as S

    crit = dataclasses.replace(LOOSE, s2_min_sharpe=99.0)  # S2 fails, baselines still run
    log = RunLog.from_settings(settings)
    res = run_screen(SMA_DIP, settings, seeds=50, criteria=crit, code_version=clean, runlog=log)
    assert res.baselines is not None
    assert list(res.timings) == ["dev backtest", "dev 2x costs", "baselines", "benchmark"]
    assert all(r.status != S.NOT_RUN for r in res.results)
    rec = res.record()
    assert "baselines_skipped" not in rec and "fail_fast_failed" not in rec
    assert rec["baseline_run_ids"] == list(res.baselines.run_ids)
    assert rec["spy"] == res.baselines.summary()["spy"]
    assert "baselines skipped" not in res.markdown()


def test_cli_screen_fail_fast(
    settings: Settings, mkt, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, object] = {}
    from trdl.eval import screen as S

    real = S.run_screen

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setattr(S, "run_screen", spy)
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    monkeypatch.setattr("trdl.engine.engine.code_git_sha", lambda _root: clean())
    rule = Path(settings.data_dir).parent / "r.trdl"
    rule.write_text(SMA_DIP)
    rc = cli.main(["eval", "screen", str(rule), "--seeds", "20"])  # the default (D-091)
    assert rc in (cli.EXIT_VERDICT, cli.EXIT_OK) and seen["fail_fast"] is True
    seen.clear()
    cli.main(["eval", "screen", str(rule), "--seeds", "20", "--no-fail-fast"])
    assert seen["fail_fast"] is False
    capsys.readouterr()
