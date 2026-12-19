"""Holdout workflow (T-HO-FLOW-1): freeze → unlock → single holdout evaluation →
H1..H3 verdict → final report (+ Holm/Bonferroni batch). Synthetic data only; the research
`evals` rows are written from real evaluator runs on the synthetic market."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import os
import shutil
import stat
from pathlib import Path

import pytest
from test_engine import HO_SESS, SHA, START, build, clean, random_mkt
from test_eval_regimes import _with_spy
from test_eval_runner import SMA_DIP

from trdl import cli
from trdl.config import EngineConfig, Settings
from trdl.eval import stats as st
from trdl.eval.holdout_flow import (
    CONFIRMED,
    FAILED_HOLDOUT,
    FreezeError,
    FrozenError,
    HoldoutCriteria,
    HoldoutEvidence,
    engine_config_from_dict,
    final_report,
    freeze,
    frozen_path,
    judge_holdout,
    load_frozen,
    run_holdout,
    unlock,
    write_holdout,
)
from trdl.eval.report import plain
from trdl.eval.runner import Evaluator
from trdl.eval.verdict import INSUFFICIENT, PASS, VerdictCriteria
from trdl.hashing import canonical_json, sha256_bytes
from trdl.safeguards.holdout import HoldoutError
from trdl.safeguards.runlog import CodeVersion, EvalInput, RunLog

D = dt.date
R_END = D(2024, 12, 31)


def dirty() -> CodeVersion:
    return CodeVersion(SHA, True)


def other_sha() -> CodeVersion:
    return CodeVersion("beef", False)


def nogit() -> CodeVersion:
    return CodeVersion("nogit", True)


@pytest.fixture
def world(settings: Settings, tmp_path: Path):
    m = random_mkt(HO_SESS, n=12, seed=7)
    _with_spy(m)
    build(settings, m)
    rule = tmp_path / "rule.trdl"
    rule.write_text(SMA_DIP)
    return m, rule, RunLog.from_settings(settings)


def research_eval(
    settings: Settings,
    log: RunLog,
    m,
    rule: Path,
    verdict: str,
    eval_id: str,
    params: dict[str, str] | None = None,
    sharpe_daily: float | None = 0.5,
) -> str:
    """A research `evals` row + verified report.json from a real research-period run.
    `sharpe_daily` (not None) plants the per-session Sharpe / skew / kurt the freeze-time C3
    re-check (D-069 B-1) reads; 0.5 passes it comfortably at small N_raw."""
    ev = Evaluator(rule, settings, EngineConfig(), eval_id=eval_id, code_version=clean)
    out = ev.run(params or {}, (m.d(START), R_END))
    metrics = out.metrics.to_dict()
    if sharpe_daily is not None:
        metrics = {**metrics, "sharpe_daily": sharpe_daily, "skew": 0.0, "kurt": 3.0}
    rep = plain(
        {
            "eval_id": eval_id,
            "eval_kind": "research",
            "strategy_hash": out.strategy_hash,
            "research": {"start": out.period.start, "end": out.period.end},
            "metrics": metrics,
            "engine_config": ev.cfg.to_dict(),
            "verdict": {
                "verdict": verdict,
                "one_line": verdict,
                "criteria": VerdictCriteria().to_dict(),
                "results": [
                    {
                        "id": "C1",
                        "name": "sample size",
                        "status": "pass",
                        "value": "x",
                        "threshold": "y",
                        "detail": "",
                    },
                ],  # fmt: skip
            },
        }
    )
    data = canonical_json(rep).encode()
    d = log.path.parent.parent / "evals" / eval_id
    d.mkdir(parents=True)
    (d / "report.json").write_bytes(data)
    log.append_eval(
        EvalInput(
            eval_id=eval_id,
            created_at_utc=dt.datetime.now(dt.UTC),
            eval_kind="research",
            strategy_hash=out.strategy_hash,
            display_name="sma_dip_test",
            verdict=verdict,
            code_git_sha=SHA,
            code_dirty=False,
            rule_body_hash=out.strategy_hash,
            report_sha256=sha256_bytes(data),
            n_trials_raw=1,
        )
    )
    return out.strategy_hash


# --------------------------------------------------------------------------- freeze


def test_freeze_refusals_and_success(settings: Settings, world) -> None:
    m, rule, log = world
    h_rej = research_eval(settings, log, m, rule, "REJECT", "ev-rej")
    research_eval(settings, log, m, rule, "PENDING", "ev-pend")
    kw = {"runlog": log, "code_version": clean}

    with pytest.raises(FreezeError, match="not PROMISING"):
        freeze(rule, settings, "ev-rej", **kw)
    with pytest.raises(FreezeError, match="PENDING"):  # D-065: no override for PENDING
        freeze(rule, settings, "ev-pend", force_reason="please", **kw)
    with pytest.raises(FreezeError, match="no evaluation"):
        freeze(rule, settings, "ev-nope", **kw)
    with pytest.raises(FreezeError, match="dirty"):
        freeze(rule, settings, "ev-rej", force_reason="r", runlog=log, code_version=dirty)
    with pytest.raises(FreezeError, match="no git commit"):
        freeze(rule, settings, "ev-rej", force_reason="r", runlog=log, code_version=nogit)
    with pytest.raises(FreezeError, match="hash to"):  # different params = different strategy
        freeze(rule, settings, "ev-rej", {"dip": "0.93"}, force_reason="r", **kw)
    assert not frozen_path(settings, h_rej).exists()

    fr, path = freeze(rule, settings, "ev-rej", force_reason="  exploratory  ", **kw)
    assert path == frozen_path(settings, h_rej) and fr.strategy_hash == h_rej
    assert fr.forced and fr.force_reason == "exploratory" and fr.verdict == "REJECT"
    assert fr.code_git_sha == SHA and fr.source == SMA_DIP and fr.eval_id == "ev-rej"
    assert fr.n_trials_raw_at_freeze >= 1 and fr.criteria["c3_min_dsr"] == 0.95
    assert stat.S_IMODE(path.stat().st_mode) == 0o444
    with pytest.raises(FreezeError, match="already frozen"):
        freeze(rule, settings, "ev-rej", force_reason="again", **kw)
    assert load_frozen(settings, h_rej) == fr


def test_freeze_promising_with_params_and_tampered_report(settings: Settings, world) -> None:
    m, rule, log = world
    h = research_eval(settings, log, m, rule, "PROMISING", "ev-ok", {"dip": "0.93"})
    with pytest.raises(FreezeError, match="hash to"):  # params omitted
        freeze(rule, settings, "ev-ok", runlog=log, code_version=clean)
    rep = log.path.parent.parent / "evals" / "ev-ok" / "report.json"
    good = rep.read_bytes()
    rep.write_bytes(good.replace(b'"PROMISING"', b'"PROMISINg"'))
    with pytest.raises(FreezeError, match="report_sha256"):
        freeze(rule, settings, "ev-ok", {"dip": "0.93"}, runlog=log, code_version=clean)
    rep.write_bytes(good)
    fr, _ = freeze(rule, settings, "ev-ok", {"dip": "0.93"}, runlog=log, code_version=clean)
    assert fr.strategy_hash == h and not fr.forced and fr.force_reason is None
    assert fr.overrides == {"dip": "0.93"} and fr.params["dip"] == pytest.approx(0.93)


def test_frozen_file_content_hash_checked(settings: Settings, world) -> None:
    m, rule, log = world
    h = research_eval(settings, log, m, rule, "PROMISING", "ev-ok")
    _, path = freeze(rule, settings, "ev-ok", runlog=log, code_version=clean)
    good = path.read_bytes()
    os.chmod(path, 0o644)
    # (a) edit without fixing the hash
    raw = json.loads(good)
    raw["source"] = raw["source"].replace("dip = 0.95", "dip = 0.94")
    path.write_bytes(canonical_json(raw).encode())
    with pytest.raises(FrozenError, match="content_sha256"):
        load_frozen(settings, h)
    # (b) edit WITH a recomputed content hash: recompiling no longer gives the hash
    body = {k: v for k, v in raw.items() if k != "content_sha256"}
    raw["content_sha256"] = sha256_bytes(canonical_json(body).encode())
    path.write_bytes(canonical_json(raw).encode())
    load_frozen(settings, h, recompile=False)  # self-consistent ...
    with pytest.raises(FrozenError, match="recompiles"):
        load_frozen(settings, h)  # ... but not the frozen strategy
    path.write_bytes(good)
    assert load_frozen(settings, h).strategy_hash == h
    with pytest.raises(FrozenError, match="no frozen rule"):
        load_frozen(settings, "f" * 64)


def test_engine_config_round_trip() -> None:
    cfg = EngineConfig(haircut_unknown=0.5)
    d = json.loads(canonical_json(cfg.to_dict()))
    assert engine_config_from_dict(d) == cfg
    with pytest.raises(FrozenError, match="keys differ"):
        engine_config_from_dict({**d, "bogus": 1})


def _dummy_trials(log: RunLog, n: int, seed: int = 3) -> None:
    """`n` counted `ok` trials (distinct hashes) with spread per-session Sharpes (sd 0.1)."""
    import numpy as np

    from trdl.safeguards.runlog import RunInput

    t0 = dt.datetime(2026, 1, 2, tzinfo=dt.UTC)
    for i, sr in enumerate(np.random.default_rng(seed).normal(0.0, 0.1, n)):
        log.append_run(
            RunInput(
                started_at_utc=t0, finished_at_utc=t0, status="ok", research_family="search",
                strategy_name="s", strategy_hash=f"{i + 1:064x}", rule_text="r",
                params_json=canonical_json({"i": i}), engine_config_json=canonical_json({}),
                period_name="dev", code_git_sha=SHA, code_dirty=False,
                results_hash=f"{i + 1:064x}", n_trades=10,
                metrics_json=canonical_json({"sharpe_daily": float(sr)}),
            )
        )  # fmt: skip


def test_b1_freeze_rechecks_c3_at_current_trial_count(settings: Settings, world) -> None:
    """D-069 B-1: a PROMISING eval made at small N_raw cannot be frozen after the search
    grew; --force-reason does not override C3."""
    from trdl.eval.holdout_flow import recheck_c3, research_report

    m, rule, log = world
    h = research_eval(settings, log, m, rule, "PROMISING", "ev-early", sharpe_daily=0.3)
    rep = research_report(log, log.get_eval("ev-early"))
    assert recheck_c3(log.list_runs(), rep).dsr >= 0.95  # passes at N_raw = 1
    _dummy_trials(log, 200)
    kw = {"runlog": log, "code_version": clean}
    with pytest.raises(FreezeError, match="C3 re-checked at freeze"):
        freeze(rule, settings, "ev-early", **kw)
    with pytest.raises(FreezeError, match="C3"):
        freeze(rule, settings, "ev-early", force_reason="I insist", **kw)
    assert not frozen_path(settings, h).exists()


def test_b1_frozen_record_carries_both_dsrs_and_old_files_still_load(
    settings: Settings, world
) -> None:
    m, rule, log = world
    h = research_eval(settings, log, m, rule, "PROMISING", "ev-ok")
    fr, path = freeze(rule, settings, "ev-ok", runlog=log, code_version=clean)
    assert fr.dsr_at_freeze is not None and fr.dsr_at_freeze >= 0.95
    assert json.loads(path.read_bytes())["dsr_at_freeze"] == fr.dsr_at_freeze
    # a record frozen before the fix (no dsr fields) keeps its content hash and loads
    old = dataclasses.replace(fr, dsr_at_eval=None, dsr_at_freeze=None)
    assert "dsr_at_freeze" not in old.body()
    os.chmod(path, 0o644)
    path.unlink()
    from trdl.eval.holdout_flow import write_frozen

    write_frozen(settings, old)
    assert load_frozen(settings, h) == old


# --------------------------------------------------------------------------- unlock


def test_unlock_requires_frozen_clean_and_once(settings: Settings, world) -> None:
    m, rule, log = world
    h = research_eval(settings, log, m, rule, "PROMISING", "ev-ok")
    with pytest.raises(FrozenError, match="no frozen rule"):
        unlock(settings, h, "go", runlog=log, code_version=clean)
    freeze(rule, settings, "ev-ok", runlog=log, code_version=clean)
    with pytest.raises(HoldoutError, match="dirty"):
        unlock(settings, h, "go", runlog=log, code_version=dirty)
    assert log.list_unlocks() == []
    u = unlock(settings, h, "frozen after M3 eval", runlog=log, code_version=clean)
    assert u.strategy_hash == h and u.code_git_sha == SHA and u.strategy_name == "sma_dip_test"
    with pytest.raises(HoldoutError, match="already unlocked"):
        unlock(settings, h, "again", runlog=log, code_version=clean)
    assert len(log.list_unlocks()) == 1


# --------------------------------------------------------------------------- holdout eval


def _frozen_unlocked(settings: Settings, world, eval_id: str = "ev-ok") -> str:
    m, rule, log = world
    h = research_eval(settings, log, m, rule, "PROMISING", eval_id)
    freeze(rule, settings, eval_id, runlog=log, code_version=clean)
    unlock(settings, h, "frozen after M3 eval", runlog=log, code_version=clean)
    return h


def test_t_ho_flow_1_holdout_refusals(settings: Settings, world) -> None:
    m, rule, log = world
    h = research_eval(settings, log, m, rule, "PROMISING", "ev-ok")
    freeze(rule, settings, "ev-ok", runlog=log, code_version=clean)
    n_runs = len(log.list_runs())
    with pytest.raises(HoldoutError, match="no holdout unlock"):
        run_holdout(settings, h, runlog=log, code_version=clean)
    unlock(settings, h, "go", runlog=log, code_version=clean)
    with pytest.raises(HoldoutError, match="dirty"):
        run_holdout(settings, h, runlog=log, code_version=dirty)
    with pytest.raises(HoldoutError, match="differs from the unlock"):
        run_holdout(settings, h, runlog=log, code_version=other_sha)
    # mismatched content hash: the frozen file was edited after the unlock
    p = frozen_path(settings, h)
    good = p.read_bytes()
    os.chmod(p, 0o644)
    p.write_bytes(good.replace(b"0.95", b"0.94"))
    with pytest.raises(FrozenError):
        run_holdout(settings, h, runlog=log, code_version=clean)
    p.write_bytes(good)
    assert len(log.list_runs()) == n_runs  # every refusal happened before any run / read


def test_t_ho_flow_1_single_holdout_run_baselines_and_second_attempt(
    settings: Settings, world
) -> None:
    m, rule, log = world
    h = _frozen_unlocked(settings, world)
    rule.unlink()  # the live rule file is never read by the holdout evaluation
    shutil.rmtree(settings.data_dir / "cache", ignore_errors=True)
    n_before = len(log.list_runs())
    res = run_holdout(settings, h, runlog=log, code_version=clean, seeds=200)
    new = log.list_runs()[n_before:]
    kinds = [r.run_kind for r in new]
    assert kinds.count("holdout") == 1 and set(kinds) == {"holdout", "holdout_baseline"}
    assert all(not r.counts_as_trial for r in new)
    ho = next(r for r in new if r.run_kind == "holdout")
    assert ho.status == "ok" and ho.strategy_hash == h and ho.start_date == D(2025, 1, 1)
    assert ho.holdout_unlock_id == res.unlock.unlock_id and ho.eval_id == res.eval_id
    assert all(r.eval_id == res.eval_id for r in new)
    assert res.baselines.distributions["random_select"].k == 200
    assert res.evidence.sharpe_r == res.research["metrics"]["sharpe"]
    assert res.verdict.verdict in (CONFIRMED, FAILED_HOLDOUT)
    assert [r.id for r in res.verdict.results] == ["H1", "H2", "H3"]
    assert not (settings.data_dir / "cache").exists()  # no holdout data cached

    out, sha = write_holdout(res, log, settings)
    row = log.get_eval(res.eval_id)
    assert row is not None and row.eval_kind == "holdout" and row.verdict == res.verdict.verdict
    assert row.report_sha256 == sha and row.n_trials_raw == res.frozen.n_trials_raw_at_freeze
    final = (out / "final.md").read_text()
    assert "Holdout verdict" in final and "never feed back" in final
    assert res.unlock.unlock_id in final and "at freeze" in final and SHA in final
    assert log.verify(deep=True).ok

    with pytest.raises(HoldoutError, match="second holdout attempt"):
        run_holdout(settings, h, runlog=log, code_version=clean)
    assert [r.run_kind for r in log.list_runs()].count("holdout") == 1


def test_second_attempt_refused_even_without_eval_row(settings: Settings, world) -> None:
    """A crashed attempt (ok holdout run logged, no report) still consumes the unlock."""
    _, _, log = world
    h = _frozen_unlocked(settings, world)
    run_holdout(settings, h, runlog=log, code_version=clean, seeds=5)  # not written
    with pytest.raises(HoldoutError, match="already has an ok holdout run"):
        run_holdout(settings, h, runlog=log, code_version=clean)


def test_m5_consumed_holdout_reported_incomplete_not_not_run(
    settings: Settings, world, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-069 M-5: the strategy run succeeds, the baselines raise ⇒ `eval final` must say
    "holdout run done, baselines failed" (INCOMPLETE), never "not run"."""
    from trdl.eval import baselines

    _, _, log = world
    h = _frozen_unlocked(settings, world)

    def boom(*_a, **_k):
        raise MemoryError("baselines OOM")

    monkeypatch.setattr(baselines, "run_baselines", boom)
    with pytest.raises(MemoryError):
        run_holdout(settings, h, runlog=log, code_version=clean, seeds=5)
    ho = [r for r in log.list_runs() if r.run_kind == "holdout" and r.status == "ok"]
    assert len(ho) == 1
    out, cands = final_report(settings, [h], runlog=log)
    md = (out / "final.md").read_text()
    assert "Holdout verdict: not run" not in md
    assert "Holdout verdict: INCOMPLETE" in md and "baselines" in md and ho[0].run_id in md
    assert cands[0].holdout_status == "INCOMPLETE"
    summ = json.loads((out / "final.json").read_text())
    assert summ["candidates"][0]["holdout_verdict"] == "INCOMPLETE"
    assert summ["candidates"][0]["holdout_run_ids"] == [ho[0].run_id]


# --------------------------------------------------------------------------- verdict


GOOD = HoldoutEvidence(0.05, 1.0, 1.2, 0.8, 0.9, 200)


def _st(e: HoldoutEvidence) -> dict[str, str]:
    return {r.id: r.status for r in judge_holdout(e).results}


def test_holdout_verdict_thresholds() -> None:
    assert judge_holdout(GOOD).verdict == CONFIRMED
    rep = dataclasses.replace
    assert _st(rep(GOOD, cagr_h=0.0))["H1"] == "fail"
    assert _st(rep(GOOD, sharpe_h=0.0))["H1"] == "fail"
    assert _st(rep(GOOD, sharpe_h=None))["H1"] == INSUFFICIENT
    # H2: z = (Sharpe_R − Sharpe_H)/σ must be < 1.645 (strict)
    assert _st(rep(GOOD, sharpe_r=1.0 + 1.65 * 0.8))["H2"] == "fail"
    assert _st(rep(GOOD, sharpe_r=1.0 + 1.64 * 0.8))["H2"] == PASS
    exact = rep(GOOD, sharpe_h=1.0, sharpe_r=2.5, sigma_sr_h_ann=1.0)  # z = 1.5 exactly
    assert judge_holdout(exact, HoldoutCriteria(h2_max_z=1.5)).results[1].status == "fail"
    assert _st(rep(GOOD, sigma_sr_h_ann=None))["H2"] == INSUFFICIENT
    assert _st(rep(GOOD, sharpe_r=None))["H2"] == INSUFFICIENT
    assert rep(GOOD, sharpe_r=0.2).h2_z == pytest.approx(-1.0)  # better than research passes
    assert _st(rep(GOOD, random_select_pct=0.75))["H3"] == PASS
    assert _st(rep(GOOD, random_select_pct=0.7499))["H3"] == "fail"
    assert _st(rep(GOOD, random_select_k=199))["H3"] == INSUFFICIENT
    assert _st(rep(GOOD, random_select_k=199, random_select_pct=0.1))["H3"] == "fail"
    v = judge_holdout(rep(GOOD, cagr_h=-0.1, random_select_k=10))
    assert v.verdict == FAILED_HOLDOUT and v.one_line() == "FAILED_HOLDOUT: H1, H3"
    assert judge_holdout(GOOD, HoldoutCriteria(h3_min_percentile=0.95)).verdict == FAILED_HOLDOUT


# --------------------------------------------------------------------------- final / batch


def test_final_report_batch_holm_bonferroni(settings: Settings, world) -> None:
    m, rule, log = world
    h1 = _frozen_unlocked(settings, world, "ev-a")
    h2 = research_eval(settings, log, m, rule, "REJECT", "ev-b", {"dip": "0.93"})
    freeze(rule, settings, "ev-b", {"dip": "0.93"}, force_reason="compare",
           runlog=log, code_version=clean)  # fmt: skip
    res = run_holdout(settings, h1, runlog=log, code_version=clean, seeds=20)
    write_holdout(res, log, settings)
    out, cands = final_report(settings, [h1, h2], runlog=log)
    ps = [c.p_value_r for c in cands]
    assert all(p is not None and 0 <= p <= 1 for p in ps)
    summ = json.loads((out / "final.json").read_text())
    mt = summ["multiple_testing"]
    assert [x["p_holm"] for x in mt] == pytest.approx(st.holm(ps)[0])
    assert [x["p_bonferroni"] for x in mt] == pytest.approx(st.bonferroni(ps)[0])
    md = (out / "final.md").read_text()
    assert "Holm" in md and "Bonferroni" in md and "frozen despite verdict REJECT" in md
    assert "Holdout verdict: not run" in md and res.verdict.one_line() in md
    assert summ["candidates"][1]["holdout_verdict"] is None
    with pytest.raises(ValueError, match="duplicate"):
        final_report(settings, [h1, h1], runlog=log)


# --------------------------------------------------------------------------- CLI


@pytest.fixture
def cli_world(monkeypatch: pytest.MonkeyPatch, settings: Settings, world):
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    monkeypatch.setattr("trdl.eval.holdout_flow.code_git_sha", lambda _root: clean())
    monkeypatch.setattr("trdl.engine.engine.code_git_sha", lambda _root: clean())
    return world


def test_cli_freeze_unlock_holdout_final(
    settings: Settings, cli_world, capsys: pytest.CaptureFixture[str]
) -> None:
    m, rule, log = cli_world
    h = research_eval(settings, log, m, rule, "PROMISING", "ev-cli")
    unl = ["holdout", "unlock", "--strategy-hash", h, "--reason", "frozen"]
    assert cli.main(unl) == cli.EXIT_HOLDOUT
    assert "no frozen rule" in capsys.readouterr().err
    assert cli.main(["eval", "holdout", h]) == cli.EXIT_HOLDOUT
    assert cli.main(["rule", "freeze", str(rule), "--eval", "ev-cli"]) == cli.EXIT_OK
    assert h in capsys.readouterr().out
    assert cli.main(["rule", "freeze", str(rule), "--eval", "ev-cli"]) == cli.EXIT_HOLDOUT
    assert "already frozen" in capsys.readouterr().err
    assert cli.main(["eval", "holdout", h]) == cli.EXIT_HOLDOUT  # not unlocked yet
    assert "no holdout unlock" in capsys.readouterr().err
    assert cli.main(unl) == cli.EXIT_OK
    rc = cli.main(["eval", "holdout", h, "--seeds", "200"])
    out = capsys.readouterr().out
    assert rc in (cli.EXIT_OK, cli.EXIT_VERDICT) and "holdout verdict:" in out
    assert (rc == cli.EXIT_OK) == ("CONFIRMED" in out)
    assert cli.main(["eval", "holdout", h]) == cli.EXIT_HOLDOUT
    assert "second holdout attempt" in capsys.readouterr().err
    rc = cli.main(["eval", "final", h])
    assert rc in (cli.EXIT_OK, cli.EXIT_VERDICT) and "final.md" in capsys.readouterr().out
    assert cli.main(["runs", "verify", "--deep"]) == cli.EXIT_OK
