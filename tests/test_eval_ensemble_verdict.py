"""ensemble verdict (D-070): ensemble C7 = OOS consistency over yearly folds, C8 = no member
fragile in
its own stability sweep (reused or swept as counted trials), random baselines over the union
of all members' trades / universes, and the holdout flow (freeze → unlock → holdout → final)
by ensemble hash with the D-069 guarantees. Synthetic data only; no real holdout is read."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_engine import HO_SESS, LA_SESS, SHA, START, build, clean, random_mkt
from test_eval_regimes import _with_spy
from test_eval_runner import SMA_DIP

from trdl.config import EngineConfig, Settings
from trdl.dsl.canonical import rule_body_hash
from trdl.dsl.ensemble import load_ensemble
from trdl.dsl.parser import parse
from trdl.eval.baseline_sim import load_market
from trdl.eval.ensemble import (
    PER_MEMBER_NOTE,
    EnsembleEvaluator,
    FoldResult,
    MemberStability,
    c7_oos_consistency,
    c8_members,
    ensemble_baselines,
    ensemble_verdict,
    member_seed_curves,
    member_stability,
    oos_folds,
    union_market,
    yearly_folds,
)
from trdl.eval.holdout_flow import (
    FreezeError,
    FrozenError,
    final_report,
    freeze,
    load_frozen,
    run_holdout,
    unlock,
    write_holdout,
)
from trdl.eval.report import plain
from trdl.eval.trials import counted_trials
from trdl.eval.verdict import (
    FAIL,
    INSUFFICIENT,
    PASS,
    PROMISING,
    REJECT,
    CriterionResult,
    Verdict,
    VerdictCriteria,
)
from trdl.hashing import canonical_json, sha256_bytes
from trdl.safeguards.holdout import HoldoutError
from trdl.safeguards.runlog import CodeVersion, EvalInput, RunLog
from trdl.strategies import strategy_hash as strategy_hash_of

D = dt.date
R_END = D(2024, 12, 31)
# a second member with a different (narrower) universe, so the union differs from each member
SMA_DIP_C = (
    SMA_DIP.replace("name: sma_dip_test", "name: sma_dip_c")
    .replace("size: 10% of equity", "size: 5% of equity")
    .replace("avg_dollar_volume(20) > 10M", "avg_dollar_volume(20) > 10M and close > sma(50)")
)


def _fr(name: str, r: float | None) -> FoldResult:
    return FoldResult(name, D(2020, 1, 1), D(2020, 12, 31), 0 if r is None else 252, r)


# --------------------------------------------------------------------------- pure


def test_oos_folds_slice_net_return_from_previous_session() -> None:
    daily = pl.DataFrame(
        {"session": [D(2019, 12, 31), D(2020, 6, 1), D(2020, 12, 31), D(2021, 3, 1)],
         "equity": [110.0, 99.0, 121.0, 108.9]},
        schema={"session": pl.Date, "equity": pl.Float64},
    )  # fmt: skip
    f = oos_folds(daily, 100.0, yearly_folds((2019, 2020, 2021, 2022)))
    assert [x.name for x in f] == ["2019", "2020", "2021", "2022"]
    assert f[0].net_return == pytest.approx(0.10)  # base = initial cash
    assert f[1].net_return == pytest.approx(121 / 110 - 1)  # base = last 2019 equity
    assert f[2].net_return == pytest.approx(108.9 / 121 - 1) and f[2].positive is False
    assert f[3].net_return is None and f[3].sessions == 0 and f[3].positive is None
    assert yearly_folds()[0] == ("2020", D(2020, 1, 1), D(2020, 12, 31))
    assert [x[0] for x in yearly_folds()] == ["2020", "2021", "2022", "2023", "2024"]


def test_c7_oos_consistency_statuses() -> None:
    def st(*rs: float | None) -> str:
        return c7_oos_consistency([_fr(str(i), r) for i, r in enumerate(rs)]).status

    assert st(0.1, 0.2, 0.01, -0.1, -0.2) == PASS  # 3/5
    assert st(0.1, 0.2, 0.0, -0.1, -0.2) == FAIL  # 0 is not positive
    assert st(0.1, 0.2, None, -0.1, -0.2) == INSUFFICIENT  # the missing fold could decide
    assert st(0.1, None, None, None, -0.2) == INSUFFICIENT
    assert st(0.1, -0.2, None, -0.1, -0.2) == FAIL  # cannot reach 3 even if it were positive
    c = c7_oos_consistency([_fr("2020", 0.05), _fr("2021", -0.01)], 1)
    assert c.id == "C7" and c.status == PASS and "2020 +5.00%" in c.value


def _ms(i: str, app: bool, frag: bool | None, src: str = "swept") -> MemberStability:
    return MemberStability(i, "h" * 64, src, "ev-1" if src == "reused" else None,
                           ("r1", "r2") if src == "swept" else (), app, frag, ("why",))  # fmt: skip


def test_c8_members_statuses() -> None:
    ok = c8_members([_ms("a", True, False, "reused"), _ms("b", True, False)])
    assert ok.id == "C8" and ok.status == PASS
    assert "a: not fragile (reused from eval ev-1)" in ok.value
    assert "b: not fragile (swept here: 2 sweep run(s) logged as trials)" in ok.value
    assert c8_members([_ms("a", True, False), _ms("b", True, True)]).status == FAIL
    assert c8_members([_ms("a", True, False), _ms("b", False, None)]).status == FAIL
    assert c8_members([_ms("a", True, None)]).status == INSUFFICIENT
    assert c8_members([]).status == INSUFFICIENT


def test_ensemble_verdict_replaces_c7_c8_and_rederives() -> None:
    def cr(i: str, s: str) -> CriterionResult:
        return CriterionResult(i, i, s, "", "")

    v = Verdict(REJECT, (cr("C7", FAIL), cr("C8", INSUFFICIENT), cr("C1", PASS)), False,
                VerdictCriteria())  # fmt: skip
    out = ensemble_verdict(v, cr("C7", PASS), cr("C8", PASS))
    assert out.verdict == PROMISING and {r.status for r in out.results} == {PASS}
    bad = ensemble_verdict(v, cr("C7", PASS), cr("C8", FAIL))
    assert bad.verdict == REJECT and bad.failing == ("C8",)


# --------------------------------------------------------------------------- synthetic world


def _ens_file(tmp: Path, texts: dict[str, str], name: str = "pair") -> Path:
    lines = [f"name: {name}", "members:"]
    for mid, (text, dip) in {k: (v, "0.95") for k, v in texts.items()}.items():
        p = tmp / f"{mid}.trdl"
        p.write_text(text)
        h = rule_body_hash(parse(text), text)
        lines.append(f'  {mid} = "{p}" hash "{h}" params (dip = {dip}, sl = 3%, tp = 6%)')
    ens = tmp / f"{name}.trdl-ens"
    ens.write_text("\n".join([*lines, "weights: equal", "rebalance: monthly", ""]))
    return ens


def _register(log: RunLog, path: Path, settings: Settings) -> None:
    le = load_ensemble(path.read_text(), root=settings.project_root)
    log.append_ensemble(le.ensemble_hash, le.canonical_text, dt.datetime.now(dt.UTC), SHA)


@pytest.fixture
def la_world(settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    m = random_mkt(LA_SESS, seed=11)
    build(settings, m)
    monkeypatch.setenv(
        "TRDL_PERIODS_OVERRIDE",
        json.dumps({"dev": [str(m.d(START)), "2024-03-28"], "val": ["2024-04-01", "2024-12-31"],
                    "reason": "synthetic ensemble test"}),
    )  # fmt: skip
    ens = _ens_file(tmp_path, {"a": SMA_DIP, "c": SMA_DIP_C})
    log = RunLog.from_settings(settings)
    _register(log, ens, settings)
    return m, ens, log


def test_union_market_and_per_member_baselines(settings: Settings, la_world):
    _m, ens, log = la_world
    ev = EnsembleEvaluator(ens, settings, runlog=log, code_version=clean)
    main = ev.run({}, "dev")
    assert all(s.trades for s in main.sleeves)
    # market: per session, the union of the members' own point-in-time universes
    mk = union_market(ev, main)
    store = ev._store(ev.cfg)
    own = [load_market(store, s.strategy, ev.cfg, main.period.start, main.period.end)
           for s in main.sleeves]  # fmt: skip
    differs = False
    for i in range(mk.n_sessions):
        got = {mk.sids[k] for k in mk.universe[i].tolist()}
        each = [{o.sids[k] for k in o.universe[i].tolist()} for o in own]
        assert got == set().union(*each)
        differs |= any(e != got for e in each)
    assert differs  # the union is not just the first member's market
    # deterministic, per-member seeds combined along the weight path, never trials
    n0 = len(log.list_runs())
    b1 = ensemble_baselines(ev, main, seeds=12)
    b2 = ensemble_baselines(ev, main, seeds=12, log=False)
    for k in ("random_select", "random_timing"):
        assert b1.distributions[k].sharpe == b2.distributions[k].sharpe
        assert b1.distributions[k].k == 12
        assert b1.distributions[k].notes[0] == PER_MEMBER_NOTE
    assert b1.strategy_hash == main.strategy_hash
    new = log.list_runs()[n0:]
    assert {r.run_kind for r in new} == {"baseline"} and not any(r.counts_as_trial for r in new)
    assert np.isfinite(b1.ew_net.total_return)


def test_full_eval_d070_c7_folds_and_c8_member_sweeps_then_reuse(settings: Settings, la_world):
    from trdl.eval.full import FullConfig, run_full
    from trdl.eval.report import render_markdown, report_dict

    _m, ens, log = la_world
    folds = (("2023Q3", D(2023, 7, 1), D(2023, 9, 30)), ("2023Q4", D(2023, 10, 1), D(2023, 12, 31)),
             ("2024Q1", D(2024, 1, 1), D(2024, 3, 31)), ("2024Q2", D(2024, 4, 1), D(2024, 6, 30)),
             ("2025", D(2025, 1, 1), D(2025, 12, 31)))  # fmt: skip
    fe = run_full(ens, settings, FullConfig(seeds=10, skip=frozenset({"regimes"}),
                                            ensemble_folds=folds), code_version=clean)  # fmt: skip
    st = {r.id: r for r in fe.verdict.results}
    exp = oos_folds(fe.main.daily, 100_000.0, folds)
    assert exp[-1].net_return is None  # no session in 2025
    assert st["C7"].status == c7_oos_consistency(exp).status
    assert st["C7"].name == "OOS consistency (ensemble folds)" and "2025 n/a" in st["C7"].value
    assert fe.wf is None and fe.stability is None
    # C8: no member stability existed → both members swept here, as counted sweep trials
    ms = fe.ensemble["members_stability"]
    assert [m["source"] for m in ms] == ["swept", "swept"]
    assert all(m["applicable"] and m["run_ids"] for m in ms)
    rows = log.list_runs()
    sweeps = [r for r in rows if r.run_kind == "sweep"]
    assert {r.run_id for r in sweeps} == {i for m in ms for i in m["run_ids"]}
    assert all(r.counts_as_trial for r in sweeps)
    assert fe.trials.n_raw == len(counted_trials(rows)) > 1  # read after the sweeps
    fams = {r.research_family for r in sweeps}
    assert fams == {"sma_dip_test", "sma_dip_c"}  # the members' own families
    assert any("SWEPT" in n for n in fe.notes) and "swept here" in st["C8"].value
    want = FAIL if any(m["fragile"] for m in ms) else PASS
    assert st["C8"].status == want
    rep = report_dict(fe)
    assert rep["ensemble"]["folds"][0]["name"] == "2023Q3"
    assert "OOS consistency" in render_markdown(fe)

    # a member research report with a stability summary on the same R is reused (no sweep)
    ev = EnsembleEvaluator(ens, settings, runlog=log, code_version=clean)
    r0, r1 = fe.main.period.start, fe.main.period.end
    for lm in ev.loaded.members:
        h = strategy_hash_of(ev.members[lm.member.id].load(ev.member_params[lm.member.id]),
                             ev.cfg)  # fmt: skip
        _plant_eval(log, f"ev-{lm.member.id}", h, {
            "research": {"start": r0, "end": r1},
            "stability": {"applicable": True, "fragile": lm.member.id == "c",
                          "reasons": ["planted"]},
        })  # fmt: skip
    n0 = len(log.list_runs())
    again = member_stability(ev, (r0, r1))
    assert len(log.list_runs()) == n0
    assert [(m.source, m.eval_id, m.fragile) for m in again] == [
        ("reused", "ev-a", False), ("reused", "ev-c", True)]  # fmt: skip
    assert c8_members(again).status == FAIL
    # a report on a different R is not reused
    other = member_stability(ev, (r0, D(2024, 3, 28)))
    assert {m.source for m in other} == {"swept"}


def _plant_eval(log: RunLog, eval_id: str, shash: str, rep: dict, verdict: str = "REJECT") -> None:
    data = canonical_json(plain({"eval_id": eval_id, "eval_kind": "research",
                                 "strategy_hash": shash, **rep})).encode()  # fmt: skip
    d = log.path.parent.parent / "evals" / eval_id
    d.mkdir(parents=True)
    (d / "report.json").write_bytes(data)
    log.append_eval(EvalInput(
        eval_id=eval_id, created_at_utc=dt.datetime.now(dt.UTC), eval_kind="research",
        strategy_hash=shash, display_name=eval_id, verdict=verdict, code_git_sha=SHA,
        code_dirty=False, rule_body_hash=None, report_sha256=sha256_bytes(data), n_trials_raw=1,
    ))  # fmt: skip


# --------------------------------------------------------------------------- holdout flow


@pytest.fixture
def ho_world(settings: Settings, tmp_path: Path):
    m = random_mkt(HO_SESS, n=12, seed=7)
    _with_spy(m)
    build(settings, m)
    ens = _ens_file(tmp_path, {"a": SMA_DIP, "b": SMA_DIP.replace(
        "name: sma_dip_test", "name: sma_dip_b").replace("10% of", "5% of")})  # fmt: skip
    log = RunLog.from_settings(settings)
    _register(log, ens, settings)
    return m, ens, log


def _ens_research_eval(settings: Settings, log: RunLog, m, ens: Path, eval_id: str,
                       verdict: str = "PROMISING", sharpe_daily: float = 0.5) -> str:  # fmt: skip
    ev = EnsembleEvaluator(ens, settings, EngineConfig(), eval_id=eval_id, runlog=log,
                           code_version=clean)  # fmt: skip
    out = ev.run({}, (m.d(START), R_END))
    metrics = {**out.metrics.to_dict(), "sharpe_daily": sharpe_daily, "skew": 0.0, "kurt": 3.0}
    _plant_eval(log, eval_id, out.strategy_hash, {
        "research": {"start": out.period.start, "end": out.period.end}, "metrics": metrics,
        "engine_config": ev.cfg.to_dict(),
        "verdict": {"verdict": verdict, "one_line": verdict,
                    "criteria": VerdictCriteria().to_dict(), "results": []},
    }, verdict)  # fmt: skip
    return out.strategy_hash


def test_ensemble_holdout_flow_freeze_unlock_single_run_final(settings: Settings, ho_world):
    m, ens, log = ho_world
    h = _ens_research_eval(settings, log, m, ens, "ev-ens")
    # D-069 B-1: C3 is re-checked at the current trial count; --force-reason does not override
    _ens_research_eval(settings, log, m, ens, "ev-weak", "REJECT", sharpe_daily=0.001)
    with pytest.raises(FreezeError, match="C3 re-checked at freeze"):
        freeze(ens, settings, "ev-weak", force_reason="try", runlog=log, code_version=clean)
    with pytest.raises(FreezeError, match="no overrides"):
        freeze(ens, settings, "ev-ens", {"dip": "0.9"}, runlog=log, code_version=clean)
    with pytest.raises(FreezeError, match="dirty"):
        freeze(ens, settings, "ev-ens", runlog=log,
               code_version=lambda: CodeVersion(SHA, True))  # fmt: skip
    fr, _p = freeze(ens, settings, "ev-ens", runlog=log, code_version=clean)
    assert fr.kind == "ensemble" and fr.strategy_hash == h and fr.params == {}
    assert sorted(fr.member_sources) == ["a", "b"] and fr.dsr_at_freeze is not None
    assert fr.display_name == "ensemble pair" and fr.overrides == {}
    assert load_frozen(settings, h).content_sha256 == fr.content_sha256

    with pytest.raises(HoldoutError, match="no holdout unlock"):
        run_holdout(settings, h, runlog=log, code_version=clean)
    u = unlock(settings, h, "ensemble holdout (synthetic)", runlog=log, code_version=clean)
    assert u.strategy_hash == h
    ens.unlink()  # the live ensemble file is never read by the holdout evaluation
    n0 = len(log.list_runs())
    res = run_holdout(settings, h, runlog=log, code_version=clean, seeds=200)
    new = log.list_runs()[n0:]
    kinds = [r.run_kind for r in new]
    assert kinds.count("holdout") == 1 and kinds.count("component") == 2
    assert set(kinds) == {"holdout", "component", "holdout_baseline"}
    ho = next(r for r in new if r.run_kind == "holdout")
    assert ho.strategy_hash == h and ho.start_date == D(2025, 1, 1)
    assert all(not r.counts_as_trial for r in new)
    comps = [r for r in new if r.run_kind == "component"]
    assert all(r.parent_run_id == ho.run_id for r in comps)
    for r in new:
        if r.run_kind in ("holdout", "component"):
            assert r.holdout_unlock_id == u.unlock_id
    assert res.baselines.distributions["random_select"].k == 200
    assert res.baselines.strategy_hash == h
    out, _sha = write_holdout(res, log, settings)
    assert "Holdout verdict" in (out / "final.md").read_text()
    with pytest.raises(HoldoutError, match="second holdout attempt"):
        run_holdout(settings, h, runlog=log, code_version=clean)
    fdir, cands = final_report(settings, [h], runlog=log)
    assert cands[0].holdout_eval is not None and (fdir / "final.json").is_file()
    assert log.verify(deep=True).ok


def test_ensemble_frozen_member_edit_and_registration_checked(settings: Settings, ho_world):
    m, ens, log = ho_world
    h = _ens_research_eval(settings, log, m, ens, "ev-ens")
    freeze(ens, settings, "ev-ens", runlog=log, code_version=clean)
    member = Path(load_ensemble(ens.read_text(), root=settings.project_root).members[1].path)
    good = member.read_text()
    member.write_text(good + "\n# a comment only\n")  # same rule body hash, different source
    with pytest.raises(FrozenError, match="differ from the frozen sources"):
        load_frozen(settings, h)
    with pytest.raises(FrozenError):
        unlock(settings, h, "x", runlog=log, code_version=clean)
    member.write_text(good.replace("held >= 5d", "held >= 6d"))  # body edited → E602
    with pytest.raises(FrozenError, match="does not load"):
        load_frozen(settings, h)
    member.write_text(good)
    assert load_frozen(settings, h).strategy_hash == h
    # an unregistered ensemble (edited file = new hash) cannot be frozen
    other = ens.with_name("other.trdl-ens")
    other.write_text(ens.read_text().replace("name: pair", "name: other"))
    with pytest.raises(FreezeError):
        freeze(other, settings, "ev-ens", runlog=log, code_version=clean)


# --------------------------------------------------------------------------- D-079 (M-2)

MEMBER_OV = {"dip": "0.95", "sl": "3%", "tp": "6%"}  # the ensemble's params for member "a"


def _freeze_member_a(settings: Settings, log: RunLog, ens: Path, rep_from: str) -> str:
    """Freeze member `a` alone with the ensemble's params (a planted PROMISING eval reusing
    the ensemble eval's research period and metrics)."""
    from trdl.dsl.strategy import load_rule

    a = ens.with_name("a.trdl")
    cs = load_rule(a.read_text(), overrides=MEMBER_OV)
    h = strategy_hash_of(cs, EngineConfig())
    rep = json.loads((log.path.parent.parent / "evals" / rep_from / "report.json").read_text())
    rep = {k: v for k, v in rep.items() if k not in ("eval_id", "eval_kind", "strategy_hash")}
    _plant_eval(log, "ev-a", h, rep, "PROMISING")
    freeze(a, settings, "ev-a", MEMBER_OV, runlog=log, code_version=clean)
    return h


def test_d079_m2_ensemble_holdout_consumes_member_holdouts(settings: Settings, ho_world):
    """M-2: after an ensemble's holdout run (its component rows hold every member's holdout
    result) a member frozen alone cannot be unlocked for a 'first look'."""
    m, ens, log = ho_world
    h = _ens_research_eval(settings, log, m, ens, "ev-ens")
    freeze(ens, settings, "ev-ens", runlog=log, code_version=clean)
    unlock(settings, h, "ensemble holdout (synthetic)", runlog=log, code_version=clean)
    run_holdout(settings, h, runlog=log, code_version=clean, seeds=200)
    ha = _freeze_member_a(settings, log, ens, "ev-ens")
    assert ha != h
    with pytest.raises(HoldoutError, match="holdout already consumed"):
        unlock(settings, ha, "member first look", runlog=log, code_version=clean)
    assert log.get_unlock(ha) is None


def test_d079_m2_unlocked_member_blocks_the_ensemble(settings: Settings, ho_world):
    """M-2, reverse order: a member unlocked alone blocks an ensemble that contains it."""
    m, ens, log = ho_world
    h = _ens_research_eval(settings, log, m, ens, "ev-ens")
    freeze(ens, settings, "ev-ens", runlog=log, code_version=clean)
    ha = _freeze_member_a(settings, log, ens, "ev-ens")
    unlock(settings, ha, "member holdout", runlog=log, code_version=clean)
    with pytest.raises(HoldoutError, match="holdout already consumed"):
        unlock(settings, h, "ensemble holdout", runlog=log, code_version=clean)


def test_d079_b1_single_sided_ensemble_null_is_sized_like_the_sleeves(
    settings: Settings, la_world
) -> None:
    """B-1: an all-long ensemble's random null (formerly the union path: one E0 book with
    every member's trades scaled by w_k) trades at the sleeves' own size (full sleeve capital,
    D-075), so it does not pay ~1/w_k times the strategy's commission drag."""
    _m, ens, log = la_world
    ev = EnsembleEvaluator(ens, settings, runlog=log, code_version=clean)
    main = ev.run({}, "dev")
    assert {s.strategy.portfolio_spec().direction for s in main.sleeves} == {"long"}
    rep = ensemble_baselines(ev, main, seeds=6, log=False)
    for kind in ("random_select", "random_timing"):
        assert rep.distributions[kind].notes[0] == PER_MEMBER_NOTE
    per = member_seed_curves(ev, main, seeds=6, kinds=("random_select",))
    res = per["random_select"][0]
    rnd = [t.entry_notional for r in res for t in r.trades]
    own = [t.shares_entry * t.entry_fill for s in main.sleeves for t in s.trades]
    assert rnd and own
    ratio = (sum(rnd) / len(rnd)) / (sum(own) / len(own))
    assert 0.5 < ratio < 2.0  # same order as the sleeves' positions, not w_k (1/2) of them
