"""Baselines for M7 features: two-sided per-leg matching, random ranks for rebalance-mode
rules, next-close fills, the hedge carried, the full-engine path (`baseline_engine = "full"`,
batched pass == standalone engine run, the D-062 validation extended), fast path unchanged,
and `trdl eval screen` end to end on a long_short + hedge + next_close rule. Synthetic data
only (the `test_engine` tmp-store helpers), tmp settings / run log."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from test_engine import START, Mkt, build, clean
from test_eval_baselines import LONG, REBAL, SHORT, _mkt

from trdl import cli
from trdl.config import EngineConfig, Settings
from trdl.engine.engine import shortable
from trdl.eval import baselines as B
from trdl.eval.baseline_sim import (
    BasePanels,
    Picks,
    RandomPicksStrategy,
    RandomRankStrategy,
    SimRules,
    compare,
    engine_result,
    fast_expressible,
    load_market,
    random_scores,
    simulate_batch,
    simulate_picks,
)
from trdl.eval.runner import Evaluator
from trdl.safeguards.runlog import RunLog
from trdl.strategies.base import strategy_hash
from trdl.strategies.panel import HedgeSpec, PortfolioSpec, SizingSpec, VolTargetSpec

# long_short, weekly rebalance, SPY hedge, next-close fills
LS_REBAL = """name: ls_rebal
direction: long_short
universe: price > 5
entry:
  when: return(5) > 0
  rank: return(5) desc top 3
entry_short:
  when: return(5) < 0
  rank: return(5) asc top 3
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: 3
  rebalance: weekly
  hold_rank: 4
  hedge: SPY
  hedge_ratio: beta(20)
  execution: next_close
"""

# long_short, signal mode, SPY hedge, next-close fills
LS_SIGNAL = """name: ls_signal
direction: long_short
universe: price > 5 and avg_dollar_volume(20) > 5M
entry:
  when: close < sma(20) * 0.97
  rank: close / sma(20) asc
entry_short:
  when: close > sma(5) * 1.02
  rank: close / sma(5) desc
exit:
  stop: 6%
  max_hold: 4d
size: 10% of equity
portfolio:
  max_positions: 5
  hedge: SPY
  hedge_ratio: beta(20)
  execution: next_close
"""

# single-sided, signal mode, next-close fills (P11-like)
NC_LONG = LONG.replace("name: dip_test", "name: nc_long").replace(
    "  max_positions: 8\n", "  max_positions: 8\n  execution: next_close\n"
)

NOCOST = EngineConfig(costs_enabled=False)


@pytest.fixture
def mkt(settings: Settings) -> Mkt:
    m = _mkt()
    build(settings, m)
    return m


def _ev(settings: Settings, rule: str, cfg: EngineConfig | None = None) -> Evaluator:
    return Evaluator(rule, settings, cfg or EngineConfig(), code_version=clean, eval_id="ev-m7")


def _period(m: Mkt) -> tuple[dt.date, dt.date]:
    return (m.d(START), m.d(-1))


def _setup(settings: Settings, m: Mkt, rule: str, cfg: EngineConfig | None = None):
    """(evaluator, main outcome, strategy, store, market, templates, panels, gate hash)."""
    ev = _ev(settings, rule, cfg)
    spec = ev.resolve(_period(m))
    main = ev.run({}, spec)
    strat = ev.load({})
    store = ev._store(ev.cfg)
    two = strat.portfolio_spec().direction == "long_short"
    mk = load_market(store, strat, ev.cfg, spec.start, spec.end, legs=two)
    tpl = B.trade_templates(main.trades, main.daily)
    return ev, spec, main, strat, store, mk, tpl, BasePanels(strat)


def _batch(ev, spec, strat, store, strats, panels):
    return simulate_batch(store, strats, ev.cfg, spec.start, spec.end,
                          shash=strategy_hash(strat, ev.cfg), panels=panels)  # fmt: skip


# --------------------------------------------------------------------------- predicate


def test_fast_expressible_reasons() -> None:
    eq = SizingSpec("equal")
    assert fast_expressible(PortfolioSpec(), eq) == (True, ())
    assert fast_expressible(PortfolioSpec(direction="short"), eq) == (True, ())
    pf = PortfolioSpec(
        direction="long_short", rebalance="monthly", top_n=3, top_n_short=3,
        execution="next_close", hedge=HedgeSpec("SPY"), vol_target=VolTargetSpec(0.1),
    )  # fmt: skip
    ok, why = fast_expressible(pf, SizingSpec("weight"))
    assert not ok
    assert why == ("direction long_short", "execution next_close", "exit_execution next_close",
                   "hedge SPY", "vol_target", "weight sizing")  # fmt: skip
    rw = PortfolioSpec(rebalance="weekly", top_n=2, reweight=True)
    assert fast_expressible(rw, eq) == (False, ("reweight",))
    # the fast simulator refuses what it cannot express (no silent long-only replay)
    rules = SimRules.of(pf, rebalance=False, matched=True)
    assert rules.long_short and not rules.short and not rules.fast_ok
    assert rules.portfolio_spec().direction == "long_short"
    with pytest.raises(ValueError, match="full engine"):
        simulate_picks(None, Picks("t", 0, 0, *(np.zeros(0),) * 4), rules, EngineConfig())  # type: ignore[arg-type]


def test_random_scores_pure_hash() -> None:
    keys = np.array([1, 2, 3, 2**63 + 5], dtype=np.uint64)
    a = random_scores(keys, 123, 0)
    assert np.array_equal(a, random_scores(keys, 123, 0))
    assert np.array_equal(a[1:3], random_scores(keys[1:3], 123, 0))  # row-order free
    assert not np.array_equal(a, random_scores(keys, 124, 0))
    assert not np.array_equal(a, random_scores(keys, 123, 1))
    assert ((a >= 0) & (a < 1)).all()


# --------------------------------------------------------------------------- two-sided


def test_two_sided_signal_picks_match_per_leg_and_are_deterministic(
    settings: Settings, mkt: Mkt
) -> None:
    ev, spec, main, strat, store, mk, tpl, panels = _setup(settings, mkt, LS_SIGNAL)
    n_long = sum(not t.short for t in tpl)
    n_short = sum(t.short for t in tpl)
    assert n_long > 10 and n_short > 10
    assert mk.cand_long is not None and mk.cand_short is not None
    for kind in B.RANDOM_KINDS:
        strats, notes = B.full_engine_seeds(kind, mk, tpl, strat, panels, ev.cfg,
                                            strategy_hash=main.strategy_hash, seeds=3)  # fmt: skip
        again, _ = B.full_engine_seeds(kind, mk, tpl, strat, panels, ev.cfg,
                                       strategy_hash=main.strategy_hash, seeds=3)  # fmt: skip
        assert any("matched trades per leg" in n for n in notes)
        for s, t in zip(strats, again, strict=True):
            f = s._picks
            assert f.equals(t._picks)  # same seed ⇒ same picks
            longs, shorts = f.filter(~f["short"]), f.filter(f["short"])
            assert longs.height <= n_long and shorts.height <= n_short
            # only rows whose every candidate is busy are dropped
            assert longs.height >= 0.95 * n_long and shorts.height >= 0.95 * n_short
            sidx = {d: i for i, d in enumerate(mk.sessions)}
            for r in f.iter_rows(named=True):
                i, k = sidx[r["session"]], mk.sids.index(r["sid"])
                pool = mk.cand_short[i] if r["short"] else mk.cand_long[i]
                assert k in pool.tolist()
                if r["short"]:
                    row = mk.row(i, k)
                    ok = shortable(float(mk.close[row]), float(mk.mdv[row]), ev.cfg)[0]
                    assert ok is not None
        if kind == "random_select":  # matched sessions per leg
            got = sorted((r["session"], r["short"]) for r in strats[0]._picks.iter_rows(named=True))
            want = sorted((t.signal_session, t.short) for t in tpl)
            assert set(got) <= set(want)
    # the engine run of a seed holds both legs, per-leg trade counts ≈ templates
    strats, _ = B.full_engine_seeds("random_select", mk, tpl, strat, panels, ev.cfg,
                                    strategy_hash=main.strategy_hash, seeds=2)  # fmt: skip
    states = _batch(ev, spec, strat, store, strats, panels)
    for st in states:
        sh = sum(t.shares_entry < 0 for t in st.trades)
        assert sh > 5 and len(st.trades) - sh > 5


def test_rebalance_random_ranks_keep_rule_legs_and_hedge(settings: Settings, mkt: Mkt) -> None:
    ev, spec, main, strat, store, mk, tpl, panels = _setup(settings, mkt, LS_REBAL)
    assert len(main.trades) > 10
    strats, notes = B.full_engine_seeds("random_select", mk, tpl, strat, panels, ev.cfg,
                                        strategy_hash=main.strategy_hash, seeds=3)  # fmt: skip
    assert "random ranks" in notes[0]
    states = _batch(ev, spec, strat, store, strats, panels)
    again = _batch(ev, spec, strat, store, strats[:1], panels)[0]
    assert [r.equity for r in again.equity] == [r.equity for r in states[0].equity]
    assert [r.equity for r in states[0].equity] != [r.equity for r in states[1].equity]
    for st in states:
        sides = [t.shares_entry < 0 for t in st.trades]
        assert any(sides) and not all(sides)
        # never more than top_n per leg (3) held: entries per signal session per leg ≤ 3
        per: dict[tuple[dt.date, bool], int] = {}
        for t in st.trades:
            key = (t.signal_session, t.shares_entry < 0)
            per[key] = per.get(key, 0) + 1
        assert max(per.values()) <= 3
        # hedge carried; next-close fills: entry signal t → fill at the close of t+1
        assert st.portfolio.hedge_fills
        assert all(r.hedge_value is not None for r in st.equity[-5:])
        assert "S_SPY" not in {t.sid for t in st.trades}


def test_rebalance_random_ranks_per_leg_counts_match_rule(settings: Settings, mkt: Mkt) -> None:
    """Same per-session per-leg selection counts as the rule: e/e_s are the top_n of c/c_s."""
    ev, spec, main, strat, store, mk, tpl, panels = _setup(settings, mkt, LS_REBAL)
    strats, _ = B.full_engine_seeds("random_select", mk, tpl, strat, panels, ev.cfg,
                                    strategy_hash=main.strategy_hash, seeds=2)  # fmt: skip
    seen: list = []

    class Spy(RandomRankStrategy):  # records the randomised panels the engine sees
        def prepare(self, frame, ctx):
            base = panels.get(frame, ctx)
            out = super().prepare(frame, ctx)
            seen.append((base, out))
            return out

    _batch(ev, spec, strat, store, [Spy("spy", panels, strats[0]._seed, {})], panels)
    assert seen
    for base, out in seen:
        for c, e, s in (("c", "e", "score"), ("c_s", "e_s", "score_s")):
            assert out[c].equals(base[c]) and out["u"].equals(base["u"])
            nb = base.group_by("session").agg(base[e].sum()).sort("session")
            no = out.group_by("session").agg(out[e].sum()).sort("session")
            assert nb.equals(no)  # same per-leg counts by construction
            assert (out[s].is_not_null() == out[c]).all()
        assert out["beta_h"].equals(base["beta_h"])
        assert not out["score"].equals(base["score"])


# --------------------------------------------------------------------------- execution, hedge


def test_next_close_baseline_fills_at_the_close(settings: Settings, mkt: Mkt) -> None:
    ev, spec, main, strat, store, mk, tpl, panels = _setup(settings, mkt, NC_LONG, NOCOST)
    strats, _ = B.full_engine_seeds("random_timing", mk, tpl, strat, panels, ev.cfg,
                                    strategy_hash=main.strategy_hash, seeds=2)  # fmt: skip
    assert strats[0].portfolio_spec().execution == "next_close"
    sidx = {d: i for i, d in enumerate(mk.sessions)}
    n = 0
    for st in _batch(ev, spec, strat, store, strats, panels):
        for t in st.trades:
            if t.sid not in mk.sids:
                continue
            i, k = sidx[t.entry_session], mk.sids.index(t.sid)
            assert t.entry_fill == pytest.approx(float(mk.close[mk.row(i, k)]), rel=1e-12)
            assert sidx[t.entry_session] == sidx[t.signal_session] + 1
            if t.exit_reason == "time":
                j, q = sidx[t.exit_session], mk.sids.index(t.sid)
                assert t.exit_fill == pytest.approx(float(mk.close[mk.row(j, q)]), rel=1e-12)
            n += 1
    assert n > 20


def test_hedged_signal_baseline_carries_the_hedge(settings: Settings, mkt: Mkt) -> None:
    ev, spec, main, strat, store, mk, tpl, panels = _setup(settings, mkt, LS_SIGNAL)
    strats, _ = B.full_engine_seeds("random_timing", mk, tpl, strat, panels, ev.cfg,
                                    strategy_hash=main.strategy_hash, seeds=2)  # fmt: skip
    pf = strats[0].portfolio_spec()
    assert pf.hedge == strat.portfolio_spec().hedge and pf.direction == "long_short"
    for st in _batch(ev, spec, strat, store, strats, panels):
        assert len(st.portfolio.hedge_fills) > 3
        assert st.counters["hedge_fills"] > 3


# --------------------------------------------------------------------------- fast vs full


@pytest.mark.parametrize("rule", [LONG, SHORT], ids=["long", "short"])
def test_full_engine_batch_equals_fast_simulator(settings: Settings, mkt: Mkt, rule: str) -> None:
    """Where the fast simulator applies, the batched full-engine pass of the same picks gives
    the identical trades and equity (both legs of the fixture market; single-sided rules)."""
    ev, spec, main, strat, store, mk, tpl, panels = _setup(settings, mkt, rule)
    rules = SimRules.of(strat.portfolio_spec(), matched=True)
    runs = B.run_random(mk, "random_select", tpl, rules, ev.cfg,
                        strategy_hash=main.strategy_hash, seeds=3)  # fmt: skip
    strats = [RandomPicksStrategy("b", p.frame(mk), rules, {"i": p.index}, strat.warmup_sessions)
              for p, _ in runs]  # fmt: skip
    for (_, fast), st in zip(runs, _batch(ev, spec, strat, store, strats, None), strict=True):
        res = engine_result(st)
        c = compare(mk, fast, res.trades, res.equity, 0)
        assert c.same_decisions and c.n_trades_fast > 0
        assert c.max_equity_rel_diff == 0.0 and c.max_fill_rel_diff == 0.0


@pytest.mark.parametrize("rule", [LS_REBAL, LS_SIGNAL], ids=["rebalance", "signal"])
def test_full_engine_baselines_validated_and_labelled(
    settings: Settings, mkt: Mkt, rule: str
) -> None:
    """D-062 extended: validation seeds of the full-engine path run standalone through
    `run_backtest` (logged `baseline`) and equal the batched pass; the report and the logged
    baseline rows say `baseline_engine = full`."""
    ev = _ev(settings, rule)
    rep = B.run_baselines(ev, {}, _period(mkt), seeds=3, validate=1)
    assert len(rep.validations) == len(B.RANDOM_KINDS)
    for c in rep.validations:
        assert c.same_decisions and c.n_trades_fast == c.n_trades_engine > 0, c
        assert c.max_equity_rel_diff == 0.0 and c.max_fill_rel_diff == 0.0
    assert rep.baseline_engine == "full"
    for d in rep.distributions.values():
        assert d.engine == "full" and d.k == 3 and d.notes[0].startswith("full engine (")
    assert rep.distributions["random_select"].mode == (
        "rebalance" if rule is LS_REBAL else "signal"
    )
    assert B.ZERO_BETA_NOTE in rep.notes
    summ = rep.summary()
    assert summ["baseline_engine"] == "full"
    assert summ["random"]["random_select"]["baseline_engine"] == "full"
    assert b"baseline_engine" in rep.csv_bytes()
    assert "engine=full" in B.format_report(rep)
    runs = {r.run_id: r for r in RunLog.from_settings(settings).list_runs()}
    rows = [runs[i] for i in rep.run_ids]
    assert {r.run_kind for r in rows} == {"baseline"} and not any(r.counts_as_trial for r in rows)
    kinds = [json.loads(r.metrics_json) for r in rows if r.strategy_name in
             ("baseline_random_select", "baseline_random_timing")]  # fmt: skip
    assert len(kinds) == 2 * 2  # two validation runs + two summary rows
    assert all(k.get("baseline_engine") == "full" for k in kinds if "seeds_sha256" in k)
    # seeds deterministic: a second report has the same distributions
    rep2 = B.run_baselines(ev, {}, _period(mkt), seeds=3, log=False)
    for k, d in rep.distributions.items():
        assert d.sharpe == rep2.distributions[k].sharpe
        assert d.total_return == rep2.distributions[k].total_return


# --------------------------------------------------------------------------- fast path unchanged

# seeds_sha256 of the fast-path distributions, computed with the pre-baseline code (git HEAD
# 97a1bd6 eval/baselines.py + eval/baseline_sim.py) on this fixture: the fast path is
# byte-identical.
GOLDEN = {
    "long": {
        "random_select": "fc99cb077fcd073c72e232288f22f29157075c0fa8ed8a2b25ead5be4cea254c",
        "random_timing": "d88eb641d8a013113aa22402229dca52a5151f7d38e937c6e686570988c4d882",
        "csv": "8e5c3812608e5e4b3b8bf274937a52b4445456fe4ab9cde7b15405abf243c3cf",
    },
    "short": {
        "random_select": "552d2e9db57ed5bf7e450254049be70d5b1bbc917f33da25e74d3ab2d476fe84",
        "random_timing": "9972c34b8c905d31c4115f8d2a5d2f012e19e752e8faf3820bfe8594505c5d57",
        "csv": "e2d82b37a5a18f7c270782560d5ea703b6eed6f2b522e14c0ecfc0cc9a6d722c",
    },
    "rebalance": {
        # D-079 (M-4): persistent scores re-drawn at the strategy's turnover (was f46cecdb…)
        "random_select": "70a9a05001c61dc4dfa1dd7eb2d8da6d34aed722ed501ef47740ccdb3b67a9f5",
        "random_timing": "bf0eef50387c29fe7848a6fa68a7c74de09f23571d211beefd332c5a47f32485",
        "csv": "7e5d5a9fa165083968659ca60af006f9700f6826173abc937189b094fefde488",  # D-079
    },
}


@pytest.mark.parametrize("name,rule", [("long", LONG), ("short", SHORT), ("rebalance", REBAL)])
def test_fast_path_baselines_byte_identical(
    settings: Settings, mkt: Mkt, name: str, rule: str
) -> None:
    rep = B.run_baselines(_ev(settings, rule), {}, _period(mkt), seeds=4, log=False)
    assert rep.baseline_engine == "fast" and rep.notes == ()
    assert hashlib.sha256(rep.csv_bytes()).hexdigest() == GOLDEN[name]["csv"]
    for kind, d in rep.distributions.items():
        assert d.engine == "fast" and d.notes == ()
        assert d.summary()["simulator"] == "eval.baseline_sim.simulate_picks"
        assert d.summary()["seeds_sha256"] == GOLDEN[name][kind], kind


# --------------------------------------------------------------------------- CLI e2e


def test_cli_screen_long_short_hedge_next_close(
    settings: Settings, mkt: Mkt, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    monkeypatch.setattr("trdl.engine.engine.code_git_sha", lambda _root: clean())
    monkeypatch.setenv(
        "TRDL_PERIODS_OVERRIDE",
        json.dumps({"dev": [str(mkt.d(START)), "2024-03-28"], "val": ["2024-04-01", "2024-12-31"],
                    "reason": "synthetic baseline screen test"}),
    )  # fmt: skip
    rule = Path(settings.data_dir).parent / "ls.trdl"
    rule.write_text(LS_REBAL)
    rc = cli.main(["eval", "screen", str(rule), "--seeds", "5", "--no-fail-fast"])
    out = capsys.readouterr().out
    assert rc in (0, cli.EXIT_VERDICT), out
    assert "screen verdict:" in out
    runs = RunLog.from_settings(settings).list_runs()
    base = [r for r in runs if r.run_kind == "baseline" and r.strategy_name ==
            "baseline_random_select"]  # fmt: skip
    assert base and json.loads(base[-1].metrics_json)["baseline_engine"] == "full"


# --------------------------------------------------------------------------- D-079 (M-4)


def _replacement(sess: np.ndarray, sid: np.ndarray, top_n: int) -> float:
    """Mean share of the picked set replaced from one rebalance to the next."""
    by: dict[int, set[int]] = {}
    for s, x in zip(sess.tolist(), sid.tolist(), strict=True):
        by.setdefault(s, set()).add(x)
    seq = [by[k] for k in sorted(by)]
    return float(np.mean([len(b - a) / top_n for a, b in zip(seq, seq[1:], strict=False)]))


def test_d079_m4_fast_rebalance_null_turns_over_like_the_strategy(
    settings: Settings, mkt: Mkt
) -> None:
    """M-4: random scores persist between rebalances and are re-drawn at the strategy's
    realised turnover, so the null's turnover is close to the strategy's, far below fresh
    draws every rebalance."""
    ev, spec, main, strat, store, mk, tpl, _ = _setup(settings, mkt, REBAL)
    pf = strat.portfolio_spec()
    n_reb = B.rebalance_sessions(mk.sessions, mk.prev_session, pf.rebalance)
    tau = B.realised_turnover(main.trades, "long", pf.top_n, n_reb)
    assert 0.0 < tau < 0.9
    rules = SimRules.of(pf, rebalance=True, matched=False)
    cands = B._Candidates(mk, ev.cfg, False)

    def rep(turnover: float) -> float:
        out = []
        for i in range(8):
            p = B.random_rebalance_picks(mk, rules, 0.25, cands, B.make_rng(100 + i),
                                         turnover=turnover)  # fmt: skip
            out.append(_replacement(p.sess, p.sid, pf.top_n))
        return float(np.mean(out))

    fresh, matched, frozen = rep(1.0), rep(tau), rep(0.0)
    assert frozen < matched < fresh
    assert abs(matched - tau) < 0.25 and frozen < 0.5 * tau


def test_d079_m4_full_engine_scores_persist_within_universe_spells(
    settings: Settings, mkt: Mkt
) -> None:
    """M-4 (full engine): with re-draw rate 0 a name's score is constant while it stays in the
    universe on consecutive sessions, across chunk boundaries too; a re-run is identical."""
    ev, spec, main, strat, store, mk, tpl, panels = _setup(settings, mkt, LS_REBAL)
    strats, notes = B.full_engine_seeds("random_select", mk, tpl, strat, panels, ev.cfg,
                                        strategy_hash=main.strategy_hash, seeds=1,
                                        trades=main.trades)  # fmt: skip
    assert "D-079" in notes[1] and strats[0]._redraw is not None
    seen: list = []

    class Spy(RandomRankStrategy):
        def prepare(self, frame, ctx):
            out = super().prepare(frame, ctx)
            seen.append((ctx, out))
            return out

    spy = Spy("spy", panels, strats[0]._seed, {}, redraw=(0.0, 0.0))
    st1 = _batch(ev, spec, strat, store, [spy], panels)[0]
    assert len(seen) > 1  # several chunks
    rows: dict[str, dict[dt.date, float]] = {}
    cal: list[dt.date] = []
    for ctx, out in seen:
        cal += [d for d in ctx.sessions if d >= ctx.first_signal_session]
        for sid_, d, sc in out.filter(out["c"]).select("sid", "session", "score").iter_rows():
            rows.setdefault(sid_, {})[d] = sc
    nxt = dict(zip(cal, cal[1:], strict=False))
    same = 0
    for by in rows.values():
        for d, sc in by.items():
            if nxt.get(d) in by:  # a candidate on consecutive sessions ⇒ same universe spell
                assert by[nxt[d]] == sc
                same += 1
    assert same > 50
    seen.clear()
    st2 = _batch(ev, spec, strat, store, [spy], panels)[0]  # same object re-run from scratch
    assert [r.equity for r in st2.equity] == [r.equity for r in st1.equity]
