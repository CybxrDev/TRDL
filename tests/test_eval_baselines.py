"""Baselines: T-BASE-1 (random_select / random_timing matching, determinism, SPY analytic
== engine), fast simulator == full engine (long, short, rebalance, delisting/stale), EW index,
percentiles, run-log kinds, CLI. Synthetic data only (the `test_engine` tmp-store helpers)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
import random

import numpy as np
import polars as pl
import pytest
from test_engine import LA_SESS, START, Mkt, build, clean, random_mkt

from trdl.cli import main as cli_main
from trdl.config import EngineConfig, Settings
from trdl.eval import baselines as B
from trdl.eval.baseline_sim import (
    Picks,
    RandomPicksStrategy,
    SimRules,
    compare,
    load_market,
    simulate_picks,
)
from trdl.eval.runner import Evaluator
from trdl.safeguards.runlog import RunLog

D = dt.date

LONG = """name: dip_test
params:
  dip = 0.97 range 0.90..0.99 step 0.01
universe: price > 5 and avg_dollar_volume(20) > 5M
entry: close < sma(20) * dip
  rank by close / sma(20) asc
exit: gain > 6% or loss > 3% or held >= 5d
size: 10% of equity
portfolio:
  max_positions: 8
"""

SHORT = """name: short_test
direction: short
universe: price > 5 and avg_dollar_volume(20) > 5M
entry: close > sma(5) * 1.02
  rank by close / sma(5) desc
exit:
  stop: 6%
  max_hold: 4d
size: 10% of equity
portfolio:
  max_positions: 5
  max_position: 20%
"""

REBAL = """name: rebal_test
universe: price > 5
entry: close > 0
  rank by return(5) desc top 4
exit:
  stop: 15%
size: equal weight
portfolio:
  max_positions: 4
  rebalance: weekly
"""


def _mkt() -> Mkt:
    m = random_mkt(LA_SESS, n=24, seed=5)
    rng = random.Random(3)
    px = 400.0
    for d in LA_SESS:  # benchmark without dividends/splits (engine pays cash, SPY reinvests)
        o = px * math.exp(rng.gauss(0, 0.003))
        c = o * math.exp(rng.gauss(0, 0.01))
        m.bars.setdefault("SPY", {})[d] = (o, max(o, c) * 1.002, min(o, c) * 0.998, c, 8e7)
        px = c
    # a delisting and a stale name inside the period
    cut = LA_SESS.index(LA_SESS[len(LA_SESS) // 2])
    for t, k in (("R03", cut), ("R07", cut + 20)):
        for d in LA_SESS[k:]:
            m.bars[t].pop(d, None)
    m.delisted["R03"] = LA_SESS[cut]
    # D-032 renames: R05 continues as N05 (same price path); R09 → N09 with a basis break
    for t, new, jump, k in (("R05", "N05", 1.0, cut + 5), ("R09", "N09", 1.6, cut + 8)):
        for d in LA_SESS[k:]:
            o, h, lo, c, v = m.bars[t].pop(d)
            m.bars.setdefault(new, {})[d] = (o * jump, h * jump, lo * jump, c * jump, v)
        m.successors.append((t, new))
        m.splits = [x for x in m.splits if x[0] != t]  # keep the fixture's splits off them
        m.divs = [x for x in m.divs if x[0] != t]
    return m


@pytest.fixture
def mkt(settings: Settings) -> Mkt:
    m = _mkt()
    build(settings, m)
    return m


def _ev(settings: Settings, rule: str = LONG, **kw) -> Evaluator:
    kw.setdefault("eval_id", "ev-base")
    return Evaluator(rule, settings, EngineConfig(), code_version=clean, **kw)


def _period(m: Mkt) -> tuple[dt.date, dt.date]:
    return (m.d(START), m.d(-1))


def _market(ev: Evaluator, m: Mkt):
    spec = ev.resolve(_period(m))
    return load_market(ev._store(ev.cfg), ev.load({}), ev.cfg, spec.start, spec.end), spec


# --------------------------------------------------------------------------- fast == engine


@pytest.mark.parametrize("rule", [LONG, SHORT, REBAL], ids=["long", "short", "rebalance"])
def test_fast_simulator_identical_to_engine(settings: Settings, mkt: Mkt, rule: str) -> None:
    ev = _ev(settings, rule)
    rep = B.run_baselines(ev, {}, _period(mkt), seeds=3, validate=2)
    assert len(rep.validations) == 2 * len(B.RANDOM_KINDS)
    for c in rep.validations:
        assert c.same_decisions, c
        assert c.n_trades_fast == c.n_trades_engine > 0
        assert c.max_equity_rel_diff == 0.0 and c.max_fill_rel_diff == 0.0
    kinds = {r.run_kind for r in RunLog.from_settings(settings).list_runs()}
    assert kinds == {"backtest", "baseline"}


def test_fast_simulator_delisting_stale_and_renames(settings: Settings, mkt: Mkt) -> None:
    ev = _ev(settings)
    m, spec = _market(ev, mkt)
    k3, k7 = m.sids.index("S_R03"), m.sids.index("S_R07")
    i3 = m.sessions.index(mkt.delisted["R03"]) - 1
    i7 = i3 + 20
    cand = SimRules(max_positions=8, max_position=0.1)
    picks = Picks(
        "t",
        0,
        0,
        np.array([i3 - 3, i7 - 2], dtype=np.int32),
        np.array([k3, k7], dtype=np.int32),
        np.array([0.1, 0.1]),
        np.array([30, 30], dtype=np.int32),
    )
    fast = simulate_picks(m, picks, cand, ev.cfg)
    reasons = sorted(t.exit_reason for t in fast.trades)
    assert reasons == ["delist_unknown", "stale_unknown"]
    c = compare(m, fast, *_engine(ev, m, picks, cand, spec))
    assert c.same_decisions and c.max_equity_rel_diff == 0.0
    # renames: continuation (time exit under N05) and D-050 basis mismatch (stale close)
    k5, k9 = m.sids.index("S_R05"), m.sids.index("S_R09")
    cut = len(LA_SESS) // 2
    j5, j9 = m.sessions.index(mkt.d(cut + 5)), m.sessions.index(mkt.d(cut + 8))
    picks = Picks(
        "t",
        0,
        0,
        np.array([j5 - 3, j9 - 2], dtype=np.int32),
        np.array([k5, k9], dtype=np.int32),
        np.array([0.1, 0.1]),
        np.array([10, 10], dtype=np.int32),
    )
    fast = simulate_picks(m, picks, cand, ev.cfg)
    got = sorted((m.sids[t.sid], t.exit_reason) for t in fast.trades)
    assert got == [("S_N05", "time"), ("S_R09", "stale_unknown")]
    assert fast.counters["rename_continuation"] == 1 == fast.counters["rename_basis_mismatch"]
    c = compare(m, fast, *_engine(ev, m, picks, cand, spec))
    assert c.same_decisions and c.max_equity_rel_diff == 0.0


def _engine(ev, m, picks, rules, spec):
    strat = RandomPicksStrategy("baseline_t", picks.frame(m), rules, {"n": len(picks)}, 40)
    out = ev.run_strategy(strat, spec, run_kind="baseline")
    return out.trades, out.daily["equity"].to_list(), 0


# --------------------------------------------------------------------------- T-BASE-1


def test_t_base_1_random_select_matches_templates(settings: Settings, mkt: Mkt) -> None:
    ev = _ev(settings)
    spec = ev.resolve(_period(mkt))
    main = ev.run({}, spec)
    tpl = B.trade_templates(main.trades, main.daily)
    assert len(tpl) == len(main.trades) > 10
    m, _ = _market(ev, mkt)
    rules = SimRules.of(ev.load({}).portfolio_spec(), matched=True)
    runs = B.run_random(
        m, "random_select", tpl, rules, ev.cfg, strategy_hash=main.strategy_hash, seeds=4
    )
    eq = dict(zip(main.daily["session"].to_list(), main.daily["equity"].to_list(), strict=True))
    for picks, fast in runs:
        # picks: same count, signal sessions, holds (max_hold = h - 1) and fractions
        assert len(picks) == len(tpl)
        assert [m.sessions[i] for i in picks.sess.tolist()] == [t.signal_session for t in tpl]
        assert picks.max_hold.tolist() == [max(t.hold - 1, 0) for t in tpl]
        assert picks.frac.tolist() == [t.frac for t in tpl]
        for i in np.unique(picks.sess):  # distinct and in the universe of the signal session
            ks = picks.sid[picks.sess == i]
            assert len(set(ks.tolist())) == len(ks)
            assert set(ks.tolist()) <= set(m.universe[int(i)].tolist())
        # realised trades: one per pick unless a counted cap/fill rule dropped it
        dropped = sum(
            fast.counters.get(k, 0)
            for k in ("too_small", "unfilled_no_bar", "gross_limited", "size_unavailable")
        )
        assert len(fast.trades) + dropped == len(tpl)
        assert len(fast.trades) >= 0.95 * len(tpl)
        got = sorted(
            (m.sessions[t.signal_i], t.holding_sessions)
            for t in fast.trades
            if t.exit_reason == "time"
        )
        want = sorted((t.signal_session, max(t.hold, 1)) for t in tpl)
        assert set(got) <= set(want) and len(got) >= 0.8 * len(tpl)
        feq = dict(zip(m.sessions, fast.equity, strict=True))
        want_f = {
            (i, k): f
            for i, k, f in zip(
                picks.sess.tolist(), picks.sid.tolist(), picks.frac.tolist(), strict=True
            )
        }
        for t in fast.trades:  # fraction of equity at the signal close, up to one share
            e = feq[m.sessions[t.signal_i]]
            fj = want_f[(t.signal_i, t.entry_sid)]
            f = t.entry_notional / e
            assert f <= fj + 1e-12
            if not fast.counters.get("cash_limited") and not fast.counters.get("volume_capped"):
                assert f > fj - t.entry_fill / e
    assert eq  # strategy equity used for the fractions


def test_t_base_1_random_timing_count_and_sessions(settings: Settings, mkt: Mkt) -> None:
    ev = _ev(settings)
    main = ev.run({}, _period(mkt))
    tpl = B.trade_templates(main.trades, main.daily)
    m, _ = _market(ev, mkt)
    rules = SimRules.of(ev.load({}).portfolio_spec(), matched=True)
    for n in (50, len(tpl)):  # fewer trades than sessions: without replacement; else with
        ((picks, fast),) = B.run_random(
            m, "random_timing", tpl[:n], rules, ev.cfg, strategy_hash=main.strategy_hash, seeds=1
        )
        assert len(picks) == n
        s = picks.sess.tolist()
        assert s == sorted(s) and max(s) < m.n_sessions - 1
        assert all(len(m.universe[i]) for i in s)
        if n < m.n_sessions - 1:
            assert len(set(s)) == n
        assert picks.max_hold.tolist() == [t.max_hold for t in tpl[:n]]  # by trade order
        assert picks.frac.tolist() == [t.frac for t in tpl[:n]]
        assert s != [m.sessions.index(t.signal_session) for t in tpl[:n]]
        assert len(fast.trades) >= 0.9 * n


def test_t_base_1_deterministic_per_seed(settings: Settings, mkt: Mkt) -> None:
    ev = _ev(settings)
    a = B.run_baselines(ev, {}, _period(mkt), seeds=4, log=False)
    b = B.run_baselines(ev, {}, _period(mkt), seeds=4, log=False)
    for k in B.RANDOM_KINDS:
        assert a.distributions[k].sharpe == b.distributions[k].sharpe
        assert a.distributions[k].total_return == b.distributions[k].total_return
    assert a.distributions["random_select"].sharpe != a.distributions["random_timing"].sharpe
    assert B.seed_of("h", "p", "random_select", 0) == int(
        __import__("hashlib").sha256(b"h|p|random_select|0").hexdigest()[:16], 16
    )


def test_t_base_1_spy_analytic_equals_engine(settings: Settings, mkt: Mkt) -> None:
    ev = _ev(settings)
    lo, hi = _period(mkt)
    m, spec = _market(ev, mkt)
    # engine: signal SPY at the first session (fills at the next open), size 100 %
    full = SimRules(max_positions=1, max_position=1.0, max_gross=None)
    picks = pl.DataFrame(
        {"session": [lo], "sid": ["S_SPY"], "score": [0.0], "size_frac": [1.0], "max_hold": [None]},
        schema={
            "session": pl.Date,
            "sid": pl.Utf8,
            "score": pl.Float64,
            "size_frac": pl.Float64,
            "max_hold": pl.Int32,
        },
    )
    out = ev.run_strategy(
        RandomPicksStrategy("spy_engine", picks, full, {"spy": 1}, 40), spec, run_kind="baseline"
    )
    # analytic from the next session on (signal liquidity = the first session's row)
    sub = dataclasses.replace(m, sessions=m.sessions[1:], prev_session=m.sessions[0])
    spy = B.spy_buy_and_hold(sub, ev.cfg)
    eng = out.daily["equity"].to_list()[1:]
    assert len(spy.equity) == len(eng)
    for a, b in zip(spy.equity, eng, strict=True):
        assert a == pytest.approx(b, rel=1e-12)
    (t,) = out.trades
    final = eng[-1] - t.shares_exit * t.exit_ref_raw + t.shares_exit * t.exit_fill
    final -= t.exit_commission_and_fees
    assert spy.net_final == pytest.approx(final, rel=1e-12)
    assert spy.total_return == pytest.approx(eng[-1] / ev.cfg.initial_cash - 1, rel=1e-9)
    assert spy.sharpe is not None and hi == m.sessions[-1]
    # unknown liquidity at the previous close (data start): T1 costs, still invested
    blind = dataclasses.replace(
        sub, bench=sub.bench.with_columns(pl.lit(None, pl.Float64).alias("mdv20_usd"))
    )
    spy2 = B.spy_buy_and_hold(blind, ev.cfg)
    assert "T1" in spy2.note and spy2.equity[0] != ev.cfg.initial_cash


# --------------------------------------------------------------------------- EW index


def test_ew_index_gross_is_mean_member_return_and_monthly_drag(settings: Settings, mkt: Mkt):
    ev = _ev(settings, REBAL)  # universe: price > 5 (every name every day)
    m, _ = _market(ev, mkt)
    i = 10
    d0, d1 = m.sessions[i - 1], m.sessions[i]
    members = [m.sids[k] for k in m.universe[i - 1].tolist()]
    rets = []
    for s in members:
        t = s.removeprefix("S_")
        if d0 in mkt.bars[t] and d1 in mkt.bars[t]:
            if any(x[0] == t and d0 < x[1] <= d1 for x in mkt.splits):
                continue
            rets.append(mkt.bars[t][d1][3] / mkt.bars[t][d0][3] - 1)
    row = m.ew.filter(pl.col("session") == d1).row(0, named=True)
    no_events = not any(d0 < x[1] <= d1 for x in mkt.splits + [(t, dd) for t, dd, *_ in mkt.divs])
    if no_events:
        assert row["gross_ret"] == pytest.approx(sum(rets) / len(rets), rel=1e-9)
    g, n = B.ew_index(m, ev.cfg)
    assert len(g.equity) == m.n_sessions and g.note == "index, gross"
    assert n.equity[-1] < g.equity[-1]  # cost drag
    # drag exactly on month starts
    for j in range(1, m.n_sessions):
        ratio = (n.equity[j] / n.equity[j - 1]) / (g.equity[j] / g.equity[j - 1])
        new_month = m.sessions[j].month != m.sessions[j - 1].month
        c = m.ew["cost_bps"][j]
        assert ratio == pytest.approx(1 - 2 * c / 1e4 if new_month else 1.0, rel=1e-12)


# --------------------------------------------------------------------------- stats / report


def test_percentile_ties_quantiles_and_insufficient() -> None:
    assert B.percentile_of(1.0, [0.0, 1.0, 2.0, 1.0]) == pytest.approx((1 + 0.5 * 2) / 4)
    assert B.percentile_of(5.0, [1.0, 2.0]) == 1.0
    q = B.quantiles(list(range(101)))
    assert q == {"q05": 5.0, "q25": 25.0, "q50": 50.0, "q75": 75.0, "q95": 95.0}
    with pytest.raises(ValueError):
        B.percentile_of(0.0, [])


def test_report_logged_as_baseline_not_trial_and_cli(
    settings: Settings, mkt: Mkt, tmp_path, capsys, monkeypatch
) -> None:
    ev = _ev(settings)
    rep = B.run_baselines(ev, {}, _period(mkt), seeds=5)
    d = rep.distributions["random_select"]
    assert d.k == 5 and not d.sufficient and 0.0 <= d.sharpe_pct <= 1.0
    assert set(d.sharpe_q) == {"q05", "q25", "q50", "q75", "q95"}
    assert b"random_select" in rep.csv_bytes() and b"spy_buy_hold" in rep.csv_bytes()
    runs = {r.run_id: r for r in RunLog.from_settings(settings).list_runs()}
    logged = [runs[i] for i in rep.run_ids]
    assert len(logged) == 3 and {r.run_kind for r in logged} == {"baseline"}
    assert not any(r.counts_as_trial for r in logged)
    assert all(r.eval_id == "ev-base" for r in logged)
    with pytest.raises(ValueError):
        B.run_baselines(ev, {}, _period(mkt), seeds=2, run_kind="backtest")
    # CLI
    f = tmp_path / "r.trdl"
    f.write_text(LONG)
    monkeypatch.setattr("trdl.cli.load_settings", lambda: settings)
    lo, hi = _period(mkt)
    rc = cli_main(
        ["eval", "baselines", str(f), "--seeds", "3", "--start", str(lo), "--end", str(hi)]
    )
    out = capsys.readouterr().out
    assert rc == 0 and "random_select" in out and "INSUFFICIENT" in out
