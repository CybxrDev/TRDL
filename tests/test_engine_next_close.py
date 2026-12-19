"""Engine: execution at the next close (spec M7 §7, P-M7-6).

Hand-built `PanelStrategy` fakes (the scripted `Panel` of `test_engine_exits_v2`), synthetic
stores only. Covers: entry at close t+1 (price, costs = open costs, `close_participation`
cap), no intrabar check on the entry session, rule / time exits at the next close, the
overnight hold, missing bars, a split on the fill day, shorts, minute mode, T-LA-EXE, chunk
invariance, the `next_open` default unchanged, assumptions block and hash omission."""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import Any

import polars as pl
import pytest
from test_engine import (
    CFG,
    LA_SESS,
    START,
    Mkt,
    assert_same_equity,
    assert_same_trades,
    base_mkt,
    build,
    clean,
    events,
    one,
    random_mkt,
    run,
    sid,
)
from test_engine_exits_v2 import Panel, sig
from test_engine_minute_mode import flat, mframe, run_mode
from test_engine_panel import VecDip, one_chunk

from trdl.config import EngineConfig, Settings
from trdl.engine import costs, execution
from trdl.engine.engine import Plan, results_hash, run_backtest
from trdl.strategies.base import engine_cfg_for_hash, strategy_hash
from trdl.strategies.panel import ExitSpec, PortfolioSpec

A = sid("AAA")
CPF = PortfolioSpec(max_positions=10, max_position=0.20, max_gross=None, execution="next_close")
OPF = dataclasses.replace(CPF, execution="next_open", exit_execution=None)


def close_panel(script: dict, ex: ExitSpec | None = None, pf: PortfolioSpec = CPF) -> Panel:
    return Panel(script, ex or ExitSpec(max_hold=5), pf=pf)


# --------------------------------------------------------------------------- pure helpers


def test_schedule_venues_caps_and_cost_venue() -> None:
    assert execution.Schedule.of("next_open", None) == execution.Schedule("open", "open")
    assert execution.Schedule.of("next_close", None) == execution.Schedule("close", "close")
    s = execution.Schedule.of("next_close", "next_open")
    assert (s.entry, s.exit, s.uses_close) == ("close", "open", True)
    assert not execution.Schedule().uses_close
    with pytest.raises(ValueError):
        execution.venue_of("at_vwap")
    with pytest.raises(ValueError):
        execution.Schedule("open", "auction")  # type: ignore[arg-type]
    assert execution.close_cap_shares(20_000, CFG) == 100
    assert execution.close_cap_shares(None, CFG) == execution.close_cap_shares(-1.0, CFG) == 0
    assert execution.close_fill_price(20.0, "buy", 10.0) == costs.fill_price(20.0, "buy", 10.0)
    with pytest.raises(ValueError):
        execution.close_fill_price(0.0, "buy", 1.0)
    a = costs.cost_bps(20.0, 5e6, 500, 1e5, CFG, "open")
    assert costs.cost_bps(20.0, 5e6, 500, 1e5, CFG, "close") == a  # P-M7-6: same costs
    with pytest.raises(ValueError, match="venue"):
        costs.cost_bps(20.0, 5e6, 500, 1e5, CFG, "auction")  # type: ignore[arg-type]
    assert execution.assumptions(execution.Schedule(), CFG) == []
    assert len(execution.assumptions(s, CFG)) == 3


def test_close_participation_is_hash_omitted_at_default() -> None:
    assert "close_participation" not in engine_cfg_for_hash(EngineConfig())
    assert engine_cfg_for_hash(EngineConfig(close_participation=0.01))["close_participation"]
    p = close_panel(sig(base_mkt(), 40))
    assert strategy_hash(p, EngineConfig()) != strategy_hash(
        p, EngineConfig(close_participation=0.01)
    )
    assert Plan.of(p).schedule == execution.Schedule("close", "close")


# --------------------------------------------------------------------------- entries


def test_signal_at_t_enters_at_close_t1_with_open_costs(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 41, 19.5, 20.6, 19.4, 19.8)  # fill at the close 19.8, not the open 19.5
    t = one(run(settings, m, close_panel(sig(m, 40)), hi=60))
    assert (t.signal_session, t.entry_session, t.entry_open_raw) == (m.d(40), m.d(41), 19.8)
    assert t.entry_fill > 19.8 and t.stop_level_raw is None
    # same size and price at the open of a market whose d41 opens at 19.8 → same costs
    m2 = base_mkt("AAA")
    m2.bar("AAA", 41, 19.8, 20.6, 19.4, 19.8)
    o = one(run(settings, m2, close_panel(sig(m2, 40), pf=OPF), hi=60))
    assert o.entry_open_raw == 19.8 and o.shares_entry == t.shares_entry
    assert (o.entry_cost_bps, o.entry_fill) == (t.entry_cost_bps, t.entry_fill)
    assert o.entry_commission == t.entry_commission


def test_close_participation_cap(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.flat("AAA", 20.0, vol=20_000)  # ADV 20k sh: open cap 200, close cap 100 (500 wanted)
    st = run(settings, m, close_panel(sig(m, 40)), hi=60)
    assert one(st).shares_entry == 100
    (e,) = events(st, "close_participation_capped")
    assert e.session == m.d(41) and "close=20.0" in e.detail
    assert st.counters["close_participation_capped"] == 1
    assert events(st, "volume_capped") == []
    st2 = run(settings, m, close_panel(sig(m, 40)), EngineConfig(close_participation=0.02), hi=60)
    assert one(st2).shares_entry == 400
    so = run(settings, m, close_panel(sig(m, 40), pf=OPF), hi=60)
    assert one(so).shares_entry == 200 and len(events(so, "volume_capped")) == 1


def test_no_intrabar_check_on_entry_session_stop_from_t2(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 41, 20.0, 20.0, 15.0, 20.0)  # would hit a 3 % stop; entry is at the close
    m.bar("AAA", 42, 20.0, 20.0, 19.0, 19.8)  # stop 19.40 (entry_ref = fill close 20)
    t = one(run(settings, m, close_panel(sig(m, 40), ExitSpec(stop_pct=0.03)), hi=60))
    assert (t.entry_session, t.exit_session, t.exit_reason) == (m.d(41), m.d(42), "stop")
    assert t.exit_ref_raw == pytest.approx(19.4)


def test_trailing_peak_excludes_the_entry_session_high(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 41, 20.0, 30.0, 20.0, 20.0)  # high before the close entry
    m.bar("AAA", 42, 20.0, 20.0, 19.5, 20.0)  # trail 5 % of 20 = 19.0 → no exit
    ex = ExitSpec(trail_pct=0.05, max_hold=5)
    t = one(run(settings, m, close_panel(sig(m, 40), ex), hi=60))
    assert t.exit_reason == "time" and t.exit_session == m.d(47)


# --------------------------------------------------------------------------- exits


def test_rule_exit_at_close_t_fills_at_close_t1(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 46, 20.5, 21.0, 20.0, 20.7)
    script = {**sig(m, 40), m.d(45): {A: {"x": True}}}
    t = one(run(settings, m, close_panel(script, ExitSpec(max_hold=20, uses_x=True)), hi=60))
    assert (t.exit_reason, t.exit_signal_session, t.exit_session) == ("rule_exit", m.d(45),
                                                                      m.d(46))  # fmt: skip
    assert t.exit_ref_raw == 20.7 and t.exit_fill < 20.7
    assert t.holding_sessions == 5


def test_time_exit_counts_held_from_the_fill_close(settings: Settings) -> None:
    m = base_mkt("AAA")
    t = one(run(settings, m, close_panel(sig(m, 40), ExitSpec(max_hold=3)), hi=60))
    # entry close d41 (held 0), held 3 at the close of d44 → fill at the close of d45
    assert (t.entry_session, t.exit_signal_session, t.exit_session) == (m.d(41), m.d(44),
                                                                        m.d(45))  # fmt: skip
    assert t.exit_reason == "time"


def test_overnight_hold_close_entry_open_exit(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 41, 20.0, 20.0, 20.0, 19.0)
    m.bar("AAA", 42, 19.6, 20.0, 19.0, 19.9)
    pf = dataclasses.replace(CPF, exit_execution="next_open")
    t = one(run(settings, m, close_panel(sig(m, 40, max_hold=0), ExitSpec(), pf), hi=60))
    assert (t.entry_session, t.entry_open_raw) == (m.d(41), 19.0)
    assert (t.exit_signal_session, t.exit_session, t.exit_ref_raw) == (m.d(41), m.d(42), 19.6)
    assert t.holding_sessions == 1


def test_no_bar_at_t1_unfilled_and_exit_stays_pending(settings: Settings) -> None:
    m = base_mkt("AAA", "BBB")
    m.drop("AAA", 41)
    st = run(settings, m, close_panel(sig(m, 40)), hi=60)
    assert st.trades == []
    (e,) = events(st, "unfilled_no_bar")
    assert (e.session, e.sid) == (m.d(41), A)
    m2 = base_mkt("AAA")
    m2.drop("AAA", 46)
    m2.bar("AAA", 47, 20.0, 20.5, 19.9, 20.3)
    script = {**sig(m2, 40), m2.d(45): {A: {"x": True}}}
    t = one(run(settings, m2, close_panel(script, ExitSpec(max_hold=20, uses_x=True)), hi=60))
    assert (t.exit_reason, t.exit_session, t.exit_ref_raw) == ("rule_exit", m2.d(47), 20.3)


def test_split_effective_on_the_fill_session(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.flat("AAA", 20.0, hi=41, vol=20_000)
    m.flat("AAA", 10.0, lo=41, vol=40_000)  # 2:1 effective on d41 (the fill session)
    m.splits.append(("AAA", m.d(41), 1.0, 2.0))
    t = one(run(settings, m, close_panel(sig(m, 40, stop_dist=1.0), ExitSpec(
        uses_stop_dist=True, max_hold=5)), hi=60))  # fmt: skip
    # signal ADV 20k pre-split = 40k post-split shares → close cap 200 at the post-split close
    assert (t.entry_open_raw, t.shares_entry, t.split_ratio_during_hold) == (10.0, 200, 1.0)
    assert t.stop_level_raw == pytest.approx(9.5)  # frozen $1 distance halved by the split


def test_short_mirrored_at_the_close(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 41, 20.0, 25.0, 20.0, 20.0)  # would hit a 3 % short stop intrabar
    m.bar("AAA", 43, 20.0, 20.7, 19.8, 20.5)  # stop 20.60 from the fill close 20
    pf = dataclasses.replace(CPF, direction="short")
    t = one(run(settings, m, close_panel(sig(m, 40), ExitSpec(stop_pct=0.03), pf), hi=60))
    assert t.side == "short" and t.shares_entry < 0
    assert (t.entry_session, t.entry_open_raw) == (m.d(41), 20.0) and t.entry_fill < 20.0
    assert (t.exit_session, t.exit_reason) == (m.d(43), "stop")
    assert t.exit_ref_raw == pytest.approx(20.6)


# --------------------------------------------------------------------------- minute mode


def test_minute_mode_close_fill_uses_day_close_and_skips_minute_walk(
    settings: Settings,
) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 41, 20.0, 20.0, 15.0, 20.0)
    low = (20.0, 20.0, 15.0, 20.0, 1000.0)
    data = {m.d(41): {A: mframe(flat(20.0, m200=low))}}  # minute 200 crosses the stop
    strat = close_panel(sig(m, 40), ExitSpec(stop_pct=0.03, max_hold=3))
    st, mm = run_mode(settings, m, strat, data)
    t = one(st)
    assert (t.entry_session, t.entry_open_raw, t.exit_reason) == (m.d(41), 20.0, "time")
    assert t.exit_ref_raw == 20.0 and t.exit_session == m.d(45)  # close fill, no minutes
    assert mm is not None
    src = mm.source  # type: ignore[attr-defined]
    assert all(A not in want for d, want in src.requests if d == m.d(41))
    assert st.counters["minute_fallback_no_open_minutes"] == 0


# --------------------------------------------------------------------------- invariants


def test_t_la_exe_perturbing_t1_bars_keeps_decisions_of_t(settings: Settings) -> None:
    base = random_mkt(LA_SESS, seed=5)
    k = START + 60
    pert = Mkt(list(base.sessions), {t: dict(b) for t, b in base.bars.items()})
    for bs in pert.bars.values():
        if base.d(k) in bs:
            o, h, lo, c, v = bs[base.d(k)]
            bs[base.d(k)] = (o * 1.3, h * 1.5, lo * 0.7, c * 0.8, v * 3)
    strat = VecDip(execution="next_close")
    a = run(settings, base, strat)
    b = run(settings, pert, strat)

    def decided(st: Any) -> list[tuple[str, dt.date, float]]:
        return sorted(
            (t.sid, t.signal_session, t.signal_close_raw)
            for t in st.trades
            if t.signal_session < base.d(k)
        )

    assert decided(a) and decided(a) == decided(b)
    before = [t for t in a.trades if t.exit_session < base.d(k)]
    assert_same_trades(before, [t for t in b.trades if t.exit_session < base.d(k)])
    pend = [e for e in a.events if e.event == "entry" and e.session == base.d(k)]
    assert all("venue=close" in e.detail for e in pend)


def test_chunk_invariance_with_close_fills(settings: Settings) -> None:
    yearly, single = one_chunk(settings, random_mkt(LA_SESS, seed=11),
                               VecDip(execution="next_close"))  # fmt: skip
    assert yearly.trades
    assert_same_trades(yearly.trades, single.trades)
    assert_same_equity(yearly.equity, single.equity)
    assert results_hash(yearly) == results_hash(single)


def test_next_open_default_is_unchanged_daily_and_minute(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=11)
    plain = run(settings, m, VecDip())
    explicit = run(settings, m, VecDip(execution="next_open", exit_execution="next_open"))
    assert plain.trades and results_hash(plain) == results_hash(explicit)
    closed = run(settings, m, VecDip(execution="next_close"))
    assert results_hash(closed) != results_hash(plain)
    mm = base_mkt("AAA")
    data = {mm.d(41): {A: mframe(flat(20.0))}}
    s1, _ = run_mode(settings, mm, close_panel(sig(mm, 40), pf=OPF), data)
    s2, _ = run_mode(settings, mm, close_panel(sig(mm, 40), pf=dataclasses.replace(
        OPF, exit_execution="next_open")), data)  # fmt: skip
    assert results_hash(s1) == results_hash(s2)


def test_assumptions_block_lists_close_fill_terms(settings: Settings) -> None:
    m = base_mkt("AAA")
    build(settings, m)
    res = run_backtest(close_panel(sig(m, 40)), (m.d(START), m.d(-1)), CFG, settings,
                       code_version=clean)  # fmt: skip
    text = (res.run_dir / "summary.md").read_text()
    assert "## Assumptions" in text and "close-fill participation cap" in text
    assert "P-M7-6" in text
    res2 = run_backtest(close_panel(sig(m, 40), pf=OPF), (m.d(START), m.d(-1)), CFG, settings,
                        code_version=clean)  # fmt: skip
    assert "## Assumptions" not in (res2.run_dir / "summary.md").read_text()


def test_close_fill_frame_is_never_needed_beyond_t1(settings: Settings) -> None:
    """Truncating the data right after the fill session changes nothing up to it."""
    m = base_mkt("AAA")
    m.bar("AAA", 41, 19.5, 20.6, 19.4, 19.8)
    st = run(settings, m, close_panel(sig(m, 40), ExitSpec(max_hold=1)), hi=41)
    (t,) = st.trades  # closed at the end of the period, entered at the close of d41
    assert (t.entry_session, t.entry_open_raw, t.exit_reason) == (m.d(41), 19.8, "end_of_period")
    assert pl.Series([t.exit_ref_raw]).item() == 19.8
