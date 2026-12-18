"""Engine: shorts (M2 spec §9.4, P-4) — T-SHORT-1.

Every §9.4 rule with a hand-computed case: short sale at the next open with sell costs and
negative shares, cover with buy costs, mirrored stop/target/gap rules (stop first when a bar
touches both — the adverse side), trailing from the trough of lows through d−1, borrow fee by
cost tier accrued at each close, not-shortable tiers / price floor, dividends paid, splits,
gross limit on Σ|value|, margin call, mirrored delisting (buyout / failure / unknown × 1.30,
sensitivity × 2.0), mirrored `gain` for stateful exits, `equity.csv` gross/net columns, the
short trade columns and the labelled assumptions in the run summary, and a compiled
`direction: short` DSL rule end to end. Synthetic data only.
"""

from __future__ import annotations

import csv
import io
import math

import polars as pl
import pytest
from test_engine import (
    CFG,
    LA_SESS,
    START,
    Mkt,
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
from test_engine_exits_v2 import Panel, Recorder, sig
from test_engine_panel import one_chunk

from trdl.config import EngineConfig, Settings
from trdl.data.paths import DataPaths
from trdl.data.store import Store
from trdl.dsl.strategy import load_rule
from trdl.engine import fills
from trdl.engine.engine import (
    SimState,
    equity_csv_bytes,
    results_hash,
    run_backtest,
    short_assumptions,
    shortable,
    simulate_store,
)
from trdl.engine.metrics import compute_metrics
from trdl.engine.portfolio import EquityRow, Portfolio
from trdl.eval.metrics import equity_series
from trdl.report.summary import cost_totals
from trdl.report.trades import SHORT_COLUMNS, TRADE_COLUMNS, trades_csv_bytes
from trdl.strategies.panel import ExitSpec, PortfolioSpec, SizingSpec

NOCOST = EngineConfig(costs_enabled=False)
SPF = PortfolioSpec(direction="short", max_positions=10, max_position=0.20, max_gross=None)


def short(script: dict, ex: ExitSpec | None = None, **kw) -> Panel:
    return Panel(script, ex or ExitSpec(max_hold=5), pf=kw.pop("pf", SPF), **kw)


def borrow(n_shares: float, px: float, rate: float, closes: int) -> float:
    return closes * n_shares * px * rate / 252.0


# --------------------------------------------------------------------------- pure helpers


def test_short_levels_and_bar_rules() -> None:
    lv = fills.exit_levels(20.0, 0.03, 0.06, short=True)
    assert (lv.stop, lv.target) == (pytest.approx(20.6), pytest.approx(18.8))
    with pytest.raises(ValueError):
        fills.exit_levels(20.0, None, 1.0, short=True)
    dl = fills.dist_levels(20.0, None, None, 1.5, 2.0, short=True)
    assert (dl.stop, dl.target) == (21.5, 18.0)
    assert fills.dist_levels(20.0, None, None, None, 25.0, short=True).target is None
    ev = fills.evaluate_exit_bar_short
    assert ev(21.0, 21.0, 20.9, 20.6, 18.8, False) == fills.ExitHit("stop_gap", 21.0)
    assert ev(18.5, 18.6, 18.0, 20.6, 18.8, False) == fills.ExitHit("target_gap", 18.5)
    # one bar touches both: the adverse side (stop) is assumed to print first
    assert ev(20.0, 20.7, 18.7, 20.6, 18.8, False) == fills.ExitHit("stop", 20.6)
    assert ev(20.0, 20.2, 18.5, 20.6, 18.8, False) == fills.ExitHit("target", 18.8)
    # entry session: the open is the fill, never a gap
    assert ev(21.0, 21.0, 21.0, 20.6, 18.8, True) == fills.ExitHit("stop", 20.6)
    assert ev(20.0, 20.5, 19.0, 20.6, 18.8, False) is None
    tr = fills.Trail(20.0, pct=0.10, short=True)
    assert tr.level == pytest.approx(22.0)
    assert tr.extended(30.0, 21.0) is tr  # a higher low never raises the trough
    assert tr.extended(25.0, 17.0).level == pytest.approx(18.7)
    assert tr.rescaled(2.0) == fills.Trail(10.0, pct=0.10, short=True)
    assert fills.Trail(20.0, dist=1.0, short=True).level == 21.0
    assert fills.effective_stop_short(23.0, tr) == (pytest.approx(22.0), True)
    assert fills.effective_stop_short(21.0, tr) == (21.0, False)


def test_shortable_tiers_and_price_floor() -> None:
    assert shortable(20.0, 150e6, CFG) == (0.005, "tier=T1")
    assert shortable(20.0, 30e6, CFG)[0] == 0.01
    assert shortable(20.0, 20e6, CFG)[0] == 0.03
    assert shortable(20.0, 2e6, CFG)[0] == 0.08
    assert shortable(20.0, 1.9e6, CFG)[0] is None  # T5
    assert shortable(20.0, 1e5, CFG)[0] is None  # T6
    assert shortable(20.0, None, CFG)[0] is None  # unknown liquidity → T6
    assert shortable(4.99, 150e6, CFG)[0] is None and shortable(5.0, 150e6, CFG)[0] == 0.005


# --------------------------------------------------------------------------- fills and costs


def test_short_sale_sell_costs_and_cover_buy_costs_hand_computed(settings: Settings) -> None:
    m = base_mkt("AAA")  # $20 × 1e6 sh/day → mdv20 $20M → tier T3 (12 + 8 bps), 3 %/yr
    m.bar("AAA", 47, 19.0, 19.0, 19.0, 19.0)
    m.flat("AAA", 19.0, lo=47)
    st = run(settings, m, short(sig(m, 40)))  # max_hold 5: exit at open of s47
    t = one(st)
    n = 500  # floor(0.10 · 100 000 / 20)
    impact = 100.0 * math.sqrt(n / 1e6)
    bps = 12.0 + 8.0 + impact
    fill_in = 20.0 * (1 - bps / 1e4)
    comm_in = max(1.0, 0.005 * n) + n * fill_in * 0.3 / 1e4  # commission + sell fee
    fill_out = 19.0 * (1 + bps / 1e4)
    comm_out = max(1.0, 0.005 * n)  # buy: no sell fee
    fee = borrow(n, 20.0, 0.03, 6)  # closes s41..s46 at $20; covered at the s47 open
    assert (t.side, t.shares_entry, t.shares_exit) == ("short", -n, -n)
    assert (t.entry_session, t.exit_session, t.exit_reason) == (m.d(41), m.d(47), "time")
    assert t.entry_cost_bps == pytest.approx(bps) and t.exit_cost_bps == pytest.approx(bps)
    assert t.entry_fill == pytest.approx(fill_in) and t.exit_fill == pytest.approx(fill_out)
    assert t.entry_commission == pytest.approx(comm_in)
    assert t.exit_commission_and_fees == pytest.approx(comm_out)
    assert t.borrow_rate == 0.03 and t.borrow_fee_cash == pytest.approx(fee)
    assert t.gross_pnl == pytest.approx(n * (20.0 - 19.0))  # pre-cost, no borrow
    net = n * fill_in - comm_in - n * fill_out - comm_out - fee
    assert t.net_pnl == pytest.approx(net)
    assert t.net_return_pct == pytest.approx(100 * net / (n * fill_in - comm_in))
    assert st.portfolio.cash == pytest.approx(100_000 + net)
    assert (t.stop_level_raw, t.target_level_raw) == (None, None)


def test_borrow_fee_accrues_each_close_by_tier_and_marks_equity(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.flat("BIG", 20.0, vol=6e6)  # $120M → T1, 0.5 %/yr
    script = {m.d(40): {sid("AAA"): {"score": 0.0}, sid("BIG"): {"score": 1.0}}}
    st = run(settings, m, short(script), cfg=NOCOST)
    by = {t.sid: t for t in st.trades}
    # 6 closes held (s41..s46), time exit at the open of s47; flat price → net = −borrow
    assert by[sid("AAA")].borrow_fee_cash == pytest.approx(borrow(500, 20.0, 0.03, 6))
    assert by[sid("BIG")].borrow_fee_cash == pytest.approx(borrow(500, 20.0, 0.005, 6))
    for t in st.trades:
        assert t.net_pnl == pytest.approx(-t.borrow_fee_cash) and t.gross_pnl == 0.0
    row = next(r for r in st.equity if r.session == m.d(41))
    first = borrow(500, 20.0, 0.03, 1) + borrow(500, 20.0, 0.005, 1)
    assert row.cash == pytest.approx(100_000 + 20_000 - first)
    assert row.positions_value == -20_000.0 and row.equity == pytest.approx(100_000 - first)
    assert (row.gross_value, row.net_value) == (20_000.0, -20_000.0)
    # cost multiplier (M3 variants) scales the borrow fee
    pf = Portfolio(NOCOST)
    pf.open_position(sid="X", ticker="X", signal_session=m.d(0), signal_close_raw=20.0,
                     signal_sma20_raw_equiv=None, entry_session=m.d(1), entry_sidx=1,
                     entry_open_raw=20.0, entry_fill=20.0, shares=100, entry_cost_bps=0.0,
                     entry_commission=0.0, entry_src="s", stop_loss=None, take_profit=None,
                     side="short", borrow_rate=0.08)  # fmt: skip
    assert pf.accrue_borrow(m.d(1), 2.0) == pytest.approx(2 * 100 * 20.0 * 0.08 / 252)


def test_not_shortable_tiers_and_price_below_5(settings: Settings) -> None:
    m = base_mkt("OK")
    m.flat("T4", 20.0, vol=1.0e5)  # $2M → T4, shortable at 8 %
    m.flat("T5", 20.0, vol=5.0e4)  # $1M → T5
    m.flat("T6", 20.0, vol=1.0e4)  # $0.2M → T6
    m.flat("PENNY", 4.0, vol=1e8)  # $400M but close < $5
    script = {m.d(40): {sid(t): {"score": float(k)}
                        for k, t in enumerate(("OK", "T4", "T5", "T6", "PENNY"))}}  # fmt: skip
    st = run(settings, m, short(script), cfg=NOCOST)
    assert sorted(t.sid for t in st.trades) == [sid("OK"), sid("T4")]
    assert {t.sid: t.borrow_rate for t in st.trades} == {sid("OK"): 0.03, sid("T4"): 0.08}
    ns = events(st, "not_shortable")
    assert sorted(e.sid for e in ns) == [sid("PENNY"), sid("T5"), sid("T6")]
    assert all(e.session == m.d(40) for e in ns)
    assert st.counters["not_shortable"] == 3
    assert compute_metrics(st, NOCOST)["short"]["events"]["not_shortable"] == 3


# --------------------------------------------------------------------------- levels


def test_mirrored_stop_target_gap_and_same_bar(settings: Settings) -> None:
    m = base_mkt("GAPUP", "BOTH", "TGT", "GAPDN", "ENTRY")
    m.bar("GAPUP", 42, 21.0, 21.5, 20.8, 21.2)  # open ≥ stop 20.6 → stop_gap at 21
    m.bar("BOTH", 42, 20.0, 20.7, 18.7, 19.0)  # high ≥ 20.6 and low ≤ 18.8 → stop at 20.6
    m.bar("TGT", 42, 20.0, 20.2, 18.5, 19.0)  # low ≤ 18.8 → target at 18.8
    m.bar("GAPDN", 42, 18.5, 18.6, 18.0, 18.2)  # open ≤ target → target_gap at 18.5
    m.bar("ENTRY", 41, 20.0, 20.9, 19.9, 20.5)  # entry session: high ≥ stop → stop (no gap)
    names = ("GAPUP", "BOTH", "TGT", "GAPDN", "ENTRY")
    script = {m.d(40): {sid(t): {"score": float(k)} for k, t in enumerate(names)}}
    ex = ExitSpec(stop_pct=0.03, target_pct=0.06, max_hold=5)
    st = run(settings, m, short(script, ex), cfg=NOCOST)
    got = {t.sid: (t.exit_reason, t.exit_session, t.exit_ref_raw) for t in st.trades}
    assert got[sid("GAPUP")] == ("stop_gap", m.d(42), 21.0)
    assert got[sid("BOTH")][:2] == ("stop", m.d(42)) and got[sid("BOTH")][2] == 20.6
    assert got[sid("TGT")][:2] == ("target", m.d(42))
    assert got[sid("TGT")][2] == pytest.approx(18.8)
    assert got[sid("GAPDN")] == ("target_gap", m.d(42), 18.5)
    assert got[sid("ENTRY")][:2] == ("stop", m.d(41))
    t = next(t for t in st.trades if t.sid == sid("BOTH"))
    assert t.stop_level_raw == pytest.approx(20.6) and t.target_level_raw == pytest.approx(18.8)
    assert t.net_pnl == pytest.approx(500 * (20.0 - 20.6) - t.borrow_fee_cash)


def test_short_trailing_uses_lows_through_previous_session_only(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 41, 20.0, 20.5, 19.0, 19.5)  # entry: today's low 19 must not lower today's level
    m.bar("AAA", 42, 19.5, 20.0, 17.0, 17.5)  # level 20.9 (trough 19); not 18.7
    m.bar("AAA", 43, 17.5, 19.0, 17.4, 18.5)  # level 18.7 (trough 17) → trailing at 18.7
    t = one(run(settings, m, short(sig(m, 40), ExitSpec(trail_pct=0.10)), cfg=NOCOST))
    assert (t.exit_reason, t.exit_session) == ("trailing", m.d(43))
    assert t.exit_ref_raw == pytest.approx(18.7) and t.trail_level_raw == pytest.approx(18.7)
    m2 = base_mkt("AAA")
    m2.bar("AAA", 42, 19.5, 20.0, 17.0, 17.5)
    m2.bar("AAA", 43, 19.0, 19.5, 18.9, 19.2)  # open ≥ 18.7 → trailing_gap at the open
    t2 = one(run(settings, m2, short(sig(m2, 40), ExitSpec(trail_pct=0.10)), cfg=NOCOST))
    assert (t2.exit_reason, t2.exit_ref_raw) == ("trailing_gap", 19.0)


def test_short_split_rescales_levels_and_shares(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.flat("AAA", 10.0, lo=43)  # 2:1 split on s43: stop 20.6 → 10.3, no fake stop at 10
    m.bar("AAA", 44, 10.0, 10.4, 9.9, 10.2)  # high 10.4 ≥ 10.3 → stop at 10.3
    m.splits.append(("AAA", m.d(43), 1.0, 2.0))
    ex = ExitSpec(stop_pct=0.03, max_hold=10)
    t = one(run(settings, m, short(sig(m, 40), ex), cfg=NOCOST))
    assert (t.exit_reason, t.exit_session) == ("stop", m.d(44))
    assert t.exit_ref_raw == pytest.approx(10.3)
    assert (t.shares_entry, t.shares_exit, t.split_ratio_during_hold) == (-500, -1000, 2.0)
    assert t.gross_pnl == pytest.approx(-1000 * 10.3 + 500 * 20.0)


def test_short_pays_dividend_on_ex_date(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.divs.append(("AAA", m.d(43), 0.5, "USD"))
    st = run(settings, m, short(sig(m, 40)), cfg=NOCOST)
    t = one(st)
    assert t.dividends_cash == pytest.approx(-250.0)  # −500 sh × $0.50
    assert t.gross_pnl == pytest.approx(-250.0)
    assert t.net_pnl == pytest.approx(-250.0 - t.borrow_fee_cash)
    ev = events(st, "dividend")
    assert len(ev) == 1 and ev[0].session == m.d(43) and "amount=-250.0" in ev[0].detail
    assert st.portfolio.cash == pytest.approx(100_000 + t.net_pnl)
    assert compute_metrics(st, NOCOST)["short"]["dividends_paid_usd"] == pytest.approx(250.0)


# --------------------------------------------------------------------------- exposure / margin


def test_max_gross_counts_absolute_short_value(settings: Settings) -> None:
    m = base_mkt("AAA", "BBB")
    pf = PortfolioSpec(direction="short", max_positions=10, max_position=0.20, max_gross=0.15)
    script = {**sig(m, 40), **sig(m, 42, "BBB")}
    st = run(settings, m, short(script, ExitSpec(max_hold=10), pf=pf), cfg=NOCOST)
    assert [t.sid for t in st.trades] == [sid("AAA")]
    g = events(st, "gross_limited")
    assert [e.sid for e in g] == [sid("BBB")] and "gross=10000.0" in g[0].detail


def test_margin_call_covers_all_shorts_next_open(settings: Settings) -> None:
    m = base_mkt("AAA", "BBB")
    m.bar("AAA", 42, 20.0, 30.0, 20.0, 30.0)  # 5 000 sh short: value 150k vs equity ≈ 50k
    m.flat("AAA", 30.0, lo=43)
    pf = PortfolioSpec(direction="short", max_positions=2, max_position=1.0, max_gross=None)
    script = {**sig(m, 40), **sig(m, 42, "BBB")}
    strat = short(script, ExitSpec(max_hold=20), pf=pf, sz=SizingSpec("fixed", fraction=1.0))
    st = run(settings, m, strat, cfg=NOCOST)
    t = one(st)  # BBB never entered: no new entries on a margin-call close
    assert (t.exit_reason, t.exit_signal_session, t.exit_session) == (
        "margin_call", m.d(42), m.d(43)
    )  # fmt: skip
    assert t.exit_ref_raw == 30.0 and t.shares_entry == -5000
    fee = borrow(5000, 20.0, 0.03, 1) + borrow(5000, 30.0, 0.03, 1)
    assert t.net_pnl == pytest.approx(-50_000 - fee)
    row = next(r for r in st.equity if r.session == m.d(42))
    assert row.equity == pytest.approx(50_000 - fee)
    mc = events(st, "margin_call")
    assert [(e.sid, e.session) for e in mc] == [(sid("AAA"), m.d(42))]
    assert not [p for p in events(st, "entry") if p.sid == sid("BBB")]
    assert compute_metrics(st, NOCOST)["exits_by_reason"]["margin_call"]["count"] == 1


def test_short_loss_beyond_cash_goes_negative_with_event(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 42, 70.0, 70.0, 70.0, 70.0)  # +250 %: equity < 0 at the close
    m.flat("AAA", 70.0, lo=43)
    pf = PortfolioSpec(direction="short", max_positions=1, max_position=1.0, max_gross=None)
    strat = short(sig(m, 40), ExitSpec(max_hold=20), pf=pf, sz=SizingSpec("fixed", fraction=1.0))
    st = run(settings, m, strat, cfg=NOCOST)
    t = one(st)
    assert t.exit_reason == "margin_call" and t.exit_session == m.d(43)
    assert st.portfolio.cash < 0 and st.portfolio.cash == pytest.approx(100_000 + t.net_pnl)
    assert [e.session for e in events(st, "negative_cash")] == [m.d(43)]


# --------------------------------------------------------------------------- delisting


def test_short_delisting_buyout_failure_unknown_and_sensitivity(settings: Settings) -> None:
    m = base_mkt("LIVE")
    for t in ("BUY", "FAIL", "UNK"):
        m.flat(t, 20.0, hi=46)  # last bar s45
        m.delisted[t] = m.d(46)
    p = DataPaths.from_settings(settings)
    p.delisting_classifications.parent.mkdir(parents=True, exist_ok=True)
    p.delisting_classifications.write_text(
        "sid,class,evidence_url,note\nS_BUY,cash_buyout,x,\nS_FAIL,failure,x,\n"
    )
    script = {m.d(40): {sid(t): {"score": float(k)} for k, t in enumerate(("BUY", "FAIL", "UNK"))}}
    st = run(settings, m, short(script, ExitSpec(max_hold=20)), cfg=NOCOST)
    by = {t.sid: t for t in st.trades}
    fee = borrow(500, 20.0, 0.03, 5)  # closes s41..s45; closed in step 5 of s46
    buy, fail, unk = by["S_BUY"], by["S_FAIL"], by["S_UNK"]
    assert (buy.exit_reason, buy.exit_ref_raw, buy.haircut) == ("delist_cash_buyout", 20.0, 0.0)
    assert buy.net_pnl == pytest.approx(-fee)
    assert (fail.exit_reason, fail.exit_ref_raw) == ("delist_failure", 0.0)
    assert fail.net_pnl == pytest.approx(500 * 20.0 - fee)  # cover at 0: keeps the proceeds
    assert unk.exit_reason == "delist_unknown" and unk.delist_class == "unknown"
    assert unk.exit_ref_raw == pytest.approx(26.0) and unk.haircut == pytest.approx(-0.3)
    assert unk.net_pnl == pytest.approx(500 * (20.0 - 26.0) - fee)
    assert unk.net_pnl_unknown_full_loss == pytest.approx(500 * (20.0 - 40.0) - fee)  # × 2.0
    assert buy.net_pnl_unknown_full_loss == buy.net_pnl
    for t in (buy, fail, unk):
        assert t.exit_session == m.d(46) and t.last_raw_close == 20.0
    ds = compute_metrics(st, NOCOST)["delist_stale"]
    assert ds["count"] == 3 and ds["unknown_count"] == 1
    assert ds["unknown_net_pnl_full_loss"] == pytest.approx(unk.net_pnl_unknown_full_loss)


def test_short_end_of_period_without_bar_uses_short_stale_rule(settings: Settings) -> None:
    m = base_mkt("LIVE")
    m.flat("GONE", 20.0, hi=-1)  # no bar on the final session (D-051)
    t = one(run(settings, m, short(sig(m, 80, "GONE"), ExitSpec(max_hold=20)), cfg=NOCOST))
    assert t.exit_reason == "stale_unknown" and t.exit_ref_raw == pytest.approx(26.0)


# --------------------------------------------------------------------------- state exits


def test_stateful_exit_gain_is_mirrored_for_shorts(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.flat("AAA", 19.0, lo=42)  # shorted at 20, closes at 19: gain = +5 %

    def fn(held: pl.DataFrame) -> list[bool]:
        return [g > 0.04 for g in held["gain"]]

    strat = short(sig(m, 40), ExitSpec(has_state_exit=True), state_fn=fn)
    t = one(run(settings, m, strat, cfg=NOCOST))
    assert (t.exit_reason, t.exit_signal_session, t.exit_session) == (
        "rule_exit", m.d(42), m.d(43)
    )  # fmt: skip
    assert strat.held_frames[1]["gain"][0] == pytest.approx(-(19.0 / 20.0 - 1))


# --------------------------------------------------------------------------- outputs


def test_equity_csv_gross_net_columns_only_with_shorts(settings: Settings) -> None:
    m = base_mkt("AAA")
    st = run(settings, m, short(sig(m, 40)), cfg=NOCOST)
    lines = equity_csv_bytes(st.equity).decode().splitlines()
    assert lines[0] == "session,cash,positions_value,equity,n_positions,gross_value,net_value"
    row = next(r for r in st.equity if r.session == m.d(42))
    assert lines[1 + st.equity.index(row)].endswith(",10000.0,-10000.0")
    es = equity_series(st.equity)
    assert es.gross_value[st.equity.index(row)] == 10_000.0
    assert es.net_value[st.equity.index(row)] == -10_000.0
    df = pl.read_csv(io.BytesIO(equity_csv_bytes(st.equity)), try_parse_dates=True)
    assert equity_series(df).gross_value == es.gross_value
    long_rows = [EquityRow(m.d(0), 1.0, 2.0, 3.0, 1, 2.0, 2.0)]
    assert equity_csv_bytes(long_rows).decode().splitlines()[0].endswith("n_positions")
    met = compute_metrics(st, NOCOST)
    assert met["avg_exposure"] > 0 and met["short"]["avg_exposure_net"] < 0


def test_trades_csv_short_columns_and_negative_shares(settings: Settings) -> None:
    m = base_mkt("AAA")
    st = run(settings, m, short(sig(m, 40)))
    rows = list(csv.DictReader(io.StringIO(trades_csv_bytes(st.trades).decode())))
    assert list(rows[0]) == [*TRADE_COLUMNS, *SHORT_COLUMNS]
    assert rows[0]["side"] == "short" and rows[0]["shares_entry"] == "-500"
    assert rows[0]["borrow_rate"] == "0.03"
    ct = cost_totals(st.trades)
    assert ct["borrow_fees"] == pytest.approx(st.trades[0].borrow_fee_cash)
    assert ct["entry_spread_slip_impact"] > 0 and ct["exit_spread_slip_impact"] > 0
    met = compute_metrics(st, CFG)
    t = st.trades[0]
    sell_fee = 500 * t.entry_fill * 0.3 / 1e4
    assert met["costs_usd"]["sell_fees"] == pytest.approx(sell_fee)
    assert met["costs_usd"]["commission_exit"] == pytest.approx(t.exit_commission_and_fees)
    assert met["costs_usd"]["borrow_fees"] == pytest.approx(t.borrow_fee_cash)
    assert met["short"]["borrow_fees_usd"] == pytest.approx(t.borrow_fee_cash)


def test_run_summary_labels_short_assumptions(settings: Settings) -> None:
    m = base_mkt("AAA")
    build(settings, m)
    res = run_backtest(short(sig(m, 40)), (m.d(START), m.d(-1)), CFG, settings,
                       code_version=clean)  # fmt: skip
    text = (res.run_dir / "summary.md").read_text()
    assert "## Short-side assumptions (M2 §9.4)" in text
    for line in short_assumptions(CFG):
        assert line in text
    assert "ASSUMPTION borrow fee" in text and "T1 0.5 %" in text and "T4 8 %" in text
    assert "tiers T5, T6" in text and "×1.3" in text and "borrow fees accrued" in text
    eq = (res.run_dir / "equity.csv").read_text().splitlines()[0]
    assert eq.endswith("gross_value,net_value")
    assert "short" in res.metrics and res.state.trades[0].side == "short"


def test_long_run_has_no_short_outputs(settings: Settings) -> None:
    m = base_mkt("AAA")
    build(settings, m)
    long_pf = PortfolioSpec(max_positions=10, max_position=0.20, max_gross=None)
    res = run_backtest(Panel(sig(m, 40), ExitSpec(max_hold=5), pf=long_pf),
                       (m.d(START), m.d(-1)), CFG, settings, code_version=clean)  # fmt: skip
    text = (res.run_dir / "summary.md").read_text()
    assert "Short-side" not in text and "short" not in res.metrics
    assert "borrow_fees" not in res.metrics["costs_usd"]
    assert (res.run_dir / "equity.csv").read_text().splitlines()[0].endswith("n_positions")


# --------------------------------------------------------------------------- DSL end to end

SHORT_RULE = """name: short_overextended
direction: short
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close > sma(5) * 1.03
  rank by close / sma(5) desc
exit:
  stop: 6%
  target: 8%
  trailing: 10%
  max_hold: 10d
  when: held >= 3d and gain < -2%
size: 10% of equity
portfolio:
  max_positions: 5
  max_position: 20%
"""


def _check_short_trades(st: SimState) -> None:
    assert len(st.trades) >= 5
    for t in st.trades:
        assert t.side == "short" and t.shares_entry < 0 and t.borrow_rate is not None
        assert t.signal_close_raw >= 5.0
        if t.split_ratio_during_hold == 1.0 and t.stop_level_raw is not None:
            assert t.stop_level_raw == pytest.approx(t.entry_open_raw * 1.06)
            assert t.target_level_raw == pytest.approx(t.entry_open_raw * 0.92)
        if t.exit_reason == "stop":  # hit at the level from below (high ≥ stop)
            assert t.exit_ref_raw >= t.entry_open_raw * t.split_ratio_during_hold**-1 * 0.999
        assert t.net_pnl == pytest.approx(
            t.shares_exit * t.exit_fill - t.exit_commission_and_fees
            - (t.shares_entry * t.entry_fill + t.entry_commission)
            + t.dividends_cash - t.borrow_fee_cash
        )  # fmt: skip


def test_compiled_short_rule_end_to_end_and_chunk_invariance(settings: Settings) -> None:
    m: Mkt = random_mkt(LA_SESS, seed=11)
    strat = load_rule(SHORT_RULE)
    assert strat.portfolio_spec().direction == "short"
    strat.validate(CFG)
    rec = Recorder(strat)
    build(settings, m)
    st, _ = simulate_store(Store(settings, code_version=clean), rec, CFG, m.d(START), m.d(-1))
    _check_short_trades(st)
    yearly, single = one_chunk(settings, m, load_rule(SHORT_RULE))
    assert_same_trades(yearly.trades, single.trades)
    assert results_hash(yearly) == results_hash(st)
    assert [e.sid for e in events(st, "not_shortable")] == []  # all random sids are T3-ish


def test_short_run_is_deterministic(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=3)
    build(settings, m)
    a, _ = simulate_store(Store(settings, code_version=clean), load_rule(SHORT_RULE), CFG,
                          m.d(START), m.d(-1))  # fmt: skip
    b, _ = simulate_store(Store(settings, code_version=clean), load_rule(SHORT_RULE), CFG,
                          m.d(START), m.d(-1))  # fmt: skip
    assert results_hash(a) == results_hash(b) and a.trades


def test_metrics_trade_count_and_win_rate_on_short_run(settings: Settings) -> None:
    """Regression (rule CLI report, D-061): the short-cost loop in `compute_metrics` reused `n`
    (the trade count) for the short share count, corrupting `n_trades` / `win_rate` on any run
    with shorts. Behavioural: a compiled short run with several winners and losers."""
    m = random_mkt(LA_SESS, seed=11)
    build(settings, m)
    st, _ = simulate_store(Store(settings, code_version=clean), load_rule(SHORT_RULE), CFG,
                           m.d(START), m.d(-1))  # fmt: skip
    trades = st.trades
    wins = sum(1 for t in trades if t.net_pnl > 0)
    assert len(trades) >= 3 and all(t.side == "short" for t in trades)
    assert 0 < wins < len(trades)  # win_rate is neither 0 nor 1: the count really matters
    # the corrupted count was the last short's share count: make sure it differs here
    assert abs(trades[-1].shares_entry) != len(trades)
    met = compute_metrics(st, CFG)
    assert met["n_trades"] == len(trades)
    assert met["win_rate"] == pytest.approx(wins / len(trades))
    assert met["short"]["n_trades"] == len(trades)
