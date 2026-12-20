"""Engine: beta-hedge overlay (spec M7 §4.2, P-M7-4).

Scripted v3 panels (`beta_h` column) and compiled DSL rules on synthetic stores: the hand
example (2 longs β 1.2 / 0.8 → short SPY Σ value·β), the band, a net-short book hedged long,
no instrument bar (order pending), borrow / dividends / period-end close of the hedge,
hedge trades outside `trades.csv`, the hedge in gross and margin, β from bars ≤ t, chunk
invariance, and unhedged rules byte-identical."""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path
from typing import Any

import pytest
from test_engine import (
    CFG,
    LA_SESS,
    START,
    Mkt,
    assert_same_equity,
    base_mkt,
    clean,
    events,
    random_mkt,
    run,
    sid,
)
from test_engine_panel import one_chunk
from test_engine_reweight import WPanel

from trdl.config import EngineConfig, Settings
from trdl.dsl.strategy import load_rule
from trdl.engine import overlay
from trdl.engine.engine import (
    equity_csv_bytes,
    hedge_trades_csv_bytes,
    results_hash,
    run_backtest,
    shortable,
)
from trdl.engine.portfolio import Portfolio
from trdl.report.trades import trades_csv_bytes
from trdl.strategies.panel import ExitSpec, HedgeSpec, PortfolioSpec, SizingSpec, VolTargetSpec

NOCOST = EngineConfig(costs_enabled=False)
EQ = SizingSpec("equal")
SPY = HedgeSpec("SPY", "beta", 252, 0.02)
PF = PortfolioSpec(max_positions=2, max_position=1.0, hedge=SPY)


def script(m: Mkt, first: int, betas: dict[str, float], until: int | None = None,
           later: dict[str, float] | None = None, at: int | None = None) -> dict:  # fmt: skip
    """Candidates `betas` at session `first` (score by order); β rows on every session
    from `first` (switching to `later` from session `at`)."""
    out: dict[dt.date, dict[str, dict[str, Any]]] = {}
    for i in range(START, len(m.sessions) if until is None else until):
        if i < first:
            continue
        bs = later if later is not None and at is not None and i >= at else betas
        out[m.d(i)] = {sid(t): {"beta_h": b} for t, b in bs.items()}
    for k, t in enumerate(betas):
        out[m.d(first)][sid(t)]["score"] = float(k)
    return out


def mkt(*extra: str) -> Mkt:
    return base_mkt("A", "B", "SPY", *extra, px=20.0)


# ----------------------------------------------------------------------- pure


def test_hedge_target_and_band() -> None:
    lines = [overlay.Exposure("A", False, 50_000.0, 1.2), overlay.Exposure("B", False, 50_000.0,
                                                                            0.8)]  # fmt: skip
    assert overlay.hedge_target(lines) == (pytest.approx(-100_000.0), 0)
    lines.append(overlay.Exposure("C", True, 10_000.0, None))  # null β → 1.0, counted
    assert overlay.hedge_target(lines) == (pytest.approx(-90_000.0), 1)
    assert overlay.hedge_order_shares(-100_000.0, 0.0, 100_000.0, 0.02, 20.0) == -5000
    assert overlay.hedge_order_shares(-100_000.0, -98_500.0, 100_000.0, 0.02, 20.0) == 0
    assert overlay.hedge_order_shares(-100_000.0, -97_999.0, 100_000.0, 0.02, 20.0) == -100


def test_portfolio_hedge_books_value_gross_margin_and_flip() -> None:
    pf = Portfolio(NOCOST)
    d = dt.date(2024, 1, 2)
    pf.trade_hedge("S_SPY", "SPY", -100, price_raw=50.0, fill=50.0, commission=0.0, session=d,
                   reason="hedge", borrow_rate=0.005)  # fmt: skip
    assert pf.cash == 105_000.0 and pf.positions == {}
    assert pf.positions_value() == -5000.0 and pf.gross_value() == 5000.0
    assert pf.short_value() == 5000.0 and pf.short_value(hedge=False) == 0.0
    assert pf.equity() == pytest.approx(100_000.0)
    fee = pf.accrue_borrow(d)
    assert fee == pytest.approx(5000 * 0.005 / 252) and pf.hedge_borrow == fee
    assert pf.hedge_dividend(1.0, d) == -100.0
    pf.trade_hedge("S_SPY", "SPY", 150, price_raw=50.0, fill=50.0, commission=0.0, session=d,
                   reason="hedge")  # fmt: skip  # flip to +50
    assert pf.hedge is not None and pf.hedge.shares == 50.0 and pf.short_value() == 0.0
    pf.trade_hedge("S_SPY", "SPY", -50, price_raw=50.0, fill=50.0, commission=0.0, session=d,
                   reason="end_of_period")  # fmt: skip
    assert pf.hedge is None
    assert pf.cash - 100_000.0 == pytest.approx(pf.hedge_cash) == pytest.approx(-100.0 - fee)
    assert [f.position for f in pf.hedge_fills] == [-100.0, 50.0, 0.0]


# ----------------------------------------------------------------------- engine


def test_hand_example_two_longs_short_spy(settings: Settings) -> None:
    m = mkt()
    t = 40
    st = run(settings, m, WPanel(script(m, t, {"A": 1.2, "B": 0.8}), PF, EQ), NOCOST)
    first = st.portfolio.hedge_fills[0]
    # pending entries 50k each at the close of t → H* = −(50k·1.2 + 50k·0.8) = −100k
    assert (first.session, first.shares, first.price) == (m.d(t + 1), -5000, 20.0)
    order = events(st, "hedge_order")[0]
    assert order.session == m.d(t) and "target=-100000.0" in order.detail
    # flat prices: the band suppresses any further order; period end closes the hedge
    assert [f.reason for f in st.portfolio.hedge_fills] == ["hedge", "end_of_period"]
    assert st.portfolio.hedge is None
    assert {tr.sid for tr in st.trades} == {sid("A"), sid("B")}  # hedge not in trades.csv
    assert b"S_SPY" not in trades_csv_bytes(st.trades)
    row = next(r for r in st.equity if r.session == m.d(t + 1))
    assert row.hedge_value == pytest.approx(-100_000.0) and row.n_positions == 2
    assert row.gross_value == pytest.approx(200_000.0)  # hedge counts in reported gross
    assert b",hedge_value,hedge_pnl_cum" in equity_csv_bytes(st.equity).split(b"\n")[0]
    csv = hedge_trades_csv_bytes(st.portfolio.hedge_fills).decode()
    assert csv.splitlines()[0].startswith("session,sid,ticker,shares") and "S_SPY" in csv


def test_band_suppresses_small_changes_and_trades_large_ones(settings: Settings) -> None:
    m = mkt()
    t = 40
    small = script(m, t, {"A": 1.2, "B": 0.8}, later={"A": 1.22, "B": 0.8}, at=50)  # 1k < 2k
    st = run(settings, m, WPanel(small, PF, EQ), NOCOST)
    assert [f.reason for f in st.portfolio.hedge_fills] == ["hedge", "end_of_period"]
    big = script(m, t, {"A": 1.2, "B": 0.8}, later={"A": 1.6, "B": 0.8}, at=50)  # 20k > 2k
    st = run(settings, m, WPanel(big, PF, EQ), NOCOST)
    fills = st.portfolio.hedge_fills
    assert [(f.session, f.shares) for f in fills[:2]] == [(m.d(t + 1), -5000), (m.d(51), -1000)]


def test_net_short_book_gets_a_long_hedge(settings: Settings) -> None:
    m = mkt()
    pf = dataclasses.replace(PF, direction="short")
    st = run(settings, m, WPanel(script(m, 40, {"A": 1.0, "B": 1.0}), pf, EQ), NOCOST)
    assert st.portfolio.hedge_fills[0].shares == 5000  # H* = +100k → long SPY
    assert {tr.side for tr in st.trades} == {"short"}


def test_no_instrument_bar_keeps_the_order_pending(settings: Settings) -> None:
    m = mkt()
    m.drop("SPY", 41)
    st = run(settings, m, WPanel(script(m, 40, {"A": 1.2, "B": 0.8}), PF, EQ), NOCOST)
    nb = events(st, "hedge_no_bar")
    assert nb and nb[0].session == m.d(41) and st.counters["hedge_no_bar"] >= 1
    assert st.portfolio.hedge_fills[0].session == m.d(42)


def test_hedge_borrow_dividends_and_period_end(settings: Settings) -> None:
    m = mkt()
    m.divs.append(("SPY", m.d(60), 0.5, "USD"))
    st = run(settings, m, WPanel(script(m, 40, {"A": 1.0, "B": 1.0}), PF, EQ), CFG)
    pf = st.portfolio
    held = pf.hedge_fills[0].position
    assert held < 0
    assert pf.hedge_dividends == pytest.approx(held * 0.5)  # the short hedge pays
    assert pf.hedge_borrow > 0
    sessions = len([r for r in st.equity if r.session > m.d(40)])
    rate, _ = shortable(20.0, 20.0 * 1e6, CFG)  # the instrument's own tier rate
    assert rate is not None
    assert pf.hedge_borrow == pytest.approx(-held * 20.0 * rate / 252 * sessions, rel=0.05)
    last = pf.hedge_fills[-1]
    assert last.reason == "end_of_period" and last.position == 0.0 and pf.hedge is None
    assert pf.cash - CFG.initial_cash == pytest.approx(
        sum(t.net_pnl for t in st.trades) + pf.hedge_cash
    )
    # last mark = hedge P&L before the period-end close, which only adds its own cost
    assert st.equity[-1].hedge_pnl_cum - pf.hedge_cash == pytest.approx(last.cost, rel=1e-6)


def test_hedge_instrument_excluded_from_candidates(settings: Settings) -> None:
    m = mkt()
    sc = script(m, 40, {"A": 1.0, "SPY": 1.0})
    st = run(settings, m, WPanel(sc, PF, EQ), NOCOST)
    assert events(st, "hedge_instrument_excluded")
    assert {tr.sid for tr in st.trades} == {sid("A")}


def test_margin_call_covers_the_hedge(settings: Settings) -> None:
    m = mkt()
    pf = dataclasses.replace(PF, hedge=HedgeSpec("SPY", 3.0))  # 300 % short hedge
    st = run(settings, m, WPanel(script(m, 40, {"A": 1.0, "B": 1.0}), pf, EQ), NOCOST)
    assert events(st, "margin_call")
    assert any(f.reason == "margin_call" for f in st.portfolio.hedge_fills)


# ----------------------------------------------------------------------- compiled rule

RULE = """name: m720_e2e
universe:
  where: close > 5
entry:
  when: close > 0
  rank: return(10) desc top 3
exit:
  stop: 20%
size: equal weight
portfolio:
  max_positions: 3
  rebalance: weekly
  hedge: R11
  hedge_ratio: beta(20)
  hedge_band: 1%
"""


def test_compiled_hedge_chunk_invariance_and_report(settings: Settings) -> None:
    rule = load_rule(RULE)
    assert rule.portfolio_spec().hedge == HedgeSpec("R11", "beta", 20, 0.01)
    m = random_mkt(LA_SESS, seed=9)
    yearly, single = one_chunk(settings, m, rule)
    assert results_hash(yearly) == results_hash(single)
    assert yearly.portfolio.hedge_fills == single.portfolio.hedge_fills
    assert len(yearly.portfolio.hedge_fills) > 5
    assert any(f.session.year == 2024 for f in yearly.portfolio.hedge_fills)
    assert sid("R11") not in {t.sid for t in yearly.trades}
    res = run_backtest(rule, (m.d(START), m.d(-1)), CFG, settings, code_version=clean)
    text = (res.run_dir / "summary.md").read_text()
    assert "attribution, not a separate run" in text and "ASSUMPTION beta hedge" in text
    hb = res.metrics["hedge"]
    assert hb["unhedged_attribution"]["label"] == "attribution, not a separate run"
    assert hb["hedged"]["final_equity"] - hb["unhedged_attribution"]["final_equity"] == (
        pytest.approx(hb["pnl_usd"])
    )
    csv = (res.run_dir / "hedge_trades.csv").read_text().splitlines()
    assert csv[0].startswith("session,sid,ticker,shares") and len(csv) == 1 + hb["n_fills"]


def test_t_la_eng_m7_hedge_beta_uses_bars_up_to_t(tmp_path: Path, settings: Settings) -> None:
    from trdl.config import load_settings

    base = random_mkt(LA_SESS, seed=5)
    cut_i = 150
    cut = base.d(cut_i)
    pert = Mkt(list(base.sessions), {t: dict(b) for t, b in base.bars.items()},
               list(base.splits), list(base.divs))  # fmt: skip
    for k, (_t, bs) in enumerate(sorted(pert.bars.items())):
        f = 1.5 if k % 2 else 0.5
        for d in [d for d in bs if d > cut]:
            o, h, lo, c, v = bs[d]
            bs[d] = (o * f, h * f, lo * f, c * f, v * 0.1)
    rule = load_rule(RULE)
    a = run(settings, base, rule)
    s2 = load_settings(
        env_file=tmp_path / "empty.env",
        environ={"TRDL_RAW_ROOT": str(settings.raw_root), "TRDL_DATA_DIR": str(tmp_path / "d2")},
    )
    b = run(s2, pert, rule)

    def decided(st: Any) -> list[tuple]:
        keep = ("hedge_order", "entry", "rebalance_out", "hedge_fill")
        return [(e.session, e.sid, e.event, e.detail) for e in st.events
                if e.session <= cut and e.event in keep]  # fmt: skip

    assert any(e[2] == "hedge_order" for e in decided(a))
    assert decided(a) == decided(b)
    ra = [r for r in a.equity if r.session <= cut]
    rb = [r for r in b.equity if r.session <= cut]
    assert_same_equity(ra, rb)
    assert [r.hedge_pnl_cum for r in ra] == [r.hedge_pnl_cum for r in rb]


def test_rules_without_hedge_have_no_hedge_output(settings: Settings) -> None:
    m = mkt()
    pf = dataclasses.replace(PF, hedge=None)
    st = run(settings, m, WPanel(script(m, 40, {"A": 1.0, "B": 1.0}), pf, EQ), NOCOST)
    assert not st.portfolio.hedge_fills and {r.hedge_value for r in st.equity} == {None}
    assert b"hedge" not in equity_csv_bytes(st.equity)


# ----------------------------------------------------------------------- D-075 vol × hedge

COMBO = """name: m720_combo
direction: long_short
universe:
  where: close > 5
entry:
  when: return(10) > 0
  rank: return(10) desc top 3
entry_short:
  when: return(10) < 0
  rank: return(10) asc top 3
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: 3
  rebalance: weekly
  hedge: R11
  hedge_ratio: beta(20)
  vol_target: 8% using 20
"""


def test_d075_vol_target_with_hedge(settings: Settings) -> None:
    """D-075: σ on whole-book P&L (hedge included) per unit of stock-leg gross; the scale
    moves the stock legs only; the hedge is re-sized from the scaled legs; chunk invariant."""
    import math
    import statistics

    rule = load_rule(COMBO)
    m = random_mkt(LA_SESS, seed=9)
    yearly, single = one_chunk(settings, m, rule)
    assert results_hash(yearly) == results_hash(single)
    assert yearly.portfolio.hedge_fills == single.portfolio.hedge_fills
    st = yearly
    assert events(st, "vol_scale") and st.portfolio.hedge_fills
    assert any(r.reason == "vol_scale" for r in st.portfolio.resizes)
    # σ by hand: u_d = Δequity_d / (gross_{d-1} − |hedge_{d-1}|), last 20 valid, ddof 1
    u: list[float] = []
    for a, b in zip(st.equity, st.equity[1:], strict=False):
        g = a.gross_value - abs(a.hedge_value)
        if g > 1e-9 * max(1.0, abs(a.hedge_value)):
            u.append((b.equity - a.equity) / g)
        if b.realised_vol is not None:
            assert b.realised_vol == pytest.approx(
                statistics.stdev(u[-20:]) * math.sqrt(252), rel=1e-9
            )
    assert sid("R11") not in {e.sid for e in events(st, "gross_limited")}  # outside max_gross


def test_d075_hedge_target_counts_pending_resizes(settings: Settings) -> None:
    """With β ≡ 1, the hedge target at a decision equals −(Σ long − Σ short) of the stock legs
    after their pending (vol-scale) resizes and entries."""
    m = random_mkt(LA_SESS, seed=3)
    from test_engine_reweight import _random_script

    pf = PortfolioSpec(max_positions=4, max_position=1.0, rebalance="weekly", top_n=4,
                       hold_rank=5, hedge=HedgeSpec("R11", 1.0, band=0.0),
                       vol_target=VolTargetSpec(0.05, 10))  # fmt: skip
    sc = _random_script(m, weights=False)
    for day in sc.values():
        day.pop(sid("R11"), None)
        for row in day.values():
            row["beta_h"] = 1.0
    st = run(settings, m, WPanel(sc, pf, EQ, ExitSpec(stop_pct=0.25)), NOCOST)
    orders = {e.session: e for e in events(st, "resize_order")}
    checked = 0
    for e in events(st, "hedge_order"):
        if e.session not in orders:
            continue
        target = float(e.detail.split("target=")[1].split()[0])
        fill_d = next(f for f in st.portfolio.hedge_fills if f.session > e.session)
        after = next(r for r in st.equity if r.session == fill_d.session)
        stock = after.gross_value - abs(after.hedge_value)
        assert -target == pytest.approx(stock, rel=0.1)  # scaled legs, price drift aside
        checked += 1
    assert checked


# ----------------------------------------------------------------------- D-079 (M7 review)


def test_d079_m1_hedged_long_book_long_exit_with_negative_cash(settings: Settings) -> None:
    """M-1: hedge losses take a single-sided long book's cash below zero; a later long exit
    (net proceeds > 0) must book, not raise `CashError`."""
    m = mkt()
    for i in range(42, len(m.sessions)):  # SPY rallies 20 → 40 while the longs stay flat
        px = min(40.0, 20.0 + (i - 41) * 1.0)
        m.bar("SPY", i, px, px, px, px, 1e7)
    pf = dataclasses.replace(PF, hedge=HedgeSpec("SPY", 1.0, 252, 0.02))
    strat = WPanel(script(m, 40, {"A": 1.0, "B": 1.0}), pf, EQ, ExitSpec(max_hold=23))
    st = run(settings, m, strat, NOCOST)
    assert min(r.cash for r in st.equity) < 0
    assert sorted(t.exit_reason for t in st.trades) == ["time", "time"]
    assert events(st, "negative_cash")
    last = st.equity[-1]
    assert last.equity == pytest.approx(last.cash + last.positions_value)


def test_d079_m7_margin_call_hedge_hysteresis(settings: Settings) -> None:
    """M-7: flat prices, a 150 % long book hedged at 1.9 → the first hedge breaches the margin
    rule. After the margin cover the hedge is not re-established at the next close, and the
    re-hedge is capped under the margin ratio, so it does not churn every session."""
    m = base_mkt("A", "B", "C", "D", "SPY", px=20.0)
    sc = script(m, 40, {"A": 1.5, "B": 1.5})
    for i in range(42, len(m.sessions)):
        for t in ("C", "D"):
            sc[m.d(i)][sid(t)] = {"beta_h": 1.5}
    for k, t in enumerate(("C", "D")):
        sc[m.d(42)][sid(t)]["score"] = float(k)
    pf = PortfolioSpec(max_positions=4, max_position=1.0, max_gross=1.5,
                       hedge=HedgeSpec("SPY", 1.9, 252, 0.02))  # fmt: skip
    st = run(settings, m, WPanel(sc, pf, SizingSpec("fixed", fraction=0.37),
                                 ExitSpec(max_hold=13)), NOCOST)  # fmt: skip
    assert st.counters["margin_call"] == 1
    assert st.counters["hedge_margin_cooldown"] == 1
    assert st.counters["hedge_margin_capped"] >= 1
    mc = [f.session for f in st.portfolio.hedge_fills if f.reason == "margin_call"]
    assert len(mc) == 1
    later = [f for f in st.portfolio.hedge_fills if f.session > mc[0] and f.reason == "hedge"]
    assert later and later[0].session > m.d(m.sessions.index(mc[0]) + 1)  # skipped a close
    cfg_ratio = EngineConfig().short_margin_max_ratio
    for r in st.equity:  # never again above the margin ratio
        if r.session > mc[0]:
            assert -(r.hedge_value or 0.0) <= cfg_ratio * r.equity


def test_m7_review_m4_assumption_lines_do_not_claim_a_unit_cost_multiplier() -> None:
    """m-4: `EngineConfig` has no `cost_multiplier` (variants scale the cost fields), so the
    report lines must not print "×1.0 cost multiplier" in a cost2 run."""
    from trdl.engine.engine import short_assumptions
    from trdl.engine.execution import Schedule, assumptions
    from trdl.eval.runner import scale_costs

    cfg2 = scale_costs(EngineConfig(), 2.0)
    lines = short_assumptions(cfg2) + assumptions(Schedule("close", "close"), cfg2)
    assert lines and not any("×1.0" in ln for ln in lines)
    r1 = dict(EngineConfig().borrow_rates)
    t, r = next(iter(cfg2.borrow_rates))
    assert r == pytest.approx(2 * r1[t]) and f"{t} {r * 100:g} %" in lines[0]
