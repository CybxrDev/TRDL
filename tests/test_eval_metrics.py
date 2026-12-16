"""Metrics: every §4 metric against hand-computed values on tiny series (T-MET-1).

Reference series used throughout: initial_cash = 100, equity = [110, 99, 108.9]
  r = [+0.1, -0.1, +0.1]
  mean = 1/30; std(ddof=1) = sqrt(0.02/1.5) = 0.11547005; sharpe_daily = 1/(2·√3) = 0.28867513
  two-point distribution with p = 2/3 ⇒ skew = (1-2p)/sqrt(pq) = -1/√2; kurt = (1-3pq)/pq = 1.5
  downside dev = sqrt(0.01/3) ⇒ sortino_daily = (1/30)/sqrt(1/300) = 1/√3
  max_dd = 99/110 - 1 = -0.1; sessions 2 and 3 are underwater ⇒ max_dd_sessions = 2
"""

from __future__ import annotations

import datetime as dt
import json
import math

import polars as pl
import pytest

from trdl.engine.portfolio import EquityRow, TradeRecord
from trdl.eval import metrics as M
from trdl.hashing import canonical_json

S252 = math.sqrt(252)
D = dt.date
SESSIONS = [D(2020, 12, 30), D(2020, 12, 31), D(2021, 1, 4)]
EXIT_DAY = D(2021, 1, 4)
EQ = [110.0, 99.0, 108.9]
PV = [55.0, 0.0, 108.9]


def trade(
    tid: int,
    net_pnl: float,
    *,
    exit_session: dt.date = EXIT_DAY,
    hold: int = 1,
    shares: int = 10,
    entry: float = 5.0,
    exit_: float = 6.0,
    delist_class: str | None = None,
    full_loss: float | None = None,
) -> TradeRecord:
    return TradeRecord(
        trade_id=tid,
        sid="S",
        ticker_entry="X",
        ticker_exit="X",
        signal_session=exit_session,
        signal_close_raw=entry,
        signal_sma20_raw_equiv=None,
        entry_session=exit_session,
        entry_open_raw=entry,
        entry_fill=entry,
        shares_entry=shares,
        entry_cost_bps=0.0,
        entry_commission=0.0,
        entry_src="t",
        stop_level_raw=None,
        target_level_raw=None,
        exit_signal_session=None,
        exit_session=exit_session,
        exit_reason="time",
        exit_ref_raw=exit_,
        exit_fill=exit_,
        shares_exit=float(shares),
        exit_cost_bps=0.0,
        exit_commission_and_fees=0.0,
        exit_src="t",
        split_ratio_during_hold=1.0,
        dividends_cash=0.0,
        holding_sessions=hold,
        gross_pnl=net_pnl,
        net_pnl=net_pnl,
        net_return_pct=0.0,
        identity_uncertain=False,
        delist_class=delist_class,
        net_pnl_unknown_full_loss=net_pnl if full_loss is None else full_loss,
    )


def rows() -> list[EquityRow]:
    return [EquityRow(s, e - p, p, e, int(p > 0)) for s, e, p in zip(SESSIONS, EQ, PV, strict=True)]


approx = pytest.approx


# --- return-series metrics ----------------------------------------------------------------------


def test_daily_returns_first_vs_initial_cash():
    assert M.daily_returns(EQ, 100.0) == approx([0.1, -0.1, 0.1])
    assert M.daily_returns([], 100.0) == []
    assert M.daily_returns([0.0, 5.0], 100.0) == []  # zero base -> undefined


def test_total_return_and_cagr():
    assert M.total_return(EQ, 100.0) == approx(0.089)
    assert M.cagr(EQ, 100.0) == approx(1.089 ** (252 / 3) - 1)
    # 252 sessions doubling -> CAGR exactly 100 %
    assert M.cagr([100.0] * 251 + [200.0], 100.0) == approx(1.0)
    assert M.cagr([0.0], 100.0) == -1.0
    assert M.cagr([-5.0], 100.0) is None
    assert M.total_return([], 100.0) is None and M.cagr([], 100.0) is None


def test_vol_sharpe_skew_kurt_sortino():
    r = [0.1, -0.1, 0.1]
    std = math.sqrt(0.02 / 1.5)
    assert std == approx(0.11547005)
    assert M.vol_ann(r) == approx(std * S252)
    assert M.sharpe_daily(r) == approx(1 / (2 * math.sqrt(3)))
    assert M.sharpe(r) == approx(S252 / (2 * math.sqrt(3)))
    assert M.skew(r) == approx(-1 / math.sqrt(2))
    assert M.kurt(r) == approx(1.5)
    assert M.sortino(r) == approx(S252 / math.sqrt(3))


def test_kurt_is_non_excess_symmetric_two_point():
    # ±1 equally likely: skew 0, kurtosis exactly 1 (excess would be -2)
    r = [0.01, -0.01, 0.01, -0.01]
    assert M.skew(r) == approx(0.0, abs=1e-12)
    assert M.kurt(r) == approx(1.0)


def test_degenerate_return_series_are_null():
    flat = [0.0, 0.0, 0.0]
    for f in (M.sharpe, M.sharpe_daily, M.skew, M.kurt, M.sortino):
        assert f(flat) is None
        assert f([]) is None
    assert M.vol_ann(flat) == 0.0
    assert M.vol_ann([0.1]) is None
    assert M.sharpe([0.1]) is None
    assert M.sortino([0.1, 0.2]) is None  # no downside


def test_drawdown_and_calmar():
    assert M.drawdown(EQ, 100.0) == (approx(-0.1), 2)
    # initial cash is the first high-water mark
    assert M.drawdown([90.0, 95.0, 101.0, 80.0], 100.0) == (approx(80 / 101 - 1), 2)
    # longest span, not the deepest one
    mdd, n = M.drawdown([90.0, 100.0, 99.0, 99.5, 99.9, 100.0], 100.0)
    assert mdd == approx(-0.1) and n == 3
    assert M.drawdown([100.0, 101.0], 100.0) == (0.0, 0)
    assert M.drawdown([], 100.0) == (None, 0)
    assert M.calmar(0.2, -0.1) == approx(2.0)
    assert M.calmar(0.2, 0.0) is None and M.calmar(None, -0.1) is None


def test_exposure_and_turnover():
    assert M.exposure(PV, EQ) == approx((0.5 + 0.0 + 1.0) / 3)
    assert M.exposure([1.0], [0.0]) is None
    # notional 10·5 + 10·6 = 110; /(2·100) · 252/2 = 69.3
    assert M.turnover_ann([trade(1, 10.0)], [100.0, 100.0]) == approx(69.3)
    assert M.turnover_ann([], [100.0]) == 0.0
    assert M.turnover_ann([], []) is None


# --- trade stats --------------------------------------------------------------------------------


def test_trade_stats_hand_computed():
    days = [D(2021, 1, d) for d in (4, 5, 6, 7, 8)]
    pnls = [10.0, -5.0, -5.0, 0.0, 20.0]
    holds = [1, 2, 3, 4, 10]
    ts = M.trade_stats(
        [
            trade(i, p, exit_session=d, hold=h)
            for i, (p, d, h) in enumerate(zip(pnls, days, holds, strict=True))
        ]
    )
    assert (ts.n, ts.n_wins, ts.n_losses) == (5, 2, 2)
    assert ts.win_rate == approx(0.4)
    assert ts.avg_win == approx(15.0) and ts.avg_loss == approx(-5.0)
    assert ts.payoff == approx(3.0)
    assert ts.profit_factor == approx(3.0)
    assert ts.expectancy == approx(4.0) and ts.net_pnl == approx(20.0)
    assert ts.median_hold_sessions == 3.0 and ts.mean_hold_sessions == approx(4.0)
    assert ts.max_consecutive_losses == 2
    assert ts.top10_share == approx(1.0)


def test_loss_streak_uses_exit_order_not_list_order():
    a = trade(1, -1.0, exit_session=D(2021, 1, 4))
    b = trade(2, 5.0, exit_session=D(2021, 1, 5))
    c = trade(3, -1.0, exit_session=D(2021, 1, 6))
    assert M.trade_stats([c, a, b]).max_consecutive_losses == 1


def test_top10_share_and_even_median():
    ts = M.trade_stats([trade(i, float(i)) for i in range(1, 13)])  # 1..12, total 78
    assert ts.top10_share == approx(75 / 78)
    assert M.trade_stats([trade(1, 1.0, hold=2), trade(2, 1.0, hold=5)]).median_hold_sessions == 3.5


def test_trade_stats_zero_trades_and_no_losses():
    z = M.trade_stats([])
    assert z.n == 0 and z.net_pnl == 0.0 and z.max_consecutive_losses == 0
    for f in ("win_rate", "avg_win", "avg_loss", "payoff", "profit_factor", "expectancy"):
        assert getattr(z, f) is None
    assert z.median_hold_sessions is None and z.top10_share is None
    w = M.trade_stats([trade(1, 3.0)])
    assert w.profit_factor is None and w.payoff is None and w.win_rate == 1.0
    assert M.trade_stats([trade(1, -3.0)]).top10_share is None  # net P&L ≤ 0


# --- per year, variants, aggregate --------------------------------------------------------------


def test_per_year_table():
    trades = [
        trade(1, -1.0, exit_session=D(2020, 12, 31)),
        trade(2, 4.0, exit_session=D(2021, 1, 4)),
    ]
    y20, y21 = M.per_year(M.equity_series(rows()), 100.0, trades)
    assert (y20.year, y20.sessions, y20.n_trades) == (2020, 2, 1)
    assert y20.ret == approx(-0.01)
    assert y20.sharpe == approx(0.0, abs=1e-12)  # r = [+0.1, -0.1]
    assert y20.max_dd == approx(-0.1)
    assert y20.net_pnl == -1.0 and y20.pnl_share == approx(-1 / 3)
    assert (y21.year, y21.sessions, y21.n_trades) == (2021, 1, 1)
    assert y21.ret == approx(0.1)  # 108.9 / 99 - 1: chained from prior year end
    assert y21.sharpe is None  # single return
    assert y21.max_dd == 0.0
    assert y21.pnl_share == approx(4 / 3)


def test_delist_sensitivity_counts_unknown_only():
    trades = [
        trade(1, -30.0, delist_class="unknown", full_loss=-100.0),
        trade(2, 5.0, delist_class="cash"),
        trade(3, 7.0),
    ]
    ds = M.delist_sensitivity(trades, M.VariantOutcome(sharpe=0.1, cagr=-0.02))
    assert (ds.n_affected, ds.pnl_affected, ds.pnl_affected_full_loss) == (1, -30.0, -100.0)
    assert (ds.sharpe, ds.cagr) == (0.1, -0.02)
    none = M.delist_sensitivity([], None)
    assert none.sharpe is None and none.n_affected == 0


def test_compute_metrics_end_to_end_and_frame_equivalence():
    trades = [trade(1, -1.0, exit_session=D(2020, 12, 31)), trade(2, 4.0)]
    kw = dict(
        gross_variant=M.VariantOutcome(sharpe=5.0, cagr=20.0),
        cost_2x_variant=M.VariantOutcome(sharpe=3.0, cagr=1.0),
        delist_variant=M.VariantOutcome(sharpe=None, cagr=None),
    )
    m = M.compute_metrics(rows(), trades, 100.0, **kw)
    c = 1.089**84 - 1
    assert m.T == 3
    assert m.total_return == approx(0.089) and m.cagr == approx(c)
    assert m.sharpe == approx(S252 / (2 * math.sqrt(3)))
    assert m.sharpe_daily == approx(1 / (2 * math.sqrt(3)))
    assert m.skew == approx(-1 / math.sqrt(2)) and m.kurt == approx(1.5)
    assert m.max_dd == approx(-0.1) and m.max_dd_sessions == 2
    assert m.calmar == approx(c / 0.1)
    assert m.exposure_gross == approx(0.5) and m.exposure_net == approx(0.5)
    assert m.turnover_ann == approx(220 / (2 * (sum(EQ) / 3)) * 252 / 3)
    assert m.cost_drag_ann == approx(20.0 - c)
    assert m.cost_2x == M.VariantOutcome(3.0, 1.0)
    assert m.trades.n == 2 and len(m.per_year) == 2
    assert m.risk_free == 0.0 and m.annualisation == 252

    frame = pl.DataFrame(
        {
            "session": SESSIONS[::-1],  # unsorted on purpose
            "equity": EQ[::-1],
            "cash": [e - p for e, p in zip(EQ, PV, strict=True)][::-1],
            "positions_value": PV[::-1],
            "gross_value": PV[::-1],
            "net_value": PV[::-1],
        }
    )
    assert M.compute_metrics(frame, trades, 100.0, **kw) == m


def test_to_json_canonical_and_contains_psr_inputs():
    m = M.compute_metrics(rows(), [trade(1, 2.0)], 100.0)
    s = m.to_json()
    assert canonical_json(json.loads(s)) == s
    d = json.loads(s)
    for k in ("sharpe_daily", "skew", "kurt", "T", "per_year", "cost_drag_ann", "delist_sens"):
        assert k in d
    assert d["cost_drag_ann"] is None and d["cost_2x"] is None  # runner did not supply variants
    assert m.to_json() == M.compute_metrics(rows(), [trade(1, 2.0)], 100.0).to_json()


@pytest.mark.parametrize(
    "eq",
    [[], [100.0, 100.0, 100.0], [0.0, 0.0]],
    ids=["empty", "flat", "wiped_out"],
)
def test_null_safe_runs_serialise(eq):
    series = M.EquitySeries(
        tuple(D(2021, 1, 4) + dt.timedelta(days=i) for i in range(len(eq))),
        tuple(eq),
        (0.0,) * len(eq),
        (0.0,) * len(eq),
    )
    m = M.compute_metrics(series, [], 100.0)
    json.loads(m.to_json())  # no NaN/inf anywhere
    assert m.sharpe is None and m.sortino is None and m.trades.n == 0
    if not eq:
        assert m.T == 0 and m.total_return is None and m.per_year == ()
