"""T-PF-1, T-PF-2, T-DL-1, T-DL-2 (unit level) + cash/trade-record invariants. Synthetic only."""

from __future__ import annotations

import dataclasses
import datetime as dt
from dataclasses import replace

import pytest

from trdl.config import EngineConfig
from trdl.engine import costs
from trdl.engine.fills import evaluate_exit_bar
from trdl.engine.portfolio import (
    CashError,
    Portfolio,
    TradeRecord,
    load_delisting_classes,
)

CFG = EngineConfig()
NOCOST = replace(CFG, costs_enabled=False)
D = [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(40)]
MDV = 50e6  # T2
ADV = 1e6

SPEC_TRADE_FIELDS = [
    "trade_id",
    "sid",
    "ticker_entry",
    "ticker_exit",
    "signal_session",
    "signal_close_raw",
    "signal_sma20_raw_equiv",
    "entry_session",
    "entry_open_raw",
    "entry_fill",
    "shares_entry",
    "entry_cost_bps",
    "entry_commission",
    "entry_src",
    "stop_level_raw",
    "target_level_raw",
    "exit_signal_session",
    "exit_session",
    "exit_reason",
    "exit_ref_raw",
    "exit_fill",
    "shares_exit",
    "exit_cost_bps",
    "exit_commission_and_fees",
    "exit_src",
    "split_ratio_during_hold",
    "dividends_cash",
    "holding_sessions",
    "gross_pnl",
    "net_pnl",
    "net_return_pct",
    "identity_uncertain",
]


def _open(pf: Portfolio, sid: str = "S1", shares: int = 100, ref: float = 20.0, fill=None):
    fill = ref if fill is None else fill
    return pf.open_position(
        sid=sid,
        ticker="AAA",
        signal_session=D[0],
        signal_close_raw=19.5,
        signal_sma20_raw_equiv=21.0,
        entry_session=D[1],
        entry_sidx=1,
        entry_open_raw=ref,
        entry_fill=fill,
        shares=shares,
        entry_cost_bps=0.0,
        entry_commission=0.0,
        entry_src="us_stocks_sip/day_aggs_v1/2020/01/2020-01-02.csv.gz",
        stop_loss=0.03,
        take_profit=0.06,
    )


# --- trade record --------------------------------------------------------------------------


def test_trade_record_has_every_spec_field():
    names = [f.name for f in dataclasses.fields(TradeRecord)]
    assert names[: len(SPEC_TRADE_FIELDS)] == SPEC_TRADE_FIELDS


# --- T-PF-1 split during hold --------------------------------------------------------------


def test_split_during_hold_spec_example():
    pf = Portfolio(NOCOST)
    _open(pf)
    eq_before = pf.equity()
    pf.mark_bar("S1", D[2], 20.0, "f2")
    pf.apply_split("S1", 2.0, D[3])
    pos = pf.positions["S1"]
    assert pos.shares == 200
    assert pos.levels.entry_ref == pytest.approx(10.0)
    assert pos.levels.stop == pytest.approx(9.70)
    assert pos.levels.target == pytest.approx(10.60)
    assert pf.equity() == pytest.approx(eq_before)  # marking continuous across the split
    hit = evaluate_exit_bar(10.0, 10.2, 9.60, pos.levels.stop, pos.levels.target, False)
    assert hit is not None and hit.reason == "stop" and hit.price == pytest.approx(9.70)
    rec = pf.close_position(
        "S1",
        exit_session=D[3],
        exit_sidx=3,
        reason=hit.reason,
        exit_ref_raw=hit.price,
        exit_src="f3",
        mdv20_usd=MDV,
        adv_sh_raw=ADV,
    )
    assert rec.shares_exit == 200 and rec.split_ratio_during_hold == 2.0
    assert rec.stop_level_raw == pytest.approx(9.70)  # exit-session basis
    # P&L continuous: same as a 3 % stop without the split
    assert rec.gross_pnl == pytest.approx(100 * (19.40 - 20.0))
    assert rec.net_pnl == pytest.approx(rec.gross_pnl)
    assert pf.cash == pytest.approx(100_000 - 60.0)


def test_split_does_not_trigger_fake_stop():
    pf = Portfolio(NOCOST)
    _open(pf)
    pf.apply_split("S1", 2.0, D[3])
    pos = pf.positions["S1"]
    assert evaluate_exit_bar(10.1, 10.3, 9.9, pos.levels.stop, pos.levels.target, False) is None


def test_reverse_split_and_fractional_shares():
    pf = Portfolio(NOCOST)
    _open(pf, shares=101)
    pf.apply_split("S1", 1.5, D[2])
    assert pf.positions["S1"].shares == pytest.approx(151.5)
    pf.apply_split("S1", 0.1, D[3])
    pos = pf.positions["S1"]
    assert pos.levels.entry_ref == pytest.approx(20.0 / 1.5 / 0.1)
    assert pos.split_ratio_during_hold == pytest.approx(0.15)
    assert pf.equity() == pytest.approx(100_000)


def test_split_for_unheld_sid_is_noop():
    pf = Portfolio(CFG)
    pf.apply_split("X", 2.0, D[1])
    assert pf.apply_dividend("X", 1.0, D[1]) == 0.0
    assert pf.cash == CFG.initial_cash and pf.events == []


# --- T-PF-2 dividends ----------------------------------------------------------------------


def test_dividend_credited_on_ex_date_to_shares_held():
    pf = Portfolio(NOCOST)
    _open(pf)
    cash0 = pf.cash
    assert pf.apply_dividend("S1", 0.25, D[2]) == pytest.approx(25.0)
    assert pf.cash == pytest.approx(cash0 + 25.0)
    lv = pf.positions["S1"].levels
    assert lv.stop == pytest.approx(19.40)  # dividends never move levels (D-019c)
    rec = pf.close_position(
        "S1",
        exit_session=D[4],
        exit_sidx=4,
        reason="time",
        exit_ref_raw=20.0,
        exit_src="f4",
        mdv20_usd=MDV,
        adv_sh_raw=ADV,
    )
    assert rec.dividends_cash == pytest.approx(25.0)
    assert rec.gross_pnl == pytest.approx(25.0) and rec.net_pnl == pytest.approx(25.0)


def test_same_day_split_then_dividend_uses_post_split_shares():
    pf = Portfolio(NOCOST)
    _open(pf)
    pf.apply_split("S1", 2.0, D[2])
    assert pf.apply_dividend("S1", 0.10, D[2]) == pytest.approx(20.0)


# --- costs + cash --------------------------------------------------------------------------


def test_round_trip_costs_and_record_fields():
    pf = Portfolio(CFG)
    cb_in = costs.cost_bps(20.0, MDV, 500, ADV, CFG)
    fill_in = costs.fill_price(20.0, "buy", cb_in.total)
    comm_in = costs.commission(500, 500 * fill_in, "buy", CFG).total
    pf.open_position(
        sid="S1",
        ticker="AAA",
        signal_session=D[0],
        signal_close_raw=19.5,
        signal_sma20_raw_equiv=21.0,
        entry_session=D[1],
        entry_sidx=1,
        entry_open_raw=20.0,
        entry_fill=fill_in,
        shares=500,
        entry_cost_bps=cb_in.total,
        entry_commission=comm_in,
        entry_src="fin",
        stop_loss=0.03,
        take_profit=0.06,
        identity_uncertain=True,
    )
    assert pf.cash == pytest.approx(100_000 - 500 * fill_in - comm_in)
    pf.mark_bar("S1", D[2], 20.5, "f2", ticker="AAB")
    pf.set_exit_pending("S1", D[6])
    rec = pf.close_position(
        "S1",
        exit_session=D[7],
        exit_sidx=7,
        reason="time",
        exit_ref_raw=21.0,
        exit_src="f7",
        mdv20_usd=MDV,
        adv_sh_raw=ADV,
    )
    cb_out = costs.cost_bps(21.0, MDV, 500, ADV, CFG)
    fill_out = costs.fill_price(21.0, "sell", cb_out.total)
    fees = costs.commission(500, 500 * fill_out, "sell", CFG).total
    assert rec.exit_fill == pytest.approx(fill_out) and rec.exit_cost_bps == cb_out.total
    assert rec.exit_commission_and_fees == pytest.approx(fees)
    assert rec.gross_pnl == pytest.approx(500.0)
    expected = 500 * fill_out - fees - (500 * fill_in + comm_in)
    assert rec.net_pnl == pytest.approx(expected)
    assert rec.net_return_pct == pytest.approx(100 * expected / (500 * fill_in + comm_in))
    assert pf.cash == pytest.approx(100_000 + expected)
    assert (rec.ticker_entry, rec.ticker_exit) == ("AAA", "AAB")
    assert rec.exit_signal_session == D[6] and rec.holding_sessions == 6
    assert rec.identity_uncertain and rec.delist_class is None
    assert rec.net_pnl_unknown_full_loss == rec.net_pnl
    assert pf.positions == {} and pf.trades == [rec] and rec.trade_id == 1


def test_cash_never_negative():
    pf = Portfolio(replace(NOCOST, initial_cash=1_000.0))
    with pytest.raises(CashError):
        _open(pf, shares=100, ref=20.0)  # $2,000 > $1,000
    assert pf.cash == 1_000.0 and pf.positions == {}
    _open(pf, shares=50, ref=20.0)  # exactly all cash
    assert pf.cash == 0.0


def test_duplicate_and_invalid_entries_rejected():
    pf = Portfolio(NOCOST)
    _open(pf)
    with pytest.raises(ValueError):
        _open(pf)
    with pytest.raises(ValueError):
        _open(pf, sid="S2", shares=0)


def test_equity_marks_last_available_close():
    pf = Portfolio(NOCOST)
    _open(pf, "A", 100, 20.0)
    _open(pf, "B", 10, 50.0)
    pf.mark_bar("A", D[2], 21.0, "f2")
    row = pf.mark_equity(D[2])  # B has no bar: marked at its last price (entry open)
    assert row.positions_value == pytest.approx(2100 + 500)
    assert row.equity == pytest.approx(100_000 + 100)
    assert row.n_positions == 2 and pf.held_sids() == ["A", "B"]


# --- T-DL-1 delisting with reference date ---------------------------------------------------


def _delist_setup(cfg: EngineConfig = CFG, classes: dict[str, str] | None = None):
    pf = Portfolio(cfg, classes or {})
    _open(pf)
    pf.mark_bar("S1", D[2], 18.0, "last.csv.gz", mdv20_usd=MDV, adv_sh_raw=ADV)
    return pf


def test_delisted_reference_date_unknown_class():
    pf = _delist_setup()
    assert pf.check_missing("S1", D[3], 3, delisted_date=D[5]) is None  # not yet
    rec = pf.check_missing("S1", D[5], 5, delisted_date=D[5])
    assert rec is not None and rec.exit_reason == "delist_unknown"
    assert rec.exit_ref_raw == pytest.approx(18.0 * 0.70)
    cb = costs.cost_bps(12.6, MDV, 100, ADV, CFG)
    assert rec.exit_fill == pytest.approx(costs.fill_price(12.6, "sell", cb.total))
    assert rec.exit_fill < 12.6
    assert rec.exit_session == D[5] and rec.exit_src == "last.csv.gz"
    assert rec.delist_class == "unknown"
    assert rec.net_pnl_unknown_full_loss == pytest.approx(-2000.0)  # sensitivity −100 %
    assert "S1" not in pf.positions


def test_delisted_cash_buyout_from_classification_csv(tmp_path):
    p = tmp_path / "delisting_classifications.csv"
    p.write_text("sid,class,evidence_url,note\nS1,cash_buyout,https://example.com,x\n")
    pf = _delist_setup(classes=load_delisting_classes(p))
    rec = pf.check_missing("S1", D[3], 3, delisted_date=D[3])
    assert rec is not None and rec.exit_reason == "delist_cash_buyout"
    assert rec.exit_ref_raw == pytest.approx(18.0)
    assert rec.net_pnl_unknown_full_loss == rec.net_pnl


def test_delisted_failure_is_total_loss():
    pf = _delist_setup(classes={"S1": "failure"})
    cash0 = pf.cash
    rec = pf.check_missing("S1", D[3], 3, delisted_date=D[3])
    assert rec is not None and rec.exit_reason == "delist_failure"
    assert rec.exit_fill == 0.0 and rec.exit_commission_and_fees == 0.0
    assert rec.net_pnl == pytest.approx(-2000.0) and pf.cash == cash0


def test_delisted_after_split_uses_current_basis():
    pf = _delist_setup(NOCOST)
    pf.apply_split("S1", 2.0, D[3])
    rec = pf.check_missing("S1", D[3], 3, delisted_date=D[3])
    assert rec is not None and rec.exit_ref_raw == pytest.approx(9.0 * 0.7)
    assert rec.gross_pnl == pytest.approx(200 * 6.3 - 2000)


# --- T-DL-2 stale exit ---------------------------------------------------------------------


def test_stale_after_ten_missing_sessions():
    pf = _delist_setup()
    for i in range(9):
        assert pf.check_missing("S1", D[3 + i], 3 + i, None) is None
    rec = pf.check_missing("S1", D[12], 12, None)
    assert rec is not None and rec.exit_reason == "stale_unknown"
    assert rec.exit_session == D[12] and rec.holding_sessions == 11


def test_nine_missing_then_bar_resumes_still_held():
    pf = _delist_setup()
    for i in range(9):
        assert pf.check_missing("S1", D[3 + i], 3 + i, None) is None
    pf.mark_bar("S1", D[12], 18.5, "f12")
    assert pf.positions["S1"].missing_streak == 0
    for i in range(9):
        assert pf.check_missing("S1", D[13 + i], 13 + i, None) is None
    assert "S1" in pf.positions


def test_unknown_adv_on_forced_exit_still_exits():
    pf = Portfolio(CFG)
    _open(pf)
    rec = pf.check_missing("S1", D[2], 2, delisted_date=D[2])  # no mark_bar: no liquidity
    assert rec is not None and rec.exit_cost_bps > 0
    assert rec.exit_ref_raw == pytest.approx(20.0 * 0.7)


# --- classification CSV loader -------------------------------------------------------------


def test_loader_optional_file(tmp_path):
    assert load_delisting_classes(None) == {}
    assert load_delisting_classes(tmp_path / "missing.csv") == {}


@pytest.mark.parametrize(
    "body",
    [
        "sid,class\nS1,failure\n",  # missing columns
        "sid,class,evidence_url,note\nS1,bankrupt,,\n",  # invalid class
        "sid,class,evidence_url,note\n,failure,,\n",  # empty sid
        "sid,class,evidence_url,note\nS1,failure,,\nS1,cash_buyout,,\n",  # duplicate
    ],
)
def test_loader_rejects_bad_rows(tmp_path, body):
    p = tmp_path / "c.csv"
    p.write_text(body)
    with pytest.raises(ValueError):
        load_delisting_classes(p)
