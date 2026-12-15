"""Regression tests for engine edge cases. Synthetic only."""

from __future__ import annotations

import datetime as dt
import math

import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from polars.testing import assert_frame_equal
from test_bars import frames, panels, pit_view, truncate

from trdl.config import EngineConfig
from trdl.engine import costs
from trdl.engine.bars import adjust, features
from trdl.engine.fills import evaluate_exit_bar
from trdl.engine.portfolio import Portfolio
from trdl.report.trades import trades_markdown

CFG = EngineConfig()
D = [dt.date(2021, 3, 1) + dt.timedelta(days=i) for i in range(10)]
MDV = 200e6  # tier T1: 3 bps half-spread + 2 bps slippage
SRC = "us_stocks_sip/day_aggs_v1/2021/03/2021-03-0{}.csv.gz"


def _open(pf: Portfolio, *, fill: float, commission: float, bps: float, **kw: object):
    return pf.open_position(
        sid="FIGI1",
        ticker="AAA",
        signal_session=D[0],
        signal_close_raw=49.0,
        signal_sma20_raw_equiv=52.0,
        entry_session=D[1],
        entry_sidx=1,
        entry_open_raw=50.0,
        entry_fill=fill,
        shares=100,
        entry_cost_bps=bps,
        entry_commission=commission,
        entry_src=SRC.format(2),
        stop_loss=0.03,
        take_profit=0.06,
        **kw,  # type: ignore[arg-type]
    )


def test_hand_computed_split_dividend_round_trip_to_the_cent() -> None:
    """Buy 100 sh @ $50 open, 2:1 split, $0.25 dividend on the 200 post-split shares, exit at the
    (split-rescaled) target. Every number below is computed by hand from spec §7/§8.

    Entry (T1, ADV 1,000,000 sh): half-spread max(3, 50/50=1)=3 + slip 2 + impact
      100·√(100/1e6)=1 → 6 bps → fill 50 × 1.0006 = 50.03; commission max($1, 100·0.005) = $1.00.
      cost basis = 100 × 50.03 + 1.00 = 5004.00 → cash 94,996.00
    Split 2:1: 200 sh; entry_ref 25.00, stop 24.25, target 26.50.
    Dividend: 200 × 0.25 = 50.00 → cash 95,046.00.
    Exit at target 26.50 (ADV 2,000,000 sh): half-spread max(3, 50/26.5)=3 + 2 + 100·√(200/2e6)=1
      → 6 bps → fill 26.50 × 0.9994 = 26.4841; proceeds 200 × 26.4841 = 5296.82;
      commission max($1, 200·0.005=$1.00) = $1.00; sell fee 0.3 bps × 5296.82 = 0.158905.
    gross = 200·26.50 − 100·50 + 50 = 350.00
    net   = 5296.82 − 1.158905 − 5004.00 + 50.00 = 341.661095 → $341.66
    cash  = 95,046.00 + 5296.82 − 1.158905 = 100,341.661095
    """
    pf = Portfolio(CFG)
    cb_in = costs.cost_bps(50.0, MDV, 100, 1e6, CFG)
    assert cb_in.total == pytest.approx(6.0, abs=1e-12)
    fill_in = costs.fill_price(50.0, "buy", cb_in.total)
    comm_in = costs.commission(100, 100 * fill_in, "buy", CFG).total
    assert round(fill_in, 4) == 50.03 and comm_in == 1.0
    _open(pf, fill=fill_in, commission=comm_in, bps=cb_in.total)
    assert round(pf.cash, 2) == 94_996.00

    pf.mark_bar("FIGI1", D[2], 50.80, SRC.format(3), mdv20_usd=MDV, adv_sh_raw=1e6)
    pf.apply_split("FIGI1", 2.0, D[3])
    pos = pf.positions["FIGI1"]
    assert pos.shares == 200.0
    assert (pos.levels.entry_ref, round(pos.levels.stop, 10), round(pos.levels.target, 10)) == (
        25.0,
        24.25,
        26.5,
    )
    assert round(pf.equity(), 2) == round(94_996.00 + 200 * 25.40, 2)  # marking continuous
    assert pf.apply_dividend("FIGI1", 0.25, D[3]) == 50.0
    assert round(pf.cash, 2) == 95_046.00
    pf.mark_bar("FIGI1", D[3], 25.40, SRC.format(4), mdv20_usd=MDV, adv_sh_raw=2e6)

    hit = evaluate_exit_bar(25.50, 26.70, 25.30, pos.levels.stop, pos.levels.target, False)
    assert hit is not None and hit.reason == "target"
    rec = pf.close_position(
        "FIGI1",
        exit_session=D[4],
        exit_sidx=4,
        reason=hit.reason,
        exit_ref_raw=hit.price,
        exit_src=SRC.format(5),
        mdv20_usd=MDV,
        adv_sh_raw=2e6,
    )
    assert round(rec.exit_ref_raw, 10) == 26.5
    assert round(rec.exit_cost_bps, 10) == 6.0
    assert round(rec.exit_fill, 6) == 26.4841
    assert round(rec.exit_commission_and_fees, 6) == round(1.0 + 5296.82 * 0.3e-4, 6)
    assert round(rec.gross_pnl, 2) == 350.00
    assert round(rec.net_pnl, 2) == 341.66
    assert rec.net_pnl == pytest.approx(341.661095, abs=1e-6)
    assert round(rec.net_return_pct, 4) == round(100 * 341.661095 / 5004.0, 4)
    assert rec.dividends_cash == 50.0 and rec.split_ratio_during_hold == 2.0
    assert rec.shares_entry == 100 and rec.shares_exit == 200.0
    assert round(rec.stop_level_raw, 10) == 24.25  # exit-session basis
    assert round(pf.cash, 2) == 100_341.66
    # Accounting identity: final cash − initial cash == Σ net_pnl (no position left).
    assert pf.cash - CFG.initial_cash == pytest.approx(rec.net_pnl, abs=1e-9)
    assert not pf.positions


def test_nan_exit_ref_raises_and_keeps_position() -> None:
    """Review finding: `close_position(exit_ref_raw=nan)` used to book a silent −100 % exit
    (`nan > 0` is False → zero-proceeds branch) and the position was popped before validation."""
    pf = Portfolio(CFG)
    _open(pf, fill=50.0, commission=1.0, bps=0.0)
    cash = pf.cash
    with pytest.raises(ValueError, match="finite"):
        pf.close_position(
            "FIGI1",
            exit_session=D[2],
            exit_sidx=2,
            reason="stop",
            exit_ref_raw=math.nan,
            exit_src=SRC.format(3),
            mdv20_usd=MDV,
            adv_sh_raw=1e6,
        )
    assert "FIGI1" in pf.positions and pf.cash == cash and not pf.trades


def test_signal_src_is_carried_into_trade_and_grep_hint() -> None:
    """Review finding: the check sheet rebuilt the signal file from the session date, which with
    two flat-file roots (D-027 vintages) can point at a file the engine did not read."""
    pf = Portfolio(CFG)
    reissue = "/abs/data/flatfiles/us_stocks_sip/day_aggs_v1/2021/03/2021-03-01.csv.gz"
    _open(pf, fill=50.0, commission=1.0, bps=0.0, signal_src=reissue)
    rec = pf.close_position(
        "FIGI1",
        exit_session=D[2],
        exit_sidx=2,
        reason="stop",
        exit_ref_raw=48.5,
        exit_src=SRC.format(3),
        mdv20_usd=MDV,
        adv_sh_raw=1e6,
    )
    assert rec.signal_src == reissue
    assert f"zcat < {reissue} | grep '^AAA,'" in trades_markdown([rec])


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(panels())
def test_right_truncated_bars_with_full_reference_tables(case) -> None:  # type: ignore[no-untyped-def]
    """Production shape of T-LA-1: bars end at c but splits/dividends are the full reference
    download (events after c, incl. dividends whose ex-date has no loaded bar). Point-in-time
    columns for t ≤ c must equal the full-data run."""
    m, cut = case
    bars, splits, divs = frames(m)
    full = features(adjust(bars, splits, divs).bars, m.sessions)
    full = full.filter(pl.col("session") <= cut)
    tb, _, _ = frames(truncate(m, cut))
    part = features(adjust(tb, splits, divs).bars, [d for d in m.sessions if d <= cut])
    assert_frame_equal(pit_view(full), pit_view(part), rel_tol=1e-9, abs_tol=1e-6)
