import datetime as dt

import polars as pl
import pytest

from trdl.intraday.engine import market, ridge, select, simulate
from trdl.intraday.signals import MODEL_INPUTS, Rule

RULE = Rule("probe", "10:00", "15:50", "intraday", positions=1, fraction=0.1)
DAY = dt.date(2020, 5, 4)


def row(sid="A", **overrides):
    return (
        dict.fromkeys(MODEL_INPUTS, 0.01)
        | dict(
            session=DAY,
            sid=sid,
            ticker=sid,
            price=100.0,
            mdv=200e6,
            adv=1e6,
            entry_minute=31,
            entry_open=100.0,
            entry_typical=100.1,
            entry_volume=3000.0,
            exit_open=102.0,
            exit_typical=101.9,
            exit_volume=1e5,
            exit_minute=380,
        )
        | overrides
    )


def test_clock_order_costs_and_volume():
    frame = pl.DataFrame([row(), row("B", intraday=-1.0)])
    tape = market(frame, [DAY], RULE)
    base = simulate(tape, RULE)
    assert len(base.trades) == 1
    t = base.trades[0]
    assert t["sid"] == "A" and t["shares_entry"] == 30
    assert t["entry_fill"] > 100.1 and t["exit_fill"] < 101.9
    assert t["entry_time"] == "10:01" and t["exit_time"] == "15:50"
    assert base.equity["equity"][0] == pytest.approx(100000 + t["net_pnl"])
    assert simulate(tape, RULE, multiplier=2).trades[0]["net_pnl"] < t["net_pnl"]


def test_missing_entry_does_not_replace_winner():
    frame = pl.DataFrame([row(entry_open=None, entry_volume=None), row("B", intraday=-1.0)])
    assert select(frame, RULE)["sid"].to_list() == ["A"]
    result = simulate(market(frame, [DAY], RULE), RULE)
    assert not result.trades and result.missed == 1


def test_missing_exit_is_not_a_silent_drop():
    frame = pl.DataFrame([row(exit_open=None, exit_minute=None)])
    with pytest.raises(ValueError, match="exit"):
        simulate(market(frame, [DAY], RULE), RULE)


def test_short_borrow_and_costs():
    rule = Rule("short_test", "10:00", "15:50", "intraday", direction="short")
    frame = pl.DataFrame([row()])
    t = simulate(market(frame, [DAY], rule), rule).trades[0]
    assert t["net_pnl"] < 0 and t["entry_fill"] < 100 and t["exit_fill"] > 102
    assert t["borrow_fee_cash"] > 0


def test_model_sees_prior_year_only():
    data = pl.DataFrame(
        [
            row(
                str(i),
                session=dt.date(year, 1, 1) + dt.timedelta(days=i),
                gap=i * 0.001,
                exit_open=99.0 + i * 0.01,
            )
            for year in [2018, 2019, 2020]
            for i in range(230)
        ]
    )
    result = ridge(data)
    assert result["ridge"][:230].null_count() == 230
    assert result["ridge"][230:].null_count() == 0
    changed = data.with_columns(
        exit_open=pl.when(pl.col("session").dt.year() >= 2019)
        .then(90.0)
        .otherwise(pl.col("exit_open"))
    )
    assert ridge(changed)["ridge"][:460].equals(result["ridge"][:460])
    assert not ridge(changed)["ridge"][460:].equals(result["ridge"][460:])
