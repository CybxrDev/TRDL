import datetime as dt

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from trdl.intraday.signals import Rule, execution, snapshot

DAY = dt.date(2022, 8, 1)
NAMES = [
    dict(sid="s1", ticker="A", previous=99.0, mdv=200e6, adv=2e6),
    dict(sid="s2", ticker="SPY", previous=100.0, mdv=500e6, adv=5e6),
]


def bars():
    return pl.DataFrame(
        [
            dict(ticker=t, minute=m, open=p, high=p + 1, low=p - 1, close=p, volume=1000.0)
            for t in ["A", "SPY"]
            for m in range(-1, 390)
            for p in [100.0 + (0.1 * m if t == "A" else 0.0)]
        ]
    )


def test_signal_uses_completed_bars_only():
    data = bars()
    before = snapshot(data, NAMES, 30)
    truncated = snapshot(data.filter(pl.col("minute") < 30), NAMES, 30)
    assert_frame_equal(before, truncated)
    a = before.row(0, named=True)
    assert a["opening_high_5"] == 101.4
    assert a["opening_low_15"] == 99
    assert a["vwap"] == pytest.approx(101.45)
    assert a["pre_volume"] == 1000
    assert a["gap"] == pytest.approx(100 / 99 - 1)
    assert a["first_30"] == pytest.approx(0.029)
    assert a["relative"] == pytest.approx(0.029)
    assert a["last_30"] == pytest.approx(0.029)
    assert a["price"] == 102.9
    early = snapshot(data, NAMES, 5).row(0, named=True)
    assert early["first_30"] is None and early["opening_high_15"] is None
    assert early["price"] == 100.4
    assert snapshot(data, NAMES, 375)["price"][0] == 137.4


def test_sparse_data_cannot_reach_forward():
    data = bars()
    absent = data.filter(pl.col("minute") != 29)
    assert snapshot(absent, NAMES, 30).is_empty()
    sparse = snapshot(data.filter(pl.col("minute") != 3), NAMES, 30)
    assert sparse["opening_high_5"][0] is None
    assert execution(data.filter(pl.col("minute") != 31), 31, 80).is_empty()
    ex = execution(data.filter(pl.col("minute") != 80), 31, 80)
    assert ex["entry_open"][0] == 103.1 and ex["exit_minute"][0] == 81
    assert ex["exit_open"][0] == 108.1


def test_rule_validates_time_and_feature_whitelist():
    args = dict(name="alpha", signal="10:00", exit="15:50", rank="relative")
    r = Rule(**args)
    assert r.enter == 31 and r.leave == 380
    assert r.digest == Rule(**(args | {"name": "renamed"})).digest
    for change in [
        dict(signal="09:29"),
        dict(exit="10:01"),
        dict(rank="exit_open"),
        dict(minimum={"future": 2}),
        dict(positions=0),
        dict(fraction=1.1),
        dict(maximum={"gap": float("nan")}),
        dict(signal="9:35"),
    ]:
        with pytest.raises(ValueError):
            Rule(**(args | change))


def test_incomplete_threshold_table_is_rejected():
    with pytest.raises(ValueError, match="tables"):
        Rule("bad", "10:00", "15:50", "gap", minimum={"gap": 0}, maximum=1)
    with pytest.raises(ValueError, match="threshold"):
        Rule("bad", "10:00", "15:50", "gap", minimum={"gap": 0}, maximum={"gap": "one"})
