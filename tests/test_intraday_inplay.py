"""In-play universe, stops, targets and halts (D-094)."""

import datetime as dt
from collections import deque

import polars as pl
import pytest

from trdl.intraday import data as D
from trdl.intraday.engine import market, simulate
from trdl.intraday.signals import Rule, execution

DAY = dt.date(2022, 8, 1)
BASE = dict(name="t", signal="09:35", exit="15:50", rank="rel_volume", universe="inplay")
ENTER, LEAVE = 6, 380


def bars(prices, ticker="A"):
    """{minute: (open, high, low, close)}"""
    return pl.DataFrame(
        [
            dict(ticker=ticker, minute=m, open=o, high=h, low=lo, close=c, volume=1000.0)
            for m, (o, h, lo, c) in prices.items()
        ],
        schema_overrides={"open": pl.Float64, "high": pl.Float64, "low": pl.Float64,
                          "close": pl.Float64},
    )  # fmt: skip


def fill(prices, **kw):
    rule = Rule(**BASE, **kw)
    out = execution(bars(prices), ENTER, LEAVE, rule, {"A": 0.10})
    return out.row(0, named=True)


FLAT = (100, 100.5, 99.5, 100)


def test_stop_target_order_and_gap():
    k = dict(stop_range=0.5, target_range=1.0)  # stop 95, target 110
    r = fill({6: FLAT, 7: (100, 111, 94, 100), 380: FLAT}, **k)
    assert (r["exit_reason"], r["exit_open"], r["exit_minute"]) == ("stop", 95.0, 7)
    r = fill({6: FLAT, 7: (90, 91, 89, 90), 380: FLAT}, **k)
    assert (r["exit_reason"], r["exit_open"]) == ("stop", 90.0)  # gapped through
    r = fill({6: (100, 112, 99, 100), 8: (100, 111, 99, 110), 380: FLAT}, **k)
    assert (r["exit_reason"], r["exit_open"], r["exit_minute"]) == ("target", pytest.approx(110), 8)
    r = fill({6: (100, 101, 94, 100), 380: FLAT}, **k)
    assert (r["exit_reason"], r["exit_minute"]) == ("stop", 6)
    r = fill({6: FLAT, 380: (101, 102, 100, 101)}, **k)
    assert (r["exit_reason"], r["exit_open"]) == ("time", 101.0)


def test_target_needs_trade_through():
    r = fill({6: FLAT, 7: (100, 110, 99, 100), 380: FLAT}, target_range=1.0)
    assert r["exit_reason"] == "time"


def test_short_mirrors_long():
    k = dict(stop_range=0.5, target_range=1.0, direction="short", order="desc")
    r = fill({6: FLAT, 7: (107, 108, 106, 107), 380: FLAT}, **k)
    assert (r["exit_reason"], r["exit_open"]) == ("stop", 107.0)
    r = fill({6: FLAT, 7: (95, 96, 89, 90), 380: FLAT}, **k)
    assert (r["exit_reason"], r["exit_open"]) == ("target", pytest.approx(90.0))


def test_halt_needs_a_policy():
    prices = {6: FLAT, 20: (100, 101, 90, 95)}
    assert fill(prices)["exit_open"] is None
    r = fill(prices, halt_haircut=0.1)
    assert (r["exit_reason"], r["exit_minute"]) == ("halt", 20)
    assert r["exit_open"] == pytest.approx(81.0)


def test_engine_books_the_stop():
    rule = Rule(**BASE, stop_range=0.5, positions=1)
    fills = execution(bars({6: FLAT, 7: (96, 97, 94, 95), 380: FLAT}), ENTER, LEAVE, rule,
                      {"A": 0.10})  # fmt: skip
    frame = fills.with_columns(session=pl.lit(DAY), sid=pl.lit("s"), price=100.0, mdv=2e8,
                               adv=1e6, rel_volume=5.0)  # fmt: skip
    r = simulate(market(frame, [DAY], rule), rule)
    t = r.trades[0]
    assert t["exit_reason"] == "stop" and t["exit_fill"] < 95 and not t["delayed"]
    assert r.stats()["stop_exits"] == 1


def test_choice_ignores_everything_after_the_opening():
    prior = pl.DataFrame(
        dict(session=[DAY] * 3, sid=["a", "b", "s"], ticker=["A", "B", "SPY"], day_range=[0.1] * 3)
    )
    hist = {"a": deque([1e5] * 10), "b": deque([1e5] * 9), "s": deque([1e5] * 10)}
    day = pl.concat([bars({m: FLAT for m in range(0, 60)}, t) for t in ("A", "B", "SPY")])
    changed = day.with_columns(
        volume=pl.when(pl.col("minute") >= D.OPENING).then(9e9).otherwise(pl.col("volume"))
    )
    a, b = (D.choose_inplay(prior, D.opening_volume(x, prior), hist) for x in (day, changed))
    assert a.equals(b)
    assert a["ticker"].to_list() == ["A", "SPY"]  # B has too little history
    assert a["rel_volume"][0] == pytest.approx(5.0)


def test_pilot_hashes_do_not_move_and_fields_are_gated():
    plain = Rule("x", "10:00", "15:50", "gap")
    assert "universe" not in plain.body and "stop_range" not in plain.body
    assert Rule(**BASE).body["universe"] == "inplay"
    for bad in (dict(universe="all"), dict(stop_range=-1), dict(halt_haircut=1.0)):
        with pytest.raises(ValueError):
            Rule(**(BASE | bad))
    with pytest.raises(ValueError, match="inplay"):
        Rule("x", "10:00", "15:50", "gap", stop_range=1.0)


def test_build_resumes_and_repairs(settings, monkeypatch):
    from dataclasses import replace

    settings = replace(settings, min_free_gib=0)
    days = [dt.date(2022, 8, 1) + dt.timedelta(days=i) for i in range(12)]
    reads = []

    def universes(_s, ds, inplay):
        for d in ds:
            yield d, pl.DataFrame(
                dict(session=[d] * 2, sid=["a", "b"], ticker=["A", "B"], previous=[99.0] * 2,
                     mdv=[2e8] * 2, adv=[1e6] * 2, day_range=[0.1, None])
            )  # fmt: skip

    def minute_slice(_s, d, _t):
        reads.append(d)
        x = 1.1 + 0.1 * d.day
        return pl.concat([bars({m: (x, x, x, x) for m in range(8)}, t) for t in ("A", "B")])

    raw = settings.data_dir / "raw.gz"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(b"x")
    monkeypatch.setattr(D, "Store", lambda _s: type("S", (), {"snapshot_hash": lambda *_: "h"})())
    monkeypatch.setattr(D, "dev_days", lambda _s: days)
    monkeypatch.setattr(D, "universes", universes)
    monkeypatch.setattr(D, "minute_slice", minute_slice)
    monkeypatch.setattr(D, "_source", lambda _s, _d: (raw, dict(path=str(raw), size=1, mtime=1)))
    quiet = dict(progress=lambda _m: None)
    assert D.build_inplay(settings, **quiet) == 12 and len(reads) == 12
    names = [len(D.inspect_day(settings, d, "h", "inplay")["universe"]) for d in days]
    assert names == [0] * 10 + [2, 2]
    D.build_inplay(settings, **quiet)
    assert len(reads) == 12  # everything reused
    D._paths(settings, days[11], "inplay")[0].write_bytes(b"broken")
    D.build_inplay(settings, **quiet)
    assert reads[12:] == [days[11]]


def test_measured_costs_apply_to_inplay_only():
    from trdl.intraday.engine import INPLAY_COSTS, _trade
    from trdl.intraday.screen import strategy_hash

    row = dict(session=DAY, ticker="A", sid="s", price=100.0, mdv=5e7, adv=1e12, score=1.0,
               entry_open=100.0, entry_typical=100.0, entry_volume=1e9, entry_minute=6,
               exit_open=100.0, exit_typical=100.0, exit_volume=1e9)  # fmt: skip
    timed = row | dict(exit_minute=380, exit_reason="time")
    stop = row | dict(exit_minute=9, exit_reason="stop")
    rule = Rule(**BASE, stop_range=0.5)

    def bps(r, rl, mult=1):
        t = _trade(r, rl, 10_000, mult)
        return [
            round((t["entry_fill"] / 100 - 1) * 1e4, 1),
            round((1 - t["exit_fill"] / 100) * 1e4, 1),
        ]

    assert bps(timed, rule) == [6.0, 6.0]
    assert bps(stop, rule) == [6.0, 17.0]
    assert bps(stop, rule, 2) == [12.0, 34.0]
    old = Rule("x", "09:35", "15:50", "gap")
    assert bps(timed, old) == [10.0, 10.0]
    before = strategy_hash(rule)
    INPLAY_COSTS["T9"] = (1.0, 1.0)
    try:
        assert strategy_hash(rule) != before
    finally:
        del INPLAY_COSTS["T9"]
