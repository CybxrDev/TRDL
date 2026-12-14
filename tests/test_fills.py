"""T-FILL-2/3/5 (pure-function level) + split-aware levels (D-019b). Synthetic numbers only."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from trdl.config import EngineConfig
from trdl.engine.costs import commission
from trdl.engine.fills import (
    ExitHit,
    Levels,
    adv_raw_shares,
    evaluate_exit_bar,
    exit_levels,
    rescale_for_split,
    size_entry,
)

CFG = EngineConfig()
LV = exit_levels(20.0, 0.03, 0.06)  # stop 19.40, target 21.20


def _comm(cfg: EngineConfig = CFG):
    return lambda n, notional: commission(n, notional, "buy", cfg).total


def _zero_comm(n: int, notional: float) -> float:
    return 0.0


# --- levels ----------------------------------------------------------------------------------


def test_exit_levels_spec_example():
    assert LV.entry_ref == 20.0
    assert LV.stop == pytest.approx(19.40)
    assert LV.target == pytest.approx(21.20)


def test_exit_levels_disabled_rules():
    lv = exit_levels(20.0, None, None)
    assert lv.stop is None and lv.target is None


@pytest.mark.parametrize(("sl", "tp"), [(0.0, 0.06), (1.0, 0.06), (0.03, 0.0), (0.03, -0.1)])
def test_exit_levels_rejects_bad_fractions(sl, tp):
    with pytest.raises(ValueError):
        exit_levels(20.0, sl, tp)


@pytest.mark.parametrize("ref", [0.0, -1.0, math.nan])
def test_exit_levels_rejects_bad_ref(ref):
    with pytest.raises(ValueError):
        exit_levels(ref, 0.03, 0.06)


# --- T-FILL-2: §8 example table ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("bar", "entry", "expected"),
    [
        ((19.00, 19.80, 18.50), False, ExitHit("stop_gap", 19.00)),
        ((20.10, 21.50, 19.30), False, ExitHit("stop", 19.40)),
        ((21.50, 22.00, 21.00), False, ExitHit("target_gap", 21.50)),
        ((20.50, 21.30, 20.00), False, ExitHit("target", 21.20)),
        ((20.00, 20.80, 19.50), False, None),
        ((20.00, 20.20, 19.30), True, ExitHit("stop", 19.40)),
    ],
)
def test_fill2_spec_table(bar, entry, expected):
    o, h, low = bar
    hit = evaluate_exit_bar(o, h, low, LV.stop, LV.target, entry)
    if expected is None:
        assert hit is None
    else:
        assert hit is not None
        assert hit.reason == expected.reason
        assert hit.price == pytest.approx(expected.price)


# --- T-FILL-3: ordering ----------------------------------------------------------------------


def test_fill3_same_bar_stop_and_target_is_stop():
    hit = evaluate_exit_bar(20.0, 22.0, 19.0, LV.stop, LV.target, False)
    assert hit == ExitHit("stop", LV.stop)


def test_fill3_gap_through_stop_fills_at_open_not_level():
    hit = evaluate_exit_bar(18.0, 18.5, 17.0, LV.stop, LV.target, False)
    assert hit == ExitHit("stop_gap", 18.0)


def test_fill3_gap_through_target_fills_at_open_not_level():
    hit = evaluate_exit_bar(23.0, 23.5, 22.5, LV.stop, LV.target, False)
    assert hit == ExitHit("target_gap", 23.0)


def test_fill3_gap_down_with_high_above_target_still_stop_gap():
    hit = evaluate_exit_bar(19.0, 22.0, 18.0, LV.stop, LV.target, False)
    assert hit == ExitHit("stop_gap", 19.0)


def test_fill3_open_exactly_at_levels_is_gap():
    assert evaluate_exit_bar(LV.stop, 20.0, 19.0, LV.stop, LV.target, False).reason == "stop_gap"
    assert evaluate_exit_bar(LV.target, 22.0, 21.0, LV.stop, LV.target, False).reason == (
        "target_gap"
    )


def test_fill3_touch_exactly_is_hit():
    assert evaluate_exit_bar(20.0, 20.5, LV.stop, LV.stop, LV.target, False).reason == "stop"
    assert evaluate_exit_bar(20.0, LV.target, 19.9, LV.stop, LV.target, False).reason == "target"


def test_fill3_entry_session_never_gaps():
    # entry session: open is the entry price itself; high above target → intraday target
    hit = evaluate_exit_bar(20.0, 21.5, 19.9, LV.stop, LV.target, True)
    assert hit == ExitHit("target", LV.target)


def test_disabled_rules_hold():
    assert evaluate_exit_bar(10.0, 30.0, 5.0, None, None, False) is None
    assert evaluate_exit_bar(10.0, 30.0, 5.0, None, LV.target, False) == ExitHit(
        "target", LV.target
    )
    assert evaluate_exit_bar(30.0, 31.0, 5.0, LV.stop, None, False) == ExitHit("stop", LV.stop)


def test_stop_not_below_target_rejected():
    with pytest.raises(ValueError):
        evaluate_exit_bar(20.0, 21.0, 19.0, 21.0, 20.0, False)


# --- D-019(b): split-aware levels -------------------------------------------------------------


def test_split_rescales_levels_spec_example():
    lv = rescale_for_split(LV, 2.0)
    assert lv.entry_ref == pytest.approx(10.0)
    assert lv.stop == pytest.approx(9.70)
    assert lv.target == pytest.approx(10.60)
    hit = evaluate_exit_bar(9.90, 10.20, 9.60, lv.stop, lv.target, False)
    assert hit is not None and hit.reason == "stop"
    assert hit.price == pytest.approx(9.70)


def test_split_without_rescale_would_fake_stop_but_rescaled_holds():
    # 2:1 split day, raw bar ~half the pre-split price, flat in adjusted terms
    o, h, low = 10.00, 10.30, 9.80
    assert evaluate_exit_bar(o, h, low, LV.stop, LV.target, False).reason == "stop_gap"  # bug
    lv = rescale_for_split(LV, 2.0)
    assert evaluate_exit_bar(o, h, low, lv.stop, lv.target, False) is None


def test_reverse_split_would_fake_target_but_rescaled_holds():
    o, h, low = 200.0, 205.0, 198.0  # 1:10 reverse split, flat in adjusted terms
    assert evaluate_exit_bar(o, h, low, LV.stop, LV.target, False).reason == "target_gap"
    lv = rescale_for_split(LV, 0.1)
    assert lv.stop == pytest.approx(194.0) and lv.target == pytest.approx(212.0)
    assert evaluate_exit_bar(o, h, low, lv.stop, lv.target, False) is None


def test_consecutive_splits_compose():
    lv = rescale_for_split(rescale_for_split(LV, 2.0), 3.0)
    assert lv.stop == pytest.approx(19.40 / 6)


def test_rescale_keeps_disabled_rules():
    assert rescale_for_split(Levels(20.0, None, 21.2), 2.0) == Levels(10.0, None, 10.6)


@pytest.mark.parametrize("r", [0.0, -2.0, math.nan])
def test_rescale_rejects_bad_ratio(r):
    with pytest.raises(ValueError):
        rescale_for_split(LV, r)


# --- T-FILL-5: volume cap, ADV conversion -----------------------------------------------------


def test_fill5_volume_capped():
    # target 10k at $10 → 1000 sh; ADV 50k sh → cap 500
    shares, ev = size_entry(10_000.0, 10.0, 50_000.0, 1e6, _zero_comm, CFG)
    assert shares == 500
    assert ev == ("volume_capped",)


def test_fill5_cap_floor_and_exact_boundary():
    assert size_entry(10_000.0, 10.0, 100_000.0, 1e6, _zero_comm, CFG) == (1000, ())
    assert size_entry(10_000.0, 10.0, 99_999.0, 1e6, _zero_comm, CFG) == (999, ("volume_capped",))


def test_fill5_adv_conversion_across_split_on_fill_day():
    # adjusted ADV 50k sh; 2:1 split effective on the fill session → S=2 → 100k raw sh
    adv = adv_raw_shares(50_000.0, 2.0)
    assert adv == 100_000.0
    # post-split raw price $5: target 10k → 2000 sh, cap 1000
    assert size_entry(10_000.0, 5.0, adv, 1e6, _zero_comm, CFG) == (1000, ("volume_capped",))


def test_adv_raw_shares_unknown():
    assert adv_raw_shares(None, 1.0) is None
    assert adv_raw_shares(math.nan, 1.0) is None
    with pytest.raises(ValueError):
        adv_raw_shares(1.0, 0.0)


@pytest.mark.parametrize("adv", [None, math.nan, 0.0])
def test_unknown_adv_is_conservative_zero(adv):
    assert size_entry(10_000.0, 10.0, adv, 1e6, _zero_comm, CFG) == (
        0,
        ("volume_capped", "too_small"),
    )


def test_participation_is_config_driven():
    cfg = replace(CFG, max_participation=0.05)
    assert size_entry(10_000.0, 10.0, 10_000.0, 1e6, _zero_comm, cfg) == (500, ("volume_capped",))


# --- sizing: target notional, cash cap, too small ---------------------------------------------


def test_floor_of_target_notional():
    assert size_entry(10_000.0, 30.0, 1e9, 1e6, _zero_comm, CFG) == (333, ())


def test_cash_limited_includes_commission():
    # 1000 sh @ $10 + comm $5 = 10_005 > 10_000 cash → 999 sh (9990 + 5 = 9995)
    shares, ev = size_entry(10_000.0, 10.0, 1e9, 10_000.0, _comm(), CFG)
    assert shares == 999
    assert ev == ("cash_limited",)
    assert shares * 10.0 + commission(shares, shares * 10.0, "buy", CFG).total <= 10_000.0


def test_cash_exactly_enough_not_limited():
    assert size_entry(10_000.0, 10.0, 1e9, 10_005.0, _comm(), CFG) == (1000, ())


def test_cash_limited_is_maximal():
    cash = 3_333.33
    shares, ev = size_entry(10_000.0, 7.77, 1e9, cash, _comm(), CFG)
    assert ev == ("cash_limited",)
    cost = lambda n: n * 7.77 + commission(n, n * 7.77, "buy", CFG).total  # noqa: E731
    assert cost(shares) <= cash < cost(shares + 1)


def test_volume_then_cash_events_in_order():
    shares, ev = size_entry(10_000.0, 10.0, 50_000.0, 2_000.0, _comm(), CFG)
    assert ev == ("volume_capped", "cash_limited")
    assert shares < 500


@pytest.mark.parametrize(
    ("notional", "price", "cash"),
    [(5.0, 10.0, 1e6), (0.0, 10.0, 1e6), (-1.0, 10.0, 1e6), (math.nan, 10.0, 1e6)],
)
def test_too_small(notional, price, cash):
    shares, ev = size_entry(notional, price, 1e9, cash, _zero_comm, CFG)
    assert shares == 0 and ev[-1] == "too_small"


def test_no_cash_too_small():
    assert size_entry(10_000.0, 10.0, 1e9, 0.5, _comm(), CFG) == (
        0,
        ("cash_limited", "too_small"),
    )


@pytest.mark.parametrize("p", [0.0, -1.0, math.nan])
def test_bad_fill_price(p):
    with pytest.raises(ValueError):
        size_entry(10_000.0, p, 1e9, 1e6, _zero_comm, CFG)
