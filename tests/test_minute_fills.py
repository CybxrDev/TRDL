"""T-IFILL-1/2/3: intraday fill functions (pure, synthetic minutes)."""

from __future__ import annotations

import itertools

import polars as pl
import pytest

from trdl.config import EngineConfig
from trdl.engine.costs import fill_price
from trdl.engine.fills import (
    ExitHit,
    Levels,
    Trail,
    evaluate_exit_bar,
    evaluate_exit_bar_short,
    rescale_for_split,
)
from trdl.engine.minute_fills import (
    Fallback,
    MinuteFillConfig,
    open_fill,
    resolve_exit,
    stop_extra_bps,
    tick_size,
)

CFG = MinuteFillConfig()


def mins(rows: list[tuple[int, float, float, float, float, float]]) -> pl.DataFrame:
    """rows: (minute_idx, open, high, low, close, volume)."""
    return pl.DataFrame(
        rows,
        schema={"minute_idx": pl.Int16, "open": pl.Float64, "high": pl.Float64,
                "low": pl.Float64, "close": pl.Float64, "volume": pl.Float64},
        orient="row",
    )  # fmt: skip


def flat_day(n: int = 60, px: float = 10.0, start: int = 0) -> list[tuple]:
    return [(i, px, px + 0.005, px - 0.005, px, 100.0) for i in range(start, start + n)]


# --------------------------------------------------------------------------- T-IFILL-1


def _window() -> pl.DataFrame:
    # first open 10.0; typicals 10.0 (v=100), 11.0 (v=300) -> vwap 10.75; later minute ignored
    return mins([(0, 10.0, 10.0, 10.0, 10.0, 100.0), (3, 11.0, 11.0, 11.0, 11.0, 300.0),
                 (5, 50.0, 50.0, 50.0, 50.0, 1e6)])  # fmt: skip


def test_open_ref_variants() -> None:
    m = _window()
    assert open_fill(m, "buy", 10, CFG)[0] == pytest.approx(10.75)  # worse for buyer
    assert open_fill(m, "sell", 10, CFG)[0] == 10.0  # worse for seller
    assert open_fill(m, "buy", 10, MinuteFillConfig(open_ref="vwap"))[0] == pytest.approx(10.75)
    assert open_fill(m, "sell", 10, MinuteFillConfig(open_ref="first_open"))[0] == 10.0


def test_participation_cap() -> None:
    ref, shares, why = open_fill(_window(), "buy", 1000, CFG)
    assert why is None and shares == 40  # 10 % of 400 shares in the window
    assert open_fill(_window(), "buy", 7, CFG)[1] == 7


def test_late_first_open_and_no_open_fallback() -> None:
    late = mins([(12, 9.0, 9.5, 8.5, 9.2, 50.0), (13, 99.0, 99.0, 99.0, 99.0, 1e6)])
    ref, shares, why = open_fill(late, "buy", 100, CFG)
    assert why is None and ref == max(9.0, (9.0 + 9.5 + 8.5 + 9.2) / 4) and shares == 5
    assert open_fill(mins([(31, 9.0, 9.0, 9.0, 9.0, 1.0)]), "buy", 5, CFG) == (
        None, 0, "no_open_minutes")  # fmt: skip
    assert open_fill(None, "sell", 5, CFG)[2] == "no_open_minutes"
    assert open_fill(mins([]), "sell", 5, CFG)[2] == "no_open_minutes"


def test_costs_on_top_of_reference() -> None:
    ref, _, _ = open_fill(_window(), "buy", 10, CFG)
    assert fill_price(ref, "buy", 20.0) == pytest.approx(10.75 * 1.002)
    hit = ExitHit("stop", 9.0)
    assert stop_extra_bps(hit, 6.0, CFG) == 6.0
    assert stop_extra_bps(ExitHit("trailing_gap", 9.0), 6.0, CFG) == 6.0
    assert stop_extra_bps(ExitHit("target", 11.0), 6.0, CFG) == 0.0
    assert stop_extra_bps(hit, 6.0, MinuteFillConfig(stop_extra_slippage_bps=2.5)) == 2.5


# --------------------------------------------------------------------------- T-IFILL-2

LV = Levels(entry_ref=10.0, stop=9.0, target=11.0)


def test_gap_through_stop_at_minute_open() -> None:
    m = mins([*flat_day(40), (40, 8.5, 8.6, 8.4, 8.5, 100.0)])
    assert resolve_exit(m, LV, "long", False, CFG) == ExitHit("stop_gap", 8.5)


def test_stop_and_target_in_one_minute_stop_first() -> None:
    m = mins([*flat_day(40), (40, 10.0, 11.5, 8.9, 10.0, 100.0)])
    assert resolve_exit(m, LV, "long", False, CFG) == ExitHit("stop", 9.0)


def test_target_needs_trade_through_by_one_tick() -> None:
    touch = mins([*flat_day(40), (40, 10.5, 11.0, 10.4, 10.9, 100.0)])
    assert resolve_exit(touch, LV, "long", False, CFG) is None
    through = mins([*flat_day(40), (40, 10.5, 11.01, 10.4, 10.9, 100.0)])
    assert resolve_exit(through, LV, "long", False, CFG) == ExitHit("target", 11.0)
    gap = mins([*flat_day(40), (40, 11.2, 11.3, 11.1, 11.2, 100.0)])
    assert resolve_exit(gap, LV, "long", False, CFG) == ExitHit("target_gap", 11.2)
    assert tick_size(0.5) == 0.0001 and tick_size(1.0) == 0.01


def test_time_order_decides() -> None:
    m = mins([*flat_day(40), (40, 10.5, 11.2, 10.4, 11.0, 1.0), (41, 9.5, 9.5, 8.0, 8.5, 1.0)])
    assert resolve_exit(m, LV, "long", False, CFG) == ExitHit("target", 11.0)


def test_entry_window_minutes_excluded_on_entry_day() -> None:
    m = mins([(0, 10.0, 10.0, 8.0, 9.5, 100.0), *flat_day(40, start=1)])
    assert resolve_exit(m, LV, "long", True, CFG) is None  # minute 0 is the entry window
    assert resolve_exit(m, LV, "long", False, CFG) == ExitHit("stop", 9.0)


def test_short_mirror() -> None:
    lv = Levels(entry_ref=10.0, stop=11.0, target=9.0)
    gap = mins([*flat_day(40), (40, 11.5, 11.6, 11.4, 11.5, 1.0)])
    assert resolve_exit(gap, lv, "short", False, CFG) == ExitHit("stop_gap", 11.5)
    both = mins([*flat_day(40), (40, 10.0, 11.1, 8.5, 10.0, 1.0)])
    assert resolve_exit(both, lv, "short", False, CFG) == ExitHit("stop", 11.0)
    touch = mins([*flat_day(40), (40, 9.5, 9.6, 9.0, 9.2, 1.0)])
    assert resolve_exit(touch, lv, "short", False, CFG) is None
    through = mins([*flat_day(40), (40, 9.5, 9.6, 8.99, 9.2, 1.0)])
    assert resolve_exit(through, lv, "short", False, CFG) == ExitHit("target", 9.0)


def test_thin_and_missing_fall_back_to_daily() -> None:
    assert resolve_exit(None, LV, "long", False, CFG) == Fallback("missing")
    assert resolve_exit(mins([]), LV, "long", False, CFG) == Fallback("missing")
    assert resolve_exit(mins(flat_day(29)), LV, "long", False, CFG) == Fallback("thin")
    assert resolve_exit(mins(flat_day(30)), LV, "long", False, CFG) is None


def test_split_rescaled_levels() -> None:
    # 2:1 split during the hold: levels 9/11 -> 4.5/5.5; minutes trade around 5 (no fake stop)
    lv = rescale_for_split(LV, 2.0)
    m = mins(flat_day(40, px=5.0))
    assert resolve_exit(m, lv, "long", False, CFG) is None
    m2 = mins([*flat_day(40, px=5.0), (40, 5.0, 5.0, 4.4, 4.6, 1.0)])
    assert resolve_exit(m2, lv, "long", False, CFG) == ExitHit("stop", 4.5)


def test_trailing_level_binds() -> None:
    tr = Trail(peak=12.0, pct=0.1)  # level 10.8 > stop 9
    m = mins([*flat_day(40, px=11.5), (40, 11.0, 11.0, 10.7, 10.9, 1.0)])
    lv = Levels(10.0, 9.0, 13.0)
    assert resolve_exit(m, lv, "long", False, CFG, trail=tr) == ExitHit("trailing", 10.8)


# --------------------------------------------------------------------------- T-IFILL-3


@pytest.mark.parametrize("short", [False, True])
def test_degenerate_minutes_equal_daily_rule(short: bool) -> None:
    """One regular minute whose OHLC is the day bar ⇒ same decision as the daily rule, except
    where the target is touched but not traded through by one tick (documented)."""
    cfg = MinuteFillConfig(min_minutes=1)
    prices = (8.0, 9.0, 9.5, 10.0, 10.5, 11.0, 12.0)
    lv = Levels(10.0, 11.0, 9.0) if short else Levels(10.0, 9.0, 11.0)
    side = "short" if short else "long"
    n_tick_diff = 0
    for o, h, lo in itertools.product(prices, prices, prices):
        if not (lo <= o <= h):
            continue
        minute = mins([(10, o, h, lo, o, 1.0)])
        got = resolve_exit(minute, lv, side, False, cfg)
        ev = evaluate_exit_bar_short if short else evaluate_exit_bar
        want = ev(o, h, lo, lv.stop, lv.target, False)
        if got != want:
            assert want is not None and want.reason == "target" and got is None
            assert (lo if short else h) == lv.target  # touch only
            n_tick_diff += 1
    assert n_tick_diff > 0


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        MinuteFillConfig(open_ref="mid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MinuteFillConfig(open_participation=0)
    with pytest.raises(ValueError):
        open_fill(_window(), "hold", 1, CFG)  # type: ignore[arg-type]
    assert EngineConfig()  # minute config is separate: EngineConfig (strategy hash) unchanged
