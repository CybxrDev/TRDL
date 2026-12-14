"""T-COST-1: cost model (spec §7, D-008). Pure arithmetic on synthetic inputs."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from trdl.config import EngineConfig
from trdl.engine.costs import (
    CostBreakdown,
    commission,
    cost_bps,
    fill_price,
    tier_for,
)

CFG = EngineConfig()
OFF = replace(CFG, costs_enabled=False)


# --- tiers -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mdv", "tier"),
    [
        (500e6, "T1"),
        (100e6, "T1"),  # boundary is inclusive (>=)
        (99_999_999.99, "T2"),
        (25e6, "T2"),
        (24_999_999.0, "T3"),
        (10e6, "T3"),
        (9_999_999.0, "T4"),
        (2e6, "T4"),
        (1_999_999.0, "T5"),
        (0.5e6, "T5"),
        (499_999.0, "T6"),
        (0.0, "T6"),
        (None, "T6"),
        (float("nan"), "T6"),
    ],
)
def test_tier_boundaries(mdv: float | None, tier: str) -> None:
    assert tier_for(mdv, CFG).name == tier


def test_tier_order_independent_of_config_order() -> None:
    cfg = replace(CFG, cost_tiers=tuple(reversed(CFG.cost_tiers)))
    assert tier_for(100e6, cfg).name == "T1"
    assert tier_for(None, cfg).name == "T6"


# --- cost_bps --------------------------------------------------------------------------------


def test_spec_example_buy() -> None:
    # §7: $20.00, T3, 500 sh, adv_sh_raw 200,000 -> 25 bps -> $20.05, commission $2.50.
    c = cost_bps(20.0, 15e6, 500, 200_000, CFG)
    assert isinstance(c, CostBreakdown)
    assert c.tier == "T3"
    assert c.half_spread == pytest.approx(12.0)
    assert c.slippage == pytest.approx(8.0)
    assert c.impact == pytest.approx(5.0)
    assert c.total == pytest.approx(25.0)
    assert fill_price(20.0, "buy", c.total) == pytest.approx(20.05)
    fee = commission(500, 500 * 20.05, "buy", CFG)
    assert fee.commission == pytest.approx(2.50)
    assert fee.sell_fee == 0.0
    assert fee.total == pytest.approx(2.50)


def test_half_tick_floor_binds_on_low_price() -> None:
    # T1 half-spread 3 bps; $1.00 -> floor 50 bps; $5 -> 10 bps.
    assert cost_bps(1.0, 200e6, 0, 1e6, CFG).half_spread == pytest.approx(50.0)
    assert cost_bps(5.0, 200e6, 0, 1e6, CFG).half_spread == pytest.approx(10.0)
    # $20 -> floor 2.5 bps < tier 3 bps.
    assert cost_bps(20.0, 200e6, 0, 1e6, CFG).half_spread == pytest.approx(3.0)


def test_half_tick_uses_config() -> None:
    cfg = replace(CFG, half_tick_usd=0.01)
    assert cost_bps(5.0, 200e6, 0, 1e6, cfg).half_spread == pytest.approx(20.0)


def test_impact_sqrt_law_and_cap_bound() -> None:
    # 1 % participation -> 100 * sqrt(0.01) = 10 bps.
    assert cost_bps(50.0, 200e6, 1_000, 100_000, CFG).impact == pytest.approx(10.0)
    assert cost_bps(50.0, 200e6, 0, 100_000, CFG).impact == 0.0
    cfg = replace(CFG, impact_coeff_bps=50.0)
    assert cost_bps(50.0, 200e6, 1_000, 100_000, cfg).impact == pytest.approx(5.0)


@pytest.mark.parametrize("adv", [None, 0.0, -5.0, float("nan")])
def test_unknown_adv_is_conservative(adv: float | None) -> None:
    # Unknown/zero ADV with shares > 0 -> impact as if trading the full ADV (coeff bps).
    assert cost_bps(50.0, 200e6, 100, adv, CFG).impact == pytest.approx(100.0)
    assert cost_bps(50.0, 200e6, 0, adv, CFG).impact == 0.0


def test_total_is_sum() -> None:
    c = cost_bps(3.0, 1e6, 2_000, 400_000, CFG)  # T5, floor 50/3=16.7 < 50
    assert c.tier == "T5"
    assert c.total == pytest.approx(c.half_spread + c.slippage + c.impact)
    assert c.total == pytest.approx(50 + 30 + 100 * math.sqrt(2_000 / 400_000))


@pytest.mark.parametrize(("ref", "shares"), [(0.0, 10), (-1.0, 10), (float("nan"), 10)])
def test_bad_price_rejected(ref: float, shares: int) -> None:
    with pytest.raises(ValueError):
        cost_bps(ref, 1e6, shares, 1e5, CFG)


def test_negative_shares_rejected() -> None:
    with pytest.raises(ValueError):
        cost_bps(10.0, 1e6, -1, 1e5, CFG)
    with pytest.raises(ValueError):
        commission(-1, 10.0, "buy", CFG)


# --- fill_price ------------------------------------------------------------------------------


def test_fill_price_directions() -> None:
    assert fill_price(100.0, "buy", 25.0) == pytest.approx(100.25)
    assert fill_price(100.0, "sell", 25.0) == pytest.approx(99.75)
    assert fill_price(100.0, "buy", 0.0) == 100.0


def test_fill_price_bad_side() -> None:
    with pytest.raises(ValueError):
        fill_price(100.0, "short", 10.0)  # type: ignore[arg-type]


# --- commission ------------------------------------------------------------------------------


def test_commission_minimum() -> None:
    assert commission(100, 5_000.0, "buy", CFG).commission == pytest.approx(1.0)  # 0.50 -> 1


def test_commission_per_share() -> None:
    assert commission(1_000, 50_000.0, "buy", CFG).commission == pytest.approx(5.0)


def test_commission_capped_at_one_pct_of_notional() -> None:
    # 10,000 sh @ $0.03 = $300 notional: per-share $50 -> cap $3.00.
    assert commission(10_000, 300.0, "buy", CFG).commission == pytest.approx(3.0)
    # cap also beats the $1 minimum: 10 sh @ $5 = $50 -> cap $0.50.
    assert commission(10, 50.0, "buy", CFG).commission == pytest.approx(0.5)


def test_sell_fee_only_on_sells() -> None:
    buy = commission(1_000, 50_000.0, "buy", CFG)
    sell = commission(1_000, 50_000.0, "sell", CFG)
    assert buy.sell_fee == 0.0
    assert sell.sell_fee == pytest.approx(50_000.0 * 0.3 / 1e4)  # $1.50
    assert sell.commission == buy.commission
    assert sell.total == pytest.approx(5.0 + 1.5)


def test_zero_shares_zero_commission() -> None:
    assert commission(0, 0.0, "sell", CFG).total == 0.0


def test_commission_bad_side() -> None:
    with pytest.raises(ValueError):
        commission(10, 100.0, "hold", CFG)  # type: ignore[arg-type]


# --- costs disabled --------------------------------------------------------------------------


def test_costs_disabled_zero_everything() -> None:
    c = cost_bps(1.0, None, 5_000, None, OFF)
    assert (c.half_spread, c.slippage, c.impact, c.total) == (0.0, 0.0, 0.0, 0.0)
    for side in ("buy", "sell"):
        fee = commission(5_000, 5_000.0, side, OFF)  # type: ignore[arg-type]
        assert (fee.commission, fee.sell_fee, fee.total) == (0.0, 0.0, 0.0)
    assert fill_price(20.0, "buy", c.total) == 20.0


def test_review_sub_cent_sell_never_negative() -> None:
    # at $0.004 the half-tick floor is 12,500 bps; proceeds must floor at 0,
    # not become a payment (and commission on it must not turn into a credit).
    cfg = EngineConfig()
    cb = cost_bps(0.004, None, 1000, None, cfg)
    assert cb.total > 1e4
    px = fill_price(0.004, "sell", cb.total)
    assert px == 0.0
    c = commission(1000, 1000 * px, "sell", cfg)
    assert c.total == 0.0
    with pytest.raises(ValueError):
        commission(1000, -1.0, "sell", cfg)
