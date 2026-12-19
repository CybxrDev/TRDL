"""Cost model (spec §7, D-008): liquidity tiers, half-tick floor, impact, commission, sell fees.

Invariants:
- Pure functions of their arguments and `EngineConfig`; no I/O, no state, deterministic.
- Prices passed in are RAW (unadjusted) reference prices, the ones the order would trade at;
  `adv_sh_raw` is ADV in raw shares as of the fill session (`adv20_sh_sa · S(fill session)`).
- No lookahead lives here: the caller must pass `mdv20_usd` known at the decision session
  (entries: signal session t; exits: latest value at or before the exit session's previous
  close).
- All cost tiers are assumptions, not measured spreads (D-016).
- `costs_enabled=False` → every bps figure and every commission/fee is exactly 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from trdl.config import CostTier, EngineConfig

Side = Literal["buy", "sell"]
_SIDES = ("buy", "sell")
_VENUES = ("open", "close")


@dataclass(frozen=True)
class CostBreakdown:
    """Per-side cost in basis points of the reference price. `total` = sum of the parts."""

    tier: str
    half_spread: float
    slippage: float
    impact: float
    total: float


@dataclass(frozen=True)
class Commission:
    """Dollar charges for one order. `sell_fee` is 0 for buys."""

    commission: float
    sell_fee: float
    total: float


def _known(x: float | None) -> bool:
    return x is not None and not math.isnan(x)


def _check_side(side: str) -> None:
    if side not in _SIDES:
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")


def tier_for(mdv20_usd: float | None, cfg: EngineConfig) -> CostTier:
    """Highest tier whose `min_mdv20_usd <= mdv20_usd` (inclusive). Unknown/NaN → lowest tier."""
    tiers = sorted(cfg.cost_tiers, key=lambda t: t.min_mdv20_usd, reverse=True)
    if not tiers:
        raise ValueError("cfg.cost_tiers is empty")
    if _known(mdv20_usd):
        for t in tiers:
            if mdv20_usd >= t.min_mdv20_usd:  # type: ignore[operator]
                return t
    return tiers[-1]


def cost_bps(
    price_ref: float,
    mdv20_usd: float | None,
    shares: int,
    adv_sh_raw: float | None,
    cfg: EngineConfig,
    venue: Literal["open", "close"] = "open",
) -> CostBreakdown:
    """Per-side cost in bps for trading `shares` at raw reference price `price_ref`.

    `venue` (M7 §7, P-M7-6): a close fill pays exactly what an open fill pays (same tier
    half-spread and slippage, same impact; no auction discount is claimed).

    - half_spread = max(tier half-spread, half_tick_usd / price_ref · 1e4)
    - slippage    = tier slippage
    - impact      = impact_coeff_bps · sqrt(shares / adv_sh_raw); unknown or non-positive ADV
      with shares > 0 is treated conservatively as full-ADV participation (= impact_coeff_bps).
    """
    if venue not in _VENUES:
        raise ValueError(f"venue must be 'open' or 'close', got {venue!r}")
    if not (_known(price_ref) and price_ref > 0):
        raise ValueError(f"price_ref must be a positive number, got {price_ref!r}")
    if shares < 0:
        raise ValueError(f"shares must be >= 0, got {shares}")
    tier = tier_for(mdv20_usd, cfg)
    if not cfg.costs_enabled:
        return CostBreakdown(tier.name, 0.0, 0.0, 0.0, 0.0)

    half_spread = max(tier.half_spread_bps, cfg.half_tick_usd / price_ref * 1e4)
    slippage = tier.slippage_bps
    if shares == 0:
        impact = 0.0
    elif _known(adv_sh_raw) and adv_sh_raw > 0:  # type: ignore[operator]
        impact = cfg.impact_coeff_bps * math.sqrt(shares / adv_sh_raw)  # type: ignore[operator]
    else:
        impact = cfg.impact_coeff_bps
    return CostBreakdown(tier.name, half_spread, slippage, impact, half_spread + slippage + impact)


def fill_price(ref: float, side: Side, cost_bps: float) -> float:
    """Buy: ref · (1 + bps/1e4); sell: max(0, ref · (1 − bps/1e4)).

    A sell never yields negative proceeds: on sub-cent prices the half-tick floor alone can
    exceed 10,000 bps, which would otherwise turn a sale into a payment."""
    _check_side(side)
    if side == "buy":
        return ref * (1.0 + cost_bps / 1e4)
    return max(0.0, ref * (1.0 - cost_bps / 1e4))


def commission(shares: int, notional: float, side: Side, cfg: EngineConfig) -> Commission:
    """Per-order commission `min(max(min, per_share·shares), max_frac·notional)` plus, on sells,
    `sell_fee_bps` of notional. `notional` is shares · fill price (dollars). Zero shares → 0."""
    _check_side(side)
    if shares < 0:
        raise ValueError(f"shares must be >= 0, got {shares}")
    if not (_known(notional) and notional >= 0):
        raise ValueError(f"notional must be a non-negative number, got {notional!r}")
    if not cfg.costs_enabled or shares == 0:
        return Commission(0.0, 0.0, 0.0)
    comm = max(cfg.commission_min, cfg.commission_per_share * shares)
    comm = min(comm, cfg.commission_max_frac * notional)
    fee = notional * cfg.sell_fee_bps / 1e4 if side == "sell" else 0.0
    return Commission(comm, fee, comm + fee)
