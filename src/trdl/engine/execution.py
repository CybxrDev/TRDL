"""Fill-point schedule (spec M7 §7; assumption P-M7-6). Pure.

An order decided at the close of t fills on t+1, either at the open (`next_open`, the M1/M2
default) or at the official close (`next_close`, the day bar's `close`, D-055). Entries
follow `PortfolioSpec.execution`, exits (rule, time, rebalance_out, margin call) follow
`exit_execution`.

Order within session t+1 (engine): renames and corporate actions; open fills (exits, then
entries) of the `next_open` legs; intrabar stops/targets for positions held before the
close fills; close fills (exits, then entries) of the `next_close` legs; close
bookkeeping. A position entered at the close of t+1 has no intrabar exposure on t+1 and its
trailing peak starts after t+1.

Costs (P-M7-6, conservative): a close fill pays the same tier half-spread, slippage, impact
and commission as an open fill of the same size (no auction discount; we have no auction
data). Entries at the close are capped at `close_participation · ADV` (default 0.5 %; a
stand-in for ≤ ~10 % of a closing auction of ~5–10 % of daily volume); the excess is not
filled (event `close_participation_capped`). Exits at the close sell at most
`max(1, floor(close_participation · ADV))` shares per session (the rest stays pending
for the next close, unknown ADV → not capped). Exits at the open are not capped.

No lookahead: the decision uses the signal row of t only; the t+1 close is the fill price by
design and never feeds back into a decision dated ≤ t.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from trdl.config import EngineConfig
from trdl.engine import costs

Venue = Literal["open", "close"]
VENUES: tuple[Venue, ...] = ("open", "close")
_OF_EXECUTION: dict[str, Venue] = {"next_open": "open", "next_close": "close"}


def venue_of(execution: str | None) -> Venue:
    """`next_open` → `open`, `next_close` → `close` (None → `open`, the M2 default)."""
    if execution is None:
        return "open"
    try:
        return _OF_EXECUTION[execution]
    except KeyError:
        raise ValueError(f"execution must be next_open|next_close, got {execution!r}") from None


@dataclass(frozen=True)
class Schedule:
    """Venue of each leg's fills. `entry`/`exit` ∈ {open, close}."""

    entry: Venue = "open"
    exit: Venue = "open"

    def __post_init__(self) -> None:
        for v in (self.entry, self.exit):
            if v not in VENUES:
                raise ValueError(f"venue must be open|close, got {v!r}")

    @classmethod
    def of(cls, execution: str | None, exit_execution: str | None) -> Schedule:
        """From `PortfolioSpec.execution` / `exit_execution` (None → same as `execution`)."""
        entry = venue_of(execution)
        return cls(entry, entry if exit_execution is None else venue_of(exit_execution))

    @property
    def uses_close(self) -> bool:
        return self.entry == "close" or self.exit == "close"


def close_fill_price(close_raw: float, side: costs.Side, cost_bps: float) -> float:
    """Fill at the official close: the same rule as at the open (`costs.fill_price`)."""
    if not (math.isfinite(close_raw) and close_raw > 0):
        raise ValueError(f"close_raw must be a positive number, got {close_raw!r}")
    return costs.fill_price(close_raw, side, cost_bps)


def close_cap_shares(adv_sh_raw: float | None, cfg: EngineConfig) -> int:
    """Close-fill participation cap `floor(close_participation · ADV)` in raw shares of the
    fill session; unknown or non-positive ADV → 0 (nothing fills, as at the open)."""
    if adv_sh_raw is None or not math.isfinite(adv_sh_raw) or adv_sh_raw <= 0:
        return 0
    return math.floor(cfg.close_participation * adv_sh_raw)


def assumptions(schedule: Schedule, cfg: EngineConfig) -> list[str]:
    """Labelled report lines for a run that fills at the close (empty otherwise)."""
    if not schedule.uses_close:
        return []
    mult = getattr(cfg, "cost_multiplier", 1.0)
    return [
        f"ASSUMPTION next-close execution (entries at {schedule.entry}, exits at "
        f"{schedule.exit}): orders decided at the close of t fill at the official close of "
        "t+1 (day-bar close, D-055); no same-day closing-print signal",
        f"ASSUMPTION close-fill costs (P-M7-6): same tier half-spread, slippage, impact and "
        f"commission as an open fill, no auction discount (no auction data), ×{mult!r} cost "
        "multiplier",
        f"ASSUMPTION close-fill participation cap: entries ≤ {cfg.close_participation:g} × "
        "ADV20 (excess not filled, event close_participation_capped); exits ≤ the same share "
        "count per close (at least 1 share; the rest stays pending)",
    ]
