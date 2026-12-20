"""Portfolio overlays of the engine (spec M7 §6 vol targeting, §4 beta hedge).

Pure state objects carried in `SimState` across chunks (picklable, deterministic). They read
only values realised by the close they are fed: no lookahead.
"""

from __future__ import annotations

import datetime as dt
import math
import statistics
from collections import deque
from dataclasses import dataclass, field

ANNUALISE = 252


@dataclass
class VolScaler:
    """M7 §6.2 / P-M7-5: realised vol of the book's unit-gross daily returns.

    `u_d = PnL_d / G_{d−1}` (P&L after costs and borrow; gross value at the previous close);
    sessions with `G_{d−1} = 0` are skipped. The last `window` valid returns ≤ the decision
    close t are kept in a fixed-length deque, so a chunked run equals a one-chunk run.
    `scale` at t: fewer than `min_obs` returns → 1.0 (warm-up); else
    `min(cap_ratio, target / σ_t)` with `σ_t = stdev(u, ddof 1)·√252`."""

    window: int
    min_obs: int
    returns: deque[float] = field(default_factory=deque)

    def __post_init__(self) -> None:
        if not (self.window >= 2 and 2 <= self.min_obs <= self.window):
            raise ValueError(f"bad window/min_obs {self.window}/{self.min_obs}")
        self.returns = deque(self.returns, maxlen=self.window)

    def update(self, pnl_d: float, gross_prev: float | None) -> None:
        """Feed the close of session d: book P&L of d and gross value at the close of d−1."""
        if gross_prev is None or not gross_prev > 0 or not math.isfinite(pnl_d):
            return
        self.returns.append(pnl_d / gross_prev)

    def realised_vol(self) -> float | None:
        """Annualised σ of the deque (None before `min_obs` valid sessions)."""
        if len(self.returns) < self.min_obs:
            return None
        return statistics.stdev(self.returns) * math.sqrt(ANNUALISE)

    def scale(self, target: float, cap_ratio: float) -> tuple[float, float | None]:
        """(scale, σ) at the decision close: (1.0, None) in warm-up; σ = 0 → the cap."""
        sigma = self.realised_vol()
        if sigma is None:
            return 1.0, None
        if sigma <= 0:
            return cap_ratio, sigma
        return min(cap_ratio, target / sigma), sigma


@dataclass(frozen=True)
class Exposure:
    """One book line for the hedge target: `short` side, |value| at the close of t (open
    position) or target notional (pending entry), β vs the hedge instrument (None = null)."""

    sid: str
    short: bool
    value: float
    beta: float | None


def hedge_target(lines: list[Exposure]) -> tuple[float, int]:
    """M7 §4.2: `H* = −Σ sign_i·|value_i|·β_i` (sorted by sid, `math.fsum`); a null β counts
    as 1.0 (P-M7-4). Returns (H*, number of lines with a defaulted β)."""
    n_default = 0
    terms = []
    for ln in sorted(lines, key=lambda x: (x.sid, x.short)):
        beta = ln.beta
        if beta is None or not math.isfinite(beta):
            beta = 1.0
            n_default += 1
        terms.append((-1.0 if ln.short else 1.0) * abs(ln.value) * beta)
    return -math.fsum(terms), n_default


def hedge_order_shares(
    target: float, current: float, equity: float, band: float, close: float
) -> int:
    """Whole-share hedge order at the close of t: 0 unless `|H* − H| > band·equity`; else
    `round_toward_zero((H* − H)/close)` (> 0 buy, < 0 sell)."""
    if not (math.isfinite(close) and close > 0):
        raise ValueError(f"hedge close must be > 0, got {close!r}")
    diff = target - current
    if not abs(diff) > band * max(equity, 0.0):
        return 0
    return int(diff / close)


@dataclass(frozen=True)
class HedgeOrder:
    """A hedge order decided at the close of `signal_session`, filled at the rule's next fill
    point (whole shares, signed, in the basis of the signal session). Liquidity and borrow
    rate are frozen at the signal (cost tier, participation cap)."""

    sid: str
    ticker: str
    shares: int
    signal_session: dt.date
    mdv20_usd: float | None
    adv_sh_raw: float | None
    borrow_rate: float
    reason: str = "hedge"
