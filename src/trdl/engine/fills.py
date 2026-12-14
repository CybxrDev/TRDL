"""Fill rules: stop/target/gap evaluation, split rescaling, entry sizing (spec §8, D-008/9/10).

Invariants:
- Pure functions on plain floats/ints; no Polars, no I/O, no state, deterministic.
- All prices are RAW (unadjusted) prices of the session being evaluated. Stop/target levels
  are anchored at `entry_ref` = raw open of the entry session (pre-cost fill price, D-019b)
  and must be rescaled with `rescale_for_split` on every split ex-date during the hold, so a
  split can never trigger a fake stop/target (D-019b). Prices returned here are pre-cost;
  the caller applies sell/buy costs (`costs.fill_price`).
- Exit triggers use price only; dividends never move levels (D-019c).
- No lookahead: `evaluate_exit_bar` sees only the bar of session d; `size_entry` sees only
  values known at the fill open (ADV from the signal session, converted to raw shares with
  the fill session's split factor via `adv_raw_shares`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from trdl.config import EngineConfig

ExitReason = Literal["stop_gap", "target_gap", "stop", "target"]
SizeEvent = Literal["volume_capped", "cash_limited", "too_small"]


@dataclass(frozen=True)
class ExitHit:
    """A triggered exit: `price` is the pre-cost raw exit price (level or open)."""

    reason: ExitReason
    price: float


@dataclass(frozen=True)
class Levels:
    """Raw-price exit levels for one position. `None` = that exit rule is disabled."""

    entry_ref: float
    stop: float | None
    target: float | None


def _known(x: float | None) -> bool:
    return x is not None and not math.isnan(x)


def _positive(name: str, x: float | None) -> float:
    if not (_known(x) and x > 0):  # type: ignore[operator]
        raise ValueError(f"{name} must be a positive number, got {x!r}")
    return float(x)  # type: ignore[arg-type]


def exit_levels(entry_ref: float, stop_loss: float | None, take_profit: float | None) -> Levels:
    """`stop = entry_ref·(1 − stop_loss)`, `target = entry_ref·(1 + take_profit)` (§8.4).

    `entry_ref` is the raw open of the entry session (pre-cost). A `None` fraction disables
    that rule. `stop_loss` must be in (0, 1); `take_profit` must be > 0.
    """
    ref = _positive("entry_ref", entry_ref)
    stop = None
    target = None
    if stop_loss is not None:
        if not (0 < stop_loss < 1):
            raise ValueError(f"stop_loss must be in (0, 1), got {stop_loss!r}")
        stop = ref * (1.0 - stop_loss)
    if take_profit is not None:
        if not (take_profit > 0):
            raise ValueError(f"take_profit must be > 0, got {take_profit!r}")
        target = ref * (1.0 + take_profit)
    return Levels(ref, stop, target)


def rescale_for_split(levels: Levels, ratio: float) -> Levels:
    """Apply a split with `ratio` new shares per old share (2:1 → 2.0; 1:10 reverse → 0.1).

    `entry_ref`, `stop`, `target` are divided by `ratio` so they stay in the same raw-price
    units as post-split bars (D-019b). The caller multiplies shares by `ratio`.
    """
    r = _positive("ratio", ratio)
    return Levels(
        levels.entry_ref / r,
        None if levels.stop is None else levels.stop / r,
        None if levels.target is None else levels.target / r,
    )


def evaluate_exit_bar(
    o: float,
    h: float,
    low: float,
    stop: float | None,
    target: float | None,
    is_entry_session: bool,
) -> ExitHit | None:
    """Stop/target check for one raw bar (§8.4); first match wins:

    1. `open ≤ stop`, not entry session  → `stop_gap` at open
    2. `open ≥ target`, not entry session → `target_gap` at open
    3. `low ≤ stop`   → `stop` at stop (also when `high ≥ target` in the same bar)
    4. `high ≥ target` → `target` at target

    On the entry session the position was bought at the open, so the open itself cannot be a
    gap; only the intraday range (rules 3–4) applies. `stop`/`target` must already be
    split-rescaled to this bar's raw units. `None` disables a rule. Returns `None` to hold.
    Bars with open outside [low, high] are not rejected here (data quality flags them).
    """
    for name, x in (("open", o), ("high", h), ("low", low)):
        _positive(name, x)
    if stop is not None and target is not None and not stop < target:
        raise ValueError(f"stop must be < target, got stop={stop}, target={target}")

    if not is_entry_session:
        if stop is not None and o <= stop:
            return ExitHit("stop_gap", o)
        if target is not None and o >= target:
            return ExitHit("target_gap", o)
    if stop is not None and low <= stop:
        return ExitHit("stop", stop)
    if target is not None and h >= target:
        return ExitHit("target", target)
    return None


def adv_raw_shares(adv20_sh_sa: float | None, split_factor: float) -> float | None:
    """ADV in raw shares of the fill session: `adv20_sh_sa · S(fill session)` (§8.3).

    `adv20_sh_sa` is split-adjusted (to the latest session) and known at the signal session;
    `split_factor` is the fill session's cumulative split factor S(d), which converts
    adjusted shares back to that session's raw shares. Unknown ADV → `None`.
    """
    s = _positive("split_factor", split_factor)
    if not _known(adv20_sh_sa):
        return None
    return float(adv20_sh_sa) * s  # type: ignore[arg-type]


def size_entry(
    target_notional: float,
    fill_price: float,
    adv_sh_raw: float | None,
    cash: float,
    commission_fn: Callable[[int, float], float],
    cfg: EngineConfig,
) -> tuple[int, tuple[SizeEvent, ...]]:
    """Shares to buy at `fill_price` (post-cost raw price) and the sizing events (§8.3).

    1. `shares = floor(target_notional / fill_price)`
    2. volume cap `shares ≤ floor(max_participation · adv_sh_raw)` → `volume_capped`
       (unknown / non-positive ADV → cap 0, conservative)
    3. cash cap: largest `shares` with `shares·fill_price + commission_fn(shares, notional)
       ≤ cash` → `cash_limited`. `commission_fn(shares, notional) -> dollars` must be
       non-decreasing in shares (true for `costs.commission`).
    4. `shares < 1` → 0 with `too_small`.
    Events appear in that order; excess is never filled later.
    """
    price = _positive("fill_price", fill_price)
    events: list[SizeEvent] = []
    if not _known(target_notional) or target_notional <= 0:
        return 0, ("too_small",)
    shares = math.floor(target_notional / price)

    if _known(adv_sh_raw) and adv_sh_raw > 0:  # type: ignore[operator]
        cap = math.floor(cfg.max_participation * adv_sh_raw)  # type: ignore[operator]
    else:
        cap = 0
    if shares > cap:
        shares = cap
        events.append("volume_capped")

    def affordable(n: int) -> bool:
        notional = n * price
        return notional + commission_fn(n, notional) <= cash

    if shares > 0 and not affordable(shares):
        lo, hi = 0, shares  # affordable(lo) assumed (0 shares costs 0); affordable(hi) false
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if affordable(mid):
                lo = mid
            else:
                hi = mid
        shares = lo
        events.append("cash_limited")

    if shares < 1:
        shares = 0
        events.append("too_small")
    return shares, tuple(events)
