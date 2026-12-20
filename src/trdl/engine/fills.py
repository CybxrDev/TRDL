"""Fill rules: stop/target/gap evaluation, split rescaling, entry sizing (spec §8, D-008/9/10).

Invariants:
- Pure functions on plain floats/ints; no Polars, no I/O, no state, deterministic.
- All prices are RAW (unadjusted) prices of the session being evaluated. Stop/target levels
  are anchored at `entry_ref` = raw open of the entry session (pre-cost fill price, D-019b)
  and must be rescaled with `rescale_for_split` on every split ex-date during the hold, so a
  split can never trigger a fake stop/target (D-019b). Prices returned here are pre-cost;
  the caller applies sell/buy costs (`costs.fill_price`).
- Exit triggers use price only; dividends never move levels (D-019c).
- Trailing stops (M2 §9.2): the level of session d uses `peak_d = max(entry_ref, highs of
  sessions entry..d−1)` only (`Trail.peak` is raised at the close, after the bar of d was
  evaluated), so today's high never raises today's level. Price-form distances are frozen at
  signal (raw $ at t), divided by the split ratio effective at the fill session, and rescaled
  with every split during the hold like the levels (D-019b).
- Shorts (M2 §9.4): mirrored levels `stop = entry_ref·(1+sl)`, `target = entry_ref·(1−tp)`
  (`exit_levels(..., short=True)`); `evaluate_exit_bar_short` mirrors the order (`open ≥ stop`
  → `stop_gap`; `high ≥ stop` wins when both are touched in one bar — the adverse side); the
  short trailing level uses the trough of LOWS of sessions entry..d−1 (`Trail(short=True)`),
  effective stop = min(stop, trailing level).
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

ExitReason = Literal["stop_gap", "target_gap", "stop", "target", "trailing_gap", "trailing"]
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


def exit_levels(
    entry_ref: float,
    stop_loss: float | None,
    take_profit: float | None,
    *,
    short: bool = False,
) -> Levels:
    """`stop = entry_ref·(1 − stop_loss)`, `target = entry_ref·(1 + take_profit)` (§8.4).

    `entry_ref` is the raw open of the entry session (pre-cost). A `None` fraction disables
    that rule. `stop_loss` must be in (0, 1); `take_profit` must be > 0.
    `short=True` mirrors them (M2 §9.4): `stop = entry_ref·(1 + stop_loss)` (`stop_loss` > 0),
    `target = entry_ref·(1 − take_profit)` (`take_profit` in (0, 1)).
    """
    ref = _positive("entry_ref", entry_ref)
    stop = None
    target = None
    if short:
        if stop_loss is not None:
            if not (stop_loss > 0 and math.isfinite(stop_loss)):
                raise ValueError(f"stop_loss must be > 0, got {stop_loss!r}")
            stop = ref * (1.0 + stop_loss)
        if take_profit is not None:
            if not (0 < take_profit < 1):
                raise ValueError(f"short take_profit must be in (0, 1), got {take_profit!r}")
            target = ref * (1.0 - take_profit)
        return Levels(ref, stop, target)
    if stop_loss is not None:
        if not (0 < stop_loss < 1):
            raise ValueError(f"stop_loss must be in (0, 1), got {stop_loss!r}")
        stop = ref * (1.0 - stop_loss)
    if take_profit is not None:
        if not (take_profit > 0):
            raise ValueError(f"take_profit must be > 0, got {take_profit!r}")
        target = ref * (1.0 + take_profit)
    return Levels(ref, stop, target)


def dist_levels(
    entry_ref: float,
    stop_pct: float | None,
    target_pct: float | None,
    stop_dist: float | None,
    target_dist: float | None,
    *,
    short: bool = False,
) -> Levels:
    """Levels from a pct form (`exit_levels`) or a frozen price distance (raw $ in the basis
    of the entry session): `stop = entry_ref − stop_dist`, `target = entry_ref + target_dist`.
    A distance must be > 0; a stop distance ≥ `entry_ref` gives no stop (level ≤ 0 can never
    be touched). `short=True`: `stop = entry_ref + stop_dist`, `target = entry_ref −
    target_dist` (a target distance ≥ `entry_ref` gives no target)."""
    lv = exit_levels(entry_ref, stop_pct, target_pct, short=short)
    stop, target = lv.stop, lv.target
    if short:
        if stop_dist is not None:
            stop = lv.entry_ref + _positive("stop_dist", stop_dist)
        if target_dist is not None:
            d = _positive("target_dist", target_dist)
            target = lv.entry_ref - d if lv.entry_ref - d > 0 else None
        return Levels(lv.entry_ref, stop, target)
    if stop_dist is not None:
        d = _positive("stop_dist", stop_dist)
        stop = lv.entry_ref - d if lv.entry_ref - d > 0 else None
    if target_dist is not None:
        target = lv.entry_ref + _positive("target_dist", target_dist)
    return Levels(lv.entry_ref, stop, target)


@dataclass(frozen=True)
class Trail:
    """Trailing-stop state of a position (raw prices, current split basis).

    Long: `peak` = max(entry_ref, highs of the sessions evaluated so far, i.e. entry..d−1 while
    session d is being evaluated). Short (`short=True`, M2 §9.4): `peak` holds the trough =
    min(entry_ref, LOWS of sessions entry..d−1) and the level sits above it. Exactly one of
    `pct` (fraction) / `dist` (raw $) is set."""

    peak: float
    pct: float | None = None
    dist: float | None = None
    short: bool = False

    def __post_init__(self) -> None:
        if (self.pct is None) == (self.dist is None):
            raise ValueError("Trail needs exactly one of pct / dist")
        _positive("peak", self.peak)
        if self.pct is not None and not (0 < self.pct < 1):
            raise ValueError(f"trail pct must be in (0, 1), got {self.pct!r}")
        if self.dist is not None:
            _positive("trail dist", self.dist)

    @property
    def level(self) -> float:
        """`peak·(1 − pct)` or `peak − dist` (may be ≤ 0 for a huge distance: never touched).
        Short: `trough·(1 + pct)` or `trough + dist`."""
        if self.short:
            if self.pct is not None:
                return self.peak * (1.0 + self.pct)
            return self.peak + self.dist  # type: ignore[operator]
        if self.pct is not None:
            return self.peak * (1.0 - self.pct)
        return self.peak - self.dist  # type: ignore[operator]

    def raised(self, high: float) -> Trail:
        """State after the close of a session with this `high` (peak never falls)."""
        return Trail(max(self.peak, high), self.pct, self.dist) if high > self.peak else self

    def extended(self, high: float, low: float) -> Trail:
        """State after the close of a session with this bar: long → `raised(high)`; short →
        the trough takes `low` (never rises)."""
        if not self.short:
            return self.raised(high)
        return Trail(low, self.pct, self.dist, True) if low < self.peak else self

    def rescaled(self, ratio: float) -> Trail:
        r = _positive("ratio", ratio)
        if self.short:
            dist = None if self.dist is None else self.dist / r
            return Trail(self.peak / r, self.pct, dist, True)
        return Trail(self.peak / r, self.pct, None if self.dist is None else self.dist / r)


def effective_stop(stop: float | None, trail: Trail | None) -> tuple[float | None, bool]:
    """`max(stop, trail level)` (long) and whether the trailing level is the binding one
    (strictly above the fixed stop, or no fixed stop). A level ≤ 0 counts as no level."""
    t = trail.level if trail is not None else None
    if t is not None and t <= 0:
        t = None
    if t is None:
        return stop, False
    if stop is None or t > stop:
        return t, True
    return stop, False


def effective_stop_short(stop: float | None, trail: Trail | None) -> tuple[float | None, bool]:
    """Short mirror of `effective_stop`: `min(stop, trail level)` and whether the trailing
    level binds (strictly below the fixed stop, or no fixed stop)."""
    t = trail.level if trail is not None else None
    if t is None:
        return stop, False
    if stop is None or t < stop:
        return t, True
    return stop, False


def evaluate_exit_bar_trailing(
    o: float,
    h: float,
    low: float,
    stop: float | None,
    target: float | None,
    trail: Trail | None,
    is_entry_session: bool,
    *,
    short: bool = False,
) -> ExitHit | None:
    """`evaluate_exit_bar` with the effective stop `max(stop, trail level)` (M2 §9.2): same
    order and gap / same-bar rules; reason `trailing` / `trailing_gap` when the trailing level
    is the binding one. With `trail=None` this is exactly `evaluate_exit_bar`. `short=True`:
    `evaluate_exit_bar_short` with `min(stop, trail level)`."""
    if short:
        eff, trailing = effective_stop_short(stop, trail)
        hit = evaluate_exit_bar_short(o, h, low, eff, target, is_entry_session)
    else:
        eff, trailing = effective_stop(stop, trail)
        hit = evaluate_exit_bar(o, h, low, eff, target, is_entry_session)
    if hit is not None and trailing and hit.reason in ("stop", "stop_gap"):
        return ExitHit("trailing" if hit.reason == "stop" else "trailing_gap", hit.price)
    return hit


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


def evaluate_exit_bar_short(
    o: float,
    h: float,
    low: float,
    stop: float | None,
    target: float | None,
    is_entry_session: bool,
) -> ExitHit | None:
    """Short mirror of `evaluate_exit_bar` (M2 §9.4); first match wins:

    1. `open ≥ stop`, not entry session   → `stop_gap` at open
    2. `open ≤ target`, not entry session → `target_gap` at open
    3. `high ≥ stop`  → `stop` at stop (also when `low ≤ target` in the same bar: the
       adverse side is assumed to have printed first)
    4. `low ≤ target` → `target` at target
    """
    for name, x in (("open", o), ("high", h), ("low", low)):
        _positive(name, x)
    if stop is not None and target is not None and not target < stop:
        raise ValueError(f"short target must be < stop, got stop={stop}, target={target}")

    if not is_entry_session:
        if stop is not None and o >= stop:
            return ExitHit("stop_gap", o)
        if target is not None and o <= target:
            return ExitHit("target_gap", o)
    if stop is not None and h >= stop:
        return ExitHit("stop", stop)
    if target is not None and low <= target:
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
    *,
    shares_wanted: int | None = None,
) -> tuple[int, tuple[SizeEvent, ...]]:
    """Shares to buy at `fill_price` (post-cost raw price) and the sizing events (§8.3).

    1. `shares = floor(target_notional / fill_price)`
    2. volume cap `shares ≤ floor(max_participation · adv_sh_raw)` → `volume_capped`
       (unknown / non-positive ADV → cap 0, conservative)
    3. cash cap: largest `shares` with `shares·fill_price + commission_fn(shares, notional)
       ≤ cash` → `cash_limited`. `commission_fn(shares, notional) -> dollars` must be
       non-decreasing in shares (true for `costs.commission`).
    4. `shares < 1` → 0 with `too_small`.
    Events appear in that order; excess is never filled later. `shares_wanted` (risk sizing,
    M2 §9.2) replaces step 1 by an explicit share count; `target_notional` is then ignored.
    """
    price = _positive("fill_price", fill_price)
    events: list[SizeEvent] = []
    if shares_wanted is not None:
        if shares_wanted < 1:
            return 0, ("too_small",)
        shares = int(shares_wanted)
    elif not _known(target_notional) or target_notional <= 0:
        return 0, ("too_small",)
    else:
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


# --------------------------------------------------------------------------- resizes (M7 §5.3)


def resize_shares(delta_value: float, price: float, shares_held: float) -> int:
    """Whole-share size of a resize order: `Δvalue / price` rounded toward zero (`Δvalue > 0`
    = more exposure on the position's side, `price` = raw close of the decision session).

    A reduction is clamped so it never closes the position (`|n| < |shares_held|`; a full
    close is an exit), so a resize can never flip or close. 0 = no order."""
    p = _positive("price", price)
    if not math.isfinite(delta_value):
        raise ValueError(f"delta_value must be finite, got {delta_value!r}")
    return clamp_reduction(int(delta_value / p), shares_held)


def clamp_reduction(n: int, shares_held: float) -> int:
    """`n` (exposure shares, < 0 = reduction) limited so at least a fraction of a share stays."""
    held = abs(shares_held)
    if n < 0 and -n >= held:
        return -max(0, math.ceil(held) - 1)
    return n


def resize_fill_shares(
    n: int,
    *,
    increase: bool,
    adv_sh_raw: float | None,
    participation: float,
    fill_price: float,
    cash: float | None,
    commission_fn: Callable[[int, float], float],
) -> tuple[int, tuple[str, ...]]:
    """Shares a resize of `n ≥ 0` exposure shares actually trades (M7 §5.3).

    Reductions are not capped (like exits). Increases are capped at
    `floor(participation · adv_sh_raw)` (unknown / non-positive ADV → 0, as for entries;
    event `resize_capped`) and, when `cash` is given (a long buy), at the largest count with
    `n·fill + commission ≤ cash` (`cash_limited`). The excess is never filled later."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if not increase or n == 0:
        return n, ()
    events: list[str] = []
    cap = 0
    if _known(adv_sh_raw) and adv_sh_raw > 0:  # type: ignore[operator]
        cap = math.floor(participation * adv_sh_raw)  # type: ignore[operator]
    if n > cap:
        n = cap
        events.append("resize_capped")
    if cash is not None and n > 0:
        price = _positive("fill_price", fill_price)

        def affordable(k: int) -> bool:
            return k * price + commission_fn(k, k * price) <= cash

        if not affordable(n):
            lo, hi = 0, n
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if affordable(mid):
                    lo = mid
                else:
                    hi = mid
            n = lo
            events.append("cash_limited")
    return n, tuple(events)
