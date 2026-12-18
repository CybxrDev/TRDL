"""Intraday fill functions on one sid's regular minutes (M5 spec §6.1, §6.2).

Invariants:
- Pure: no I/O, no state, deterministic. Input `minutes` is one sid's regular-session frame of
  one session (`trdl.minute.read.OUT_COLUMNS` shape; only `minute_idx, open, high, low,
  volume` are used), in RAW price units. Levels must already be split-rescaled to that
  session's raw basis (D-019b) by the caller.
- No lookahead: only the minutes of the session being processed are seen; on the entry
  session the exit walk starts after the opening fill window (`minute_idx ≥ K`), so an entry
  and an exit never use the same price.
- Returned prices are pre-cost references; the caller applies M1 costs (`costs.fill_price`)
  and, for stop exits, `stop_extra_bps` on top.
- Thin or missing minutes never produce a minute-based decision: `Fallback` tells the caller
  to apply the daily rule (D-009) for that bar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import polars as pl

from trdl.engine.fills import ExitHit, Levels, Trail, effective_stop, effective_stop_short

OpenRef = Literal["worse_of", "vwap", "first_open"]
OrderSide = Literal["buy", "sell"]
PosSide = Literal["long", "short"]
FallbackReason = Literal["no_open_minutes", "thin", "missing"]
LATEST_OPEN_IDX = 30  # 10:00 ET: last minute accepted as a late first open (§6.1)


@dataclass(frozen=True)
class MinuteFillConfig:
    """P-M5-2 defaults. `stop_extra_slippage_bps=None` ⇒ the tier half-spread again."""

    open_window_min: int = 5
    open_ref: OpenRef = "worse_of"
    open_participation: float = 0.10
    min_minutes: int = 30
    stop_extra_slippage_bps: float | None = None

    def __post_init__(self) -> None:
        if self.open_window_min < 1:
            raise ValueError("open_window_min must be >= 1")
        if self.open_ref not in ("worse_of", "vwap", "first_open"):
            raise ValueError(f"unknown open_ref {self.open_ref!r}")
        if not 0 < self.open_participation <= 1:
            raise ValueError("open_participation must be in (0, 1]")
        if self.min_minutes < 1:
            raise ValueError("min_minutes must be >= 1")


@dataclass(frozen=True)
class Fallback:
    """Use the daily rule for this bar; `reason` goes into `minute_fallback(reason=...)`."""

    reason: FallbackReason


def _sorted(minutes: pl.DataFrame | None) -> pl.DataFrame | None:
    if minutes is None or minutes.height == 0:
        return None
    return minutes.sort("minute_idx")


def open_fill(
    minutes: pl.DataFrame | None,
    side: OrderSide,
    shares_wanted: int,
    cfg: MinuteFillConfig,
) -> tuple[float | None, int, FallbackReason | None]:
    """Opening reference price and participation-capped shares (§6.1).

    Window = minutes with `minute_idx < K`. `first_open` = open of the first minute in it;
    `vwap_K` = Σ((o+h+l+c)/4 · v) / Σ v (plain mean of typical prices if Σ v = 0). Reference:
    buy `max(first_open, vwap_K)`, sell `min` (`worse_of`), or one of them. Shares are capped
    at `floor(open_participation · Σ v)` (the ADV cap is the caller's, D-010). No minute in
    the window ⇒ the first minute with `minute_idx ≤ 30` (10:00) alone is the window; none ⇒
    `(None, 0, "no_open_minutes")`: the caller uses the daily rule."""
    if side not in ("buy", "sell"):
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
    if shares_wanted < 0:
        raise ValueError("shares_wanted must be >= 0")
    m = _sorted(minutes)
    if m is None:
        return None, 0, "no_open_minutes"
    win = m.filter(pl.col("minute_idx") < cfg.open_window_min)
    if win.height == 0:
        win = m.filter(pl.col("minute_idx") <= LATEST_OPEN_IDX).head(1)
        if win.height == 0:
            return None, 0, "no_open_minutes"
    first_open = float(win["open"][0])
    typ = (win["open"] + win["high"] + win["low"] + win["close"]) / 4.0
    vol = win["volume"].fill_null(0.0)
    vsum = float(vol.sum())
    vwap = float((typ * vol).sum()) / vsum if vsum > 0 else float(typ.mean())  # type: ignore[arg-type]
    if cfg.open_ref == "first_open":
        ref = first_open
    elif cfg.open_ref == "vwap":
        ref = vwap
    else:
        ref = max(first_open, vwap) if side == "buy" else min(first_open, vwap)
    cap = math.floor(cfg.open_participation * vsum + 1e-9)
    return ref, min(int(shares_wanted), max(cap, 0)), None


def tick_size(price: float) -> float:
    """Minimum trade-through increment: 0.01 at ≥ $1, else 0.0001."""
    return 0.01 if price >= 1.0 else 0.0001


def resolve_exit(
    minutes: pl.DataFrame | None,
    levels: Levels,
    side: PosSide,
    entry_day: bool,
    cfg: MinuteFillConfig,
    *,
    trail: Trail | None = None,
) -> ExitHit | Fallback | None:
    """Walk the session's minutes in time order and return the first stop/target (§6.2).

    Long, per minute (o, h, l), effective stop S (= max(stop, trailing level)), target T:
    `o ≤ S` ⇒ stop at o; `o ≥ T` ⇒ target at o; `l ≤ S` ⇒ stop at S (also when the target is
    reached in the same minute); `h ≥ T + tick` ⇒ target at T; else continue. Short mirrored.
    Reasons are those of `fills.ExitHit` (`trailing`/`trailing_gap` when the trailing level
    binds). Fewer than `min_minutes` regular minutes ⇒ `Fallback("thin")`; none ⇒
    `Fallback("missing")`. On `entry_day` minutes with `minute_idx < K` are skipped."""
    if side not in ("long", "short"):
        raise ValueError(f"side must be 'long' or 'short', got {side!r}")
    m = _sorted(minutes)
    if m is None:
        return Fallback("missing")
    if m.height < cfg.min_minutes:
        return Fallback("thin")
    short = side == "short"
    if short:
        stop, trailing = effective_stop_short(levels.stop, trail)
    else:
        stop, trailing = effective_stop(levels.stop, trail)
    target = levels.target
    if stop is None and target is None:
        return None
    if entry_day:
        m = m.filter(pl.col("minute_idx") >= cfg.open_window_min)
    stop_r = "trailing" if trailing else "stop"
    gap_r = "trailing_gap" if trailing else "stop_gap"
    tick = tick_size(target) if target is not None else 0.0
    for o, h, lo in m.select("open", "high", "low").iter_rows():
        if not short:
            if stop is not None and o <= stop:
                return ExitHit(gap_r, o)  # type: ignore[arg-type]
            if target is not None and o >= target:
                return ExitHit("target_gap", o)
            if stop is not None and lo <= stop:
                return ExitHit(stop_r, stop)  # type: ignore[arg-type]
            if target is not None and h >= target + tick - 1e-12:
                return ExitHit("target", target)
        else:
            if stop is not None and o >= stop:
                return ExitHit(gap_r, o)  # type: ignore[arg-type]
            if target is not None and o <= target:
                return ExitHit("target_gap", o)
            if stop is not None and h >= stop:
                return ExitHit(stop_r, stop)  # type: ignore[arg-type]
            if target is not None and lo <= target - tick + 1e-12:
                return ExitHit("target", target)
    return None


def stop_extra_bps(hit: ExitHit, half_spread_bps: float, cfg: MinuteFillConfig) -> float:
    """Extra slippage (bps) on top of M1 costs for a minute-path exit: stop-type exits pay
    `stop_extra_slippage_bps` (default: the tier half-spread again); targets pay nothing."""
    if hit.reason in ("stop", "stop_gap", "trailing", "trailing_gap"):
        x = cfg.stop_extra_slippage_bps
        return float(half_spread_bps if x is None else x)
    return 0.0
