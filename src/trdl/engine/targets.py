"""Target-book maths (spec M7 §5.2, §3.2, §6.2, §2.2): pure functions, no engine state.

Turns the ranked candidates of one leg at the close of a rebalance session t into target
fractions of equity. Every input is a value already known at the close of t (ranks, weights,
equity, position values); nothing here reads bars, so there is no lookahead surface. Prices
are irrelevant here: callers pass values (raw-price notional) and get fractions/values back.

Determinism: every loop walks sids in sorted order (or the caller's rank order, which is
itself deterministic) and every sum is `math.fsum`, so a permutation of the inputs gives
bit-identical outputs.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence

from trdl.strategies.panel import Direction

SECTOR_LIMITED = "sector_limited"


def select_with_groups(
    ranked: Sequence[str],
    held: Iterable[str],
    n_slots: int,
    groups: Mapping[str, Hashable | None],
    max_per_group: int | None,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Pick up to `n_slots` new entries from `ranked` (best first) under a per-group cap.

    `held` are the continuing holdings of this leg (held + pending entries that survive
    `hold_rank`); they count toward their group first and are never re-chosen. A candidate
    whose group already holds `max_per_group` names is skipped (event `sector_limited`) and the
    walk continues, so lower-ranked names from other groups fill the slots. A null (or missing)
    group is its own singleton and never limits. `max_per_group=None` means no cap.

    `groups` must give the group frozen at entry for held sids and the group at t for
    candidates. Returns `(chosen in rank order, [(sid, "sector_limited"), ...])`.
    """
    if n_slots < 0:
        raise ValueError(f"n_slots must be >= 0, got {n_slots}")
    if max_per_group is not None and max_per_group < 1:
        raise ValueError(f"max_per_group must be >= 1, got {max_per_group}")
    held_set = set(held)
    counts: dict[Hashable, int] = {}
    for sid in sorted(held_set):
        g = groups.get(sid)
        if g is not None:
            counts[g] = counts.get(g, 0) + 1
    chosen: list[str] = []
    skipped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for sid in ranked:
        if len(chosen) >= n_slots:
            break
        if sid in held_set or sid in seen:
            continue
        seen.add(sid)
        g = groups.get(sid)
        if g is not None and max_per_group is not None:
            if counts.get(g, 0) >= max_per_group:
                skipped.append((sid, SECTOR_LIMITED))
                continue
            counts[g] = counts.get(g, 0) + 1
        chosen.append(sid)
    return chosen, skipped


def leg_budgets(
    direction: Direction, max_gross: float | None, net_target: float = 0.0
) -> tuple[float, float]:
    """Leg budgets `(long_B, short_B)` as fractions of equity (spec M7 §3.2).

    Single-sided: the whole `max_gross` goes to that leg (`None` → 1.0, fully invested).
    long_short: `((G+N)/2, (G−N)/2)` with `None` → G = 2.0 (P-M7-3); requires |N| < G.
    """
    if direction in ("long", "short"):
        if net_target != 0.0:
            raise ValueError("net_target is legal only with direction long_short")
        g = 1.0 if max_gross is None else max_gross
        _check_pos("max_gross", g)
        return (g, 0.0) if direction == "long" else (0.0, g)
    if direction != "long_short":
        raise ValueError(f"direction must be long|short|long_short, got {direction!r}")
    g = 2.0 if max_gross is None else max_gross
    _check_pos("max_gross", g)
    if not math.isfinite(net_target) or abs(net_target) >= g:
        raise ValueError(f"|net_target| must be < max_gross ({g}), got {net_target}")
    return (g + net_target) / 2.0, (g - net_target) / 2.0


def target_fractions(
    sids: Iterable[str],
    weights: Mapping[str, float] | None,
    budget: float,
    max_position: float | None,
    scale: float = 1.0,
) -> tuple[dict[str, float], float]:
    """Target fraction of equity per sid of one leg, plus the unallocated fraction.

    `f_i = scale · budget · w_i / Σw` (`weights=None` → equal weights), then water-filling:
    names above `max_position` are clamped to it and the excess is redistributed pro-rata
    (by weight) over the uncapped names, repeated until none exceeds the cap (≤ |S| rounds).
    If every name is capped, the leftover is returned as `unallocated` (event
    `budget_unallocated`). Invariants: Σf + unallocated = scale·budget, every f ≤ max_position.
    Weights must be finite and > 0 — callers drop null/≤0 weights (`size_unavailable`) first.
    """
    order = sorted(set(sids))
    _check_nonneg("budget", budget)
    _check_nonneg("scale", scale)
    if max_position is not None:
        _check_pos("max_position", max_position)
    total = scale * budget
    if not order:
        return {}, total
    w: dict[str, float] = {}
    for sid in order:
        v = 1.0 if weights is None else weights.get(sid)
        if not (isinstance(v, int | float) and math.isfinite(v) and v > 0):
            raise ValueError(f"weight for {sid!r} must be finite and > 0, got {v!r}")
        w[sid] = float(v)

    out: dict[str, float] = {}
    free = list(order)
    remaining = total
    while free:
        wsum = math.fsum(w[s] for s in free)
        trial = {s: remaining * w[s] / wsum for s in free}
        if max_position is None:
            out.update(trial)
            break
        cap = max_position
        over = {s for s in free if trial[s] > cap}
        if not over:
            out.update(trial)
            break
        for s in sorted(over):
            out[s] = cap
        free = [s for s in free if s not in over]
        remaining = total - math.fsum(out.values())
    allocated = math.fsum(out.values())
    unallocated = max(0.0, total - allocated)
    return {s: out[s] for s in order}, unallocated


def resize_orders(
    targets: Mapping[str, float],
    values: Mapping[str, float],
    equity: float,
    band: float,
) -> list[tuple[str, float]]:
    """Re-weighting orders for continuing positions (spec M7 §5.3), as `(sid, Δvalue)`.

    Only sids present in both `targets` (fraction of equity) and `values` (current position
    value magnitude, ≥ 0, at the close of t) are considered: new entries and exits are not
    resizes. `Δ = f·equity − value`; an order is emitted only when |Δ| ≥ band·f·equity
    (exactly at the band → resize) and Δ ≠ 0. Positive Δ increases exposure on that leg (for a
    short leg: more shares short). Reductions (Δ < 0) come first, then increases, each by sid.
    The caller converts Δ to whole shares (round toward zero), so a resize never flips/closes.
    """
    _check_nonneg("equity", equity)
    if not (math.isfinite(band) and 0.0 <= band < 1.0):
        raise ValueError(f"band must be in [0, 1), got {band}")
    reductions: list[tuple[str, float]] = []
    increases: list[tuple[str, float]] = []
    for sid in sorted(set(targets) & set(values)):
        f = targets[sid]
        _check_nonneg(f"target for {sid!r}", f)
        _check_nonneg(f"value for {sid!r}", values[sid])
        target_value = f * equity
        delta = target_value - values[sid]
        if delta == 0.0 or abs(delta) < band * target_value:
            continue
        (reductions if delta < 0 else increases).append((sid, delta))
    return reductions + increases


def _check_pos(name: str, v: float) -> None:
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be finite and > 0, got {v}")


def _check_nonneg(name: str, v: float) -> None:
    if not (math.isfinite(v) and v >= 0):
        raise ValueError(f"{name} must be finite and >= 0, got {v}")
