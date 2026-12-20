"""M1 run summary metrics (spec §12) from a finished `SimState`.

Invariants:
- Pure: depends only on the trades, equity rows, events and counters of the state and on
  `EngineConfig` (to split commission from sell fees). No I/O, no clocks.
- Canonical-JSON safe: every value is a str/int/float/bool/None or a dict of them; undefined
  values (no trades, zero variance, …) are `None`, never NaN/inf.
- `equity` rows are marks at raw closes BEFORE the end-of-period liquidation; `final_cash`
  (after liquidation) is what `total_return` uses, so `final_cash − initial_cash = Σ net_pnl`.
  `total_return_mtm` is the last mark-to-market equity.
- D-044: `suspect_corporate_action` reports the trades held across a missed-split candidate
  and the trade-level metrics WITH and WITHOUT them (`total_return` without them is
  `Σ net_pnl / initial_cash` of the remaining trades, a non-compounded approximation: the
  equity curve cannot be replayed without those trades).
- long_short books (M7 §3.2): a `long_short` block with `long_leg` / `short_leg` attribution
  (per-trade P&L summed by leg — the two legs sum to the book's `net_pnl` — and the per-session
  leg value as a fraction of equity), average gross/net exposure, total borrow paid and
  `min_cash` (negative cash is allowed there, P-M7-3). Absent for single-sided runs.
- hedged runs (M7 §4.2): a `hedge` block with the hedge's P&L, costs, borrow and dividends,
  and the hedged book (trial result) beside the unhedged attribution (equity − cumulative
  hedge P&L), labelled "attribution, not a separate run". `final_cash − initial_cash` is then
  `Σ net_pnl + hedge pnl_usd` (hedge trades are not in the trade list).
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from trdl.config import EngineConfig
from trdl.engine import costs
from trdl.engine.portfolio import TradeRecord
from trdl.eval import metrics as em

if TYPE_CHECKING:
    from trdl.engine.engine import SimState

ENGINE_EVENTS = (
    "volume_capped",
    "cash_limited",
    "too_small",
    "unfilled_no_bar",
    "skipped_already_held",
    "rename_continuation",
    "suspect_corporate_action",
    "gross_limited",
    "rebalance_out",
)
SHORT_EVENTS = ("not_shortable", "margin_call", "negative_cash")
"""Events, reported (under `short`) only for runs with short trades or these events."""


def _f(x: float | None) -> float | None:
    return x if x is not None and math.isfinite(x) else None


def _trade_stats(trades: Sequence[TradeRecord], init: float) -> dict[str, Any]:
    n = len(trades)
    rets = sorted(t.net_return_pct for t in trades)
    pnl = math.fsum(t.net_pnl for t in trades)
    return {
        "n_trades": n,
        "win_rate": sum(1 for t in trades if t.net_pnl > 0) / n if n else None,
        "mean_net_return_pct": sum(rets) / n if n else None,
        "median_net_return_pct": statistics.median(rets) if n else None,
        "net_pnl": pnl,
        "total_return_simple": pnl / init if init > 0 else None,
    }


def _leg(trades: Sequence[TradeRecord], values: Sequence[float], eq: Sequence[float]) -> dict:
    """Attribution of one leg of a long_short book."""
    n = len(trades)
    return {
        "n_trades": n,
        "win_rate": sum(1 for t in trades if t.net_pnl > 0) / n if n else None,
        "net_pnl": math.fsum(t.net_pnl for t in trades),
        "gross_pnl": math.fsum(t.gross_pnl for t in trades),
        "dividends_cash": math.fsum(t.dividends_cash for t in trades),
        "borrow_fees_usd": math.fsum(t.borrow_fee_cash for t in trades),
        "avg_exposure": _f(em.exposure(list(values), list(eq))) if eq else None,
    }


def long_short_metrics(state: SimState) -> dict[str, Any]:
    """M7 §3.2 report block of a long_short book (see module docstring)."""
    rows = state.equity
    eq = [r.equity for r in rows]
    trades = state.trades
    longs = [t for t in trades if t.side != "short"]
    shorts = [t for t in trades if t.side == "short"]
    lv = [r.long_value or 0.0 for r in rows]
    sv = [r.short_value or 0.0 for r in rows]
    gross = [r.gross_value if r.gross_value is not None else r.positions_value for r in rows]
    net = [r.net_value if r.net_value is not None else r.positions_value for r in rows]
    return {
        "long_leg": _leg(longs, lv, eq),
        "short_leg": _leg(shorts, sv, eq),
        "avg_gross_exposure": _f(em.exposure(gross, eq)) if eq else None,
        "avg_net_exposure": _f(em.exposure(net, eq)) if eq else None,
        "borrow_fees_usd": math.fsum(t.borrow_fee_cash for t in shorts),
        "min_cash": state.portfolio.min_cash,
        "side_conflict": state.counters.get("side_conflict", 0),
    }


HEDGE_EVENTS = ("hedge_no_bar", "hedge_capped", "hedge_cash_limited", "hedge_not_shortable",
                "hedge_instrument_excluded")  # fmt: skip
ATTRIBUTION_LABEL = "attribution, not a separate run"


def hedge_metrics(state: SimState, init: float) -> dict[str, Any]:
    """M7 §4.2 report block of a hedged run: the hedged book (the trial's result) next to the
    unhedged attribution `equity − hedge_pnl_cum` (hedge P&L incl. its costs, borrow and
    dividends), labelled "attribution, not a separate run"."""
    pf = state.portfolio
    rows = state.equity
    eq = [r.equity for r in rows]
    un = [r.equity - (r.hedge_pnl_cum or 0.0) for r in rows]

    def block(series: list[float], final: float) -> dict[str, Any]:
        rets = em.daily_returns(series, init) if series else []
        mdd, _ = em.drawdown(series, init) if series else (None, 0)
        years = len(series) / em.ANN if series else 0.0
        cagr = (
            (final / init) ** (1.0 / years) - 1.0 if init > 0 and years > 0 and final > 0 else None
        )
        return {
            "final_equity": final,
            "total_return": _f(final / init - 1.0) if init > 0 else None,
            "cagr": _f(cagr),
            "max_drawdown": _f(mdd),
            "sharpe_daily_ann": _f(em.sharpe(rets)) if rets else None,
        }

    ev = Counter(e.event for e in state.events)
    fills = pf.hedge_fills
    return {
        "n_fills": len(fills),
        "pnl_usd": pf.hedge_cash,
        "costs_usd": math.fsum(f.cost for f in fills),
        "borrow_usd": pf.hedge_borrow,
        "dividends_usd": pf.hedge_dividends,
        "beta_default": state.counters.get("hedge_beta_default", 0),
        "events": {k: ev.get(k, 0) for k in HEDGE_EVENTS},
        "hedged": {"label": "trial result", **block(eq, pf.cash)},
        "unhedged_attribution": {"label": ATTRIBUTION_LABEL, **block(un, pf.cash - pf.hedge_cash)},
    }


def suspect_ca_metrics(trades: Sequence[TradeRecord], init: float) -> dict[str, Any]:
    """D-044: trade-level metrics with all trades and without `suspect_corporate_action`
    trades, plus the suspect count and P&L."""
    sus = [t for t in trades if t.suspect_corporate_action]
    clean = [t for t in trades if not t.suspect_corporate_action]
    return {
        "count": len(sus),
        "net_pnl": math.fsum(t.net_pnl for t in sus),
        "with_suspect": _trade_stats(trades, init),
        "without_suspect": _trade_stats(clean, init),
    }


def compute_metrics(
    state: SimState, cfg: EngineConfig, *, data_stats: Mapping[str, int] | None = None
) -> dict[str, Any]:
    """§12 minimal metrics. See module docstring for the conventions."""
    trades = state.trades
    rows = state.equity
    init = float(cfg.initial_cash)
    eq = [r.equity for r in rows]
    rets = em.daily_returns(eq, init) if eq else []
    mdd, mdd_sessions = em.drawdown(eq, init) if eq else (None, 0)
    final_cash = state.portfolio.cash
    years = len(eq) / em.ANN if eq else 0.0
    total = final_cash / init - 1.0 if init > 0 else None
    cagr = (
        (final_cash / init) ** (1.0 / years) - 1.0
        if init > 0 and years > 0 and final_cash > 0
        else None
    )
    # gross exposure Σ|value| (== positions_value for a long-only book, bit for bit)
    pv = [r.gross_value if r.gross_value is not None else r.positions_value for r in rows]

    net_ret = sorted(t.net_return_pct for t in trades)
    n = len(trades)
    wins = sum(1 for t in trades if t.net_pnl > 0)

    spread = {"entry": 0.0, "exit": 0.0}
    comm = {"entry": 0.0, "exit": 0.0}
    fees = 0.0
    borrow = 0.0
    for t in trades:
        spread["entry"] += t.shares_entry * (t.entry_fill - t.entry_open_raw)
        spread["exit"] += t.shares_exit * (t.exit_ref_raw - t.exit_fill)
        if t.side == "short":  # sale at entry (commission + sell fee), buy-to-cover at exit
            short_sh = -t.shares_entry
            c = costs.commission(short_sh, short_sh * t.entry_fill, "sell", cfg)
            comm["entry"] += t.entry_commission - c.sell_fee
            fees += c.sell_fee
            comm["exit"] += t.exit_commission_and_fees
            borrow += t.borrow_fee_cash
            continue
        comm["entry"] += t.entry_commission
        if t.shares_exit > 0 and t.exit_fill > 0:
            c = costs.commission(t.shares_exit, t.shares_exit * t.exit_fill, "sell", cfg)  # type: ignore[arg-type]
            comm["exit"] += c.commission
            fees += c.sell_fee

    by_reason: dict[str, dict[str, Any]] = {}
    for t in trades:
        b = by_reason.setdefault(t.exit_reason, {"count": 0, "net_pnl": 0.0})
        b["count"] += 1
        b["net_pnl"] += t.net_pnl
    forced = [t for t in trades if t.exit_reason.startswith(("delist_", "stale_"))]
    unknown = [t for t in forced if t.delist_class == "unknown"]

    ev = Counter(e.event for e in state.events)
    shorts = [t for t in trades if t.side == "short"]
    short_block: dict[str, Any] = {}
    if shorts or any(ev.get(k) for k in SHORT_EVENTS):  # absent for long-only runs
        short_block = {
            "short": {
                "n_trades": len(shorts),
                "borrow_fees_usd": borrow,
                "dividends_paid_usd": -math.fsum(t.dividends_cash for t in shorts),
                "events": {k: ev.get(k, 0) for k in SHORT_EVENTS},
                "avg_exposure_net": _f(
                    em.exposure(
                        [r.net_value if r.net_value is not None else r.positions_value
                         for r in rows],
                        eq,
                    )
                )
                if eq
                else None,
            }
        }  # fmt: skip
    costs_usd = {
        "spread_slippage_impact_entry": spread["entry"],
        "spread_slippage_impact_exit": spread["exit"],
        "commission_entry": comm["entry"],
        "commission_exit": comm["exit"],
        "sell_fees": fees,
        "total": spread["entry"] + spread["exit"] + comm["entry"] + comm["exit"] + fees,
    }
    if shorts:
        costs_usd["borrow_fees"] = borrow
        costs_usd["total"] += borrow
    return {
        "n_sessions": len(rows),
        "n_trades": n,
        "win_rate": wins / n if n else None,
        "mean_net_return_pct": sum(net_ret) / n if n else None,
        "median_net_return_pct": statistics.median(net_ret) if n else None,
        "net_pnl": math.fsum(t.net_pnl for t in trades),
        "initial_cash": init,
        "final_cash": final_cash,
        "total_return": _f(total),
        "total_return_mtm": _f(eq[-1] / init - 1.0) if eq and init > 0 else None,
        "cagr": _f(cagr),
        "max_drawdown": _f(mdd),
        "max_drawdown_sessions": mdd_sessions,
        "sharpe_daily_ann": _f(em.sharpe(rets)) if rets else None,
        "avg_exposure": _f(em.exposure(pv, eq)) if eq else None,
        "turnover_ann": _f(em.turnover_ann(trades, eq)) if eq else None,
        "costs_usd": costs_usd,
        "events": {k: ev.get(k, 0) for k in ENGINE_EVENTS},
        "signals": state.counters.get("signals", 0),
        "signals_dropped_for_slots": state.counters.get("signals_dropped_for_slots", 0),
        "pending_dropped_end_of_period": state.counters.get("pending_dropped_end_of_period", 0),
        "exits_by_reason": dict(sorted(by_reason.items())),
        "delist_stale": {
            "count": len(forced),
            "net_pnl": math.fsum(t.net_pnl for t in forced),
            "unknown_count": len(unknown),
            "unknown_net_pnl": math.fsum(t.net_pnl for t in unknown),
            # D-019d sensitivity line: unknown delistings at −100 %
            "unknown_net_pnl_full_loss": math.fsum(t.net_pnl_unknown_full_loss for t in unknown),
            "net_pnl_total_if_unknown_full_loss": math.fsum(
                t.net_pnl_unknown_full_loss for t in trades
            ),
        },
        "suspect_corporate_action": suspect_ca_metrics(trades, init),
        "universe_exclusions": dict(sorted(state.exclusions.items())),
        "data": dict(sorted((data_stats or {}).items())),
        **short_block,
        **(
            {"long_short": long_short_metrics(state)} if state.portfolio.allow_negative_cash else {}
        ),
        **(
            {"hedge": hedge_metrics(state, init)}
            if any(r.hedge_value is not None for r in rows)
            else {}
        ),
    }
