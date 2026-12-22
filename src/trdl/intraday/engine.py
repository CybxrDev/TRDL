"""One scheduled book per day. Orders are ranked before any fill data is consulted."""

from __future__ import annotations

import datetime as dt
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import polars as pl

from trdl.config import EngineConfig
from trdl.engine.costs import commission, cost_bps, fill_price
from trdl.engine.engine import shortable
from trdl.eval import metrics
from trdl.eval.stats import make_rng
from trdl.intraday.signals import MODEL_INPUTS, Rule, clock

CFG = EngineConfig()
# D-095, in-play rules only: bps per side that replace a tier's half-spread + slippage, as
# (timed orders and targets, stops and halts). Measured by scripts/measure_fills.py.
INPLAY_COSTS = {"T1": (2.0, 13.0), "T2": (6.0, 17.0), "T3": (10.0, 30.0)}


class UnresolvedExit(ValueError):
    """No bar allows the submitted exit to complete by the session close."""


def ridge(frame: pl.DataFrame) -> pl.DataFrame:
    """Expanding fit per calendar year. Labels and scaling use completed prior years only."""
    x = frame.select(MODEL_INPUTS).to_numpy()
    year = frame["session"].dt.year().to_numpy()
    label = frame["exit_open"].to_numpy() / frame["entry_open"].to_numpy() - 1
    valid = np.isfinite(x).all(axis=1)
    predictions = np.full(len(year), np.nan)
    for y in np.unique(year):
        train = (year < y) & valid & np.isfinite(label)
        test = (year == y) & valid
        if not test.any() or frame["session"].filter(pl.Series(train)).n_unique() < 200:
            continue
        historical = x[train]
        mu = historical.mean(axis=0)
        sigma = historical.std(axis=0)
        sigma[sigma < 1e-10] = 1
        z = np.clip((historical - mu) / sigma, -5, 5)
        target = np.clip(label[train], -0.1, 0.1)
        coef = np.linalg.solve(
            z.T @ z + 0.1 * len(z) * np.eye(z.shape[1]), z.T @ (target - target.mean())
        )
        predictions[test] = target.mean() + np.clip((x[test] - mu) / sigma, -5, 5) @ coef
    return frame.with_columns(pl.Series("ridge", predictions, nan_to_null=True))


def select(frame: pl.DataFrame, rule: Rule) -> pl.DataFrame:
    """Only the whitelisted, completed features can participate in ranking or filtering."""
    criteria = [pl.col(rule.rank).is_finite()]
    if rule.direction == "short":
        criteria.append(pl.col("price") >= CFG.short_min_price)
    for key, lower in rule.minimum.items():
        criteria.extend([pl.col(key).is_finite(), pl.col(key) >= lower])
    for key, upper in rule.maximum.items():
        criteria.extend([pl.col(key).is_finite(), pl.col(key) <= upper])
    return (
        frame.filter(*criteria)
        .sort(["session", rule.rank, "sid"], descending=[False, rule.order == "desc", False])
        .filter(pl.int_range(pl.len()).over("session") < rule.positions)
    )


@dataclass(frozen=True)
class Session:
    day: dt.date
    pool: list[dict]
    orders: list[dict]


def market(frame: pl.DataFrame, days: list[dt.date], rule: Rule) -> list[Session]:
    if rule.rank == "ridge":
        frame = ridge(frame)
    if rule.direction == "short":
        frame = frame.filter(pl.col("price") >= CFG.short_min_price)
    frame = frame.sort("session", "sid").with_row_index("_row")
    chosen = select(frame, rule)
    pools = defaultdict(list)
    orders = defaultdict(list)
    if "exit_reason" not in frame.columns:
        frame = frame.with_columns(exit_reason=pl.lit("time"))
    keys = (
        "session",
        "ticker",
        "sid",
        "price",
        "mdv",
        "adv",
        "entry_open",
        "entry_typical",
        "entry_volume",
        "entry_minute",
        "exit_open",
        "exit_typical",
        "exit_volume",
        "exit_minute",
        "exit_reason",
    )
    rows = frame.select(*keys, score=pl.col(rule.rank)).to_dicts()
    for r in rows:
        pools[r["session"]].append(r)
    for i in chosen["_row"]:
        r = rows[i]
        orders[r["session"]].append(r)
    return [Session(d, pools[d], orders[d]) for d in days]


@dataclass
class Result:
    trades: list[dict]
    equity: pl.DataFrame
    missed: int

    def stats(self) -> dict:
        eq = self.equity["equity"].to_list()
        returns = self.equity["ret"].to_list()
        return dict(
            n_trades=len(self.trades),
            missed_entries=self.missed,
            sharpe_daily_ann=metrics.sharpe(returns),
            cagr=metrics.cagr(eq, CFG.initial_cash),
            max_drawdown=metrics.drawdown(eq, CFG.initial_cash)[0],
            total_return=metrics.total_return(eq, CFG.initial_cash),
            gross_pnl=sum(t["gross_pnl"] for t in self.trades),
            net_pnl=eq[-1] - CFG.initial_cash,
            stop_exits=sum(t["exit_reason"] == "stop" for t in self.trades),
            halt_exits=sum(t["exit_reason"] == "halt" for t in self.trades),
            delayed_exits=sum(t["delayed"] for t in self.trades),
            high_exit_participation=sum(
                t["exit_participation"] > CFG.max_participation for t in self.trades
            ),
        )


def _trade(row: dict, rule: Rule, budget: float, multiplier: int) -> dict | None:
    if row["entry_open"] is None:
        return None
    short = rule.direction == "short"
    rate = 0.0
    if short:
        rate, _ = shortable(row["price"], row["mdv"], CFG)
        if rate is None:
            return None
    # Submit at most budget/signal-price shares. Minute volume caps the actual fill.
    n = math.floor(
        min(
            budget / row["price"],
            CFG.max_participation * row["adv"],
            CFG.max_participation * row["entry_volume"],
        )
    )
    if n <= 0:
        return None
    if row["exit_open"] is None:
        raise UnresolvedExit(f"no liquid exit before close for {row['sid']} on {row['session']}")
    timed = row["exit_reason"] == "time"
    ordered = (
        rule.leave <= row["exit_minute"] if timed else rule.enter <= row["exit_minute"] < rule.leave
    )
    if not (rule.enter == row["entry_minute"] < rule.leave and ordered):
        raise ValueError("invalid order of execution minutes")

    def fill(phase: str, buy: bool, qty: int) -> tuple[float, float, float]:
        ref = (max if buy else min)(row[phase + "_open"], row[phase + "_typical"])
        cost = cost_bps(ref, row["mdv"], qty, row["adv"], CFG)
        bps = cost.total
        if rule.universe == "inplay" and cost.tier in INPLAY_COSTS:
            forced = phase == "exit" and row["exit_reason"] in ("stop", "halt")
            half_tick = CFG.half_tick_usd / ref * 1e4
            bps = max(INPLAY_COSTS[cost.tier][forced], half_tick) + cost.impact
        bps *= multiplier
        side = "buy" if buy else "sell"
        price = fill_price(ref, side, bps)
        return ref, price, commission(qty, qty * price, side, CFG).total * multiplier

    ref_in, entry, entry_fee = fill("entry", not short, n)
    if n * entry + entry_fee > budget:
        n = max(0, math.floor((budget - entry_fee) / entry))
        if not n:
            return None
        ref_in, entry, entry_fee = fill("entry", not short, n)
    ref_out, exit_price, exit_fee = fill("exit", short, n)
    # A full day of assumed borrow on every short, even if closed minutes later.
    borrow = n * entry * rate * multiplier / 252
    sign = -1 if short else 1
    net = sign * n * (exit_price - entry) - entry_fee - exit_fee - borrow
    return dict(
        sid=row["sid"],
        ticker_entry=row["ticker"],
        ticker_exit=row["ticker"],
        side=rule.direction,
        signal_session=row["session"],
        signal_time=rule.signal,
        signal_price=row["price"],
        score=row["score"],
        entry_session=row["session"],
        entry_time=clock(rule.enter),
        entry_ref_raw=ref_in,
        entry_fill=entry,
        shares_entry=n,
        entry_commission=entry_fee,
        exit_session=row["session"],
        exit_time=clock(row["exit_minute"]),
        delayed=row["exit_minute"] > rule.leave,
        exit_reason=row["exit_reason"],
        exit_ref_raw=ref_out,
        exit_fill=exit_price,
        exit_commission_and_fees=exit_fee,
        borrow_fee_cash=borrow,
        entry_participation=n / row["entry_volume"],
        exit_participation=n / row["exit_volume"],
        gross_pnl=sign * n * (ref_out - ref_in),
        net_pnl=net,
        shares_exit=n,
        holding_minutes=row["exit_minute"] - rule.enter,
        net_return_pct=100 * net / (n * entry),
    )


def simulate(
    tape: list[Session], rule: Rule, *, multiplier: int = 1, seed: int | None = None
) -> Result:
    rng = make_rng(seed) if seed is not None else None
    capital = CFG.initial_cash
    trades = []
    missed = 0
    equity = []
    for session in tape:
        before = capital
        picks = session.orders
        if rng is not None:
            picks = [
                session.pool[i] for i in rng.choice(len(session.pool), len(picks), replace=False)
            ]
        for row in picks:
            trade = _trade(row, rule, rule.fraction * before, multiplier)
            if trade is None:
                missed += 1
            else:
                capital += trade["net_pnl"]
                trades.append(dict(trade_id=len(trades) + 1, **trade))
        if not math.isfinite(capital) or capital <= 0:
            raise ValueError(f"nonpositive or invalid equity at {session.day}")
        equity.append((session.day, capital, 0.0, capital, 0, capital / before - 1))
    curve = pl.DataFrame(
        equity,
        orient="row",
        schema=["session", "cash", "positions_value", "equity", "n_positions", "ret"],
    )
    return Result(trades, curve, missed)
