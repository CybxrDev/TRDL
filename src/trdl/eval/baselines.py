"""Baselines on the identical period, universe and costs (M3 spec §8.1).

* **SPY buy-and-hold** (`spy_buy_and_hold`, analytic): buy the benchmark (PIT ticker → sid)
  at the first session's open with the engine's entry arithmetic (cost tier from the
  liquidity known at the previous close, volume cap, cash cap; liquidity unknown there,
  e.g. at the data start ⇒ tier T1 and no impact, as §8.1 says), hold with dividends
  reinvested (`close_tr` ratios inside one chunk), sell at the last close with sell costs.
  Equity rows are marked pre-exit like the engine's (`net_final` is after exit costs).
* **EW-universe index** (`ew_index`): daily mean total return of the rule's universe members
  as of t−1 (gross, "index, gross"), plus a net line with a cost drag of 100 % monthly
  turnover = one round trip (2 sides) × the members' mean per-side tier cost (half-spread +
  slippage), charged on the first session of each month.
* **Random entries** (`random_select`, `random_timing`; K seeds, ≥ 200 for verdict use):
  picks are drawn here, run by `baseline_sim.simulate_picks` (engine rules, validated against
  `run_backtest` on a few seeds by `validate=N`). Per matched strategy trade j: signal
  session s_j, realised holding sessions h_j (→ per-row `max_hold = max(h_j − 1, 0)`, since
  a time exit signalled at the close where `held ≥ max_hold` fills at the next open, so the
  realised holding is `max_hold + 1`), fraction f_j = |entry notional| / equity(s_j).
  - `random_select`: at s_j a uniformly random universe member at s_j that the random
    portfolio does not hold or plan to hold then (shorts: also shortable). Rebalance-mode
    rules (D-079 M-4): each member keeps its random score while it stays in the pool
    (universe / candidates) and is re-drawn with probability ρ per rebalance, ρ = the
    strategy's realised turnover per rebalance (`realised_turnover`); at each rebalance the
    `top_n` lowest scores are held (exit/replace on the same schedule, sizing = the rule's
    fraction). Fresh draws at every rebalance (ρ = 1) would turn the null over far more than
    the strategy, so S5 would mostly measure turnover cost.
  - `random_timing`: the same number of trades on signal sessions drawn uniformly from the
    period's sessions with a non-empty universe (excluding the last, which cannot fill);
    WITHOUT replacement when there are enough sessions, else WITH replacement (see
   ); h_j, f_j matched by trade order.
  - Seeds: `derive_seed(strategy_hash, "start..end", kind, i)` → PCG64 (`stats.make_rng`).
    Same inputs ⇒ identical distributions.
* Report: strategy percentile among seeds `(#< + 0.5·#=)/K` for Sharpe and total return
  (a seed with an undefined Sharpe — flat equity — counts as Sharpe 0), seed quantiles
  5/25/50/75/95.

Logging (D-037): baselines are never trials. Each random kind and the SPY/EW pair get one
run-log row with `run_kind` = `baseline` (or `holdout_baseline` from the holdout flow) and the
distribution summary in `metrics_json`; validation seeds are full engine runs logged with the
same run kind.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import io
import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from trdl.config import EngineConfig
from trdl.engine import costs, fills
from trdl.engine.engine import Plan, engine_strategy, is_rebalance_session, shortable
from trdl.eval import metrics as em
from trdl.eval.baseline_sim import (
    BasePanels,
    Comparison,
    FastResult,
    Market,
    Picks,
    RandomPicksStrategy,
    RandomRankStrategy,
    SimRules,
    compare,
    compare_engine,
    engine_result,
    fast_expressible,
    load_market,
    simulate_batch,
    simulate_picks,
)
from trdl.eval.stats import derive_seed, make_rng
from trdl.hashing import canonical_json, sha256_json

RANDOM_KINDS = ("random_select", "random_timing")
MIN_SEEDS_VERDICT = 200
"""C5 needs ≥ 200 seeds per random kind; fewer is allowed for exploration (`sufficient`
False ⇒ C5 "insufficient")."""
QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
BASELINE_RUN_KINDS = frozenset({"baseline", "holdout_baseline"})
UNKNOWN_BENCH_ADV = 1e15
"""Stand-in ADV (shares) for a benchmark entry whose liquidity is unknown at the previous
close: impact = impact_coeff·sqrt(n/1e15) ≈ 0, volume cap never binds."""


# --------------------------------------------------------------------------- templates


@dataclass(frozen=True)
class TradeTemplate:
    """One filled strategy trade to match: signal session, realised holding sessions, size
    fraction of equity at the signal close, and its leg (`short`, baseline: two-sided rules
    draw each template's random sid from that leg's candidates)."""

    signal_session: dt.date
    hold: int
    frac: float
    short: bool = False

    @property
    def max_hold(self) -> int:
        return max(self.hold - 1, 0)


def trade_templates(trades: Sequence[Any], daily: pl.DataFrame) -> list[TradeTemplate]:
    """Templates of every filled strategy trade, ordered by (signal session, entry session,
    trade id). `daily`: session, equity (the run's equity rows)."""
    eq = dict(zip(daily["session"].to_list(), daily["equity"].to_list(), strict=True))
    out = []
    for t in sorted(trades, key=lambda t: (t.signal_session, t.entry_session, t.trade_id)):
        e = eq.get(t.signal_session)
        if e is None or not e > 0:
            raise ValueError(f"no positive equity at signal session {t.signal_session}")
        out.append(
            TradeTemplate(
                t.signal_session,
                int(t.holding_sessions),
                abs(t.shares_entry * t.entry_fill) / e,
                t.shares_entry < 0,
            )
        )
    return out


# --------------------------------------------------------------------------- picks


def period_key(start: dt.date, end: dt.date) -> str:
    return f"{start.isoformat()}..{end.isoformat()}"


def seed_of(strategy_hash: str, period: str, kind: str, i: int) -> int:
    """§8.1 seed: `int(sha256(f"{strategy_hash}|{period}|{kind}|{i}").hexdigest()[:16], 16)`."""
    return derive_seed(strategy_hash, period, kind, i)


class _Candidates:
    """Universe members per session (shorts: only shortable ones), memoised. `pool` (
    two-sided rules): the per-session sid sets to draw from instead of the universe (the
    rule's long candidates `c` / short candidates `c_s`)."""

    def __init__(
        self,
        m: Market,
        cfg: EngineConfig,
        short: bool,
        pool: Sequence[np.ndarray] | None = None,
    ) -> None:
        self.m, self.cfg, self.short = m, cfg, short
        self.pool = m.universe if pool is None else pool
        self._memo: dict[int, np.ndarray] = {}

    def __call__(self, i: int) -> np.ndarray:
        if not self.short:
            return self.pool[i]
        got = self._memo.get(i)
        if got is None:
            u = self.pool[i]
            rows = self.m.grid[i, u]
            ok = [
                shortable(float(self.m.close[r]), _num(self.m.mdv[r]), self.cfg)[0] is not None
                for r in rows.tolist()
            ]
            got = u[np.asarray(ok, dtype=bool)] if len(u) else u
            self._memo[i] = got
        return got


def _num(x: float) -> float | None:
    v = float(x)
    return v if math.isfinite(v) else None


def _draw_sids(
    sess: np.ndarray,
    holds: np.ndarray,
    cands: _Candidates,
    rng: np.random.Generator,
    short: np.ndarray | None = None,
    cands_short: _Candidates | None = None,
) -> np.ndarray:
    """For each (sorted) signal session, a uniformly random candidate not held/planned at
    that close: busy iff an earlier pick of this seed has planned exit fill session > s
    (planned exit fill = s_k + 1 + max(h_k, 1)); same-session picks are distinct. −1 when every
    candidate is busy. Two-sided (`short` per row): a short row draws from
    `cands_short`; busy is shared across legs (a sid is never on both legs at once)."""
    planned: dict[int, int] = {}
    out = np.full(sess.shape[0], -1, dtype=np.int32)
    sides = [False] * sess.shape[0] if short is None else short.tolist()
    for j, (s, h) in enumerate(zip(sess.tolist(), holds.tolist(), strict=True)):
        u = cands_short(s) if sides[j] and cands_short is not None else cands(s)
        n = len(u)
        if n == 0:
            continue
        k = -1
        for _ in range(64):
            c = int(u[int(rng.integers(n))])
            if planned.get(c, -1) <= s:
                k = c
                break
        if k < 0:
            free = [c for c in u.tolist() if planned.get(c, -1) <= s]
            if not free:
                continue
            k = free[int(rng.integers(len(free)))]
        out[j] = k
        planned[k] = s + 1 + max(int(h), 1)
    return out


def _picks(
    kind: str,
    index: int,
    seed: int,
    sess: np.ndarray,
    sid: np.ndarray,
    frac: np.ndarray,
    mh: np.ndarray,
    short: np.ndarray | None = None,
) -> Picks:
    keep = sid >= 0
    return Picks(
        kind,
        index,
        seed,
        sess[keep].astype(np.int32),
        sid[keep].astype(np.int32),
        frac[keep].astype(np.float64),
        mh[keep].astype(np.int32),
        None if short is None else short[keep].astype(bool),
    )


def random_select_picks(
    m: Market,
    templates: Sequence[TradeTemplate],
    cands: _Candidates,
    rng: np.random.Generator,
    *,
    index: int = 0,
    seed: int = 0,
    cands_short: _Candidates | None = None,
) -> Picks:
    """Matched signal sessions, holds and fractions; random sids (§8.1 random_select).
    `cands_short` (two-sided rules): each template keeps its leg, longs drawn from
    `cands`, shorts from `cands_short` (picks carry `Picks.short`)."""
    sidx = {d: i for i, d in enumerate(m.sessions)}
    sess = np.array([sidx[t.signal_session] for t in templates], dtype=np.int64)
    holds = np.array([t.hold for t in templates], dtype=np.int64)
    short = None
    if cands_short is not None:
        short = np.array([t.short for t in templates], dtype=bool)
    sid = _draw_sids(sess, holds, cands, rng, short, cands_short)
    return _picks(
        "random_select",
        index,
        seed,
        sess,
        sid,
        np.array([t.frac for t in templates]),
        np.array([t.max_hold for t in templates]),
        short,
    )


def random_timing_picks(
    m: Market,
    templates: Sequence[TradeTemplate],
    cands: _Candidates,
    rng: np.random.Generator,
    *,
    index: int = 0,
    seed: int = 0,
    cands_short: _Candidates | None = None,
) -> Picks:
    """Same trade count; random signal sessions (uniform over sessions with candidates, not
    the last); h_j, f_j by trade order; random sids (§8.1 random_timing). `cands_short`
    (two-sided rules): per leg — each leg's templates get sessions drawn from the
    sessions with candidates of that leg, h_j / f_j by trade order within the leg."""
    if cands_short is not None:
        return _random_timing_legs(m, templates, cands, cands_short, rng, index, seed)
    eligible = np.array([i for i in range(m.n_sessions - 1) if len(cands(i))], dtype=np.int64)
    n = len(templates)
    if n == 0 or len(eligible) == 0:
        e = np.zeros(0, dtype=np.int64)
        return _picks("random_timing", index, seed, e, e.astype(np.int32), e * 1.0, e)
    idx = rng.choice(len(eligible), size=n, replace=n > len(eligible))
    sess = np.sort(eligible[idx], kind="stable")
    holds = np.array([t.hold for t in templates], dtype=np.int64)
    sid = _draw_sids(sess, holds, cands, rng)
    return _picks(
        "random_timing",
        index,
        seed,
        sess,
        sid,
        np.array([t.frac for t in templates]),
        np.array([t.max_hold for t in templates]),
    )


def _random_timing_legs(
    m: Market,
    templates: Sequence[TradeTemplate],
    cands: _Candidates,
    cands_short: _Candidates,
    rng: np.random.Generator,
    index: int,
    seed: int,
) -> Picks:
    sess_l: list[np.ndarray] = []
    side_l: list[np.ndarray] = []
    tpl_l: list[list[TradeTemplate]] = []
    for short, cc in ((False, cands), (True, cands_short)):
        leg = [t for t in templates if t.short == short]
        eligible = np.array([i for i in range(m.n_sessions - 1) if len(cc(i))], dtype=np.int64)
        if not leg or len(eligible) == 0:
            continue
        idx = rng.choice(len(eligible), size=len(leg), replace=len(leg) > len(eligible))
        sess_l.append(np.sort(eligible[idx], kind="stable"))
        side_l.append(np.full(len(leg), short))
        tpl_l.append(leg)
    if not sess_l:
        e = np.zeros(0, dtype=np.int64)
        return _picks("random_timing", index, seed, e, e.astype(np.int32), e * 1.0, e,
                      e.astype(bool))  # fmt: skip
    sess = np.concatenate(sess_l)
    short = np.concatenate(side_l)
    tpl = [t for leg in tpl_l for t in leg]
    order = np.argsort(sess, kind="stable")  # by session; longs before shorts within one
    sess, short = sess[order], short[order]
    tpl = [tpl[k] for k in order.tolist()]
    holds = np.array([t.hold for t in tpl], dtype=np.int64)
    sid = _draw_sids(sess, holds, cands, rng, short, cands_short)
    return _picks(
        "random_timing",
        index,
        seed,
        sess,
        sid,
        np.array([t.frac for t in tpl]),
        np.array([t.max_hold for t in tpl]),
        short,
    )


def rebalance_sessions(sessions: Sequence[dt.date], prev: dt.date | None, rebalance: str) -> int:
    """Number of rebalance sessions (P-7) among `sessions[:-1]` (the last cannot fill)."""
    n = 0
    for d in sessions[:-1]:
        if is_rebalance_session(prev, d, rebalance):
            n += 1
        prev = d
    return n


def realised_turnover(
    trades: Sequence[Any], side: str, top_n: int | None, n_rebalances: int
) -> float:
    """D-079 (M-4): the strategy's realised turnover per rebalance on one leg — the share of
    the leg's `top_n` slots refilled per rebalance after the first,
    `(entries − top_n) / (top_n · (n_rebalances − 1))`, clamped to [0, 1]. Entries = round
    trips of that side (stops / universe exits included, as in the null). 1.0 (fresh draws
    every rebalance) when it cannot be measured."""
    if not top_n or n_rebalances < 2:
        return 1.0
    n = sum(1 for t in trades if getattr(t, "side", "long") == side)
    return min(1.0, max(0.0, (n - top_n) / (top_n * (n_rebalances - 1))))


def random_rebalance_picks(
    m: Market,
    rules: SimRules,
    frac: float,
    cands: _Candidates,
    rng: np.random.Generator,
    *,
    index: int = 0,
    seed: int = 0,
    turnover: float = 1.0,
) -> Picks:
    """Rebalance-mode random portfolio: on every rebalance session (P-7, not the last), the
    `top_n` candidates with the lowest persistent random score, in score order (rank).
    D-079 (M-4): a candidate keeps its score from rebalance to rebalance while it stays a
    candidate; a new candidate, or one re-drawn with probability `turnover`, gets a fresh
    uniform score."""
    assert rules.top_n is not None
    sess: list[int] = []
    sid: list[int] = []
    prev = m.prev_session
    scores: dict[int, float] = {}
    for i, d in enumerate(m.sessions):
        if (
            i < m.n_sessions - 1
            and m.has_bars[i]
            and is_rebalance_session(prev, d, rules.rebalance)
        ):
            u = [int(x) for x in cands(i).tolist()]
            if u:
                fresh = rng.random(len(u))
                coin = rng.random(len(u))
                new: dict[int, float] = {}
                for k, s in enumerate(u):
                    old = scores.get(s)
                    new[s] = old if old is not None and coin[k] >= turnover else float(fresh[k])
                scores = new  # a name that left the pool loses its score
                got = sorted(u, key=lambda x: (new[x], x))[: rules.top_n]
                sess += [i] * len(got)
                sid += got
            else:
                scores = {}
        prev = d
    a = np.array(sess, dtype=np.int64)
    return _picks(
        "random_select",
        index,
        seed,
        a,
        np.array(sid, dtype=np.int64),
        np.full(len(a), frac),
        np.full(len(a), -1),
    )


# --------------------------------------------------------------------------- benchmarks


@dataclass(frozen=True)
class BenchResult:
    """A benchmark equity line on the period's sessions (initial cash = engine's)."""

    name: str
    equity: tuple[float, ...]
    sharpe: float | None
    total_return: float | None
    cagr: float | None
    net_final: float | None = None  # SPY: equity after the exit costs at the last close
    note: str = ""

    @classmethod
    def of(cls, name: str, equity: Sequence[float], initial: float, **kw: Any) -> BenchResult:
        rets = em.daily_returns(equity, initial)
        return cls(
            name,
            tuple(equity),
            em.sharpe(rets),
            em.total_return(equity, initial),
            em.cagr(equity, initial),
            **kw,
        )


def spy_buy_and_hold(m: Market, cfg: EngineConfig, name: str = "spy_buy_hold") -> BenchResult:
    """Analytic buy-and-hold of the benchmark (module docstring). Sessions before the
    benchmark's first bar in the period hold cash."""
    init = float(cfg.initial_cash)
    b = m.bench
    own = b.filter(pl.col("session") >= m.sessions[0])
    if own.height == 0:
        return BenchResult.of(name, [init] * m.n_sessions, init, note="no benchmark bars")
    first = own.row(0, named=True)
    pre = b.filter(pl.col("session") < first["session"]).tail(1)
    sig = pre.row(0, named=True) if pre.height else {"mdv20_usd": None, "adv_raw": None}
    mdv, adv = _opt(sig["mdv20_usd"]), _opt(sig["adv_raw"])
    notes = []
    if mdv is None or adv is None or adv <= 0:
        # liquidity unknown at the previous close (e.g. the data start): spec "T1 costs" —
        # top tier, no volume cap, negligible impact (an index ETF's ADV never binds here)
        mdv = max(t.min_mdv20_usd for t in cfg.cost_tiers)
        adv = UNKNOWN_BENCH_ADV
        notes.append("entry liquidity unknown: T1, no impact")
    ref = float(first["open"])
    cap = math.floor(cfg.max_participation * adv) if adv is not None and adv > 0 else 0

    def comm(n: int, notional: float) -> float:
        return costs.commission(n, notional, "buy", cfg).total

    cash = init
    n0 = max(0, min(math.floor(cash / ref), cap))
    cb0 = costs.cost_bps(ref, mdv, n0, adv, cfg)
    fill0 = costs.fill_price(ref, "buy", cb0.total)
    shares, _ = fills.size_entry(cash, fill0, adv, cash, comm, cfg)
    if shares < 1:
        return BenchResult.of(name, [init] * m.n_sessions, init, note="benchmark entry too small")
    cb = costs.cost_bps(ref, mdv, shares, adv, cfg)
    fill = costs.fill_price(ref, "buy", cb.total)
    commission = comm(shares, shares * fill)
    if shares * fill + commission > cash:  # pragma: no cover - mirrors the engine fallback
        fill = fill0
        commission = comm(shares, shares * fill)
    cash -= shares * fill + commission
    rows = {r["session"]: r for r in own.iter_rows(named=True)}
    value: float | None = None
    last: Mapping[str, Any] | None = None
    equity: list[float] = []
    breaks = 0
    for d in m.sessions:
        r = rows.get(d)
        if value is None:
            if d == first["session"]:
                value, last = shares * float(r["close"]), r  # type: ignore[index]
        elif r is not None:
            tr = r["tr"]
            if tr is None or not math.isfinite(tr):
                breaks += 1  # benchmark sid changed inside a chunk: price-only continuation
                tr = float(r["close"]) / float(last["close"])  # type: ignore[index]
            value *= tr
            last = r
        equity.append(init if value is None else cash + value)
    assert value is not None and last is not None
    ref_x = float(last["close"])
    q = value / ref_x
    cbx = costs.cost_bps(ref_x, _opt(last["mdv20_usd"]), q, _opt(last["adv_raw"]), cfg)  # type: ignore[arg-type]
    fx = costs.fill_price(ref_x, "sell", cbx.total)
    proceeds = q * fx
    fees = costs.commission(q, proceeds, "sell", cfg).total  # type: ignore[arg-type]
    if breaks:
        notes.append(f"benchmark breaks={breaks}")
    return BenchResult.of(
        name, equity, init, net_final=cash + proceeds - fees, note="; ".join(notes)
    )


def _opt(x: Any) -> float | None:
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def ew_index(m: Market, cfg: EngineConfig) -> tuple[BenchResult, BenchResult]:
    """(gross, net) EW-universe index lines (module docstring)."""
    init = float(cfg.initial_cash)
    ew = m.ew.join(
        pl.DataFrame({"session": list(m.sessions)}, schema={"session": pl.Date}),
        on="session",
        how="right",
    ).with_columns(pl.col("gross_ret").fill_null(0.0), pl.col("cost_bps").fill_null(0.0))
    gross = ew["gross_ret"].to_list()
    cost = ew["cost_bps"].to_list()
    eq_g: list[float] = []
    eq_n: list[float] = []
    g = n = init
    prev = m.prev_session
    for d, r, c in zip(m.sessions, gross, cost, strict=True):
        g *= 1.0 + r
        n *= 1.0 + r
        if is_rebalance_session(prev, d, "monthly"):
            n *= 1.0 - 2.0 * c / 1e4
        eq_g.append(g)
        eq_n.append(n)
        prev = d
    return (
        BenchResult.of("ew_universe_gross", eq_g, init, note="index, gross"),
        BenchResult.of(
            "ew_universe_net",
            eq_n,
            init,
            note="100% monthly turnover x members' mean tier cost (2 sides)",
        ),
    )


# --------------------------------------------------------------------------- distributions


def percentile_of(x: float, dist: Sequence[float]) -> float:
    """`(#{d < x} + 0.5·#{d == x}) / K`."""
    if not dist:
        raise ValueError("empty distribution")
    a = np.asarray(dist, dtype=np.float64)
    return float(((a < x).sum() + 0.5 * (a == x).sum()) / len(a))


def quantiles(dist: Sequence[float]) -> dict[str, float]:
    a = np.asarray(dist, dtype=np.float64)
    return {f"q{round(q * 100):02d}": float(np.quantile(a, q)) for q in QUANTILES}


@dataclass(frozen=True)
class Distribution:
    """K seeds of one random kind and where the strategy ranks among them."""

    kind: str
    k: int
    sharpe: tuple[float, ...]
    total_return: tuple[float, ...]
    n_trades: tuple[int, ...]
    strategy_sharpe: float
    strategy_total_return: float
    strategy_n_trades: int
    sharpe_pct: float
    total_return_pct: float
    sharpe_q: Mapping[str, float]
    total_return_q: Mapping[str, float]
    counters: Mapping[str, int]
    seconds: float
    mode: str = "signal"  # signal | rebalance
    engine: str = "fast"  # fast (simulate_picks) | full (engine)
    notes: tuple[str, ...] = ()

    @property
    def sufficient(self) -> bool:
        """≥ `MIN_SEEDS_VERDICT` seeds (else C5 = "insufficient")."""
        return self.k >= MIN_SEEDS_VERDICT

    def summary(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "mode": self.mode,
            "k": self.k,
            "sufficient": self.sufficient,
            "strategy_sharpe": self.strategy_sharpe,
            "strategy_total_return": self.strategy_total_return,
            "strategy_n_trades": self.strategy_n_trades,
            "sharpe_pct": self.sharpe_pct,
            "total_return_pct": self.total_return_pct,
            "sharpe_q": dict(self.sharpe_q),
            "total_return_q": dict(self.total_return_q),
            "n_trades_median": float(np.median(self.n_trades)) if self.n_trades else None,
            "seeds_sha256": sha256_json(
                {"sharpe": list(self.sharpe), "total_return": list(self.total_return)}
            ),
            "counters": dict(sorted(self.counters.items())),
            "seconds": self.seconds,
            "simulator": SIMULATORS[self.engine],
            "baseline_engine": self.engine,
            **({"notes": list(self.notes)} if self.notes else {}),
        }


SIMULATORS = {
    "fast": "eval.baseline_sim.simulate_picks",
    "full": "engine.simulate (eval.baseline_sim.simulate_batch)",
}


def _sr0(x: float | None) -> float:
    return 0.0 if x is None or not math.isfinite(x) else float(x)


def distribution(
    kind: str,
    results: Sequence[FastResult],
    initial: float,
    strategy_sharpe: float | None,
    strategy_total_return: float | None,
    strategy_n_trades: int,
    seconds: float,
    mode: str = "signal",
    engine: str = "fast",
    notes: Sequence[str] = (),
) -> Distribution:
    sh = [_sr0(em.sharpe(em.daily_returns(r.equity, initial))) for r in results]
    tr = [_sr0(em.total_return(r.equity, initial)) for r in results]
    cnt: Counter[str] = Counter()
    for r in results:
        cnt.update(r.counters)
    s, t = _sr0(strategy_sharpe), _sr0(strategy_total_return)
    return Distribution(
        kind=kind,
        k=len(results),
        sharpe=tuple(sh),
        total_return=tuple(tr),
        n_trades=tuple(len(r.trades) for r in results),
        strategy_sharpe=s,
        strategy_total_return=t,
        strategy_n_trades=strategy_n_trades,
        sharpe_pct=percentile_of(s, sh),
        total_return_pct=percentile_of(t, tr),
        sharpe_q=quantiles(sh),
        total_return_q=quantiles(tr),
        counters=dict(cnt),
        seconds=seconds,
        mode=mode,
        engine=engine,
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------- orchestration


BAND_KIND = "random_select"
BAND_FILE = "baseline_band.csv"
BAND_PERCENTILES = (5, 50, 95)


@dataclass(frozen=True)
class SeedBand:
    """Per-session p5/p50/p95 of the `random_select` seed equity curves (informational chart
    band only; no criterion reads it). Linear-interpolated percentiles, NaN ignored."""

    sessions: tuple[dt.date, ...]
    p5: tuple[float, ...]
    p50: tuple[float, ...]
    p95: tuple[float, ...]

    @classmethod
    def of(cls, sessions: Sequence[dt.date], curves: Sequence[Sequence[float]]) -> SeedBand:
        arr = np.asarray(curves, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != len(sessions) or arr.shape[0] == 0:
            raise ValueError("need >= 1 seed curve with one value per session")
        out = np.full((3, len(sessions)), np.nan)
        ok = ~np.all(np.isnan(arr), axis=0)
        if ok.any():
            out[:, ok] = np.nanpercentile(arr[:, ok], list(BAND_PERCENTILES), axis=0)
        return cls(tuple(sessions), *(tuple(float(v) for v in row) for row in out))

    def csv_bytes(self) -> bytes:
        """`session,p5,p50,p95` (ISO dates, repr floats, NaN empty) — the format
        `dashboard.charts.read_band_csv` reads."""

        def cell(v: float) -> str:
            return "" if math.isnan(v) else repr(v)

        lines = ["session,p5,p50,p95"]
        for d, a, b, c in zip(self.sessions, self.p5, self.p50, self.p95, strict=True):
            lines.append(f"{d.isoformat()},{cell(a)},{cell(b)},{cell(c)}")
        return ("\n".join(lines) + "\n").encode()


@dataclass(frozen=True)
class BaselineReport:
    period: str
    strategy_hash: str
    distributions: Mapping[str, Distribution]
    spy: BenchResult
    ew_gross: BenchResult
    ew_net: BenchResult
    validations: tuple[Comparison, ...] = ()
    market_seconds: float = 0.0
    seconds: float = 0.0
    run_ids: tuple[str, ...] = field(default=())
    band: SeedBand | None = None  # random_select seed equity band (dashboard chart)
    notes: tuple[str, ...] = ()  # baseline: e.g. the long_short "zero-beta" note

    @property
    def baseline_engine(self) -> str:
        """`full` if any random kind ran through the full engine, else `fast`."""
        full = any(d.engine == "full" for d in self.distributions.values())
        return "full" if full else "fast"

    def band_csv_bytes(self) -> bytes | None:
        return self.band.csv_bytes() if self.band is not None else None

    def rows(self) -> list[dict[str, Any]]:
        """`baselines.csv` rows: one per baseline."""
        out: list[dict[str, Any]] = []
        full = self.baseline_engine == "full"  # the column only then: fast CSVs unchanged
        for d in self.distributions.values():
            out.append(
                {
                    "baseline": d.kind,
                    **({"baseline_engine": d.engine} if full else {}),
                    "k": d.k,
                    "sufficient": d.sufficient,
                    "strategy_sharpe": d.strategy_sharpe,
                    "sharpe_pct": d.sharpe_pct,
                    **{f"sharpe_{k}": v for k, v in d.sharpe_q.items()},
                    "strategy_total_return": d.strategy_total_return,
                    "total_return_pct": d.total_return_pct,
                    **{f"total_return_{k}": v for k, v in d.total_return_q.items()},
                }
            )
        for b in (self.spy, self.ew_gross, self.ew_net):
            out.append(
                {
                    "baseline": b.name,
                    "sharpe": b.sharpe,
                    "total_return": b.total_return,
                    "cagr": b.cagr,
                    "note": b.note,
                }
            )
        return out

    def csv_bytes(self) -> bytes:
        rows = self.rows()
        cols = list(dict.fromkeys(k for r in rows for k in r))
        buf = io.StringIO()
        pl.DataFrame(
            [{c: _cell(r.get(c)) for c in cols} for r in rows], schema=dict.fromkeys(cols, pl.Utf8)
        ).write_csv(buf)
        return buf.getvalue().encode()

    def summary(self) -> dict[str, Any]:
        return {
            "period": self.period,
            "strategy_hash": self.strategy_hash,
            "random": {k: d.summary() for k, d in self.distributions.items()},
            "spy": _bench_summary(self.spy),
            "ew_gross": _bench_summary(self.ew_gross),
            "ew_net": _bench_summary(self.ew_net),
            "validations": [v.to_dict() for v in self.validations],
            "market_seconds": self.market_seconds,
            "seconds": self.seconds,
            "baseline_engine": self.baseline_engine,
            **({"notes": list(self.notes)} if self.notes else {}),
        }


def _cell(v: Any) -> str:
    if v is None:
        return ""
    return repr(v) if isinstance(v, float) else str(v)


def _bench_summary(b: BenchResult) -> dict[str, Any]:
    return {
        "name": b.name,
        "sharpe": b.sharpe,
        "total_return": b.total_return,
        "cagr": b.cagr,
        "net_final": b.net_final,
        "note": b.note,
    }


def _rebalance_fraction(strategy: Any) -> float:
    plan = Plan.of(engine_strategy(strategy))
    if plan.fraction is not None:
        return plan.fraction
    assert plan.top_n is not None
    return min(1.0 / plan.top_n, plan.max_position)


def _leg_turnover(m: Market, pf: Any, trades: Sequence[Any]) -> tuple[float, float]:
    """(long or single leg, short leg) realised turnover per rebalance (D-079 M-4)."""
    if pf.rebalance == "daily":
        return 1.0, 1.0
    n = rebalance_sessions(m.sessions, m.prev_session, pf.rebalance)
    if pf.direction == "long_short":
        return (realised_turnover(trades, "long", pf.top_n, n),
                realised_turnover(trades, "short", pf.top_n_short, n))  # fmt: skip
    side = "short" if pf.direction == "short" else "long"
    t = realised_turnover(trades, side, pf.top_n, n)
    return t, t


def run_random(
    m: Market,
    kind: str,
    templates: Sequence[TradeTemplate],
    rules: SimRules,
    cfg: EngineConfig,
    *,
    strategy_hash: str,
    seeds: int,
    rebalance_frac: float | None = None,
    start_index: int = 0,
    turnover: float = 1.0,
) -> list[tuple[Picks, FastResult]]:
    """Seeds `start_index .. start_index+seeds−1` of one random kind: picks + fast results.
    `turnover`: rebalance-mode re-draw rate per rebalance (D-079 M-4)."""
    if kind not in RANDOM_KINDS:
        raise ValueError(f"unknown random baseline {kind!r}")
    pkey = period_key(m.sessions[0], m.sessions[-1])
    cands = _Candidates(m, cfg, rules.short)
    out = []
    for i in range(start_index, start_index + seeds):
        seed = seed_of(strategy_hash, pkey, kind, i)
        rng = make_rng(seed)
        if kind == "random_select" and rules.rebalance != "daily":
            assert rebalance_frac is not None
            p = random_rebalance_picks(m, rules, rebalance_frac, cands, rng, index=i, seed=seed,
                                       turnover=turnover)  # fmt: skip
        elif kind == "random_select":
            p = random_select_picks(m, templates, cands, rng, index=i, seed=seed)
        else:
            p = random_timing_picks(m, templates, cands, rng, index=i, seed=seed)
        out.append((p, simulate_picks(m, p, rules, cfg)))
    return out


def run_baselines(
    ev: Any,
    params: Mapping[str, Any],
    period: Any,
    *,
    main: Any = None,
    seeds: int = MIN_SEEDS_VERDICT,
    kinds: Sequence[str] = RANDOM_KINDS,
    validate: int = 0,
    run_kind: str = "baseline",
    log: bool = True,
    unlock: Any = None,
) -> BaselineReport:
    """All §8.1 baselines of one rule/param point on `period` through evaluator `ev`
    (`eval.runner.Evaluator`: its cache, run log, holdout policy). `main`: the strategy's
    `RunOutcome` on that period (run as a `backtest` if None). `validate=N`: the first N seeds
    of each kind also run through the full engine (logged, `run_kind`) and are compared with
    the fast simulator (`BaselineReport.validations`). `unlock`: the holdout unlock of the
    strategy (holdout flow only) — the market data read is gated by it like the
    strategy's own run.

    A rule the fast simulator cannot express (`fast_expressible`) runs its random
    kinds through the full engine (`_full_engine_kinds`, `baseline_engine = "full"`); the
    validation seeds then compare the batched engine pass with a standalone engine run."""
    from collections import Counter as _C

    from trdl.eval.cache import PANEL_DATA_PREFIXES, FeatureKnobs, cached_panel_strategy
    from trdl.eval.cache import data_fingerprint as _fp

    if run_kind not in BASELINE_RUN_KINDS:
        raise ValueError(f"run_kind must be one of {sorted(BASELINE_RUN_KINDS)}")
    if seeds < 1:
        raise ValueError("seeds must be >= 1")
    t0 = time.perf_counter()
    spec = ev.resolve(period)
    if main is None:
        main = ev.run(params, spec)
    cfg: EngineConfig = ev.cfg
    strategy = ev.load(params)
    store = ev._store(cfg)
    wrapped = strategy
    if ev._cache is not None:
        wrapped = cached_panel_strategy(
            strategy,
            ev._cache,
            snapshot=_fp(store, PANEL_DATA_PREFIXES),
            knobs=FeatureKnobs.of(cfg),
            stats=_C(),
        )
    pf = strategy.portfolio_spec()
    fast_ok, why = fast_expressible(pf, strategy.sizing_spec())
    m = load_market(
        store,
        wrapped,
        cfg,
        spec.start,
        spec.end,
        unlock=unlock,
        benchmark=pf.benchmark,
        legs=pf.direction == "long_short",
    )
    t_market = time.perf_counter() - t0
    templates = trade_templates(main.trades, main.daily)
    init = float(cfg.initial_cash)
    if not fast_ok:
        return _full_engine_baselines(
            ev, spec, main, strategy, wrapped, store, m, templates, why, t0, t_market,
            seeds=seeds, kinds=kinds, validate=validate, run_kind=run_kind, log=log,
            unlock=unlock,
        )  # fmt: skip
    dists: dict[str, Distribution] = {}
    seeds_used: dict[str, list[tuple[Picks, FastResult]]] = {}
    frac = _rebalance_fraction(strategy) if pf.rebalance != "daily" else None
    band_curves: list[list[float]] = []
    for kind in kinds:
        t1 = time.perf_counter()
        rebalance = kind == "random_select" and pf.rebalance != "daily"
        rules = SimRules.of(pf, rebalance=rebalance, matched=not rebalance)
        res = run_random(
            m,
            kind,
            templates,
            rules,
            cfg,
            strategy_hash=main.strategy_hash,
            seeds=seeds,
            rebalance_frac=frac,
            turnover=_leg_turnover(m, pf, main.trades)[0],
        )
        seeds_used[kind] = res[:validate]
        if kind == BAND_KIND:
            band_curves = [r.equity for _, r in res]
        dists[kind] = distribution(
            kind,
            [r for _, r in res],
            init,
            main.metrics.sharpe,
            em.total_return(main.daily["equity"].to_list(), init),
            len(main.trades),
            time.perf_counter() - t1,
            mode="rebalance" if rebalance else "signal",
        )
    band = None
    if BAND_KIND in seeds_used and band_curves:
        band = SeedBand.of(m.sessions, band_curves)
    spy = spy_buy_and_hold(m, cfg)
    ew_g, ew_n = ew_index(m, cfg)
    comps: list[Comparison] = []
    run_ids: list[str] = []
    for kind, pairs in seeds_used.items():
        rebalance = kind == "random_select" and pf.rebalance != "daily"
        rules = SimRules.of(pf, rebalance=rebalance, matched=not rebalance)
        for picks, fast in pairs:
            strat = RandomPicksStrategy(
                f"baseline_{kind}",
                picks.frame(m),
                rules,
                {
                    "base_strategy_hash": main.strategy_hash,
                    "kind": kind,
                    "seed_index": picks.index,
                    "seed": str(picks.seed),
                    "period": period_key(spec.start, spec.end),
                },
                strategy.warmup_sessions,
            )
            out = ev.run_strategy(strat, spec, run_kind=run_kind)
            run_ids.append(out.run_id)
            comps.append(compare(m, fast, out.trades, out.daily["equity"].to_list(), picks.index))
    report = BaselineReport(
        period=period_key(spec.start, spec.end),
        strategy_hash=main.strategy_hash,
        distributions=dists,
        spy=spy,
        ew_gross=ew_g,
        ew_net=ew_n,
        validations=tuple(comps),
        market_seconds=t_market,
        seconds=time.perf_counter() - t0,
        run_ids=tuple(run_ids),
        band=band,
    )
    if log:
        run_ids += _log(ev, spec, report, strategy, run_kind, m.sessions)
        report = dataclasses.replace(report, run_ids=tuple(run_ids))
    return report


ZERO_BETA_NOTE = (
    "zero-beta: a long_short rule's alpha vs SPY is judged by C6 as usual; SPY buy-and-hold "
    "stays the market baseline"
)


def _full_engine_baselines(
    ev: Any,
    spec: Any,
    main: Any,
    strategy: Any,
    wrapped: Any,
    store: Any,
    m: Market,
    templates: Sequence[TradeTemplate],
    why: Sequence[str],
    t0: float,
    t_market: float,
    *,
    seeds: int,
    kinds: Sequence[str],
    validate: int,
    run_kind: str,
    log: bool,
    unlock: Any,
) -> BaselineReport:
    """Random kinds of a rule the fast simulator cannot express, all seeds of a kind
    in one batched engine pass (`simulate_batch`, nothing logged per seed):

    * `random_select` of a rebalance-mode rule: `RandomRankStrategy` — the rule's own panel
      and specs with random ranks over its candidates `c` / `c_s` (per-leg counts `top_n` /
      `top_n_short`, weights, groups, exits, execution, hedge, vol target, re-weighting are
      the rule's).
    * otherwise (signal-mode rules; `random_timing` always): matched templates per leg
      (`RandomPicksStrategy`, longs from `c`, shorts from shortable `c_s` for long_short;
      single-sided rules draw from the universe as before) with the rule's execution /
      exit_execution and hedge; features that need rebalance mode (vol target, re-weighting,
      `weight` sizing) cannot apply to matched trades and are listed in the notes.

    Seeds `seed_of(strategy_hash, period, kind, i)` as for the fast path."""
    from trdl.eval.cache import CachingStore
    from trdl.strategies.base import strategy_hash as _shash

    cfg: EngineConfig = ev.cfg
    pf = strategy.portfolio_spec()
    two = pf.direction == "long_short"
    pkey = period_key(spec.start, spec.end)
    init = float(cfg.initial_cash)
    gate = _shash(engine_strategy(wrapped), cfg)  # type: ignore[arg-type]
    panels = BasePanels(wrapped)
    inputs = store if isinstance(store, CachingStore) else None
    base_note = "full engine (" + ", ".join(why) + ")"
    dists: dict[str, Distribution] = {}
    comps: list[Comparison] = []
    run_ids: list[str] = []
    band = None
    for kind in kinds:
        if kind not in RANDOM_KINDS:
            raise ValueError(f"unknown random baseline {kind!r}")
        t1 = time.perf_counter()
        rebalance = kind == "random_select" and pf.rebalance != "daily"
        strats, notes = full_engine_seeds(
            kind, m, templates, strategy, panels, cfg,
            strategy_hash=main.strategy_hash, seeds=seeds, trades=main.trades,
        )  # fmt: skip
        notes = [base_note, *notes]
        states = simulate_batch(store, strats, cfg, spec.start, spec.end, shash=gate,
                                unlock=unlock, panels=panels, inputs=inputs)  # fmt: skip
        res = [engine_result(st) for st in states]
        del states
        if kind == BAND_KIND:
            band = SeedBand.of(m.sessions, [r.equity for r in res])
        dists[kind] = distribution(
            kind,
            res,
            init,
            main.metrics.sharpe,
            em.total_return(main.daily["equity"].to_list(), init),
            len(main.trades),
            time.perf_counter() - t1,
            mode="rebalance" if rebalance else "signal",
            engine="full",
            notes=notes,
        )
        for i in range(min(validate, seeds)):
            out = ev.run_strategy(strats[i], spec, run_kind=run_kind)
            run_ids.append(out.run_id)
            comps.append(compare_engine(res[i], out.trades, out.daily["equity"].to_list(), i))
    ew_g, ew_n = ew_index(m, cfg)
    report = BaselineReport(
        period=pkey,
        strategy_hash=main.strategy_hash,
        distributions=dists,
        spy=spy_buy_and_hold(m, cfg),
        ew_gross=ew_g,
        ew_net=ew_n,
        validations=tuple(comps),
        market_seconds=t_market,
        seconds=time.perf_counter() - t0,
        run_ids=tuple(run_ids),
        band=band,
        notes=(ZERO_BETA_NOTE,) if two else (),
    )
    if log:
        run_ids += _log(ev, spec, report, strategy, run_kind, m.sessions)
        report = dataclasses.replace(report, run_ids=tuple(run_ids))
    return report


def full_engine_seeds(
    kind: str,
    m: Market,
    templates: Sequence[TradeTemplate],
    strategy: Any,
    panels: BasePanels,
    cfg: EngineConfig,
    *,
    strategy_hash: str,
    seeds: int,
    start_index: int = 0,
    trades: Sequence[Any] = (),
) -> tuple[list[Any], list[str]]:
    """The engine strategies of seeds `start_index ..` of one random kind for a rule on the
    full-engine path (`_full_engine_baselines`), plus the report notes of that kind.
    `panels`: the base rule's `BasePanels`; `m` loaded with `legs=True` for long_short.
    `trades`: the strategy's trades on the period (rebalance-mode re-draw rate, D-079 M-4;
    none → re-draw every rebalance)."""
    if kind not in RANDOM_KINDS:
        raise ValueError(f"unknown random baseline {kind!r}")
    pf = strategy.portfolio_spec()
    sizing = strategy.sizing_spec()
    two = pf.direction == "long_short"
    pkey = period_key(m.sessions[0], m.sessions[-1])
    idx = range(start_index, start_index + seeds)
    strats: list[Any] = []
    if kind == "random_select" and pf.rebalance != "daily":
        n_reb = rebalance_sessions(m.sessions, m.prev_session, pf.rebalance)
        turn = _leg_turnover(m, pf, trades) if trades else (1.0, 1.0)
        # per-session re-draw probability: ρ over the mean rebalance interval
        per = tuple(1.0 - (1.0 - t) ** (max(n_reb, 1) / max(m.n_sessions, 1)) for t in turn)
        notes = [
            "random ranks over the rule's candidates (c / c_s); per-leg top_n, hold_rank, "
            "weights, group caps, exits, execution, hedge, vol_target and reweight as the rule",
            "D-079: a name keeps its random score while in the universe; re-drawn at the "
            f"strategy's realised turnover per rebalance ({', '.join(f'{t:.2f}' for t in turn)})",
        ]
        for i in idx:
            seed = seed_of(strategy_hash, pkey, kind, i)
            params = _seed_params(strategy_hash, kind, i, seed, pkey)
            strats.append(RandomRankStrategy(f"baseline_{kind}", panels, seed, params,
                                             redraw=per))  # fmt: skip
        return strats, notes
    rules = SimRules.of(pf, rebalance=False, matched=True)
    notes = [
        "matched trades per leg (signal session/hold/fraction); rule exits replaced by the "
        "matched holds; execution and hedge as the rule"
    ]
    na = [f for f, on in (("vol_target", pf.vol_target is not None),
                          ("reweight", pf.reweight and pf.vol_target is None),
                          ("weight sizing", sizing.kind == "weight")) if on]  # fmt: skip
    if na:
        notes.append(
            f"not applicable to matched trades (needs rebalance mode): {', '.join(na)}; "
            "fractions are the strategy's realised entry fractions"
        )
    if two and (m.cand_long is None or m.cand_short is None):
        raise ValueError("a long_short baseline needs load_market(legs=True)")
    cl = _Candidates(m, cfg, rules.short, m.cand_long if two else None)
    cs = _Candidates(m, cfg, True, m.cand_short) if two else None
    draw = random_select_picks if kind == "random_select" else random_timing_picks
    for i in idx:
        seed = seed_of(strategy_hash, pkey, kind, i)
        p = draw(m, templates, cl, make_rng(seed), index=i, seed=seed, cands_short=cs)
        strats.append(
            RandomPicksStrategy(
                f"baseline_{kind}", p.frame(m), rules,
                _seed_params(strategy_hash, kind, i, seed, pkey),
                strategy.warmup_sessions,
                panels if rules.hedge is not None else None,
            )
        )  # fmt: skip
    return strats, notes


@dataclass(frozen=True)
class SeedResults:
    """Per-seed results of one rule's random kinds (`seed_results`): `results[kind][i]` is
    seed index i; `modes` / `engines` / `notes` per kind as `distribution` takes them."""

    sessions: tuple[dt.date, ...]
    results: Mapping[str, list[FastResult]]
    modes: Mapping[str, str]
    engines: Mapping[str, str]
    notes: Mapping[str, tuple[str, ...]]


def seed_results(
    store: Any,
    strategy: Any,
    wrapped: Any,
    cfg: EngineConfig,
    start: dt.date,
    end: dt.date,
    trades: Sequence[Any],
    daily: pl.DataFrame,
    *,
    strategy_hash: str,
    seeds: int,
    kinds: Sequence[str] = RANDOM_KINDS,
    unlock: Any = None,
    gate_hash: str | None = None,
) -> SeedResults:
    """The per-seed equity results of one rule's random kinds, exactly as `run_baselines`
    draws them (fast path, or the full-engine path of `_full_engine_baselines`; seeds
    `seed_of(strategy_hash, period, kind, i)`), without logging or validation. For an
    ensemble's per-member baselines (D-077): `gate_hash` is the hash the store's holdout read
    check binds to (the ensemble's; default the rule's own)."""
    from trdl.eval.cache import CachingStore
    from trdl.strategies.base import strategy_hash as _shash

    pf = strategy.portfolio_spec()
    fast_ok, why = fast_expressible(pf, strategy.sizing_spec())
    m = load_market(store, wrapped, cfg, start, end, unlock=unlock, benchmark=pf.benchmark,
                    gate_hash=gate_hash, legs=pf.direction == "long_short")  # fmt: skip
    templates = trade_templates(trades, daily)
    results: dict[str, list[FastResult]] = {}
    modes: dict[str, str] = {}
    engines: dict[str, str] = {}
    notes: dict[str, tuple[str, ...]] = {}
    panels = None if fast_ok else BasePanels(wrapped)
    gate = gate_hash or _shash(engine_strategy(wrapped), cfg)  # type: ignore[arg-type]
    for kind in kinds:
        if kind not in RANDOM_KINDS:
            raise ValueError(f"unknown random baseline {kind!r}")
        rebalance = kind == "random_select" and pf.rebalance != "daily"
        modes[kind] = "rebalance" if rebalance else "signal"
        if fast_ok:
            rules = SimRules.of(pf, rebalance=rebalance, matched=not rebalance)
            frac = _rebalance_fraction(strategy) if pf.rebalance != "daily" else None
            res = run_random(m, kind, templates, rules, cfg, strategy_hash=strategy_hash,
                             seeds=seeds, rebalance_frac=frac,
                             turnover=_leg_turnover(m, pf, trades)[0])  # fmt: skip
            results[kind] = [r for _, r in res]
            engines[kind], notes[kind] = "fast", ()
            continue
        assert panels is not None
        strats, kn = full_engine_seeds(kind, m, templates, strategy, panels, cfg,
                                       strategy_hash=strategy_hash, seeds=seeds,
                                       trades=trades)  # fmt: skip
        inputs = store if isinstance(store, CachingStore) else None
        states = simulate_batch(store, strats, cfg, start, end, shash=gate, unlock=unlock,
                                panels=panels, inputs=inputs)  # fmt: skip
        results[kind] = [engine_result(st) for st in states]
        del states
        engines[kind] = "full"
        notes[kind] = ("full engine (" + ", ".join(why) + ")", *kn)
    return SeedResults(tuple(m.sessions), results, modes, engines, notes)


def _seed_params(base_hash: str, kind: str, i: int, seed: int, pkey: str) -> dict[str, Any]:
    return {
        "base_strategy_hash": base_hash,
        "kind": kind,
        "seed_index": i,
        "seed": str(seed),
        "period": pkey,
    }


def _seeds_csv(d: Distribution) -> bytes:
    buf = io.StringIO()
    pl.DataFrame(
        {
            "seed_index": list(range(d.k)),
            "sharpe": list(d.sharpe),
            "total_return": list(d.total_return),
            "n_trades": list(d.n_trades),
        },
        schema={
            "seed_index": pl.Int64,
            "sharpe": pl.Float64,
            "total_return": pl.Float64,
            "n_trades": pl.Int64,
        },
    ).write_csv(buf, float_precision=None)
    return buf.getvalue().encode()


def _bench_csv(r: BaselineReport, sessions: Sequence[dt.date]) -> bytes:
    buf = io.StringIO()
    pl.DataFrame(
        {
            "session": list(sessions),
            "spy": list(r.spy.equity),
            "ew_gross": list(r.ew_gross.equity),
            "ew_net": list(r.ew_net.equity),
        },
        schema={
            "session": pl.Date,
            "spy": pl.Float64,
            "ew_gross": pl.Float64,
            "ew_net": pl.Float64,
        },
    ).write_csv(buf)
    return buf.getvalue().encode()


def _log(
    ev: Any,
    spec: Any,
    report: BaselineReport,
    strategy: Any,
    run_kind: str,
    sessions: Sequence[dt.date],
) -> list[str]:
    """One run-log row per random kind + one for SPY/EW (`run_kind`, never a trial). Each row
    gets a run dir with its data (`seeds.csv` per-seed Sharpe/total return, or
    `benchmarks.csv` equity lines) and `baseline.json` (the summary); `results_hash` =
    `results_hash_of(seeds.csv, b"")` / `results_hash_of(b"", benchmarks.csv)`. These dirs
    have no trades.csv/equity.csv, so `runs verify --deep` lists them as warnings only."""
    from trdl.data.paths import DataPaths, atomic_write_bytes
    from trdl.safeguards.runlog import RunInput, code_git_sha, results_hash_of

    cv = (ev.code_version or (lambda: code_git_sha(ev.settings.project_root)))()
    now = dt.datetime.now(dt.UTC)
    summ = report.summary()
    items: list[tuple[str, dict[str, Any], str, bytes, str]] = []
    for k, d in report.distributions.items():
        data = _seeds_csv(d)
        items.append((k, summ["random"][k], "seeds.csv", data, results_hash_of(data, b"")))
    data = _bench_csv(report, sessions)
    items.append(
        (
            "benchmarks",
            {"spy": summ["spy"], "ew_gross": summ["ew_gross"], "ew_net": summ["ew_net"]},
            "benchmarks.csv",
            data,
            results_hash_of(b"", data),
        )
    )
    paths = DataPaths.from_settings(ev.settings)
    ids = []
    for name, metrics, fname, data, rh in items:
        params = {
            "base_strategy_hash": report.strategy_hash,
            "baseline": name,
            "period": report.period,
        }
        rec = ev.runlog.append_run(
            RunInput(
                started_at_utc=now,
                finished_at_utc=now,
                status="ok",
                research_family=ev.family or getattr(strategy, "display_name", strategy.name),
                strategy_name=f"baseline_{name}",
                strategy_hash=sha256_json({"baseline": name, **params}),
                rule_text=f"baseline {name} of {report.strategy_hash}",
                params_json=canonical_json(params),
                engine_config_json=canonical_json(ev.cfg.to_dict()),
                period_name=spec.name,
                code_git_sha=cv.sha,
                code_dirty=cv.dirty,
                start_date=spec.start,
                end_date=spec.end,
                period_override_reason=spec.override_reason,
                results_hash=rh,
                metrics_json=canonical_json(metrics),
                run_kind=run_kind,
                eval_id=ev.eval_id,
                rule_body_hash=getattr(strategy, "rule_body_hash", None),
            )
        )
        d = paths.run_dir(rec.run_id)
        atomic_write_bytes(d / fname, data, ev.settings)
        atomic_write_bytes(d / "baseline.json", canonical_json(metrics).encode(), ev.settings)
        ids.append(rec.run_id)
    return ids


def format_report(r: BaselineReport) -> str:
    """Human-readable summary (CLI)."""
    lines = [
        f"baselines {r.period}  strategy {r.strategy_hash[:12]}  "
        f"({r.seconds:.1f}s, market {r.market_seconds:.1f}s)"
    ]
    for d in r.distributions.values():
        q = d.sharpe_q
        flag = "" if d.sufficient else f"  INSUFFICIENT (<{MIN_SEEDS_VERDICT} seeds)"
        tag = d.mode if d.engine == "fast" else f"{d.mode}, engine=full"
        lines.append(
            f"{d.kind} [{tag}] K={d.k}: strategy Sharpe {d.strategy_sharpe:.3f} "
            f"pct {d.sharpe_pct:.3f}; seeds q05/q50/q95 {q['q05']:.3f}/{q['q50']:.3f}/"
            f"{q['q95']:.3f}; total return pct {d.total_return_pct:.3f}; "
            f"{d.seconds:.1f}s{flag}"
        )
        lines += [f"  note: {n}" for n in d.notes]
    for b in (r.spy, r.ew_gross, r.ew_net):
        sr = "n/a" if b.sharpe is None else f"{b.sharpe:.3f}"
        tr = "n/a" if b.total_return is None else f"{b.total_return:.3%}"
        lines.append(f"{b.name}: Sharpe {sr} total return {tr} {b.note}".rstrip())
    for c in r.validations:
        lines.append(
            f"validate seed {c.seed_index}: same_decisions={c.same_decisions} "
            f"trades {c.n_trades_fast}/{c.n_trades_engine} "
            f"max_equity_rel_diff={c.max_equity_rel_diff:.2e}"
        )
    lines += [f"note: {n}" for n in r.notes]
    return "\n".join(lines)


__all__ = [
    "MIN_SEEDS_VERDICT",
    "RANDOM_KINDS",
    "BaselineReport",
    "SeedResults",
    "BenchResult",
    "Distribution",
    "TradeTemplate",
    "ew_index",
    "fast_expressible",
    "format_report",
    "full_engine_seeds",
    "percentile_of",
    "quantiles",
    "random_rebalance_picks",
    "random_select_picks",
    "random_timing_picks",
    "run_baselines",
    "run_random",
    "seed_of",
    "seed_results",
    "spy_buy_and_hold",
    "trade_templates",
]
