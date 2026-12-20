"""Market snapshot and fast portfolio simulator for random-entry baselines (M3 spec §8.1,
).

Why a second simulator. A random baseline needs K ≥ 200 seeds; one engine run on the dev
period costs ~30 s warm, so 200 engine runs would take ~2 h. `simulate_picks` replays the
engine's daily-mode rules for the only order type a random baseline emits (entries signalled
at a close with a per-row `max_hold` and a `size_frac`, or rebalance picks) against a
`Market` built ONCE per evaluation, in a lean per-seed loop that touches only held positions.

Same semantics as `engine.simulate` (daily fill model), step by step, calling the same
`costs` / `fills` functions with the same arguments in the same order:

0. D-032 rename continuation of a held sid without a bar whose successor prints (D-050
   basis check, else stale close); the market keeps the successor chains' bars;
1. applied corporate actions of held sids (splits, then dividends to cash; shorts pay; a
   renamed position also takes the old sid's events of that session);
2. pending exits (`time`, `rebalance_out`, `margin_call`) fill at the open with sell (cover:
   buy) costs from the position's latest liquidity; no bar → stay pending;
3. pending entries fill at the open in rank order (`_fill_entry` / `_fill_short`: ADV at the
   signal × the split ratio of the fill day, volume cap, sizing on the cost-estimated fill,
   cash cap, final cost at the actual size); no bar → unfilled;
5. held sids without a bar: missing streak, reference delisting date / stale exit at
   `last_close·(1 − haircut)` (shorts: × cover multiple), deferred while a D-032 successor may
   still start printing;
6. close: mark bars, borrow accrual (shorts), equity row (Σ in sorted-sid order, as
   `Portfolio.positions_value`), margin call, time-exit flags (`i − entry ≥ max_hold`), then
   signal-mode (busy/slot/`max_new_per_day` filters, `max_gross` check) or rebalance-mode
   entries; `finish` closes at the last close (`end_of_period`, D-051 stale if no bar).

Not replicated: stops/targets/trailing and rule exits (random baselines have none), D-044
suspect flags (reporting only), minute fills. Equity sums use the engine's order, so results
are bit-identical to `run_backtest` (tested on synthetic data; `validate=N` checks real data).

No lookahead: the simulator reads the bar of session i only at session i (fills at the open
of the session after the signal); picks are made by the caller from the universe of the
signal session (`Market.universe`, the rule's own point-in-time `u` column).

Raw vs adjusted: all prices are RAW; splits/dividends come from the engine's applied-actions
table (D-034). `close_tr` (back-adjusted per chunk) is used only inside one chunk frame for
the EW index and SPY total-return ratios, never across chunks.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from trdl.config import EngineConfig
from trdl.data.identity import SUCCESSOR_MAX_GAP
from trdl.data.store import Store
from trdl.engine import costs, fills
from trdl.engine.delist_window import DelistClasses
from trdl.engine.engine import (
    CaHistory,
    M1PanelAdapter,
    Plan,
    SimInputs,
    engine_strategy,
    is_rebalance_session,
    panel_context,
    rename_basis_ok,
    shortable,
    successor_map,
)
from trdl.strategies.base import strategy_hash
from trdl.strategies.panel import (
    PANEL_COLUMNS,
    ExitSpec,
    PanelContext,
    PortfolioSpec,
    SizingSpec,
    quiet_rows,
)

# --------------------------------------------------------------------------- market


@dataclass(frozen=True)
class Market:
    """Everything the fast simulator and the analytic baselines read, for one period.

    Rows (one per (session, sid) bar of a sid that was ever in the rule's universe up to that
    chunk) are addressed through `grid[i, k]` (row index or −1): session index i into
    `sessions`, sid index k into `sids` (sorted, so sid-index order == engine sid order).
    `mdv`, `adv` are NaN when unknown (engine `None`); `adv` = `adv20_sh_sa·S` (raw shares in
    the basis of the row's session, `engine._adv_raw`)."""

    sessions: tuple[dt.date, ...]
    prev_session: dt.date | None  # calendar session before sessions[0] (P-7 rebalance)
    sids: tuple[str, ...]
    grid: np.ndarray
    open: np.ndarray
    close: np.ndarray
    mdv: np.ndarray
    adv: np.ndarray
    has_bars: np.ndarray  # bool per session: any bar at all (engine `day.height`)
    universe: tuple[np.ndarray, ...]  # per session: sorted sid indices with `u`
    actions: Mapping[int, Mapping[int, tuple[tuple[str, float], ...]]]
    delisted: Mapping[int, dt.date]
    successor: Mapping[int, int]  # sid idx → successor sid idx (−1: outside the market)
    delist_class: DelistClasses  # keyed by sid string; D-064 window via `class_at`
    ew: pl.DataFrame  # session, members, gross_ret, cost_bps (members' mean per-side cost)
    bench: pl.DataFrame  # benchmark rows (see `_bench_rows`), incl. one pre-period row

    @property
    def n_sessions(self) -> int:
        return len(self.sessions)

    def row(self, i: int, k: int) -> int:
        return int(self.grid[i, k])

    def sid_index(self) -> dict[str, int]:
        return {s: k for k, s in enumerate(self.sids)}


def _f(x: Any) -> float | None:
    """Engine `_num`: finite float or None."""
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _tier_cost_expr(cfg: EngineConfig, col: str) -> pl.Expr:
    """Per-side tier cost (half-spread + slippage, bps) of `costs.tier_for(col)`."""
    tiers = sorted(cfg.cost_tiers, key=lambda t: t.min_mdv20_usd, reverse=True)
    low = tiers[-1]
    expr: Any = pl.lit(low.half_spread_bps + low.slippage_bps)
    for t in reversed(tiers[:-1]):
        expr = (
            pl.when(pl.col(col) >= t.min_mdv20_usd)
            .then(pl.lit(t.half_spread_bps + t.slippage_bps))
            .otherwise(expr)
        )
    return (
        pl.when(pl.col(col).is_null() | pl.col(col).is_nan())
        .then(pl.lit(low.half_spread_bps + low.slippage_bps))
        .otherwise(expr)
    )


def _universe_panel(strategy: Any, inputs: SimInputs, plan: Plan) -> pl.DataFrame:
    """`sid, session, u` of the chunk's own sessions from the rule's own `prepare` (the
    evaluator's panel cache serves it when warm; `prepare_with_state` for stateful exits so the
    same cache entry is used)."""
    frame = inputs.strategy_frame()
    if isinstance(strategy, M1PanelAdapter):
        strategy.bind(inputs.attrs)
    ctx = panel_context(inputs, frame)  # same context as the engine (M7 §8 split history)
    with_state = getattr(strategy, "prepare_with_state", None) if plan.has_state_exit else None
    panel = with_state(frame, ctx) if with_state is not None else strategy.prepare(frame, ctx)
    return panel.select("sid", "session", "u").filter(pl.col("session") >= inputs.sessions[0])


def _bench_rows(frame: pl.DataFrame, own0: dt.date, ticker: str) -> pl.DataFrame:
    """Benchmark rows (PIT ticker → sid) of one chunk frame: own sessions plus the last
    warm-up row. `tr` = close_tr/close_tr of the previous benchmark row of the same sid in this
    chunk (null if none) — a ratio inside one chunk, hence basis-consistent."""
    b = (
        frame.filter(pl.col("ticker") == ticker)
        .sort("session")
        .with_columns(
            pl.when(pl.col("sid") == pl.col("sid").shift(1))
            .then(pl.col("close_tr") / pl.col("close_tr").shift(1))
            .otherwise(None)
            .alias("tr"),
            pl.when((pl.col("S") > 0) & pl.col("adv20_sh_sa").is_not_null())
            .then(pl.col("adv20_sh_sa") * pl.col("S"))
            .otherwise(None)
            .alias("adv_raw"),
        )
        .select("session", "sid", "open", "close", "mdv20_usd", "adv_raw", "tr")
    )
    pre = b.filter(pl.col("session") < own0).tail(1)
    return pl.concat([pre, b.filter(pl.col("session") >= own0)])


def _ew_rows(
    frame: pl.DataFrame,
    uni: pl.DataFrame,
    prev_members: pl.DataFrame,
    prev_of: Mapping[dt.date, dt.date],
    own: Sequence[dt.date],
    cfg: EngineConfig,
) -> pl.DataFrame:
    """EW-universe index rows of one chunk: per own session t, the mean simple total return
    `close_tr(t)/close_tr(t−1) − 1` over sids in the universe at t−1 with bars on t−1 and t
    (one chunk frame ⇒ one adjustment basis), and the members' mean per-side tier cost at
    t−1 (cost drag input)."""
    members = pl.concat([prev_members, uni.filter(pl.col("u")).select("sid", "session")]).unique()
    px = frame.select("sid", "session", "close_tr", "mdv20_usd")
    prev = pl.DataFrame(
        {"session": list(own), "prev": [prev_of.get(d) for d in own]},
        schema={"session": pl.Date, "prev": pl.Date},
    )
    m = members.rename({"session": "prev"}).join(prev, on="prev", how="inner")
    m = m.join(
        px.rename({"session": "prev", "close_tr": "tr0", "mdv20_usd": "mdv0"}),
        on=["sid", "prev"],
        how="left",
    ).join(
        px.select("sid", "session", pl.col("close_tr").alias("tr1")),
        on=["sid", "session"],
        how="left",
    )
    m = m.with_columns(_tier_cost_expr(cfg, "mdv0").alias("c"))
    out = m.group_by("session").agg(
        pl.len().alias("members"),
        ((pl.col("tr1") / pl.col("tr0")) - 1.0)
        .filter(pl.col("tr0").is_not_null() & pl.col("tr1").is_not_null())
        .mean()
        .alias("gross_ret"),
        pl.col("c").mean().alias("cost_bps"),
    )
    base = pl.DataFrame({"session": list(own)}, schema={"session": pl.Date})
    return (
        base.join(out, on="session", how="left")
        .with_columns(
            pl.col("members").fill_null(0).cast(pl.Int64),
            pl.col("gross_ret").fill_null(0.0),
            pl.col("cost_bps").fill_null(0.0),
        )
        .sort("session")
    )


def _with_successors(sids: set[str], succ: Mapping[str, str]) -> set[str]:
    """`sids` plus their D-032 successor chains."""
    out = set(sids)
    todo = [s for s in sids if s in succ]
    while todo:
        n = succ[todo.pop()]
        if n not in out:
            out.add(n)
            if n in succ:
                todo.append(n)
    return out


def load_market(
    store: Store,
    strategy: Any,
    cfg: EngineConfig,
    start: dt.date,
    end: dt.date,
    *,
    unlock: Any = None,
    benchmark: str = "SPY",
    gate_hash: str | None = None,
) -> Market:
    """Stream the store's year chunks of [start, end] once (same chunks, warm-up and inputs as
    the engine) and keep only what the baselines read. Peak memory ≈ one chunk + the kept
    numeric columns of universe sids. `gate_hash`: the strategy hash the store's holdout read
    check binds to (default: `strategy`'s own; an ensemble's union market passes the ensemble
    strategy hash its unlock was issued for)."""
    strat = engine_strategy(strategy)
    plan = Plan.of(strat)
    warm = max(strat.warmup_sessions, cfg.warmup_sessions)
    shash = gate_hash or strategy_hash(strat, cfg)  # type: ignore[arg-type]
    cal = list(store.sessions())
    prev_of = {b: a for a, b in zip(cal, cal[1:], strict=False)}
    parts: list[pl.DataFrame] = []
    unis: list[pl.DataFrame] = []
    ews: list[pl.DataFrame] = []
    bench: list[pl.DataFrame] = []
    acts: list[pl.DataFrame] = []
    sessions: list[dt.date] = []
    ever: set[str] = set()
    succ_of = successor_map(store.successors())
    prev_members = pl.DataFrame(schema={"sid": pl.Utf8, "session": pl.Date})
    history = CaHistory(store, start, end, unlock, shash)
    for chunk in store.iter_chunks(
        start, end, warm, unlock, shash, min_factor=cfg.dividend_min_factor
    ):
        inputs = history.attach(SimInputs.from_chunk(chunk, cfg))
        own = list(inputs.sessions)
        sessions += own
        acts.append(chunk.actions.select("session", "sid", "kind", "value", "date"))
        del chunk
        uni = _universe_panel(strat, inputs, plan)
        frame = inputs.strategy_frame()
        ews.append(_ew_rows(frame, uni, prev_members, prev_of, own, cfg))
        bench.append(_bench_rows(frame, own[0], benchmark))
        del frame
        prev_members = uni.filter(pl.col("u") & (pl.col("session") == own[-1])).select(
            "sid", "session"
        )
        ever |= set(uni.filter(pl.col("u"))["sid"].unique().to_list())
        ever = _with_successors(ever, succ_of)  # D-032 continuations need their bars
        keep = pl.Series("sid", sorted(ever), dtype=pl.Utf8)
        p = inputs.panel.filter(pl.col("sid").is_in(keep.implode())).select(
            "sid",
            "session",
            "open",
            "close",
            pl.col("mdv20_usd").cast(pl.Float64).fill_null(float("nan")).alias("mdv"),
            pl.when((pl.col("S") > 0) & pl.col("adv20_sh_sa").is_not_null())
            .then(pl.col("adv20_sh_sa") * pl.col("S"))
            .otherwise(float("nan"))
            .alias("adv"),
        )
        parts.append(p)
        unis.append(uni.filter(pl.col("u")).select("sid", "session"))
        del inputs, uni
    if not sessions:
        raise ValueError(f"no sessions in {start}..{end}")
    sids = tuple(sorted(ever))
    kidx = {s: k for k, s in enumerate(sids)}
    sidx = {d: i for i, d in enumerate(sessions)}
    rows = pl.concat(parts) if parts else pl.DataFrame()
    del parts
    sid_map = pl.DataFrame({"sid": list(sids), "k": np.arange(len(sids), dtype=np.int32)})
    ses_map = pl.DataFrame(
        {"session": sessions, "i": np.arange(len(sessions), dtype=np.int32)},
        schema={"session": pl.Date, "i": pl.Int32},
    )
    rows = rows.join(sid_map, on="sid").join(ses_map, on="session").sort(["i", "k"])
    grid = np.full((len(sessions), len(sids)), -1, dtype=np.int32)
    grid[rows["i"].to_numpy(), rows["k"].to_numpy()] = np.arange(rows.height, dtype=np.int32)
    has_bars = np.zeros(len(sessions), dtype=bool)
    has_bars[rows["i"].unique().to_numpy()] = True
    u = pl.concat(unis).join(sid_map, on="sid").join(ses_map, on="session").sort(["i", "k"])
    ui, uk = u["i"].to_numpy(), u["k"].to_numpy()
    cuts = np.searchsorted(ui, np.arange(len(sessions) + 1))
    universe = tuple(uk[cuts[j] : cuts[j + 1]].astype(np.int32) for j in range(len(sessions)))
    # applied actions of market sids, splits before dividends (engine `_actions_by_session`)
    a = (
        pl.concat(acts)
        .filter(pl.col("sid").is_in(list(sids)))
        .with_columns((pl.col("kind") != "split").alias("_o"))
        .sort(["session", "sid", "_o", "date"])
    )
    actions: dict[int, dict[int, list[tuple[str, float]]]] = {}
    for d, s, kind, value in a.select("session", "sid", "kind", "value").iter_rows():
        if d in sidx:
            actions.setdefault(sidx[d], {}).setdefault(kidx[s], []).append((kind, float(value)))
    delisted = {kidx[s]: d for s, d in store.delist_info().iter_rows() if s in kidx}
    succ = {kidx[s]: kidx.get(n, -1) for s, n in succ_of.items() if s in kidx}
    classes = store.delist_classifier()
    first = sessions[0]
    return Market(
        sessions=tuple(sessions),
        prev_session=prev_of.get(first),
        sids=sids,
        grid=grid,
        open=rows["open"].to_numpy().astype(np.float64),
        close=rows["close"].to_numpy().astype(np.float64),
        mdv=rows["mdv"].to_numpy().astype(np.float64),
        adv=rows["adv"].to_numpy().astype(np.float64),
        has_bars=has_bars,
        universe=universe,
        actions={i: {k: tuple(v) for k, v in m.items()} for i, m in actions.items()},
        delisted=delisted,
        successor=succ,
        delist_class=classes,
        ew=pl.concat(ews).sort("session"),
        bench=pl.concat(bench).unique("session", keep="first").sort("session"),
    )


# --------------------------------------------------------------------------- picks


@dataclass(frozen=True)
class Picks:
    """Random entries of one seed. Arrays aligned, sorted by (session, rank): `sess` signal
    session index, `sid` sid index, `frac` size fraction of equity at the signal close,
    `max_hold` per-row override (−1 = none, e.g. rebalance picks)."""

    kind: str
    index: int
    seed: int
    sess: np.ndarray
    sid: np.ndarray
    frac: np.ndarray
    max_hold: np.ndarray

    def __len__(self) -> int:
        return int(self.sess.shape[0])

    def frame(self, m: Market) -> pl.DataFrame:
        """`session, sid, score, size_frac, max_hold` rows for `RandomPicksStrategy`
        (score = rank within the session, 0-based, so the engine keeps the pick order)."""
        sess = self.sess.astype(np.int64)
        rank = np.zeros(len(self), dtype=np.float64)
        if len(self):
            starts = np.r_[0, np.flatnonzero(np.diff(sess)) + 1]
            counts = np.diff(np.r_[starts, len(self)])
            rank = (np.arange(len(self)) - np.repeat(starts, counts)).astype(np.float64)
        mh = [None if h < 0 else int(h) for h in self.max_hold.tolist()]
        return pl.DataFrame(
            {
                "session": [m.sessions[i] for i in sess.tolist()],
                "sid": [m.sids[k] for k in self.sid.tolist()],
                "score": rank,
                "size_frac": self.frac.astype(np.float64),
                "max_hold": mh,
            },
            schema={
                "session": pl.Date,
                "sid": pl.Utf8,
                "score": pl.Float64,
                "size_frac": pl.Float64,
                "max_hold": pl.Int32,
            },
        )


UNLIMITED_SLOTS = 1_000_000


@dataclass(frozen=True)
class SimRules:
    """Portfolio rules the random portfolio shares with the strategy (`PortfolioSpec`)."""

    short: bool = False
    rebalance: str = "daily"
    max_positions: int = 10
    max_position: float = 1.0
    max_new_per_day: int | None = None
    max_gross: float | None = None
    top_n: int | None = None
    hold_rank: int | None = None

    @classmethod
    def of(
        cls, pf: PortfolioSpec, *, rebalance: bool | None = None, matched: bool = False
    ) -> SimRules:
        """The strategy's rules. `rebalance=False`: signal mode. `matched=True` (trade-matched
        random portfolios): no slot and no per-day cap — the matched trade list already obeys
        the strategy's, and re-applying them drops trades (a 0-session hold becomes 1); the
        position, gross and cash caps still apply."""
        rb = pf.rebalance if rebalance is None or rebalance else "daily"
        assert pf.max_position is not None
        return cls(
            short=pf.direction == "short",
            rebalance=rb,
            max_positions=UNLIMITED_SLOTS if matched else pf.max_positions,
            max_position=pf.max_position,
            max_new_per_day=None if matched else pf.max_new_per_day,
            max_gross=pf.max_gross,
            top_n=pf.top_n if rb != "daily" else None,
            hold_rank=pf.hold_rank if rb != "daily" else None,
        )

    def portfolio_spec(self) -> PortfolioSpec:
        return PortfolioSpec(
            direction="short" if self.short else "long",
            max_positions=self.max_positions,
            max_position=self.max_position,
            rebalance=self.rebalance,  # type: ignore[arg-type]
            top_n=self.top_n,
            hold_rank=self.hold_rank,
            max_new_per_day=self.max_new_per_day,
            max_gross=self.max_gross,
        )


class RandomPicksStrategy:
    """Engine `PanelStrategy` emitting a seed's picks: `u = c = e` on the pick rows with
    `score` = rank, `size_frac` = matched fraction, `max_hold` = per-row override. Sizing
    `target_vol` (`min(size_frac, max_position)·equity`), no stops/targets. Used to run a
    seed through the full engine (validation of `simulate_picks`)."""

    version = "1"

    def __init__(
        self,
        name: str,
        picks: pl.DataFrame,
        rules: SimRules,
        params: Mapping[str, Any],
        warmup_sessions: int,
    ) -> None:
        self.name = name
        self.display_name = name
        self._picks = picks
        self._rules = rules
        self._params = dict(params)
        self.warmup_sessions = warmup_sessions
        self.rule_text = f"random baseline {name}: {len(picks)} picks (see params)"

    @property
    def params(self) -> Mapping[str, Any]:
        return self._params

    def validate(self, cfg: EngineConfig) -> None:
        return None

    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        keys = chunk.select(pl.col("sid").cast(pl.Utf8), pl.col("session").cast(pl.Date))
        picks = self._picks.filter(pl.col("session") >= ctx.first_signal_session)
        out = (
            quiet_rows(keys)
            .drop("score", "size_frac", "max_hold")
            .join(picks, on=["session", "sid"], how="left", maintain_order="left")
        )
        on = pl.col("score").is_not_null()
        return (
            out.with_columns(on.alias("u"), on.alias("c"), on.alias("e"))
            .select(list(PANEL_COLUMNS))
            .cast(PANEL_COLUMNS)
            .sort(["session", "sid"])
        )

    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        return None

    def exit_spec(self) -> ExitSpec:
        return ExitSpec()

    def sizing_spec(self) -> SizingSpec:
        return SizingSpec("target_vol")

    def portfolio_spec(self) -> PortfolioSpec:
        return self._rules.portfolio_spec()


# --------------------------------------------------------------------------- simulator


@dataclass(frozen=True)
class FastTrade:
    """One closed round trip of `simulate_picks` (indices into the market)."""

    sid: int
    signal_i: int
    entry_i: int
    exit_i: int
    shares_entry: int
    entry_fill: float
    exit_ref: float
    exit_fill: float
    exit_reason: str
    net_pnl: float
    entry_notional: float
    entry_sid: int  # differs from `sid` after a D-032 rename continuation

    @property
    def holding_sessions(self) -> int:
        return self.exit_i - self.entry_i


@dataclass(frozen=True)
class FastResult:
    equity: list[float]
    trades: list[FastTrade]
    counters: Counter[str]


class _Pos:
    __slots__ = (
        "sid",
        "entry_sid",
        "signal_i",
        "entry_i",
        "shares_entry",
        "entry_fill",
        "entry_comm",
        "shares",
        "last_close",
        "last_bar_i",
        "last_mdv",
        "last_adv",
        "max_hold",
        "exiting",
        "reason",
        "missing",
        "rate",
        "borrow",
        "divs",
    )

    def __init__(self, **kw: Any) -> None:
        for k, v in kw.items():
            setattr(self, k, v)


class _Pending:
    __slots__ = ("sid", "signal_i", "target", "mdv", "adv", "max_hold", "rate")

    def __init__(
        self,
        sid: int,
        signal_i: int,
        target: float,
        mdv: float | None,
        adv: float | None,
        max_hold: int | None,
        rate: float,
    ) -> None:
        self.sid, self.signal_i, self.target = sid, signal_i, target
        self.mdv, self.adv, self.max_hold, self.rate = mdv, adv, max_hold, rate


def _group(picks: Picks) -> dict[int, list[tuple[int, float, int]]]:
    out: dict[int, list[tuple[int, float, int]]] = {}
    for i, k, f, h in zip(
        picks.sess.tolist(),
        picks.sid.tolist(),
        picks.frac.tolist(),
        picks.max_hold.tolist(),
        strict=True,
    ):
        out.setdefault(i, []).append((k, f, h))
    return out


def simulate_picks(m: Market, picks: Picks, rules: SimRules, cfg: EngineConfig) -> FastResult:
    """Run one seed's picks with the engine's daily-mode rules (module docstring)."""
    cash = float(cfg.initial_cash)
    pos: dict[int, _Pos] = {}
    pending: list[_Pending] = []
    equity: list[float] = []
    trades: list[FastTrade] = []
    cnt: Counter[str] = Counter()
    by_sess = _group(picks)
    short = rules.short
    side_in, side_out = ("sell", "buy") if short else ("buy", "sell")
    borrow_mult = getattr(cfg, "cost_multiplier", 1.0)
    grid, o_, c_, mdv_, adv_ = m.grid, m.open, m.close, m.mdv, m.adv
    n = m.n_sessions

    def comm_in(k: int, notional: float) -> float:
        return costs.commission(k, notional, side_in, cfg).total  # type: ignore[arg-type]

    def close(p: _Pos, i: int, ref: float, reason: str) -> None:
        nonlocal cash
        if short:
            q = -p.shares
            ref = max(ref, 0.0)
            if ref > 0:
                cb = costs.cost_bps(ref, p.last_mdv, q, p.last_adv, cfg)  # type: ignore[arg-type]
                fill = costs.fill_price(ref, "buy", cb.total)
                fees = costs.commission(q, q * fill, "buy", cfg).total  # type: ignore[arg-type]
            else:
                fill = fees = 0.0
            cash -= q * fill + fees
            net = p.shares * fill - fees - (p.shares_entry * p.entry_fill + p.entry_comm)
            net += p.divs - p.borrow
        else:
            if ref > 0:
                cb = costs.cost_bps(ref, p.last_mdv, p.shares, p.last_adv, cfg)  # type: ignore[arg-type]
                fill = costs.fill_price(ref, "sell", cb.total)
                proceeds = p.shares * fill
                fees = costs.commission(p.shares, proceeds, "sell", cfg).total  # type: ignore[arg-type]
            else:
                ref = fill = proceeds = fees = 0.0
            cash += proceeds - fees
            net = proceeds - fees - (p.shares_entry * p.entry_fill + p.entry_comm) + p.divs
        del pos[p.sid]
        trades.append(
            FastTrade(
                p.sid,
                p.signal_i,
                p.entry_i,
                i,
                p.shares_entry,
                p.entry_fill,
                ref,
                fill,
                reason,
                net,
                abs(p.shares_entry * p.entry_fill),
                p.entry_sid,
            )
        )

    def close_stale(p: _Pos, i: int, kind: str) -> None:
        cls = m.delist_class.class_at(m.sids[p.sid], m.sessions[i])
        if short:
            ref = p.last_close * cfg.short_cover_mult(cls)
        else:
            ref = p.last_close * (1.0 - cfg.delist_haircut(cls))
        close(p, i, ref, f"{kind}_{cls}")

    def fill_entry(pe: _Pending, i: int, acts: Mapping[int, Sequence[tuple[str, float]]]) -> None:
        nonlocal cash
        if pe.sid in pos:
            cnt["skipped_already_held"] += 1
            return
        r = int(grid[i, pe.sid])
        if r < 0:
            cnt["unfilled_no_bar"] += 1
            return
        ref = float(o_[r])
        ratio = math.prod(v for k, v in acts.get(pe.sid, ()) if k == "split")
        adv = None if pe.adv is None else pe.adv * ratio
        cap = math.floor(cfg.max_participation * adv) if adv is not None and adv > 0 else 0
        if short:
            shares, _ = fills.size_entry(pe.target, ref, adv, math.inf, comm_in, cfg)
            if shares < 1:
                cnt["too_small"] += 1
                return
            cb = costs.cost_bps(ref, pe.mdv, shares, adv, cfg)
            fill = costs.fill_price(ref, "sell", cb.total)
            if not fill > 0:
                cnt["too_small"] += 1
                return
            commission = comm_in(shares, shares * fill)
            cash += shares * fill - commission
            signed = -shares
        else:
            n0 = max(0, min(math.floor(pe.target / ref), cap))
            cb0 = costs.cost_bps(ref, pe.mdv, n0, adv, cfg)
            fill0 = costs.fill_price(ref, "buy", cb0.total)
            shares, evs = fills.size_entry(pe.target, fill0, adv, cash, comm_in, cfg)
            for e in evs:
                cnt[e] += 1
            if shares < 1:
                return
            cb = costs.cost_bps(ref, pe.mdv, shares, adv, cfg)
            fill = costs.fill_price(ref, "buy", cb.total)
            commission = comm_in(shares, shares * fill)
            if shares * fill + commission > cash:  # pragma: no cover - engine fallback
                fill = fill0
                commission = comm_in(shares, shares * fill)
            cash -= shares * fill + commission
            signed = shares
        pos[pe.sid] = _Pos(
            sid=pe.sid,
            entry_sid=pe.sid,
            signal_i=pe.signal_i,
            entry_i=i,
            shares_entry=signed,
            entry_fill=fill,
            entry_comm=commission,
            shares=float(signed),
            last_close=ref,
            last_bar_i=i,
            last_mdv=pe.mdv,
            last_adv=adv,
            max_hold=pe.max_hold,
            exiting=False,
            reason=None,
            missing=0,
            rate=pe.rate,
            borrow=0.0,
            divs=0.0,
        )

    def queue(chosen: Iterable[tuple[int, float, int]], i: int, eq: float) -> None:
        gross = math.fsum(abs(p.shares * p.last_close) for p in pos.values() if not p.exiting)
        limit = None if rules.max_gross is None else rules.max_gross * eq * (1.0 + 1e-9)
        for k, f, h in chosen:
            r = int(grid[i, k])
            mdv, adv = _f(mdv_[r]), _f(adv_[r])
            rate = 0.0
            if short:
                got, _ = shortable(_f(c_[r]), mdv, cfg)
                if got is None:
                    cnt["not_shortable"] += 1
                    continue
                rate = got
            ff = _f(f)
            if ff is None or ff <= 0:
                cnt["size_unavailable"] += 1
                continue
            target = min(ff, rules.max_position) * eq
            if limit is not None and gross + target > limit:
                cnt["gross_limited"] += 1
                continue
            gross += target
            pending.append(_Pending(k, i, target, mdv, adv, None if h < 0 else int(h), rate))

    prev = m.prev_session
    for i, d in enumerate(m.sessions):
        g = grid[i]
        acts = m.actions.get(i, {})
        # 0. D-032 rename continuation (D-050 basis check, else stale close)
        renamed: dict[int, int] = {}
        for k in sorted(pos):
            nxt = m.successor.get(k)
            if g[k] >= 0 or nxt is None or nxt < 0 or g[nxt] < 0 or nxt in pos:
                continue
            p = pos[k]
            if not rename_basis_ok(p.last_close, float(o_[g[nxt]]), acts, k, nxt):  # type: ignore[arg-type]
                cnt["rename_basis_mismatch"] += 1
                close_stale(p, i, "stale")
                continue
            del pos[k]
            p.sid = nxt
            pos[nxt] = p
            renamed[nxt] = k
            cnt["rename_continuation"] += 1
        # 1. corporate actions of held sids (a renamed one also takes the old sid's)
        for k in sorted(pos):
            evs = list(acts.get(k, ()))
            if k in renamed:
                old = list(acts.get(renamed[k], ()))
                evs = old + [e for e in evs if e not in old]
                evs.sort(key=lambda e: e[0] != "split")
            for kind, v in evs:
                p = pos[k]
                if kind == "split":
                    p.shares *= v
                    p.last_close /= v
                    if p.last_adv is not None:
                        p.last_adv *= v
                else:
                    amount = p.shares * v
                    cash += amount
                    p.divs += amount
        # 2. pending exits at the open
        for k in sorted(pos):
            p = pos[k]
            if p.exiting and g[k] >= 0:
                close(p, i, float(o_[g[k]]), p.reason or "time")
        # 3. pending entries at the open, rank order
        pend, pending = pending, []
        for pe in pend:
            fill_entry(pe, i, acts)
        # 5. missing bars
        for k in sorted(pos):
            if g[k] >= 0:
                continue
            p = pos[k]
            nxt = m.successor.get(k)
            if nxt is not None and nxt not in pos and i - p.last_bar_i <= SUCCESSOR_MAX_GAP:
                p.missing += 1
                cnt["rename_wait_sessions"] += 1
                continue
            p.missing += 1
            dl = m.delisted.get(k)
            if dl is not None and dl <= d:
                close_stale(p, i, "delist")
            elif p.missing >= cfg.stale_exit_sessions:
                close_stale(p, i, "stale")
        # 6. close
        held = sorted(pos)
        for k in held:
            r = g[k]
            if r >= 0:
                p = pos[k]
                p.last_close = float(c_[r])
                p.last_bar_i = i
                p.missing = 0
                mv, av = _f(mdv_[r]), _f(adv_[r])
                if mv is not None:
                    p.last_mdv = mv
                if av is not None:
                    p.last_adv = av
        if short:
            for k in held:
                p = pos[k]
                if p.shares < 0 and p.rate > 0:
                    fee = abs(p.shares) * p.last_close * p.rate / 252.0 * borrow_mult
                    p.borrow += fee
                    cash -= fee
        pv = sum(pos[k].shares * pos[k].last_close for k in held)
        eq = cash + pv
        equity.append(eq)
        margin = False
        if short and held:
            sv = math.fsum(-pos[k].shares * pos[k].last_close for k in held if pos[k].shares < 0)
            if not (eq > 0 and sv <= cfg.short_margin_max_ratio * eq):
                margin = True
                cnt["margin_call"] += 1
                for k in held:
                    pos[k].exiting = True
                    pos[k].reason = "margin_call"
        for k in held:
            p = pos[k]
            if not p.exiting and p.max_hold is not None and i - p.entry_i >= p.max_hold:
                p.exiting = True
        if m.has_bars[i] and not margin and is_rebalance_session(prev, d, rules.rebalance):
            day = by_sess.get(i)
            if rules.rebalance == "daily":
                if day:
                    sig = day
                    if rules.max_new_per_day is not None:
                        eligible = [x for x in sig if x[0] not in pos]
                        if len(eligible) > rules.max_new_per_day:
                            cnt["dropped_new_per_day"] += len(eligible) - rules.max_new_per_day
                            sig = eligible[: rules.max_new_per_day]
                    free = max(0, rules.max_positions - len(held))
                    eligible = [x for x in sig if x[0] not in pos]
                    cnt["dropped_held"] += len(sig) - len(eligible)
                    cnt["dropped_slots"] += max(0, len(eligible) - free)
                    queue(eligible[:free], i, eq)
            else:
                assert rules.top_n is not None and rules.hold_rank is not None
                cnt["rebalance_sessions"] += 1
                cand = day or []
                rank_of = {x[0]: j + 1 for j, x in enumerate(cand)}
                exiting = {k for k in held if pos[k].exiting}
                for k in held:
                    if k in exiting:
                        continue
                    rk = rank_of.get(k)
                    if rk is None or rk > rules.hold_rank:
                        pos[k].exiting = True
                        pos[k].reason = "rebalance_out"
                        exiting.add(k)
                n_new = min(rules.top_n, rules.max_positions) - (len(held) - len(exiting))
                if rules.max_new_per_day is not None:
                    n_new = min(n_new, rules.max_new_per_day)
                eligible = [x for x in cand if x[0] not in pos]
                queue(eligible[: max(0, n_new)], i, eq)
        prev = d
    # finish (§8.7, D-051)
    last = n - 1
    for k in sorted(pos):
        p = pos[k]
        if p.last_bar_i < last:
            cnt["end_of_period_stale"] += 1
            close_stale(p, last, "stale")
        else:
            close(p, last, p.last_close, "end_of_period")
    cnt["pending_dropped_end_of_period"] += len(pending)
    return FastResult(equity, trades, cnt)


# --------------------------------------------------------------------------- validation


@dataclass(frozen=True)
class Comparison:
    """Fast simulator vs full engine for one seed."""

    seed_index: int
    n_trades_fast: int
    n_trades_engine: int
    same_decisions: bool  # identical (sid, signal, entry, exit, shares, reason) sequences
    max_equity_rel_diff: float
    max_fill_rel_diff: float
    counters: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def compare(
    m: Market, fast: FastResult, trades: Sequence[Any], equity: Sequence[float], seed_index: int
) -> Comparison:
    """Compare a fast result with an engine run's `TradeRecord`s and equity values."""
    key_f = [
        (
            m.sids[t.sid],
            m.sessions[t.signal_i],
            m.sessions[t.entry_i],
            m.sessions[t.exit_i],
            int(t.shares_entry),
            t.exit_reason,
        )
        for t in fast.trades
    ]
    key_e = [
        (
            t.sid,
            t.signal_session,
            t.entry_session,
            t.exit_session,
            int(t.shares_entry),
            t.exit_reason,
        )
        for t in trades
    ]
    same = key_f == key_e
    eq = max((_rel(a, b) for a, b in zip(fast.equity, equity, strict=False)), default=0.0)
    if len(fast.equity) != len(equity):
        eq = math.inf
    fd = 0.0
    if same:
        for a, b in zip(fast.trades, trades, strict=True):
            fd = max(fd, _rel(a.entry_fill, b.entry_fill), _rel(a.exit_fill, b.exit_fill))
    return Comparison(seed_index, len(fast.trades), len(trades), same, eq, fd, dict(fast.counters))


__all__ = [
    "Comparison",
    "FastResult",
    "FastTrade",
    "Market",
    "Picks",
    "RandomPicksStrategy",
    "SimRules",
    "compare",
    "load_market",
    "simulate_picks",
]
