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

Rules the fast simulator cannot express (`fast_expressible`: long_short, next_close
fills, hedge, vol target, re-weighting, `weight` sizing) run their seeds through the full
engine instead (`simulate_batch`: one pass over the chunks for all seeds, the base rule's
panel built once per chunk, `BasePanels`), with `RandomRankStrategy` (rebalance mode: the
rule's own panel with random ranks) or `RandomPicksStrategy` (matched picks per leg, the
rule's execution and hedge).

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
import hashlib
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
    ExitSpec,
    HedgeSpec,
    PanelContext,
    PortfolioSpec,
    SizingSpec,
    panel_schema,
    quiet_rows,
    required_extensions,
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
    # baseline (`load_market(legs=True)`, long_short rules): per session, sorted sid indices of
    # the rule's long candidates `c` / short candidates `c_s` (None: not loaded)
    cand_long: tuple[np.ndarray, ...] | None = None
    cand_short: tuple[np.ndarray, ...] | None = None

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


def _universe_panel(
    strategy: Any, inputs: SimInputs, plan: Plan, legs: bool = False
) -> pl.DataFrame:
    """`sid, session, u` (plus `c, c_s` with `legs`) of the chunk's own sessions from the
    rule's own `prepare` (the evaluator's panel cache serves it when warm;
    `prepare_with_state` for stateful exits so the same cache entry is used)."""
    frame = inputs.strategy_frame()
    if isinstance(strategy, M1PanelAdapter):
        strategy.bind(inputs.attrs)
    ctx = panel_context(inputs, frame)  # same context as the engine (M7 §8 split history)
    with_state = getattr(strategy, "prepare_with_state", None) if plan.has_state_exit else None
    panel = with_state(frame, ctx) if with_state is not None else strategy.prepare(frame, ctx)
    cols = ["sid", "session", "u"]
    if legs:
        cols += ["c", "c_s"] if "c_s" in panel.columns else ["c"]
    return panel.select(cols).filter(pl.col("session") >= inputs.sessions[0])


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
    legs: bool = False,
) -> Market:
    """Stream the store's year chunks of [start, end] once (same chunks, warm-up and inputs as
    the engine) and keep only what the baselines read. Peak memory ≈ one chunk + the kept
    numeric columns of universe sids. `gate_hash`: the strategy hash the store's holdout read
    check binds to (default: `strategy`'s own; an ensemble's union market passes the ensemble
    strategy hash its unlock was issued for). `legs`: also keep the rule's
    per-session long / short candidate sets (`Market.cand_long` / `cand_short`)."""
    strat = engine_strategy(strategy)
    plan = Plan.of(strat)
    warm = max(strat.warmup_sessions, cfg.warmup_sessions)
    shash = gate_hash or strategy_hash(strat, cfg)  # type: ignore[arg-type]
    cal = list(store.sessions())
    prev_of = {b: a for a, b in zip(cal, cal[1:], strict=False)}
    parts: list[pl.DataFrame] = []
    unis: list[pl.DataFrame] = []
    cls_: list[pl.DataFrame] = []
    css: list[pl.DataFrame] = []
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
        uni = _universe_panel(strat, inputs, plan, legs)
        if legs:
            cls_.append(uni.filter(pl.col("c")).select("sid", "session"))
            if "c_s" in uni.columns:
                css.append(uni.filter(pl.col("c_s")).select("sid", "session"))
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

    def per_session(parts_: list[pl.DataFrame]) -> tuple[np.ndarray, ...]:
        u = pl.concat(parts_).join(sid_map, on="sid").join(ses_map, on="session")
        u = u.sort(["i", "k"])
        ui, uk = u["i"].to_numpy(), u["k"].to_numpy()
        cuts = np.searchsorted(ui, np.arange(len(sessions) + 1))
        return tuple(uk[cuts[j] : cuts[j + 1]].astype(np.int32) for j in range(len(sessions)))

    universe = per_session(unis)
    empty = pl.DataFrame(schema={"sid": pl.Utf8, "session": pl.Date})
    cand_long = per_session(cls_ + [empty]) if legs else None
    cand_short = per_session(css + [empty]) if legs else None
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
        cand_long=cand_long,
        cand_short=cand_short,
    )


# --------------------------------------------------------------------------- picks


@dataclass(frozen=True)
class Picks:
    """Random entries of one seed. Arrays aligned, sorted by (session, rank): `sess` signal
    session index, `sid` sid index, `frac` size fraction of equity at the signal close,
    `max_hold` per-row override (−1 = none, e.g. rebalance picks). `short` (two-sided
    picks only): per-row leg flag; None = every row on the rules' single side."""

    kind: str
    index: int
    seed: int
    sess: np.ndarray
    sid: np.ndarray
    frac: np.ndarray
    max_hold: np.ndarray
    short: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.sess.shape[0])

    def frame(self, m: Market) -> pl.DataFrame:
        """`session, sid, score, size_frac, max_hold` (+ `short` for sided picks) rows for
        `RandomPicksStrategy` (score = rank within the session, 0-based, so the engine keeps
        the pick order)."""
        sess = self.sess.astype(np.int64)
        rank = np.zeros(len(self), dtype=np.float64)
        if len(self):
            starts = np.r_[0, np.flatnonzero(np.diff(sess)) + 1]
            counts = np.diff(np.r_[starts, len(self)])
            rank = (np.arange(len(self)) - np.repeat(starts, counts)).astype(np.float64)
        mh = [None if h < 0 else int(h) for h in self.max_hold.tolist()]
        data: dict[str, Any] = {
            "session": [m.sessions[i] for i in sess.tolist()],
            "sid": [m.sids[k] for k in self.sid.tolist()],
            "score": rank,
            "size_frac": self.frac.astype(np.float64),
            "max_hold": mh,
        }
        schema: dict[str, Any] = {
            "session": pl.Date,
            "sid": pl.Utf8,
            "score": pl.Float64,
            "size_frac": pl.Float64,
            "max_hold": pl.Int32,
        }
        if self.short is not None:
            data["short"] = self.short.astype(bool)
            schema["short"] = pl.Boolean
        return pl.DataFrame(data, schema=schema)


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
    # -- baseline: carried to the full engine only (`simulate_picks` refuses them)
    long_short: bool = False  # two legs; picks carry `Picks.short`
    max_short_positions: int | None = None
    execution: str = "next_open"
    exit_execution: str | None = None
    hedge: HedgeSpec | None = None

    @classmethod
    def of(
        cls, pf: PortfolioSpec, *, rebalance: bool | None = None, matched: bool = False
    ) -> SimRules:
        """The strategy's rules. `rebalance=False`: signal mode. `matched=True` (trade-matched
        random portfolios): no slot and no per-day cap — the matched trade list already obeys
        the strategy's, and re-applying them drops trades (a 0-session hold becomes 1); the
        position, gross and cash caps still apply. baseline: a long_short rule keeps both legs
        (`long_short`; `short` stays False), and execution / exit_execution / hedge are carried
        (the fast simulator refuses them, `fast_expressible`)."""
        rb = pf.rebalance if rebalance is None or rebalance else "daily"
        assert pf.max_position is not None
        two = pf.direction == "long_short"
        n_short = pf.max_short_positions if two else None
        return cls(
            short=pf.direction == "short",
            rebalance=rb,
            max_positions=UNLIMITED_SLOTS if matched else pf.max_positions,
            max_position=pf.max_position,
            max_new_per_day=None if matched else pf.max_new_per_day,
            max_gross=pf.max_gross,
            top_n=pf.top_n if rb != "daily" else None,
            hold_rank=pf.hold_rank if rb != "daily" else None,
            long_short=two,
            max_short_positions=UNLIMITED_SLOTS if matched and two else n_short,
            execution=pf.execution,
            exit_execution=pf.exit_execution,
            hedge=pf.hedge,
        )

    @property
    def fast_ok(self) -> bool:
        """`simulate_picks` expresses these rules (one side, open fills, no hedge)."""
        return (
            not self.long_short
            and self.execution == "next_open"
            and self.exit_execution in (None, "next_open")
            and self.hedge is None
        )

    def portfolio_spec(self) -> PortfolioSpec:
        return PortfolioSpec(
            direction="long_short" if self.long_short else "short" if self.short else "long",
            max_positions=self.max_positions,
            max_position=self.max_position,
            rebalance=self.rebalance,  # type: ignore[arg-type]
            top_n=self.top_n,
            hold_rank=self.hold_rank,
            max_new_per_day=self.max_new_per_day,
            max_gross=self.max_gross,
            max_short_positions=self.max_short_positions if self.long_short else None,
            execution=self.execution,  # type: ignore[arg-type]
            exit_execution=self.exit_execution,  # type: ignore[arg-type]
            hedge=self.hedge,
        )


def fast_expressible(pf: PortfolioSpec, sizing: SizingSpec) -> tuple[bool, tuple[str, ...]]:
    """(True, ()) iff `simulate_picks` can replay this rule's random baselines exactly: one
    direction, `next_open` fills, no hedge, no vol target, no re-weighting, no `weight`
    sizing. Otherwise (False, reasons): the baselines run through the full engine
    (`baseline_engine = "full"`)."""
    why: list[str] = []
    if pf.direction == "long_short":
        why.append("direction long_short")
    if pf.execution != "next_open":
        why.append(f"execution {pf.execution}")
    if pf.exit_execution not in (None, "next_open"):
        why.append(f"exit_execution {pf.exit_execution}")
    if pf.hedge is not None:
        why.append(f"hedge {pf.hedge.ticker}")
    if pf.vol_target is not None:
        why.append("vol_target")
    elif pf.reweight:
        why.append("reweight")
    if sizing.kind == "weight":
        why.append("weight sizing")
    return not why, tuple(why)


class RandomPicksStrategy:
    """Engine `PanelStrategy` emitting a seed's picks: `u = c = e` on the pick rows with
    `score` = rank, `size_frac` = matched fraction, `max_hold` = per-row override. Sizing
    `target_vol` (`min(size_frac, max_position)·equity`), no stops/targets. Used to run a
    seed through the full engine (validation of `simulate_picks`; baseline: the full-engine
    baselines of rules the fast simulator cannot express).

    With `rules.long_short` the picks carry a leg (`short` column): long picks set
    `c, e, score`, short picks `c_s, e_s, score_s`. With `rules.hedge` the panel carries the
    base rule's own `beta_h` (from `panels`, the base strategy's prepared panel), so the
    engine hedges the random book exactly as it hedges the rule's."""

    version = "1"

    def __init__(
        self,
        name: str,
        picks: pl.DataFrame,
        rules: SimRules,
        params: Mapping[str, Any],
        warmup_sessions: int,
        panels: BasePanels | None = None,
    ) -> None:
        self.name = name
        self.display_name = name
        self._picks = picks
        self._rules = rules
        self._params = dict(params)
        self._panels = panels
        if rules.hedge is not None and panels is None:
            raise ValueError("a hedged random baseline needs the base panels (beta_h)")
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
        if not self._rules.long_short:
            out = out.with_columns(on.alias("u"), on.alias("c"), on.alias("e"))
        else:
            lg = on & ~pl.col("short").fill_null(False)
            sh = on & pl.col("short").fill_null(False)
            out = out.with_columns(
                on.alias("u"),
                lg.alias("c"),
                lg.alias("e"),
                sh.alias("c_s"),
                sh.alias("e_s"),
                pl.when(sh).then(pl.col("score")).otherwise(None).alias("score_s"),
                pl.when(lg).then(pl.col("score")).otherwise(None).alias("score"),
            )
        ext = required_extensions(self.portfolio_spec(), self.sizing_spec())
        if "beta_h" in ext:
            assert self._panels is not None
            beta = self._panels.get(chunk, ctx).select("sid", "session", "beta_h")
            out = out.join(beta, on=["session", "sid"], how="left", maintain_order="left")
        schema = panel_schema(ext)
        return out.select(list(schema)).cast(schema).sort(["session", "sid"])  # type: ignore[arg-type]

    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        return None

    def exit_spec(self) -> ExitSpec:
        return ExitSpec()

    def sizing_spec(self) -> SizingSpec:
        return SizingSpec("target_vol")

    def portfolio_spec(self) -> PortfolioSpec:
        return self._rules.portfolio_spec()


# --------------------------------------------------------------------------- full engine


class BasePanels:
    """The base rule's own prepared panel of the current chunk, computed ONCE per chunk and
    shared by every seed's strategy (`RandomRankStrategy`, hedged `RandomPicksStrategy`).

    Keyed by the chunk's (first signal session, last calendar session, row count): a strategy
    asking for another chunk (e.g. a validation seed run through `run_backtest`) recomputes
    it (the evaluator's panel cache serves it when warm). Stateful-exit rules are prepared
    with `prepare_with_state` (same cache entry as the rule's own run), so the `_st_*` inputs
    of `state_exit` are kept. Also memoises the per-row random-hash keys of each leg's
    candidate rows (`keys`)."""

    def __init__(self, base: Any) -> None:
        self.base = engine_strategy(base)
        self.stateful = Plan.of(self.base).has_state_exit
        self._key: tuple[Any, ...] | None = None
        self._panel: pl.DataFrame | None = None
        self._keys: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._sks: dict[str, np.ndarray] = {}  # flag → sid keys of its rows
        self._spells: _Spells | None = None  # D-079 M-4 universe spells of the chunk
        self._sid_key: dict[str, int] = {}

    def get(self, frame: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        key = (ctx.first_signal_session, ctx.sessions[-1] if ctx.sessions else None, frame.height)
        if key != self._key or self._panel is None:
            fn = getattr(self.base, "prepare_with_state", None) if self.stateful else None
            self._panel = (fn or self.base.prepare)(frame, ctx)
            self._key = key
            self._keys, self._sks, self._spells = {}, {}, None
        return self._panel

    def keys(self, flag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(row indices of the current panel's `flag` rows, their session ordinals, their
        hash keys `mix(sid key ^ mix(session ordinal))`), for `random_scores`."""
        got = self._keys.get(flag)
        if got is None:
            assert self._panel is not None
            p = self._panel
            idx = np.flatnonzero(p.get_column(flag).fill_null(False).to_numpy())
            sub = p[idx]
            sids = sub.get_column("sid").to_list()
            for s in set(sids) - self._sid_key.keys():
                self._sid_key[s] = int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")
            sk = np.array([self._sid_key[s] for s in sids], dtype=np.uint64)
            day = np.array(
                [d.toordinal() for d in sub.get_column("session").to_list()], dtype=np.uint64
            )
            got = (idx, day.astype(np.int64), _mix64(sk ^ _mix64(day)))
            self._keys[flag] = got
            self._sks[flag] = sk
        return got

    def sid_keys(self, flag: str) -> np.ndarray:
        """The sid hash keys of the current panel's `flag` rows (as `keys`)."""
        self.keys(flag)
        return self._sks[flag]

    def spells(self, ctx: PanelContext) -> _Spells:
        """Seed-independent universe spells of the current panel (D-079 M-4), memoised per
        chunk: the `u` rows on signal sessions sorted by (sid, session)."""
        got = self._spells
        if got is None:
            assert self._panel is not None
            p = self._panel
            pos = {d: k for k, d in enumerate(ctx.sessions)}
            first = pos[ctx.first_signal_session]
            uu = p.get_column("u").fill_null(False).to_numpy()
            ss = p.get_column("session").to_list()
            sidx_all = np.array([pos.get(d, -1) for d in ss], dtype=np.int64)
            idx = np.flatnonzero(uu & (sidx_all >= first))
            sids = p.get_column("sid").to_list()
            for s_ in {sids[k] for k in idx.tolist()} - self._sid_key.keys():
                self._sid_key[s_] = int.from_bytes(hashlib.sha256(s_.encode()).digest()[:8], "big")
            sk = np.array([self._sid_key[sids[k]] for k in idx.tolist()], dtype=np.uint64)
            sidx = sidx_all[idx]
            order = np.lexsort((sidx, sk))
            idx, sk, sidx = idx[order], sk[order], sidx[order]
            day = np.array([ctx.sessions[k].toordinal() for k in sidx.tolist()], dtype=np.int64)
            n = len(idx)
            gstart = np.ones(n, dtype=bool)
            if n:
                gstart[1:] = sk[1:] != sk[:-1]
            brk = gstart.copy()
            if n:
                brk[1:] |= sidx[1:] != sidx[:-1] + 1
            prev_day = np.array([ctx.sessions[k - 1].toordinal() if k > 0 else -1
                                 for k in sidx.tolist()], dtype=np.int64)  # fmt: skip
            gend = np.ones(n, dtype=bool)
            if n:
                gend[:-1] = gstart[1:]
            last, fs = ctx.sessions[-1].toordinal(), ctx.first_signal_session.toordinal()
            got = _Spells(idx, sk, day, prev_day, gstart, brk, gend, last, fs)
            self._spells = got
        return got


@dataclass(frozen=True)
class _Spells:
    """`u` rows of one chunk sorted by (sid key, session): panel row index, sid key, session
    ordinal, previous calendar session's ordinal, first row of the sid in the chunk, spell
    start within the chunk (first row or a gap), last row of the sid in the chunk."""

    idx: np.ndarray
    sk: np.ndarray
    day: np.ndarray
    prev_day: np.ndarray
    gstart: np.ndarray
    brk: np.ndarray
    gend: np.ndarray
    last_day: int
    first_day: int


_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_GOLD = 0x9E3779B97F4A7C15
_MASK = (1 << 64) - 1


def _mix64(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser on a uint64 array (wrap-around arithmetic, platform-stable)."""
    x = x.astype(np.uint64, copy=True)
    with np.errstate(over="ignore"):
        x ^= x >> np.uint64(30)
        x *= _M1
        x ^= x >> np.uint64(27)
        x *= _M2
        x ^= x >> np.uint64(31)
    return x


def random_scores(keys: np.ndarray, seed: int, leg: int) -> np.ndarray:
    """Uniform [0, 1) scores, one per (seed, leg, sid, session) key: a pure hash, so a row's
    score never depends on row order or on which other rows exist (deterministic, chunking-
    invariant). Top 53 bits → exact float64."""
    salt = ((seed & _MASK) ^ ((leg + 1) * _GOLD)) & _MASK
    salt_arr = _mix64(np.array([salt], dtype=np.uint64))
    u = _mix64(keys ^ salt_arr[0])
    return (u >> np.uint64(11)).astype(np.float64) / float(1 << 53)


class RandomRankStrategy:
    """`random_select` of a rebalance-mode rule through the full engine: the base
    rule's own panel (`BasePanels`: universe, candidates `c`/`c_s`, weights, groups,
    `beta_h`, exit columns) with ONLY the ranking replaced — `score` (and `score_s`) become
    seeded hash scores (`random_scores`) on the candidate rows and `e`/`e_s` the per-session
    top `top_n` / `top_n_short` by that score (ties by sid). Exit / sizing / portfolio specs
    and `state_exit` are the base rule's, so per-leg counts, `hold_rank` buffers, weights,
    group caps, stops and rule exits, execution, hedge, vol target and re-weighting are the
    rule's; selection is the only thing randomised.

    D-079 (M-4): a name keeps its random score while it stays in the universe (`u` on
    consecutive sessions); on each session it is re-drawn with probability `redraw[leg]`
    (the strategy's realised turnover per rebalance spread over the rebalance interval), so
    the null turns over like the strategy instead of re-ranking from scratch every rebalance.
    Score of (sid, t) = the hash score of (sid, epoch), epoch = the spell start or the last
    re-draw ≤ t (pure hashes; the spell carried across chunks, so chunk-invariant).
    `redraw = None` → a fresh score every session (the pre-D-079 behaviour)."""

    version = "2"

    def __init__(
        self,
        name: str,
        panels: BasePanels,
        seed: int,
        params: Mapping[str, Any],
        redraw: Sequence[float] | None = None,
    ) -> None:
        self.name = name
        self.display_name = name
        self._panels = panels
        self._base = panels.base
        self._seed = seed
        self._params = dict(params)
        self.warmup_sessions = self._base.warmup_sessions
        self.rule_text = f"random baseline {name}: random ranks over the rule's candidates"
        pf = self._base.portfolio_spec()
        self._legs = [("c", "score", "e", pf.top_n, 0)]
        if pf.direction == "long_short":
            self._legs.append(("c_s", "score_s", "e_s", pf.top_n_short, 1))
        self._redraw = None if redraw is None else tuple(float(x) for x in redraw)
        # carried spells: [(chunk first day, chunk last day, {leg: {sid key: (day, epoch)}})]
        self._carry: list[tuple[int, int, dict[int, dict[int, tuple[int, int]]]]] = []

    def _epochs(self, ctx: PanelContext, n: int) -> dict[int, np.ndarray]:
        """Per leg: the epoch session ordinal of every panel row (0 = not a `u` row)."""
        assert self._redraw is not None
        sp = self._panels.spells(ctx)
        prior = [c for c in self._carry if c[1] < sp.first_day]  # a re-run starts afresh
        carry_in = prior[-1][2] if prior else {}
        out: dict[int, np.ndarray] = {}
        carry_out: dict[int, dict[int, tuple[int, int]]] = {}
        for _flag, _score, _e, _top, leg in self._legs:
            rho = self._redraw[leg] if leg < len(self._redraw) else self._redraw[0]
            coin = random_scores(_mix64(sp.sk ^ _mix64(sp.day.astype(np.uint64))),
                                 self._seed, leg + 2) < rho  # fmt: skip
            st = carry_in.get(leg, {})
            carried = np.zeros(len(sp.idx), dtype=np.int64)
            cont = np.zeros(len(sp.idx), dtype=bool)
            for k in np.flatnonzero(sp.gstart).tolist():
                got = st.get(int(sp.sk[k]))
                if got is not None and got[0] == sp.prev_day[k]:
                    cont[k], carried[k] = True, got[1]
            event = (sp.brk & ~cont) | coin
            mark = event | cont
            val = np.where(event, sp.day, carried)
            pos = np.maximum.accumulate(np.where(mark, np.arange(len(sp.idx)), 0))
            epoch = val[pos] if len(sp.idx) else val
            full = np.zeros(n, dtype=np.int64)
            full[sp.idx] = epoch
            out[leg] = full
            ends = np.flatnonzero(sp.gend & (sp.day == sp.last_day))
            carry_out[leg] = {int(sp.sk[k]): (int(sp.day[k]), int(epoch[k])) for k in ends.tolist()}
        self._carry = [*prior[-1:], (sp.first_day, sp.last_day, carry_out)]
        return out

    @property
    def params(self) -> Mapping[str, Any]:
        return self._params

    def validate(self, cfg: EngineConfig) -> None:
        self._base.validate(cfg)

    def _randomised(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        p = self._panels.get(chunk, ctx)
        n = p.height
        cols = []
        epochs = self._epochs(ctx, n) if self._redraw is not None else None
        for flag, score, e, top_n, leg in self._legs:
            idx, day, keys = self._panels.keys(flag)
            if epochs is not None and len(idx):
                ep = epochs[leg][idx]
                eday = np.where(ep > 0, ep, day).astype(np.uint64)
                keys = _mix64(self._panels.sid_keys(flag) ^ _mix64(eday))
            sc = random_scores(keys, self._seed, leg)
            full = np.full(n, np.nan)
            full[idx] = sc
            sel = np.zeros(n, dtype=bool)
            if len(idx) and top_n is not None:
                order = np.lexsort((idx, sc, day))  # by session, score, sid (row order)
                d = day[order]
                starts = np.r_[0, np.flatnonzero(np.diff(d)) + 1]
                rank = np.arange(len(d)) - np.repeat(starts, np.diff(np.r_[starts, len(d)]))
                sel[idx[order[rank < top_n]]] = True
            elif len(idx):
                sel[idx] = True
            cols += [
                pl.Series(score, full, dtype=pl.Float64).fill_nan(None),
                pl.Series(e, sel, dtype=pl.Boolean),
            ]
        return p.with_columns(cols)

    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        schema = panel_schema(required_extensions(self.portfolio_spec(), self.sizing_spec()))
        return self._randomised(chunk, ctx).select(list(schema))

    def prepare_with_state(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        return self._randomised(chunk, ctx)

    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        return self._base.state_exit(held)

    def exit_spec(self) -> ExitSpec:
        return self._base.exit_spec()

    def sizing_spec(self) -> SizingSpec:
        return self._base.sizing_spec()

    def portfolio_spec(self) -> PortfolioSpec:
        return self._base.portfolio_spec()


def simulate_batch(
    store: Store,
    strategies: Sequence[Any],
    cfg: EngineConfig,
    start: dt.date,
    end: dt.date,
    *,
    shash: str,
    unlock: Any = None,
    panels: BasePanels | None = None,
    inputs: Any = None,
) -> list[Any]:
    """Run K seed strategies through the full engine in ONE pass over the store's chunks
    (`engine.simulate_store` semantics, state carried per seed; the chunk inputs and the base
    rule's panel are built once per chunk, not once per seed). Writes nothing. `shash`: the
    hash the store's holdout read check binds to (the base rule's, as `load_market`).
    Returns the finished `SimState`s; their portfolio events are dropped chunk by chunk
    (memory: K books × events), trades / equity / counters are kept."""
    from trdl.engine.engine import (
        _hindsight_uncertain,
        _prepared_inputs,
        finish,
        new_state,
        simulate,
    )

    strats = [engine_strategy(s) for s in strategies]
    for s in strats:
        Plan.of(s)
    classes = store.delist_classifier()
    states = [new_state(cfg, classes) for _ in strats]
    delisted = dict(store.delist_info().iter_rows())
    succ = successor_map(store.successors())
    uncertain = _hindsight_uncertain(store.paths)
    warm = max([cfg.warmup_sessions, *(s.warmup_sessions for s in strats)])
    for sim_inputs, _ in _prepared_inputs(
        store, cfg, start, end, warm, unlock, shash, None, inputs, delisted, succ, uncertain
    ):
        if panels is not None and sim_inputs.sessions:
            frame = sim_inputs.strategy_frame()
            panels.get(frame, panel_context(sim_inputs, frame))
            del frame
        for s, st in zip(strats, states, strict=True):
            simulate(sim_inputs, s, cfg, st, finalize=False)
            st.portfolio.events.clear()
        del sim_inputs
    for st in states:
        if st.last_session is None:
            raise ValueError(f"no sessions in {start}..{end}")
        finish(st)
    return states


def engine_result(state: Any) -> FastResult:
    """A finished engine `SimState` as a `FastResult` (equity values, `TradeRecord`s,
    counters) for `baselines.distribution`."""
    return FastResult([r.equity for r in state.equity], list(state.trades), Counter(state.counters))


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
    """Run one seed's picks with the engine's daily-mode rules (module docstring). Refuses
    rules it cannot express (`SimRules.fast_ok`: two legs, close fills, hedge)."""
    if not rules.fast_ok or picks.short is not None:
        raise ValueError("simulate_picks: rules need the full engine (baseline fast_expressible)")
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


def compare_engine(
    batched: FastResult, trades: Sequence[Any], equity: Sequence[float], seed_index: int
) -> Comparison:
    """A batched full-engine seed (`simulate_batch` → `engine_result`) vs the same seed run
    alone through `run_backtest`: identical trade decisions, fills and equity expected."""

    def key(t: Any) -> tuple[Any, ...]:
        return (t.sid, t.signal_session, t.entry_session, t.exit_session, int(t.shares_entry),
                t.exit_reason)  # fmt: skip

    same = [key(t) for t in batched.trades] == [key(t) for t in trades]
    eq = max((_rel(a, b) for a, b in zip(batched.equity, equity, strict=False)), default=0.0)
    if len(batched.equity) != len(equity):
        eq = math.inf
    fd = 0.0
    if same:
        for a, b in zip(batched.trades, trades, strict=True):
            fd = max(fd, _rel(a.entry_fill, b.entry_fill), _rel(a.exit_fill, b.exit_fill))
    return Comparison(seed_index, len(batched.trades), len(trades), same, eq, fd,
                      dict(batched.counters))  # fmt: skip


__all__ = [
    "BasePanels",
    "Comparison",
    "FastResult",
    "FastTrade",
    "Market",
    "Picks",
    "RandomPicksStrategy",
    "RandomRankStrategy",
    "SimRules",
    "compare",
    "compare_engine",
    "engine_result",
    "fast_expressible",
    "load_market",
    "random_scores",
    "simulate_batch",
    "simulate_picks",
]
