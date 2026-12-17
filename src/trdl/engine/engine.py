"""Backtest loop (`simulate`) and run orchestration (`run_backtest`) — spec §8, §11, §12;
M2 panel hook, signal mode and rebalance mode (M2 spec §9.1, §9.3, P-6, P-7).

`simulate` is pure and in-memory: it consumes one `SimInputs` (one store chunk, or any
contiguous run of sessions) and mutates a carried `SimState`, so a run split into year chunks
gives exactly the same trades/equity as one big chunk. `finish` closes the run (§8.7).

Strategies (§9.1): the engine runs every strategy as a `PanelStrategy`. An M1 `Strategy` is
wrapped in `M1PanelAdapter` (a `LegacyPanelAdapter` that calls only `signals` per session, with
the same point-in-time `securities_asof` frame the M1 loop used), so M1 runs keep their exact
trades, counters and universe-exclusion counts. Per chunk `prepare(frame, ctx)` is called
ONCE on the chunk frame (warm-up + own sessions, `SimInputs.frame`); the loop then reads the
slice of session d. Warm-up rows never signal (`validate_panel`).

Timeline per session d (strict order, §8):

0. **Rename continuation (D-032).** A held sid with no bar on d whose unambiguous successor
   prints on d (and is not held) continues under the successor (event `rename_continuation`).
   **D-044 suspects.** A held position whose sid has a bar on d with `suspect_ca` (a missed-
   split candidate) and whose entry fill session is < d is marked `suspect_corporate_action`
   (trade column; event of the same name), before any exit on d.
1. **Corporate actions** from `SimInputs.actions` only (the events `bars.adjust` applied, D-034):
   splits, then dividends (on post-split shares). A renamed position also takes the old sid's
   actions dated d (identical (kind, value) pairs applied once).
2. **Pending exits** (`time`, `rebalance_out`) fill at `open(d)` with sell costs; no bar →
   stay pending.
3. **Pending entries** fill at `open(d)` in rank order; no bar → `unfilled_no_bar`. Sizing per
   §8.3 (`fills.size_entry`); ADV in raw shares = `adv20_sh_sa·S` at the signal session times
   the split ratio effective on d (never mixes two adjustment bases).
4. **Stop/target** for every position with a bar on d, incl. today's entries (§8.4).
5. **Missing bars**: held sids without a bar → `Portfolio.check_missing` (delist/stale, §10),
   deferred while a D-032 successor may still start printing (≤ `SUCCESSOR_MAX_GAP` sessions).
6. **Close**: `mark_bar` for held sids with a bar, equity row (raw closes; last close if no
   bar), time-exit flags (`held ≥ max_hold`), then entries decided on the close of d →
   pending entries for d+1 (`target_notional` fixed from equity at close d):
   - *signal mode* (`rebalance: daily`, §9.1): rows of d with `e`, minus held/pending sids,
     sorted by (`score`, `sid`), capped by `max_new_per_day`, then by free slots
     (`select_entries`); `target = min(fraction, max_position) · equity(d)`; entries beyond
     `max_gross · equity(d)` (Σ value of held positions not exiting + queued targets) are
     dropped (event `gross_limited`).
   - *rebalance mode* (`weekly`/`monthly`, §9.3, P-7): only on a rebalance session (its
     previous calendar session lies in another ISO week / calendar month — uses sessions ≤ d
     only). Rows with `c` are ranked by (`score`, `sid`) from 1; a held sid not already
     exiting whose rank > `hold_rank` (or with no `c` row) gets a pending exit
     `rebalance_out`; new entries are the best-ranked unheld rows until (held − exiting) +
     new = `min(top_n, max_positions)` (also capped by `max_new_per_day`). Exits fill before
     entries at d+1 (step 2 before step 3). No entries between rebalances; continuing
     positions are not re-weighted.
7. `finish`: open positions close at the last session's close (`end_of_period`); pending
   orders are dropped (counted).

No lookahead: on session d the loop reads only the panel rows dated d (features are as of the
close of d and use only bars ≤ d), the actions effective on d, point-in-time security
attributes `as_of ≤ d` (D-031/D-038c), and reference delisting dates once `≤ d`. Orders
decided at close d fill at d+1. The only forward-looking input is the D-032 successor link,
accepted by D-038(b) (it can continue a position, never create a signal).

Deterministic: every iteration is over sorted sids or rank order; no clocks or randomness in
`simulate`.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
import os
import secrets
import shutil
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import EngineConfig, Settings
from trdl.data.identity import SUCCESSOR_MAX_GAP, securities_asof
from trdl.data.paths import DataPaths, atomic_write_bytes, utc_stamp
from trdl.data.store import Chunk, Store
from trdl.engine import costs, fills
from trdl.engine.bars import FEATURE_COLUMNS
from trdl.engine.metrics import compute_metrics
from trdl.engine.portfolio import EquityRow, Portfolio, PortfolioEvent, TradeRecord
from trdl.hashing import canonical_json
from trdl.report.summary import render_summary, write_summary
from trdl.report.trades import trades_csv_bytes, write_trades
from trdl.safeguards.holdout import REFUSED, HoldoutError, HoldoutLock, HoldoutUnlock
from trdl.safeguards.periods import PeriodSpec, resolve_period
from trdl.safeguards.runlog import (
    CodeVersion,
    RunInput,
    RunLog,
    RunRecord,
    code_git_sha,
    results_hash_of,
)
from trdl.strategies.base import (
    SECURITIES_COLUMNS,
    Strategy,
    select_entries,
    sort_signals,
    strategy_hash,
)
from trdl.strategies.panel import (
    KEY_COLUMNS,
    PANEL_COLUMNS,
    LegacyPanelAdapter,
    PanelContext,
    PanelStrategy,
    quiet_rows,
    validate_panel,
)

PANEL_EXTRA: tuple[str, ...] = ("ticker", "src")
"""Columns added to `FEATURE_COLUMNS` in `SimInputs.panel` (bar's ticker and day file)."""

EXIT_REASONS: tuple[str, ...] = (
    "stop_gap",
    "target_gap",
    "stop",
    "target",
    "time",
    "rebalance_out",
    "end_of_period",
    "delist_<class>",
    "stale_<class>",
)
"""All exit reasons the engine books; `<class>` ∈ cash_buyout, stock_merger,
failure, unknown."""

HOLDOUT_KINDS = frozenset({"holdout", "holdout_baseline", "baseline"})
"""Run kinds allowed on a period touching the holdout (D-037: baselines under the unlock)."""


class EngineError(Exception):
    """Invalid simulation input or state (e.g. sessions not after the carried state)."""


# --------------------------------------------------------------------------- inputs / state


@dataclass(frozen=True)
class SimInputs:
    """Everything `simulate` reads for a contiguous run of sessions.

    - `sessions`: ascending sessions to simulate (the calendar: a session with no rows at all
      still counts for holding periods and stale streaks).
    - `panel`: `FEATURE_COLUMNS` + `PANEL_EXTRA`, one row per (sid, session) bar in `sessions`.
    - `actions`: `store.ACTIONS_SCHEMA` rows (applied splits/dividends) with `session` = the
      session the portfolio acts on (D-034).
    - `attrs`: point-in-time `security_attrs` rows (`sid, as_of, type, identity_uncertain`).
    - `delisted`: reference delisting date per sid (used only once `≤ d`).
    - `successors`: unambiguous D-032 successor per sid.
    - `uncertain_sids`: hindsight `identity_uncertain` sids — copied onto trade records for
      reporting only, never used for decisions (D-031).
    - `warmup`: calendar sessions before `sessions[0]` loaded as warm-up (used for the
      strategy frame and, for the first session, the P-7 "previous session").
    - `frame`: the strategy chunk for `PanelStrategy.prepare` (§8.1): adjusted bars
      (`bars.adjust` columns, incl. `ticker`, `src`, `*_sa`) + `FEATURE_COLUMNS` + point-in-
      time `type`, `identity_uncertain` (as-of join, D-031) for warm-up + own sessions,
      sorted by (session, sid). `None` ⇒ built from `panel` + `attrs` (no warm-up rows).
    """

    sessions: tuple[dt.date, ...]
    panel: pl.DataFrame
    actions: pl.DataFrame
    attrs: pl.DataFrame
    delisted: Mapping[str, dt.date] = field(default_factory=dict)
    successors: Mapping[str, str] = field(default_factory=dict)
    uncertain_sids: frozenset[str] = frozenset()
    warmup: tuple[dt.date, ...] = ()
    frame: pl.DataFrame | None = None

    def strategy_frame(self) -> pl.DataFrame:
        if self.frame is not None:
            return self.frame
        return with_pit_attrs(self.panel, self.attrs)

    @classmethod
    def from_chunk(
        cls,
        chunk: Chunk,
        cfg: EngineConfig,
        *,
        delisted: Mapping[str, dt.date] | None = None,
        successors: Mapping[str, str] | None = None,
        uncertain_sids: Iterable[str] = (),
    ) -> SimInputs:
        """Build the inputs of one store chunk: features over warm-up + own sessions, then
        only the chunk's own sessions are kept."""
        feats = chunk.features(
            window_bars=cfg.feature_window_bars,
            max_span_sessions=cfg.feature_max_span_sessions,
        )
        lo, hi = chunk.sessions[0], chunk.sessions[-1]
        extra = [c for c in chunk.bars.columns if c not in FEATURE_COLUMNS]
        full = feats.join(
            chunk.bars.select("sid", "session", *extra), on=["sid", "session"], how="left"
        )
        del feats
        panel = (
            full.filter(pl.col("session").is_between(lo, hi))
            .select(*FEATURE_COLUMNS, *PANEL_EXTRA)
            .sort(["session", "sid"])
        )
        sids = panel.select(pl.col("sid").unique())
        all_attrs = chunk.attrs.filter(pl.col("as_of") <= hi).select(
            "sid", "as_of", "type", "identity_uncertain"
        )
        attrs = all_attrs.join(sids, on="sid", how="semi").sort(["sid", "as_of"])
        return cls(
            sessions=tuple(chunk.sessions),
            panel=panel,
            actions=chunk.actions,
            attrs=attrs,
            delisted=dict(delisted or {}),
            successors=dict(successors or {}),
            uncertain_sids=frozenset(uncertain_sids),
            warmup=tuple(chunk.warmup),
            frame=with_pit_attrs(full, all_attrs),
        )


@dataclass(frozen=True)
class PendingEntry:
    """An entry decided at the close of `signal_session`, to fill at the next open."""

    rank: int
    sid: str
    ticker: str
    score: float
    signal_session: dt.date
    signal_close_raw: float
    signal_sma20_raw_equiv: float | None
    signal_src: str | None
    mdv20_usd: float | None  # at the signal close (cost tier, §7)
    adv_sh_raw_signal: float | None  # adv20_sh_sa·S(t): raw shares in the basis of t (I-6)
    target_notional: float
    identity_uncertain: bool


@dataclass
class SimState:
    """State carried across chunks; after `finish` it is the run's result."""

    portfolio: Portfolio
    pending: list[PendingEntry] = field(default_factory=list)
    sidx_of: dict[dt.date, int] = field(default_factory=dict)
    equity: list[EquityRow] = field(default_factory=list)
    counters: Counter[str] = field(default_factory=Counter)
    exclusions: Counter[str] = field(default_factory=Counter)
    exit_reasons: dict[str, str] = field(default_factory=dict)  # pending non-time exits
    last_session: dt.date | None = None
    finished: bool = False

    @property
    def trades(self) -> list[TradeRecord]:
        return self.portfolio.trades

    @property
    def events(self) -> list[PortfolioEvent]:
        return self.portfolio.events


SimResult = SimState
"""Spec §12 name for the result of `simulate`/`finish`."""


def new_state(cfg: EngineConfig, delist_classes: Mapping[str, str] | None = None) -> SimState:
    return SimState(Portfolio(cfg, dict(delist_classes or {})))


# --------------------------------------------------------------------------- strategies (§9.1)


def with_pit_attrs(frame: pl.DataFrame, attrs: pl.DataFrame) -> pl.DataFrame:
    """`frame` (sid, session, …) + point-in-time `type`, `identity_uncertain`: the attrs row
    with the latest `as_of ≤ session` per sid (as `identity.securities_asof`; null if none).
    Sorted by (session, sid)."""
    a = (
        attrs.select("sid", "as_of", "type", "identity_uncertain")
        .with_columns(pl.col("sid").cast(pl.Utf8), pl.col("as_of").cast(pl.Date))
        .sort(["sid", "as_of"], maintain_order=True)
        .unique(["sid", "as_of"], keep="last", maintain_order=True)
        .sort("as_of", maintain_order=True)
    )
    base = frame.drop([c for c in ("type", "identity_uncertain") if c in frame.columns])
    return (
        base.sort("session", maintain_order=True)
        .join_asof(
            a,
            left_on="session",
            right_on="as_of",
            by="sid",
            strategy="backward",
            check_sortedness=False,
        )
        .drop("as_of")
        .sort(list(KEY_COLUMNS))
    )


_NO_SECURITIES = pl.DataFrame(
    schema={"sid": pl.Utf8, "type": pl.Utf8, "identity_uncertain": pl.Boolean}
)


class M1PanelAdapter(LegacyPanelAdapter):
    """Exact M1 view of an M1 strategy for the engine (§9.1).

    Per signal session d it makes the single call the M1 loop made, `signals(rows_d,
    securities_asof(attrs, d))` (attribute columns dropped from the rows), so universe
    semantics (incl. `not_in_securities`) and the `excluded` counts are M1's: they are summed
    into `excluded` for the engine. Panel: `c = e = u` = signal membership with its `score`;
    `u_excl` null (the counts come from `excluded`). Also accepts duck-typed M1 strategies that
    implement only `signals`/`exit_params`/`sizing` (tests). Call `bind(attrs)` before
    `prepare` (the engine does)."""

    def __init__(self, strategy: Strategy) -> None:
        super().__init__(strategy, securities=_NO_SECURITIES)
        self._attrs: pl.DataFrame = _NO_SECURITIES.with_columns(
            pl.lit(None, pl.Date).alias("as_of")
        )
        self.excluded: Counter[str] = Counter()

    def bind(self, attrs: pl.DataFrame) -> None:
        """Point-in-time `security_attrs` rows for the next `prepare`; resets `excluded`."""
        self._attrs = attrs
        self.excluded = Counter()

    def _session(self, part: pl.DataFrame) -> pl.DataFrame:
        d = part["session"][0]
        feats = part.drop([c for c in SECURITIES_COLUMNS[1:] if c in part.columns])
        sig = self.strategy.signals(feats, securities_asof(self._attrs, d))
        self.excluded.update(sig.excluded)
        frame = sort_signals(sig.frame)
        on = pl.col("score").is_not_null()
        return (
            quiet_rows(part)
            .drop("score")
            .join(frame, on="sid", how="left", maintain_order="left")
            .with_columns(on.alias("u"), on.alias("c"), on.alias("e"))
            .select(list(PANEL_COLUMNS))
            .cast(PANEL_COLUMNS)
        )


StrategyLike = Strategy | PanelStrategy


def engine_strategy(strategy: StrategyLike) -> PanelStrategy:
    """The `PanelStrategy` the engine runs: panel strategies (incl. `as_panel(...)` results)
    unchanged, anything else (an M1 `Strategy`) wrapped in `M1PanelAdapter`."""
    if isinstance(strategy, PanelStrategy):
        return strategy
    return M1PanelAdapter(strategy)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Plan:
    """Resolved static rules of a panel strategy that this engine version supports (long only;
    pct stop/target, max_hold; fixed/equal sizing). Unsupported features raise
    `EngineError` (exits-and-sizing exits/sizing, short-selling shorts) instead of being silently
    ignored."""

    stop_pct: float | None
    target_pct: float | None
    max_hold: int | None
    fraction: float  # min(sizing fraction, max_position)
    max_positions: int
    rebalance: str
    top_n: int | None
    hold_rank: int | None
    max_new_per_day: int | None
    max_gross: float | None

    @classmethod
    def of(cls, strategy: PanelStrategy) -> Plan:
        ex, sz, pf = strategy.exit_spec(), strategy.sizing_spec(), strategy.portfolio_spec()
        if pf.direction != "long":
            raise EngineError("direction 'short' is not supported yet")
        unsupported = [
            n
            for n, on in (
                ("trail_pct", ex.trail_pct is not None),
                ("uses_stop_dist", ex.uses_stop_dist),
                ("uses_target_dist", ex.uses_target_dist),
                ("uses_trail_dist", ex.uses_trail_dist),
                ("uses_x", ex.uses_x),
                ("has_state_exit", ex.has_state_exit),
            )
            if on
        ]
        if unsupported:
            raise EngineError(f"exit features not supported yet: {unsupported}")
        if sz.kind == "fixed":
            frac = sz.fraction
        elif sz.kind == "equal":
            frac = sz.fraction if sz.fraction is not None else 1.0 / pf.max_positions
        else:
            raise EngineError(f"sizing {sz.kind!r} not supported yet")
        assert frac is not None and pf.max_position is not None
        return cls(
            stop_pct=ex.stop_pct,
            target_pct=ex.target_pct,
            max_hold=ex.max_hold,
            fraction=min(frac, pf.max_position),
            max_positions=pf.max_positions,
            rebalance=pf.rebalance,
            top_n=pf.top_n,
            hold_rank=pf.hold_rank,
            max_new_per_day=pf.max_new_per_day,
            max_gross=pf.max_gross,
        )


def is_rebalance_session(prev: dt.date | None, d: dt.date, mode: str) -> bool:
    """P-7: d is a rebalance session iff its previous calendar session `prev` lies in a
    different ISO week (`weekly`) / calendar month (`monthly`). `daily`: always. Unknown
    previous session (no warm-up at the very start): False."""
    if mode == "daily":
        return True
    if prev is None:
        return False
    if mode == "weekly":
        return prev.isocalendar()[:2] != d.isocalendar()[:2]
    if mode == "monthly":
        return (prev.year, prev.month) != (d.year, d.month)
    raise EngineError(f"unknown rebalance mode {mode!r}")


def prepare_panel(
    strategy: PanelStrategy, inputs: SimInputs
) -> tuple[dict[dt.date, pl.DataFrame], Counter[str]]:
    """Call `prepare` ONCE on the chunk frame (warm-up + own sessions), check the §8.1
    contract, and return the signalling rows (`c | e | x`) of the own sessions by session,
    plus the universe exclusion counts of the own sessions."""
    if not inputs.sessions:
        return {}, Counter()
    frame = inputs.strategy_frame()
    if isinstance(strategy, M1PanelAdapter):
        strategy.bind(inputs.attrs)
    ctx = PanelContext(
        sessions=tuple(sorted(set(inputs.warmup) | set(inputs.sessions))),
        first_signal_session=inputs.sessions[0],
    )
    panel = strategy.prepare(frame, ctx)
    validate_panel(panel, frame, ctx)
    del frame
    own = panel.filter(pl.col("session") >= inputs.sessions[0])
    if isinstance(strategy, M1PanelAdapter):
        excluded = Counter(strategy.excluded)
    else:
        vc = own.get_column("u_excl").drop_nulls().value_counts()
        excluded = Counter({str(k): int(v) for k, v in vc.iter_rows()})
    rows = own.filter(pl.col("c") | pl.col("e") | pl.col("x")).select(
        "sid", "session", "c", "e", "score", "x"
    )
    parts = {
        k[0]: v for k, v in rows.partition_by("session", as_dict=True, maintain_order=True).items()
    }
    return parts, excluded


# --------------------------------------------------------------------------- helpers


def _num(x: Any) -> float | None:
    """Finite float or None (nulls/NaN/inf never reach cost or sizing code)."""
    if x is None:
        return None
    f = float(x)
    return f if math.isfinite(f) else None


def _adv_raw(row: Mapping[str, Any]) -> float | None:
    a, s = _num(row.get("adv20_sh_sa")), _num(row.get("S"))
    if a is None or s is None or s <= 0:
        return None
    return fills.adv_raw_shares(a, s)


def _sma_raw_equiv(row: Mapping[str, Any]) -> float | None:
    """`sma20_tr / (S·D)` = sma20 in as-of-t raw units (D-025)."""
    m, s, d = _num(row.get("sma20_tr")), _num(row.get("S")), _num(row.get("D"))
    if m is None or s is None or d is None or s * d <= 0:
        return None
    return m / (s * d)


def _actions_by_session(
    actions: pl.DataFrame,
) -> dict[dt.date, dict[str, list[tuple[str, float]]]]:
    """`{session: {sid: [(kind, value), ...]}}` with splits before dividends (§8.1)."""
    out: dict[dt.date, dict[str, list[tuple[str, float]]]] = {}
    if actions.height == 0:
        return out
    a = actions.with_columns((pl.col("kind") != "split").alias("_o")).sort(
        ["session", "sid", "_o", "date"]
    )
    for session, sid, kind, value in a.select("session", "sid", "kind", "value").iter_rows():
        out.setdefault(session, {}).setdefault(sid, []).append((kind, float(value)))
    return out


def _rows(day: pl.DataFrame, sids: Iterable[str]) -> dict[str, dict[str, Any]]:
    want = sorted(set(sids))
    if not want or day.height == 0:
        return {}
    sub = day.filter(pl.col("sid").is_in(want))
    return {r["sid"]: r for r in sub.iter_rows(named=True)}


def _engine_event(
    pf: Portfolio, session: dt.date, sid: str, ticker: str, event: str, detail: str
) -> None:
    pf.events.append(PortfolioEvent(session, sid, ticker, event, detail))


# --------------------------------------------------------------------------- simulate


def simulate(
    inputs: SimInputs,
    strategy: StrategyLike,
    cfg: EngineConfig,
    state: SimState | None = None,
    *,
    finalize: bool = True,
    delist_classes: Mapping[str, str] | None = None,
) -> SimState:
    """Run §8 steps 0–6 over `inputs.sessions`, mutating and returning `state` (a fresh one if
    None). With `finalize`, `finish` is called after the last session (§8.7)."""
    if state is None:
        state = new_state(cfg, delist_classes)
    if state.finished:
        raise EngineError("state already finished")
    sessions = list(inputs.sessions)
    if sessions != sorted(set(sessions)):
        raise EngineError("sessions must be strictly ascending")
    if sessions and state.last_session is not None and sessions[0] <= state.last_session:
        raise EngineError(f"session {sessions[0]} is not after carried {state.last_session}")

    pf = state.portfolio
    pstrat = engine_strategy(strategy)
    plan = Plan.of(pstrat)
    sig_parts, excluded = prepare_panel(pstrat, inputs)
    state.exclusions.update(excluded)
    prev = state.last_session or (inputs.warmup[-1] if inputs.warmup else None)
    acts = _actions_by_session(inputs.actions)
    parts = {
        k[0]: v
        for k, v in inputs.panel.partition_by("session", as_dict=True, maintain_order=True).items()
    }
    empty = inputs.panel.clear()

    for d in sessions:
        i = len(state.sidx_of)
        state.sidx_of[d] = i
        state.last_session = d
        day = parts.get(d, empty)
        acts_d = acts.get(d, {})
        held = pf.held_sids()
        succ = {inputs.successors[s] for s in held if s in inputs.successors}
        rows = _rows(day, [*held, *(p.sid for p in state.pending), *succ])

        # 0. rename continuation (D-032)
        renamed: dict[str, str] = {}
        for sid in held:
            new = inputs.successors.get(sid)
            if sid in rows or new is None or new not in rows or new in pf.positions:
                continue
            pos = pf.positions[sid]
            r = rows[new]
            detail = (
                f"from={sid} to={new} ticker={pos.ticker_last}->{r['ticker']} "
                f"last_close={pos.last_close!r}@{pos.last_bar_session} "
                f"successor_open={r['open']!r}"
            )
            pf.rename(sid, new, d, detail)
            if sid in state.exit_reasons:
                state.exit_reasons[new] = state.exit_reasons.pop(sid)
            renamed[new] = sid
            state.counters["rename_continuation"] += 1

        # tickers as printed today (a FIGI sid may print under a new ticker)
        for sid in pf.held_sids():
            if sid in rows:
                pf.positions[sid].ticker_last = rows[sid]["ticker"]

        # D-044: positions held across a missed-split candidate (entry fill < d ≤ exit)
        for sid in pf.held_sids():
            r = rows.get(sid)
            pos = pf.positions[sid]
            if r is None or not r.get("suspect_ca") or pos.entry_session >= d:
                continue
            if not pos.suspect_corporate_action:
                pos.suspect_corporate_action = True
                state.counters["suspect_corporate_action"] += 1
            _engine_event(
                pf, d, sid, r["ticker"], "suspect_corporate_action", "missed-split candidate"
            )

        # 1. corporate actions (D-034: applied events only)
        for sid in pf.held_sids():
            evs = list(acts_d.get(sid, ()))
            if sid in renamed:
                old = list(acts_d.get(renamed[sid], ()))
                evs = old + [e for e in evs if e not in old]
                evs.sort(key=lambda e: e[0] != "split")
            for kind, value in evs:
                if kind == "split":
                    pf.apply_split(sid, value, d)
                else:
                    pf.apply_dividend(sid, value, d)

        # 2. pending exits (time, rebalance_out) at the open
        for sid in pf.held_sids():
            pos = pf.positions[sid]
            if pos.exit_signal_session is None or sid not in rows:
                continue
            r = rows[sid]
            pf.close_position(
                sid,
                exit_session=d,
                exit_sidx=i,
                reason=state.exit_reasons.pop(sid, "time"),
                exit_ref_raw=float(r["open"]),
                exit_src=r["src"],
                mdv20_usd=pos.last_mdv20_usd,
                adv_sh_raw=pos.last_adv_sh_raw,
            )

        # 3. pending entries at the open, in rank order
        pending, state.pending = state.pending, []
        for pe in pending:
            _fill_entry(state, pe, rows.get(pe.sid), acts_d.get(pe.sid, ()), d, i, plan, cfg)

        # 4. stop / target (incl. positions entered at today's open)
        for sid in pf.held_sids():
            r = rows.get(sid)
            if r is None:
                continue
            pos = pf.positions[sid]
            hit = fills.evaluate_exit_bar(
                float(r["open"]),
                float(r["high"]),
                float(r["low"]),
                pos.levels.stop,
                pos.levels.target,
                is_entry_session=pos.entry_session == d,
            )
            if hit is not None:
                pf.close_position(
                    sid,
                    exit_session=d,
                    exit_sidx=i,
                    reason=hit.reason,
                    exit_ref_raw=hit.price,
                    exit_src=r["src"],
                    mdv20_usd=pos.last_mdv20_usd,
                    adv_sh_raw=pos.last_adv_sh_raw,
                )

        # 5. missing bars: delisting / stale (§10), deferred for a pending rename (D-032)
        for sid in pf.held_sids():
            if sid in rows:
                continue
            pos = pf.positions[sid]
            nxt = inputs.successors.get(sid)
            gap = i - state.sidx_of.get(pos.last_bar_session, i)
            if nxt is not None and nxt not in pf.positions and gap <= SUCCESSOR_MAX_GAP:
                pos.missing_streak += 1
                state.counters["rename_wait_sessions"] += 1
                continue
            pf.check_missing(sid, d, i, inputs.delisted.get(sid))

        # 6. close: mark, equity, time exits, signals
        for sid in pf.held_sids():
            r = rows.get(sid)
            if r is not None:
                pf.mark_bar(
                    sid,
                    d,
                    float(r["close"]),
                    r["src"],
                    ticker=r["ticker"],
                    mdv20_usd=_num(r["mdv20_usd"]),
                    adv_sh_raw=_adv_raw(r),
                )
        state.equity.append(pf.mark_equity(d))
        if plan.max_hold is not None:
            for sid in pf.held_sids():
                pos = pf.positions[sid]
                if pos.exit_signal_session is None and i - pos.entry_sidx >= plan.max_hold:
                    pf.set_exit_pending(sid, d)
        for sid in [s for s in state.exit_reasons if s not in pf.positions]:
            del state.exit_reasons[sid]  # closed otherwise (stop, delisting, …)
        if day.height and is_rebalance_session(prev, d, plan.rebalance):
            sig_d = sig_parts.get(d)
            if plan.rebalance == "daily":
                _signal_mode(state, inputs, sig_d, day, d, plan)
            else:
                state.counters["rebalance_sessions"] += 1
                _rebalance(state, inputs, sig_d, day, d, plan)
        prev = d
    if finalize:
        finish(state)
    return state


def _fill_entry(
    state: SimState,
    pe: PendingEntry,
    r: Mapping[str, Any] | None,
    acts: Sequence[tuple[str, float]],
    d: dt.date,
    i: int,
    plan: Plan,
    cfg: EngineConfig,
) -> None:
    """§8.3 for one pending entry (no state change other than the portfolio/events)."""
    pf = state.portfolio
    if pe.sid in pf.positions:  # became held meanwhile (rename continuation)
        _engine_event(pf, d, pe.sid, pe.ticker, "skipped_already_held", "")
        return
    if r is None:
        _engine_event(pf, d, pe.sid, pe.ticker, "unfilled_no_bar", f"signal={pe.signal_session}")
        return
    ref = float(r["open"])
    ratio = math.prod(v for k, v in acts if k == "split")  # split effective on the fill day
    adv = None if pe.adv_sh_raw_signal is None else pe.adv_sh_raw_signal * ratio
    cap = math.floor(cfg.max_participation * adv) if adv is not None and adv > 0 else 0
    n0 = max(0, min(math.floor(pe.target_notional / ref), cap))
    cb0 = costs.cost_bps(ref, pe.mdv20_usd, n0, adv, cfg)
    fill0 = costs.fill_price(ref, "buy", cb0.total)

    def comm(n: int, notional: float) -> float:
        return costs.commission(n, notional, "buy", cfg).total

    shares, evs = fills.size_entry(pe.target_notional, fill0, adv, pf.cash, comm, cfg)
    detail = (
        f"target_notional={pe.target_notional!r} open={ref!r} adv_sh_raw={adv!r} "
        f"cash={pf.cash!r} shares={shares}"
    )
    for e in evs:
        _engine_event(pf, d, pe.sid, r["ticker"], e, detail)
    if shares < 1:
        return
    # Final cost at the actual size: shares ≤ n0 ⇒ impact (and so fill, commission) ≤ the
    # sizing estimate, so the position stays affordable.
    cb = costs.cost_bps(ref, pe.mdv20_usd, shares, adv, cfg)
    fill = costs.fill_price(ref, "buy", cb.total)
    commission = comm(shares, shares * fill)
    if shares * fill + commission > pf.cash:  # pragma: no cover - guarded by monotonicity
        cb, fill = cb0, fill0
        commission = comm(shares, shares * fill)
    pos = pf.open_position(
        sid=pe.sid,
        ticker=r["ticker"],
        signal_session=pe.signal_session,
        signal_close_raw=pe.signal_close_raw,
        signal_sma20_raw_equiv=pe.signal_sma20_raw_equiv,
        entry_session=d,
        entry_sidx=i,
        entry_open_raw=ref,
        entry_fill=fill,
        shares=int(shares),
        entry_cost_bps=cb.total,
        entry_commission=commission,
        entry_src=r["src"],
        stop_loss=plan.stop_pct,
        take_profit=plan.target_pct,
        identity_uncertain=pe.identity_uncertain,
        signal_src=pe.signal_src,
    )
    pos.last_mdv20_usd = pe.mdv20_usd  # latest known at the previous close
    pos.last_adv_sh_raw = adv
    _engine_event(
        pf, d, pe.sid, r["ticker"], "entry", f"shares={shares} fill={fill!r} tier={cb.tier}"
    )


def _signal_mode(
    state: SimState,
    inputs: SimInputs,
    sig_d: pl.DataFrame | None,
    day: pl.DataFrame,
    d: dt.date,
    plan: Plan,
) -> None:
    """§9.1 signal mode on the close of d → pending entries for the next session."""
    pf = state.portfolio
    if sig_d is None:
        return
    sig = sort_signals(sig_d.filter(pl.col("e")))
    state.counters["signals"] += sig.height
    if plan.max_new_per_day is not None:
        busy = sorted(set(pf.held_sids()) | {p.sid for p in state.pending})
        eligible = sig.filter(~pl.col("sid").is_in(busy))
        if eligible.height > plan.max_new_per_day:
            state.counters["signals_dropped_for_new_per_day"] += (
                eligible.height - plan.max_new_per_day
            )
            sig = eligible.head(plan.max_new_per_day)
    chosen, dropped = select_entries(sig, pf.held_sids(), (), plan.max_positions)
    state.counters["signals_dropped_for_slots"] += dropped
    _queue_entries(state, inputs, chosen, day, d, plan)


def _rebalance(
    state: SimState,
    inputs: SimInputs,
    sig_d: pl.DataFrame | None,
    day: pl.DataFrame,
    d: dt.date,
    plan: Plan,
) -> None:
    """§9.3 on the close of rebalance session d: `rebalance_out` exits, then new entries."""
    pf = state.portfolio
    assert plan.top_n is not None and plan.hold_rank is not None
    cand = sort_signals(sig_d.filter(pl.col("c")) if sig_d is not None else _EMPTY_SIG)
    state.counters["signals"] += cand.height
    rank_of = {s: k + 1 for k, s in enumerate(cand["sid"].to_list())}
    held = pf.held_sids()
    exiting = {s for s in held if pf.positions[s].exit_signal_session is not None}
    for sid in held:
        if sid in exiting:
            continue
        rank = rank_of.get(sid)
        if rank is None or rank > plan.hold_rank:
            pf.set_exit_pending(sid, d)
            state.exit_reasons[sid] = "rebalance_out"
            exiting.add(sid)
            _engine_event(
                pf, d, sid, pf.positions[sid].ticker_last, "rebalance_out",
                f"rank={rank} hold_rank={plan.hold_rank}",
            )  # fmt: skip
    n_new = min(plan.top_n, plan.max_positions) - (len(held) - len(exiting))
    if plan.max_new_per_day is not None:
        n_new = min(n_new, plan.max_new_per_day)
    eligible = cand.filter(~pl.col("sid").is_in(sorted(held)))
    chosen = eligible.head(max(0, n_new))
    state.counters["signals_dropped_for_slots"] += eligible.height - chosen.height
    _queue_entries(state, inputs, chosen, day, d, plan)


_EMPTY_SIG = pl.DataFrame(schema={"sid": pl.Utf8, "score": pl.Float64})


def _queue_entries(
    state: SimState,
    inputs: SimInputs,
    chosen: pl.DataFrame,
    day: pl.DataFrame,
    d: dt.date,
    plan: Plan,
) -> None:
    """Pending entries for d+1 from `chosen` (sid, score in rank order). `target_notional` =
    `fraction · equity(d)` (fraction already capped by `max_position`); with `max_gross`,
    entries that would lift Σ value (held positions not exiting + queued targets) above
    `max_gross · equity(d)` are dropped (event `gross_limited`)."""
    if chosen.height == 0:
        return
    pf = state.portfolio
    eq = pf.equity()
    target = plan.fraction * eq
    gross = math.fsum(
        abs(p.shares * p.last_close) for p in pf.positions.values() if p.exit_signal_session is None
    )
    limit = None if plan.max_gross is None else plan.max_gross * eq * (1.0 + 1e-9)
    info = (
        chosen.select("sid", "score")
        .with_row_index("rank")
        .join(day.drop("score", strict=False), on="sid", how="left")
        .sort("rank")
    )
    for r in info.iter_rows(named=True):
        if limit is not None and gross + target > limit:
            _engine_event(
                pf, d, r["sid"], r["ticker"], "gross_limited",
                f"gross={gross!r} target={target!r} limit={plan.max_gross!r}*equity={eq!r}",
            )  # fmt: skip
            state.counters["gross_limited"] += 1
            continue
        gross += target
        state.pending.append(
            PendingEntry(
                rank=int(r["rank"]),
                sid=r["sid"],
                ticker=r["ticker"],
                score=float(r["score"]),
                signal_session=d,
                signal_close_raw=float(r["close"]),
                signal_sma20_raw_equiv=_sma_raw_equiv(r),
                signal_src=r["src"],
                mdv20_usd=_num(r["mdv20_usd"]),
                adv_sh_raw_signal=_adv_raw(r),
                target_notional=target,
                identity_uncertain=r["sid"] in inputs.uncertain_sids,
            )
        )


def finish(state: SimState) -> SimState:
    """§8.7: close every open position at the last session's close (`end_of_period`, sell
    costs from the latest liquidity) and drop pending orders (counted)."""
    if state.finished:
        return state
    d = state.last_session
    pf = state.portfolio
    if d is not None:
        i = state.sidx_of[d]
        for sid in pf.held_sids():
            pos = pf.positions[sid]
            pf.close_position(
                sid,
                exit_session=d,
                exit_sidx=i,
                reason="end_of_period",
                exit_ref_raw=pos.last_close,
                exit_src=pos.last_src,
                mdv20_usd=pos.last_mdv20_usd,
                adv_sh_raw=pos.last_adv_sh_raw,
            )
        for pe in state.pending:
            _engine_event(pf, d, pe.sid, pe.ticker, "pending_dropped_end_of_period", "")
    state.counters["pending_dropped_end_of_period"] += len(state.pending)
    state.pending = []
    state.finished = True
    return state


# --------------------------------------------------------------------------- outputs


def _cell(v: object) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, dt.date):
        return v.isoformat()
    s = str(v)
    if any(c in s for c in ',"\n'):
        return '"' + s.replace('"', '""') + '"'
    return s


def equity_csv_bytes(rows: Sequence[EquityRow]) -> bytes:
    """Canonical `equity.csv` (`session, cash, positions_value, equity, n_positions`; repr
    floats) — input to `results_hash_of`."""
    out = ["session,cash,positions_value,equity,n_positions"]
    out += [
        ",".join(_cell(v) for v in (r.session, r.cash, r.positions_value, r.equity, r.n_positions))
        for r in rows
    ]
    return ("\n".join(out) + "\n").encode("utf-8")


def events_csv_bytes(events: Sequence[PortfolioEvent]) -> bytes:
    out = ["session,sid,ticker,event,detail"]
    out += [
        ",".join(_cell(v) for v in (e.session, e.sid, e.ticker, e.event, e.detail)) for e in events
    ]
    return ("\n".join(out) + "\n").encode("utf-8")


def results_hash(state: SimState) -> str:
    """D-040: `runlog.results_hash_of(trades.csv, equity.csv)` of a finished state."""
    return results_hash_of(trades_csv_bytes(state.trades), equity_csv_bytes(state.equity))


# --------------------------------------------------------------------------- run_backtest


@dataclass(frozen=True)
class RunResult:
    run: RunRecord
    run_dir: Path
    state: SimState
    metrics: dict[str, Any]
    results_hash: str


PeriodArg = str | PeriodSpec | tuple[dt.date | str, dt.date | str | None]


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _resolve(period: PeriodArg, store: Store, override_reason: str | None) -> PeriodSpec:
    """D-028: open ends resolve to `store.latest_session()` (capped at the daily data end)."""
    if isinstance(period, PeriodSpec):
        return period
    latest = store.latest_session()
    if isinstance(period, str):
        return resolve_period(period, latest_session=latest, override_reason=override_reason)
    start, end = period
    return resolve_period(
        start=start, end=end, latest_session=latest, override_reason=override_reason
    )


def successor_map(successors: pl.DataFrame) -> dict[str, str]:
    """Unambiguous D-032 links (`identity.successor_of` for every sid at once)."""
    if successors.height == 0:
        return {}
    ok = successors.filter(~pl.col("ambiguous")).filter(pl.len().over("sid") == 1)
    return dict(sorted(ok.select("sid", "successor_sid").iter_rows()))


def _hindsight_uncertain(paths: DataPaths) -> frozenset[str]:
    p = paths.identity("securities")
    if not p.is_file():
        return frozenset()
    df = pl.read_parquet(p, columns=["sid", "identity_uncertain"])
    return frozenset(df.filter(pl.col("identity_uncertain").fill_null(False))["sid"].to_list())


def simulate_store(
    store: Store,
    strategy: StrategyLike,
    cfg: EngineConfig,
    start: dt.date,
    end: dt.date,
    unlock: HoldoutUnlock | None = None,
    shash: str | None = None,
    *,
    chunks: Iterable[Chunk] | None = None,
) -> tuple[SimState, dict[str, int]]:
    """Stream the store's year chunks of `[start, end]` through `simulate` (state carried)
    and `finish`. Returns the finished state and summed chunk data counts. `chunks` overrides
    the chunking (tests: one multi-year chunk must give identical results). Writes nothing
    (no run log row): also the non-logging path for comparisons on real data."""
    shash = shash or strategy_hash(strategy, cfg)  # type: ignore[arg-type]
    strategy = engine_strategy(strategy)
    Plan.of(strategy)  # unsupported features fail before any data is read
    state = new_state(cfg, store.delisting_classes())
    delisted = dict(store.delist_info().iter_rows())
    succ = successor_map(store.successors())
    uncertain = _hindsight_uncertain(store.paths)
    warm = max(strategy.warmup_sessions, cfg.warmup_sessions)
    if chunks is None:
        chunks = store.iter_chunks(
            start, end, warm, unlock, shash, min_factor=cfg.dividend_min_factor
        )
    data_stats: Counter[str] = Counter()
    for chunk in chunks:
        for k, v in dataclasses.asdict(chunk.stats).items():
            data_stats[k] += v
        data_stats["corp_action_flags"] += chunk.flags.height
        inputs = SimInputs.from_chunk(
            chunk, cfg, delisted=delisted, successors=succ, uncertain_sids=uncertain
        )
        del chunk
        simulate(inputs, strategy, cfg, state, finalize=False)
        del inputs
    if state.last_session is None:
        raise EngineError(f"no sessions in {start}..{end}")
    finish(state)
    return state, dict(sorted(data_stats.items()))


def run_backtest(
    strategy: StrategyLike,
    period: PeriodArg,
    cfg: EngineConfig,
    settings: Settings,
    family: str | None = None,
    unlock: HoldoutUnlock | None = None,
    *,
    run_kind: str | None = None,
    override_reason: str | None = None,
    store: Store | None = None,
    runlog: RunLog | None = None,
    code_version: Callable[[], CodeVersion] | None = None,
    clock: Callable[[], dt.datetime] = _utcnow,
) -> RunResult:
    """Resolve the period, gate the holdout, stream year chunks through `simulate` (state
    carried), write `data/runs/<run_id>/{trades.csv,trades.md,equity.csv,events.csv,
    summary.md}` and append the run log row. Every outcome is logged: `ok`, `error`
    (then re-raised) or `refused_holdout` (`HoldoutError` raised).

    Holdout (D-006/D-022/D-037): a period touching the holdout needs an unlock row for exactly
    this strategy hash, a clean tree at the unlock's git sha, and — for `run_kind="holdout"` —
    no earlier `ok` holdout run under that unlock. A passed `unlock` must be that row.
    """
    started = clock()
    log = runlog or RunLog.from_settings(settings)
    cv = (code_version or (lambda: code_git_sha(settings.project_root)))()
    shash = strategy_hash(strategy, cfg)  # type: ignore[arg-type]  # same fields in v2
    label = period if isinstance(period, str) else getattr(period, "name", "custom")
    base = RunInput(
        started_at_utc=started,
        finished_at_utc=started,
        status="error",
        research_family=family or strategy.name,
        strategy_name=strategy.name,
        strategy_hash=shash,
        rule_text=strategy.rule_text,
        params_json=canonical_json(dict(strategy.params)),
        engine_config_json=canonical_json(cfg.to_dict()),
        period_name=label,
        code_git_sha=cv.sha,
        code_dirty=cv.dirty,
        run_kind=run_kind or "backtest",
    )
    logged = False

    def refuse(msg: str) -> HoldoutError:
        nonlocal logged
        log.append_run(
            dataclasses.replace(base, status=REFUSED, finished_at_utc=clock(), error=msg)
        )
        logged = True
        return HoldoutError(msg)

    try:
        st = store or Store(settings, code_version=lambda: cv)
        spec = _resolve(period, st, override_reason)
        kind = run_kind or ("holdout" if spec.touches_holdout else "backtest")
        base = dataclasses.replace(
            base,
            period_name=spec.name,
            start_date=spec.start,
            end_date=spec.end,
            period_override_reason=spec.override_reason,
            run_kind=kind,
        )
        strategy.validate(cfg)
        Plan.of(engine_strategy(strategy))
        if spec.touches_holdout and kind not in HOLDOUT_KINDS:
            raise ValueError(f"run_kind {kind!r} not allowed on a holdout period")
        if not spec.touches_holdout and kind.startswith("holdout"):
            raise ValueError(f"run_kind {kind!r} needs a period touching the holdout")
        lock = HoldoutLock(log, clock=clock, git_sha=lambda: cv.sha)
        try:
            found = lock.require(spec, shash, base)
        except HoldoutError:
            logged = True  # `require` appended the refused row
            raise
        if found is not None:
            base = dataclasses.replace(base, holdout_unlock_id=found.unlock_id)
            if unlock is not None and unlock.unlock_id != found.unlock_id:
                raise refuse("passed unlock is not the unlock row of this strategy hash")
            if cv.dirty:
                raise refuse("holdout run refused: code tree is dirty (D-022)")
            if cv.sha != found.code_git_sha:
                raise refuse(
                    f"holdout run refused: code sha {cv.sha} differs from the unlock's "
                    f"{found.code_git_sha} (D-022)"
                )
            if kind == "holdout" and any(
                (r.status, r.run_kind, r.holdout_unlock_id) == ("ok", "holdout", found.unlock_id)
                for r in log.list_runs()
            ):
                raise refuse(f"unlock {found.unlock_id} already has an ok holdout run (D-022)")
        snapshot = st.snapshot_hash()
        state, data_stats = simulate_store(st, strategy, cfg, spec.start, spec.end, found, shash)

        trades_csv = trades_csv_bytes(state.trades)
        equity_csv = equity_csv_bytes(state.equity)
        rh = results_hash_of(trades_csv, equity_csv)
        metrics = compute_metrics(state, cfg, data_stats=data_stats)
        paths = DataPaths.from_settings(settings)
        staging = paths.runs / f".staging-{utc_stamp(started)}-{secrets.token_hex(4)}"
        write_trades(staging, state.trades, settings, state.events)
        atomic_write_bytes(staging / "equity.csv", equity_csv, settings)
        atomic_write_bytes(staging / "events.csv", events_csv_bytes(state.events), settings)
        if (staging / "trades.csv").read_bytes() != trades_csv:  # pragma: no cover
            raise EngineError("trades.csv bytes differ from the hashed bytes")
        rec = log.append_run(
            dataclasses.replace(
                base,
                status="ok",
                finished_at_utc=clock(),
                data_snapshot_hash=snapshot,
                results_hash=rh,
                n_trades=len(state.trades),
                metrics_json=canonical_json(metrics),
            )
        )
        logged = True
        text = render_summary(
            run_id=rec.run_id,
            strategy_name=strategy.name,
            period_name=spec.name,
            start=spec.start,
            end=spec.end,
            hashes={
                "strategy": shash,
                "data_snapshot": snapshot,
                "results": rh,
                "code_git_sha": f"{cv.sha}{' (dirty)' if cv.dirty else ''}",
            },
            metrics=metrics,
            trades=state.trades,
            events=state.events,
            exclusions=dict(sorted(state.exclusions.items())),
            warnings=_warnings(cfg, data_stats),
        )
        write_summary(staging, text, settings)
        run_dir = paths.run_dir(rec.run_id)
        if run_dir.exists():  # pragma: no cover - run_id is unique in the log
            shutil.rmtree(staging)
            raise EngineError(f"run dir already exists: {run_dir}")
        os.replace(staging, run_dir)
        return RunResult(rec, run_dir, state, metrics, rh)
    except HoldoutError as exc:
        if not logged:
            raise refuse(str(exc)) from exc
        raise
    except Exception as exc:
        if not logged:
            log.append_run(
                dataclasses.replace(
                    base,
                    status="error",
                    finished_at_utc=clock(),
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
        raise


def _warnings(cfg: EngineConfig, data_stats: Mapping[str, int]) -> list[str]:
    out = [
        "cost tiers, slippage and impact are assumptions (no quote data, D-016/D-019h)",
        "delisting haircuts are assumptions (D-019d); see the unknown-class sensitivity line",
    ]
    if not cfg.costs_enabled:
        out.append("COSTS DISABLED for this run")
    if data_stats.get("duplicate_dropped"):
        out.append(f"{data_stats['duplicate_dropped']} duplicate (sid, session) bar rows dropped")
    return out
