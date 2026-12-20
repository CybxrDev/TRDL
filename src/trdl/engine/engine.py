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
   **D-050.** A continuation needs the successor's open within ±20 % of the last close
   (after any split recorded between them); otherwise the position is closed on d via the
   stale rule (`stale_<class>`, haircut) and flagged `rename_basis_mismatch`.
1. **Corporate actions** from `SimInputs.actions` only (the events `bars.adjust` applied, D-034):
   splits, then dividends (on post-split shares). A renamed position also takes the old sid's
   actions dated d (identical (kind, value) pairs applied once).
2. **Pending exits** (`time`, `rule_exit`, `rebalance_out`) fill at `open(d)` with sell
   costs; no bar → stay pending.
3. **Pending entries** fill at `open(d)` in rank order; no bar → `unfilled_no_bar`. Sizing per
   §8.3 (`fills.size_entry`); ADV in raw shares = `adv20_sh_sa·S` at the signal session times
   the split ratio effective on d (never mixes two adjustment bases).
4. **Stop/target/trailing** for every position with a bar on d, incl. today's entries (§8.4,
   M2 §9.2): effective stop = max(stop, trailing level), the trailing peak holds highs of
   sessions entry..d−1 only; reasons `trailing` / `trailing_gap` when the trailing level
   binds. Price-form levels come from distances frozen at the signal row, divided by the
   split ratio effective at the fill session and rescaled by splits during the hold (D-019b).
5. **Missing bars**: held sids without a bar → `Portfolio.check_missing` (delist/stale, §10),
   deferred while a D-032 successor may still start printing (≤ `SUCCESSOR_MAX_GAP` sessions).
6. **Close**: `mark_bar` for held sids with a bar, equity row (raw closes; last close if no
   bar), trailing peak raised by the high of d, time-exit flags (`held ≥ max_hold`, the
   signal row's `max_hold` override frozen at entry), rule exits (`x` or `state_exit` on
   the held rows + state columns → pending `rule_exit`), then entries decided on the close
   of d →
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
     positions are not re-weighted (they drift) unless `reweight` is set.
   - *M7 §5 / §2.2*: `max_per_group` skips a candidate whose group (panel `grp` at
     the signal; held positions keep the group frozen at their entry signal) already holds N
     positions (`sector_limited`, `targets.select_with_groups`), in signal mode too.
     `weight` sizing: target fractions `targets.target_fractions` over continuing + new
     names (leg budget `targets.leg_budgets`, water-filled at `max_position`); new entries
     get `f·equity(d)`. `reweight`: each continuing position off target by ≥ `reweight_band`
     gets a resize order `round_toward_zero(Δ/close_d)` shares (`targets.resize_orders`).
     Resizes fill at the entry leg's fill point on d+1, after exits and before entries,
     reductions first; increases are capped by participation (`resize_capped`) and cash,
     reductions are not capped. A resize never flips or closes a position (`resizes.csv`).
   Sizing (§3.4): fixed/equal fraction, target_vol (`size_frac` of the signal row), risk
   (shares = floor(risk·equity(d)/stop distance at the fill)), all capped by `max_position`
   (`position_capped`); a null/non-positive input skips the entry (`size_unavailable`).
   *Shorts* (`direction: short`, M2 §9.4, P-4): entries are short sales at open d+1 with
   sell costs (shares negative), exits buy to cover with buy costs; levels mirrored (stop
   above, target below; `high ≥ stop` wins a same-bar tie — the adverse side), trailing from
   the trough of lows through d−1. A candidate whose cost tier at the signal close has no
   borrow rate (T5/T6) or whose raw close < `short_min_price` is skipped (`not_shortable`).
   At the close: borrow fee `|shares|·close·rate/252` (rate frozen at signal) is debited,
   dividends are paid on ex-dates (step 1), and if equity ≤ 0 or short value >
   `short_margin_max_ratio`·equity every short gets a pending `margin_call` cover for the
   next open (no new entries that session). Delistings cover at `last_close ×
   short_cover_mult(class)` (unknown × 1.30).
7. `finish`: open positions close at the last session's close (`end_of_period`); D-051: a
   position with no bar on the last session is closed via the stale rule instead. Pending
   orders are dropped (counted).

No lookahead: on session d the loop reads only the panel rows dated d (features are as of the
close of d and use only bars ≤ d), the actions effective on d, point-in-time security
attributes `as_of ≤ d` (D-031/D-038c), and reference delisting dates once `≤ d`. Orders
decided at close d fill at d+1. The only forward-looking input is the D-032 successor link,
accepted by D-038(b) (it can continue a position, never create a signal).

Deterministic: every iteration is over sorted sids or rank order; no clocks or randomness in
`simulate`.

**Fill model (M5 §6).** `minute=None` (`fill_model="daily"`, the default) runs exactly
the rules above. With a `MinuteMode` (`fill_model="minute"`), per session d after steps 0–1
ONE `MinuteMode.frames(d, sids)` call loads the regular minutes of d for the candidate sids
only: held sids with a bar on d that have a pending open exit or an active stop/target/
trailing level, and pending entries with a bar on d. Then:
- steps 2–3 use the opening reference of the first K minutes (`minute_fills.open_fill`:
  worse of first open / VWAP_K by default) instead of the day open; entries are also capped
  at `open_participation`·Σ window volume (event `open_participation_capped`; exits are not
  capped, as in daily mode). No minute by 10:00 ⇒ day open (`minute_fallback`,
  reason=no_open_minutes).
- step 4 walks the minutes of d (`minute_fills.resolve_exit`, longs and shorts mirrored; on
  the entry session only minutes after the opening window); stop-type exits pay
  `stop_extra_bps` on top of M1 costs. Thin (< `min_minutes`) or missing minutes ⇒ the daily
  D-009 rule on the day bar (`minute_fallback`, reason=thin|missing).
Trailing levels still update once per day from the day bar (step 6). Minutes of d are never
seen by the signals of d.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
import os
import secrets
import shutil
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import polars as pl

from trdl.config import EngineConfig, Settings
from trdl.data.identity import SUCCESSOR_MAX_GAP, securities_asof
from trdl.data.paths import DataPaths, atomic_write_bytes, utc_stamp
from trdl.data.store import Chunk, Store
from trdl.engine import costs, execution, fills, overlay, targets
from trdl.engine.bars import FEATURE_COLUMNS
from trdl.engine.delist_window import DelistClasses
from trdl.engine.metrics import compute_metrics
from trdl.engine.minute_fills import Fallback, open_fill, resolve_exit, stop_extra_bps
from trdl.engine.minute_mode import MinuteMode
from trdl.engine.portfolio import (
    EquityRow,
    HedgeFill,
    Portfolio,
    PortfolioEvent,
    ResizeRecord,
    TradeRecord,
)
from trdl.hashing import canonical_json
from trdl.report.summary import render_summary, write_summary
from trdl.report.trades import trades_csv_bytes, write_trades
from trdl.safeguards.holdout import REFUSED, HoldoutError, HoldoutLock, HoldoutUnlock
from trdl.safeguards.periods import PeriodSpec, resolve_period
from trdl.safeguards.run_kinds import admit_run_kind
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
    SPLITS_SCHEMA,
    SUSPECTS_SCHEMA,
    HedgeSpec,
    LegacyPanelAdapter,
    PanelContext,
    PanelStrategy,
    VolTargetSpec,
    panel_schema,
    quiet_rows,
    required_extensions,
    validate_panel,
    validate_specs,
)

PANEL_EXTRA: tuple[str, ...] = ("ticker", "src")
"""Columns added to `FEATURE_COLUMNS` in `SimInputs.panel` (bar's ticker and day file)."""

EXIT_REASONS: tuple[str, ...] = (
    "stop_gap",
    "target_gap",
    "stop",
    "target",
    "trailing_gap",
    "trailing",
    "time",
    "rule_exit",
    "rebalance_out",
    "margin_call",
    "end_of_period",
    "delist_<class>",
    "stale_<class>",
)
"""All exit reasons the engine books; `<class>` ∈ cash_buyout, stock_merger,
failure, unknown."""

HOLDOUT_KINDS = frozenset({"holdout"})
"""Run kinds allowed on a period touching the holdout: the unlock admits exactly one strategy
run (D-022/D-069); holdout baselines run in the gated simulator, never through the engine."""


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
    - `prior_splits` / `prior_suspects` (M7 §8, `SPLITS_SCHEMA` / `SUSPECTS_SCHEMA`): applied
      splits and D-044 suspects acting on sessions before `sessions[0]` (from the first data
      session; `Store.ca_history` + the earlier chunks of the run, filled by
      `simulate_store`). `PanelContext.splits/suspects` = these ∪ the chunk's own, ≤ the last
      session. `None` ⇒ the chunk's own tables only.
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
    prior_splits: pl.DataFrame | None = None
    prior_suspects: pl.DataFrame | None = None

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

    @classmethod
    def from_frame(
        cls,
        frame: pl.DataFrame,
        *,
        sessions: Sequence[dt.date],
        warmup: Sequence[dt.date],
        actions: pl.DataFrame,
        attrs: pl.DataFrame,
        delisted: Mapping[str, dt.date] | None = None,
        successors: Mapping[str, str] | None = None,
        uncertain_sids: Iterable[str] = (),
    ) -> SimInputs:
        """Inputs from an already prepared strategy frame (D-058 hook): `frame` must be the
        `SimInputs.frame` that `from_chunk` built for this chunk (warm-up + own sessions,
        point-in-time attributes joined, sorted by (session, sid)); `attrs` the store-wide
        `security_attrs` rows. Equals `from_chunk` on the original chunk without re-running
        the feature join and the as-of attribute join."""
        lo, hi = sessions[0], sessions[-1]
        panel = (
            frame.filter(pl.col("session").is_between(lo, hi))
            .select(*FEATURE_COLUMNS, *PANEL_EXTRA)
            .sort(["session", "sid"])
        )
        sids = panel.select(pl.col("sid").unique())
        own_attrs = (
            attrs.filter(pl.col("as_of") <= hi)
            .select("sid", "as_of", "type", "identity_uncertain")
            .join(sids, on="sid", how="semi")
            .sort(["sid", "as_of"])
        )
        return cls(
            sessions=tuple(sessions),
            panel=panel,
            actions=actions,
            attrs=own_attrs,
            delisted=dict(delisted or {}),
            successors=dict(successors or {}),
            uncertain_sids=frozenset(uncertain_sids),
            warmup=tuple(warmup),
            frame=frame,
        )


class InputSource(Protocol):
    """Supplier of prepared engine inputs (D-058; e.g. the evaluator's `CachingStore`).

    `iter_inputs` must run the store's holdout guard before reading anything, use the same
    year windows and warm-up as `Store.iter_chunks`, and yield per chunk the `SimInputs` that
    `SimInputs.from_chunk` would build plus that chunk's data counts (`ChunkStats` fields and
    `corp_action_flags`). `simulate_store` results are then identical to the chunk path."""

    def iter_inputs(
        self,
        start: dt.date,
        end: dt.date,
        warmup_sessions: int,
        unlock: HoldoutUnlock | None,
        strategy_hash: str | None,
        *,
        cfg: EngineConfig,
        delisted: Mapping[str, dt.date],
        successors: Mapping[str, str],
        uncertain_sids: frozenset[str],
    ) -> Iterator[tuple[SimInputs, Mapping[str, int]]]: ...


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
    equity_signal: float = 0.0  # equity at the signal close (risk sizing, max_position cap)
    stop_dist: float | None = None  # frozen price distances, raw $ at the signal session
    target_dist: float | None = None
    trail_dist: float | None = None
    max_hold: int | None = None  # per-row override at signal, else ExitSpec.max_hold
    borrow_rate: float = 0.0  # shorts: annual rate of the cost tier at the signal close
    grp: int | None = None  # M7 §2.2: group key at the signal (frozen on the position)
    short: bool = False  # M7 §3: leg of a long_short entry (single-sided: the plan decides)


@dataclass(frozen=True)
class PendingResize:
    """A resize decided at the close of `signal_session` (M7 §5.3), to fill at the entry
    leg's next fill point. `shares` = exposure shares in the basis of the signal session
    (> 0 more exposure on the position's side, < 0 less); never closes the position."""

    sid: str
    ticker: str
    shares: int
    signal_session: dt.date
    reason: str = "reweight"


@dataclass
class SimState:
    """State carried across chunks; after `finish` it is the run's result."""

    portfolio: Portfolio
    pending: list[PendingEntry] = field(default_factory=list)
    pending_resizes: list[PendingResize] = field(default_factory=list)
    sidx_of: dict[dt.date, int] = field(default_factory=dict)
    equity: list[EquityRow] = field(default_factory=list)
    counters: Counter[str] = field(default_factory=Counter)
    exclusions: Counter[str] = field(default_factory=Counter)
    exit_reasons: dict[str, str] = field(default_factory=dict)  # pending non-time exits
    last_session: dt.date | None = None
    finished: bool = False
    vol: overlay.VolScaler | None = None  # M7 §6: unit-gross return deque (vol_target)
    vol_scale: float = 1.0  # scale decided at the last rebalance (M7 §6.2)
    hedge_order: overlay.HedgeOrder | None = None  # M7 §4.2: pending hedge order
    # D-079 (M-7) margin/hedge hysteresis: skip the hedge decision at the close after a
    # margin call that covered the hedge; then cap a short re-hedge so short value stays
    # ≤ (short_margin_max_ratio − band)·equity until the uncapped target fits again.
    hedge_cooldown: bool = False
    hedge_margin_cap: bool = False

    @property
    def trades(self) -> list[TradeRecord]:
        return self.portfolio.trades

    @property
    def events(self) -> list[PortfolioEvent]:
        return self.portfolio.events


SimResult = SimState
"""Spec §12 name for the result of `simulate`/`finish`."""


def new_state(
    cfg: EngineConfig, delist_classes: DelistClasses | Mapping[str, str] | None = None
) -> SimState:
    return SimState(Portfolio(cfg, DelistClasses.of(delist_classes)))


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
    """Resolved static rules of a panel strategy (long, or short with mirrored levels — M2
    §9.4). Exits: pct or frozen price-distance stop/target/trailing, `max_hold`
    (per-row override at signal), rule exits from `x` / `state_exit` (§9.2). Sizing: fixed /
    equal (`fraction`), risk (`risk`), target_vol (per-row `size_frac`), all capped by
    `max_position` (§3.4)."""

    stop_pct: float | None
    target_pct: float | None
    max_hold: int | None
    fraction: float | None  # fixed/equal: min(sizing fraction, max_position); else None
    max_positions: int
    rebalance: str
    top_n: int | None
    hold_rank: int | None
    max_new_per_day: int | None
    max_gross: float | None
    trail_pct: float | None = None
    uses_stop_dist: bool = False
    uses_target_dist: bool = False
    uses_trail_dist: bool = False
    uses_x: bool = False
    has_state_exit: bool = False
    size_kind: str = "fixed"
    risk: float | None = None
    max_position: float = 1.0
    raw_fraction: float | None = None  # fixed/equal fraction before the max_position cap
    short: bool = False  # direction: short
    schedule: execution.Schedule = execution.Schedule()  # M7 §7 fill venues per leg
    reweight: bool = False  # M7 §5.3: resize continuing positions at each rebalance
    reweight_band: float = 0.20
    max_per_group: int | None = None  # M7 §2.2 group cap (panel `grp`)
    long_short: bool = False  # M7 §3: two legs in one book (`short` then names the leg view)
    net_target: float = 0.0  # M7 §3.2 leg budgets ((G+N)/2, (G−N)/2)
    max_short_positions: int | None = None
    top_n_short: int | None = None
    hold_rank_short: int | None = None
    fraction_short: float | None = None  # equal/fixed fraction of the short leg (capped)
    raw_fraction_short: float | None = None
    vol_target: VolTargetSpec | None = None  # M7 §6 portfolio volatility targeting
    hedge: HedgeSpec | None = None  # M7 §4 beta-hedge overlay

    @property
    def has_shorts(self) -> bool:
        """The book can hold shorts (borrow accrual, margin rule, short assumptions)."""
        return self.short or self.long_short

    def leg(self, short: bool) -> Plan:
        """The single-leg view of a long_short plan (M7 §3.2): slots, `top_n`, `hold_rank` and
        the equal fraction of that leg; `short` selects the leg. Identity for single-sided
        plans."""
        if not self.long_short:
            return self
        if not short:
            return dataclasses.replace(self, short=False)
        assert self.max_short_positions is not None
        return dataclasses.replace(
            self, short=True, max_positions=self.max_short_positions, top_n=self.top_n_short,
            hold_rank=self.hold_rank_short, fraction=self.fraction_short,
            raw_fraction=self.raw_fraction_short,
        )  # fmt: skip

    def leg_budget(self) -> float:
        """Leg budget (fraction of equity) of this (leg view of a) plan: `targets.leg_budgets`."""
        if self.long_short:
            return targets.leg_budgets("long_short", self.max_gross, self.net_target)[
                1 if self.short else 0
            ]
        side = "short" if self.short else "long"
        return targets.leg_budgets(side, self.max_gross)[1 if self.short else 0]

    def vol_cap_ratio(self) -> float:
        """M7 §6.2 cap of the vol scale: `max_gross / base_gross`. `base_gross` = the unscaled
        leg-budget sum: Σ leg budgets for `weight` sizing, Σ `fraction·slots` per leg for
        equal/fixed (equal: 1 per leg). `max_gross=None` resolves as in `targets.leg_budgets`."""
        legs = (self.leg(False), self.leg(True)) if self.long_short else (self,)
        cap = math.fsum(lg.leg_budget() for lg in legs)
        if self.size_kind == "weight":
            base = cap
        else:
            base = math.fsum(min(lg.raw_fraction or 0.0, self.max_position) * lg.max_positions
                             for lg in legs)  # fmt: skip
        return cap / base if base > 0 else 1.0

    def scaled(self, s: float) -> Plan:
        """Leg view with the equal/fixed fraction scaled by the vol scale `s` (capped by
        `max_position`); identity at s = 1 or for `weight` sizing (scaled via the budget)."""
        if s == 1.0 or self.raw_fraction is None:
            return self
        raw = s * self.raw_fraction
        return dataclasses.replace(self, raw_fraction=raw, fraction=min(raw, self.max_position))

    @property
    def tracks_resizes(self) -> bool:
        """Trades carry `n_resizes, resize_cost, max_shares` (weights or re-weighting)."""
        return self.reweight or self.size_kind == "weight"

    @property
    def exits_v2(self) -> bool:
        """Any exits-and-sizing feature in use (then trades carry `exit_levels_kind` /
        `size_kind`)."""
        return (
            self.trail_pct is not None
            or self.uses_stop_dist
            or self.uses_target_dist
            or self.uses_trail_dist
            or self.uses_x
            or self.has_state_exit
            or self.size_kind in ("risk", "target_vol")
        )

    @property
    def needs_dist(self) -> tuple[str, ...]:
        """Panel distance columns read (frozen) from the signal row."""
        return tuple(
            c
            for c, on in (
                ("stop_dist", self.uses_stop_dist),
                ("target_dist", self.uses_target_dist),
                ("trail_dist", self.uses_trail_dist),
            )
            if on
        )

    def levels_kind(self) -> str | None:
        """`exit_levels_kind` of this plan's trades (None unless `exits_v2`)."""
        if not self.exits_v2:
            return None
        parts = []
        for leg, pct, dist in (
            ("stop", self.stop_pct, self.uses_stop_dist),
            ("target", self.target_pct, self.uses_target_dist),
            ("trail", self.trail_pct, self.uses_trail_dist),
        ):
            if pct is not None:
                parts.append(f"{leg}=pct")
            elif dist:
                parts.append(f"{leg}=dist")
        if self.max_hold is not None:
            parts.append("max_hold")
        if self.uses_x or self.has_state_exit:
            parts.append("when")
        return ";".join(parts) or "none"

    @classmethod
    def of(cls, strategy: PanelStrategy) -> Plan:
        ex, sz, pf = strategy.exit_spec(), strategy.sizing_spec(), strategy.portfolio_spec()
        short = pf.direction == "short"
        long_short = pf.direction == "long_short"
        if (short or long_short) and ex.target_pct is not None and not ex.target_pct < 1:
            raise EngineError(f"short target pct must be < 1, got {ex.target_pct!r}")
        assert pf.max_position is not None
        frac: float | None = None
        frac_s: float | None = None
        n_short = pf.max_short_positions or pf.max_positions
        if sz.kind == "fixed":
            frac = frac_s = sz.fraction
        elif sz.kind == "equal":
            frac = sz.fraction if sz.fraction is not None else 1.0 / pf.max_positions
            frac_s = sz.fraction if sz.fraction is not None else 1.0 / n_short
        elif sz.kind == "risk" and ex.stop_pct is None and not ex.uses_stop_dist:
            raise EngineError("sizing 'risk' needs an exit stop (pct or price distance)")
        if ex.trail_pct is not None and not ex.trail_pct < 1:
            raise EngineError(f"trailing pct must be < 1, got {ex.trail_pct!r}")
        if ex.stop_pct is not None and not ex.stop_pct < 1:
            raise EngineError(f"stop pct must be < 1, got {ex.stop_pct!r}")
        try:
            validate_specs(pf, sz, ex)
        except ValueError as exc:
            raise EngineError(str(exc)) from exc
        return cls(
            stop_pct=ex.stop_pct,
            target_pct=ex.target_pct,
            max_hold=ex.max_hold,
            fraction=None if frac is None else min(frac, pf.max_position),
            max_positions=pf.max_positions,
            rebalance=pf.rebalance,
            top_n=pf.top_n,
            hold_rank=pf.hold_rank,
            max_new_per_day=pf.max_new_per_day,
            max_gross=pf.max_gross,
            trail_pct=ex.trail_pct,
            uses_stop_dist=ex.uses_stop_dist,
            uses_target_dist=ex.uses_target_dist,
            uses_trail_dist=ex.uses_trail_dist,
            uses_x=ex.uses_x,
            has_state_exit=ex.has_state_exit,
            size_kind=sz.kind,
            risk=sz.risk,
            max_position=pf.max_position,
            raw_fraction=frac,
            short=short,
            schedule=execution.Schedule.of(pf.execution, pf.exit_execution),
            reweight=pf.reweight,
            reweight_band=pf.reweight_band,
            max_per_group=pf.max_per_group,
            long_short=long_short,
            net_target=pf.net_target,
            max_short_positions=n_short if long_short else None,
            top_n_short=pf.top_n_short,
            hold_rank_short=pf.hold_rank_short,
            fraction_short=None
            if frac_s is None or not long_short
            else min(frac_s, pf.max_position),
            raw_fraction_short=frac_s if long_short else None,
            vol_target=pf.vol_target,
            hedge=pf.hedge,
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


SIGNAL_COLUMNS: tuple[str, ...] = (
    "sid", "session", "c", "e", "score", "x",
    "stop_dist", "target_dist", "trail_dist", "size_frac", "max_hold",
)  # fmt: skip
"""Panel columns kept per session for the loop (entries read the frozen distances,
`size_frac` and the `max_hold` override from the signal row)."""

SIGNAL_EXTENSIONS: tuple[str, ...] = ("weight", "grp")
"""Protocol-v3 extension columns kept with `SIGNAL_COLUMNS` when the specs ask for them
(M7 §5 weights, §2.2 groups)."""

LEG_COLUMNS: tuple[str, ...] = ("c_s", "e_s", "score_s")
"""Short-leg columns of a long_short panel (M7 §3), kept with `SIGNAL_COLUMNS`."""

STATE_COLUMNS: tuple[str, ...] = (
    "gain",
    "held",
    "entry_price_adj",
    "peak_close_adj",
    "trough_close_adj",
)
"""Engine-supplied columns of the `held` frame passed to `state_exit` (M2 §8.3)."""


def prepare_panel(
    strategy: PanelStrategy, inputs: SimInputs, plan: Plan | None = None
) -> tuple[dict[dt.date, pl.DataFrame], Counter[str]]:
    """Call `prepare` ONCE on the chunk frame (warm-up + own sessions), check the §8.1
    contract, and return the panel rows of the own sessions by session (`SIGNAL_COLUMNS`),
    plus the universe exclusion counts of the own sessions.

    Rows kept: `c | e | x` — or, when the plan has a stateful exit, every row (held sids need
    their row on every session) together with the strategy's `_st_*` state-input columns,
    obtained from `prepare_with_state` when the strategy has it. A hedged
    rule (M7 §4.2) also keeps every row with a non-null `beta_h` (β of held sids)."""
    if not inputs.sessions:
        return {}, Counter()
    frame = inputs.strategy_frame()
    if isinstance(strategy, M1PanelAdapter):
        strategy.bind(inputs.attrs)
    ctx = panel_context(inputs, frame)
    stateful = plan is not None and plan.has_state_exit
    with_state = getattr(strategy, "prepare_with_state", None) if stateful else None
    specs = {"portfolio": strategy.portfolio_spec(), "sizing": strategy.sizing_spec()}
    want = required_extensions(**specs)
    if with_state is not None:
        full = with_state(frame, ctx)
        st_cols = [c for c in full.columns if c.startswith("_st_")]
        panel = full.select(list(panel_schema(want)))
        validate_panel(panel, frame, ctx, **specs)
        panel = panel.hstack(full.select(st_cols)) if st_cols else panel
        del full
    else:
        st_cols = []
        panel = strategy.prepare(frame, ctx)
        validate_panel(panel, frame, ctx, **specs)
    del frame
    own = panel.filter(pl.col("session") >= inputs.sessions[0])
    if isinstance(strategy, M1PanelAdapter):
        excluded = Counter(strategy.excluded)
    else:
        vc = own.get_column("u_excl").drop_nulls().value_counts()
        excluded = Counter({str(k): int(v) for k, v in vc.iter_rows()})
    legs = [c for c in want if c in LEG_COLUMNS]
    beta = [c for c in want if c == "beta_h"]  # M7 §4.2: β of every row (held sids too)
    if not stateful:
        keep = pl.col("c") | pl.col("e") | pl.col("x")
        if legs:
            keep = keep | pl.col("c_s") | pl.col("e_s")
        if beta:
            keep = keep | pl.col("beta_h").is_not_null()
        own = own.filter(keep)
    ext = [c for c in want if c in SIGNAL_EXTENSIONS] + legs + beta
    rows = own.select(*SIGNAL_COLUMNS, *ext, *st_cols)
    parts = {
        k[0]: v for k, v in rows.partition_by("session", as_dict=True, maintain_order=True).items()
    }
    return parts, excluded


def panel_context(inputs: SimInputs, frame: pl.DataFrame | None = None) -> PanelContext:
    """The `PanelContext` of a chunk (M7 §8.2): calendar incl. warm-up, first own session,
    `splits`/`suspects` = `prior_*` ∪ the chunk's own tables, nothing after its last session.
    Every caller of a strategy's `prepare` on engine inputs uses it (the engine, the
    baseline universe panel), so a cached panel never depends on who computed it."""
    frame = inputs.strategy_frame() if frame is None else frame
    last = inputs.sessions[-1]
    return PanelContext(
        sessions=tuple(sorted(set(inputs.warmup) | set(inputs.sessions))),
        first_signal_session=inputs.sessions[0],
        splits=_with_prior(inputs.prior_splits, _ctx_splits(inputs.actions, last), "ex_date",
                           last),
        suspects=_with_prior(inputs.prior_suspects, _ctx_suspects(frame, last), "session",
                             last),
    )  # fmt: skip


def _ctx_splits(actions: pl.DataFrame, last: dt.date) -> pl.DataFrame:
    """`PanelContext.splits` (M7 §8.2): the applied splits of `SimInputs.actions` (D-034;
    stock dividends are `split` rows, D-043 mismatches never appear), `ex_date` = the session
    the portfolio acts on, nothing after `last`."""
    if actions.height == 0 or "kind" not in actions.columns:
        return pl.DataFrame(schema=SPLITS_SCHEMA)
    return (
        actions.filter((pl.col("kind") == "split") & (pl.col("session") <= last))
        .select(
            pl.col("sid").cast(pl.Utf8),
            pl.col("session").cast(pl.Date).alias("ex_date"),
            pl.col("value").cast(pl.Float64).alias("ratio"),
        )
        .unique(["sid", "ex_date"], keep="first", maintain_order=True)
        .sort("sid", "ex_date")
    )


def _ctx_suspects(frame: pl.DataFrame, last: dt.date) -> pl.DataFrame:
    """`PanelContext.suspects` (M7 §8.2): the D-044 candidates the store marked
    (`suspect_ca`, same rows as `Chunk.suspect_ca()`, warm-up included), nothing after
    `last`."""
    if "suspect_ca" not in frame.columns:
        return pl.DataFrame(schema=SUSPECTS_SCHEMA)
    return (
        frame.filter(pl.col("suspect_ca").fill_null(False) & (pl.col("session") <= last))
        .select(pl.col("sid").cast(pl.Utf8), pl.col("session").cast(pl.Date))
        .unique(maintain_order=True)
        .sort("sid", "session")
    )


def _with_prior(
    prior: pl.DataFrame | None, own: pl.DataFrame, date_col: str, last: dt.date
) -> pl.DataFrame:
    """`prior ∪ own` (key columns of `own`), one row per (sid, date), nothing after `last`."""
    if prior is None or prior.height == 0:
        return own
    both = pl.concat([prior.select(own.columns).cast(own.schema), own])  # type: ignore[arg-type]
    return (
        both.filter(pl.col(date_col) <= last)
        .unique(["sid", date_col], keep="last", maintain_order=True)
        .sort("sid", date_col)
    )


def _own_history(inputs: SimInputs) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The chunk's own (splits, suspects) in `SPLITS_SCHEMA` / `SUSPECTS_SCHEMA` (sessions
    `sessions[0]..sessions[-1]`), to extend the next chunk's `prior_*`."""
    lo, hi = inputs.sessions[0], inputs.sessions[-1]
    sp = _ctx_splits(inputs.actions, hi).filter(pl.col("ex_date") >= lo)
    su = _ctx_suspects(inputs.strategy_frame(), hi).filter(pl.col("session") >= lo)
    return sp, su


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


_ANY_SHARES = 1 << 62  # `open_fill` shares_wanted to read the bare participation cap


def _has_levels(pos: Any) -> bool:
    lv = pos.levels
    return pos.trail is not None or lv.stop is not None or lv.target is not None


def _minute_fallback(
    state: SimState, d: dt.date, sid: str, ticker: str, reason: str, step: str
) -> None:
    state.counters[f"minute_fallback_{reason}"] += 1
    _engine_event(
        state.portfolio, d, sid, ticker, "minute_fallback", f"reason={reason} step={step}"
    )


def _minute_open(
    state: SimState,
    minute: MinuteMode,
    m: pl.DataFrame | None,
    side: str,
    d: dt.date,
    sid: str,
    ticker: str,
    day_open: float,
    step: str,
) -> tuple[float, int | None]:
    """Opening reference (§6.1) and participation cap; daily open + no cap on fallback."""
    ref, cap, why = open_fill(m, side, _ANY_SHARES, minute.cfg)  # type: ignore[arg-type]
    if why is not None or ref is None:
        _minute_fallback(state, d, sid, ticker, why or "no_open_minutes", step)
        return day_open, None
    return ref, cap


# --------------------------------------------------------------------------- simulate


def simulate(
    inputs: SimInputs,
    strategy: StrategyLike,
    cfg: EngineConfig,
    state: SimState | None = None,
    *,
    finalize: bool = True,
    delist_classes: DelistClasses | Mapping[str, str] | None = None,
    minute: MinuteMode | None = None,
) -> SimState:
    """Run §8 steps 0–6 over `inputs.sessions`, mutating and returning `state` (a fresh one if
    None). With `finalize`, `finish` is called after the last session (§8.7). `minute` selects
    the minute fill model (M5 §6; None = daily, unchanged)."""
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
    pf.allow_negative_cash = plan.long_short  # P-M7-3
    vt = plan.vol_target
    if vt is not None and state.vol is None:
        assert vt.min_obs is not None
        state.vol = overlay.VolScaler(vt.window, vt.min_obs)
    sig_parts, excluded = prepare_panel(pstrat, inputs, plan)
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
            if not rename_basis_ok(pos.last_close, float(r["open"]), acts_d, sid, new):
                # D-050: no continuation across a price-basis break; stale rule instead
                _engine_event(pf, d, sid, pos.ticker_last, "rename_basis_mismatch", detail)
                pf.close_stale(sid, d, i, rename_basis_mismatch=True)
                state.exit_reasons.pop(sid, None)
                state.counters["rename_basis_mismatch"] += 1
                continue
            pf.rename(sid, new, d, detail)
            if sid in state.exit_reasons:
                state.exit_reasons[new] = state.exit_reasons.pop(sid)
            #: a resize decided under the old sid follows the position
            state.pending_resizes = [
                dataclasses.replace(pr, sid=new) if pr.sid == sid else pr
                for pr in state.pending_resizes
            ]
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
        if pf.hedge is not None:  # M7 §4.2: the hedge's splits and dividends
            for kind, value in sorted(acts_d.get(pf.hedge.sid, ()), key=lambda e: e[0] != "split"):
                if kind == "split":
                    pf.hedge_split(value, d)
                else:
                    pf.hedge_dividend(value, d)

        # M5 §6.3 candidate-day loading: one minute read for the sids that need it on d
        mins: dict[str, pl.DataFrame] = {}
        if minute is not None:
            open_exit = plan.schedule.exit == "open"
            cands = [
                s
                for s in pf.held_sids()
                if s in rows
                and (
                    (open_exit and pf.positions[s].exit_signal_session is not None)
                    or _has_levels(pf.positions[s])
                )
            ]
            if plan.schedule.entry == "open":
                cands += [p.sid for p in state.pending if p.sid in rows]
                for pr in state.pending_resizes:
                    if pr.sid in rows and pr.sid not in cands:
                        cands.append(pr.sid)
            mins = minute.frames(d, cands)

        # 2. pending exits (time, rebalance_out) at the open (exit leg `next_open`)
        for sid in pf.held_sids() if plan.schedule.exit == "open" else ():
            pos = pf.positions[sid]
            if pos.exit_signal_session is None or sid not in rows:
                continue
            r = rows[sid]
            ref = float(r["open"])
            if minute is not None:
                side = "buy" if pos.is_short else "sell"
                ref, _ = _minute_open(state, minute, mins.get(sid), side, d, sid, r["ticker"],
                                      ref, "open_exit")  # fmt: skip
            pf.close_position(
                sid,
                exit_session=d,
                exit_sidx=i,
                reason=state.exit_reasons.pop(sid, "time"),
                exit_ref_raw=ref,
                exit_src=r["src"],
                mdv20_usd=pos.last_mdv20_usd,
                adv_sh_raw=pos.last_adv_sh_raw,
            )

        # 3. pending resizes (M7 §5.3), then entries at the open in rank order (entry leg
        # `next_open`)
        if plan.schedule.entry == "open":
            if state.pending_resizes:
                _fill_resizes(state, rows, acts_d, d, cfg, "open", minute, mins)
            pending, state.pending = state.pending, []
            for pe in pending:
                _fill_entry(state, pe, rows.get(pe.sid), acts_d.get(pe.sid, ()), d, i, plan,
                            cfg, minute, mins.get(pe.sid))  # fmt: skip
            if state.hedge_order is not None:
                _fill_hedge(state, day, acts_d, d, "open", cfg)

        # 4. stop / target (incl. positions entered at today's open)
        for sid in pf.held_sids():
            r = rows.get(sid)
            if r is None:
                continue
            pos = pf.positions[sid]
            res: fills.ExitHit | Fallback | None = None
            extra = 0.0
            if minute is not None:
                if not _has_levels(pos):
                    continue
                side = "short" if pos.is_short else "long"
                res = resolve_exit(mins.get(sid), pos.levels, side, pos.entry_session == d,
                                   minute.cfg, trail=pos.trail)  # type: ignore[arg-type]  # fmt: skip
                if isinstance(res, Fallback):
                    _minute_fallback(state, d, sid, r["ticker"], res.reason, "exit_walk")
                elif res is not None:
                    hs = costs.tier_for(pos.last_mdv20_usd, cfg).half_spread_bps
                    extra = stop_extra_bps(res, hs, minute.cfg) if cfg.costs_enabled else 0.0
            if minute is None or isinstance(res, Fallback):
                res = fills.evaluate_exit_bar_trailing(
                    float(r["open"]),
                    float(r["high"]),
                    float(r["low"]),
                    pos.levels.stop,
                    pos.levels.target,
                    pos.trail,
                    is_entry_session=pos.entry_session == d,
                    short=pos.is_short,
                )
            hit = res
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
                    extra_cost_bps=extra,
                )

        # 4b. close fills (M7 §7): exits, then entries, of the `next_close` legs. Positions
        # entered here had no intrabar exposure on d (step 4 ran before).
        entered_at_close = _close_fills(state, rows, acts_d, d, i, plan, cfg)
        if plan.schedule.entry == "close" and state.hedge_order is not None:
            _fill_hedge(state, day, acts_d, d, "close", cfg)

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
                if sid not in entered_at_close:  # the high of d preceded a close entry
                    pf.raise_trail(sid, float(r["high"]), float(r["low"]))
        if pf.hedge is not None:
            hr = _rows(day, [pf.hedge.sid]).get(pf.hedge.sid)
            if hr is not None:
                pf.hedge_mark(d, float(hr["close"]), ticker=hr["ticker"],
                              mdv20_usd=_num(hr["mdv20_usd"]), adv_sh_raw=_adv_raw(hr))  # fmt: skip
        if plan.has_shorts or pf.hedge is not None:
            pf.accrue_borrow(d, getattr(cfg, "cost_multiplier", 1.0))
        state.equity.append(pf.mark_equity(d))
        if plan.hedge is not None:  # equity.csv: hedge value and cumulative hedge P&L
            hv = 0.0 if pf.hedge is None else pf.hedge.value
            state.equity[-1] = dataclasses.replace(
                state.equity[-1], hedge_value=hv, hedge_pnl_cum=pf.hedge_cash + hv
            )
        if state.vol is not None and len(state.equity) > 1:  # u_d = PnL_d / G_{d−1}
            prev_row = state.equity[-2]
            g_prev = prev_row.gross_value
            if g_prev is not None and prev_row.hedge_value is not None:  # D-075: stock legs
                g_prev -= abs(prev_row.hedge_value)
                if g_prev <= 1e-9 * max(1.0, abs(prev_row.hedge_value)):  # hedge only
                    g_prev = 0.0
            state.vol.update(state.equity[-1].equity - prev_row.equity, g_prev)
        margin = (plan.has_shorts or pf.hedge is not None) and _margin_call(state, d, cfg)
        for sid in pf.held_sids():
            pos = pf.positions[sid]
            if (
                pos.exit_signal_session is None
                and pos.max_hold is not None
                and i - pos.entry_sidx >= pos.max_hold
            ):
                pf.set_exit_pending(sid, d)
        if plan.uses_x or plan.has_state_exit:
            _rule_exits(state, pstrat, plan, sig_parts.get(d), rows, d, i)
        for sid in [s for s in state.exit_reasons if s not in pf.positions]:
            del state.exit_reasons[sid]  # closed otherwise (stop, delisting, …)
        if day.height and not margin and is_rebalance_session(prev, d, plan.rebalance):
            sig_d = sig_parts.get(d)
            if plan.hedge is not None:
                sig_d = _exclude_hedge_instrument(state, plan.hedge, sig_d, day, d)
            if state.vol is not None:
                _vol_decide(state, plan, d)
            if plan.long_short:
                _long_short(state, inputs, sig_d, day, d, plan)
            elif plan.rebalance == "daily":
                _signal_mode(state, inputs, sig_d, day, d, plan)
            else:
                state.counters["rebalance_sessions"] += 1
                _rebalance(state, inputs, sig_d, day, d, plan)
        if plan.hedge is not None and not margin:
            if state.hedge_cooldown:  # D-079 (M-7): no re-hedge in the session after
                state.hedge_cooldown = False  # the margin reduction
                state.counters["hedge_margin_cooldown"] += 1
                _engine_event(pf, d, "", plan.hedge.ticker, "hedge_margin_cooldown", "")
            else:
                _hedge_decide(state, plan, plan.hedge, sig_parts.get(d), day, d)
        if state.vol is not None:  # equity.csv: scale in force after the close of d, σ_d
            state.equity[-1] = dataclasses.replace(
                state.equity[-1], vol_scale=state.vol_scale,
                realised_vol=state.vol.realised_vol(),
            )  # fmt: skip
        prev = d
    if finalize:
        finish(state)
    return state


def _vol_decide(state: SimState, plan: Plan, d: dt.date) -> None:
    """M7 §6.2 at the close of rebalance session d: `state.vol_scale` from the unit-gross
    returns through d (nothing later); warm-up → 1.0 (event + counter `vol_scale_warmup`)."""
    assert state.vol is not None and plan.vol_target is not None
    s, sigma = state.vol.scale(plan.vol_target.target, plan.vol_cap_ratio())
    state.vol_scale = s
    if sigma is None:
        state.counters["vol_scale_warmup"] += 1
        _engine_event(state.portfolio, d, "", "", "vol_scale_warmup",
                      f"valid_sessions={len(state.vol.returns)} "
                      f"min_obs={state.vol.min_obs}")  # fmt: skip
    else:
        _engine_event(
            state.portfolio,
            d,
            "",
            "",
            "vol_scale",
            f"scale={s!r} realised_vol={sigma!r} target={plan.vol_target.target!r}",
        )


def _hedge_sid(state: SimState, spec: HedgeSpec, day: pl.DataFrame) -> str | None:
    """The hedge instrument's sid on d: the held hedge's sid, else the sid printing under the
    PIT ticker `spec.ticker` on d (first by sid if several; None if none prints)."""
    if state.portfolio.hedge is not None:
        return state.portfolio.hedge.sid
    hit = day.filter(pl.col("ticker") == spec.ticker)["sid"].sort()
    return hit[0] if hit.len() else None


def _exclude_hedge_instrument(
    state: SimState, spec: HedgeSpec, sig_d: pl.DataFrame | None, day: pl.DataFrame, d: dt.date
) -> pl.DataFrame | None:
    """M7 §4.2: the hedge sid is never one of the strategy's own candidates (event + counter
    `hedge_instrument_excluded` when it was one at d)."""
    hs = _hedge_sid(state, spec, day)
    if sig_d is None or hs is None:
        return sig_d
    cols = [c for c in ("c", "e", "c_s", "e_s") if c in sig_d.columns]
    me = pl.col("sid") == hs
    if sig_d.filter(me & pl.any_horizontal(cols)).height:
        _engine_event(state.portfolio, d, hs, spec.ticker, "hedge_instrument_excluded", "")
        state.counters["hedge_instrument_excluded"] += 1
    return sig_d.with_columns(pl.when(me).then(False).otherwise(pl.col(c)).alias(c) for c in cols)


def _hedge_decide(
    state: SimState,
    plan: Plan,
    spec: HedgeSpec,
    sig_d: pl.DataFrame | None,
    day: pl.DataFrame,
    d: dt.date,
) -> None:
    """M7 §4.2 at the close of d (after exits and new entries were decided): target
    `H* = −Σ sign·|value|·β` over open positions not exiting (value at the close of d) and
    the entries pending for d+1 (target notional); β = panel `beta_h` at d (bars ≤ d), null →
    1.0 (`hedge_beta_default`), or the constant ratio. D-075: continuing positions count at
    their value after a pending resize (the vol-scaled stock legs).
    If `|H* − H| > band·equity` an order for the difference (whole shares at the instrument's
    close of d) replaces any unfilled
    one; otherwise the pending order is dropped (the decision at d supersedes it)."""
    pf = state.portfolio
    hs = _hedge_sid(state, spec, day)
    h = pf.hedge
    hr = _rows(day, [hs]).get(hs) if hs is not None else None
    close = float(hr["close"]) if hr is not None else (h.last_close if h is not None else None)
    if hs is None or close is None:
        _engine_event(pf, d, hs or "", spec.ticker, "hedge_no_bar", "no instrument bar to size")
        state.counters["hedge_no_bar"] += 1
        return
    betas: dict[str, Any] = {}
    if spec.ratio == "beta" and sig_d is not None:
        betas = dict(sig_d.select("sid", "beta_h").iter_rows())
    lines: list[overlay.Exposure] = []
    resized = {pr.sid: pr.shares for pr in state.pending_resizes}
    for sid in pf.held_sids():
        pos = pf.positions[sid]
        if pos.exit_signal_session is not None:
            continue
        b = _num(betas.get(sid)) if spec.ratio == "beta" else float(spec.ratio)
        # D-075: value after the pending resize (re-weighting / vol scale of the stock legs)
        value = abs(pos.shares * pos.last_close) + resized.get(sid, 0) * pos.last_close
        lines.append(overlay.Exposure(sid, pos.is_short, value, b))
    for pe in state.pending:
        b = _num(betas.get(pe.sid)) if spec.ratio == "beta" else float(spec.ratio)
        lines.append(overlay.Exposure(pe.sid, pe.short or plan.short, pe.target_notional, b))
    target, n_default = overlay.hedge_target(lines)
    if n_default:
        state.counters["hedge_beta_default"] += n_default
    cur = h.value if h is not None else 0.0
    eq = pf.equity()
    if state.hedge_margin_cap:  # D-079 (M-7): hysteresis after a hedge margin call
        room = (pf.cfg.short_margin_max_ratio - spec.band) * max(eq, 0.0)
        cap = max(0.0, room - pf.short_value(hedge=False))
        if target < -cap:
            _engine_event(pf, d, hs, spec.ticker, "hedge_margin_capped",
                          f"target={target!r} cap={-cap!r} equity={eq!r}")  # fmt: skip
            state.counters["hedge_margin_capped"] += 1
            target = -cap
        else:
            state.hedge_margin_cap = False
    n = overlay.hedge_order_shares(target, cur, eq, spec.band, close)
    state.hedge_order = None
    if n == 0:
        return
    ticker = hr["ticker"] if hr is not None else spec.ticker
    mdv = _num(hr["mdv20_usd"]) if hr is not None else (h.last_mdv20_usd if h else None)
    adv = _adv_raw(hr) if hr is not None else (h.last_adv_sh_raw if h else None)
    rate = 0.0
    if (h.shares if h is not None else 0.0) + n < 0:
        got, why = shortable(close, mdv, pf.cfg)
        if got is None:
            _engine_event(pf, d, hs, ticker, "hedge_not_shortable", why)
            state.counters["hedge_not_shortable"] += 1
            return
        rate = got
    state.hedge_order = overlay.HedgeOrder(hs, ticker, n, d, mdv, adv, rate)
    state.counters["hedge_orders"] += 1
    _engine_event(pf, d, hs, ticker, "hedge_order",
                  f"target={target!r} current={cur!r} equity={eq!r} shares={n:+d} "
                  f"close={close!r}")  # fmt: skip


def _fill_hedge(
    state: SimState,
    day: pl.DataFrame,
    acts_d: Mapping[str, Sequence[tuple[str, float]]],
    d: dt.date,
    venue: execution.Venue,
    cfg: EngineConfig,
) -> None:
    """M7 §4.2: fill the pending hedge order at the rule's entry fill point on d (after the
    strategy's own fills). No instrument bar → stays pending (`hedge_no_bar`). Shares are
    converted by a split effective on d. The participation cap applies (`hedge_capped`, the
    rest is dropped: the next close re-sizes); a long hedge increase in a single-sided book is
    cash-capped (`hedge_cash_limited`). A `margin_call` order covers the whole hedge,
    uncapped. Costs: the instrument's own tier cost and commission at `venue`."""
    pf = state.portfolio
    o = state.hedge_order
    assert o is not None
    r = _rows(day, [o.sid]).get(o.sid)
    if r is None:
        _engine_event(pf, d, o.sid, o.ticker, "hedge_no_bar", f"signal={o.signal_session}")
        state.counters["hedge_no_bar"] += 1
        return
    state.hedge_order = None
    h = pf.hedge
    cur = h.shares if h is not None else 0.0
    ratio = math.prod(v for k, v in acts_d.get(o.sid, ()) if k == "split")
    adv = None if o.adv_sh_raw is None else o.adv_sh_raw * ratio
    ref = float(r["close"] if venue == "close" else r["open"])
    n: float
    if o.reason == "margin_call":
        if h is None or cur >= 0:
            return
        n = -cur
    else:
        n = int(o.shares * ratio)
        part = cfg.close_participation if venue == "close" else cfg.max_participation
        if adv is not None and math.isfinite(adv) and adv > 0:
            cap = max(1, math.floor(part * adv))
            if abs(n) > cap:
                _engine_event(pf, d, o.sid, r["ticker"], "hedge_capped",
                              f"wanted={n} cap={cap} adv_sh_raw={adv!r}")  # fmt: skip
                state.counters["hedge_capped"] += 1
                n = cap if n > 0 else -cap
    if not n:
        return
    side: costs.Side = "buy" if n > 0 else "sell"
    k = abs(n)
    cb = costs.cost_bps(ref, o.mdv20_usd, k, adv, cfg, venue)
    fill = costs.fill_price(ref, side, cb.total)
    if not fill > 0:
        _engine_event(pf, d, o.sid, r["ticker"], "hedge_too_small", f"fill={fill!r}")
        return
    long_add = max(0.0, cur + n) - max(0.0, cur)
    if n > 0 and long_add > 0 and not pf.allow_negative_cash:
        comm = costs.commission(k, k * fill, side, cfg).total  # type: ignore[arg-type]
        if k * fill + comm > pf.cash:
            cover = n - long_add
            room = pf.cash - cover * fill - comm
            m = cover + max(0, math.floor(room / fill))
            _engine_event(pf, d, o.sid, r["ticker"], "hedge_cash_limited",
                          f"wanted={n} shares={m} cash={pf.cash!r}")  # fmt: skip
            state.counters["hedge_cash_limited"] += 1
            n = int(m)
            if n < 1:
                return
            k = n
            cb = costs.cost_bps(ref, o.mdv20_usd, k, adv, cfg, venue)
            fill = costs.fill_price(ref, side, cb.total)
    commission = costs.commission(k, k * fill, side, cfg).total  # type: ignore[arg-type]
    pf.trade_hedge(o.sid, r["ticker"], n, price_raw=ref, fill=fill, commission=commission,
                   session=d, reason=o.reason, borrow_rate=o.borrow_rate,
                   mdv20_usd=o.mdv20_usd, adv_sh_raw=adv)  # fmt: skip
    state.counters["hedge_fills"] += 1


def _margin_call(state: SimState, d: dt.date, cfg: EngineConfig) -> bool:
    """M2 §9.4 at the close of d: if equity ≤ 0 or short value > `short_margin_max_ratio` ×
    equity, every open short not already exiting gets a pending `margin_call` cover for the
    next open (event `margin_call`). Returns True when triggered (no new entries at d)."""
    pf = state.portfolio
    shorts = [s for s in pf.held_sids() if pf.positions[s].is_short]
    h = pf.hedge
    hedge_short = h is not None and h.shares < 0
    if not shorts and not hedge_short:
        return False
    eq, sv = pf.equity(), pf.short_value()
    if eq > 0 and sv <= cfg.short_margin_max_ratio * eq:
        return False
    state.counters["margin_call"] += 1
    for s in shorts:
        pos = pf.positions[s]
        _engine_event(pf, d, s, pos.ticker_last, "margin_call",
                      f"equity={eq!r} short_value={sv!r}")  # fmt: skip
        if pos.exit_signal_session is None:
            pf.set_exit_pending(s, d)
        state.exit_reasons[s] = "margin_call"
    if hedge_short:  # M7 §4.2: the margin call covers the short hedge like any short
        assert h is not None
        _engine_event(pf, d, h.sid, h.ticker, "margin_call",
                      f"equity={eq!r} short_value={sv!r} hedge")  # fmt: skip
        state.hedge_order = overlay.HedgeOrder(
            h.sid, h.ticker, math.ceil(-h.shares), d, h.last_mdv20_usd, h.last_adv_sh_raw,
            0.0, "margin_call",
        )  # fmt: skip
        state.hedge_cooldown = state.hedge_margin_cap = True  # D-079 (M-7)
    return True


def _close_fills(
    state: SimState,
    rows: Mapping[str, Mapping[str, Any]],
    acts_d: Mapping[str, Sequence[tuple[str, float]]],
    d: dt.date,
    i: int,
    plan: Plan,
    cfg: EngineConfig,
) -> set[str]:
    """M7 §7 close-time fills on d: pending exits of a `next_close` exit leg at the day-bar
    close (no bar → stay pending), then pending resizes and entries of a `next_close` entry
    leg (no bar → `unfilled_no_bar`). Minute mode uses the day close too. Returns the sids
    entered at this close.

    An exit at the close is capped at `max(1, floor(close_participation · ADV))` shares (ADV
    of the previous close; unknown ADV → not capped): a larger position sells the cap as a
    partial exit (a resize, reason `exit_partial`, event `close_participation_capped`) and
    the rest stays pending for the next close."""
    pf = state.portfolio
    if plan.schedule.exit == "close":
        for sid in pf.held_sids():
            pos = pf.positions[sid]
            if pos.exit_signal_session is None or sid not in rows:
                continue
            r = rows[sid]
            cap = close_exit_cap(pos.last_adv_sh_raw, cfg)
            if (
                cap is not None
                and abs(pos.shares) > cap
                and _partial_close_exit(state, sid, r, d, cap, cfg)
            ):
                continue
            pf.close_position(
                sid,
                exit_session=d,
                exit_sidx=i,
                reason=state.exit_reasons.pop(sid, "time"),
                exit_ref_raw=float(r["close"]),
                exit_src=r["src"],
                mdv20_usd=pos.last_mdv20_usd,
                adv_sh_raw=pos.last_adv_sh_raw,
            )
    entered: set[str] = set()
    if plan.schedule.entry == "close":
        if state.pending_resizes:
            _fill_resizes(state, rows, acts_d, d, cfg, "close")
        pending, state.pending = state.pending, []
        for pe in pending:
            _fill_entry(state, pe, rows.get(pe.sid), acts_d.get(pe.sid, ()), d, i, plan, cfg,
                        venue="close")  # fmt: skip
            if pe.sid in pf.positions and pf.positions[pe.sid].entry_session == d:
                entered.add(pe.sid)
    return entered


def close_exit_cap(adv_sh_raw: float | None, cfg: EngineConfig) -> int | None:
    """Shares an exit at the close may sell per session: `max(1, floor(close_participation ·
    ADV))`; None (not capped) when the ADV is unknown or non-positive."""
    if adv_sh_raw is None or not math.isfinite(adv_sh_raw) or adv_sh_raw <= 0:
        return None
    return max(1, math.floor(cfg.close_participation * adv_sh_raw))


def _partial_close_exit(
    state: SimState, sid: str, r: Mapping[str, Any], d: dt.date, cap: int, cfg: EngineConfig
) -> bool:
    """Sell (cover) `cap` shares of a pending close exit at the close of d; the exit stays
    pending. False (caller closes in full) if the post-cost fill is not positive."""
    pf = state.portfolio
    pos = pf.positions[sid]
    side: costs.Side = "buy" if pos.is_short else "sell"
    ref = float(r["close"])
    cb = costs.cost_bps(ref, pos.last_mdv20_usd, cap, pos.last_adv_sh_raw, cfg, "close")
    fill = costs.fill_price(ref, side, cb.total)
    if not fill > 0:
        return False
    commission = costs.commission(cap, cap * fill, side, cfg).total
    held = abs(pos.shares)
    pf.resize(sid, cap if pos.is_short else -cap, price_raw=ref, fill=fill,
              commission=commission, session=d, reason="exit_partial")  # fmt: skip
    state.counters["close_participation_capped"] += 1
    _engine_event(pf, d, sid, r["ticker"], "close_participation_capped",
                  f"exit shares={cap} of {held!r} cap={cap} close={ref!r}")  # fmt: skip
    return True


def _fill_resizes(
    state: SimState,
    rows: Mapping[str, Mapping[str, Any]],
    acts_d: Mapping[str, Sequence[tuple[str, float]]],
    d: dt.date,
    cfg: EngineConfig,
    venue: execution.Venue,
    minute: MinuteMode | None = None,
    mins: Mapping[str, pl.DataFrame] | None = None,
) -> None:
    """M7 §5.3: fill the pending resizes at `venue` of d in queue order (reductions first).

    Skipped (event) if the position is gone or its exit is pending, or there is no bar on d.
    Shares are converted by a split effective on d and rounded toward zero, never closing.
    Increases: participation cap (`max_participation`, or `close_participation` at the
    close; ADV of the previous close in the current basis), cash cap for long buys, minute
    opening-window cap in minute mode. Reductions are not capped. Costs: M1 side costs on
    the traded shares at the venue's reference price (minute opening reference at the open
    in minute mode)."""
    pf = state.portfolio
    orders, state.pending_resizes = state.pending_resizes, []
    for pr in orders:
        pos = pf.positions.get(pr.sid)
        if pos is None or pos.exit_signal_session is not None:
            why = "not_held" if pos is None else "exit_pending"
            _engine_event(pf, d, pr.sid, pr.ticker, "resize_skipped", f"reason={why}")
            continue
        r = rows.get(pr.sid)
        if r is None:
            _engine_event(pf, d, pr.sid, pr.ticker, "resize_unfilled_no_bar",
                          f"signal={pr.signal_session}")  # fmt: skip
            continue
        ratio = math.prod(v for k, v in acts_d.get(pr.sid, ()) if k == "split")
        n = fills.clamp_reduction(int(pr.shares * ratio), pos.shares)
        if n == 0:
            continue
        increase = n > 0
        buy = increase != pos.is_short  # long increase or short reduction
        side: costs.Side = "buy" if buy else "sell"
        ref = float(r["close"] if venue == "close" else r["open"])
        mcap: int | None = None
        if minute is not None and venue == "open":
            ref, mcap = _minute_open(state, minute, (mins or {}).get(pr.sid), side, d, pr.sid,
                                     r["ticker"], ref, "resize")  # fmt: skip
        adv, mdv = pos.last_adv_sh_raw, pos.last_mdv20_usd
        part = cfg.close_participation if venue == "close" else cfg.max_participation
        k = abs(n)
        cb0 = costs.cost_bps(ref, mdv, k, adv, cfg, venue)
        fill0 = costs.fill_price(ref, side, cb0.total)

        def comm(m: int, notional: float, side: costs.Side = side) -> float:
            return costs.commission(m, notional, side, cfg).total

        k, evs = fills.resize_fill_shares(
            k, increase=increase, adv_sh_raw=adv, participation=part, fill_price=fill0,
            cash=pf.cash if increase and buy and not pf.allow_negative_cash else None,
            commission_fn=comm,
        )  # fmt: skip
        if increase and mcap is not None and k > mcap:
            k, evs = mcap, (*evs, "open_participation_capped")
        detail = f"wanted={abs(n)} shares={k} {venue}={ref!r} adv_sh_raw={adv!r}"
        for e in evs:
            state.counters[e if e != "cash_limited" else "resize_cash_limited"] += 1
            _engine_event(pf, d, pr.sid, r["ticker"], e, detail)
        if k < 1 or not fill0 > 0:
            _engine_event(pf, d, pr.sid, r["ticker"], "resize_too_small", detail)
            continue
        cb = costs.cost_bps(ref, mdv, k, adv, cfg, venue)
        fill = costs.fill_price(ref, side, cb.total)
        commission = comm(k, k * fill)
        if (
            buy
            and not pos.is_short
            and not pf.allow_negative_cash
            and k * fill + commission > pf.cash
        ):  # pragma: no cover
            fill = fill0
            commission = comm(k, k * fill)
        pf.resize(pr.sid, k if buy else -k, price_raw=ref, fill=fill, commission=commission,
                  session=d, reason=pr.reason)  # fmt: skip
        state.counters["resizes"] += 1


def _fill_entry(
    state: SimState,
    pe: PendingEntry,
    r: Mapping[str, Any] | None,
    acts: Sequence[tuple[str, float]],
    d: dt.date,
    i: int,
    plan: Plan,
    cfg: EngineConfig,
    minute: MinuteMode | None = None,
    m: pl.DataFrame | None = None,
    *,
    venue: execution.Venue = "open",
) -> None:
    """§8.3 for one pending entry (no state change other than the portfolio/events). Minute
    mode: opening reference and participation cap from the minutes `m` (M5 §6.1).
    `venue="close"` (M7 §7): reference = the day-bar close of d, same costs, volume cap
    `close_participation·ADV` (event `close_participation_capped`), never minutes."""
    pf = state.portfolio
    plan = plan.leg(pe.short)
    if pe.sid in pf.positions:  # became held meanwhile (rename continuation)
        _engine_event(pf, d, pe.sid, pe.ticker, "skipped_already_held", "")
        return
    if r is None:
        _engine_event(pf, d, pe.sid, pe.ticker, "unfilled_no_bar", f"signal={pe.signal_session}")
        return
    at_close = venue == "close"
    ref = float(r["close"] if at_close else r["open"])
    mcap: int | None = None
    if minute is not None and not at_close:
        side = "sell" if plan.short else "buy"
        ref, mcap = _minute_open(state, minute, m, side, d, pe.sid, r["ticker"], ref, "entry")
    ratio = math.prod(v for k, v in acts if k == "split")  # split effective on the fill day
    adv = None if pe.adv_sh_raw_signal is None else pe.adv_sh_raw_signal * ratio
    if at_close:
        cfg = dataclasses.replace(cfg, max_participation=cfg.close_participation)
    cap = math.floor(cfg.max_participation * adv) if adv is not None and adv > 0 else 0
    if mcap is not None:
        cap = min(cap, mcap)
    # D-019b: frozen distances (raw $ at the signal session) into the fill session's basis
    sd, td, trd = (None if x is None else x / ratio for x in (pe.stop_dist, pe.target_dist,
                                                               pe.trail_dist))  # fmt: skip
    if plan.short:
        _fill_short(state, pe, r, d, i, plan, cfg, ref, adv, cap, sd, td, trd, mcap, venue=venue)
        return
    want: int | None = None
    capped = False
    if plan.size_kind == "risk":
        assert plan.risk is not None
        dist = sd if sd is not None else ref * plan.stop_pct  # type: ignore[operator]
        want = math.floor(plan.risk * pe.equity_signal / dist)
        n0 = max(0, min(want, math.floor(plan.max_position * pe.equity_signal / ref), cap))
    else:
        n0 = max(0, min(math.floor(pe.target_notional / ref), cap))
    cb0 = costs.cost_bps(ref, pe.mdv20_usd, n0, adv, cfg, venue)
    fill0 = costs.fill_price(ref, "buy", cb0.total)
    if want is not None:
        pos_cap = math.floor(plan.max_position * pe.equity_signal / fill0)
        if want > pos_cap:
            want, capped = pos_cap, True

    def comm(n: int, notional: float) -> float:
        return costs.commission(n, notional, "buy", cfg).total

    cash = math.inf if pf.allow_negative_cash else pf.cash  # long_short: gross-limited only
    shares, evs = fills.size_entry(
        pe.target_notional, fill0, adv, cash, comm, cfg, shares_wanted=want
    )
    detail = (
        f"target_notional={pe.target_notional!r} {venue}={ref!r} adv_sh_raw={adv!r} "
        f"cash={pf.cash!r} shares={shares}"
    )
    if want is not None:
        detail += f" risk_shares={want}"
    if capped:
        state.counters["position_capped"] += 1
        _engine_event(pf, d, pe.sid, r["ticker"], "position_capped",
                      f"max_position={plan.max_position!r} {detail}")  # fmt: skip
    _size_events(state, pe, r, d, evs, detail, venue)
    shares = _open_cap(state, pe, r, d, shares, mcap, detail)
    if shares < 1:
        return
    # Final cost at the actual size: shares ≤ n0 ⇒ impact (and so fill, commission) ≤ the
    # sizing estimate, so the position stays affordable.
    cb = costs.cost_bps(ref, pe.mdv20_usd, shares, adv, cfg, venue)
    fill = costs.fill_price(ref, "buy", cb.total)
    commission = comm(shares, shares * fill)
    if shares * fill + commission > cash:  # pragma: no cover - guarded by monotonicity
        cb, fill = cb0, fill0
        commission = comm(shares, shares * fill)
    levels = None
    if sd is not None or td is not None:
        levels = fills.dist_levels(ref, plan.stop_pct, plan.target_pct, sd, td)
    trail = None
    if plan.trail_pct is not None:
        trail = fills.Trail(ref, pct=plan.trail_pct)
    elif trd is not None:
        trail = fills.Trail(ref, dist=trd)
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
        levels=levels,
        trail=trail,
        max_hold=pe.max_hold,
        exit_levels_kind=plan.levels_kind(),
        size_kind=plan.size_kind if plan.exits_v2 else None,
    )
    pos.last_mdv20_usd = pe.mdv20_usd  # latest known at the previous close
    pos.last_adv_sh_raw = adv
    _track(pos, pe, plan)
    at = " venue=close" if at_close else ""
    _engine_event(
        pf, d, pe.sid, r["ticker"], "entry", f"shares={shares} fill={fill!r} tier={cb.tier}{at}"
    )


def _track(pos: Any, pe: PendingEntry, plan: Plan) -> None:
    """Freeze the entry signal's group (M7 §2.2); start `max_shares` on tracked runs."""
    pos.group = pe.grp
    if plan.tracks_resizes:
        pos.max_shares = abs(pos.shares)


def _size_events(
    state: SimState,
    pe: PendingEntry,
    r: Mapping[str, Any],
    d: dt.date,
    evs: Sequence[str],
    detail: str,
    venue: execution.Venue,
) -> None:
    """Sizing events; at the close the volume cap is `close_participation_capped` (counted)."""
    for e in evs:
        if venue == "close" and e == "volume_capped":
            e = "close_participation_capped"
            state.counters[e] += 1
        _engine_event(state.portfolio, d, pe.sid, r["ticker"], e, detail)


def _fill_short(
    state: SimState,
    pe: PendingEntry,
    r: Mapping[str, Any],
    d: dt.date,
    i: int,
    plan: Plan,
    cfg: EngineConfig,
    ref: float,
    adv: float | None,
    cap: int,
    sd: float | None,
    td: float | None,
    trd: float | None,
    mcap: int | None = None,
    *,
    venue: execution.Venue = "open",
) -> None:
    """Short sale at the open (or, `venue="close"`, the close) of d (M2 §9.4): sell-side
    costs, shares sized on the raw reference (`floor(target/open)`, or risk shares
    `floor(risk·equity/stop distance)`), capped by
    `max_position·equity/open` and the volume cap. No cash cap (the sale credits cash); the
    sell commission + fee comes out of the proceeds."""
    pf = state.portfolio
    want: int | None = None
    capped = False
    if plan.size_kind == "risk":
        assert plan.risk is not None
        dist = sd if sd is not None else ref * plan.stop_pct  # type: ignore[operator]
        want = math.floor(plan.risk * pe.equity_signal / dist)
        pos_cap = math.floor(plan.max_position * pe.equity_signal / ref)
        if want > pos_cap:
            want, capped = pos_cap, True

    def comm(n: int, notional: float) -> float:
        return costs.commission(n, notional, "sell", cfg).total

    shares, evs = fills.size_entry(
        pe.target_notional, ref, adv, math.inf, comm, cfg, shares_wanted=want
    )
    detail = (
        f"side=short target_notional={pe.target_notional!r} {venue}={ref!r} "
        f"adv_sh_raw={adv!r} shares={shares} volume_cap={cap}"
    )
    if want is not None:
        detail += f" risk_shares={want}"
    if capped:
        state.counters["position_capped"] += 1
        _engine_event(pf, d, pe.sid, r["ticker"], "position_capped",
                      f"max_position={plan.max_position!r} {detail}")  # fmt: skip
    _size_events(state, pe, r, d, evs, detail, venue)
    shares = _open_cap(state, pe, r, d, shares, mcap, detail)
    if shares < 1:
        return
    cb = costs.cost_bps(ref, pe.mdv20_usd, shares, adv, cfg, venue)
    fill = costs.fill_price(ref, "sell", cb.total)
    if not fill > 0:
        _engine_event(pf, d, pe.sid, r["ticker"], "too_small", f"sell fill {fill!r} {detail}")
        return
    commission = comm(shares, shares * fill)
    levels = None
    if sd is not None or td is not None:
        levels = fills.dist_levels(ref, plan.stop_pct, plan.target_pct, sd, td, short=True)
    trail = None
    if plan.trail_pct is not None:
        trail = fills.Trail(ref, pct=plan.trail_pct, short=True)
    elif trd is not None:
        trail = fills.Trail(ref, dist=trd, short=True)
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
        levels=levels,
        trail=trail,
        max_hold=pe.max_hold,
        exit_levels_kind=plan.levels_kind(),
        size_kind=plan.size_kind if plan.exits_v2 else None,
        side="short",
        borrow_rate=pe.borrow_rate,
    )
    pos.last_mdv20_usd = pe.mdv20_usd
    pos.last_adv_sh_raw = adv
    _track(pos, pe, plan)
    _engine_event(
        pf, d, pe.sid, r["ticker"], "entry",
        f"side=short shares={-shares} fill={fill!r} tier={cb.tier} "
        f"borrow_rate={pe.borrow_rate!r}" + (" venue=close" if venue == "close" else ""),
    )  # fmt: skip


def _open_cap(
    state: SimState,
    pe: PendingEntry,
    r: Mapping[str, Any],
    d: dt.date,
    shares: int,
    mcap: int | None,
    detail: str,
) -> int:
    """Minute mode: shares ≤ `open_participation`·Σ window volume (M5 §6.1; not carried)."""
    if mcap is None or shares <= mcap:
        return shares
    state.counters["open_participation_capped"] += 1
    _engine_event(state.portfolio, d, pe.sid, r["ticker"], "open_participation_capped",
                  f"open_cap={mcap} {detail}")  # fmt: skip
    return mcap


def shortable(
    close_raw: float | None, mdv20_usd: float | None, cfg: EngineConfig
) -> tuple[float | None, str]:
    """M2 §9.4 at the signal close: (annual borrow rate, tier) if shortable, else (None,
    reason). Not shortable: cost tier without a borrow rate (T5/T6, incl. unknown mdv20) or
    raw close < `cfg.short_min_price`."""
    tier = costs.tier_for(mdv20_usd, cfg).name
    rate = cfg.borrow_rate(tier)
    if rate is None:
        return None, f"tier={tier} mdv20_usd={mdv20_usd!r}"
    if close_raw is None or close_raw < cfg.short_min_price:
        return None, f"close={close_raw!r} < {cfg.short_min_price!r}"
    return rate, f"tier={tier}"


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
    if plan.max_per_group is not None:
        held = pf.held_sids()
        pend = [p.sid for p in state.pending]
        eligible = sig.filter(~pl.col("sid").is_in(sorted(set(held) | set(pend))))
        slots = max(0, plan.max_positions - len(held) - len(pend))
        if plan.max_new_per_day is not None:
            slots = min(slots, plan.max_new_per_day)
        chosen, skipped = _group_select(state, eligible, [*held, *pend], slots, sig_d, day, d,
                                        plan)  # fmt: skip
        state.counters["signals_dropped_for_slots"] += eligible.height - chosen.height - skipped
        _queue_entries(state, inputs, chosen, sig_d, day, d, plan)
        return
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
    _queue_entries(state, inputs, chosen, sig_d, day, d, plan)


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
    continuing = [s for s in held if s not in exiting]
    if plan.max_per_group is None:
        chosen, skipped = eligible.head(max(0, n_new)), 0
    else:
        chosen, skipped = _group_select(state, eligible, continuing, max(0, n_new), sig_d, day,
                                        d, plan)  # fmt: skip
    state.counters["signals_dropped_for_slots"] += eligible.height - chosen.height - skipped
    if plan.size_kind == "weight" or plan.reweight:
        _rebalance_targets(state, inputs, chosen, continuing, sig_d, day, d, plan)
    else:
        _queue_entries(state, inputs, chosen, sig_d, day, d, plan)


_EMPTY_SIG = pl.DataFrame(schema={"sid": pl.Utf8, "score": pl.Float64})


def _long_short(
    state: SimState,
    inputs: SimInputs,
    sig_d: pl.DataFrame | None,
    day: pl.DataFrame,
    d: dt.date,
    plan: Plan,
) -> None:
    """M7 §3.2 on the close of d for a long_short book: each leg selects on its own
    (`(c, e, score)` / `(c_s, e_s, score_s)`), with its own slots (signal mode) or `hold_rank`
    buffer (rebalance mode); then side conflicts (D-077: a sid SELECTED on both legs, after
    each leg's ranking/slots, is dropped from both, event `side_conflict`; the freed slots are
    not refilled). Being a candidate on both legs is no conflict. A sid held — or pending —
    on either leg is never entered (the book is keyed by sid), so a long whose rank drops can
    enter the short leg only at a later decision after its exit filled. `max_new_per_day` caps
    the new entries of both legs together, taken alternately by rank (long 1, short 1, long 2,
    …). Entries are queued short leg first, so at the fill point the short-sale proceeds are
    credited before the long buys; sizing per leg (`Plan.leg`, leg budgets for `weight`)."""
    rebalance = plan.rebalance != "daily"
    if rebalance:
        state.counters["rebalance_sessions"] += 1
    views = _leg_views(sig_d)
    legs = (plan.leg(False), plan.leg(True))
    picks = [_leg_select(state, v, day, d, leg, rebalance) for leg, v in zip(legs, views,
                                                                         strict=True)]  # fmt: skip
    picks = _drop_side_conflicts(state, picks, day, d)
    if plan.max_new_per_day is not None:
        lo, so = _interleave_cap(picks[0][0], picks[1][0], plan.max_new_per_day)
        dropped = picks[0][0].height + picks[1][0].height - lo.height - so.height
        state.counters["signals_dropped_for_new_per_day"] += dropped
        picks = [(lo, picks[0][1]), (so, picks[1][1])]
    order = zip(legs[::-1], views[::-1], picks[::-1], strict=True)  # short sales fill first
    for leg, view, (chosen, continuing) in order:
        if rebalance and (plan.size_kind == "weight" or plan.reweight):
            _rebalance_targets(state, inputs, chosen, continuing, view, day, d, leg)
        else:
            _queue_entries(state, inputs, chosen, view, day, d, leg)


def _leg_views(
    sig_d: pl.DataFrame | None,
) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
    """(long view, short view) of the signal rows of d. The short view carries `c_s, e_s,
    score_s` under the names `c, e, score`. Side conflicts are resolved on the selections
    (`_drop_side_conflicts`, D-077), not here."""
    if sig_d is None:
        return None, None
    short_v = sig_d.with_columns(
        pl.col("c_s").alias("c"), pl.col("e_s").alias("e"), pl.col("score_s").alias("score")
    )
    return sig_d, short_v


def _drop_side_conflicts(
    state: SimState,
    picks: list[tuple[pl.DataFrame, list[str]]],
    day: pl.DataFrame,
    d: dt.date,
) -> list[tuple[pl.DataFrame, list[str]]]:
    """D-077: a sid chosen on both legs at the close of d (after each leg's ranking, slots and
    group caps) is dropped from both, event `side_conflict`. Continuing names never conflict:
    a held sid is busy on the other leg (`_leg_select`)."""
    (lo, lc), (so, sc) = picks
    conflicts = sorted(set(lo["sid"].to_list()) & set(so["sid"].to_list()))
    if not conflicts:
        return picks
    pf = state.portfolio
    tick = _rows(day, conflicts)
    for s in conflicts:
        ticker = tick[s]["ticker"] if s in tick else ""
        _engine_event(pf, d, s, ticker, "side_conflict", "selected on both legs")
    state.counters["side_conflict"] += len(conflicts)
    keep = ~pl.col("sid").is_in(conflicts)
    return [(lo.filter(keep), lc), (so.filter(keep), sc)]


def _leg_select(
    state: SimState,
    view: pl.DataFrame | None,
    day: pl.DataFrame,
    d: dt.date,
    leg: Plan,
    rebalance: bool,
) -> tuple[pl.DataFrame, list[str]]:
    """One leg's selection at the close of d → (chosen rows in rank order, continuing held
    sids of the leg). Rebalance mode: `rebalance_out` for the leg's held names ranked beyond
    its `hold_rank` (or without a candidate row), new entries up to `min(top_n,
    max_positions)`; signal mode: rows with `e` into the leg's free slots. `max_per_group`
    applies per leg."""
    pf = state.portfolio
    mine = [s for s in pf.held_sids() if pf.positions[s].is_short == leg.short]
    busy_all = sorted(set(pf.held_sids()) | {p.sid for p in state.pending})
    if rebalance:
        assert leg.top_n is not None and leg.hold_rank is not None
        cand = sort_signals(view.filter(pl.col("c")) if view is not None else _EMPTY_SIG)
        state.counters["signals"] += cand.height
        rank_of = {s: k + 1 for k, s in enumerate(cand["sid"].to_list())}
        exiting = {s for s in mine if pf.positions[s].exit_signal_session is not None}
        for s in mine:
            if s in exiting:
                continue
            rank = rank_of.get(s)
            if rank is None or rank > leg.hold_rank:
                pf.set_exit_pending(s, d)
                state.exit_reasons[s] = "rebalance_out"
                exiting.add(s)
                _engine_event(pf, d, s, pf.positions[s].ticker_last, "rebalance_out",
                              f"rank={rank} hold_rank={leg.hold_rank}")  # fmt: skip
        continuing = [s for s in mine if s not in exiting]
        slots = max(0, min(leg.top_n, leg.max_positions) - len(continuing))
        busy = continuing
    else:
        cand = sort_signals(view.filter(pl.col("e")) if view is not None else _EMPTY_SIG)
        state.counters["signals"] += cand.height
        pend = [p.sid for p in state.pending if p.short == leg.short]
        continuing = []
        slots = max(0, leg.max_positions - len(mine) - len(pend))
        busy = [*mine, *pend]
    eligible = cand.filter(~pl.col("sid").is_in(busy_all))
    if leg.max_per_group is None:
        chosen, skipped = eligible.head(slots), 0
    else:
        chosen, skipped = _group_select(state, eligible, busy, slots, view, day, d, leg)
    state.counters["signals_dropped_for_slots"] += eligible.height - chosen.height - skipped
    return chosen, continuing


def _interleave_cap(
    a: pl.DataFrame, b: pl.DataFrame, cap: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Keep at most `cap` rows of `a` and `b` together, taken alternately by rank (a1, b1,
    a2, b2, …); each frame keeps its own order."""
    na = nb = 0
    while na + nb < cap and (na < a.height or nb < b.height):
        if na < a.height and (na <= nb or nb >= b.height):
            na += 1
        else:
            nb += 1
    return a.head(na), b.head(nb)


def _int_or_none(v: Any) -> int | None:
    return None if v is None else int(v)


def _group_select(
    state: SimState,
    eligible: pl.DataFrame,
    busy: Sequence[str],
    slots: int,
    sig_d: pl.DataFrame | None,
    day: pl.DataFrame,
    d: dt.date,
    plan: Plan,
) -> tuple[pl.DataFrame, int]:
    """M7 §2.2 / §5.2 selection under `max_per_group`: walk `eligible` (rank order) and skip a
    candidate whose group already holds the cap (`busy` = held/pending sids, counted first
    with the group frozen at their entry signal; a candidate's group is its `grp` at d; null
    = own group). Returns (chosen rows in rank order, number skipped)."""
    pf = state.portfolio
    groups: dict[str, int | None] = {}
    if sig_d is not None and "grp" in sig_d.columns:
        groups.update({s: _int_or_none(g) for s, g in sig_d.select("sid", "grp").iter_rows()})
    groups.update({p.sid: p.grp for p in state.pending})
    groups.update({s: p.group for s, p in pf.positions.items()})
    picked, skipped = targets.select_with_groups(
        eligible["sid"].to_list(), busy, slots, groups, plan.max_per_group
    )
    if skipped:
        tick = _rows(day, [s for s, _ in skipped])
        for s, why in skipped:
            ticker = tick[s]["ticker"] if s in tick else ""
            detail = f"group={groups.get(s)!r} max_per_group={plan.max_per_group}"
            _engine_event(pf, d, s, ticker, why, detail)
            state.counters[why] += 1
    chosen = eligible.filter(pl.col("sid").is_in(picked))
    return chosen, len(skipped)


def _rebalance_targets(
    state: SimState,
    inputs: SimInputs,
    chosen: pl.DataFrame,
    continuing: Sequence[str],
    sig_d: pl.DataFrame | None,
    day: pl.DataFrame,
    d: dt.date,
    plan: Plan,
) -> None:
    """M7 §5.2–5.3 at the close of rebalance session d (weights and/or re-weighting).

    New entries failing a sizing input (not shortable, missing distance, null/≤0 weight) are
    dropped first, so the normalisation covers only names that can be entered. `weight`:
    `f = targets.target_fractions(continuing + new, w, B', max_position)`, where a continuing
    name with an unusable weight keeps its current size and its value is taken out of the leg
    budget (`B' = B − value/equity`); otherwise `f = fraction` (equal/fixed). With `reweight`,
    each continuing position gets a resize order when |f·equity − value| ≥ band·f·equity
    (`round_toward_zero(Δ/close_d)` shares). New entries are then queued with
    `target = f·equity`; the `max_gross` check uses the post-resize value of continuing
    positions and (weights) trims the last entry to the remaining room."""
    pf = state.portfolio
    eq = pf.equity()
    vs = state.vol_scale if plan.vol_target is not None else 1.0  # M7 §6.2 scale s_t
    plan = plan.scaled(vs)
    if not eq > 0:
        _engine_event(pf, d, "", "", "rebalance_skipped", f"equity={eq!r}")
        state.counters["rebalance_skipped"] += 1
        return
    weighted = plan.size_kind == "weight"
    sig_rows = {r["sid"]: r for r in sig_d.iter_rows(named=True)} if sig_d is not None else {}
    w: dict[str, float] = {}
    kept = 0.0
    if weighted:
        for s in continuing:
            v = _num(sig_rows.get(s, {}).get("weight"))
            if v is not None and v > 0:
                w[s] = v
                continue
            pos = pf.positions[s]
            kept += abs(pos.shares * pos.last_close)
            detail = f"weight={sig_rows.get(s, {}).get('weight')!r} keeps current size"
            _engine_event(pf, d, s, pos.ticker_last, "size_unavailable", detail)
            state.counters["size_unavailable"] += 1
    new = chosen["sid"].to_list()
    day_rows = _rows(day, new)
    ok: list[str] = []
    for s in new:
        r = {**day_rows.get(s, {}), **sig_rows.get(s, {})}
        ticker = r.get("ticker", "")
        why = None
        if plan.short:
            got, reason = shortable(_num(r.get("close")), _num(r.get("mdv20_usd")), pf.cfg)
            if got is None:
                _engine_event(pf, d, s, ticker, "not_shortable", reason)
                state.counters["not_shortable"] += 1
                continue
        for c in plan.needs_dist:
            v = _num(r.get(c))
            if v is None or v <= 0:
                why = f"{c}={r.get(c)!r}"
                break
        if why is None and weighted:
            v = _num(r.get("weight"))
            if v is None or v <= 0:
                why = f"weight={r.get('weight')!r}"
            else:
                w[s] = v
        if why is not None:
            _engine_event(pf, d, s, ticker, "size_unavailable", why)
            state.counters["size_unavailable"] += 1
            continue
        ok.append(s)
    chosen = chosen.filter(pl.col("sid").is_in(ok))
    entry_targets: dict[str, float] | None = None
    if weighted:
        budget = max(0.0, vs * plan.leg_budget() - kept / eq)
        fr, unallocated = targets.target_fractions(w, w, budget, plan.max_position)
        if w and unallocated > 1e-12:
            _engine_event(pf, d, "", "", "budget_unallocated",
                          f"unallocated={unallocated!r} budget={budget!r}")  # fmt: skip
            state.counters["budget_unallocated"] += 1
        entry_targets = {s: fr[s] for s in ok}
        cont = {s: fr[s] for s in continuing if s in fr}
    else:
        assert plan.fraction is not None
        cont = {s: plan.fraction for s in continuing}
    projected: dict[str, float] = {}
    if plan.reweight:
        values = {s: abs(pf.positions[s].shares * pf.positions[s].last_close) for s in cont}
        for s, dv in targets.resize_orders(cont, values, eq, plan.reweight_band):
            pos = pf.positions[s]
            n = fills.resize_shares(dv, pos.last_close, pos.shares)
            if n == 0:
                continue
            why = "vol_scale" if plan.vol_target is not None and vs != 1.0 else "reweight"
            state.pending_resizes.append(PendingResize(s, pos.ticker_last, n, d, why))
            state.counters["resize_orders"] += 1
            projected[s] = values[s] + n * pos.last_close
            _engine_event(pf, d, s, pos.ticker_last, "resize_order",
                          f"target={cont[s] * eq!r} value={values[s]!r} shares={n:+d}")  # fmt: skip
    for pr in state.pending_resizes if plan.long_short else ():  # the other leg's orders
        if pr.sid not in projected:
            p = pf.positions[pr.sid]
            projected[pr.sid] = abs(p.shares * p.last_close) + pr.shares * p.last_close
    gross0 = math.fsum(
        projected.get(s, abs(p.shares * p.last_close))
        for s, p in sorted(pf.positions.items())
        if p.exit_signal_session is None
    )
    _queue_entries(state, inputs, chosen, sig_d, day, d, plan,
                   entry_targets=entry_targets, gross0=gross0, trim=weighted)  # fmt: skip


def _signal_target(plan: Plan, row: Mapping[str, Any], eq: float) -> tuple[float | None, str, bool]:
    """Target notional at the signal close (§3.4, §9.1, §9.2) → (target or None when a sizing /
    exit input is unavailable, detail, capped by `max_position`).

    fixed / equal: `fraction·equity` (fraction already capped). target_vol: `min(size_frac,
    max_position)·equity`. risk: shares are fixed at the fill (`_fill_entry`); the target here
    is only the estimate used by `max_gross`: `min(risk·equity·close/dist, max_position·equity)`
    with `dist` = frozen stop distance or `stop_pct·close`. A needed distance / `size_frac`
    that is null or non-positive → None (entry skipped, `size_unavailable`)."""
    for c in plan.needs_dist:
        v = _num(row.get(c))
        if v is None or v <= 0:
            return None, f"{c}={row.get(c)!r}", False
    if plan.size_kind in ("fixed", "equal"):
        assert plan.fraction is not None and plan.raw_fraction is not None
        return plan.fraction * eq, "", plan.raw_fraction > plan.max_position
    if plan.size_kind == "target_vol":
        f = _num(row.get("size_frac"))
        if f is None or f <= 0:
            return None, f"size_frac={row.get('size_frac')!r}", False
        return min(f, plan.max_position) * eq, f"size_frac={f!r}", f > plan.max_position
    assert plan.risk is not None
    close = float(row["close"])
    dist = _num(row.get("stop_dist")) if plan.uses_stop_dist else close * plan.stop_pct  # type: ignore[operator]
    assert dist is not None
    est = plan.risk * eq * close / dist
    cap = plan.max_position * eq
    return min(est, cap), f"risk_estimate={est!r}", False


def _queue_entries(
    state: SimState,
    inputs: SimInputs,
    chosen: pl.DataFrame,
    sig_d: pl.DataFrame | None,
    day: pl.DataFrame,
    d: dt.date,
    plan: Plan,
    *,
    entry_targets: Mapping[str, float] | None = None,
    gross0: float | None = None,
    trim: bool = False,
) -> None:
    """Pending entries for d+1 from `chosen` (sid, score in rank order). `target_notional` per
    `_signal_target` (sizing form, capped by `max_position`; event `position_capped`), or
    `entry_targets[sid]·equity(d)` (M7 §5 target fractions); with `max_gross`, entries that
    would lift Σ value (held positions not exiting — or `gross0` — + queued targets) above
    `max_gross · equity(d)` are dropped (event `gross_limited`), or with `trim` cut to the
    remaining room. Frozen exit distances, the `max_hold` override and the group `grp` are
    taken from the signal row."""
    if chosen.height == 0:
        return
    pf = state.portfolio
    eq = pf.equity()
    if gross0 is not None:
        gross = gross0
    else:
        gross = math.fsum(
            abs(p.shares * p.last_close)
            for p in pf.positions.values()
            if p.exit_signal_session is None
        )
    if plan.long_short and state.pending:  # the other leg's entries queued at this close
        gross += math.fsum(p.target_notional for p in state.pending)
    limit = None if plan.max_gross is None else plan.max_gross * eq * (1.0 + 1e-9)
    extra = [c for c in (*SIGNAL_COLUMNS[6:], *SIGNAL_EXTENSIONS)
             if sig_d is not None and c in sig_d.columns]  # fmt: skip
    info = chosen.select("sid", "score").with_row_index("rank")
    if extra:
        assert sig_d is not None
        info = info.join(sig_d.select("sid", *extra), on="sid", how="left")
    info = info.join(day.drop("score", *extra, strict=False), on="sid", how="left").sort("rank")
    cfg = pf.cfg
    for r in info.iter_rows(named=True):
        rate = 0.0
        if plan.short:
            got, why = shortable(_num(r["close"]), _num(r["mdv20_usd"]), cfg)
            if got is None:
                _engine_event(pf, d, r["sid"], r["ticker"], "not_shortable", why)
                state.counters["not_shortable"] += 1
                continue
            rate = got
        if entry_targets is not None:
            target, why, capped = entry_targets[r["sid"]] * eq, "", False
        else:
            target, why, capped = _signal_target(plan, r, eq)
        if target is None:
            _engine_event(pf, d, r["sid"], r["ticker"], "size_unavailable", why)
            state.counters["size_unavailable"] += 1
            continue
        if capped:
            _engine_event(pf, d, r["sid"], r["ticker"], "position_capped",
                          f"max_position={plan.max_position!r} {why}".strip())  # fmt: skip
            state.counters["position_capped"] += 1
        if limit is not None and gross + target > limit:
            room = plan.max_gross * eq - gross  # type: ignore[operator]
            _engine_event(
                pf, d, r["sid"], r["ticker"], "gross_limited",
                f"gross={gross!r} target={target!r} limit={plan.max_gross!r}*equity={eq!r}"
                + (f" trimmed_to={room!r}" if trim and room > 0 else ""),
            )  # fmt: skip
            state.counters["gross_limited"] += 1
            if not (trim and room > 0):
                continue
            target = room
        gross += target
        mh = r.get("max_hold")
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
                equity_signal=eq,
                stop_dist=_num(r.get("stop_dist")) if plan.uses_stop_dist else None,
                target_dist=_num(r.get("target_dist")) if plan.uses_target_dist else None,
                trail_dist=_num(r.get("trail_dist")) if plan.uses_trail_dist else None,
                max_hold=int(mh) if mh is not None else plan.max_hold,
                borrow_rate=rate,
                grp=_int_or_none(r.get("grp")),
                short=plan.short and plan.long_short,
            )
        )


RENAME_BASIS_TOL = 0.20
"""D-050: a rename continues only if successor open / (last close ÷ splits between) ∈ 1 ± 20 %."""


def rename_basis_ok(
    last_close: float,
    successor_open: float,
    acts_d: Mapping[str, Sequence[tuple[str, float]]],
    old: str,
    new: str,
) -> bool:
    """D-050 check on the rename session d. `last_close` is already in the current basis
    (splits of the old sid on sessions without a bar were applied by `apply_split`); splits
    recorded on d itself for the old or the new sid (identical pairs once, as step 1 applies
    them) are applied here."""
    old_a = list(acts_d.get(old, ()))
    evs = old_a + [e for e in acts_d.get(new, ()) if e not in old_a]
    ratio = math.prod(v for k, v in evs if k == "split")
    expected = last_close / ratio
    return expected > 0 and abs(successor_open / expected - 1.0) <= RENAME_BASIS_TOL + 1e-12


def _rule_exits(
    state: SimState,
    strategy: PanelStrategy,
    plan: Plan,
    sig_d: pl.DataFrame | None,
    rows: Mapping[str, Mapping[str, Any]],
    d: dt.date,
    i: int,
) -> None:
    """§9.2 close exits: a held position with a bar on d and no pending exit gets a pending
    `rule_exit` (fills at the next open) if its panel row has `x`, or if `state_exit(held)`
    is true. `held` = panel rows (incl. `_st_*`) of those positions + `STATE_COLUMNS`:
    `gain = close/entry_ref − 1` (raw, current basis), `held` = sessions since entry,
    `entry_price_adj`, `peak_close_adj`, `trough_close_adj` = raw values ÷ k(d),
    k(d) = close/close_tr (adjusted space of d, §8.3)."""
    pf = state.portfolio
    cand = [s for s in pf.held_sids() if s in rows and pf.positions[s].exit_signal_session is None]
    if not cand or sig_d is None:
        return
    sub = sig_d.filter(pl.col("sid").is_in(cand)).sort("sid")
    hits: dict[str, str] = {}
    if plan.uses_x:
        for s in sub.filter(pl.col("x"))["sid"].to_list():
            hits[s] = "x"
    if plan.has_state_exit and sub.height:
        recs = []
        for s in sub["sid"].to_list():
            pos, r = pf.positions[s], rows[s]
            close, ctr = _num(r.get("close")), _num(r.get("close_tr"))
            k = close / ctr if close is not None and ctr is not None and ctr > 0 else None
            ref = pos.levels.entry_ref

            def adj(x: float | None, k: float | None = k) -> float | None:
                return None if x is None or k is None or k <= 0 else x / k

            gain = None if close is None else close / ref - 1.0
            if gain is not None and pos.is_short:
                gain = -gain  # M2 §9.4: gain = −(close/entry_ref − 1)
            recs.append((s, gain, i - pos.entry_sidx,
                         adj(ref), adj(pos.peak_close), adj(pos.trough_close)))  # fmt: skip
        st = pl.DataFrame(
            recs,
            schema={"sid": pl.Utf8, "gain": pl.Float64, "held": pl.Int64,
                    "entry_price_adj": pl.Float64, "peak_close_adj": pl.Float64,
                    "trough_close_adj": pl.Float64},
            orient="row",
        )  # fmt: skip
        held = sub.drop([c for c in STATE_COLUMNS if c in sub.columns]).join(
            st, on="sid", how="left", maintain_order="left"
        )
        out = strategy.state_exit(held)
        if out is not None:
            flags = out.fill_null(False).cast(pl.Boolean).to_list()
            if len(flags) != held.height:
                raise EngineError(f"state_exit returned {len(flags)} rows for {held.height}")
            for s, f in zip(held["sid"].to_list(), flags, strict=True):
                if f and s not in hits:
                    hits[s] = "state"
    for s in sorted(hits):
        pf.set_exit_pending(s, d)
        state.exit_reasons[s] = "rule_exit"
        state.counters["rule_exit_signals"] += 1
        _engine_event(pf, d, s, pf.positions[s].ticker_last, "rule_exit", hits[s])


def finish(state: SimState) -> SimState:
    """§8.7: close every open position at the last session's close (`end_of_period`, sell
    costs from the latest liquidity) and drop pending orders (counted).

    D-051: a position with no bar on the final session (stopped printing, waiting for a
    D-032 successor, …) is closed via the stale rule instead — `stale_<class>` at
    `last_close·(1 − haircut)`, event `end_of_period_stale` — never at the full last close.
    `finish` is also the walk-forward fold end, so the same rule applies there."""
    if state.finished:
        return state
    d = state.last_session
    pf = state.portfolio
    if d is not None:
        i = state.sidx_of[d]
        for sid in pf.held_sids():
            pos = pf.positions[sid]
            if pos.last_bar_session < d:
                _engine_event(pf, d, sid, pos.ticker_last, "end_of_period_stale",
                              f"last_bar={pos.last_bar_session}")  # fmt: skip
                pf.close_stale(sid, d, i)
                state.counters["end_of_period_stale"] += 1
                continue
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
        h = pf.hedge
        if h is not None:  # M7 §4.2: closed at the last close like other positions
            n = -h.shares
            side: costs.Side = "buy" if n > 0 else "sell"
            cb = costs.cost_bps(h.last_close, h.last_mdv20_usd, abs(n), h.last_adv_sh_raw,
                                pf.cfg)  # type: ignore[arg-type]  # fmt: skip
            fill = costs.fill_price(h.last_close, side, cb.total)
            fee = costs.commission(abs(n), abs(n) * fill, side, pf.cfg).total  # type: ignore[arg-type]
            pf.trade_hedge(h.sid, h.ticker, n, price_raw=h.last_close, fill=fill,
                           commission=fee, session=d, reason="end_of_period")  # fmt: skip
        if state.hedge_order is not None:
            o = state.hedge_order
            _engine_event(pf, d, o.sid, o.ticker, "hedge_order_dropped_end_of_period", "")
        for pe in state.pending:
            _engine_event(pf, d, pe.sid, pe.ticker, "pending_dropped_end_of_period", "")
        for pr in state.pending_resizes:
            _engine_event(pf, d, pr.sid, pr.ticker, "resize_dropped_end_of_period", "")
    state.counters["pending_dropped_end_of_period"] += len(state.pending)
    if state.pending_resizes:
        state.counters["resize_dropped_end_of_period"] += len(state.pending_resizes)
    state.pending = []
    state.pending_resizes = []
    state.hedge_order = None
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


def has_short_exposure(rows: Sequence[EquityRow]) -> bool:
    """True iff some row's gross value differs from its net value (a short was held)."""
    return any(r.gross_value is not None and r.gross_value != r.positions_value for r in rows)


def equity_csv_bytes(rows: Sequence[EquityRow]) -> bytes:
    """Canonical `equity.csv` (`session, cash, positions_value, equity, n_positions`; repr
    floats) — input to `results_hash_of`. When a short was held (`has_short_exposure`), the
    columns `gross_value, net_value` (M3 §4) are appended; a long-only book has gross == net
    == positions_value, so its bytes (and `results_hash`) are unchanged. `vol_scale,
    realised_vol` (M7 §6) are appended only for a vol_target run, `hedge_value,
    hedge_pnl_cum` (M7 §4.2) only for a hedged run."""
    extra = has_short_exposure(rows)
    vol = any(r.vol_scale is not None for r in rows)
    hedge = any(r.hedge_value is not None for r in rows)
    head = "session,cash,positions_value,equity,n_positions"
    out = [head + (",gross_value,net_value" if extra else "")
           + (",vol_scale,realised_vol" if vol else "")
           + (",hedge_value,hedge_pnl_cum" if hedge else "")]  # fmt: skip
    for r in rows:
        vals: tuple[object, ...] = (r.session, r.cash, r.positions_value, r.equity, r.n_positions)
        if extra:
            vals += (r.gross_value, r.net_value)
        if vol:
            vals += (r.vol_scale, r.realised_vol)
        if hedge:
            vals += (r.hedge_value, r.hedge_pnl_cum)
        out.append(",".join(_cell(v) for v in vals))
    return ("\n".join(out) + "\n").encode("utf-8")


def events_csv_bytes(events: Sequence[PortfolioEvent]) -> bytes:
    out = ["session,sid,ticker,event,detail"]
    out += [
        ",".join(_cell(v) for v in (e.session, e.sid, e.ticker, e.event, e.detail)) for e in events
    ]
    return ("\n".join(out) + "\n").encode("utf-8")


RESIZE_CSV_COLUMNS: tuple[str, ...] = (
    "session", "sid", "ticker", "shares", "price", "fill", "cost", "realised_pnl", "reason",
)  # fmt: skip
"""`resizes.csv` (M7 §5.3): one row per resize / capped partial exit, in booking order."""


HEDGE_CSV_COLUMNS: tuple[str, ...] = (
    "session", "sid", "ticker", "shares", "price", "fill", "cost", "cash_flow", "position",
    "reason",
)  # fmt: skip
"""`hedge_trades.csv` (M7 §4.2): one row per filled hedge order, in booking order; hedge
trades never appear in `trades.csv`."""


def hedge_trades_csv_bytes(rows: Sequence[HedgeFill]) -> bytes:
    out = [",".join(HEDGE_CSV_COLUMNS)]
    out += [",".join(_cell(getattr(r, c)) for c in HEDGE_CSV_COLUMNS) for r in rows]
    return ("\n".join(out) + "\n").encode("utf-8")


def resizes_csv_bytes(rows: Sequence[ResizeRecord]) -> bytes:
    out = [",".join(RESIZE_CSV_COLUMNS)]
    out += [",".join(_cell(getattr(r, c)) for c in RESIZE_CSV_COLUMNS) for r in rows]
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
    minute: MinuteMode | None = None,
    inputs: InputSource | None = None,
) -> tuple[SimState, dict[str, int]]:
    """Stream the store's year chunks of `[start, end]` through `simulate` (state carried)
    and `finish`. Returns the finished state and summed chunk data counts. `chunks` overrides
    the chunking (tests: one multi-year chunk must give identical results). `inputs` (D-058)
    supplies prepared `SimInputs` per chunk instead (exclusive with `chunks`). Writes nothing
    (no run log row): also the non-logging path for comparisons on real data."""
    if chunks is not None and inputs is not None:
        raise ValueError("pass at most one of chunks / inputs")
    shash = shash or strategy_hash(strategy, cfg)  # type: ignore[arg-type]
    strategy = engine_strategy(strategy)
    Plan.of(strategy)  # unsupported features fail before any data is read
    state = new_state(cfg, store.delist_classifier())
    delisted = dict(store.delist_info().iter_rows())
    succ = successor_map(store.successors())
    uncertain = _hindsight_uncertain(store.paths)
    warm = max(strategy.warmup_sessions, cfg.warmup_sessions)
    reset = getattr(strategy, "reset_data_notes", None)
    if callable(reset):  # fundamentals: a run's data notes are its own chunks' only
        reset()
    data_stats: Counter[str] = Counter()
    for sim_inputs, counts in _prepared_inputs(
        store, cfg, start, end, warm, unlock, shash, chunks, inputs, delisted, succ, uncertain
    ):
        data_stats.update(counts)
        simulate(sim_inputs, strategy, cfg, state, finalize=False, minute=minute)
        del sim_inputs
    if state.last_session is None:
        raise EngineError(f"no sessions in {start}..{end}")
    finish(state)
    return state, dict(sorted(data_stats.items()))


def _prepared_inputs(
    store: Store,
    cfg: EngineConfig,
    start: dt.date,
    end: dt.date,
    warm: int,
    unlock: HoldoutUnlock | None,
    shash: str,
    chunks: Iterable[Chunk] | None,
    inputs: InputSource | None,
    delisted: Mapping[str, dt.date],
    succ: Mapping[str, str],
    uncertain: frozenset[str],
) -> Iterator[tuple[SimInputs, Mapping[str, int]]]:
    """(SimInputs, data counts) per chunk, from `inputs` (D-058) or from store chunks, each
    with `prior_splits/prior_suspects` = `Store.ca_history` before the first chunk plus the
    own tables of the earlier chunks of this run (M7 §8: the full applied split table and
    suspect set up to the chunk's last session)."""
    history = CaHistory(store, start, end, unlock, shash)
    for sim_inputs, counts in _raw_inputs(
        store, cfg, start, end, warm, unlock, shash, chunks, inputs, delisted, succ, uncertain
    ):
        yield history.attach(sim_inputs), counts


class CaHistory:
    """Fills `SimInputs.prior_splits/prior_suspects` chunk by chunk (M7 §8): `Store.ca_history`
    before the first chunk, then the own tables of the earlier chunks. Feed it the chunks of
    one pass over `[start, end]` in order."""

    def __init__(self, store: Store, start: dt.date, end: dt.date,
                 unlock: HoldoutUnlock | None, shash: str) -> None:  # fmt: skip
        self.store, self.start, self.end, self.unlock, self.shash = store, start, end, unlock, shash
        self.prior: tuple[pl.DataFrame, pl.DataFrame] | None = None

    def attach(self, sim_inputs: SimInputs) -> SimInputs:
        if not sim_inputs.sessions:
            return sim_inputs
        if self.prior is None:
            sp, su = self.store.ca_history(
                self.start, self.end, self.unlock, self.shash,
                before=max(self.start, sim_inputs.sessions[0]),
            )  # fmt: skip
            self.prior = (sp.cast(SPLITS_SCHEMA), su.cast(SUSPECTS_SCHEMA))  # type: ignore[arg-type]
        own = _own_history(sim_inputs)
        lo = sim_inputs.sessions[0]
        p_sp = self.prior[0].filter(pl.col("ex_date") < lo)
        p_su = self.prior[1].filter(pl.col("session") < lo)
        self.prior = (pl.concat([p_sp, own[0]]), pl.concat([p_su, own[1]]))
        return dataclasses.replace(sim_inputs, prior_splits=p_sp, prior_suspects=p_su)


def _raw_inputs(
    store: Store,
    cfg: EngineConfig,
    start: dt.date,
    end: dt.date,
    warm: int,
    unlock: HoldoutUnlock | None,
    shash: str,
    chunks: Iterable[Chunk] | None,
    inputs: InputSource | None,
    delisted: Mapping[str, dt.date],
    succ: Mapping[str, str],
    uncertain: frozenset[str],
) -> Iterator[tuple[SimInputs, Mapping[str, int]]]:
    if inputs is not None:
        yield from inputs.iter_inputs(
            start, end, warm, unlock, shash,
            cfg=cfg, delisted=delisted, successors=succ, uncertain_sids=uncertain,
        )  # fmt: skip
        return
    if chunks is None:
        chunks = store.iter_chunks(
            start, end, warm, unlock, shash, min_factor=cfg.dividend_min_factor
        )
    for chunk in chunks:
        counts = dataclasses.asdict(chunk.stats)
        counts["corp_action_flags"] = chunk.flags.height
        sim_inputs = SimInputs.from_chunk(
            chunk, cfg, delisted=delisted, successors=succ, uncertain_sids=uncertain
        )
        del chunk
        yield sim_inputs, counts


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
    minute: MinuteMode | None = None,
    inputs: InputSource | None = None,
    eval_id: str | None = None,
    rule_body_hash: str | None = None,
) -> RunResult:
    """Resolve the period, gate the holdout, stream year chunks through `simulate` (state
    carried), write `data/runs/<run_id>/{trades.csv,trades.md,equity.csv,events.csv,
    summary.md}` and append the run log row. Every outcome is logged: `ok`, `error`
    (then re-raised) or `refused_holdout` (`HoldoutError` raised).

    Holdout (D-006/D-022/D-037): a period touching the holdout needs an unlock row for exactly
    this strategy hash, a clean tree at the unlock's git sha, and — for `run_kind="holdout"` —
    no earlier `ok` holdout run under that unlock. A passed `unlock` must be that row.

    `minute` (M5 §6): minute fill model. Its parameters and the hash of the minute files read
    are recorded under `fill_model` in the logged engine config, the metrics and the summary
    hashes; the strategy hash does not change. `None` (daily) writes exactly as before.

    `inputs` (D-058): prepared per-chunk engine inputs (`InputSource`, e.g. the evaluator's
    cache) handed to `simulate_store`; results are identical to the store-chunk path.
    `eval_id` / `rule_body_hash` tag the run log row(s) this call appends (evaluator, M3).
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
        engine_config_json=canonical_json(_engine_config_record(cfg, minute)),
        period_name=label,
        code_git_sha=cv.sha,
        code_dirty=cv.dirty,
        run_kind=run_kind or "backtest",
        eval_id=eval_id,
        rule_body_hash=rule_body_hash,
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
        plan = Plan.of(engine_strategy(strategy))
        if spec.touches_holdout and kind not in HOLDOUT_KINDS:
            raise ValueError(f"run_kind {kind!r} not allowed on a holdout period")
        if not spec.touches_holdout and kind.startswith("holdout"):
            raise ValueError(f"run_kind {kind!r} needs a period touching the holdout")
        kind, admission = admit_run_kind(base, log.list_runs())  # D-069: kind not trusted
        base = dataclasses.replace(base, run_kind=kind)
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
        state, data_stats = simulate_store(
            st, strategy, cfg, spec.start, spec.end, found, shash, minute=minute, inputs=inputs
        )

        trades_csv = trades_csv_bytes(state.trades)
        equity_csv = equity_csv_bytes(state.equity)
        rh = results_hash_of(trades_csv, equity_csv)
        metrics = compute_metrics(state, cfg, data_stats=data_stats)
        notes = _data_notes(strategy)
        if notes:
            metrics["data_notes"] = notes
        metrics.update(admission)
        if minute is not None:
            metrics["fill_model"] = minute_report(state, minute)
            base = dataclasses.replace(
                base, engine_config_json=canonical_json(_engine_config_record(cfg, minute))
            )
        paths = DataPaths.from_settings(settings)
        staging = paths.runs / f".staging-{utc_stamp(started)}-{secrets.token_hex(4)}"
        write_trades(staging, state.trades, settings, state.events)
        atomic_write_bytes(staging / "equity.csv", equity_csv, settings)
        atomic_write_bytes(staging / "events.csv", events_csv_bytes(state.events), settings)
        if state.portfolio.resizes:
            atomic_write_bytes(
                staging / "resizes.csv", resizes_csv_bytes(state.portfolio.resizes), settings
            )
        if plan.hedge is not None:
            hedge_csv = hedge_trades_csv_bytes(state.portfolio.hedge_fills)
            atomic_write_bytes(staging / "hedge_trades.csv", hedge_csv, settings)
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
        hashes = {
            "strategy": shash,
            "data_snapshot": snapshot,
            "results": rh,
            "code_git_sha": f"{cv.sha}{' (dirty)' if cv.dirty else ''}",
        }
        if minute is not None:
            hashes["fill_model"] = fill_model_label(minute)
            hashes["minute_source"] = minute.source_hash()
        text = render_summary(
            run_id=rec.run_id,
            strategy_name=strategy.name,
            period_name=spec.name,
            start=spec.start,
            end=spec.end,
            hashes=hashes,
            metrics=metrics,
            trades=state.trades,
            events=state.events,
            exclusions=dict(sorted(state.exclusions.items())),
            warnings=_warnings(cfg, data_stats),
            assumptions=short_assumptions(cfg, long_short=plan.long_short)
            if plan.has_shorts
            else (),
            general_assumptions=[
                *execution.assumptions(plan.schedule, cfg),
                *hedge_assumptions(plan.hedge),
                *_data_note_assumptions(notes, strategy),
            ],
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


def _engine_config_record(cfg: EngineConfig, minute: MinuteMode | None) -> dict[str, Any]:
    """Logged engine config: `cfg.to_dict()` (daily, unchanged) plus `fill_model` in minute
    mode (M5 §6.3: params + hash of the minute files read so far)."""
    out = cfg.to_dict()
    if minute is not None:
        out["fill_model"] = minute.describe()
    return out


def fill_model_label(minute: MinuteMode | None) -> str:
    if minute is None:
        return "daily"
    c = minute.cfg
    return (
        f"minute (open_ref={c.open_ref} K={c.open_window_min} "
        f"open_participation={c.open_participation!r} min_minutes={c.min_minutes} "
        f"stop_extra_slippage_bps={c.stop_extra_slippage_bps!r})"
    )


def minute_report(state: SimState, minute: MinuteMode) -> dict[str, Any]:
    """Minute-mode counters for reports: `minute_fallback` by reason, capped entries, number
    of sessions with a minute read, and the minute source hash."""
    fb = {
        k.removeprefix("minute_fallback_"): v
        for k, v in sorted(state.counters.items())
        if k.startswith("minute_fallback_")
    }
    return {
        **minute.describe(),
        "minute_fallback": fb,
        "open_participation_capped": state.counters.get("open_participation_capped", 0),
        "minute_sessions_read": len(minute.calls),
    }


def _data_notes(strategy: object) -> dict[str, int]:
    """Generic hook: a strategy exposing `data_notes: Counter` (e.g. restatement
    null counts) has it copied into `metrics["data_notes"]` when non-empty."""
    notes = getattr(strategy, "data_notes", None)
    if not isinstance(notes, Counter):
        return {}
    return {str(k): int(v) for k, v in sorted(notes.items()) if v}


def _data_note_assumptions(notes: Mapping[str, int], strategy: object = None) -> list[str]:
    """Assumption lines for `metrics["data_notes"]`: the strategy's own wording when it has
    `data_note_lines` (DSL: null-reason counts vs hindsight SIC use), else generic."""
    if not notes:
        return []
    lines = getattr(strategy, "data_note_lines", None)
    if callable(lines):
        return list(lines(notes))
    listed = ", ".join(f"{k} {v}" for k, v in notes.items())
    return [f"ASSUMPTION data notes (values set to null, never guessed): {listed}"]


def short_assumptions(cfg: EngineConfig, *, long_short: bool = False) -> list[str]:
    """Labelled short-side assumptions for `summary.md` (M2 §9.4, P-4): no borrow, locate or
    rebate data exists, so each line is a stated, costed assumption. `long_short` (M7 §3.2,
    P-M7-3) adds the one-book financing line; the short lines are listed once."""
    rates = ", ".join(f"{t} {r * 100:g} %" for t, r in cfg.borrow_rates)
    listed = {t for t, _ in cfg.borrow_rates}
    blocked = ", ".join(t.name for t in cfg.cost_tiers if t.name not in listed) or "none"
    return [
        f"ASSUMPTION borrow fee: annual rate by cost tier at signal ({rates}), accrued daily at "
        "each close on |shares|·close/252 (rates as in this run's config: a cost variant "
        "scales them); no locate data",
        f"ASSUMPTION not shortable: tiers {blocked} or raw signal close < "
        f"${cfg.short_min_price:g} (event not_shortable)",
        "ASSUMPTION no short rebate: short-sale proceeds earn 0; dividends are paid by the "
        "short on the ex-date",
        f"ASSUMPTION short delistings: buyout/merger cover at last close, failure at 0, unknown "
        f"at last close ×{cfg.short_cover_mult_unknown:g} (sensitivity line "
        f"×{cfg.short_cover_mult_unknown_sensitivity:g})",
        f"ASSUMPTION same bar touching stop and target: stop first (adverse side); margin call "
        f"(cover all shorts next open) when equity ≤ 0 or short value > "
        f"{cfg.short_margin_max_ratio:g}× equity at a close",
    ] + ([
        "ASSUMPTION long_short book: short-sale proceeds fund long entries within max_gross "
        "(gross_limited otherwise); cash may go negative (financed at 0 %, reported as "
        "min_cash); margin calls cover the shorts only",
    ] if long_short else [])  # fmt: skip


def hedge_assumptions(spec: HedgeSpec | None) -> list[str]:
    """M7 §4.2 assumption lines of a hedged run (none without a hedge)."""
    if spec is None:
        return []
    ratio = f"beta({spec.beta_window})" if spec.ratio == "beta" else f"constant {spec.ratio!r}"
    return [
        f"ASSUMPTION beta hedge: {spec.ticker} sized at each close to −Σ sign·|value|·β "
        f"(β = {ratio} vs {spec.ticker} from bars ≤ t; null β → 1.0, counted as "
        f"hedge_beta_default), band {spec.band * 100:g} % of equity, filled at the rule's next "
        "fill point with the instrument's own tier costs, borrow and dividends",
        "ASSUMPTION unhedged attribution = equity − cumulative hedge P&L (incl. hedge costs): "
        "attribution, not a separate run",
    ]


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
