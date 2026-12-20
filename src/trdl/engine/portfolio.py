"""Portfolio: cash, positions, corporate actions, delisting/stale exits, marking (§8.1/§10/§12).

Invariants:
- Longs: no leverage, `cash` is never negative. Every long cash debit is checked and raises
  `AssertionError` (explicit check, survives `python -O`) instead of going below zero.
- Shorts (M2 §9.4): `shares` (and `shares_entry`/`shares_exit` of the trade) are NEGATIVE.
  The short sale credits `|n|·sell fill − commission − sell fee`; the cover debits `|n|·buy
  fill + commission`. Dividends are paid (`shares·c` < 0 credited), borrow fees accrue at each
  close on `|shares|·close·rate/252` (`accrue_borrow`). These debits are mandatory, so cash MAY
  go negative in a short run (event `negative_cash`); the engine's margin rule then forces a
  cover. A single-sided run is either all long or all short (P-4), so long debits never meet
  negative cash there.
- long_short books (M7 §3.2, P-M7-3, `allow_negative_cash`): long and short positions share
  one cash account; short-sale proceeds fund long entries (the engine limits the book by
  `max_gross` at the signal), so every debit — long buys included — may take cash below zero.
  That is not an error and not flagged (`negative_cash` is not emitted); the lowest cash seen
  after any booking is reported as `min_cash`. The leg of a position is its `side`.
  Unknown short delistings cover at `last_close × short_cover_mult_unknown` (pessimistic).
- All prices held here are RAW (unadjusted) prices in the *current* raw basis of the security.
  On a split ex-date `apply_split` multiplies shares by `ratio` and divides `entry_ref`, stop,
  target and `last_close` by it, so price P&L is continuous across a split and a split can
  never trigger a fake stop/target (D-019b). Shares are floats: a 3:2 split of an odd lot keeps
  the fractional share (economically equal to cash in lieu at the split-adjusted price).
- Dividends are credited to cash on the ex-date on the shares held after any same-day split
  (§8.1, D-012); they never move exit levels (D-019c) but count in `net_pnl`.
- Trailing state, frozen distances and the peak/trough closes (M2 §9.2, §8.3) are raw prices
  in the current basis too and are rescaled by `apply_split` like the levels.
- Forced closes without a bar (`close_stale`): stale/delist rule (§10), D-050 rename basis
  mismatch, D-051 period/fold end without a bar on the final session — always at
  `last_close·(1 − haircut)`, never at the full last close.
- No lookahead: the portfolio only sees what the caller passes for session d. Exit costs use
  the liquidity values the caller supplies (latest known at/before the previous close);
  delisting/stale exits use the last values recorded by `mark_bar`.
- Deterministic: positions are kept in a dict but every iteration is over sorted sids.
- Resizes (M7 §5.3, `resize`): whole-share changes of an open position that never flip its
  sign and never close it. Each is a cash flow booked on the trade (`net_pnl` = Σ cash flows
  of the round trip), with average-cost realised P&L reported per resize (`ResizeRecord`).
  Stops/targets stay anchored to the unchanged `entry_ref` (D-019b). A position with no resize
  books exactly the M2 arithmetic (no resize term is added).
"""

from __future__ import annotations

import csv
import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from trdl.config import EngineConfig
from trdl.engine import costs
from trdl.engine.delist_window import DelistClasses
from trdl.engine.fills import Levels, Trail, exit_levels, rescale_for_split

DELIST_CLASSES = ("cash_buyout", "stock_merger", "failure")
"""Classes allowed in the hand-curated CSV; anything not listed there is `unknown`."""

_CSV_COLUMNS = ("sid", "class", "evidence_url", "note")


class CashError(AssertionError):
    """Raised when an operation would make cash negative."""


def load_delisting_classes(path: Path | None) -> dict[str, str]:
    """Read `delisting_classifications.csv` (`sid, class, evidence_url, note`) → `{sid: class}`.

    The file is optional: `None` or a missing path → `{}` (every delisting is `unknown`).
    Raises `ValueError` on missing columns, an invalid class, an empty sid or a duplicate sid.
    """
    if path is None or not path.exists():
        return {}
    out: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in _CSV_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        for lineno, row in enumerate(reader, start=2):
            sid = (row["sid"] or "").strip()
            cls = (row["class"] or "").strip()
            if not sid:
                raise ValueError(f"{path.name}:{lineno}: empty sid")
            if cls not in DELIST_CLASSES:
                raise ValueError(f"{path.name}:{lineno}: invalid class {cls!r}")
            if sid in out:
                raise ValueError(f"{path.name}:{lineno}: duplicate sid {sid!r}")
            out[sid] = cls
    return out


@dataclass
class Position:
    """One open position (long, or short with negative `shares`). Price fields are raw
    prices in the current split basis."""

    sid: str
    ticker_entry: str
    ticker_last: str
    signal_session: dt.date
    signal_close_raw: float
    signal_sma20_raw_equiv: float | None
    entry_session: dt.date
    entry_sidx: int
    entry_open_raw: float  # as traded on the entry session (never rescaled; for the CSV)
    entry_fill: float
    shares_entry: int
    entry_cost_bps: float
    entry_commission: float
    entry_src: str
    identity_uncertain: bool
    levels: Levels  # entry_ref / stop / target in the current raw basis
    shares: float
    last_close: float  # current raw basis
    last_bar_session: dt.date
    last_src: str
    last_mdv20_usd: float | None = None
    last_adv_sh_raw: float | None = None
    split_ratio_during_hold: float = 1.0
    dividends_cash: float = 0.0
    missing_streak: int = 0
    exit_signal_session: dt.date | None = None
    signal_src: str | None = None  # day file the signal close was read from (multi-root)
    last_close_file: float | None = None  # close of the last bar exactly as in its day file
    split_since_last_bar: float = 1.0  # product of split ratios applied after the last bar
    renamed_from: str | None = None  # entry sid if the position continued under a successor
    suspect_corporate_action: bool = False  # D-044: held across a missed-split candidate
    trail: Trail | None = None  # M2 §9.2 trailing stop state (current raw basis)
    max_hold: int | None = None  # sessions; frozen at signal (row override or ExitSpec)
    peak_close: float | None = None  # max raw close since entry incl. entry session (§8.3)
    trough_close: float | None = None  # min raw close since entry incl. entry session
    exit_levels_kind: str | None = None  # exits-and-sizing report: e.g. "stop=dist;trail=pct"
    size_kind: str | None = None  # exits-and-sizing report: fixed / equal / risk / target_vol
    rename_basis_mismatch: bool = False  # D-050
    side: str = "long"  # "long" | "short" (M2 §9.4)
    borrow_rate: float = 0.0  # annual, frozen from the cost tier at signal (shorts)
    borrow_cash: float = 0.0  # borrow fees paid so far (>= 0)
    group: int | None = None  # M7 §2.2: group key frozen at the entry signal (`grp`)
    book_cash: float = 0.0  # signed cash flows of the shares held (average-cost basis)
    n_resizes: int = 0  # M7 §5.3: resizes (and capped partial exits) booked so far
    resize_cash: float = 0.0  # Σ cash flows of those resizes (credits > 0)
    resize_gross: float = 0.0  # Σ −Δshares·ref (pre-cost cash flows)
    resize_cost: float = 0.0  # Σ $ costs of those resizes (spread/slippage/impact + fees)
    resize_outlay: float = 0.0  # Σ |cash flow| of exposure increases (capital added)
    max_shares: float | None = None  # max |shares| over the hold, current basis (tracked runs)

    @property
    def is_short(self) -> bool:
        return self.side == "short"

    @property
    def cost_basis(self) -> float:
        """Dollars paid at entry, commission included (negative for a short: net proceeds)."""
        return self.shares_entry * self.entry_fill + self.entry_commission


@dataclass(frozen=True)
class TradeRecord:
    """One closed round trip: every §12 trade-list field, plus delisting bookkeeping.

    - `gross_pnl` = `shares_exit·exit_ref_raw − shares_entry·entry_open_raw + dividends_cash`
      (pre-cost; continuous across splits).
    - `net_pnl` = `shares_exit·exit_fill − exit_commission_and_fees − cost_basis +
      dividends_cash − borrow_fee_cash`, `cost_basis = shares_entry·entry_fill +
      entry_commission` (shares negative for shorts, so the same formulas hold).
    - `net_return_pct` = `100 · net_pnl / |cost_basis|`.
    - `stop_level_raw` / `target_level_raw` are in the raw basis of the exit session.
    - `delist_class` is set for `delist_*`/`stale_*` exits; `net_pnl_unknown_full_loss` is
      `net_pnl` recomputed with the sensitivity haircut for `unknown` delistings (D-019d),
      equal to `net_pnl` for every other trade.
    """

    trade_id: int
    sid: str
    ticker_entry: str
    ticker_exit: str
    signal_session: dt.date
    signal_close_raw: float
    signal_sma20_raw_equiv: float | None
    entry_session: dt.date
    entry_open_raw: float
    entry_fill: float
    shares_entry: int
    entry_cost_bps: float
    entry_commission: float
    entry_src: str
    stop_level_raw: float | None
    target_level_raw: float | None
    exit_signal_session: dt.date | None
    exit_session: dt.date
    exit_reason: str
    exit_ref_raw: float
    exit_fill: float
    shares_exit: float
    exit_cost_bps: float
    exit_commission_and_fees: float
    exit_src: str
    split_ratio_during_hold: float
    dividends_cash: float
    holding_sessions: int
    gross_pnl: float
    net_pnl: float
    net_return_pct: float
    identity_uncertain: bool
    delist_class: str | None = None
    net_pnl_unknown_full_loss: float = 0.0
    signal_src: str | None = None
    """Day file the signal close came from (`src` of the signal bar). With several flat-file
    roots / vintages (D-027) it cannot be derived from `signal_session` alone."""
    haircut: float | None = None
    """D-033: haircut applied to the last close (`delist_*`/`stale_*` exits only)."""
    last_raw_close: float | None = None
    """D-033: close of the last bar exactly as printed in `exit_src` (forced exits:
    `delist_*`/`stale_*`/`end_of_period`); `exit_ref_raw = last_raw_close / split ×
    (1 − haircut)` where `split` is the ratio in `split_basis_note` (1 if none)."""
    last_raw_close_date: dt.date | None = None
    """D-033: session of that last bar (the day file `exit_src`)."""
    split_basis_note: str | None = None
    """D-033: set when splits were applied after the last bar, so `exit_ref_raw` is not in the
    basis of `exit_src`."""
    renamed_from: str | None = None
    """D-032: entry sid when the position continued under a successor sid (`sid` = exit sid)."""
    suspect_corporate_action: bool = False
    """D-044: held across a missed-split candidate session d (entry fill session < d ≤ exit
    session) of its sid; P&L may be wrong because the split was never applied."""
    exit_levels_kind: str | None = None
    """Kinds of the exit legs (`stop=pct;target=dist;trail=pct;when`); None for runs
    using only M1 exits (pct stop/target, max_hold) and fixed sizing."""
    trail_level_raw: float | None = None
    """Trailing level at the exit, raw basis of the exit session (None: no trailing)."""
    size_kind: str | None = None
    """Sizing form (fixed / equal / risk / target_vol); None like `exit_levels_kind`."""
    rename_basis_mismatch: bool = False
    """D-050: the successor's first open was not within ±20 % of the last close (after any
    split between them), so the position was closed via the stale rule, not continued."""
    side: str = "long"
    """M2 §9.4: `short` → shares negative, entry = short sale (sell costs), exit = cover (buy
    costs), `dividends_cash` ≤ 0 (paid), `net_return_pct = 100·net_pnl/|cost_basis|`."""
    borrow_rate: float | None = None
    """Shorts: annual borrow rate (assumption, by cost tier at signal)."""
    borrow_fee_cash: float = 0.0
    """Shorts: borrow fees accrued over the hold (subtracted in `net_pnl`, not `gross_pnl`)."""
    n_resizes: int = 0
    """M7 §5.3: resizes during the hold (incl. capped partial exits at the close). With any,
    `gross_pnl`/`net_pnl` include their cash flows and `net_return_pct` divides by
    `|cost_basis| + Σ` capital added by increases."""
    resize_cost: float = 0.0
    """M7 §5.3: $ costs of those resizes (spread, slippage, impact, commission, fees)."""
    max_shares: float | None = None
    """M7 §5.3: max |shares| held (split-rescaled to the exit basis); None unless the run
    re-weights / weights or the trade had a resize."""


@dataclass(frozen=True)
class ResizeRecord:
    """One row of `resizes.csv` (M7 §5.3): a whole-share change of an open position.

    `shares` is the signed change of the position's shares (long increase > 0, short increase
    < 0), `price` the raw reference (open or close of `session`), `fill` the post-cost price,
    `cost` the $ cost (|shares|·|fill − price| + commission/fees), `realised_pnl` the
    average-cost P&L released by a reduction (0 for an increase)."""

    session: dt.date
    sid: str
    ticker: str
    shares: int
    price: float
    fill: float
    cost: float
    realised_pnl: float
    reason: str


@dataclass
class HedgePosition:
    """M7 §4.2: the engine-internal hedge (`is_hedge`), one position in the hedge instrument
    held outside `Portfolio.positions` (never a candidate, never counted in `max_positions` or
    the `max_gross` entry check; included in reported gross/net, margin, borrow). `shares` is
    signed (< 0 short) in the current raw basis."""

    sid: str
    ticker: str
    shares: float
    last_close: float
    last_bar_session: dt.date
    last_mdv20_usd: float | None = None
    last_adv_sh_raw: float | None = None
    borrow_rate: float = 0.0  # annual, instrument's tier at the last order's signal (shorts)
    is_hedge: bool = True

    @property
    def value(self) -> float:
        return self.shares * self.last_close


@dataclass(frozen=True)
class HedgeFill:
    """One row of `hedge_trades.csv` (M7 §4.2): a filled hedge order. `shares` is the signed
    change (> 0 buy), `position` the hedge shares after the fill, `cost` the $ cost
    (|shares|·|fill − price| + commission/fees), `cash_flow` the signed cash of the fill."""

    session: dt.date
    sid: str
    ticker: str
    shares: float
    price: float
    fill: float
    cost: float
    cash_flow: float
    position: float
    reason: str


@dataclass(frozen=True)
class PortfolioEvent:
    """One row of `events.csv`."""

    session: dt.date
    sid: str
    ticker: str
    event: str
    detail: str


@dataclass(frozen=True)
class EquityRow:
    """One row of `equity.csv`, marked at raw closes (last available close if no bar).

    `positions_value` = Σ shares·close (net; shorts negative). `gross_value` = Σ |value|,
    `net_value` = `positions_value` (M3 §4); for a long-only book gross == net ==
    positions_value bit for bit, and `equity.csv` writes the two columns only when they differ
    somewhere (keeps long-only `results_hash`)."""

    session: dt.date
    cash: float
    positions_value: float
    equity: float
    n_positions: int
    gross_value: float | None = None
    net_value: float | None = None
    long_value: float | None = None  # long_short books only (leg attribution, not in the CSV)
    short_value: float | None = None  # Σ |value| of the short leg (long_short books only)
    vol_scale: float | None = None  # M7 §6: scale in force after the close (vol_target only)
    realised_vol: float | None = None  # M7 §6: annualised σ of unit-gross returns ≤ session
    hedge_value: float | None = None  # M7 §4.2: signed hedge value at the close (hedged runs)
    hedge_pnl_cum: float | None = None  # hedge cash flows (trades, costs, borrow, dividends)
    # + hedge value: equity − this = the unhedged attribution


@dataclass
class Portfolio:
    """Cash + open positions + closed trades. Mutated in place by the engine loop (§8.1)."""

    cfg: EngineConfig
    delist_classes: DelistClasses | Mapping[str, str] = field(default_factory=DelistClasses)
    cash: float = field(init=False)
    positions: dict[str, Position] = field(default_factory=dict, init=False)
    trades: list[TradeRecord] = field(default_factory=list, init=False)
    events: list[PortfolioEvent] = field(default_factory=list, init=False)
    resizes: list[ResizeRecord] = field(default_factory=list, init=False)
    allow_negative_cash: bool = field(default=False, init=False)  # long_short (P-M7-3)
    min_cash: float = field(init=False)  # lowest cash after any booking (long_short report)
    hedge: HedgePosition | None = field(default=None, init=False)  # M7 §4.2 overlay
    hedge_cash: float = field(default=0.0, init=False)  # Σ signed hedge cash flows
    hedge_fills: list[HedgeFill] = field(default_factory=list, init=False)
    hedge_borrow: float = field(default=0.0, init=False)  # Σ borrow paid on the hedge
    hedge_dividends: float = field(default=0.0, init=False)  # Σ dividends (paid < 0)
    _next_trade_id: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        if not self.cfg.initial_cash >= 0:
            raise ValueError(f"initial_cash must be >= 0, got {self.cfg.initial_cash!r}")
        self.cash = float(self.cfg.initial_cash)
        self.min_cash = self.cash
        self.delist_classes = DelistClasses.of(self.delist_classes)

    # --- helpers -----------------------------------------------------------------------------

    def _debit_short(self, session: dt.date, pos: Position, amount: float, what: str) -> None:
        """Mandatory short-side debit (cover, borrow, dividend): may take cash below zero
        (event `negative_cash`, once per crossing)."""
        was = self.cash
        self.cash -= amount
        if self.allow_negative_cash:
            self.min_cash = min(self.min_cash, self.cash)
        elif self.cash < 0 <= was:
            self._event(session, pos, "negative_cash", f"{what}: cash={self.cash!r}")

    def _debit(self, amount: float, what: str) -> None:
        if self.allow_negative_cash:  # long_short: long buys may use short proceeds / go < 0
            self.cash -= amount
            self.min_cash = min(self.min_cash, self.cash)
            return
        if amount > self.cash:
            raise CashError(f"{what}: debit {amount!r} exceeds cash {self.cash!r}")
        self.cash -= amount
        if self.cash < 0:  # pragma: no cover - unreachable for amount <= cash in IEEE floats
            raise CashError(f"{what}: cash went negative ({self.cash!r})")

    def _event(self, session: dt.date, pos: Position, event: str, detail: str) -> None:
        self.events.append(PortfolioEvent(session, pos.sid, pos.ticker_last, event, detail))

    def held_sids(self) -> list[str]:
        """Sorted sids of open positions (deterministic iteration order)."""
        return sorted(self.positions)

    # --- entries -----------------------------------------------------------------------------

    def open_position(
        self,
        *,
        sid: str,
        ticker: str,
        signal_session: dt.date,
        signal_close_raw: float,
        signal_sma20_raw_equiv: float | None,
        entry_session: dt.date,
        entry_sidx: int,
        entry_open_raw: float,
        entry_fill: float,
        shares: int,
        entry_cost_bps: float,
        entry_commission: float,
        entry_src: str,
        stop_loss: float | None,
        take_profit: float | None,
        identity_uncertain: bool = False,
        signal_src: str | None = None,
        levels: Levels | None = None,
        trail: Trail | None = None,
        max_hold: int | None = None,
        exit_levels_kind: str | None = None,
        size_kind: str | None = None,
        side: str = "long",
        borrow_rate: float = 0.0,
    ) -> Position:
        """Book a filled entry: debit `shares·entry_fill + entry_commission` (must be ≤ cash).

        Levels are anchored at `entry_open_raw` (pre-cost raw open, D-019b); `levels` (e.g.
        frozen price distances, `fills.dist_levels`) replaces the pct levels. The position is
        marked at `entry_open_raw` until the caller's `mark_bar` for the session.
        `side="short"`: `shares` (positive count sold) is stored negative; `entry_fill` is the
        sell fill and `entry_commission` includes the sell fee; cash is credited with
        `shares·entry_fill − entry_commission`.
        """
        if sid in self.positions:
            raise ValueError(f"already holding {sid!r}")
        if not (isinstance(shares, int) and shares >= 1):
            raise ValueError(f"shares must be a positive int, got {shares!r}")
        if not entry_fill > 0:
            raise ValueError(f"entry_fill must be > 0, got {entry_fill!r}")
        if side not in ("long", "short"):
            raise ValueError(f"side must be long|short, got {side!r}")
        short = side == "short"
        if short:
            if entry_commission > shares * entry_fill:
                raise CashError(f"open short {sid}: fees exceed proceeds")
            self.cash += shares * entry_fill - entry_commission
            shares = -shares
        else:
            self._debit(shares * entry_fill + entry_commission, f"open {sid}")
        pos = Position(
            sid=sid,
            ticker_entry=ticker,
            ticker_last=ticker,
            signal_session=signal_session,
            signal_close_raw=signal_close_raw,
            signal_sma20_raw_equiv=signal_sma20_raw_equiv,
            entry_session=entry_session,
            entry_sidx=entry_sidx,
            entry_open_raw=entry_open_raw,
            entry_fill=entry_fill,
            shares_entry=shares,
            entry_cost_bps=entry_cost_bps,
            entry_commission=entry_commission,
            entry_src=entry_src,
            identity_uncertain=identity_uncertain,
            levels=levels or exit_levels(entry_open_raw, stop_loss, take_profit, short=short),
            shares=float(shares),
            last_close=entry_open_raw,
            last_bar_session=entry_session,
            last_src=entry_src,
            signal_src=signal_src,
            trail=trail,
            max_hold=max_hold,
            exit_levels_kind=exit_levels_kind,
            size_kind=size_kind,
            side=side,
            borrow_rate=borrow_rate if short else 0.0,
        )
        pos.book_cash = -pos.cost_basis
        self.positions[sid] = pos
        return pos

    # --- corporate actions (§8.1 step 1) -----------------------------------------------------

    def apply_split(self, sid: str, ratio: float, session: dt.date) -> None:
        """Split ex-date for a held sid: shares×r; entry_ref/stop/target/last_close ÷ r."""
        pos = self.positions.get(sid)
        if pos is None:
            return
        if not ratio > 0:
            raise ValueError(f"split ratio must be > 0, got {ratio!r}")
        pos.levels = rescale_for_split(pos.levels, ratio)
        if pos.trail is not None:
            pos.trail = pos.trail.rescaled(ratio)
        if pos.peak_close is not None:
            pos.peak_close /= ratio
        if pos.trough_close is not None:
            pos.trough_close /= ratio
        pos.shares *= ratio
        pos.last_close /= ratio
        pos.split_ratio_during_hold *= ratio
        pos.split_since_last_bar *= ratio
        if pos.max_shares is not None:
            pos.max_shares *= ratio
        if pos.last_adv_sh_raw is not None:  # raw-share ADV moves to the new basis (I-6)
            pos.last_adv_sh_raw *= ratio
        self._event(session, pos, "split", f"ratio={ratio!r}")

    def apply_dividend(self, sid: str, cash_per_share: float, session: dt.date) -> float:
        """Ex-date cash dividend for a held sid: `cash += shares · c` (shares after any same-day
        split — call `apply_split` first). Returns the amount credited (0 if not held). A
        short pays it (`shares` < 0 → negative amount, M2 §9.4)."""
        pos = self.positions.get(sid)
        if pos is None:
            return 0.0
        if not cash_per_share >= 0:
            raise ValueError(f"dividend must be >= 0, got {cash_per_share!r}")
        amount = pos.shares * cash_per_share
        if pos.is_short:
            self._debit_short(session, pos, -amount, f"dividend {sid}")
        else:
            self.cash += amount
        pos.dividends_cash += amount
        self._event(session, pos, "dividend", f"per_share={cash_per_share!r} amount={amount!r}")
        return amount

    # --- marking -----------------------------------------------------------------------------

    def mark_bar(
        self,
        sid: str,
        session: dt.date,
        close_raw: float,
        src: str,
        *,
        ticker: str | None = None,
        mdv20_usd: float | None = None,
        adv_sh_raw: float | None = None,
    ) -> None:
        """Record a bar of `session` for a held sid: last close/src, ticker, liquidity for any
        later forced exit, and reset the missing-bar streak."""
        pos = self.positions.get(sid)
        if pos is None:
            return
        if not close_raw > 0:
            raise ValueError(f"close_raw must be > 0, got {close_raw!r}")
        pos.last_close = close_raw
        pos.last_close_file = close_raw
        pos.peak_close = close_raw if pos.peak_close is None else max(pos.peak_close, close_raw)
        pos.trough_close = (
            close_raw if pos.trough_close is None else min(pos.trough_close, close_raw)
        )
        pos.split_since_last_bar = 1.0
        pos.last_bar_session = session
        pos.last_src = src
        pos.missing_streak = 0
        if ticker is not None:
            pos.ticker_last = ticker
        if mdv20_usd is not None:
            pos.last_mdv20_usd = mdv20_usd
        if adv_sh_raw is not None:
            pos.last_adv_sh_raw = adv_sh_raw

    def raise_trail(self, sid: str, high_raw: float, low_raw: float | None = None) -> None:
        """Close of a session with a bar: the trailing peak takes that bar's high (a short's
        trough its low), so it is used from the NEXT session on (M2 §9.2: through d−1 only)."""
        pos = self.positions.get(sid)
        if pos is None or pos.trail is None:
            return
        if pos.trail.short:
            if low_raw is None:
                raise ValueError(f"short trail of {sid} needs the bar's low")
            pos.trail = pos.trail.extended(high_raw, low_raw)
        else:
            pos.trail = pos.trail.raised(high_raw)

    def accrue_borrow(self, session: dt.date, multiplier: float = 1.0) -> float:
        """Borrow fee at the close of `session` for every open short (M2 §9.4):
        `|shares|·last_close·rate/252·multiplier` (last close if no bar today), debited from
        cash and added to `borrow_cash`. Returns the total; 0 (no-op) without shorts."""
        total = 0.0
        for s in self.held_sids():
            pos = self.positions[s]
            if not pos.is_short or pos.borrow_rate <= 0:
                continue
            fee = abs(pos.shares) * pos.last_close * pos.borrow_rate / 252.0 * multiplier
            pos.borrow_cash += fee
            self._debit_short(session, pos, fee, f"borrow {s}")
            total += fee
        h = self.hedge
        if h is not None and h.shares < 0 and h.borrow_rate > 0:
            fee = -h.shares * h.last_close * h.borrow_rate / 252.0 * multiplier
            self.hedge_borrow += fee
            self._hedge_flow(session, -fee, f"borrow hedge {h.sid}")
            total += fee
        return total

    def short_value(self, *, hedge: bool = True) -> float:
        """Σ |shares|·last_close over open shorts (margin rule, M2 §9.4), incl. a short hedge
        (M7 §4.2) unless `hedge=False`."""
        out = math.fsum(
            -self.positions[s].shares * self.positions[s].last_close
            for s in self.held_sids()
            if self.positions[s].is_short
        )
        if hedge and self.hedge is not None and self.hedge.shares < 0:
            out += -self.hedge.value
        return out

    def positions_value(self) -> float:
        """Σ shares·last_close of the positions, plus the signed hedge value (if any)."""
        v = sum(self.positions[s].shares * self.positions[s].last_close for s in self.held_sids())
        if self.hedge is not None:
            v += self.hedge.value
        return v

    def equity(self) -> float:
        return self.cash + self.positions_value()

    def gross_value(self) -> float:
        """Σ |shares·last_close| in the same order as `positions_value` (equal for longs),
        plus |hedge value| (M7 §4.2: the hedge counts in reported gross)."""
        g = sum(
            abs(self.positions[s].shares * self.positions[s].last_close) for s in self.held_sids()
        )
        if self.hedge is not None:
            g += abs(self.hedge.value)
        return g

    def mark_equity(self, session: dt.date) -> EquityRow:
        pv = self.positions_value()
        row = EquityRow(
            session, self.cash, pv, self.cash + pv, len(self.positions), self.gross_value(), pv
        )
        if not self.allow_negative_cash:
            return row
        self.min_cash = min(self.min_cash, self.cash)
        lv = math.fsum(
            p.shares * p.last_close for _, p in sorted(self.positions.items()) if not p.is_short
        )
        return EquityRow(row.session, row.cash, pv, row.equity, row.n_positions, row.gross_value,
                         pv, lv, self.short_value(hedge=False))  # fmt: skip

    # --- hedge overlay (M7 §4.2) -------------------------------------------------------------

    def _hedge_flow(self, session: dt.date, amount: float, what: str) -> None:
        """Signed hedge cash flow (credit > 0). Debits may take cash below zero (mandatory,
        like a short cover; event `negative_cash` once per crossing unless long_short)."""
        self.hedge_cash += amount
        if amount >= 0:
            self.cash += amount
            return
        was = self.cash
        self.cash += amount
        if self.allow_negative_cash:
            self.min_cash = min(self.min_cash, self.cash)
        elif self.cash < 0 <= was:
            h = self.hedge
            self.events.append(
                PortfolioEvent(
                    session,
                    h.sid if h else "",
                    h.ticker if h else "",
                    "negative_cash",
                    f"{what}: cash={self.cash!r}",
                )
            )

    def trade_hedge(
        self,
        sid: str,
        ticker: str,
        delta_shares: float,
        *,
        price_raw: float,
        fill: float,
        commission: float,
        session: dt.date,
        reason: str,
        borrow_rate: float = 0.0,
        mdv20_usd: float | None = None,
        adv_sh_raw: float | None = None,
    ) -> HedgeFill:
        """Fill a hedge order of `delta_shares` (signed, > 0 buy) at `fill`: opens, changes,
        flips or closes the hedge position. Cash: `−delta·fill − commission`. A resulting short
        takes `borrow_rate` (the instrument's tier at the order's signal). Orders are whole
        shares; a full close passes `−shares` (fractional after a split)."""
        if isinstance(delta_shares, bool) or not (math.isfinite(delta_shares) and delta_shares):
            raise ValueError(f"hedge order must be a non-zero number, got {delta_shares!r}")
        if not (math.isfinite(fill) and fill > 0 and math.isfinite(price_raw) and price_raw > 0):
            raise ValueError(f"hedge order prices must be > 0, got {price_raw!r}/{fill!r}")
        h = self.hedge
        if h is not None and h.sid != sid:
            raise ValueError(f"hedge held in {h.sid!r}, order for {sid!r}")
        flow = -delta_shares * fill - commission
        if h is None:
            h = HedgePosition(sid, ticker, 0.0, price_raw, session)
            self.hedge = h
        new = h.shares + delta_shares
        h.ticker = ticker
        if mdv20_usd is not None:
            h.last_mdv20_usd = mdv20_usd
        if adv_sh_raw is not None:
            h.last_adv_sh_raw = adv_sh_raw
        h.shares = 0.0 if abs(new) < 1e-9 else float(new)
        if h.shares < 0:
            h.borrow_rate = borrow_rate
        self._hedge_flow(session, flow, f"hedge {sid}")
        cost = abs(delta_shares) * abs(fill - price_raw) + commission
        rec = HedgeFill(session, sid, ticker, delta_shares, price_raw, fill, cost, flow, h.shares,
                        reason)  # fmt: skip
        self.hedge_fills.append(rec)
        self.events.append(PortfolioEvent(
            session, sid, ticker, "hedge_fill",
            f"reason={reason} shares={delta_shares!r} price={price_raw!r} fill={fill!r} "
            f"cost={cost!r} position={h.shares!r}",
        ))  # fmt: skip
        if h.shares == 0.0:
            self.hedge = None
        return rec

    def hedge_split(self, ratio: float, session: dt.date) -> None:
        h = self.hedge
        if h is None:
            return
        if not ratio > 0:
            raise ValueError(f"split ratio must be > 0, got {ratio!r}")
        h.shares *= ratio
        h.last_close /= ratio
        if h.last_adv_sh_raw is not None:
            h.last_adv_sh_raw *= ratio
        self.events.append(
            PortfolioEvent(session, h.sid, h.ticker, "split", f"ratio={ratio!r} hedge")
        )

    def hedge_dividend(self, cash_per_share: float, session: dt.date) -> float:
        """Ex-date dividend on the hedge: a long hedge receives, a short hedge pays."""
        h = self.hedge
        if h is None:
            return 0.0
        if not cash_per_share >= 0:
            raise ValueError(f"dividend must be >= 0, got {cash_per_share!r}")
        amount = h.shares * cash_per_share
        self.hedge_dividends += amount
        self._hedge_flow(session, amount, f"dividend hedge {h.sid}")
        self.events.append(
            PortfolioEvent(
                session,
                h.sid,
                h.ticker,
                "dividend",
                f"per_share={cash_per_share!r} amount={amount!r} hedge",
            )
        )
        return amount

    def hedge_mark(
        self,
        session: dt.date,
        close_raw: float,
        *,
        ticker: str | None = None,
        mdv20_usd: float | None = None,
        adv_sh_raw: float | None = None,
    ) -> None:
        h = self.hedge
        if h is None:
            return
        if not close_raw > 0:
            raise ValueError(f"close_raw must be > 0, got {close_raw!r}")
        h.last_close = close_raw
        h.last_bar_session = session
        if ticker is not None:
            h.ticker = ticker
        if mdv20_usd is not None:
            h.last_mdv20_usd = mdv20_usd
        if adv_sh_raw is not None:
            h.last_adv_sh_raw = adv_sh_raw

    def rename(self, old_sid: str, new_sid: str, session: dt.date, detail: str) -> Position:
        """D-032: continue the position of `old_sid` under its successor `new_sid` (a rename,
        not an exit). Keeps every entry field; records `renamed_from` and a
        `rename_continuation` event. Raises if `new_sid` is already held."""
        if new_sid in self.positions:
            raise ValueError(f"rename {old_sid} -> {new_sid}: successor already held")
        pos = self.positions.pop(old_sid)
        if pos.renamed_from is None:
            pos.renamed_from = old_sid
        pos.sid = new_sid
        self.positions[new_sid] = pos
        self.events.append(
            PortfolioEvent(session, new_sid, pos.ticker_last, "rename_continuation", detail)
        )
        return pos

    def resize(
        self,
        sid: str,
        delta_shares: int,
        *,
        price_raw: float,
        fill: float,
        commission: float,
        session: dt.date,
        reason: str,
    ) -> ResizeRecord:
        """Change an open position by `delta_shares` whole shares at `fill` (M7 §5.3).

        `delta_shares > 0` buys (long increase / short reduction), `< 0` sells. The result
        must keep the sign of the position and be non-zero (a full close is an exit). Cash:
        a buy debits `n·fill + commission` (long: never below zero, `CashError`; short cover:
        may go negative), a sell credits `n·fill − commission`. Average cost: an increase adds
        its cash flow to `book_cash`; a reduction releases `book_cash·n/|shares|` and
        realises `cash flow + released`. `entry_ref`, levels and trailing state are unchanged.
        """
        pos = self.positions[sid]
        if not isinstance(delta_shares, int) or isinstance(delta_shares, bool) or not delta_shares:
            raise ValueError(f"resize {sid}: delta_shares must be a non-zero int, got "
                             f"{delta_shares!r}")  # fmt: skip
        if not (math.isfinite(fill) and fill > 0 and math.isfinite(price_raw) and price_raw > 0):
            raise ValueError(f"resize {sid}: prices must be > 0, got {price_raw!r}/{fill!r}")
        old = pos.shares
        new = old + delta_shares
        if not (new > 0 if old > 0 else new < 0):
            raise ValueError(f"resize {sid}: {old!r}{delta_shares:+d} flips or closes the position")
        n = abs(delta_shares)
        buy = delta_shares > 0
        if buy:
            flow = -(n * fill + commission)
            if pos.is_short:
                self._debit_short(session, pos, -flow, f"resize {sid}")
            else:
                self._debit(-flow, f"resize {sid}")
        else:
            if commission > n * fill:
                raise CashError(f"resize {sid}: fees exceed proceeds")
            flow = n * fill - commission
            self.cash += flow
        increase = abs(new) > abs(old)
        if increase:
            realised = 0.0
            pos.book_cash += flow
            pos.resize_outlay += abs(flow)
        else:
            released = pos.book_cash * n / abs(old)
            realised = flow + released
            pos.book_cash -= released
        cost = n * abs(fill - price_raw) + commission
        pos.shares = float(new)
        pos.n_resizes += 1
        pos.resize_cash += flow
        pos.resize_gross += -delta_shares * price_raw
        pos.resize_cost += cost
        pos.max_shares = max(abs(old) if pos.max_shares is None else pos.max_shares, abs(new))
        rec = ResizeRecord(session, sid, pos.ticker_last, delta_shares, price_raw, fill, cost,
                           realised, reason)  # fmt: skip
        self.resizes.append(rec)
        self._event(session, pos, "resize",
                    f"reason={reason} shares={delta_shares:+d} price={price_raw!r} "
                    f"fill={fill!r} cost={cost!r} realised_pnl={realised!r}")  # fmt: skip
        return rec

    def set_exit_pending(self, sid: str, signal_session: dt.date) -> None:
        """Time exit signalled at close of `signal_session`; fills at a later open."""
        self.positions[sid].exit_signal_session = signal_session

    # --- exits -------------------------------------------------------------------------------

    def close_position(
        self,
        sid: str,
        *,
        exit_session: dt.date,
        exit_sidx: int,
        reason: str,
        exit_ref_raw: float,
        exit_src: str,
        mdv20_usd: float | None,
        adv_sh_raw: float | None,
        delist_class: str | None = None,
        haircut: float | None = None,
        rename_basis_mismatch: bool = False,
        extra_cost_bps: float = 0.0,
    ) -> TradeRecord:
        """Sell the whole position at raw reference `exit_ref_raw` with sell costs (§7).

        `extra_cost_bps` (minute-mode stop exits, M5 §6.2 step 3) is added to the M1 cost bps
        of the exit; 0 leaves the daily-mode arithmetic untouched.

        `exit_ref_raw ≤ 0` (a −100 % delisting) → proceeds 0, no costs. Credits net proceeds
        to cash, removes the position and appends/returns its `TradeRecord`. A NaN/inf
        `exit_ref_raw` raises `ValueError` (never booked as a silent −100 % exit) and the
        position stays open. A short is covered (bought back) with BUY costs; the debit may
        take cash below zero (`negative_cash`).
        """
        if not math.isfinite(exit_ref_raw):
            raise ValueError(f"close {sid}: exit_ref_raw must be finite, got {exit_ref_raw!r}")
        pos = self.positions[sid]
        shares = pos.shares
        if pos.is_short:
            return self._cover(
                pos, exit_session, exit_sidx, reason, exit_ref_raw, exit_src, mdv20_usd,
                adv_sh_raw, delist_class, haircut, rename_basis_mismatch, extra_cost_bps,
            )  # fmt: skip
        if exit_ref_raw > 0:
            cb = costs.cost_bps(exit_ref_raw, mdv20_usd, shares, adv_sh_raw, self.cfg)  # type: ignore[arg-type]
            exit_cost_bps = cb.total + extra_cost_bps if extra_cost_bps else cb.total
            exit_fill = costs.fill_price(exit_ref_raw, "sell", exit_cost_bps)
            proceeds = shares * exit_fill
            fees = costs.commission(shares, proceeds, "sell", self.cfg).total  # type: ignore[arg-type]
        else:
            exit_ref_raw = 0.0
            exit_cost_bps = exit_fill = proceeds = fees = 0.0
        # D-079 (M-1): only a net *debit* (fees > proceeds) may not take cash below zero. A
        # hedged single-sided book can already be below zero (hedge covers, borrow);
        # a long exit with positive net proceeds then only raises cash and must not abort.
        net_cash = proceeds - fees
        if net_cash < 0 and self.cash + net_cash < 0 and not self.allow_negative_cash:
            raise CashError(f"close {sid}: fees exceed cash ({self.cash!r})")
        del self.positions[sid]
        self.cash += net_cash
        if self.allow_negative_cash:
            self.min_cash = min(self.min_cash, self.cash)

        gross = shares * exit_ref_raw - pos.shares_entry * pos.entry_open_raw + pos.dividends_cash
        net = proceeds - fees - pos.cost_basis + pos.dividends_cash
        net_full_loss = net
        if delist_class == "unknown":
            sens = self.cfg.haircut_unknown_sensitivity
            if sens >= 1.0:
                net_full_loss = -pos.cost_basis + pos.dividends_cash
            else:
                # Same costs model on the sensitivity price (rare: sensitivity < 100 %).
                ref = pos.last_close * (1.0 - sens)
                cb = costs.cost_bps(ref, mdv20_usd, shares, adv_sh_raw, self.cfg)  # type: ignore[arg-type]
                fill = costs.fill_price(ref, "sell", cb.total)
                fee = costs.commission(shares, shares * fill, "sell", self.cfg).total  # type: ignore[arg-type]
                net_full_loss = shares * fill - fee - pos.cost_basis + pos.dividends_cash
            if pos.n_resizes:
                net_full_loss += pos.resize_cash
        if pos.n_resizes:
            gross += pos.resize_gross
            net += pos.resize_cash

        return self._record(
            pos, exit_session, exit_sidx, reason, exit_ref_raw, exit_fill, exit_cost_bps, fees,
            exit_src, gross, net, net_full_loss, delist_class, haircut, rename_basis_mismatch,
        )  # fmt: skip

    def _cover(
        self,
        pos: Position,
        exit_session: dt.date,
        exit_sidx: int,
        reason: str,
        exit_ref_raw: float,
        exit_src: str,
        mdv20_usd: float | None,
        adv_sh_raw: float | None,
        delist_class: str | None,
        haircut: float | None,
        rename_basis_mismatch: bool,
        extra_cost_bps: float = 0.0,
    ) -> TradeRecord:
        """Buy-to-cover a short at `exit_ref_raw` with buy costs (M2 §9.4)."""
        n = -pos.shares  # shares to buy back (> 0)

        def cover_cost(ref: float, extra: float = 0.0) -> tuple[float, float, float]:
            if ref <= 0:
                return 0.0, 0.0, 0.0
            cb = costs.cost_bps(ref, mdv20_usd, n, adv_sh_raw, self.cfg)  # type: ignore[arg-type]
            bps = cb.total + extra if extra else cb.total
            fill = costs.fill_price(ref, "buy", bps)
            fee = costs.commission(n, n * fill, "buy", self.cfg).total  # type: ignore[arg-type]
            return bps, fill, fee

        if exit_ref_raw <= 0:
            exit_ref_raw = 0.0
        exit_cost_bps, exit_fill, fees = cover_cost(exit_ref_raw, extra_cost_bps)
        del self.positions[pos.sid]
        self._debit_short(exit_session, pos, n * exit_fill + fees, f"cover {pos.sid}")

        shares = pos.shares
        gross = shares * exit_ref_raw - pos.shares_entry * pos.entry_open_raw + pos.dividends_cash
        net = shares * exit_fill - fees - pos.cost_basis + pos.dividends_cash - pos.borrow_cash
        net_full_loss = net
        if delist_class == "unknown":
            # D-019d mirrored: sensitivity line covers at last close × the sensitivity multiple.
            ref = pos.last_close * self.cfg.short_cover_mult_unknown_sensitivity
            _, fill, fee = cover_cost(ref)
            net_full_loss = (
                shares * fill - fee - pos.cost_basis + pos.dividends_cash - pos.borrow_cash
            )
            if pos.n_resizes:
                net_full_loss += pos.resize_cash
        if pos.n_resizes:
            gross += pos.resize_gross
            net += pos.resize_cash
        return self._record(
            pos, exit_session, exit_sidx, reason, exit_ref_raw, exit_fill, exit_cost_bps, fees,
            exit_src, gross, net, net_full_loss, delist_class, haircut, rename_basis_mismatch,
        )  # fmt: skip

    def _record(
        self,
        pos: Position,
        exit_session: dt.date,
        exit_sidx: int,
        reason: str,
        exit_ref_raw: float,
        exit_fill: float,
        exit_cost_bps: float,
        fees: float,
        exit_src: str,
        gross: float,
        net: float,
        net_full_loss: float,
        delist_class: str | None,
        haircut: float | None,
        rename_basis_mismatch: bool,
    ) -> TradeRecord:
        shares = pos.shares
        forced = delist_class is not None or reason == "end_of_period"
        r_after = pos.split_since_last_bar
        note = None
        if forced and r_after != 1.0:
            note = (
                f"split ratio {r_after!r} applied after the last bar: exit_ref_raw is in the "
                f"post-split basis (last_raw_close / {r_after!r})"
            )
        short = pos.is_short
        denom = abs(pos.cost_basis)
        if pos.n_resizes:
            denom += pos.resize_outlay
        rec = TradeRecord(
            trade_id=self._next_trade_id,
            sid=pos.sid,
            ticker_entry=pos.ticker_entry,
            ticker_exit=pos.ticker_last,
            signal_session=pos.signal_session,
            signal_close_raw=pos.signal_close_raw,
            signal_sma20_raw_equiv=pos.signal_sma20_raw_equiv,
            entry_session=pos.entry_session,
            entry_open_raw=pos.entry_open_raw,
            entry_fill=pos.entry_fill,
            shares_entry=pos.shares_entry,
            entry_cost_bps=pos.entry_cost_bps,
            entry_commission=pos.entry_commission,
            entry_src=pos.entry_src,
            stop_level_raw=pos.levels.stop,
            target_level_raw=pos.levels.target,
            exit_signal_session=pos.exit_signal_session,
            exit_session=exit_session,
            exit_reason=reason,
            exit_ref_raw=exit_ref_raw,
            exit_fill=exit_fill,
            shares_exit=shares,
            exit_cost_bps=exit_cost_bps,
            exit_commission_and_fees=fees,
            exit_src=exit_src,
            split_ratio_during_hold=pos.split_ratio_during_hold,
            dividends_cash=pos.dividends_cash,
            holding_sessions=exit_sidx - pos.entry_sidx,
            gross_pnl=gross,
            net_pnl=net,
            net_return_pct=100.0 * net / denom,
            identity_uncertain=pos.identity_uncertain,
            delist_class=delist_class,
            net_pnl_unknown_full_loss=net_full_loss,
            signal_src=pos.signal_src,
            haircut=haircut,
            last_raw_close=pos.last_close_file if forced else None,
            last_raw_close_date=pos.last_bar_session if forced else None,
            split_basis_note=note,
            renamed_from=pos.renamed_from,
            suspect_corporate_action=pos.suspect_corporate_action,
            exit_levels_kind=pos.exit_levels_kind,
            trail_level_raw=None if pos.trail is None else pos.trail.level,
            size_kind=pos.size_kind,
            rename_basis_mismatch=rename_basis_mismatch or pos.rename_basis_mismatch,
            side=pos.side,
            borrow_rate=pos.borrow_rate if short else None,
            borrow_fee_cash=pos.borrow_cash,
            n_resizes=pos.n_resizes,
            resize_cost=pos.resize_cost,
            max_shares=pos.max_shares,
        )
        self._next_trade_id += 1
        self.trades.append(rec)
        self._event(exit_session, pos, "exit", reason)
        return rec

    # --- delisting / stale (§10, D-011, D-019d) ----------------------------------------------

    def delist_class(self, sid: str, session: dt.date) -> str:
        """Class of a forced exit of `sid` on `session`: the sid's class only within the D-064
        window of its classified event, else `unknown`."""
        assert isinstance(self.delist_classes, DelistClasses)
        return self.delist_classes.class_at(sid, session)

    def check_missing(
        self,
        sid: str,
        session: dt.date,
        sidx: int,
        delisted_date: dt.date | None,
    ) -> TradeRecord | None:
        """Call for a held sid with NO bar on `session` (§8.1 step 5).

        Increments `missing_streak`; force-closes on the first session where
        (a) `delisted_date ≤ session` → `delist_<class>`, or
        (b) `missing_streak ≥ stale_exit_sessions` → `stale_<class>`.
        Exit ref = `last_close · (1 − haircut)` (current raw basis), sell costs from the last
        recorded liquidity, booked on `session`; `exit_src` = src of the last bar.
        """
        pos = self.positions.get(sid)
        if pos is None:
            return None
        pos.missing_streak += 1
        if delisted_date is not None and delisted_date <= session:
            kind = "delist"
        elif pos.missing_streak >= self.cfg.stale_exit_sessions:
            kind = "stale"
        else:
            return None
        return self.close_stale(sid, session, sidx, kind)

    def close_stale(
        self,
        sid: str,
        session: dt.date,
        sidx: int,
        kind: str = "stale",
        *,
        rename_basis_mismatch: bool = False,
    ) -> TradeRecord:
        """Forced close without a bar on `session` (§10, D-019d): reason `<kind>_<class>`,
        exit ref = `last_close · (1 − haircut(class))` in the current raw basis (class
        `unknown` unless the hand-curated file classifies the sid), sell costs from the last
        recorded liquidity, `exit_src` = src of the last bar. Used by `check_missing`, D-050
        (rename basis mismatch) and D-051 (period/fold end without a bar on the last session).
        A short is covered at `last_close · cfg.short_cover_mult(class)` (unknown × 1.30,
        failure × 0, buyout/merger × 1; M2 §9.4) with buy costs; `haircut` is reported as
        `1 − multiple` so `exit_ref_raw = last_close·(1 − haircut)` holds for both sides.
        """
        pos = self.positions[sid]
        cls = self.delist_class(sid, session)
        if pos.is_short:
            mult = self.cfg.short_cover_mult(cls)
            ref, haircut = pos.last_close * mult, 1.0 - mult
        else:
            haircut = self.cfg.delist_haircut(cls)
            ref = pos.last_close * (1.0 - haircut)
        return self.close_position(
            sid,
            exit_session=session,
            exit_sidx=sidx,
            reason=f"{kind}_{cls}",
            exit_ref_raw=ref,
            exit_src=pos.last_src,
            mdv20_usd=pos.last_mdv20_usd,
            adv_sh_raw=pos.last_adv_sh_raw,
            delist_class=cls,
            haircut=haircut,
            rename_basis_mismatch=rename_basis_mismatch,
        )
