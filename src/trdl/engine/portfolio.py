"""Portfolio: cash, positions, corporate actions, delisting/stale exits, marking (§8.1/§10/§12).

Invariants:
- Long only, no leverage: `cash` is never negative. Every cash debit is checked and raises
  `AssertionError` (explicit check, survives `python -O`) instead of going below zero.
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
"""

from __future__ import annotations

import csv
import datetime as dt
import math
from dataclasses import dataclass, field
from pathlib import Path

from trdl.config import EngineConfig
from trdl.engine import costs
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
    """One open long position. Price fields are raw prices in the current split basis."""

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

    @property
    def cost_basis(self) -> float:
        """Dollars paid at entry, commission included."""
        return self.shares_entry * self.entry_fill + self.entry_commission


@dataclass(frozen=True)
class TradeRecord:
    """One closed round trip: every §12 trade-list field, plus delisting bookkeeping.

    - `gross_pnl` = `shares_exit·exit_ref_raw − shares_entry·entry_open_raw + dividends_cash`
      (pre-cost; continuous across splits).
    - `net_pnl` = `shares_exit·exit_fill − exit_commission_and_fees − cost_basis +
      dividends_cash`, `cost_basis = shares_entry·entry_fill + entry_commission`.
    - `net_return_pct` = `100 · net_pnl / cost_basis`.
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
    """One row of `equity.csv`, marked at raw closes (last available close if no bar)."""

    session: dt.date
    cash: float
    positions_value: float
    equity: float
    n_positions: int


@dataclass
class Portfolio:
    """Cash + open positions + closed trades. Mutated in place by the engine loop (§8.1)."""

    cfg: EngineConfig
    delist_classes: dict[str, str] = field(default_factory=dict)
    cash: float = field(init=False)
    positions: dict[str, Position] = field(default_factory=dict, init=False)
    trades: list[TradeRecord] = field(default_factory=list, init=False)
    events: list[PortfolioEvent] = field(default_factory=list, init=False)
    _next_trade_id: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        if not self.cfg.initial_cash >= 0:
            raise ValueError(f"initial_cash must be >= 0, got {self.cfg.initial_cash!r}")
        self.cash = float(self.cfg.initial_cash)

    # --- helpers -----------------------------------------------------------------------------

    def _debit(self, amount: float, what: str) -> None:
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
    ) -> Position:
        """Book a filled entry: debit `shares·entry_fill + entry_commission` (must be ≤ cash).

        Levels are anchored at `entry_open_raw` (pre-cost raw open, D-019b); `levels` (e.g.
        frozen price distances, `fills.dist_levels`) replaces the pct levels. The position is
        marked at `entry_open_raw` until the caller's `mark_bar` for the session.
        """
        if sid in self.positions:
            raise ValueError(f"already holding {sid!r}")
        if not (isinstance(shares, int) and shares >= 1):
            raise ValueError(f"shares must be a positive int, got {shares!r}")
        if not entry_fill > 0:
            raise ValueError(f"entry_fill must be > 0, got {entry_fill!r}")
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
            levels=levels or exit_levels(entry_open_raw, stop_loss, take_profit),
            shares=float(shares),
            last_close=entry_open_raw,
            last_bar_session=entry_session,
            last_src=entry_src,
            signal_src=signal_src,
            trail=trail,
            max_hold=max_hold,
            exit_levels_kind=exit_levels_kind,
            size_kind=size_kind,
        )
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
        if pos.last_adv_sh_raw is not None:  # raw-share ADV moves to the new basis (I-6)
            pos.last_adv_sh_raw *= ratio
        self._event(session, pos, "split", f"ratio={ratio!r}")

    def apply_dividend(self, sid: str, cash_per_share: float, session: dt.date) -> float:
        """Ex-date cash dividend for a held sid: `cash += shares · c` (shares after any same-day
        split — call `apply_split` first). Returns the amount credited (0 if not held)."""
        pos = self.positions.get(sid)
        if pos is None:
            return 0.0
        if not cash_per_share >= 0:
            raise ValueError(f"dividend must be >= 0, got {cash_per_share!r}")
        amount = pos.shares * cash_per_share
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

    def raise_trail(self, sid: str, high_raw: float) -> None:
        """Close of a session with a bar: the trailing peak takes that bar's high, so it is
        used from the NEXT session on (M2 §9.2: highs through d−1 only)."""
        pos = self.positions.get(sid)
        if pos is not None and pos.trail is not None:
            pos.trail = pos.trail.raised(high_raw)

    def positions_value(self) -> float:
        return sum(
            self.positions[s].shares * self.positions[s].last_close for s in self.held_sids()
        )

    def equity(self) -> float:
        return self.cash + self.positions_value()

    def mark_equity(self, session: dt.date) -> EquityRow:
        pv = self.positions_value()
        return EquityRow(session, self.cash, pv, self.cash + pv, len(self.positions))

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
    ) -> TradeRecord:
        """Sell the whole position at raw reference `exit_ref_raw` with sell costs (§7).

        `exit_ref_raw ≤ 0` (a −100 % delisting) → proceeds 0, no costs. Credits net proceeds
        to cash, removes the position and appends/returns its `TradeRecord`. A NaN/inf
        `exit_ref_raw` raises `ValueError` (never booked as a silent −100 % exit) and the
        position stays open.
        """
        if not math.isfinite(exit_ref_raw):
            raise ValueError(f"close {sid}: exit_ref_raw must be finite, got {exit_ref_raw!r}")
        pos = self.positions[sid]
        shares = pos.shares
        if exit_ref_raw > 0:
            cb = costs.cost_bps(exit_ref_raw, mdv20_usd, shares, adv_sh_raw, self.cfg)  # type: ignore[arg-type]
            exit_cost_bps = cb.total
            exit_fill = costs.fill_price(exit_ref_raw, "sell", exit_cost_bps)
            proceeds = shares * exit_fill
            fees = costs.commission(shares, proceeds, "sell", self.cfg).total  # type: ignore[arg-type]
        else:
            exit_ref_raw = 0.0
            exit_cost_bps = exit_fill = proceeds = fees = 0.0
        if self.cash + proceeds - fees < 0:
            raise CashError(f"close {sid}: fees exceed cash ({self.cash!r})")
        del self.positions[sid]
        self.cash += proceeds - fees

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

        forced = delist_class is not None or reason == "end_of_period"
        r_after = pos.split_since_last_bar
        note = None
        if forced and r_after != 1.0:
            note = (
                f"split ratio {r_after!r} applied after the last bar: exit_ref_raw is in the "
                f"post-split basis (last_raw_close / {r_after!r})"
            )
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
            net_return_pct=100.0 * net / pos.cost_basis,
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
        )
        self._next_trade_id += 1
        self.trades.append(rec)
        self._event(exit_session, pos, "exit", reason)
        return rec

    # --- delisting / stale (§10, D-011, D-019d) ----------------------------------------------

    def delist_class(self, sid: str) -> str:
        return self.delist_classes.get(sid, "unknown")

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
        """
        pos = self.positions[sid]
        cls = self.delist_class(sid)
        haircut = self.cfg.delist_haircut(cls)
        return self.close_position(
            sid,
            exit_session=session,
            exit_sidx=sidx,
            reason=f"{kind}_{cls}",
            exit_ref_raw=pos.last_close * (1.0 - haircut),
            exit_src=pos.last_src,
            mdv20_usd=pos.last_mdv20_usd,
            adv_sh_raw=pos.last_adv_sh_raw,
            delist_class=cls,
            haircut=haircut,
            rename_basis_mismatch=rename_basis_mismatch,
        )
