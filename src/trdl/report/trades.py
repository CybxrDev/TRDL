"""Trade list: `trades.csv` (all round trips) and `trades.md` (first 200, human check sheet).

Purpose: every trade must be checkable by hand against the raw day flat files with
`zcat < <raw_root>/<src> | grep '^TICKER,'`. All prices are RAW (as traded in the file).

Invariants:
- `trades.csv` columns are exactly `TRADE_COLUMNS`: the spec §12 columns in order, then the
  D-033 extras (`delist_class, haircut, last_raw_close, last_raw_close_date, split_basis_note`)
  plus `renamed_from` (D-032), `signal_src` and `suspect_corporate_action` (D-044). Floats
  are written with `repr` (shortest round-trip), dates ISO, `None` as empty, bools
  `true`/`false`; rows keep the input order (trade_id order). Output depends only on the
  input → usable for `results_hash`.
- exits-and-sizing / D-050 extras `EXTRA_COLUMNS` (`exit_levels_kind, trail_level_raw, size_kind,
  rename_basis_mismatch`) are appended ONLY when some trade uses them (`uses_extras`): runs
  with M1 exits/sizing and no D-050 close keep byte-identical `trades.csv` (and
  `results_hash`). The choice depends only on the trades, so it stays deterministic.
- `SHORT_COLUMNS` (`side, borrow_rate, borrow_fee_cash`) are appended last ONLY when
  some trade is a short; shorts have negative `shares_entry`/`shares_exit`.
- `RESIZE_COLUMNS` (`n_resizes, resize_cost, max_shares`) are appended last ONLY when
  some trade tracks resizes (`max_shares` set: weight sizing / reweight runs, or a resize).
- Markdown rounds floats to 4 dp at render time only; nothing is rounded in the CSV.
- `stop_level_raw` / `target_level_raw` are in the raw basis of the exit session.
- Writers go through `atomic_write_bytes`, so nothing is ever written under `raw_root`.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
import shlex
from collections.abc import Iterable, Sequence
from pathlib import Path

from trdl.config import Settings
from trdl.data.paths import atomic_write_bytes
from trdl.engine.portfolio import PortfolioEvent, TradeRecord

TRADE_COLUMNS: tuple[str, ...] = (
    "trade_id",
    "sid",
    "ticker_entry",
    "ticker_exit",
    "signal_session",
    "signal_close_raw",
    "signal_sma20_raw_equiv",
    "entry_session",
    "entry_open_raw",
    "entry_fill",
    "shares_entry",
    "entry_cost_bps",
    "entry_commission",
    "entry_src",
    "stop_level_raw",
    "target_level_raw",
    "exit_signal_session",
    "exit_session",
    "exit_reason",
    "exit_ref_raw",
    "exit_fill",
    "shares_exit",
    "exit_cost_bps",
    "exit_commission_and_fees",
    "exit_src",
    "split_ratio_during_hold",
    "dividends_cash",
    "holding_sessions",
    "gross_pnl",
    "net_pnl",
    "net_return_pct",
    "identity_uncertain",
    # D-033 / extra columns after the §12 set (hand-checking forced
    # exits, renames and the signal file).
    "delist_class",
    "haircut",
    "last_raw_close",
    "last_raw_close_date",
    "split_basis_note",
    "renamed_from",
    "signal_src",
    "suspect_corporate_action",  # D-044
)
EXTRA_COLUMNS: tuple[str, ...] = (
    "exit_levels_kind",
    "trail_level_raw",
    "size_kind",
    "rename_basis_mismatch",  # D-050
)
"""Columns, written after `TRADE_COLUMNS` only when `uses_extras(trades)`."""
SHORT_COLUMNS: tuple[str, ...] = ("side", "borrow_rate", "borrow_fee_cash")
"""Columns, written last only when some trade is a short (`uses_shorts`)."""
RESIZE_COLUMNS: tuple[str, ...] = ("n_resizes", "resize_cost", "max_shares")
"""Columns, written last only when some trade tracks resizes (`uses_resizes`)."""
SPEC_COLUMNS: tuple[str, ...] = TRADE_COLUMNS[: TRADE_COLUMNS.index("identity_uncertain") + 1]
"""The §12 columns, in spec order (a prefix of `TRADE_COLUMNS`)."""

MD_ROW_LIMIT = 200
RAW_HEADER = "ticker,volume,open,close,high,low,window_start,transactions"
DAY_AGGS_SUBDIR = "us_stocks_sip/day_aggs_v1"
_SRC_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})\.csv\.gz$")
CORP_EVENTS = ("split", "dividend")


# --------------------------------------------------------------------------- raw-file helpers


def day_src(session: dt.date) -> str:
    """Raw flat-file path (relative to a raw root) of the day file for `session`."""
    return f"{DAY_AGGS_SUBDIR}/{session:%Y}/{session:%m}/{session.isoformat()}.csv.gz"


def src_session(src: str) -> dt.date | None:
    """Session date encoded in a day-file path, or None if the name doesn't match."""
    m = _SRC_DATE.search(src)
    return dt.date(int(m[1]), int(m[2]), int(m[3])) if m else None


def resolve_raw(src: str, roots: Sequence[Path]) -> Path:
    """Absolute path of `src`: absolute srcs as-is; else the first root holding the file;
    else the first root (so the hint still shows where the file *should* be)."""
    p = Path(src)
    if p.is_absolute() or not roots:
        return p
    for root in roots:
        if (root / src).is_file():
            return root / src
    return roots[0] / src


def grep_hint(src: str, ticker: str, roots: Sequence[Path]) -> str:
    """Ready-to-paste shell command printing the raw row of `ticker` in the file `src`."""
    path = shlex.quote(str(resolve_raw(src, roots)))
    return f"zcat < {path} | grep {shlex.quote('^' + ticker + ',')}"


def exit_basis(reason: str) -> str:
    """What `exit_ref_raw` is, per exit reason, and which raw column to check."""
    if reason in ("stop_gap", "target_gap"):
        return "open of exit session (gapped through the level); check column `open`"
    if reason == "stop":
        return "stop level hit intraday; check `low` <= stop_level_raw and `open` > stop"
    if reason in ("trailing_gap",):
        return "open of exit session (gapped through the trailing level); check column `open`"
    if reason == "trailing":
        return "trailing level hit intraday; check `low` <= trail_level_raw and `open` > it"
    if reason == "rule_exit":
        return "open of exit session (rule exit signalled at prior close); check column `open`"
    if reason == "target":
        return "target level hit intraday; check `high` >= target_level_raw and `open` < target"
    if reason.startswith("time"):
        return "open of exit session (time exit signalled at prior close); check column `open`"
    if reason == "margin_call":
        return "open of exit session (margin call at prior close, short covered); check `open`"
    if reason == "end_of_period":
        return "close of the last session of the period; check column `close`"
    if reason.startswith(("delist_", "stale_")):
        return (
            "last_raw_close (column `close` in exit_src, the file of the last bar) x "
            "(1 - haircut), divided by any split applied after that bar (split_basis_note)"
        )
    return "see spec §8 for this exit reason"


def hold_events(trade: TradeRecord, events: Iterable[PortfolioEvent]) -> list[PortfolioEvent]:
    """Split/dividend events of `trade.sid` booked while it was held.

    Window is `(entry_session, exit_session]`: corporate actions apply before fills on a
    session, so an action on the entry session never touches the new position while one on
    the exit session does.
    """
    sids = {trade.sid, trade.renamed_from} - {None}
    out = [
        e
        for e in events
        if e.sid in sids
        and e.event in CORP_EVENTS
        and trade.entry_session < e.session <= trade.exit_session
    ]
    return sorted(out, key=lambda e: (e.session, CORP_EVENTS.index(e.event)))


# --------------------------------------------------------------------------- formatting


def _csv_cell(v: object) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, dt.date):
        return v.isoformat()
    return str(v)


def fmt(v: object, dp: int = 4) -> str:
    """Markdown cell: floats to `dp` decimals, None as an em dash, `|` escaped."""
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{dp}f}"
    if isinstance(v, dt.date):
        return v.isoformat()
    return str(v).replace("|", "\\|")


def uses_extras(trades: Iterable[TradeRecord]) -> bool:
    """True iff some trade has an exits-and-sizing exit/sizing kind or the D-050 flag."""
    return any(
        t.exit_levels_kind is not None or t.size_kind is not None or t.rename_basis_mismatch
        for t in trades
    )


def uses_shorts(trades: Iterable[TradeRecord]) -> bool:
    """True iff some trade is a short (M2 §9.4)."""
    return any(t.side == "short" for t in trades)


def uses_resizes(trades: Iterable[TradeRecord]) -> bool:
    """True iff some trade tracks resizes (M7 §5.3: `max_shares` is set)."""
    return any(t.max_shares is not None for t in trades)


def trade_columns(trades: Sequence[TradeRecord]) -> tuple[str, ...]:
    """`TRADE_COLUMNS`, plus `EXTRA_COLUMNS` when `uses_extras(trades)`, plus `SHORT_COLUMNS`
    when `uses_shorts(trades)`, plus `RESIZE_COLUMNS` when `uses_resizes(trades)` (long-only
    M2 runs keep byte-identical `trades.csv`)."""
    cols = TRADE_COLUMNS + EXTRA_COLUMNS if uses_extras(trades) else TRADE_COLUMNS
    cols = cols + SHORT_COLUMNS if uses_shorts(trades) else cols
    return cols + RESIZE_COLUMNS if uses_resizes(trades) else cols


def trade_row(trade: TradeRecord, columns: Sequence[str] = TRADE_COLUMNS) -> list[object]:
    return [getattr(trade, c) for c in columns]


def trades_csv_bytes(trades: Sequence[TradeRecord]) -> bytes:
    """Canonical `trades.csv` bytes (header + one row per trade, input order)."""
    cols = trade_columns(trades)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for t in trades:
        w.writerow([_csv_cell(v) for v in trade_row(t, cols)])
    return buf.getvalue().encode("utf-8")


# --------------------------------------------------------------------------- markdown


def _x(level: float | None, ratio: float) -> float | None:
    return None if level is None else level * ratio


def _check_card(
    t: TradeRecord, events: Sequence[PortfolioEvent], roots: Sequence[Path]
) -> list[str]:
    # Prefer the bar's recorded src: with several roots/vintages (D-027) the session date alone
    # can resolve to a different file than the one the engine read.
    signal_src = t.signal_src or day_src(t.signal_session)
    exit_bar_day = src_session(t.exit_src) or t.exit_session
    entry_slip = t.shares_entry * (t.entry_fill - t.entry_open_raw)
    exit_slip = t.shares_exit * (t.exit_ref_raw - t.exit_fill)
    total_costs = entry_slip + t.entry_commission + exit_slip + t.exit_commission_and_fees
    corp = hold_events(t, events)
    lines = [
        f"### Trade {t.trade_id} — `{t.sid}`",
        "",
        f"- **Tickers:** `{t.ticker_entry}` as of {fmt(t.entry_session)} (entry file); "
        f"`{t.ticker_exit}` as of {fmt(exit_bar_day)} (exit file)",
        f"- **Signal** {fmt(t.signal_session)}: close {fmt(t.signal_close_raw)}, "
        f"sma20 raw-equiv {fmt(t.signal_sma20_raw_equiv)} — check `close` (entry ticker) in "
        f"`{signal_src}`",
        f"  `{grep_hint(signal_src, t.ticker_entry, roots)}`",
        f"- **Entry** {fmt(t.entry_session)}: raw open {fmt(t.entry_open_raw)} → fill "
        f"{fmt(t.entry_fill)} × {t.shares_entry} sh; cost {fmt(t.entry_cost_bps)} bps "
        f"(${fmt(entry_slip)}) + commission ${fmt(t.entry_commission)} — check `open` in "
        f"`{t.entry_src}`",
        f"  `{grep_hint(t.entry_src, t.ticker_entry, roots)}`",
        f"- **Levels** (raw basis of exit session): stop {fmt(t.stop_level_raw)}, "
        f"target {fmt(t.target_level_raw)}"
        + (
            f" (entry basis ×{fmt(t.split_ratio_during_hold)}: stop {fmt(_x(t.stop_level_raw, r))}"
            f", target {fmt(_x(t.target_level_raw, r))})"
            if (r := t.split_ratio_during_hold) != 1.0
            else ""
        ),
        f"- **Exit** `{t.exit_reason}` on {fmt(t.exit_session)}"
        + (f" (signalled at close {fmt(t.exit_signal_session)})" if t.exit_signal_session else "")
        + f": ref {fmt(t.exit_ref_raw)} → fill {fmt(t.exit_fill)} × {fmt(t.shares_exit)} sh; "
        f"cost {fmt(t.exit_cost_bps)} bps (${fmt(exit_slip)}) + commission & fees "
        f"${fmt(t.exit_commission_and_fees)}",
        f"  basis: {exit_basis(t.exit_reason)} — `{t.exit_src}`",
        *(
            [
                f"  last raw close {fmt(t.last_raw_close)} on {fmt(t.last_raw_close_date)}"
                + (f", haircut {fmt(t.haircut)}" if t.haircut is not None else "")
                + (f"; {t.split_basis_note}" if t.split_basis_note else "")
            ]
            if t.last_raw_close is not None
            else []
        ),
        *([f"  renamed: entered as `{t.renamed_from}`"] if t.renamed_from else []),
        *(
            [
                "  D-050: successor's first open not within ±20 % of the last close — closed "
                "via the stale rule instead of a rename continuation"
            ]
            if t.rename_basis_mismatch
            else []
        ),
        *(
            [
                f"  exit legs: {t.exit_levels_kind or '—'}; trailing level "
                f"{fmt(t.trail_level_raw)}; sizing {t.size_kind or '—'}"
            ]
            if t.exit_levels_kind is not None or t.size_kind is not None
            else []
        ),
        f"  `{grep_hint(t.exit_src, t.ticker_exit, roots)}`",
        f"- **Costs total:** ${fmt(total_costs)}",
        f"- **During hold** ({t.holding_sessions} sessions): split ratio "
        f"{fmt(t.split_ratio_during_hold)}, dividends ${fmt(t.dividends_cash)}",
        *(
            [
                f"  SHORT: sold at entry (sell costs), covered at exit (buy costs); borrow "
                f"{fmt(t.borrow_rate)} /yr (assumption) → fees ${fmt(t.borrow_fee_cash)}; "
                f"dividends paid by the short"
            ]
            if t.side == "short"
            else []
        ),
    ]
    lines += [f"  - {fmt(e.session)} {e.event} `{e.ticker}`: {e.detail}" for e in corp]
    lines.append(
        f"- **P&L:** gross ${fmt(t.gross_pnl)}, net ${fmt(t.net_pnl)} ({fmt(t.net_return_pct)} %)"
    )
    if t.identity_uncertain:
        lines.append("- **Warning:** identity_uncertain — sid mapping may be wrong")
    lines.append("")
    return lines


def trades_markdown(
    trades: Sequence[TradeRecord],
    events: Sequence[PortfolioEvent] = (),
    roots: Sequence[Path] = (),
    limit: int = MD_ROW_LIMIT,
) -> str:
    """`trades.md`: the first `limit` trades as a §12 table (floats to 4 dp) followed by one
    check card per trade (tickers as of dates, raw files + grep commands, cost breakdown,
    exit basis, split/dividend events during the hold)."""
    shown = list(trades[:limit])
    cols = trade_columns(trades)
    out = ["# Trades", ""]
    if not trades:
        return "\n".join([*out, "No trades.", ""])
    if len(trades) > limit:
        out += [f"Showing the first {limit} of {len(trades)} trades; all are in `trades.csv`.", ""]
    out += [
        f"All prices are raw (as traded in the day flat files). Raw file columns: `{RAW_HEADER}`.",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    out += ["| " + " | ".join(fmt(v) for v in trade_row(t, cols)) + " |" for t in shown]
    out += ["", "## Check sheet", ""]
    for t in shown:
        out += _check_card(t, events, roots)
    return "\n".join(out)


# --------------------------------------------------------------------------- writers


def write_trades(
    run_dir: Path,
    trades: Sequence[TradeRecord],
    settings: Settings,
    events: Sequence[PortfolioEvent] = (),
    roots: Sequence[Path] | None = None,
) -> tuple[Path, Path]:
    """Write `trades.csv` and `trades.md` into `run_dir`. `roots` default: `data/flatfiles`,
    then the raw root (used only to resolve absolute paths in the grep hints)."""
    if roots is None:
        from trdl.data.calendar import default_roots

        roots = default_roots(settings)
    csv_path = atomic_write_bytes(run_dir / "trades.csv", trades_csv_bytes(trades), settings)
    md = trades_markdown(trades, events, roots).encode("utf-8")
    md_path = atomic_write_bytes(run_dir / "trades.md", md, settings)
    return csv_path, md_path
