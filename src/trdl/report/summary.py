"""Run summary markdown (`summary.md`, §12).

Sections: run + period, hashes, metrics (as passed by the engine), exits by reason,
delisting/stale trades (count + P&L, unknown-class full-loss sensitivity), D-044 suspect
corporate-action trades (metrics with and without them), cost totals derived
from the trade list, universe exclusions, warnings, and how to check a trade by hand against the
raw day files (`zcat … | grep`).

Invariants: pure rendering — output depends only on the arguments (dict keys are sorted, trades
keep input order); floats are rounded to 4 dp here only. Never renders `Settings` secrets: it
receives no `Settings`, only paths.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from pathlib import Path

from trdl.config import Settings
from trdl.data.paths import atomic_write_bytes
from trdl.engine.portfolio import PortfolioEvent, TradeRecord
from trdl.report.trades import RAW_HEADER, fmt, grep_hint, hold_events

HINT_EXAMPLES = 3


def _is_delist(reason: str) -> bool:
    return reason.startswith(("delist_", "stale_"))


def cost_totals(trades: Sequence[TradeRecord]) -> dict[str, float]:
    """Dollar costs summed over trades: price impact of spread+slippage+impact (fill vs raw
    reference) and commissions, entry and exit separately."""
    out = {
        "entry_spread_slip_impact": 0.0,
        "entry_commission": 0.0,
        "exit_spread_slip_impact": 0.0,
        "exit_commission_and_fees": 0.0,
    }
    for t in trades:
        out["entry_spread_slip_impact"] += t.shares_entry * (t.entry_fill - t.entry_open_raw)
        out["entry_commission"] += t.entry_commission
        out["exit_spread_slip_impact"] += t.shares_exit * (t.exit_ref_raw - t.exit_fill)
        out["exit_commission_and_fees"] += t.exit_commission_and_fees
    if any(t.side == "short" for t in trades):  # M2 §9.4; key absent for long-only runs
        out["borrow_fees"] = sum((t.borrow_fee_cash for t in trades), 0.0)
    out["total"] = sum(out.values())
    return out


def exits_by_reason(trades: Sequence[TradeRecord]) -> dict[str, tuple[int, float]]:
    """`{reason: (count, net_pnl sum)}`, sorted by reason."""
    acc: dict[str, tuple[int, float]] = {}
    for t in trades:
        n, p = acc.get(t.exit_reason, (0, 0.0))
        acc[t.exit_reason] = (n + 1, p + t.net_pnl)
    return dict(sorted(acc.items()))


def trade_warnings(
    trades: Sequence[TradeRecord], events: Sequence[PortfolioEvent] = ()
) -> list[str]:
    """Automatic warnings: identity-uncertain trades, split ratio not matching split events,
    −100 % exits."""
    out: list[str] = []
    unc = [t.trade_id for t in trades if t.identity_uncertain]
    if unc:
        out.append(f"{len(unc)} trade(s) on identity_uncertain sids: ids {_ids(unc)}")
    if events:
        bad = []
        for t in trades:
            r = 1.0
            for e in hold_events(t, events):
                if e.event == "split" and e.detail.startswith("ratio="):
                    r *= float(e.detail.removeprefix("ratio="))
            if abs(r - t.split_ratio_during_hold) > 1e-9 * max(1.0, r):
                bad.append(t.trade_id)
        if bad:
            out.append(f"split_ratio_during_hold disagrees with split events: ids {_ids(bad)}")
    zero = [t.trade_id for t in trades if t.exit_ref_raw <= 0]
    if zero:
        out.append(f"{len(zero)} trade(s) exited at price 0 (−100 %): ids {_ids(zero)}")
    return out


def _ids(ids: Sequence[int], cap: int = 20) -> str:
    s = ", ".join(map(str, ids[:cap]))
    return s + (f" … (+{len(ids) - cap})" if len(ids) > cap else "")


def _metric_lines(m: Mapping[str, object], indent: str = "") -> list[str]:
    out = []
    for k in sorted(m):
        v = m[k]
        if isinstance(v, Mapping):
            out.append(f"{indent}- {k}:")
            out += _metric_lines(v, indent + "  ")
        else:
            out.append(f"{indent}- {k}: {fmt(v)}")
    return out


def suspect_lines(trades: Sequence[TradeRecord]) -> list[str]:
    """D-044: trade metrics with and without trades held across a missed-split candidate."""
    sus = [t for t in trades if t.suspect_corporate_action]
    if not sus:
        return ["- none: no trade was held across a missed-split candidate"]

    def line(label: str, ts: Sequence[TradeRecord]) -> str:
        n = len(ts)
        wins = sum(1 for t in ts if t.net_pnl > 0)
        mean = sum(t.net_return_pct for t in ts) / n if n else None
        win = f"{wins / n:.4f}" if n else "n/a"
        return (
            f"- {label}: trades {n}, win_rate {win}, mean_net_return_pct {fmt(mean)}, "
            f"net_pnl {fmt(sum((t.net_pnl for t in ts), 0.0))}"
        )

    ids = ", ".join(str(t.trade_id) for t in sus[:20]) + (" …" if len(sus) > 20 else "")
    return [
        f"- suspect trades: {len(sus)} (trade_id {ids})",
        line("with suspect trades", trades),
        line("without suspect trades", [t for t in trades if not t.suspect_corporate_action]),
    ]


def render_summary(
    *,
    run_id: str,
    strategy_name: str,
    period_name: str,
    start: dt.date,
    end: dt.date,
    hashes: Mapping[str, str],
    metrics: Mapping[str, object],
    trades: Sequence[TradeRecord],
    events: Sequence[PortfolioEvent] = (),
    exclusions: Mapping[str, int] | None = None,
    warnings: Sequence[str] = (),
    roots: Sequence[Path] = (),
    assumptions: Sequence[str] = (),
    general_assumptions: Sequence[str] = (),
) -> str:
    """Render `summary.md`. `hashes` e.g. strategy/data_snapshot/results/code; `metrics` is the
    engine's metrics dict (rendered as-is); `exclusions` e.g. `{"null_type": n,
    "identity_uncertain": n}`; `warnings` are appended to the automatic trade warnings.
    `assumptions` (short runs, M2 §9.4) render as a labelled "Short-side assumptions" section,
    with the borrow fees and dividends paid by the shorts; omitted when empty.
    `general_assumptions` (any run: data notes, execution/cost assumptions) render under a
    plain "Assumptions" heading; omitted when empty."""
    out = [
        f"# Run {run_id}",
        "",
        f"- strategy: `{strategy_name}`",
        f"- period: `{period_name}` {start.isoformat()} → {end.isoformat()}",
        f"- trades: {len(trades)}",
        "",
        "## Hashes",
        "",
    ]
    out += [f"- {k}: `{hashes[k]}`" for k in sorted(hashes)] or ["- (none)"]

    out += ["", "## Metrics", ""]
    out += _metric_lines(metrics) or ["- (none)"]

    out += ["", "## Exits by reason", "", "| reason | count | net_pnl |", "|---|---|---|"]
    out += [f"| {r} | {n} | {fmt(p)} |" for r, (n, p) in exits_by_reason(trades).items()]

    dl = [t for t in trades if _is_delist(t.exit_reason)]
    out += ["", "## Delisting / stale exits", ""]
    out.append(f"- count: {len(dl)}, net_pnl: {fmt(sum((t.net_pnl for t in dl), 0.0))}")
    unk = [t for t in dl if t.delist_class == "unknown"]
    if unk:
        out.append(
            f"- unknown-class sensitivity (full loss): net_pnl "
            f"{fmt(sum(t.net_pnl_unknown_full_loss for t in unk))} vs "
            f"{fmt(sum(t.net_pnl for t in unk))} ({len(unk)} trades)"
        )

    out += ["", "## Suspect corporate actions (D-044)", ""]
    out += suspect_lines(trades)

    out += ["", "## Cost totals (from trade list, $)", ""]
    out += [f"- {k}: {fmt(v)}" for k, v in cost_totals(trades).items()]

    if assumptions:
        sh = [t for t in trades if t.side == "short"]
        out += ["", "## Short-side assumptions (M2 §9.4)", ""]
        out += [f"- {a}" for a in assumptions]
        out.append(
            f"- borrow fees accrued: ${fmt(sum((t.borrow_fee_cash for t in sh), 0.0))}; "
            f"dividends paid: ${fmt(-sum((t.dividends_cash for t in sh), 0.0))} "
            f"({len(sh)} short trades)"
        )

    if general_assumptions:
        out += ["", "## Assumptions", ""]
        out += [f"- {a}" for a in general_assumptions]

    out += ["", "## Universe exclusions", ""]
    out += [f"- {k}: {v}" for k, v in sorted((exclusions or {}).items())] or ["- (none)"]

    all_warn = [*trade_warnings(trades, events), *warnings]
    out += ["", "## Warnings", ""]
    out += [f"- {w}" for w in all_warn] or ["- (none)"]

    out += [
        "",
        "## Checking a trade by hand",
        "",
        "Every price in `trades.csv` is raw. `entry_src` / `exit_src` are day flat files relative "
        "to the raw root; the signal close is in the file of `signal_session`. Print the row:",
        "",
        "```sh",
        "zcat < <raw_root>/<entry_src> | grep '^<ticker_entry>,'   # check `open` = entry_open_raw",
        "zcat < <raw_root>/<exit_src>  | grep '^<ticker_exit>,'    # check exit_ref_raw per reason",
        "```",
        "",
        f"Columns: `{RAW_HEADER}`. Per-trade commands are in `trades.md`. First trades:",
        "",
    ]
    for t in trades[:HINT_EXAMPLES]:
        out += [
            f"- trade {t.trade_id} entry (`open` = {fmt(t.entry_open_raw)}): "
            f"`{grep_hint(t.entry_src, t.ticker_entry, roots)}`",
            f"- trade {t.trade_id} exit `{t.exit_reason}` (ref {fmt(t.exit_ref_raw)}): "
            f"`{grep_hint(t.exit_src, t.ticker_exit, roots)}`",
        ]
    if not trades:
        out.append("- (no trades)")
    out.append("")
    return "\n".join(out)


def write_summary(run_dir: Path, text: str, settings: Settings) -> Path:
    """Write `summary.md` into `run_dir` (atomic; refuses paths under raw_root)."""
    return atomic_write_bytes(run_dir / "summary.md", text.encode("utf-8"), settings)
