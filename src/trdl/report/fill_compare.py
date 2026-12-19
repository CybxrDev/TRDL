"""Daily vs minute fill-model comparison report (M5 spec §7).

Input: the closed trades and metrics of two runs of the same rule on the same period, one with
`fill_model=daily` and one with `fill_model=minute`. Output: `fill_compare.json` and
`fill_compare.md` with

- per matched trade, the entry fill difference in bps, signed so that **positive = minute
  worse** for the order side (buy: paid more; short sell: received less), by liquidity tier
  (cost tier of `mdv20_usd` at the signal session, the tier the engine used for the entry);
- stop/target outcome changes (daily said stop but minutes say target first, and vice versa;
  every other exit-category transition counted too);
- minute fallback counts by reason; net return / net P&L difference;
- the **investigate** flag: minute mode should rarely beat daily, except where daily's
  stop-first rule resolved a bar that touched both stop and target (a *same-bar resolution*:
  daily `stop`, minute `target`, same exit session). If the minute run's total net P&L beats
  daily by more than the P&L those same-bar resolutions explain, the report says
  "investigate" (too good ⇒ assume a bug).

Trades are matched on `(sid, signal_session, side)`. Paths can diverge (a participation-capped
or minute-skipped entry frees cash, …); unmatched trades are counted, and the P&L totals
include them. Pure functions over trade records; no data access except `signal_tiers`.
"""

from __future__ import annotations

import datetime as dt
import json
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from trdl.config import EngineConfig, Settings
from trdl.engine import costs
from trdl.engine.portfolio import TradeRecord

STOP_LIKE = frozenset({"stop", "stop_gap", "trailing", "trailing_gap"})
TARGET_LIKE = frozenset({"target", "target_gap"})
REPORT_JSON = "fill_compare.json"
REPORT_MD = "fill_compare.md"
TOL_FRACTION = 1e-6
"""Investigate tolerance: P&L improvements up to `TOL_FRACTION · initial_cash` beyond the
explained same-bar resolutions are rounding, not a finding."""

Key = tuple[str, dt.date, int]


def exit_category(reason: str) -> str:
    """`stop` (stop/trailing incl. gaps), `target` (incl. gap), else the reason itself."""
    if reason in STOP_LIKE:
        return "stop"
    if reason in TARGET_LIKE:
        return "target"
    return reason


def trade_key(t: TradeRecord) -> Key:
    return (t.sid, t.signal_session, 1 if t.shares_entry >= 0 else -1)


def entry_diff_bps(daily: TradeRecord, minute: TradeRecord) -> float:
    """Entry fill difference in bps, positive = minute worse for the order side."""
    side = 1 if daily.shares_entry >= 0 else -1
    return side * (minute.entry_fill / daily.entry_fill - 1.0) * 1e4


def _dist(xs: Sequence[float]) -> dict[str, Any]:
    if not xs:
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None}
    s = sorted(xs)

    def q(p: float) -> float:
        return s[min(len(s) - 1, max(0, round(p * (len(s) - 1))))]

    return {"n": len(s), "mean": statistics.fmean(s), "median": statistics.median(s),
            "p10": q(0.10), "p90": q(0.90)}  # fmt: skip


def compare(
    daily: Sequence[TradeRecord],
    minute: Sequence[TradeRecord],
    daily_metrics: Mapping[str, Any],
    minute_metrics: Mapping[str, Any],
    cfg: EngineConfig,
    tier_of: Callable[[TradeRecord], str] | None = None,
) -> dict[str, Any]:
    """The §7 comparison as a JSON-ready dict (deterministic key order)."""
    d_by = {trade_key(t): t for t in daily}
    m_by = {trade_key(t): t for t in minute}
    keys = sorted(set(d_by) & set(m_by))
    by_tier: dict[str, list[float]] = {}
    transitions: Counter[str] = Counter()
    same_bar: list[dict[str, Any]] = []
    explained = 0.0
    for k in keys:
        d, m = d_by[k], m_by[k]
        tier = tier_of(d) if tier_of is not None else "all"
        by_tier.setdefault(tier, []).append(entry_diff_bps(d, m))
        dc, mc = exit_category(d.exit_reason), exit_category(m.exit_reason)
        if dc != mc:
            transitions[f"{dc}->{mc}"] += 1
        if dc == "stop" and mc == "target" and d.exit_session == m.exit_session:
            gain = m.net_pnl - d.net_pnl
            explained += gain
            same_bar.append({"sid": d.sid, "exit_session": d.exit_session.isoformat(),
                             "pnl_gain": gain})  # fmt: skip
    d_net = sum(t.net_pnl for t in daily)
    m_net = sum(t.net_pnl for t in minute)
    improvement = m_net - d_net
    tol = TOL_FRACTION * cfg.initial_cash
    investigate = improvement > max(explained, 0.0) + tol
    fb = dict(sorted((minute_metrics.get("fill_model") or {}).get("minute_fallback", {}).items()))
    return {
        "trades": {
            "daily": len(daily),
            "minute": len(minute),
            "matched": len(keys),
            "daily_only": len(set(d_by) - set(m_by)),
            "minute_only": len(set(m_by) - set(d_by)),
        },
        "entry_diff_bps_by_tier": {t: _dist(v) for t, v in sorted(by_tier.items())},
        "entry_diff_bps_all": _dist([x for v in by_tier.values() for x in v]),
        "outcome_changes": dict(sorted(transitions.items())),
        "daily_stop_minute_target": transitions.get("stop->target", 0),
        "daily_target_minute_stop": transitions.get("target->stop", 0),
        "same_bar_resolutions": {"count": len(same_bar), "pnl_gain": explained},
        "minute_fallback": fb,
        "net_pnl": {"daily": d_net, "minute": m_net, "difference": improvement},
        "total_return": {
            "daily": daily_metrics.get("total_return"),
            "minute": minute_metrics.get("total_return"),
            "difference": _sub(
                minute_metrics.get("total_return"), daily_metrics.get("total_return")
            ),  # fmt: skip
        },
        "investigate": investigate,
        "investigate_rule": (
            "minute net P&L − daily net P&L > max(same-bar resolution gain, 0) + "
            f"{TOL_FRACTION:g}·initial_cash"
        ),
    }


def _sub(a: object, b: object) -> float | None:
    if isinstance(a, int | float) and isinstance(b, int | float):
        return float(a) - float(b)
    return None


def _f(x: object, nd: int = 2) -> str:
    return "n/a" if not isinstance(x, int | float) else f"{x:.{nd}f}"


def render_md(rep: Mapping[str, Any], header: Mapping[str, str]) -> str:
    """Markdown rendering of `compare`'s dict; `header` = run ids, period, rule, …"""
    lines = ["# Fill-model comparison: daily vs minute (M5 §7)", ""]
    lines += [f"- {k}: {v}" for k, v in header.items()]
    flag = "**INVESTIGATE**" if rep["investigate"] else "ok"
    lines += [f"- verdict: {flag} ({rep['investigate_rule']})", "", "## Trades", ""]
    lines += [f"- {k}: {v}" for k, v in rep["trades"].items()]
    lines += ["", "## Entry fill difference (bps, positive = minute worse)", "",
              "| tier | n | mean | median | p10 | p90 |", "|---|---|---|---|---|---|"]  # fmt: skip
    rows = [*rep["entry_diff_bps_by_tier"].items(), ("all", rep["entry_diff_bps_all"])]
    for tier, s in rows:
        lines.append(f"| {tier} | {s['n']} | {_f(s['mean'])} | {_f(s['median'])} | "
                     f"{_f(s['p10'])} | {_f(s['p90'])} |")  # fmt: skip
    lines += ["", "## Stop/target outcome changes (matched trades)", ""]
    lines.append(f"- daily stop, minute target first: {rep['daily_stop_minute_target']}")
    lines.append(f"- daily target, minute stop: {rep['daily_target_minute_stop']}")
    sb = rep["same_bar_resolutions"]
    lines.append(f"- same-bar resolutions (daily stop → minute target, same session): "
                 f"{sb['count']}, P&L gain {_f(sb['pnl_gain'])}")  # fmt: skip
    for k, v in rep["outcome_changes"].items():
        lines.append(f"- {k}: {v}")
    lines += ["", "## Minute fallbacks by reason", ""]
    lines += [f"- {k}: {v}" for k, v in rep["minute_fallback"].items()] or ["- none"]
    n, r = rep["net_pnl"], rep["total_return"]
    lines += ["", "## Net result", "",
              f"- net P&L: daily {_f(n['daily'])}, minute {_f(n['minute'])}, "
              f"difference {_f(n['difference'])}",
              f"- total return: daily {_f(r['daily'], 4)}, minute {_f(r['minute'], 4)}, "
              f"difference {_f(r['difference'], 4)}", ""]  # fmt: skip
    return "\n".join(lines)


def write_report(
    out_dir: Path, rep: Mapping[str, Any], header: Mapping[str, str], settings: Settings
) -> tuple[Path, Path]:
    """Write `fill_compare.json` + `fill_compare.md` atomically under `out_dir`."""
    from trdl.data.paths import atomic_write_bytes

    js = json.dumps({"header": dict(header), **rep}, indent=2, sort_keys=False) + "\n"
    pj, pm = out_dir / REPORT_JSON, out_dir / REPORT_MD
    atomic_write_bytes(pj, js.encode("utf-8"), settings)
    atomic_write_bytes(pm, render_md(rep, header).encode("utf-8"), settings)
    return pj, pm


def signal_tiers(
    chunks: Iterable[Any], trades: Iterable[TradeRecord], cfg: EngineConfig
) -> dict[tuple[str, dt.date], str]:
    """`{(sid, signal_session): cost tier}` from `mdv20_usd` at the signal session (the value
    the engine priced the entry with). `chunks` = the store's year chunks of the period."""
    import polars as pl

    want = {(t.sid, t.signal_session) for t in trades}
    out: dict[tuple[str, dt.date], str] = {}
    if not want:
        return out
    sids = sorted({s for s, _ in want})
    for chunk in chunks:
        f = chunk.features().filter(pl.col("sid").is_in(sids)).select("sid", "session", "mdv20_usd")
        for s, d, mdv in f.iter_rows():
            if (s, d) in want:
                out[(s, d)] = costs.tier_for(mdv, cfg).name
        del chunk
    return out


__all__ = [
    "compare",
    "entry_diff_bps",
    "exit_category",
    "render_md",
    "signal_tiers",
    "trade_key",
    "write_report",
]
