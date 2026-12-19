"""Minute-mode CLI glue (M5 spec §6.4, §7).

- `minute_mode(settings, store)` builds the engine's `MinuteMode` over the per-day cache
  (`MinuteCache` + `MinuteSource`) with the D-059 cap rule: when free disk is below
  `LOW_DISK_GIB` (25 GiB) the cache cap is at most `LOW_DISK_CAP_GIB` (4 GiB). The 20 GiB floor
  (`min_free_gib`) is enforced by the cache itself.
- `compare_fills(strategy, period, cfg, …)` runs the rule twice on the same period — daily
  (`run_kind=backtest`, the trial) then minute (`run_kind=variant`, so the pair counts as one
  trial) — and writes the §7 report under `data/reports/fill_compare/<daily>_<minute>/`.

Invariants: read-only on the minute sources (the cache writes only under `data_dir`); no secret
is printed (only run ids, paths, counts and timings).
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trdl.config import EngineConfig, Settings
from trdl.data.paths import DataPaths
from trdl.data.store import Store
from trdl.engine.minute_mode import MinuteMode
from trdl.minute.cache import GIB, MinuteCache, MinuteSource

LOW_DISK_GIB = 25.0
LOW_DISK_CAP_GIB = 4.0
"""D-059: minute cache cap lowered to 4 GiB while free disk < 25 GiB."""

FreeBytes = Callable[[Path], int]


def cache_cap_bytes(settings: Settings, free_bytes: FreeBytes | None = None) -> int:
    """`minute_cache_gib`, capped at 4 GiB while free disk is below 25 GiB (D-059)."""
    root = settings.data_dir if settings.data_dir.exists() else settings.project_root
    free = (free_bytes or (lambda p: shutil.disk_usage(p).free))(root)
    gib = settings.minute_cache_gib
    if free < LOW_DISK_GIB * GIB:
        gib = min(gib, LOW_DISK_CAP_GIB)
    return int(gib * GIB)


def minute_mode(
    settings: Settings, store: Store, free_bytes: FreeBytes | None = None
) -> MinuteMode:
    cache = MinuteCache(
        settings, cap_bytes=cache_cap_bytes(settings, free_bytes), free_bytes=free_bytes
    )
    return MinuteMode(MinuteSource(cache), store.ticker_map())


@dataclass(frozen=True)
class CompareResult:
    daily: Any  # engine RunResult
    minute: Any
    report: dict[str, Any]
    out_dir: Path
    timings: dict[str, float | int]


def report_dir(settings: Settings, daily_id: str, minute_id: str) -> Path:
    return (
        DataPaths.from_settings(settings).data_dir
        / "reports"
        / "fill_compare"
        / (f"{daily_id}_{minute_id}")
    )


def compare_fills(
    strategy: Any,
    period: Any,
    cfg: EngineConfig,
    settings: Settings,
    *,
    family: str | None = None,
    store: Store | None = None,
    after: Callable[[Any], None] | None = None,
    free_bytes: FreeBytes | None = None,
    **run_kw: Any,
) -> CompareResult:
    """Daily run (trial) + minute run (`variant`) + §7 report. `after(result)` runs for each
    run dir (e.g. to keep the rule source). Holdout/period/store errors propagate."""
    from trdl.engine.engine import run_backtest
    from trdl.report.fill_compare import compare, signal_tiers, write_report
    from trdl.strategies.base import strategy_hash

    store = store or Store(settings)
    t0 = time.perf_counter()
    daily = run_backtest(strategy, period, cfg, settings, family=family, store=store, **run_kw)
    t1 = time.perf_counter()
    if after is not None:
        after(daily)
    mm = minute_mode(settings, store, free_bytes)
    t2 = time.perf_counter()
    minute = run_backtest(strategy, period, cfg, settings, family=family, store=store,
                          run_kind="variant", minute=mm, **run_kw)  # fmt: skip
    t3 = time.perf_counter()
    if after is not None:
        after(minute)
    trades = daily.state.trades
    start, end = daily.run.start_date, daily.run.end_date
    shash = strategy_hash(strategy, cfg)
    warm = max(strategy.warmup_sessions, cfg.warmup_sessions)
    chunks = store.iter_chunks(start, end, warm, None, shash, min_factor=cfg.dividend_min_factor)
    tiers = signal_tiers(chunks, trades, cfg)
    rep = compare(trades, minute.state.trades, daily.metrics, minute.metrics, cfg,
                  tier_of=lambda t: tiers.get((t.sid, t.signal_session), "unknown"))  # fmt: skip
    status = mm.source.cache.status() if hasattr(mm.source, "cache") else None  # type: ignore[attr-defined]
    timings: dict[str, float | int] = {
        "daily_seconds": round(t1 - t0, 3),
        "minute_seconds": round(t3 - t2, 3),
        "minute_sessions_requested": len(mm.calls),
        "minute_sessions_read": len({d for d, _ in mm.source.read_log}),
    }
    if status is not None:
        timings["cache_gib"] = round(status.bytes / GIB, 3)
        timings["cache_sessions"] = status.sessions
    rep["timings"] = timings
    header = {
        "rule": str(getattr(strategy, "display_name", strategy.name)),
        "period": f"{daily.run.period_name} {start}..{end}",
        "daily_run_id": daily.run.run_id,
        "minute_run_id (variant)": minute.run.run_id,
        "daily_results_hash": daily.results_hash,
        "minute_results_hash": minute.results_hash,
        "minute_source_hash": mm.source_hash(),
        "costs": "on" if cfg.costs_enabled else "DISABLED",
    }
    out = report_dir(settings, daily.run.run_id, minute.run.run_id)
    write_report(out, rep, header, settings)
    return CompareResult(daily, minute, rep, out, timings)


__all__ = ["CompareResult", "cache_cap_bytes", "compare_fills", "minute_mode", "report_dir"]
