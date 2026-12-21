"""Trial history page + global header bar (M6 spec §4 header, §4.8).

Routes: ``GET /trials`` (run-log history, paged, filterable) and ``POST /api/runs/verify``
(queues a ``runs_verify`` job; form posts are redirected to the job page).

Invariants:
- The run log is read with `runlog_ro` (DuckDB ``read_only=True`` per request, 3 retries,
  then "run log busy"); nothing here writes it. Verification runs in the worker as a job.
- The hurdle uses the GLOBAL trial count `N_raw` (D-023) from `eval.trials.trial_status`,
  the same function `trdl trials status` uses; family counts are informational only.
- DSR hurdle = the annualised Sharpe at which DSR = 0.95 for `N_raw` trials and the median
  track length (calendar sessions) of the counted trials' runs (`sharpe_hurdle_for_dsr`).
  `V[SR]` is floored at 1/T of R, as in the CLI.
- Derived values are cached per run-log / calendar / manifest file version, so pages do not
  re-read `equity.csv` files on every request.
- The header never breaks a page: any failure renders as "unavailable".
"""

from __future__ import annotations

import bisect
import datetime as dt
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from trdl.config import Settings
from trdl.dashboard.runlog_ro import Reader, RunLogBusy, Snapshot
from trdl.data.paths import DataPaths
from trdl.eval.trials import (
    ANN,
    DSR_TARGET,
    count_raw,
    counted_trials,
    external_hashes,
    sharpe_daily_of,
    sharpe_hurdle_for_dsr,
    trial_status,
)
from trdl.safeguards.periods import PeriodError, effective_periods, holdout_lock_start
from trdl.safeguards.runlog import RunRecord

router = APIRouter()

PAGE_SIZE = 50
VERIFY_SCAN = 200  # newest job records scanned for the last verify result


# --------------------------------------------------------------------------- shared helpers


def settings_of(request: Request) -> Settings:
    return request.app.state.settings


def reader(request: Request) -> Reader:
    """The app's cached read-only run-log reader (created on first use)."""
    state = request.app.state
    r = getattr(state, "runlog_reader", None)
    if r is None:
        r = Reader(DataPaths.from_settings(state.settings).runlog)
        state.runlog_reader = r
    return r


def _mtime(path: Any) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except (FileNotFoundError, OSError):
        return None


def calendar_sessions(request: Request) -> tuple[dt.date, ...]:
    """Sorted calendar sessions (empty when the calendar is not built)."""
    import polars as pl

    path = DataPaths.from_settings(settings_of(request)).calendar
    key = _mtime(path)
    if key is None:
        return ()

    def load() -> tuple[dt.date, ...]:
        s = pl.read_parquet(path, columns=["session"]).get_column("session").sort()
        return tuple(s.to_list())

    return reader(request).memo("calendar", key, load)


def n_sessions(cal: Sequence[dt.date], start: dt.date, end: dt.date) -> int:
    return max(0, bisect.bisect_right(cal, end) - bisect.bisect_left(cal, start))


def research_bounds(request: Request) -> tuple[dt.date, dt.date, dt.date]:
    """`(R start, R end, holdout lock start)` from the effective periods."""
    periods, _ = effective_periods(environ=request.app.state.environ)
    r_end = periods["val"][1]
    assert r_end is not None
    return periods["dev"][0], r_end, holdout_lock_start(periods)


def results_mounted(request: Request) -> bool:
    return "results" in getattr(request.app.state, "views", [])


def sharpe_ann(r: RunRecord) -> float | None:
    try:
        s = sharpe_daily_of(r.metrics_json)
    except ValueError:
        return None
    return None if s is None else s * math.sqrt(ANN)


# --------------------------------------------------------------------------- trial summary


@dataclass(frozen=True)
class Summary:
    """Everything the header and the trials page show about the trial registry."""

    ok: bool
    message: str = ""  # why not ok ("run log busy", "calendar not built", ...)
    n_raw: int = 0
    by_family: dict[str, int] = field(default_factory=dict)
    t_r: int = 0
    t_track: int = 0
    var_sr: float = 0.0
    var_floored: bool = True
    n_sharpe_missing: int = 0
    n_eff: float | None = None
    n_eff_used: int = 0
    n_eff_excluded: int = 0
    n_equity_missing: int = 0
    sr0_ann: float = 0.0
    hurdle_ann: float | None = None
    r_start: dt.date | None = None
    r_end: dt.date | None = None


def _compute(request: Request, snap: Snapshot, cal: tuple[dt.date, ...]) -> Summary:
    r_start, r_end, _ = research_bounds(request)
    trials = counted_trials(snap.runs)
    runs_dir = DataPaths.from_settings(settings_of(request)).runs
    external = external_hashes(runs_dir)
    base = {"n_raw": count_raw(trials, external), "r_start": r_start, "r_end": r_end}
    if not cal:
        return Summary(False, "calendar not built (run `trdl build all`)", **base)
    t_r = n_sessions(cal, r_start, r_end)
    if t_r < 2:
        return Summary(False, f"R has {t_r} calendar sessions", **base)
    st = trial_status(snap.runs, runs_dir, r_start, r_end, t_r, external)
    by_id = {r.run_id: r for r in snap.runs}
    lengths = [
        n_sessions(cal, r.start_date, r.end_date)
        for t in trials
        if (r := by_id.get(t.run_id)) is not None and r.start_date and r.end_date
    ]
    lengths = [n for n in lengths if n >= 2]
    t_track = int(statistics.median(lengths)) if lengths else t_r
    try:
        hurdle = sharpe_hurdle_for_dsr(max(st.n_raw, 1), st.var_sr, t_track) * math.sqrt(ANN)
    except ValueError:
        hurdle = None
    return Summary(
        True,
        "",
        n_raw=st.n_raw,
        by_family=st.by_family,
        t_r=t_r,
        t_track=t_track,
        var_sr=st.var_sr,
        var_floored=st.var_floored,
        n_sharpe_missing=st.n_sharpe_missing,
        n_eff=st.n_eff.value,
        n_eff_used=st.n_eff.n_used,
        n_eff_excluded=st.n_eff.n_excluded,
        n_equity_missing=st.n_equity_missing,
        sr0_ann=st.sr0_ann,
        hurdle_ann=hurdle,
        r_start=r_start,
        r_end=r_end,
    )


def summary(request: Request) -> Summary:
    """Cached trial summary; `ok=False` with a message when it cannot be computed."""
    try:
        snap = reader(request).snapshot()
    except RunLogBusy:
        return Summary(False, "run log busy")
    try:
        cal = calendar_sessions(request)
        environ = request.app.state.environ
        periods = repr(effective_periods(environ=environ))
        key = (snap.key, len(cal), cal[-1] if cal else None, periods)
        return reader(request).memo("summary", key, lambda: _compute(request, snap, cal))
    except PeriodError as e:
        return Summary(False, f"period configuration invalid ({type(e).__name__})")


# --------------------------------------------------------------------------- header


def last_verify(request: Request) -> dict[str, Any] | None:
    """Newest finished `runs_verify` job: `{ok, finished_utc, job_id, status}` or None."""
    for rec in request.app.state.jobs.list(VERIFY_SCAN):
        if rec.get("kind") != "runs_verify" or rec.get("status") not in ("done", "failed"):
            continue
        res = rec.get("result") or {}
        ok = rec.get("status") == "done" and bool(res.get("ok"))
        return {
            "ok": ok,
            "finished_utc": (rec.get("finished_utc") or "")[:16].replace("T", " "),
            "job_id": rec["job_id"],
            "status": rec.get("status"),
            "deep": (rec.get("params") or {}).get("deep") == "true",
        }
    return None


def snapshot_short(request: Request) -> str | None:
    from trdl.data.store import StoreError, snapshot_hash

    paths = DataPaths.from_settings(settings_of(request))
    key = _mtime(paths.manifest)
    if key is None:
        return None

    def load() -> str | None:
        try:
            return snapshot_hash(paths)[:12]
        except (StoreError, ValueError, KeyError, OSError):
            return None

    return reader(request).memo("snapshot", key, load)


def header_context(request: Request) -> dict[str, Any]:
    """Values for `_header.html`. Never raises."""
    out: dict[str, Any] = {"available": True}
    try:
        out["summary"] = summary(request)
    except Exception as e:  # noqa: BLE001 - the header must not break pages
        out["summary"] = Summary(False, f"unavailable ({type(e).__name__})")
    try:
        out["verify"] = last_verify(request)
    except Exception:  # noqa: BLE001
        out["verify"] = None
    try:
        out["snapshot"] = snapshot_short(request)
    except Exception:  # noqa: BLE001
        out["snapshot"] = None
    try:
        out["lock_start"] = research_bounds(request)[2].isoformat()
    except Exception:  # noqa: BLE001
        out["lock_start"] = None
    try:
        out["unlocks"] = len(reader(request).snapshot().unlocks)
    except Exception:  # noqa: BLE001
        out["unlocks"] = None
    return out


def install(app: FastAPI) -> None:
    """Called by `app._mount_views`: every rendered page gets the header context."""
    app.state.header_context = header_context


# --------------------------------------------------------------------------- history page

FILTERS = ("kind", "family", "counted", "status", "period")


def _filtered(runs: Sequence[RunRecord], q: dict[str, str]) -> list[RunRecord]:
    out = []
    for r in runs:
        if q["kind"] and r.run_kind != q["kind"]:
            continue
        if q["family"] and r.research_family != q["family"]:
            continue
        if q["counted"] == "yes" and not r.counts_as_trial:
            continue
        if q["counted"] == "no" and r.counts_as_trial:
            continue
        if q["status"] and r.status != q["status"]:
            continue
        if q["period"] and r.period_name != q["period"]:
            continue
        out.append(r)
    return out


def _row(r: RunRecord, runs_dir: Any, verdicts: dict[str, str]) -> dict[str, Any]:
    has_trades = r.status == "ok" and (runs_dir / r.run_id / "trades.csv").is_file()
    return {
        "seq": r.seq,
        "run_id": r.run_id,
        "time": r.finished_at_utc.strftime("%Y-%m-%d %H:%M") if r.finished_at_utc else "",
        "kind": r.run_kind or "",
        "counted": bool(r.counts_as_trial),
        "family": r.research_family,
        "name": r.strategy_name,
        "strategy_hash": r.strategy_hash or "",
        "rule_hash": r.rule_body_hash or "",
        "period": r.period_name,
        "dates": (f"{r.start_date}..{r.end_date}" if r.start_date and r.end_date else ""),
        "sharpe": sharpe_ann(r),
        "n_trades": r.n_trades,
        "status": r.status,
        "trial_number": r.trial_number,
        "eval_id": r.eval_id,
        "verdict": verdicts.get(r.eval_id or ""),
        "has_trades": has_trades,
        "error": (r.error or "")[:200],
    }


def _page_number(raw: str | None) -> int:
    try:
        return max(1, int(raw or 1))
    except ValueError:
        raise HTTPException(422, "page must be an integer") from None


@router.get("/trials", response_class=HTMLResponse)
async def trials_page(request: Request) -> HTMLResponse:
    qp = request.query_params
    q = {k: (qp.get(k) or "").strip()[:64] for k in FILTERS}
    page = _page_number(qp.get("page"))
    busy = False
    try:
        snap = reader(request).snapshot()
    except RunLogBusy:
        snap, busy = Snapshot((), (), (), None), True
    s = summary(request)
    runs = list(reversed(snap.runs))  # newest first
    rows = _filtered(runs, q)
    pages = max(1, math.ceil(len(rows) / PAGE_SIZE))
    page = min(page, pages)
    runs_dir = DataPaths.from_settings(settings_of(request)).runs
    verdicts = {e.eval_id: e.verdict for e in snap.evals}
    shown = [_row(r, runs_dir, verdicts) for r in rows[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]]
    options = {
        "kind": sorted({r.run_kind for r in snap.runs if r.run_kind}),
        "family": sorted({r.research_family for r in snap.runs}),
        "status": sorted({r.status for r in snap.runs}),
        "period": sorted({r.period_name for r in snap.runs}),
    }
    base_q = {k: v for k, v in q.items() if v}
    from trdl.dashboard.app import render

    return render(
        request,
        "trials.html",
        {
            "busy": busy,
            "s": s,
            "dsr_target": DSR_TARGET,
            "rows": shown,
            "total_runs": len(snap.runs),
            "n_rows": len(rows),
            "page": page,
            "pages": pages,
            "q": q,
            "base_q": base_q,
            "options": options,
            "verify": last_verify(request),
            "results": results_mounted(request),
            "evals_count": len(snap.evals),
        },
    )


@router.post("/api/runs/verify")
async def verify_runs(request: Request) -> Response:
    """Queue `runs_verify` (form field / JSON key `deep` = "true" for the deep check)."""
    from trdl.dashboard.jobs import JobError
    from trdl.dashboard.views.jobs import _body

    b = await _body(request)
    deep = str(b.get("deep", "")).lower() in ("true", "on", "1", "yes")
    try:
        rec = request.app.state.jobs.submit("runs_verify", None, "deep=true" if deep else None)
    except JobError as e:
        raise HTTPException(e.status, str(e)) from None
    if "application/json" in request.headers.get("content-type", ""):
        return JSONResponse({"job_id": rec["job_id"], "status": rec["status"]}, status_code=202)
    return RedirectResponse(f"/jobs/{rec['job_id']}", status_code=303)
