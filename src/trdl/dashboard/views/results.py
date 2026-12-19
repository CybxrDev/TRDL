"""Results pages: verdict first (M6 spec §4.5).

Routes: ``GET /evals/{eval_id}`` (full research evaluation), ``GET /evals/{eval_id}/files/{name}``
(the eval's artefacts: report.md/json, csvs, rule text) and ``GET /runs/{run_id}`` (one run).

Invariants:
- No recomputation of research numbers: everything shown comes from ``report.json`` / the
  eval's csvs, the run log row (``metrics_json``) and the run dirs' ``equity.csv`` /
  ``benchmarks.csv`` / ``baseline_band.csv``. The only derived values are display helpers
  from chart (normalisation, drawdown from the running peak, calendar-year returns of an
  equity line), labelled as such on the page.
- The verdict banner and the failing criteria are rendered before any chart.
- Only evals and runs that are in the run log are shown (ids are matched against fixed
  patterns, never used as paths). ``report.json`` is checked against the run log's
  ``report_sha256``; a mismatch is shown as a banner, never hidden.
- Holdout hygiene (D-005): for non-holdout evals/runs, equity points dated on/after the holdout
  lock are dropped (none should exist; defensive), so no holdout-dated value reaches a page.
- Missing pieces (no band file, no SPY line, skipped components) render as "n/a" or a note;
  a partially written report never breaks the page.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response

from trdl.dashboard import charts as C
from trdl.dashboard.runlog_ro import RunLogBusy, Snapshot
from trdl.dashboard.views.trials import reader, research_bounds, settings_of
from trdl.data.paths import DataPaths
from trdl.safeguards.runlog import EVAL_REPORT_FILE, EvalRecord, RunRecord

router = APIRouter()

EVAL_ID_RE = re.compile(r"^ev-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}$")
RUN_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$")
FILE_RE = re.compile(r"^[a-z0-9_]+\.csv$")
TEXT_FILES = {
    "report.md": "text/plain; charset=utf-8",
    EVAL_REPORT_FILE: "application/json",
    "rule.trdl": "text/plain; charset=utf-8",
    "rule.canonical.trdl": "text/plain; charset=utf-8",
}
HOLDOUT_KINDS = frozenset({"holdout", "holdout_baseline", "holdout_eval"})
BENCH_RUN = "baseline_benchmarks"
STATUS_TAG = {"pass": "tag-good", "fail": "tag-bad", "insufficient": "tag-bad",
              "pending": "tag-warn", "info": ""}  # fmt: skip
VERDICT_BANNER = {"PROMISING": "banner-good", "REJECT": "banner-bad", "PENDING": "banner-warn"}

Points = list[tuple[dt.date, float | None]]


# --------------------------------------------------------------------------- formatting


def fmt_pct(x: Any, nd: int = 1) -> str:
    return "n/a" if not _num(x) else f"{float(x) * 100:.{nd}f}%"


def fmt_num(x: Any, nd: int = 2) -> str:
    return "n/a" if not _num(x) else f"{float(x):,.{nd}f}"


def _num(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def sign_class(x: Any) -> str:
    return "" if not _num(x) or x == 0 else ("pos" if x > 0 else "neg")


def install(app: FastAPI) -> None:
    env = app.state.templates.env
    env.filters["r_pct"] = fmt_pct
    env.filters["r_num"] = fmt_num
    env.filters["r_sign"] = sign_class


# --------------------------------------------------------------------------- file reading


def _file_key(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _memo(request: Request, path: Path, tag: str, load: Any) -> Any:
    """`load()` cached per (file version, `tag`); None when the file is absent."""
    key = _file_key(path)
    if key is None or path.is_symlink():
        return None
    return reader(request).memo(f"results:{path}:{tag}", key, load)


def read_points(path: Path, col: str, before: dt.date | None) -> Points | None:
    """`(session, value)` of one column of a ``session,...`` csv, dropping sessions ≥ `before`."""
    if path.is_symlink() or not path.is_file():
        return None
    out: Points = []
    with path.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames is None or "session" not in rd.fieldnames or col not in rd.fieldnames:
            return None
        for row in rd:
            d = dt.date.fromisoformat(row["session"])
            if before is not None and d >= before:
                continue
            v = row[col]
            try:
                x = float(v) if v else None
            except ValueError:
                x = None
            out.append((d, x if x is not None and math.isfinite(x) else None))
    return out


def _points(request: Request, path: Path, col: str, before: dt.date | None) -> Points | None:
    return _memo(request, path, f"{col}:{before}", lambda: read_points(path, col, before))


def _band(request: Request, path: Path, before: dt.date | None) -> C.Band | None:
    def load() -> C.Band | None:
        b = C.read_band_csv(path)
        if b is None or before is None:
            return b
        n = sum(1 for d in b.dates if d < before)
        return C.Band(b.dates[:n], b.p5[:n], b.p50[:n], b.p95[:n]) if n else None

    return _memo(request, path, f"band:{before}", load)


# --------------------------------------------------------------------------- run log access


def _snapshot(request: Request) -> Snapshot:
    try:
        return reader(request).snapshot()
    except RunLogBusy:
        raise HTTPException(503, "run log busy; reload in a moment") from None


def _paths(request: Request) -> DataPaths:
    return DataPaths.from_settings(settings_of(request))


def evals_dir(request: Request) -> Path:
    """`data/evals` (sibling of `data/runs`, as `eval.report.evals_dir_of`)."""
    return _paths(request).runs.parent / "evals"


def _eval_record(snap: Snapshot, eval_id: str) -> EvalRecord | None:
    rec = None
    for e in snap.evals:
        if e.eval_id == eval_id:
            rec = e
    return rec


def _bench_run(snap: Snapshot, eval_id: str) -> RunRecord | None:
    found = None
    for r in snap.runs:
        if r.eval_id == eval_id and r.strategy_name == BENCH_RUN and r.status == "ok":
            found = r
    return found


def _lock_for(request: Request, kind: str) -> dt.date | None:
    """Hide sessions ≥ the holdout lock unless this is a holdout evaluation/run."""
    return None if kind in HOLDOUT_KINDS else research_bounds(request)[2]


# --------------------------------------------------------------------------- charts


def _charts(
    strategy: Points | None,
    spy: Points | None,
    band: C.Band | None,
    year_rets: Mapping[int, float | None] | None,
) -> dict[str, str]:
    series: dict[str, Sequence[tuple[dt.date, float | None]]] = {}
    if strategy:
        series["Strategy"] = strategy
    if spy:
        series["SPY buy-and-hold"] = spy
    if not series:
        return {}
    out = {
        "equity": C.equity_chart(series, band, title=_eq_title(band)),
        "drawdown": C.drawdown_chart(series),
    }
    rows: dict[int, dict[str, float | None]] = {}
    strat_years = dict(year_rets) if year_rets is not None else (
        C.annual_returns(strategy) if strategy else {}
    )  # fmt: skip
    for y, v in strat_years.items():
        rows.setdefault(y, {})["Strategy"] = v
    if spy:
        for y, v in C.annual_returns(spy).items():
            if y in rows:
                rows[y]["SPY"] = v
    out["years"] = C.year_bars_chart(rows)
    return out


def _eq_title(band: C.Band | None) -> str:
    t = "Equity (normalised to 1.0 at the first common session)"
    return t + (", random-entry band p5–p95" if band is not None else "")


# --------------------------------------------------------------------------- eval page


def _get(d: Any, *keys: str) -> Any:
    for k in keys:
        if not isinstance(d, Mapping):
            return None
        d = d.get(k)
    return d


def eval_context(request: Request, eval_id: str) -> dict[str, Any]:
    if not EVAL_ID_RE.fullmatch(eval_id):
        raise HTTPException(404, "unknown evaluation")
    snap = _snapshot(request)
    rec = _eval_record(snap, eval_id)
    if rec is None:
        raise HTTPException(404, "evaluation not in the run log")
    edir = evals_dir(request) / eval_id
    rpath = edir / EVAL_REPORT_FILE
    if rpath.is_symlink() or not rpath.is_file():
        raise HTTPException(404, "this evaluation has no report.json")
    raw = rpath.read_bytes()
    sha_ok = rec.report_sha256 is None or hashlib.sha256(raw).hexdigest() == rec.report_sha256
    rep: dict[str, Any] = json.loads(raw)
    kind = str(rep.get("eval_kind") or rec.eval_kind)
    before = _lock_for(request, kind)

    verdict = rep.get("verdict") or {}
    results = list(verdict.get("results") or [])
    by_id = {r.get("id"): r for r in results}
    failing = [by_id.get(i) or {"id": i, "name": ""} for i in verdict.get("failing") or []]
    pending = [by_id.get(i) or {"id": i, "name": ""} for i in verdict.get("pending") or []]

    paths = _paths(request)
    main_id = rep.get("main_run_id")
    strategy = (
        _points(request, paths.runs / main_id / "equity.csv", "equity", before)
        if isinstance(main_id, str) and RUN_ID_RE.fullmatch(main_id)
        else None
    )
    bench = _bench_run(snap, eval_id)
    spy = (
        _points(request, paths.runs / bench.run_id / "benchmarks.csv", "spy", before)
        if bench is not None
        else None
    )
    band = _band(request, edir / C.BAND_FILE, before)
    m = rep.get("metrics") or {}
    per_year = [y for y in m.get("per_year") or [] if isinstance(y, Mapping)]
    if before is not None:
        per_year = [
            y for y in per_year if isinstance(y.get("year"), int) and y["year"] < before.year
        ]
    spy_years = C.annual_returns(spy) if spy else {}
    charts = _charts(strategy, spy, band, {y["year"]: y.get("ret") for y in per_year} or None)

    variants = rep.get("variant_run_ids") or {}
    sens_series: dict[str, Points] = {}
    if strategy:
        sens_series["Main (default costs)"] = strategy
    for key, label in (("cost2", "Costs ×2"), ("delist", "Delisting sensitivity")):
        vid = variants.get(key)
        if isinstance(vid, str) and RUN_ID_RE.fullmatch(vid):
            pts = _points(request, paths.runs / vid / "equity.csv", "equity", before)
            if pts:
                sens_series[label] = pts
    if len(sens_series) > 1:
        charts["sensitivity"] = C.equity_chart(
            sens_series,
            title="Sensitivity: main run vs costs ×2 vs delisting haircuts",
            chart_id="sensitivity-chart",
        )

    r_end = _get(rep, "research", "end")
    reaches_holdout = before is not None and isinstance(r_end, str) and r_end >= before.isoformat()
    run_ids = {r.run_id for r in snap.runs}
    files = _artefacts(edir)
    return {
        "eval_id": eval_id,
        "rec": rec,
        "rep": rep,
        "kind": kind,
        "sha_ok": sha_ok,
        "reaches_holdout": reaches_holdout,
        "lock": before,
        "verdict": verdict,
        "verdict_class": VERDICT_BANNER.get(str(verdict.get("verdict")), "banner-warn"),
        "results": results,
        "failing": failing,
        "pending": pending,
        "status_tag": STATUS_TAG,
        "m": m,
        "periods": _periods_table(rep.get("periods") or []),
        "per_year": per_year,
        "spy_years": spy_years,
        "regimes": _get(rep, "regimes", "rows") or [],
        "regime_warnings": _get(rep, "regimes", "warnings") or [],
        "charts": charts,
        "has_band": band is not None,
        "has_spy": bool(spy),
        "bench_run_id": bench.run_id if bench else None,
        "main_run_id": main_id if main_id in run_ids else None,
        "variants": {k: v for k, v in variants.items() if v in run_ids},
        "assumptions": _assumptions(rep.get("engine_config") or {}),
        "files": files,
        "views": getattr(request.app.state, "views", []),
    }


def _periods_table(periods: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Metrics table with one column per period (dev / val / R), in report order."""
    cols = [p for p in periods if isinstance(p, Mapping)]
    rows = [
        ("Dates", lambda p: f"{p.get('start')} .. {p.get('end')}"),
        ("Sessions", lambda p: fmt_num(p.get("sessions"), 0)),
        ("Total return", lambda p: fmt_pct(p.get("total_return"))),
        ("CAGR", lambda p: fmt_pct(p.get("cagr"))),
        ("Sharpe (ann.)", lambda p: fmt_num(p.get("sharpe"))),
        ("Max drawdown", lambda p: fmt_pct(p.get("max_dd"))),
        ("Round trips", lambda p: fmt_num(p.get("n_trades"), 0)),
        ("Net P&L ($)", lambda p: fmt_num(p.get("net_pnl"), 0)),
    ]
    return {
        "names": [str(p.get("name")) for p in cols],
        "rows": [(label, [f(p) for p in cols]) for label, f in rows],
    }


def _assumptions(cfg: Mapping[str, Any]) -> dict[str, Any]:
    tiers = [t for t in cfg.get("cost_tiers") or [] if isinstance(t, Mapping)]
    borrow = [
        b for b in cfg.get("borrow_rates") or [] if isinstance(b, list | tuple) and len(b) == 2
    ]
    kv = [
        ("Costs enabled", "yes" if cfg.get("costs_enabled") else "no"),
        ("Commission", f"${fmt_num(cfg.get('commission_per_share'), 3)}/share, "
                       f"min ${fmt_num(cfg.get('commission_min'))}, "
                       f"cap {fmt_pct(cfg.get('commission_max_frac'), 2)} of notional"),
        ("Sell fee", f"{fmt_num(cfg.get('sell_fee_bps'), 1)} bps"),
        ("Impact coefficient", f"{fmt_num(cfg.get('impact_coeff_bps'), 0)} bps"),
        ("Max participation", fmt_pct(cfg.get("max_participation"), 2) + " of ADV"),
        ("Unknown delisting haircut", fmt_pct(cfg.get("haircut_unknown"), 0)
         + f" (sensitivity run: {fmt_pct(cfg.get('haircut_unknown_sensitivity'), 0)})"),
        ("Cash buyout / stock merger / failure haircut",
         " / ".join(fmt_pct(cfg.get(k), 0) for k in
                    ("haircut_cash_buyout", "haircut_stock_merger", "haircut_failure"))),
        ("Short cover multiplier (unknown delisting)",
         f"×{fmt_num(cfg.get('short_cover_mult_unknown'), 1)} (sensitivity "
         f"×{fmt_num(cfg.get('short_cover_mult_unknown_sensitivity'), 1)})"),
        ("Stale-exit sessions", fmt_num(cfg.get("stale_exit_sessions"), 0)),
        ("Initial cash", f"${fmt_num(cfg.get('initial_cash'), 0)}"),
    ]  # fmt: skip
    return {
        "tiers": [
            {
                "name": t.get("name"),
                "min_mdv20": fmt_num((t.get("min_mdv20_usd") or 0) / 1e6, 1) + " M$",
                "half_spread": fmt_num(t.get("half_spread_bps"), 1),
                "slippage": fmt_num(t.get("slippage_bps"), 1),
            }
            for t in tiers
        ],
        "borrow": [(str(b[0]), fmt_pct(b[1], 2)) for b in borrow],
        "kv": kv,
    }


def _artefacts(edir: Path) -> list[str]:
    if not edir.is_dir():
        return []
    names = [n for n in TEXT_FILES if (edir / n).is_file()]
    names += sorted(p.name for p in edir.glob("*.csv") if FILE_RE.fullmatch(p.name))
    return [n for n in names if not (edir / n).is_symlink()]


@router.get("/evals/{eval_id}", response_class=HTMLResponse)
async def eval_page(request: Request, eval_id: str) -> HTMLResponse:
    from trdl.dashboard.app import render

    return render(request, "eval.html", eval_context(request, eval_id))


@router.get("/evals/{eval_id}/files/{name}")
async def eval_file(request: Request, eval_id: str, name: str) -> Response:
    """One artefact of an eval (allowlisted names only; never a path)."""
    if not EVAL_ID_RE.fullmatch(eval_id) or not (name in TEXT_FILES or FILE_RE.fullmatch(name)):
        raise HTTPException(404, "unknown file")
    if _eval_record(_snapshot(request), eval_id) is None:
        raise HTTPException(404, "evaluation not in the run log")
    path = evals_dir(request) / eval_id / name
    if path.is_symlink() or not path.is_file():
        raise HTTPException(404, "unknown file")
    ctype = TEXT_FILES.get(name, "text/csv; charset=utf-8")
    return Response(path.read_bytes(), media_type=ctype,
                    headers={"Content-Disposition": f'inline; filename="{name}"'})  # fmt: skip


# --------------------------------------------------------------------------- run page


RUN_METRICS = (  # (label, metrics_json key, kind)
    ("Total return (mark-to-market)", "total_return_mtm", "pct"),
    ("CAGR", "cagr", "pct"),
    ("Sharpe (ann.)", "sharpe_daily_ann", "num"),
    ("Max drawdown", "max_drawdown", "pct"),
    ("Round trips", "n_trades", "int"),
    ("Win rate", "win_rate", "pct"),
    ("Net P&L ($)", "net_pnl", "int"),
    ("Average exposure", "avg_exposure", "pct"),
    ("Turnover (×/yr)", "turnover_ann", "num"),
)


def _fmt(kind: str, v: Any) -> str:
    return fmt_pct(v) if kind == "pct" else fmt_num(v, 0 if kind == "int" else 2)


def run_context(request: Request, run_id: str) -> dict[str, Any]:
    if not RUN_ID_RE.fullmatch(run_id):
        raise HTTPException(404, "unknown run")
    snap = _snapshot(request)
    run = snap.run(run_id)
    if run is None:
        raise HTTPException(404, "run not in the run log")
    try:
        metrics = json.loads(run.metrics_json) if run.metrics_json else {}
    except ValueError:
        metrics = {}
    if not isinstance(metrics, dict):
        metrics = {}
    before = _lock_for(request, run.run_kind)
    rdir = _paths(request).runs / run_id
    equity = _points(request, rdir / "equity.csv", "equity", before)
    charts = _charts(equity, None, None, None)
    years = C.annual_returns(equity) if equity else {}
    ev = _eval_record(snap, run.eval_id) if run.eval_id else None
    exits = metrics.get("exits_by_reason")
    return {
        "run": run,
        "run_id": run_id,
        "tiles": [
            (label, _fmt(kind, metrics.get(key)), metrics.get(key))
            for label, key, kind in RUN_METRICS
        ],  # fmt: skip
        "exits": sorted(exits.items()) if isinstance(exits, dict) else [],
        "charts": charts,
        "years": sorted(years.items()),
        "eval": ev,
        "has_trades": (rdir / "trades.csv").is_file(),
        "views": getattr(request.app.state, "views", []),
        "params": run.params_json,
    }


@router.get("/runs/{run_id}", response_class=HTMLResponse)
async def run_page(request: Request, run_id: str) -> HTMLResponse:
    from trdl.dashboard.app import render

    return render(request, "run_result.html", run_context(request, run_id))
