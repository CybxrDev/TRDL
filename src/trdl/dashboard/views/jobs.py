"""Job API and run pages (M6 spec §3, §4.4 API part, run page pages).

Pages:
- ``GET /run``: submit a backtest (dev / validation) or a full research eval (R). Shows the
  global trial count and DSR hurdle *before* submission ("this will be trial #N+1").
  Holdout is never offered; ``POST /run`` with a holdout period or dates is refused 403 by
  `jobs.check_period` before anything is queued (same path as the API).
- ``POST /run`` (form) → 303 to ``/jobs/{id}``; invalid → the form again with the error.
- ``GET /jobs/{id}``: job page; ``GET /jobs/{id}/progress``: fragment polled every 1 s by
  HTMX (``hx-trigger="every 1s"``) while the job is not terminal; a terminal fragment has no
  trigger (polling stops) and links to the results. When the results view is installed, the
  poll that first sees ``done`` answers with ``HX-Redirect`` to the results page.

Endpoints:
- ``POST /api/jobs`` (JSON or form: ``kind``, ``rule_name``, ``params``, ``period``) → 202
  ``{job_id, status}``; 422 invalid, 403 holdout (before queuing), 429 queue full.
- ``GET /api/jobs`` (recent) and ``GET /api/jobs/{job_id}`` → job record JSON.
- ``POST /jobs/{job_id}/cancel`` → record JSON.

The manager lives in ``app.state.jobs`` (created by ``create_app``). Every POST passes the
CSRF/Origin/Host middleware.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from trdl.dashboard.jobs import TERMINAL, JobError, JobManager

router = APIRouter()


def manager(request: Request) -> JobManager:
    return request.app.state.jobs


def _http(e: JobError) -> HTTPException:
    return HTTPException(e.status, str(e))


async def _body(request: Request) -> dict[str, Any]:
    if "application/json" in request.headers.get("content-type", ""):
        try:
            body = json.loads(await request.body())
        except ValueError as e:
            raise HTTPException(422, "invalid JSON body") from e
        if not isinstance(body, dict):
            raise HTTPException(422, "JSON body must be an object")
        return body
    form = await request.form()
    return {k: v for k, v in form.items() if isinstance(v, str)}


@router.post("/api/jobs")
async def submit_job(request: Request) -> JSONResponse:
    b = await _body(request)
    try:
        rec = manager(request).submit(
            b.get("kind"), b.get("rule_name"), b.get("params"), b.get("period")
        )
    except JobError as e:
        raise _http(e) from None
    return JSONResponse({"job_id": rec["job_id"], "status": rec["status"]}, status_code=202)


@router.get("/api/jobs")
async def list_jobs(request: Request) -> JSONResponse:
    return JSONResponse({"jobs": manager(request).list(50)})


@router.get("/api/jobs/{job_id}")
async def get_job(request: Request, job_id: str) -> JSONResponse:
    try:
        return JSONResponse(manager(request).get(job_id))
    except JobError as e:
        raise _http(e) from None


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(request: Request, job_id: str) -> JSONResponse:
    try:
        return JSONResponse(manager(request).cancel(job_id))
    except JobError as e:
        raise _http(e) from None


# --------------------------------------------------------------------------- pages

RUN_KINDS = (
    ("backtest", "Backtest", "One logged backtest on a development or validation period."),
    (
        "eval",
        "Full research eval",
        "Main run, variants, baselines, walk-forward, stability "
        "and regimes on R (dev + validation), then the verdict.",
    ),
    (
        "screen",
        "Stage-1 screen",
        "Cheap first look on development only (D-065): backtest, 2× costs and random "
        "baselines; PASS selects the rule for a full eval. Counts as a trial.",
    ),
)
PERIOD_CHOICES = (
    ("dev", "Development"),
    ("validation", "Validation"),
    ("research", "Research (R)"),
)


def _period_rows(request: Request) -> list[dict[str, str]]:
    from trdl.safeguards.periods import effective_periods

    periods, _ = effective_periods(environ=request.app.state.environ)
    bounds = {
        "dev": periods["dev"],
        "validation": periods["val"],
        "research": (periods["dev"][0], periods["val"][1]),
    }
    return [
        {"value": v, "label": label, "start": str(bounds[v][0]), "end": str(bounds[v][1])}
        for v, label in PERIOD_CHOICES
    ]


def _run_context(request: Request, form: dict[str, Any] | None = None) -> dict[str, Any]:
    from trdl.dashboard.views.rules import list_rules
    from trdl.dashboard.views.trials import summary

    settings = request.app.state.settings
    s = summary(request)
    return {
        "rules": [r.name for r in list_rules(settings)],
        "kinds": RUN_KINDS,
        "periods": _period_rows(request),
        "s": s,
        "next_trial": s.n_raw + 1,
        "form": form or {"kind": "backtest", "period": "dev", "rule_name": "", "params": ""},
        "jobs": [_job_view(request, j) for j in manager(request).list(10)],
        "queued": len(manager(request).queued()),
    }


@router.get("/run", response_class=HTMLResponse)
async def run_page(request: Request) -> HTMLResponse:
    from trdl.dashboard.app import render

    form = None
    rule = request.query_params.get("rule")
    if rule:
        form = {"kind": "backtest", "period": "dev", "rule_name": rule[:80], "params": ""}
    return render(request, "run.html", _run_context(request, form))


@router.post("/run")
async def run_submit(request: Request) -> Response:
    from trdl.dashboard.app import render

    b = await _body(request)
    form = {k: str(b.get(k) or "")[:2000] for k in ("kind", "rule_name", "params", "period")}
    if form["kind"] not in {k for k, _, _ in RUN_KINDS}:
        # Only backtest/eval are offered here; anything else (incl. holdout_eval) is refused.
        status = 403 if form["kind"] == "holdout_eval" else 422
        msg = "holdout evaluation runs only through the holdout unlock flow" if status == 403 \
            else "choose a backtest or a full research eval"  # fmt: skip
        ctx = _run_context(request, form) | {"error": msg}
        return render(request, "run.html", ctx, status=status)
    if form["kind"] == "screen":
        form["period"] = "dev"  # a screen is development-only (D-065); no choice to make
    try:
        rec = manager(request).submit(
            form["kind"], form["rule_name"], form["params"] or None, form["period"]
        )
    except JobError as e:
        ctx = _run_context(request, form) | {"error": str(e), "error_status": e.status}
        return render(request, "run.html", ctx, status=e.status)
    return RedirectResponse(f"/jobs/{rec['job_id']}", status_code=303)


def _results_links(request: Request, rec: dict[str, Any]) -> list[tuple[str, str]]:
    """(label, href) links to what a finished job produced."""
    views = getattr(request.app.state, "views", [])
    res = rec.get("result") or {}
    links: list[tuple[str, str]] = []
    eval_id, run_id = res.get("eval_id"), res.get("run_id")
    if res.get("screen_id") and "screen" in views:
        links.append(("Screen results", f"/screens/{res['screen_id']}"))
    if rec.get("kind") == "holdout_eval" and rec.get("strategy_hash") and "holdout" in views:
        links.append(("Holdout result", f"/holdout/{rec['strategy_hash']}"))
    if eval_id and "results" in views:
        links.append(("Evaluation results", f"/evals/{eval_id}"))
    if run_id and "results" in views:
        links.append(("Run results", f"/runs/{run_id}"))
    if run_id and "trades" in views:
        links.append(("Trades", f"/runs/{run_id}/trades"))
    if rec.get("kind") in ("backtest", "eval", "screen", "runs_verify") and "trials" in views:
        links.append(("Trial history", "/trials"))
    if rec.get("kind") == "quality_report" and "quality" in views:
        links.append(("Data quality", "/quality"))
    return links


def _redirect_target(request: Request, rec: dict[str, Any]) -> str | None:
    views = getattr(request.app.state, "views", [])
    res = rec.get("result") or {}
    if rec.get("status") != "done":
        return None
    if res.get("screen_id") and "screen" in views:
        return f"/screens/{res['screen_id']}"
    if rec.get("kind") == "holdout_eval" and rec.get("strategy_hash") and "holdout" in views:
        return f"/holdout/{rec['strategy_hash']}"
    if "results" not in views:
        return None
    if res.get("eval_id"):
        return f"/evals/{res['eval_id']}"
    if res.get("run_id"):
        return f"/runs/{res['run_id']}"
    return None


def _job_view(request: Request, rec: dict[str, Any]) -> dict[str, Any]:
    prog = rec.get("progress") or {}
    done, total = prog.get("done") or 0, prog.get("total") or 0
    pct = int(100 * done / total) if isinstance(total, int) and total > 0 else None
    return {
        **rec,
        "terminal": rec.get("status") in TERMINAL,
        "pct": None if pct is None else max(0, min(100, pct)),
        "phase": prog.get("phase") or "",
        "message": prog.get("message") or "",
        "done": done,
        "total": total,
        "links": _results_links(request, rec),
        "created": (rec.get("created_utc") or "")[:19].replace("T", " "),
        "started": (rec.get("started_utc") or "")[:19].replace("T", " "),
        "finished": (rec.get("finished_utc") or "")[:19].replace("T", " "),
    }


def _get(request: Request, job_id: str) -> dict[str, Any]:
    try:
        return manager(request).get(job_id)
    except JobError as e:
        raise _http(e) from None


@router.get("/jobs/{job_id}", response_class=HTMLResponse)
async def job_page(request: Request, job_id: str) -> HTMLResponse:
    from trdl.dashboard.app import render

    return render(request, "job.html", {"job": _job_view(request, _get(request, job_id))})


@router.get("/jobs/{job_id}/progress", response_class=HTMLResponse)
async def job_progress(request: Request, job_id: str) -> HTMLResponse:
    from trdl.dashboard.app import render

    rec = _get(request, job_id)
    resp = render(request, "_progress.html", {"job": _job_view(request, rec), "header": None})
    target = _redirect_target(request, rec)
    if target and request.headers.get("hx-request") == "true":
        resp.headers["HX-Redirect"] = target
    return resp
