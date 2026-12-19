"""Holdout page and the typed-confirmation unlock (M6 spec §4.7; D-005, D-006, D-022).

Routes:
- ``GET /holdout``: every frozen strategy (``data/frozen/<hash>.json``) with its research
  verdict, trial count at freeze, unlock state, holdout job and holdout verdict.
- ``GET /holdout/{strategy_hash}``: one candidate. If it is not unlocked: the frozen candidate
  list, the trial count at freeze vs now, the preconditions the library will check, and the
  unlock form. Once a holdout evaluation exists: its H1..H3 verdict, metrics and final.md.
- ``POST /holdout/{strategy_hash}/unlock``: the ONLY route that can create a ``holdout_eval``
  job.

Invariants:
- The dashboard adds no holdout logic. Reading uses `eval.holdout_flow` (`load_frozen`,
  `load_candidate`) over a read-only run-log snapshot; the unlock calls
  `eval.holdout_flow.unlock` (frozen record + clean tree + once per hash + git sha binding,
  D-006/D-022), and the job runs `run_holdout` + `write_holdout` in the worker.
- The form requires (a) the typed phrase exactly ``UNLOCK <first 12 hex of the hash>``,
  (b) a reason of at least `MIN_REASON` characters (after trimming) and (c) the checkbox "I
  will not modify this strategy after seeing holdout results". Nothing reaches the library
  unless all three hold. Library refusals (`HoldoutError`, incl. `FrozenError`) are shown
  verbatim (scrubbed for secrets only).
- A successful unlock queues exactly one ``holdout_eval`` job (`JobManager.
  submit_holdout_eval`, which refuses any second job for the hash). Before unlocking, an
  existing holdout job for the hash refuses the request, so no unlock is ever left without
  its job by this route. Nothing is ever unlocked automatically.
- Holdout-dated numbers appear only from a completed holdout evaluation of that strategy
  (its ``report.json`` / ``final.md``), as D-005 allows.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from trdl.config import Settings
from trdl.dashboard.jobs import JobError
from trdl.dashboard.runlog_ro import RunLogBusy, Snapshot, SnapshotLog
from trdl.safeguards.holdout import HoldoutError

router = APIRouter()

MIN_REASON = 20
PREFIX_LEN = 12
CHECKBOX_TEXT = "I will not modify this strategy after seeing holdout results"
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def confirm_phrase(strategy_hash: str) -> str:
    return f"UNLOCK {strategy_hash[:PREFIX_LEN]}"


def check_form(strategy_hash: str, confirm: str, reason: str, ack: str) -> list[str]:
    """Problems with an unlock submission (empty list = all three requirements hold)."""
    errors = []
    if confirm != confirm_phrase(strategy_hash):
        errors.append(f"Type the confirmation exactly as shown: {confirm_phrase(strategy_hash)}")
    if len(reason.strip()) < MIN_REASON:
        errors.append(f"Give a reason of at least {MIN_REASON} characters.")
    if ack != "yes":
        errors.append(f'Tick "{CHECKBOX_TEXT}".')
    return errors


# --------------------------------------------------------------------------- reading


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _valid_hash(strategy_hash: str) -> str:
    if not _HASH_RE.fullmatch(strategy_hash):
        raise HTTPException(404, "unknown strategy hash")
    return strategy_hash


def frozen_hashes(settings: Settings) -> list[str]:
    """Strategy hashes with a frozen file (names validated; symlinks ignored)."""
    from trdl.eval.holdout_flow import frozen_dir

    d = frozen_dir(settings)
    if not d.is_dir():
        return []
    return sorted(
        p.stem
        for p in d.glob("*.json")
        if _HASH_RE.fullmatch(p.stem) and p.is_file() and not p.is_symlink()
    )


def _snapshot(request: Request) -> tuple[Snapshot | None, bool]:
    from trdl.dashboard.views.trials import reader

    try:
        return reader(request).snapshot(), False
    except RunLogBusy:
        return None, True


def _ro_log(request: Request, snap: Snapshot) -> SnapshotLog:
    from trdl.dashboard.views.trials import reader

    return SnapshotLog(reader(request).path, snap)


def _code_version(request: Request) -> Callable[[], Any] | None:
    """Injected by tests; `None` = the library's own (`git` in the project root)."""
    return getattr(request.app.state, "code_version", None)


def _code_status(request: Request) -> dict[str, Any]:
    from trdl.safeguards.runlog import code_git_sha

    try:
        cv = (_code_version(request) or (lambda: code_git_sha(_settings(request).project_root)))()
    except Exception as e:  # noqa: BLE001 - display only; the library re-checks
        return {"sha": None, "dirty": None, "error": type(e).__name__}
    return {"sha": cv.sha, "dirty": cv.dirty, "error": None}


def _row(request: Request, h: str, snap: Snapshot | None) -> dict[str, Any]:
    """One frozen candidate for the list (never raises)."""
    from trdl.eval.holdout_flow import HOLDOUT_EVAL_KIND, FrozenError, load_frozen

    row: dict[str, Any] = {"hash": h, "short": h[:PREFIX_LEN], "frozen": None, "error": None}
    try:
        row["frozen"] = load_frozen(_settings(request), h, recompile=False)
    except FrozenError as e:
        row["error"] = str(e)
    if snap is not None:
        row["unlock"] = next((u for u in snap.unlocks if u.strategy_hash == h), None)
        row["holdout_eval"] = next(
            (e for e in snap.evals if e.eval_kind == HOLDOUT_EVAL_KIND and e.strategy_hash == h),
            None,
        )
    else:
        row["unlock"] = row["holdout_eval"] = None
    jobs = request.app.state.jobs.holdout_jobs(h)
    row["job"] = jobs[0] if jobs else None
    return row


def _rows(request: Request, snap: Snapshot | None) -> list[dict[str, Any]]:
    rows = [_row(request, h, snap) for h in frozen_hashes(_settings(request))]
    return sorted(rows, key=lambda r: r["frozen"].frozen_at_utc if r["frozen"] else "")


def _n_raw_now(request: Request) -> int | None:
    from trdl.dashboard.views.trials import summary

    try:
        return summary(request).n_raw
    except Exception:  # noqa: BLE001 - informational
        return None


# --------------------------------------------------------------------------- pages


@router.get("/holdout", response_class=HTMLResponse)
async def holdout_list(request: Request) -> HTMLResponse:
    from trdl.dashboard.app import render

    snap, busy = _snapshot(request)
    return render(
        request,
        "holdout.html",
        {"rows": _rows(request, snap), "busy": busy, "n_raw_now": _n_raw_now(request)},
    )


def _detail_context(request: Request, h: str) -> dict[str, Any]:
    from trdl.dashboard.md import render as md_render
    from trdl.eval.holdout_flow import FINAL_FILE, FrozenError, load_candidate, load_frozen

    settings = _settings(request)
    if h not in frozen_hashes(settings):
        raise HTTPException(404, "no frozen strategy with this hash")
    snap, busy = _snapshot(request)
    row = _row(request, h, snap)
    integrity = None
    try:
        load_frozen(settings, h, recompile=True)
    except FrozenError as e:
        integrity = str(e)
    cand = final_html = cand_error = None
    if snap is not None and row["frozen"] is not None and integrity is None:
        try:
            cand = load_candidate(settings, _ro_log(request, snap), h)
        except HoldoutError as e:
            cand_error = str(e)
        if cand is not None and cand.holdout_eval is not None:
            p = Path(_ro_log(request, snap).path).parent.parent / "evals"
            final = p / cand.holdout_eval.eval_id / FINAL_FILE
            if final.is_file() and not final.is_symlink():
                final_html = md_render(final.read_text(encoding="utf-8"))[0]
    return {
        "row": row,
        "fr": row["frozen"],
        "integrity": integrity,
        "busy": busy,
        "cand": cand,
        "cand_error": cand_error,
        "ho": (cand.holdout if cand is not None else None) or None,
        "final_html": final_html,
        "rows": _rows(request, snap),
        "n_raw_now": _n_raw_now(request),
        "code": _code_status(request),
        "phrase": confirm_phrase(h),
        "min_reason": MIN_REASON,
        "checkbox_text": CHECKBOX_TEXT,
        "form": {"reason": "", "confirm": ""},
        "errors": [],
        "refusal": None,
    }


@router.get("/holdout/{strategy_hash}", response_class=HTMLResponse)
async def holdout_detail(request: Request, strategy_hash: str) -> HTMLResponse:
    from trdl.dashboard.app import render

    h = _valid_hash(strategy_hash)
    return render(request, "holdout_unlock.html", _detail_context(request, h))


@router.post("/holdout/{strategy_hash}/unlock")
async def holdout_unlock(request: Request, strategy_hash: str) -> Response:
    """Typed-confirmation unlock → library `unlock` → exactly one `holdout_eval` job."""
    from trdl.dashboard.app import render
    from trdl.eval.holdout_flow import unlock
    from trdl.safeguards.runlog import RunLogError

    h = _valid_hash(strategy_hash)
    form = await request.form()
    confirm = str(form.get("confirm") or "")[:200]
    reason = str(form.get("reason") or "")[:2000]
    ack = str(form.get("ack") or "")
    ctx = _detail_context(request, h)
    ctx["form"] = {"reason": reason, "confirm": confirm}
    errors = check_form(h, confirm, reason, ack)
    if errors:
        ctx["errors"] = errors
        return render(request, "holdout_unlock.html", ctx, status=422)
    jobs = request.app.state.jobs
    if jobs.holdout_jobs(h):
        ctx["refusal"] = (
            f"a holdout evaluation job for {h} already exists; the holdout is evaluated once "
            "per strategy (D-022)"
        )
        return render(request, "holdout_unlock.html", ctx, status=409)
    scrub = request.app.state.scrubber
    try:
        ul = await run_in_threadpool(
            unlock, _settings(request), h, reason.strip(), code_version=_code_version(request)
        )
    except (HoldoutError, RunLogError) as e:
        ctx["refusal"] = scrub(str(e))
        return render(request, "holdout_unlock.html", ctx, status=409)
    try:
        rec = jobs.submit_holdout_eval(h, ul.unlock_id, ul.strategy_name)
    except JobError as e:  # cannot happen after the check above; shown, never retried
        ctx["refusal"] = f"unlocked ({ul.unlock_id}) but the job was refused: {scrub(str(e))}"
        return render(request, "holdout_unlock.html", ctx, status=e.status)
    return RedirectResponse(f"/jobs/{rec['job_id']}", status_code=303)
