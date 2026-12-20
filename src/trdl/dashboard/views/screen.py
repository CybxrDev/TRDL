"""Stage-1 screen results (`trdl eval screen`, D-065; holdout page follow-up).

Routes:
- ``GET /screens``: every screen record ``data/evals/sc-*/screen.json``, newest first, verdict
  first; a form posts to ``/run`` with ``kind=screen`` (the job runs `eval.screen.run_screen`
  + `write_screen` in the worker, exactly as the CLI).
- ``GET /screens/{screen_id}``: one record: PASS/FAIL banner and S1..S4 before any number,
  dev metrics, links to the main run, its trades and the 2x-costs run.

Invariants:
- Records are read, never written here. Ids are pattern-checked (never paths); symlinks are
  ignored. A record is "verified" only if its main run is in the run log, ``ok``, with the
  recorded ``results_hash`` and strategy hash — the same test `eval.screen.find_screen` uses;
  otherwise a red banner says the numbers are untrusted.
- A screen is development-only, so no holdout-dated value can appear.
- A PASS is labelled as a selection step, not evidence of an edge.
- A record judged under criteria other than the current pre-registered S1–S6 (D-074; e.g.
  the pre-D-074 tool thresholds) is labelled "legacy criteria": its verdict does not count.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from trdl.dashboard.runlog_ro import RunLogBusy, Snapshot

router = APIRouter()

SCREEN_ID_RE = re.compile(r"^sc-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}$")
MAX_LIST = 200


def _evals_dir(request: Request) -> Path:
    from trdl.dashboard.views.trials import reader

    return reader(request).path.parent.parent / "evals"


def _read(path: Path) -> dict[str, Any] | None:
    if path.is_symlink() or not path.is_file() or path.parent.is_symlink():
        return None
    try:
        rec = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def verified(rec: dict[str, Any], snap: Snapshot | None) -> bool | None:
    """`find_screen`'s test: main run in the log, ok, same results and strategy hash.
    `None` when the run log could not be read."""
    if snap is None:
        return None
    row = snap.run(str(rec.get("main_run_id")))
    return (
        row is not None
        and row.status == "ok"
        and row.results_hash == rec.get("main_results_hash")
        and row.strategy_hash == rec.get("strategy_hash")
    )


def preregistered(rec: dict[str, Any]) -> bool:
    """Was the record judged under the current (pre-registered S1–S6, D-074) criteria? Older
    records used the tool's own thresholds; their verdict is not the pre-registered one and
    `find_screen` ignores them."""
    from trdl.eval.screen import ScreenCriteria

    return rec.get("criteria") == ScreenCriteria().to_dict()


def _snapshot(request: Request) -> Snapshot | None:
    from trdl.dashboard.views.trials import reader

    try:
        return reader(request).snapshot()
    except RunLogBusy:
        return None


def list_screens(request: Request) -> list[dict[str, Any]]:
    d = _evals_dir(request)
    if not d.is_dir():
        return []
    ids = sorted((p.name for p in d.iterdir() if SCREEN_ID_RE.fullmatch(p.name)), reverse=True)
    snap = _snapshot(request)
    out = []
    for sid in ids[:MAX_LIST]:
        from trdl.eval.screen import SCREEN_FILE

        rec = _read(d / sid / SCREEN_FILE)
        if rec is None or rec.get("screen_id") != sid:
            continue
        out.append({**rec, "verified": verified(rec, snap), "prereg": preregistered(rec)})
    return out


@router.get("/screens", response_class=HTMLResponse)
async def screens_page(request: Request) -> HTMLResponse:
    from trdl.dashboard.app import render
    from trdl.dashboard.views.rules import list_rules

    rules = [r.name for r in list_rules(request.app.state.settings)]
    return render(request, "screens.html", {"screens": list_screens(request), "rules": rules})


@router.get("/screens/{screen_id}", response_class=HTMLResponse)
async def screen_page(request: Request, screen_id: str) -> HTMLResponse:
    from trdl.dashboard.app import render
    from trdl.eval.screen import SCREEN_FILE

    if not SCREEN_ID_RE.fullmatch(screen_id):
        raise HTTPException(404, "unknown screen")
    rec = _read(_evals_dir(request) / screen_id / SCREEN_FILE)
    if rec is None or rec.get("screen_id") != screen_id:
        raise HTTPException(404, "unknown screen")
    snap = _snapshot(request)
    results = rec.get("results") or []
    return render(
        request,
        "screen.html",
        {
            "rec": rec,
            "verified": verified(rec, snap),
            "prereg": preregistered(rec),
            "failing": [r for r in results if r.get("status") != "pass"],
            "results": results,
            "m": rec.get("metrics") or {},
            "views": getattr(request.app.state, "views", []),
        },
    )
