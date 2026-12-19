"""Data quality report view (M6 spec §4.9).

Routes:
- ``GET /quality[?report=<YYYYMMDDTHHMMSSZ>]``: the newest ``data/reports/quality/<stamp>/
  quality.md`` (or the chosen one; else ``reports/data_quality.md``), rendered with
  markdown-it-py (``html=False``), with a table of contents that marks the EDGAR (M4) and
  minute/RTH (M5) sections when present.
- ``POST /quality/regenerate``: queues a ``quality_report`` job (`data.quality.build_report`,
  same as ``trdl quality report``) and redirects to the job page.

Invariants:
- Read-only: the report file is read, never written; report ids are pattern-checked, never
  paths; symlinks are not followed.
- Holdout hygiene (D-005, spec §2): the raw report lists individual price moves with their
  dates. Every line naming a session on/after the holdout lock start (ISO date not followed
  by a time) is replaced by a placeholder before rendering, so no holdout-dated price reaches
  the page. The page says how many lines were hidden; the file on disk is unchanged.
- No raw HTML from the report is rendered (`dashboard.md`).
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from trdl.config import Settings
from trdl.dashboard.jobs import JobError

router = APIRouter()

REPORT_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z$")
REPORT_FILE = "quality.md"
LEGACY_REPORT = Path("reports") / "data_quality.md"
_ISO_DATE = re.compile(r"(?<![0-9])(\d{4}-\d{2}-\d{2})(?![0-9]|T\d)")
HIDDEN_TEXT = "line hidden: refers to a session in the locked holdout period (D-005)"
SECTION_TAGS = (
    (re.compile(r"edgar|filing|insider|cik|full-index|delisting classes", re.I), "EDGAR (M4)"),
    (re.compile(r"minute|rth|d-028|overnight", re.I), "minute (M5)"),
)


@dataclass(frozen=True)
class Report:
    report_id: str | None  # None = the legacy reports/data_quality.md
    path: Path
    label: str


def _quality_dir(settings: Settings) -> Path:
    from trdl.data.paths import DataPaths

    return DataPaths.from_settings(settings).reports_quality


def list_reports(settings: Settings) -> list[Report]:
    """Newest first; the legacy file last (only if present)."""
    out: list[Report] = []
    d = _quality_dir(settings)
    if d.is_dir() and not d.is_symlink():
        for p in sorted(d.iterdir(), key=lambda p: p.name, reverse=True):
            f = p / REPORT_FILE
            ok = REPORT_ID_RE.fullmatch(p.name) and not p.is_symlink()
            if ok and f.is_file() and not f.is_symlink():
                stamp = dt.datetime.strptime(p.name, "%Y%m%dT%H%M%SZ")
                out.append(Report(p.name, f, stamp.strftime("%Y-%m-%d %H:%M")))
    legacy = settings.project_root / LEGACY_REPORT
    if legacy.is_file() and not legacy.is_symlink():
        out.append(Report(None, legacy, str(LEGACY_REPORT)))
    return out


def redact_holdout(text: str, lock: dt.date | None) -> tuple[str, int]:
    """Replace every line that names a session ≥ `lock` (module doc). Table rows keep their
    cell count so the table still parses. Returns (text, lines hidden)."""
    if lock is None:
        return text, 0
    hidden = 0
    out = []
    for line in text.splitlines():
        dates = []
        for m in _ISO_DATE.finditer(line):
            try:
                dates.append(dt.date.fromisoformat(m.group(1)))
            except ValueError:
                continue
        if not any(d >= lock for d in dates):
            out.append(line)
            continue
        hidden += 1
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        if stripped.startswith("|"):
            cells = max(stripped.strip().strip("|").count("|") + 1, 1)
            out.append(indent + "| *" + HIDDEN_TEXT + "* |" + " |" * (cells - 1))
        else:
            m = re.match(r"^((?:[-*+]|\d+[.)])\s+|#+\s+|>\s*)?", stripped)
            prefix = (m.group(1) or "") if m else ""
            out.append(f"{indent}{prefix}*{HIDDEN_TEXT}*")
    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), hidden


def _lock(request: Request) -> dt.date | None:
    from trdl.safeguards.periods import PeriodError, effective_periods, holdout_lock_start

    try:
        periods, _ = effective_periods(environ=request.app.state.environ)
        return holdout_lock_start(periods)
    except PeriodError:
        return dt.date.min  # unknown lock: hide every dated line rather than risk a leak


def _tag(text: str) -> str | None:
    for rx, tag in SECTION_TAGS:
        if rx.search(text):
            return tag
    return None


@router.get("/quality", response_class=HTMLResponse)
async def quality_page(request: Request) -> HTMLResponse:
    from trdl.dashboard.app import render
    from trdl.dashboard.md import render as md_render

    settings: Settings = request.app.state.settings
    reports = list_reports(settings)
    want = request.query_params.get("report")
    if want is not None and not REPORT_ID_RE.fullmatch(want):
        raise HTTPException(404, "unknown report")
    chosen = next((r for r in reports if r.report_id == want), None) if want else None
    if want and chosen is None:
        raise HTTPException(404, "unknown report")
    report = chosen or (reports[0] if reports else None)
    ctx: dict[str, object] = {"reports": reports, "report": report, "html": None, "toc": []}
    if report is not None:
        lock = _lock(request)
        text, hidden = redact_holdout(report.path.read_text(encoding="utf-8"), lock)
        html, heads = md_render(text)
        toc = [
            {"level": h.level, "text": h.text, "anchor": h.anchor, "tag": _tag(h.text)}
            for h in heads
            if h.level in (2, 3)
        ]
        rel = report.path.resolve()
        try:
            shown = str(rel.relative_to(settings.project_root.resolve()))
        except ValueError:
            shown = report.path.name
        ctx.update(
            html=html,
            toc=toc,
            hidden=hidden,
            lock=lock if lock != dt.date.min else None,
            shown_path=shown,
            sections={t["tag"] for t in toc if t["tag"]},
        )
    jobs = [j for j in request.app.state.jobs.list(50) if j.get("kind") == "quality_report"]
    ctx["last_job"] = jobs[0] if jobs else None
    return render(request, "quality.html", ctx)


@router.post("/quality/regenerate")
async def quality_regenerate(request: Request) -> Response:
    """Queue `trdl quality report` as a job (form post → 303 to the job page)."""
    try:
        rec = request.app.state.jobs.submit("quality_report")
    except JobError as e:
        raise HTTPException(e.status, str(e)) from None
    return RedirectResponse(f"/jobs/{rec['job_id']}", status_code=303)
