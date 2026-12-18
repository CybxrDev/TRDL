"""Job API (M6 spec §3, §4.4 API part, run page adds the pages).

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
from fastapi.responses import JSONResponse

from trdl.dashboard.jobs import JobError, JobManager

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
