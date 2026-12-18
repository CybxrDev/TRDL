"""Run page (trial preview, holdout refusal) and job progress pages."""

from __future__ import annotations

import re

import pytest
from dash_fixture import HDR, TOKEN, World

from trdl.dashboard import jobs as J
from trdl.dashboard.views.trials import summary

pytest_plugins = ["dash_fixture"]  # shared synthetic world fixtures


@pytest.fixture
def idle(world: World):
    """The world with job dispatch disabled: submissions stay queued (nothing runs)."""
    m = world.app.state.jobs  # type: ignore[attr-defined]
    orig = m._ensure_thread
    m._ensure_thread = lambda: None
    yield world
    m._ensure_thread = orig
    with m._lock:
        m._queue.clear()


def _store(w: World) -> J.JobStore:
    return w.app.state.jobs.store  # type: ignore[attr-defined]


def _form(**kw: str) -> dict[str, str]:
    return {"csrf_token": TOKEN, "kind": "backtest", "rule_name": "dip_dash.trdl",
            "period": "dev", "params": "", **kw}  # fmt: skip


def test_run_page_previews_next_trial_and_hurdle(world: World) -> None:
    r = world.client.get("/run")
    assert r.status_code == 200 and "Traceback" not in r.text
    assert "This will be trial <strong>#2</strong>" in r.text  # one trial logged by the fixture
    from starlette.requests import Request

    s = summary(Request({"type": "http", "app": world.app, "headers": []}))
    assert s.ok and s.n_raw == 1 and s.hurdle_ann is not None
    assert f"hurdle now <strong>SR {s.hurdle_ann:.2f}</strong>" in r.text
    # holdout is never offered
    options = re.findall(r'<option value="([^"]*)"', r.text)
    assert {"dev", "validation", "research"} <= set(options)
    assert not any("holdout" in o for o in options)
    assert "dip_dash.trdl" in options


@pytest.mark.parametrize(
    "fields",
    [
        {"period": "holdout"},
        {"period": "HOLDOUT"},
        {"period": "2024-03-01..2024-04-05"},  # reaches the (overridden) lock 2024-04-01
        {"kind": "holdout_eval"},
    ],
)
def test_crafted_holdout_requests_refused_403(idle: World, fields: dict[str, str]) -> None:
    before = len(_store(idle).list())
    r = idle.client.post("/run", data=_form(**fields))
    assert r.status_code == 403, r.text
    assert "Not queued." in r.text
    assert len(_store(idle).list()) == before  # nothing written or queued
    r = idle.client.post("/api/jobs", json={**_form(**fields)}, headers=HDR)
    assert r.status_code == 403


def test_invalid_submission_rerenders_form(idle: World) -> None:
    r = idle.client.post("/run", data=_form(rule_name="missing.trdl"))
    assert r.status_code == 422 and "not found" in r.text
    r = idle.client.post("/run", data=_form(kind="runs_verify"))
    assert r.status_code == 422
    r = idle.client.post("/run", data=_form(kind="eval", period="dev"))
    assert r.status_code == 422 and "research" in r.text
    # CSRF still enforced on the form
    data = _form()
    data.pop("csrf_token")
    assert idle.client.post("/run", data=data).status_code == 403


def test_submit_redirects_to_job_page_and_progress_polls(idle: World) -> None:
    r = idle.client.post("/run", data=_form(params="dip=0.9"))
    assert r.status_code == 303
    job_id = r.headers["location"].rsplit("/", 1)[1]
    assert J.JOB_ID_RE.fullmatch(job_id)
    page = idle.client.get(f"/jobs/{job_id}")
    assert page.status_code == 200 and "dip_dash.trdl" in page.text
    assert f'hx-get="/jobs/{job_id}/progress"' in page.text and 'hx-trigger="every 1s"' in page.text
    # running with progress -> progress bar, still polling
    prog = {"phase": "main", "done": 1, "total": 4, "message": "m"}
    _store(idle).update(job_id, status="running", progress=prog)
    frag = idle.client.get(f"/jobs/{job_id}/progress", headers={"HX-Request": "true"})
    assert frag.status_code == 200 and 'value="25"' in frag.text and "every 1s" in frag.text
    assert "<html" not in frag.text  # a fragment, not a page
    assert "HX-Redirect" not in frag.headers
    # terminal: polling stops and links to the results
    run_id = idle.run_id
    _store(idle).update(job_id, status="done", result={"run_id": run_id, "sharpe": 0.5,
                                                       "period": "x"})  # fmt: skip
    frag = idle.client.get(f"/jobs/{job_id}/progress", headers={"HX-Request": "true"})
    assert "every 1s" not in frag.text and "hx-get" not in frag.text
    assert f'href="/runs/{run_id}/trades"' in frag.text
    # with a results view installed, the poll that sees `done` redirects there
    views = idle.app.state.views  # type: ignore[attr-defined]
    views.append("results")
    try:
        frag = idle.client.get(f"/jobs/{job_id}/progress", headers={"HX-Request": "true"})
        assert frag.headers["HX-Redirect"] == f"/runs/{run_id}"
        plain = idle.client.get(f"/jobs/{job_id}/progress")
        assert "HX-Redirect" not in plain.headers
    finally:
        views.remove("results")


def test_failed_and_cancelled_jobs_render(idle: World) -> None:
    r = idle.client.post("/run", data=_form())
    job_id = r.headers["location"].rsplit("/", 1)[1]
    _store(idle).update(job_id, status="failed",
                        error={"type": "ValueError", "message": "bad thing"})  # fmt: skip
    page = idle.client.get(f"/jobs/{job_id}")
    assert "ValueError" in page.text and "bad thing" in page.text and "every 1s" not in page.text
    assert idle.client.get("/jobs/not-a-job").status_code == 404
    assert idle.client.get("/jobs/20990101T000000Z-deadbeef/progress").status_code == 404


def test_run_page_lists_recent_jobs(idle: World) -> None:
    r = idle.client.post("/run", data=_form())
    job_id = r.headers["location"].rsplit("/", 1)[1]
    page = idle.client.get("/run")
    assert f'href="/jobs/{job_id}"' in page.text
