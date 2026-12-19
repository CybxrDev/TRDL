"""Data quality view: safe markdown, empty state, report choice, holdout hygiene,
regenerate job. Synthetic report files only."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from trdl.config import Settings, load_settings
from trdl.dashboard import worker as W
from trdl.dashboard.app import create_app
from trdl.dashboard.md import render
from trdl.dashboard.security import CSRF_COOKIE
from trdl.dashboard.views.quality import HIDDEN_TEXT, redact_holdout

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "test-csrf-token-m6-10-quality-0000000"
MOD = "test_dashboard_quality"
LOCK = dt.date(2025, 1, 1)  # default periods

REPORT = """# TRDL data quality report

Generated 2026-12-19T04:49:44+00:00 by `trdl quality report`.

## Headline

| item | value |
|---|---|
| sessions | 2,519 |
| last move | 2025-03-03 |

### Review first

- probable missed split: AAA 2021-01-07→2021-01-08 close 169→82.29
- large unexplained move: BBB 2026-09-30→2026-10-01 close 77.65→12.57

## 1. Sessions

<script>alert("x")</script> <img src=x onerror=alert(1)>
[click](javascript:alert(1)) and [ok](https://example.org/doc)

## 10. EDGAR filings and insider events (M4)

| form | n |
|---|---|
| 8-K | 12 |

### D-028 overnight-session cutoff

Minute seam ok.
"""


def fake_quality(rec: Any, settings: Settings, progress: W.Progress) -> dict[str, Any]:
    progress("build", 1, 1)
    return {"out_dir": "data/reports/quality/x", "headline": {}}


@pytest.fixture
def qs(tmp_path: Path, raw_root: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("TRDL_PERIODS_OVERRIDE", raising=False)
    env = {"TRDL_RAW_ROOT": str(raw_root), "TRDL_DATA_DIR": str(tmp_path / "data")}
    return load_settings(environ=env, project_root=tmp_path)


@pytest.fixture
def client(qs: Settings):
    app = create_app(qs, port=PORT, csrf_token=TOKEN)
    app.state.jobs.handlers["quality_report"] = f"{MOD}:fake_quality"
    c = TestClient(app, base_url=BASE, raise_server_exceptions=False, follow_redirects=False)
    c.cookies.set(CSRF_COOKIE, TOKEN)
    c.app_ = app  # type: ignore[attr-defined]
    yield c
    app.state.jobs.shutdown()


def _write(s: Settings, stamp: str, text: str = REPORT) -> Path:
    d = s.data_dir / "reports" / "quality" / stamp
    d.mkdir(parents=True)
    (d / "quality.md").write_text(text)
    return d


def test_empty_state(client: TestClient) -> None:
    r = client.get("/quality")
    assert r.status_code == 200
    assert "No data quality report yet" in r.text and "Regenerate report" in r.text


def test_report_rendered_safely_with_toc_and_sections(client: TestClient, qs: Settings) -> None:
    _write(qs, "20261219T044944Z")
    t = client.get("/quality").text
    assert "<script>alert" not in t and "&lt;script&gt;" in t
    assert "<img" not in t and "&lt;img" in t
    assert 'href="javascript:' not in t
    assert '<a href="https://example.org/doc">' in t  # ordinary links survive
    assert "<table>" in t and "<td>8-K</td>" in t
    assert 'id="headline"' in t and 'href="#headline"' in t
    assert "EDGAR (M4)</span>" in t and "minute (M5)</span>" in t
    assert "data/reports/quality/20261219T044944Z/quality.md" in t


def test_holdout_dated_lines_hidden(client: TestClient, qs: Settings) -> None:
    _write(qs, "20261219T044944Z")
    t = client.get("/quality").text
    assert "2021-01-07" in t  # pre-lock data stays
    assert "2026-09-30" not in t and "77.65" not in t and "2025-03-03" not in t
    assert HIDDEN_TEXT in t and "2 lines hidden" in t
    assert "2026-12-19T04:49:44" in t  # a wall-clock timestamp is not a session


def test_redact_keeps_table_shape() -> None:
    text = "| a | b | c |\n|---|---|---|\n| 1 | 2025-01-02 | 3 |\n| 1 | 2024-12-31 | 3 |\n"
    out, n = redact_holdout(text, LOCK)
    assert n == 1
    html, _ = render(out)
    assert html.count("<tr>") == 3 and "2024-12-31" in html and "2025-01-02" not in html
    assert redact_holdout("x 2030-01-01", None) == ("x 2030-01-01", 0)
    assert redact_holdout("  - item 2025-06-01 move\n", LOCK)[0].startswith("  - *line hidden")


def test_choose_report_and_legacy_fallback(client: TestClient, qs: Settings) -> None:
    _write(qs, "20261219T044944Z", "# new\n\nnewest report\n")
    _write(qs, "20261218T144708Z", "# old\n\nolder report\n")
    assert "newest report" in client.get("/quality").text
    r = client.get("/quality?report=20261218T144708Z")
    assert r.status_code == 200 and "older report" in r.text
    for bad in ("../../etc", "20261218T144708", "nope", "20991231T000000Z"):
        assert client.get("/quality", params={"report": bad}).status_code == 404


def test_legacy_report(client: TestClient, qs: Settings) -> None:
    (qs.project_root / "reports").mkdir()
    (qs.project_root / "reports" / "data_quality.md").write_text("# legacy\n\nlegacy body\n")
    t = client.get("/quality").text
    assert "legacy body" in t and "reports/data_quality.md" in t


def test_symlinked_report_ignored(client: TestClient, qs: Settings, tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("# secret\n\nsecret body\n")
    d = qs.data_dir / "reports" / "quality" / "20261219T044944Z"
    d.mkdir(parents=True)
    (d / "quality.md").symlink_to(outside)
    t = client.get("/quality").text
    assert "secret body" not in t and "No data quality report yet" in t


def test_regenerate_queues_quality_job(client: TestClient) -> None:
    assert client.post("/quality/regenerate", data={}).status_code == 403  # CSRF
    r = client.post("/quality/regenerate", data={"csrf_token": TOKEN})
    assert r.status_code == 303 and r.headers["location"].startswith("/jobs/")
    job_id = r.headers["location"].rsplit("/", 1)[1]
    jobs = client.app_.state.jobs  # type: ignore[attr-defined]
    rec = jobs.wait(job_id, timeout=60)
    assert rec["kind"] == "quality_report" and rec["status"] == "done"
    t = client.get("/quality").text
    assert f"/jobs/{job_id}" in t  # last regenerate job linked
