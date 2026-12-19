"""T-DASH-SMOKE: every dashboard page on a synthetic world built by the library
(tests/dash_world.py: dev backtest job + run, research eval, screen, two frozen candidates —
one locked, one with its holdout evaluation done — and a quality report)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from dash_world import LOCK, RULE_NAME, World, build_world
from fastapi.testclient import TestClient
from test_engine import clean

from trdl.dashboard.app import create_app
from trdl.dashboard.security import CSRF_COOKIE

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "test-csrf-token-m6-11-smoke-00000000"


@pytest.fixture(scope="module")
def smoke(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("smoke")
    with pytest.MonkeyPatch.context() as mp:
        for var in ("TRDL_RAW_ROOT", "TRDL_DATA_DIR", "TRDL_PERIODS_OVERRIDE",
                    "MASSIVE_API_KEY", "SEC_USER_AGENT"):  # fmt: skip
            mp.delenv(var, raising=False)
        mp.setenv("TRDL_ENV_FILE", str(root / "empty.env"))
        (root / "empty.env").write_text("")
        w = build_world(root)
        app = create_app(w.settings, port=PORT, csrf_token=TOKEN)
        app.state.code_version = clean
        c = TestClient(app, base_url=BASE, raise_server_exceptions=False, follow_redirects=False)
        c.cookies.set(CSRF_COOKIE, TOKEN)
        yield w, c
        app.state.jobs.shutdown()


def pages(w: World) -> list[tuple[str, list[str]]]:
    """(path, key headings/texts that must appear)."""
    return [
        ("/", ["Dashboard", "Rules", "Holdout"]),
        ("/rules", [RULE_NAME]),
        (f"/rules/{RULE_NAME}", ["dip_world"]),
        ("/run", ["Run a backtest or evaluation", "Before you run", "Stage-1 screen"]),
        (f"/jobs/{w.backtest_job}", ["Backtest", "Progress"]),
        (f"/evals/{w.eval_id}", ["Criteria", "Sharpe (R, ann.)"]),
        (f"/runs/{w.backtest_run}", ["NO VERDICT"]),
        (f"/runs/{w.backtest_run}/trades", ["Trades"]),
        (f"/runs/{w.backtest_run}/trades/1", ["Raw"]),
        ("/trials", ["Trial history", "DSR hurdle"]),
        ("/screens", ["Stage-1 screens", w.screen_id]),
        (f"/screens/{w.screen_id}", ["SCREEN", "Screen criteria"]),
        ("/holdout", ["Holdout", w.locked_hash[:12], w.done_hash[:12]]),
        (
            f"/holdout/{w.locked_hash}",
            ["Unlock the holdout", f"UNLOCK {w.locked_hash[:12]}", "Frozen candidates"],
        ),  # fmt: skip
        (f"/holdout/{w.done_hash}", ["Holdout criteria", "Final report"]),
        ("/quality", ["Data quality", "Contents", "EDGAR (M4)"]),
        ("/settings", ["Settings"]),
    ]


EXTERNAL = re.compile(r"<(?:script[^>]*\ssrc|link[^>]*\shref)=\"(?:https?:)?//", re.I)


def test_t_dash_smoke_every_page(smoke) -> None:
    w, c = smoke
    for path, keys in pages(w):
        r = c.get(path)
        assert r.status_code == 200, (path, r.status_code, r.text[:300])
        assert "Traceback" not in r.text, path
        assert not EXTERNAL.search(r.text), path
        for k in keys:
            assert k in r.text, (path, k)
        assert "<h1" in r.text, path
    h = c.get("/healthz")
    assert h.status_code == 200 and h.json()["ok"] is True


def test_static_content_types(smoke) -> None:
    _, c = smoke
    for path, ctype in (
        ("/static/app.css", "text/css"),
        ("/static/app.js", "javascript"),
        ("/static/htmx.min.js", "javascript"),
    ):
        r = c.get(path)
        assert r.status_code == 200 and ctype in r.headers["content-type"], path


def test_holdout_dates_only_on_the_completed_holdout_page(smoke) -> None:
    """D-005: no page of a non-holdout object shows a session ≥ the lock (wall-clock
    timestamps aside); the completed holdout evaluation page may."""
    w, c = smoke

    def holdout_dates(text: str) -> list[str]:
        for label in (f"from {LOCK.isoformat()}", f"lock ({LOCK.isoformat()})"):
            text = text.replace(label, "")  # the lock date itself is a label, not data
        found = re.findall(r"\b(20\d\d-\d\d-\d\d)(?![T\d])", text)
        return sorted({d for d in found if LOCK.isoformat() <= d <= "2025-02-28"})

    for path in (f"/runs/{w.backtest_run}", f"/runs/{w.backtest_run}/trades",
                 f"/runs/{w.backtest_run}/trades/1", f"/evals/{w.eval_id}",
                 f"/screens/{w.screen_id}", "/quality", f"/holdout/{w.locked_hash}"):  # fmt: skip
        assert holdout_dates(c.get(path).text) == [], path
    assert holdout_dates(c.get(f"/holdout/{w.done_hash}").text)  # allowed there


def test_writes_stay_out_of_raw_root(smoke) -> None:
    w, _ = smoke
    raw: Path = w.settings.raw_root
    assert not any(raw.rglob("*"))
