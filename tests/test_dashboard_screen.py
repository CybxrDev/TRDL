"""Stage-1 screen job + pages (`trdl eval screen` in the dashboard). Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_engine import LA_SESS, START, build, clean, random_mkt
from test_eval_runner import SMA_DIP

from trdl.config import Settings, load_settings
from trdl.dashboard import jobs as J
from trdl.dashboard import worker as W
from trdl.dashboard.app import create_app
from trdl.dashboard.security import CSRF_COOKIE
from trdl.eval import screen as S
from trdl.safeguards.runlog import RunLog

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "test-csrf-token-m6-screen-0000000000"
MOD = "test_dashboard_screen"


def fake_screen(rec: Any, settings: Settings, progress: W.Progress) -> dict[str, Any]:
    return {"screen_id": "sc-20260101T000000Z-abcdef", "run_id": "r", "verdict": "FAIL"}


@pytest.fixture
def sw(tmp_path: Path, raw_root: Path, monkeypatch: pytest.MonkeyPatch):
    env = {"TRDL_RAW_ROOT": str(raw_root), "TRDL_DATA_DIR": str(tmp_path / "data")}
    s = load_settings(environ=env, project_root=tmp_path)
    (tmp_path / "rules" / "user").mkdir(parents=True)
    (tmp_path / "rules" / "user" / "sma_dip.trdl").write_text(SMA_DIP)
    m = random_mkt(LA_SESS, seed=11)
    build(s, m)
    monkeypatch.setenv(
        "TRDL_PERIODS_OVERRIDE",
        json.dumps({"dev": [str(m.d(START)), "2024-03-28"], "val": ["2024-04-01", "2024-12-31"],
                    "reason": "synthetic screen test"}),
    )  # fmt: skip
    app = create_app(s, port=PORT, csrf_token=TOKEN)
    c = TestClient(app, base_url=BASE, raise_server_exceptions=False, follow_redirects=False)
    c.cookies.set(CSRF_COOKIE, TOKEN)
    yield s, c, app
    app.state.jobs.shutdown()


def test_screen_job_validation(sw) -> None:
    s = sw[0]
    rec = J.build_record(s, "screen", "sma_dip.trdl", None, "dev")
    assert rec["kind"] == "screen" and rec["period"] == "dev"
    with pytest.raises(J.InvalidJob, match="development"):
        J.build_record(s, "screen", "sma_dip.trdl", None, "validation")
    with pytest.raises(J.HoldoutRefused):
        J.build_record(s, "screen", "sma_dip.trdl", None, "holdout")


def test_run_form_queues_dev_screen(sw) -> None:
    s, c, app = sw
    app.state.jobs.handlers["screen"] = f"{MOD}:fake_screen"
    assert "Stage-1 screen" in c.get("/run").text
    # The period is forced to dev whatever the form says.
    r = c.post("/run", data={"csrf_token": TOKEN, "kind": "screen", "rule_name": "sma_dip.trdl",
                             "period": "validation"})  # fmt: skip
    assert r.status_code == 303
    job_id = r.headers["location"].rsplit("/", 1)[1]
    rec = app.state.jobs.wait(job_id, timeout=60)
    assert rec["kind"] == "screen" and rec["period"] == "dev" and rec["status"] == "done"
    page = c.get(f"/jobs/{job_id}/progress", headers={"HX-Request": "true"})
    assert page.headers.get("HX-Redirect") == "/screens/sc-20260101T000000Z-abcdef"


def test_screen_handler_and_pages(sw, monkeypatch: pytest.MonkeyPatch) -> None:
    s, c, _ = sw
    real = S.run_screen
    monkeypatch.setattr(
        S, "run_screen", lambda *a, **kw: real(*a, **{**kw, "seeds": 20, "code_version": clean})
    )
    store = J.JobStore(s.data_dir / "dashboard" / "jobs")
    rec = J.build_record(s, "screen", "sma_dip.trdl", "dip=0.94", "dev")
    rec["status"] = "running"
    store.write(rec)
    out = W.screen(rec, s, W.Progress(store, rec["job_id"], 0.0))
    assert out["verdict"] == "FAIL" and "S5" in out["verdict_line"]  # 20 seeds < 50
    assert store.read(rec["job_id"])["progress"]["phase"] == "write"
    main = RunLog.from_settings(s).get_run(out["run_id"])
    assert main is not None and main.counts_as_trial and main.period_name == "dev"
    with pytest.raises(ValueError, match="development"):
        W.screen({**rec, "period": "val"}, s, W.Progress(store, rec["job_id"], 0.0))

    sid = out["screen_id"]
    lst = c.get("/screens").text
    assert sid in lst and "matches" in lst and "dip=0.94" in lst
    t = c.get(f"/screens/{sid}").text
    assert t.index("SCREEN FAIL") < t.index("Sharpe (dev, ann.)")  # verdict before numbers
    assert t.index("Not passed") < t.index("tile-value")
    assert all(f"<strong>{i}</strong>" in t for i in ("S1", "S2", "S3", "S4", "S5", "S6"))
    assert f"/runs/{out['run_id']}/trades" in t and "does not match" not in t
    assert "Legacy criteria" not in t and "legacy criteria" not in lst

    # A record judged under the pre-D-074 tool thresholds is labelled legacy.
    lp = s.data_dir / "evals" / sid / S.SCREEN_FILE
    legacy = json.loads(lp.read_text())
    good = lp.read_text()
    lp.write_text(json.dumps({**legacy, "criteria": {"s1_min_trades": 100}}))
    assert "Legacy criteria" in c.get(f"/screens/{sid}").text
    assert "legacy criteria" in c.get("/screens").text
    lp.write_text(good)

    # A record that no longer matches the run log is flagged.
    p = s.data_dir / "evals" / sid / S.SCREEN_FILE
    data = json.loads(p.read_text())
    data["main_results_hash"] = "0" * 64
    p.write_text(json.dumps(data))
    assert "does not match the run log" in c.get(f"/screens/{sid}").text
    assert "mismatch" in c.get("/screens").text

    for bad in ("sc-x", "sc-..%2Fx", "sc-20260101T000000Z-zzzzzz", "ev-20260101T000000Z-abcdef"):
        assert c.get(f"/screens/{bad}").status_code == 404


def test_screens_empty_state(sw) -> None:
    t = sw[1].get("/screens").text
    assert "No screens yet" in t and 'name="kind" value="screen"' in t


def test_screen_page_renders_fail_fast_record(sw, monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    s, c, _ = sw

    def boom(*_a, **_kw):
        raise AssertionError("baselines must not run")

    monkeypatch.setattr("trdl.eval.baselines.run_baselines", boom)
    log = RunLog.from_settings(s)
    crit = dataclasses.replace(S.ScreenCriteria(), s2_min_sharpe=99.0)
    res = S.run_screen(SMA_DIP, s, seeds=50,
                       criteria=crit, code_version=clean, runlog=log, fail_fast=True)  # fmt: skip
    # judged under non-default criteria ⇒ write with the default ones so it is not "legacy"
    res = dataclasses.replace(res, criteria=S.ScreenCriteria())
    S.write_screen(res, log, s)
    sid = res.screen_id
    assert sid in c.get("/screens").text
    t = c.get(f"/screens/{sid}").text
    assert "SCREEN FAIL" in t and "not run (fail-fast: S2" in t
    assert "skipped (fail-fast: S2" in t
