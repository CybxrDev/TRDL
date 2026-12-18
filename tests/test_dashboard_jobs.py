"""Job records, validation, worker process, progress, cancel, restart recovery
(T-DASH-API job-lifecycle part). Synthetic data and fake fast jobs only.

The fake handlers below run inside the spawned worker process (imported by module name; the
spawned child inherits ``sys.path``)."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_engine import LA_SESS, START, build, random_mkt

from trdl.config import Settings, load_settings
from trdl.dashboard import jobs as J
from trdl.dashboard import worker as W
from trdl.dashboard.app import create_app
from trdl.dashboard.security import CSRF_COOKIE
from trdl.safeguards.runlog import RunLog

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "test-csrf-token-jobs-0123456789ab"
HDR = {"X-CSRF-Token": TOKEN}
MOD = __name__

RULE = """name: dip_job
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close < sma(20) * 0.95
  rank by close / sma(20) asc
exit: gain > 6% or loss > 3% or held >= 5d
size: 10% of equity
"""

# --------------------------------------------------------------------------- fake handlers


def fake_fast(rec: Mapping[str, Any], settings: Settings, progress: W.Progress) -> dict[str, Any]:
    for i in range(3):
        progress("step", i, 3, f"item {i}")
    progress("step", 3, 3)
    return {"echo": rec["kind"], "data_dir_ok": settings.data_dir.is_absolute()}


def fake_loop(rec: Mapping[str, Any], settings: Settings, progress: W.Progress) -> dict[str, Any]:
    for i in range(10_000):  # cooperative: reacts to cancel through the progress hook
        progress("loop", i, 10_000)
        time.sleep(0.01)
    return {}


def fake_stuck(rec: Mapping[str, Any], settings: Settings, progress: W.Progress) -> dict[str, Any]:
    progress("stuck", 0, 1)
    time.sleep(120)  # never checks the cancel flag
    return {}


def fake_fail(rec: Mapping[str, Any], settings: Settings, progress: W.Progress) -> dict[str, Any]:
    raise RuntimeError("boom key=SUPERSECRETVALUE")


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "rules" / "user").mkdir(parents=True)
    (tmp_path / "rules" / "user" / "dip_job.trdl").write_text(RULE)
    return tmp_path


@pytest.fixture
def psettings(project: Path, raw_root: Path) -> Settings:
    env = {"TRDL_RAW_ROOT": str(raw_root), "TRDL_DATA_DIR": str(project / "data")}
    return load_settings(environ=env, project_root=project)


def mgr(settings: Settings, **kw: Any) -> J.JobManager:
    return J.JobManager.for_settings(settings, **kw)


@pytest.fixture
def client(psettings: Settings):
    app = create_app(psettings, port=PORT, csrf_token=TOKEN)
    c = TestClient(app, base_url=BASE, raise_server_exceptions=False, follow_redirects=False)
    c.cookies.set(CSRF_COOKIE, TOKEN)
    yield c
    app.state.jobs.shutdown()


def _no_thread(m: J.JobManager) -> J.JobManager:
    m._ensure_thread = lambda: None  # type: ignore[method-assign]  # nothing dispatched
    return m


# --------------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "period",
    ["holdout", "HOLDOUT", "2024-06-01..2025-01-02", {"start": "2025-01-01", "end": "2025-03-01"}],
)
def test_holdout_periods_refused(psettings: Settings, period: Any) -> None:
    with pytest.raises(J.HoldoutRefused):
        J.build_record(psettings, "backtest", "dip_job.trdl", None, period)


def test_holdout_eval_kind_refused(psettings: Settings) -> None:
    with pytest.raises(J.HoldoutRefused):
        J.build_record(psettings, "holdout_eval", "dip_job.trdl", None, "dev")


def test_period_aliases_and_ranges(psettings: Settings) -> None:
    assert J.check_period("validation") == "val"
    assert J.check_period("dev") == "dev"
    assert J.check_period("research") == "research"
    assert J.check_period({"start": "2020-01-01", "end": "2020-06-30"}) == "2020-01-01..2020-06-30"
    for bad in ("", None, "2020-13-01..2020-12-01", "2021-01-01..2020-01-01", "nope"):
        with pytest.raises(J.InvalidJob):
            J.check_period(bad)


def test_record_validation(psettings: Settings) -> None:
    rec = J.build_record(psettings, "backtest", "dip_job.trdl", "dip=0.9", "dev")
    assert rec["status"] == "queued" and rec["params"] == {"dip": "0.9"}
    assert rec["rule_sha256"] and rec["rule_source"] == RULE
    assert J.JOB_ID_RE.fullmatch(rec["job_id"])
    for args in [
        ("nope", None, None, None),
        ("backtest", "missing.trdl", None, "dev"),
        ("backtest", "../x.trdl", None, "dev"),
        ("eval", "dip_job.trdl", None, "dev"),
        ("runs_verify", None, None, "dev"),
        ("backtest", "dip_job.trdl", "garbage", "dev"),
    ]:
        with pytest.raises(J.InvalidJob):
            J.build_record(psettings, *args)


def test_job_ids_are_not_paths(psettings: Settings) -> None:
    store = J.JobStore(psettings.data_dir / "dashboard" / "jobs")
    for bad in ("../x", "a/b", "x.json", ""):
        with pytest.raises(J.JobNotFound):
            store.path(bad)


# --------------------------------------------------------------------------- progress hook


def test_progress_throttled_and_cancel_flag(psettings: Settings) -> None:
    m = _no_thread(mgr(psettings))
    rec = m.submit("runs_verify")
    now = [0.0]
    p = W.Progress(m.store, rec["job_id"], 0.5, clock=lambda: now[0])
    p("a", 0, 10)
    for i in range(1, 6):
        now[0] += 0.1
        p("a", i, 10)
    assert p.writes == 2  # t=0 and t=0.5
    assert m.store.read(rec["job_id"])["progress"]["done"] == 5
    now[0] += 0.1
    p("a", 6, 10)
    p.flush()
    assert m.store.read(rec["job_id"])["progress"]["done"] == 6
    m.store.cancel_flag(rec["job_id"]).touch()
    with pytest.raises(W.JobCancelled):
        p("a", 7, 10)


# --------------------------------------------------------------------------- lifecycle (spawn)


def test_lifecycle_queued_running_done(psettings: Settings) -> None:
    m = mgr(psettings, handlers={"runs_verify": f"{MOD}:fake_fast"}, throttle=0.0)
    try:
        rec = m.submit("runs_verify")
        assert rec["status"] == "queued"
        seen = set()
        end = time.monotonic() + 60
        while time.monotonic() < end:
            st = m.get(rec["job_id"])["status"]
            seen.add(st)
            if st in J.TERMINAL:
                break
            time.sleep(0.01)
        done = m.get(rec["job_id"])
        assert done["status"] == "done", done
        assert "running" in seen
        assert done["result"] == {"echo": "runs_verify", "data_dir_ok": True}
        assert done["progress"] == {"phase": "step", "done": 3, "total": 3, "message": ""}
        assert done["started_utc"] and done["finished_utc"]
        # A second job reuses the same single worker process (FIFO).
        a, b = m.submit("runs_verify"), m.submit("runs_verify")
        assert m.wait(a["job_id"])["status"] == "done"
        assert m.wait(b["job_id"])["status"] == "done"
        assert m.get(a["job_id"])["finished_utc"] <= m.get(b["job_id"])["started_utc"]
    finally:
        m.shutdown()


def test_cancel_cooperative_and_queued(psettings: Settings) -> None:
    m = mgr(psettings, handlers={"runs_verify": f"{MOD}:fake_loop"}, throttle=0.0)
    try:
        a = m.submit("runs_verify")
        b = m.submit("runs_verify")
        assert m.cancel(b["job_id"])["status"] == "cancelled"  # still queued
        end = time.monotonic() + 60
        while m.get(a["job_id"])["progress"]["phase"] != "loop" and time.monotonic() < end:
            time.sleep(0.02)
        m.cancel(a["job_id"])
        rec = m.wait(a["job_id"], timeout=10)
        assert rec["status"] == "cancelled"
        assert "terminated" not in rec["progress"].get("message", "")
        assert not m.store.cancel_flag(a["job_id"]).exists()
        assert m.get(b["job_id"])["started_utc"] is None
    finally:
        m.shutdown()


def test_cancel_hard_terminates_unresponsive_worker(psettings: Settings) -> None:
    m = mgr(
        psettings,
        handlers={"runs_verify": f"{MOD}:fake_stuck", "check_data": f"{MOD}:fake_fast"},
        cancel_grace=0.5,
        throttle=0.0,
    )
    try:
        a = m.submit("runs_verify")
        end = time.monotonic() + 60
        while m.get(a["job_id"])["progress"]["phase"] != "stuck" and time.monotonic() < end:
            time.sleep(0.02)
        m.cancel(a["job_id"])
        rec = m.wait(a["job_id"], timeout=10)
        assert rec["status"] == "cancelled"
        assert "terminated" in rec["progress"]["message"]
        b = m.submit("check_data")  # pool recreated
        assert m.wait(b["job_id"], timeout=60)["status"] == "done"
    finally:
        m.shutdown()


def test_failure_is_scrubbed(psettings: Settings) -> None:
    m = mgr(
        psettings,
        handlers={"runs_verify": f"{MOD}:fake_fail"},
        scrub=lambda x: str(x).replace("SUPERSECRETVALUE", "***"),
    )
    try:
        rec = m.wait(m.submit("runs_verify")["job_id"], timeout=60)
        assert rec["status"] == "failed"
        assert rec["error"] == {"type": "RuntimeError", "message": "boom key=***"}
        raw = m.store.path(rec["job_id"]).read_text()
        assert "SUPERSECRETVALUE" not in raw
    finally:
        m.shutdown()


def test_interrupted_on_restart(psettings: Settings) -> None:
    m = _no_thread(mgr(psettings))
    a, b = m.submit("runs_verify"), m.submit("check_data")
    m.store.update(b["job_id"], status="running")
    c = m.submit("runs_verify")
    m.cancel(c["job_id"])
    m2 = mgr(psettings)
    assert sorted(m2.interrupted) == sorted([a["job_id"], b["job_id"]])
    assert m2.get(a["job_id"])["status"] == "interrupted"
    assert m2.get(b["job_id"])["status"] == "interrupted"
    assert m2.get(c["job_id"])["status"] == "cancelled"


def test_queue_limit(psettings: Settings) -> None:
    m = _no_thread(mgr(psettings))
    for _ in range(J.MAX_QUEUE):
        m.submit("runs_verify")
    with pytest.raises(J.QueueFull):
        m.submit("runs_verify")
    assert len(m.list()) == J.MAX_QUEUE


# --------------------------------------------------------------------------- API


def test_api_submit_validation_holdout_and_queue(client: TestClient) -> None:
    jobs = client.app.state.jobs  # type: ignore[attr-defined]
    _no_thread(jobs)
    r = client.post(
        "/api/jobs",
        json={"kind": "backtest", "rule_name": "dip_job.trdl", "period": "holdout"},
        headers=HDR,
    )
    assert r.status_code == 403
    r = client.post(
        "/api/jobs", json={"kind": "holdout_eval", "rule_name": "dip_job.trdl"}, headers=HDR
    )
    assert r.status_code == 403
    r = client.post(
        "/api/jobs",
        data={
            "kind": "backtest",
            "rule_name": "dip_job.trdl",
            "period": "2024-01-01..2025-06-30",
            "csrf_token": TOKEN,
        },
    )
    assert r.status_code == 403
    assert jobs.list() == []  # nothing queued or written
    assert client.post("/api/jobs", json={"kind": "bogus"}, headers=HDR).status_code == 422
    assert client.post("/api/jobs", json={"kind": "runs_verify"}).status_code == 403  # no CSRF
    ids = []
    for _ in range(J.MAX_QUEUE):
        r = client.post(
            "/api/jobs",
            json={"kind": "backtest", "rule_name": "dip_job.trdl", "period": "validation"},
            headers=HDR,
        )
        assert r.status_code == 202 and r.json()["status"] == "queued"
        ids.append(r.json()["job_id"])
    r = client.post("/api/jobs", json={"kind": "runs_verify"}, headers=HDR)
    assert r.status_code == 429
    got = client.get(f"/api/jobs/{ids[0]}").json()
    assert got["period"] == "val" and "rule_source" not in got
    assert client.get("/api/jobs/../../etc").status_code == 404
    assert client.get("/api/jobs/20250101T000000Z-deadbeef").status_code == 404
    r = client.post(f"/jobs/{ids[0]}/cancel", headers={**HDR, "accept": "application/json"})
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    assert len(client.get("/api/jobs").json()["jobs"]) == J.MAX_QUEUE


def test_app_start_marks_interrupted(psettings: Settings) -> None:
    m = _no_thread(mgr(psettings))
    a = m.submit("runs_verify")
    app = create_app(psettings, port=PORT, csrf_token=TOKEN)
    try:
        assert app.state.jobs.get(a["job_id"])["status"] == "interrupted"
    finally:
        app.state.jobs.shutdown()


# --------------------------------------------------------------------------- real handlers


def test_backtest_and_eval_handlers_use_evaluator(settings: Settings) -> None:
    """In-process: the real handlers on the synthetic store (no holdout dates)."""
    m = random_mkt(LA_SESS, seed=11)
    build(settings, m)
    period = f"{m.d(START).isoformat()}..{m.d(-1).isoformat()}"
    store = J.JobStore(settings.data_dir / "dashboard" / "jobs")
    rec = {
        "job_id": J.new_job_id(),
        "kind": "backtest",
        "rule_name": "dip_job.trdl",
        "rule_source": RULE,
        "rule_sha256": hashlib.sha256(RULE.encode()).hexdigest(),
        "params": {},
        "period": period,
        "progress": {},
    }
    store.write(rec)
    p = W.Progress(store, rec["job_id"], 0.0)
    out = W.backtest(rec, settings, p)
    runs = RunLog.from_settings(settings).list_runs()
    assert [r.run_id for r in runs] == [out["run_id"]] and runs[0].run_kind == "backtest"
    assert store.read(rec["job_id"])["progress"]["phase"] == "done"

    # A record whose source does not match its hash is refused.
    with pytest.raises(ValueError, match="rule_sha256"):
        W.backtest({**rec, "rule_sha256": "0" * 64}, settings, p)
    # Holdout defence in depth: the evaluator refuses even if a record were forged.
    from trdl.safeguards.holdout import HoldoutError

    with pytest.raises(HoldoutError):
        W.backtest({**rec, "period": "2024-12-01..2025-02-01"}, settings, p)
    with pytest.raises(HoldoutError):
        W.holdout_eval(rec, settings, p)


def test_eval_handler_calls_run_full_like_the_cli(settings: Settings, monkeypatch) -> None:
    """research_eval = eval.full.run_full + write_report + record_eval (the `trdl eval full`
    path); run_full's text progress is mapped to (phase, done, total); cancel raises inside."""
    from trdl.eval import full, report

    calls: dict[str, Any] = {}

    class FakeVerdict:
        verdict = "REJECT"

        def one_line(self) -> str:
            return "FAIL: C2"

    class FakeFE:
        eval_id = "ev-1"
        main = type("M", (), {"run_id": "run-1"})()
        verdict = FakeVerdict()

    def fake_run_full(rule, settings_, config, *, code_version, progress):  # noqa: ANN001
        calls["rule"], calls["params"] = rule, dict(config.params)
        calls["research"] = config.research
        for step in W.EVAL_STEPS:
            progress(f"{step} …")
            progress(f"{step} done in 1s")
        return FakeFE()

    monkeypatch.setattr(full, "run_full", fake_run_full)
    monkeypatch.setattr(
        report, "write_report", lambda fe, out: calls.setdefault("out", out) and "sha"
    )
    monkeypatch.setattr(report, "record_eval", lambda *a: calls.setdefault("recorded", True))
    store = J.JobStore(settings.data_dir / "dashboard" / "jobs")
    rec = {
        "job_id": J.new_job_id(),
        "kind": "eval",
        "rule_name": "dip_job.trdl",
        "rule_source": RULE,
        "rule_sha256": hashlib.sha256(RULE.encode()).hexdigest(),
        "params": {"dip": "0.9"},
        "period": "research",
        "progress": {},
    }
    store.write(rec)
    seen: list[tuple[str, int, int]] = []

    class Spy(W.Progress):
        def __call__(self, phase: str, done: int, total: int, message: str = "") -> None:
            seen.append((phase, done, total))
            super().__call__(phase, done, total, message)

    out = W.research_eval(rec, settings, Spy(store, rec["job_id"], 0.0))
    assert out == {"eval_id": "ev-1", "run_id": "run-1", "verdict": "REJECT",
                   "verdict_line": "FAIL: C2", "report_sha256": "sha"}  # fmt: skip
    assert calls["rule"] == RULE and calls["params"] == {"dip": "0.9"}
    assert calls["research"] == "research" and calls["recorded"]
    assert Path(calls["out"]).name == "ev-1"
    dones = [d for _, d, _ in seen]
    assert dones == sorted(dones) and seen[-1] == ("report", 6, 6)
    assert store.read(rec["job_id"])["progress"]["phase"] == "report"
    store.cancel_flag(rec["job_id"]).touch()
    with pytest.raises(W.JobCancelled):
        W.research_eval(rec, settings, Spy(store, rec["job_id"], 0.0))
    with pytest.raises(ValueError, match="research"):
        W.research_eval({**rec, "period": "dev"}, settings, Spy(store, rec["job_id"], 0.0))
