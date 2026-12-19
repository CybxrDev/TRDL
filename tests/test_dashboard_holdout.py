"""Holdout page + typed-confirmation unlock (T-DASH-HO).

Synthetic market and research rows as in tests/test_holdout_flow.py; freeze / unlock /
run_holdout are the holdout-flow library functions. `clean` stands in for a clean git tree."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_engine import HO_SESS, build, clean, random_mkt
from test_eval_regimes import _with_spy
from test_eval_runner import SMA_DIP
from test_holdout_flow import dirty, research_eval

from trdl.config import Settings
from trdl.dashboard import jobs as J
from trdl.dashboard import worker as W
from trdl.dashboard.app import create_app
from trdl.dashboard.security import CSRF_COOKIE
from trdl.dashboard.views import holdout as HV
from trdl.eval import holdout_flow
from trdl.eval.holdout_flow import freeze, unlock
from trdl.safeguards.holdout import HoldoutError
from trdl.safeguards.runlog import RunLog

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "test-csrf-token-m6-09-holdout-000000"
MOD = "test_dashboard_holdout"
SRC = Path(__file__).resolve().parents[1] / "src" / "trdl"


def fake_holdout(rec: Any, settings: Settings, progress: W.Progress) -> dict[str, Any]:
    """Stands in for the (slow) real holdout handler inside the spawned worker."""
    progress("holdout strategy run", 0, 2)
    return {"holdout_eval_id": "ho-fake", "strategy_hash": rec["strategy_hash"]}


@pytest.fixture
def hw(settings: Settings, tmp_path: Path):
    """Two frozen candidates (A default params, B dip=0.94) and a client."""
    m = random_mkt(HO_SESS, n=12, seed=7)
    _with_spy(m)
    build(settings, m)
    rule = tmp_path / "rule.trdl"
    rule.write_text(SMA_DIP)
    log = RunLog.from_settings(settings)
    a = research_eval(settings, log, m, rule, "PROMISING", "ev-a")
    freeze(rule, settings, "ev-a", runlog=log, code_version=clean)
    b = research_eval(settings, log, m, rule, "PROMISING", "ev-b", {"dip": "0.94"})
    freeze(rule, settings, "ev-b", {"dip": "0.94"}, runlog=log, code_version=clean)
    app = create_app(settings, port=PORT, csrf_token=TOKEN)
    app.state.code_version = clean
    app.state.jobs.handlers["holdout_eval"] = f"{MOD}:fake_holdout"
    c = TestClient(app, base_url=BASE, raise_server_exceptions=False, follow_redirects=False)
    c.cookies.set(CSRF_COOKIE, TOKEN)
    yield {"a": a, "b": b, "c": c, "app": app, "log": log, "settings": settings}
    app.state.jobs.shutdown()


def _form(h: str, **kw: str) -> dict[str, str]:
    f = {
        "csrf_token": TOKEN,
        "confirm": f"UNLOCK {h[:12]}",
        "reason": "frozen after research eval, unlocking once",
        "ack": "yes",
    }
    f.update(kw)
    return {k: v for k, v in f.items() if v is not None}


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Counts calls into the library `unlock` (the view imports it at call time)."""
    calls: list[tuple] = []
    real = holdout_flow.unlock

    def wrapped(*a: Any, **kw: Any) -> Any:
        calls.append((a, kw))
        return real(*a, **kw)

    monkeypatch.setattr(holdout_flow, "unlock", wrapped)
    return calls


def _ho_jobs(hw: dict) -> list[dict]:
    return [j for j in hw["app"].state.jobs.list(100) if j["kind"] == "holdout_eval"]


def test_list_and_detail_show_frozen_candidates_and_trial_counts(hw: dict) -> None:
    c, a, b = hw["c"], hw["a"], hw["b"]
    r = c.get("/holdout")
    assert r.status_code == 200
    assert a[:12] in r.text and b[:12] in r.text and r.text.count("locked</span>") >= 2
    assert "Review / unlock" in r.text
    d = c.get(f"/holdout/{a}")
    assert d.status_code == 200
    t = d.text
    assert f"UNLOCK {a[:12]}" in t and HV.CHECKBOX_TEXT in t and 'name="ack"' in t
    assert "Frozen candidates" in t and f"/holdout/{b}" in t  # the other candidate listed
    assert re.search(r"Trials at freeze \(N<sub>raw</sub>\)</dt><dd><strong>\d+", t)
    assert "clean code tree" in t
    # The phrase is shown but never pre-filled
    assert re.search(r'name="confirm" value=""', t)
    assert c.get("/holdout/" + "0" * 64).status_code == 404
    assert c.get("/holdout/../../etc").status_code == 404
    assert c.get("/holdout/ABC").status_code == 404


@pytest.mark.parametrize(
    "bad",
    [
        {"confirm": "unlock {p}"},
        {"confirm": "UNLOCK {p} "},
        {"confirm": " UNLOCK {p}"},
        {"confirm": "UNLOCK {other}"},
        {"confirm": "UNLOCK"},
        {"confirm": None},
        {"reason": "x" * 19},
        {"reason": "   short reason     \n   "},
        {"ack": None},
        {"ack": "on"},
    ],
)
def test_unlock_requires_phrase_reason_and_checkbox(hw: dict, spy: list, bad: dict) -> None:
    a, b = hw["a"], hw["b"]
    kw = {
        k: (v.format(p=a[:12], other=b[:12]) if isinstance(v, str) else v) for k, v in bad.items()
    }
    r = hw["c"].post(f"/holdout/{a}/unlock", data=_form(a, **kw))
    assert r.status_code == 422 and "Not unlocked." in r.text
    assert spy == [] and hw["log"].list_unlocks() == [] and _ho_jobs(hw) == []


def test_unlock_needs_csrf(hw: dict, spy: list) -> None:
    a = hw["a"]
    form = _form(a)
    form.pop("csrf_token")
    assert hw["c"].post(f"/holdout/{a}/unlock", data=form).status_code == 403
    assert spy == [] and hw["log"].list_unlocks() == []


def test_library_refusal_shown_verbatim(hw: dict, spy: list) -> None:
    a = hw["a"]
    hw["app"].state.code_version = dirty
    r = hw["c"].post(f"/holdout/{a}/unlock", data=_form(a))
    assert r.status_code == 409
    with pytest.raises(HoldoutError) as e:
        unlock(hw["settings"], a, "reason", runlog=hw["log"], code_version=dirty)
    assert str(e.value) in r.text.replace("&#39;", "'")  # verbatim
    assert len(spy) == 1 and hw["log"].list_unlocks() == [] and _ho_jobs(hw) == []


def test_unlock_once_queues_exactly_one_job_and_second_attempt_refused(hw: dict, spy: list) -> None:
    c, a = hw["c"], hw["a"]
    r = c.post(f"/holdout/{a}/unlock", data=_form(a))
    assert r.status_code == 303 and r.headers["location"].startswith("/jobs/")
    assert len(spy) == 1
    (ul,) = hw["log"].list_unlocks()
    assert ul.strategy_hash == a and ul.reason == "frozen after research eval, unlocking once"
    assert ul.code_git_sha == clean().sha
    jobs = _ho_jobs(hw)
    assert len(jobs) == 1
    job = jobs[0]
    assert job["strategy_hash"] == a and job["unlock_id"] == ul.unlock_id
    assert r.headers["location"] == f"/jobs/{job['job_id']}"
    done = hw["app"].state.jobs.wait(job["job_id"], timeout=60)
    assert done["status"] == "done", done
    page = c.get(f"/jobs/{job['job_id']}")
    assert page.status_code == 200 and f"/holdout/{a}" in page.text
    assert "cannot be cancelled here" not in page.text  # terminal: no cancel at all

    # Second attempt: refused before the library is called; still one unlock, one job.
    r2 = c.post(f"/holdout/{a}/unlock", data=_form(a))
    assert r2.status_code == 409 and "already exists" in r2.text
    assert len(spy) == 1 and len(hw["log"].list_unlocks()) == 1 and len(_ho_jobs(hw)) == 1
    # The detail page no longer offers the form.
    d = c.get(f"/holdout/{a}")
    assert 'action="/holdout/' not in d.text and "Holdout evaluation job done" in d.text


def test_unlocked_elsewhere_gets_library_refusal_and_no_job(hw: dict, spy: list) -> None:
    b = hw["b"]
    unlock(hw["settings"], b, "unlocked on the command line", runlog=hw["log"],
           code_version=clean)  # fmt: skip
    d = hw["c"].get(f"/holdout/{b}")
    assert "outside the dashboard" in d.text and 'action="/holdout/' not in d.text
    r = hw["c"].post(f"/holdout/{b}/unlock", data=_form(b))
    assert r.status_code == 409 and f"holdout already unlocked for strategy hash {b}" in r.text
    assert len(spy) == 1 and _ho_jobs(hw) == []


def test_no_other_route_can_start_a_holdout_job(hw: dict) -> None:
    c, a = hw["c"], hw["a"]
    hdr = {"X-CSRF-Token": TOKEN}
    for body in (
        {"kind": "holdout_eval"},
        {"kind": "holdout_eval", "strategy_hash": a},
        {"kind": "backtest", "rule_name": "x.trdl", "period": "holdout"},
        {"kind": "screen", "rule_name": "x.trdl", "period": "2025-01-02..2025-02-01"},
    ):
        assert c.post("/api/jobs", json=body, headers=hdr).status_code == 403
    r = c.post("/run", data={"csrf_token": TOKEN, "kind": "holdout_eval", "period": "holdout"})
    assert r.status_code == 403
    with pytest.raises(J.HoldoutRefused):
        J.build_record(hw["settings"], "holdout_eval")
    assert _ho_jobs(hw) == []
    # Source check: the only caller of submit_holdout_eval is the unlock view.
    callers = sorted(
        str(p.relative_to(SRC))
        for p in SRC.rglob("*.py")
        if "submit_holdout_eval(" in p.read_text(encoding="utf-8")
    )
    assert callers == ["dashboard/jobs.py", "dashboard/views/holdout.py"]
    text = (SRC / "dashboard" / "views" / "holdout.py").read_text(encoding="utf-8")
    assert text.count("submit_holdout_eval(") == 1


def test_manager_refuses_second_holdout_job(hw: dict) -> None:
    m = hw["app"].state.jobs
    m.submit_holdout_eval(hw["a"], "HU-x")
    with pytest.raises(J.HoldoutRefused):
        m.submit_holdout_eval(hw["a"], "HU-y")
    with pytest.raises(J.InvalidJob):
        m.submit_holdout_eval("../etc", "HU-z")


def test_real_handler_runs_library_holdout_and_page_shows_result(hw: dict) -> None:
    """The worker handler = run_holdout + write_holdout; a forged record is refused; the
    detail page then shows the holdout verdict, H1..H3 and final.md."""
    s, a, log = hw["settings"], hw["a"], hw["log"]
    store = J.JobStore(s.data_dir / "dashboard" / "jobs")
    rec = {"job_id": J.new_job_id(), "kind": "holdout_eval", "strategy_hash": a,
           "unlock_id": "HU-none", "progress": {}}  # fmt: skip
    store.write(rec)
    p = W.Progress(store, rec["job_id"], 0.0)
    with pytest.raises(HoldoutError, match="no holdout unlock"):
        W.holdout_eval(rec, s, p, code_version=clean)
    ul = unlock(s, a, "unlock for the handler test", runlog=log, code_version=clean)
    with pytest.raises(HoldoutError):  # forged unlock id
        W.holdout_eval({**rec, "unlock_id": "HU-forged"}, s, p, code_version=clean)
    with pytest.raises(HoldoutError):  # not a holdout_eval record
        W.holdout_eval({**rec, "kind": "backtest", "unlock_id": ul.unlock_id}, s, p)
    out = W.holdout_eval({**rec, "unlock_id": ul.unlock_id}, s, p, code_version=clean)
    assert out["strategy_hash"] == a and out["verdict"] in ("CONFIRMED", "FAILED_HOLDOUT")
    assert [r.run_kind for r in log.list_runs()].count("holdout") == 1
    with pytest.raises(HoldoutError, match="second holdout attempt"):
        W.holdout_eval({**rec, "unlock_id": ul.unlock_id}, s, p, code_version=clean)

    t = hw["c"].get(f"/holdout/{a}").text
    assert out["verdict"] in t and "Holdout criteria" in t
    assert all(f"<strong>{h}</strong>" in t for h in ("H1", "H2", "H3"))
    assert "Final report" in t and "never feed back" in t
    assert "<script" not in t.split("final-md", 1)[1].split("</section>", 1)[0]
    lst = hw["c"].get("/holdout").text
    assert out["verdict"] in lst
