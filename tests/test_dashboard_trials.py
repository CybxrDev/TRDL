"""Trial history page, header bar, DSR hurdle helper, read-only run-log access."""

from __future__ import annotations

import math
from pathlib import Path

import duckdb
import pytest
from dash_fixture import HDR, TOKEN, World

from trdl.dashboard import jobs as J
from trdl.dashboard import runlog_ro as RO
from trdl.dashboard import worker as W
from trdl.eval.stats import dsr, expected_max_sr, psr
from trdl.eval.trials import sharpe_hurdle_for_dsr

pytest_plugins = ["dash_fixture"]  # shared synthetic world fixtures

# --------------------------------------------------------------------------- hurdle helper


@pytest.mark.parametrize("n", [1, 2, 10, 100, 1000])
@pytest.mark.parametrize(("var", "t"), [(1 / 2030, 2030), (4e-4, 1260), (1 / 250, 250)])
def test_hurdle_is_where_dsr_hits_095(n: int, var: float, t: int) -> None:
    sr = sharpe_hurdle_for_dsr(n, var, t)
    assert sr >= expected_max_sr(n, var)
    assert dsr(sr, t, 0.0, 3.0, n, var) == pytest.approx(0.95, abs=1e-9)


def test_hurdle_monotone_and_moments() -> None:
    hs = [sharpe_hurdle_for_dsr(n, 1 / 2030, 2030) for n in (1, 10, 100, 1000)]
    assert hs == sorted(hs) and hs[0] < hs[-1]
    # N = 1: DSR == PSR(0)
    sr = sharpe_hurdle_for_dsr(1, 1 / 2030, 2030)
    assert psr(sr, 2030, 0.0, 3.0) == pytest.approx(0.95)
    # skew/kurtosis are honoured
    sk = sharpe_hurdle_for_dsr(10, 1 / 2030, 2030, skew=-1.0, kurt=8.0)
    assert dsr(sk, 2030, -1.0, 8.0, 10, 1 / 2030) == pytest.approx(0.95)
    # spec intuition (M3 §5): V at floor, T = 2030, N = 100 -> SR0 ~ 0.89 annualised
    assert expected_max_sr(100, 1 / 2030) * math.sqrt(252) == pytest.approx(0.89, abs=0.02)
    with pytest.raises(ValueError):
        sharpe_hurdle_for_dsr(10, 1e-3, 1)
    with pytest.raises(ValueError):
        sharpe_hurdle_for_dsr(10, 1e-3, 100, target=1.0)


# --------------------------------------------------------------------------- read-only access


def test_read_only_retry_then_busy() -> None:
    calls = []

    def locked(path: str, read_only: bool) -> duckdb.DuckDBPyConnection:
        calls.append(read_only)
        raise duckdb.IOException("Could not set lock on file")

    with pytest.raises(RO.RunLogBusy):
        RO.with_read_only(Path("x.duckdb"), lambda c: 1, backoff_s=0.0, connect=locked)
    assert calls == [True] * 4  # first try + 3 retries, always read_only


def test_read_only_snapshot_matches_runlog(world: World) -> None:
    from trdl.safeguards.runlog import RunLog

    log = RunLog.from_settings(world.settings)
    before = log.path.read_bytes()
    snap = RO.load_snapshot(log.path)
    assert [r.run_id for r in snap.runs] == [r.run_id for r in log.list_runs()]
    assert snap.runs == tuple(log.list_runs())
    assert log.path.read_bytes() == before  # nothing written
    assert RO.load_snapshot(log.path.with_name("none.duckdb")) == RO.EMPTY


def test_busy_run_log_renders_busy(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    def busy(path: Path, fn, **kw):  # noqa: ANN001, ANN003
        raise RO.RunLogBusy("run log busy")

    world.client.get("/trials")  # creates the app's reader
    monkeypatch.setattr(RO, "with_read_only", busy)
    reader = world.app.state.runlog_reader  # type: ignore[attr-defined]
    monkeypatch.setattr(reader, "_cached", None)
    monkeypatch.setattr(reader, "derived", {})
    r = world.client.get("/trials")
    assert r.status_code == 200 and "Run log busy" in r.text
    assert "run log busy" in world.client.get("/settings").text  # header degrades, page works
    assert world.client.get(f"/runs/{world.run_id}/trades").status_code == 503


# --------------------------------------------------------------------------- pages


def test_trials_page_history_and_filters(world: World) -> None:
    r = world.client.get("/trials")
    assert r.status_code == 200 and "Traceback" not in r.text
    assert "Trial history" in r.text and world.run_id in r.text
    assert "informational" in r.text and "dip_dash" in r.text
    assert f'href="/runs/{world.run_id}/trades"' in r.text
    assert 'action="/api/runs/verify"' in r.text
    assert world.run_id in world.client.get("/trials", params={"kind": "backtest"}).text
    r = world.client.get("/trials", params={"kind": "sweep"})
    assert "No runs match these filters." in r.text
    r = world.client.get("/trials", params={"counted": "no"})
    assert world.run_id not in r.text
    assert world.client.get("/trials", params={"page": "zz"}).status_code == 422


def test_header_on_every_page(world: World) -> None:
    for url in ("/", "/trials", "/run", "/settings", "/rules", f"/runs/{world.run_id}/trades"):
        r = world.client.get(url)
        assert r.status_code == 200, url
        assert 'class="statusbar"' in r.text, url
        assert "Trials (global) <strong>1</strong>" in r.text
        assert "DSR hurdle" in r.text and "Holdout locked" in r.text
        assert "not verified" in r.text


def test_global_count_drives_hurdle(world: World) -> None:
    """A second rule in a NEW family raises N_raw (D-023); family counts informational."""
    from starlette.requests import Request

    from trdl.dashboard.views.trials import summary

    def req() -> Request:
        return Request({"type": "http", "app": world.app, "headers": []})

    s1 = summary(req())
    rules = world.settings.project_root / "rules" / "user"
    src = (rules / "dip_dash.trdl").read_text().replace("0.97", "0.96")
    (rules / "other_fam.trdl").write_text(src)
    import hashlib

    store = J.JobStore(world.settings.data_dir / "dashboard" / "jobs")
    rec = {"job_id": J.new_job_id(), "kind": "backtest", "rule_name": "other_fam.trdl",
           "rule_source": src, "rule_sha256": hashlib.sha256(src.encode()).hexdigest(),
           "params": {}, "period": "dev", "progress": {}}  # fmt: skip
    store.write(rec)
    W.backtest(rec, world.settings, W.Progress(store, rec["job_id"], 0.0))
    s2 = summary(req())
    assert (s1.n_raw, s2.n_raw) == (1, 2)
    assert s2.by_family == {"dip_dash": 1, "other_fam": 1}
    assert s2.hurdle_ann is not None and s1.hurdle_ann is not None
    assert s2.hurdle_ann > s1.hurdle_ann  # a new family name never resets the bar
    expect = sharpe_hurdle_for_dsr(2, s2.var_sr, s2.t_track) * math.sqrt(252)
    assert s2.hurdle_ann == pytest.approx(expect)
    page = world.client.get("/trials").text
    assert "Trials (global) <strong>2</strong>" in page and "other_fam" in page


def test_verify_button_queues_job_and_header_shows_result(world: World) -> None:
    m = world.app.state.jobs  # type: ignore[attr-defined]
    m._ensure_thread = lambda: None  # don't dispatch; we run the handler in-process
    try:
        data = {"csrf_token": TOKEN, "deep": "true"}
        r = world.client.post("/api/runs/verify", data=data)
        assert r.status_code == 303
        job_id = r.headers["location"].rsplit("/", 1)[1]
        rec = m.store.read(job_id)
        assert rec["kind"] == "runs_verify" and rec["params"] == {"deep": "true"}
        assert world.client.post("/api/runs/verify", data={"deep": "true"}).status_code == 403
        r = world.client.post("/api/runs/verify", json={}, headers=HDR)
        assert r.status_code == 202 and r.json()["status"] == "queued"
        out = W.runs_verify(rec, world.settings, W.Progress(m.store, job_id, 0.0))
        assert out["ok"]
        m.store.update(job_id, status="done", result=out, finished_utc=J.utc_now())
        page = world.client.get("/trials").text
        assert "chain ok" in page and "hash chains intact" in page
        job = world.client.get(f"/jobs/{job_id}").text
        assert "Hash chains intact." in job
    finally:
        with m._lock:
            m._queue.clear()
