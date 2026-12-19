"""Results pages (`/evals/{id}`, `/runs/{id}`) + the EDGAR CLI EDGAR wiring of the dashboard.

A real (small) research evaluation is run once per module on a synthetic market with a SPY
benchmark through `eval.full.run_full` + `write_report` + `record_eval` (the CLI/worker path),
so the pages read the library's own report.json, csvs, run dirs and benchmark run.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import math
import random
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pytest
from dash_fixture import client_for
from fastapi.testclient import TestClient
from synth import business_days
from test_engine import build, clean, random_mkt

from trdl.config import Settings, load_settings
from trdl.dashboard import charts as C
from trdl.dashboard import worker as W
from trdl.dashboard.runlog_ro import Snapshot
from trdl.dashboard.views import results as R
from trdl.eval.full import FullConfig, new_eval_id, run_full
from trdl.eval.report import evals_dir_of, record_eval, write_report
from trdl.safeguards.runlog import EvalInput, RunLog

D = dt.date
RULE = """name: results_test
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close < sma(20) * 0.95
  rank by close / sma(20) asc
exit: gain > 6% or loss > 3% or held >= 5d
size: 10% of equity
portfolio:
  max_positions: 10
"""
SESS = business_days(D(2021, 9, 1), D(2024, 12, 31))
R_PERIOD = (D(2021, 12, 1), D(2024, 12, 31))
EVENT_RULE = """name: ev_rule
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: filed("8-K", within=2d, items=["2.02"]) and gap > 2%
exit: gain > 8% or loss > 4% or held >= 5d
size: 10% of equity
"""
LOCK_OVERRIDE = json.dumps(
    {
        "dev": ["2016-12-08", "2022-12-30"],
        "val": ["2023-01-03", "2024-06-28"],
        "holdout": ["2024-07-01", None],
        "reason": "results hygiene test",
    }
)


@dataclass
class EvalWorld:
    settings: Settings
    eval_id: str
    main_run_id: str
    client: TestClient
    app: object


def _market():
    m = random_mkt(SESS, n=6, seed=5)
    rng = random.Random(1)
    px = 400.0
    for d in SESS:  # SPY: benchmark for alpha / regimes / the SPY equity line
        o = px * math.exp(rng.gauss(0, 0.002))
        c = o * math.exp(rng.gauss(0.0003, 0.01))
        m.bars.setdefault("SPY", {})[d] = (o, max(o, c), min(o, c), c, 5e7)
        px = c
    return m


@pytest.fixture(scope="module")
def _ew(tmp_path_factory: pytest.TempPathFactory):
    tmp = tmp_path_factory.mktemp("results")
    raw = tmp / "raw_root"
    raw.mkdir()
    (tmp / "empty.env").write_text("")
    with pytest.MonkeyPatch.context() as mp:
        for var in ("TRDL_RAW_ROOT", "TRDL_DATA_DIR", "TRDL_PERIODS_OVERRIDE", "MASSIVE_API_KEY",
                    "SEC_USER_AGENT"):  # fmt: skip
            mp.delenv(var, raising=False)
        mp.setenv("TRDL_ENV_FILE", str(tmp / "empty.env"))
        settings = load_settings(
            env_file=tmp / "empty.env",
            environ={"TRDL_RAW_ROOT": str(raw), "TRDL_DATA_DIR": str(tmp / "data")},
            project_root=tmp,
        )
        build(settings, _market())
        conf = FullConfig(
            seeds=5, research=R_PERIOD, skip=frozenset({"wf", "anchored", "stability"})
        )
        fe = run_full(RULE, settings, conf, code_version=clean)
        log = RunLog.from_settings(settings)
        sha = write_report(fe, evals_dir_of(log) / fe.eval_id)
        record_eval(log, fe, sha, clean)
    c, app = client_for(settings)
    yield EvalWorld(settings, fe.eval_id, fe.main.run_id, c, app)
    app.state.jobs.shutdown()  # type: ignore[attr-defined]


@pytest.fixture
def ew(_ew: EvalWorld) -> EvalWorld:
    return _ew


def _eval_dir(ew: EvalWorld, eval_id: str | None = None) -> Path:
    return ew.settings.data_dir / "evals" / (eval_id or ew.eval_id)


def _report(ew: EvalWorld) -> dict:
    return json.loads((_eval_dir(ew) / "report.json").read_text())


def _svgs(html: str) -> list[str]:
    return re.findall(r"<svg.*?</svg>", html, flags=re.S)


def _add_eval(ew: EvalWorld, rep: dict, *, sha: str | None = None, t: int = 1) -> str:
    """A second synthetic report (derived from the real one) with its own evals row."""
    eid = new_eval_id(dt.datetime(2026, 1, 1, 0, 0, t, tzinfo=dt.UTC))
    out = _eval_dir(ew, eid)
    out.mkdir(parents=True)
    raw = json.dumps({**rep, "eval_id": eid}).encode()
    (out / "report.json").write_bytes(raw)
    RunLog.from_settings(ew.settings).append_eval(
        EvalInput(eval_id=eid, created_at_utc=dt.datetime.now(dt.UTC), eval_kind="research",
                  strategy_hash=rep["strategy_hash"], display_name=rep["display_name"],
                  verdict=rep["verdict"]["verdict"], code_git_sha="0" * 40, code_dirty=False,
                  report_sha256=sha or hashlib.sha256(raw).hexdigest())
    )  # fmt: skip
    return eid


# --------------------------------------------------------------------------- eval page


def test_eval_page_verdict_first_criteria_and_tables(ew: EvalWorld) -> None:
    rep = _report(ew)
    r = ew.client.get(f"/evals/{ew.eval_id}")
    assert r.status_code == 200, r.text[:2000]
    html = r.text
    v = rep["verdict"]
    assert v["verdict"] in ("REJECT", "PENDING")  # 5 seeds ⇒ C5 insufficient
    # verdict banner + failing criteria before any chart
    first_svg = html.index("<svg")
    assert html.index("verdict-banner") < html.index("Failing criteria") < first_svg
    for cid in v["failing"]:
        assert re.search(rf"<li><strong>{cid}</strong>", html[:first_svg]), cid
    # every criterion row with value/threshold, as in report.json (failing first)
    rows = re.findall(r'<tr class="crit-(\w+)">\s*<td><strong>(C\d+)</strong>', html)
    assert [c for _, c in rows] == [x["id"] for x in v["results"]]
    assert {c for _, c in rows} >= {f"C{i}" for i in range(1, 14)}
    assert dict((c, s) for s, c in rows)["C5"] in ("insufficient", "fail")
    assert "too-good" not in html  # no banner unless flagged
    # dev / val / R columns from report.json periods
    assert '<th class="num">dev</th><th class="num">val</th><th class="num">R</th>' in html
    r_row = rep["periods"][2]
    assert R.fmt_num(r_row["n_trades"], 0) in html
    # per-year and regime tables, sensitivity lines, assumptions
    for y in rep["metrics"]["per_year"]:
        assert f"<td>{y['year']}</td>" in html
    assert "Costs ×2: Sharpe " + R.fmt_num(rep["metrics"]["cost_2x"]["sharpe"]) in html
    assert "Delisting sensitivity (unknown delistings at 100%" in html
    assert "Unknown delisting haircut" in html and "Borrow rates" in html and "T6" in html
    assert "trend" in html and "Regimes (informational, C12)" in html
    # links: main run, trades, variants, artefacts; sha matches
    assert f'href="/runs/{ew.main_run_id}"' in html and f"/runs/{ew.main_run_id}/trades" in html
    for vid in rep["variant_run_ids"].values():
        assert f'href="/runs/{vid}"' in html
    for f in ("report.md", "report.json", "per_year.csv", "regimes.csv", "baselines.csv"):
        assert f'href="/evals/{ew.eval_id}/files/{f}"' in html
    assert "matches the run log" in html and "does not match" not in html
    assert "Traceback" not in html


def test_eval_charts_strategy_spy_band(ew: EvalWorld) -> None:
    # evals now write the band file: test the absent case first
    (_eval_dir(ew) / C.BAND_FILE).unlink(missing_ok=True)
    html = ew.client.get(f"/evals/{ew.eval_id}").text
    svgs = _svgs(html)
    assert len(svgs) == 4  # equity, drawdown, years, sensitivity
    for s in svgs:
        ET.fromstring(s)  # valid XML
    assert "SPY buy-and-hold" in svgs[0] and "Strategy" in svgs[0]
    assert "baseline_band.csv</code> is not in this evaluation" in html
    assert 'class="band' not in svgs[0]
    assert "Costs ×2" in svgs[3] and "Delisting sensitivity" in svgs[3]

    # baseline_band.csv (chart format) present ⇒ band drawn, caption changes
    rep = _report(ew)
    eq = R.read_points(ew.settings.data_dir / "runs" / ew.main_run_id / "equity.csv", "equity",
                       None)  # fmt: skip
    assert eq
    dates = [d for d, _ in eq]
    curves = [[v * (0.9 + 0.05 * k) for _, v in eq] for k in range(5)]  # type: ignore[operator]
    path = _eval_dir(ew) / C.BAND_FILE
    C.write_band_csv(path, C.band_from_curves(dates, curves))
    try:
        html2 = ew.client.get(f"/evals/{ew.eval_id}").text
        eq_svg = _svgs(html2)[0]
        assert 'class="band' in eq_svg and "random-entry band" in eq_svg
        assert "p5–p95 of the random-entry" in html2
        assert f'href="/evals/{ew.eval_id}/files/{C.BAND_FILE}"' in html2
    finally:
        path.unlink()
    assert rep["verdict"]["verdict"]  # report untouched


def test_eval_spy_line_comes_from_benchmark_run(ew: EvalWorld) -> None:
    snap = ew.app.state.runlog_reader.snapshot()  # type: ignore[attr-defined]
    bench = R._bench_run(snap, ew.eval_id)
    assert bench is not None and bench.strategy_name == R.BENCH_RUN
    pts = R.read_points(ew.settings.data_dir / "runs" / bench.run_id / "benchmarks.csv", "spy",
                        None)  # fmt: skip
    assert pts and pts[0][0] >= R_PERIOD[0]
    # the latest ok benchmark row of THIS eval wins; other evals' rows are ignored
    other = dataclasses.replace(bench, run_id="20990101T000000Z-00000000", eval_id="ev-other")
    later = dataclasses.replace(bench, run_id="20990101T000000Z-11111111")
    s2 = Snapshot((*snap.runs, other, later), snap.evals, snap.unlocks, None)
    assert R._bench_run(s2, ew.eval_id).run_id == later.run_id  # type: ignore[union-attr]
    assert R._bench_run(s2, "ev-none") is None


def test_too_good_banner_and_sha_mismatch(ew: EvalWorld) -> None:
    rep = _report(ew)
    good = json.loads(json.dumps(rep))
    good["verdict"].update(verdict="PROMISING", failing=[], pending=[], too_good=True,
                           one_line="PASS (PROMISING) [TOO GOOD — check for a leak]",
                           t_la_tests=["T-LA-1 truncation invariance"])  # fmt: skip
    for x in good["verdict"]["results"]:
        x["status"] = "pass" if x["status"] != "info" else "info"
    eid = _add_eval(ew, good, t=1)
    html = ew.client.get(f"/evals/{eid}").text
    first_svg = html.index("<svg")
    assert html.index('id="too-good"') < first_svg
    assert "Too good: check for a leak." in html and "T-LA-1 truncation invariance" in html
    assert "banner-good verdict-banner" in html and "Failing criteria" not in html

    bad = _add_eval(ew, rep, sha="0" * 64, t=2)
    html = ew.client.get(f"/evals/{bad}").text
    assert "report.json does not match the run log" in html
    assert html.index("does not match the run log") < html.index("<svg")


def test_eval_404s_and_files(ew: EvalWorld) -> None:
    c = ew.client
    assert c.get("/evals/ev-20990101T000000Z-abcdef").status_code == 404  # not in the log
    assert c.get("/evals/..%2F..%2Fetc").status_code == 404
    assert c.get("/evals/not-an-id").status_code == 404
    r = c.get(f"/evals/{ew.eval_id}/files/report.md")
    assert r.status_code == 200 and r.text.startswith("# Evaluation") and "text/plain" in r.headers[
        "content-type"]  # fmt: skip
    r = c.get(f"/evals/{ew.eval_id}/files/report.json")
    assert r.status_code == 200 and r.json()["eval_id"] == ew.eval_id
    assert c.get(f"/evals/{ew.eval_id}/files/per_year.csv").text.startswith("year,")
    for bad in ("..%2Freport.json", "x.py", "REPORT.md", "%2Fetc%2Fpasswd.csv", "nope.csv"):
        assert c.get(f"/evals/{ew.eval_id}/files/{bad}").status_code == 404, bad


def test_eval_partial_report_renders(ew: EvalWorld) -> None:
    """Skipped components / a sparse report → n/a, never a crash."""
    rep = _report(ew)
    sparse = {k: rep[k] for k in ("eval_kind", "display_name", "strategy_hash", "verdict")}
    eid = _add_eval(ew, sparse, t=3)
    r = ew.client.get(f"/evals/{eid}")
    assert r.status_code == 200 and "Traceback" not in r.text
    assert "equity.csv is missing" in r.text and "Baselines were skipped" in r.text


def test_eval_holdout_hygiene(ew: EvalWorld, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the lock moved inside the report's R, nothing dated ≥ the lock is plotted/tabled."""
    monkeypatch.setenv("TRDL_PERIODS_OVERRIDE", LOCK_OVERRIDE)
    html = ew.client.get(f"/evals/{ew.eval_id}").text
    assert "reaches the current holdout lock (2024-07-01)" in html
    titles = re.findall(r"<title>(\d{4}-\d\d-\d\d)", html)
    assert titles and max(titles) < "2024-07-01"
    assert "<td>2024</td>" not in html and "<td>2023</td>" in html
    r = ew.client.get(f"/runs/{ew.main_run_id}").text
    titles = re.findall(r"<title>(\d{4}-\d\d-\d\d)", r)
    assert titles and max(titles) < "2024-07-01"  # 2024 row = Jan..Jun of the capped line
    monkeypatch.delenv("TRDL_PERIODS_OVERRIDE")
    html = ew.client.get(f"/evals/{ew.eval_id}").text
    assert "<td>2024</td>" in html and "reaches the current holdout" not in html


# --------------------------------------------------------------------------- run page


def test_run_page(ew: EvalWorld) -> None:
    r = ew.client.get(f"/runs/{ew.main_run_id}")
    assert r.status_code == 200
    html = r.text
    first_svg = html.index("<svg")
    assert html.index("verdict-word") < first_svg
    assert f'href="/evals/{ew.eval_id}"' in html[:first_svg]  # verdict via its eval
    assert "Sharpe (ann.)" in html and "Round trips" in html
    assert len(_svgs(html)) == 3 and f"/runs/{ew.main_run_id}/trades" in html
    assert "<td>2022</td>" in html
    for s in _svgs(html):
        ET.fromstring(s)
    assert ew.client.get("/runs/20990101T000000Z-00000000").status_code == 404
    assert ew.client.get("/runs/x").status_code == 404


def test_run_page_without_eval_has_no_verdict(ew: EvalWorld) -> None:
    snap = ew.app.state.runlog_reader.snapshot()  # type: ignore[attr-defined]
    bench = R._bench_run(snap, ew.eval_id)
    assert bench is not None
    html = ew.client.get(f"/runs/{bench.run_id}").text  # no equity.csv; still renders
    assert "This run has no equity.csv" in html and "Traceback" not in html


def test_formatters() -> None:
    assert R.fmt_pct(None) == "n/a" and R.fmt_pct(float("nan")) == "n/a"
    assert R.fmt_pct(-0.0248) == "-2.5%" and R.fmt_num(1234.5, 0) == "1,234"
    assert R.fmt_num(True) == "n/a" and R.sign_class(-1) == "neg" and R.sign_class(0) == ""


# --------------------------------------------------------------------------- EDGAR CLI wiring


def test_rule_check_passes_events_available(ew: EvalWorld, monkeypatch: pytest.MonkeyPatch) -> None:
    from trdl.dashboard.views import rules as RV

    hdr = {"X-CSRF-Token": ew.app.state.csrf_token}  # type: ignore[attr-defined]
    seen: list[Path] = []

    def avail(settings: Settings) -> bool:
        seen.append(settings.data_dir)
        return flag

    monkeypatch.setattr(RV, "edgar_events_available", avail)
    for flag in (False, True):
        body = ew.client.post("/api/check", json={"text": EVENT_RULE}, headers=hdr).json()
        codes = [d["code"] for d in body["diagnostics"]]
        assert ("W104" in codes) is (not flag), codes
    assert seen == [ew.settings.data_dir] * 2
    # the real check on settings without EDGAR tables: W104 stays
    monkeypatch.undo()
    body = ew.client.post("/api/check", json={"text": EVENT_RULE}, headers=hdr).json()
    assert "W104" in [d["code"] for d in body["diagnostics"]]


def test_jobs_attach_edgar_provider(ew: EvalWorld, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dashboard jobs build the CLI's `Evaluator`, whose `load` attaches the EDGAR provider."""
    import trdl.edgar.provider as P

    calls: list[Settings] = []
    monkeypatch.setattr(P, "attach_provider", lambda cs, s: calls.append(s) or False)
    rec = {"rule_source": RULE, "rule_sha256": hashlib.sha256(RULE.encode()).hexdigest(),
           "rule_name": "results_test.trdl"}  # fmt: skip
    ev = W._evaluator(rec, ew.settings, None)
    ev.load({})
    assert calls and all(s is ew.settings for s in calls)
