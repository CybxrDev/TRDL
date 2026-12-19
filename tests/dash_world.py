"""Synthetic dashboard world for the dashboard smoke test smoke test (and manual screenshots).

Everything is produced by the library itself on a synthetic market (no real data):

- market 2021-09-01..2025-02-28 (10 random tickers + SPY), default periods (holdout locked
  from 2025-01-01, so holdout bars exist and hygiene can be checked);
- one dev backtest through the dashboard worker handler (job record + run + trades);
- one small research evaluation (`run_full`, 5 seeds, walk-forward/stability skipped) with
  `write_report` + `record_eval`;
- one stage-1 screen (`run_screen`, 20 seeds) + `write_screen`;
- two frozen candidates (research rows built as in tests/test_holdout_flow.py): one still
  locked, one unlocked with its single holdout evaluation done (`run_holdout` +
  `write_holdout`);
- a synthetic data quality report with EDGAR and minute sections and one holdout-dated line.

`code_version=clean` (tests/test_engine.py) stands in for a clean git tree throughout.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from synth import business_days
from test_engine import build, clean, random_mkt
from test_eval_runner import SMA_DIP
from test_holdout_flow import research_eval

from trdl.config import Settings, load_settings
from trdl.dashboard import jobs as J
from trdl.dashboard import worker as W

D = dt.date
SESS = business_days(D(2021, 9, 1), D(2025, 2, 28))
R_PERIOD = (D(2021, 12, 1), D(2024, 12, 31))
LOCK = D(2025, 1, 1)
RULE_NAME = "dip_world.trdl"
RULE = """name: dip_world
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close < sma(20) * 0.95
  rank by close / sma(20) asc
exit: gain > 6% or loss > 3% or held >= 5d
size: 10% of equity
portfolio:
  max_positions: 10
"""
QUALITY_ID = "20261219T120000Z"
QUALITY_MD = """# TRDL data quality report

Generated 2026-12-19T04:49:44+00:00 by `trdl quality report` (synthetic fixture).

## Headline

| item | value |
|---|---|
| sessions | 900 |
| bad_rows_high_lt_low | 0 |
| probable_missed_splits | 2 |

### Review first

- probable missed split: R01 2022-03-14→2022-03-15 close 40→20.1, k=2 forward
- large unexplained move: R02 2025-01-06→2025-01-07 close 30→9 (q=0.3)

## 1. Sessions

Raw HTML is never rendered: <script>alert("x")</script> <b>bold?</b>
[a bad link](javascript:alert(1))

## 10. EDGAR filings and insider events (M4)

| form | filings |
|---|---|
| 8-K | 1,234 |

### Minute bars: D-028 overnight-session cutoff (M5)

Seam check ok.
"""


@dataclass
class World:
    settings: Settings
    backtest_job: str
    backtest_run: str
    eval_id: str
    eval_run: str
    screen_id: str
    locked_hash: str
    done_hash: str
    holdout_eval_id: str


def market() -> Any:
    m = random_mkt(SESS, n=10, seed=5)
    rng = random.Random(1)
    px = 400.0
    for d in SESS:
        o = px * math.exp(rng.gauss(0, 0.002))
        c = o * math.exp(rng.gauss(0.0003, 0.01))
        m.bars.setdefault("SPY", {})[d] = (o, max(o, c), min(o, c), c, 5e7)
        px = c
    return m


def make_settings(root: Path) -> Settings:
    raw = root / "raw_root"
    raw.mkdir(parents=True, exist_ok=True)
    (root / "empty.env").write_text("")
    (root / "rules" / "user").mkdir(parents=True, exist_ok=True)
    (root / "rules" / "user" / RULE_NAME).write_text(RULE)
    return load_settings(
        env_file=root / "empty.env",
        environ={"TRDL_RAW_ROOT": str(raw), "TRDL_DATA_DIR": str(root / "data")},
        project_root=root,
    )


def _backtest_job(settings: Settings) -> tuple[str, str]:
    store = J.JobStore(settings.data_dir / "dashboard" / "jobs")
    rec = {
        "job_id": J.new_job_id(),
        "kind": "backtest",
        "status": "running",
        "created_utc": J.utc_now(),
        "started_utc": J.utc_now(),
        "finished_utc": None,
        "rule_name": RULE_NAME,
        "rule_source": RULE,
        "rule_sha256": hashlib.sha256(RULE.encode()).hexdigest(),
        "params": {},
        "period": "dev",
        "progress": {},
        "result": None,
        "error": None,
    }
    store.write(rec)
    out = W.backtest(rec, settings, W.Progress(store, rec["job_id"], 0.0))
    store.update(rec["job_id"], status="done", result=out, finished_utc=J.utc_now())
    return rec["job_id"], out["run_id"]


def build_world(root: Path) -> World:
    """Build the world under `root` (the process env must not override periods)."""
    from trdl.eval.full import FullConfig, run_full
    from trdl.eval.holdout_flow import freeze, run_holdout, unlock, write_holdout
    from trdl.eval.report import evals_dir_of, record_eval, write_report
    from trdl.eval.screen import run_screen, write_screen
    from trdl.safeguards.runlog import RunLog

    settings = make_settings(root)
    m = market()
    build(settings, m)
    log = RunLog.from_settings(settings)
    job_id, run_id = _backtest_job(settings)

    conf = FullConfig(seeds=5, research=R_PERIOD, skip=frozenset({"wf", "anchored", "stability"}))
    fe = run_full(RULE, settings, conf, code_version=clean)
    record_eval(log, fe, write_report(fe, evals_dir_of(log) / fe.eval_id), clean)

    sc = run_screen(RULE, settings, seeds=20, code_version=clean, runlog=log)
    write_screen(sc, log, settings)

    rule = root / "sma_dip.trdl"
    rule.write_text(SMA_DIP)
    locked = research_eval(settings, log, m, rule, "PROMISING", "ev-locked", {"dip": "0.94"})
    freeze(rule, settings, "ev-locked", {"dip": "0.94"}, runlog=log, code_version=clean)
    done = research_eval(settings, log, m, rule, "PROMISING", "ev-done")
    freeze(rule, settings, "ev-done", runlog=log, code_version=clean)
    unlock(settings, done, "synthetic fixture: evaluate the frozen candidate", runlog=log,
           code_version=clean)  # fmt: skip
    res = run_holdout(settings, done, runlog=log, code_version=clean, seeds=200)
    write_holdout(res, log, settings)

    q = settings.data_dir / "reports" / "quality" / QUALITY_ID
    q.mkdir(parents=True)
    (q / "quality.md").write_text(QUALITY_MD)
    return World(settings, job_id, run_id, fe.eval_id, fe.main.run_id, sc.screen_id, locked,
                 done, res.eval_id)  # fmt: skip
