"""Shared synthetic fixture for the run page and trades page and trials page dashboard tests.

A synthetic market (2023-06-01..2024-06-28, `test_engine.random_mkt`) with periods overridden
so the holdout starts INSIDE the data (2024-04-01): dev = 2023-07-17..2023-12-29, val =
2024-01-02..2024-03-28. One real dev backtest is run through the dashboard worker handler, so
the run log, run dir and trades.csv are the library's own output. Bars dated >= the lock
exist in `bars_raw`, so hygiene tests can check they never leak into a page.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_engine import LA_SESS, build, random_mkt

from trdl.config import Settings, load_settings
from trdl.dashboard import jobs as J
from trdl.dashboard import worker as W
from trdl.dashboard.app import create_app
from trdl.dashboard.security import CSRF_COOKIE

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "test-csrf-token-m6-pages-0123456789"
HDR = {"X-CSRF-Token": TOKEN}
LOCK = dt.date(2024, 4, 1)
DEV = (dt.date(2023, 7, 17), dt.date(2023, 12, 29))
OVERRIDE = json.dumps(
    {
        "dev": [DEV[0].isoformat(), DEV[1].isoformat()],
        "val": ["2024-01-02", "2024-03-28"],
        "holdout": [LOCK.isoformat(), None],
        "reason": "synthetic dashboard test",
    }
)

RULE = """name: dip_dash
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close < sma(20) * 0.97
  rank by close / sma(20) asc
exit: gain > 4% or loss > 3% or held >= 5d
size: 10% of equity
"""


@dataclass
class World:
    settings: Settings
    run_id: str
    client: TestClient
    app: object


def make_settings(tmp_path: Path, raw_root: Path) -> Settings:
    (tmp_path / "rules" / "user").mkdir(parents=True, exist_ok=True)
    (tmp_path / "rules" / "user" / "dip_dash.trdl").write_text(RULE)
    env = {"TRDL_RAW_ROOT": str(raw_root), "TRDL_DATA_DIR": str(tmp_path / "data")}
    return load_settings(environ=env, project_root=tmp_path)


def run_backtest(settings: Settings, period: str = "dev") -> str:
    store = J.JobStore(settings.data_dir / "dashboard" / "jobs")
    rec = {
        "job_id": J.new_job_id(),
        "kind": "backtest",
        "status": "running",
        "rule_name": "dip_dash.trdl",
        "rule_source": RULE,
        "rule_sha256": hashlib.sha256(RULE.encode()).hexdigest(),
        "params": {},
        "period": period,
        "progress": {},
    }
    store.write(rec)
    out = W.backtest(rec, settings, W.Progress(store, rec["job_id"], 0.0))
    store.update(rec["job_id"], status="done", result=out, finished_utc=J.utc_now())
    return out["run_id"]


def client_for(settings: Settings) -> tuple[TestClient, object]:
    app = create_app(settings, port=PORT, csrf_token=TOKEN)
    c = TestClient(app, base_url=BASE, raise_server_exceptions=False, follow_redirects=False)
    c.cookies.set(CSRF_COOKIE, TOKEN)
    return c, app


@pytest.fixture(scope="module")
def _world(tmp_path_factory: pytest.TempPathFactory):
    """Built once per test module (the backtest takes a few seconds)."""
    tmp = tmp_path_factory.mktemp("dash")
    raw_root = tmp / "raw_root"
    raw_root.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TRDL_PERIODS_OVERRIDE", OVERRIDE)
        mp.setenv("TRDL_ENV_FILE", str(tmp / "empty.env"))
        (tmp / "empty.env").write_text("")
        for var in ("TRDL_RAW_ROOT", "TRDL_DATA_DIR", "MASSIVE_API_KEY", "SEC_USER_AGENT"):
            mp.delenv(var, raising=False)
        settings = make_settings(tmp, raw_root)
        build(settings, random_mkt(LA_SESS, seed=11))
        run_id = run_backtest(settings)
    c, app = client_for(settings)
    yield World(settings, run_id, c, app)
    app.state.jobs.shutdown()  # type: ignore[attr-defined]


@pytest.fixture
def world(_world: World, monkeypatch: pytest.MonkeyPatch) -> World:
    """The module world with the period override active for this test (the store's holdout
    guard reads it from the process environment)."""
    monkeypatch.setenv("TRDL_PERIODS_OVERRIDE", OVERRIDE)
    return _world


def holdout_dates_in(text: str) -> list[str]:
    """ISO dates in [LOCK, data end] appearing in `text` (the header's "locked from <LOCK>"
    label aside). Later dates are wall-clock timestamps (run/job times), not market data."""
    import re

    text = text.replace(f"from {LOCK.isoformat()}", "")
    return sorted(
        {
            d
            for d in re.findall(r"\b20\d\d-\d\d-\d\d\b", text)
            if LOCK <= dt.date.fromisoformat(d) <= LA_SESS[-1]
        }
    )
