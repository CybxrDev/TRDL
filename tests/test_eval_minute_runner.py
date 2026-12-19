"""`Evaluator.run(minute=True)` (D-059 C13 path): minute fill model through the evaluator,
logged engine config carries `fill_model`, strategy hash unchanged. Synthetic data only."""

from __future__ import annotations

import json

from test_engine import LA_SESS, START, build, clean, random_mkt
from test_eval_runner import SMA_DIP

from trdl.config import EngineConfig, Settings
from trdl.eval.full import run_minute
from trdl.eval.runner import MINUTE_TAG, Evaluator


def test_evaluator_minute_run_without_minutes_equals_daily(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=11)
    build(settings, m)
    ev = Evaluator(SMA_DIP, settings, EngineConfig(), eval_id="ev-min", code_version=clean)
    period = (m.d(START), m.d(-1))
    daily = ev.run({}, period)
    mo = ev.run({}, period, run_kind="variant", minute=True)
    assert mo.variant == {MINUTE_TAG: 1.0} and daily.variant is None
    assert mo.strategy_hash == daily.strategy_hash
    # no minute files anywhere: every minute step falls back to the daily rule
    assert [(t.entry_fill, t.exit_fill, t.net_pnl) for t in mo.trades] == [
        (t.entry_fill, t.exit_fill, t.net_pnl) for t in daily.trades
    ]
    row = ev.runlog.get_run(mo.run_id)
    assert row is not None and row.run_kind == "variant" and row.eval_id == "ev-min"
    assert "fill_model" in json.loads(row.engine_config_json)
    assert "fill_model" not in json.loads(ev.runlog.get_run(daily.run_id).engine_config_json)
    # full.py's C13 path goes through the same evaluator option
    again = run_minute(ev, {}, period)
    assert again.variant == {MINUTE_TAG: 1.0} and again.results_hash == mo.results_hash
