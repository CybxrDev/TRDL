"""Regression tests for evaluation and EDGAR fixes (D-069): run-kind
admission (M-1/M-2), EDGAR coverage end (M-3), panel cache code key (M-4), same-sample V[SR]
(M-7), N_eff in (1, 1.4) (m-1). B-1 and M-5 live in test_holdout_flow.py. Synthetic data."""

from __future__ import annotations

import json
import random
from pathlib import Path

import polars as pl
import pytest
from test_edgar_provider import CAL, _filing_events, _insider_events, _keys, _write
from test_engine import LA_SESS, START, build, clean, random_mkt
from test_eval_runner import SMA_DIP
from test_eval_trials import R_END, R_START, make_run

from trdl.config import EngineConfig, Settings
from trdl.edgar.provider import EdgarEventProvider
from trdl.eval import stats as st
from trdl.eval.cache import PANEL_MODULES, fingerprint_files
from trdl.eval.runner import VARIANTS, Evaluator
from trdl.eval.trials import counted_trials, trial_status, var_sr_robust
from trdl.hashing import canonical_json
from trdl.safeguards.run_kinds import RunKindError, admit_run_kind
from trdl.safeguards.runlog import RunLog

# --------------------------------------------------------------------------- M-1 / M-2


@pytest.fixture
def mkt(settings: Settings):
    m = random_mkt(LA_SESS, seed=11)
    build(settings, m)
    return m


def _ev(settings: Settings) -> Evaluator:
    return Evaluator(SMA_DIP, settings, EngineConfig(), eval_id="ev-adm", code_version=clean)


def test_m2_variant_without_counted_parent_is_logged_as_trial(settings: Settings, mkt) -> None:
    """`run_kind="variant"` is not trusted: a param point never counted before is a trial."""
    ev = _ev(settings)
    period = (mkt.d(START), mkt.d(-1))
    log = RunLog.from_settings(settings)
    for dip in ("0.93", "0.94"):
        ev.run({"dip": dip}, period, run_kind="variant")
    runs = log.list_runs()
    assert [(r.run_kind, r.counts_as_trial) for r in runs] == [("backtest", True)] * 2
    adm = json.loads(runs[0].metrics_json)["run_kind_admission"]
    assert adm["requested"] == "variant" and adm["logged_as"] == "backtest"
    assert len(counted_trials(runs)) == 2  # N_raw moved


def test_m2_true_variant_of_counted_run_stays_uncounted(settings: Settings, mkt) -> None:
    ev = _ev(settings)
    period = (mkt.d(START), mkt.d(-1))
    log = RunLog.from_settings(settings)
    main = ev.run({}, period)
    v = ev.run({}, period, run_kind="variant", variant=VARIANTS["cost2"])
    rows = {r.run_id: r for r in log.list_runs()}
    assert rows[v.run_id].run_kind == "variant" and not rows[v.run_id].counts_as_trial
    adm = json.loads(rows[v.run_id].metrics_json)["run_kind_admission"]
    assert adm == {"parent_run_id": main.run_id}
    # same rule but other params: the counted run is no parent
    other = ev.run({"dip": "0.93"}, period, run_kind="variant", variant=VARIANTS["cost2"])
    assert RunLog.from_settings(settings).get_run(other.run_id).run_kind == "backtest"


def _rec(log: RunLog, i: int, **over: object):
    return log.append_run(make_run(i, i, **over))


def test_m2_admission_unit_rules(settings: Settings) -> None:
    log = RunLog.from_settings(settings)
    cfg1 = canonical_json({"a": 1, "commission_ps": 1})
    _rec(log, 1, rule_body_hash="rb", engine_config_json=cfg1)
    runs = log.list_runs()
    parent = runs[0]
    child = make_run(2, 1, rule_body_hash="rb", run_kind="wf_oos",
                     engine_config_json=canonical_json({"a": 1, "commission_ps": 1}))  # fmt: skip
    assert admit_run_kind(child, runs) == (
        "wf_oos",
        {"run_kind_admission": {"parent_run_id": parent.run_id}},
    )
    # a non-variant kind may not change the engine config (not even a cost field)
    moved = make_run(2, 1, rule_body_hash="rb", run_kind="wf_oos",
                     engine_config_json=canonical_json({"a": 1, "commission_ps": 2}))  # fmt: skip
    assert admit_run_kind(moved, runs)[0] == "backtest"
    # wf_is without a parent becomes a counted sweep
    assert admit_run_kind(make_run(3, 9, run_kind="wf_is"), runs)[0] == "sweep"
    # baseline: needs the counted base strategy hash in its params
    base = canonical_json({"base_strategy_hash": parent.strategy_hash})
    b_ok = make_run(4, 50, run_kind="baseline", params_json=base)
    assert admit_run_kind(b_ok, runs)[0] == "baseline"
    b_bad = make_run(4, 50, run_kind="baseline", params_json=canonical_json({"spy": 1}))
    assert admit_run_kind(b_bad, runs)[0] == "backtest"
    with pytest.raises(RunKindError):
        admit_run_kind(make_run(5, 1, run_kind="holdout_baseline"), runs)
    for k in ("backtest", "sweep", "wf_summary", "holdout"):
        assert admit_run_kind(make_run(6, 77, run_kind=k), runs) == (k, {})


# --------------------------------------------------------------------------- M-3


def test_m3_values_and_flags_null_after_table_data_end(tmp_path: Path) -> None:
    rng = random.Random(5)
    fe, ie = _filing_events(rng, 200), _insider_events(rng, 200)
    cut = CAL[40]
    ie = ie.filter(pl.col("available_session") <= cut)  # insider data sets stop at `cut`
    root = tmp_path / "edgar"
    _write(root, fe, ie)
    p = EdgarEventProvider(root, CAL)
    assert p.data_end("insider_events") == ie["available_session"].max()
    keys = _keys([("A", 30), ("A", 60), ("B", 60), ("A", 80)])
    end = p.data_end("insider_events")
    after = [d > end for d in keys["session"]]
    assert after == [False, True, True, True]
    v = p.values("insider_value", {"side": "buy", "within": 10}, keys)
    # before the fix: A (mapped) at CAL[60]/CAL[80] read a "known" 0
    assert [x is None for x in v.to_list()] == [False, True, True, True]
    f = p.flags("insider_buy", {"within": 10}, keys)
    assert f.to_list()[1:] == [None, None, None] and f.to_list()[0] is not None
    # filing events cover all keys: unaffected
    assert p.flags("filed", {"form": "8-K", "within": 5}, keys).null_count() == 0


def test_m3_manifest_data_end_wins(tmp_path: Path) -> None:
    rng = random.Random(6)
    root = tmp_path / "parquet" / "edgar"
    _write(root, _filing_events(rng, 50), _insider_events(rng, 50))
    m = {"build": {"edgar_insider_events": {"data_end": CAL[20].isoformat()}}, "files": {}}
    (root.parent / "_manifest.json").write_text(json.dumps(m))
    p = EdgarEventProvider(root, CAL)
    assert p.data_end("insider_events") == CAL[20]
    out = p.values("insider_count", {"side": "sell", "within": 5}, _keys([("A", 21)]))
    assert out.to_list() == [None]


# --------------------------------------------------------------------------- M-4


def test_m4_panel_code_key_covers_edgar_and_data_readers() -> None:
    files = {f.resolve() for _, f in fingerprint_files(PANEL_MODULES)}
    import trdl.data.store
    import trdl.edgar.cikmap
    import trdl.edgar.provider
    import trdl.edgar.sic
    import trdl.edgar.xbrl

    for mod in (trdl.edgar.provider, trdl.edgar.xbrl, trdl.edgar.cikmap, trdl.edgar.sic,
                trdl.data.store):  # fmt: skip
        assert Path(mod.__file__).resolve() in files, mod.__name__


# --------------------------------------------------------------------------- M-7


def test_m7_var_sr_uses_trials_on_the_judged_sample(settings: Settings, tmp_path: Path) -> None:
    log = RunLog.from_settings(settings)
    on_r = [0.05 + 0.002 * h for h in range(6)]
    for h, sr in enumerate(on_r):
        log.append_run(make_run(h, h, start_date=R_START, end_date=R_END,
                                metrics_json=canonical_json({"sharpe_daily": sr})))  # fmt: skip
    for h in range(6):  # later, wild short-sample runs of the same hashes
        sr = 0.6 if h % 2 else -0.6
        log.append_run(make_run(10 + h, h, metrics_json=canonical_json({"sharpe_daily": sr})))
    t = 10**6
    s = trial_status(log.list_runs(), tmp_path, R_START, R_END, t)
    assert s.n_raw == 6 and not s.var_fallback and s.var_n_period == 6
    assert s.var_sr == pytest.approx(var_sr_robust(on_r, t)[0])
    # fewer than 5 trials on R: fall back to all (latest per hash), flagged
    s2 = trial_status(log.list_runs()[:3] + log.list_runs()[6:], tmp_path, R_START, R_END, t)
    assert s2.var_fallback and s2.var_n_period == 3
    assert s2.var_sr == pytest.approx(var_sr_robust([-0.6, 0.6] * 3, t)[0])


# --------------------------------------------------------------------------- m-1


def test_m1_minor_fractional_n_never_deflates_negatively() -> None:
    assert st.expected_max_sr(1.1, 0.01) == 0.0
    assert st.dsr(0.05, 500, 0.0, 3.0, 1.1, 0.01) == pytest.approx(st.psr(0.05, 500, 0.0, 3.0))
    assert st.expected_max_sr(10, 0.01) > 0
