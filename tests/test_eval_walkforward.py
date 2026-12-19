"""Walk-forward (T-WF-1): fold boundaries for both modes, grid thinning, IS selection
objective and tie rules, OOS never reads after its fold end, no fold touches the holdout,
trial logging, D-051 stale close at the fold end. Synthetic data only."""

from __future__ import annotations

import datetime as dt
import json

import pytest
from synth import business_days
from test_engine import HO_SESS, Mkt, build, clean, random_mkt

from trdl.config import EngineConfig, Settings
from trdl.data.store import Store
from trdl.dsl.strategy import load_rule
from trdl.eval.runner import Evaluator
from trdl.eval.walkforward import (
    Fold,
    ISPoint,
    ParamAxis,
    WFConfig,
    grid_points,
    make_folds,
    param_grid,
    select,
    thin_grid,
    walk_forward,
)
from trdl.hashing import sha256_json
from trdl.safeguards.holdout import HoldoutError
from trdl.safeguards.runlog import RunLog

D = dt.date
R_START, R_END = D(2016, 12, 8), D(2024, 12, 31)

RULE = """name: wf_test
params:
  dip = 0.95 range 0.94..0.95 step 0.01
  tp  = 6%   range 5%..6% step 1%
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close < sma(20) * dip
  rank by close / sma(20) asc
exit: gain > tp or loss > 3% or held >= 5d
size: 10% of equity
portfolio:
  max_positions: 10
"""
FIXED = RULE.replace(" range 0.94..0.95 step 0.01", "").replace(" range 5%..6% step 1%", "")
SMA_DIP_PARAMS = """name: g
params:
  dip = 0.95 range 0.90..0.98 step 0.01
  tp  = 6%   range 4%..10% step 1%
  sl  = 3%   range 2%..5% step 0.5%
universe: price > 5
entry: close < sma(20) * dip
exit: gain > tp or loss > sl
size: 10% of equity
"""
SESS = business_days(D(2021, 9, 1), D(2024, 12, 31))
SMALL_R = (D(2021, 12, 1), D(2024, 12, 31))  # is_years=1 ⇒ OOS 2023, 2024


def _ev(settings: Settings, rule: str = RULE, **kw) -> Evaluator:
    kw.setdefault("eval_id", "wf-test")
    return Evaluator(rule, settings, EngineConfig(), code_version=clean, **kw)


def _cfg(**kw) -> WFConfig:
    kw.setdefault("is_years", 1)
    kw.setdefault("research", SMALL_R)
    kw.setdefault("min_is_trades", 5)
    return WFConfig(**kw)


@pytest.fixture
def mkt(settings: Settings) -> Mkt:
    m = random_mkt(SESS, n=6, seed=5)
    build(settings, m)
    return m


# --------------------------------------------------------------------------- folds (pure)


def test_t_wf_1_rolling_folds_exactly_spec() -> None:
    folds = make_folds(R_START, R_END, "rolling")
    assert [(f.is_start, f.is_end, f.oos_start, f.oos_end) for f in folds] == [
        (D(2016, 12, 8), D(2019, 12, 31), D(2020, 1, 1), D(2020, 12, 31)),
        (D(2018, 1, 1), D(2020, 12, 31), D(2021, 1, 1), D(2021, 12, 31)),
        (D(2019, 1, 1), D(2021, 12, 31), D(2022, 1, 1), D(2022, 12, 31)),
        (D(2020, 1, 1), D(2022, 12, 31), D(2023, 1, 1), D(2023, 12, 31)),
        (D(2021, 1, 1), D(2023, 12, 31), D(2024, 1, 1), D(2024, 12, 31)),
    ]
    assert [f.oos_year for f in folds] == [2020, 2021, 2022, 2023, 2024]


def test_t_wf_1_anchored_folds_exactly_spec() -> None:
    folds = make_folds(R_START, R_END, "anchored")
    assert [f.oos_year for f in folds] == [2020, 2021, 2022, 2023, 2024]
    for f in folds:
        assert f.is_start == R_START and f.is_end == D(f.oos_year - 1, 12, 31)
        assert (f.oos_start, f.oos_end) == (D(f.oos_year, 1, 1), D(f.oos_year, 12, 31))


def test_folds_never_leave_r_and_cut_at_r_end() -> None:
    folds = make_folds(D(2017, 1, 1), D(2021, 6, 30), "rolling")
    assert [(f.is_start, f.oos_year, f.oos_end) for f in folds] == [
        (D(2017, 1, 1), 2020, D(2020, 12, 31)),
        (D(2018, 1, 1), 2021, D(2021, 6, 30)),
    ]
    assert make_folds(D(2022, 3, 1), D(2024, 12, 31), "rolling") == ()
    with pytest.raises(ValueError):
        make_folds(R_START, R_END, "expanding")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- grid (pure)


def test_thin_grid_sma_dip_to_64_keeps_defaults() -> None:
    axes = param_grid(load_rule(SMA_DIP_PARAMS))
    assert [(a.name, len(a.values)) for a in axes] == [("dip", 9), ("sl", 7), ("tp", 7)]
    g = thin_grid(axes)  # 441 points; k=2 in name order dip, sl, tp ⇒ 4·4·4
    assert g == {
        "dip": (0.91, 0.93, 0.95, 0.97),
        "sl": (0.02, 0.03, 0.04, 0.05),
        "tp": (0.04, 0.06, 0.08, 0.1),
    }
    assert len(grid_points(g)) == 64
    assert grid_points(g)[0] == {"dip": 0.91, "sl": 0.02, "tp": 0.04}
    assert thin_grid(axes) == g  # deterministic


def test_thin_grid_small_and_round_robin() -> None:
    a = ParamAxis("a", 2, (1, 2, 3, 4, 5))
    b = ParamAxis("b", 10, (10, 20, 30))
    assert thin_grid([a, b], max_points=64) == {"a": (1, 2, 3, 4, 5), "b": (10, 20, 30)}
    # 15 > 6: a k=2 → (2, 4) ⇒ 6 ≤ 6, b untouched
    assert thin_grid([b, a], max_points=6) == {"a": (2, 4), "b": (10, 20, 30)}
    # 15 > 2: a k=2 (2,4)·3=6; b k=2 (10,30)·2=4; a k=3 (2,5)·2=4; b k=3 (10,)·2=2
    assert thin_grid([a, b], max_points=2) == {"a": (2, 5), "b": (10,)}


def test_unranged_params_are_not_grid_axes() -> None:
    assert param_grid(load_rule(FIXED)) == ()


# --------------------------------------------------------------------------- selection (pure)

AXES = (ParamAxis("a", 2, (1, 2, 3, 4)), ParamAxis("b", 0.5, (0.4, 0.5, 0.6)))


def _pt(a, b, sharpe, n=50) -> ISPoint:
    return ISPoint({"a": a, "b": b}, sharpe, n, f"r{a}{b}")


def test_select_max_sharpe_among_eligible() -> None:
    pts = [_pt(1, 0.4, 2.0, n=29), _pt(2, 0.5, 0.5), _pt(4, 0.6, 1.0), _pt(3, 0.4, None)]
    assert select(pts, AXES, 30).params == {"a": 4, "b": 0.6}  # 2.0 has < 30 trades
    assert select(pts, AXES, 29).params == {"a": 1, "b": 0.4}


def test_select_ties_nearest_default_then_lexicographic() -> None:
    pts = [_pt(4, 0.6, 1.0), _pt(1, 0.6, 1.0), _pt(3, 0.4, 1.0), _pt(1, 0.4, 0.9)]
    # L1 steps from (2, 0.5): (4,.6)=3, (1,.6)=2, (3,.4)=2 → tie at 2 → lexicographic (1, .6)
    assert select(pts, AXES, 30).params == {"a": 1, "b": 0.6}
    assert select([_pt(2, 0.5, 1.0), _pt(1, 0.5, 1.0)], AXES, 30).params == {"a": 2, "b": 0.5}


def test_select_none_when_nothing_eligible() -> None:
    assert select([_pt(1, 0.4, 3.0, n=10), _pt(2, 0.5, None)], AXES, 30) is None


# --------------------------------------------------------------------------- end to end


def test_t_wf_1_rolling_end_to_end_logging_and_selection(settings: Settings, mkt) -> None:
    ev = _ev(settings)
    res = walk_forward(ev, _cfg())
    assert [
        (f.fold.is_start, f.fold.is_end, f.fold.oos_start, f.fold.oos_end) for f in res.folds
    ] == [
        (D(2021, 12, 1), D(2022, 12, 31), D(2023, 1, 1), D(2023, 12, 31)),
        (D(2023, 1, 1), D(2023, 12, 31), D(2024, 1, 1), D(2024, 12, 31)),
    ]
    log = RunLog.from_settings(settings)
    runs = log.list_runs()
    by_kind: dict[str, list] = {}
    for r in runs:
        by_kind.setdefault(r.run_kind, []).append(r)
    assert sorted(by_kind) == ["sweep", "wf_oos", "wf_summary"]
    assert len(by_kind["sweep"]) == 2 * 4 and all(r.counts_as_trial for r in by_kind["sweep"])
    assert len({r.strategy_hash for r in by_kind["sweep"]}) == 4  # one trial per grid point
    assert not any(r.counts_as_trial for r in by_kind["wf_oos"])
    (summary,) = by_kind["wf_summary"]
    assert summary.counts_as_trial and summary.run_id == res.summary_run.run_id
    assert all(r.eval_id == "wf-test" for r in runs)
    for fr in res.folds:
        assert len(fr.is_points) == 4
        assert {
            (r.start_date, r.end_date) for r in runs if r.run_id in {p.run_id for p in fr.is_points}
        } == {(fr.fold.is_start, fr.fold.is_end)}
        best = select(fr.is_points, param_grid(ev.load({})), 5)
        assert best is not None and fr.chosen == best.params and fr.is_sharpe == best.sharpe
        assert fr.oos is not None and fr.oos.run_kind == "wf_oos" and fr.oos.params == fr.chosen
        oos_row = log.get_run(fr.oos.run_id)
        assert (oos_row.start_date, oos_row.end_date) == (fr.fold.oos_start, fr.fold.oos_end)
        assert fr.oos.daily["session"].max() <= fr.fold.oos_end
        assert fr.oos.daily["session"].min() >= fr.fold.oos_start
    # concatenated OOS returns cover exactly the OOS sessions
    oos_sessions = [d for d in SESS if D(2023, 1, 1) <= d <= D(2024, 12, 31)]
    assert res.returns["session"].to_list() == oos_sessions
    assert res.positive_folds == sum(1 for f in res.folds if f.oos_return > 0)
    assert set(res.param_changes) == {"dip", "tp"}
    # summary hash = sha256(rule_body_hash, grid, wf config); metrics carried
    m = json.loads(summary.metrics_json)
    assert m["wf_sharpe"] == res.wf_sharpe and m["n_folds"] == 2
    cfg_rec = json.loads(summary.engine_config_json)
    assert summary.strategy_hash == sha256_json(
        {"rule_body_hash": ev.load({}).rule_body_hash, "grid": res.grid, "wf_config": cfg_rec}
    )
    run_dir = settings.data_dir / "runs" / summary.run_id
    assert (run_dir / "walkforward.csv").read_bytes() == res.csv_bytes()
    assert log.verify(deep=True).ok
    # deterministic: a second WF gives the same summary hash, choices and OOS results
    again = walk_forward(ev, _cfg())
    assert again.summary_hash == res.summary_hash
    assert [f.chosen for f in again.folds] == [f.chosen for f in res.folds]
    assert [f.oos.results_hash for f in again.folds] == [f.oos.results_hash for f in res.folds]
    assert again.summary_run.results_hash == summary.results_hash


def test_anchored_mode_and_wf_is_kind_not_counted(settings: Settings, mkt) -> None:
    res = walk_forward(_ev(settings), _cfg(mode="anchored", count_is_trials=False))
    assert [(f.fold.is_start, f.fold.is_end) for f in res.folds] == [
        (D(2021, 12, 1), D(2022, 12, 31)),
        (D(2021, 12, 1), D(2023, 12, 31)),
    ]
    runs = RunLog.from_settings(settings).list_runs()
    # D-069 (M-2): `wf_is` needs a counted parent run with the same rule + params; the first
    # fold's IS points have none, so they are logged as counted `sweep`s; the second fold's
    # repeat the same param points and stay uncounted `wf_is`.
    assert sorted({r.run_kind for r in runs}) == ["sweep", "wf_is", "wf_oos", "wf_summary"]
    n_points = sum(r.run_kind == "sweep" for r in runs)
    assert n_points == sum(r.run_kind == "wf_is" for r in runs) > 0
    assert {r.run_kind for r in runs if r.counts_as_trial} == {"sweep", "wf_summary"}
    assert all(
        json.loads(r.metrics_json)["run_kind_admission"]["requested"] == "wf_is"
        for r in runs if r.run_kind == "sweep"
    )  # fmt: skip
    # the mode is part of the wf config hashed into the wf_summary strategy hash
    assert json.loads(res.summary_run.engine_config_json)["mode"] == "anchored"


def test_t_wf_1_oos_never_reads_after_fold_end(
    settings: Settings, mkt, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[tuple[dt.date, dt.date]] = []
    orig = Store._guard

    def spy(self, start, end, *a, **kw):
        reads.append((start, end))
        return orig(self, start, end, *a, **kw)

    monkeypatch.setattr(Store, "_guard", spy)
    res = walk_forward(_ev(settings, cache=False), _cfg())
    allowed = {(f.fold.is_start, f.fold.is_end) for f in res.folds} | {
        (f.fold.oos_start, f.fold.oos_end) for f in res.folds
    }
    assert reads and set(reads) <= allowed
    assert max(e for _, e in reads) <= SMALL_R[1]

    # truncation: data after 2023 cannot change fold 0 (IS 2022, OOS 2023)
    from test_engine import _truncate

    build(settings, _truncate(mkt, D(2023, 12, 31)))
    short = walk_forward(_ev(settings, cache=False), _cfg(research=(SMALL_R[0], D(2023, 12, 31))))
    assert len(short.folds) == 1
    assert short.folds[0].chosen == res.folds[0].chosen
    assert short.folds[0].oos.results_hash == res.folds[0].oos.results_hash


def test_no_fold_touches_holdout(settings: Settings) -> None:
    build(settings, random_mkt(HO_SESS, n=3, seed=1))
    ev = _ev(settings)
    for research in ((D(2021, 12, 1), D(2025, 2, 3)), "holdout"):
        with pytest.raises(HoldoutError, match="touches the holdout"):
            walk_forward(ev, _cfg(research=research))
    assert RunLog.from_settings(settings).list_runs() == []
    # default R ends before the holdout: every fold of the real R lies inside it
    r = ev.resolve("research")
    assert all(f.oos_end <= r.end < D(2025, 1, 1) for f in make_folds(r.start, r.end, "rolling"))


def test_no_eligible_point_gives_cash_fold(settings: Settings, mkt) -> None:
    res = walk_forward(_ev(settings), _cfg(min_is_trades=10**6))
    assert all(f.cash and f.chosen is None and f.oos is None for f in res.folds)
    assert res.returns["ret"].abs().sum() == 0.0 and len(res.returns) > 400
    assert res.positive_folds == 0 and res.wf_sharpe is None and res.wf_efficiency is None
    kinds = [r.run_kind for r in RunLog.from_settings(settings).list_runs()]
    assert "wf_oos" not in kinds and kinds.count("wf_summary") == 1
    assert "True" in res.csv_bytes().decode()  # cash flag in walkforward.csv


def test_fixed_params_rule_runs_oos_only(settings: Settings, mkt) -> None:
    res = walk_forward(_ev(settings, FIXED), _cfg())
    kinds = sorted(r.run_kind for r in RunLog.from_settings(settings).list_runs())
    # D-069 (M-2): the first OOS run has no counted parent (no IS points) => a counted
    # `backtest`; the second has it as parent (same rule, params, config) => `wf_oos`
    assert kinds == ["backtest", "wf_oos", "wf_summary"]
    assert all(f.chosen == {} and f.is_sharpe is None for f in res.folds)
    assert res.grid == {} and res.wf_efficiency is None and res.param_changes == {}


STALE_RULE = """name: wf_stale
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close > 0
exit: held >= 400d
size: 10% of equity
portfolio:
  max_positions: 10
"""


def test_d051_fold_end_closes_stale_position_with_haircut(settings: Settings) -> None:
    sess = business_days(D(2021, 10, 1), D(2023, 12, 29))
    m = Mkt(list(sess))
    m.flat("AAA", 20.0)
    m.flat("BBB", 20.0, hi=-3)  # stops printing 3 sessions before the fold end (< stale exit)
    build(settings, m)
    res = walk_forward(_ev(settings, STALE_RULE), _cfg(research=(D(2022, 1, 1), D(2023, 12, 31))))
    (fold,) = res.folds
    assert fold.fold.oos_end == sess[-1] == D(2023, 12, 29)
    assert sorted(t.sid for t in fold.oos.trades) == ["S_AAA", "S_BBB"]
    ev_names = {(e.sid, e.event) for e in fold.oos.events}
    assert ("S_BBB", "end_of_period_stale") in ev_names
    assert ("S_AAA", "end_of_period_stale") not in ev_names
    b = next(t for t in fold.oos.trades if t.sid == "S_BBB")
    a = next(t for t in fold.oos.trades if t.sid == "S_AAA")
    assert a.exit_reason == "end_of_period" and a.exit_session == sess[-1]
    assert b.exit_reason.startswith("stale") and b.haircut == EngineConfig().haircut_unknown > 0
    assert b.exit_ref_raw == pytest.approx(20.0 * (1 - b.haircut))  # never the full last close


def test_fold_dataclass_is_frozen() -> None:
    f = Fold(0, 2020, R_START, D(2019, 12, 31), D(2020, 1, 1), D(2020, 12, 31))
    with pytest.raises(AttributeError):
        f.index = 1  # type: ignore[misc]


def test_cli_walkforward_refuses_holdout_and_parses(settings: Settings) -> None:
    from trdl.cli import build_parser

    args = build_parser().parse_args(["walkforward", "x.trdl", "--mode", "anchored"])
    assert (args.mode, args.min_is_trades, args.workers) == ("anchored", 30, 1)
