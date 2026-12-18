"""Parameter stability: neighbour generation (T-STAB-1), score / fragile / isolated-peak
on hand-built surfaces, sweep logging + panel reuse on the synthetic store."""

from __future__ import annotations

import csv
import datetime as dt
import io
import itertools

import pytest
from test_engine import HO_SESS, LA_SESS, START, build, clean, random_mkt
from test_eval_runner import SMA_DIP, _count_prepare

from trdl.config import EngineConfig, Settings
from trdl.dsl.strategy import load_rule
from trdl.eval.runner import Evaluator
from trdl.eval.stability import (
    Axis,
    SurfacePoint,
    assess,
    axes_of,
    neighbours,
    stability,
)
from trdl.safeguards.holdout import HoldoutError
from trdl.safeguards.runlog import RunLog

D = dt.date


def _ax(name: str, n: int, centre: int) -> Axis:
    return Axis(name, tuple(range(n)), centre)


def _idx(nb) -> set[tuple[int, ...]]:
    return {tuple(p.params[k] for k in sorted(p.params)) for p in nb}


# --------------------------------------------------------------------------- T-STAB-1 points


def test_t_stab_1_one_param_oat_and_grid_dedupe() -> None:
    nb = neighbours([_ax("a", 7, 3)])
    assert [p.params["a"] for p in nb] == [1, 2, 4, 5]  # ±1 grid duplicates removed
    assert [p.steps for p in nb] == [{"a": -2}, {"a": -1}, {"a": 1}, {"a": 2}]
    assert [p.distance for p in nb] == [2, 1, 1, 2]
    assert all(p.kind == "oat" for p in nb)


def test_t_stab_1_clipping_at_range_edges() -> None:
    assert [p.params["a"] for p in neighbours([_ax("a", 7, 0)])] == [1, 2]
    assert [p.params["a"] for p in neighbours([_ax("a", 7, 6)])] == [4, 5]
    nb = neighbours([_ax("a", 7, 1)])  # −2 clips onto index 0 == the −1 point
    assert [p.params["a"] for p in nb] == [0, 2, 3]
    assert [p.steps["a"] for p in nb] == [-1, 1, 2]  # steps are the clipped offsets
    assert [p.params["a"] for p in neighbours([_ax("a", 2, 0)])] == [1]


@pytest.mark.parametrize(("k", "expected"), [(2, 8 + 4), (3, 12 + 26 - 6), (4, 16)])
def test_t_stab_1_full_grid_only_for_k_le_3(k: int, expected: int) -> None:
    axes = [_ax(f"p{i}", 9, 4) for i in range(k)]
    nb = neighbours(axes)
    assert len(nb) == expected == len(_idx(nb))  # no duplicates
    assert (4,) * k not in _idx(nb)  # never the centre
    if k <= 3:
        grid = {tuple(4 + d for d in ds) for ds in itertools.product((-1, 0, 1), repeat=k)}
        assert grid - {(4,) * k} <= _idx(nb)  # the full 3^k − 1 grid
        assert sum(p.kind == "grid" for p in nb) == 3**k - 1 - 2 * k
    else:
        assert all(p.kind == "oat" for p in nb) and all(len(p.steps) == 1 for p in nb)


def test_t_stab_1_grid_clipped_at_corner() -> None:
    nb = neighbours([_ax("a", 5, 0), _ax("b", 5, 0)])
    # oat: a+1, a+2, b+1, b+2; grid adds only (1, 1)
    assert _idx(nb) == {(1, 0), (2, 0), (0, 1), (0, 2), (1, 1)}
    assert [p.kind for p in nb].count("grid") == 1


def test_axes_of_compiled_rule_and_off_grid_refused() -> None:
    axes = axes_of(load_rule(SMA_DIP))
    assert [a.name for a in axes] == ["dip", "sl", "tp"]
    dip = axes[0]
    assert dip.values[dip.centre] == pytest.approx(0.95) and len(dip.values) == 9
    moved = axes_of(load_rule(SMA_DIP, overrides={"tp": 0.04}))
    assert moved[2].centre == 0
    with pytest.raises(ValueError, match="off its grid"):
        axes_of(load_rule(SMA_DIP, overrides={"tp": 0.065}, allow_off_grid=True))
    fixed = SMA_DIP.replace(" range 0.90..0.98 step 0.01", "").replace(
        " range 4%..10% step 1%", "").replace(" range 2%..5% step 0.5%", "")  # fmt: skip
    assert axes_of(load_rule(fixed)) == ()


# --------------------------------------------------------------------------- T-STAB-1 score


def _pt(sharpe: float | None, dist: int = 1) -> SurfacePoint:
    return SurfacePoint({}, {"a": dist}, "oat", sharpe, None, None, 0, None)


def test_t_stab_1_stable_surface_and_isolated_peak() -> None:
    pts = [_pt(0.9), _pt(0.8), _pt(0.6, 2), _pt(0.7, 2)]
    a = assess(1.0, pts, sigma_ann=0.2)
    assert a.stability_score == 1.0 and a.median_ratio == pytest.approx(0.75)
    assert not a.fragile and a.reasons == ()
    assert a.isolated_peak  # 1.0 > all, 1.0 − 0.75 > 0.2
    assert not assess(1.0, pts, sigma_ann=0.3).isolated_peak  # gap within σ
    assert not assess(1.0, pts, sigma_ann=None).isolated_peak
    assert not assess(1.0, [*pts, _pt(1.1, 2)], sigma_ann=0.01).isolated_peak  # not the max


def test_t_stab_1_fragile_rules() -> None:
    # a ±2 neighbour ≤ 0 alone is tolerated; a ±1 neighbour ≤ 0 is fragile
    ok = assess(1.0, [_pt(0.9), _pt(0.8), _pt(0.7, 2), _pt(-0.1, 2)], None)
    assert ok.stability_score == 0.75 and not ok.fragile
    bad = assess(1.0, [_pt(0.9), _pt(0.0), _pt(0.7, 2), _pt(0.8, 2)], None)
    assert bad.fragile and "±1-step" in bad.reasons[0]
    nul = assess(1.0, [_pt(0.9), _pt(None), _pt(0.7, 2), _pt(0.8, 2)], None)
    assert nul.fragile  # null Sharpe counts as 0
    # score boundary: 7/10 pass -> 0.7 ok; 6/10 -> fragile
    seven = [_pt(0.6, 2)] * 7 + [_pt(0.4, 2)] * 3
    assert assess(1.0, seven, None).stability_score == pytest.approx(0.7)
    assert not assess(1.0, seven, None).fragile
    six = [_pt(0.6, 2)] * 6 + [_pt(0.4, 2)] * 4
    r = assess(1.0, six, None)
    assert r.fragile and r.reasons == ("stability_score 0.60 < 0.7",)
    # the threshold is max(0, 0.5·SR_c): exactly half passes
    assert assess(1.0, [_pt(0.5, 2)], None).stability_score == 1.0
    low = assess(1.0, [_pt(0.4, 2)] * 3, None)
    assert low.median_ratio == pytest.approx(0.4) and any("median_ratio" in x for x in low.reasons)
    neg = assess(-0.2, [_pt(0.1, 2)], None)
    assert neg.fragile and neg.median_ratio is None
    none = assess(1.0, [], None)
    assert none.fragile and none.stability_score is None


# --------------------------------------------------------------------------- driver

ONE_RANGE = SMA_DIP.replace(" range 0.90..0.98 step 0.01", "").replace(
    " range 2%..5% step 0.5%", ""
)  # only tp (an exit-only param) is ranged


@pytest.fixture
def mkt(settings: Settings):
    m = random_mkt(LA_SESS, seed=11)
    build(settings, m)
    return m


def _ev(settings: Settings, rule: str = ONE_RANGE) -> Evaluator:
    return Evaluator(rule, settings, EngineConfig(), eval_id="ev-stab", code_version=clean)


def test_sweep_logged_as_trials_and_panel_reused(
    settings: Settings, mkt, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_prepare(monkeypatch)
    ev = _ev(settings)
    res = stability(ev, period=(mkt.d(START), mkt.d(-1)))
    assert [p.params["tp"] for p in res.points] == pytest.approx([0.04, 0.05, 0.07, 0.08])
    assert res.centre is not None and res.centre.params["tp"] == pytest.approx(0.06)
    assert calls[0] == 2  # one panel per year chunk, reused by every exit-only point
    runs = RunLog.from_settings(settings).list_runs()
    assert len(runs) == 5
    assert {r.run_kind for r in runs} == {"sweep"} and all(r.counts_as_trial for r in runs)
    assert {r.eval_id for r in runs} == {"ev-stab"}
    assert len({r.strategy_hash for r in runs}) == 5
    rows = list(csv.DictReader(io.StringIO(res.csv_bytes().decode())))
    assert [r["kind"] for r in rows] == ["centre", "oat", "oat", "oat", "oat"]
    assert set(rows[0]) == {"kind", "steps", "tp", "sharpe", "cagr", "max_dd", "n_trades",
                            "exposure", "run_id"}  # fmt: skip
    assert rows[1]["steps"] == "tp:-2"
    md = res.markdown()
    assert "### tp (others at centre)" in md and "←" in md
    s = res.summary()
    assert s["n_neighbours"] == 4 and s["fragile"] == res.fragile
    assert res.applicable


def test_given_centre_not_rerun_and_two_param_heat_table(settings: Settings, mkt) -> None:
    rule = SMA_DIP.replace(" range 0.90..0.98 step 0.01", "").replace(
        " range 2%..5% step 0.5%", " range 2%..3% step 0.5%"
    )
    ev = _ev(settings, rule)
    period = (mkt.d(START), mkt.d(-1))
    main = ev.run({}, period)
    res = stability(ev, period=period, centre=main)
    assert res.centre is not None and res.centre.run_id == main.run_id
    runs = RunLog.from_settings(settings).list_runs()
    assert len(runs) == 1 + len(res.points)
    # sl grid 0.02, 0.025, 0.03 (centre at the top), tp 4..10 % (centre 6 %)
    assert len(res.points) == 4 + 2 + 2  # tp ±1,±2; sl −1,−2; diagonals (sl−1, tp±1)
    md = res.markdown()
    assert "### Sharpe: sl (rows) × tp (columns)" in md


def test_no_declared_range_runs_nothing(settings: Settings, mkt) -> None:
    fixed = ONE_RANGE.replace(" range 4%..10% step 1%", "")
    res = stability(_ev(settings, fixed), period=(mkt.d(START), mkt.d(-1)))
    assert not res.applicable and res.fragile and res.points == ()
    assert RunLog.from_settings(settings).list_runs() == []
    assert "not assessable" in res.markdown()


def test_holdout_refused_before_any_run(settings: Settings) -> None:
    m = random_mkt(HO_SESS, n=3, seed=1)
    build(settings, m)
    with pytest.raises(HoldoutError):
        stability(_ev(settings), period=(D(2024, 10, 1), D(2025, 1, 2)))
    assert RunLog.from_settings(settings).list_runs() == []


def test_cli_stability_and_regimes_parse_and_reject_bad_param(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from trdl.cli import build_parser, main

    a = build_parser().parse_args(["eval", "stability", "x.trdl", "--param", "tp=0.05"])
    assert (a.param, a.workers, a.eval_id) == (["tp=0.05"], 1, None)
    b = build_parser().parse_args(["eval", "regimes", "x.trdl", "--period", "dev"])
    assert b.period == "dev"
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    f = tmp_path / "r.trdl"
    f.write_text(ONE_RANGE)
    assert main(["eval", "stability", str(f), "--param", "tp"]) == 2
    assert main(["eval", "regimes", str(f), "--param", "=1"]) == 2
