"""T-TRIAL-1 (M3 spec §5, D-023/D-037/D-040/D-048): trial registry, V[SR] floor, N_eff, CLI."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from trdl import cli
from trdl.config import Settings
from trdl.eval.stats import expected_max_sr
from trdl.eval.trials import (
    counted_trials,
    equity_returns,
    load_trial_returns,
    n_eff,
    participation_ratio,
    research_sessions,
    sharpe_daily_of,
    trial_status,
    var_sr,
    var_sr_robust,
)
from trdl.hashing import canonical_json
from trdl.safeguards.runlog import RunInput, RunLog

T0 = dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.UTC)
R_START, R_END = dt.date(2016, 12, 8), dt.date(2024, 12, 31)


def make_run(i: int, h: int, **over: object) -> RunInput:
    base: dict[str, object] = dict(
        started_at_utc=T0 + dt.timedelta(minutes=i),
        finished_at_utc=T0 + dt.timedelta(minutes=i, seconds=7),
        status="ok",
        research_family="fam",
        strategy_name="s",
        strategy_hash=f"{h:064x}",
        rule_text="r",
        params_json=canonical_json({"p": h}),
        engine_config_json=canonical_json({"costs": True}),
        period_name="dev",
        code_git_sha="nogit",
        code_dirty=True,
        start_date=dt.date(2017, 1, 3),
        end_date=dt.date(2022, 12, 30),
        results_hash=f"{i + 1:08x}" + "0" * 56,
        n_trades=10,
        metrics_json=canonical_json({"sharpe_daily": 0.01 * h}),
    )
    base.update(over)
    return RunInput(**base)  # type: ignore[arg-type]


def sessions(n: int, start: dt.date = dt.date(2017, 1, 2)) -> list[dt.date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def write_equity(run_dir: Path, days: list[dt.date], rets: np.ndarray) -> None:
    eq = 100_000.0 * np.cumprod(1.0 + np.concatenate([[0.0], rets]))
    run_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {"session": days, "cash": eq, "positions_value": 0.0, "equity": eq, "n_positions": 0}
    ).write_csv(run_dir / "equity.csv")


@pytest.fixture
def log(settings: Settings) -> RunLog:
    return RunLog.from_settings(settings)


# --- N_raw ------------------------------------------------------------------------------


def test_n_raw_global_dedup_and_exclusions(log: RunLog) -> None:
    log.append_run(make_run(0, 1, research_family="a"))
    log.append_run(make_run(1, 1, research_family="a"))  # identical hash re-run: no new trial
    log.append_run(make_run(2, 2, research_family="b"))  # new family does NOT reset (D-023)
    log.append_run(make_run(3, 3, research_family="c"))  # param change => new trial
    for j, kind in enumerate(["variant", "baseline", "wf_is", "wf_oos", "holdout_baseline"]):
        log.append_run(make_run(10 + j, 100 + j, run_kind=kind))
    log.append_run(make_run(20, 200, status="error", results_hash=None))
    log.append_run(make_run(21, 201, status="refused_holdout", results_hash=None))
    log.append_run(make_run(22, 202, holdout_unlock_id="u1", run_kind="holdout"))
    log.append_run(make_run(23, 203, run_kind="sweep"))
    log.append_run(make_run(24, 204, run_kind="wf_summary"))
    trials = counted_trials(log.list_runs())
    assert [int(t.strategy_hash, 16) for t in trials] == [1, 2, 3, 203, 204]
    assert {t.research_family for t in trials} == {"a", "b", "c", "fam"}


def test_latest_run_represents_trial(log: RunLog) -> None:
    a = log.append_run(make_run(0, 1, metrics_json=canonical_json({"sharpe_daily": 0.1})))
    b = log.append_run(make_run(1, 1, metrics_json=canonical_json({"sharpe_daily": 0.2})))
    log.append_run(make_run(2, 1, run_kind="variant"))  # not a counted run
    (t,) = counted_trials(log.list_runs())
    assert t.run_id == b.run_id != a.run_id and t.sharpe_daily == 0.2


def test_sharpe_daily_of() -> None:
    assert sharpe_daily_of(canonical_json({"sharpe_daily": 0.05})) == 0.05
    m1 = canonical_json({"sharpe_daily_ann": math.sqrt(252) * 0.03})  # M1 runner metrics
    assert sharpe_daily_of(m1) == pytest.approx(0.03)
    assert sharpe_daily_of(canonical_json({"sharpe_daily": None, "x": 1})) is None
    assert sharpe_daily_of(None) is None


# --- V[SR] ------------------------------------------------------------------------------


def test_var_sr_floor() -> None:
    assert var_sr([], 2000) == (1 / 2000, 1 / 2000, True)
    assert var_sr([0.3], 2000) == (1 / 2000, 1 / 2000, True)  # < 2 trials => floor
    assert var_sr([0.01, 0.011], 2000)[2]  # tiny dispersion => floor
    v, floor, floored = var_sr([0.0, 0.1, 0.2], 2000)
    assert v == pytest.approx(0.01) and not floored and floor == 1 / 2000  # ddof=1
    with pytest.raises(ValueError):
        var_sr([0.1, 0.2], 0)


# --- N_eff ------------------------------------------------------------------------------


def test_participation_ratio_extremes() -> None:
    assert participation_ratio(np.ones((4, 4))) == pytest.approx(1.0)
    assert participation_ratio(np.eye(4)) == pytest.approx(4.0)


def test_n_eff_identical_and_independent() -> None:
    rng = np.random.default_rng(7)
    days = sessions(600)
    base = rng.normal(0, 0.01, 600)
    same = {f"h{i}": dict(zip(days, base * (1 + i), strict=True)) for i in range(5)}
    ne = n_eff(same)
    assert ne.value == pytest.approx(1.0) and ne.n_used == 5 and ne.n_excluded == 0
    indep = {f"h{i}": dict(zip(days, rng.normal(0, 0.01, 600), strict=True)) for i in range(5)}
    assert n_eff(indep).value == pytest.approx(5.0, abs=0.3)
    # two correlated clusters => ~2
    a, b = rng.normal(0, 0.01, 600), rng.normal(0, 0.01, 600)
    clus = {
        f"h{i}": dict(zip(days, (a if i < 3 else b) + rng.normal(0, 1e-4, 600), strict=True))
        for i in range(6)
    }
    assert n_eff(clus).value == pytest.approx(2.0, abs=0.1)


def test_n_eff_exclusions() -> None:
    rng = np.random.default_rng(1)
    days = sessions(600)
    rets = {
        "long1": dict(zip(days, rng.normal(0, 0.01, 600), strict=True)),
        "long2": dict(zip(days, rng.normal(0, 0.01, 600), strict=True)),
        "short": dict(zip(days[:100], rng.normal(0, 0.01, 100), strict=True)),
        "flat": dict.fromkeys(days, 0.0),
        "late": dict(
            zip(sessions(300, dt.date(2030, 1, 1)), rng.normal(0, 0.01, 300), strict=True)
        ),
    }
    ne = n_eff(rets)
    assert ne.n_used == 2 and ne.n_excluded == 3
    assert n_eff({}).value is None
    assert n_eff({"x": rets["long1"]}).value == 1.0


def test_equity_returns_restricted_to_r(tmp_path: Path) -> None:
    days = [dt.date(2024, 12, 30), dt.date(2024, 12, 31), dt.date(2025, 1, 2)]
    write_equity(tmp_path, days, np.array([0.01, 0.5]))
    r = equity_returns(tmp_path / "equity.csv", R_START, R_END)
    assert list(r) == [dt.date(2024, 12, 31)]  # holdout-dated return dropped, first has no prior
    assert r[dt.date(2024, 12, 31)] == pytest.approx(0.01)


# --- end to end ---------------------------------------------------------------------------


def test_trial_status_with_missing_equity(log: RunLog, settings: Settings) -> None:
    runs_dir = settings.data_dir / "runs"
    rng = np.random.default_rng(3)
    days = sessions(400)
    base = rng.normal(0, 0.01, 399)
    for h in (1, 2, 3):
        rec = log.append_run(make_run(h, h))
        if h != 3:  # trial 3 has no run dir
            write_equity(runs_dir / rec.run_id, days, base * h)
    runs = log.list_runs()
    rets, missing = load_trial_returns(counted_trials(runs), runs_dir, R_START, R_END)
    assert missing == 1 and len(rets) == 2
    st = trial_status(runs, runs_dir, R_START, R_END, t_sessions=2000)
    assert st.n_raw == 3 and st.n_equity_missing == 1 and st.by_family == {"fam": 3}
    assert st.n_eff.value == pytest.approx(1.0) and st.n_eff.n_used == 2
    assert st.var_floored and st.var_sr == 1 / 2000  # var(0.01,0.02,0.03)=1e-4 < 5e-4
    assert st.sr0 == pytest.approx(expected_max_sr(3, 1 / 2000))
    assert st.sr0_ann == pytest.approx(st.sr0 * math.sqrt(252))
    assert st.var_raw_floored and st.var_sr_raw == 1 / 2000  # raw still reported (D-063)
    assert st.sr0_raw_ann == pytest.approx(st.sr0_ann)


def test_hurdle_rises_with_n() -> None:
    """Spec §6 intuition: V at floor, T ~ 2030, N=100 => SR0 ~ 0.89 annualised."""
    ann = [expected_max_sr(n, 1 / 2030) * math.sqrt(252) for n in (2, 10, 100, 1000)]
    assert ann == sorted(ann) and ann[2] == pytest.approx(0.89, abs=0.02)


def test_research_sessions(tmp_path: Path) -> None:
    cal = tmp_path / "calendar.parquet"
    pl.DataFrame(
        {"session": [dt.date(2016, 12, 7), *sessions(5), dt.date(2025, 1, 2)]}
    ).write_parquet(cal)
    assert research_sessions(cal, R_START, R_END) == 5


def test_cli_trials_status(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    assert cli.main(["trials", "status"]) == cli.EXIT_OTHER  # no calendar yet
    assert "calendar not built" in capsys.readouterr().err
    cal = settings.data_dir / "parquet" / "calendar.parquet"
    cal.parent.mkdir(parents=True)
    pl.DataFrame({"session": sessions(2000, dt.date(2017, 1, 2))}).write_parquet(cal)
    log = RunLog.from_settings(settings)
    log.append_run(make_run(0, 1, research_family="a"))
    log.append_run(make_run(1, 2, research_family="b"))
    assert cli.main(["trials", "status"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "T=2000 sessions" in out
    assert "N_raw: 2 (global, D-023; by family: a=1, b=1)" in out
    assert "N_eff: n/a" in out and "2 missing equity.csv" in out
    assert "V[SR] (robust, D-063): 0.0005 (floored at 1/T)" in out
    assert "raw V[SR] (sample variance, informational): 0.0005" in out
    sr0_ann = expected_max_sr(2, 1 / 2000) * math.sqrt(252)
    assert f"SR0 hurdle (annualised, N=N_raw): {sr0_ann:.3f}" in out


# --------------------------------------------------------------------------- D-063 robust V[SR]


def test_var_sr_robust_mad_and_floor() -> None:
    assert var_sr_robust([], 2000) == (1 / 2000, 1 / 2000, True)
    assert var_sr_robust([0.3], 2000)[2]
    v, floor, floored = var_sr_robust([0.0, 0.1, 0.2], 2000)  # median 0.1, MAD 0.1
    assert v == pytest.approx((1.4826 * 0.1) ** 2) and not floored and floor == 1 / 2000
    assert var_sr_robust([0.01, 0.011, 0.012], 2000)[2]  # tiny dispersion => floor
    with pytest.raises(ValueError):
        var_sr_robust([0.1, 0.2], 0)


def test_robust_hurdle_ignores_cost_killed_outliers() -> None:
    """D-063: a few broken trials (annualised SR ≈ −6) blow up the raw variance but barely
    move the robust one; the raw figure is still computed."""
    rng = np.random.default_rng(0)
    sane = list(rng.normal(0.02, 0.02, 15))  # per-session SRs
    broken = [-6 / math.sqrt(252)] * 3
    t = 2000
    v_sane, _, _ = var_sr_robust(sane, t)
    v_rob, _, _ = var_sr_robust(sane + broken, t)
    v_raw, _, _ = var_sr(sane + broken, t)
    assert v_rob / v_sane < 2.0  # robust: small change
    assert v_raw / v_rob > 10.0  # raw: dominated by the outliers
    hurdle = lambda v: expected_max_sr(18, v) * math.sqrt(252)  # noqa: E731
    assert hurdle(v_raw) > 2.0 > hurdle(v_rob)
