"""M3 sanity suite + CLI end to end (spec §11/§12): T-SANITY-1 planted edge,
T-SANITY-2 noise sweep → REJECT, T-SANITY-3 beta only fails C6, T-E2E-M3 `trdl eval run` +
`trdl runs verify --deep`, exit code 5 on REJECT. Synthetic markets only (`synth_markets`).

The sanity tests run full evaluations (hundreds of engine runs) and are marked `slow`."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
from synth_markets import (
    market_proxy_mkt,
    planted_edge_mkt,
    random_walk_mkt,
    research_override,
    sessions,
)
from test_engine import build, clean

from trdl import cli
from trdl.config import Settings
from trdl.eval.full import FullConfig, run_full
from trdl.eval.runner import Evaluator
from trdl.eval.verdict import FAIL, INSUFFICIENT, PASS, REJECT
from trdl.eval.walkforward import WFConfig
from trdl.safeguards.runlog import RunLog

D = dt.date
SESS = sessions(D(2018, 6, 1), D(2024, 12, 31))
OVERRIDE = research_override(("2019-01-01", "2022-12-31"), ("2023-01-01", "2024-12-31"))

PLANTED = """name: planted_gap
params:
  g = -5% range -7%..-3% step 1%
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: gap < g
  rank by gap asc
exit: held >= 3d
size: 10% of equity
portfolio:
  max_positions: 10
"""

NOISE = """name: noise_gap
params:
  g    = -1% range -2.8%..-1% step 0.2%
  hold = 3d  range 1d..5d step 1d
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: gap < g
  rank by gap asc
exit: held >= hold
size: 10% of equity
portfolio:
  max_positions: 10
"""

BETA = """name: beta_only
universe: price > 5
entry: close > 0
exit: held >= 5000d
size: 95% of equity
portfolio:
  max_positions: 1
  max_position: 100%
"""


@pytest.fixture
def periods(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRDL_PERIODS_OVERRIDE", json.dumps(OVERRIDE))


def _status(fe) -> dict[str, str]:
    return {r.id: r.status for r in fe.verdict.results}


# --------------------------------------------------------------------------- T-SANITY-1


@pytest.mark.slow
def test_t_sanity_1_planted_edge(settings: Settings, periods: None) -> None:
    build(settings, planted_edge_mkt(SESS, drift_bps=40.0))
    conf = FullConfig(seeds=200, wf=WFConfig(is_years=1),
                      skip=frozenset({"anchored", "regimes"}))  # fmt: skip
    fe = run_full(PLANTED, settings, conf, code_version=clean)
    st = _status(fe)
    for c in ("C2", "C5", "C7", "C8"):
        assert st[c] == PASS, (c, [r for r in fe.verdict.results if r.id == c])
    assert fe.dsr is not None and fe.dsr > 0.95
    assert fe.trials.n_raw < 60  # "small N": this evaluation's own trials only
    assert len(fe.wf.folds) == 5


# --------------------------------------------------------------------------- T-SANITY-2


@pytest.mark.slow
def test_t_sanity_2_noise_sweep_rejected(settings: Settings, periods: None) -> None:
    build(settings, random_walk_mkt(SESS, n=6, seed=5, vol=0.03))
    ev = Evaluator(NOISE, settings, eval_id="ev-noise-sweep", code_version=clean)
    gs = [f"{-1.0 - 0.2 * i:.1f}%" for i in range(10)]
    outs = [ev.run({"g": g, "hold": f"{h}d"}, "research") for g in gs for h in range(1, 6)]
    assert len(outs) == 50
    best = max(outs, key=lambda o: o.metrics.sharpe if o.metrics.sharpe is not None else -9)
    assert best.metrics.sharpe is not None and best.metrics.sharpe > 0  # looks positive ...
    conf = FullConfig(params=dict(best.params), seeds=200, wf=WFConfig(is_years=1),
                      skip=frozenset({"anchored", "stability", "regimes"}))  # fmt: skip
    fe = run_full(NOISE, settings, conf, code_version=clean)
    st = _status(fe)
    assert fe.verdict.verdict == REJECT  # ... but the verdict is REJECT
    assert fe.trials.n_raw >= 50
    assert st["C3"] in (FAIL, INSUFFICIENT) or st["C5"] == FAIL or st["C7"] in (FAIL, INSUFFICIENT)
    assert st["C3"] in (FAIL, INSUFFICIENT)  # deflated by the 50-variant sweep


# --------------------------------------------------------------------------- T-SANITY-3


@pytest.mark.slow
def test_t_sanity_3_beta_only_fails_c6(settings: Settings, periods: None) -> None:
    build(settings, market_proxy_mkt(SESS))
    conf = FullConfig(seeds=5, skip=frozenset({"baselines", "wf", "anchored", "stability",
                                               "regimes"}))  # fmt: skip
    fe = run_full(BETA, settings, conf, code_version=clean)
    st = _status(fe)
    assert fe.main.metrics.sharpe is not None and fe.main.metrics.sharpe > 0.5
    assert st["C2"] == PASS  # a pretty equity curve ...
    assert fe.alpha is not None and fe.alpha.beta > 0.8
    assert st["C6"] == FAIL  # ... that is just the market
    assert fe.verdict.verdict == REJECT


# --------------------------------------------------------------------------- T-E2E-M3


@pytest.fixture
def cli_env(settings: Settings, periods: None, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    return settings


def test_t_e2e_m3_eval_run_cli_and_verify_deep(
    cli_env: Settings, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sess = sessions(D(2018, 9, 3), D(2023, 3, 31))
    build(cli_env, random_walk_mkt(sess, n=6, seed=4))
    rule = tmp_path / "noise.trdl"
    rule.write_text(NOISE)
    rc = cli.main(["eval", "run", str(rule), "--seeds", "5", "--skip", "wf,anchored,stability"])
    out = capsys.readouterr().out
    assert rc == cli.EXIT_VERDICT  # REJECT (5 seeds ⇒ C5 insufficient at least) → exit 5
    assert "verdict: FAIL (REJECT)" in out
    report = Path(out.split("report: ")[1].split()[0])
    names = {p.name for p in report.parent.iterdir()}
    assert names >= {"report.md", "report.json", "surface.csv", "walkforward.csv",
                     "baselines.csv", "per_year.csv", "regimes.csv", "periods.csv",
                     "rule.trdl", "rule.canonical.trdl", "baseline_band.csv"}  # fmt: skip
    from trdl.dashboard.charts import read_band_csv

    band = read_band_csv(report.parent / "baseline_band.csv")  # the dashboard's reader
    assert band is not None and len(band.dates) > 100
    assert all(a <= b <= c for a, b, c in zip(band.p5, band.p50, band.p95, strict=True))
    log = RunLog.from_settings(cli_env)
    ev_rows = log.list_evals()
    assert len(ev_rows) == 1 and ev_rows[0].verdict == REJECT
    assert cli.main(["runs", "verify", "--deep"]) == cli.EXIT_OK
    assert "verify: ok" in capsys.readouterr().out
    # the other spec §11 names parse and dispatch
    for argv in (["eval", "walkforward", str(rule)], ["eval", "stability", str(rule)],
                 ["eval", "baselines", str(rule), "--seeds", "3"]):  # fmt: skip
        assert cli.build_parser().parse_args(argv).cmd_path.startswith("eval ")
    assert cli.main(["eval", "baselines", str(rule), "--seeds", "3"]) == cli.EXIT_OK
    assert cli.main(["eval", "run", str(tmp_path / "missing.trdl")]) == cli.EXIT_USAGE


def test_seed_band_percentiles_and_csv() -> None:
    from trdl.eval.baselines import SeedBand

    sess = [D(2020, 1, 2), D(2020, 1, 3)]
    curves = [[100.0 + i, float("nan") if i else 50.0] for i in range(101)]
    b = SeedBand.of(sess, curves)
    assert b.p5 == (105.0, 50.0) and b.p50 == (150.0, 50.0) and b.p95 == (195.0, 50.0)
    assert b.csv_bytes().decode().splitlines() == [
        "session,p5,p50,p95",
        "2020-01-02,105.0,150.0,195.0",
        "2020-01-03,50.0,50.0,50.0",
    ]
    allnan = SeedBand.of(sess[:1], [[float("nan")]])
    assert allnan.csv_bytes().decode().splitlines()[1] == "2020-01-02,,,"
    with pytest.raises(ValueError):
        SeedBand.of(sess, [[1.0]])
