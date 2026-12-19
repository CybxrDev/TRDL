"""Verdict + report (T-VER-1): every criterion flips the verdict at its threshold,
failing criteria first, insufficient = fail, C13 pending, too-good banner; pure helpers
(period slices, D-044 suspect split, concentration); `trdl eval full` end to end on the
synthetic store (report files, report_sha256 in `evals`, deep verify)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import math
import random

import polars as pl
import pytest
from synth import business_days
from test_engine import Mkt, build, clean, random_mkt

from trdl.config import Settings
from trdl.eval.full import (
    FullConfig,
    concentration,
    read_equity_csv,
    run_full,
    slice_period,
    suspect_split,
)
from trdl.eval.metrics import YearRow
from trdl.eval.report import evals_dir_of, record_eval, write_report
from trdl.eval.verdict import (
    FAIL,
    INFO,
    INSUFFICIENT,
    PASS,
    PENDING,
    PENDING_VERDICT,
    PROMISING,
    REJECT,
    Evidence,
    MinuteEvidence,
    VerdictCriteria,
    evaluate_criteria,
    judge,
)
from trdl.eval.walkforward import WFConfig
from trdl.safeguards.runlog import RunLog

D = dt.date
C = VerdictCriteria()

GOOD = Evidence(
    n_trades_r=100, n_trades_val=25, sharpe_r=0.5, cagr_r=0.01, sharpe_val=0.01,
    dsr=0.95, n_trials_raw=3, boot_sharpe_lo=0.01,
    random_select_pct=0.95, random_select_k=200, random_timing_pct=0.95, random_timing_k=200,
    alpha_ann=0.01, t_alpha=2.0, wf_sharpe=0.3, wf_efficiency=0.5, wf_positive_folds=3,
    wf_n_folds=5, stability_applicable=True, stability_fragile=False,
    sharpe_2x=0.01, cagr_2x=0.01, sharpe_delist=0.01,
    max_year_share=0.5, top10_share=0.49, positive_year_frac=0.5, net_pnl=1.0,
    minute=MinuteEvidence(0.5, 0.01, 0.01, 120, "m1"),
)  # fmt: skip


def _status(e: Evidence) -> dict[str, str]:
    return {r.id: r.status for r in evaluate_criteria(e, C)}


def test_t_ver_1_all_at_threshold_is_promising() -> None:
    v = judge(GOOD)
    assert v.verdict == PROMISING and v.failing == () and not v.too_good
    assert v.one_line() == "PASS (PROMISING)"
    st = _status(GOOD)
    assert st.pop("C12") == INFO and set(st.values()) == {PASS}
    assert sorted(st) == sorted(f"C{i}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13))


# (field, failing value, criterion) — each just across its §9 boundary
FLIPS = [
    ("n_trades_r", 99, "C1"),
    ("n_trades_val", 24, "C1"),
    ("sharpe_r", 0.4999, "C2"),
    ("cagr_r", 0.0, "C2"),
    ("sharpe_val", 0.0, "C2"),
    ("dsr", 0.9499, "C3"),
    ("boot_sharpe_lo", 0.0, "C4"),
    ("random_select_pct", 0.9499, "C5"),
    ("random_timing_pct", 0.9499, "C5"),
    ("alpha_ann", 0.0, "C6"),
    ("t_alpha", 1.999, "C6"),
    ("wf_sharpe", 0.2999, "C7"),
    ("wf_efficiency", 0.4999, "C7"),
    ("wf_positive_folds", 2, "C7"),
    ("stability_fragile", True, "C8"),
    ("stability_applicable", False, "C8"),
    ("sharpe_2x", 0.0, "C9"),
    ("cagr_2x", 0.0, "C9"),
    ("sharpe_delist", 0.0, "C10"),
    ("max_year_share", 0.5001, "C11"),
    ("top10_share", 0.5, "C11"),
    ("positive_year_frac", 0.4999, "C11"),
    ("net_pnl", 0.0, "C11"),
]


@pytest.mark.parametrize(("field", "value", "cid"), FLIPS)
def test_t_ver_1_each_criterion_flips_at_threshold(field: str, value: object, cid: str) -> None:
    e = dataclasses.replace(GOOD, **{field: value})
    v = judge(e)
    assert v.verdict == REJECT
    assert v.failing == (cid,)
    assert v.results[0].id == cid and v.results[0].status == FAIL  # failing listed first
    assert v.one_line() == f"FAIL (REJECT): {cid}"


@pytest.mark.parametrize(
    ("field", "cid"),
    [("n_trades_val", "C1"), ("sharpe_val", "C2"), ("dsr", "C3"), ("boot_sharpe_lo", "C4"),
     ("random_timing_pct", "C5"), ("t_alpha", "C6"), ("wf_sharpe", "C7"),
     ("stability_applicable", "C8"), ("cagr_2x", "C9"), ("sharpe_delist", "C10"),
     ("top10_share", "C11")],
)  # fmt: skip
def test_missing_input_is_insufficient_and_fails(field: str, cid: str) -> None:
    v = judge(dataclasses.replace(GOOD, **{field: None}))
    assert v.verdict == REJECT and v.failing == (cid,)
    assert v.results[0].status == INSUFFICIENT


def test_c5_seed_count_and_nan_values() -> None:
    few = dataclasses.replace(GOOD, random_select_k=199)
    assert _status(few)["C5"] == INSUFFICIENT and judge(few).verdict == REJECT
    # a clear fail stays a fail even with too few seeds
    assert _status(dataclasses.replace(few, random_timing_pct=0.1))["C5"] == FAIL
    assert _status(dataclasses.replace(GOOD, sharpe_r=math.nan))["C2"] == INSUFFICIENT


def test_c11_losing_rule_fails_even_without_shares() -> None:
    e = dataclasses.replace(GOOD, net_pnl=-5.0, top10_share=None, max_year_share=None)
    assert _status(e)["C11"] == FAIL


def test_c12_informational_never_fails() -> None:
    e = dataclasses.replace(GOOD, regime_warnings=("90% of net P&L comes from trend=bull",))
    v = judge(e)
    assert v.verdict == PROMISING
    c12 = next(r for r in v.results if r.id == "C12")
    assert c12.status == INFO and "trend=bull" in c12.detail


def test_c13_pending_and_minute_thresholds() -> None:
    v = judge(dataclasses.replace(GOOD, minute=None))
    assert v.verdict == PENDING_VERDICT and v.pending == ("C13",) and v.failing == ()
    assert v.results[0].id == "C13" and v.results[0].status == PENDING
    assert v.one_line().startswith("PENDING")
    # pending plus a real failure ⇒ REJECT; failing listed before pending
    v2 = judge(dataclasses.replace(GOOD, minute=None, dsr=0.5))
    assert v2.verdict == REJECT and [r.id for r in v2.results[:2]] == ["C3", "C13"]
    assert v2.one_line() == "FAIL (REJECT): C3, C13"
    bad = MinuteEvidence(0.4999, 0.01, 0.01, 10)
    assert _status(dataclasses.replace(GOOD, minute=bad))["C13"] == FAIL


def test_failing_first_order_is_stable() -> None:
    e = dataclasses.replace(GOOD, sharpe_delist=-1.0, n_trades_r=1, dsr=None)
    v = judge(e)
    assert [r.id for r in v.results[:3]] == ["C1", "C3", "C10"]
    assert v.failing == ("C1", "C3", "C10")
    assert v.results[-1].id == "C12"  # info last


def test_too_good_banner() -> None:
    assert not judge(dataclasses.replace(GOOD, sharpe_r=3.0)).too_good
    v = judge(dataclasses.replace(GOOD, sharpe_r=3.0001))
    assert v.too_good and v.verdict == PROMISING
    assert "TOO GOOD" in v.one_line()
    assert v.to_dict()["t_la_tests"]
    # shown on a failing result too (stricter than "passes everything")
    assert judge(dataclasses.replace(GOOD, sharpe_r=5.0, dsr=0.1)).too_good


def test_criteria_serialised() -> None:
    d = judge(GOOD).to_dict()
    assert d["criteria"]["c3_min_dsr"] == 0.95 and d["criteria"]["too_good_sharpe"] == 3.0
    json.dumps(d)
    with pytest.raises(dataclasses.FrozenInstanceError):
        C.c3_min_dsr = 0.5  # type: ignore[misc]


# --------------------------------------------------------------------------- pure helpers


@dataclasses.dataclass
class _T:
    exit_session: dt.date
    net_pnl: float
    suspect_corporate_action: bool = False
    trade_id: int = 0
    holding_sessions: int = 1


def _daily(eq: list[float], start: dt.date | None = None) -> pl.DataFrame:
    start = start or D(2022, 12, 29)
    sess = [start + dt.timedelta(days=i) for i in range(len(eq))]
    return pl.DataFrame(
        {"session": sess, "equity": eq}, schema={"session": pl.Date, "equity": pl.Float64}
    )


def test_slice_period_uses_prior_equity_as_base() -> None:
    d = _daily([100.0, 110.0, 99.0, 108.9])  # 12-29, 12-30, 12-31, 01-01
    trades = [_T(D(2022, 12, 30), 5.0), _T(D(2023, 1, 1), 2.0)]
    p = slice_period("val", d, trades, 100.0, D(2022, 12, 31), D(2023, 12, 31))
    assert p.sessions == 2 and p.start == D(2022, 12, 31)
    assert p.total_return == pytest.approx(108.9 / 110.0 - 1)
    assert p.max_dd == pytest.approx(99.0 / 110.0 - 1)
    assert p.n_trades == 1 and p.net_pnl == 2.0
    empty = slice_period("x", d, trades, 100.0, D(2030, 1, 1), D(2030, 2, 1))
    assert empty.sessions == 0 and empty.sharpe is None


def test_suspect_split_removes_pnl_from_exit_on() -> None:
    d = _daily([100.0, 110.0, 120.0, 130.0])
    trades = [_T(D(2022, 12, 30), 10.0, True), _T(D(2022, 12, 31), 5.0)]
    s = suspect_split(d, trades, 100.0)  # type: ignore[arg-type]
    assert s.n_suspect == 1 and s.pnl_suspect == 10.0
    assert s.n_trades_ex == 1 and s.net_pnl_ex == 5.0
    # ex equity 100, 100, 110, 120 → total +20 %
    assert s.cagr_ex is not None and s.cagr_ex > 0
    none = suspect_split(d, [_T(D(2022, 12, 30), 1.0)], 100.0)  # type: ignore[arg-type]
    assert none.n_suspect == 0 and none.pnl_suspect == 0.0


def test_concentration() -> None:
    ys = [YearRow(2020, 1, 0.1, None, None, 1, 30.0, 0.6), YearRow(2021, 1, 0.0, None, None, 1,
                                                                    -10.0, -0.2),
          YearRow(2022, 1, 0.0, None, None, 1, 30.0, 0.6)]  # fmt: skip
    assert concentration(ys) == (0.6, pytest.approx(2 / 3))
    assert concentration([]) == (None, None)


# --------------------------------------------------------------------------- end to end

RULE = """name: full_test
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
SESS = business_days(D(2021, 9, 1), D(2024, 12, 31))
SMALL_R = (D(2021, 12, 1), D(2024, 12, 31))


@pytest.fixture
def mkt(settings: Settings) -> Mkt:
    m = random_mkt(SESS, n=6, seed=5)
    rng = random.Random(1)
    px = 400.0
    for d in SESS:  # a benchmark for alpha / regimes
        o = px * math.exp(rng.gauss(0, 0.002))
        c = o * math.exp(rng.gauss(0.0003, 0.01))
        m.bars.setdefault("SPY", {})[d] = (o, max(o, c), min(o, c), c, 5e7)
        px = c
    build(settings, m)
    return m


def test_full_eval_end_to_end(settings: Settings, mkt: Mkt) -> None:
    conf = FullConfig(
        seeds=5,
        research=SMALL_R,
        wf=WFConfig(is_years=1, min_is_trades=5),
    )
    fe = run_full(RULE, settings, conf, eval_id="ev-full-test", code_version=clean)
    v = fe.verdict
    assert v.verdict == REJECT  # 5 seeds ⇒ C5 insufficient at least
    st = {r.id: r.status for r in v.results}
    assert st["C5"] in (INSUFFICIENT, FAIL) and st["C13"] == PENDING and st["C12"] == INFO
    assert [r.status in (FAIL, INSUFFICIENT) for r in v.results] == sorted(
        (r.status in (FAIL, INSUFFICIENT) for r in v.results), reverse=True
    )
    assert fe.alpha is not None and fe.alpha.n > 100
    assert fe.wf is not None and len(fe.wf.folds) == 2 and fe.wf_anchored is not None
    assert fe.stability is not None and fe.stability.centre is not None
    assert fe.stability.centre.run_id == fe.main.run_id  # main run reused as centre
    assert [p.name for p in fe.periods] == ["dev", "val", "R"]
    assert fe.periods[2].n_trades == len(fe.main.trades)
    assert fe.trials.n_raw >= 1 + len(fe.stability.points)  # this eval's sweeps counted
    assert fe.dsr is not None

    log = RunLog.from_settings(settings)
    out = evals_dir_of(log) / fe.eval_id
    sha = write_report(fe, out)
    rec = record_eval(log, fe, sha, clean)
    names = {p.name for p in out.iterdir()}
    assert names >= {"report.md", "report.json", "surface.csv", "walkforward.csv",
                     "baselines.csv", "per_year.csv", "regimes.csv", "rule.trdl",
                     "rule.canonical.trdl"}  # fmt: skip
    assert hashlib.sha256((out / "report.json").read_bytes()).hexdigest() == sha
    assert rec.report_sha256 == sha and rec.verdict == REJECT and rec.eval_kind == "research"
    assert rec.n_trials_raw == fe.trials.n_raw and rec.strategy_hash == fe.strategy_hash
    rep = json.loads((out / "report.json").read_text())
    assert rep["verdict"]["verdict"] == REJECT and rep["eval_id"] == "ev-full-test"
    assert "suspect_corporate_action" in rep and "top10_share" in rep["metrics"]["trades"]
    md = (out / "report.md").read_text()
    assert md.index("**Verdict: REJECT**") < md.index("## Criteria")
    assert "top-10 trade share" in md and "D-044" in md and "C13" in md
    assert (out / "rule.trdl").read_text() == RULE
    ok = log.verify(deep=True)
    assert ok.ok, ok
    with pytest.raises(FileExistsError):
        write_report(fe, out)


def test_cli_eval_full_parses() -> None:
    from trdl.cli import build_parser

    a = build_parser().parse_args(["eval", "full", "x.trdl", "--seeds", "7", "--minute",
                                   "--skip", "anchored"])  # fmt: skip
    assert a.cmd_path == "eval full" and a.seeds == 7 and a.minute and a.skip == "anchored"


def test_read_equity_csv_late_floats(tmp_path) -> None:
    """Regression (real rsi2 run): 0 in the first rows, floats after row 100 broke inference."""
    rows = ["session,equity,cash,positions_value"]
    rows += [f"2020-01-{1 + i % 28:02d},100000,100000,0" for i in range(150)]
    rows.append("2020-06-01,100001.5,20970.75,79030.75")
    p = tmp_path / "equity.csv"
    p.write_text("\n".join(rows) + "\n")
    df = read_equity_csv(p)
    assert df.schema["session"] == pl.Date and df.schema["positions_value"] == pl.Float64
    assert df["positions_value"][-1] == 79030.75
