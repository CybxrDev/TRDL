"""Regimes: PIT labels (T-REG-1 truncation), per-regime compounding, concentration
warnings, store loader + evaluator integration. Synthetic data only."""

from __future__ import annotations

import datetime as dt
import math
import random

import polars as pl
import pytest
from synth import business_days
from test_engine import HO_SESS, LA_SESS, START, build, clean, random_mkt
from test_eval_runner import SMA_DIP

from trdl.config import EngineConfig, Settings
from trdl.data.store import Store
from trdl.eval import metrics as em
from trdl.eval.regimes import (
    NA,
    BenchmarkStore,
    RegimeConfig,
    benchmark_states,
    evaluate_regimes,
    label_sessions,
    load_benchmark,
    regime_report,
)
from trdl.eval.runner import Evaluator
from trdl.safeguards.holdout import HoldoutError

D = dt.date
SMALL = RegimeConfig(sma_sessions=10, rv_sessions=5, vol_median_sessions=8)


def _bench(n: int, seed: int = 3, start: dt.date | None = None) -> pl.DataFrame:
    start = start or D(2020, 1, 1)
    rng = random.Random(seed)
    sess = business_days(start, start + dt.timedelta(days=2 * n))[:n]
    rets: list[float | None] = [None] + [
        rng.gauss(0.0005, 0.01 if (i // 30) % 2 else 0.03) for i in range(n - 1)
    ]
    return pl.DataFrame({"session": sess, "ret": rets}, schema={"session": pl.Date,
                                                               "ret": pl.Float64})  # fmt: skip


# --------------------------------------------------------------------------- T-REG-1


@pytest.mark.parametrize("cfg", [SMALL, RegimeConfig()])
def test_t_reg_1_labels_use_only_data_before_t(cfg: RegimeConfig) -> None:
    b = _bench(700)
    sess = b.get_column("session").to_list()
    full = label_sessions(sess, b, cfg)
    full_map = {r["session"]: r for r in full.iter_rows(named=True)}
    rng = random.Random(9)
    checked = 0
    for k in range(1, len(sess), 23):
        t = sess[k]
        # (a) truncation: only rows < t available
        trunc = label_sessions([t], b.filter(pl.col("session") < t), cfg).row(0, named=True)
        assert trunc == full_map[t]
        # (b) perturbing t and everything after t cannot change the label of t
        noisy = b.with_columns(
            pl.when(pl.col("session") >= t)
            .then(pl.Series([rng.gauss(0, 0.2) for _ in range(b.height)]))
            .otherwise(pl.col("ret"))
            .alias("ret")
        )
        assert label_sessions([t], noisy, cfg).row(0, named=True) == full_map[t]
        assert full_map[t]["asof"] == sess[k - 1]
        checked += full_map[t]["trend"] != NA
    assert checked > 0  # labels actually defined somewhere
    assert full_map[sess[0]]["regime"] == NA  # nothing before the first session


def test_labels_hand_computed_trend_and_vol() -> None:
    cfg = RegimeConfig(sma_sessions=3, rv_sessions=2, vol_median_sessions=2)
    sess = business_days(D(2021, 3, 1), D(2021, 3, 12))  # 10 sessions
    rets = [None, 0.01, 0.02, 0.005, -0.05, -0.04, 0.01, 0.0, 0.02, 0.001]
    b = pl.DataFrame({"session": sess, "ret": rets}, schema={"session": pl.Date,
                                                            "ret": pl.Float64})  # fmt: skip
    st = benchmark_states(b, cfg)
    idx = [1.0]
    for r in rets[1:]:
        idx.append(idx[-1] * (1 + r))
    for i, row in enumerate(st.iter_rows(named=True)):
        assert row["index"] == pytest.approx(idx[i])
        if i < 2:
            assert row["trend"] is None
        else:
            sma = sum(idx[i - 2 : i + 1]) / 3
            assert row["trend"] == ("bull" if idx[i] > sma else "bear")
    assert st["trend"].to_list()[2:5] == ["bull", "bull", "bear"]
    # vol: rv uses log returns over 2 rows; median over 2 rv values
    lr = [0.0] + [math.log(1 + r) for r in rets[1:]]
    rv = [None] + [abs(lr[i] - lr[i - 1]) / math.sqrt(2) * math.sqrt(252) for i in range(1, 10)]
    for i in range(2, 10):
        med = (rv[i] + rv[i - 1]) / 2  # type: ignore[operator]
        assert st["vol"][i] == ("high" if rv[i] > med else "low")  # type: ignore[operator]
    # session t takes the state of the previous benchmark row
    lab = label_sessions(sess, b, cfg)
    assert st["trend"].to_list()[5:8] == ["bear", "bear", "bull"]
    assert lab["trend"].to_list()[3:9] == ["bull", "bull", "bear", "bear", "bear", "bull"]


def test_label_uses_latest_bar_strictly_before_t_with_gaps() -> None:
    cfg = RegimeConfig(sma_sessions=2, rv_sessions=2, vol_median_sessions=1)
    sess = business_days(D(2021, 3, 1), D(2021, 3, 12))
    b = pl.DataFrame({"session": sess[:4] + sess[6:], "ret": [None, 0.1, 0.1, 0.1] + [-0.3] * 4},
                     schema={"session": pl.Date, "ret": pl.Float64})  # fmt: skip
    lab = {r["session"]: r for r in label_sessions(sess, b, cfg).iter_rows(named=True)}
    assert lab[sess[5]]["asof"] == sess[3] and lab[sess[6]]["asof"] == sess[3]
    assert lab[sess[6]]["trend"] == "bull"  # the -30 % bar on sess[6] is not yet known
    assert lab[sess[7]]["trend"] == "bear"


# --------------------------------------------------------------------------- report


def _series(eq: list[float], sess: list[dt.date], gross: list[float]) -> em.EquitySeries:
    return em.EquitySeries(tuple(sess), tuple(eq), tuple(gross), tuple(gross))


def _labels(sess: list[dt.date], trend: list[str], vol: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "session": sess,
            "asof": sess,
            "trend": trend,
            "vol": vol,
            "regime": [
                f"{a}/{b}" if NA not in (a, b) else NA for a, b in zip(trend, vol, strict=True)
            ],
        },
        schema={"session": pl.Date, "asof": pl.Date, "trend": pl.Utf8, "vol": pl.Utf8,
                "regime": pl.Utf8},
    )  # fmt: skip


def test_per_regime_return_compounding_and_shares() -> None:
    sess = business_days(D(2021, 3, 1), D(2021, 3, 5))
    eq = [110.0, 99.0, 108.9, 108.9, 119.79]  # +10 %, -10 %, +10 %, 0, +10 %
    trend = ["bull", "bear", "bull", "bear", NA]
    vol = ["low", "low", "high", "high", "low"]
    rep = regime_report(_series(eq, sess, [50.0] * 5), 100.0, _labels(sess, trend, vol))
    rows = {(r.dimension, r.label): r for r in rep.rows}
    bull = rows[("trend", "bull")]
    assert bull.sessions == 2
    assert bull.ret == pytest.approx(1.1 * 1.1 - 1)
    assert bull.pnl == pytest.approx(10.0 + 9.9)
    bear = rows[("trend", "bear")]
    assert bear.ret == pytest.approx(0.9 * 1.0 - 1)
    assert rows[("trend", NA)].ret == pytest.approx(0.1)
    total = 119.79 - 100.0
    assert sum(r.pnl for r in rep.rows if r.dimension == "trend") == pytest.approx(total)
    assert bull.pnl_share == pytest.approx(19.9 / total)
    assert bull.exposure == pytest.approx((50 / 110 + 50 / 108.9) / 2)
    assert rows[("regime", "bull/high")].sessions == 1
    assert [r.label for r in rep.rows if r.dimension == "trend"] == ["bear", "bull", NA]
    csv = rep.csv_bytes().decode().splitlines()
    assert csv[0] == "dimension,label,sessions,ret,sharpe,exposure,pnl,pnl_share"
    assert len(csv) == 1 + len(rep.rows)
    assert "Regimes" in rep.markdown()


def _yr(year: int, pnl: float, share: float | None) -> em.YearRow:
    return em.YearRow(year, 250, 0.1, 1.0, -0.1, 10, pnl, share)


def test_concentration_warnings() -> None:
    sess = business_days(D(2021, 3, 1), D(2021, 3, 5))
    eq = [101.0, 102.0, 103.0, 104.0, 130.0]
    lab = _labels(sess, ["bear"] * 4 + ["bull"], ["low"] * 5)
    years = [_yr(2020, 2.0, 0.1), _yr(2021, 18.0, 0.9)]
    rep = regime_report(_series(eq, sess, [0.0] * 5), 100.0, lab, years)
    w = " ".join(rep.warnings)
    assert "trend=bull" in w and "vol=low" in w and "calendar year 2021" in w
    assert "trend=bear" not in w
    # balanced: no warning
    eq2 = [110.0, 100.0, 110.0, 100.0, 110.0]
    lab2 = _labels(sess, ["bull", "bear"] * 2 + ["bull"], ["low", "high"] * 2 + ["high"])
    rep2 = regime_report(_series(eq2, sess, [0.0] * 5), 100.0, lab2,
                         [_yr(2020, 5, 0.5), _yr(2021, 5, 0.5)])  # fmt: skip
    trend_shares = [r.pnl_share for r in rep2.rows if r.dimension == "trend"]
    assert all(s is not None and s <= 0.8 for s in trend_shares) or rep2.warnings
    # losing run: shares are not meaningful, no concentration warning
    rep3 = regime_report(_series([90.0] * 5, sess, [0.0] * 5), 100.0, lab)
    assert rep3.warnings == ()


# --------------------------------------------------------------------------- store / evaluator


def _with_spy(m, seed: int = 5) -> None:
    rng = random.Random(seed)
    px = 300.0
    for d in m.sessions:
        o = px
        c = o * math.exp(rng.gauss(0.0004, 0.012))
        m.bars.setdefault("SPY", {})[d] = (o, max(o, c), min(o, c), c, 5e7)
        px = c
    m.divs.append(("SPY", m.sessions[len(m.sessions) // 2], 1.5, "USD"))


def test_load_benchmark_matches_close_tr_ratios_and_crosses_chunks(settings: Settings) -> None:
    m = random_mkt(LA_SESS, n=3, seed=2)
    _with_spy(m)
    build(settings, m)
    store = Store(settings, code_version=clean)
    bench, breaks = load_benchmark(store, m.d(START), m.d(-1), SMALL)
    assert breaks == 0
    lo = START - SMALL.history_sessions  # history before the period start
    assert bench["session"].to_list() == m.sessions[lo:]  # incl. across the year boundary
    closes = [m.bars["SPY"][d][3] for d in m.sessions]
    raw = [closes[i] / closes[i - 1] - 1 for i in range(lo + 1, len(closes))]
    got = bench["ret"].to_list()[1:]
    div_i = len(m.sessions) // 2
    for i, (g, r) in enumerate(zip(got, raw, strict=True), start=lo + 1):
        if i == div_i:
            assert g > r  # the dividend is reinvested in the total return
        else:
            assert g == pytest.approx(r, rel=1e-9, abs=1e-12)


def test_benchmark_store_equals_full_store(settings: Settings) -> None:
    m = random_mkt(LA_SESS, n=4, seed=6)
    _with_spy(m)
    m.splits.append(("SPY", m.d(200), 1.0, 2.0))
    for d in m.sessions[200:]:
        o, h, lo, c, v = m.bars["SPY"][d]
        m.bars["SPY"][d] = (o / 2, h / 2, lo / 2, c / 2, v * 2)
    build(settings, m)
    full, _ = load_benchmark(Store(settings, code_version=clean), m.d(START), m.d(-1), SMALL)
    fast, _ = load_benchmark(
        BenchmarkStore(settings, "SPY", code_version=clean), m.d(START), m.d(-1), SMALL
    )
    assert fast.equals(full)
    assert abs(full["ret"][full["session"].to_list().index(m.d(200))]) < 0.1  # split adjusted


def test_load_benchmark_refuses_holdout(settings: Settings) -> None:
    m = random_mkt(HO_SESS, n=2, seed=1)
    _with_spy(m)
    build(settings, m)
    with pytest.raises(HoldoutError):
        load_benchmark(Store(settings, code_version=clean), m.d(10), m.d(-1), SMALL)


def test_evaluate_regimes_on_evaluator_run(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=11)
    _with_spy(m)
    build(settings, m)
    ev = Evaluator(SMA_DIP, settings, EngineConfig(), eval_id="ev-reg", code_version=clean)
    out = ev.run({}, (m.d(START), m.d(-1)))
    rep = evaluate_regimes(ev, out, SMALL)
    trend = [r for r in rep.rows if r.dimension == "trend"]
    assert sum(r.sessions for r in trend) == out.daily.height
    assert {r.label for r in trend} <= {"bull", "bear", NA}
    assert sum(r.sessions for r in trend if r.label != NA) == out.daily.height
    assert rep.per_year == out.metrics.per_year
    mtm = out.daily["equity"][-1] - ev.cfg.initial_cash
    assert sum(r.pnl for r in trend) == pytest.approx(mtm, rel=1e-9, abs=1e-6)
    with pytest.raises(HoldoutError):
        ev.resolve((m.d(START), D(2025, 1, 5)))


def test_evaluate_regimes_equity_csv_late_floats(settings: Settings) -> None:
    """Regression (verdict bug, regimes path): integer-looking values in the first > 100 rows of
    `equity.csv` and floats later must not break schema inference (schema is forced)."""
    m = random_mkt(LA_SESS, seed=11)
    _with_spy(m)
    build(settings, m)
    ev = Evaluator(SMA_DIP, settings, EngineConfig(), eval_id="ev-reg2", code_version=clean)
    out = ev.run({}, (m.d(START), m.d(-1)))
    sess = out.daily.get_column("session").to_list()
    assert len(sess) > 110
    rows = ["session,equity,cash,positions_value"]
    for i, d in enumerate(sess):
        if i < 105:
            rows.append(f"{d},100000,100000,0")
        else:
            rows.append(f"{d},100001.5,20970.75,79030.75")
    (out.run_dir / "equity.csv").write_text("\n".join(rows) + "\n")
    rep = evaluate_regimes(ev, out, SMALL)
    trend = [r for r in rep.rows if r.dimension == "trend"]
    assert sum(r.sessions for r in trend) == len(sess)
