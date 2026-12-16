"""Smoothers and derived indicators: T-IND-4, beta alignment, truncation invariance.

All data synthetic. Each function has (a) hand-computed checks, (b) a naive-Python oracle with
the same finite weights on the time-series indicator random panel (gaps, halts, late listing,
splits, dividends),
(c) right-truncation invariance at several cut points and (d) left-truncation invariance.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import polars as pl
import pytest
from test_ind_timeseries import _approx, _col, _flat, _prep, _random_panel, _ref_window, _sessions

from trdl.dsl.indicators import smoothing as sm
from trdl.dsl.indicators import timeseries as ts

# =========================================================================== EW window


def test_ew_window_formula() -> None:
    assert sm.ew_window(1.0) == 1
    assert sm.ew_window(0.5) == 10  # ln(.001)/ln(.5) = 9.97
    assert sm.ew_window(1 / 3) == 18  # 17.04
    assert sm.ew_window(0.2) == 31  # 30.96
    assert sm.ew_window(2 / 21) == math.ceil(math.log(0.001) / math.log(1 - 2 / 21))
    w = sm.ew_weights(0.5)
    assert len(w) == 10 and math.fsum(w) == pytest.approx(1.0, abs=1e-15)
    assert w[-1] == pytest.approx(2 * w[-2])  # newest last, ratio 1/(1−α)
    for bad in (0.0, -0.1, 1.5, True):
        with pytest.raises(ValueError):
            sm.ew_window(bad)


# =========================================================================== hand-computed


def test_ema_hand() -> None:
    df = _prep(_flat([5.0] * 12), _sessions(12))
    _approx(_col(df, sm.ema(ts.adj_close(), 3)), [None] * 9 + [5.0] * 3)  # W = 10
    df = _prep(_flat([1, 4, 2]), _sessions(3))
    _approx(_col(df, sm.ema(ts.adj_close(), 1)), [1.0, 4.0, 2.0])  # α = 1 → identity
    # linear series x_t = t: ema = t − mean lag, mean lag = Σk q^k / Σq^k (q = 1/2, W = 10)
    df = _prep(_flat([float(i + 1) for i in range(11)]), _sessions(11))
    q = [0.5**k for k in range(10)]
    lag = sum(k * w for k, w in enumerate(q)) / sum(q)
    _approx(_col(df, sm.ema(ts.adj_close(), 3))[9:], [10 - lag, 11 - lag])


def test_rsi_hand() -> None:
    # n = 1: α = 1, W = 1 → 100 up, 0 down, null flat
    df = _prep(_flat([1, 2, 1, 1]), _sessions(4))
    _approx(_col(df, sm.rsi(1)), [None, 100.0, 0.0, None])
    n = 20  # W(1/3) = 18 changes → 19 bars
    up = _prep(_flat([10 + i for i in range(n)]), _sessions(n))
    _approx(_col(up, sm.rsi(3)), [None] * 18 + [100.0, 100.0])  # T-IND-4: monotone → 100
    dn = _prep(_flat([100 - i for i in range(n)]), _sessions(n))
    _approx(_col(dn, sm.rsi(3)), [None] * 18 + [0.0, 0.0])
    flat = _prep(_flat([7.0] * n), _sessions(n))
    _approx(_col(flat, sm.rsi(3)), [None] * n)  # all-flat → null


def test_atr_hand() -> None:
    rows = [
        ("A", 0, 10, 12, 9, 11, 1),
        ("A", 1, 11, 15, 10, 14, 1),  # TR = 15 − 10 = 5
        ("A", 2, 14, 14, 8, 9, 1),  # TR = 14 − 8 = 6
        ("A", 3, 19, 20, 18, 19, 1),  # gap up: TR = 20 − 9 = 11
    ]
    df = _prep(rows, _sessions(4))
    _approx(_col(df, sm.atr(1)), [None, 5.0, 6.0, 11.0])
    # n = 2: α = 1/2, W = 10 → 11 bars; constant TR 2 → atr 2
    rows = [("A", i, 10, 11, 9, 10, 1) for i in range(12)]
    df = _prep(rows, _sessions(12))
    _approx(_col(df, sm.atr(2)), [None] * 10 + [2.0, 2.0])


def test_volatility_hand() -> None:
    df = _prep(_flat([100, 110, 99, 99]), _sessions(4))  # returns .1, −.1, 0
    r = math.sqrt(252)
    _approx(_col(df, sm.volatility(2)), [None, None, math.sqrt(0.02) * r, math.sqrt(0.005) * r])
    with pytest.raises(ValueError):
        sm.volatility(1)


def test_zscore_hand() -> None:
    df = _prep(_flat([1, 2, 3, 5, 5, 5]), _sessions(6))
    want = [None, None, 1.0, (5 - 10 / 3) / math.sqrt(7 / 3), (5 - 13 / 3) / math.sqrt(4 / 3), None]
    _approx(_col(df, sm.zscore(ts.adj_close(), 3)), want)  # last window flat: stdev 0 → null


def _beta_frame(drop: set[int], n_sess: int = 30, k: float = 2.0) -> pl.DataFrame:
    """Sid returns are exactly k × benchmark returns on every session; `drop` removes bars."""
    sess = _sessions(n_sess)
    bench = [None] + [0.01 * ((i * 7) % 5 - 2) + 0.001 * i for i in range(1, n_sess)]
    px, rows = 100.0, []
    for i in range(n_sess):
        if i:
            px *= 1 + k * bench[i]
        if i not in drop:
            rows.append(("A", i, px, px, px, px, 1.0))
    df = _prep(rows, sess)
    b = pl.DataFrame({"session": sess, "_bench": bench}, schema_overrides={"_bench": pl.Float64})
    return df.join(b, on="session", how="left").sort(["sid", "session"])


def test_beta_hand_and_alignment() -> None:
    df = _beta_frame(set())
    got = _col(df, sm.beta(20, pl.col("_bench")))
    _approx(got, [None] * 20 + [2.0] * 10, rel=1e-9)
    # a missing bar: the 2-session sid return must be excluded, not matched to one bench day
    df = _beta_frame({24})
    got = _col(df, sm.beta(20, pl.col("_bench")))
    assert [g for g in got if g is not None] == pytest.approx([2.0] * 9, rel=1e-9)
    # a null benchmark day is dropped too
    df = _beta_frame(set()).with_columns(
        pl.when(pl.col("_sidx") == 25).then(None).otherwise(pl.col("_bench")).alias("_bench")
    )
    assert _col(df, sm.beta(20, pl.col("_bench")))[25:] == pytest.approx([2.0] * 5, rel=1e-9)
    for bad in (1, 19):
        with pytest.raises(ValueError):
            sm.beta(bad, pl.col("_bench"))


def test_elementwise_hand() -> None:
    df = pl.DataFrame({"_sidx": [0, 1, 2, 3, 4], "a": [-2.0, 0.0, 4.0, None, 1.0]})
    b = pl.lit(1.0)
    a = pl.col("a")
    _approx(_col(df, sm.abs_(a)), [2.0, 0.0, 4.0, None, 1.0])
    _approx(_col(df, sm.min_(a, b)), [-2.0, 0.0, 1.0, None, 1.0])
    _approx(_col(df, sm.max_(a, b)), [1.0, 1.0, 4.0, None, 1.0])
    _approx(_col(df, sm.log(a)), [None, None, math.log(4), None, 0.0])
    _approx(_col(df, sm.sqrt(a)), [None, 0.0, 2.0, None, 1.0])
    _approx(_col(df, sm.sign(a)), [-1.0, 0.0, 1.0, None, 1.0])
    _approx(_col(df, sm.if_else(a > 0, a, -a)), [2.0, 0.0, 4.0, None, 1.0])


# =========================================================================== naive oracle (T-IND-4)


def _ew(vals: list[float], alpha: float) -> float:
    w = sm.ew_window(alpha)
    q = [(1 - alpha) ** k for k in range(w)]  # k = lag
    return sum(qk * v for qk, v in zip(q, reversed(vals), strict=True)) / sum(q)


def _ref_rsi(c: list[float], alpha: float) -> float | None:
    d = [b - a for a, b in zip(c, c[1:], strict=False)]
    g, lo = _ew([max(x, 0.0) for x in d], alpha), _ew([max(-x, 0.0) for x in d], alpha)
    return None if g + lo == 0 else 100 * g / (g + lo)


def _ref_atr(v: list[dict], alpha: float) -> float:
    tr = [max(b["h"], a["c"]) - min(b["l"], a["c"]) for a, b in zip(v, v[1:], strict=False)]
    return _ew(tr, alpha)


def _ref_vol(c: list[float]) -> float:
    r = [b / a - 1 for a, b in zip(c, c[1:], strict=False)]
    m = sum(r) / len(r)
    return math.sqrt(sum((x - m) ** 2 for x in r) / (len(r) - 1) * 252)


def _ref_beta(v: list[dict], n: int) -> float | None:
    pairs = [
        (b["b"], b["c"] / a["c"] - 1)
        for a, b in zip(v, v[1:], strict=False)
        if b["i"] - a["i"] == 1 and b["b"] is not None
    ]
    if len(pairs) < math.ceil(n / 2):
        return None
    mx = sum(x for x, _ in pairs) / len(pairs)
    my = sum(y for _, y in pairs) / len(pairs)
    sxx = sum((x - mx) ** 2 for x, _ in pairs)
    return None if sxx == 0 else sum((x - mx) * (y - my) for x, y in pairs) / sxx


def _with_bench(df: pl.DataFrame) -> pl.DataFrame:
    """Benchmark = AAA's daily total return, broadcast to every row by session."""
    b = df.select("sid", "session", ts.total_return(1).alias("_bench")).filter(
        pl.col("sid") == "AAA"
    )
    return df.join(b.drop("sid"), on="session", how="left").sort(["sid", "session"])


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    rows, sess, sp, dv = _random_panel()
    df = _with_bench(_prep(rows, sess, sp, dv))
    return df.with_columns(
        pl.struct(
            h=pl.col("high_sa") * pl.col("D"), l=pl.col("low_sa") * pl.col("D"), c="close_tr"
        ).alias("_hlc"),
        pl.struct(c="close_tr", i="_sidx", b="_bench").alias("_cb"),
    )


def test_reference_smoothers(panel: pl.DataFrame) -> None:
    """T-IND-4: ema/rsi/atr (and volatility/zscore/beta) vs naive Python, same finite weights."""
    a3, a5 = 1 / 3, 1 / 5
    cases = [
        (sm.ema(ts.adj_close(), 5), sm.ew_window(a3), lambda v: _ew(v, a3), "close_tr"),
        (sm.ema(ts.adj_close(), 9), sm.ew_window(a5), lambda v: _ew(v, a5), "close_tr"),
        (sm.rsi(3), sm.ew_window(a3) + 1, lambda v: _ref_rsi(v, a3), "close_tr"),
        (sm.atr(3), sm.ew_window(a3) + 1, lambda v: _ref_atr(v, a3), "_hlc"),
        (sm.volatility(6), 7, _ref_vol, "close_tr"),
    ]
    for expr, w, fn, col in cases:
        want = _ref_window(panel, w, fn, col)
        assert any(x is not None for x in want)
        _approx(_col(panel, expr), want, rel=1e-10)

    # zscore = (x − mean)/sd over 6 bars
    def z(v: list[float]) -> float | None:
        m = sum(v) / len(v)
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
        return None if sd == 0 else (v[-1] - m) / sd

    _approx(_col(panel, sm.zscore(ts.adj_close(), 6)), _ref_window(panel, 6, z, "close_tr"), 1e-9)
    want_b = _ref_window(panel, 21, lambda v: _ref_beta(v, 20), "_cb")
    assert sum(x is not None for x in want_b) > 20
    _approx(_col(panel, sm.beta(20, pl.col("_bench"))), want_b, rel=1e-8)


# =========================================================================== truncation invariance

FUNCS: dict[str, Callable[[], pl.Expr]] = {
    "ema": lambda: ts.to_asof_price(sm.ema(ts.adj_close(), 5)),
    "rsi": lambda: sm.rsi(3),
    "atr": lambda: ts.to_asof_price(sm.atr(3)),
    "volatility": lambda: sm.volatility(10),
    "zscore": lambda: sm.zscore(ts.adj_close(), 8),
    "beta": lambda: sm.beta(20, pl.col("_bench")),
    "abs": lambda: sm.abs_(ts.total_return(2)),
    "min": lambda: sm.min_(ts.total_return(1), ts.gap()),
    "max": lambda: sm.max_(ts.total_return(1), ts.gap()),
    "log": lambda: sm.log(ts.adj_close() / sm.ema(ts.adj_close(), 3)),
    "sqrt": lambda: sm.sqrt(ts.total_return(3)),
    "sign": lambda: sm.sign(ts.total_return(1)),
    "if_else": lambda: sm.if_else(sm.rsi(2) > 50, ts.total_return(1), ts.gap()),
}
WARMUP_BARS = 20  # beta(20) is the deepest node (rsi(3)/atr(3): W = 18)


def _eval_all(df: pl.DataFrame) -> pl.DataFrame:
    return _with_bench(df).select("sid", "session", *(f().alias(k) for k, f in FUNCS.items()))


def _assert_same(a: pl.DataFrame, b: pl.DataFrame, name: str) -> None:
    j = a.join(b, on=["sid", "session"], how="inner", suffix="_b")
    assert j.height == a.height == b.height
    for k in FUNCS:
        for i, (u, v) in enumerate(zip(j[k].to_list(), j[f"{k}_b"].to_list(), strict=True)):
            if u is None or v is None:
                assert u == v, f"{name}/{k} row {i}: {u} vs {v}"
            else:
                assert u == pytest.approx(v, rel=1e-9, abs=1e-12), f"{name}/{k} row {i}"


@pytest.mark.parametrize("cut", [25, 44, 45, 60, 79])
def test_right_truncation_invariance(cut: int) -> None:
    rows, sess, sp, dv = _random_panel()
    full = _eval_all(_prep(rows, sess, sp, dv))
    tr = _prep(
        [r for r in rows if r[1] <= cut],
        sess[: cut + 1],
        [e for e in sp if e[1] <= cut],
        [e for e in dv if e[1] <= cut],
    )
    got = _eval_all(tr)
    _assert_same(got, full.filter(pl.col("session") <= sess[cut]), f"cut={cut}")
    for k in FUNCS:
        assert got[k].drop_nulls().len() > 0, k


@pytest.mark.parametrize("s0", [50, 60, 75])
def test_left_truncation_invariance(s0: int) -> None:
    rows, sess, sp, dv = _random_panel()
    full = _eval_all(_prep(rows, sess, sp, dv))
    first = s0 - math.ceil(1.5 * (WARMUP_BARS + 1))
    chunk = _prep(
        [(s, i - first, *rest) for s, i, *rest in rows if i >= first],
        sess[first:],
        [(s, i - first, r) for s, i, r in sp if i >= first],
        [(s, i - first, c) for s, i, c in dv if i >= first],
    )
    got = _eval_all(chunk).filter(pl.col("session") >= sess[s0])
    want = full.filter(pl.col("session") >= sess[s0])
    _assert_same(got, want, f"left s0={s0}")
    for k in FUNCS:
        assert got[k].drop_nulls().len() > 0, k
