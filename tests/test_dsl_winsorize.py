"""L4 (STRATEGY_SEARCH_PHASE2 §6): cross-sectional `winsorize(x, p, by=g)`.

Synthetic panels only. Hand-computed clips use the linear-interpolation quantile
(h = (m − 1)·q on the ascending finite member values).
"""

from __future__ import annotations

import datetime as dt
import math
import random

import polars as pl
import pytest
from test_dsl_compile import ctx_for, make_chunk, rule

from trdl.dsl import functions as F
from trdl.dsl.canonical import fmt, rule_body_hash
from trdl.dsl.check import check_source
from trdl.dsl.compile import compile_source
from trdl.dsl.errors import E302, E304, E309, E410
from trdl.dsl.indicators import crosssection as xs
from trdl.dsl.indicators import timeseries as ts
from trdl.dsl.parser import parse

D0 = dt.date(2024, 1, 1)
S = [D0 + dt.timedelta(days=i) for i in range(10)]
X, G = pl.col("x"), pl.col("g")


def _frame(rows: list[tuple[str, int, float | None, float | None, bool]]) -> pl.DataFrame:
    """rows: (sid, session_i, x, g, in_universe); close = 10 (a bar exists)."""
    return pl.DataFrame(
        [(s, S[i], x, g, u, 10.0) for s, i, x, g, u in rows],
        schema={
            "sid": pl.String,
            "session": pl.Date,
            "x": pl.Float64,
            "g": pl.Float64,
            "u": pl.Boolean,
            "close": pl.Float64,
        },
        orient="row",
    ).sort(["sid", "session"])


def _vals(df: pl.DataFrame, expr: pl.Expr) -> list:
    return df.select(expr.alias("v"))["v"].to_list()


def _close(got: list, want: list) -> bool:
    return all(
        (a is None and b is None) or (a is not None and b is not None and math.isclose(a, b))
        for a, b in zip(got, want, strict=True)
    )


# --------------------------------------------------------------------------- primitive


def test_hand_computed_clip_ungrouped() -> None:
    df = _frame(
        [(s, 0, x, 1.0, True) for s, x in zip("ABCDE", [1.0, 2.0, 3.0, 4.0, 100.0], strict=True)]
    )
    # p = 0.25, m = 5: q(.25) at h = 1 → 2; q(.75) at h = 3 → 4
    assert _vals(df, xs.winsorize(X, "u", p=0.25)) == [2.0, 2.0, 3.0, 4.0, 4.0]
    # p = 0.1: h = 0.4 → 1.4; h = 3.6 → 4 + 0.6·96 = 61.6 (interpolated)
    assert _close(_vals(df, xs.winsorize(X, "u", p=0.1)), [1.4, 2.0, 3.0, 4.0, 61.6])


def test_nulls_nonfinite_and_nonmembers_ignored() -> None:
    df = _frame(
        [(s, 0, x, 1.0, True) for s, x in zip("ABCDE", [1.0, 2.0, 3.0, 4.0, 100.0], strict=True)]
        + [
            ("F", 0, None, 1.0, True),  # null x → null, not counted
            ("G", 0, 1000.0, 1.0, False),  # not in the universe → null, not counted
            ("H", 0, float("nan"), 1.0, True),  # non-finite → null, not counted
            ("I", 0, float("inf"), 1.0, True),
        ]
    )
    got = _vals(df, xs.winsorize(X, "u", p=0.25))
    assert got == [2.0, 2.0, 3.0, 4.0, 4.0, None, None, None, None]
    # on the base set G counts: [1, 2, 3, 4, 100, 1000], q(.25) h=1.25 → 2.25, q(.75) h=3.75
    base = _vals(df, xs.winsorize(X, pl.lit(True), p=0.25))
    hi = 4.0 + 0.75 * 96.0
    assert _close(base, [2.25, 2.25, 3.0, 4.0, hi, None, hi, None, None])


def test_hand_computed_clip_by_group_and_per_session() -> None:
    df = _frame(
        [
            ("A", 0, 1.0, 1.0, True),
            ("B", 0, 2.0, 1.0, True),
            ("C", 0, 3.0, 1.2, True),  # round(1.2) = 1
            ("D", 0, 4.0, 2.0, True),
            ("E", 0, 100.0, 2.0, True),
            ("H", 0, 10.0, 2.0, True),
            ("K", 0, 50.0, None, True),  # null key → null
            ("L", 0, 7.0, 3.0, True),  # group of one → itself
            ("A", 1, 9.0, 1.0, True),  # other session: own cross-section
            ("B", 1, 5.0, 1.0, True),
        ]
    )
    got = df.with_columns(v=xs.winsorize(X, "u", G, p=0.25)).sort(["session", "sid"])["v"]
    # g=1 [1,2,3]: lo h=.5 → 1.5, hi h=1.5 → 2.5; g=2 [4,10,100]: lo 7, hi 55
    # session 1, g=1 [5, 9]: lo 6, hi 8
    want = [1.5, 2.0, 2.5, 7.0, 55.0, 10.0, None, 7.0, 8.0, 6.0]
    assert _close(got.to_list(), want)


def test_constant_by_equals_ungrouped_and_p_guard() -> None:
    df = _random(3)
    assert _vals(df, xs.winsorize(X, "u", None, p=0.1)) == _vals(
        df, xs.winsorize(X, "u", pl.lit(4.0), p=0.1)
    )
    for p in (0.0, 0.5, -0.1, 0.7):
        with pytest.raises(ValueError):
            xs.winsorize(X, "u", p=p)


def test_output_within_bounds_and_order_preserving() -> None:
    df = _random(7)
    out = df.with_columns(w=xs.winsorize(X, "u", p=0.2), r=xs.rank(X, "u"))
    for _, sub in out.filter(pl.col("w").is_not_null()).group_by("session"):
        xs_ = sub["x"].to_list()
        ws = sub["w"].to_list()
        assert min(ws) >= min(xs_) and max(ws) <= max(xs_)
        pairs = sorted(zip(xs_, ws, strict=True))
        assert all(a[1] <= b[1] for a, b in zip(pairs, pairs[1:], strict=False))


def _random(seed: int) -> pl.DataFrame:
    rng = random.Random(seed)
    rows = []
    for sid in "ABCDEFGHIJKL":
        for i in range(10):
            if rng.random() < 0.15:
                continue
            x = rng.choice([None, 1.0, 2.0, rng.uniform(-50, 50), rng.uniform(0, 5)])
            g = rng.choice([None, 1.0, 2.0])
            rows.append((sid, i, x, g, rng.random() < 0.8))
    return _frame(rows)


@pytest.mark.parametrize("cut", range(10))
def test_truncation_invariance(cut: int) -> None:
    df = _random(11)
    exprs = {
        "w": xs.winsorize(X, "u", p=0.1),
        "wg": xs.winsorize(X, "u", G, p=0.25),
        "wb": xs.winsorize(X, pl.lit(True), G, p=0.05),
    }
    full = df.with_columns(**exprs).filter(pl.col("session") <= S[cut])
    trunc = df.filter(pl.col("session") <= S[cut]).with_columns(**exprs)
    assert full.equals(trunc)


# --------------------------------------------------------------------------- registry/check


def _errs(src: str) -> list[str]:
    return [d.code for d in check_source(src).errors]


def test_registry_entry() -> None:
    f = F.FUNCTIONS["winsorize"]
    assert f.category == "xs" and f.result == "=x" and f.lookback_only
    assert [a.name for a in f.args] == ["x", "p", "by"]
    assert f.signature() == "winsorize(x, p, by=0)"


@pytest.mark.parametrize(
    "expr",
    [
        "winsorize(return(5), 0.05) > 0",
        "winsorize(return(5), 1%) > 0",
        "winsorize(return(5), 0.49, by=sic2) > 0",
        "winsorize(close, 0.1) > 5",  # price in, price out
        "xs_zscore(winsorize(log(volume / volume[1]), 0.01), by=month) > 1",
    ],
)
def test_check_ok(expr: str) -> None:
    assert _errs(rule(expr)) == []


@pytest.mark.parametrize(
    "expr, code",
    [
        ("winsorize(return(5), 0) > 0", E309),
        ("winsorize(return(5), 0.5) > 0", E309),
        ("winsorize(return(5), 0.6) > 0", E309),
        ("winsorize(return(5), -0.1) > 0", E309),
        ("winsorize(return(5), 50%) > 0", E309),
        ("winsorize(return(5), close) > 0", E309),  # not a constant
        ("winsorize(return(5), 2d) > 0", E304),  # sessions, not a number
        ("winsorize(return(5)) > 0", E302),  # p is required
        ("winsorize(return(5), 0.1, q=2) > 0", E302),
        ("winsorize(close, 0.1) > volume", E304),  # result keeps x's dimension (price)
        ("winsorize(close > open, 0.1)", E304),
        ("winsorize(return(5), 0.1, by=percentile(close)) > 0", E410),
    ],
)
def test_check_errors(expr: str, code: str) -> None:
    assert code in _errs(rule(expr))


def test_param_p_range_checked_over_grid() -> None:
    ok = rule(
        "winsorize(return(5), pw) > 0", extra="params:\n  pw = 0.05 range 0.01..0.1 step 0.01\n"
    )
    assert _errs(ok) == []
    bad = rule(
        "winsorize(return(5), pw) > 0", extra="params:\n  pw = 0.3 range 0.1..0.5 step 0.1\n"
    )
    assert E309 in _errs(bad)


def test_no_extra_warmup() -> None:
    a = check_source(rule("winsorize(sma(close, 20), 0.1) > 5"))
    b = check_source(rule("sma(close, 20) > 5"))
    assert a.warmup_bars == b.warmup_bars


# --------------------------------------------------------------------------- canonical/hash


def test_canonical_roundtrip_and_hash() -> None:
    src = rule("winsorize(return(5), 0.05, by=sic2) > 0 and winsorize(close, 0.1, by=0) > 1")
    text = fmt(src)
    assert "winsorize(return(5), 0.05, by=sic2)" in text
    assert "winsorize(close, 0.1)" in text  # by=0 omitted
    assert fmt(text) == text
    other = rule("winsorize(return(5), 0.04, by=sic2) > 0 and winsorize(close, 0.1) > 1")
    assert rule_body_hash(parse(src)) != rule_body_hash(parse(other))


# --------------------------------------------------------------------------- compiled


def _eval(src: str, keys: list[str]):
    chunk, sessions = make_chunk(n_sids=12, n_sessions=50, seed=5)
    plan = compile_source(src)
    by_key = {n.key: n for n in plan.nodes}
    nodes = [by_key[k] for k in keys]
    plan.dag.keep |= {n.id for n in nodes}
    out = plan.dag.evaluate(ts.with_session_index(chunk, sessions), ctx_for(sessions, first=20))
    return out, [n.col for n in nodes]


def test_compiled_matches_primitive() -> None:
    src = rule(
        "winsorize(return(1), 0.1) > 0 and winsorize(return(1), 0.2, by=day_of_week) > -1",
        universe="winsorize(close, 0.05) > 0",
    )
    keys = [
        "[u] winsorize(return(1), 0.1)",
        "[u] winsorize(return(1), 0.2, by=day_of_week)",
        "return(1)",
        "day_of_week",
        "<universe>",
    ]
    out, (w, wg, r, g, u) = _eval(src, keys)
    want = out.with_columns(
        a=xs.winsorize(pl.col(r), u, p=0.1), b=xs.winsorize(pl.col(r), u, pl.col(g), p=0.2)
    )
    assert want[w].null_count() < want.height
    assert _close(want[w].to_list(), want["a"].to_list())
    assert _close(want[wg].to_list(), want["b"].to_list())
    # clipping actually happened somewhere
    assert (want[w] != want[r]).fill_null(False).any()
