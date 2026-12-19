"""Grouped cross-sectional functions (`by=`) and `coalesce` (spec M7 §2.2, §1.1)."""

from __future__ import annotations

import datetime as dt
import math
import random
import statistics

import polars as pl
import pytest
from test_dsl_compile import ctx_for, make_chunk, rule

from trdl.dsl import functions as F
from trdl.dsl.canonical import fmt, rule_body_hash
from trdl.dsl.check import check_source
from trdl.dsl.compile import compile_source
from trdl.dsl.errors import E304, E410
from trdl.dsl.indicators import crosssection as xs
from trdl.dsl.indicators import timeseries as ts
from trdl.dsl.parser import parse
from trdl.strategies.panel import validate_panel

D0 = dt.date(2024, 1, 1)
S = [D0 + dt.timedelta(days=i) for i in range(10)]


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


X, G = pl.col("x"), pl.col("g")

# --------------------------------------------------------------------------- primitives


def test_percentile_rank_per_group_ties_nulls_singleton() -> None:
    df = _frame(
        [
            ("A", 0, 3.0, 1.0, True),
            ("B", 0, 1.0, 1.0, True),
            ("C", 0, 3.0, 1.2, True),  # round(1.2) = 1: same group
            ("D", 0, 2.0, 1.0, True),
            ("E", 0, 9.0, 2.0, True),  # group of one → 0.5
            ("F", 0, 5.0, None, True),  # null g → null
            ("G", 0, None, 2.0, True),  # null x → null, not counted in group 2
            ("H", 0, 4.0, 2.6, True),  # round(2.6) = 3: group of one
        ]
    )
    assert _vals(df, xs.rank(X, "u", G)) == [3.5, 1.0, 3.5, 2.0, 1.0, None, None, 1.0]
    p = _vals(df, xs.percentile(X, "u", G))
    assert p == [2.5 / 3, 0.0, 2.5 / 3, 1.0 / 3, 0.5, None, None, 0.5]
    assert _vals(df, xs.universe_count("u", G)) == [4.0, 4.0, 4.0, 4.0, 2.0, None, 2.0, 1.0]
    assert _vals(df, xs.xs_mean(X, "u", G)) == [2.25] * 4 + [9.0, None, 9.0, 4.0]
    assert _vals(df, xs.xs_median(X, "u", G)) == [2.5] * 4 + [9.0, None, 9.0, 4.0]


def test_nonfinite_group_key_is_null() -> None:
    df = _frame([("A", 0, 1.0, float("nan"), True), ("B", 0, 2.0, float("inf"), True)])
    assert _vals(df, xs.percentile(X, "u", G)) == [None, None]
    assert _vals(df, xs.universe_count("u", G)) == [None, None]


def test_negative_zero_and_zero_share_a_group() -> None:
    df = _frame([("A", 0, 1.0, -0.4, True), ("B", 0, 2.0, 0.3, True)])
    assert _vals(df, xs.rank(X, "u", G)) == [1.0, 2.0]


def test_groups_are_per_session() -> None:
    df = _frame([("A", 0, 1.0, 1.0, True), ("B", 1, 2.0, 1.0, True), ("C", 1, 3.0, 1.0, True)])
    assert _vals(df, xs.rank(X, "u", G)) == [1.0, 1.0, 2.0]


def test_base_set_vs_universe_grouped() -> None:
    df = _frame(
        [
            ("A", 0, 1.0, 1.0, True),
            ("B", 0, 2.0, 1.0, False),
            ("C", 0, 3.0, 1.0, True),
            ("D", 0, 4.0, 2.0, False),
        ]
    )
    base = pl.lit(True)
    assert _vals(df, xs.rank(X, base, G)) == [1.0, 2.0, 3.0, 1.0]
    assert _vals(df, xs.rank(X, "u", G)) == [1.0, None, 2.0, None]
    assert _vals(df, xs.percentile(X, "u", G)) == [0.0, None, 1.0, None]
    assert _vals(df, xs.universe_count(base, G)) == [3.0, 3.0, 3.0, 1.0]
    assert _vals(df, xs.universe_count("u", G)) == [2.0, 2.0, 2.0, 0.0]
    # broadcasts reach non-members of the group (the compiler only reads members)
    assert _vals(df, xs.xs_mean(X, "u", G)) == [2.0, 2.0, 2.0, None]


def test_xs_zscore_group_smaller_than_three_is_null() -> None:
    df = _frame(
        [("A", 0, 1.0, 1.0, True), ("B", 0, 2.0, 1.0, True), ("C", 0, 6.0, 1.0, True)]
        + [("D", 0, 5.0, 2.0, True), ("E", 0, 7.0, 2.0, True)]
    )
    sd = statistics.stdev([1.0, 2.0, 6.0])
    got = _vals(df, xs.xs_zscore(X, "u", G))
    want = [(1 - 3) / sd, (2 - 3) / sd, (6 - 3) / sd, None, None]
    for a, b in zip(got, want, strict=True):
        assert (a is None and b is None) or math.isclose(a, b, rel_tol=1e-12)


def _random(seed: int) -> pl.DataFrame:
    rng = random.Random(seed)
    rows = []
    for sid in "ABCDEFGHIJ":
        for i in range(10):
            if rng.random() < 0.15:
                continue
            x = rng.choice([None, 1.0, 2.0, 3.0, rng.uniform(0, 5)])
            g = rng.choice([None, 1.0, 2.0, 3.0])
            rows.append((sid, i, x, g, rng.random() < 0.8))
    return _frame(rows)


FUNCS = {
    "r": lambda m, by: xs.rank(X, m, by),
    "p": lambda m, by: xs.percentile(X, m, by),
    "z": lambda m, by: xs.xs_zscore(X, m, by),
    "m": lambda m, by: xs.xs_mean(X, m, by),
    "md": lambda m, by: xs.xs_median(X, m, by),
    "n": lambda m, by: xs.universe_count(m, by),
}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_constant_by_equals_ungrouped(seed: int) -> None:
    df = _random(seed)
    for name, f in FUNCS.items():
        a = _vals(df, f("u", None))
        b = _vals(df, f("u", pl.lit(7.0)))
        assert a == b, name


@pytest.mark.parametrize("seed", [4, 5])
def test_grouped_equals_ungrouped_on_each_group(seed: int) -> None:
    df = _random(seed)
    for gv in (1.0, 2.0, 3.0):
        in_g = pl.col("g").eq(gv)
        sub = df.filter(in_g)
        for name, f in FUNCS.items():
            # computed on the full frame, restricted to the group == computed on the group alone
            full = df.with_columns(v=f("u", G)).filter(in_g)["v"].to_list()
            assert full == _vals(sub, f("u", None)), name


@pytest.mark.parametrize("cut", range(10))
def test_grouped_truncation_invariance(cut: int) -> None:
    df = _random(11)
    exprs = {k: f("u", G) for k, f in FUNCS.items()}
    full = df.with_columns(**exprs).filter(pl.col("session") <= S[cut])
    trunc = df.filter(pl.col("session") <= S[cut]).with_columns(**exprs)
    assert full.equals(trunc)


# --------------------------------------------------------------------------- registry/check

XS_NAMES = sorted(n for n, f in F.FUNCTIONS.items() if f.category == "xs")


def test_registry_by_argument() -> None:
    for name in XS_NAMES:
        by = next(a for a in F.FUNCTIONS[name].args if a.name == "by")
        assert by.keyword_only and by.omit_default and by.kind == "expr"
        assert by.dims == F.NUMBER_LIKE
    co = F.FUNCTIONS["coalesce"]
    assert co.category == "elementwise" and co.same == ("x", "y") and co.result == "=x"


def _errs(src: str) -> list[str]:
    return [d.code for d in check_source(src).errors]


@pytest.mark.parametrize(
    "by",
    [
        "percentile(close)",
        "rank(volume)",
        "universe_count()",
        "sma(xs_mean(close), 3)",
        "if_else(percentile(close) > 0.5, 1, 0)",
    ],
)
def test_e410_cross_sectional_in_by(by: str) -> None:
    assert E410 in _errs(rule(f"percentile(close, by={by}) > 0.5"))


def test_e410_position_state_in_by() -> None:
    src = rule("close > 0", exit_=f"percentile(close, by={'held'}) > 0.5 or held >= 3d")
    assert E410 in _errs(src)
    src = rule("close > 0", exit_="universe_count(by=gain * 100) > 1 or held >= 3d")
    assert E410 in _errs(src)


def test_by_must_be_number() -> None:
    assert E304 in _errs(rule("percentile(close, by=close) > 0.5"))
    assert E304 in _errs(rule("percentile(close, by=close > open) > 0.5"))
    assert _errs(rule("percentile(close, by=month) > 0.5")) == []
    assert _errs(rule("percentile(close, by=if_else(close > sma(200), 1, 0)) > 0.5")) == []


def test_by_param_name_still_a_param() -> None:
    """A param named like a contextual keyword keeps working (only `by=` is new)."""
    src = rule("percentile(close, by=g) > 0.5", extra="params:\n  g = 1 range 1..2 step 1\n")
    assert _errs(src) == []


def test_coalesce_dims_and_check() -> None:
    assert _errs(rule("coalesce(close, 0) > 1")) == []
    assert _errs(rule("not coalesce(close > open, false)")) == []
    assert E304 in _errs(rule("coalesce(close, volume) > 1"))
    assert E304 in _errs(rule("coalesce(close > open, 1)"))
    assert E304 in _errs(rule("coalesce(close, 1) > volume"))  # result has dim of x (price)


# --------------------------------------------------------------------------- canonical/hash


def test_canonical_text_and_hash_unchanged_at_default() -> None:
    base = rule("percentile(close) > 0.5 and universe_count() > 2")
    with0 = rule("percentile(close, by=0) > 0.5 and universe_count(by=0) > 2")
    assert fmt(with0) == fmt(base)
    assert "by=" not in fmt(base)
    assert rule_body_hash(parse(with0)) == rule_body_hash(parse(base))
    grouped = rule("percentile(close, by=month) > 0.5")
    text = fmt(grouped)
    assert "percentile(close, by=month)" in text
    assert fmt(text) == text  # idempotent
    assert rule_body_hash(parse(grouped)) != rule_body_hash(parse(base))


def test_coalesce_canonical_roundtrip() -> None:
    src = rule("not coalesce(close > open, false) and coalesce(rsi(3), 50) > 10")
    text = fmt(src)
    assert "coalesce(close > open, false)" in text
    assert fmt(text) == text


# --------------------------------------------------------------------------- compiled


def _eval(src: str, keys: list[str], seed: int = 5, first: int = 20):
    chunk, sessions = make_chunk(n_sids=12, n_sessions=50, seed=seed)
    plan = compile_source(src)
    by_key = {n.key: n for n in plan.nodes}
    nodes = [by_key[k] for k in keys]
    plan.dag.keep |= {n.id for n in nodes}
    ctx = ctx_for(sessions, first=first)
    out = plan.dag.evaluate(ts.with_session_index(chunk, sessions), ctx)
    return plan, chunk, ctx, out, [n.col for n in nodes]


def test_cse_key_includes_by_and_group_node_precedes() -> None:
    src = rule(
        "percentile(close) > 0.5 and percentile(close, by=0) > 0.1"
        " and percentile(close, by=day_of_week) > 0.2"
    )
    plan = compile_source(src)
    keys = [n.key for n in plan.nodes]
    assert keys.count("[u] percentile(close)") == 1  # by=0 shares the node
    g = next(n for n in plan.nodes if n.key == "day_of_week")
    grouped = next(n for n in plan.nodes if n.key == "[u] percentile(close, by=day_of_week)")
    assert g.id in grouped.deps and g.level < grouped.level


def test_compiled_grouped_matches_primitive_and_panel_valid() -> None:
    gtxt = "if_else(close > sma(close, 3), 1, 0)"
    src = rule(
        f"percentile(return(1), by={gtxt}) > 0.5 and universe_count(by={gtxt}) >= 1",
        universe=f"xs_mean(close, by={gtxt}) > 0",
    )
    keys = [
        f"[u] percentile(return(1), by={gtxt})",
        f"[base] xs_mean(close, by={gtxt})",
        gtxt,
        "return(1)",
        "<universe>",
    ]
    plan, chunk, ctx, out, (pc, mc, gc, rc, uc) = _eval(src, keys)
    assert out[gc].n_unique() >= 2
    want = out.with_columns(w=xs.percentile(pl.col(rc), uc, pl.col(gc)))
    a, b = want[pc].to_list(), want["w"].to_list()
    assert sum(v is not None for v in a) > 50
    assert all((x is None and y is None) or math.isclose(x, y) for x, y in zip(a, b, strict=True))
    assert out[mc].null_count() < out.height
    panel = plan.prepare(chunk, ctx)
    validate_panel(panel, chunk, ctx)
    assert panel["c"].any()


def test_compiled_constant_by_equals_ungrouped() -> None:
    src = rule("percentile(return(1), by=3) > 0.5 and percentile(return(1)) > 0.0")
    plan, *_, out, (a, b) = _eval(
        src, ["[u] percentile(return(1), by=3)", "[u] percentile(return(1))"]
    )
    assert out[a].to_list() == out[b].to_list()


def test_compiled_coalesce() -> None:
    src = rule("coalesce(close[30], close) > 0 and coalesce(close[30] > 0, false)")
    plan, *_, out, (c, b) = _eval(
        src, ["coalesce(close[30], close)", "coalesce(close[30] > 0, false)"]
    )
    lagged = out.select(ts.lag(pl.col("close_tr"), 30).alias("l"))["l"]
    assert out[c].null_count() == 0  # close is never null on bar rows
    assert out[b].null_count() == 0
    assert (out[b] == lagged.is_not_null()).all()


def test_coalesce_in_exit_state_residual() -> None:
    src = rule("close > 0", exit_="coalesce(gain, 0) > 5% or held >= 3d")
    assert check_source(src).errors == []
    compile_source(src)
