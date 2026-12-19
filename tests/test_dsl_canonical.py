"""Desugaring, canonical printer, rule hashes (T-CAN-1, T-CAN-2, P-5)."""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from test_dsl_parser import EXAMPLES, SHORT

from trdl.config import EngineConfig
from trdl.dsl import ast as A
from trdl.dsl.canonical import (
    canonical_body,
    canonical_full,
    desugar,
    desugar_expr,
    dsl_strategy_hash,
    float_params,
    fmt,
    format_expr,
    format_number,
    research_family,
    rule_body_hash,
)
from trdl.dsl.check import check_source
from trdl.dsl.errors import RuleErrors
from trdl.dsl.parser import LIST_CALL, parse, parse_expr
from trdl.hashing import sha256_json
from trdl.strategies.base import engine_cfg_for_hash

ALL_EXAMPLES = {**EXAMPLES, "short": SHORT}


def body_hash(src: str) -> str:
    return rule_body_hash(parse(src), src)


# ---------------------------------------------------------------------------- T-CAN-1 examples


@pytest.mark.parametrize("key", sorted(ALL_EXAMPLES))
def test_examples_fmt_idempotent_and_round_trip(key: str) -> None:
    src = ALL_EXAMPLES[key]
    out = fmt(src)
    assert fmt(out) == out
    assert A.ast_equal(parse(out), desugar(parse(src)))
    assert desugar(desugar(parse(src))) == desugar(parse(src))


@pytest.mark.parametrize("key", sorted(ALL_EXAMPLES))
def test_examples_canonical_form_checks_the_same(key: str) -> None:
    src = ALL_EXAMPLES[key]
    a, b = check_source(src), check_source(fmt(src))
    assert [d.code for d in a.errors] == [d.code for d in b.errors] == []
    assert [d.code for d in a.warnings] == [d.code for d in b.warnings]
    assert repr(a.resolved_params()) == repr(b.resolved_params())  # int vs float preserved
    assert a.warmup_bars == b.warmup_bars


SMA_DIP_CANONICAL = """\
name: sma_dip
direction: long
params:
  dip = 0.95 range 0.9..0.98 step 0.01
  sl = 3% range 2%..5% step 0.5%
  tp = 6% range 4%..10% step 1%
universe:
  types: CS
  include_uncertain: no
  where: close > 5 and avg_dollar_volume(20) > 10000000
entry:
  when: close < sma(close, 20) * dip
  rank: close / sma(close, 20) asc
exit:
  stop: sl
  target: tp
  max_hold: 5d
size: 10% of equity
portfolio:
  max_positions: 10
  max_position: 10%
  rebalance: daily
  max_gross: 100%
  benchmark: SPY
"""


def test_golden_sma_dip() -> None:
    assert fmt(EXAMPLES["sma_dip"]) == SMA_DIP_CANONICAL
    body = canonical_body(parse(EXAMPLES["sma_dip"]), EXAMPLES["sma_dip"])
    assert body == SMA_DIP_CANONICAL.removeprefix("name: sma_dip\n")


def test_full_includes_metadata_body_excludes_it() -> None:
    src = 'name: r\nversion: 2 beta\ndescription: "dip # buyer"\n' + MIN_BODY
    full = fmt(src)
    assert full.startswith('name: r\nversion: "2 beta"\ndescription: "dip # buyer"\n')
    body = canonical_body(parse(src), src)
    assert "name:" not in body and "version" not in body and "description" not in body
    assert full.endswith(body)
    assert research_family(parse(src)) == "r"


def test_fmt_raises_on_parse_errors() -> None:
    with pytest.raises(RuleErrors):
        fmt("name: r\nentry: close >\n")


# ---------------------------------------------------------------------------- desugar details


@pytest.mark.parametrize(
    ("src", "want"),
    [
        ("sma(20)", "sma(close, 20)"),
        ("sma(x=price, n=20)", "sma(close, 20)"),
        ("highest(5)", "highest(high, 5)"),
        ("days_since(close > open)", "days_since(close > open, max=252)"),
        ('filed("8-K", within=2)', 'filed("8-K", 2d, items=[])'),
        ("insider_buy(within=3d)", "insider_buy(3d, min_value=0)"),
        ("price[1] > price", "close[1] > close"),
        ("a and (b and c)", "a and b and c"),
        ("(a or b) or (c or d)", "a or b or c or d"),
        ("a + (b + c)", "a + (b + c)"),
        ("(a + b) + c", "a + b + c"),
        ("a - (b - c)", "a - (b - c)"),
        ("a / (b * c)", "a / (b * c)"),
        ("-(a + b) * c", "-(a + b) * c"),
        ("not (a and b)", "not (a and b)"),
        ("not a and b", "not a and b"),
        ("(x[1])[2]", "(x[1])[2]"),
        ("(a + b)[3]", "(a + b)[3]"),
        ("(a < b) == c", "(a < b) == c"),
        ("unknownfn(1, k=price)", "unknownfn(1, k=close)"),
        ("sma(1, 2, 3)", "sma(1, 2, 3)"),  # ill-formed: kept, checker reports
        ("10M + 25bp + 3d + 7%", "10000000 + 0.25% + 3d + 7%"),
    ],
)
def test_desugared_expression_text(src: str, want: str) -> None:
    out = format_expr(desugar_expr(parse_expr(src)))
    assert out == want
    assert parse_expr(out) == desugar_expr(parse_expr(src))


@pytest.mark.parametrize("value", [0.07, 1 / 3, 0.005, 1e-7, 0.123456789012345, 2.5, 1e-300])
def test_fraction_literals_round_trip_bit_exact(value: float) -> None:
    text = format_number(A.Number(value, "fraction"))
    assert text.endswith("%")
    assert parse_expr(text) == A.Number(value, "fraction")


@given(st.floats(min_value=0, max_value=1e12, allow_nan=False, allow_infinity=False))
@settings(max_examples=200, deadline=None)
def test_number_literals_round_trip(value: float) -> None:
    for dim in (None, "fraction"):
        n = A.Number(value, dim)  # type: ignore[arg-type]
        assert parse_expr(format_number(n)) == n


def test_float_params_keep_their_type() -> None:
    src = "name: r\nparams:\n  lev = 1.0\n  k = 1e2\n  n = 5 range 1..9 step 2\n" + MIN_BODY
    rule = parse(src)
    assert float_params(rule, src) == {"lev", "k"}
    out = fmt(src)
    assert "  lev = 1.0\n" in out and "  k = 100.0\n" in out and "  n = 5 range 1..9 step 2" in out
    params = check_source(out).resolved_params()
    assert params == {"k": 100.0, "lev": 1.0, "n": 5}
    assert isinstance(params["lev"], float) and isinstance(params["n"], int)
    # without source the type cannot be seen: integral values print as integers
    assert float_params(rule) == frozenset()


def test_tickers_and_types_sorted_deduped_quoted() -> None:
    src = (
        'name: r\nuniverse:\n  types: ETF, CS, ETF\n  tickers: SPY, "BRK.B", AAPL\n'
        "  include_uncertain: yes\n" + MIN_BODY.replace("universe: true\n", "")
    )
    out = fmt(src)
    assert '  types: CS, ETF\n  tickers: AAPL, "BRK.B", SPY\n  include_uncertain: yes\n' in out
    assert fmt(out) == out


def test_default_max_position_follows_literal_max_positions() -> None:
    def portfolio(extra: str) -> A.Portfolio:
        rule = desugar(parse(f"name: r\n{MIN_BODY}portfolio:\n{extra}"))
        assert rule.portfolio is not None
        return rule.portfolio

    assert portfolio("  max_positions: 4\n").max_position == A.Number(0.25, "fraction")
    assert portfolio("  max_positions: 20\n").max_position == A.Number(0.1, "fraction")
    assert portfolio("  max_positions: 1\n").max_position == A.Number(1.0, "fraction")
    # max_positions from a param: default left implicit (resolved downstream)
    p = desugar(parse(f"name: r\nparams:\n  m = 5\n{MIN_BODY}portfolio:\n  max_positions: m\n"))
    assert p.portfolio is not None and p.portfolio.max_position is None


def test_hold_rank_defaults_to_top() -> None:
    src = "name: r\nentry:\n  when: close > 5\n  rank: close desc top 7\n" + (
        "exit: held >= 5d\nsize: equal weight\n"
    )
    rule = desugar(parse(src))
    assert rule.portfolio is not None and rule.portfolio.hold_rank == A.Number(7.0)


# ---------------------------------------------------------------------------- T-CAN-2

MIN_BODY = """\
universe: true
entry: close > 5
exit: held >= 5d
size: 10% of equity
"""

BASE = """\
# base rule
name: base
params:
  dip = 0.95 range 0.90..0.98 step 0.01
  n = 20 range 10..40 step 10
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close < sma(n) * dip and rsi(2) < 10
  rank by close / sma(n) asc top 5
exit: gain > 6% or loss > 3% or held > 4d or close > sma(5)
size: 10% of equity
portfolio:
  max_positions: 10
"""

EQUIVALENT = {
    "comments_whitespace": """\
# a different comment

name:   base     # trailing comment
params:
    n   =   20   range 10..40   step 10    # window
    dip =  0.95 range 0.90..0.98 step 0.01
universe:   price > 5   and   avg_dollar_volume( 20 ) > 10M
entry:    close < sma( n ) * dip   and   rsi(2) < 10
    rank   by   close / sma(n)   asc   top 5
exit:   gain > 6%   or loss > 3%   or held > 4d or close > sma(5)
size:   10%   of   equity
portfolio:
      max_positions:   10
""",
    "section_order_and_keyed_forms": """\
portfolio:
  max_positions: 10
size: 10% of equity
exit:
  when: close > sma(close, 5)
  max_hold: 5d
  stop: 3%
  target: 6%
entry:
  rank: close / sma(close, n) asc top 5
  when: (close < sma(close, n) * dip) and (rsi(2) < 10)
universe:
  where: close > 5 and avg_dollar_volume(20) > 10000000
  include_uncertain: no
  types: CS
params:
  n = 20 range 10..40 step 10
  dip = 0.95 range 0.90..0.98 step 0.01
direction: long
name: base
""",
    "renamed_with_metadata": BASE.replace(
        "name: base", 'name: shiny-new_name\nversion: 7\ndescription: "totally new idea"'
    ),
    "units_and_defaults_spelled": BASE.replace("10M", "10000000")
    .replace("loss > 3%", "loss >= 300bp")
    .replace("held > 4d", "held >= 5")
    .replace(
        "  max_positions: 10\n",
        "  max_positions: 10\n  rebalance: daily\n"
        "  max_gross: 100%\n  benchmark: SPY\n  max_position: 0.1\n  hold_rank: 5\n",
    ),
    "explicit_stop_fraction": BASE.replace(
        "exit: gain > 6% or loss > 3% or held > 4d or close > sma(5)",
        "exit:\n  stop: 0.03\n  target: 0.06\n  max_hold: 5\n  when: close > sma(5)",
    ),
}


@pytest.mark.parametrize("variant", sorted(EQUIVALENT))
def test_body_hash_invariant(variant: str) -> None:
    assert body_hash(EQUIVALENT[variant]) == body_hash(BASE)
    assert canonical_body(parse(EQUIVALENT[variant]), EQUIVALENT[variant]) == canonical_body(
        parse(BASE), BASE
    )


SEMANTIC_EDITS = {
    "param_default": ("dip = 0.95", "dip = 0.94"),
    "param_range": ("range 10..40 step 10", "range 10..50 step 10"),
    "param_step": ("range 0.90..0.98 step 0.01", "range 0.90..0.98 step 0.02"),
    "param_float_type": ("n = 20 range 10..40 step 10", "n = 20.0 range 10..40 step 10"),
    "threshold": ("price > 5", "price > 6"),
    "operator": ("close < sma(n)", "close <= sma(n)"),
    "window": ("rsi(2)", "rsi(3)"),
    "field": ("close < sma(n) * dip", "open < sma(n) * dip"),
    "and_to_or": ("* dip and rsi", "* dip or rsi"),
    "rank_order": ("asc top 5", "desc top 5"),
    "rank_top": ("asc top 5", "asc top 6"),
    "rank_dropped": ("  rank by close / sma(n) asc top 5\n", ""),
    "target": ("gain > 6%", "gain > 7%"),
    "hold": ("held > 4d", "held > 5d"),
    "hold_inclusive": ("held > 4d", "held >= 4d"),
    "sugar_to_when": ("gain > 6% or ", "gain > 6% and gain > 1% or "),
    "exit_when": ("close > sma(5)", "close > sma(6)"),
    "size": ("10% of equity", "11% of equity"),
    "size_kind": ("size: 10% of equity", "size: equal weight"),
    "max_positions": ("max_positions: 10", "max_positions: 11"),
    "rebalance": ("  max_positions: 10\n", "  max_positions: 10\n  rebalance: weekly\n"),
    "max_new_per_day": ("  max_positions: 10\n", "  max_positions: 10\n  max_new_per_day: 3\n"),
    "benchmark": ("  max_positions: 10\n", "  max_positions: 10\n  benchmark: QQQ\n"),
    "direction": ("name: base\n", "name: base\ndirection: short\n"),
    "universe_types": ("universe: price > 5", "universe:\n  types: CS, ETF\n  where: price > 5"),
    "include_uncertain": (
        "universe: price > 5",
        "universe:\n  include_uncertain: yes\n  where: price > 5",
    ),
    "tickers": ("universe: price > 5", "universe:\n  tickers: SPY\n  where: price > 5"),
    "lag": ("rsi(2) < 10", "rsi(2)[1] < 10"),
    "associativity": ("sma(n) * dip", "sma(n) * (dip * 1)"),
}


def test_body_hash_changes_with_every_semantic_edit() -> None:
    hashes = {"base": body_hash(BASE)}
    for key, (old, new) in SEMANTIC_EDITS.items():
        assert old in BASE, key
        src = BASE.replace(old, new, 1)
        hashes[key] = body_hash(src)
    assert len(set(hashes.values())) == len(hashes)


def test_float_vs_int_float_param_types_differ() -> None:
    a = body_hash(BASE)
    b = body_hash(BASE.replace("dip = 0.95 range 0.90..0.98 step 0.01", "dip = 1"))
    c = body_hash(BASE.replace("dip = 0.95 range 0.90..0.98 step 0.01", "dip = 1.0"))
    assert len({a, b, c}) == 3


# ---------------------------------------------------------------------------- strategy hash (P-5)


def test_strategy_hash_fields_fixed_per_p5() -> None:
    cfg = EngineConfig()
    body = canonical_body(parse(BASE), BASE)
    params = check_source(BASE).resolved_params()
    got = dsl_strategy_hash(body, params, cfg)
    want = sha256_json(
        {
            "name": "dsl",
            "version": "dsl-v1",
            "rule_text": body,
            "params": params,
            "engine_cfg": engine_cfg_for_hash(cfg),  # = asdict minus M7 fields at default
        }
    )
    assert got == want


def test_strategy_hash_invariant_to_rename_but_not_params_or_off_grid() -> None:
    cfg = EngineConfig()
    renamed = EQUIVALENT["renamed_with_metadata"]

    def h(src: str, **over: float) -> str:
        rep = check_source(src, overrides=over, off_grid=True)
        params = rep.resolved_params()
        off = bool(params.pop("_off_grid", False))
        return dsl_strategy_hash(canonical_body(parse(src), src), params, cfg, off_grid=off)

    assert h(BASE) == h(renamed) == h(EQUIVALENT["comments_whitespace"])
    assert h(BASE) != h(BASE, dip=0.93)  # on-grid override
    assert h(BASE, dip=0.93) != h(BASE, dip=0.935)  # off grid
    base_params = check_source(BASE).resolved_params()
    body = canonical_body(parse(BASE), BASE)
    assert dsl_strategy_hash(body, base_params, cfg) != dsl_strategy_hash(
        body, base_params, cfg, off_grid=True
    )


# ---------------------------------------------------------------------------- hypothesis corpus

_NAMES = ["close", "price", "x", "dip", "held", "gain", "volume", "n", "rank", "gap"]
_KW = ["x", "n", "max", "within", "items", "k"]
_FUNCS = ["sma", "ema", "highest", "days_since", "filed", "insider_buy", "of", "if_else",
          "rsi", "return", "max", "abs", "close", "foo"]  # fmt: skip
_TEXT = st.text(alphabet='abcXYZ09 .-#"\\', max_size=6)

numbers = st.one_of(
    st.builds(lambda v: A.Number(float(v)), st.integers(0, 10**7)),
    st.builds(lambda v: A.Number(v), st.floats(0, 1e9, allow_nan=False, allow_infinity=False)),
    st.builds(
        lambda v: A.Number(v, "fraction"),
        st.floats(0, 100, allow_nan=False, allow_infinity=False),
    ),
    st.builds(lambda v: A.Number(float(v), "sessions"), st.integers(0, 500)),
)
leaves = st.one_of(
    numbers,
    st.builds(A.Ident, st.sampled_from(_NAMES)),
    st.builds(A.String, _TEXT),
    st.builds(A.Bool, st.booleans()),
)


def _extend(children: st.SearchStrategy[A.Expr]) -> st.SearchStrategy[A.Expr]:
    kwargs = st.lists(st.builds(A.KwArg, st.sampled_from(_KW), children), max_size=2)
    return st.one_of(
        st.builds(
            lambda n, a, k: A.Call(n, tuple(a), tuple(k)),
            st.sampled_from(_FUNCS),
            st.lists(children, max_size=3),
            kwargs,
        ),
        st.builds(lambda a: A.Call(LIST_CALL, tuple(a)), st.lists(children, max_size=3)),
        st.builds(A.Lag, children, children),
        st.builds(lambda o: A.Unary("-", o), children),
        st.builds(A.Binary, st.sampled_from(["+", "-", "*", "/"]), children, children),
        st.builds(
            A.Compare, st.sampled_from(["<", "<=", ">", ">=", "==", "!="]), children, children
        ),
        st.builds(A.Not, children),
        st.builds(A.And, children, children),
        st.builds(A.Or, children, children),
    )


exprs = st.recursive(leaves, _extend, max_leaves=12)
opt_expr = st.none() | exprs
names = st.lists(st.sampled_from(["CS", "ETF", "BRK.B", "and", "x1", "9A"]), min_size=1, max_size=3)


@st.composite
def param_decls(draw: st.DrawFn) -> A.Params | None:
    chosen = draw(st.lists(st.sampled_from(["dip", "n", "lev", "hold", "zz"]), unique=True))
    decls = []
    for name in chosen:
        dim = draw(st.sampled_from([None, "fraction", "sessions"]))
        if dim == "sessions":
            vals = st.integers(-50, 500).map(float)
        else:
            vals = st.one_of(
                st.integers(-1000, 1000).map(float),
                st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
            )

        def num(v: float, d: str | None = dim) -> A.Number:
            return A.Number(v, d)  # type: ignore[arg-type]

        default = num(draw(vals))
        if draw(st.booleans()):
            decls.append(A.ParamDecl(name, default, num(draw(vals)), num(draw(vals)),
                                     num(draw(vals))))  # fmt: skip
        else:
            decls.append(A.ParamDecl(name, default))
    return A.Params(tuple(decls)) if decls or draw(st.booleans()) else None


@st.composite
def rules(draw: st.DrawFn) -> A.Rule:
    exit_keys = draw(
        st.fixed_dictionaries(
            {},
            optional={k: exprs for k in ("stop", "target", "trailing", "max_hold", "when")},
        ).filter(bool)
    )
    kind = draw(st.sampled_from(["fixed", "equal", "risk", "target_vol"]))
    size = A.Size(
        kind,  # type: ignore[arg-type]
        None if kind == "equal" else draw(exprs),
        draw(exprs) if kind == "target_vol" else None,
    )
    rank = draw(st.none() | st.builds(A.Rank, exprs, st.sampled_from(["asc", "desc"]), opt_expr))
    universe = draw(
        st.none()
        | st.builds(
            A.Universe,
            st.none() | names.map(tuple),
            st.none() | names.map(tuple),
            st.none() | st.booleans(),
            opt_expr,
        )  # fmt: skip
    )
    portfolio = draw(
        st.none()
        | st.builds(
            A.Portfolio,
            opt_expr,
            opt_expr,
            st.none() | st.sampled_from(["daily", "weekly", "monthly"]),
            opt_expr,
            opt_expr,
            opt_expr,
            st.none() | st.sampled_from(["SPY", "BRK.B"]),
        )  # fmt: skip
    )
    return A.Rule(
        name=draw(st.from_regex(r"[a-z0-9_-]{1,12}", fullmatch=True)),
        entry=A.Entry(draw(exprs), rank),
        exit=A.Exit(**exit_keys),
        size=size,
        version=draw(st.none() | _TEXT),
        description=draw(st.none() | _TEXT),
        direction=draw(st.none() | st.sampled_from(["long", "short"])),
        params=draw(param_decls()),
        universe=universe,
        portfolio=portfolio,
    )


@given(rules())
@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_generated_corpus_round_trip_and_idempotence(rule: A.Rule) -> None:
    canon = desugar(rule)
    assert desugar(canon) == canon
    text = canonical_full(rule)
    assert A.ast_equal(parse(text), canon)
    assert fmt(text) == text
    assert canonical_full(canon) == text
    meta = ("name: ", "version: ", "description: ")
    kept = [ln for ln in text.splitlines(keepends=True) if not ln.startswith(meta)]
    assert canonical_body(rule) == "".join(kept)


@given(exprs)
@settings(max_examples=300, deadline=None)
def test_generated_expressions_round_trip(e: A.Expr) -> None:
    canon = desugar_expr(e)
    text = format_expr(canon)
    assert parse_expr(text) == canon
    assert desugar_expr(canon) == canon
