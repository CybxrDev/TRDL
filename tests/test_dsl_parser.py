"""Lexer + parser (T-LEX-1, T-PAR-1, T-PAR-2 parse part, T-PAR-3, §12 examples, fuzz)."""

from __future__ import annotations

import ast as pyast
import builtins
import contextlib
import random
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from trdl.dsl import ast as A
from trdl.dsl import lexer as L
from trdl.dsl import parser as P
from trdl.dsl.errors import RuleError, RuleErrors, Span, render
from trdl.dsl.parser import parse, parse_expr, parse_partial

# ---------------------------------------------------------------------------- examples (§12)

SMA_DIP = """\
# sma_dip.trdl — must reproduce M1 SmaDip trades exactly (acceptance test)
name: sma_dip
params:
  dip = 0.95 range 0.90..0.98 step 0.01
  tp  = 6%   range 4%..10% step 1%
  sl  = 3%   range 2%..5% step 0.5%
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close < sma(20) * dip
  rank by close / sma(20) asc
exit: gain > tp or loss > sl or held >= 5d
size: 10% of equity
portfolio:
  max_positions: 10
"""

MOMENTUM = """\
# momentum_12_1.trdl — cross-sectional momentum, monthly rebalance, market regime filter
name: momentum_12_1
params:
  lookback = 252 range 189..315 step 21
  skip     = 21  range 0..42 step 21
  n        = 20  range 10..40 step 10
universe:
  where: price > 5 and avg_dollar_volume(20) > 20M
entry:
  when: of("SPY", close > sma(200))
  rank: return(lookback) - return(skip) desc top n
exit:
  stop: 15%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 40
"""

RSI2 = """\
# rsi2_meanrev.trdl — short-term mean reversion in an uptrend, ATR stop, 1% risk sizing
name: rsi2_meanrev
params:
  lo   = 10  range 5..20 step 5
  hold = 10d range 5d..15d step 5d
universe: price > 10 and avg_dollar_volume(20) > 25M
entry: rsi(2) < lo and close > sma(200)
  rank by rsi(2) asc
exit:
  stop: 2 * atr(14)
  max_hold: hold
  when: close > sma(5)
size: risk 1% of equity
portfolio:
  max_positions: 10
  max_position: 20%
"""

GAP = """\
# gap_down_reversal.trdl — large gap down that closes strong; next-open entry
name: gap_down_reversal
params:
  g = -4% range -8%..-2% step 1%
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: gap < g and close > open and close > lowest(low, 20)[1]
  rank by gap asc
exit: gain > 5% or loss > 4% or held >= 3d
size: 10% of equity
"""

EVENT = """\
# event_8k_stub.trdl — grammar-valid; `rule check` passes with W104; backtest exits 2 until M4
name: event_8k_stub
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: filed("8-K", within=2d, items=["2.02"]) and gap > 2%
exit: gain > 8% or loss > 4% or held >= 5d
size: 10% of equity
"""

SHORT = """\
name: short_overextended
direction: short
entry: rsi(2) > 95 and close < sma(200)
exit:
  stop: 2 * atr(14)
  max_hold: 5d
size: risk 0.5% of equity
"""

EXAMPLES = {"sma_dip": SMA_DIP, "momentum": MOMENTUM, "rsi2": RSI2, "gap": GAP, "event": EVENT}


def I(name: str) -> A.Ident:  # noqa: E743
    return A.Ident(name)


def N(value: float, dim: A.DimHint = None, unit: str | None = None) -> A.Number:
    return A.Number(value, dim, unit)


def codes(src: str | bytes) -> list[str]:
    return [d.code for d in parse_partial(src).diagnostics]


def one_error(src: str) -> RuleErrors:
    with pytest.raises(RuleErrors) as info:
        parse(src)
    return info.value


MINIMAL = "name: r\nentry: close > 5\nexit: held >= 5d\nsize: 10% of equity\n"


def with_section(extra: str) -> str:
    return MINIMAL + extra


# ---------------------------------------------------------------------------- T-LEX-1


def test_lex_every_token_kind_with_exact_spans() -> None:
    toks = L.tokenize('x_1 = 12.5 "a\\"b" <= >= == != .. + - * / < > ( ) [ ] , : # c')
    kinds = [(t.kind, t.text) for t in toks]
    assert kinds[:4] == [("IDENT", "x_1"), ("OP", "="), ("NUM", "12.5"), ("STR", '"a\\"b"')]
    ops = [t.text for t in toks[4:]]
    assert ops == ["<=", ">=", "==", "!=", "..", "+", "-", "*", "/"] + list("<>()[],:")
    assert toks[0].span == Span(1, 1, 1, 4)
    assert toks[2].span == Span(1, 7, 1, 11)
    assert toks[3].span == Span(1, 12, 1, 18) and toks[3].value == 'a"b'
    assert toks[4].span == Span(1, 19, 1, 21)


@pytest.mark.parametrize(
    ("text", "value", "dim", "unit"),
    [
        ("10M", 1e7, None, "M"),
        ("5%", 0.05, "fraction", "%"),
        ("7%", 0.07, "fraction", "%"),
        ("25bp", 0.0025, "fraction", "bp"),
        ("3d", 3.0, "sessions", "d"),
        ("1.5k", 1500.0, None, "k"),
        ("2B", 2e9, None, "B"),
        ("0.5%", 0.005, "fraction", "%"),
        ("1e3", 1000.0, None, None),
        ("2.5E-2", 0.025, None, None),
        ("20", 20.0, None, None),
    ],
)
def test_lex_numbers_and_units(text: str, value: float, dim: str | None, unit: str | None) -> None:
    (tok,) = L.tokenize(text)
    assert tok.kind == "NUM" and tok.text == text
    num = tok.value
    assert isinstance(num, A.Number)
    assert num.value == value and num.dim == dim and num.unit == unit
    assert tok.span == Span(1, 1, 1, len(text) + 1) == num.span


def test_lex_range_dots_are_not_decimals() -> None:
    toks = L.tokenize("0.90..0.98 3d..10d -8%..-2%")
    assert [t.text for t in toks] == ["0.90", "..", "0.98", "3d", "..", "10d"] + [
        "-",
        "8%",
        "..",
        "-",
        "2%",
    ]


@pytest.mark.parametrize(
    ("text", "code", "col", "hint"),
    [
        ("x > 10m", "E102", 7, "did you mean 'M' = million?"),
        ("x > 10Mx", "E102", 7, None),
        ("x > 5%y", "E102", 6, None),
        ("x\t> 1", "E101", 2, None),
        ("\tx > 1", "E101", 1, None),
        ('of("SPY, x)', "E103", 4, None),
        ("x > 2.5d", "E105", 5, None),
        ("x > 1e99999", "E105", 5, None),
        ("x > 1e308k", "E105", 5, None),
        ("x > .5", "E105", 5, None),
        ("x > 5.", "E105", 5, None),
        ("x $ 1", "E104", 3, None),
        ("x > é", "E104", 5, None),
        ('"a\\n"', "E104", 3, None),
    ],
)
def test_lex_errors_codes_and_columns(text: str, code: str, col: int, hint: str | None) -> None:
    with pytest.raises(RuleError) as info:
        L.tokenize(text)
    err = info.value
    assert (err.code, err.span.line, err.span.col) == (code, 1, col)
    if hint is not None:
        assert err.hint == hint


def test_lex_comments_and_hash_in_string() -> None:
    toks = L.tokenize('x # comment "y"\n"a#b"  # z')
    assert [t.text for t in toks] == ["x", '"a#b"']


def test_lex_logical_lines_brackets_and_column_one_reset() -> None:
    src = "entry: sma(close,\n   20) > 1\nexit: (gain\nsize: 1\n  x"
    res = L.lex(src)
    assert [[t.text for t in ln.tokens] for ln in res.lines] == [
        ["entry", ":", "sma", "(", "close", ",", "20", ")", ">", "1"],
        ["exit", ":", "(", "gain"],  # unclosed '(' does not swallow the next section
        ["size", ":", "1"],
        ["x"],
    ]
    assert [ln.indent for ln in res.lines] == [1, 1, 1, 3]
    assert res.diagnostics == []


def test_lex_free_text_sections() -> None:
    src = 'name: event-8k_v2  # c\nversion: 1.0-beta (x!) # tail\ndescription: "quoted # kept"\n'
    toks = L.tokenize(src)
    assert [(t.kind, t.value) for t in toks if t.kind in ("TEXT", "STR")] == [
        ("TEXT", "event-8k_v2"),
        ("TEXT", "1.0-beta (x!)"),
        ("STR", "quoted # kept"),
    ]
    text_tok = toks[2]
    assert text_tok.span == Span(1, 7, 1, 18)


def test_lex_crlf_bom_and_bytes() -> None:
    assert [t.text for t in L.tokenize(b"\xef\xbb\xbfx\r\ny")] == ["x", "y"]
    assert L.tokenize(b"x\r\ny")[1].span == Span(2, 1, 2, 2)


def test_lex_invalid_utf8_reports_position() -> None:
    res = L.lex(b"name: r\nentry: x \xff\n")
    assert [(d.code, d.span.line, d.span.col) for d in res.diagnostics] == [("E104", 2, 10)]
    with pytest.raises(RuleError):
        L.tokenize(b"\x80")


def test_lex_collects_one_error_per_line_and_continues() -> None:
    res = L.lex("a\t1 $\nb ~\nc")
    assert [(d.code, d.span.line) for d in res.diagnostics] == [("E101", 1), ("E104", 2)]
    assert [t.text for t in res.tokens if t.kind != "ERROR"] == ["a", "b", "c"]


# ---------------------------------------------------------------------------- T-PAR-1


def B(op: str, left: A.Expr, right: A.Expr) -> A.Binary:
    return A.Binary(op, left, right)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a - b - c", B("-", B("-", I("a"), I("b")), I("c"))),
        ("a / b * c", B("*", B("/", I("a"), I("b")), I("c"))),
        ("a + b * c", B("+", I("a"), B("*", I("b"), I("c")))),
        ("(a + b) * c", B("*", B("+", I("a"), I("b")), I("c"))),
        ("-a * b", B("*", A.Unary("-", I("a")), I("b"))),
        ("- -a", A.Unary("-", A.Unary("-", I("a")))),
        ("-x[1]", A.Unary("-", A.Lag(I("x"), N(1.0)))),
        ("not a and b", A.And(A.Not(I("a")), I("b"))),
        ("a or b and c", A.Or(I("a"), A.And(I("b"), I("c")))),
        ("a or b or c", A.Or(A.Or(I("a"), I("b")), I("c"))),
        ("not not a", A.Not(A.Not(I("a")))),
        ("not a < b", A.Not(A.Compare("<", I("a"), I("b")))),
        ("a + 1 >= b * 2", A.Compare(">=", B("+", I("a"), N(1.0)), B("*", I("b"), N(2.0)))),
        (
            "a == b and c != d",
            A.And(A.Compare("==", I("a"), I("b")), A.Compare("!=", I("c"), I("d"))),
        ),
        ("close[-1]", A.Lag(I("close"), A.Unary("-", N(1.0)))),
        ("lowest(low, 20)[1]", A.Lag(A.Call("lowest", (I("low"), N(20.0))), N(1.0))),
        ("x[n]", A.Lag(I("x"), I("n"))),
        ("true or false", A.Or(A.Bool(True), A.Bool(False))),
        (
            'of("SPY", close > sma(200))',
            A.Call("of", (A.String("SPY"), A.Compare(">", I("close"), A.Call("sma", (N(200.0),))))),
        ),
        (
            "days_since(c, max=252)",
            A.Call("days_since", (I("c"),), (A.KwArg("max", N(252.0)),)),
        ),
        ("f()", A.Call("f")),
        ("[1, 2]", A.Call(P.LIST_CALL, (N(1.0), N(2.0)))),
    ],
)
def test_precedence_and_associativity(text: str, expected: A.Expr) -> None:
    assert A.ast_equal(parse_expr(text), expected)


def test_expression_spans() -> None:
    e = parse_expr("close < sma(20) * 0.95")
    assert isinstance(e, A.Compare)
    assert e.span == Span(1, 1, 1, 23)
    assert e.right.span == Span(1, 9, 1, 23)
    assert isinstance(e.right, A.Binary) and e.right.left.span == Span(1, 9, 1, 16)


def test_chained_comparison_is_e203_with_hint() -> None:
    with pytest.raises(RuleErrors) as info:
        parse_expr("a < b < c")
    (d,) = info.value.diagnostics
    assert d.code == "E203" and (d.span.col, d.span.end_col) == (1, 10)
    assert d.hint == "write 'a < b and b < c'"


@pytest.mark.parametrize(
    ("text", "code", "col"),
    [
        ("close = 5", "E201", 7),
        ("(close = 5)", "E201", 8),
        ('items=["a"]', "E201", 6),
        ("sma(n=20, close)", "E204", 11),
        ("a +", "E204", 4),
        ("(a", "E204", 3),
        ("f(a b)", "E204", 5),
        ("x[1][2]", "E204", 5),
        ("asc > 1", "E204", 1),
        ("a in b", "E204", 3),
        ("in", "E305", 1),
        ("[a=1]", "E204", 1),
        (")", "E204", 1),
    ],
)
def test_expression_syntax_errors(text: str, code: str, col: int) -> None:
    with pytest.raises(RuleErrors) as info:
        parse_expr(text)
    d = info.value.diagnostics[0]
    assert (d.code, d.span.col) == (code, col)


def test_keyword_arguments_follow_positional() -> None:
    e = parse_expr('filed("8-K", within=2d, items=["2.02"])')
    assert isinstance(e, A.Call)
    assert [k.name for k in e.kwargs] == ["within", "items"]
    assert e.kwargs[0].value == N(2.0, "sessions", "d")
    assert e.kwargs[1].value == A.Call(P.LIST_CALL, (A.String("2.02"),))


# ---------------------------------------------------------------------------- T-PAR-2


def test_all_examples_parse() -> None:
    for name, src in {**EXAMPLES, "short": SHORT}.items():
        rule = parse(src)
        assert isinstance(rule, A.Rule), name


def test_sma_dip_ast() -> None:
    rule = parse(SMA_DIP)
    assert rule.name == "sma_dip"
    assert rule.params is not None
    assert [d.name for d in rule.params.decls] == ["dip", "tp", "sl"]
    sl = rule.params.decls[2]
    assert (sl.default, sl.lo, sl.hi, sl.step) == (
        N(0.03, "fraction"),
        N(0.02, "fraction"),
        N(0.05, "fraction"),
        N(0.005, "fraction"),
    )
    assert rule.universe == A.Universe(
        where=A.And(
            A.Compare(">", I("price"), N(5.0)),
            A.Compare(">", A.Call("avg_dollar_volume", (N(20.0),)), N(1e7)),
        )
    )
    sma20 = A.Call("sma", (N(20.0),))
    assert rule.entry == A.Entry(
        A.Compare("<", I("close"), B("*", sma20, I("dip"))),
        A.Rank(B("/", I("close"), sma20), "asc"),
    )
    assert rule.exit == A.Exit(stop=I("sl"), target=I("tp"), max_hold=N(5.0, "sessions"))
    assert rule.size == A.Size("fixed", N(0.1, "fraction"))
    assert rule.portfolio == A.Portfolio(max_positions=N(10.0))
    assert rule.direction is None and rule.version is None


def test_momentum_keyed_forms() -> None:
    rule = parse(MOMENTUM)
    assert rule.entry.rank == A.Rank(
        B("-", A.Call("return", (I("lookback"),)), A.Call("return", (I("skip"),))), "desc", I("n")
    )
    assert rule.exit == A.Exit(stop=N(0.15, "fraction"))
    assert rule.size == A.Size("equal")
    assert rule.portfolio == A.Portfolio(
        max_positions=I("n"), rebalance="monthly", hold_rank=N(40.0)
    )


def test_rsi2_keyed_exit_when_is_not_desugared() -> None:
    rule = parse(RSI2)
    assert rule.exit == A.Exit(
        stop=B("*", N(2.0), A.Call("atr", (N(14.0),))),
        max_hold=I("hold"),
        when=A.Compare(">", I("close"), A.Call("sma", (N(5.0),))),
    )
    assert rule.size == A.Size("risk", N(0.01, "fraction"))
    src = with_section("").replace("exit: held >= 5d", "exit:\n  when: gain > 6%")
    assert parse(src).exit == A.Exit(when=A.Compare(">", I("gain"), N(0.06, "fraction")))


def test_gap_negative_param_values() -> None:
    rule = parse(GAP)
    assert rule.params is not None
    (g,) = rule.params.decls
    assert (g.default, g.lo, g.hi, g.step) == (
        N(-0.04, "fraction"),
        N(-0.08, "fraction"),
        N(-0.02, "fraction"),
        N(0.01, "fraction"),
    )
    assert g.default.span == Span(4, 7, 4, 10)


def test_bare_and_keyed_universe_and_entry_are_equal() -> None:
    bare = parse(MINIMAL + "universe: price > 5\n")
    keyed = parse(MINIMAL + "universe:\n  where: price > 5\n")
    assert A.ast_equal(bare, keyed)
    bare_e = parse(MINIMAL.replace("entry: close > 5", "entry: close > 5\n  rank by x desc top 3"))
    keyed_e = parse(
        MINIMAL.replace("entry: close > 5", "entry:\n  when: close > 5\n  rank: x desc top 3")
    )
    assert A.ast_equal(bare_e, keyed_e)
    assert bare_e.entry.rank == A.Rank(I("x"), "desc", N(3.0))


def test_inline_block_and_continuation_lines() -> None:
    a = parse(MINIMAL.replace("entry: close > 5", "entry: close > 5 and\n    volume > 1M"))
    b = parse(MINIMAL.replace("entry: close > 5", "entry:\n  close > 5\n  and volume > 1M"))
    c = parse(MINIMAL.replace("entry: close > 5", "entry: (close > 5\n and volume\n > 1M)"))
    d = parse(
        MINIMAL.replace("entry: close > 5", "entry:\n  when: close > 5\n      and volume > 1M")
    )
    for r in (b, c, d):
        assert A.ast_equal(a, r)
    params = parse(MINIMAL + "params: n = 20\n  m = 5d range 3d..9d\n    step 1d\n")
    assert params.params is not None
    assert params.params.decls[1] == A.ParamDecl(
        "m", N(5.0, "sessions"), N(3.0, "sessions"), N(9.0, "sessions"), N(1.0, "sessions")
    )


def test_section_order_and_comments_do_not_matter() -> None:
    shuffled = """\
portfolio:   # comment
  max_positions: 10
size: 10% of equity
exit: gain > tp or loss > sl or held >= 5d
# a comment line in column 1
entry: close < sma(20) * dip
  rank by close / sma(20) asc   # trailing
universe: price > 5 and avg_dollar_volume(20) > 10M
params:
  sl  = 3%   range 2%..5% step 0.5%
  dip = 0.95 range 0.90..0.98 step 0.01
  tp  = 6%   range 4%..10% step 1%
name: sma_dip
"""
    a, b = parse(SMA_DIP), parse(shuffled)
    assert a.params is not None and b.params is not None
    assert {d.name: d for d in a.params.decls} == {d.name: d for d in b.params.decls}
    assert A.ast_equal(a.entry, b.entry) and A.ast_equal(a.exit, b.exit)
    assert A.ast_equal(a.universe, b.universe) and A.ast_equal(a.portfolio, b.portfolio)


@pytest.mark.parametrize(
    ("exit_text", "expected"),
    [
        ("gain > 6% or loss > 3% or held >= 5d", A.Exit(
            stop=N(0.03, "fraction"), target=N(0.06, "fraction"), max_hold=N(5.0, "sessions"))),
        ("held > 5d", A.Exit(max_hold=N(6.0, "sessions", "d"))),
        ("held > 5", A.Exit(max_hold=N(6.0))),
        ("gain >= 6% or drawdown > 10%", A.Exit(
            target=N(0.06, "fraction"), trailing=N(0.1, "fraction"))),
        ("held > hold", A.Exit(max_hold=B("+", I("hold"), N(1.0)))),
        ("loss > 2 * sl", A.Exit(stop=B("*", N(2.0), I("sl")))),
        ("loss > -(-sl)", A.Exit(stop=A.Unary("-", A.Unary("-", I("sl"))))),
        (
            "x or gain > 6% or (held >= 3d and gain < 0) or y",
            A.Exit(
                target=N(0.06, "fraction"),
                when=A.Or(
                    A.Or(
                        I("x"),
                        A.And(
                            A.Compare(">=", I("held"), N(3.0, "sessions")),
                            A.Compare("<", I("gain"), N(0.0)),
                        ),
                    ),
                    I("y"),
                ),
            ),
        ),
        # not sugar: wrong op, non-constant, unknown name, reversed operands
        ("gain < 6%", A.Exit(when=A.Compare("<", I("gain"), N(0.06, "fraction")))),
        ("gain > sma(5)", A.Exit(when=A.Compare(">", I("gain"), A.Call("sma", (N(5.0),))))),
        ("gain > zz", A.Exit(when=A.Compare(">", I("gain"), I("zz")))),
        ("6% < gain", A.Exit(when=A.Compare("<", N(0.06, "fraction"), I("gain")))),
        ("held == 5d", A.Exit(when=A.Compare("==", I("held"), N(5.0, "sessions")))),
    ],
)  # fmt: skip
def test_exit_sugar_mapping(exit_text: str, expected: A.Exit) -> None:
    src = MINIMAL.replace("exit: held >= 5d", f"exit: {exit_text}")
    src += "params:\n  hold = 5d\n  sl = 3%\n"
    assert parse(src).exit == expected


def test_exit_sugar_duplicate_is_e306() -> None:
    src = MINIMAL.replace("exit: held >= 5d", "exit: gain > 6% or loss > 1% or gain > 8%")
    (d,) = one_error(src).diagnostics
    assert (d.code, d.span.line, d.span.col, d.span.end_col) == ("E306", 3, 33, 42)
    keyed = MINIMAL.replace("exit: held >= 5d", "exit:\n  stop: 3%\n  stop: 4%")
    assert codes(keyed) == ["E306"]


def test_map_exit_sugar_is_reusable() -> None:
    exit_node, diags = P.map_exit_sugar(parse_expr("held > n or x"), frozenset({"n"}))
    assert diags == []
    assert exit_node == A.Exit(max_hold=B("+", I("n"), N(1.0)), when=I("x"))


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ("10% of equity", A.Size("fixed", N(0.1, "fraction"))),
        ("equal weight", A.Size("equal")),
        ("risk 1% of equity", A.Size("risk", N(0.01, "fraction"))),
        (
            "target_vol 15% using volatility(60)",
            A.Size("target_vol", N(0.15, "fraction"), A.Call("volatility", (N(60.0),))),
        ),
        ("w * 2 of equity", A.Size("fixed", B("*", I("w"), N(2.0)))),
    ],
)
def test_size_forms(size: str, expected: A.Size) -> None:
    assert parse(MINIMAL.replace("size: 10% of equity", f"size: {size}")).size == expected


def test_universe_keys_and_portfolio_keys() -> None:
    src = MINIMAL + (
        'universe:\n  types: CS, ETF\n  tickers: SPY, "BRK.B"\n  include_uncertain: yes\n'
        "portfolio:\n  max_position: 20%\n  rebalance: weekly\n  hold_rank: 40\n"
        "  max_new_per_day: 3\n  max_gross: 100%\n  benchmark: QQQ\n"
        "direction: short\nversion: 1.2 beta\ndescription: buys dips, sells rips\n"
    )
    rule = parse(src)
    assert rule.universe == A.Universe(types=("CS", "ETF"), tickers=("SPY", "BRK.B"),
                                       include_uncertain=True)  # fmt: skip
    assert rule.portfolio == A.Portfolio(
        max_position=N(0.2, "fraction"),
        rebalance="weekly",
        hold_rank=N(40.0),
        max_new_per_day=N(3.0),
        max_gross=N(1.0, "fraction"),
        benchmark="QQQ",
    )
    assert (rule.direction, rule.version, rule.description) == (
        "short",
        "1.2 beta",
        "buys dips, sells rips",
    )


@pytest.mark.parametrize(
    ("extra", "code", "line", "col"),
    [
        ("entry: close > 6\n", "E206", 5, 1),
        ("entry_short:\n  rank: x asc\n", "E205", 5, 1),
        ("entyr: x\n", "E202", 5, 1),
        (
            "portfolio:\n  sector_key: sic4\n",
            "E309",
            6,
            15,
        ),  # overlay grammar: max_per_sector un-reserved
        ("portfolio:\n  max_postions: 2\n", "E202", 6, 3),
        ("portfolio:\n  rebalance: yearly\n", "E309", 6, 14),
        ("portfolio:\n  max_positions: 2\n  max_positions: 3\n", "E206", 7, 3),
        ("portfolio: 3\n", "E204", 5, 12),
        ("universe:\n  where: x\n  include_uncertain: maybe\n", "E309", 7, 22),
        ("direction: sideways\n", "E309", 5, 12),
        ("params:\n  n = 20 range 10..30\n", "E204", 6, 22),
        ("params:\n  n = 2 * 10\n", "E204", 6, 9),
        ("params:\n  step = 1\n", "E204", 6, 3),
        ("  stray\n", "E204", 5, 3),
        ("not a header\n", "E204", 5, 1),
    ],
)
def test_structure_errors(extra: str, code: str, line: int, col: int) -> None:
    diags = parse_partial(MINIMAL + extra).diagnostics
    assert [(d.code, d.span.line, d.span.col) for d in diags] == [(code, line, col)]


def test_unknown_key_and_section_suggestions() -> None:
    (d,) = parse_partial(MINIMAL + "portfolio:\n  max_postions: 2\n").diagnostics
    assert d.hint == "did you mean 'max_positions'?"
    (d,) = parse_partial(MINIMAL + "universes: x\n").diagnostics
    assert d.hint == "did you mean 'universe'?"


def test_missing_sections_and_entry_when() -> None:
    assert codes("") == ["E205"] * 4
    assert sorted(codes("name: r\nsize: 10% of equity\n")) == ["E205", "E205"]
    src = MINIMAL.replace("entry: close > 5", "entry:\n  rank: x asc")
    assert codes(src) == ["E205"]


def test_name_validation() -> None:
    assert parse(MINIMAL.replace("name: r", "name: event-8k_v2")).name == "event-8k_v2"
    for bad in ("name: Big", "name: a b", "name: " + "a" * 65, "name:"):
        assert codes(MINIMAL.replace("name: r", bad))[0] in ("E309", "E204"), bad


def test_bare_section_with_key_line_hints_syntax_error() -> None:
    src = MINIMAL.replace("exit: held >= 5d", "exit: held >= 5d\n  stop: 3%")
    assert codes(src) == ["E204"]


# ---------------------------------------------------------------------------- T-PAR-3


THREE_ERRORS = """\
name: x
universe: price > 5 and adv(20) >
entry: close < smaa(20) * 0.95 = 1
exit: held >= 5d
size: 10m of equity
"""


def test_recovery_reports_three_independent_errors() -> None:
    res = parse_partial(THREE_ERRORS)
    assert res.rule is None or not res.ok
    got = [(d.code, d.span.line, d.span.col) for d in res.diagnostics]
    assert got == [("E204", 2, 34), ("E201", 3, 32), ("E102", 5, 9)]


def test_recovery_continues_within_keyed_block_and_params() -> None:
    src = MINIMAL + "params:\n  a = $\n  b = 1\n  c = 1 range 0..2\n"
    src += "portfolio:\n  max_positions: )\n  max_gross: 1 +\n  hold_rank: 3\n"
    res = parse_partial(src)
    assert [(d.code, d.span.line) for d in res.diagnostics] == [
        ("E104", 6),  # 'a = $'; 'b = 1' still parses
        ("E204", 8),  # range without step
        ("E204", 10),
        ("E204", 11),
    ]
    assert res.rule is not None and res.rule.params is not None
    assert [d.name for d in res.rule.params.decls] == ["b"]
    assert res.rule.portfolio == A.Portfolio(hold_rank=N(3.0))


def test_golden_rendering_of_recovered_errors() -> None:
    res = parse_partial(THREE_ERRORS)
    assert render(THREE_ERRORS, "rules/x.trdl", res.diagnostics) == (
        "rules/x.trdl:2:34: error[E204]: syntax error: expected an expression, got end of line\n"
        "  2 | universe: price > 5 and adv(20) >\n"
        "    |                                  ^\n"
        "\n"
        "rules/x.trdl:3:32: error[E201]: '=' is assignment; use '==' for equality\n"
        "  3 | entry: close < smaa(20) * 0.95 = 1\n"
        "    |                                ^\n"
        "\n"
        "rules/x.trdl:5:9: error[E102]: unknown unit 'm'\n"
        "  5 | size: 10m of equity\n"
        "    |         ^\n"
        "  hint: did you mean 'M' = million?\n"
    )


def test_diagnostics_capped_at_20() -> None:
    src = "".join(f"bad{i}: 1\n" for i in range(40))
    diags = parse_partial(src).diagnostics
    assert len(diags) == P.MAX_DIAGNOSTICS
    assert diags == sorted(diags, key=lambda d: (d.span.line, d.span.col))


def test_parse_raises_rule_errors_only_on_error() -> None:
    err = one_error(THREE_ERRORS)
    assert [d.code for d in err.diagnostics] == ["E204", "E201", "E102"]
    assert parse_partial(SMA_DIP).ok


# ---------------------------------------------------------------------------- robustness / P-1


@pytest.mark.parametrize(
    "expr",
    [
        "(" * 5000 + "x" + ")" * 5000,
        "-" * 5000 + "x",
        "not " * 5000 + "x",
        "f(" * 3000 + "x" + ")" * 3000,
        "[" * 3000,
        " + ".join(["x"] * 5000),
        " or ".join(["x > 1"] * 3000),
        "x" + "[1]" * 1000,
    ],
)
def test_pathological_nesting_is_a_rule_error(expr: str) -> None:
    src = MINIMAL.replace("entry: close > 5", f"entry: {expr}")
    with pytest.raises(RuleErrors):
        parse(src)
    with pytest.raises(RuleErrors):
        parse_expr(expr)


def test_moderate_nesting_is_fine() -> None:
    expr = "(" * 30 + "x" + ")" * 30 + " + " + " + ".join(["y"] * 150)
    assert isinstance(parse_expr(expr), A.Binary)


_FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "getattr", "setattr", "globals",
                    "locals", "vars", "open", "input", "breakpoint"}  # fmt: skip
_ALLOWED_IMPORTS = {"__future__", "decimal", "math", "dataclasses", "typing", "collections.abc",
                    "trdl.dsl", "trdl.dsl.ast", "trdl.dsl.errors", "trdl.dsl.lexer"}  # fmt: skip


@pytest.mark.parametrize("module", [L, P])
def test_source_never_reaches_python_evaluation(module: object) -> None:
    """P-1: no eval/exec/literal_eval/lark/importlib in the lexer/parser (static AST scan)."""
    src = Path(module.__file__).read_text()  # type: ignore[attr-defined]
    tree = pyast.parse(src)
    for node in pyast.walk(tree):
        if isinstance(node, pyast.Call) and isinstance(node.func, pyast.Name):
            assert node.func.id not in _FORBIDDEN_CALLS, node.func.id
        if isinstance(node, pyast.Attribute):
            assert node.attr not in {"literal_eval", "system", "popen", "import_module"}
        if isinstance(node, pyast.Import):
            assert all(a.name in _ALLOWED_IMPORTS for a in node.names)
        if isinstance(node, pyast.ImportFrom):
            assert node.module in _ALLOWED_IMPORTS, node.module


MALICIOUS = [
    '__import__("os").system("touch PWNED")',
    'eval("1")',
    'exec("import os")',
    "().__class__.__bases__[0].__subclasses__()",
    "lambda: 0",
    'open("/etc/passwd").read()',
    "x if y else z",
    "{{7*7}}",
    "${jndi:ldap://x}",
    "`id`",
    "a; b",
]


@pytest.mark.parametrize("payload", MALICIOUS)
def test_code_like_payloads_are_inert(payload: str, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    for src in (
        MINIMAL.replace("entry: close > 5", f"entry: {payload}"),
        MINIMAL.replace("name: r", f"name: {payload}"),
        MINIMAL + f"description: {payload}\n",
    ):
        res = _guarded_parse(src)
        if res.rule is not None and res.ok:
            # accepted only as inert data (a free-text description, or a call AST node)
            assert all(A.is_node(n) for n in A.walk(res.rule))
    assert list(tmp_path.iterdir()) == []


def _guarded_parse(src: str | bytes) -> P.ParseResult:
    """parse_partial with Python's dynamic-code entry points booby-trapped."""

    def trap(*_a: object, **_k: object) -> None:
        raise AssertionError("parser reached a Python code-execution entry point")

    saved = {n: getattr(builtins, n) for n in ("eval", "exec", "compile", "__import__")}
    try:
        for n in saved:
            setattr(builtins, n, trap)
        return parse_partial(src)
    finally:
        for n, f in saved.items():
            setattr(builtins, n, f)


def _check_only_dsl_errors(src: str | bytes) -> None:
    res = _guarded_parse(src)  # never raises
    assert len(res.diagnostics) <= P.MAX_DIAGNOSTICS
    for d in res.diagnostics:
        assert d.span.line >= 1 and d.span.col >= 1
    try:
        parse(src)
    except RuleErrors as exc:
        assert exc.diagnostics
    with contextlib.suppress(RuleError):
        L.tokenize(src)


FUZZ = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@FUZZ
@given(st.binary(max_size=400))
def test_fuzz_arbitrary_bytes(data: bytes) -> None:
    _check_only_dsl_errors(data)


@FUZZ
@given(st.text(max_size=300))
def test_fuzz_arbitrary_text(text: str) -> None:
    _check_only_dsl_errors(text)


_FRAGMENTS = [
    "name:", "entry:", "exit:", "size:", "universe:", "params:", "portfolio:", "version:",
    "description:", "direction:", "entry_short:", "when:", "rank:", "stop:", "max_hold:",
    "rank by", "asc", "desc", "top", "of", "equity", "equal", "weight", "risk", "target_vol",
    "using", "range", "step", "..", "and", "or", "not", "in", "true", "false", "close", "gain",
    "held", "loss", "sma(", "of(", ")", "(", "[", "]", ",", "=", "==", "<", ">=", "+", "-", "*",
    "/", "5%", "10M", "3d", "25bp", "1.5", "0", "1e3", "10m", '"SPY"', '"x', "#c", "\t", "\n",
    "\n  ", "\n    ", "\r\n", ":", "x", "n", "$", "é", "\x00", "\\",
]  # fmt: skip


@FUZZ
@given(st.lists(st.sampled_from(_FRAGMENTS), max_size=80), st.randoms(use_true_random=False))
def test_fuzz_token_soup(frags: list[str], rnd: random.Random) -> None:
    src = "".join(f + rnd.choice(["", " ", " ", "\n"]) for f in frags)
    _check_only_dsl_errors(src)


@FUZZ
@given(
    st.sampled_from(sorted(EXAMPLES)),
    st.lists(st.tuples(st.integers(0, 2000), st.sampled_from(_FRAGMENTS + ["", ""])), max_size=6),
)
def test_fuzz_mutated_examples(which: str, edits: list[tuple[int, str]]) -> None:
    src = EXAMPLES[which]
    for pos, frag in edits:
        pos %= len(src) + 1
        src = src[:pos] + frag + src[pos + (1 if not frag else 0) :]
    _check_only_dsl_errors(src)
