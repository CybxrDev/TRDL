"""AST nodes, structural equality, diagnostics rendering, suggestions, code catalogue."""

from __future__ import annotations

import dataclasses
import re

import pytest

from trdl.dsl import ast as A
from trdl.dsl import errors as E
from trdl.dsl.errors import NO_SPAN, Diagnostic, RuleError, RuleErrors, Span

S1 = Span(1, 1, 1, 5)
S2 = Span(7, 3, 9, 2)


def _rule(span_a: Span, span_b: Span, unit: str | None = None) -> A.Rule:
    """The M1 sma_dip rule, built twice with different spans to test span-blind equality."""
    sma = A.Call(
        "sma",
        (A.Ident("close", span=span_a), A.Number(20.0, span=span_b)),
        (),
        span=span_a,
    )
    when = A.Compare(
        "<",
        A.Ident("close", span=span_a),
        A.Binary("*", sma, A.Ident("dip", span=span_b), span=span_a),
        span=span_b,
    )
    return A.Rule(
        name="sma-dip",
        entry=A.Entry(when, A.Rank(A.Binary("/", A.Ident("close"), sma), "asc"), span=span_a),
        exit=A.Exit(
            stop=A.Number(0.03, "fraction", unit, span=span_a),
            target=A.Number(0.06, "fraction", unit, span=span_b),
            max_hold=A.Number(5.0, "sessions", "d"),
            span=span_b,
        ),
        size=A.Size("fixed", A.Number(0.1, "fraction", "%"), span=span_a),
        params=A.Params(
            (
                A.ParamDecl(
                    "dip",
                    A.Number(0.95),
                    A.Number(0.9),
                    A.Number(0.98),
                    A.Number(0.01),
                    span=span_a,
                ),
            )
        ),
        universe=A.Universe(where=A.Compare(">", A.Ident("close"), A.Number(5.0)), span=span_b),
        portfolio=A.Portfolio(max_positions=A.Number(10.0), rebalance="daily", span=span_a),
        span=span_b,
    )


# ---------------------------------------------------------------------------- AST


ALL_NODE_TYPES = [
    A.Number, A.String, A.Bool, A.Ident, A.KwArg, A.Call, A.Lag, A.Unary, A.Binary,
    A.Compare, A.Not, A.And, A.Or, A.ParamDecl, A.Params, A.Universe, A.Rank, A.Entry,
    A.Exit, A.Size, A.Portfolio, A.Rule,
]  # fmt: skip


@pytest.mark.parametrize("cls", ALL_NODE_TYPES, ids=lambda c: c.__name__)
def test_every_node_frozen_with_keyword_only_span(cls: type) -> None:
    params = cls.__dataclass_params__
    assert params.frozen
    span_field = {f.name: f for f in dataclasses.fields(cls)}["span"]
    assert span_field.kw_only and not span_field.compare
    assert span_field.default == NO_SPAN


def test_nodes_are_immutable() -> None:
    n = A.Ident("close", span=S1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        n.name = "open"  # type: ignore[misc]


def test_ast_equal_ignores_spans_whole_rule() -> None:
    a, b = _rule(S1, S2), _rule(S2, S1)
    assert ast_equal_and_hash(a, b)


def ast_equal_and_hash(a: A.Rule, b: A.Rule) -> bool:
    return A.ast_equal(a, b) and hash(a) == hash(b)


def test_ast_equal_ignores_unit_spelling_but_not_dim_hint() -> None:
    assert A.ast_equal(A.Number(1e7, unit="M"), A.Number(1e7))
    assert A.ast_equal(_rule(S1, S1, unit="%"), _rule(S1, S1, unit=None))
    assert not A.ast_equal(A.Number(0.05, "fraction"), A.Number(0.05))
    assert not A.ast_equal(A.Number(5.0, "sessions"), A.Number(5.0))


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (A.Ident("close"), A.Ident("open")),
        (A.Number(1.0), A.Number(2.0)),
        (A.Binary("-", A.Ident("a"), A.Ident("b")), A.Binary("-", A.Ident("b"), A.Ident("a"))),
        (A.Binary("+", A.Ident("a"), A.Ident("b")), A.Binary("-", A.Ident("a"), A.Ident("b"))),
        (A.And(A.Bool(True), A.Bool(False)), A.Or(A.Bool(True), A.Bool(False))),
        (A.Call("sma", (A.Number(20.0),)), A.Call("sma", (), (A.KwArg("n", A.Number(20.0)),))),
        (A.Lag(A.Ident("close"), A.Number(1.0)), A.Lag(A.Ident("close"), A.Number(2.0))),
        (A.String("SPY"), A.Ident("SPY")),
        (A.Rank(A.Ident("x"), "asc"), A.Rank(A.Ident("x"), "desc")),
    ],
)
def test_ast_equal_detects_structural_differences(a: object, b: object) -> None:
    assert not A.ast_equal(a, b)


def test_ast_equal_requires_same_type() -> None:
    # Same field values, different node kinds.
    assert not A.ast_equal(A.And(A.Bool(True), A.Bool(True)), A.Or(A.Bool(True), A.Bool(True)))
    assert not A.ast_equal(A.Not(A.Bool(True)), A.Unary("-", A.Bool(True)))


def test_walk_visits_every_node_preorder() -> None:
    expr = A.Or(
        A.Compare(">", A.Lag(A.Ident("close"), A.Number(1.0)), A.Ident("open")),
        A.Not(A.Call("any", (A.Ident("c"),), (A.KwArg("max", A.Number(3.0)),))),
    )
    kinds = [type(n).__name__ for n in A.walk(expr)]
    assert kinds == [
        "Or", "Compare", "Lag", "Ident", "Number", "Ident", "Not", "Call", "Ident", "KwArg",
        "Number",
    ]  # fmt: skip


def test_walk_covers_rule_sections() -> None:
    rule = _rule(S1, S2)
    kinds = {type(n).__name__ for n in A.walk(rule)}
    assert {"Rule", "Entry", "Rank", "Exit", "Size", "Params", "ParamDecl", "Universe"} <= kinds
    assert {"Portfolio", "Call", "Compare", "Binary"} <= kinds
    idents = {n.name for n in A.walk(rule) if isinstance(n, A.Ident)}
    assert idents == {"close", "dip"}


# ---------------------------------------------------------------------------- spans


def test_span_point_and_merge() -> None:
    a = Span.point(3, 16, 4)
    assert a == Span(3, 16, 3, 20)
    assert a.merge(Span(3, 22, 3, 24)) == Span(3, 16, 3, 24)
    assert Span(5, 1, 5, 3).merge(a) == Span(3, 16, 5, 3)
    assert NO_SPAN.merge(a) == a and a.merge(NO_SPAN) == a


# ---------------------------------------------------------------------------- catalogue


def test_code_catalogue_complete_and_well_formed() -> None:
    spec_codes = {
        "E101", "E102", "E201", "E202", "E203", "E301", "E302", "E303", "E304", "E305",
        "E306", "E307", "E308", "E401", "E402", "E403", "E501", "E502", "E505",
        "W101", "W102", "W103", "W104", "W105",
    }  # fmt: skip
    assert spec_codes <= set(E.CODES)
    for code, desc in E.CODES.items():
        assert re.fullmatch(r"[EW][1-6]\d\d", code)  # E6xx: ensembles
        assert getattr(E, code) == code  # exported as a constant
        assert desc and "\n" not in desc
    assert E.severity("W101") == "warning" and E.severity("E301") == "error"


def test_spec_messages_in_catalogue() -> None:
    assert E.CODES["E101"] == "tab character; indent with spaces"
    assert E.CODES["E201"] == "'=' is assignment; use '==' for equality"
    assert E.CODES["E307"] == "no exit rule: positions would never close"
    assert E.CODES["E401"].startswith("lag must be a positive integer constant")


def test_diagnostic_rejects_unknown_code() -> None:
    with pytest.raises(ValueError):
        Diagnostic("E999", "nope", S1)


def test_diag_defaults_message() -> None:
    d = E.diag(E.E307, S1)
    assert d.message == E.CODES["E307"] and d.is_error and d.hint is None
    assert E.diag(E.W102, S1).severity == "warning"


def test_rule_error_carries_fields() -> None:
    err = RuleError("E102", "unknown unit 'm'", Span.point(2, 5, 3), "did you mean 'M'?")
    assert (err.code, err.message, err.hint) == ("E102", "unknown unit 'm'", "did you mean 'M'?")
    assert err.span == Span(2, 5, 2, 8)
    assert err.diagnostic == Diagnostic("E102", "unknown unit 'm'", err.span, "did you mean 'M'?")
    with pytest.raises(RuleError, match="E102"):
        raise err


def test_rule_errors_sorted_by_position() -> None:
    ds = [
        E.diag("W101", NO_SPAN),
        E.diag("E304", Span.point(5, 2)),
        E.diag("E301", Span.point(2, 9)),
        E.diag("E203", Span.point(2, 3)),
    ]
    errs = RuleErrors(ds)
    assert [d.code for d in errs.diagnostics] == ["E203", "E301", "E304", "W101"]
    assert "4 diagnostic" in str(errs)


# ---------------------------------------------------------------------------- rendering

SRC = "name: x\n\nentry: close < smaa(20) * 0.95\nexit: held >= 5d\n"


def test_render_golden_spec_format() -> None:
    d = Diagnostic("E301", "unknown function 'smaa'", Span.point(3, 16, 4), "did you mean 'sma'?")
    expected = (
        "rules/x.trdl:3:16: error[E301]: unknown function 'smaa'\n"
        "  3 | entry: close < smaa(20) * 0.95\n"
        "    |                ^^^^\n"
        "  hint: did you mean 'sma'?\n"
    )
    assert E.render(SRC, "rules/x.trdl", [d]) == expected


def test_render_multiple_warning_no_hint_and_wide_line_numbers() -> None:
    src = "\n".join(f"l{i}" for i in range(1, 13)) + "\n"
    ds = [
        E.diag("W101", Span.point(12, 1, 3), "unused param 'x'"),
        E.diag("E304", Span(2, 2, 2, 2)),  # zero-width span still gets one caret
    ]
    expected = (
        "<rule>:12:1: warning[W101]: unused param 'x'\n"
        "  12 | l12\n"
        "     | ^^^\n"
        "\n"
        "<rule>:2:2: error[E304]: dimension mismatch\n"
        "  2 | l2\n"
        "    |  ^\n"
    )
    assert E.render(src, None, ds) == expected


def test_render_multiline_span_underlines_to_end_of_first_line() -> None:
    d = E.diag("E203", Span(3, 8, 4, 5))
    out = E.render(SRC, "f", [d])
    line3 = "entry: close < smaa(20) * 0.95"
    assert out.splitlines()[2] == "    |        " + "^" * (len(line3) - 7)


def test_render_unknown_position_has_no_excerpt() -> None:
    out = E.render(SRC, "f", [E.diag("E205", NO_SPAN, "missing required section 'size'")])
    assert out == "f:0:0: error[E205]: missing required section 'size'\n"


def test_render_empty() -> None:
    assert E.render(SRC, "f", []) == ""


# ---------------------------------------------------------------------------- suggest


def test_suggest() -> None:
    names = ["sma", "ema", "stdev", "highest", "lowest", "rsi", "atr", "close"]
    assert E.suggest("smaa", names) == "sma"
    assert E.suggest("hihgest", names) == "highest"
    assert E.suggest("clsoe", names) == "close"
    assert E.suggest("zzzzzz", names) is None
    assert E.suggest("x", []) is None
    assert E.did_you_mean("smaa", names) == "did you mean 'sma'?"
    assert E.did_you_mean("qqqq", names) is None


def test_suggest_deterministic_on_ties() -> None:
    assert E.suggest("ab", ["ac", "ab_", "aa"]) == E.suggest("ab", ["aa", "ab_", "ac"])
