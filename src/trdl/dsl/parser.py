"""Parser for the TRDL rule language: sections (recursive descent) + Pratt-style expressions.

Spec §3, §4.1, P-1. Invariants:
- Nothing here evaluates Python: the parser only inspects `Token`s from `lexer.lex` and builds
  frozen `ast` nodes. Arbitrary input either yields a `Rule` or diagnostics; `parse` raises only
  `RuleErrors` (never ``RecursionError``: nesting and AST depth are bounded).
- Recovery: a section is cut into *units* (one key, one param declaration, the bare body, the
  ``rank by`` clause). An error inside a unit drops that unit and parsing resumes with the next
  unit / the next column-1 line. A unit containing a lexer ``ERROR`` token is dropped silently
  (the lexer already reported it). At most `MAX_DIAGNOSTICS` diagnostics, sorted by position.
- Exit sugar (``exit: gain > 6% or loss > 3% or held >= 5d``) is mapped onto the structured
  `Exit` keys here (`map_exit_sugar`), because the AST has no node for an unmapped sugar term.
  The keyed ``when:`` form is never mapped.
- A list literal ``[a, b]`` (only meaningful as an argument, e.g. ``items=["2.02"]``) is
  represented as ``Call(LIST_CALL, args)``; ``LIST_CALL`` can never be a user identifier.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NoReturn

from trdl.dsl import ast as A
from trdl.dsl.errors import (
    E201,
    E202,
    E203,
    E204,
    E205,
    E206,
    E305,
    E306,
    E309,
    Diagnostic,
    RuleErrors,
    Span,
    diag,
    did_you_mean,
    sort_diagnostics,
)
from trdl.dsl.lexer import KEYWORDS, LogicalLine, Token, lex

MAX_DIAGNOSTICS = 20
MAX_NESTING = 40  # parenthesis / call / unary / not nesting levels
MAX_AST_DEPTH = 200  # depth of any expression tree (bounds downstream recursion)
LIST_CALL = "[]"

SECTIONS = (
    "name", "version", "description", "direction", "params", "universe",
    "entry", "entry_short", "exit", "size", "portfolio",
)  # fmt: skip
REQUIRED_SECTIONS = ("name", "entry", "exit", "size")
RESERVED_SECTIONS: frozenset[str] = frozenset()
UNIVERSE_KEYS = ("types", "tickers", "include_uncertain", "where", "sic_hindsight")
ENTRY_KEYS = ("when", "rank")
EXIT_KEYS = ("stop", "target", "trailing", "max_hold", "when")
PORTFOLIO_KEYS = (
    "max_positions", "max_position", "rebalance", "hold_rank",
    "max_new_per_day", "max_gross", "benchmark",
    # sides-and-weights grammar (G2/G4): contextual key names, printed only when written and
    # non-default
    "max_short_positions", "hold_rank_short", "net_target", "reweight", "reweight_band",
    # overlay grammar (G1/G3/G5/G6); `vol_target` also fills `Portfolio.vol_target_window`
    "max_per_sector", "sector_key", "hedge", "hedge_ratio", "hedge_band", "vol_target",
    "execution", "exit_execution",
)  # fmt: skip
EXECUTIONS = ("next_open", "next_close")
SECTOR_KEYS = ("sic", "sic2", "sic3")
DIRECTIONS = ("long", "short", "long_short")
RESERVED_KEYS: frozenset[str] = frozenset()
SUGAR_KEYS = {"gain": "target", "loss": "stop", "drawdown": "trailing", "held": "max_hold"}

_CMP_OPS = frozenset({"<", "<=", ">", ">=", "==", "!="})
_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_-")
_BOOL_WORDS = {"yes": True, "true": True, "no": False, "false": False}


class _ParseError(Exception):
    def __init__(self, d: Diagnostic) -> None:
        self.diagnostic = d


class _Skip(Exception):
    """Unit dropped without a new diagnostic (it holds a lexer error)."""


def _fail(code: str, span: Span, message: str | None = None, hint: str | None = None) -> NoReturn:
    raise _ParseError(diag(code, span, message, hint))


def _describe(tok: Token) -> str:
    if tok.kind == "EOF":
        return "end of line"
    return f"'{tok.text}'" if tok.text else tok.kind.lower()


# --------------------------------------------------------------------------------------------
# Token stream for one unit


class _Stream:
    def __init__(self, tokens: Sequence[Token], end: Span) -> None:
        if any(t.kind == "ERROR" for t in tokens):
            raise _Skip
        self.toks = list(tokens)
        last = self.toks[-1].span if self.toks else end
        self.eof = Token("EOF", "", Span.point(last.end_line, last.end_col))  # type: ignore[arg-type]
        self.pos = 0

    def peek(self, k: int = 0) -> Token:
        i = self.pos + k
        return self.toks[i] if i < len(self.toks) else self.eof

    def next(self) -> Token:
        tok = self.peek()
        self.pos += 1
        return tok

    def at(self, text: str, k: int = 0) -> bool:
        tok = self.peek(k)
        return tok.kind in ("OP", "IDENT") and tok.text == text

    def accept(self, text: str) -> Token | None:
        return self.next() if self.at(text) else None

    def expect(self, text: str, what: str | None = None) -> Token:
        if self.at(text):
            return self.next()
        self.unexpected(f"expected {what or repr(text)}")

    def at_end(self) -> bool:
        return self.pos >= len(self.toks)

    def expect_end(self) -> None:
        if not self.at_end():
            self.unexpected("expected end of line")

    def unexpected(self, expected: str) -> NoReturn:
        tok = self.peek()
        if tok.kind == "OP" and tok.text == "=":
            _fail(E201, tok.span)
        _fail(E204, tok.span, f"syntax error: {expected}, got {_describe(tok)}")


# --------------------------------------------------------------------------------------------
# Expressions


class _ExprParser:
    """Precedence (low -> high): or, and, not, comparison, + -, * /, unary -, postfix [n]."""

    def __init__(self, stream: _Stream, source_lines: Sequence[str]) -> None:
        self.s = stream
        self.lines = source_lines
        self.nesting = 0
        self.depths: dict[int, tuple[int, A.Expr]] = {}

    # -- bookkeeping
    def _mk(self, node: A.Expr, *kids: A.Expr) -> A.Expr:
        depth = 1 + max((self.depths.get(id(k), (1, k))[0] for k in kids), default=0)
        if depth > MAX_AST_DEPTH:
            _fail(E204, node.span, f"expression too deeply nested (max {MAX_AST_DEPTH} levels)")
        self.depths[id(node)] = (depth, node)
        return node

    def _enter(self, tok: Token) -> None:
        self.nesting += 1
        if self.nesting > MAX_NESTING:
            _fail(E204, tok.span, f"expression too deeply nested (max {MAX_NESTING} levels)")

    def _text(self, span: Span) -> str | None:
        if span.line != span.end_line or not 1 <= span.line <= len(self.lines):
            return None
        return self.lines[span.line - 1][span.col - 1 : span.end_col - 1]

    # -- grammar
    def expr(self) -> A.Expr:
        left = self.and_()
        while self.s.at("or"):
            self.s.next()
            right = self.and_()
            left = self._mk(A.Or(left, right, span=left.span.merge(right.span)), left, right)
        return left

    def and_(self) -> A.Expr:
        left = self.not_()
        while self.s.at("and"):
            self.s.next()
            right = self.not_()
            left = self._mk(A.And(left, right, span=left.span.merge(right.span)), left, right)
        return left

    def not_(self) -> A.Expr:
        if self.s.at("not"):
            tok = self.s.next()
            self._enter(tok)
            operand = self.not_()
            self.nesting -= 1
            return self._mk(A.Not(operand, span=tok.span.merge(operand.span)), operand)
        return self.cmp()

    def cmp(self) -> A.Expr:
        left = self.sum()
        tok = self.s.peek()
        if not (tok.kind == "OP" and tok.text in _CMP_OPS):
            return left
        self.s.next()
        right = self.sum()
        node = A.Compare(tok.text, left, right, span=left.span.merge(right.span))  # type: ignore[arg-type]
        nxt = self.s.peek()
        if nxt.kind == "OP" and nxt.text in _CMP_OPS:
            self.s.next()
            third = self.sum()
            a, b, c = self._text(left.span), self._text(right.span), self._text(third.span)
            hint = (
                f"write '{a} {tok.text} {b} and {b} {nxt.text} {c}'"
                if a and b and c
                else "write 'a < b and b < c'"
            )
            _fail(E203, left.span.merge(third.span), hint=hint)
        return self._mk(node, left, right)

    def sum(self) -> A.Expr:
        left = self.prod()
        while self.s.peek().kind == "OP" and self.s.peek().text in ("+", "-"):
            op = self.s.next().text
            right = self.prod()
            node = A.Binary(op, left, right, span=left.span.merge(right.span))  # type: ignore[arg-type]
            left = self._mk(node, left, right)
        return left

    def prod(self) -> A.Expr:
        left = self.unary()
        while self.s.peek().kind == "OP" and self.s.peek().text in ("*", "/"):
            op = self.s.next().text
            right = self.unary()
            node = A.Binary(op, left, right, span=left.span.merge(right.span))  # type: ignore[arg-type]
            left = self._mk(node, left, right)
        return left

    def unary(self) -> A.Expr:
        tok = self.s.peek()
        if tok.kind == "OP" and tok.text == "-":
            self.s.next()
            self._enter(tok)
            operand = self.unary()
            self.nesting -= 1
            return self._mk(A.Unary("-", operand, span=tok.span.merge(operand.span)), operand)
        return self.postfix()

    def postfix(self) -> A.Expr:
        atom = self.atom()
        if self.s.at("["):
            open_tok = self.s.next()
            self._enter(open_tok)
            n = self.expr()
            close = self.s.expect("]", "']' closing the lag")
            self.nesting -= 1
            atom = self._mk(A.Lag(atom, n, span=atom.span.merge(close.span)), atom, n)
            if self.s.at("["):
                _fail(E204, self.s.peek().span, "syntax error: only one lag x[n] per term")
        return atom

    def atom(self) -> A.Expr:
        tok = self.s.peek()
        if tok.kind == "NUM":
            self.s.next()
            assert isinstance(tok.value, A.Number)
            return tok.value
        if tok.kind == "STR":
            self.s.next()
            return A.String(str(tok.value), span=tok.span)
        if tok.kind == "OP" and tok.text == "(":
            self.s.next()
            self._enter(tok)
            inner = self.expr()
            self.s.expect(")", "')'")
            self.nesting -= 1
            return inner
        if tok.kind == "OP" and tok.text == "[":
            self.s.next()
            self._enter(tok)
            items = self._items("]")
            close = self.s.expect("]", "']'")
            self.nesting -= 1
            args = tuple(a for a in items if not isinstance(a, A.KwArg))
            if len(args) != len(items):
                _fail(E204, tok.span.merge(close.span), "syntax error: '=' inside a list")
            return self._mk(A.Call(LIST_CALL, args, span=tok.span.merge(close.span)), *args)
        if tok.kind == "IDENT":
            name = tok.text
            if name in ("true", "false"):
                self.s.next()
                return A.Bool(name == "true", span=tok.span)
            is_call = self.s.at("(", 1)
            if name in KEYWORDS and not (name == "of" and is_call):
                if name == "in":
                    _fail(E305, tok.span, "'in' is reserved and not yet supported")
                self.s.unexpected("expected an expression")
            self.s.next()
            if not is_call:
                return A.Ident(name, span=tok.span)
            open_tok = self.s.next()
            self._enter(open_tok)
            items = self._items(")")
            close = self.s.expect(")", "')' or ','")
            self.nesting -= 1
            args: list[A.Expr] = []
            kwargs: list[A.KwArg] = []
            for item in items:
                if isinstance(item, A.KwArg):
                    kwargs.append(item)
                elif kwargs:
                    _fail(E204, item.span, "positional argument after keyword argument")
                else:
                    args.append(item)
            node = A.Call(name, tuple(args), tuple(kwargs), span=tok.span.merge(close.span))
            return self._mk(node, *args, *(k.value for k in kwargs))
        self.s.unexpected("expected an expression")

    def _items(self, closer: str) -> list[A.Expr | A.KwArg]:
        items: list[A.Expr | A.KwArg] = []
        if self.s.at(closer):
            return items
        while True:
            tok = self.s.peek()
            # `by` is a keyword (rank by) but also the contextual `by=` keyword argument of
            # the cross-sectional functions; `by =` was never valid elsewhere.
            kw_ok = tok.text not in KEYWORDS or tok.text == "by"
            if tok.kind == "IDENT" and self.s.at("=", 1) and kw_ok:
                self.s.next()
                self.s.next()
                value = self.expr()
                items.append(A.KwArg(tok.text, value, span=tok.span.merge(value.span)))
            else:
                items.append(self.expr())
            if not self.s.accept(","):
                return items


def _expr_unit(stream: _Stream, lines: Sequence[str]) -> A.Expr:
    p = _ExprParser(stream, lines)
    return p.expr()


# --------------------------------------------------------------------------------------------
# Exit sugar


def _is_const(e: A.Expr, params: frozenset[str]) -> bool:
    """Literal, declared param, or +-*/ / unary minus of those (iterative)."""
    stack = [e]
    while stack:
        n = stack.pop()
        if isinstance(n, A.Number):
            continue
        if isinstance(n, A.Ident):
            if n.name not in params:
                return False
        elif isinstance(n, A.Unary):
            stack.append(n.operand)
        elif isinstance(n, A.Binary):
            stack.extend((n.left, n.right))
        else:
            return False
    return True


def _or_terms(e: A.Expr) -> list[A.Expr]:
    out: list[A.Expr] = []
    stack = [e]
    while stack:
        n = stack.pop()
        if isinstance(n, A.Or):
            stack.append(n.right)
            stack.append(n.left)
        else:
            out.append(n)
    return out


def _sugar_term(term: A.Expr, params: frozenset[str]) -> tuple[str, A.Expr] | None:
    if not (isinstance(term, A.Compare) and isinstance(term.left, A.Ident)):
        return None
    key = SUGAR_KEYS.get(term.left.name)
    if key is None or term.op not in (">", ">=") or not _is_const(term.right, params):
        return None
    value = term.right
    if key == "max_hold" and term.op == ">":
        if isinstance(value, A.Number):
            value = dataclasses.replace(value, value=value.value + 1)
        else:
            value = A.Binary("+", value, A.Number(1.0, span=value.span), span=value.span)
    return key, value


def map_exit_sugar(
    expr: A.Expr, params: frozenset[str] = frozenset()
) -> tuple[A.Exit, list[Diagnostic]]:
    """Map a bare ``exit:`` expression onto structured keys (spec §3.3).

    The top-level ``or`` is split; ``gain >|>= c`` -> target, ``loss >|>= c`` -> stop,
    ``drawdown >|>= c`` -> trailing, ``held >= n`` -> max_hold n, ``held > n`` -> max_hold n+1
    (``c``/``n`` a literal, a param in ``params``, or arithmetic of those). Remaining terms are
    OR-ed (left-assoc, source order) into ``when``. A repeated key yields E306.
    """
    slots: dict[str, A.Expr] = {}
    rest: list[A.Expr] = []
    diags: list[Diagnostic] = []
    for term in _or_terms(expr):
        m = _sugar_term(term, params)
        if m is None:
            rest.append(term)
            continue
        key, value = m
        if key in slots:
            word = term.left.name  # type: ignore[attr-defined]
            diags.append(
                diag(E306, term.span, f"duplicate exit key '{key}' (second '{word}' term)")
            )
            continue
        slots[key] = value
    when: A.Expr | None = None
    for term in rest:
        when = term if when is None else A.Or(when, term, span=when.span.merge(term.span))
    return A.Exit(**slots, when=when, span=expr.span), diags  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------
# Sections


@dataclass
class _Section:
    name: Token
    inline: list[Token]
    body: list[LogicalLine]

    @property
    def lines(self) -> list[tuple[Token, ...]]:
        out = [tuple(self.inline)] if self.inline else []
        return out + [ln.tokens for ln in self.body]

    @property
    def end(self) -> Span:
        toks = [t for ln in self.lines for t in ln] or [self.name]
        return toks[-1].span


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Outcome of `parse_partial`: ``rule`` is ``None`` when required parts failed/missing."""

    rule: A.Rule | None
    diagnostics: list[Diagnostic]

    @property
    def ok(self) -> bool:
        return self.rule is not None and not any(d.is_error for d in self.diagnostics)


def _is_key_line(toks: Sequence[Token]) -> bool:
    return (
        len(toks) >= 2 and toks[0].kind == "IDENT" and toks[1].kind == "OP" and toks[1].text == ":"
    )


class _RuleParser:
    def __init__(self, source_lines: list[str]) -> None:
        self.src = source_lines
        self.diags: list[Diagnostic] = []
        self.failed: set[str] = set()  # sections with a dropped unit (suppress E205 cascades)
        self.values: dict[str, object] = {}
        self._handlers: dict[str, Callable[[_Section], None]] = {
            "name": self._sec_name,
            "version": self._sec_version,
            "description": self._sec_description,
            "direction": self._sec_direction,
            "params": self._sec_params,
            "universe": self._sec_universe,
            "entry": self._sec_entry,
            "entry_short": self._sec_entry,
            "exit": self._sec_exit,
            "size": self._sec_size,
            "portfolio": self._sec_portfolio,
        }

    # -- unit runner
    def _unit(self, section: str, fn: Callable[[], object]) -> object | None:
        try:
            return fn()
        except _ParseError as exc:
            self.diags.append(exc.diagnostic)
        except _Skip:
            pass
        self.failed.add(section)
        return None

    def _stream(self, toks: Sequence[Token], end: Span) -> _Stream:
        return _Stream(toks, end)

    def _expr(self, toks: Sequence[Token], end: Span) -> A.Expr:
        s = self._stream(toks, end)
        e = _expr_unit(s, self.src)
        s.expect_end()
        return e

    # -- top level
    def run(self, lines: list[LogicalLine]) -> A.Rule | None:
        sections: list[_Section] = []
        orphan_reported = False
        skipping = False
        for ln in lines:
            if ln.indent == 1:
                skipping = False
                toks = ln.tokens
                if ln.has_error and not _is_key_line(toks):
                    skipping = True
                    continue
                if not _is_key_line(toks):
                    self.diags.append(
                        diag(E204, toks[0].span, "syntax error: expected a section header 'name:'")
                    )
                    skipping = True
                    continue
                sections.append(_Section(toks[0], list(toks[2:]), []))
            elif skipping:
                continue
            elif sections:
                sections[-1].body.append(ln)
            elif not orphan_reported and not ln.has_error:
                orphan_reported = True
                self.diags.append(
                    diag(E204, ln.tokens[0].span, "syntax error: indented line outside a section")
                )
        seen: dict[str, Token] = {}
        for sec in sections:
            name = sec.name.text
            if name in RESERVED_SECTIONS:
                self.diags.append(
                    diag(E305, sec.name.span, f"section '{name}' is not yet supported")
                )
                continue
            if name not in SECTIONS:
                self.diags.append(
                    diag(
                        E202,
                        sec.name.span,
                        f"unknown section '{name}'",
                        did_you_mean(name, SECTIONS),
                    )
                )
                continue
            if name in seen:
                first = seen[name].span
                self.diags.append(
                    diag(
                        E206,
                        sec.name.span,
                        f"duplicate section '{name}' (first at line {first.line})",
                    )
                )
                continue
            seen[name] = sec.name
            self._handlers[name](sec)
        return self._assemble(seen)

    def _assemble(self, seen: dict[str, Token]) -> A.Rule | None:
        for name in REQUIRED_SECTIONS:
            if name not in seen:
                self.diags.append(
                    diag(E205, Span.point(1, 1), f"missing required section '{name}'")
                )
        v = self.values
        bare_exit = v.get("exit_bare")
        if isinstance(bare_exit, A.Expr):
            params = v.get("params")
            names = (
                frozenset(d.name for d in params.decls)
                if isinstance(params, A.Params)
                else frozenset()
            )
            exit_node, sugar_diags = map_exit_sugar(bare_exit, names)
            self.diags.extend(sugar_diags)
            v["exit"] = exit_node
        if not all(
            isinstance(v.get(k), str | A.Entry | A.Exit | A.Size) for k in REQUIRED_SECTIONS
        ):
            return None
        spans: list[Span] = list(v.get("_spans", []))  # type: ignore[call-overload]
        span = spans[0] if spans else Span.point(1, 1)
        for s in spans[1:]:
            span = span.merge(s)
        return A.Rule(
            name=v["name"],  # type: ignore[arg-type]
            entry=v["entry"],  # type: ignore[arg-type]
            exit=v["exit"],  # type: ignore[arg-type]
            size=v["size"],  # type: ignore[arg-type]
            version=v.get("version"),  # type: ignore[arg-type]
            description=v.get("description"),  # type: ignore[arg-type]
            direction=v.get("direction"),  # type: ignore[arg-type]
            params=v.get("params"),  # type: ignore[arg-type]
            universe=v.get("universe"),  # type: ignore[arg-type]
            portfolio=v.get("portfolio"),  # type: ignore[arg-type]
            entry_short=v.get("entry_short"),  # type: ignore[arg-type]
            span=span,
        )

    def _set(self, sec: _Section, value: object) -> None:
        self.values[sec.name.text] = value
        self.values.setdefault("_spans", []).append(sec.name.span.merge(sec.end))  # type: ignore[union-attr]

    def _all_tokens(self, sec: _Section) -> list[Token]:
        return [t for ln in sec.lines for t in ln]

    # -- free-text sections
    def _text_value(self, sec: _Section) -> str:
        toks = self._all_tokens(sec)
        if any(t.kind == "ERROR" for t in toks):
            raise _Skip
        if not toks:
            _fail(E204, sec.name.span, f"syntax error: section '{sec.name.text}' is empty")
        if toks[0].kind == "STR":
            if len(toks) > 1:
                _fail(
                    E204,
                    toks[1].span,
                    f"syntax error: expected end of line, got {_describe(toks[1])}",
                )
            return str(toks[0].value)
        return " ".join(str(t.value) for t in toks)

    def _sec_name(self, sec: _Section) -> None:
        def run() -> str:
            text = self._text_value(sec)
            if not (1 <= len(text) <= 64 and set(text) <= _NAME_CHARS):
                span = self._all_tokens(sec)[0].span.merge(sec.end)
                _fail(
                    E309, span, f"invalid rule name '{text[:64]}'", "use 1-64 chars of a-z 0-9 _ -"
                )
            return text

        value = self._unit("name", run)
        if value is not None:
            self._set(sec, value)

    def _sec_version(self, sec: _Section) -> None:
        value = self._unit("version", lambda: self._text_value(sec))
        if value is not None:
            self._set(sec, value)

    def _sec_description(self, sec: _Section) -> None:
        value = self._unit("description", lambda: self._text_value(sec))
        if value is not None:
            self._set(sec, value)

    def _sec_direction(self, sec: _Section) -> None:
        def run() -> str:
            s = self._stream(self._all_tokens(sec), sec.end)
            tok = s.next()
            if tok.kind != "IDENT" or tok.text not in DIRECTIONS:
                if tok.kind == "EOF":
                    s.pos -= 1
                    s.unexpected("expected 'long', 'short' or 'long_short'")
                _fail(
                    E309,
                    tok.span,
                    f"invalid direction {_describe(tok)}",
                    "use 'long', 'short' or 'long_short'",
                )
            s.expect_end()
            return tok.text

        value = self._unit("direction", run)
        if value is not None:
            self._set(sec, value)

    # -- params
    def _sec_params(self, sec: _Section) -> None:
        units: list[list[Token]] = []
        for toks in sec.lines:
            starts = (
                len(toks) >= 2
                and toks[0].kind == "IDENT"
                and toks[1].text == "="
                and toks[1].kind == "OP"
            )
            if starts or not units:
                units.append(list(toks))
            else:
                units[-1].extend(toks)
        decls: list[A.ParamDecl] = []
        for unit in units:
            d = self._unit("params", lambda u=unit: self._param(u, sec.end))
            if isinstance(d, A.ParamDecl):
                decls.append(d)
        span = sec.name.span.merge(sec.end)
        self._set(sec, A.Params(tuple(decls), span=span))

    def _param(self, toks: list[Token], end: Span) -> A.ParamDecl:
        s = self._stream(toks, end)
        name = s.next()
        if name.kind != "IDENT" or name.text in KEYWORDS:
            s.pos -= 1
            s.unexpected("expected a param declaration 'name = value'")
        s.expect("=", "'='")
        default = self._signed_number(s)
        lo = hi = step = None
        if s.accept("range"):
            lo = self._signed_number(s)
            s.expect("..", "'..' in 'range lo..hi'")
            hi = self._signed_number(s)
            s.expect("step", "'step' after 'range lo..hi'")
            step = self._signed_number(s)
        s.expect_end()
        last = (step or default).span
        return A.ParamDecl(name.text, default, lo, hi, step, span=name.span.merge(last))

    @staticmethod
    def _signed_number(s: _Stream) -> A.Number:
        minus = s.accept("-")
        tok = s.peek()
        if tok.kind != "NUM":
            s.unexpected("expected a number literal")
        s.next()
        num = tok.value
        assert isinstance(num, A.Number)
        if minus is None:
            return num
        return dataclasses.replace(num, value=-num.value, span=minus.span.merge(num.span))

    # -- keyed helpers
    def _keyed_units(self, sec: _Section) -> list[tuple[Token, list[Token]]]:
        units: list[tuple[Token, list[Token]]] = []
        for toks in sec.lines:
            if _is_key_line(toks):
                units.append((toks[0], list(toks[2:])))
            elif units:
                units[-1][1].extend(toks)
            else:  # unreachable: callers check the first line is a key line
                units.append((toks[0], list(toks)))
        return units

    def _run_keys(
        self,
        sec: _Section,
        allowed: Sequence[str],
        parsers: dict[str, Callable[[list[Token], Span], object]],
        dup_code: str = E206,
    ) -> dict[str, object]:
        out: dict[str, object] = {}
        first_at: dict[str, int] = {}
        section = sec.name.text
        for key_tok, toks in self._keyed_units(sec):
            key = key_tok.text
            if key in RESERVED_KEYS:
                self.diags.append(diag(E305, key_tok.span, f"'{key}' is not yet supported"))
                continue
            if key not in allowed:
                self.diags.append(
                    diag(
                        E202,
                        key_tok.span,
                        f"unknown key '{key}' in section '{section}'",
                        did_you_mean(key, allowed),
                    )
                )
                continue
            if key in first_at:
                self.diags.append(
                    diag(
                        dup_code,
                        key_tok.span,
                        f"duplicate key '{key}' (first at line {first_at[key]})",
                    )
                )
                continue
            first_at[key] = key_tok.span.line
            end = toks[-1].span if toks else key_tok.span
            value = self._unit(section, lambda p=parsers[key], t=toks, e=end: p(t, e))
            if value is not None:
                out[key] = value
        return out

    def _bare_or_keyed(self, sec: _Section) -> bool:
        lines = sec.lines
        return bool(lines) and _is_key_line(lines[0])

    def _names(self, toks: list[Token], end: Span) -> tuple[str, ...]:
        s = self._stream(toks, end)
        out: list[str] = []
        while True:
            tok = s.next()
            if tok.kind == "IDENT":
                out.append(tok.text)
            elif tok.kind == "STR":
                out.append(str(tok.value))
            else:
                s.pos -= 1
                s.unexpected('expected a name or "string"')
            if not s.accept(","):
                break
        s.expect_end()
        return tuple(out)

    def _word(self, choices: dict[str, object], what: str) -> Callable[[list[Token], Span], object]:
        def run(toks: list[Token], end: Span) -> object:
            s = self._stream(toks, end)
            tok = s.next()
            if tok.kind == "EOF":
                s.pos -= 1
                s.unexpected(f"expected {what}")
            if tok.kind != "IDENT" or tok.text not in choices:
                _fail(E309, tok.span, f"invalid value {_describe(tok)}", f"use {what}")
            s.expect_end()
            return choices[tok.text]

        return run

    def _expr_key(self, toks: list[Token], end: Span) -> A.Expr:
        return self._expr(toks, end)

    # -- universe
    def _sec_universe(self, sec: _Section) -> None:
        span = sec.name.span.merge(sec.end)
        if not self._bare_or_keyed(sec):
            where = self._unit("universe", lambda: self._expr(self._all_tokens(sec), sec.end))
            if where is not None:
                self._set(sec, A.Universe(where=where, span=span))  # type: ignore[arg-type]
            return
        include = self._word({k: v for k, v in _BOOL_WORDS.items()}, "yes or no")
        keys = self._run_keys(
            sec,
            UNIVERSE_KEYS,
            {
                "types": self._names,
                "tickers": self._names,
                "include_uncertain": include,
                "where": self._expr_key,
                "sic_hindsight": include,
            },
        )
        self._set(sec, A.Universe(**keys, span=span))  # type: ignore[arg-type]

    # -- entry
    def _rank(self, toks: list[Token], end: Span) -> A.Rank:
        s = self._stream(toks, end)
        expr = _expr_unit(s, self.src)
        tok = s.peek()
        if not (tok.kind == "IDENT" and tok.text in ("asc", "desc")):
            s.unexpected("expected 'asc' or 'desc'")
        s.next()
        top = None
        last = tok.span
        if s.accept("top"):
            top = _expr_unit(s, self.src)
            last = top.span
        s.expect_end()
        return A.Rank(expr, tok.text, top, span=expr.span.merge(last))  # type: ignore[arg-type]

    def _sec_entry(self, sec: _Section) -> None:
        """``entry`` and ``entry_short`` (M7 G2: same shape, bare or keyed)."""
        name = sec.name.text
        span = sec.name.span.merge(sec.end)
        if self._bare_or_keyed(sec):
            keys = self._run_keys(sec, ENTRY_KEYS, {"when": self._expr_key, "rank": self._rank})
            if "when" not in keys:
                if name not in self.failed:
                    self.diags.append(
                        diag(E205, sec.name.span, f"section '{name}' needs a 'when' key")
                    )
                return
            self._set(sec, A.Entry(keys["when"], keys.get("rank"), span=span))  # type: ignore[arg-type]
            return
        when_toks: list[Token] = []
        rank_toks: list[Token] | None = None
        rank_at: Token | None = None
        for toks in sec.lines:
            if (
                len(toks) >= 2
                and toks[0].text == "rank"
                and toks[1].text == "by"
                and toks[0].kind == "IDENT"
            ):
                if rank_at is not None:
                    self.diags.append(diag(E206, toks[0].span, "duplicate 'rank by' clause"))
                    self.failed.add(name)
                    rank_toks = None
                    continue
                rank_at, rank_toks = toks[0], list(toks[2:])
            elif rank_toks is not None:
                rank_toks.extend(toks)
            elif rank_at is None:
                when_toks.extend(toks)
        when = self._unit(name, lambda: self._expr(when_toks, sec.end))
        rank = None
        if rank_toks is not None and rank_at is not None:
            end = rank_toks[-1].span if rank_toks else rank_at.span
            rank = self._unit(name, lambda: self._rank(rank_toks, end))  # type: ignore[arg-type]
        if when is not None and (rank_at is None or rank is not None):
            self._set(sec, A.Entry(when, rank, span=span))  # type: ignore[arg-type]

    # -- exit
    def _sec_exit(self, sec: _Section) -> None:
        span = sec.name.span.merge(sec.end)
        if self._bare_or_keyed(sec):
            keys = self._run_keys(
                sec, EXIT_KEYS, dict.fromkeys(EXIT_KEYS, self._expr_key), dup_code=E306
            )
            if "exit" not in self.failed:
                self._set(sec, A.Exit(**keys, span=span))  # type: ignore[arg-type]
            return
        expr = self._unit("exit", lambda: self._expr(self._all_tokens(sec), sec.end))
        if expr is not None:
            self.values["exit_bare"] = expr
            self._set(sec, A.Exit(span=span))  # replaced by the sugar mapping in _assemble

    # -- size
    def _sec_size(self, sec: _Section) -> None:
        def run() -> A.Size:
            s = self._stream(self._all_tokens(sec), sec.end)
            span = sec.name.span.merge(sec.end)
            if s.accept("equal"):
                s.expect("weight", "'weight' (size: equal weight)")
                s.expect_end()
                return A.Size("equal", span=span)
            if s.accept("weight"):  # M7 G4: `weight` was already a keyword, never an amount
                s.expect("by", "'by' (size: weight by <expr>)")
                amount = _expr_unit(s, self.src)
                s.expect_end()
                return A.Size("weight", amount, span=span)
            if s.accept("target_vol"):
                amount = _expr_unit(s, self.src)
                s.expect("using", "'using' (size: target_vol <x> using <expr>)")
                using = _expr_unit(s, self.src)
                s.expect_end()
                return A.Size("target_vol", amount, using, span=span)
            kind = "risk" if s.accept("risk") else "fixed"
            amount = _expr_unit(s, self.src)
            s.expect("of", "'of equity'")
            s.expect("equity", "'equity'")
            s.expect_end()
            return A.Size(kind, amount, span=span)  # type: ignore[arg-type]

        value = self._unit("size", run)
        if value is not None:
            self._set(sec, value)

    # -- portfolio
    def _sec_portfolio(self, sec: _Section) -> None:
        span = sec.name.span.merge(sec.end)
        if sec.lines and not self._bare_or_keyed(sec):
            first = sec.lines[0][0]
            self.diags.append(
                diag(E204, first.span, "syntax error: portfolio takes 'key: value' lines")
            )
            self.failed.add("portfolio")
            return

        def ticker(key: str) -> Callable[[list[Token], Span], str]:
            def run(toks: list[Token], end: Span) -> str:
                names = self._names(toks, end)
                if len(names) != 1:
                    _fail(E309, toks[0].span.merge(end), f"{key} must be one ticker")
                return names[0]

            return run

        def vol_target(toks: list[Token], end: Span) -> tuple[A.Expr, A.Expr | None]:
            s = self._stream(toks, end)
            target = _expr_unit(s, self.src)
            window = _expr_unit(s, self.src) if s.accept("using") else None
            s.expect_end()
            return target, window

        rebalance = self._word(
            {k: k for k in ("daily", "weekly", "monthly")}, "daily, weekly or monthly"
        )
        parsers: dict[str, Callable[[list[Token], Span], object]] = dict.fromkeys(
            PORTFOLIO_KEYS, self._expr_key
        )
        parsers["rebalance"] = rebalance
        parsers["benchmark"] = ticker("benchmark")
        parsers["reweight"] = self._word(dict(_BOOL_WORDS), "yes or no")
        parsers["hedge"] = ticker("hedge")
        parsers["sector_key"] = self._word({k: k for k in SECTOR_KEYS}, "sic, sic2 or sic3")
        execution = self._word({k: k for k in EXECUTIONS}, "next_open or next_close")
        parsers["execution"] = parsers["exit_execution"] = execution
        parsers["vol_target"] = vol_target
        keys = self._run_keys(sec, PORTFOLIO_KEYS, parsers)
        if "vol_target" in keys:
            keys["vol_target"], keys["vol_target_window"] = keys["vol_target"]  # type: ignore[misc]
        self._set(sec, A.Portfolio(**keys, span=span))  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------
# Public API


def parse_partial(source: str | bytes) -> ParseResult:
    """Parse rule text, collecting up to `MAX_DIAGNOSTICS` diagnostics (never raises)."""
    lexed = lex(source)
    text_lines = _source_lines(source)
    p = _RuleParser(text_lines)
    rule = p.run(lexed.lines) if text_lines is not None else None
    diags = sort_diagnostics([*lexed.diagnostics, *p.diags])[:MAX_DIAGNOSTICS]
    return ParseResult(rule, diags)


def parse(source: str | bytes) -> A.Rule:
    """Parse rule text into a `Rule`; raises `RuleErrors` if any error diagnostic was found."""
    result = parse_partial(source)
    if result.rule is None or any(d.is_error for d in result.diagnostics):
        raise RuleErrors(result.diagnostics)
    return result.rule


def parse_expr(source: str) -> A.Expr:
    """Parse a single expression (one logical line); raises `RuleErrors`."""
    lexed = lex(source)
    if lexed.diagnostics:
        raise RuleErrors(lexed.diagnostics[:MAX_DIAGNOSTICS])
    toks = [t for ln in lexed.lines for t in ln.tokens]
    try:
        s = _Stream(toks, Span.point(1, 1))
        e = _expr_unit(s, source.splitlines())
        s.expect_end()
    except _ParseError as exc:
        raise RuleErrors([exc.diagnostic]) from None
    return e


def _source_lines(source: str | bytes) -> list[str] | None:
    if isinstance(source, str):
        return source.removeprefix("﻿").splitlines()
    try:
        return source.decode("utf-8").removeprefix("﻿").splitlines()
    except UnicodeDecodeError:
        return None
