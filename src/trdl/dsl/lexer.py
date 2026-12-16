"""Tokenizer for the TRDL rule language (spec §3, §4, P-1).

Invariants:
- Pure string scanning: no ``eval``/``exec``/``compile``/``literal_eval``, no regex engine with
  Unicode classes, no ``int()`` on unbounded digit strings. Only ASCII letters, digits and ``_``
  form identifiers and numbers; anything else outside strings, comments and free text is E104.
- Positions are 1-based; a token's span covers exactly its characters (``end_col`` exclusive).
  Lines are numbered as ``str.splitlines`` numbers them, so spans agree with `errors.render`.
- Output is a list of *logical lines*. A logical line is one physical line, except that newlines
  inside ``(...)``/``[...]`` are ignored; a column-1 line always starts a new logical line
  (bracket depth is reset) so an unclosed bracket cannot swallow the next section.
- The body of the free-text sections ``name``, ``version``, ``description`` is one ``TEXT`` token
  per physical line (comment stripped), unless it starts with ``"`` (then it is lexed normally).
- Errors never raise from `lex`: each is recorded as a diagnostic, an ``ERROR`` token is emitted
  and the rest of that physical line is skipped. `tokenize` raises the first error as `RuleError`.
"""

from __future__ import annotations

import decimal
import math
from dataclasses import dataclass
from typing import Literal

from trdl.dsl.ast import DimHint, Number
from trdl.dsl.errors import (
    E101,
    E102,
    E103,
    E104,
    E105,
    Diagnostic,
    RuleError,
    Span,
    diag,
    did_you_mean,
)

TokenKind = Literal["NUM", "STR", "IDENT", "OP", "TEXT", "ERROR"]

KEYWORDS = frozenset(
    [
        "and",
        "or",
        "not",
        "true",
        "false",
        "by",
        "asc",
        "desc",
        "top",
        "range",
        "step",
        "of",
        "equity",
        "equal",
        "weight",
        "risk",
        "target_vol",
        "using",
        "in",
    ]
)
RAW_SECTIONS = frozenset({"name", "version", "description"})

# unit -> (scale, dim hint)
UNITS: dict[str, tuple[decimal.Decimal, DimHint]] = {
    "%": (decimal.Decimal("0.01"), "fraction"),
    "bp": (decimal.Decimal("0.0001"), "fraction"),
    "k": (decimal.Decimal(10) ** 3, None),
    "M": (decimal.Decimal(10) ** 6, None),
    "B": (decimal.Decimal(10) ** 9, None),
    "d": (decimal.Decimal(1), "sessions"),
}
_UNIT_HINTS = {
    "m": "did you mean 'M' = million?",
    "K": "did you mean 'k' = thousand?",
    "b": "did you mean 'B' = billion?",
    "D": "did you mean 'd' = sessions?",
    "BP": "did you mean 'bp' = basis points?",
}
_TWO_CHAR_OPS = frozenset({"<=", ">=", "==", "!=", ".."})
_ONE_CHAR_OPS = frozenset("+-*/<>()[],=:")
_MAX_EXPONENT_DIGITS = 4


def _is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _is_ident_start(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch == "_"


def _is_ident_char(ch: str) -> bool:
    return _is_ident_start(ch) or _is_digit(ch)


def _show(ch: str) -> str:
    """Printable description of a character for messages (control chars as U+XXXX)."""
    return f"'{ch}'" if ch.isprintable() and ch != "'" else f"U+{ord(ch):04X}"


@dataclass(frozen=True, slots=True)
class Token:
    """One token. ``value`` is a `Number` for ``NUM``, the unescaped text for ``STR``/``TEXT``."""

    kind: TokenKind
    text: str
    span: Span
    value: Number | str | None = None


@dataclass(frozen=True, slots=True)
class LogicalLine:
    """Tokens of one logical line; ``indent`` = 1-based column of its first non-blank char."""

    indent: int
    tokens: tuple[Token, ...]

    @property
    def has_error(self) -> bool:
        return any(t.kind == "ERROR" for t in self.tokens)


@dataclass(frozen=True, slots=True)
class LexResult:
    lines: list[LogicalLine]
    diagnostics: list[Diagnostic]

    @property
    def tokens(self) -> list[Token]:
        return [t for line in self.lines for t in line.tokens]


class _LexError(Exception):
    def __init__(self, d: Diagnostic) -> None:
        self.diagnostic = d


# --------------------------------------------------------------------------------------------
# Source decoding


def decode_source(data: str | bytes) -> str:
    """UTF-8 decode (a leading BOM is dropped); invalid bytes raise `RuleError` E104."""
    if isinstance(data, str):
        text = data
    else:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            prefix = data[: exc.start].decode("utf-8", errors="replace")
            parts = (prefix + "x").splitlines()
            line, col = len(parts), len(parts[-1])
            raise RuleError(
                E104, "invalid UTF-8 byte in rule text", Span.point(line, col)
            ) from None
    return text.removeprefix("﻿")


# --------------------------------------------------------------------------------------------
# Lexer


class _Lexer:
    def __init__(self, source: str) -> None:
        self.lines_out: list[LogicalLine] = []
        self.diags: list[Diagnostic] = []
        self._cur: list[Token] = []
        self._indent = 1
        self._depth = 0
        self._raw_section = False
        self.source = source

    # -- logical line management
    def _flush(self) -> None:
        if self._cur:
            self.lines_out.append(LogicalLine(self._indent, tuple(self._cur)))
        self._cur = []
        self._depth = 0

    def _emit(self, kind: TokenKind, text: str, lineno: int, col: int, value=None) -> None:
        self._cur.append(Token(kind, text, Span.point(lineno, col, len(text)), value))

    def run(self) -> LexResult:
        for lineno, text in enumerate(self.source.splitlines(), start=1):
            self._line(lineno, text)
        self._flush()
        return LexResult(self.lines_out, self.diags)

    def _line(self, lineno: int, text: str) -> None:
        i = 0
        while i < len(text) and text[i] in " \t":
            i += 1
        if i == len(text) or text[i] == "#":
            if "\t" in text[:i]:  # whitespace-only line with a tab is still an error
                self.diags.append(diag(E101, Span.point(lineno, text.index("\t") + 1)))
            return
        col = i + 1
        if col == 1 or self._depth == 0:
            self._flush()
            self._indent = col
        if col == 1:
            self._raw_section = self._header_name(text) in RAW_SECTIONS
        try:
            if "\t" in text[:i]:
                raise _LexError(diag(E101, Span.point(lineno, text.index("\t") + 1)))
            self._scan(lineno, text, i, raw=self._raw_section and col > 1)
        except _LexError as exc:
            self._error(lineno, exc.diagnostic)

    def _error(self, lineno: int, d: Diagnostic) -> None:
        self.diags.append(d)
        self._cur.append(Token("ERROR", "", d.span))

    @staticmethod
    def _header_name(text: str) -> str | None:
        if not text or not _is_ident_start(text[0]):
            return None
        j = 1
        while j < len(text) and _is_ident_char(text[j]):
            j += 1
        k = j
        while k < len(text) and text[k] == " ":
            k += 1
        return text[:j] if k < len(text) and text[k] == ":" else None

    # -- scanning
    def _scan(self, lineno: int, text: str, i: int, *, raw: bool) -> None:
        if raw:
            self._raw(lineno, text, i)
            return
        n = len(text)
        while i < n:
            ch = text[i]
            col = i + 1
            if ch == " ":
                i += 1
            elif ch == "#":
                return
            elif ch == "\t":
                raise _LexError(diag(E101, Span.point(lineno, col)))
            elif _is_digit(ch):
                i = self._number(lineno, text, i)
            elif _is_ident_start(ch):
                j = i + 1
                while j < n and _is_ident_char(text[j]):
                    j += 1
                self._emit("IDENT", text[i:j], lineno, col)
                i = j
            elif ch == '"':
                i = self._string(lineno, text, i)
            elif text[i : i + 2] in _TWO_CHAR_OPS:
                self._emit("OP", text[i : i + 2], lineno, col)
                i += 2
            elif ch in _ONE_CHAR_OPS:
                self._emit("OP", ch, lineno, col)
                if ch in "([":
                    self._depth += 1
                elif ch in ")]":
                    self._depth = max(self._depth - 1, 0)
                elif ch == ":" and self._raw_section and len(self._cur) == 2 and self._indent == 1:
                    # header of a free-text section: the rest of the line is raw text
                    self._raw(lineno, text, i + 1)
                    return
                i += 1
            elif ch == "." and i + 1 < n and _is_digit(text[i + 1]):
                raise _LexError(
                    diag(E105, Span.point(lineno, col), "malformed number", "write 0.5, not .5")
                )
            else:
                raise _LexError(
                    diag(E104, Span.point(lineno, col), f"unexpected character {_show(ch)}")
                )

    def _raw(self, lineno: int, text: str, i: int) -> None:
        """Free text to end of line (comment stripped); a leading '"' switches to normal lexing."""
        while i < len(text) and text[i] == " ":
            i += 1
        if i < len(text) and text[i] == '"':
            self._scan(lineno, text, i, raw=False)
            return
        end = text.find("#", i)
        body = (text[i:] if end < 0 else text[i:end]).rstrip(" ")
        for k, ch in enumerate(body):
            if ch == "\t":
                raise _LexError(diag(E101, Span.point(lineno, i + k + 1)))
            if not ch.isprintable():
                raise _LexError(
                    diag(E104, Span.point(lineno, i + k + 1), f"unexpected character {_show(ch)}")
                )
        if body:
            self._emit("TEXT", body, lineno, i + 1, body)

    def _number(self, lineno: int, text: str, i: int) -> int:
        n = len(text)
        start = i
        while i < n and _is_digit(text[i]):
            i += 1
        is_int = True
        if i < n and text[i] == ".":
            if i + 1 < n and _is_digit(text[i + 1]):
                is_int = False
                i += 1
                while i < n and _is_digit(text[i]):
                    i += 1
            elif not (i + 1 < n and text[i + 1] == "."):
                raise _LexError(
                    diag(E105, Span(lineno, start + 1, lineno, i + 2), "malformed number")
                )
        if i < n and text[i] in "eE":
            j = i + 1
            if j < n and text[j] in "+-":
                j += 1
            if j < n and _is_digit(text[j]):
                k = j
                while k < n and _is_digit(text[k]):
                    k += 1
                if k - j > _MAX_EXPONENT_DIGITS:
                    raise _LexError(
                        diag(E105, Span(lineno, start + 1, lineno, k + 1), "number out of range")
                    )
                is_int = False
                i = k
        mantissa = text[start:i]
        unit: str | None = None
        if i < n and text[i] == "%":
            unit = "%"
            i += 1
            if i < n and _is_ident_char(text[i]):
                j = i
                while j < n and _is_ident_char(text[j]):
                    j += 1
                bad = text[i - 1 : j]
                raise _LexError(diag(E102, Span(lineno, i, lineno, j + 1), f"unknown unit '{bad}'"))
        elif i < n and _is_ident_char(text[i]):
            j = i
            while j < n and _is_ident_char(text[j]):
                j += 1
            word = text[i:j]
            if word not in UNITS:
                hint = _UNIT_HINTS.get(word) or did_you_mean(word, UNITS)
                raise _LexError(
                    diag(E102, Span(lineno, i + 1, lineno, j + 1), f"unknown unit '{word}'", hint)
                )
            unit = word
            i = j
        span = Span(lineno, start + 1, lineno, i + 1)
        if unit == "d" and not is_int:
            raise _LexError(diag(E105, span, "sessions ('d') must be a whole number"))
        value = _scaled(mantissa, unit)
        if value is None:
            raise _LexError(diag(E105, span, "number out of range"))
        dim = UNITS[unit][1] if unit else None
        tok_text = text[start:i]
        self._cur.append(Token("NUM", tok_text, span, Number(value, dim, unit, span=span)))
        return i

    def _string(self, lineno: int, text: str, i: int) -> int:
        start = i
        i += 1
        out: list[str] = []
        n = len(text)
        while i < n:
            ch = text[i]
            if ch == '"':
                value = "".join(out)
                span = Span(lineno, start + 1, lineno, i + 2)
                self._cur.append(Token("STR", text[start : i + 1], span, value))
                return i + 1
            if ch == "\\":
                nxt = text[i + 1] if i + 1 < n else ""
                if nxt not in ('"', "\\"):
                    raise _LexError(
                        diag(
                            E104,
                            Span(lineno, i + 1, lineno, i + 1 + (2 if nxt else 1)),
                            "invalid escape in string",
                            'only \\" and \\\\ are allowed',
                        )
                    )
                out.append(nxt)
                i += 2
                continue
            if ch == "\t":
                raise _LexError(diag(E101, Span.point(lineno, i + 1)))
            if not ch.isprintable():
                raise _LexError(
                    diag(E104, Span.point(lineno, i + 1), f"unexpected character {_show(ch)}")
                )
            out.append(ch)
            i += 1
        raise _LexError(diag(E103, Span(lineno, start + 1, lineno, n + 1)))


def _scaled(mantissa: str, unit: str | None) -> float | None:
    """Exact decimal scaling then one rounding to float; ``None`` if not finite."""
    try:
        if unit is None:
            value = float(mantissa)
        else:
            with decimal.localcontext() as ctx:
                ctx.prec = len(mantissa) + 20
                ctx.Emax = decimal.MAX_EMAX
                ctx.Emin = decimal.MIN_EMIN
                value = float(decimal.Decimal(mantissa) * UNITS[unit][0])
    except (ArithmeticError, ValueError):
        return None
    return value if math.isfinite(value) else None


def lex(source: str | bytes) -> LexResult:
    """Tokenize ``source`` into logical lines, collecting (never raising) lexical diagnostics.

    Undecodable bytes yield a single E104 diagnostic and no lines.
    """
    try:
        text = decode_source(source)
    except RuleError as exc:
        return LexResult([], [exc.diagnostic])
    return _Lexer(text).run()


def tokenize(source: str | bytes) -> list[Token]:
    """Flat token list; raises `RuleError` for the first lexical error."""
    result = lex(source)
    if result.diagnostics:
        d = result.diagnostics[0]
        raise RuleError(d.code, d.message, d.span, d.hint)
    return result.tokens
