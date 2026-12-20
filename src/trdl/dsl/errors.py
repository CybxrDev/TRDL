"""Diagnostics for the TRDL rule language: spans, error codes, rendering, suggestions.

Invariants:
- Positions are 1-based. A `Span` covers ``(line, col)`` up to ``(end_line, end_col)`` with
  ``end_col`` **exclusive** (the token ``smaa`` at column 16 has ``end_col == 20``).
- Every diagnostic carries a catalogue code (``E1xx``..``E6xx`` errors, ``W1xx`` warnings);
  the severity is derived from the code's prefix, never stored separately.
- `render` output is deterministic: diagnostics are printed in the order given (callers sort
  by position, spec §7), each as a header, a source excerpt with carets, and an optional hint.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

# --------------------------------------------------------------------------------------------
# Spans


@dataclass(frozen=True, slots=True, order=True)
class Span:
    """Source range; 1-based line/col, ``end_col`` exclusive. ``line == 0`` means unknown."""

    line: int
    col: int
    end_line: int
    end_col: int

    @classmethod
    def point(cls, line: int, col: int, length: int = 1) -> Span:
        """Span of ``length`` characters on one line starting at ``(line, col)``."""
        return cls(line, col, line, col + max(length, 1))

    def merge(self, other: Span) -> Span:
        """Smallest span covering both ``self`` and ``other`` (unknown spans are ignored)."""
        if not self.line:
            return other
        if not other.line:
            return self
        start = min((self.line, self.col), (other.line, other.col))
        end = max((self.end_line, self.end_col), (other.end_line, other.end_col))
        return Span(start[0], start[1], end[0], end[1])


NO_SPAN = Span(0, 0, 0, 0)

# --------------------------------------------------------------------------------------------
# Error-code catalogue (spec §3, §4, §5, §7). Codes are stable; descriptions are one line.

E101 = "E101"  # tab character
E102 = "E102"  # unknown unit suffix
E103 = "E103"  # unterminated string
E104 = "E104"  # unexpected character
E105 = "E105"  # malformed number
E201 = "E201"  # '=' in expression
E202 = "E202"  # unknown section or key
E203 = "E203"  # chained comparison
E204 = "E204"  # unexpected token / syntax error
E205 = "E205"  # missing required section
E206 = "E206"  # duplicate section or key
E301 = "E301"  # unknown identifier or function
E302 = "E302"  # wrong arity / keyword
E303 = "E303"  # window must be an integer constant
E304 = "E304"  # dimension mismatch
E305 = "E305"  # reserved feature, not yet supported
E306 = "E306"  # duplicate exit key
E307 = "E307"  # no exit rule
E308 = "E308"  # condition must be boolean
E309 = "E309"  # invalid value for a key
E311 = "E311"  # entry_short / short-side keys <=> direction: long_short
E312 = "E312"  # weight by / reweight need rebalance weekly|monthly (and a compatible size)
E401 = "E401"  # lag must be a positive integer constant
E402 = "E402"  # position state outside exit.when
E403 = "E403"  # position state windowed
E410 = "E410"  # by= group key uses a cross-sectional call or position state
E501 = "E501"  # param default/bounds out of order
E502 = "E502"  # param default not on grid
E503 = "E503"  # param step not positive
E504 = "E504"  # param unit kinds differ
E505 = "E505"  # duplicate or invalid param / override
E601 = "E601"  # ensemble weights/params swept (range, grid or off-grid value)
E602 = "E602"  # ensemble member file hash differs from the declared hash
E603 = "E603"  # ensemble member param unknown or missing
E604 = "E604"  # ensemble member checks but its compile is refused (L2)
W101 = "W101"  # unused param
W102 = "W102"  # no rank clause
W103 = "W103"  # param without range
W104 = "W104"  # event functions need M4 data
W105 = "W105"  # of() ticker never seen
W110 = "W110"  # vol_target implies reweight: yes
W111 = "W111"  # unadjusted shares_outstanding times a price

CODES: dict[str, str] = {
    E101: "tab character; indent with spaces",
    E102: "unknown unit suffix on a number",
    E103: "unterminated string literal",
    E104: "unexpected character",
    E105: "malformed number literal",
    E201: "'=' is assignment; use '==' for equality",
    E202: "unknown section or key",
    E203: "comparisons cannot be chained",
    E204: "syntax error: unexpected token",
    E205: "missing required section",
    E206: "duplicate section or key",
    E301: "unknown identifier or function",
    E302: "wrong number of arguments or unknown keyword argument",
    E303: "window must be an integer literal or integer param >= 1",
    E304: "dimension mismatch",
    E305: "not yet supported (reserved)",
    E306: "duplicate exit key",
    E307: "no exit rule: positions would never close",
    E308: "condition must be true/false",
    E309: "invalid value for this key",
    E311: "entry_short and direction: long_short go together",
    E312: "weight by / reweight need rebalance: weekly or monthly",
    E401: (
        "lag must be a positive integer constant: x[n] looks n bars back; "
        "future values are never available"
    ),
    E402: "position state is only available inside exit.when",
    E403: "position state cannot be windowed",
    E410: "a by= group key cannot use cross-sectional functions or position state",
    E501: "param must satisfy lo <= default <= hi",
    E502: "param default not on grid",
    E503: "param step must be > 0",
    E504: "param default, bounds and step must share one unit kind",
    E505: "duplicate or invalid param",
    E601: "ensemble weights/params may not be swept",
    E602: "ensemble member rule changed: its rule_body_hash differs from the declared hash",
    E603: "ensemble member param unknown or missing (list every param of the member)",
    E604: "ensemble member compile refused (the ensemble_hash is still defined)",
    W101: "unused param",
    W102: "no rank clause: entries tie-broken by hash(sid, session)",
    W103: "param without range: fixed, never swept or stability-tested",
    W104: "event functions need M4 event data",
    W105: "of() ticker never seen in identity map",
    W110: "vol_target re-weights continuing positions (implies reweight: yes)",
    W111: "unadjusted shares_outstanding multiplied with a price (split units differ)",
}


def severity(code: str) -> str:
    """``"warning"`` for ``W`` codes, ``"error"`` otherwise."""
    return "warning" if code.startswith("W") else "error"


# --------------------------------------------------------------------------------------------
# Diagnostics


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """One reported problem. ``message`` defaults to the catalogue description."""

    code: str
    message: str
    span: Span
    hint: str | None = None

    def __post_init__(self) -> None:
        if self.code not in CODES:
            raise ValueError(f"unknown diagnostic code {self.code!r}")

    @property
    def severity(self) -> str:
        return severity(self.code)

    @property
    def is_error(self) -> bool:
        return self.severity == "error"


def diag(code: str, span: Span, message: str | None = None, hint: str | None = None) -> Diagnostic:
    """Build a `Diagnostic`, using the catalogue description when ``message`` is omitted."""
    return Diagnostic(code, message if message is not None else CODES[code], span, hint)


class RuleError(Exception):
    """A single rule error raised by a phase that stops at the first problem (e.g. the lexer)."""

    def __init__(self, code: str, message: str, span: Span, hint: str | None = None) -> None:
        self.diagnostic = Diagnostic(code, message, span, hint)
        super().__init__(f"{code}: {message}")

    @property
    def code(self) -> str:
        return self.diagnostic.code

    @property
    def message(self) -> str:
        return self.diagnostic.message

    @property
    def span(self) -> Span:
        return self.diagnostic.span

    @property
    def hint(self) -> str | None:
        return self.diagnostic.hint


class RuleErrors(Exception):
    """Collected diagnostics of a failed load/check; ``diagnostics`` sorted by position."""

    def __init__(self, diagnostics: Iterable[Diagnostic]) -> None:
        self.diagnostics: list[Diagnostic] = sort_diagnostics(diagnostics)
        first = self.diagnostics[0] if self.diagnostics else None
        summary = f"{first.code}: {first.message}" if first else "no diagnostics"
        super().__init__(f"{len(self.diagnostics)} diagnostic(s); first {summary}")


def sort_diagnostics(diags: Iterable[Diagnostic]) -> list[Diagnostic]:
    """Stable sort by (line, col, code); unknown positions (line 0) sort last."""
    return sorted(diags, key=lambda d: (d.span.line == 0, d.span.line, d.span.col, d.code))


# --------------------------------------------------------------------------------------------
# Rendering (spec §7)


def _render_one(lines: Sequence[str], path: str, d: Diagnostic) -> str:
    s = d.span
    out = [f"{path}:{s.line}:{s.col}: {d.severity}[{d.code}]: {d.message}"]
    if 1 <= s.line <= len(lines):
        text = lines[s.line - 1]
        num = str(s.line)
        gutter = " " * len(num)
        # A multi-line span is underlined to the end of its first line.
        last = s.end_col if s.end_line == s.line else len(text) + 1
        width = max(last - s.col, 1)
        out.append(f"  {num} | {text}")
        out.append(f"  {gutter} | {' ' * (s.col - 1)}{'^' * width}")
    if d.hint:
        out.append(f"  hint: {d.hint}")
    return "\n".join(out)


def render(source: str, path: str | None, diags: Iterable[Diagnostic]) -> str:
    """Render diagnostics in the §7 format; blocks separated by a blank line, trailing newline.

    ``path`` defaults to ``<rule>`` (e.g. for rule text given inline). Diagnostics are printed
    in the order given. Returns ``""`` when there is nothing to render.
    """
    lines = source.splitlines()
    shown = path if path is not None else "<rule>"
    blocks = [_render_one(lines, shown, d) for d in diags]
    return "\n\n".join(blocks) + "\n" if blocks else ""


# --------------------------------------------------------------------------------------------
# Suggestions


def suggest(name: str, candidates: Iterable[str]) -> str | None:
    """Closest candidate to ``name`` (difflib, cutoff 0.6) or ``None``; deterministic."""
    matches = difflib.get_close_matches(name, sorted(set(candidates)), n=1, cutoff=0.6)
    return matches[0] if matches else None


def did_you_mean(name: str, candidates: Iterable[str]) -> str | None:
    """Hint text ``did you mean 'x'?`` for the closest candidate, or ``None``."""
    best = suggest(name, candidates)
    return f"did you mean '{best}'?" if best else None
