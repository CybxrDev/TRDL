"""Typed AST for the TRDL rule language (spec §3, §4).

Invariants:
- Every node is a frozen, slotted dataclass and carries a keyword-only ``span`` (`Span`).
  Spans are excluded from ``==`` (``compare=False``), so dataclass equality *is* structural
  equality; `ast_equal` is the named entry point used by tests and the canonicaliser.
- A `Number`'s ``unit`` records the source spelling (``%``, ``bp``, ``k``, ``M``, ``B``, ``d``)
  for display only and is excluded from equality: ``10M`` and ``10000000`` are equal. Its
  ``dim`` hint is semantic and compared: ``"fraction"`` (``%``/``bp``, which never adopts a
  price/dollar dimension, E304), ``"sessions"`` (``d``) or ``None`` (bare literal).
- Child sequences are tuples, so nodes are hashable and immutable. Nothing in the AST is ever
  evaluated as Python (spec P-1).
- The AST is purely syntactic: dimensions, lookahead and names are checked later (check.py).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, fields
from typing import Literal

from trdl.dsl.errors import NO_SPAN, Span

DimHint = Literal["fraction", "sessions"] | None


def _span() -> Span:
    return field(default=NO_SPAN, compare=False, kw_only=True, repr=False)


# --------------------------------------------------------------------------------------------
# Expressions


@dataclass(frozen=True, slots=True)
class Number:
    """Numeric literal; ``value`` already scaled by its unit (``6%`` -> 0.06, ``10M`` -> 1e7)."""

    value: float
    dim: DimHint = None
    unit: str | None = field(default=None, compare=False)
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class String:
    value: str
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Bool:
    value: bool
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Ident:
    """Field, param, position-state or zero-argument identifier (e.g. ``close``, ``dip``)."""

    name: str
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class KwArg:
    """Keyword argument ``name=value`` inside a call."""

    name: str
    value: Expr
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Call:
    """Function call; keyword args follow positional args (spec §4.1)."""

    name: str
    args: tuple[Expr, ...] = ()
    kwargs: tuple[KwArg, ...] = ()
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Lag:
    """``expr[n]``: value n bars back. ``n`` is kept as parsed; validity (E401) is checked later."""

    expr: Expr
    n: Expr
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Unary:
    """Arithmetic negation ``-x`` (the only unary arithmetic operator)."""

    op: Literal["-"]
    operand: Expr
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Binary:
    op: Literal["+", "-", "*", "/"]
    left: Expr
    right: Expr
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Compare:
    op: Literal["<", "<=", ">", ">=", "==", "!="]
    left: Expr
    right: Expr
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Not:
    operand: Expr
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class And:
    left: Expr
    right: Expr
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Or:
    left: Expr
    right: Expr
    span: Span = _span()


Expr = Number | String | Bool | Ident | Call | Lag | Unary | Binary | Compare | Not | And | Or

# --------------------------------------------------------------------------------------------
# Sections


@dataclass(frozen=True, slots=True)
class ParamDecl:
    """``name = default [range lo..hi step s]``; ``lo/hi/step`` are all set or all None."""

    name: str
    default: Number
    lo: Number | None = None
    hi: Number | None = None
    step: Number | None = None
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Params:
    decls: tuple[ParamDecl, ...] = ()
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Universe:
    """``None`` fields mean "not written" (defaults applied by the canonicaliser, spec §3.2)."""

    types: tuple[str, ...] | None = None
    tickers: tuple[str, ...] | None = None
    include_uncertain: bool | None = None
    where: Expr | None = None
    sic_hindsight: bool | None = None  # M7 G1: ``no`` = strict PIT SIC (default yes, omitted)
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Rank:
    """``rank: <expr> asc|desc [top N]``; ``top`` is an integer literal or param (checked later)."""

    expr: Expr
    order: Literal["asc", "desc"]
    top: Expr | None = None
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Entry:
    when: Expr
    rank: Rank | None = None
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Exit:
    """Structured exit keys (sugar is mapped onto these by the parser, spec §3.3)."""

    stop: Expr | None = None
    target: Expr | None = None
    trailing: Expr | None = None
    max_hold: Expr | None = None
    when: Expr | None = None
    span: Span = _span()


SizeKind = Literal["fixed", "equal", "risk", "target_vol", "weight"]


@dataclass(frozen=True, slots=True)
class Size:
    """Sizing form (spec §3.4).

    - ``fixed``: ``<amount> of equity``; ``equal``: ``equal weight`` (no amount);
    - ``risk``: ``risk <amount> of equity``; ``target_vol``: ``target_vol <amount> using <using>``;
    - ``weight``: ``weight by <amount>`` (M7 G4; ``amount`` is the raw weight expression,
      evaluated at the signal close, never a fraction slot).
    """

    kind: SizeKind
    amount: Expr | None = None
    using: Expr | None = None
    span: Span = _span()


@dataclass(frozen=True, slots=True)
class Portfolio:
    """Portfolio keys (spec §3.5); ``None`` = not written (default applies).

    M7 keys (``max_short_positions`` .. ``reweight_band``, M7 spec §3.1/§5.1; overlay grammar:
    ``max_per_sector`` .. ``exit_execution``, §2.2/§4.1/§6.1/§7.1) stay ``None`` after
    `canonical.desugar` when they equal their default, so they never enter the hash.
    ``hedge_ratio`` is ``beta(n)`` (a `Call` used as a literal form) or a constant number;
    ``vol_target_window`` is the ``using N`` part of ``vol_target``.
    """

    max_positions: Expr | None = None
    max_position: Expr | None = None
    rebalance: Literal["daily", "weekly", "monthly"] | None = None
    hold_rank: Expr | None = None
    max_new_per_day: Expr | None = None
    max_gross: Expr | None = None
    benchmark: str | None = None
    max_short_positions: Expr | None = None
    hold_rank_short: Expr | None = None
    net_target: Expr | None = None
    reweight: bool | None = None
    reweight_band: Expr | None = None
    max_per_sector: Expr | None = None
    sector_key: Literal["sic", "sic2", "sic3"] | None = None
    hedge: str | None = None
    hedge_ratio: Expr | None = None
    hedge_band: Expr | None = None
    vol_target: Expr | None = None
    vol_target_window: Expr | None = None
    execution: Literal["next_open", "next_close"] | None = None
    exit_execution: Literal["next_open", "next_close"] | None = None
    span: Span = _span()


Direction = Literal["long", "short", "long_short"]


@dataclass(frozen=True, slots=True)
class Rule:
    """A whole ``.trdl`` file. ``name/version/description`` are display-only metadata (P-5).

    ``entry_short`` (M7 G2) is the short leg of a ``direction: long_short`` rule (E311 both ways).
    """

    name: str
    entry: Entry
    exit: Exit
    size: Size
    version: str | None = None
    description: str | None = None
    direction: Direction | None = None
    params: Params | None = None
    universe: Universe | None = None
    portfolio: Portfolio | None = None
    entry_short: Entry | None = None
    span: Span = _span()


Node = Expr | KwArg | ParamDecl | Params | Universe | Rank | Entry | Exit | Size | Portfolio | Rule

_NODE_TYPES = (
    Number, String, Bool, Ident, KwArg, Call, Lag, Unary, Binary, Compare, Not, And, Or,
    ParamDecl, Params, Universe, Rank, Entry, Exit, Size, Portfolio, Rule,
)  # fmt: skip


def is_node(obj: object) -> bool:
    return isinstance(obj, _NODE_TYPES)


# --------------------------------------------------------------------------------------------
# Structural helpers


def ast_equal(a: object, b: object) -> bool:
    """Structural equality ignoring spans and number unit spelling (types must match exactly)."""
    return type(a) is type(b) and a == b


def children(node: Node) -> Iterator[Node]:
    """Direct child nodes in field order (tuples flattened, ``None`` and scalars skipped)."""
    for f in fields(node):  # type: ignore[arg-type]
        if f.name == "span":
            continue
        value = getattr(node, f.name)
        items = value if isinstance(value, tuple) else (value,)
        for item in items:
            if is_node(item):
                yield item


def walk(node: Node) -> Iterator[Node]:
    """Pre-order traversal of ``node`` and all its descendants."""
    stack: list[Node] = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(list(children(current))))
