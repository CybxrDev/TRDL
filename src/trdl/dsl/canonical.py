"""Canonical form of a TRDL rule: desugaring, canonical printer, rule hashes (spec M2 §11, P-5).

Invariants.

* **Desugared AST.** `desugar` maps a parsed `Rule` onto one canonical AST: bare forms are
  already keyed in the AST and exit sugar is already mapped by the parser; here aliases
  are resolved (``price`` -> ``close``), call arguments are bound to the registry signature with
  defaults made explicit (``sma(20)`` -> ``sma(close, 20)``), every §3 default is made explicit
  (``direction: long``, ``types: CS``, ``include_uncertain: no``, ``where: true``,
  ``rebalance: daily``, ``max_positions: 10``, ``max_position``, ``hold_rank = top``,
  ``max_gross: 100%``, ``benchmark: SPY``), ``and``/``or`` chains are left-associated (exact:
  Kleene logic is associative), bare literals whose meaning is fixed by their slot get that
  slot's unit (``stop: 0.03`` == ``stop: 3%``, ``max_hold: 5`` == ``max_hold: 5d``,
  ``within=2`` == ``within=2d``), universe type/ticker lists are sorted and de-duplicated and
  params are sorted by name. `desugar` is idempotent and never changes semantics.
* **M7 syntax (D-066 hash stability, M7 spec §1.1).** ``entry_short`` prints only when written
  (right after ``entry``); ``direction: long_short`` makes ``max_gross: 200%`` explicit (single-
  sided rules keep 100 %); the M7 portfolio keys are dropped by `desugar` when written at their
  default (``max_short_positions`` = ``max_positions``, ``hold_rank_short`` = short ``top``,
  ``net_target: 0%``, ``reweight: no``, ``reweight_band: 20%``) and printed only when set.
  Likewise drops ``sector_key: sic2``, ``hedge_ratio: beta(252)``, ``hedge_band: 2%``,
  ``vol_target ... using 63``, ``execution: next_open``, ``exit_execution`` = ``execution``
  and ``sic_hindsight: no`` (D-069 M-6: hindsight SIC is opt-in); ``sector_key`` /
  ``hedge_ratio`` / ``hedge_band`` without their parent key (``max_per_sector`` / ``hedge``)
  are dropped too (check reports them, E309).
* **Printer.** One fixed text per desugared AST (§11): section order of §3, keyed forms only,
  2-space indent, one key per line, minimal parentheses. Fraction literals print as ``%`` and
  sessions as ``<n>d`` because the dimension hint is semantic. A
  same-precedence *right* operand is always parenthesised (``a + (b + c)``): float ``+``/``*``
  are not associative, so dropping those parentheses would change the AST.
* **Round trip.** ``parse(canonical_full(r)) == desugar(r)`` (AST equality, spans ignored) and
  ``fmt(fmt(s)) == fmt(s)``.
* **Param integer-ness** depends on source spelling (``1.0`` is a float param, §3.1, check.py).
  Pass ``source`` whenever the rule came from text; float params then print with a decimal
  point (``lev = 1.0``) so the canonical text keeps the param type.
* **Hashes (P-5).** ``rule_body_hash = sha256(canonical_body)``: metadata (``name``,
  ``version``, ``description``), comments, whitespace, section order, aliases and unit spelling
  do not change it; any semantic edit does (D-023 trial counting, D-006 unlock-once-per-hash).
  `dsl_strategy_hash` is the M1 `strategy_hash` with ``name="dsl"``, ``version="dsl-v1"``,
  ``rule_text = canonical_body`` and the resolved params.
"""

from __future__ import annotations

import dataclasses
import decimal
import hashlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from trdl.config import EngineConfig
from trdl.dsl import ast as A
from trdl.dsl import functions as F
from trdl.dsl.lexer import KEYWORDS, decode_source
from trdl.dsl.parser import LIST_CALL, PORTFOLIO_KEYS, parse
from trdl.strategies.base import strategy_hash

DSL_STRATEGY_NAME = "dsl"
DSL_STRATEGY_VERSION = "dsl-v1"
METADATA_SECTIONS = ("name", "version", "description")

DEFAULT_TYPES = ("CS",)
DEFAULT_MAX_POSITIONS = 10
DEFAULT_REBALANCE = "daily"
DEFAULT_MAX_GROSS = 1.0
DEFAULT_MAX_GROSS_LONG_SHORT = 2.0  # P-M7-3 / D-067
DEFAULT_REWEIGHT_BAND = 0.20
DEFAULT_BENCHMARK = "SPY"
DEFAULT_SECTOR_KEY = "sic2"
DEFAULT_HEDGE_BAND = 0.02
DEFAULT_HEDGE_BETA_WINDOW = 252
DEFAULT_VOL_TARGET_WINDOW = 63
DEFAULT_EXECUTION = "next_open"
_MAX_POSITION_FLOOR = 0.10

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# --------------------------------------------------------------------------------------------
# Desugaring


def _frac(e: A.Expr) -> A.Expr:
    """A bare literal in a fraction slot (stop/target/trailing/size/max_position/max_gross)."""
    if isinstance(e, A.Number) and e.dim is None:
        return dataclasses.replace(e, dim="fraction", unit="%")
    return e


def _sessions(e: A.Expr) -> A.Expr:
    """A bare whole-number literal in a sessions slot (max_hold, ``within=``)."""
    if isinstance(e, A.Number) and e.dim is None and float(e.value).is_integer():
        return dataclasses.replace(e, dim="sessions", unit="d")
    return e


def _bind(spec: F.FunctionSpec, call: A.Call) -> dict[str, A.Expr] | None:
    """Mirror of the checker's argument binding; ``None`` when the call does not bind."""
    names = {a.name for a in spec.args}
    out: dict[str, A.Expr] = {}
    for kw in call.kwargs:
        if kw.name not in names or kw.name in out:
            return None
        out[kw.name] = kw.value
    cands = [a for a in spec.args if not a.keyword_only and a.name not in out]
    required = sum(1 for a in cands if a.default is None)
    if not required <= len(call.args) <= len(cands):
        return None
    extra = len(call.args) - required
    it = iter(call.args)
    for a in cands:
        if a.default is None:
            out[a.name] = next(it)
        elif extra > 0:
            out[a.name] = next(it)
            extra -= 1
    for a in spec.args:
        if a.name not in out:
            if a.default is None:
                return None
            out[a.name] = a.default
    return out


def _positional(spec: F.FunctionSpec, arg: F.Arg) -> bool:
    """Canonical call shape (as `FunctionSpec.signature`): optional args other than a leading
    one, and keyword-only args, are written as ``name=value``."""
    return not arg.keyword_only and (arg.default is None or arg is spec.args[0])


def _call(e: A.Call) -> A.Call:
    spec = F.FUNCTIONS.get(e.name)
    bound = _bind(spec, e) if spec is not None and spec.call_form else None
    if spec is None or bound is None:
        args = tuple(desugar_expr(a) for a in e.args)
        kwargs = tuple(dataclasses.replace(k, value=desugar_expr(k.value)) for k in e.kwargs)
        return dataclasses.replace(e, args=args, kwargs=kwargs)
    pos: list[A.Expr] = []
    kws: list[A.KwArg] = []
    for arg in spec.args:
        value = desugar_expr(bound[arg.name])
        if arg.kind == "sessions":
            value = _sessions(value)
        if arg.omit_default and arg.default is not None and A.ast_equal(value, arg.default):
            continue  # event-function: default of an argument added later is not spelled out
        if _positional(spec, arg):
            pos.append(value)
        else:
            kws.append(A.KwArg(arg.name, value, span=value.span))
    return dataclasses.replace(e, args=tuple(pos), kwargs=tuple(kws))


def _chain(e: A.And | A.Or) -> A.Expr:
    """Left-associate an ``and``/``or`` chain (iterative; exact for Kleene logic)."""
    kind = type(e)
    terms: list[A.Expr] = []
    stack: list[A.Expr] = [e]
    while stack:
        n = stack.pop()
        if type(n) is kind:
            stack.append(n.right)  # type: ignore[union-attr]
            stack.append(n.left)  # type: ignore[union-attr]
        else:
            terms.append(desugar_expr(n))
    out = terms[0]
    for t in terms[1:]:
        out = kind(out, t, span=out.span.merge(t.span))
    return out


def desugar_expr(e: A.Expr) -> A.Expr:
    """Canonical expression: aliases resolved, calls bound with explicit defaults, and/or
    left-associated. Unknown or ill-formed calls are kept as written (the checker reports)."""
    if isinstance(e, A.Ident):
        alias = F.ALIASES.get(e.name)
        return dataclasses.replace(e, name=alias) if alias else e
    if isinstance(e, A.Number | A.String | A.Bool):
        return e
    if isinstance(e, A.Call):
        return _call(e)
    if isinstance(e, A.Lag):
        return dataclasses.replace(e, expr=desugar_expr(e.expr), n=desugar_expr(e.n))
    if isinstance(e, A.Unary | A.Not):
        return dataclasses.replace(e, operand=desugar_expr(e.operand))
    if isinstance(e, A.Binary | A.Compare):
        return dataclasses.replace(e, left=desugar_expr(e.left), right=desugar_expr(e.right))
    if isinstance(e, A.And | A.Or):
        return _chain(e)
    raise TypeError(f"not an expression node: {type(e).__name__}")


def _opt(e: A.Expr | None, f: Callable[[A.Expr], A.Expr] = lambda x: x) -> A.Expr | None:
    return None if e is None else f(desugar_expr(e))


def _sorted_names(names: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted(set(names)))


def _default_max_position(max_positions: A.Expr) -> A.Expr | None:
    """§3.5 default ``max(1/max_positions, 10%)`` capped at 100 %, when it is a literal."""
    if not isinstance(max_positions, A.Number) or max_positions.value <= 0:
        return None  # a param or invalid value: left implicit (resolved downstream)
    value = min(1.0, max(1.0 / max_positions.value, _MAX_POSITION_FLOOR))
    return A.Number(value, "fraction", "%")


def _entry(e: A.Entry) -> A.Entry:
    rank = e.rank
    if rank is not None:
        rank = dataclasses.replace(rank, expr=desugar_expr(rank.expr), top=_opt(rank.top))
    return dataclasses.replace(e, when=desugar_expr(e.when), rank=rank)


def _unless_default(e: A.Expr | None, default: A.Expr | None) -> A.Expr | None:
    """``None`` when ``e`` is AST-equal to its (desugared) default: written-at-default keys
    hash like omitted ones (M7 spec §1.1)."""
    return None if e is not None and default is not None and A.ast_equal(e, default) else e


def _unless_value(e: A.Expr | None, default: float) -> A.Expr | None:
    """``None`` when ``e`` is the literal ``default`` (any unit spelling, e.g. ``0`` / ``0%``)."""
    return None if isinstance(e, A.Number) and float(e.value) == default else e


def desugar(rule: A.Rule) -> A.Rule:
    """The canonical AST of ``rule`` (see module docstring). Idempotent."""
    params = None
    if rule.params is not None and rule.params.decls:
        decls = tuple(sorted(rule.params.decls, key=lambda d: d.name))
        params = dataclasses.replace(rule.params, decls=decls)

    u = rule.universe or A.Universe()
    where = desugar_expr(u.where) if u.where is not None else A.Bool(True)
    universe = dataclasses.replace(
        u,
        types=_sorted_names(u.types) if u.types is not None else DEFAULT_TYPES,
        tickers=_sorted_names(u.tickers) if u.tickers is not None else None,
        include_uncertain=bool(u.include_uncertain),
        where=where,
        sic_hindsight=True if u.sic_hindsight else None,
    )

    entry = _entry(rule.entry)
    rank = entry.rank
    entry_short = _entry(rule.entry_short) if rule.entry_short is not None else None
    direction = rule.direction or "long"

    ex = rule.exit
    exit_ = dataclasses.replace(
        ex,
        stop=_opt(ex.stop, _frac),
        target=_opt(ex.target, _frac),
        trailing=_opt(ex.trailing, _frac),
        max_hold=_opt(ex.max_hold, _sessions),
        when=_opt(ex.when),
    )

    s = rule.size
    amount = _opt(s.amount, _frac) if s.kind not in ("equal", "weight") else _opt(s.amount)
    size = dataclasses.replace(s, amount=amount, using=_opt(s.using))

    p = rule.portfolio or A.Portfolio()
    max_positions = _opt(p.max_positions)
    if max_positions is None:
        max_positions = A.Number(float(DEFAULT_MAX_POSITIONS))
    max_position = _opt(p.max_position, _frac)
    if max_position is None:
        max_position = _default_max_position(max_positions)
    max_gross = _opt(p.max_gross, _frac)
    if max_gross is None:
        default_gross = (
            DEFAULT_MAX_GROSS_LONG_SHORT if direction == "long_short" else DEFAULT_MAX_GROSS
        )
        max_gross = A.Number(default_gross, "fraction", "%")
    hold_rank = _opt(p.hold_rank)
    if hold_rank is None and rank is not None:
        hold_rank = rank.top
    short_top = entry_short.rank.top if entry_short and entry_short.rank else None
    hedged = p.hedge is not None
    hedge_ratio = _opt(p.hedge_ratio) if hedged else None
    default_ratio = desugar_expr(A.Call("beta", (A.Number(float(DEFAULT_HEDGE_BETA_WINDOW)),)))
    vol_target = _opt(p.vol_target, _frac)
    execution = None if p.execution == DEFAULT_EXECUTION else p.execution
    exit_execution = p.exit_execution
    if exit_execution == (execution or DEFAULT_EXECUTION):
        exit_execution = None
    max_per_sector = _opt(p.max_per_sector)
    portfolio = dataclasses.replace(
        p,
        max_positions=max_positions,
        max_position=max_position,
        rebalance=p.rebalance or DEFAULT_REBALANCE,
        hold_rank=hold_rank,
        max_new_per_day=_opt(p.max_new_per_day),
        max_gross=max_gross,
        benchmark=p.benchmark or DEFAULT_BENCHMARK,
        max_short_positions=_unless_default(_opt(p.max_short_positions), max_positions),
        hold_rank_short=_unless_default(_opt(p.hold_rank_short), short_top),
        net_target=_unless_value(_opt(p.net_target, _frac), 0.0),
        reweight=True if p.reweight else None,
        reweight_band=_unless_value(_opt(p.reweight_band, _frac), DEFAULT_REWEIGHT_BAND),
        max_per_sector=max_per_sector,
        sector_key=(
            p.sector_key
            if max_per_sector is not None and p.sector_key != DEFAULT_SECTOR_KEY
            else None
        ),
        hedge_ratio=_unless_default(hedge_ratio, default_ratio),
        hedge_band=(
            _unless_value(_opt(p.hedge_band, _frac), DEFAULT_HEDGE_BAND) if hedged else None
        ),
        vol_target=vol_target,
        vol_target_window=(
            _unless_value(_opt(p.vol_target_window), DEFAULT_VOL_TARGET_WINDOW)
            if vol_target is not None
            else None
        ),
        execution=execution,
        exit_execution=exit_execution,
    )
    return dataclasses.replace(
        rule,
        entry=entry,
        entry_short=entry_short,
        exit=exit_,
        size=size,
        direction=direction,
        params=params,
        universe=universe,
        portfolio=portfolio,
    )


# --------------------------------------------------------------------------------------------
# Param integer-ness (mirrors check.py `_params`; needs the source spelling)


def float_params(rule: A.Rule, source: str | bytes | None = None) -> frozenset[str]:
    """Names of non-integer params that print with a decimal point.

    A param is integer-typed iff all its literals are integral, it is not a ``%``/``bp``
    param, and (when ``source`` is given) none of its literals is spelled with ``.`` or an
    exponent (§3.1, check.py). Sessions (``d``) params are always integers.
    """
    if rule.params is None:
        return frozenset()
    lines = decode_source(source).splitlines() if source is not None else None

    def decimal_text(n: A.Number) -> bool:
        s = n.span
        if lines is None or not 1 <= s.line <= len(lines) or s.line != s.end_line:
            return False
        text = lines[s.line - 1][s.col - 1 : s.end_col - 1]
        return "." in text or "e" in text.lower().rstrip("bdkm%")

    out: set[str] = set()
    for d in rule.params.decls:
        nums = [x for x in (d.default, d.lo, d.hi, d.step) if x is not None]
        if d.default.dim is not None:
            continue  # fraction params print as %, sessions as d: the unit fixes the type
        if not all(float(x.value).is_integer() for x in nums) or any(map(decimal_text, nums)):
            out.add(d.name)
    return frozenset(out)


# --------------------------------------------------------------------------------------------
# Printer

_PREC_OR, _PREC_AND, _PREC_NOT, _PREC_CMP, _PREC_SUM, _PREC_PROD, _PREC_UNARY = 1, 2, 3, 4, 5, 6, 7
_PREC_ATOM = 9


def _prec(e: A.Expr) -> int:
    if isinstance(e, A.Or):
        return _PREC_OR
    if isinstance(e, A.And):
        return _PREC_AND
    if isinstance(e, A.Not):
        return _PREC_NOT
    if isinstance(e, A.Compare):
        return _PREC_CMP
    if isinstance(e, A.Binary):
        return _PREC_SUM if e.op in ("+", "-") else _PREC_PROD
    if isinstance(e, A.Unary):
        return _PREC_UNARY
    if isinstance(e, A.Lag):
        return _PREC_ATOM - 1
    return _PREC_ATOM


def _decimal_text(value: float, scale: int = 1) -> str:
    """Exact decimal text of ``value * scale`` with ``value``'s shortest round-trip digits.

    The lexer scales the printed mantissa back exactly and rounds once, so the float is
    recovered bit for bit (``0.07`` -> ``7%`` -> 0.07).
    """
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        d = (decimal.Decimal(repr(float(value))) * scale).normalize()
    text = format(d, "f")
    return "0" if text in ("-0", "0") else text


def format_number(n: A.Number, *, float_style: bool = False) -> str:
    """Canonical literal: ``%`` for fractions, ``<n>d`` for sessions, integers without
    ``.0``; ``float_style`` keeps a decimal point (float-typed params)."""
    v = float(n.value)
    if n.dim == "fraction":
        return _decimal_text(v, 100) + "%"
    if n.dim == "sessions":
        return (str(int(v)) if v.is_integer() else _decimal_text(v)) + "d"
    if float_style:
        return repr(v)
    return str(int(v)) if v.is_integer() else repr(v)


def format_string(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _name(s: str) -> str:
    """A type code / ticker: bare when it lexes as a plain identifier, else quoted."""
    return s if _IDENT_RE.fullmatch(s) and s not in KEYWORDS else format_string(s)


def _wrap(e: A.Expr, min_prec: int) -> str:
    text = format_expr(e)
    return f"({text})" if _prec(e) < min_prec else text


def format_expr(e: A.Expr) -> str:
    """Canonical text of an expression (minimal parentheses; see module docstring)."""
    if isinstance(e, A.Number):
        return format_number(e)
    if isinstance(e, A.String):
        return format_string(e.value)
    if isinstance(e, A.Bool):
        return "true" if e.value else "false"
    if isinstance(e, A.Ident):
        return e.name
    if isinstance(e, A.Call):
        items = [format_expr(a) for a in e.args]
        items += [f"{k.name}={format_expr(k.value)}" for k in e.kwargs]
        if e.name == LIST_CALL:
            return "[" + ", ".join(items) + "]"
        return f"{e.name}({', '.join(items)})"
    if isinstance(e, A.Lag):
        return f"{_wrap(e.expr, _PREC_ATOM)}[{format_expr(e.n)}]"
    if isinstance(e, A.Unary):
        return "-" + _wrap(e.operand, _PREC_UNARY)
    if isinstance(e, A.Not):
        return "not " + _wrap(e.operand, _PREC_NOT)
    if isinstance(e, A.Compare):
        return f"{_wrap(e.left, _PREC_CMP + 1)} {e.op} {_wrap(e.right, _PREC_CMP + 1)}"
    if isinstance(e, A.Binary | A.And | A.Or):
        p = _prec(e)
        op = e.op if isinstance(e, A.Binary) else ("and" if isinstance(e, A.And) else "or")
        return f"{_wrap(e.left, p)} {op} {_wrap(e.right, p + 1)}"
    raise TypeError(f"not an expression node: {type(e).__name__}")


def _param_line(d: A.ParamDecl, floaty: bool) -> str:
    def num(n: A.Number) -> str:
        return format_number(n, float_style=floaty)

    text = f"{d.name} = {num(d.default)}"
    if d.lo is not None and d.hi is not None and d.step is not None:
        text += f" range {num(d.lo)}..{num(d.hi)} step {num(d.step)}"
    return text


def _block(header: str, keys: list[tuple[str, str]]) -> str:
    return "\n".join([f"{header}:", *(f"  {k}: {v}" for k, v in keys)])


def _size_text(s: A.Size) -> str:
    amount = format_expr(s.amount) if s.amount is not None else ""
    if s.kind == "equal":
        return "equal weight"
    if s.kind == "risk":
        return f"risk {amount} of equity"
    if s.kind == "target_vol":
        using = format_expr(s.using) if s.using is not None else ""
        return f"target_vol {amount} using {using}"
    if s.kind == "weight":
        return f"weight by {amount}"
    return f"{amount} of equity"


def _entry_block(header: str, e: A.Entry) -> str:
    keys = [("when", format_expr(e.when))]
    if e.rank is not None:
        top = f" top {format_expr(e.rank.top)}" if e.rank.top is not None else ""
        keys.append(("rank", f"{format_expr(e.rank.expr)} {e.rank.order}{top}"))
    return _block(header, keys)


def _sections(rule: A.Rule, floats: frozenset[str]) -> list[tuple[str, str]]:
    """``(section, text)`` in canonical order for an already desugared rule."""
    out: list[tuple[str, str]] = [("name", f"name: {rule.name}")]
    if rule.version is not None:
        out.append(("version", f"version: {format_string(rule.version)}"))
    if rule.description is not None:
        out.append(("description", f"description: {format_string(rule.description)}"))
    out.append(("direction", f"direction: {rule.direction or 'long'}"))
    if rule.params is not None and rule.params.decls:
        lines = [f"  {_param_line(d, d.name in floats)}" for d in rule.params.decls]
        out.append(("params", "\n".join(["params:", *lines])))

    u = rule.universe or A.Universe()
    keys: list[tuple[str, str]] = []
    if u.types is not None:
        keys.append(("types", ", ".join(map(_name, u.types))))
    if u.tickers is not None:
        keys.append(("tickers", ", ".join(map(_name, u.tickers))))
    if u.include_uncertain is not None:
        keys.append(("include_uncertain", "yes" if u.include_uncertain else "no"))
    if u.sic_hindsight is not None:
        keys.append(("sic_hindsight", "yes" if u.sic_hindsight else "no"))
    if u.where is not None:
        keys.append(("where", format_expr(u.where)))
    out.append(("universe", _block("universe", keys)))

    out.append(("entry", _entry_block("entry", rule.entry)))
    if rule.entry_short is not None:
        out.append(("entry_short", _entry_block("entry_short", rule.entry_short)))

    ex = rule.exit
    keys = [
        (k, format_expr(v))
        for k, v in (
            ("stop", ex.stop),
            ("target", ex.target),
            ("trailing", ex.trailing),
            ("max_hold", ex.max_hold),
            ("when", ex.when),
        )
        if v is not None
    ]
    out.append(("exit", _block("exit", keys)))
    out.append(("size", f"size: {_size_text(rule.size)}"))

    p = rule.portfolio
    if p is not None:
        keys = []
        values: dict[str, object] = {f.name: getattr(p, f.name) for f in dataclasses.fields(p)}
        for k in PORTFOLIO_KEYS:
            v = values[k]
            if isinstance(v, bool):
                keys.append((k, "yes" if v else "no"))
            elif isinstance(v, str):
                keys.append((k, _name(v) if k in ("benchmark", "hedge") else v))
            elif k == "vol_target" and v is not None and p.vol_target_window is not None:
                keys.append((k, f"{format_expr(v)} using {format_expr(p.vol_target_window)}"))  # type: ignore[arg-type]
            elif v is not None:
                keys.append((k, format_expr(v)))  # type: ignore[arg-type]
        out.append(("portfolio", _block("portfolio", keys)))
    return out


def _render(rule: A.Rule, source: str | bytes | None, with_metadata: bool) -> str:
    floats = float_params(rule, source)
    parts = [
        text
        for section, text in _sections(desugar(rule), floats)
        if with_metadata or section not in METADATA_SECTIONS
    ]
    return "\n".join(parts) + "\n"


def canonical_full(rule: A.Rule, source: str | bytes | None = None) -> str:
    """Canonical text including metadata; ``parse`` of it is AST-equal to ``desugar(rule)``."""
    return _render(rule, source, with_metadata=True)


def canonical_body(rule: A.Rule, source: str | bytes | None = None) -> str:
    """Canonical text without ``name``/``version``/``description`` (the hashed identity, P-5)."""
    return _render(rule, source, with_metadata=False)


def fmt(source: str | bytes) -> str:
    """``rule fmt``: parse (raises `RuleErrors`) and print the canonical full text."""
    return canonical_full(parse(source), source)


# --------------------------------------------------------------------------------------------
# Hashes


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rule_body_hash(rule: A.Rule, source: str | bytes | None = None) -> str:
    """``sha256(canonical_body)``: param-value aware via the declared defaults, independent of
    overrides, metadata, comments, whitespace, section order, aliases and unit spelling."""
    return sha256_text(canonical_body(rule, source))


def research_family(rule: A.Rule) -> str:
    """Default research family = the display name (informational only, D-023)."""
    return rule.name


@dataclass(frozen=True, slots=True)
class _DslIdentity:
    """The `Strategy` fields `strategy_hash` reads, fixed per P-5."""

    rule_text: str
    params: Mapping[str, Any]
    name: str = DSL_STRATEGY_NAME
    version: str = DSL_STRATEGY_VERSION


def dsl_strategy_hash(
    body: str,
    params: Mapping[str, int | float],
    engine_cfg: EngineConfig,
    *,
    off_grid: bool = False,
) -> str:
    """M1 `strategy_hash` for a DSL rule (P-5): ``name="dsl"``, ``version="dsl-v1"``,
    ``rule_text = body`` (a `canonical_body`), ``params`` = resolved param values (plus
    ``"_off_grid": true`` when an override is off the grid), engine config."""
    resolved: dict[str, Any] = dict(sorted(params.items()))
    if off_grid:
        resolved["_off_grid"] = True
    return strategy_hash(_DslIdentity(body, resolved), engine_cfg)  # type: ignore[arg-type]


__all__ = [
    "DSL_STRATEGY_NAME",
    "DSL_STRATEGY_VERSION",
    "canonical_body",
    "canonical_full",
    "desugar",
    "desugar_expr",
    "dsl_strategy_hash",
    "float_params",
    "fmt",
    "format_expr",
    "format_number",
    "research_family",
    "rule_body_hash",
]
