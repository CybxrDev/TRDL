"""Semantic validation, dimensions, static lookahead check and warmup (spec M2 §7).

Phases (§7), all run on a parsed `Rule`; every problem is collected (errors capped at
`MAX_ERRORS`), then sorted by position:

1. structure (what the parser cannot see): E307 no exit rule, E205 rank+top needed for
   rebalancing, E309 `size: risk` without `exit.stop`, E505 duplicate/shadowing params;
2. names & signatures: E301 (difflib hint), E302 (shows the signature), E303 windows;
3. dimensions (§4.2): E304, E308 for non-boolean conditions, E309 for out-of-range constants;
4. lookahead (static): E401 lags, E402/E403 position state; registry is lookback-only
   (`functions._validate_registry` at import); unknown AST node kinds raise ``TypeError``;
5. params (§3.1): E501..E505, override validation;
6. warmup inference: ``L(node)`` in bars, windows that are params use the **max of the grid**
   (and of an off-grid override) so every sweep point shares one warmup;
7. warnings W101..W105.

Invariants: nothing is evaluated as Python; the checker only reads the AST and the registry.
Parse errors stop before the semantic phases (`check_source`).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from trdl.dsl import ast as A
from trdl.dsl import functions as F
from trdl.dsl.errors import (
    E205,
    E301,
    E302,
    E303,
    E304,
    E305,
    E307,
    E308,
    E309,
    E311,
    E312,
    E401,
    E402,
    E403,
    E410,
    E501,
    E502,
    E503,
    E504,
    E505,
    NO_SPAN,
    W101,
    W102,
    W103,
    W104,
    W105,
    W110,
    W111,
    Diagnostic,
    RuleErrors,
    Span,
    diag,
    did_you_mean,
    sort_diagnostics,
)
from trdl.dsl.parser import LIST_CALL, parse_expr, parse_partial

MAX_ERRORS = 20
GRID_EPS = 1e-9
_MAX_COMBOS = 729  # cap on param-extreme combinations when range-checking constants

Value = int | float

# --------------------------------------------------------------------------------------------
# Report


@dataclass(frozen=True, slots=True)
class ParamInfo:
    """A declared param after validation. ``grid`` is ``(default,)`` when there is no range."""

    name: str
    default: Value
    value: Value  # resolved: override if given, else default
    grid: tuple[Value, ...]
    is_int: bool
    dim: str  # functions.LIT | FRAC | SESSIONS (dimension of the default literal)
    ranged: bool
    off_grid: bool = False
    span: Span = NO_SPAN

    @property
    def window_max(self) -> Value:
        """Largest value the param can take in this run family (grid max or override)."""
        return max(*self.grid, self.value)

    @property
    def window_min(self) -> Value:
        return min(*self.grid, self.value)


@dataclass(frozen=True, slots=True)
class CheckReport:
    diagnostics: list[Diagnostic]
    params: dict[str, ParamInfo] = field(default_factory=dict)
    warmup_bars: int = 0
    uses_events: bool = False
    of_tickers: tuple[str, ...] = ()

    @property
    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.is_error]

    @property
    def warnings(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if not d.is_error]

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def off_grid(self) -> bool:
        return any(p.off_grid for p in self.params.values())

    def resolved_params(self) -> dict[str, Value]:
        """Param name → resolved value (sorted by name); ``_off_grid: True`` when set (§3.1)."""
        out: dict[str, Value] = {k: self.params[k].value for k in sorted(self.params)}
        if self.off_grid:
            out["_off_grid"] = True
        return out

    def warmup_sessions(self, feature_max_span_sessions: int = 30) -> int:
        """§7.6: ``max(cfg.feature_max_span_sessions − 1, ceil(1.5·(warmup_bars + 1)))``."""
        return warmup_sessions(self.warmup_bars, feature_max_span_sessions)

    def raise_on_error(self) -> None:
        if self.errors:
            raise RuleErrors(self.diagnostics)


def warmup_sessions(warmup_bars: int, feature_max_span_sessions: int = 30) -> int:
    return max(feature_max_span_sessions - 1, math.ceil(1.5 * (warmup_bars + 1)))


# --------------------------------------------------------------------------------------------
# Public API


def check(
    rule: A.Rule,
    *,
    source: str | None = None,
    overrides: Mapping[str, str | Value] | None = None,
    off_grid: bool = False,
    known_tickers: Iterable[str] | None = None,
    events_available: bool = False,
) -> CheckReport:
    """Run phases 1–7 on a parsed rule.

    ``source`` (the rule text) lets param integer detection see decimal points (``1.0`` is a
    float param, §3.1); without it a param is integer iff all its values are integral.
    ``overrides`` (``--param k=v``; strings are parsed as number literals with units) must be
    on the grid unless ``off_grid``. ``known_tickers`` enables W105 for ``of()`` tickers.
    ``events_available`` (EDGAR event tables exist, `trdl.edgar.provider.
    edgar_events_available`) suppresses W104; argument types/dimensions are checked either way.
    """
    c = _Checker(rule, source, overrides or {}, off_grid, known_tickers, events_available)
    return c.run()


def check_source(
    source: str | bytes,
    *,
    overrides: Mapping[str, str | Value] | None = None,
    off_grid: bool = False,
    known_tickers: Iterable[str] | None = None,
    events_available: bool = False,
) -> CheckReport:
    """Parse then check; parse errors are returned alone (semantic phases are skipped)."""
    parsed = parse_partial(source)
    if parsed.rule is None or any(d.is_error for d in parsed.diagnostics):
        return CheckReport(parsed.diagnostics)
    text = source if isinstance(source, str) else source.decode("utf-8")
    report = check(
        parsed.rule,
        source=text.removeprefix("﻿"),
        overrides=overrides,
        off_grid=off_grid,
        known_tickers=known_tickers,
        events_available=events_available,
    )
    if not parsed.diagnostics:
        return report
    merged = sort_diagnostics([*parsed.diagnostics, *report.diagnostics])
    return CheckReport(
        merged, report.params, report.warmup_bars, report.uses_events, report.of_tickers
    )


# --------------------------------------------------------------------------------------------
# Expression context


@dataclass(frozen=True, slots=True)
class _Ctx:
    section: str
    state_ok: bool = False  # position state allowed (exit.when only)
    windowed: bool = False  # inside a lag / windowed / cross-sectional function
    in_of: bool = False  # inside of(...)


_NODE_TYPES = (
    A.Number, A.String, A.Bool, A.Ident, A.Call, A.Lag, A.Unary, A.Binary, A.Compare, A.Not,
    A.And, A.Or,
)  # fmt: skip

_SUGAR_HINTS = {
    "loss": "'loss' is exit sugar only ('exit: loss > 3%'); inside when use 'gain < -3%'",
    "drawdown": "'drawdown' is exit sugar only ('exit: drawdown > 10%' → trailing: 10%)",
}


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(float(v))


class _Checker:
    def __init__(
        self,
        rule: A.Rule,
        source: str | None,
        overrides: Mapping[str, str | Value],
        off_grid: bool,
        known_tickers: Iterable[str] | None,
        events_available: bool = False,
    ) -> None:
        self.rule = rule
        self.events_available = events_available
        self.lines = source.splitlines() if source is not None else None
        self.overrides = overrides
        self.allow_off_grid = off_grid
        self.known = frozenset(known_tickers) if known_tickers is not None else None
        self.diags: list[Diagnostic] = []
        self.params: dict[str, ParamInfo] = {}
        self.used: set[str] = set()
        self.warmup = 0
        self.event_spans: list[Span] = []
        self.of_tickers: list[tuple[str, Span]] = []

    def err(self, code: str, span: Span, message: str | None = None, hint: str | None = None):
        self.diags.append(diag(code, span, message, hint))

    # ---------------------------------------------------------------- driver
    def run(self) -> CheckReport:
        r = self.rule
        self._params()
        self._overrides()
        if r.universe is not None and r.universe.where is not None:
            self._condition(r.universe.where, _Ctx("universe"), "universe condition")
        self._condition(r.entry.when, _Ctx("entry"), "entry condition")
        if r.entry.rank is not None:
            self._rank(r.entry.rank)
        if r.entry_short is not None:
            self._condition(r.entry_short.when, _Ctx("entry_short"), "entry_short condition")
            if r.entry_short.rank is not None:
                self._rank(r.entry_short.rank)
        self._exit(r.exit)
        self._size(r.size)
        self._portfolio(r)
        self._warnings()
        errors = sort_diagnostics(d for d in self.diags if d.is_error)[:MAX_ERRORS]
        warnings = [d for d in self.diags if not d.is_error]
        return CheckReport(
            sort_diagnostics([*errors, *warnings]),
            dict(self.params),
            self.warmup,
            bool(self.event_spans),
            tuple(dict.fromkeys(t for t, _ in self.of_tickers)),
        )

    # ---------------------------------------------------------------- phase 5: params
    def _is_decimal_text(self, n: A.Number) -> bool:
        s = n.span
        if self.lines is None or s.line < 1 or s.line > len(self.lines) or s.line != s.end_line:
            return False
        text = self.lines[s.line - 1][s.col - 1 : s.end_col - 1]
        return "." in text or "e" in text.lower().rstrip("bdkm%")

    def _params(self) -> None:
        if self.rule.params is None:
            return
        for d in self.rule.params.decls:
            if d.name in self.params:
                first = self.params[d.name].span.line
                self.err(E505, d.span, f"duplicate param '{d.name}' (first at line {first})")
                continue
            if d.name in F.FUNCTIONS or d.name in F.RESERVED:
                self.err(E505, d.span, f"param '{d.name}' shadows a built-in name")
                continue
            nums = [x for x in (d.default, d.lo, d.hi, d.step) if x is not None]
            dims = {x.dim for x in nums}
            ok = True
            if len(dims) > 1:
                kinds = ", ".join(sorted("number" if k is None else k for k in dims))
                self.err(E504, d.span, f"param '{d.name}' mixes unit kinds ({kinds})")
                ok = False
            dim = {None: F.LIT, "fraction": F.FRAC, "sessions": F.SESSIONS}[d.default.dim]
            is_int = (
                all(float(x.value).is_integer() for x in nums)
                and d.default.dim != "fraction"
                and not any(self._is_decimal_text(x) for x in nums)
            )
            conv = int if is_int else float
            default = conv(d.default.value)
            grid: tuple[Value, ...] = (default,)
            ranged = d.step is not None
            if ranged and ok:
                assert d.lo is not None and d.hi is not None and d.step is not None
                lo, hi, step = d.lo.value, d.hi.value, d.step.value
                if step <= 0:
                    self.err(E503, d.step.span, f"param '{d.name}': step must be > 0")
                elif not lo <= d.default.value <= hi:
                    self.err(
                        E501,
                        d.default.span,
                        f"param '{d.name}': need lo <= default <= hi, got "
                        f"{_fmt(lo)} <= {_fmt(d.default.value)} <= {_fmt(hi)}",
                    )
                elif not _on_grid(d.default.value, lo, step):
                    self.err(
                        E502,
                        d.default.span,
                        f"param '{d.name}': default {_fmt(d.default.value)} not on grid "
                        f"{_fmt(lo)}..{_fmt(hi)} step {_fmt(step)}",
                    )
                else:
                    grid = _grid(lo, hi, step, is_int)
            self.params[d.name] = ParamInfo(
                d.name, default, default, grid, is_int, dim, ranged, span=d.span
            )

    def _overrides(self) -> None:
        for name, raw in self.overrides.items():
            p = self.params.get(name)
            if p is None:
                self.err(
                    E505, NO_SPAN, f"override for unknown param '{name}'",
                    did_you_mean(name, self.params),
                )  # fmt: skip
                continue
            value, dim = _override_value(raw)
            if value is None:
                self.err(E505, NO_SPAN, f"override {name}={raw!r}: not a number literal")
                continue
            if dim is not None and dim != p.dim:
                want = F.display_dim(p.dim) if p.dim != F.FRAC else "fraction (%)"
                self.err(E504, NO_SPAN, f"override {name}={raw}: unit kind differs from {want}")
                continue
            if p.is_int and not float(value).is_integer():
                self.err(E505, NO_SPAN, f"override {name}={raw}: param '{name}' is an integer")
                continue
            value = int(value) if p.is_int else float(value)
            on = any(abs(value - g) <= GRID_EPS * max(1.0, abs(g)) for g in p.grid)
            if not on and not self.allow_off_grid:
                self.err(
                    E502, NO_SPAN, f"override {name}={raw} is not on the param grid",
                    "pass --off-grid to run it anyway (logged as _off_grid)",
                )  # fmt: skip
                continue
            self.params[name] = _replace(p, value=value, off_grid=not on)

    # ---------------------------------------------------------------- constants
    def _const_values(self, e: A.Expr) -> list[float] | None:
        """Values of a constant expression over the extremes of its params (None: not const)."""
        names: list[str] = []
        for n in A.walk(e):
            if isinstance(n, A.Ident):
                if n.name not in self.params:
                    return None
                names.append(n.name)
            elif not isinstance(n, A.Number | A.Unary | A.Binary):
                return None
        names = sorted(set(names))
        choices = [
            sorted({float(p.window_min), float(p.window_max), float(p.value)})
            for p in (self.params[n] for n in names)
        ]
        out: list[float] = []
        for i, combo in enumerate(itertools.product(*choices)):
            if i >= _MAX_COMBOS:
                break
            v = _eval_const(e, dict(zip(names, combo, strict=True)))
            if v is not None:
                out.append(v)
        return out

    def _int_const(
        self, e: A.Expr, what: str, code: str, minimum: int, *, sessions_ok: bool = False
    ) -> int | None:
        """Integer constant (literal or integer param) ≥ minimum; returns the max value."""
        hint = None
        if isinstance(e, A.Number):
            bad_dim = e.dim == "fraction" or (e.dim == "sessions" and not sessions_ok)
            if not bad_dim and float(e.value).is_integer() and e.value >= minimum:
                return int(e.value)
            if e.dim == "sessions" and not sessions_ok:
                hint = f"windows count bars: write {_fmt(e.value)}, not {_fmt(e.value)}d"
        elif isinstance(e, A.Ident) and e.name in self.params:
            p = self.params[e.name]
            self.used.add(e.name)
            dim_ok = p.dim == F.LIT or (p.dim == F.SESSIONS and sessions_ok)
            if p.is_int and dim_ok and p.window_min >= minimum:
                return int(p.window_max)
            if not p.is_int:
                hint = f"param '{e.name}' is not an integer param"
            elif dim_ok:
                hint = f"param '{e.name}' can take {_fmt(p.window_min)} (grid minimum)"
        else:
            self._mark_used(e)
        self.err(code, e.span, f"{what} must be an integer literal or integer param >= {minimum}",
                 hint)  # fmt: skip
        return None

    def _mark_used(self, e: A.Expr) -> None:
        for n in A.walk(e):
            if isinstance(n, A.Ident) and n.name in self.params:
                self.used.add(n.name)

    # ---------------------------------------------------------------- expressions
    def _expr(self, e: A.Expr, ctx: _Ctx) -> tuple[str | None, int]:
        """Type an expression: (dimension or None after a reported error, warmup bars)."""
        if not isinstance(e, _NODE_TYPES):
            raise TypeError(f"AST node kind outside the registry: {type(e).__name__}")
        if isinstance(e, A.Number):
            return {None: F.LIT, "fraction": F.FRAC, "sessions": F.SESSIONS}[e.dim], 0
        if isinstance(e, A.String):
            return F.STRING, 0
        if isinstance(e, A.Bool):
            return F.BOOL, 0
        if isinstance(e, A.Ident):
            return self._ident(e, ctx)
        if isinstance(e, A.Call):
            return self._call(e, ctx)
        if isinstance(e, A.Lag):
            n = self._lag_n(e.n)
            inner = _replace_ctx(ctx, windowed=True)
            dim, lx = self._expr(e.expr, inner)
            if dim in (F.STRING, F.LIST):
                self.err(E304, e.span, f"cannot lag a {dim}")
                return None, 0
            return dim, lx + (n or 0)
        if isinstance(e, A.Unary):
            dim, lx = self._expr(e.operand, ctx)
            if dim is not None and dim not in F.NUMERIC:
                self.err(E304, e.span, f"dimension mismatch: cannot negate {dim}")
                return None, lx
            return dim, lx
        if isinstance(e, A.Binary):
            (a, la), (b, lb) = self._expr(e.left, ctx), self._expr(e.right, ctx)
            if a is None or b is None:
                return None, max(la, lb)
            dim = _arith(e.op, a, b)
            if dim is None:
                self.err(E304, e.span, _mismatch(e.op, a, b, e.left, e.right))
            elif e.op == "*" and {a, b} == {F.PRICE, F.SHARES}:
                self._w111(e, e.left if a == F.SHARES else e.right)
            return dim, max(la, lb)
        if isinstance(e, A.Compare):
            (a, la), (b, lb) = self._expr(e.left, ctx), self._expr(e.right, ctx)
            if a is not None and b is not None and not _comparable(e.op, a, b):
                self.err(E304, e.span, _mismatch(e.op, a, b, e.left, e.right))
                return None, max(la, lb)
            return (F.BOOL if a is not None and b is not None else None), max(la, lb)
        if isinstance(e, A.Not):
            dim, lx = self._expr(e.operand, ctx)
            return self._logic("not", [(dim, e.operand)]), lx
        assert isinstance(e, A.And | A.Or)
        (a, la), (b, lb) = self._expr(e.left, ctx), self._expr(e.right, ctx)
        op = "and" if isinstance(e, A.And) else "or"
        return self._logic(op, [(a, e.left), (b, e.right)]), max(la, lb)

    def _logic(self, op: str, operands: list[tuple[str | None, A.Expr]]) -> str | None:
        ok = True
        for dim, node in operands:
            if dim is None:
                ok = False
            elif dim != F.BOOL:
                self.err(E304, node.span, f"'{op}' needs true/false operands, got {_disp(dim)}")
                ok = False
        return F.BOOL if ok else None

    def _lag_n(self, n: A.Expr) -> int | None:
        msg = None
        if isinstance(n, A.Number) and n.dim is None and float(n.value).is_integer():
            if n.value >= 1:
                return int(n.value)
        elif isinstance(n, A.Ident) and n.name in self.params:
            p = self.params[n.name]
            self.used.add(n.name)
            if p.is_int and p.dim == F.LIT and p.window_min >= 1:
                return int(p.window_max)
            msg = f"lag param '{n.name}' must be an integer param >= 1"
        else:
            self._mark_used(n)
        self.err(E401, n.span, msg)
        return None

    def _ident(self, e: A.Ident, ctx: _Ctx) -> tuple[str | None, int]:
        name = e.name
        if name in self.params:
            self.used.add(name)
            return self.params[name].dim, 0
        if name in F.RESERVED:
            self.err(E305, e.span, f"'{name}' is reserved: {F.RESERVED[name]}")
            return None, 0
        spec = F.FUNCTIONS.get(name)
        if spec is None:
            cands = [*self.params, *F.IDENT_NAMES]
            hint = _SUGAR_HINTS.get(name) or did_you_mean(name, cands)
            self.err(E301, e.span, f"unknown identifier '{name}'", hint)
            return None, 0
        if spec.call_form:
            self.err(E302, e.span, f"'{name}' is a function: {spec.signature()}")
            return None, 0
        if spec.category == "state":
            if not ctx.state_ok:
                self.err(E402, e.span, f"'{name}' (position state) is only available inside "
                         "exit.when")  # fmt: skip
                return None, 0
            if ctx.windowed or ctx.in_of:
                self.err(E403, e.span, f"position state '{name}' cannot be windowed, lagged, "
                         "cross-sectional or used inside of()")  # fmt: skip
                return None, 0
        if spec.category == "event":  # sic / sic2 / sic3: W104 like event calls
            self.event_spans.append(e.span)
        return spec.result, spec.warmup({})

    def _call(self, e: A.Call, ctx: _Ctx) -> tuple[str | None, int]:
        name = e.name
        if name == LIST_CALL:
            self.err(E302, e.span, "a list [...] is only allowed as a list argument (items=[...])")
            return None, 0
        if name in F.RESERVED:
            self.err(E305, e.span, f"'{name}' is reserved: {F.RESERVED[name]}")
            return None, 0
        spec = F.FUNCTIONS.get(name)
        if spec is None:
            self.err(E301, e.span, f"unknown function '{name}'", did_you_mean(name, F.CALL_NAMES))
            for a in (*e.args, *(k.value for k in e.kwargs)):
                self._mark_used(a)
            return None, 0
        if not spec.call_form:
            self.err(E302, e.span, f"'{name}' takes no arguments; write '{name}' without "
                     "parentheses")  # fmt: skip
            return None, 0
        if spec.category == "xs" and ctx.in_of:
            self.err(E302, e.span, f"of(): the inner expression cannot use cross-sectional "
                     f"function '{name}'")  # fmt: skip
            return None, 0
        if spec.category == "event" and ctx.in_of:
            self.err(E302, e.span, f"of(): the inner expression cannot use event '{name}'")
            return None, 0
        bound = self._bind(spec, e)
        if bound is None:
            return None, 0
        if spec.category == "event":
            self.event_spans.append(e.span)
        inner = ctx
        if spec.windowed or spec.category == "xs":
            inner = _replace_ctx(ctx, windowed=True)
        if spec.category == "of":
            inner = _replace_ctx(ctx, in_of=True)
        dims: dict[str, str | None] = {}
        windows: dict[str, int] = {}
        warm = 0
        failed = False
        for arg in spec.args:
            node = bound[arg.name]
            where = f"{name}({arg.name})"
            if arg.kind == "expr" and spec.category == "xs" and arg.name == "by":
                bad = self._by_violation(node)
                if bad is not None:
                    self._mark_used(node)
                    self.err(E410, bad.span, f"{where}: the group key cannot use "
                             f"{_by_what(bad)}")  # fmt: skip
                    failed = True
                    continue
            if arg.kind == "expr":
                dim, lx = self._expr(node, inner)
                warm = max(warm, lx)
                if dim is None:
                    failed = True
                elif arg.dims is not None and dim not in arg.dims:
                    want = " or ".join(sorted({_disp(d) for d in arg.dims}))
                    self.err(E304, node.span, f"{where}: expected {want}, got {_disp(dim)}")
                    failed = True
                dims[arg.name] = dim
            elif arg.kind in ("window", "sessions"):
                code = E303
                v = self._int_const(node, where, code, arg.min, sessions_ok=arg.kind == "sessions")
                if v is None:
                    failed = True
                elif arg.max is not None and v > arg.max:
                    self.err(E303, node.span, f"{where} must be at most {arg.max} sessions, "
                             f"got {v}")  # fmt: skip
                    failed = True
                else:
                    windows[arg.name] = v
            elif arg.kind == "string":
                if not isinstance(node, A.String):
                    self._mark_used(node)
                    self.err(E302, node.span, f"{where} must be a string literal like \"SPY\"",
                             f"signature: {spec.signature()}")  # fmt: skip
                    failed = True
                elif arg.choices is not None and node.value not in arg.choices:
                    opts = ", ".join(f'"{c}"' for c in arg.choices)
                    self.err(E302, node.span, f"{where} must be one of {opts}, "
                             f'got "{node.value}"', f"signature: {spec.signature()}")  # fmt: skip
                    failed = True
                elif spec.category == "of":
                    self.of_tickers.append((node.value, node.span))
            elif arg.kind == "flag":
                if not isinstance(node, A.Bool):
                    self._mark_used(node)
                    self.err(E302, node.span, f"{where} must be true or false",
                             f"signature: {spec.signature()}")  # fmt: skip
                    failed = True
            elif arg.kind == "list":
                ok = isinstance(node, A.Call) and node.name == LIST_CALL and not node.kwargs
                ok = ok and all(isinstance(x, A.String) for x in node.args)  # type: ignore[union-attr]
                if not ok:
                    self._mark_used(node)
                    self.err(E302, node.span, f'{where} must be a list of strings like ["2.02"]')
                    failed = True
            else:  # const
                vals = self._const_values(node)
                self._mark_used(node)
                dim, _ = self._expr(node, ctx)
                if vals is None:
                    self.err(E309, node.span, f"{where} must be a constant (literal or param)")
                    failed = True
                elif dim is not None and arg.dims and not _comparable("==", dim, *arg.dims):
                    want = " or ".join(sorted(arg.dims))
                    self.err(E304, node.span, f"{where}: expected {want}, got {_disp(dim)}")
                    failed = True
                elif arg.open_range is not None:
                    lo, hi = arg.open_range
                    bad = next((v for v in vals if not lo < v < hi), None)
                    if bad is not None:
                        self.err(E309, node.span, f"{where} must be in ({_fmt(lo)}, {_fmt(hi)}), "
                                 f"got {_fmt(bad)}")  # fmt: skip
                        failed = True
        if failed:
            return None, warm
        if spec.same:
            a, b = (dims[s] for s in spec.same)
            assert a is not None and b is not None
            unified = _unify(a, b)
            if unified is None:
                self.err(E304, e.span, f"{name}(): {', '.join(spec.same)} must have the same "
                         f"dimension, got {_disp(a)} and {_disp(b)}")  # fmt: skip
                return None, warm
            for s in spec.same:
                dims[s] = unified
        result = spec.result
        if result.startswith("="):
            result = dims[result[1:]] or F.NUMBER
        return result, warm + spec.warmup(windows)

    def _by_violation(self, node: A.Expr) -> A.Expr | None:
        """First cross-sectional call or position-state identifier inside a `by=` key (E410)."""
        for n in A.walk(node):
            if isinstance(n, A.Call):
                spec = F.FUNCTIONS.get(n.name)
                if spec is not None and spec.category == "xs":
                    return n
            elif isinstance(n, A.Ident) and n.name not in self.params:
                spec = F.FUNCTIONS.get(n.name)
                if spec is not None and spec.category == "state":
                    return n
        return None

    def _bind(self, spec: F.FunctionSpec, e: A.Call) -> dict[str, A.Expr] | None:
        sig = f"signature: {spec.signature()}"
        names = {a.name for a in spec.args}
        out: dict[str, A.Expr] = {}
        for kw in e.kwargs:
            if kw.name not in names:
                self.err(E302, kw.span, f"{spec.name}(): unknown keyword '{kw.name}'",
                         did_you_mean(kw.name, names) or sig)  # fmt: skip
                return None
            if kw.name in out:
                self.err(E302, kw.span, f"{spec.name}(): '{kw.name}' given twice", sig)
                return None
            out[kw.name] = kw.value
        cands = [a for a in spec.args if not a.keyword_only and a.name not in out]
        required = sum(1 for a in cands if a.default is None)
        given = list(e.args)
        if not required <= len(given) <= len(cands):
            n = len(given)
            self.err(E302, e.span, f"{spec.name}() takes {_arity(cands, required)} positional "
                     f"argument(s), got {n}", sig)  # fmt: skip
            return None
        extra = len(given) - required
        it = iter(given)
        for a in cands:
            if a.default is None:
                out[a.name] = next(it)
            elif extra > 0:
                out[a.name] = next(it)
                extra -= 1
        for a in spec.args:
            if a.name not in out:
                if a.default is None:
                    self.err(E302, e.span, f"{spec.name}(): missing argument '{a.name}'", sig)
                    return None
                out[a.name] = a.default
        return out

    # ---------------------------------------------------------------- sections
    def _typed(self, e: A.Expr, ctx: _Ctx) -> str | None:
        dim, lx = self._expr(e, ctx)
        self.warmup = max(self.warmup, lx)
        return dim

    def _condition(self, e: A.Expr, ctx: _Ctx, what: str) -> None:
        dim = self._typed(e, ctx)
        if dim is not None and dim != F.BOOL:
            self.err(E308, e.span, f"{what} must be true/false, got {_disp(dim)}")

    def _rank(self, rank: A.Rank) -> None:
        dim = self._typed(rank.expr, _Ctx("rank"))
        if dim is not None and dim not in (F.NUMBER, F.PRICE, F.DOLLARS, F.LIT, F.FRAC):
            self.err(E304, rank.expr.span, f"rank score must be a number, price or dollars, got "
                     f"{_disp(dim)}")  # fmt: skip
        if rank.top is not None:
            self._int_const(rank.top, "rank top", E303, 1)

    def _fraction_const(self, e: A.Expr, what: str, lo_open: bool, hi_closed: bool) -> None:
        vals = self._const_values(e)
        if vals is None:
            return
        hi = "1]" if hi_closed else "1)"
        for v in vals:
            ok = (v > 0 if lo_open else v >= 0) and (v <= 1 if hi_closed else v < 1)
            if not ok:
                self.err(E309, e.span, f"{what} must be in (0, {hi}, got {_fmt(v)}")
                return

    def _exit(self, ex: A.Exit) -> None:
        if all(getattr(ex, k) is None for k in ("stop", "target", "trailing", "max_hold", "when")):
            self.err(E307, ex.span)
        for key in ("stop", "target", "trailing"):
            e = getattr(ex, key)
            if e is None:
                continue
            dim = self._typed(e, _Ctx(f"exit.{key}"))
            if dim is None:
                continue
            if dim in F.NUMBER_LIKE:
                self._fraction_const(e, f"exit {key} fraction", True, False)
            elif dim != F.PRICE:
                self.err(E304, e.span, f"exit {key} must be a fraction (e.g. 3%) or a price "
                         f"distance (e.g. 2 * atr(14)), got {_disp(dim)}")  # fmt: skip
        if ex.max_hold is not None:
            dim = self._typed(ex.max_hold, _Ctx("exit.max_hold"))
            if dim is not None and dim not in (F.SESSIONS, F.LIT):
                self.err(E304, ex.max_hold.span, f"max_hold must be sessions (e.g. 5d), got "
                         f"{_disp(dim)}")  # fmt: skip
            elif dim is not None:
                # M7 §7.2: 0d (pure overnight hold) only with next_close entry, next_open exit
                p = self.rule.portfolio or A.Portfolio()
                execution = p.execution or "next_open"
                overnight = (execution, p.exit_execution or execution) == (
                    "next_close", "next_open")  # fmt: skip
                low = 0 if overnight else 1
                vals = self._const_values(ex.max_hold)
                if vals is None or any(not v.is_integer() or v < low for v in vals):
                    hint = None
                    if not overnight and vals is not None and min(vals) == 0:
                        hint = ("max_hold: 0d needs execution: next_close and "
                                "exit_execution: next_open")  # fmt: skip
                    self.err(E309, ex.max_hold.span, "max_hold must be a constant whole number "
                             f"of sessions >= {low}", hint)  # fmt: skip
        if ex.when is not None:
            self._condition(ex.when, _Ctx("exit.when", state_ok=True), "exit condition")

    def _size(self, s: A.Size) -> None:
        if s.kind == "weight" and s.amount is not None:
            dim = self._typed(s.amount, _Ctx("size"))
            if dim is not None and dim not in F.NUMBER_LIKE | {F.DOLLARS}:
                self.err(E304, s.amount.span, f"weight by must be a number or dollars (e.g. "
                         f"close * shares_outstanding), got {_disp(dim)}")  # fmt: skip
        elif s.amount is not None:
            dim = self._typed(s.amount, _Ctx("size"))
            vals = self._const_values(s.amount)
            if dim is not None and dim not in F.NUMBER_LIKE:
                self.err(E304, s.amount.span, f"size amount must be a fraction, got {_disp(dim)}")
            elif vals is None:
                self.err(E309, s.amount.span, "size amount must be a constant (literal or param)")
            elif s.kind == "target_vol":
                if any(v <= 0 for v in vals):
                    self.err(E309, s.amount.span, "target_vol must be > 0")
            else:
                self._fraction_const(s.amount, "size fraction", True, True)
        if s.using is not None:
            dim = self._typed(s.using, _Ctx("size"))
            if dim is not None and dim not in F.NUMBER_LIKE:
                self.err(E304, s.using.span, f"target_vol ... using must be a number (e.g. "
                         f"volatility(60)), got {_disp(dim)}")  # fmt: skip
        if s.kind == "risk" and self.rule.exit.stop is None:
            self.err(E309, s.span, "size: risk needs exit.stop (the risk distance)")

    def _portfolio(self, r: A.Rule) -> None:
        p = r.portfolio
        if p is not None:
            for key in ("max_positions", "hold_rank", "max_new_per_day"):
                e = getattr(p, key)
                if e is not None:
                    self._typed(e, _Ctx("portfolio"))
                    self._int_const(e, key, E309, 1)
            for key, closed in (("max_position", True), ("max_gross", None)):
                e = getattr(p, key)
                if e is None:
                    continue
                dim = self._typed(e, _Ctx("portfolio"))
                if dim is not None and dim not in F.NUMBER_LIKE:
                    self.err(E304, e.span, f"{key} must be a fraction, got {_disp(dim)}")
                    continue
                vals = self._const_values(e)
                if vals is None:
                    self.err(E309, e.span, f"{key} must be a constant (literal or param)")
                elif closed:
                    self._fraction_const(e, key, True, True)
                elif any(v <= 0 for v in vals):
                    self.err(E309, e.span, f"{key} must be > 0")
        rebalance = p.rebalance if p is not None else None
        if rebalance not in (None, "daily"):
            rank = r.entry.rank
            if rank is None or rank.top is None:
                span = p.span if p is not None else r.span
                self.err(E205, span, f"rebalance: {rebalance} needs an entry rank with 'top N'")
            short = r.entry_short
            if short is not None and (short.rank is None or short.rank.top is None):
                self.err(E205, short.span, f"rebalance: {rebalance} needs an entry_short rank "
                         "with 'top N'")  # fmt: skip
        self._m7_portfolio(r, rebalance)

    def _m7_portfolio(self, r: A.Rule, rebalance: str | None) -> None:
        """sides-and-weights grammar (G2/G4): E311 sides, E312 weighting/re-weighting, the M7
        portfolio keys."""
        p = r.portfolio or A.Portfolio()
        two_sided = r.direction == "long_short"
        if two_sided and r.entry_short is None:
            self.err(E311, r.entry.span, "direction: long_short needs an entry_short section",
                     "add 'entry_short:' with 'when' (and 'rank ... top N')")  # fmt: skip
        if r.entry_short is not None and not two_sided:
            self.err(E311, r.entry_short.span, "entry_short needs direction: long_short")
        for key in ("max_short_positions", "hold_rank_short"):
            e = getattr(p, key)
            if e is not None:
                self._typed(e, _Ctx("portfolio"))
                self._int_const(e, key, E309, 1)
                if not two_sided:
                    self.err(E311, e.span, f"{key} needs direction: long_short")
        if p.net_target is not None:
            self._net_target(p, two_sided)
        if p.reweight_band is not None:
            dim = self._typed(p.reweight_band, _Ctx("portfolio"))
            if dim is not None and dim not in F.NUMBER_LIKE:
                self.err(E304, p.reweight_band.span, f"reweight_band must be a fraction, got "
                         f"{_disp(dim)}")  # fmt: skip
            elif self._const_values(p.reweight_band) is None:
                self.err(E309, p.reweight_band.span, "reweight_band must be a constant (literal "
                         "or param)")  # fmt: skip
            else:
                self._fraction_const(p.reweight_band, "reweight_band", True, False)
        daily = rebalance in (None, "daily")
        if r.size.kind == "weight" and daily:
            self.err(E312, r.size.span, "size: weight by needs rebalance: weekly or monthly "
                     "(weights are normalised over the full target set)")  # fmt: skip
        if p.reweight:
            if daily:
                self.err(E312, p.span, "reweight: yes needs rebalance: weekly or monthly")
            if r.size.kind not in ("equal", "weight", "fixed"):
                self.err(E312, r.size.span, f"reweight: yes needs size 'equal weight', "
                         f"'weight by' or '<x> of equity', not {r.size.kind}")  # fmt: skip
        self._m7_overlays(r, p, daily)

    def _m7_overlays(self, r: A.Rule, p: A.Portfolio, daily: bool) -> None:
        """overlay grammar (G1/G3/G5): sector cap, hedge and vol-target keys (execution: parser +
        _exit)."""
        if p.max_per_sector is not None:
            self._typed(p.max_per_sector, _Ctx("portfolio"))
            self._int_const(p.max_per_sector, "max_per_sector", E309, 1)
        elif p.sector_key is not None:
            self.err(E309, p.span, "sector_key needs max_per_sector")
        if p.hedge is None:
            for key in ("hedge_ratio", "hedge_band"):
                e = getattr(p, key)
                if e is not None:
                    self.err(E309, e.span, f"{key} needs hedge: <ticker>")
        else:
            if p.hedge_ratio is not None:
                self._hedge_ratio(p.hedge_ratio)
            if p.hedge_band is not None:
                self._overlay_fraction(p.hedge_band, "hedge_band", below_one=True)
        if p.vol_target is None:
            return
        self._overlay_fraction(p.vol_target, "vol_target", below_one=False)
        if p.vol_target_window is not None:
            self._typed(p.vol_target_window, _Ctx("portfolio"))
            self._int_const(p.vol_target_window, "vol_target window", E309, 2)
        if daily:
            self.err(E312, p.vol_target.span, "vol_target needs rebalance: weekly or monthly")
        if r.size.kind not in ("equal", "weight", "fixed"):
            self.err(E312, r.size.span, f"vol_target needs size 'equal weight', 'weight by' or "
                     f"'<x> of equity', not {r.size.kind}")  # fmt: skip
        if not p.reweight:
            self.err(W110, p.vol_target.span)

    def _hedge_ratio(self, e: A.Expr) -> None:
        """``beta(n)`` (literal form, n >= the beta minimum window) or a constant > 0."""
        if isinstance(e, A.Call):
            if e.name != "beta" or e.kwargs or len(e.args) != 1:
                self.err(E309, e.span, "hedge_ratio must be beta(n) or a constant number")
                return
            self._typed(e, _Ctx("portfolio"))  # checks the window; beta_h warm-up is n bars
            return
        dim = self._typed(e, _Ctx("portfolio"))
        if dim is not None and dim not in F.NUMBER_LIKE:
            self.err(E304, e.span, f"hedge_ratio must be a number, got {_disp(dim)}")
            return
        vals = self._const_values(e)
        if vals is None:
            self.err(E309, e.span, "hedge_ratio must be beta(n) or a constant (literal or param)")
        elif any(v <= 0 for v in vals):
            self.err(E309, e.span, "hedge_ratio must be > 0")

    def _overlay_fraction(self, e: A.Expr, key: str, *, below_one: bool) -> None:
        dim = self._typed(e, _Ctx("portfolio"))
        if dim is not None and dim not in F.NUMBER_LIKE:
            self.err(E304, e.span, f"{key} must be a fraction, got {_disp(dim)}")
            return
        vals = self._const_values(e)
        if vals is None:
            self.err(E309, e.span, f"{key} must be a constant (literal or param)")
        elif below_one:
            self._fraction_const(e, key, True, False)
        elif any(v <= 0 for v in vals):
            self.err(E309, e.span, f"{key} must be > 0")

    def _w111(self, e: A.Binary, shares_side: A.Expr) -> None:
        """W111: ``price * shares_outstanding()`` without ``adjusted=true`` (M7 §8.3)."""
        for n in A.walk(shares_side):
            if isinstance(n, A.Call) and n.name == "shares_outstanding":
                adjusted = any(
                    k.name == "adjusted" and isinstance(k.value, A.Bool) and k.value.value
                    for k in n.kwargs
                )
                if not adjusted:
                    if not any(d.code == W111 and d.span == e.span for d in self.diags):
                        self.err(W111, e.span, None,
                                 "use shares_outstanding(adjusted=true)")  # fmt: skip
                    return

    def _net_target(self, p: A.Portfolio, two_sided: bool) -> None:
        e = p.net_target
        assert e is not None
        if not two_sided:
            self.err(E311, e.span, "net_target needs direction: long_short")
        dim = self._typed(e, _Ctx("portfolio"))
        if dim is not None and dim not in F.NUMBER_LIKE:
            self.err(E304, e.span, f"net_target must be a fraction, got {_disp(dim)}")
            return
        vals = self._const_values(e)
        if vals is None:
            self.err(E309, e.span, "net_target must be a constant (literal or param)")
            return
        gross = self._const_values(p.max_gross) if p.max_gross is not None else [2.0]
        if not gross:
            return  # max_gross itself is reported
        limit = min(gross)
        bad = [v for v in vals if not abs(v) < limit]
        if bad:
            lim, got = _fmt(round(limit * 100, 9)), _fmt(round(bad[0] * 100, 9))
            self.err(E309, e.span, f"|net_target| must be < max_gross ({lim}%), got {got}%")

    # ---------------------------------------------------------------- phase 7: warnings
    def _warnings(self) -> None:
        for name, p in self.params.items():
            if name not in self.used:
                self.err(W101, p.span, f"unused param '{name}'")
            if not p.ranged:
                self.err(W103, p.span, f"param '{name}' has no range: fixed, never swept or "
                         "stability-tested")  # fmt: skip
        r = self.rule
        rebalance = r.portfolio.rebalance if r.portfolio is not None else None
        if r.entry.rank is None and rebalance in (None, "daily"):
            self.err(W102, r.entry.span)
        if self.event_spans and not self.events_available:
            self.err(W104, self.event_spans[0], "these functions need SEC EDGAR data; "
                     "run `trdl edgar sync` and `trdl edgar ingest` before a backtest")  # fmt: skip
        if self.known is not None:
            for ticker, span in self.of_tickers:
                if ticker not in self.known:
                    self.err(W105, span, f"of(): ticker '{ticker}' never seen in identity map")


# --------------------------------------------------------------------------------------------
# Dimension algebra (§4.2)


def _by_what(n: A.Expr) -> str:
    if isinstance(n, A.Call):
        return f"cross-sectional function '{n.name}'"
    assert isinstance(n, A.Ident)
    return f"position state '{n.name}'"


def _disp(dim: str) -> str:
    return F.display_dim(dim)


def _unify(a: str, b: str) -> str | None:
    """Common dimension of two operands (for comparison / min / if_else), or None."""
    if a == b:
        return a
    if F.LIT in (a, b):
        other = b if a == F.LIT else a
        return other if other in F.NUMERIC else None
    if a in F.NUMBER_LIKE and b in F.NUMBER_LIKE:
        return F.NUMBER
    return None


def _comparable(op: str, a: str, *bs: str) -> bool:
    for b in bs:
        u = _unify(a, b)
        if u is None:
            continue
        if u in (F.STRING, F.LIST):
            continue
        if u == F.BOOL and op not in ("==", "!="):
            continue
        return True
    return False


def _arith(op: str, a: str, b: str) -> str | None:
    if a not in F.NUMERIC or b not in F.NUMERIC:
        return None
    if op in ("+", "-"):
        return _unify(a, b)
    num_a, num_b = a in F.NUMBER_LIKE, b in F.NUMBER_LIKE
    if num_a and num_b:
        if a == b:
            return a
        return F.FRAC if {a, b} == {F.LIT, F.FRAC} else F.NUMBER
    if op == "*":
        if num_a:
            return b
        if num_b:
            return a
        return F.DOLLARS if {a, b} == {F.PRICE, F.SHARES} else None
    # division
    if num_b:
        return a
    if a == b:
        return F.NUMBER
    return {(F.DOLLARS, F.PRICE): F.SHARES, (F.DOLLARS, F.SHARES): F.PRICE}.get((a, b))


def _mismatch(op: str, a: str, b: str, left: A.Expr, right: A.Expr) -> str:
    for d, node, other in ((a, left, b), (b, right, a)):
        if d == F.FRAC and other in (F.PRICE, F.DOLLARS):
            text = "a fraction literal"
            if isinstance(node, A.Number) and node.unit:
                text = f"{_fmt(round(node.value * (100 if node.unit == '%' else 1e4), 10))}"
                text += node.unit
            elif isinstance(node, A.Ident):
                text = f"'{node.name}'"
            return (
                f"dimension mismatch: {text} is a fraction; compare {other} with a $ amount "
                "or use a ratio"
            )
    return f"dimension mismatch: {_disp(a)} {op} {_disp(b)}"


# --------------------------------------------------------------------------------------------
# Constants and params


def _eval_const(e: A.Expr, env: Mapping[str, float]) -> float | None:
    if isinstance(e, A.Number):
        return e.value
    if isinstance(e, A.Ident):
        return env[e.name]
    if isinstance(e, A.Unary):
        v = _eval_const(e.operand, env)
        return None if v is None else -v
    assert isinstance(e, A.Binary)
    a, b = _eval_const(e.left, env), _eval_const(e.right, env)
    if a is None or b is None:
        return None
    if e.op == "+":
        r = a + b
    elif e.op == "-":
        r = a - b
    elif e.op == "*":
        r = a * b
    else:
        if b == 0:
            return None
        r = a / b
    return r if math.isfinite(r) else None


def _on_grid(value: float, lo: float, step: float) -> bool:
    k = (value - lo) / step
    return abs(k - round(k)) <= GRID_EPS


def _grid(lo: float, hi: float, step: float, is_int: bool) -> tuple[Value, ...]:
    """``lo, lo+step, … ≤ hi + 1e-9·step`` (§3.1); floats rounded to 12 significant decimals."""
    count = math.floor((hi - lo) / step + GRID_EPS) + 1
    if is_int:
        return tuple(int(round(lo + i * step)) for i in range(count))
    return tuple(round(lo + i * step, 12) for i in range(count))


def _override_value(raw: str | Value) -> tuple[float | None, str | None]:
    """Override → (value, unit dim or None for a bare number). Strings use the rule lexer."""
    if isinstance(raw, bool):
        return None, None
    if isinstance(raw, int | float):
        return (float(raw), None) if math.isfinite(raw) else (None, None)
    try:
        e = parse_expr(str(raw).strip())
    except RuleErrors:
        return None, None
    sign = 1.0
    if isinstance(e, A.Unary):
        sign, e = -1.0, e.operand
    if not isinstance(e, A.Number):
        return None, None
    dim = {None: None, "fraction": F.FRAC, "sessions": F.SESSIONS}[e.dim]
    return sign * e.value, dim


def _replace(p: ParamInfo, **kw: object) -> ParamInfo:
    return dataclasses.replace(p, **kw)  # type: ignore[arg-type]


def _replace_ctx(ctx: _Ctx, **kw: object) -> _Ctx:
    return dataclasses.replace(ctx, **kw)  # type: ignore[arg-type]


def _arity(cands: list[F.Arg], required: int) -> str:
    return str(required) if required == len(cands) else f"{required} to {len(cands)}"


__all__ = [
    "MAX_ERRORS",
    "CheckReport",
    "ParamInfo",
    "check",
    "check_source",
    "warmup_sessions",
]
