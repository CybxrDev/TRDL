"""Function and identifier registry of the TRDL rule language (spec M2 §4.2, §5).

One `FunctionSpec` per name the rule text may use: fields (`close`), derived bare identifiers
(`gap`), calendar fields, position state (`gain`), time-series / elementwise / cross-sectional /
market / event functions. `check.py` validates calls against it; the compiler wires AST
nodes to `impl`.

Invariants.

* **Lookback only.** Every entry has ``lookback_only=True``: it reads values dated ≤ t of the
  sid (time series), of session t (cross-sectional, `of`, calendar) or events available ≤ t.
  No entry has a negative shift. `_validate_registry` enforces this at import (``RuntimeError``,
  not ``assert``, so it survives ``python -O``).
* **Warmup** (`FunctionSpec.warmup`) is the number of *extra* past bars the function needs beyond
  its inputs' own warmup (§5 table), as a function of the resolved integer windows. The checker
  passes the **maximum of the param grid** for window params (P-3/§7.6).
* **Dimensions** (§4.2): ``price``, ``dollars``, ``shares``, ``number``, ``sessions``, ``bool``,
  ``string``; plus the checker-internal ``lit`` (bare literal, adopts its counterpart's
  dimension), ``frac`` (``%``/``bp`` constant: a number that never adopts price/dollars) and
  ``list`` (``[...]``, only as a list-kind argument). A `FunctionSpec.result` is either a fixed
  dimension or ``"=x"`` (the dimension of argument ``x``, unified across `same`).
* `impl` is the indicator primitive the compiler calls, or ``None`` when the value is supplied
  by the engine/compiler itself (position state, event provider, `of`-composed market values).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from trdl.dsl import ast as A
from trdl.dsl.indicators import calendar as cal
from trdl.dsl.indicators import crosssection as xs
from trdl.dsl.indicators import smoothing as sm
from trdl.dsl.indicators import timeseries as ts

# --------------------------------------------------------------------------------------------
# Dimensions

PRICE = "price"
DOLLARS = "dollars"
SHARES = "shares"
NUMBER = "number"
SESSIONS = "sessions"
BOOL = "bool"
STRING = "string"
LIST = "list"
LIT = "lit"  # bare literal / constant of bare literals: adopts the other side's dimension
FRAC = "frac"  # %/bp constant: a number that never adopts price or dollars

NUMERIC = frozenset({PRICE, DOLLARS, SHARES, NUMBER, SESSIONS, LIT, FRAC})
NUMBER_LIKE = frozenset({NUMBER, LIT, FRAC})


def display_dim(dim: str) -> str:
    """User-facing name of a dimension (``lit``/``frac`` are numbers)."""
    return NUMBER if dim in (LIT, FRAC) else dim


# --------------------------------------------------------------------------------------------
# Registry types

ArgKind = Literal["expr", "window", "sessions", "string", "list", "const", "flag"]
Category = Literal[
    "field", "series", "elementwise", "xs", "of", "market", "calendar", "event", "state"
]


@dataclass(frozen=True, slots=True)
class Arg:
    """One parameter of a function.

    ``kind``: ``expr`` any expression (``dims`` restricts its dimension; ``None`` = numeric);
    ``window`` integer bars ≥ ``min`` (bare integer literal or integer param, E303);
    ``sessions`` integer sessions ≥ ``min`` (``Nd``, bare integer or integer param);
    ``string`` a string literal; ``list`` a ``[...]`` of strings;
    ``const`` a constant expression (literals/params) of dimension ``dims``;
    ``flag`` a ``true``/``false`` literal.
    ``max`` caps a window/sessions argument (E303); ``open_range`` bounds every value of a
    ``const`` argument over its param grid to an open interval (E309); ``choices`` restricts a
    string literal (E302). ``omit_default``: the canonical form drops the argument when
    it equals its default, so adding it to an existing function does not change existing rule
    hashes.
    A ``default`` makes the argument optional: a *leading* optional positional is skipped when
    fewer positionals are given (``sma(20)`` ≡ ``sma(close, 20)``).
    """

    name: str
    kind: ArgKind = "expr"
    default: A.Expr | None = None
    min: int = 1
    dims: frozenset[str] | None = None
    keyword_only: bool = False
    max: int | None = None
    choices: tuple[str, ...] | None = None
    omit_default: bool = False
    open_range: tuple[float, float] | None = None  # const: every grid value in (lo, hi), E309


@dataclass(frozen=True, slots=True)
class FunctionSpec:
    name: str
    category: Category
    result: str  # a dimension, or "=<arg>" (dimension of that argument, unified across `same`)
    args: tuple[Arg, ...] = ()
    warmup: Callable[[Mapping[str, int]], int] = lambda w: 0
    impl: Callable[..., Any] | None = None
    call_form: bool = True  # False: written as a bare identifier (``close``, ``gap``)
    same: tuple[str, ...] = ()  # arguments whose dimensions must agree
    alias_of: str | None = None
    lookback_only: bool = True
    doc: str = ""

    @property
    def windowed(self) -> bool:
        """True if the function reads past bars of its inputs (position state not allowed)."""
        return self.category in ("series", "market")

    def signature(self) -> str:
        if not self.call_form:
            return self.name
        parts = []
        for a in self.args:
            if a.keyword_only or (a.default is not None and a is not self.args[0]):
                default = _expr_text(a.default) if a.default is not None else "…"
                parts.append(f"{a.name}={default}")
            elif a.default is not None:
                parts.append(f"[{a.name}={_expr_text(a.default)}]")
            else:
                parts.append(a.name)
        return f"{self.name}({', '.join(parts)})"


def _expr_text(e: A.Expr) -> str:
    if isinstance(e, A.Ident):
        return e.name
    if isinstance(e, A.String):
        return f'"{e.value}"'
    if isinstance(e, A.Bool):
        return "true" if e.value else "false"
    if isinstance(e, A.Number):
        v = e.value
        return str(int(v)) if v == int(v) else repr(v)
    return "…"


# --------------------------------------------------------------------------------------------
# Helpers for building entries

_CLOSE = A.Ident("close")
_HIGH = A.Ident("high")
_LOW = A.Ident("low")


def _n(min_: int = 1) -> Arg:
    return Arg("n", "window", min=min_)


def _x(default: A.Expr | None = None) -> Arg:
    return Arg("x", "expr", default, dims=frozenset(NUMERIC))


_COND = Arg("cond", "expr", dims=frozenset({BOOL}))


def _w(f: Callable[[int], int]) -> Callable[[Mapping[str, int]], int]:
    return lambda w: f(w["n"])


def _w_k(f: Callable[[int], int]) -> Callable[[Mapping[str, int]], int]:
    return lambda w: f(w["k"])


def _ema_w(n: int) -> int:
    return sm.ew_window(2.0 / (n + 1)) - 1


def _wilder_w(n: int) -> int:
    return sm.ew_window(1.0 / n)


FUNDAMENTAL_CONCEPTS = (
    "revenue", "gross_profit", "net_income", "operating_cash_flow", "accruals",
    "cost_of_revenue", "gross_profit_full", "buybacks", "rnd",
)  # fmt: skip  # mirrors `trdl.edgar.xbrl.FUNDAMENTAL_CONCEPTS` (M4 order, then XBRL concept)
FLOW_BASES = ("ttm", "q", "fy")
BALANCE_CONCEPTS = ("total_assets", "total_liabilities", "book_equity")


def _spec_list() -> list[FunctionSpec]:
    out: list[FunctionSpec] = []

    def add(**kw: Any) -> None:
        out.append(FunctionSpec(**kw))

    # -- fields (bare identifiers)
    for name, impl in (
        ("open", ts.adj_open),
        ("high", ts.adj_high),
        ("low", ts.adj_low),
        ("close", ts.adj_close),
    ):
        add(name=name, category="field", result=PRICE, impl=impl, call_form=False,
            doc=f"raw {name} at t (as-of-t units in lag/window context)")  # fmt: skip
    add(name="price", category="field", result=PRICE, impl=ts.adj_close, call_form=False,
        alias_of="close", doc="alias of close")  # fmt: skip
    add(name="volume", category="field", result=SHARES, impl=ts.adj_volume, call_form=False,
        doc="raw shares at t (past values restated by splits)")  # fmt: skip
    add(name="dollar_volume", category="field", result=DOLLARS, impl=ts.dollar_volume,
        call_form=False, doc="raw close·volume at t")  # fmt: skip
    add(name="gap", category="series", result=NUMBER, impl=ts.gap, call_form=False,
        warmup=lambda w: 1, doc="open_tr(t)/close_tr(t−1) − 1")  # fmt: skip
    add(name="range_pct", category="field", result=NUMBER, impl=ts.range_pct, call_form=False,
        doc="(high − low)/close at t")  # fmt: skip

    # -- calendar (bare identifiers)
    for name, impl in (
        ("day_of_week", cal.day_of_week),
        ("month", cal.month),
        ("day_of_month", cal.day_of_month),
        ("session_of_month", cal.session_of_month),
        ("days_to_month_end", cal.days_to_month_end),
    ):
        add(name=name, category="calendar", result=NUMBER, impl=impl, call_form=False)

    # -- position state (exit.when only; supplied by the engine)
    for name, dim in (
        ("gain", NUMBER),
        ("held", SESSIONS),
        ("entry_price", PRICE),
        ("peak_close", PRICE),
        ("trough_close", PRICE),
    ):
        add(name=name, category="state", result=dim, call_form=False)

    # -- time series
    add(name="sma", category="series", result="=x", args=(_x(_CLOSE), _n()),
        warmup=_w(lambda n: n - 1), impl=ts.sma)  # fmt: skip
    add(name="ema", category="series", result="=x", args=(_x(_CLOSE), _n()),
        warmup=_w(_ema_w), impl=sm.ema)  # fmt: skip
    add(name="stdev", category="series", result="=x", args=(_x(), _n(2)),
        warmup=_w(lambda n: n - 1), impl=ts.stdev)  # fmt: skip
    add(name="highest", category="series", result="=x", args=(_x(_HIGH), _n()),
        warmup=_w(lambda n: n - 1), impl=ts.highest)  # fmt: skip
    add(name="lowest", category="series", result="=x", args=(_x(_LOW), _n()),
        warmup=_w(lambda n: n - 1), impl=ts.lowest)  # fmt: skip
    add(name="return", category="series", result=NUMBER, args=(_n(0),),
        warmup=_w(lambda n: n), impl=ts.total_return)  # fmt: skip
    add(name="log_return", category="series", result=NUMBER, args=(_n(0),),
        warmup=_w(lambda n: n), impl=ts.log_return)  # fmt: skip
    add(name="volatility", category="series", result=NUMBER, args=(_n(2),),
        warmup=_w(lambda n: n), impl=sm.volatility)  # fmt: skip
    add(name="zscore", category="series", result=NUMBER, args=(_x(), _n(2)),
        warmup=_w(lambda n: n - 1), impl=sm.zscore)  # fmt: skip
    add(name="rsi", category="series", result=NUMBER, args=(_n(),),
        warmup=_w(_wilder_w), impl=sm.rsi)  # fmt: skip
    add(name="atr", category="series", result=PRICE, args=(_n(),),
        warmup=_w(_wilder_w), impl=sm.atr)  # fmt: skip
    add(name="avg_dollar_volume", category="series", result=DOLLARS, args=(_n(),),
        warmup=_w(lambda n: n - 1), impl=ts.avg_dollar_volume)  # fmt: skip
    add(name="median_dollar_volume", category="series", result=DOLLARS, args=(_n(),),
        warmup=_w(lambda n: n - 1), impl=ts.median_dollar_volume)  # fmt: skip
    add(name="avg_volume", category="series", result=SHARES, args=(_n(),),
        warmup=_w(lambda n: n - 1), impl=ts.avg_volume)  # fmt: skip
    add(name="count", category="series", result=NUMBER, args=(_COND, _n()),
        warmup=_w(lambda n: n - 1), impl=ts.count)  # fmt: skip
    add(name="any", category="series", result=BOOL, args=(_COND, _n()),
        warmup=_w(lambda n: n - 1), impl=ts.any_)  # fmt: skip
    add(name="all", category="series", result=BOOL, args=(_COND, _n()),
        warmup=_w(lambda n: n - 1), impl=ts.all_)  # fmt: skip
    for name, impl in (("crosses_above", ts.crosses_above), ("crosses_below", ts.crosses_below)):
        add(name=name, category="series", result=BOOL,
            args=(Arg("a", dims=frozenset(NUMERIC)), Arg("b", dims=frozenset(NUMERIC))),
            same=("a", "b"), warmup=lambda w: 1, impl=impl)  # fmt: skip
    add(name="days_since", category="series", result=SESSIONS,
        args=(_COND, Arg("max", "window", A.Number(252.0))),
        warmup=lambda w: w["max"], impl=ts.days_since)  # fmt: skip
    add(name="month_return", category="series", result=NUMBER,
        args=(Arg("k", "window", max=ts.MONTH_RETURN_MAX),),
        warmup=_w_k(lambda k: 23 * (k + 1)), impl=ts.month_return,
        doc="total return of calendar month M(t) − k between data-calendar month ends "
            "(M7 §9; null unless the sid has a bar on both anchors)")  # fmt: skip
    add(name="beta", category="series", result=NUMBER, args=(_n(sm.BETA_MIN_WINDOW),),
        warmup=_w(lambda n: n), impl=sm.beta,
        doc="benchmark daily return fed by the compiler via of(benchmark, return(1))")  # fmt: skip

    # -- elementwise
    add(name="abs", category="elementwise", result="=x", args=(_x(),), impl=sm.abs_)
    add(name="sign", category="elementwise", result=NUMBER, args=(_x(),), impl=sm.sign)
    for name, impl in (("log", sm.log), ("sqrt", sm.sqrt)):
        # number only: log/sqrt of an adjusted price level is not split-invariant (§6)
        add(name=name, category="elementwise", result=NUMBER,
            args=(Arg("x", dims=NUMBER_LIKE),), impl=impl)  # fmt: skip
    for name, impl in (("min", sm.min_), ("max", sm.max_)):
        add(name=name, category="elementwise", result="=a",
            args=(Arg("a", dims=frozenset(NUMERIC)), Arg("b", dims=frozenset(NUMERIC))),
            same=("a", "b"), impl=impl)  # fmt: skip
    add(name="if_else", category="elementwise", result="=a",
        args=(_COND, Arg("a", dims=frozenset(NUMERIC | {BOOL})),
              Arg("b", dims=frozenset(NUMERIC | {BOOL}))),
        same=("a", "b"), impl=sm.if_else)  # fmt: skip
    add(name="coalesce", category="elementwise", result="=x",
        args=(Arg("x", dims=frozenset(NUMERIC | {BOOL})),
              Arg("y", dims=frozenset(NUMERIC | {BOOL}))),
        same=("x", "y"), impl=sm.coalesce,
        doc="x where x is not null, else y (M7 §2.2)")  # fmt: skip

    # -- cross-sectional (same session)
    # `by=`: group key, keyword-only, default 0 (one group) and omitted from the
    # canonical form at its default so M2 hashes do not change.
    by = Arg("by", "expr", A.Number(0.0), dims=NUMBER_LIKE, keyword_only=True, omit_default=True)
    add(name="percentile", category="xs", result=NUMBER, args=(_x(), by), impl=xs.percentile)
    add(name="rank", category="xs", result=NUMBER, args=(_x(), by), impl=xs.rank)
    add(name="xs_zscore", category="xs", result=NUMBER, args=(_x(), by), impl=xs.xs_zscore)
    add(name="xs_mean", category="xs", result="=x", args=(_x(), by), impl=xs.xs_mean)
    add(name="xs_median", category="xs", result="=x", args=(_x(), by), impl=xs.xs_median)
    add(name="winsorize", category="xs", result="=x",
        args=(_x(), Arg("p", "const", dims=frozenset({NUMBER}),
                        open_range=(xs.WINSOR_P_MIN, xs.WINSOR_P_MAX)), by),
        impl=xs.winsorize,
        doc="x clipped to its [p, 1 − p] linear-interpolation quantiles over the session's "
            "set (group); 0 < p < 0.5 (L4)")  # fmt: skip
    add(name="universe_count", category="xs", result=NUMBER, args=(by,),
        impl=xs.universe_count)  # fmt: skip

    # -- other securities / market (same session)
    add(name="of", category="of", result="=expr",
        args=(Arg("ticker", "string"), Arg("expr", dims=frozenset(NUMERIC | {BOOL}))),
        impl=xs.broadcast_of)  # fmt: skip
    for name in ("market_return", "rel_return"):
        add(name=name, category="market", result=NUMBER, args=(_n(0),),
            warmup=_w(lambda n: n), impl=None,
            doc="composed by the compiler from of(benchmark, return(n))")  # fmt: skip

    # -- events (provider-backed, M4 data; spec M4 §7). Arguments added in M4 to the M2
    # signatures carry `omit_default` so M2 rule hashes do not change.
    cap = 252  # E303 window cap (sessions)
    within = Arg("within", "sessions", max=cap)
    items = Arg("items", "list", A.Call("[]"))
    roles = ("any", "officer", "director", "ceo_cfo", "officer_or_director")
    role = Arg("role", "string", A.String("any"), keyword_only=True, choices=roles)
    side = Arg("side", "string", choices=("buy", "sell"))
    add(name="filed", category="event", result=BOOL,
        args=(Arg("form", "string"), within, items,
              Arg("amended", "flag", A.Bool(False), keyword_only=True, omit_default=True)),
        warmup=lambda w: w["within"] - 1)  # fmt: skip
    for name in ("insider_buy", "insider_sell"):
        add(name=name, category="event", result=BOOL,
            args=(within, Arg("min_value", "const", A.Number(0.0), dims=frozenset({DOLLARS})),
                  dataclasses.replace(role, omit_default=True),
                  Arg("min_insiders", "window", A.Number(1.0), keyword_only=True,
                      omit_default=True),
                  Arg("exclude_planned", "flag", A.Bool(False), keyword_only=True,
                      omit_default=True)),
            warmup=lambda w: w["within"] - 1)  # fmt: skip
    add(name="insider_value", category="event", result=DOLLARS, args=(side, within, role),
        warmup=lambda w: w["within"] - 1)  # fmt: skip
    add(name="insider_count", category="event", result=NUMBER, args=(side, within, role),
        warmup=lambda w: w["within"] - 1)  # fmt: skip
    add(name="days_since_filed", category="event", result=SESSIONS,
        args=(Arg("form", "string"), items,
              Arg("max", "sessions", A.Number(252.0), keyword_only=True, max=cap)),
        warmup=lambda w: w["max"])  # fmt: skip
    # -- XBRL fundamentals (spec M4 §6.5): as-of-t values keyed by the filing's
    # acceptance → available_session (never the period end). Concept lists mirror
    # `trdl.edgar.xbrl` (FUNDAMENTAL_CONCEPTS / BALANCE_CONCEPTS).
    ago = Arg("years_ago", "window", A.Number(0.0), min=0, max=1, keyword_only=True,
              omit_default=True)  # fmt: skip
    basis = Arg("basis", "string", A.String("ttm"), choices=FLOW_BASES)
    add(name="fundamental", category="event", result=DOLLARS,
        args=(Arg("concept", "string", choices=FUNDAMENTAL_CONCEPTS), basis, ago),
        doc="as-of-t flow value (ttm | q | fy) from XBRL filings available ≤ t")  # fmt: skip
    add(name="balance", category="event", result=DOLLARS,
        args=(Arg("concept", "string", choices=BALANCE_CONCEPTS), ago),
        doc="as-of-t balance-sheet value from XBRL filings available ≤ t")  # fmt: skip
    # fundamentals (G8, M7 §8.3): `adjusted=true` restates the share count from its fact date into
    # t's units with the applied split table (`data.restate`); omitted at its default, so
    # `shares_outstanding()` keeps its M4 hash and raw meaning (W111 warns next to a price).
    adjusted = Arg("adjusted", "flag", A.Bool(False), keyword_only=True, omit_default=True)
    add(name="shares_outstanding", category="event", result=SHARES, args=(ago, adjusted),
        doc="as-of-t shares outstanding (all classes), filings available ≤ t; "
            "adjusted=true: restated by splits into t's units")  # fmt: skip
    # G11 diluted EPS: always restated into t's units, a raw-space price (M7 §8.3).
    add(name="eps", category="event", result=PRICE, args=(basis, ago),
        doc="as-of-t diluted EPS (ttm | q | fy), split-restated into t's units")  # fmt: skip
    # -- FINRA short interest (D-097; `trdl.data.short_interest`): newest report usable at t.
    add(name="short_interest", category="event", result=SHARES,
        doc="shares sold short, 10 sessions after settlement, split-restated to t")  # fmt: skip
    add(
        name="days_to_cover",
        category="event",
        result=NUMBER,
        doc="short interest / average daily volume of the same report (FINRA floors it at 1)",
    )
    # -- SIC (M7 spec §2.1-§2.2): bare identifiers backed by the event provider
    # (`values("sic", {"level", "hindsight_ok"})`); point-in-time, hindsight → null unless
    # `universe: sic_hindsight: yes` (D-069 M-6).
    for name, digits in (("sic", 4), ("sic3", 3), ("sic2", 2)):
        add(name=name, category="event", result=NUMBER, call_form=False,
            doc=f"{digits}-digit SIC at t (filings available ≤ t), null if unknown")  # fmt: skip
    return out


FUNCTIONS: dict[str, FunctionSpec] = {f.name: f for f in _spec_list()}

#: Reserved names (E305): in the grammar's future, not usable now.
RESERVED: dict[str, str] = {"vwap": "vwap is not in the day flat files used"}

STATE_NAMES = frozenset(n for n, f in FUNCTIONS.items() if f.category == "state")
IDENT_NAMES = frozenset(n for n, f in FUNCTIONS.items() if not f.call_form)
CALL_NAMES = frozenset(n for n, f in FUNCTIONS.items() if f.call_form)
EVENT_NAMES = frozenset(n for n, f in FUNCTIONS.items() if f.category == "event")
ALIASES: dict[str, str] = {n: f.alias_of for n, f in FUNCTIONS.items() if f.alias_of}


def lookup(name: str) -> FunctionSpec | None:
    return FUNCTIONS.get(name)


def _validate_registry() -> None:
    """Import-time invariants (spec §7.4): lookback only, sane argument lists."""
    for f in FUNCTIONS.values():
        if f.lookback_only is not True:
            raise RuntimeError(f"registry entry {f.name!r} is not lookback-only")
        names = [a.name for a in f.args]
        if len(set(names)) != len(names):
            raise RuntimeError(f"registry entry {f.name!r} has duplicate argument names")
        if not f.call_form and f.args:
            raise RuntimeError(f"identifier {f.name!r} cannot take arguments")
        for group in (f.same, (f.result[1:],) if f.result.startswith("=") else ()):
            if not set(group) <= set(names):
                raise RuntimeError(f"registry entry {f.name!r} references an unknown argument")
        for a in f.args:
            if a.kind in ("window", "sessions") and a.min < 0:
                raise RuntimeError(f"{f.name}({a.name}): negative windows are lookahead")
            if a.omit_default and a.default is None:
                raise RuntimeError(f"{f.name}({a.name}): omit_default needs a default")


_validate_registry()

__all__ = [
    "ALIASES",
    "BOOL",
    "CALL_NAMES",
    "DOLLARS",
    "EVENT_NAMES",
    "FLOW_BASES",
    "FRAC",
    "FUNCTIONS",
    "IDENT_NAMES",
    "LIST",
    "LIT",
    "NUMBER",
    "NUMBER_LIKE",
    "NUMERIC",
    "PRICE",
    "RESERVED",
    "SESSIONS",
    "SHARES",
    "STATE_NAMES",
    "STRING",
    "Arg",
    "FunctionSpec",
    "display_dim",
    "lookup",
]
