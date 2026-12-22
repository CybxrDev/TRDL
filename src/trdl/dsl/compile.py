"""Compiler: checked rule AST -> vectorised Polars panel plan (spec M2 §6, §8.2, §8.3).

Pipeline: `desugar` (canonical AST, §11) -> substitute resolved params -> rewrite
`market_return`/`rel_return`/`beta` onto `of(benchmark, return(n))` -> build a DAG of distinct
nodes keyed by canonical sub-expression text (CSE) -> evaluate it level by level as
`with_columns` batches on the chunk -> assemble `PANEL_COLUMNS`.

Invariants.

* **Vectorised.** Python loops run over DAG nodes / levels / `of()` tickers only, never over
  rows or sids; no `map_elements`/`apply`. The single exception is the P-6 hash tie-break
  (`panel.hash_scores`), applied to candidate rows only and only when the rule has no `rank`.
* **No lookahead.** Every node is a registry primitive (lookback only) or an
  elementwise combination of nodes at the same (sid, session). Windows run over the frame
  sorted by (`sid`, `session`) with `_sidx` (P-3 staleness inside the primitives);
  cross-sectional nodes are `.over("session")`; `of()` joins same-session values only.
* **Set order.** The base set (bar at t, `types`, `tickers`, `include_uncertain`) is a DAG
  node; cross-sectional nodes inside `universe.where` use it, every other section uses the
  universe node `u = base ∧ where`, which therefore always sits on an earlier level. A
  sub-expression containing a cross-sectional call is keyed with its set (`[base]`/`[u]`), so
  the same text in `where` and in `entry` gives two nodes.
* **Price space (§6, D-025).** Price/share nodes carry a space: ``raw`` (as-of-t raw units:
  unlagged raw fields at t, constants, cross-sectional/`of()` results, dollars/shares
  quotients) or ``adj`` (total-return / split adjusted: windows, lags, ATR). An operation on
  price operands is evaluated in ``raw`` iff all its price operands are raw (exactness rule:
  `close > 5` is literally `close > 5`, bit-identical to M1), otherwise in ``adj``: raw fields
  use their native adjusted column (`close_tr`, `open_sa·D`, `volume_sa`) and constants /
  other raw values are divided by `k(t) = close/close_tr` (shares: by `S`). Ratios need no
  conversion. Cross-sectional inputs, rank scores, `of()` values and price-form exit distances
  are converted to raw (`x·close/close_tr`). Absolute adjusted levels never leave the plan.
  Constants inside windowed price arguments are "$ as of each bar" (c/k(s) at bar s).
* **Memory.** Each node is one column `_n<id>`; it is dropped right after the level of its
  last consumer (refcount) unless an output reads it. The output keeps only `PANEL_COLUMNS`
  (plus `_st_*` state inputs when asked for).
* **Exits (§8.3).** `exit.when` is split at its top-level `or`: stateless terms form `x`;
  terms using position state form the residual, one `pl.Expr` over `_st_*` panel columns
  (maximal stateless sub-expressions, materialised by `prepare(..., state_inputs=True)`) and
  the engine's state columns `gain, held, entry_price_adj, peak_close_adj, trough_close_adj`
  (adjusted space of t, i.e. raw/k(t)).
* **Nulls.** Arithmetic/function results that are non-finite are null; comparisons with null
  are null; `and/or/not` are Kleene; every section boundary maps null to false / no candidate.
  Event flags and fundamental values keep the provider's null ("unknown", e.g. after a
  table's `data_end`, D-069 M-3): missing is not false, so `not insider_buy(...)` is unknown
  there, never true.
* **Split restatement (M7 §8).** `shares_outstanding(adjusted=true)` and `eps(...)`
  read `provider.values_dated` (value + the date its units refer to) and restate it into t's
  units with `trdl.data.restate` over `PanelContext.splits` / `.suspects` (applied splits and
  D-044 candidates, none after the chunk's last session; each row uses only `ex_date ≤ t`).
  Both are `raw`-space nodes (as-of-t units, like `close`). Null-reason counts of own-session
  rows go to `data_notes`.
* **Data notes.** Counted per prepared chunk (key: first signal session, last session) and
  summed over chunks, so preparing the same chunk again (a re-run, a cache refill) replaces
  its counts instead of adding them; `reset_data_notes` starts a run afresh.
"""

from __future__ import annotations

import dataclasses
import math
import operator
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from trdl.data.restate import restate
from trdl.dsl import ast as A
from trdl.dsl import functions as F
from trdl.dsl.canonical import _bind, desugar, format_expr
from trdl.dsl.check import CheckReport, _arith, _unify, check
from trdl.dsl.indicators import calendar as cal
from trdl.dsl.indicators import smoothing as sm
from trdl.dsl.indicators import timeseries as ts
from trdl.dsl.indicators.events import EventDataUnavailable, EventProvider, NullEventProvider
from trdl.dsl.lexer import decode_source
from trdl.dsl.parser import LIST_CALL, parse
from trdl.strategies.panel import (
    EXTENSION_COLUMNS,
    PANEL_COLUMNS,
    ExitSpec,
    HedgeSpec,
    PanelContext,
    PortfolioSpec,
    SizingSpec,
    VolTargetSpec,
    hash_scores,
    panel_schema,
    required_extensions,
    validate_specs,
)

RAW, ADJ = "raw", "adj"
SPACED = (F.PRICE, F.SHARES)

#: Engine-supplied state columns of the `held` frame (§8.3): AST name -> (column, dim, space).
STATE_COLUMNS: dict[str, tuple[str, str, str | None]] = {
    "gain": ("gain", F.NUMBER, None),
    "held": ("held", F.SESSIONS, None),
    "entry_price": ("entry_price_adj", F.PRICE, ADJ),
    "peak_close": ("peak_close_adj", F.PRICE, ADJ),
    "trough_close": ("trough_close_adj", F.PRICE, ADJ),
}


class CompileError(ValueError):
    """The rule passed the checker but uses a form the compiler cannot express."""


def _finite(e: pl.Expr) -> pl.Expr:
    return pl.when(e.is_finite()).then(e).otherwise(None)


# --------------------------------------------------------------------------------------------
# Values


@dataclass(frozen=True)
class Val:
    """A compiled (sub-)expression: a Polars expression in its native space.

    ``space`` is ``raw``/``adj`` for price and share dims, else None. ``const`` is set for
    literal constants (params are already literals). ``alt`` is the same value natively in the
    other space (raw fields only). ``deps`` are the DAG node ids the expression reads.
    """

    expr: pl.Expr
    dim: str
    space: str | None = None
    const: float | bool | None = None
    alt: pl.Expr | None = None
    deps: frozenset[int] = frozenset()
    warm: int = 0
    has_xs: bool = False


def _const_val(value: float | bool | None, dim: str) -> Val:
    if value is None:
        return Val(pl.lit(None, dtype=pl.Float64), dim)
    if isinstance(value, bool):
        return Val(pl.lit(value), dim, const=value)
    return Val(pl.lit(float(value), dtype=pl.Float64), dim, const=float(value))


_NUM_DIM = {None: F.LIT, "fraction": F.FRAC, "sessions": F.SESSIONS}


class _Conv:
    """Space conversions. Main plan: `k = close/close_tr`, `S`; residual: `_st_k`, `_st_S`."""

    def __init__(self, *, residual: bool = False) -> None:
        self.residual = residual
        self.used_k = False
        self.used_s = False
        self.log: list[str] = []

    def k(self) -> pl.Expr:
        self.used_k = True
        return pl.col("_st_k") if self.residual else ts.k_factor()

    def s(self) -> pl.Expr:
        self.used_s = True
        return pl.col("_st_S") if self.residual else pl.col("S")

    def to(self, v: Val, space: str | None, dim: str) -> pl.Expr:
        """`v` as a value of `dim` in `space` (no-op for unspaced dims)."""
        if dim not in SPACED or space is None:
            return v.expr
        have = v.space if v.dim == dim else RAW  # a bare literal adopting price/shares is raw
        if have == space:
            return v.expr
        if v.alt is not None:
            return v.alt
        what = repr(v.const) if v.const is not None else "value"
        if dim == F.PRICE:
            if space == RAW:
                self.log.append(f"{what} adj->raw (x k)")
                if self.residual:
                    return _finite(v.expr * self.k())
                self.used_k = True
                return ts.to_asof_price(v.expr)
            self.log.append(f"{what} raw->adj (/ k)")
            return _finite(v.expr / self.k())
        if space == RAW:
            self.log.append(f"{what} shares adj->raw (x S)")
            return _finite(v.expr * self.s())
        self.log.append(f"{what} shares raw->adj (/ S)")
        return _finite(v.expr / self.s())


def _common(dim: str, *vals: Val) -> str:
    """Evaluation space of an operation on price/share operands (exactness rule, §6)."""
    spaces = [(v.space if v.dim == dim else RAW) for v in vals]
    return RAW if all(s == RAW for s in spaces) else ADJ


_ARITH: dict[str, Callable[[Any, Any], Any]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}
_CMP: dict[str, Callable[[Any, Any], Any]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


def _fold(op: str, a: float, b: float) -> float | None:
    try:
        r = _ARITH[op](a, b)
    except ZeroDivisionError:
        return None
    return r if math.isfinite(r) else None


def _combine(e: A.Expr, kids: list[Val], conv: _Conv) -> Val:
    """Elementwise operators and functions (shared by the DAG and the state residual).

    Returns a Val whose ``deps``/``warm``/``has_xs`` the caller fills in."""
    if isinstance(e, A.Not):
        (k,) = kids
        if isinstance(k.const, bool):
            return _const_val(not k.const, F.BOOL)
        return Val(~k.expr, F.BOOL)
    if isinstance(e, A.And | A.Or):
        a, b = kids
        return Val(a.expr & b.expr if isinstance(e, A.And) else a.expr | b.expr, F.BOOL)
    if isinstance(e, A.Unary):
        (k,) = kids
        if isinstance(k.const, float):
            return _const_val(-k.const, k.dim)
        return Val(-k.expr, k.dim, k.space)
    if isinstance(e, A.Binary):
        return _binary(e.op, kids[0], kids[1], conv)
    if isinstance(e, A.Compare):
        a, b = kids
        d = _unify(a.dim, b.dim)
        if d is None:
            raise CompileError(f"cannot compare {a.dim} with {b.dim}")
        if a.const is not None and b.const is not None:
            return _const_val(bool(_CMP[e.op](a.const, b.const)), F.BOOL)
        sp = _common(d, a, b) if d in SPACED else None
        return Val(_CMP[e.op](conv.to(a, sp, d), conv.to(b, sp, d)), F.BOOL)
    assert isinstance(e, A.Call)
    name = e.name
    if name == "abs":
        (x,) = kids
        return Val(sm.abs_(x.expr), x.dim, x.space)
    if name in ("sign", "log", "sqrt"):
        fn = {"sign": sm.sign, "log": sm.log, "sqrt": sm.sqrt}[name]
        return Val(fn(kids[0].expr), F.NUMBER)
    if name in ("min", "max", "if_else", "coalesce"):
        a, b = kids[-2:]
        d = _unify(a.dim, b.dim)
        if d is None:
            raise CompileError(f"{name}(): {a.dim} and {b.dim} differ")
        sp = _common(d, a, b) if d in SPACED else None
        ea, eb = conv.to(a, sp, d), conv.to(b, sp, d)
        if name == "if_else":
            return Val(sm.if_else(kids[0].expr, ea, eb), d, sp)
        if name == "coalesce":
            return Val(sm.coalesce(ea, eb), d, sp)
        return Val((sm.min_ if name == "min" else sm.max_)(ea, eb), d, sp)
    raise CompileError(f"not an elementwise function: {name}")


def _binary(op: str, a: Val, b: Val, conv: _Conv) -> Val:
    dim = _arith(op, a.dim, b.dim)
    if dim is None:
        raise CompileError(f"dimension mismatch: {a.dim} {op} {b.dim}")
    if isinstance(a.const, float) and isinstance(b.const, float):
        return _const_val(_fold(op, a.const, b.const), dim)
    sp: str | None = None
    if op in ("+", "-"):
        if dim in SPACED:
            sp = _common(dim, a, b)
        ea, eb = conv.to(a, sp, dim), conv.to(b, sp, dim)
    elif op == "*":
        ea, eb = a.expr, b.expr
        if dim in SPACED:  # price/shares times a number: stays in the operand's space
            sp = (a if a.dim == dim else b).space or RAW
        elif a.dim in SPACED and b.dim in SPACED:  # price * shares -> raw dollars
            ea, eb = conv.to(a, RAW, a.dim), conv.to(b, RAW, b.dim)
    else:
        ea, eb = a.expr, b.expr
        if dim in SPACED and a.dim == dim and b.dim in F.NUMBER_LIKE:
            sp = a.space or RAW
        elif dim in SPACED:  # dollars / price -> shares, dollars / shares -> price (raw)
            sp = RAW
            ea, eb = conv.to(a, RAW, a.dim), conv.to(b, RAW, b.dim)
        elif a.dim == b.dim and a.dim in SPACED:  # ratio: common space, no conversion needed
            common = _common(a.dim, a, b)
            ea, eb = conv.to(a, common, a.dim), conv.to(b, common, b.dim)
    return Val(_finite(_ARITH[op](ea, eb)), dim, sp)


# --------------------------------------------------------------------------------------------
# DAG


@dataclass
class PlanNode:
    """One distinct sub-expression, materialised as column ``col``."""

    id: int
    col: str
    key: str
    kind: str  # field-free categories: arith, logic, series, lag, xs, of, event, calendar, set
    dim: str
    space: str | None
    deps: frozenset[int]
    level: int
    warmup: int
    has_xs: bool
    expr: pl.Expr | None = None
    factory: Callable[[PanelContext], pl.Expr] | None = None
    frame_op: Callable[[pl.DataFrame, PanelContext], pl.DataFrame] | None = None
    group: str | None = None  # of() ticker group
    conversions: tuple[str, ...] = ()


class _Dag:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.nodes: list[PlanNode] = []
        self.by_key: dict[str, int] = {}
        self.keep: set[int] = set()
        self.groups: dict[str, _OfGroup] = {}

    def val(self, nid: int) -> Val:
        n = self.nodes[nid]
        return Val(pl.col(n.col), n.dim, n.space, deps=frozenset({nid}), warm=n.warmup,
                   has_xs=n.has_xs)  # fmt: skip

    def add(self, key: str, kind: str, v: Val, **kw: Any) -> Val:
        if key in self.by_key:
            return self.val(self.by_key[key])
        nid = len(self.nodes)
        level = 1 + max((self.nodes[d].level for d in v.deps), default=0)
        dynamic = any(kw.get(k) is not None for k in ("factory", "frame_op", "group"))
        self.nodes.append(
            PlanNode(
                nid,
                f"{self.prefix}{nid}",
                key,
                kind,
                v.dim,
                v.space,
                v.deps,
                level,
                v.warm,
                v.has_xs,
                expr=None if dynamic else v.expr,
                **kw,
            )  # fmt: skip
        )
        self.by_key[key] = nid
        return self.val(nid)

    def schedule(self) -> list[tuple[int, list[PlanNode], list[str]]]:
        """[(level, nodes computed, columns dropped after the level)] in evaluation order."""
        last: dict[int, int] = {n.id: n.level for n in self.nodes}
        for n in self.nodes:
            for d in n.deps:
                last[d] = max(last[d], n.level)
        levels = sorted({n.level for n in self.nodes})
        out = []
        for lv in levels:
            nodes = [n for n in self.nodes if n.level == lv]
            drops = [
                self.nodes[i].col
                for i, l_ in sorted(last.items())
                if l_ == lv and i not in self.keep
            ]
            out.append((lv, nodes, drops))
        return out

    def evaluate(self, frame: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        for _lv, nodes, drops in self.schedule():
            done: set[str] = set()
            for n in nodes:
                if n.group is not None and n.group not in done:
                    frame = self.groups[n.group].apply(frame, ctx)
                    done.add(n.group)
                elif n.frame_op is not None:
                    frame = n.frame_op(frame, ctx)
            exprs = [
                (n.expr if n.expr is not None else n.factory(ctx)).alias(n.col)  # type: ignore[misc]
                for n in nodes
                if n.expr is not None or n.factory is not None
            ]
            if exprs:
                frame = frame.with_columns(exprs)
            if drops:
                frame = frame.drop(drops)
        return frame


class _OfGroup:
    """All `of("T", …)` inner expressions of one ticker: one sub-DAG evaluated on the rows of
    the sids that carry `T` somewhere in the chunk (their whole history, so windows are
    complete), then the values of the row with PIT ticker `T` at t are joined on `session`.
    A session where several sids carry `T` is ambiguous and yields null."""

    def __init__(self, ticker: str, gid: int) -> None:
        self.ticker = ticker
        self.dag = _Dag(f"_o{gid}_")
        self.roots: list[tuple[str, pl.Expr]] = []

    def apply(self, frame: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        is_t = pl.col("ticker") == self.ticker
        sids = frame.filter(is_t).select("sid").unique()
        sub = frame.join(sids, on="sid", how="semi").sort(["sid", "session"])
        sub = self.dag.evaluate(sub, ctx)
        vals = (
            sub.filter(is_t)
            .select("session", *(e.alias(c) for c, e in self.roots))
            .filter(pl.len().over("session") == 1)
        )
        return frame.join(vals, on="session", how="left", maintain_order="left")


# --------------------------------------------------------------------------------------------
# Builder: AST -> DAG nodes

_FIELDS: dict[str, tuple[str, pl.Expr, pl.Expr]] = {
    "open": (F.PRICE, pl.col("open"), ts.adj_open()),
    "high": (F.PRICE, pl.col("high"), ts.adj_high()),
    "low": (F.PRICE, pl.col("low"), ts.adj_low()),
    "close": (F.PRICE, pl.col("close"), ts.adj_close()),
    "volume": (F.SHARES, pl.col("volume"), ts.adj_volume()),
}


def _text(e: A.Expr) -> str:
    return format_expr(e)


@dataclass
class _NoteSink:
    """Data-note counts of the `prepare` call in progress (frame ops add to `current`)."""

    current: Counter[str] = field(default_factory=Counter)


NOTE_AGO_AMBIGUOUS = "restate_ago_ambiguous_null"
"""A `years_ago` value whose restatement differs across its fact-date window."""
# dated kinds → restate mode; `shares_outstanding(adjusted=true)`: mul
_DATED = {"eps": "div", "short_interest": "mul"}


def _restate_tol(part: pl.DataFrame, ctx: PanelContext, mode: str,
                 notes: Counter[str] | None) -> pl.Series:  # fmt: skip
    """`restate` of `part` (`sid, session, value, ref_date, ref_sid, ref_tol_days, _r`). A row
    whose fact date is only known within ±`ref_tol_days` is restated at both ends of that
    window; if the two differ (a split inside it) the value is null (`NOTE_AGO_AMBIGUOUS`).
    Suspects are checked over the wider interval (from the window's start). Null reasons
    count distinct `_r` (the parts of one summed value are one item). The successor map of
    the provider (D-032, `successors` attribute) links a `ref_sid` to the row's sid (D-079)."""
    splits, suspects = ctx.splits, ctx.suspects
    assert splits is not None
    succ = getattr(ctx.event_provider, "successors", None)
    kw: dict[str, Any] = {"mode": mode, "successors": succ, "count_by": "_r"}
    tol = pl.duration(days=pl.col("ref_tol_days").fill_null(0))
    if part.select((pl.col("ref_tol_days").fill_null(0) == 0).all()).item():
        return restate(part, splits, suspects, notes=notes, **kw)
    lo = part.with_columns((pl.col("ref_date") - tol).alias("ref_date"))
    hi = part.with_columns((pl.col("ref_date") + tol).alias("ref_date"))
    v_lo = restate(lo, splits, suspects, notes=notes, **kw)
    v_hi = restate(hi, splits, suspects, **kw)
    j = pl.DataFrame({"lo": v_lo, "hi": v_hi, "_r": part["_r"]})
    same = (pl.col("lo") - pl.col("hi")).abs() <= 1e-12 * pl.col("lo").abs()
    amb = pl.col("lo").is_not_null() & pl.col("hi").is_not_null() & ~same
    if notes is not None:
        n = int(j.select(pl.col("_r").filter(amb).n_unique()).item())
        if n:
            notes[NOTE_AGO_AMBIGUOUS] += n
    return j.select(pl.when(pl.col("hi").is_not_null() & ~amb).then("lo").alias("value"))["value"]


def _explode_parts(df: pl.DataFrame) -> pl.DataFrame:
    """One row per summed part (D-079): a row whose `parts` list is set (a
    per-share value summed from facts of several filings) becomes one row per part with that
    part's `value, ref_date, ref_sid`; other rows stay one row. Keyed by `_r`."""
    cols = ["_r", "sid", "session", "value", "ref_date", "ref_sid", "ref_tol_days"]
    if "parts" not in df.columns:
        return df.select(cols)
    has = pl.col("parts").is_not_null()
    single = df.filter(~has).select(cols)
    multi = (
        df.filter(has)
        .select("_r", "sid", "session", "ref_tol_days", pl.col("ref_sid").alias("_rs"), "parts")
        .explode("parts")
        .unnest("parts")
        .with_columns(pl.coalesce("ref_sid", "_rs").alias("ref_sid"))  # unset → the row's
        .select(cols)
    )
    return pl.concat([single, multi.cast(single.schema)])  # type: ignore[arg-type]


def _restated(frame: pl.DataFrame, dated: pl.DataFrame, ctx: PanelContext, mode: str,
              notes: Counter[str]) -> pl.Series:  # fmt: skip
    """`dated` (provider `values_dated`, aligned with `frame`) in each row's session units.
    A value with `parts` (facts from several filings, D-079) is the sum of its parts, each
    restated from its own filing; null if any part is. Null-reason counts come from the
    own-session rows only (warm-up rows belong to the previous chunk), so chunk counts add
    up without overlap."""
    if ctx.splits is None:
        raise ValueError(
            "split-adjusted values need PanelContext.splits (engine.prepare_panel fills it)"
        )
    need = {"value", "ref_date", "ref_sid"}
    if dated.height != frame.height or not need <= set(dated.columns):
        raise ValueError(f"values_dated must return {sorted(need)} for {frame.height} rows")
    if "ref_tol_days" not in dated.columns:
        dated = dated.with_columns(pl.lit(0, pl.Int32).alias("ref_tol_days"))
    extra = [pl.col("parts")] if "parts" in dated.columns else []
    df = pl.concat(
        [frame.select("sid", "session"),
         dated.select(pl.col("value").cast(pl.Float64), pl.col("ref_date").cast(pl.Date),
                      pl.col("ref_sid").cast(pl.Utf8), pl.col("ref_tol_days"), *extra)],
        how="horizontal",
    ).with_row_index("_r")  # fmt: skip
    long = _explode_parts(df)
    own = pl.col("session") >= ctx.first_signal_session
    parts = []
    for mask, sink in ((own, notes), (~own, None)):
        part = long.filter(mask)
        if part.height:
            parts.append(part.select("_r").with_columns(_restate_tol(part, ctx, mode, sink)))
    if not parts:
        return pl.Series("value", [], dtype=pl.Float64)
    summed = (
        pl.concat(parts)
        .group_by("_r")
        .agg(pl.when(pl.col("value").null_count() == 0).then(pl.col("value").sum()).alias("v"))
    )
    out = df.select("_r").join(summed, on="_r", how="left", maintain_order="left")
    return out.get_column("v").rename("value")


class _Builder:
    def __init__(self, dag: _Dag, bench: str, sets: dict[str, Val], of_mode: bool = False,
                 sic_hindsight: bool = False, sink: _NoteSink | None = None):  # fmt: skip
        self.dag = dag
        self.bench = bench
        self.sets = sets  # "base" / "u" -> mask Val
        self.of_mode = of_mode
        self.sic_hindsight = sic_hindsight  # `universe: sic_hindsight: yes` (D-069 M-6)
        self.sink = sink if sink is not None else _NoteSink()

    # ------------------------------------------------------------------ helpers
    def _node(self, e: A.Expr, sset: str, kids: list[Val], v: Val, kind: str, *,
              warm: int | None = None, conv: _Conv | None = None, text: str | None = None,
              **kw: Any) -> Val:  # fmt: skip
        has_xs = v.has_xs or any(k.has_xs for k in kids)
        text = _text(e) if text is None else text
        key = f"[{sset}] {text}" if has_xs else text
        deps = v.deps.union(*(k.deps for k in kids))
        w = warm if warm is not None else max((k.warm for k in kids), default=0)
        full = dataclasses.replace(v, deps=deps, warm=w, has_xs=has_xs)
        conversions = tuple(conv.log) if conv is not None else ()
        return self.dag.add(key, kind, full, conversions=conversions, **kw)

    # ------------------------------------------------------------------ dispatch
    def build(self, e: A.Expr, sset: str) -> Val:
        if isinstance(e, A.Number):
            return _const_val(e.value, _NUM_DIM[e.dim])
        if isinstance(e, A.Bool):
            return _const_val(e.value, F.BOOL)
        if isinstance(e, A.Ident):
            return self._ident(e)
        if isinstance(e, A.Lag):
            return self._lag(e, sset)
        if isinstance(e, A.Call):
            return self._call(e, sset)
        if isinstance(e, A.String):
            raise CompileError(f"a string is not a value: {_text(e)}")
        kids = [self.build(k, sset) for k in A.children(e)]  # type: ignore[arg-type]
        conv = _Conv()
        v = _combine(e, kids, conv)
        if v.const is not None:
            return v
        kind = "logic" if isinstance(e, A.And | A.Or | A.Not | A.Compare) else "arith"
        return self._node(e, sset, kids, v, kind, conv=conv)

    def _ident(self, e: A.Ident) -> Val:
        name = e.name
        if name in _FIELDS:
            dim, raw, adj = _FIELDS[name]
            return Val(_finite(raw), dim, RAW, alt=_finite(adj))
        if name == "dollar_volume":
            return Val(_finite(ts.dollar_volume()), F.DOLLARS)
        spec = F.FUNCTIONS.get(name)
        if spec is None or spec.call_form:
            raise CompileError(f"unknown identifier {name!r}")
        if spec.category == "state":
            raise CompileError(f"position state {name!r} outside exit.when")
        if spec.category == "event":  # sic / sic2 / sic3: routed like event calls
            level = {"sic": 4, "sic3": 3, "sic2": 2}[name]
            args = {"level": level, "hindsight_ok": self.sic_hindsight}
            return self._event(e, spec, {}, kind="sic", args=args)
        if name == "session_of_month":
            v = Val(pl.lit(None), F.NUMBER)
            return self._node(e, "", [], v, "calendar",
                              factory=lambda ctx: cal.session_of_month(ctx.sessions))  # fmt: skip
        assert spec.impl is not None
        kind = "calendar" if spec.category == "calendar" else "series"
        return self._node(e, "", [], Val(spec.impl(), spec.result), kind, warm=spec.warmup({}))

    def _lag(self, e: A.Lag, sset: str) -> Val:
        if not isinstance(e.n, A.Number):
            raise CompileError("lag must be a constant")
        n = int(e.n.value)
        k = self.build(e.expr, sset)
        sp = ADJ if k.dim in SPACED else None
        v = Val(ts.lag(_Conv().to(k, sp, k.dim), n), k.dim, sp)
        return self._node(e, sset, [k], v, "lag", warm=k.warm + n)

    def _call(self, e: A.Call, sset: str) -> Val:
        spec = F.FUNCTIONS.get(e.name)
        if spec is None or e.name == LIST_CALL:
            raise CompileError(f"unknown function {e.name!r}")
        bound = _bind(spec, e)
        if bound is None:
            raise CompileError(f"{e.name}(): arguments do not bind")
        cat = spec.category
        if cat == "elementwise":
            kids = [self.build(bound[a.name], sset) for a in spec.args]
            conv = _Conv()
            v = _combine(e, kids, conv)
            return self._node(e, sset, kids, v, "arith", conv=conv)
        if e.name == "month_return":
            return self._month_return(e, spec, bound)
        if cat == "series":
            return self._series(e, spec, bound, sset)
        if cat == "xs":
            return self._xs(e, spec, bound, sset)
        if cat == "of":
            return self._of(e, bound)
        if cat == "event":
            return self._event(e, spec, bound)
        raise CompileError(f"{e.name}() must be rewritten before compilation")

    def beta_vs(self, n: int, ticker: str) -> Val:
        """`beta(n)` of each sid against `ticker`'s daily returns (M7 §4.2 hedge column
        `beta_h`): the `beta` primitive fed `of(ticker, return(1))`. The same node as the
        rule's own `beta(n)` when `ticker` is the benchmark (CSE)."""
        call = A.Call("beta", (A.Number(float(n)),))
        spec = F.FUNCTIONS["beta"]
        bound = _bind(spec, call)
        assert bound is not None
        if ticker == self.bench:
            return self._series(call, spec, bound, "u")
        return self._series(call, spec, bound, "u", bench=ticker)

    def _series(self, e: A.Call, spec: F.FunctionSpec, bound: dict[str, A.Expr],
                sset: str, bench: str | None = None) -> Val:  # fmt: skip
        kids: dict[str, Val] = {}
        windows: dict[str, int] = {}
        for a in spec.args:
            node = bound[a.name]
            if a.kind == "expr":
                kids[a.name] = self.build(node, sset)
            else:
                if not isinstance(node, A.Number):
                    raise CompileError(f"{e.name}({a.name}) must be a constant")
                windows[a.name] = int(node.value)
        dims = {n: k.dim for n, k in kids.items()}
        if spec.same:
            u = _unify(*(dims[s] for s in spec.same))
            if u is None:
                raise CompileError(f"{e.name}(): argument dimensions differ")
            dims.update({s: u for s in spec.same})
        conv = _Conv()
        args: list[Any] = []
        for a in spec.args:
            if a.kind == "expr":
                d = dims[a.name]
                args.append(conv.to(kids[a.name], ADJ if d in SPACED else None, d))
            else:
                args.append(windows[a.name])
        extra: list[Val] = []
        if e.name == "beta":
            ret1 = A.Call("return", (A.Number(1.0),))
            ticker = A.String(bench or self.bench)
            bret = self._of(A.Call("of", (ticker, ret1)), {"ticker": ticker, "expr": ret1})
            extra.append(bret)
            args.append(bret.expr)
        assert spec.impl is not None
        expr = spec.impl(*args)
        dim = spec.result
        if dim.startswith("="):
            dim = dims[dim[1:]]
        space = (RAW if e.name == "avg_volume" else ADJ) if dim in SPACED else None
        allk = [*kids.values(), *extra]
        warm = max((k.warm for k in allk), default=0) + spec.warmup(windows)
        text = None if bench is None else f"{_text(e)} vs {format_expr(A.String(bench))}"
        return self._node(e, sset, allk, Val(expr, dim, space), "series", warm=warm, conv=conv,
                          text=text)  # fmt: skip

    def _month_return(self, e: A.Call, spec: F.FunctionSpec, bound: dict[str, A.Expr]) -> Val:
        """`month_return(k)` (M7 §9): a frame op, since its anchors come from the session
        calendar (`ctx.sessions`) and are looked up by join, not by a fixed bar offset."""
        node = bound["k"]
        if not isinstance(node, A.Number):
            raise CompileError("month_return(k) must be a constant")
        k = int(node.value)
        col = f"{self.dag.prefix}{len(self.dag.nodes)}"

        def op(frame: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
            return frame.with_columns(ts.month_return(frame, k, ctx.sessions).alias(col))

        val = Val(pl.col(col), F.NUMBER)
        return self._node(e, "", [], val, "series", warm=spec.warmup({"k": k}), frame_op=op)

    def _xs(self, e: A.Call, spec: F.FunctionSpec, bound: dict[str, A.Expr], sset: str) -> Val:
        if self.of_mode or sset not in self.sets:
            raise CompileError(f"{e.name}(): cross-sectional function outside a set context")
        mask = self.sets[sset]
        conv = _Conv()
        kids = [mask]
        # `by=`: the group key is its own node, computed before this one; a constant
        # key is one group and compiles to the ungrouped expression. The CSE key (canonical
        # text) carries `by` unless it is the omitted default.
        by: pl.Expr | None = None
        g = self.build(bound["by"], sset)
        if g.const is None:
            kids.append(g)
            by = g.expr
        if "x" in bound:
            x = self.build(bound["x"], sset)
            kids.append(x)
            ex = conv.to(x, RAW, x.dim) if x.dim in SPACED else x.expr
            consts = {a.name: _const(bound[a.name]) for a in spec.args if a.kind == "const"}
            if any(c is None for c in consts.values()):  # `winsorize(x, p)` (L4)
                raise CompileError(f"{e.name}(): constant argument expected")
            expr = spec.impl(ex, mask.expr, by, **consts)  # type: ignore[misc]
            dim = x.dim if spec.result == "=x" else spec.result
        else:
            expr = spec.impl(mask.expr, by)  # type: ignore[misc]
            dim = spec.result
        space = RAW if dim in SPACED else None
        warm = max((k.warm for k in kids[1:]), default=0)
        v = Val(expr, dim, space, has_xs=True)
        return self._node(e, sset, kids, v, "xs", warm=warm, conv=conv)

    def _of(self, e: A.Call, bound: dict[str, A.Expr]) -> Val:
        if self.of_mode:
            raise CompileError("nested of() is not supported")
        ticker_node = bound["ticker"]
        if not isinstance(ticker_node, A.String):
            raise CompileError("of(): ticker must be a string")
        ticker = ticker_node.value
        key = _text(e)
        if key in self.dag.by_key:
            return self.dag.val(self.dag.by_key[key])
        group = self.dag.groups.get(ticker)
        if group is None:
            group = _OfGroup(ticker, len(self.dag.groups))
            self.dag.groups[ticker] = group
        inner = _Builder(group.dag, self.bench, {}, of_mode=True,
                         sic_hindsight=self.sic_hindsight,
                         sink=self.sink).build(bound["expr"], "of")  # fmt: skip
        conv = _Conv()
        root = conv.to(inner, RAW, inner.dim) if inner.dim in SPACED else inner.expr
        group.dag.keep |= inner.deps
        col = f"{self.dag.prefix}{len(self.dag.nodes)}"
        group.roots.append((col, root))
        space = RAW if inner.dim in SPACED else None
        v = Val(pl.col(col), inner.dim, space, warm=inner.warm)
        return self.dag.add(key, "of", v, group=ticker, conversions=tuple(conv.log))

    def _event(self, e: A.Call | A.Ident, spec: F.FunctionSpec, bound: dict[str, A.Expr], *,
               kind: str | None = None, args: dict[str, Any] | None = None) -> Val:  # fmt: skip
        """Event node: a frame op calling the provider (`flags` for boolean kinds, `values`
        for numeric ones: dollars / number / sessions; null = unknown, kept as null in both).
        Event identifiers (`sic`) pass their provider `kind` and constant `args` directly.
        `shares_outstanding(adjusted=true)` and `eps` read `values_dated` and are restated
        into t's units (`_restated`)."""
        args = dict(args or {})
        windows: dict[str, int] = {}
        for a in spec.args:
            node = bound[a.name]
            if isinstance(node, A.Bool):
                args[a.name] = bool(node.value)
            elif isinstance(node, A.String):
                args[a.name] = node.value
            elif isinstance(node, A.Number):
                if a.kind in ("sessions", "window"):
                    args[a.name] = windows[a.name] = int(node.value)
                else:
                    args[a.name] = float(node.value)
            elif isinstance(node, A.Call) and node.name == LIST_CALL:
                args[a.name] = [x.value for x in node.args if isinstance(x, A.String)]
            else:
                raise CompileError(f"{e.name}({a.name}) must be a constant")
        kind = kind or e.name
        col = f"{self.dag.prefix}{len(self.dag.nodes)}"
        numeric = spec.result != F.BOOL
        mode = _DATED.get(kind)
        if kind == "shares_outstanding" and args.pop("adjusted", False):
            mode = "mul"
        sink = self.sink

        def op(frame: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
            provider = ctx.event_provider or NullEventProvider()
            keys = frame.select("sid", "session")
            if mode is not None:
                dated = getattr(provider, "values_dated", None)
                if dated is None:
                    raise EventDataUnavailable(f"{kind}() needs a provider with values_dated()")
                out = _restated(frame, dated(kind, args, keys), ctx, mode, sink.current)
            elif numeric:
                values = getattr(provider, "values", None)
                if values is None:
                    raise EventDataUnavailable(f"{kind}() needs a provider with values()")
                out = values(kind, args, keys).cast(pl.Float64)
            else:  # null = unknown (D-069 M-3): propagated, never read as false
                out = provider.flags(kind, args, keys).cast(pl.Boolean)
            if out.len() != frame.height:
                raise ValueError(f"event provider returned {out.len()} values for "
                                 f"{frame.height} rows")  # fmt: skip
            return frame.with_columns(out.alias(col))

        warm = spec.warmup(windows)
        # provider values of price/share dims are raw (as reported, e.g. XBRL shares)
        space = RAW if spec.result in SPACED else None
        val = Val(pl.col(col), spec.result, space)
        return self._node(e, "", [], val, "event", warm=warm, frame_op=op)


# --------------------------------------------------------------------------------------------
# AST preparation: params, market rewrites


def _map_expr(e: A.Expr, f: Callable[[A.Expr], A.Expr | None]) -> A.Expr:
    """Bottom-up rewrite: children first, then `f` (None = keep)."""
    if isinstance(e, A.Call):
        args = tuple(_map_expr(a, f) for a in e.args)
        kws = tuple(dataclasses.replace(k, value=_map_expr(k.value, f)) for k in e.kwargs)
        e = dataclasses.replace(e, args=args, kwargs=kws)
    elif isinstance(e, A.Lag):
        e = dataclasses.replace(e, expr=_map_expr(e.expr, f), n=_map_expr(e.n, f))
    elif isinstance(e, A.Unary | A.Not):
        e = dataclasses.replace(e, operand=_map_expr(e.operand, f))
    elif isinstance(e, A.Binary | A.Compare | A.And | A.Or):
        e = dataclasses.replace(e, left=_map_expr(e.left, f), right=_map_expr(e.right, f))
    out = f(e)
    return e if out is None else out


def _rewriter(params: Mapping[str, tuple[float, str | None]], bench: str):
    def f(e: A.Expr) -> A.Expr | None:
        if isinstance(e, A.Ident) and e.name in params:
            value, hint = params[e.name]
            return A.Number(value, hint, span=e.span)  # type: ignore[arg-type]
        if isinstance(e, A.Call) and e.name in ("market_return", "rel_return"):
            n = e.args[0] if e.args else e.kwargs[0].value
            mret = A.Call("of", (A.String(bench), A.Call("return", (n,))), span=e.span)
            if e.name == "market_return":
                return mret
            return A.Binary("-", A.Call("return", (n,)), mret, span=e.span)
        return None

    return f


def _prepare_rule(rule: A.Rule, report: CheckReport) -> A.Rule:
    r = desugar(rule)
    hints = {F.LIT: None, F.FRAC: "fraction", F.SESSIONS: "sessions"}
    params = {n: (float(p.value), hints[p.dim]) for n, p in report.params.items()}
    bench = (r.portfolio.benchmark if r.portfolio else None) or "SPY"
    f = _rewriter(params, bench)

    def m(e: A.Expr | None) -> A.Expr | None:
        return None if e is None else _map_expr(e, f)

    u = r.universe or A.Universe()
    universe = dataclasses.replace(u, where=m(u.where))
    rank = r.entry.rank
    if rank is not None:
        rank = dataclasses.replace(rank, expr=m(rank.expr), top=m(rank.top))
    entry = dataclasses.replace(r.entry, when=m(r.entry.when), rank=rank)
    entry_short = r.entry_short
    if entry_short is not None:
        rank_s = entry_short.rank
        if rank_s is not None:
            rank_s = dataclasses.replace(rank_s, expr=m(rank_s.expr), top=m(rank_s.top))
        entry_short = dataclasses.replace(entry_short, when=m(entry_short.when), rank=rank_s)
    ex = r.exit
    exit_ = dataclasses.replace(ex, stop=m(ex.stop), target=m(ex.target),
                                trailing=m(ex.trailing), max_hold=m(ex.max_hold),
                                when=m(ex.when))  # fmt: skip
    size = dataclasses.replace(r.size, amount=m(r.size.amount), using=m(r.size.using))
    p = r.portfolio or A.Portfolio()
    portfolio = dataclasses.replace(
        p,
        max_positions=m(p.max_positions),
        max_position=m(p.max_position),
        hold_rank=m(p.hold_rank),
        max_new_per_day=m(p.max_new_per_day),
        max_gross=m(p.max_gross),
        max_short_positions=m(p.max_short_positions),
        hold_rank_short=m(p.hold_rank_short),
        net_target=m(p.net_target),
        reweight_band=m(p.reweight_band),
        max_per_sector=m(p.max_per_sector),
        hedge_ratio=m(p.hedge_ratio),
        hedge_band=m(p.hedge_band),
        vol_target=m(p.vol_target),
        vol_target_window=m(p.vol_target_window),
    )
    return dataclasses.replace(r, universe=universe, entry=entry, entry_short=entry_short,
                               exit=exit_, size=size, portfolio=portfolio)  # fmt: skip


def _const(e: A.Expr | None) -> float | None:
    """Value of a constant expression (literals only, params already substituted)."""
    if e is None:
        return None
    if isinstance(e, A.Number):
        return e.value
    if isinstance(e, A.Unary):
        v = _const(e.operand)
        return None if v is None else -v
    if isinstance(e, A.Binary):
        a, b = _const(e.left), _const(e.right)
        return None if a is None or b is None else _fold(e.op, a, b)
    return None


def _int(e: A.Expr | None) -> int | None:
    v = _const(e)
    return None if v is None else int(round(v))


def _stateful(e: A.Expr) -> bool:
    return any(isinstance(n, A.Ident) and n.name in STATE_COLUMNS for n in A.walk(e))


def _or_terms(e: A.Expr) -> list[A.Expr]:
    out: list[A.Expr] = []
    stack = [e]
    while stack:
        n = stack.pop()
        if isinstance(n, A.Or):
            stack.extend((n.right, n.left))
        else:
            out.append(n)
    return out


def _or_chain(terms: list[A.Expr]) -> A.Expr:
    out = terms[0]
    for t in terms[1:]:
        out = A.Or(out, t)
    return out


# --------------------------------------------------------------------------------------------
# Plan


@dataclass
class CompiledPlan:
    """A compiled rule: `prepare` builds the panel, `state_exit` evaluates the residual."""

    rule: A.Rule  # desugared, params substituted, market functions rewritten
    params: dict[str, int | float]
    warmup_bars: int  # §7.6 (param grid max), from the checker
    dag: _Dag
    outputs: dict[str, Val]
    rank_order: str | None
    top_n: int | None
    residual: pl.Expr | None
    exports: dict[str, pl.Expr]
    residual_text: str | None
    spec_exit: ExitSpec
    spec_sizing: SizingSpec
    spec_portfolio: PortfolioSpec
    size_amount: float | None = None
    #: Short leg (M7 §3, `entry_short`): rank order / top-N, like `rank_order` / `top_n`.
    rank_order_short: str | None = None
    top_n_short: int | None = None
    #: Protocol v3 extension columns the panel carries (`required_extensions` of the specs,
    #: in `EXTENSION_COLUMNS` order; empty for every M2 rule, whose panel is unchanged).
    extensions: tuple[str, ...] = ()
    notes: list[str] = field(default_factory=list)
    #: SIC: column of the `<sic basis>` node when the rule reads `sic`/`sic2`/`sic3`.
    sic_basis_col: str | None = None
    #: Run data notes (restatement hook, copied into `metrics["data_notes"]`): `sic_rows_pit`,
    #: `sic_rows_hindsight`, `sic_rows_null` over own-session universe rows and the
    #: `restate_*_null` counts of own-session rows. The sum over prepared chunks
    #: (`_chunk_notes`), refreshed in place after each `prepare`. Not part of any hash.
    data_notes: Counter[str] = field(default_factory=Counter)
    note_sink: _NoteSink = field(default_factory=_NoteSink)
    _chunk_notes: dict[tuple[Any, Any], Counter[str]] = field(default_factory=dict)
    #: Used when the engine's `PanelContext` carries no provider (
    #: `trdl.edgar.provider.attach_provider`). Not part of any hash.
    event_provider: EventProvider | None = None

    # ------------------------------------------------------------------ specs
    def exit_spec(self) -> ExitSpec:
        return self.spec_exit

    def sizing_spec(self) -> SizingSpec:
        return self.spec_sizing

    def portfolio_spec(self) -> PortfolioSpec:
        return self.spec_portfolio

    @property
    def nodes(self) -> list[PlanNode]:
        return list(self.dag.nodes)

    @property
    def state_columns(self) -> tuple[str, ...]:
        """`_st_*` columns `prepare(..., state_inputs=True)` adds for the residual."""
        return tuple(self.exports)

    @property
    def required_columns(self) -> frozenset[str]:
        """Chunk columns the plan reads."""
        exprs: list[pl.Expr] = [v.expr for v in self.outputs.values()]
        exprs += list(self.exports.values())
        for dag in (self.dag, *(g.dag for g in self.dag.groups.values())):
            exprs += [n.expr for n in dag.nodes if n.expr is not None]
        for g in self.dag.groups.values():
            exprs += [e for _, e in g.roots]
        names: set[str] = {"sid", "session", "close", "type", "identity_uncertain"}
        for e in exprs:
            names |= set(e.meta.root_names())
        if self.dag.groups or self.rule.universe and self.rule.universe.tickers:
            names.add("ticker")
        return frozenset(n for n in names if not n.startswith("_"))

    # ------------------------------------------------------------------ prepare
    def prepare(
        self, chunk: pl.DataFrame, ctx: PanelContext, *, state_inputs: bool = False
    ) -> pl.DataFrame:
        """`PANEL_COLUMNS` rows, one per chunk row, sorted by (session, sid).

        With ``state_inputs`` the `_st_*` columns the residual reads are appended."""
        missing = self.required_columns - set(chunk.columns)
        if missing:
            raise ValueError(f"chunk lacks columns {sorted(missing)}")
        if chunk.select(pl.struct("sid", "session").is_duplicated().any()).item():
            raise ValueError("chunk has duplicate (sid, session) rows")
        if ctx.event_provider is None and self.event_provider is not None:
            ctx = dataclasses.replace(ctx, event_provider=self.event_provider)
        frame = ts.with_session_index(
            chunk.with_columns(pl.col("sid").cast(pl.Utf8), pl.col("session").cast(pl.Date)),
            ctx.sessions,
        )
        self.note_sink.current = Counter()
        frame = self.dag.evaluate(frame, ctx)
        out = self._assemble(frame, ctx, state_inputs)
        self.record_chunk_notes(ctx, self.note_sink.current)
        return out

    # ------------------------------------------------------------------ data notes
    @staticmethod
    def _chunk_key(ctx: PanelContext) -> tuple[Any, Any]:
        return (ctx.first_signal_session, ctx.sessions[-1])

    def chunk_notes(self, ctx: PanelContext) -> dict[str, int]:
        """The data-note counts recorded for `ctx`'s chunk (empty if none)."""
        return dict(sorted(self._chunk_notes.get(self._chunk_key(ctx), Counter()).items()))

    def record_chunk_notes(self, ctx: PanelContext, notes: Mapping[str, int]) -> None:
        """Set (not add) the counts of `ctx`'s chunk and refresh `data_notes` (also used by
        the panel cache to restore the counts of a cached panel)."""
        self._chunk_notes[self._chunk_key(ctx)] = Counter(
            {str(k): int(v) for k, v in notes.items() if v}
        )
        self._refresh_notes()

    def reset_data_notes(self) -> None:
        """Forget every chunk's counts (the engine calls it at the start of a run)."""
        self._chunk_notes.clear()
        self._refresh_notes()

    def _refresh_notes(self) -> None:
        total: Counter[str] = Counter()
        for key in sorted(self._chunk_notes):
            total.update(self._chunk_notes[key])
        self.data_notes.clear()
        self.data_notes.update(total)

    def data_note_lines(self, notes: Mapping[str, int]) -> list[str]:
        """Labelled assumption lines for the run summary (M7 §2.3, restatement hook). Null-reason
        counts are "set to null, never guessed"; SIC counts say whether hindsight (current)
        SIC was used (`sic_hindsight: yes`) or read as null (default, D-069 M-6)."""
        out: list[str] = []
        nulls = {k: v for k, v in sorted(notes.items()) if not k.startswith("sic_rows_") and v}
        if nulls:
            listed = ", ".join(f"{k} {v}" for k, v in nulls.items())
            out.append(f"ASSUMPTION data notes (values set to null, never guessed): {listed}")
        pit, hind, null = (int(notes.get(f"sic_rows_{b}", 0)) for b in ("pit", "hindsight", "null"))
        total = pit + hind + null
        if total:
            pct = f"{100.0 * hind / total:.1f}"
            if self.rule.universe is not None and self.rule.universe.sic_hindsight is True:
                out.append(
                    f"ASSUMPTION SIC: {pct} % of universe rows use hindsight (current) SIC "
                    f"(sic_hindsight: yes; {hind} of {total} rows; {pit} point-in-time, "
                    f"{null} unknown → null)"
                )
            else:
                out.append(
                    f"ASSUMPTION SIC: point-in-time only; {pct} % of universe rows had only "
                    f"hindsight SIC and read as null ({hind} of {total} rows; {pit} "
                    f"point-in-time, {null} unknown → null)"
                )
        return out

    def _assemble(self, frame: pl.DataFrame, ctx: PanelContext, state_inputs: bool):
        o = self.outputs
        live = pl.col("session") >= ctx.first_signal_session
        base = pl.col(self.dag.nodes[self.dag.by_key["<base set>"]].col)
        where = o["where"].expr.fill_null(False)
        uncertain = pl.col("identity_uncertain").fill_null(True)
        reason = (
            pl.when(pl.col("type").is_null())
            .then(pl.lit("null_type"))
            .when(uncertain if not self.rule.universe.include_uncertain else pl.lit(False))  # type: ignore[union-attr]
            .then(pl.lit("identity_uncertain"))
            .otherwise(None)
        )
        u = (base & where & live).alias("u")
        cols: list[pl.Expr] = [
            pl.col("sid"),
            pl.col("session"),
            u,
            pl.when(live & where & ~base).then(reason).otherwise(None).alias("u_excl"),
            (u & o["when"].expr.fill_null(False)).alias("_c0"),
            (o["rank"].expr if "rank" in o else pl.lit(None, pl.Float64)).alias("_score"),
            (live & o["x"].expr.fill_null(False) if "x" in o else pl.lit(False)).alias("x"),
        ]
        for name in ("stop_dist", "target_dist", "trail_dist", "size_frac"):
            v = o.get(name)
            e = pl.when(live & (v.expr > 0)).then(v.expr) if v is not None else pl.lit(None)
            cols.append(e.cast(pl.Float64).alias(name))
        cols.append(pl.lit(None, dtype=pl.Int32).alias("max_hold"))
        if state_inputs:
            cols += [e.alias(n) for n, e in self.exports.items()]
        if self.sic_basis_col is not None:
            self._count_sic(frame, u)
        out = frame.select(cols)

        out = _select_leg(out, ("_c0", "_score"), ("c", "score", "e"), self.rank_order,
                          self.top_n)  # fmt: skip
        if self.extensions:
            out = self._extensions(out, frame, live, u)
        names = list(PANEL_COLUMNS) + list(self.extensions)
        if state_inputs:
            names += list(self.exports)
        out = out.sort(["session", "sid"]).select(names)
        return out.cast(panel_schema(self.extensions))  # type: ignore[arg-type]

    def _extensions(
        self, out: pl.DataFrame, frame: pl.DataFrame, live: pl.Expr, u: pl.Expr
    ) -> pl.DataFrame:
        """Protocol v3 columns (M7 §1.3) at the signal close t: the short leg `c_s, e_s,
        score_s` (selected exactly like the long leg), `weight` (finite > 0, else null),
        `grp` and `beta_h` (own sessions only; warm-up rows are null / never signal)."""
        o = self.outputs
        cols: list[pl.Expr] = []
        if "c_s" in self.extensions:
            cols.append((u & o["when_s"].expr.fill_null(False)).alias("_c0s"))
            score = o["rank_s"].expr if "rank_s" in o else pl.lit(None, pl.Float64)
            cols.append(score.alias("_score_s"))
        if "weight" in self.extensions:
            w = o["weight"].expr
            cols.append(pl.when(live & (w > 0)).then(w).cast(pl.Float64).alias("weight"))
        for name in ("grp", "beta_h"):
            if name in self.extensions:
                e = o[name].expr
                cols.append(pl.when(live).then(e).cast(EXTENSION_COLUMNS[name]).alias(name))
        ext = frame.select(cols)
        out = pl.concat([out, ext], how="horizontal")
        if "c_s" in self.extensions:
            out = _select_leg(out, ("_c0s", "_score_s"), ("c_s", "score_s", "e_s"),
                              self.rank_order_short, self.top_n_short)  # fmt: skip
        return out

    def _count_sic(self, frame: pl.DataFrame, u: pl.Expr) -> None:
        """`sic_rows_{pit,hindsight,null}` over the universe rows of the own sessions (the
        basis of the 4-digit SIC, whether or not hindsight values are used)."""
        basis = pl.col(self.sic_basis_col).fill_null("null")  # type: ignore[arg-type]
        vc = frame.filter(u).select(basis.alias("b")).get_column("b").value_counts()
        for b, n in sorted(vc.iter_rows()):
            if b in ("pit", "hindsight", "null"):
                self.note_sink.current[f"sic_rows_{b}"] += int(n)

    # ------------------------------------------------------------------ state exit
    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        """Residual of `exit.when` on `held` (panel rows + `_st_*` + state columns); null →
        false. None when `exit.when` has no stateful part."""
        if self.residual is None:
            return None
        return held.select(self.residual.fill_null(False).alias("state_exit")).to_series()

    # ------------------------------------------------------------------ explain
    def explain(self) -> str:
        """Plan as text: nodes per level (dims, spaces, warmup, columns), drops, outputs,
        price-space conversions, specs."""
        lines = [
            f"plan: {len(self.dag.nodes)} nodes, warmup_bars={self.warmup_bars} (param grid max)",
            f"params: {self.params}",
        ]

        def node_lines(dag: _Dag, indent: str) -> None:
            for lv, nodes, drops in dag.schedule():
                lines.append(f"{indent}level {lv}:")
                for n in nodes:
                    dim = f"{n.dim}[{n.space}]" if n.space else n.dim
                    lines.append(
                        f"{indent}  {n.col:<8} {n.kind:<8} {dim:<14} warmup={n.warmup:<4} {n.key}"
                    )
                    for c in n.conversions:
                        lines.append(f"{indent}           convert: {c}")
                if drops:
                    lines.append(f"{indent}  drop: {', '.join(drops)}")

        node_lines(self.dag, "")
        for t, g in self.dag.groups.items():
            lines.append(f'of("{t}") sub-plan on the sids carrying {t} (joined on session):')
            node_lines(g.dag, "  ")
            for c, e in g.roots:
                lines.append(f"    root {c} = {e}")
        lines.append("outputs:")
        for name, v in self.outputs.items():
            src = ", ".join(self.dag.nodes[d].col for d in sorted(v.deps)) or str(v.expr)
            sp = f"[{v.space}]" if v.space else ""
            lines.append(f"  {name:<11} <- {src} ({v.dim}{sp})")
        if self.rank_order is None:
            lines.append("  score       <- sha256(sid|session) tie-break (P-6)")
        else:
            lines.append(
                f"  rank order  {self.rank_order} top={self.top_n} (score: lower = better)"
            )
        if "c_s" in self.extensions:
            lines.append(
                f"  short rank  {self.rank_order_short or 'sha256 tie-break'} "
                f"top={self.top_n_short}"
            )
        if self.extensions:
            lines.append(f"  extensions  {', '.join(self.extensions)}")
        if self.residual_text is not None:
            lines.append(f"state residual: {self.residual_text}")
            lines.append(f"  state inputs: {', '.join(self.exports) or '-'}")
        lines.append(f"exit: {self.spec_exit}")
        lines.append(f"size: {self.spec_sizing}")
        lines.append(f"portfolio: {self.spec_portfolio}")
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------
# Compilation


def compile_rule(rule: A.Rule, report: CheckReport) -> CompiledPlan:
    """Compile a parsed rule that `check` accepted (`report` supplies the resolved params,
    integer-ness from the source spelling, and the rule warmup)."""
    report.raise_on_error()
    r = _prepare_rule(rule, report)
    assert r.universe is not None and r.portfolio is not None
    bench = r.portfolio.benchmark or "SPY"
    dag = _Dag("_n")
    types = list(r.universe.types or ("CS",))
    base_expr = (
        pl.col("close").is_not_null()
        & pl.col("close").is_finite()
        & pl.col("type").is_in(types).fill_null(False)
    )
    if not r.universe.include_uncertain:
        base_expr = base_expr & ~pl.col("identity_uncertain").fill_null(True)
    if r.universe.tickers:
        base_expr = base_expr & pl.col("ticker").is_in(list(r.universe.tickers)).fill_null(False)
    base = dag.add("<base set>", "set", Val(base_expr, F.BOOL))
    sets = {"base": base}
    sink = _NoteSink()
    b = _Builder(dag, bench, sets, sic_hindsight=r.universe.sic_hindsight is True, sink=sink)
    outputs: dict[str, Val] = {}

    where = b.build(r.universe.where or A.Bool(True), "base")
    outputs["where"] = where
    u_val = Val(
        base.expr & where.expr.fill_null(False),
        F.BOOL,
        deps=base.deps | where.deps,
        warm=where.warm,
    )
    u = dag.add("<universe>", "set", u_val)
    sets["u"] = u
    outputs["when"] = b.build(r.entry.when, "u")

    rank_order: str | None = None
    top_n: int | None = None
    if r.entry.rank is not None:
        outputs["rank"] = _rank_output(b.build(r.entry.rank.expr, "u"), r.entry.rank.order)
        rank_order = r.entry.rank.order
        top_n = _int(r.entry.rank.top)

    # short leg (M7 §3): same DAG (CSE with the long side), its own candidates and top-N
    rank_order_short: str | None = None
    top_n_short: int | None = None
    if r.entry_short is not None:
        outputs["when_s"] = b.build(r.entry_short.when, "u")
        if r.entry_short.rank is not None:
            outputs["rank_s"] = _rank_output(b.build(r.entry_short.rank.expr, "u"),
                                             r.entry_short.rank.order)  # fmt: skip
            rank_order_short = r.entry_short.rank.order
            top_n_short = _int(r.entry_short.rank.top)

    ex = r.exit
    legs: dict[str, float | None] = {}
    for key, col in (("stop", "stop_dist"), ("target", "target_dist"), ("trailing", "trail_dist")):
        e = getattr(ex, key)
        legs[key] = None
        if e is None:
            continue
        v = b.build(e, "u")
        if v.dim in SPACED:
            outputs[col] = dataclasses.replace(v, expr=_Conv().to(v, RAW, v.dim), space=RAW)
        elif v.const is not None:
            legs[key] = float(v.const)
        else:
            raise CompileError(
                f"exit {key}: a non-constant fraction is not supported; write a price distance "
                f"(e.g. {format_expr(e)} * close)"
            )

    residual: pl.Expr | None = None
    residual_text: str | None = None
    exports: dict[str, pl.Expr] = {}
    if ex.when is not None:
        terms = _or_terms(ex.when)
        stateless = [t for t in terms if not _stateful(t)]
        stateful = [t for t in terms if _stateful(t)]
        if stateless:
            xv = b.build(_or_chain(stateless), "u")
            if xv.const is not False:
                outputs["x"] = xv
        if stateful:
            rb = _Residual(b, exports, outputs)
            rv = rb.build(_or_chain(stateful))
            residual = rv.expr
            residual_text = format_expr(_or_chain(stateful))

    size = r.size
    amount = _const(size.amount)
    if size.kind == "target_vol":
        assert size.using is not None and amount is not None
        uv = b.build(size.using, "u")
        outputs["size_frac"] = dataclasses.replace(uv, expr=_finite(pl.lit(amount) / uv.expr))

    if size.kind == "weight":  # §5.1: raw (dollars/number) weight input at t
        assert size.amount is not None
        wv = b.build(size.amount, "u")
        wexpr = _Conv().to(wv, RAW, wv.dim) if wv.dim in SPACED else wv.expr
        outputs["weight"] = dataclasses.replace(wv, expr=_finite(wexpr.cast(pl.Float64)),
                                                space=None)  # fmt: skip

    p = r.portfolio
    if p.max_per_sector is not None:  # §2.2: group key = the `sector_key` node at t
        gv = b.build(A.Ident(p.sector_key or "sic2"), "u")
        outputs["grp"] = dataclasses.replace(gv, expr=gv.expr.round(0).cast(pl.Int64))
    hedge = _hedge_spec(p)
    if hedge is not None:  # §4.2: β of each sid vs the hedge instrument (or the constant)
        if hedge.ratio == "beta":
            outputs["beta_h"] = b.beta_vs(hedge.beta_window, hedge.ticker)
        else:
            outputs["beta_h"] = _const_val(float(hedge.ratio), F.NUMBER)
    max_positions = _int(p.max_positions) or 10
    vol_target = _const(p.vol_target)
    spec_portfolio = PortfolioSpec(
        direction=r.direction or "long",
        max_positions=max_positions,
        max_position=_const(p.max_position),  # None -> min(1, max(1/N, 10%)) (§3.5)
        rebalance=p.rebalance or "daily",
        top_n=top_n,
        hold_rank=_int(p.hold_rank) if top_n is not None else None,
        max_new_per_day=_int(p.max_new_per_day),
        max_gross=_const(p.max_gross),
        benchmark=bench,
        max_short_positions=_int(p.max_short_positions),
        top_n_short=top_n_short,
        hold_rank_short=_int(p.hold_rank_short) if top_n_short is not None else None,
        net_target=_const(p.net_target) or 0.0,
        reweight=bool(p.reweight),
        reweight_band=_or(_const(p.reweight_band), PortfolioSpec.reweight_band),
        max_per_group=_int(p.max_per_sector),
        execution=p.execution or "next_open",
        exit_execution=p.exit_execution,
        hedge=hedge,
        vol_target=(
            None
            if vol_target is None
            else VolTargetSpec(vol_target, _or(_int(p.vol_target_window), _VOL_WINDOW))
        ),
    )
    if size.kind == "weight":
        spec_sizing = SizingSpec("weight")
    elif size.kind == "fixed":
        spec_sizing = SizingSpec("fixed", fraction=amount)
    elif size.kind == "equal":
        # long_short: per-leg 1/max_positions | 1/max_short_positions, resolved by the engine
        two = spec_portfolio.direction == "long_short"
        spec_sizing = SizingSpec("equal", fraction=None if two else 1.0 / max_positions)
    elif size.kind == "risk":
        spec_sizing = SizingSpec("risk", risk=amount)
    else:
        spec_sizing = SizingSpec("target_vol", fraction=amount)
    spec_exit = ExitSpec(
        stop_pct=legs["stop"],
        target_pct=legs["target"],
        trail_pct=legs["trailing"],
        uses_stop_dist="stop_dist" in outputs,
        uses_target_dist="target_dist" in outputs,
        uses_trail_dist="trail_dist" in outputs,
        max_hold=_int(ex.max_hold),
        uses_x="x" in outputs,
        has_state_exit=residual is not None,
    )
    try:
        validate_specs(spec_portfolio, spec_sizing, spec_exit)
    except ValueError as err:  # the checker reports these first (E309/E312)
        raise CompileError(str(err)) from err
    _refuse_pending(spec_portfolio)
    for v in outputs.values():
        dag.keep |= v.deps
    dag.keep |= base.deps
    sic_basis_col = _sic_basis_node(dag)
    return CompiledPlan(
        rule=r,
        params=dict(report.resolved_params()),
        warmup_bars=report.warmup_bars,
        dag=dag,
        outputs=outputs,
        rank_order=rank_order,
        top_n=top_n,
        rank_order_short=rank_order_short,
        top_n_short=top_n_short,
        extensions=required_extensions(spec_portfolio, spec_sizing),
        residual=residual,
        exports=exports,
        residual_text=residual_text,
        spec_exit=spec_exit,
        spec_sizing=spec_sizing,
        spec_portfolio=spec_portfolio,
        size_amount=amount,
        sic_basis_col=sic_basis_col,
        note_sink=sink,
    )


def _select_leg(
    out: pl.DataFrame,
    src: tuple[str, str],
    dst: tuple[str, str, str],
    rank_order: str | None,
    top_n: int | None,
) -> pl.DataFrame:
    """Candidates / score / top-N of one leg: `src` = (raw candidate flag, rank score),
    `dst` = (c, score, e) names. With a rank, a candidate needs a finite score; without one,
    the P-6 hash tie-break scores the candidates. Ties in top-N break by sid."""
    c0, s0 = src
    c, score, e = dst
    if rank_order is not None:
        ok = pl.col(c0) & pl.col(s0).is_not_null()
        out = out.with_columns(ok.alias(c)).with_columns(
            pl.when(c).then(s0).otherwise(None).alias(score)
        )
    else:
        cand = out.filter(c0).select("sid", "session")
        scored = cand.with_columns(hash_scores(cand).alias("_h"))
        out = out.join(scored, on=["sid", "session"], how="left", maintain_order="left")
        out = out.with_columns(pl.col(c0).alias(c), pl.col("_h").alias(score)).drop("_h")
    if top_n is not None:
        ranked = (
            out.filter(c)
            .select("sid", "session", score)
            .sort(["session", score, "sid"])
            .with_columns((pl.int_range(pl.len()).over("session") < top_n).alias("_e"))
            .select("sid", "session", "_e")
        )
        out = out.join(ranked, on=["sid", "session"], how="left", maintain_order="left")
        out = out.with_columns(pl.col("_e").fill_null(False).alias(e)).drop("_e")
    else:
        out = out.with_columns(pl.col(c).alias(e))
    return out


#: Engine features the compiler still refuses: a rule using one fails at compile time
#: instead of running one-sided, unscaled or unhedged. Empty since long-short (long/short legs),
#: vol-target (vol targeting) and beta-hedge (beta hedge) landed; kept for future engine features.
ENGINE_PENDING: dict[str, str] = {}

_VOL_WINDOW = 63  # VolTargetSpec default (`vol_target: x` without `using N`)


def _or(v: Any, default: Any) -> Any:
    return default if v is None else v


def _rank_output(rv: Val, order: str) -> Val:
    """Rank score (lower = better): the value in raw units, negated for `desc`."""
    score = _Conv().to(rv, RAW, rv.dim) if rv.dim in SPACED else rv.expr
    if order == "desc":
        score = -score
    return dataclasses.replace(rv, expr=_finite(score.cast(pl.Float64)), dim=F.NUMBER,
                               space=None)  # fmt: skip


def _hedge_spec(p: A.Portfolio) -> HedgeSpec | None:
    """`hedge` / `hedge_ratio` / `hedge_band` (M7 §4.1) as a `HedgeSpec` (None: no hedge).
    `hedge_ratio` is `beta(n)` (omitted = `beta(252)`) or a constant β."""
    if p.hedge is None:
        return None
    band = _or(_const(p.hedge_band), HedgeSpec.band)
    ratio = p.hedge_ratio
    if ratio is None:
        return HedgeSpec(p.hedge, "beta", HedgeSpec.beta_window, band)
    if isinstance(ratio, A.Call) and ratio.name == "beta":
        bound = _bind(F.FUNCTIONS["beta"], ratio)
        n = _int(next(iter(bound.values()))) if bound else None
        if n is None:
            raise CompileError("hedge_ratio: beta(n) needs a constant n")
        return HedgeSpec(p.hedge, "beta", n, band)
    c = _const(ratio)
    if c is None:
        raise CompileError("hedge_ratio must be beta(n) or a constant")
    return HedgeSpec(p.hedge, c, HedgeSpec.beta_window, band)


def _refuse_pending(pf: PortfolioSpec) -> None:
    used = {
        "long_short": pf.direction == "long_short",
        "vol_target": pf.vol_target is not None,
        "hedge": pf.hedge is not None,
    }
    pending = [f"{k} ({ENGINE_PENDING[k]})" for k, on in used.items() if on and k in ENGINE_PENDING]
    if pending:
        raise CompileError(
            f"not supported by the engine yet: {', '.join(pending)}; the rule is checked and "
            "hashed, but the engine cannot run it yet"
        )


def _sic_basis_node(dag: _Dag) -> str | None:
    """If the rule reads SIC (any `sic` event node, incl. `of()` sub-plans), add a kept
    `<sic basis>` node (provider `values("sic_basis")`) for the data notes; else None."""
    dags = (dag, *(g.dag for g in dag.groups.values()))
    if not any(n.kind == "event" and n.key in _SIC_IDENTS for d in dags for n in d.nodes):
        return None
    col = f"{dag.prefix}{len(dag.nodes)}"

    def op(frame: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        provider = ctx.event_provider or NullEventProvider()
        out = provider.values("sic_basis", {}, frame.select("sid", "session"))
        if out.len() != frame.height:
            raise ValueError(f"event provider returned {out.len()} values for "
                             f"{frame.height} rows")  # fmt: skip
        return frame.with_columns(out.cast(pl.String).alias(col))

    v = dag.add("<sic basis>", "event", Val(pl.lit(None), F.STRING), frame_op=op)
    nid = next(iter(v.deps))
    dag.keep.add(nid)
    return dag.nodes[nid].col


_SIC_IDENTS = frozenset({"sic", "sic2", "sic3"})


class _Residual:
    """Builds the stateful residual of `exit.when` as one expression over `_st_*` columns and
    the engine's state columns. Maximal stateless sub-expressions are DAG nodes (universe
    context) exported as `_st_<col>` panel columns; constants stay inline."""

    def __init__(self, b: _Builder, exports: dict[str, pl.Expr], outputs: dict[str, Val]):
        self.b = b
        self.exports = exports
        self.outputs = outputs
        self.conv = _Conv(residual=True)

    def _export(self, v: Val, label: str) -> Val:
        name = f"_st_{label}"
        self.exports[name] = v.expr
        self.outputs[name] = v
        alt = None
        if v.alt is not None:
            self.exports[name + "_alt"] = v.alt
            alt = pl.col(name + "_alt")
        return Val(pl.col(name), v.dim, v.space, alt=alt)

    def build(self, e: A.Expr) -> Val:
        if not _stateful(e):
            v = self.b.build(e, "u")
            if v.const is not None or v.expr.meta.is_literal():
                return v
            node = self.b.dag.nodes[max(v.deps)] if v.deps else None
            return self._export(v, node.col.lstrip("_") if node else format_expr(e))
        if isinstance(e, A.Ident):
            col, dim, space = STATE_COLUMNS[e.name]
            return Val(pl.col(col), dim, space)
        if isinstance(e, A.Call):
            spec = F.FUNCTIONS.get(e.name)
            bound = _bind(spec, e) if spec is not None else None
            if spec is None or bound is None or spec.category != "elementwise":
                raise CompileError(f"position state inside {e.name}() is not supported")
            kids = [self.build(bound[a.name]) for a in spec.args]
        else:
            kids = [self.build(k) for k in A.children(e)]  # type: ignore[arg-type]
        v = _combine(e, kids, self.conv)
        self._finish()
        return v

    def _finish(self) -> None:
        if self.conv.used_k and "_st_k" not in self.exports:
            self.exports["_st_k"] = ts.k_factor()
        if self.conv.used_s and "_st_S" not in self.exports:
            self.exports["_st_S"] = pl.col("S")


def compile_source(
    source: str | bytes,
    *,
    overrides: Mapping[str, str | int | float] | None = None,
    off_grid: bool = False,
) -> CompiledPlan:
    """Parse, check (raises `RuleErrors` on errors) and compile rule text."""
    text = decode_source(source)
    rule = parse(text)
    report = check(rule, source=text, overrides=overrides, off_grid=off_grid)
    return compile_rule(rule, report)


__all__ = [
    "STATE_COLUMNS",
    "CompileError",
    "CompiledPlan",
    "PlanNode",
    "Val",
    "compile_rule",
    "compile_source",
]
