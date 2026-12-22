"""T-LA-DSL: truncation invariance of `prepare` for EVERY registry function and EVERY
example rule (spec M2 §15), on synthetic panels and on a few real sids.

* **Right truncation.** `prepare` on the data known at the close of c (bars, splits, dividends,
  attribute snapshots and events available ≤ c; listings, spikes and corporate actions after c
  absent) equals `prepare` on the full data for every row with session ≤ c.
* **Left truncation.** A chunk that starts `warmup_sessions` (the rule's *inferred* warm-up)
  sessions before s0 equals the full-history computation for every row with session ≥ s0.

Both run the engine's own frame builder (`bars.adjust` → `SimInputs.from_chunk`), so the
features (`suspect_ca`, `adv20_usd`, …) and the D-049 series-break mask are covered too.
Comparison (D-026): floats within 1e-9 relative (1e-12 absolute), everything else exact; no
flips were observed, so none are tolerated.

The registry list is enumerated from `functions.FUNCTIONS` at collection time: a new function
is covered automatically (its argument text is generated from its `FunctionSpec`; an argument
kind or string name the generator does not know fails loudly). `test_guard_catches_leak`
registers a deliberately leaky `shift(-1)` function and checks the harness flags it.

All synthetic data is built in code. The real-data test reads the derived store under
`data/parquet` read-only for a handful of sids (development period only; skipped if absent).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import functools
import math
import random
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from trdl.config import EngineConfig, load_settings
from trdl.data.short_interest import SCHEMA as SHORT_SCHEMA
from trdl.data.store import ACTIONS_SCHEMA, Chunk, ChunkStats, Store
from trdl.dsl import ast as A
from trdl.dsl import functions as F
from trdl.dsl.compile import ADJ
from trdl.dsl.indicators.events import InMemoryEventProvider
from trdl.dsl.strategy import CompiledStrategy, load_rule
from trdl.edgar.provider import FUNDAMENTAL_KINDS, fundamental_spec, xbrl_dated
from trdl.edgar.xbrl import lookup_values, pit_parts, pit_values
from trdl.engine.bars import adjust
from trdl.engine.engine import SimInputs
from trdl.strategies.panel import PanelContext

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "rules" / "examples").glob("*.trdl"))
CFG = EngineConfig()
KEYS = ["sid", "session"]
REL, ABS = 1e-9, 1e-12
D0 = dt.date(2021, 1, 4)


# =========================================================================== synthetic world


@dataclasses.dataclass(frozen=True, eq=False)
class World:
    """Everything known at the end of the calendar; `known_at(c)` is what is known at c."""

    calendar: tuple[dt.date, ...]
    bars: pl.DataFrame  # raw: sid, session, ticker, src, open, high, low, close, volume
    splits: pl.DataFrame  # sid, execution_date, ratio
    divs: pl.DataFrame  # sid, ex_date, cash_amount
    attrs: pl.DataFrame  # sid, as_of, type, identity_uncertain
    events: pl.DataFrame  # sid, kind, available_session, form, items, value


def _calendar(n: int) -> tuple[dt.date, ...]:
    out, d = [], D0
    while len(out) < n:
        if d.weekday() < 5 and not (d.month == 7 and d.day == 5):  # one holiday gap
            out.append(d)
        d += dt.timedelta(days=1)
    return tuple(out)


@functools.cache
def synth_world(n_sids: int, n_sessions: int, cut: int, seed: int) -> World:
    """Random walks with, both before and after `cut`: a split, a reverse split, a dividend,
    a one-day price spike, an unrecorded split (D-044 `suspect_ca`, also ON the cut session),
    a new listing, a delisting, a halt, attribute snapshot changes and filing / insider
    events. Sid S000 trades as SPY (benchmark, `of`)."""
    rng = random.Random(seed)
    cal = _calendar(n_sessions)
    b = cut // 2  # "before" anchor
    a = cut + 2  # "after" anchor (all after-cut changes sit in (cut, n_sessions))
    splits = [(3, b, 2.0), (3, a + 3, 3.0), (12, b + 7, 0.5), (12, a + 1, 0.25)]
    divs = [(4, b + 2, 0.40), (4, a, 0.55), (13, b - 5, 0.20), (13, a + 4, 0.30)]
    spikes = {(5, b + 4): 1.8, (5, a): 1.9, (14, a + 1): 0.45}
    missed = [(18, b + 10, 2.0), (19, a + 1, 3.0), (20, cut, 2.0)]  # unrecorded splits (D-044)
    start = {6: a + 2, 7: b // 2, 15: cut + 1}  # listings (first bar index)
    end = {8: b + 6, 16: cut + 3}  # delistings (last bar index)
    rows = []
    for i in range(n_sids):
        sid = f"S{i:03d}"
        p = rng.uniform(4.0, 80.0)
        vol = rng.uniform(3e5, 4e6)
        for j, d in enumerate(cal):
            p *= math.exp(rng.gauss(0.0005, 0.025))
            if j < start.get(i, 0) or j > end.get(i, n_sessions):
                continue
            if j > 0 and rng.random() < 0.02:  # a missing bar (halt)
                continue
            mult = math.prod(r for (k, e, r) in splits if k == i and j < e)
            mult /= math.prod(r for (k, e, r) in missed if k == i and j >= e)
            c = p * spikes.get((i, j), 1.0)
            o = p * math.exp(rng.gauss(0, 0.012))
            h = max(o, c) * (1 + rng.uniform(0, 0.02))
            lo = min(o, c) * (1 - rng.uniform(0, 0.02))
            tk = "SPY" if i == 0 else f"T{i:03d}"
            rows.append((sid, d, tk, "day", o * mult, h * mult, lo * mult, c * mult, vol / mult))
    bars = pl.DataFrame(
        rows,
        schema=["sid", "session", "ticker", "src", "open", "high", "low", "close", "volume"],
        orient="row",
    )
    sp = pl.DataFrame(
        [(f"S{k:03d}", cal[j], r) for k, j, r in splits],
        schema={"sid": pl.Utf8, "execution_date": pl.Date, "ratio": pl.Float64},
        orient="row",
    )
    dv = pl.DataFrame(
        [(f"S{k:03d}", cal[j], c) for k, j, c in divs],
        schema={"sid": pl.Utf8, "ex_date": pl.Date, "cash_amount": pl.Float64},
        orient="row",
    )
    attr_rows = [
        (f"S{i:03d}", cal[0], "ETF" if i == 0 else ("CS" if i != 9 else None), False)
        for i in range(n_sids)
    ]
    attr_rows += [
        ("S010", cal[b], "ETF", False),
        ("S010", cal[a + 1], None, False),
        ("S011", cal[b + 3], "CS", True),
        ("S017", cal[a + 2], "CS", True),
    ]
    attrs = pl.DataFrame(
        attr_rows,
        schema={
            "sid": pl.Utf8,
            "as_of": pl.Date,
            "type": pl.Utf8,
            "identity_uncertain": pl.Boolean,
        },
        orient="row",
    )
    ev = []
    for i in range(1, n_sids):
        for j in range(3 + i % 4, n_sessions, 5):
            ev.append((f"S{i:03d}", "filed", cal[j], "8-K", ["2.02"] if j % 2 else ["7.01"], None))
        for j in range(5 + i % 6, n_sessions, 9):
            kind = "insider_buy" if (i + j) % 3 else "insider_sell"
            ev.append((f"S{i:03d}", kind, cal[j], None, None, float(10_000 * (1 + j % 7))))
    events = pl.DataFrame(
        ev,
        schema={
            "sid": pl.Utf8,
            "kind": pl.Utf8,
            "available_session": pl.Date,
            "form": pl.Utf8,
            "items": pl.List(pl.Utf8),
            "value": pl.Float64,
        },
        orient="row",
    ).with_columns(  # insider role flags for role-filtered rules (insider_cluster example)
        any_officer=pl.col("value") % 20_000 == 0,
        any_director=pl.col("value") >= 40_000,
        ceo_cfo=pl.col("value") == 70_000,
    )
    return World(cal, bars, sp, dv, attrs, events)


@dataclasses.dataclass(frozen=True, eq=False)
class Case:
    """One prepared chunk: the strategy frame and its context."""

    frame: pl.DataFrame
    ctx: PanelContext


def _chunk_case(w: World, lo: int, first: int, hi: int) -> Case:
    """The engine frame of calendar[lo..hi] (warm-up lo..first-1) knowing only data ≤ hi."""
    cal = w.calendar
    c_lo, c_hi = cal[lo], cal[hi]
    bars = w.bars.filter(pl.col("session").is_between(c_lo, c_hi)).sort(KEYS)
    sp = w.splits.filter(pl.col("execution_date") <= c_hi)  # full split table up to c
    dv = w.divs.filter(pl.col("ex_date").is_between(c_lo, c_hi))  # as `Store._load_chunk`
    adj = adjust(bars, sp, dv, min_factor=CFG.dividend_min_factor)
    chunk = Chunk(
        year=c_hi.year,
        start=cal[first],
        end=c_hi,
        sessions=cal[first : hi + 1],
        warmup=cal[lo:first],
        bars=adj.bars,
        actions=pl.DataFrame(schema=ACTIONS_SCHEMA),
        flags=adj.flags,
        stats=ChunkStats(bars.height, 0, 0, 0),
        attrs=w.attrs.filter(pl.col("as_of") <= c_hi),
    )
    frame = SimInputs.from_chunk(chunk, CFG).frame
    assert frame is not None
    known = w.events.filter(pl.col("available_session") <= c_hi)
    sessions = cal[lo : hi + 1]
    facts = _fundamental_facts(cal, w.bars["sid"].n_unique())
    hist, now = _sic_tables(cal, w.bars["sid"].n_unique())
    prov = _WithFundamentals(
        InMemoryEventProvider(  # SIC filings known at the cut; today's SIC is never truncated
            known,
            sessions,
            sic_history=hist.filter(pl.col("available_session") <= c_hi),
            sic_now=now,
            short_interest=_short_reports(cal, w.bars["sid"].n_unique()).filter(
                pl.col("available_session") <= c_hi
            ),
        ),
        facts.filter(pl.col("available_session") <= c_hi),  # filings known at the cut
    )
    # The applied split table known at the cut (D-034) and the D-044 candidates of
    # the frame, as `engine.panel_context` passes them (split restatement, T-LA-M7)
    splits = adj.applied.filter(pl.col("kind") == "split", pl.col("date") <= c_hi).select(
        pl.col("sid").cast(pl.Utf8), pl.col("date").alias("ex_date"),
        pl.col("value").alias("ratio"),
    )  # fmt: skip
    suspects = frame.filter(pl.col("suspect_ca").fill_null(False)).select(
        pl.col("sid").cast(pl.Utf8), "session"
    )
    if lo > 0:  # example-rule: the engine's ctx carries every D-044 suspect from the data start
        # (`Store.ca_history` ∪ own, restatement follow-up), not only the chunk's own frame rows
        suspects = _case(w, 0, first, hi).ctx.suspects
    ctx = PanelContext(sessions, cal[first], prov, splits=splits, suspects=suspects)
    return Case(frame, ctx)


@functools.cache
def _short_reports(cal: tuple[dt.date, ...], n_sids: int) -> pl.DataFrame:
    """Synthetic short interest (D-097): a report every 10 sessions, usable 10 sessions later,
    some only after every cut; one sid has none."""
    rows = [
        (f"S{i:03d}", cal[j], cal[j + 10], 1e4 * (i + 1) + 137.0 * j, 1.0 + (i * j) % 7)
        for i in range(1, n_sids - 1)
        for j in range(i % 10, len(cal) - 10, 10)
    ]
    return pl.DataFrame(rows, schema=SHORT_SCHEMA, orient="row")


@functools.cache
def _sic_tables(cal: tuple[dt.date, ...], n_sids: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Synthetic SIC history (`cik` = sid): per sid filings every 31 sessions with a SIC
    change every other filing, some only after every cut (hindsight rows before them), plus
    today's SIC (`companies`); one sid has no SIC at all."""
    hist, now = [], []
    for i in range(1, n_sids - 1):
        sid = f"S{i:03d}"
        start = 7 * (i % 20)
        for k, j in enumerate(range(start, len(cal), 31)):
            hist.append((sid, 1000 + 100 * (i % 7) + 10 * (k // 2) + i % 3, cal[j]))
        now.append((sid, str(9000 + i)))
    h = pl.DataFrame(hist, schema={"cik": pl.String, "sic": pl.Int32,
                                   "available_session": pl.Date}, orient="row")  # fmt: skip
    return h, pl.DataFrame(now, schema={"cik": pl.String, "sic": pl.String}, orient="row")


@functools.cache
def _fundamental_facts(cal: tuple[dt.date, ...], n_sids: int) -> pl.DataFrame:
    """Synthetic XBRL facts: per sid, filings at calendar sessions each reporting the
    last 6 quarters (with restatements of earlier ones) plus balance/share instants; some
    filings fall after every cut. `cik` = sid."""
    rng = random.Random(64)
    rows = []
    for i in range(1, n_sids):
        sid = f"S{i:03d}"
        for j in range(4 + i % 9, len(cal), 23):
            avail = cal[j]
            q_end = avail - dt.timedelta(days=30 + i % 20)
            for k in range(6):
                e = q_end - dt.timedelta(days=91 * k)
                st = e - dt.timedelta(days=90)
                for key in (
                    "revenue",
                    "gross_profit",
                    "net_income",
                    "operating_cash_flow",
                    "cost_of_revenue",
                    "gross_profit_full",
                    "buybacks",
                    "rnd",
                ):  # M7
                    rows.append(
                        (sid, key, st, e, float(rng.randint(-50, 400)), f"{sid}-{j}", avail)
                    )
                rows.append(  # fundamentals `eps()`: direct quarters, raw $/share
                    (sid, "eps_diluted", st, e, rng.randint(-20, 90) / 10, f"{sid}-{j}", avail)
                )
                for key in ("total_assets", "total_liabilities", "book_equity"):
                    rows.append(
                        (sid, key, None, e, float(rng.randint(500, 900)), f"{sid}-{j}", avail)
                    )
            rows.append((sid, "shares_outstanding", None, avail, float(rng.randint(10, 99)) * 1e5,
                         f"{sid}-{j}", avail))  # fmt: skip
    return pl.DataFrame(
        rows, orient="row",
        schema={"cik": pl.String, "key": pl.String, "start": pl.Date, "end": pl.Date,
                "value": pl.Float64, "accn": pl.String, "available_session": pl.Date},
    ).with_columns(pl.lit(None, pl.Datetime("us", "America/New_York")).alias("acceptance_et")).sort(
        "cik", "key", "available_session", "acceptance_et", "accn", "end"
    )  # fmt: skip


class _WithFundamentals:
    """`InMemoryEventProvider` + XBRL fundamental kinds via the real `pit_values` /
    `lookup_values` on the facts known at the chunk's cut (sid = cik)."""

    def __init__(self, inner: InMemoryEventProvider, facts: pl.DataFrame) -> None:
        self.inner, self.facts = inner, facts

    @cached_property
    def pit(self) -> pl.DataFrame:
        """`pit_values` of the known facts, folded once per provider (speed)."""
        return pit_values(self.facts)

    @cached_property
    def parts(self) -> pl.DataFrame:
        """`pit_parts` of the known facts (D-079: per-share facts dated per filing)."""
        return pit_parts(self.facts)

    def flags(self, kind: str, args: Any, keys: pl.DataFrame) -> pl.Series:
        return self.inner.flags(kind, args, keys)

    def values(self, kind: str, args: Any, keys: pl.DataFrame) -> pl.Series:
        if kind not in FUNDAMENTAL_KINDS:
            return self.inner.values(kind, args, keys)
        key, basis = fundamental_spec(kind, args)
        cik_of = keys.with_row_index("_row").select("_row", pl.col("sid").alias("cik"))
        vals = self.pit
        return lookup_values(vals, keys, cik_of, key, basis, int(args.get("years_ago", 0)))

    def values_dated(self, kind: str, args: Any, keys: pl.DataFrame) -> pl.DataFrame:
        """Value + fact date (`edgar.provider.xbrl_dated`), ref_sid = sid."""
        if kind == "short_interest":
            return self.inner.values_dated(kind, args, keys)
        key, basis = fundamental_spec(kind, args)
        cik_of = keys.with_row_index("_row").select("_row", pl.col("sid").alias("cik"))
        out = xbrl_dated(self.pit, keys, cik_of, key, basis, int(args.get("years_ago", 0)),
                         parts=self.parts)  # fmt: skip
        return out.with_columns(pl.when(pl.col("value").is_not_null()).then(keys["sid"])
                                .alias("ref_sid"))  # fmt: skip


# =========================================================================== comparison


def panel_of(strat: CompiledStrategy, case: Case) -> pl.DataFrame:
    """`prepare_with_state`, with adjusted-space `_st_*` exports restated in as-of-t units.

    The residual of `exit.when` reads price/share exports in adjusted space against the
    engine's adjusted state columns or the same row's `_st_k` / `_st_S` (§6, D-025): the
    level rescales by a per-sid constant when a later corporate action is loaded, the
    decision does not. So the level restated with the row's own factor is compared."""
    panel = strat.prepare_with_state(case.frame, case.ctx)
    fix = []
    for name, v in strat.plan.outputs.items():
        if name in panel.columns and name.startswith("_st_") and v.space == ADJ:
            factor = "_k" if v.dim == F.PRICE else "S"
            fix.append((pl.col(name) * pl.col(factor)).alias(name))
    if not fix:
        return panel
    k = case.frame.select(*KEYS, (pl.col("close") / pl.col("close_tr")).alias("_k"), "S")
    out = panel.join(k, on=KEYS, how="left", maintain_order="left").with_columns(fix)
    return out.select(panel.columns)


def diff(got: pl.DataFrame, want: pl.DataFrame) -> list[str]:
    """Mismatches between two panels over the same (sid, session) rows (D-026 tolerance)."""
    if got.columns != want.columns:
        return [f"columns {got.columns} != {want.columns}"]
    j = got.join(want, on=KEYS, how="full", suffix="_w", coalesce=True)
    out = []
    extra = j.filter(pl.col("u").is_null() | pl.col("u_w").is_null()).height
    if extra:
        out.append(f"{extra} rows present on one side only")
    for col in got.columns:
        if col in KEYS:
            continue
        x, y = pl.col(col), pl.col(f"{col}_w")
        if got.schema[col].is_float():
            tol = pl.max_horizontal(x.abs(), y.abs()) * REL + ABS
            bad = (x.is_null() != y.is_null()) | ((x - y).abs() > tol).fill_null(False)
        else:
            bad = x.ne_missing(y)
        rows = j.filter(bad)
        if rows.height:
            r = rows.select(*KEYS, col, f"{col}_w").row(0)
            out.append(f"{col}: {rows.height} rows differ, e.g. {r}")
    return out


def informative(panel: pl.DataFrame) -> bool:
    """The panel carries some signal (not a vacuous comparison)."""
    st = [c for c in panel.columns if c.startswith("_st_")]
    return bool(
        panel.select(
            pl.col("c").any()
            | pl.col("x").any()
            | pl.col("score").is_not_null().any()
            | pl.any_horizontal([pl.col(c).is_not_null().any() for c in st] or [pl.lit(False)])
        ).item()
    )


def right_truncation(strat: CompiledStrategy, w: World, first: int, cuts: list[int]):
    """(mismatch list, informative) over right cuts at `cuts` (all chunks start at 0)."""
    full = panel_of(strat, _case(w, 0, first, len(w.calendar) - 1))
    errs, info = [], False
    for c in cuts:
        got = panel_of(strat, _case(w, 0, first, c))
        want = full.filter(pl.col("session") <= w.calendar[c])
        errs += [f"right cut {c}: {m}" for m in diff(got, want)]
        info |= informative(got.filter(pl.col("session") >= w.calendar[first]))
    return errs, info


def left_truncation(strat: CompiledStrategy, w: World, s0: int):
    """A chunk with the rule's inferred warm-up before s0 vs the full history (rows ≥ s0)."""
    lo = s0 - strat.warmup_sessions
    assert lo > 0, "world too short for the rule's warm-up"
    last = len(w.calendar) - 1
    full = panel_of(strat, _case(w, 0, s0, last)).filter(pl.col("session") >= w.calendar[s0])
    got = panel_of(strat, _case(w, lo, s0, last)).filter(pl.col("session") >= w.calendar[s0])
    return [f"left s0={s0} (warmup {strat.warmup_sessions}): {m}" for m in diff(got, full)]


@functools.cache
def _case(w: World, lo: int, first: int, hi: int) -> Case:
    return _chunk_case(w, lo, first, hi)


# =========================================================================== registry rules

# synthetic registry world: 160 sessions, cut at 110 (after-cut changes in 111..118)
REG_WORLD = (24, 160, 110, 7)
REG_FIRST, REG_CUTS, REG_S0 = 60, [110, 130], 112

STRING_ARGS = {"ticker": '"SPY"', "form": '"8-K"', "side": '"buy"', "role": '"any"'}
NUMERIC_TEXT = ("close", "sma(close, 3)")
NUMBER_TEXT = ("rsi(3)", "rsi(5)")
BOOL_TEXT = ("close > open", "close > sma(close, 3)")
RANKABLE = {F.SHARES: "{e} * close", F.SESSIONS: "{e} / 1d"}  # rank scores: number/price/$
STATE_RHS = {F.NUMBER: "0", F.SESSIONS: "2d", F.PRICE: "sma(close, 3)"}


# window arguments whose default text (3) would need a warm-up longer than the world allows
WINDOW_ARGS = {("month_return", "k"): "1"}  # warmup 23·(k+1) bars (M7 §9)
CONST_ARGS = {("winsorize", "p"): "0.1"}  # p must be in (0, 0.5) (L4)


def _arg_text(fn: F.FunctionSpec, a: F.Arg, k: int) -> str:
    """Rule text for argument `a` (the k-th expression argument) of `fn`."""
    if (fn.name, a.name) in WINDOW_ARGS:
        return WINDOW_ARGS[(fn.name, a.name)]
    if a.kind == "window":
        return str(max(a.min, 3))
    if a.kind == "sessions":
        return f"{max(a.min, 3)}d"
    if a.kind == "string":
        if a.name in STRING_ARGS:
            return STRING_ARGS[a.name]
        if a.choices:
            return f'"{a.choices[0]}"'
        raise AssertionError(f"{fn.name}({a.name}): add a string value to STRING_ARGS")
    if a.kind == "list":
        return '["2.02"]'
    if a.kind == "const":
        return CONST_ARGS.get((fn.name, a.name), "0")
    if a.kind == "flag":
        return "true"
    if a.kind != "expr":
        raise AssertionError(f"{fn.name}({a.name}): unknown argument kind {a.kind!r}")
    dims = a.dims if a.dims is not None else F.NUMERIC
    if dims == {F.BOOL}:
        return BOOL_TEXT[k % 2]
    if dims <= F.NUMBER_LIKE:
        return NUMBER_TEXT[k % 2]
    return NUMERIC_TEXT[k % 2]


def call_text(fn: F.FunctionSpec) -> str:
    """`fn` called with its required arguments (positional), a leading optional expression
    (`sma(close, n)`), and a short `max=` cap (keyword) so warm-ups stay small; other optional
    arguments keep their defaults."""
    if not fn.call_form:
        return fn.name
    parts, k = [], 0
    for i, a in enumerate(fn.args):
        if a.default is None or (i == 0 and a.kind == "expr" and not a.keyword_only):
            parts.append(_arg_text(fn, a, k))
        elif a.name == "max" and a.kind in ("window", "sessions"):
            parts.append(f"max={10}{'d' if a.kind == 'sessions' else ''}")
        k += a.kind == "expr"
    return f"{fn.name}({', '.join(parts)})"


def rule_for(fn: F.FunctionSpec) -> str:
    """A rule whose panel carries `fn`'s value: booleans as the entry, numbers as the rank
    score, position state in `exit.when` (the engine supplies state; the stateless rest is
    exported as `_st_*`)."""
    e = call_text(fn)
    head = "name: la\nuniverse: price > 0\n"
    if fn.category == "state":
        rhs = STATE_RHS[fn.result]
        return (
            head
            + f"entry: close > 0\nexit:\n  when: {e} > {rhs}\n  max_hold: 5d\nsize: 10% of equity\n"
        )
    if fn.result == F.BOOL:
        return head + f"entry: {e}\nexit: held >= 3d\nsize: 10% of equity\n"
    score = RANKABLE.get(fn.result, "{e}").format(e=e)
    return (
        head + f"entry: close > 0\n  rank by {score} desc\nexit: held >= 3d\nsize: 10% of equity\n"
    )


def _check_rule(strat: CompiledStrategy, world: World, first: int, cuts: list[int], s0: int):
    errs, info = right_truncation(strat, world, first, cuts)
    errs += left_truncation(strat, world, s0)
    return errs, info


@pytest.mark.parametrize("name", sorted(F.FUNCTIONS))
def test_registry_function_truncation_invariance(name: str) -> None:
    strat = load_rule(rule_for(F.FUNCTIONS[name]))
    errs, info = _check_rule(strat, synth_world(*REG_WORLD), REG_FIRST, REG_CUTS, REG_S0)
    assert errs == [], f"{name}: lookahead\n" + "\n".join(errs)
    assert info, f"{name}: vacuous comparison (no signal in the panel)"


# Every cross-sectional function again with a non-constant `by=` group key that varies
# by sid and session (two groups), so the grouped partition is swept as well.
GROUP_BY = "by=if_else(close > sma(close, 3), 1, 0)"


def grouped_call_text(fn: F.FunctionSpec) -> str:
    text = call_text(fn)
    sep = "" if text.endswith("()") else ", "
    return f"{text[:-1]}{sep}{GROUP_BY})"


@pytest.mark.parametrize("name", sorted(n for n, f in F.FUNCTIONS.items() if f.category == "xs"))
def test_registry_grouped_xs_truncation_invariance(name: str) -> None:
    fn = F.FUNCTIONS[name]
    assert any(a.name == "by" for a in fn.args), name
    src = rule_for(fn).replace(call_text(fn), grouped_call_text(fn))
    strat = load_rule(src)
    assert GROUP_BY in strat.source_text
    errs, info = _check_rule(strat, synth_world(*REG_WORLD), REG_FIRST, REG_CUTS, REG_S0)
    assert errs == [], f"{name}(by=): lookahead\n" + "\n".join(errs)
    assert info, f"{name}(by=): vacuous comparison (no signal in the panel)"


def test_registry_rules_cover_every_function() -> None:
    """Every registry name appears in its generated rule (guards the generator itself)."""
    for name, fn in F.FUNCTIONS.items():
        strat = load_rule(rule_for(fn))
        assert name in strat.source_text, name


# --------------------------------------------------------------------------- guard the guard


def _leak(x: pl.Expr) -> pl.Expr:
    """Deliberately leaky: tomorrow's value (shift −1)."""
    return x.shift(-1).over("sid")


def test_guard_catches_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = F.FunctionSpec(
        name="leak_next", category="series", result="=x",
        args=(F.Arg("x", "expr", A.Ident("close"), dims=frozenset(F.NUMERIC)),),
        impl=_leak,
    )  # fmt: skip
    monkeypatch.setitem(F.FUNCTIONS, "leak_next", spec)
    strat = load_rule(rule_for(spec))
    errs, _ = right_truncation(strat, synth_world(*REG_WORLD), REG_FIRST, REG_CUTS)
    assert errs, "a shift(-1) function must fail right-truncation invariance"
    assert any("score" in e for e in errs)


# =========================================================================== example rules

EX_WORLD = (40, 720, 640, 3)
EX_FIRST, EX_CUTS, EX_S0 = 330, [640, 700], 600


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_example_rule_truncation_invariance(path: Path) -> None:
    strat = load_rule(path)
    errs, info = _check_rule(strat, synth_world(*EX_WORLD), EX_FIRST, EX_CUTS, EX_S0)
    assert errs == [], f"{path.name}: lookahead\n" + "\n".join(errs)
    assert info, f"{path.name}: vacuous comparison"


def test_examples_present() -> None:
    assert {p.stem for p in EXAMPLES} >= {"sma_dip", "momentum_12_1", "rsi2_meanrev"}


# =========================================================================== real data

REAL_TICKERS = ("SPY", "AAPL", "TSLA", "MSFT", "XOM", "NVDA", "ZM")
"""AAPL 4:1 and TSLA 5:1 split on 2020-08-31 (after the first cut); MSFT/XOM pay quarterly
dividends; ZM listed 2019-04-18; NVDA has a 4:1 split on 2021-07-20 (after the period)."""
REAL_FIRST = dt.date(2020, 1, 2)
REAL_CUTS = (dt.date(2020, 8, 28), dt.date(2020, 11, 30))
REAL_S0 = dt.date(2020, 10, 1)
REAL_END = dt.date(2020, 12, 31)


def _real_store() -> Store | None:
    data = ROOT / "data"
    if not (data / "parquet" / "bars_raw" / "year=2020").is_dir():
        return None
    # read-only use; the raw root is never read here (any existing dir outside data/ will do)
    env = {"TRDL_RAW_ROOT": str(ROOT / "tests"), "TRDL_DATA_DIR": str(data)}
    return Store(load_settings(env_file=ROOT / "tests" / "no.env", environ=env))


class _FewSids(Store):
    """Read-only store view: a handful of tickers, and (right truncation) only the split
    records executed ≤ `split_cut`."""

    def __init__(self, base: Store, split_cut: dt.date | None) -> None:
        self.__dict__.update(base.__dict__)
        self._split_cut = split_cut

    def _scan_bars(self, first: dt.date, last: dt.date) -> pl.DataFrame:
        return super()._scan_bars(first, last).filter(pl.col("ticker").is_in(REAL_TICKERS))

    @cached_property
    def _splits(self) -> pl.DataFrame:
        s = Store._splits.func(self)  # type: ignore[attr-defined]
        return (
            s if self._split_cut is None else s.filter(pl.col("execution_date") <= self._split_cut)
        )


@functools.cache
def _real_case(lo: dt.date, first: dt.date, hi: dt.date, cut_splits: bool) -> Case:
    base = _real_store()
    assert base is not None
    st = _FewSids(base, hi if cut_splits else None)
    cal = [d for d in st.sessions() if lo <= d <= hi]
    own = tuple(d for d in cal if d >= first)
    warm = tuple(d for d in cal if d < first)
    chunk = st._load_chunk(hi.year, own[0], hi, own, warm, CFG.dividend_min_factor)
    frame = SimInputs.from_chunk(chunk, CFG).frame
    assert frame is not None
    empty = pl.DataFrame(schema={"sid": pl.Utf8, "kind": pl.Utf8, "available_session": pl.Date})
    return Case(frame, PanelContext(tuple(cal), first, InMemoryEventProvider(empty, cal)))


def _real_rules() -> list[tuple[str, Callable[[], CompiledStrategy]]]:
    out = [(p.stem, functools.partial(load_rule, p)) for p in EXAMPLES]
    out += [
        (n, functools.partial(lambda f: load_rule(rule_for(f)), f))
        for n, f in sorted(F.FUNCTIONS.items())
        if f.category not in ("event", "state")  # no events in the real chunk; state = engine
    ]
    return out


@pytest.mark.slow
def test_real_data_truncation_invariance() -> None:
    """Every example rule and every non-event registry function on a few real sids around
    the 2020-08-31 AAPL/TSLA splits (right cuts) and with the inferred warm-up (left)."""
    base = _real_store()
    if base is None:
        pytest.skip("no derived data store under data/parquet")
    cal = base.sessions()
    lo = cal[cal.index(REAL_FIRST) - 480]  # ≥ the longest example warm-up (momentum_12_1)
    failures, vacuous = [], []
    for name, load in _real_rules():
        strat = load()
        if "filed(" in strat.source_text:
            continue  # event stub: no real EDGAR events in this view (synthetic test covers it)
        full = panel_of(strat, _real_case(lo, REAL_FIRST, REAL_END, False))
        info = False
        for c in REAL_CUTS:
            got = panel_of(strat, _real_case(lo, REAL_FIRST, c, True))
            failures += [f"{name} cut {c}: {m}" for m in
                         diff(got, full.filter(pl.col("session") <= c))]  # fmt: skip
            info |= informative(got.filter(pl.col("session") >= REAL_FIRST))
        w0 = cal[cal.index(REAL_S0) - strat.warmup_sessions]
        got = panel_of(strat, _real_case(w0, REAL_S0, REAL_END, False))
        want = panel_of(strat, _real_case(lo, REAL_S0, REAL_END, False))
        failures += [f"{name} left: {m}" for m in
                     diff(got.filter(pl.col("session") >= REAL_S0),
                          want.filter(pl.col("session") >= REAL_S0))]  # fmt: skip
        if not info:
            vacuous.append(name)
    assert failures == [], "\n".join(failures)
    assert len(vacuous) <= 2, f"vacuous on real data: {vacuous}"


# =========================================================================== T-PERF-1


@pytest.mark.slow
def test_bench_dsl_script_runs(capsys: pytest.CaptureFixture[str]) -> None:
    """`scripts/bench_dsl.py` end to end on a tiny panel."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("bench_dsl", ROOT / "scripts" / "bench_dsl.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert (
        mod.main(["--sids", "60", "--sessions", "80", str(ROOT / "rules/examples/sma_dip.trdl")])
        == 0
    )
    out = capsys.readouterr().out
    assert "sma_dip" in out and "prepare=" in out and "peak_rss=" in out


# fundamentals (T-LA-M7): split-restated XBRL values; the world has splits (and D-044 candidates)
# before and after the cut, so a restatement that read a split dated after t would differ.
RESTATED_RANKS = (
    "close * shares_outstanding(adjusted=true)",
    "close / eps()",
    'eps("q")',
    "close * short_interest()",
    "short_interest() / shares_outstanding(adjusted=true)",
)


@pytest.mark.parametrize("score", RESTATED_RANKS)
def test_restated_values_truncation_invariance(score: str) -> None:
    src = f"name: la\nuniverse: price > 0\nentry: close > 0\n  rank by {score} desc\n"
    strat = load_rule(src + "exit: held >= 3d\nsize: 10% of equity\n")
    errs, info = _check_rule(strat, synth_world(*REG_WORLD), REG_FIRST, REG_CUTS, REG_S0)
    assert errs == [], f"{score}: lookahead\n" + "\n".join(errs)
    assert info, f"{score}: vacuous comparison (no signal in the panel)"
