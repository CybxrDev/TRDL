"""Cross-sectional (T-XS-1), calendar (T-CAL-1) and events (T-EVT-1) primitives.

All data synthetic, built in code.
"""

from __future__ import annotations

import datetime as dt
import math
import random
import statistics

import polars as pl
import pytest

from trdl.dsl.indicators import calendar as cal
from trdl.dsl.indicators import crosssection as xs
from trdl.dsl.indicators import events as ev

D0 = dt.date(2024, 1, 1)


def _weekdays(n: int, start: dt.date = D0) -> list[dt.date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


S = _weekdays(10)


def _frame(rows: list[tuple[str, int, float | None, bool]]) -> pl.DataFrame:
    """rows: (sid, session_i, x, in_universe); close = 10 (a bar exists)."""
    return pl.DataFrame(
        [(s, S[i], x, u, 10.0) for s, i, x, u in rows],
        schema={
            "sid": pl.String,
            "session": pl.Date,
            "x": pl.Float64,
            "u": pl.Boolean,
            "close": pl.Float64,
        },
        orient="row",
    ).sort(["sid", "session"])


def _vals(df: pl.DataFrame, expr: pl.Expr) -> list:
    return df.select(expr.alias("v"))["v"].to_list()


# --------------------------------------------------------------------------- T-XS-1 basics


def test_rank_and_percentile_ties_average():
    df = _frame(
        [("A", 0, 3.0, True), ("B", 0, 1.0, True), ("C", 0, 3.0, True), ("D", 0, 2.0, True)]
    )
    assert _vals(df, xs.rank(pl.col("x"), "u")) == [3.5, 1.0, 3.5, 2.0]
    assert _vals(df, xs.percentile(pl.col("x"), "u")) == [2.5 / 3, 0.0, 2.5 / 3, 1.0 / 3]


def test_nulls_and_nonfinite_excluded_and_stay_null():
    df = _frame(
        [
            ("A", 0, 5.0, True),
            ("B", 0, None, True),
            ("C", 0, float("nan"), True),
            ("D", 0, 1.0, True),
            ("E", 0, float("inf"), True),
        ]
    )
    assert _vals(df, xs.rank(pl.col("x"), "u")) == [2.0, None, None, 1.0, None]
    assert _vals(df, xs.percentile(pl.col("x"), "u")) == [1.0, None, None, 0.0, None]
    assert _vals(df, xs.xs_mean(pl.col("x"), "u")) == [3.0] * 5
    assert _vals(df, xs.xs_median(pl.col("x"), "u")) == [3.0] * 5
    # universe_count is the size of the set, independent of x
    assert _vals(df, xs.universe_count("u")) == [5.0] * 5


def test_single_member_and_small_sets():
    df = _frame(
        [("A", 0, 7.0, True), ("B", 0, 1.0, False), ("C", 1, 1.0, True), ("D", 1, 2.0, True)]
    )
    assert _vals(df, xs.percentile(pl.col("x"), "u")) == [0.5, None, 0.0, 1.0]
    assert _vals(df, xs.rank(pl.col("x"), "u")) == [1.0, None, 1.0, 2.0]
    # xs_zscore needs m >= 3
    assert _vals(df, xs.xs_zscore(pl.col("x"), "u")) == [None] * 4


def test_xs_zscore_values_and_zero_stdev():
    df = _frame(
        [("A", 0, 1.0, True), ("B", 0, 2.0, True), ("C", 0, 6.0, True), ("D", 0, 99.0, False)]
        + [("A", 1, 4.0, True), ("B", 1, 4.0, True), ("C", 1, 4.0, True)]
    )
    sd = statistics.stdev([1.0, 2.0, 6.0])
    got = df.with_columns(z=xs.xs_zscore(pl.col("x"), "u")).sort(["session", "sid"])["z"].to_list()
    exp = [(1 - 3) / sd, (2 - 3) / sd, (6 - 3) / sd, None, None, None, None]
    for g, e in zip(got, exp, strict=True):
        assert (g is None and e is None) or math.isclose(g, e, rel_tol=1e-12)


def test_base_set_vs_universe_distinction():
    df = _frame([("A", 0, 1.0, True), ("B", 0, 2.0, False), ("C", 0, 3.0, True)])
    base = pl.lit(True)
    assert _vals(df, xs.rank(pl.col("x"), base)) == [1.0, 2.0, 3.0]
    assert _vals(df, xs.rank(pl.col("x"), "u")) == [1.0, None, 2.0]
    assert _vals(df, xs.percentile(pl.col("x"), base)) == [0.0, 0.5, 1.0]
    assert _vals(df, xs.percentile(pl.col("x"), "u")) == [0.0, None, 1.0]
    assert _vals(df, xs.universe_count(base)) == [3.0] * 3
    assert _vals(df, xs.universe_count("u")) == [2.0] * 3
    # null mask means not a member
    df2 = df.with_columns(u=pl.when(pl.col("sid") == "A").then(None).otherwise(pl.col("u")))
    assert _vals(df2, xs.rank(pl.col("x"), "u")) == [None, None, 1.0]


# --------------------------------------------------------------------------- PIT universe


def _pit_panel(seed: int = 7) -> pl.DataFrame:
    """Sids list late, delist early and have gaps; ties are frequent."""
    rng = random.Random(seed)
    life = {"A": (0, 9), "B": (0, 3), "C": (4, 9), "D": (2, 7), "E": (0, 9), "F": (6, 9)}
    rows = []
    for sid, (a, b) in life.items():
        for i in range(a, b + 1):
            if rng.random() < 0.15:
                continue  # halt
            x = None if rng.random() < 0.1 else float(rng.randint(0, 4))
            rows.append((sid, i, x, rng.random() < 0.8))
    return _frame(rows)


def _ref_rank(df: pl.DataFrame) -> dict[tuple[str, dt.date], float | None]:
    out: dict = {}
    for sess in df["session"].unique().to_list():
        part = df.filter(pl.col("session") == sess).to_dicts()
        vals = [r["x"] for r in part if r["u"] and r["x"] is not None]
        for r in part:
            if r["u"] and r["x"] is not None:
                lt = sum(v < r["x"] for v in vals)
                eq = sum(v == r["x"] for v in vals)
                out[(r["sid"], sess)] = lt + (eq + 1) / 2
            else:
                out[(r["sid"], sess)] = None
    return out


def test_rank_matches_reference_over_pit_members_only():
    df = _pit_panel()
    got = df.with_columns(r=xs.rank(pl.col("x"), "u"))
    ref = _ref_rank(df)
    for r in got.to_dicts():
        assert r["r"] == ref[(r["sid"], r["session"])]
    # securities not listed yet / already delisted never appear in a session's set
    cnt = got.with_columns(n=xs.universe_count("u"))
    for sess in S:
        part = cnt.filter(pl.col("session") == sess)
        if part.height:
            assert part["n"][0] == part["u"].sum()


def test_dense_grid_rows_without_bar_are_never_members():
    """A row for a not-yet-listed / delisted sid (no bar ⇒ close null) is excluded even when the
    mask and x say otherwise."""
    df = _frame([("A", 0, 1.0, True), ("B", 0, 2.0, True)])
    ghost = pl.DataFrame(
        {"sid": ["Z"], "session": [S[0]], "x": [0.5], "u": [True], "close": [None]},
        schema=df.schema,
    )
    full = pl.concat([df, ghost]).sort(["sid", "session"])
    assert _vals(full, xs.rank(pl.col("x"), "u")) == [1.0, 2.0, None]
    assert _vals(full, xs.universe_count("u")) == [2.0] * 3
    assert _vals(full, xs.xs_mean(pl.col("x"), "u")) == [1.5] * 3


@pytest.mark.parametrize("cut", range(10))
def test_truncation_invariance(cut: int):
    df = _pit_panel(seed=11)
    exprs = {
        "r": xs.rank(pl.col("x"), "u"),
        "p": xs.percentile(pl.col("x"), "u"),
        "z": xs.xs_zscore(pl.col("x"), "u"),
        "m": xs.xs_mean(pl.col("x"), "u"),
        "md": xs.xs_median(pl.col("x"), "u"),
        "n": xs.universe_count("u"),
    }
    full = df.with_columns(**exprs).filter(pl.col("session") <= S[cut])
    trunc = df.filter(pl.col("session") <= S[cut]).with_columns(**exprs)
    assert full.equals(trunc)


def test_deterministic_under_row_permutation():
    df = _pit_panel(seed=3)
    exprs = {"r": xs.rank(pl.col("x"), "u"), "p": xs.percentile(pl.col("x"), "u")}
    a = df.with_columns(**exprs).sort(["sid", "session"])
    b = df.sample(fraction=1.0, shuffle=True, seed=5).with_columns(**exprs).sort(["sid", "session"])
    assert a.equals(b)
    m1 = df.with_columns(m=xs.xs_zscore(pl.col("x"), "u"))
    m2 = df.with_columns(m=xs.xs_zscore(pl.col("x"), "u"))
    assert m1.equals(m2)


# --------------------------------------------------------------------------- of()


def _tmap(rows: list[tuple[str, str, int, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        [(t, s, S[a], S[b]) for t, s, a, b in rows],
        schema={"ticker": pl.String, "sid": pl.String, "start": pl.Date, "end": pl.Date},
        orient="row",
    )


def test_broadcast_of_and_ticker_remapping():
    rows = [("A", i, float(i), True) for i in range(6)]
    rows += [("S1", i, 100.0 + i, False) for i in range(4)]  # old SPY security
    rows += [("S2", i, 200.0 + i, False) for i in range(3, 6) if i != 4]  # new one, halted at 4
    df = _frame(rows)
    tm = _tmap([("SPY", "S1", 0, 2), ("SPY", "S2", 3, 5), ("QQQ", "A", 0, 5)])
    out = xs.broadcast_of(df, "SPY", "x", tm, out="spy")
    assert out.height == df.height
    assert out.select(pl.exclude("spy")).equals(df)  # row order and columns preserved
    by = {(r["sid"], r["session"]): r["spy"] for r in out.to_dicts()}
    # sessions 0-2 → S1; 3 → S2 (S1 still prints at 3 but no longer carries SPY); 4 → null
    exp = {0: 100.0, 1: 101.0, 2: 102.0, 3: 203.0, 4: None, 5: 205.0}
    for i, v in exp.items():
        assert by[("A", S[i])] == v
    # unknown ticker → all null
    none = xs.broadcast_of(df, "XXX", "x", tm)
    assert none["of_XXX_x"].null_count() == df.height
    # sessions outside the mapping interval → null
    tm2 = _tmap([("SPY", "S1", 1, 2)])
    by2 = dict(
        zip(
            xs.broadcast_of(df, "SPY", "x", tm2).filter(pl.col("sid") == "A")["session"],
            xs.broadcast_of(df, "SPY", "x", tm2).filter(pl.col("sid") == "A")["of_SPY_x"],
            strict=True,
        )
    )
    assert by2[S[0]] is None and by2[S[1]] == 101.0 and by2[S[3]] is None


def test_resolve_ticker_per_session():
    tm = _tmap([("SPY", "S1", 0, 2), ("SPY", "S2", 3, 5)])
    got = xs.resolve_ticker(tm, "SPY", S[:7])
    assert got["sid"].to_list() == ["S1", "S1", "S1", "S2", "S2", "S2", None]


# --------------------------------------------------------------------------- T-CAL-1


def test_calendar_basic_fields():
    df = pl.DataFrame(
        {"session": [dt.date(2024, 1, 1), dt.date(2024, 3, 15), dt.date(2024, 12, 31)]}
    )
    out = df.select(dow=cal.day_of_week(), m=cal.month(), dom=cal.day_of_month())
    assert out["dow"].to_list() == [1.0, 5.0, 2.0]
    assert out["m"].to_list() == [1.0, 3.0, 12.0]
    assert out["dom"].to_list() == [1.0, 15.0, 31.0]


def test_session_of_month_with_missing_session():
    sessions = [d for d in _weekdays(30, dt.date(2024, 1, 2)) if d != dt.date(2024, 1, 15)]
    # sid A has no bar on Jan 4 — the data calendar still counts it
    days = [d for d in sessions if d != dt.date(2024, 1, 4)]
    df = pl.DataFrame({"sid": ["A"] * len(days), "session": days})
    got = dict(zip(days, df.select(cal.session_of_month(sessions))["session"], strict=True))
    assert got[dt.date(2024, 1, 2)] == 1.0
    assert got[dt.date(2024, 1, 5)] == 4.0  # Jan 2,3,4,5
    assert got[dt.date(2024, 1, 12)] == 9.0
    assert got[dt.date(2024, 1, 16)] == 10.0  # Jan 15 missing from the calendar
    assert got[dt.date(2024, 1, 31)] == 21.0
    assert got[dt.date(2024, 2, 1)] == 1.0
    # truncating the calendar after t does not change the value at t
    for t in days:
        short = [d for d in sessions if d <= t]
        v = pl.DataFrame({"session": [t]}).select(cal.session_of_month(short)).item()
        assert v == got[t]


def test_session_of_month_unknown_session_raises():
    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.DataFrame({"session": [dt.date(2024, 1, 6)]}).select(
            cal.session_of_month([dt.date(2024, 1, 5)])
        )


def test_days_to_month_end():
    cases = {
        dt.date(2024, 1, 31): 0.0,  # Wed, last day
        dt.date(2024, 1, 30): 1.0,
        dt.date(2024, 1, 26): 3.0,  # Fri → Mon 29, Tue 30, Wed 31
        dt.date(2024, 8, 30): 0.0,  # Fri, month ends Sat 31
        dt.date(2024, 8, 29): 1.0,
        dt.date(2024, 2, 1): 20.0,  # leap Feb
        dt.date(2024, 12, 24): 5.0,  # holiday Dec 25 ignored (approximation)
    }
    df = pl.DataFrame({"session": list(cases)})
    assert df.select(cal.days_to_month_end())["session"].to_list() == list(cases.values())


# --------------------------------------------------------------------------- T-EVT-1


CAL = _weekdays(15)


def _keys(pairs: list[tuple[str, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        {"sid": [s for s, _ in pairs], "session": [CAL[i] for _, i in pairs]},
        schema={"sid": pl.String, "session": pl.Date},
    )


def _events() -> pl.DataFrame:
    return pl.DataFrame(
        [
            ("A", "filed", CAL[3], "8-K", ["2.02"], None),
            ("A", "filed", CAL[8], "10-Q", [], None),
            ("B", "filed", dt.date(2024, 1, 6), "8-K", ["5.02", "9.01"], None),  # Saturday
            ("B", "insider_buy", CAL[2], None, None, 50_000.0),
            ("B", "insider_buy", CAL[10], None, None, 500_000.0),
            ("C", "insider_sell", CAL[1], None, None, 1e6),
        ],
        schema={
            "sid": pl.String,
            "kind": pl.String,
            "available_session": pl.Date,
            "form": pl.String,
            "items": pl.List(pl.String),
            "value": pl.Float64,
        },
        orient="row",
    )


def test_null_provider_raises():
    p = ev.NullEventProvider()
    assert isinstance(p, ev.EventProvider)
    with pytest.raises(ev.EventDataUnavailable, match="M4"):
        p.flags("filed", {"form": "8-K", "within": 5}, _keys([("A", 0)]))


def test_inmemory_available_session_and_within():
    p = ev.InMemoryEventProvider(_events(), CAL)
    assert isinstance(p, ev.EventProvider)
    keys = _keys([("A", i) for i in range(8)])
    got = p.flags("filed", {"form": "8-K", "within": 3}, keys).to_list()
    # available at session 3; within=3 → sessions 3, 4, 5; never before availability
    assert got == [False, False, False, True, True, True, False, False]
    got1 = p.flags("filed", {"form": "8-K", "within": 1}, keys).to_list()
    assert got1 == [False, False, False, True, False, False, False, False]


def test_inmemory_filters_and_order():
    p = ev.InMemoryEventProvider(_events(), CAL)
    # weekend availability (Sat Jan 6) moves to the next session (Mon Jan 8 = CAL[5])
    assert CAL[5] == dt.date(2024, 1, 8)
    keys = _keys([("B", 6), ("B", 4), ("A", 4), ("B", 5), ("Z", 5)])  # unsorted, unknown sid
    f = p.flags("filed", {"form": "8-K", "within": 2}, keys).to_list()
    assert f == [True, False, True, True, False]
    items = p.flags("filed", {"form": "8-K", "within": 2, "items": ["9.01"]}, keys).to_list()
    assert items == [True, False, False, True, False]
    none = p.flags("filed", {"form": "8-K", "within": 2, "items": ["1.01"]}, keys).to_list()
    assert none == [False] * 5
    kb = _keys([("B", 2), ("B", 10), ("B", 11)])
    buy = p.flags("insider_buy", {"within": 1}, kb).to_list()
    assert buy == [True, True, False]
    big = p.flags("insider_buy", {"within": 1, "min_value": 100_000}, kb).to_list()
    assert big == [False, True, False]
    sell = p.flags("insider_sell", {"within": 10}, _keys([("C", 0), ("C", 1), ("C", 10)]))
    assert sell.to_list() == [False, True, True]
    assert sell.dtype == pl.Boolean and sell.null_count() == 0


def test_inmemory_truncation_invariance():
    """Flags at t do not change when events available after t are removed."""
    full = ev.InMemoryEventProvider(_events(), CAL)
    keys = _keys([(s, i) for s in "ABC" for i in range(15)])
    for c in range(15):
        trunc = ev.InMemoryEventProvider(
            _events().filter(pl.col("available_session") <= CAL[c]), CAL[: c + 1]
        )
        k = keys.filter(pl.col("session") <= CAL[c])
        for kind, args in [
            ("filed", {"form": "8-K", "within": 4}),
            ("insider_buy", {"within": 3}),
            ("insider_sell", {"within": 20}),
        ]:
            assert full.flags(kind, args, k).equals(trunc.flags(kind, args, k))


def test_inmemory_bad_args():
    p = ev.InMemoryEventProvider(_events(), CAL)
    k = _keys([("A", 0)])
    with pytest.raises(ValueError, match="unknown event kind"):
        p.flags("merger", {"within": 1}, k)
    with pytest.raises(ValueError, match="within"):
        p.flags("filed", {"form": "8-K", "within": 0}, k)
    with pytest.raises(ValueError, match="unknown argument"):
        p.flags("insider_buy", {"within": 1, "form": "4"}, k)
    with pytest.raises(ValueError, match="form"):
        p.flags("filed", {"within": 1}, k)
    with pytest.raises(ValueError, match="calendar"):
        p.flags(
            "filed",
            {"form": "8-K", "within": 1},
            _keys([("A", 0)]).with_columns(session=pl.lit(dt.date(2024, 1, 6))),
        )
