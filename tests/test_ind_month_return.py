"""`month_return(k)` — calendar-month total returns between data-calendar month ends
(spec M7 §9, P-M7-9)."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import polars as pl
import pytest
from test_dsl_compile import ctx_for, make_chunk, rule

from trdl.dsl import functions as F
from trdl.dsl.canonical import fmt, rule_body_hash
from trdl.dsl.compile import compile_source
from trdl.dsl.errors import RuleErrors
from trdl.dsl.indicators import timeseries as ts
from trdl.dsl.parser import parse
from trdl.dsl.strategy import load_rule
from trdl.strategies.panel import validate_panel

ROOT = Path(__file__).resolve().parents[1]


def bdays(a: dt.date, b: dt.date, skip: tuple[dt.date, ...] = ()) -> list[dt.date]:
    out, d = [], a
    while d <= b:
        if d.weekday() < 5 and d not in skip:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def frame(prices: dict[str, dict[dt.date, float]]) -> pl.DataFrame:
    rows = [(sid, d, px) for sid, by in prices.items() for d, px in sorted(by.items())]
    return pl.DataFrame(
        rows, schema={"sid": pl.Utf8, "session": pl.Date, "close_tr": pl.Float64}, orient="row"
    ).sort("sid", "session")


def value(df: pl.DataFrame, out: pl.Series, sid: str, d: dt.date) -> float | None:
    i = df.with_row_index().filter((pl.col("sid") == sid) & (pl.col("session") == d))["index"]
    return out[int(i[0])]


# Nov 2022 .. Mar 2023; 2022-12-30 (Fri) and 2023-01-31 are real sessions
CAL = bdays(dt.date(2022, 11, 1), dt.date(2023, 3, 31))


def linear_prices(cal: list[dt.date]) -> dict[dt.date, float]:
    return {d: 100.0 + i for i, d in enumerate(cal)}


def test_hand_computed_across_year_boundary() -> None:
    px = linear_prices(CAL)
    df = frame({"A": px})
    e_nov, e_dec, e_jan = dt.date(2022, 11, 30), dt.date(2022, 12, 30), dt.date(2023, 1, 31)
    out1 = ts.month_return(df, 1, CAL)
    out2 = ts.month_return(df, 2, CAL)
    # January sessions, k=1 → December: close(Dec 30)/close(Nov 30) − 1
    want_dec = px[e_dec] / px[e_nov] - 1
    for d in (dt.date(2023, 1, 3), dt.date(2023, 1, 17), e_jan):
        assert value(df, out1, "A", d) == pytest.approx(want_dec, rel=1e-15)
    # February, k=1 → January; k=2 → December again
    feb = dt.date(2023, 2, 1)
    assert value(df, out1, "A", feb) == pytest.approx(px[e_jan] / px[e_dec] - 1, rel=1e-15)
    assert value(df, out2, "A", feb) == pytest.approx(want_dec, rel=1e-15)
    # December, k=1 → November: e(Oct) precedes the frame's history → null
    assert value(df, out1, "A", dt.date(2022, 12, 15)) is None
    assert value(df, out1, "A", dt.date(2022, 11, 15)) is None
    assert out1.dtype == pl.Float64 and out1.len() == df.height


def test_missing_bar_on_anchor_is_null_and_holiday_moves_anchor() -> None:
    # calendar without Dec 30: the December anchor is Dec 29 (holiday at month end)
    cal = [d for d in CAL if d != dt.date(2022, 12, 30)]
    px = linear_prices(cal)
    b_px = {d: p for d, p in px.items() if d != dt.date(2022, 11, 30)}  # B lacks Nov 30
    c_px = {d: p for d, p in px.items() if d != dt.date(2022, 12, 28)}  # C lacks a non-anchor
    df = frame({"A": px, "B": b_px, "C": c_px})
    out = ts.month_return(df, 1, cal)
    jan = dt.date(2023, 1, 10)
    want = px[dt.date(2022, 12, 29)] / px[dt.date(2022, 11, 30)] - 1
    assert value(df, out, "A", jan) == pytest.approx(want, rel=1e-15)
    assert value(df, out, "B", jan) is None  # strict anchor: no fill-in from Nov 29
    assert value(df, out, "C", jan) == pytest.approx(want, rel=1e-15)
    # February (k=1 → January) is unaffected for B
    feb = dt.date(2023, 2, 2)
    assert value(df, out, "B", feb) == pytest.approx(
        px[dt.date(2023, 1, 31)] / px[dt.date(2022, 12, 29)] - 1, rel=1e-15
    )
    # the sid lacks a bar on the calendar's month end (the calendar has Dec 30) → null
    df2 = frame({"A": {d: p for d, p in linear_prices(CAL).items() if d != dt.date(2022, 12, 30)}})
    assert value(df2, ts.month_return(df2, 1, CAL), "A", jan) is None


def test_null_or_bad_close_gives_null() -> None:
    px: dict[dt.date, float] = linear_prices(CAL)
    px[dt.date(2022, 11, 30)] = 0.0
    df = frame({"A": px}).with_columns(
        pl.when(pl.col("session") == dt.date(2023, 1, 31))
        .then(None)
        .otherwise(pl.col("close_tr"))
        .alias("close_tr")
    )
    out = ts.month_return(df, 1, CAL)
    assert value(df, out, "A", dt.date(2023, 1, 5)) is None  # ratio inf → null
    assert value(df, out, "A", dt.date(2023, 2, 5 + 1)) is None  # null close on anchor


def test_window_bounds_in_primitive() -> None:
    df = frame({"A": linear_prices(CAL)})
    for k in (0, 25, -1, True, 1.5):
        with pytest.raises(ValueError):
            ts.month_return(df, k, CAL)  # type: ignore[arg-type]
    ts.month_return(df, 24, CAL)


# --------------------------------------------------------------------------- truncation


def _random_world(seed: int = 3) -> tuple[pl.DataFrame, list[dt.date]]:
    import random

    rng = random.Random(seed)
    cal = bdays(dt.date(2021, 10, 1), dt.date(2023, 6, 30), skip=(dt.date(2022, 12, 30),))
    rows = []
    for i in range(6):
        p = 50.0
        for d in cal:
            p *= math.exp(rng.gauss(0, 0.02))
            if rng.random() < 0.05:
                continue  # holes, incl. some on month ends
            rows.append((f"S{i}", d, p))
    df = pl.DataFrame(
        rows, schema={"sid": pl.Utf8, "session": pl.Date, "close_tr": pl.Float64}, orient="row"
    )
    return df, cal


def _close(a: pl.Series, b: pl.Series) -> bool:
    if a.is_null().to_list() != b.is_null().to_list():
        return False
    x, y = a.drop_nulls().to_list(), b.drop_nulls().to_list()
    return all(math.isclose(p, q, rel_tol=1e-9, abs_tol=1e-12) for p, q in zip(x, y, strict=True))


@pytest.mark.parametrize("k", [1, 3, 12])
@pytest.mark.parametrize("cut", [dt.date(2022, 11, 30), dt.date(2022, 12, 14),
                                 dt.date(2022, 12, 29), dt.date(2023, 1, 3)])  # fmt: skip
def test_right_truncation_invariance(k: int, cut: dt.date) -> None:
    """Cut mid-month and at month end (incl. a holiday month end). Data after the cut
    (incl. a later split rescaling every earlier close_tr) never changes rows ≤ cut."""
    df, cal = _random_world()
    rescaled = df.with_columns(  # a split after the cut rescales all earlier adjusted closes
        pl.when(pl.col("sid") == "S1")
        .then(pl.col("close_tr") * 0.5)
        .otherwise(pl.col("close_tr"))
        .alias("close_tr")
    )
    full = df.with_columns(ts.month_return(df, k, cal).alias("v"))
    cut_df = rescaled.filter(pl.col("session") <= cut)
    cut_cal = [d for d in cal if d <= cut]
    got = cut_df.with_columns(ts.month_return(cut_df, k, cut_cal).alias("v"))
    want = full.filter(pl.col("session") <= cut)
    j = got.join(want, on=["sid", "session"], suffix="_w")
    assert j.height == got.height
    assert j["v"].is_not_null().any()
    assert _close(j["v"], j["v_w"])


@pytest.mark.parametrize("k", [1, 2, 6])
def test_left_truncation_invariance(k: int) -> None:
    """A chunk starting `23·(k+1)` sessions before s0 equals the full history for rows ≥ s0."""
    df, cal = _random_world(5)
    warm = F.FUNCTIONS["month_return"].warmup({"k": k})
    assert warm == 23 * (k + 1)
    full = df.with_columns(ts.month_return(df, k, cal).alias("v"))
    for s0_i in (300, 301, 320, 350):
        s0 = cal[s0_i]
        lo = cal[s0_i - warm]
        sub = df.filter(pl.col("session") >= lo)
        got = sub.with_columns(ts.month_return(sub, k, [d for d in cal if d >= lo]).alias("v"))
        got = got.filter(pl.col("session") >= s0)
        want = full.filter(pl.col("session") >= s0)
        j = got.join(want, on=["sid", "session"], suffix="_w")
        assert j.height == want.height
        assert _close(j["v"], j["v_w"]), (k, s0)


# --------------------------------------------------------------------------- DSL


def test_registry_entry() -> None:
    spec = F.FUNCTIONS["month_return"]
    assert spec.category == "series" and spec.result == F.NUMBER and spec.lookback_only
    assert [a.name for a in spec.args] == ["k"] and spec.args[0].max == 24
    assert spec.warmup({"k": 1}) == 46 and spec.warmup({"k": 24}) == 575


@pytest.mark.parametrize("k", ["0", "25"])
def test_window_out_of_range_is_e303(k: str) -> None:
    with pytest.raises(RuleErrors) as ei:
        load_rule(rule(f"month_return({k}) > 0"))
    assert "E303" in {d.code for d in ei.value.diagnostics}


def test_compiled_matches_primitive_and_of_spy() -> None:
    tick = {"S001": [(0, "SPY")]}
    chunk, sessions = make_chunk(n_sids=5, n_sessions=130, seed=21, tickers=tick, holes=0.05)
    src = rule('month_return(1) > -1 and of("SPY", month_return(1)) > -1',
               extra="params:\n  k = 2 range 1..3 step 1\n")  # fmt: skip
    plan = compile_source(src)
    keys = {n.key for n in plan.nodes}
    assert "month_return(1)" in keys and 'of("SPY", month_return(1))' in keys
    own = next(n for n in plan.nodes if n.key == "month_return(1)")
    spy = next(n for n in plan.nodes if n.key == 'of("SPY", month_return(1))')
    plan.dag.keep |= {own.id, spy.id}
    ctx = ctx_for(sessions, first=60)
    out = plan.dag.evaluate(ts.with_session_index(chunk, sessions), ctx)
    base = chunk.select("sid", "session", "close_tr").sort("sid", "session")
    want = base.with_columns(ts.month_return(base, 1, sessions).alias("w"))
    j = out.select("sid", "session", own.col, spy.col).join(want, on=["sid", "session"])
    assert j[own.col].is_not_null().sum() > 50
    assert _close(j[own.col], j["w"])
    spy_w = want.filter(pl.col("sid") == "S001").select("session", pl.col("w").alias("spy"))
    jj = j.join(spy_w, on="session", how="left")
    assert _close(jj[spy.col], jj["spy"])
    panel = plan.prepare(chunk, ctx)
    validate_panel(panel, chunk, ctx)
    assert panel["c"].any()


def test_param_window_and_warmup() -> None:
    strat = load_rule(rule("month_return(k) > 0", extra="params:\n  k = 2 range 1..3 step 1\n"))
    assert strat.report.warmup_bars == 23 * 4  # max of the grid (P-3/§7.6)


def test_canonical_form_and_existing_hashes_unchanged() -> None:
    src = rule("month_return(12) > 0 and month_return( 1 ) < 5%")
    once = fmt(src)
    assert fmt(once) == once
    assert "month_return(12)" in once and "month_return(1)" in once
    assert rule_body_hash(parse(once), once) == rule_body_hash(parse(src), src)
    golden = json.loads((ROOT / "tests/golden/rule_hashes.json").read_text())["rules"]
    for rel in ("rules/examples/momentum_12_1.trdl", "tests/golden/search/H14.trdl"):
        assert load_rule(ROOT / rel).rule_body_hash == golden[rel]["rule_body_hash"]
