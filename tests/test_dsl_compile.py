"""Compiler: T-CMP-1 (CSE, dropping, schema, warmup), price space (§6), exits (§8.3),
specs, explain, and the sma_dip plan vs the M1 adapter on synthetic panels.

All data is synthetic, built in code.
"""

from __future__ import annotations

import datetime as dt
import math
import random

import polars as pl
import pytest

from trdl.dsl.compile import CompileError, compile_source
from trdl.dsl.indicators import smoothing as sm
from trdl.dsl.indicators import timeseries as ts
from trdl.dsl.indicators.events import EventDataUnavailable, InMemoryEventProvider
from trdl.engine.bars import adjust, features
from trdl.strategies.panel import (
    PANEL_COLUMNS,
    PanelContext,
    as_panel,
    hash_score,
    validate_panel,
)
from trdl.strategies.sma_dip import SmaDip

D0 = dt.date(2023, 1, 2)


def _sessions(n: int) -> list[dt.date]:
    out, d = [], D0
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def make_chunk(
    n_sids: int = 30,
    n_sessions: int = 80,
    seed: int = 1,
    *,
    splits: tuple[tuple[int, int, float], ...] = (),
    divs: tuple[tuple[int, int, float], ...] = (),
    holes: float = 0.03,
    tickers: dict[str, list[tuple[int, str]]] | None = None,
) -> tuple[pl.DataFrame, list[dt.date]]:
    """Random-walk OHLCV panel through `bars.adjust` + `bars.features`, plus PIT attributes.

    splits/divs: (sid_index, session_index, ratio | cash). Raw prices before a split's ex-date
    are scaled by the ratio (so D-043 applies it); `tickers`: sid -> [(from_session_i, ticker)].
    """
    rng = random.Random(seed)
    sessions = _sessions(n_sessions)
    rows = []
    for i in range(n_sids):
        sid = f"S{i:03d}"
        p = rng.uniform(3.0, 60.0)
        vol = rng.uniform(2e5, 3e6)
        start = rng.choice([0, 0, 0, 5, 20])
        sp = [(j, r) for k, j, r in splits if k == i]
        for j, d in enumerate(sessions):
            p *= math.exp(rng.gauss(0.0, 0.03))
            if j < start or (j > 0 and rng.random() < holes):
                continue
            mult = math.prod(r for (e, r) in sp if j < e)
            o = p * math.exp(rng.gauss(0, 0.01))
            c = p
            h = max(o, c) * (1 + rng.uniform(0, 0.02))
            lo = min(o, c) * (1 - rng.uniform(0, 0.02))
            rows.append((sid, d, o * mult, h * mult, lo * mult, c * mult, vol / mult))
    bars = pl.DataFrame(
        rows, schema=["sid", "session", "open", "high", "low", "close", "volume"], orient="row"
    )
    sp_df = pl.DataFrame(
        [(f"S{k:03d}", sessions[j], float(r)) for k, j, r in splits],
        schema={"sid": pl.Utf8, "execution_date": pl.Date, "ratio": pl.Float64},
        orient="row",
    )
    dv_df = pl.DataFrame(
        [(f"S{k:03d}", sessions[j], float(c)) for k, j, c in divs],
        schema={"sid": pl.Utf8, "ex_date": pl.Date, "cash_amount": pl.Float64},
        orient="row",
    )
    adj = adjust(bars, sp_df, dv_df).bars
    feats = features(adj, sessions).select(
        "sid", "session", "sma20_tr", "adv20_usd", "mdv20_usd", "adv20_sh_sa", "suspect_ca"
    )
    chunk = adj.join(feats, on=["sid", "session"], how="left")
    types = {f"S{i:03d}": rng.choice(["CS"] * 8 + ["ETF", None]) for i in range(n_sids)}
    unc = {f"S{i:03d}": rng.choice([False] * 8 + [True, None]) for i in range(n_sids)}
    tick_rows = []
    for i in range(n_sids):
        sid = f"S{i:03d}"
        plan = (tickers or {}).get(sid, [(0, f"T{i:03d}")])
        for j, d in enumerate(sessions):
            t = [tk for (f, tk) in plan if f <= j][-1]
            tick_rows.append((sid, d, t))
    tick = pl.DataFrame(tick_rows, schema=["sid", "session", "ticker"], orient="row")
    chunk = chunk.join(tick, on=["sid", "session"], how="left").with_columns(
        pl.col("sid").replace_strict(types, return_dtype=pl.Utf8).alias("type"),
        pl.col("sid").replace_strict(unc, return_dtype=pl.Boolean).alias("identity_uncertain"),
    )
    return chunk.sample(fraction=1.0, shuffle=True, seed=seed), sessions


SMA_DIP = """name: sma_dip
params:
  dip = 0.95 range 0.90..0.98 step 0.01
  tp  = 6%   range 4%..10% step 1%
  sl  = 3%   range 2%..5% step 0.5%
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close < sma(20) * dip
  rank by close / sma(20) asc
exit: gain > tp or loss > sl or held >= 5d
size: 10% of equity
portfolio:
  max_positions: 10
"""


def rule(entry: str, *, extra: str = "", universe: str = "price > 0", exit_: str = "",
         size: str = "10% of equity") -> str:  # fmt: skip
    ex = exit_ or "gain > 5% or held >= 3d"
    return f"name: t\n{extra}universe: {universe}\nentry: {entry}\nexit: {ex}\nsize: {size}\n"


def ctx_for(sessions: list[dt.date], first: int = 0, **kw) -> PanelContext:
    return PanelContext(tuple(sessions), sessions[first], **kw)


def frame_of(chunk: pl.DataFrame, sessions: list[dt.date]) -> pl.DataFrame:
    return ts.with_session_index(chunk, sessions)


# --------------------------------------------------------------------------------------------
# T-CMP-1


def test_cse_shared_subexpression_computed_once() -> None:
    plan = compile_source(SMA_DIP)
    keys = [n.key for n in plan.nodes]
    assert keys.count("sma(close, 20)") == 1
    assert len(keys) == len(set(keys))
    # `close / sma(20)` and `close < sma(20) * dip` both read the one sma node
    sma_id = next(n.id for n in plan.nodes if n.key == "sma(close, 20)")
    readers = [n.key for n in plan.nodes if sma_id in n.deps]
    assert sorted(readers) == ["close / sma(close, 20)", "sma(close, 20) * 0.95"]


def test_schema_rowcount_warmup_and_validity() -> None:
    chunk, sessions = make_chunk(seed=3)
    ctx = ctx_for(sessions, first=30)
    plan = compile_source(SMA_DIP)
    panel = plan.prepare(chunk, ctx)
    assert dict(panel.schema) == PANEL_COLUMNS
    assert panel.height == chunk.height
    validate_panel(panel, chunk, ctx)
    warm = panel.filter(pl.col("session") < sessions[30])
    assert not warm.select(pl.any_horizontal("u", "c", "e", "x").any()).item()
    assert warm["score"].null_count() == warm.height
    assert panel.filter("e").height > 0  # the test is not vacuous


def test_intermediate_columns_dropped_after_last_consumer() -> None:
    plan = compile_source(SMA_DIP)
    sched = plan.dag.schedule()
    dropped = [c for _, _, drops in sched for c in drops]
    kept = {plan.dag.nodes[i].col for i in plan.dag.keep}
    assert len(dropped) == len(set(dropped))
    assert set(dropped) | kept == {n.col for n in plan.nodes}
    level = {n.col: n.level for n in plan.nodes}
    for lv, _, drops in sched:
        for c in drops:
            nid = next(n.id for n in plan.nodes if n.col == c)
            consumers = [n.level for n in plan.nodes if nid in n.deps]
            assert lv == max([level[c], *consumers])
    chunk, sessions = make_chunk(seed=4)
    out = plan.dag.evaluate(frame_of(chunk, sessions), ctx_for(sessions))
    assert {c for c in out.columns if c.startswith("_n")} == kept


def test_universe_before_cross_sectional_entry_nodes_and_set_keys() -> None:
    src = rule("rank(close) <= 3 and percentile(return(5)) > 0.5", universe="rank(close) <= 5")
    plan = compile_source(src)
    by_key = {n.key: n for n in plan.nodes}
    u = by_key["<universe>"]
    assert "[base] rank(close)" in by_key and "[u] rank(close)" in by_key
    for n in plan.nodes:
        if n.key.startswith("[u] "):
            assert n.level > u.level, n.key
            assert u.id in n.deps or any(plan.nodes[d].key.startswith("[u]") for d in n.deps)
    assert by_key["[base] rank(close)"].level < u.level


def _tiny(closes: dict[str, float], types: dict[str, str | None]) -> tuple[pl.DataFrame, list]:
    sessions = _sessions(1)
    df = pl.DataFrame(
        {
            "sid": list(closes),
            "session": [sessions[0]] * len(closes),
            "close": list(closes.values()),
            "type": [types[s] for s in closes],
            "identity_uncertain": [False] * len(closes),
        },
        schema_overrides={"type": pl.Utf8},
    )
    return df, sessions


def test_base_set_vs_universe_distinction() -> None:
    chunk, sessions = _tiny({"A": 1.0, "B": 2.0, "C": 3.0, "E": 0.5},
                            {"A": "CS", "B": "CS", "C": "CS", "E": "ETF"})  # fmt: skip
    src = rule(
        "universe_count() == 2 and rank(close) == 2",
        universe="rank(close) <= 2 and universe_count() == 3",
    )
    panel = compile_source(src).prepare(chunk, ctx_for(sessions))
    assert sorted(panel.filter("u")["sid"]) == ["A", "B"]  # ETF E not in the base set
    assert panel.filter("c")["sid"].to_list() == ["B"]
    assert panel["u_excl"].null_count() == panel.height  # E fails `where` (null rank)


def test_u_excl_reasons() -> None:
    sessions = _sessions(1)
    chunk = pl.DataFrame(
        {
            "sid": ["A", "B", "C", "D"],
            "session": [sessions[0]] * 4,
            "close": [10.0, 10.0, 10.0, 1.0],
            "type": ["CS", None, "CS", None],
            "identity_uncertain": [False, False, None, False],
        },
        schema_overrides={"type": pl.Utf8},
    )
    panel = compile_source(rule("close > 0", universe="price > 5")).prepare(
        chunk, ctx_for(sessions)
    )
    got = dict(zip(panel["sid"], panel["u_excl"], strict=True))
    assert got == {"A": None, "B": "null_type", "C": "identity_uncertain", "D": None}
    assert panel.filter("u")["sid"].to_list() == ["A"]


# --------------------------------------------------------------------------------------------
# price space (§6)


def test_exactness_rule_raw_fields_compare_in_raw_space() -> None:
    plan = compile_source(rule("close > open", universe="price > 5 and high - low < 2"))
    for n in plan.nodes:
        assert n.conversions == (), n.key
        if n.space is not None:
            assert n.space == "raw"
    chunk, sessions = make_chunk(seed=5, splits=((1, 40, 2.0),))
    panel = plan.prepare(chunk, ctx_for(sessions))
    want = (
        chunk.filter(
            (pl.col("close") > 5) & (pl.col("high") - pl.col("low") < 2) & (pl.col("type") == "CS")
            & ~pl.col("identity_uncertain").fill_null(True)
        )
        .select("sid", "session").sort(["session", "sid"])
    )  # fmt: skip
    assert panel.filter("u").select("sid", "session").equals(want)


def test_literal_vs_window_converted_to_adjusted_space() -> None:
    plan = compile_source(rule("sma(close, 3) > 20"))
    node = next(n for n in plan.nodes if n.key == "sma(close, 3) > 20")
    assert any("raw->adj" in c for c in node.conversions)
    chunk, sessions = make_chunk(seed=6, splits=((2, 30, 2.0),), divs=((3, 25, 0.4),))
    panel = plan.prepare(chunk, ctx_for(sessions))
    f = frame_of(chunk, sessions).with_columns(
        ts.to_asof_price(ts.sma(pl.col("close_tr"), 3)).alias("sma3")
    )
    certain = ~pl.col("identity_uncertain").fill_null(True)
    want = f.filter((pl.col("sma3") > 20) & (pl.col("type") == "CS") & certain)
    got = panel.filter("c")
    assert set(zip(got["sid"], got["session"], strict=True)) == set(
        zip(want["sid"], want["session"], strict=True)
    )


def test_lag_restated_in_todays_units_across_split() -> None:
    # 2:1 split on S000 at session 30: raw close halves; close[1] is restated, so no fake drop
    chunk, sessions = make_chunk(n_sids=3, seed=7, splits=((0, 30, 2.0),), holes=0.0)
    plan = compile_source(rule("close < close[1] * 0.6"))
    panel = plan.prepare(chunk, ctx_for(sessions))
    day = panel.filter((pl.col("sid") == "S000") & (pl.col("session") == sessions[30]))
    raw = chunk.filter(pl.col("sid") == "S000").sort("session")["close"]
    assert raw[30] < raw[29] * 0.6  # a raw comparison WOULD fire
    assert day["c"].to_list() == [False]


def test_cross_sectional_price_input_is_raw() -> None:
    # S000 splits 10:1 → its adjusted level before the split is 10x lower; rank must use raw $
    chunk, sessions = make_chunk(n_sids=4, seed=8, splits=((0, 50, 10.0),), holes=0.0)
    plan = compile_source(rule("rank(close) == 1"))
    node = next(n for n in plan.nodes if n.key == "[u] rank(close)")
    assert node.conversions == ()  # close is natively raw
    plan2 = compile_source(rule("rank(sma(close, 3)) == 1"))
    node2 = next(n for n in plan2.nodes if n.key == "[u] rank(sma(close, 3))")
    assert any("adj->raw" in c for c in node2.conversions)
    p2 = plan2.prepare(chunk, ctx_for(sessions))
    f = frame_of(chunk, sessions).with_columns(
        ts.to_asof_price(ts.sma(pl.col("close_tr"), 3)).alias("v")
    )
    base = (pl.col("type") == "CS") & ~pl.col("identity_uncertain").fill_null(True)
    f = f.with_columns(
        pl.when(base & pl.col("v").is_not_null()).then(pl.col("v")).rank("average").over("session")
        .alias("r")
    )  # fmt: skip
    want = f.filter(pl.col("r") == 1).select("sid", "session").sort(["session", "sid"])
    assert p2.filter("c").select("sid", "session").equals(want)


# --------------------------------------------------------------------------------------------
# exits


def test_price_form_stop_distance_in_raw_dollars() -> None:
    plan = compile_source(rule("close > 0", exit_="", extra="").replace(
        "exit: gain > 5% or held >= 3d", "exit:\n  stop: 2 * atr(3)\n  target: 6%\n  max_hold: 4d"
    ))  # fmt: skip
    spec = plan.exit_spec()
    assert spec.uses_stop_dist and spec.target_pct == 0.06 and spec.max_hold == 4
    assert spec.stop_pct is None and not spec.uses_x and not spec.has_state_exit
    chunk, sessions = make_chunk(n_sids=5, seed=9, splits=((1, 30, 3.0),))
    panel = plan.prepare(chunk, ctx_for(sessions))
    f = frame_of(chunk, sessions).with_columns(
        (2 * sm.atr(3) * pl.col("close") / pl.col("close_tr")).alias("want")
    )
    j = panel.join(f.select("sid", "session", "want"), on=["sid", "session"])
    both = j.filter(pl.col("want").is_not_null())
    assert both.height > 50
    assert (both["stop_dist"] - both["want"]).abs().max() < 1e-9
    assert (
        j.filter(pl.col("want").is_null())["stop_dist"].null_count()
        == j.filter(pl.col("want").is_null()).height
    )


EXIT_MIXED = """name: t
universe: price > 0
entry: close > 0
exit:
  when: close > sma(5) or (held >= 3d and gain < 0)
size: 10% of equity
"""


def test_stateless_stateful_split() -> None:
    plan = compile_source(EXIT_MIXED)
    spec = plan.exit_spec()
    assert spec.uses_x and spec.has_state_exit
    assert plan.residual_text == "held >= 3d and gain < 0"
    assert plan.state_columns == ()  # the residual reads state columns only
    chunk, sessions = make_chunk(n_sids=4, seed=10)
    panel = plan.prepare(chunk, ctx_for(sessions, first=10))
    f = frame_of(chunk, sessions).with_columns(
        (pl.col("close_tr") > ts.sma(pl.col("close_tr"), 5)).fill_null(False).alias("want")
    )
    j = panel.join(f.select("sid", "session", "want"), on=["sid", "session"])
    live = j.filter(pl.col("session") >= sessions[10])
    assert live["x"].to_list() == live["want"].to_list()
    held = pl.DataFrame({"gain": [-0.01, 0.02, None, -0.5], "held": [3, 5, 4, 2]})
    assert plan.state_exit(held).to_list() == [True, False, False, False]


def test_residual_with_stateless_inputs_and_entry_price() -> None:
    src = EXIT_MIXED.replace(
        "close > sma(5) or (held >= 3d and gain < 0)",
        "held >= 2d and close < sma(3) or close < entry_price * 0.9",
    )
    plan = compile_source(src)
    assert not plan.exit_spec().uses_x and plan.exit_spec().has_state_exit
    cols = plan.state_columns
    assert any(c.startswith("_st_") for c in cols)
    chunk, sessions = make_chunk(n_sids=4, seed=11, splits=((0, 30, 2.0),))
    ctx = ctx_for(sessions, first=5)
    plain = plan.prepare(chunk, ctx)
    full = plan.prepare(chunk, ctx, state_inputs=True)
    assert dict(plain.schema) == PANEL_COLUMNS
    assert full.columns[: len(PANEL_COLUMNS)] == list(PANEL_COLUMNS)
    assert set(full.columns[len(PANEL_COLUMNS) :]) == set(cols)
    f = frame_of(chunk, sessions).with_columns(
        ts.sma(pl.col("close_tr"), 3).alias("sma3"),
        (pl.col("close_tr") * 1.02).alias("entry_price_adj"),
    )
    held = full.join(f.select("sid", "session", "sma3", "close_tr", "entry_price_adj"),
                     on=["sid", "session"]).with_columns(
        pl.lit(2).alias("held"), pl.lit(0.0).alias("gain"),
        pl.lit(None, pl.Float64).alias("peak_close_adj"),
        pl.lit(None, pl.Float64).alias("trough_close_adj"),
    )  # fmt: skip
    got = plan.state_exit(held)
    want = (held["close_tr"] < held["sma3"]).fill_null(False) | (
        held["close_tr"] < held["entry_price_adj"] * 0.9
    )
    assert got.to_list() == want.to_list()
    assert got.sum() > 0


def test_non_constant_fraction_stop_is_rejected() -> None:
    src = EXIT_MIXED.replace(
        "  when: close > sma(5) or (held >= 3d and gain < 0)", "  stop: volatility(20) / 10"
    )
    with pytest.raises(CompileError, match="non-constant fraction"):
        compile_source(src)


# --------------------------------------------------------------------------------------------
# rank, score, sizing, portfolio specs


def test_rank_desc_top_n_and_score_sign() -> None:
    chunk, sessions = make_chunk(seed=12)
    plan = compile_source(rule("close > 0\n  rank by return(5) desc top 3"))
    panel = plan.prepare(chunk, ctx_for(sessions, first=10))
    per = panel.filter("e").group_by("session").len()
    assert per["len"].max() == 3
    f = frame_of(chunk, sessions).with_columns(ts.total_return(5).alias("r5"))
    j = panel.filter("c").join(f.select("sid", "session", "r5"), on=["sid", "session"])
    assert (j["score"] + j["r5"]).abs().max() == 0.0
    for d, grp in panel.filter("c").group_by("session"):
        best = grp.sort(["score", "sid"]).head(3)["sid"].to_list()
        assert sorted(grp.filter("e")["sid"]) == sorted(best), d


def test_no_rank_uses_hash_score() -> None:
    chunk, sessions = make_chunk(n_sids=8, seed=13)
    panel = compile_source(rule("close > 10")).prepare(chunk, ctx_for(sessions))
    c = panel.filter("c")
    assert c.height > 0
    for sid, d, s in c.select("sid", "session", "score").head(20).iter_rows():
        assert s == hash_score(sid, d)
    assert panel.filter(~pl.col("c"))["score"].null_count() == panel.filter(~pl.col("c")).height


def test_sizing_and_portfolio_specs() -> None:
    src = """name: t
params:
  n = 20 range 10..40 step 10
universe: price > 5
entry: close > 0
  rank by return(5) desc top n
exit:
  stop: 15%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
"""
    plan = compile_source(src)
    ps = plan.portfolio_spec()
    assert ps.max_positions == 20 and ps.max_position == pytest.approx(0.10)
    assert ps.top_n == 20 and ps.hold_rank == 20 and ps.rebalance == "monthly"
    assert plan.sizing_spec().kind == "equal" and plan.sizing_spec().fraction == 0.05
    plan5 = compile_source(src, overrides={"n": "10"})
    assert plan5.portfolio_spec().max_position == pytest.approx(0.10)
    assert plan.exit_spec().stop_pct == 0.15
    risk = compile_source(src.replace("size: equal weight", "size: risk 1% of equity"))
    assert risk.sizing_spec().kind == "risk" and risk.sizing_spec().risk == 0.01


def test_target_vol_size_frac() -> None:
    plan = compile_source(rule("close > 0", size="target_vol 15% using volatility(10)"))
    chunk, sessions = make_chunk(n_sids=5, seed=14)
    panel = plan.prepare(chunk, ctx_for(sessions))
    f = frame_of(chunk, sessions).with_columns((0.15 / sm.volatility(10)).alias("want"))
    j = panel.join(f.select("sid", "session", "want"), on=["sid", "session"])
    ok = j.filter(pl.col("want").is_not_null())
    assert ok.height > 50 and (ok["size_frac"] - ok["want"]).abs().max() < 1e-12
    assert plan.sizing_spec().fraction == 0.15


# --------------------------------------------------------------------------------------------
# of(), market functions, events


def test_of_broadcast_follows_pit_ticker() -> None:
    # SPY is S001 for sessions < 40, then S002 (ticker re-assigned)
    tick = {"S001": [(0, "SPY"), (40, "OLD1")], "S002": [(0, "XX2"), (40, "SPY")]}
    chunk, sessions = make_chunk(n_sids=4, seed=15, tickers=tick, holes=0.0)
    plan = compile_source(rule('of("SPY", close) > 0 and market_return(1) > -1 and beta(20) > -9'))
    keys = {n.key for n in plan.nodes}
    assert 'of("SPY", close)' in keys and 'of("SPY", return(1))' in keys
    assert len(plan.dag.groups) == 1  # one SPY sub-plan shared by of/market_return/beta
    node = next(n for n in plan.nodes if n.key == 'of("SPY", close)')
    plan.dag.keep.add(node.id)
    out = plan.dag.evaluate(frame_of(chunk, sessions), ctx_for(sessions))
    raw = chunk.select("sid", "session", "close")
    for j in (10, 39, 40, 60):
        d = sessions[j]
        want = raw.filter(
            (pl.col("session") == d) & (pl.col("sid") == ("S001" if j < 40 else "S002"))
        )
        got = out.filter(pl.col("session") == d)[node.col].unique()
        assert got.to_list() == want["close"].to_list(), j
    panel = plan.prepare(chunk, ctx_for(sessions, first=25))
    validate_panel(panel, chunk)


def test_events_need_a_provider_and_use_it() -> None:
    chunk, sessions = make_chunk(n_sids=3, seed=16, holes=0.0)
    plan = compile_source(rule('filed("8-K", within=2d) and close > 0'))
    with pytest.raises(EventDataUnavailable):
        plan.prepare(chunk, ctx_for(sessions))
    events = pl.DataFrame(
        {
            "sid": ["S001"],
            "kind": ["filed"],
            "available_session": [sessions[10]],
            "form": ["8-K"],
            "items": [["2.02"]],
        }
    )
    ctx = ctx_for(sessions, event_provider=InMemoryEventProvider(events, sessions))
    panel = plan.prepare(chunk, ctx)
    got = panel.filter("c").select("sid", "session").rows()
    assert sorted(got) == [("S001", sessions[10]), ("S001", sessions[11])]


# --------------------------------------------------------------------------------------------
# explain, vectorisation


def test_explain_lists_nodes_dims_warmup_and_conversions() -> None:
    text = compile_source(rule("sma(close, 3) > 20 and close > 5\n  rank by close / sma(3) asc"))
    out = text.explain()
    for needle in ("sma(close, 3)", "price[adj]", "warmup=2", "convert: 20.0 raw->adj",
                   "drop:", "outputs:", "rank order  asc", "ExitSpec("):  # fmt: skip
        assert needle in out, needle


def test_no_python_udfs_in_plan() -> None:
    src = rule("rsi(2) < 10 and crosses_above(close, sma(5)) and days_since(close > open) < 5"
               " and percentile(gap) > 0.2 and of(\"SPY\", close > sma(3))")  # fmt: skip
    plan = compile_source(src)
    for dag in (plan.dag, *(g.dag for g in plan.dag.groups.values())):
        for n in dag.nodes:
            if n.expr is not None:
                text = str(n.expr)
                assert "map_elements" not in text and "python" not in text.lower(), n.key


# --------------------------------------------------------------------------------------------
# sma_dip plan == M1 SmaDip per-session signals


@pytest.mark.parametrize("seed", [21, 22])
def test_sma_dip_plan_matches_m1_signals(seed: int) -> None:
    splits = ((1, 50, 2.0), (4, 70, 3.0), (7, 33, 0.5))
    divs = ((2, 45, 0.3), (5, 60, 1.0), (1, 30, 0.2))
    chunk, sessions = make_chunk(n_sids=60, n_sessions=120, seed=seed, splits=splits, divs=divs)
    ctx = ctx_for(sessions, first=30)
    dsl = compile_source(SMA_DIP).prepare(chunk, ctx)
    m1 = as_panel(SmaDip()).prepare(chunk, ctx)
    validate_panel(dsl, chunk, ctx)
    assert dsl.select("sid", "session").equals(m1.select("sid", "session"))
    assert dsl["u"].to_list() == m1["u"].to_list()
    assert dsl["u_excl"].to_list() == m1["u_excl"].to_list()
    assert dsl["e"].to_list() == m1["e"].to_list()
    assert dsl["e"].sum() > 20
    assert dsl.filter("e")["score"].to_list() == m1.filter("e")["score"].to_list()
