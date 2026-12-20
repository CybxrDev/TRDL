"""The compiler emits the M7 specs and the protocol v3 extension columns (M7 spec §1.3,
§2.2, §3, §4.2, §5.1, §6.1, §7.1): `entry_short` → `c_s/e_s/score_s`, `weight by` → `weight`,
`max_per_sector` → `grp`, `hedge` → `beta_h`, and the `PortfolioSpec` / `SizingSpec` /
`HedgeSpec` / `VolTargetSpec` fields. The engine-pending guard is empty since long-short and
vol-target and beta-hedge
landed (the `no_guard` fixture is kept as a no-op safety); compiled long_short, vol_target
and hedge rules run end to end in the engine tests. Synthetic data only."""

from __future__ import annotations

import datetime as dt
import math

import polars as pl
import pytest
from test_engine import CFG, LA_SESS, START, clean, events, random_mkt
from test_engine_panel import one_chunk

from trdl.config import Settings
from trdl.data.store import Store
from trdl.dsl import compile as C
from trdl.dsl.compile import CompileError
from trdl.dsl.indicators.events import InMemoryEventProvider
from trdl.dsl.strategy import load_rule
from trdl.engine.engine import results_hash, simulate_store
from trdl.strategies.panel import (
    PANEL_COLUMNS,
    HedgeSpec,
    PanelContext,
    VolTargetSpec,
    panel_schema,
    validate_panel,
)

D = dt.date
CAL = [D(2021, 1, 4) + dt.timedelta(days=i) for i in range(80)]
FIRST = 30  # first signal session index (warm-up before)
SIDS = ("A", "B", "C", "D", "E", "F")
TICKERS = {"A": "AAA", "B": "BBB", "C": "CCC", "D": "DDD", "E": "EEE", "F": "SPY"}


@pytest.fixture
def no_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "ENGINE_PENDING", {})


def chunk(cal: list[dt.date] = CAL) -> pl.DataFrame:
    rows = []
    for k, s in enumerate(SIDS):
        px = 20.0 + 3 * k
        for i, d in enumerate(cal):
            px *= math.exp(0.01 * math.sin(0.3 * i * (k + 1)) + 0.002 * (k - 2))
            rows.append((s, d, px, TICKERS[s], 1e6 * (k + 1)))
    return pl.DataFrame(
        rows, orient="row",
        schema={"sid": pl.String, "session": pl.Date, "close": pl.Float64, "ticker": pl.String,
                "volume": pl.Float64},
    ).with_columns(
        pl.col("close").alias("open"), (pl.col("close") * 1.01).alias("high"),
        (pl.col("close") * 0.99).alias("low"), pl.lit(1.0).alias("k"),
        pl.col("close").alias("close_tr"), pl.lit(1.0).alias("S"), pl.lit("CS").alias("type"),
        pl.lit(False).alias("identity_uncertain"), pl.lit(False).alias("suspect_ca"),
    )  # fmt: skip


SIC_HIST = pl.DataFrame(
    {"cik": list(SIDS), "sic": [3711, 3714, 2834, 2836, 6022, 6798],
     "available_session": [CAL[0]] * 6},
    schema={"cik": pl.String, "sic": pl.Int32, "available_session": pl.Date},
)  # fmt: skip
CIKS = pl.DataFrame(
    {"sid": list(SIDS), "cik": list(SIDS), "start": [None] * 6, "end": [None] * 6},
    schema={"sid": pl.String, "cik": pl.String, "start": pl.Date, "end": pl.Date},
)


def ctx(cal: list[dt.date] = CAL) -> PanelContext:
    prov = InMemoryEventProvider(
        pl.DataFrame(schema={"sid": pl.String, "kind": pl.String, "available_session": pl.Date}),
        cal, sic_history=SIC_HIST, ciks=CIKS,
    )  # fmt: skip
    empty = pl.DataFrame(schema={"sid": pl.Utf8, "ex_date": pl.Date, "ratio": pl.Float64})
    return PanelContext(tuple(cal), cal[FIRST], prov, splits=empty)


def rule(portfolio: str = "", *, size: str = "equal weight", short: str = "",
         direction: str = "", rank: str = "return(5) desc top 2") -> str:  # fmt: skip
    return (
        f"name: m717\n{direction}universe:\n  where: close > 1\nentry:\n  when: close > 0\n"
        f"  rank: {rank}\n{short}exit:\n  max_hold: 5d\nsize: {size}\n"
        f"portfolio:\n  max_positions: 4\n  rebalance: weekly\n{portfolio}"
    )


LS = rule(
    direction="direction: long_short\n",
    short="entry_short:\n  when: close > 0\n  rank: return(5) asc top 1\n",
    portfolio="  max_short_positions: 3\n  net_target: 10%\n",
)
WEIGHT = rule("  reweight: yes\n  reweight_band: 10%\n", size="weight by 1 / volatility(10)")
SECTOR = rule("  max_per_sector: 1\n  sector_key: sic\n")
HEDGE = rule("  hedge: SPY\n  hedge_ratio: beta(20)\n  hedge_band: 1%\n")
VOL = rule("  vol_target: 12% using 21\n  reweight: yes\n")
CLOSE = rule("  execution: next_close\n  exit_execution: next_open\n")


def panel(src: str, c: PanelContext | None = None, frame: pl.DataFrame | None = None):
    strat = load_rule(src)
    c = c or ctx()
    p = strat.prepare(chunk() if frame is None else frame, c)
    return strat, p


# ----------------------------------------------------------------------- specs


def test_specs_carry_the_m7_fields(no_guard: None) -> None:
    ls = load_rule(LS).portfolio_spec()
    assert (ls.direction, ls.max_short_positions, ls.top_n_short, ls.hold_rank_short) == (
        "long_short",
        3,
        1,
        1,
    )
    assert ls.net_target == pytest.approx(0.10) and ls.max_gross == pytest.approx(2.0)
    w = load_rule(WEIGHT)
    assert w.sizing_spec().kind == "weight" and w.sizing_spec().fraction is None
    assert w.portfolio_spec().reweight and w.portfolio_spec().reweight_band == pytest.approx(0.1)
    assert load_rule(SECTOR).portfolio_spec().max_per_group == 1
    assert load_rule(HEDGE).portfolio_spec().hedge == HedgeSpec("SPY", "beta", 20, 0.01)
    const = load_rule(rule("  hedge: IWM\n  hedge_ratio: 1.5\n")).portfolio_spec().hedge
    assert const == HedgeSpec("IWM", 1.5, 252, 0.02)
    assert load_rule(rule("  hedge: SPY\n")).portfolio_spec().hedge == HedgeSpec("SPY")
    vol = load_rule(VOL).portfolio_spec()
    assert vol.vol_target == VolTargetSpec(0.12, 21) and vol.reweight
    implied = load_rule(rule("  vol_target: 10%\n")).portfolio_spec()  # W110: implies reweight
    assert implied.vol_target == VolTargetSpec(0.10, 63) and implied.reweight
    cl = load_rule(CLOSE).portfolio_spec()
    assert (cl.execution, cl.exit_execution) == ("next_close", "next_open")
    assert load_rule(rule("  execution: next_close\n")).portfolio_spec().exit_execution == (
        "next_close"
    )


def test_params_reach_the_new_keys(no_guard: None) -> None:
    params = "params:\n  k = 2 range 1..2 step 1\n  b = 15% range 10%..15% step 5%\n"
    src = rule(
        "  max_per_sector: k\n  reweight: yes\n  reweight_band: b\n",
        size="weight by 1 / volatility(10)",
    ).replace("universe:", params + "universe:")
    pf = load_rule(src).portfolio_spec()
    assert pf.max_per_group == 2 and pf.reweight_band == pytest.approx(0.15)


def test_m2_specs_unchanged() -> None:
    pf = load_rule(rule()).portfolio_spec()
    assert (pf.direction, pf.reweight, pf.max_per_group, pf.hedge, pf.vol_target) == (
        "long",
        False,
        None,
        None,
        None,
    )
    assert (pf.execution, pf.exit_execution, pf.net_target) == ("next_open", "next_open", 0.0)


# ----------------------------------------------------------------------- guards


def test_pending_guard_is_empty_and_still_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Landed: nothing is pending; the guard itself still works."""
    assert C.ENGINE_PENDING == {}
    monkeypatch.setattr(C, "ENGINE_PENDING", {"hedge": "M7-XX"})
    with pytest.raises(CompileError, match="M7-XX"):
        load_rule(HEDGE)


@pytest.mark.parametrize("src", [WEIGHT, SECTOR, CLOSE, LS, VOL, HEDGE])
def test_engine_supported_features_compile(src: str) -> None:
    load_rule(src)


# ----------------------------------------------------------------------- panel schema


@pytest.mark.parametrize(
    ("src", "ext"),
    [
        (rule(), ()),
        (CLOSE, ()),
        (WEIGHT, ("weight",)),
        (SECTOR, ("grp",)),
        (HEDGE, ("beta_h",)),
        (VOL, ()),
        (LS, ("c_s", "e_s", "score_s")),
    ],
)
def test_panel_schema_is_panel_columns_plus_required_extensions(
    no_guard: None, src: str, ext: tuple[str, ...]
) -> None:
    strat, p = panel(src)
    assert p.schema == pl.Schema(panel_schema(ext))
    assert strat.plan.extensions == ext
    validate_panel(p, chunk(), ctx(), portfolio=strat.portfolio_spec(),
                   sizing=strat.sizing_spec())  # fmt: skip


def test_m2_panel_has_no_extension_columns_and_same_rows() -> None:
    """An M2 rule's panel is exactly `PANEL_COLUMNS`; next_close changes no panel value."""
    _, p = panel(rule())
    assert list(p.columns) == list(PANEL_COLUMNS)
    _, q = panel(CLOSE)
    assert p.equals(q)


# ----------------------------------------------------------------------- short leg


def test_short_leg_top_n_is_independent_of_the_long_side(no_guard: None) -> None:
    _, p = panel(LS)
    live = p.filter(pl.col("session") >= CAL[FIRST])
    per = live.group_by("session").agg(pl.col("e").sum(), pl.col("e_s").sum())
    assert set(per["e"]) == {2} and set(per["e_s"]) == {1}
    # short score = +return(5) (asc), long score = −return(5) (desc)
    both = live.filter("c")
    assert (both["score"] + both["score_s"]).abs().max() < 1e-12
    # the short pick is the long side's worst (both legs see the same candidates)
    for s in live["session"].unique().to_list()[:5]:
        day = live.filter(pl.col("session") == s)
        assert day.filter("e_s")["sid"].item() == day.sort("score").tail(1)["sid"].item()
    # changing the long top does not move the short selection
    _, p3 = panel(LS.replace("desc top 2", "desc top 3"))
    assert p3["e_s"].equals(p["e_s"]) and p3["score_s"].equals(p["score_s"])


def test_short_leg_without_rank_uses_hash_tie_break(no_guard: None) -> None:
    src = LS.replace("  rank: return(5) asc top 1\n", "").replace("  rebalance: weekly\n", "")
    strat, p = panel(src)
    c = p.filter("c_s")
    assert c.height and c["score_s"].null_count() == 0 and p["e_s"].equals(p["c_s"])
    assert strat.portfolio_spec().top_n_short is None


def test_warm_up_rows_never_signal_on_short_or_extensions(no_guard: None) -> None:
    for src, cols in ((LS, ("c_s", "e_s")), (WEIGHT, ()), (SECTOR, ())):
        _, p = panel(src)
        warm = p.filter(pl.col("session") < CAL[FIRST])
        for col in cols:
            assert not warm[col].any()
        for col in ("score_s", "weight", "grp", "beta_h"):
            if col in warm.columns:
                assert warm[col].null_count() == warm.height


def test_short_leg_suspect_mask_reselects_top_n(no_guard: None) -> None:
    """D-049: a suspect missed split masks the short leg like the long one, and the short
    top-N is re-selected among the remaining candidates."""
    _, p = panel(LS)
    s = CAL[FIRST + 5]
    pick = p.filter((pl.col("session") == s) & pl.col("e_s"))["sid"].item()
    frame = chunk().with_columns(
        ((pl.col("sid") == pick) & (pl.col("session") == s)).alias("suspect_ca")
    )
    _, q = panel(LS, frame=frame)
    day = q.filter(pl.col("session") == s)
    assert not day.filter(pl.col("sid") == pick)["c_s"].item()
    assert day["e_s"].sum() == 1 and day.filter("e_s")["sid"].item() != pick


# ----------------------------------------------------------------------- weight / grp / beta_h


def test_weight_column_is_the_raw_weight_and_positive_or_null() -> None:
    _, p = panel(WEIGHT)
    _, ref = panel(rule(rank="1 / volatility(10) desc top 2"))
    live = p.filter(pl.col("session") >= CAL[FIRST])
    rl = ref.filter(pl.col("session") >= CAL[FIRST])
    ok = rl["score"].is_not_null()
    assert ok.any()
    got = live.filter(ok)["weight"]
    assert ((got + rl.filter(ok)["score"]).abs() < 1e-12).all()  # weight == −(desc score)
    w = live["weight"].drop_nulls()
    assert (w > 0).all() and w.is_finite().all()


def test_weight_in_dollars_converts_to_raw() -> None:
    """`close * volume` (dollars) is the raw-units product; k/S ≠ 1 shows the space is raw."""
    frame = chunk().with_columns(
        (pl.col("close") / 2).alias("close_tr"), pl.lit(2.0).alias("k"), pl.lit(3.0).alias("S")
    )
    _, p = panel(rule("  reweight: yes\n", size="weight by close * volume"), frame=frame)
    live = p.filter(pl.col("session") >= CAL[FIRST]).join(
        frame.select("sid", "session", "close", "volume"), on=["sid", "session"]
    )
    assert ((live["weight"] / (live["close"] * live["volume"]) - 1).abs() < 1e-12).all()


def test_grp_is_the_sector_key_node() -> None:
    _, p = panel(SECTOR)
    live = p.filter(pl.col("session") >= CAL[FIRST])
    got = dict(live.group_by("sid").agg(pl.col("grp").unique()).iter_rows())
    assert {k: v for k, v in got.items()} == {
        "A": [3711], "B": [3714], "C": [2834], "D": [2836], "E": [6022], "F": [6798]
    }  # fmt: skip
    _, p2 = panel(rule("  max_per_sector: 1\n"))  # default sector_key: sic2
    assert set(p2.filter(pl.col("sid") == "A", pl.col("session") >= CAL[FIRST])["grp"]) == {37}


def test_beta_h_equals_beta_when_hedge_is_the_benchmark(no_guard: None) -> None:
    src = rule("  hedge: SPY\n  hedge_ratio: beta(20)\n", rank="beta(20) desc top 2")
    strat, p = panel(src)
    c = p.filter("c")
    assert c.height and ((c["beta_h"] + c["score"]).abs() < 1e-12).all()
    assert strat.explain().count("beta(20)") >= 1  # one shared node (CSE)
    assert sum(" beta(20)" in ln for ln in strat.explain().splitlines()
               if "series" in ln) == 1  # fmt: skip


def test_beta_h_against_another_hedge_ticker(no_guard: None) -> None:
    """`hedge: AAA` with benchmark SPY: β vs AAA, a separate node; AAA's own β is 1."""
    strat, p = panel(rule("  hedge: AAA\n  hedge_ratio: beta(20)\n"))
    live = p.filter(pl.col("session") >= CAL[FIRST + 5])
    a = live.filter(pl.col("sid") == "A")["beta_h"]
    assert ((a - 1.0).abs() < 1e-9).all()
    _, bench = panel(rule("  hedge: SPY\n  hedge_ratio: beta(20)\n"))
    assert not live["beta_h"].equals(bench.filter(pl.col("session") >= CAL[FIRST + 5])["beta_h"])
    assert 'beta(20) vs "AAA"' in strat.explain()


def test_beta_h_constant_ratio(no_guard: None) -> None:
    _, p = panel(rule("  hedge: SPY\n  hedge_ratio: 1.5\n"))
    live = p.filter(pl.col("session") >= CAL[FIRST])
    assert set(live["beta_h"]) == {1.5}


def test_explain_lists_new_nodes(no_guard: None) -> None:
    text = load_rule(LS).explain()
    assert "when_s" in text and "rank_s" in text and "short rank  asc top=1" in text
    assert "extensions  c_s, e_s, score_s" in text
    assert "weight " in load_rule(WEIGHT).explain()
    assert "grp " in load_rule(SECTOR).explain()
    assert "beta_h" in load_rule(HEDGE).explain()


# ----------------------------------------------------------------------- T-LA-M7


@pytest.mark.parametrize("src", [LS, WEIGHT, SECTOR, HEDGE])
def test_t_la_m7_extension_columns_truncation_invariant(no_guard: None, src: str) -> None:
    cut = 55
    _, full = panel(src)
    cal = CAL[: cut + 1]
    frame = chunk().with_columns(  # perturb everything after the cut
        pl.when(pl.col("session") > CAL[cut]).then(pl.col("close") * 3).otherwise("close")
        .alias("close")
    )  # fmt: skip
    _, pert = panel(src, frame=frame)
    _, part = panel(src, ctx(cal), chunk(cal))
    head = full.filter(pl.col("session") <= CAL[cut])
    assert part.equals(head)
    assert pert.filter(pl.col("session") <= CAL[cut]).equals(head)


# ----------------------------------------------------------------------- engine end to end

E2E = """name: m717_e2e
universe:
  where: close > 5
entry:
  when: close > 0
  rank: return(10) desc top 4
exit:
  stop: 15%
size: weight by 1 / volatility(20)
portfolio:
  max_positions: 4
  max_position: 40%
  rebalance: weekly
  reweight: yes
  reweight_band: 5%
  execution: next_close
"""


def test_compiled_weight_reweight_next_close_end_to_end(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=5)
    yearly, single = one_chunk(settings, m, load_rule(E2E))
    assert yearly.trades and results_hash(yearly) == results_hash(single)
    assert events(yearly, "resize_order")
    st = Store(settings, code_version=clean)
    again, _ = simulate_store(st, load_rule(E2E), CFG, m.d(START), m.d(-1))
    assert results_hash(again) == results_hash(yearly)
    for e in events(yearly, "entry"):
        assert "venue=close" in e.detail


LS_E2E = """name: m718_e2e
direction: long_short
universe:
  where: close > 5
entry:
  when: return(10) > 0
  rank: return(10) desc top 2
entry_short:
  when: return(10) < 0
  rank: return(10) asc top 4
exit:
  stop: 20%
size: equal weight
portfolio:
  max_positions: 2
  max_short_positions: 4
  rebalance: weekly
"""


def test_compiled_long_short_end_to_end(settings: Settings) -> None:
    """A DSL long_short rule compiles and runs both legs in one book (no guard)."""
    strat = load_rule(LS_E2E)
    pf = strat.portfolio_spec()
    assert (pf.direction, pf.max_short_positions, pf.top_n_short, pf.max_gross) == (
        "long_short", 4, 4, pytest.approx(2.0)
    )  # fmt: skip
    assert strat.sizing_spec().fraction is None  # per leg: 1/2 long, 1/4 short
    m = random_mkt(LA_SESS, seed=9)
    yearly, single = one_chunk(settings, m, strat)
    assert results_hash(yearly) == results_hash(single)
    longs = [t for t in yearly.trades if t.side == "long"]
    shorts = [t for t in yearly.trades if t.side == "short"]
    assert longs and shorts
    assert not {(t.sid, t.entry_session) for t in longs} & {
        (t.sid, t.entry_session) for t in shorts
    }
    # equal weight per leg: 1/2 of equity long, 1/4 short (at the signal close)
    first = min(t.signal_session for t in yearly.trades)
    eq0 = next(r.equity for r in yearly.equity if r.session == first)
    day1 = [t for t in yearly.trades if t.signal_session == first]
    assert {t.side for t in day1} == {"long", "short"}
    for t in day1:
        frac = 1 / 2 if t.side == "long" else 1 / 4
        assert abs(t.shares_entry * t.entry_fill) == pytest.approx(frac * eq0, rel=0.05)
    assert any(r.short_value and r.long_value for r in yearly.equity)
