"""Engine: exits v2 + sizing (M2 spec §9.2, §3.4, P-8) and D-050 / D-051.

T-ENG-2 trailing stop (highs through d−1 only, gap, same bar with target, split), T-ENG-3
frozen price distances (split between signal and fill), risk sizing, `max_position` cap,
`size_unavailable`, T-ENG-4 rule exits (`x` and `state_exit`), per-row `max_hold`, a compiled
DSL rule with an ATR stop + trailing stop end to end, D-050 rename basis check and D-051
period-end without a bar. Synthetic data only (tmp store helpers of `test_engine.py`).
"""

from __future__ import annotations

import csv
import datetime as dt
import io
from collections.abc import Callable, Mapping
from typing import Any

import polars as pl
import pytest
from test_engine import (
    CFG,
    LA_SESS,
    START,
    Mkt,
    Scripted,
    assert_same_trades,
    base_mkt,
    build,
    clean,
    events,
    one,
    random_mkt,
    run,
    sid,
)
from test_engine_panel import one_chunk

from trdl.config import EngineConfig
from trdl.data.store import Store
from trdl.dsl.strategy import load_rule
from trdl.engine import fills
from trdl.engine.engine import SimState, results_hash, simulate_store
from trdl.report.trades import EXTRA_COLUMNS, TRADE_COLUMNS, trades_csv_bytes
from trdl.strategies.panel import (
    PANEL_COLUMNS,
    ExitSpec,
    PanelContext,
    PortfolioSpec,
    SizingSpec,
)

PF = PortfolioSpec(max_positions=10, max_position=0.20, max_gross=None)


class Panel:
    """Scripted panel: `script = {session: {sid: {col: value}}}`; a row with `score` is a
    candidate (c = e), other columns (`x`, `stop_dist`, `size_frac`, `max_hold`, …) are set
    as given. `state_fn(held) -> list[bool]` is the stateful exit (records its inputs)."""

    name = "exits_v2_panel"
    version = "1"
    rule_text = "scripted exits v2 test strategy"
    warmup_sessions = 40

    def __init__(
        self,
        script: Mapping[dt.date, Mapping[str, Mapping[str, Any]]],
        ex: ExitSpec,
        sz: SizingSpec | None = None,
        pf: PortfolioSpec = PF,
        state_fn: Callable[[pl.DataFrame], list[bool]] | None = None,
    ) -> None:
        self.script, self.ex, self.pf, self.state_fn = script, ex, pf, state_fn
        self.sz = sz or SizingSpec("fixed", fraction=0.10)
        self.held_frames: list[pl.DataFrame] = []

    @property
    def params(self) -> Mapping[str, Any]:
        return {"n": len(self.script), "ex": repr(self.ex), "sz": repr(self.sz)}

    def validate(self, cfg: EngineConfig) -> None:
        pass

    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        cols = [c for c in PANEL_COLUMNS if c not in ("sid", "session", "u", "c", "e", "u_excl")]
        recs = [
            {"sid": s, "session": d, **{c: v.get(c) for c in cols}}
            for d, m in self.script.items()
            for s, v in m.items()
        ]
        schema = {"sid": pl.Utf8, "session": pl.Date, **{c: PANEL_COLUMNS[c] for c in cols}}
        sc = pl.DataFrame(recs, schema=schema)
        live = pl.col("session") >= ctx.first_signal_session
        df = chunk.select("sid", "session").join(sc, on=["sid", "session"], how="left")
        c = pl.col("score").is_not_null() & live
        return (
            df.with_columns(
                c.alias("u"),
                c.alias("c"),
                c.alias("e"),
                (pl.col("x").fill_null(False) & live).alias("x"),
                pl.lit(None, pl.Utf8).alias("u_excl"),
            )
            .select(list(PANEL_COLUMNS))
            .cast(PANEL_COLUMNS)
            .sort(["session", "sid"])
        )

    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        if self.state_fn is None:
            return None
        self.held_frames.append(held)
        return pl.Series("s", self.state_fn(held), dtype=pl.Boolean)

    def exit_spec(self) -> ExitSpec:
        return self.ex

    def sizing_spec(self) -> SizingSpec:
        return self.sz

    def portfolio_spec(self) -> PortfolioSpec:
        return self.pf


def sig(m: Mkt, i: int, t: str = "AAA", **cols: Any) -> dict:
    return {m.d(i): {sid(t): {"score": 0.0, **cols}}}


# --------------------------------------------------------------------------- pure helpers


def test_trail_level_peak_and_effective_stop() -> None:
    tr = fills.Trail(20.0, pct=0.10)
    assert tr.level == pytest.approx(18.0)
    assert tr.raised(19.0) is tr and tr.raised(25.0).level == pytest.approx(22.5)
    assert fills.Trail(20.0, dist=1.5).rescaled(2.0) == fills.Trail(10.0, dist=0.75)
    assert fills.effective_stop(19.0, tr) == (19.0, False)
    assert fills.effective_stop(17.0, tr) == (pytest.approx(18.0), True)
    assert fills.effective_stop(None, fills.Trail(1.0, dist=2.0)) == (None, False)
    with pytest.raises(ValueError):
        fills.Trail(20.0)
    lv = fills.dist_levels(20.0, None, 0.06, 2.0, None)
    assert (lv.stop, lv.target) == (18.0, pytest.approx(21.2))
    assert fills.dist_levels(20.0, None, None, 25.0, 3.0).stop is None


# --------------------------------------------------------------------------- T-ENG-2 trailing


def test_t_eng_2_trailing_uses_highs_through_previous_session_only(settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 41, 20.0, 25.0, 18.5, 24.0)  # entry: high 25 must not raise today's level
    m.bar("AAA", 42, 24.0, 30.0, 22.6, 29.0)  # level 22.5 (peak 25), not 27 (today's high)
    m.bar("AAA", 43, 29.0, 29.5, 26.0, 27.0)  # level 27 (peak 30) → trailing at 27
    st = run(settings, m, Panel(sig(m, 40), ExitSpec(trail_pct=0.10)))
    t = one(st)
    assert (t.exit_reason, t.exit_session) == ("trailing", m.d(43))
    assert t.exit_ref_raw == pytest.approx(27.0) and t.trail_level_raw == pytest.approx(27.0)
    assert t.exit_levels_kind == "trail=pct" and t.size_kind == "fixed"


def test_t_eng_2_trailing_gap_and_same_bar_with_target(settings) -> None:
    m = base_mkt("AAA", "BBB")
    m.bar("AAA", 42, 20.0, 21.0, 20.0, 21.0)  # peak 21 → level 18.9
    m.bar("AAA", 43, 18.0, 18.5, 17.5, 18.0)  # gap below 18.9 → trailing_gap at open 18
    m.bar("BBB", 42, 20.0, 21.0, 20.0, 21.0)
    m.bar("BBB", 43, 20.0, 22.0, 18.8, 21.0)  # touches level 18.9 and target 21.2 → trailing
    script = {m.d(40): {sid("AAA"): {"score": 0.0}, sid("BBB"): {"score": 1.0}}}
    ex = ExitSpec(stop_pct=0.20, target_pct=0.06, trail_pct=0.10)
    st = run(settings, m, Panel(script, ex))
    got = {t.sid: (t.exit_reason, t.exit_ref_raw) for t in st.trades}
    assert got[sid("AAA")] == ("trailing_gap", 18.0)
    assert got[sid("BBB")][0] == "trailing" and got[sid("BBB")][1] == pytest.approx(18.9)


def test_t_eng_2_trailing_split_during_hold(settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 42, 20.0, 22.0, 20.0, 22.0)  # peak 22 → level 19.8
    m.flat("AAA", 11.0, lo=43)
    m.bar("AAA", 43, 11.0, 11.0, 10.0, 11.0)  # 2:1 split: level 9.9, low 10.0 → no fake exit
    m.bar("AAA", 44, 11.0, 11.0, 9.8, 10.0)  # low 9.8 ≤ 9.9 → trailing at 9.9
    m.splits.append(("AAA", m.d(43), 1.0, 2.0))
    t = one(run(settings, m, Panel(sig(m, 40), ExitSpec(trail_pct=0.10))))
    assert (t.exit_reason, t.exit_session) == ("trailing", m.d(44))
    assert t.exit_ref_raw == pytest.approx(9.9) and t.shares_exit == 2 * t.shares_entry


def test_trailing_price_distance(settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 42, 20.0, 24.0, 20.0, 23.0)  # peak 24 → level 24 − 1.5 = 22.5
    m.bar("AAA", 43, 23.0, 23.5, 22.0, 22.5)
    t = one(run(settings, m, Panel(sig(m, 40, trail_dist=1.5), ExitSpec(uses_trail_dist=True))))
    assert (t.exit_reason, t.exit_ref_raw) == ("trailing", pytest.approx(22.5))
    assert t.exit_levels_kind == "trail=dist"


# --------------------------------------------------------------------------- T-ENG-3


def test_t_eng_3_frozen_distance_with_split_between_signal_and_fill(settings) -> None:
    m = base_mkt("AAA")
    m.flat("AAA", 10.0, lo=41)
    m.splits.append(("AAA", m.d(41), 1.0, 2.0))  # effective on the fill session
    m.bar("AAA", 43, 10.0, 10.5, 8.9, 9.5)  # stop = 10 − 2/2 = 9
    ex = ExitSpec(uses_stop_dist=True, uses_target_dist=True)
    st = run(settings, m, Panel(sig(m, 40, stop_dist=2.0, target_dist=4.0), ex))
    t = one(st)
    assert t.entry_open_raw == 10.0
    assert (t.exit_reason, t.exit_ref_raw) == ("stop", 9.0)
    assert (t.stop_level_raw, t.target_level_raw) == (9.0, 12.0)
    assert t.exit_levels_kind == "stop=dist;target=dist"


def test_t_eng_3_frozen_distance_rescaled_during_hold(settings) -> None:
    m = base_mkt("AAA")
    m.flat("AAA", 10.0, lo=43)
    m.bar("AAA", 44, 10.0, 10.0, 8.9, 9.5)  # stop (20 − 2) / 2 = 9
    m.splits.append(("AAA", m.d(43), 1.0, 2.0))
    t = one(run(settings, m, Panel(sig(m, 40, stop_dist=2.0), ExitSpec(uses_stop_dist=True))))
    assert (t.exit_reason, t.exit_session, t.exit_ref_raw) == ("stop", m.d(44), 9.0)


def test_t_eng_3_risk_sizing_share_count(settings) -> None:
    m = base_mkt("AAA", "BBB")
    script = {m.d(40): {sid("AAA"): {"score": 0.0, "stop_dist": 2.0}}}
    risk = SizingSpec("risk", risk=0.01)
    st = run(settings, m, Panel(script, ExitSpec(uses_stop_dist=True, max_hold=3), risk))
    assert one(st).shares_entry == 500  # floor(1 % · 100k / 2.0)
    assert one(st).size_kind == "risk"
    st = run(settings, m, Panel(sig(m, 40), ExitSpec(stop_pct=0.10, max_hold=3), risk))
    assert one(st).shares_entry == 500  # pct stop: distance = 10 % of the fill open 20 = 2


def test_t_eng_3_max_position_cap_and_size_unavailable(settings) -> None:
    m = base_mkt("AAA", "BBB", "CCC")
    script = {
        m.d(40): {
            sid("AAA"): {"score": 0.0, "stop_dist": 0.1},  # wants 10 000 sh ≈ 200k → capped
            sid("BBB"): {"score": 1.0},  # stop_dist null → size_unavailable
            sid("CCC"): {"score": 2.0, "stop_dist": -1.0},  # non-positive → size_unavailable
        }
    }
    risk = SizingSpec("risk", risk=0.01)
    st = run(settings, m, Panel(script, ExitSpec(uses_stop_dist=True, max_hold=3), risk))
    t = one(st)
    assert t.sid == sid("AAA")
    assert t.shares_entry * t.entry_fill <= 0.20 * CFG.initial_cash
    assert t.shares_entry >= 990
    assert [e.sid for e in events(st, "position_capped")] == [sid("AAA")]
    assert sorted(e.sid for e in events(st, "size_unavailable")) == [sid("BBB"), sid("CCC")]
    assert st.counters["size_unavailable"] == 2


def test_target_vol_fraction_capped_and_null(settings) -> None:
    m = base_mkt("AAA", "BBB", "CCC")
    script = {
        m.d(40): {
            sid("AAA"): {"score": 0.0, "size_frac": 0.05},
            sid("BBB"): {"score": 1.0, "size_frac": 0.50},  # capped at max_position 20 %
            sid("CCC"): {"score": 2.0},  # null → size_unavailable
        }
    }
    tv = SizingSpec("target_vol", fraction=0.15)
    st = run(settings, m, Panel(script, ExitSpec(max_hold=3), tv))
    by = {t.sid: t for t in st.trades}
    assert set(by) == {sid("AAA"), sid("BBB")}
    assert 240 <= by[sid("AAA")].shares_entry <= 250  # 5 % of 100k at ≈ 20
    assert 990 <= by[sid("BBB")].shares_entry <= 1000  # 20 %, not 50 %
    assert [e.sid for e in events(st, "position_capped")] == [sid("BBB")]
    assert [e.sid for e in events(st, "size_unavailable")] == [sid("CCC")]


# --------------------------------------------------------------------------- T-ENG-4


def test_t_eng_4_stateless_x_exit_next_open(settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 44, 20.5, 20.5, 20.5, 20.5)
    script = {**sig(m, 40), m.d(43): {sid("AAA"): {"x": True}}}
    st = run(settings, m, Panel(script, ExitSpec(uses_x=True, max_hold=10)))
    t = one(st)
    assert (t.exit_reason, t.exit_signal_session, t.exit_session) == (
        "rule_exit", m.d(43), m.d(44)
    )  # fmt: skip
    assert t.exit_ref_raw == 20.5
    assert t.exit_levels_kind == "max_hold;when"


def test_t_eng_4_stateful_exit_held_and_gain(settings) -> None:
    m = base_mkt("AAA")
    m.flat("AAA", 19.0, lo=42)  # entered at 20, closes below from s42: gain < 0

    def fn(held: pl.DataFrame) -> list[bool]:  # held >= 3d and gain < 0
        return [h >= 3 and g < 0 for h, g in zip(held["held"], held["gain"], strict=True)]

    strat = Panel(sig(m, 40), ExitSpec(has_state_exit=True), state_fn=fn)
    t = one(run(settings, m, strat))
    assert (t.exit_reason, t.exit_signal_session, t.exit_session) == (
        "rule_exit", m.d(44), m.d(45)
    )  # fmt: skip
    first = strat.held_frames[0]
    assert first["session"].to_list() == [m.d(41)] and first["held"].to_list() == [0]
    assert {"x", "stop_dist", "gain", "entry_price_adj", "peak_close_adj"} <= set(first.columns)
    h = strat.held_frames[2]  # s43: close 19, k = 1 (no dividends)
    assert h["gain"][0] == pytest.approx(19.0 / 20.0 - 1)
    assert (h["entry_price_adj"][0], h["peak_close_adj"][0], h["trough_close_adj"][0]) == (
        pytest.approx(20.0), pytest.approx(20.0), pytest.approx(19.0)
    )  # fmt: skip


def test_per_row_max_hold_override(settings) -> None:
    m = base_mkt("AAA", "BBB")
    script = {m.d(40): {sid("AAA"): {"score": 0.0, "max_hold": 2}, sid("BBB"): {"score": 1.0}}}
    st = run(settings, m, Panel(script, ExitSpec(max_hold=5)))
    by = {t.sid: t for t in st.trades}
    assert by[sid("AAA")].holding_sessions == 3 and by[sid("AAA")].exit_reason == "time"
    assert by[sid("BBB")].holding_sessions == 6


# --------------------------------------------------------------------------- compiled rule


ATR_RULE = """name: atr_trail
universe: price > 5
entry: close < sma(5) * 0.98
  rank by close / sma(5) asc
exit:
  stop: 2 * atr(14)
  trailing: 8%
  max_hold: 15d
  when: close > sma(5) * 1.05 or (held >= 3d and gain < -2%)
size: risk 1% of equity
portfolio:
  max_positions: 5
  max_position: 20%
"""


class Recorder:
    """Delegates to a compiled strategy and keeps the panels the engine asked for."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.panels: list[pl.DataFrame] = []
        self.name, self.version = inner.name, inner.version
        self.rule_text, self.warmup_sessions = inner.rule_text, inner.warmup_sessions

    @property
    def params(self) -> Mapping[str, Any]:
        return self.inner.params

    def validate(self, cfg: EngineConfig) -> None:
        self.inner.validate(cfg)

    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        return self.inner.state_exit(held)

    def exit_spec(self) -> ExitSpec:
        return self.inner.exit_spec()

    def sizing_spec(self) -> SizingSpec:
        return self.inner.sizing_spec()

    def portfolio_spec(self) -> PortfolioSpec:
        return self.inner.portfolio_spec()

    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        out = self.inner.prepare(chunk, ctx)
        self.panels.append(out)
        return out

    def prepare_with_state(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        out = self.inner.prepare_with_state(chunk, ctx)
        self.panels.append(out)
        return out


def test_compiled_rule_with_atr_stop_and_trailing(settings) -> None:
    m = random_mkt(LA_SESS, seed=5)
    strat = load_rule(ATR_RULE)
    strat.validate(CFG)  # the engine frame has the adjusted OHLC columns atr needs
    rec = Recorder(strat)
    build(settings, m)
    st, _ = simulate_store(Store(settings, code_version=clean), rec, CFG, m.d(START), m.d(-1))
    assert len(st.trades) >= 5
    reasons = {t.exit_reason for t in st.trades}
    assert reasons <= {"stop", "stop_gap", "trailing", "trailing_gap", "target", "target_gap",
                       "time", "rule_exit", "end_of_period"}  # fmt: skip
    assert reasons & {"trailing", "trailing_gap", "rule_exit"}
    panel = pl.concat([p.select("sid", "session", "stop_dist") for p in rec.panels])
    panel = panel.drop_nulls("stop_dist")  # a chunk's warm-up rows are null (never signal)
    dist = {(s, d): v for s, d, v in panel.iter_rows()}
    for t in st.trades:
        assert t.exit_levels_kind == "stop=dist;trail=pct;max_hold;when"
        assert t.size_kind == "risk"
        if t.split_ratio_during_hold == 1.0 and t.stop_level_raw is not None:
            d0 = dist[(t.sid, t.signal_session)]
            assert t.entry_open_raw - t.stop_level_raw == pytest.approx(d0, rel=1e-9)
            want = int(0.01 * _equity_at(st, t.signal_session) // d0)
            assert t.shares_entry <= want
    csv_rows = list(csv.DictReader(io.StringIO(trades_csv_bytes(st.trades).decode())))
    assert list(csv_rows[0]) == [*TRADE_COLUMNS, *EXTRA_COLUMNS]
    assert results_hash(st)  # hashable, deterministic output


def _equity_at(st: SimState, d: dt.date) -> float:
    return next(r.equity for r in st.equity if r.session == d)


# --------------------------------------------------------------------------- D-050 / D-051


def _rename_mkt(new_px: float, split: bool = False) -> Mkt:
    m = base_mkt()
    m.flat("OLD", 20.0, hi=44)  # last bar s43
    m.flat("NEW", new_px, lo=44)
    m.successors.append(("OLD", "NEW"))
    if split:
        m.splits.append(("OLD", m.d(44), 1.0, 2.0))  # recorded between last bar and new open
    return m


def test_d050_rename_basis_mismatch_closed_via_stale_rule(settings) -> None:
    m = _rename_mkt(26.0)  # stock-for-stock at 1.3: +30 % "gain" must not be booked
    st = run(settings, m, Scripted({m.d(40): [sid("OLD")]}, max_hold=None), hi=70)
    t = one(st)
    assert (t.sid, t.exit_reason, t.exit_session) == (sid("OLD"), "stale_unknown", m.d(44))
    assert t.exit_ref_raw == pytest.approx(20.0 * 0.7) and t.haircut == 0.3
    assert t.rename_basis_mismatch and t.renamed_from is None
    assert not events(st, "rename_continuation") and len(events(st, "rename_basis_mismatch")) == 1
    assert st.counters["rename_basis_mismatch"] == 1
    header = trades_csv_bytes(st.trades).decode().splitlines()[0].split(",")
    assert header == [*TRADE_COLUMNS, *EXTRA_COLUMNS]


@pytest.mark.parametrize(("px", "split"), [(23.0, False), (10.5, True)])
def test_d050_rename_within_band_continues(settings, px: float, split: bool) -> None:
    m = _rename_mkt(px, split)
    st = run(settings, m, Scripted({m.d(40): [sid("OLD")]}), hi=70)
    t = one(st)
    assert t.sid == sid("NEW") and t.renamed_from == sid("OLD")
    assert not t.rename_basis_mismatch
    # M1 exits only: the CSV keeps the M1 schema exactly
    assert trades_csv_bytes(st.trades).decode().splitlines()[0] == ",".join(TRADE_COLUMNS)


def test_d051_period_end_without_bar_uses_stale_rule(settings) -> None:
    m = base_mkt("LIVE")
    m.flat("GONE", 20.0, hi=82)  # stops printing 3 sessions before the period end (s84)
    st = run(settings, m, Scripted({m.d(78): [sid("GONE"), sid("LIVE")]}, max_hold=None))
    by = {t.sid: t for t in st.trades}
    gone, live = by[sid("GONE")], by[sid("LIVE")]
    assert (gone.exit_reason, gone.exit_session) == ("stale_unknown", m.d(-1))
    assert gone.exit_ref_raw == pytest.approx(14.0) and gone.last_raw_close_date == m.d(81)
    assert (live.exit_reason, live.exit_ref_raw) == ("end_of_period", 20.0)
    assert [e.sid for e in events(st, "end_of_period_stale")] == [sid("GONE")]
    assert st.counters["end_of_period_stale"] == 1


def test_d051_fold_end_with_rename_wait(settings) -> None:
    """A position waiting for a D-032 successor at the fold end is not closed at full price."""
    m = base_mkt("LIVE")
    m.flat("OLD", 20.0, hi=60)
    m.flat("NEW", 20.0, lo=63)
    m.successors.append(("OLD", "NEW"))
    st = run(settings, m, Scripted({m.d(55): [sid("OLD")]}, max_hold=None), hi=61)
    t = one(st)
    assert (t.exit_reason, t.exit_session) == ("stale_unknown", m.d(61))
    assert t.exit_ref_raw == pytest.approx(14.0)


def test_compiled_rule_chunkwise_equals_single_chunk(settings) -> None:
    yearly, single = one_chunk(settings, random_mkt(LA_SESS, seed=5), load_rule(ATR_RULE))
    assert any(t.entry_session.year == 2023 < t.exit_session.year for t in yearly.trades) or any(
        t.signal_session.year == 2023 < t.entry_session.year for t in yearly.trades
    )
    assert_same_trades(yearly.trades, single.trades)
    assert results_hash(yearly) == results_hash(single)
