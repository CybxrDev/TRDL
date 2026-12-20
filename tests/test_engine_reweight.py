"""Engine: weight-by sizing, re-weighting (resizes), group caps (spec M7 §5.2, §5.3,
§2.2), plus the next-close leftovers (`max_hold: 0` in `ExitSpec`, exits capped at the close).

Hand-built `PanelStrategy` fakes with protocol-v3 extension columns (`weight`, `grp`) against
synthetic stores. Covers: market-cap-style weights with the water-fill cap, the reweight band,
capped increases, resizes never flipping/closing, stops anchored at `entry_ref` across resizes
and a split, trade P&L = Σ cash flows, sector caps (rebalance and signal mode, frozen group,
null group), drift without reweight, M2 byte-identity, `resizes.csv`, chunk invariance and a
T-LA-ENG-M7 subset."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from test_engine import (
    CFG,
    LA_SESS,
    START,
    Mkt,
    assert_same_equity,
    assert_same_trades,
    base_mkt,
    build,
    clean,
    events,
    random_mkt,
    run,
    sid,
)
from test_engine_panel import _rebal_sessions, one_chunk

from trdl.config import EngineConfig, Settings
from trdl.engine import fills
from trdl.engine.engine import (
    EngineError,
    Plan,
    close_exit_cap,
    resizes_csv_bytes,
    results_hash,
    run_backtest,
)
from trdl.engine.portfolio import CashError, Portfolio
from trdl.report.trades import RESIZE_COLUMNS, trades_csv_bytes
from trdl.strategies.panel import (
    PANEL_COLUMNS,
    ExitSpec,
    PanelContext,
    PortfolioSpec,
    SizingSpec,
    panel_schema,
    required_extensions,
    validate_specs,
)

NOCOST = EngineConfig(costs_enabled=False)
W = SizingSpec("weight")
WK = PortfolioSpec(max_positions=10, max_position=1.0, rebalance="weekly", top_n=10)
MO = dataclasses.replace(WK, rebalance="monthly")


class WPanel:
    """Scripted v3 panel: `script = {session: {sid: {col: value}}}`; a row with `score` is a
    candidate (c = e); `weight` / `grp` / `x` / distances as given. Extension columns are
    emitted exactly as `required_extensions(pf, sz)` asks."""

    name = "weights_panel"
    version = "1"
    rule_text = "scripted weights test strategy"
    warmup_sessions = 40

    def __init__(
        self,
        script: Mapping[dt.date, Mapping[str, Mapping[str, Any]]],
        pf: PortfolioSpec = WK,
        sz: SizingSpec = W,
        ex: ExitSpec | None = None,
    ) -> None:
        self.script, self.pf, self.sz = script, pf, sz
        self.ex = ex or ExitSpec()

    @property
    def params(self) -> Mapping[str, Any]:
        return {"n": len(self.script), "pf": repr(self.pf), "sz": repr(self.sz)}

    def validate(self, cfg: EngineConfig) -> None:
        pass

    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        schema = panel_schema(required_extensions(self.pf, self.sz))
        cols = [c for c in schema if c not in ("sid", "session", "u", "c", "e", "u_excl")]
        recs = [
            {"sid": s, "session": d, **{c: v.get(c) for c in cols}}
            for d, m in self.script.items()
            for s, v in m.items()
        ]
        sc = pl.DataFrame(recs, schema={"sid": pl.Utf8, "session": pl.Date,
                                        **{c: schema[c] for c in cols}})  # fmt: skip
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
            .select(list(schema))
            .cast(schema)  # type: ignore[arg-type]
            .sort(["session", "sid"])
        )

    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        return None

    def exit_spec(self) -> ExitSpec:
        return self.ex

    def sizing_spec(self) -> SizingSpec:
        return self.sz

    def portfolio_spec(self) -> PortfolioSpec:
        return self.pf


def rows(**by_ticker: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {sid(t): {"score": float(k), **v} for k, (t, v) in enumerate(by_ticker.items())}


def shares_of(st: Any, t: str) -> list[float]:
    return [tr.shares_exit for tr in st.trades if tr.sid == sid(t)]


def resizes(st: Any, t: str | None = None) -> list[Any]:
    return [r for r in st.portfolio.resizes if t is None or r.sid == sid(t)]


# --------------------------------------------------------------------------- pure helpers


def test_resize_share_helpers_round_toward_zero_and_never_close() -> None:
    assert fills.resize_shares(2_499.0, 20.0, 100) == 124
    assert fills.resize_shares(-2_499.0, 20.0, 1_000) == -124
    assert fills.resize_shares(-5_000.0, 20.0, 250) == -249  # would close → keep one share
    assert fills.resize_shares(-9e9, 20.0, 10.5) == -10  # 0.5 share stays
    assert fills.resize_shares(-1e9, 20.0, 1) == 0
    assert fills.resize_shares(19.0, 20.0, 5) == 0
    with pytest.raises(ValueError):
        fills.resize_shares(float("nan"), 20.0, 5)

    def rf(n: int, inc: bool, adv: float | None, cash: float | None) -> tuple:
        return fills.resize_fill_shares(n, increase=inc, adv_sh_raw=adv, participation=0.01,
                                        fill_price=20.0, cash=cash,
                                        commission_fn=lambda k, v: 1.0)  # fmt: skip

    assert rf(500, False, None, 0.0) == (500, ())
    assert rf(500, True, 20_000, None) == (200, ("resize_capped",))
    assert rf(500, True, None, None)[0] == 0
    n, ev = rf(100, True, 1e6, 1_001.0)
    assert (n, ev) == (50, ("cash_limited",))
    assert close_exit_cap(None, CFG) is None and close_exit_cap(0.0, CFG) is None
    assert close_exit_cap(20_000, CFG) == 100 and close_exit_cap(10.0, CFG) == 1


def _pf_with(shares: int, side: str = "long") -> Portfolio:
    pf = Portfolio(NOCOST)
    d = dt.date(2023, 1, 3)
    pf.open_position(sid="S", ticker="S", signal_session=d, signal_close_raw=20.0,
                     signal_sma20_raw_equiv=None, entry_session=d, entry_sidx=0,
                     entry_open_raw=20.0, entry_fill=20.0, shares=shares, entry_cost_bps=0.0,
                     entry_commission=0.0, entry_src="x", stop_loss=0.1, take_profit=None,
                     side=side)  # fmt: skip
    return pf


def test_portfolio_resize_average_cost_and_guards() -> None:
    d = dt.date(2023, 1, 4)
    pf = _pf_with(100)
    pf.resize("S", 100, price_raw=22.0, fill=22.0, commission=0.0, session=d, reason="reweight")
    pos = pf.positions["S"]
    assert (pos.shares, pos.book_cash, pos.max_shares) == (200.0, -4_200.0, 200)
    r = pf.resize("S", -50, price_raw=24.0, fill=24.0, commission=0.0, session=d,
                  reason="reweight")  # fmt: skip
    assert r.realised_pnl == pytest.approx(50 * (24.0 - 21.0))  # average cost 21
    assert pos.levels.entry_ref == 20.0 and pos.levels.stop == pytest.approx(18.0)
    for bad in (-150, -151, 0):
        with pytest.raises(ValueError):
            pf.resize("S", bad, price_raw=24.0, fill=24.0, commission=0.0, session=d,
                      reason="x")  # fmt: skip
    with pytest.raises(CashError):
        pf.resize("S", 10**7, price_raw=24.0, fill=24.0, commission=0.0, session=d, reason="x")
    t = pf.close_position("S", exit_session=d, exit_sidx=1, reason="time", exit_ref_raw=25.0,
                          exit_src="x", mdv20_usd=None, adv_sh_raw=None)  # fmt: skip
    # Σ cash flows: −2000 − 2200 + 1200 + 150·25
    assert t.net_pnl == pytest.approx(-2_000 - 2_200 + 1_200 + 3_750)
    assert t.gross_pnl == pytest.approx(t.net_pnl)
    assert (t.n_resizes, t.max_shares) == (2, 200)
    assert t.net_return_pct == pytest.approx(100 * t.net_pnl / 4_200)
    assert pf.cash - 100_000 == pytest.approx(t.net_pnl)
    s = _pf_with(100, "short")
    s.resize("S", -50, price_raw=20.0, fill=20.0, commission=0.0, session=d, reason="reweight")
    assert s.positions["S"].shares == -150.0
    with pytest.raises(ValueError, match="flips or closes"):
        s.resize("S", 150, price_raw=20.0, fill=20.0, commission=0.0, session=d, reason="x")


def test_max_hold_zero_legal_only_for_close_entry_open_exit(settings: Settings) -> None:
    assert ExitSpec(max_hold=0).max_hold == 0
    with pytest.raises(ValueError):
        ExitSpec(max_hold=-1)
    ok = PortfolioSpec(execution="next_close", exit_execution="next_open")
    validate_specs(ok, SizingSpec("fixed", fraction=0.1), ExitSpec(max_hold=0))
    for pf in (PortfolioSpec(), PortfolioSpec(execution="next_close")):
        with pytest.raises(ValueError, match="max_hold 0"):
            validate_specs(pf, SizingSpec("fixed", fraction=0.1), ExitSpec(max_hold=0))
        bad = WPanel({}, pf, SizingSpec("fixed", fraction=0.1), ExitSpec(max_hold=0))
        with pytest.raises(EngineError, match="max_hold 0"):
            Plan.of(bad)
    # the overnight hold from the spec (not only the per-row override)
    m = base_mkt("AAA")
    m.bar("AAA", 41, 20.0, 20.0, 20.0, 19.0)
    m.bar("AAA", 42, 19.6, 20.0, 19.0, 19.9)
    pf = PortfolioSpec(max_positions=10, max_position=0.2, max_gross=None,
                       execution="next_close", exit_execution="next_open")  # fmt: skip
    p = WPanel({m.d(40): rows(AAA={})}, pf, SizingSpec("fixed", fraction=0.1), ExitSpec(max_hold=0))
    (t,) = run(settings, m, p, hi=60).trades
    assert (t.entry_session, t.exit_signal_session, t.exit_session) == (m.d(41), m.d(41), m.d(42))
    assert (t.entry_open_raw, t.exit_ref_raw, t.exit_reason) == (19.0, 19.6, "time")


# --------------------------------------------------------------------------- weights


def test_weights_water_filled_at_max_position(settings: Settings) -> None:
    m = base_mkt("A", "B", "C")
    r1 = _rebal_sessions(m, "weekly")[0]
    pf = dataclasses.replace(WK, max_position=0.5)
    st = run(settings, m, WPanel({m.d(r1): rows(A={"weight": 6.0}, B={"weight": 3.0},
                                                C={"weight": 1.0})}, pf), NOCOST)  # fmt: skip
    # f = 0.6/0.3/0.1 → A capped at 0.5, excess 0.1 over B:C = 3:1 → 0.375 / 0.125
    got = {t.sid: (t.shares_entry, t.entry_session) for t in st.trades}
    assert got == {sid("A"): (2_500, m.d(r1 + 1)), sid("B"): (1_875, m.d(r1 + 1)),
                   sid("C"): (625, m.d(r1 + 1))}  # fmt: skip
    assert all(t.n_resizes == 0 and t.max_shares == t.shares_entry for t in st.trades)
    # all names capped → the rest stays in cash (budget_unallocated)
    st2 = run(settings, m, WPanel({m.d(r1): rows(A={"weight": 1.0}, B={"weight": 1.0})},
                                  dataclasses.replace(WK, max_position=0.3)), NOCOST)  # fmt: skip
    assert sorted(t.shares_entry for t in st2.trades) == [1_500, 1_500]
    (e,) = events(st2, "budget_unallocated")
    assert e.session == m.d(r1) and "unallocated=0.4" in e.detail


def test_null_weight_skips_entry_and_held_keeps_its_size(settings: Settings) -> None:
    m = base_mkt("A", "B", "C")
    r1, r2 = _rebal_sessions(m, "weekly")[:2]
    m.flat("A", 30.0, lo=r1 + 2)
    script = {
        m.d(r1): rows(A={"weight": 1.0}, B={"weight": 1.0}, C={}),  # C: null weight → skipped
        m.d(r2): rows(A={}, B={"weight": 1.0}, C={"weight": 1.0}),  # A held, null weight
    }
    pf = dataclasses.replace(WK, reweight=True, reweight_band=0.05)
    st = run(settings, m, WPanel(script, pf), NOCOST)
    assert {e.sid for e in events(st, "size_unavailable")} == {sid("A"), sid("C")}
    assert not resizes(st, "A")  # A keeps its size (no resize although it drifted)
    # budget for B and C = 1 − value(A)/equity, split equally
    eq_r2 = st.equity[r2 - START].equity
    a_val = 2_500 * 30.0
    (c,) = [t for t in st.trades if t.sid == sid("C")]
    assert c.shares_entry == int((1.0 - a_val / eq_r2) / 2 * eq_r2 / 20.0)


# --------------------------------------------------------------------------- reweight


def _drift_mkt() -> tuple[Mkt, int, int]:
    m = base_mkt("A", "B")
    r1, r2 = _rebal_sessions(m, "weekly")[:2]
    m.flat("A", 22.0, lo=r1 + 2)  # A drifts up 10 % between the rebalances
    return m, r1, r2


def _drift_script(m: Mkt, r1: int, r2: int) -> dict:
    return {m.d(r): rows(A={"weight": 1.0}, B={"weight": 1.0}) for r in (r1, r2)}


def test_reweight_band_no_trade_below_band(settings: Settings) -> None:
    m, r1, r2 = _drift_mkt()
    pf = dataclasses.replace(WK, max_position=0.5, reweight=True)  # band 20 %
    st = run(settings, m, WPanel(_drift_script(m, r1, r2), pf), NOCOST)
    # |Δ| = 2 500 < 0.2 · 52 500 → no resize
    assert resizes(st) == [] and events(st, "resize_order") == []
    assert sorted(t.shares_exit for t in st.trades) == [2_500, 2_500]
    assert all(t.n_resizes == 0 for t in st.trades)


def test_reweight_resizes_back_to_target_reductions_first(settings: Settings) -> None:
    m, r1, r2 = _drift_mkt()
    pf = dataclasses.replace(WK, max_position=0.5, reweight=True, reweight_band=0.01)
    st = run(settings, m, WPanel(_drift_script(m, r1, r2), pf), NOCOST)
    # equity 105 000 → target 52 500 each; A: −2 500/22 → −113, B: +2 500/20 → +125 wanted,
    # but the sale of 113·22 = 2 486 leaves cash for 124 only (no leverage)
    ra, rb = resizes(st, "A"), resizes(st, "B")
    assert [(r.session, r.shares, r.price, r.reason) for r in ra] == [(m.d(r2 + 1), -113, 22.0,
                                                                      "reweight")]  # fmt: skip
    assert [(r.session, r.shares, r.price) for r in rb] == [(m.d(r2 + 1), 124, 20.0)]
    assert "shares=+125" in events(st, "resize_order")[1].detail
    (cl,) = events(st, "cash_limited")
    assert cl.sid == sid("B") and st.counters["resize_cash_limited"] == 1
    day = [e for e in st.events if e.session == m.d(r2 + 1) and e.event == "resize"]
    assert [e.sid for e in day] == [sid("A"), sid("B")]  # reduction first (cash first)
    a = next(t for t in st.trades if t.sid == sid("A"))
    assert (a.shares_entry, a.shares_exit, a.n_resizes, a.max_shares) == (2_500, 2_387, 1, 2_500)
    # P&L = Σ cash flows: −50 000 + 113·22 + 2 387·22 (no costs) = (22 − 20)·2 500
    assert a.net_pnl == pytest.approx(5_000.0) and a.gross_pnl == pytest.approx(5_000.0)
    assert ra[0].realised_pnl == pytest.approx(113 * 2.0)
    assert st.counters["resize_orders"] == 2 and st.counters["resizes"] == 2


def test_trade_pnl_is_the_sum_of_cash_flows_with_costs(settings: Settings) -> None:
    m, r1, r2 = _drift_mkt()
    m.divs.append(("A", m.d(r2 + 3), 0.25, "USD"))
    pf = dataclasses.replace(WK, max_position=0.5, reweight=True, reweight_band=0.01)
    st = run(settings, m, WPanel(_drift_script(m, r1, r2), pf), CFG)
    assert resizes(st) and all(r.cost > 0 for r in resizes(st))
    assert st.portfolio.cash - CFG.initial_cash == pytest.approx(
        sum(t.net_pnl for t in st.trades), abs=1e-6
    )
    for t in st.trades:
        rs = resizes(st, t.sid[2:])
        assert t.resize_cost == pytest.approx(sum(r.cost for r in rs))
        flows = sum(-r.shares * r.fill for r in rs) - sum(
            r.cost - abs(r.shares) * abs(r.fill - r.price) for r in rs
        )
        exit_cash = t.shares_exit * t.exit_fill - t.exit_commission_and_fees
        entry_cash = -(t.shares_entry * t.entry_fill + t.entry_commission)
        assert t.net_pnl == pytest.approx(entry_cash + flows + exit_cash + t.dividends_cash)


def test_increase_capped_by_participation_reduction_uncapped(settings: Settings) -> None:
    m = base_mkt("A", "B")
    r1, r2 = _rebal_sessions(m, "monthly")[:2]
    for t in ("A", "B"):
        m.flat(t, 20.0, lo=r1 + 1, vol=10_000)  # ADV20 at r2 = 10 000 sh → cap 100
    script = {m.d(r1): rows(A={"weight": 1.0}, B={"weight": 1.0}),
              m.d(r2): rows(A={"weight": 3.0}, B={"weight": 1.0})}  # fmt: skip
    pf = dataclasses.replace(MO, reweight=True)
    st = run(settings, m, WPanel(script, pf), NOCOST)
    (ra,), (rb,) = resizes(st, "A"), resizes(st, "B")
    assert (rb.shares, ra.shares) == (-1_250, 100)  # reduction in full, increase capped
    (e,) = events(st, "resize_capped")
    assert e.sid == sid("A") and "wanted=1250 shares=100" in e.detail
    assert st.counters["resize_capped"] == 1
    assert sorted(shares_of(st, "A") + shares_of(st, "B")) == [1_250, 2_600]


def test_resize_never_closes_a_position(settings: Settings) -> None:
    m, r1, r2 = _drift_mkt()
    script = _drift_script(m, r1, r2)
    script[m.d(r2)] = rows(A={"weight": 1.0}, B={"weight": 1e-9})
    pf = dataclasses.replace(WK, max_position=1.0, reweight=True)
    st = run(settings, m, WPanel(script, pf), NOCOST)
    (rb,) = resizes(st, "B")
    assert rb.shares == -2_499  # B's target ≈ $0: everything but one share
    (b,) = [t for t in st.trades if t.sid == sid("B")]
    assert (b.shares_exit, b.exit_reason) == (1, "rebalance_out")  # no candidate row at r3


def test_stops_from_entry_ref_after_resizes_and_split(settings: Settings) -> None:
    m = base_mkt("A", "B")
    r1, r2 = _rebal_sessions(m, "weekly")[:2]
    k = r1 + 3  # 2:1 split during the hold, before the resize
    m.flat("A", 10.0, lo=k)
    m.splits.append(("A", m.d(k), 1.0, 2.0))
    m.bar("A", r2 + 3, 10.0, 10.0, 8.5, 9.5)  # low through the stop 9 (= 20·0.9 / 2)
    script = {m.d(r1): rows(A={"weight": 1.0}, B={"weight": 1.0}),
              m.d(r2): rows(A={"weight": 3.0}, B={"weight": 1.0})}  # fmt: skip
    pf = dataclasses.replace(WK, reweight=True)
    st = run(settings, m, WPanel(script, pf, ex=ExitSpec(stop_pct=0.10)), NOCOST)
    (ra,) = resizes(st, "A")
    assert ra.session == m.d(r2 + 1) and ra.price == 10.0 and ra.shares == 2_500
    (a,) = [t for t in st.trades if t.sid == sid("A")]
    assert (a.exit_reason, a.exit_session, a.exit_ref_raw) == ("stop", m.d(r2 + 3), 9.0)
    assert (a.stop_level_raw, a.split_ratio_during_hold) == (9.0, 2.0)
    assert (a.shares_entry, a.shares_exit, a.max_shares) == (2_500, 7_500, 7_500)
    assert a.net_pnl == pytest.approx(-50_000 - 25_000 + 7_500 * 9.0)


def test_split_on_the_resize_fill_day_converts_shares(settings: Settings) -> None:
    m, r1, r2 = _drift_mkt()
    m.flat("B", 10.0, lo=r2 + 1)
    m.splits.append(("B", m.d(r2 + 1), 1.0, 2.0))
    pf = dataclasses.replace(WK, max_position=0.5, reweight=True, reweight_band=0.01)
    st = run(settings, m, WPanel(_drift_script(m, r1, r2), pf), NOCOST)
    (rb,) = resizes(st, "B")
    # +125 pre-split shares → +250 at $10, cash-limited to 2 486/10 → 248
    assert (rb.shares, rb.price) == (248, 10.0)


# --------------------------------------------------------------------------- groups


def test_sector_cap_skips_then_fills_from_lower_ranks_rebalance(settings: Settings) -> None:
    m = base_mkt(*"ABCDEF")
    r1, r2 = _rebal_sessions(m, "weekly")[:2]
    script = {
        m.d(r1): rows(A={"grp": 1}, B={"grp": 1}, C={"grp": 2}, D={"grp": 3}),
        # A's group changes at r2, but its group is frozen at entry (1): E (grp 1) is limited
        m.d(r2): rows(E={"grp": 1}, A={"grp": 5}, C={"grp": 2}, D={"grp": 3}, F={}),
    }
    pf = PortfolioSpec(max_positions=10, rebalance="weekly", top_n=4, max_per_group=1,
                       max_gross=None)  # fmt: skip
    st = run(settings, m, WPanel(script, pf, SizingSpec("fixed", fraction=0.1)))
    entered = {(t.sid, t.signal_session) for t in st.trades}
    assert entered == {(sid(t), m.d(r1)) for t in "ACD"} | {(sid("F"), m.d(r2))}
    lim = [(e.session, e.sid) for e in events(st, "sector_limited")]
    assert lim == [(m.d(r1), sid("B")), (m.d(r2), sid("E"))]
    assert st.counters["sector_limited"] == 2
    assert all(t.max_shares is None for t in st.trades)  # no resize columns


def test_sector_cap_in_signal_mode(settings: Settings) -> None:
    m = base_mkt(*"ABCD")
    script = {m.d(40): rows(A={"grp": 7}, B={"grp": 7}, C={"grp": 8}, D={"grp": 7}),
              m.d(42): rows(B={"grp": 9}, D={})}  # fmt: skip
    pf = PortfolioSpec(max_positions=2, max_per_group=1, max_gross=None)
    st = run(settings, m, WPanel(script, pf, SizingSpec("fixed", fraction=0.1)))
    first = sorted(t.sid for t in st.trades if t.signal_session == m.d(40))
    assert first == [sid("A"), sid("C")]  # B limited, C fills the second slot, D: no slot
    assert [e.sid for e in events(st, "sector_limited")] == [sid("B")]
    assert not [t for t in st.trades if t.signal_session == m.d(42)]  # slots full


# --------------------------------------------------------------------------- M2 behaviour


def test_no_reweight_weights_drift(settings: Settings) -> None:
    m, r1, r2 = _drift_mkt()
    pf = dataclasses.replace(WK, max_position=0.5)
    st = run(settings, m, WPanel(_drift_script(m, r1, r2), pf), NOCOST)
    assert resizes(st) == [] and sorted(shares_of(st, "A") + shares_of(st, "B")) == [2_500] * 2
    assert all((t.n_resizes, t.max_shares) == (0, 2_500) for t in st.trades)
    head = trades_csv_bytes(st.trades).split(b"\n")[0].decode()
    assert head.endswith(",".join(RESIZE_COLUMNS))


def test_m2_rebalance_is_byte_identical_with_an_unbinding_group_cap(settings: Settings) -> None:
    m = random_mkt(LA_SESS[:120], n=8, seed=3)
    script = _random_script(m, weights=False)
    base = PortfolioSpec(max_positions=5, rebalance="weekly", top_n=4, hold_rank=6)
    plain = run(settings, m, WPanel(script, base, SizingSpec("equal")))
    capped = run(settings, m, WPanel(script, dataclasses.replace(base, max_per_group=99),
                                      SizingSpec("equal")))  # fmt: skip
    assert len(plain.trades) >= 5
    assert results_hash(plain) == results_hash(capped)
    assert b"n_resizes" not in trades_csv_bytes(plain.trades)
    assert resizes_csv_bytes([]) == (
        b"session,sid,ticker,shares,price,fill,cost,realised_pnl,reason\n"
    )


def test_resizes_csv_written_only_when_non_empty(settings: Settings) -> None:
    m, r1, r2 = _drift_mkt()
    build(settings, m)
    pf = dataclasses.replace(WK, max_position=0.5, reweight=True, reweight_band=0.01)
    res = run_backtest(WPanel(_drift_script(m, r1, r2), pf), (m.d(START), m.d(-1)), CFG,
                       settings, code_version=clean)  # fmt: skip
    text = (res.run_dir / "resizes.csv").read_text().splitlines()
    assert text[0] == "session,sid,ticker,shares,price,fill,cost,realised_pnl,reason"
    assert len(text) == 3 and text[1].endswith(",reweight")
    plain = dataclasses.replace(pf, reweight=False)
    res2 = run_backtest(WPanel(_drift_script(m, r1, r2), plain), (m.d(START), m.d(-1)), CFG,
                        settings, code_version=clean)  # fmt: skip
    assert not (res2.run_dir / "resizes.csv").exists()


# --------------------------------------------------------------------------- exits at the close


def test_close_exit_capped_by_close_participation(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.flat("AAA", 20.0, vol=20_000)  # open entry cap 200 sh, close exit cap 100 sh
    m.flat("AAA", 21.0, lo=46, vol=20_000)
    pf = PortfolioSpec(max_positions=10, max_position=0.2, max_gross=None,
                       exit_execution="next_close")  # fmt: skip
    p = WPanel({m.d(40): rows(AAA={})}, pf, SizingSpec("fixed", fraction=0.1), ExitSpec(max_hold=5))
    st = run(settings, m, p, NOCOST, hi=60)
    (t,) = st.trades
    # entry open d41 (200 sh), held 5 at the close of d46 → 100 sh at the close of d47, rest d48
    assert (t.shares_entry, t.exit_signal_session, t.exit_session) == (200, m.d(46), m.d(48))
    (r,) = resizes(st)
    assert (r.session, r.shares, r.price, r.reason) == (m.d(47), -100, 21.0, "exit_partial")
    assert (t.shares_exit, t.n_resizes, t.max_shares) == (100, 1, 200)
    assert t.net_pnl == pytest.approx(200 * 1.0)
    assert st.counters["close_participation_capped"] == 1
    # unknown-size cap only at the close: the same rule exiting at the open fills in one go
    op = WPanel({m.d(40): rows(AAA={})}, dataclasses.replace(pf, exit_execution="next_open"),
                SizingSpec("fixed", fraction=0.1), ExitSpec(max_hold=5))  # fmt: skip
    (o,) = run(settings, m, op, NOCOST, hi=60).trades
    assert (o.exit_session, o.shares_exit, o.n_resizes, o.max_shares) == (m.d(47), 200, 0, None)


# --------------------------------------------------------------------------- invariance


def _h(*parts: object) -> float:
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:8], 16) / 2**32


def _random_script(m: Mkt, *, weights: bool = True) -> dict:
    out: dict = {}
    for i in range(START, len(m.sessions)):
        d = m.d(i)
        day = {}
        for k, t in enumerate(sorted(m.bars)):
            if d not in m.bars[t] or _h(t, d, "c") < 0.3:
                continue
            row: dict[str, Any] = {"score": _h(t, d, "s"), "grp": k % 3}
            if weights:
                row["weight"] = None if _h(t, d, "n") < 0.05 else 0.2 + _h(t, d, "w")
            day[sid(t)] = row
        out[d] = day
    return out


def _m7_panel(m: Mkt) -> WPanel:
    pf = PortfolioSpec(max_positions=6, max_position=0.3, rebalance="weekly", top_n=5,
                       hold_rank=7, reweight=True, reweight_band=0.05, max_per_group=2)  # fmt: skip
    return WPanel(_random_script(m), pf, ex=ExitSpec(stop_pct=0.12, max_hold=30))


def test_chunk_invariance_with_weights_and_resizes(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=11)
    yearly, single = one_chunk(settings, m, _m7_panel(m))
    assert len(yearly.portfolio.resizes) >= 10 and yearly.counters["sector_limited"] > 0
    assert any(r.session.year == 2024 for r in yearly.portfolio.resizes)
    assert_same_trades(yearly.trades, single.trades)
    assert_same_equity(yearly.equity, single.equity)
    assert results_hash(yearly) == results_hash(single)
    assert resizes_csv_bytes(yearly.portfolio.resizes) == resizes_csv_bytes(
        single.portfolio.resizes
    )
    assert yearly.portfolio.cash - CFG.initial_cash == pytest.approx(
        sum(t.net_pnl for t in yearly.trades), abs=1e-6
    )


def test_t_la_eng_m7_perturbing_bars_after_cut_keeps_earlier_decisions(
    tmp_path: Path, settings: Settings
) -> None:
    from trdl.config import load_settings

    base = random_mkt(LA_SESS, seed=5)
    cut_i = 150
    cut = base.d(cut_i)
    pert = Mkt(list(base.sessions), {t: dict(b) for t, b in base.bars.items()},
               list(base.splits), list(base.divs))  # fmt: skip
    for k, (_t, bs) in enumerate(sorted(pert.bars.items())):
        f = 1.5 if k % 2 else 0.5
        for d in [d for d in bs if d > cut]:
            o, h, lo, c, v = bs[d]
            bs[d] = (o * f, h * f, lo * f, c * f, v * 0.1)
    t0 = sorted(pert.bars)[0]
    pert.splits.append((t0, base.d(cut_i + 4), 1.0, 2.0))
    for d in base.sessions[cut_i + 4 :]:
        o, h, lo, c, v = pert.bars[t0][d]
        pert.bars[t0][d] = (o / 2, h / 2, lo / 2, c / 2, v * 2)
    strat = _m7_panel(base)  # scripted panel: same signals on both markets
    a = run(settings, base, strat)
    s2 = load_settings(
        env_file=tmp_path / "empty.env",
        environ={"TRDL_RAW_ROOT": str(settings.raw_root), "TRDL_DATA_DIR": str(tmp_path / "d2")},
    )
    b = run(s2, pert, strat)

    def decided(st: Any) -> list[tuple]:
        keep = ("entry", "resize_order", "rebalance_out", "sector_limited", "resize", "exit")
        return [(e.session, e.sid, e.event, e.detail) for e in st.events
                if e.session <= cut and e.event in keep]  # fmt: skip

    assert any(e[2] == "resize_order" for e in decided(a))
    assert decided(a) == decided(b)
    assert_same_trades([t for t in a.trades if t.exit_session <= cut],
                       [t for t in b.trades if t.exit_session <= cut])  # fmt: skip
    assert_same_equity([r for r in a.equity if r.session <= cut],
                       [r for r in b.equity if r.session <= cut])  # fmt: skip
    assert [r for r in a.portfolio.resizes if r.session <= cut] == [
        r for r in b.portfolio.resizes if r.session <= cut
    ]


def test_panel_columns_unchanged() -> None:
    assert "weight" not in PANEL_COLUMNS and "grp" not in PANEL_COLUMNS


def test_m7_review_m3_pending_resize_follows_a_rename(settings: Settings) -> None:
    """m-3: a resize decided at r2 for A fills at r2+1 even though A continues as A2 (D-032
    rename) on that session; it used to be dropped as `resize_skipped not_held`."""
    m, r1, r2 = _drift_mkt()
    m.drop("A", *range(r2 + 1, len(m.sessions)))
    m.flat("A2", 22.0, lo=r2 + 1)
    m.successors.append(("A", "A2"))
    pf = dataclasses.replace(WK, max_position=0.5, reweight=True, reweight_band=0.01)
    st = run(settings, m, WPanel(_drift_script(m, r1, r2), pf), NOCOST)
    assert events(st, "rename_continuation")
    assert not [e for e in events(st, "resize_skipped") if "not_held" in e.detail]
    ra = resizes(st, "A2")
    assert [(r.session, r.shares) for r in ra] == [(m.d(r2 + 1), -113)]
