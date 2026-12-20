"""Engine: long and short legs in one book (spec M7 §3.2, P-M7-3, D-057).

Hand-built `PanelStrategy` fakes emitting the protocol-v3 short-leg columns (`c_s, e_s,
score_s`) against synthetic stores. Covers the 100/100 book (notional per leg, borrow by tier,
`not_shortable`), side conflicts, a held long that turns into a short candidate, the margin
call (shorts only, blocks entries), short delistings (× 1.30) and dividends, `max_new_per_day`
across legs, leg budgets with `net_target` and negative cash (`min_cash`), leg attribution
summing to the book P&L, single-sided identity, chunk invariance and a T-LA-ENG-M7 subset."""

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
from trdl.data.paths import DataPaths
from trdl.engine.engine import Plan, equity_csv_bytes, results_hash, run_backtest
from trdl.engine.metrics import compute_metrics
from trdl.report.trades import trades_csv_bytes
from trdl.strategies.panel import (
    ExitSpec,
    PanelContext,
    PortfolioSpec,
    SizingSpec,
    panel_schema,
    required_extensions,
)

NOCOST = EngineConfig(costs_enabled=False)
EQ = SizingSpec("equal")
MO = PortfolioSpec(direction="long_short", max_positions=2, max_position=1.0, max_gross=None,
                   rebalance="monthly", top_n=2, top_n_short=2)  # fmt: skip
WK = dataclasses.replace(MO, rebalance="weekly")
DAILY = PortfolioSpec(direction="long_short", max_positions=5, max_position=1.0, max_gross=None)


class LSPanel:
    """Scripted long_short panel: `script = {session: {sid: {col: value}}}`; `score` makes a
    long candidate (c = e), `score_s` a short candidate (c_s = e_s); `x`, `weight`, `grp` as
    given."""

    name = "long_short_panel"
    version = "1"
    rule_text = "scripted long_short test strategy"
    warmup_sessions = 40

    def __init__(
        self,
        script: Mapping[dt.date, Mapping[str, Mapping[str, Any]]],
        pf: PortfolioSpec = MO,
        sz: SizingSpec = EQ,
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
        flags = ("sid", "session", "u", "c", "e", "u_excl", "c_s", "e_s")
        cols = [c for c in schema if c not in flags]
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
        cs = (pl.col("score_s").is_not_null() if "score_s" in cols else pl.lit(False)) & live
        out = df.with_columns(
            (c | cs).alias("u"),
            c.alias("c"),
            c.alias("e"),
            (pl.col("x").fill_null(False) & live).alias("x"),
            pl.lit(None, pl.Utf8).alias("u_excl"),
        )
        if "c_s" in schema:
            s_s = pl.when(cs).then(pl.col("score_s")).alias("score_s")
            out = out.with_columns(cs.alias("c_s"), cs.alias("e_s"), s_s)
        return (
            out.with_columns(pl.when(c).then(pl.col("score")).alias("score"))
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


def L(score: float, **kw: Any) -> dict[str, Any]:  # noqa: N802
    return {"score": score, **kw}


def S(score: float, **kw: Any) -> dict[str, Any]:  # noqa: N802
    return {"score_s": score, **kw}


def day(**by_ticker: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {sid(t): dict(v) for t, v in by_ticker.items()}


def by_sid(st: Any) -> dict[str, Any]:
    return {t.sid: t for t in st.trades}


def borrow(n: float, px: float, rate: float, closes: int) -> float:
    return closes * n * px * rate / 252.0


# --------------------------------------------------------------------------- plan


def test_plan_legs_and_budgets() -> None:
    pf = dataclasses.replace(MO, max_short_positions=4, top_n_short=3, hold_rank_short=5)
    p = Plan.of(LSPanel({}, pf))
    assert p.long_short and not p.short and p.has_shorts
    lg, sh = p.leg(False), p.leg(True)
    assert (lg.max_positions, lg.top_n, lg.hold_rank, lg.fraction) == (2, 2, 2, 0.5)
    assert (sh.short, sh.max_positions, sh.top_n, sh.hold_rank, sh.fraction) == (
        True, 4, 3, 5, 0.25,
    )  # fmt: skip
    assert (lg.leg_budget(), sh.leg_budget()) == (1.0, 1.0)
    net = Plan.of(LSPanel({}, dataclasses.replace(MO, net_target=0.5)))
    assert (net.leg(False).leg_budget(), net.leg(True).leg_budget()) == (1.25, 0.75)
    single = Plan.of(LSPanel({}, PortfolioSpec(max_positions=3)))
    assert single.leg(True) is single and not single.has_shorts


# --------------------------------------------------------------------------- the book


def test_100_100_book_at_rebalance_notional_borrow_by_tier(settings: Settings) -> None:
    m = base_mkt("L1", "L2", "S1")
    m.flat("BIG", 20.0, vol=6e6)  # $120M → T1 (0.5 %/yr); the others $20M → T3 (3 %/yr)
    r1, r2 = _rebal_sessions(m, "monthly")[:2]
    script = {m.d(r1): day(L1=L(0), L2=L(1), S1=S(0), BIG=S(1))}
    st = run(settings, m, LSPanel(script), NOCOST)
    t = by_sid(st)
    assert {s: (x.side, x.shares_entry, x.entry_session) for s, x in t.items()} == {
        sid("L1"): ("long", 2_500, m.d(r1 + 1)), sid("L2"): ("long", 2_500, m.d(r1 + 1)),
        sid("S1"): ("short", -2_500, m.d(r1 + 1)), sid("BIG"): ("short", -2_500, m.d(r1 + 1)),
    }  # fmt: skip
    assert {s: x.borrow_rate for s, x in t.items() if x.side == "short"} == {
        sid("S1"): 0.03, sid("BIG"): 0.005,
    }  # fmt: skip
    closes = r2 - r1  # closes r1+1..r2, rebalance_out at r2 → covered at the r2+1 open
    assert t[sid("S1")].borrow_fee_cash == pytest.approx(borrow(2_500, 20.0, 0.03, closes))
    assert t[sid("BIG")].borrow_fee_cash == pytest.approx(borrow(2_500, 20.0, 0.005, closes))
    assert all(x.exit_reason == "rebalance_out" and x.exit_session == m.d(r2 + 1)
               for x in t.values())  # fmt: skip
    row = next(r for r in st.equity if r.session == m.d(r1 + 1))
    fee1 = borrow(2_500, 20.0, 0.03, 1) + borrow(2_500, 20.0, 0.005, 1)
    assert (row.gross_value, row.net_value, row.long_value, row.short_value) == (
        200_000.0, 0.0, 100_000.0, 100_000.0,
    )  # fmt: skip
    assert row.cash == pytest.approx(100_000 - fee1) and row.n_positions == 4
    assert b",gross_value,net_value" in equity_csv_bytes(st.equity).split(b"\n")[0]
    ls = compute_metrics(st, NOCOST)["long_short"]
    assert ls["borrow_fees_usd"] == pytest.approx(sum(x.borrow_fee_cash for x in t.values()))
    assert ls["long_leg"]["n_trades"] == 2 and ls["short_leg"]["n_trades"] == 2
    assert ls["long_leg"]["net_pnl"] == 0.0
    assert ls["short_leg"]["net_pnl"] == pytest.approx(-ls["borrow_fees_usd"])
    assert events(st, "gross_limited") == [] and events(st, "negative_cash") == []


def test_not_shortable_skips_only_the_short(settings: Settings) -> None:
    m = base_mkt("LL", "OK")
    m.flat("T5", 20.0, vol=5.0e4)  # $1M → T5: no borrow
    m.flat("PENNY", 4.0, vol=1e8)  # close < $5
    r1 = _rebal_sessions(m, "monthly")[0]
    pf = dataclasses.replace(MO, max_short_positions=3, top_n_short=3)
    script = {m.d(r1): day(LL=L(0), T5=S(0), PENNY=S(1), OK=S(2))}
    st = run(settings, m, LSPanel(script, pf), NOCOST)
    assert sorted((x.sid, x.side) for x in st.trades) == [(sid("LL"), "long"),
                                                          (sid("OK"), "short")]  # fmt: skip
    assert sorted(e.sid for e in events(st, "not_shortable")) == [sid("PENNY"), sid("T5")]


def test_side_conflict_dropped_from_both_legs(settings: Settings) -> None:
    """D-077: the conflict is tested on the names SELECTED on both legs (after ranking/slots),
    not on candidates. Was: every candidate of both legs was dropped, and a held long
    that became a short candidate was sent out — that rule made a shared `when` trade nothing."""
    m = base_mkt("A", "B", "C", "D")
    r1, r2, r3 = _rebal_sessions(m, "weekly")[:3]
    script = {
        # long ranks A, B | D; short ranks A, D | C (top_n 2 each): A selected on both → dropped
        # from both; D is a candidate on both legs but selected only short → no conflict; the
        # freed slots are not refilled (C, third on the short leg, stays out)
        m.d(r1): day(
            A={"score": 0.0, "score_s": 0.0}, B=L(1), C=S(1), D={"score": 3.0, "score_s": 0.5}
        ),  # fmt: skip
        m.d(r2): day(B={"score": 0.0, "score_s": 5.0}, D=S(0)),  # held B, short cand: stays
    }
    st = run(settings, m, LSPanel(script, WK), NOCOST)
    t = by_sid(st)
    assert sid("A") not in t and sid("C") not in t
    assert (t[sid("B")].side, t[sid("D")].side) == ("long", "short")
    conf = [(e.session, e.sid) for e in events(st, "side_conflict")]
    assert conf == [(m.d(r1), sid("A"))]
    assert st.counters["side_conflict"] == 1
    b = t[sid("B")]
    assert (b.exit_reason, b.exit_signal_session) == ("rebalance_out", m.d(r3))


def test_shared_when_trades_both_legs(settings: Settings) -> None:
    """D-077 regression: weekly long_short, every name a candidate on both legs (as
    `when: true` on both legs), long ranks top / short ranks bottom → trades on both legs, no
    side conflict."""
    names = [f"N{k}" for k in range(8)]
    m = base_mkt(*names)
    rebs = _rebal_sessions(m, "weekly")[:3]
    # long leg: lowest score ranks first; short leg: the reversed order (bottom of the ranking)
    script = {m.d(r): day(**{n: {"score": float(k), "score_s": float(-k)}
                             for k, n in enumerate(names)}) for r in rebs}  # fmt: skip
    pf = dataclasses.replace(
        WK,
        top_n=3,
        top_n_short=3,
        hold_rank=3,
        hold_rank_short=3,
        max_positions=3,
        max_short_positions=3,
    )
    st = run(settings, m, LSPanel(script, pf), NOCOST)
    legs = {(x.sid, x.side) for x in st.trades}
    assert {s for s, side in legs if side == "long"} == {sid(n) for n in names[:3]}
    assert {s for s, side in legs if side == "short"} == {sid(n) for n in names[-3:]}
    assert st.counters["side_conflict"] == 0 and events(st, "side_conflict") == []


def test_held_long_enters_short_only_after_its_exit_filled(settings: Settings) -> None:
    m = base_mkt("A", "Z")
    r1, r2, r3, r4 = _rebal_sessions(m, "weekly")[:4]
    script = {m.d(r1): day(A=L(0)), m.d(r2): day(A=S(0)), m.d(r3): day(A=S(0))}
    st = run(settings, m, LSPanel(script, WK), NOCOST)
    a = [x for x in st.trades if x.sid == sid("A")]
    # r2: the held long is out of its leg (rebalance_out) but not entered short while held
    assert [(x.side, x.entry_session, x.exit_session) for x in a] == [
        ("long", m.d(r1 + 1), m.d(r2 + 1)), ("short", m.d(r3 + 1), m.d(r4 + 1)),
    ]  # fmt: skip
    # signal mode: a short candidate while the long is held (or its exit pending) waits
    s2 = {m.d(40): day(A=L(0)), **{m.d(i): day(A=S(0)) for i in (42, 43, 44)}}
    st2 = run(settings, m, LSPanel(s2, DAILY, SizingSpec("fixed", fraction=0.1),
                                   ExitSpec(max_hold=2)), NOCOST)  # fmt: skip
    a2 = [(x.side, x.entry_session, x.exit_session) for x in st2.trades if x.sid == sid("A")]
    # long: entry s41, held 2 at the close of s43 → exit at the s44 open; short decided at the
    # close of s44 (the first close after the exit filled) → entry s45
    assert a2[0] == ("long", m.d(41), m.d(44)) and a2[1][:2] == ("short", m.d(45))


def test_margin_call_covers_shorts_only_and_blocks_entries(settings: Settings) -> None:
    m = base_mkt("LL", "SS", "NEW")
    m.bar("SS", 42, 20.0, 100.0, 20.0, 100.0)  # 2 500 sh short: 250k vs equity < 0
    m.flat("SS", 100.0, lo=43)
    script = {m.d(40): day(LL=L(0), SS=S(0)), m.d(42): day(NEW=L(0))}
    strat = LSPanel(script, DAILY, SizingSpec("fixed", fraction=0.5), ExitSpec(max_hold=20))
    st = run(settings, m, strat, NOCOST)
    t = by_sid(st)
    assert sid("NEW") not in t  # no entries on a margin-call close
    assert (t[sid("SS")].exit_reason, t[sid("SS")].exit_session) == ("margin_call", m.d(43))
    assert t[sid("LL")].exit_reason == "time"  # the long is not touched by the margin call
    assert [e.sid for e in events(st, "margin_call")] == [sid("SS")]
    # negative cash is allowed for long_short and reported, not flagged
    assert events(st, "negative_cash") == []
    met = compute_metrics(st, NOCOST)
    assert met["long_short"]["min_cash"] < 0 and st.portfolio.min_cash < -100_000
    assert met["short"]["events"]["negative_cash"] == 0


def test_short_delisting_cover_x130_and_dividends_paid(settings: Settings) -> None:
    m = base_mkt("LL")
    m.flat("UNK", 20.0, hi=46)  # last bar s45
    m.delisted["UNK"] = m.d(46)
    m.divs.append(("UNK", m.d(43), 0.5, "USD"))
    m.divs.append(("LL", m.d(43), 0.5, "USD"))
    script = {m.d(40): day(LL=L(0), UNK=S(0))}
    strat = LSPanel(script, DAILY, SizingSpec("fixed", fraction=0.1), ExitSpec(max_hold=20))
    st = run(settings, m, strat, NOCOST)
    t = by_sid(st)
    u = t[sid("UNK")]
    assert (u.exit_reason, u.exit_session) == ("delist_unknown", m.d(46))
    assert u.exit_ref_raw == pytest.approx(26.0) and u.dividends_cash == pytest.approx(-250.0)
    fee = borrow(500, 20.0, 0.03, 5)
    assert u.net_pnl == pytest.approx(500 * (20.0 - 26.0) - 250.0 - fee)
    assert u.net_pnl_unknown_full_loss == pytest.approx(500 * (20.0 - 40.0) - 250.0 - fee)
    assert t[sid("LL")].dividends_cash == pytest.approx(250.0)
    legs = compute_metrics(st, NOCOST)["long_short"]
    assert legs["short_leg"]["dividends_cash"] == pytest.approx(-250.0)


def test_max_new_per_day_caps_both_legs_alternately(settings: Settings) -> None:
    m = base_mkt(*"ABCDEF")
    script = {m.d(40): day(A=L(0), B=L(1), C=L(2), D=S(0), E=S(1), F=S(2))}
    pf = dataclasses.replace(DAILY, max_new_per_day=3)
    strat = LSPanel(script, pf, SizingSpec("fixed", fraction=0.1), ExitSpec(max_hold=5))
    st = run(settings, m, strat, NOCOST)
    assert sorted(x.sid for x in st.trades) == [sid("A"), sid("B"), sid("D")]
    assert st.counters["signals_dropped_for_new_per_day"] == 3


def test_leg_slots_are_separate_in_signal_mode(settings: Settings) -> None:
    m = base_mkt(*"ABCDE")
    script = {m.d(40): day(A=L(0), B=L(1), C=S(0), D=S(1), E=S(2))}
    pf = dataclasses.replace(DAILY, max_positions=1, max_short_positions=2)
    strat = LSPanel(script, pf, SizingSpec("fixed", fraction=0.1), ExitSpec(max_hold=5))
    st = run(settings, m, strat, NOCOST)
    assert sorted((x.sid, x.side) for x in st.trades) == [
        (sid("A"), "long"), (sid("C"), "short"), (sid("D"), "short"),
    ]  # fmt: skip


def test_weight_leg_budgets_with_net_target_and_negative_cash(settings: Settings) -> None:
    m = base_mkt(*"ABCD")
    r1 = _rebal_sessions(m, "monthly")[0]
    w = {"weight": 1.0}
    script = {m.d(r1): day(A=L(0, **w), B=L(1, **w), C=S(0, **w), D=S(1, **w))}
    pf = dataclasses.replace(MO, net_target=1.5)  # long 175 %, short 25 % of equity
    st = run(settings, m, LSPanel(script, pf, SizingSpec("weight")), NOCOST)
    sh = {x.sid: x.shares_entry for x in st.trades}
    assert sh == {sid("A"): 4_375, sid("B"): 4_375, sid("C"): -625, sid("D"): -625}
    row = next(r for r in st.equity if r.session == m.d(r1 + 1))
    assert row.cash == pytest.approx(-50_000 - borrow(1_250, 20.0, 0.03, 1))
    assert (row.long_value, row.short_value) == (175_000.0, 25_000.0)
    assert events(st, "cash_limited") == [] and events(st, "negative_cash") == []
    # short sales fill first, so the lowest cash is the last close before the exits (borrow)
    assert st.portfolio.min_cash == min(r.cash for r in st.equity) < row.cash
    assert compute_metrics(st, NOCOST)["long_short"]["avg_gross_exposure"] == pytest.approx(
        sum(r.gross_value / r.equity for r in st.equity) / len(st.equity)
    )


# --------------------------------------------------------------------------- reports / identity


def _random_script(m: Mkt) -> dict:
    def h(*parts: object) -> float:
        return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:8], 16) / 2**32

    out: dict = {}
    for i in range(START, len(m.sessions)):
        d = m.d(i)
        rows = {}
        for t in sorted(m.bars):
            if d not in m.bars[t]:
                continue
            r: dict[str, Any] = {}
            if h(t, d, "c") < 0.35:
                r["score"] = h(t, d, "s")
            if h(t, d, "cs") < 0.35:
                r["score_s"] = h(t, d, "ss")
            if r:
                rows[sid(t)] = r
        out[d] = rows
    return out


def _ls_panel(m: Mkt) -> LSPanel:
    pf = PortfolioSpec(direction="long_short", max_positions=4, max_short_positions=3,
                       max_position=0.3, max_gross=None, rebalance="weekly", top_n=3,
                       hold_rank=5, top_n_short=3, hold_rank_short=4)  # fmt: skip
    return LSPanel(_random_script(m), pf, EQ, ExitSpec(stop_pct=0.12, max_hold=30))


def test_leg_attribution_sums_to_book_pnl_and_chunk_invariance(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=13)
    yearly, single = one_chunk(settings, m, _ls_panel(m))
    sides = {t.side for t in yearly.trades}
    assert sides == {"long", "short"} and len(yearly.trades) >= 20
    assert yearly.counters["side_conflict"] > 0
    assert_same_trades(yearly.trades, single.trades)
    assert_same_equity(yearly.equity, single.equity)
    assert results_hash(yearly) == results_hash(single)
    met = compute_metrics(yearly, CFG)
    ls = met["long_short"]
    assert ls["long_leg"]["net_pnl"] + ls["short_leg"]["net_pnl"] == pytest.approx(
        met["net_pnl"], abs=1e-6
    )
    assert met["final_cash"] - CFG.initial_cash == pytest.approx(met["net_pnl"], abs=1e-6)
    assert ls["borrow_fees_usd"] > 0 and ls["borrow_fees_usd"] == met["short"]["borrow_fees_usd"]
    for r in yearly.equity:
        assert r.long_value + r.short_value == pytest.approx(r.gross_value)
        assert r.long_value - r.short_value == pytest.approx(r.net_value)


def test_long_short_without_short_candidates_equals_long_only(settings: Settings) -> None:
    m = random_mkt(LA_SESS[:120], n=8, seed=3)
    script = {d: {s: {"score": v["score"]} for s, v in rows.items() if "score" in v}
              for d, rows in _random_script(m).items()}  # fmt: skip
    ls_pf = PortfolioSpec(direction="long_short", max_positions=4, max_position=0.2,
                          max_gross=None, rebalance="weekly", top_n=3, top_n_short=3)  # fmt: skip
    lo_pf = PortfolioSpec(max_positions=4, max_position=0.2, max_gross=None,
                          rebalance="weekly", top_n=3)  # fmt: skip
    ex = ExitSpec(stop_pct=0.1)
    a = run(settings, m, LSPanel(script, ls_pf, EQ, ex))
    b = run(settings, m, LSPanel(script, lo_pf, EQ, ex))
    assert len(a.trades) >= 5
    assert trades_csv_bytes(a.trades) == trades_csv_bytes(b.trades)
    assert equity_csv_bytes(a.equity) == equity_csv_bytes(b.equity)
    assert results_hash(a) == results_hash(b)
    assert "long_short" not in compute_metrics(b, CFG)


def test_summary_lists_short_assumptions_once(settings: Settings) -> None:
    m = base_mkt("LL", "SS")
    build(settings, m)
    script = {m.d(40): day(LL=L(0), SS=S(0))}
    strat = LSPanel(script, DAILY, SizingSpec("fixed", fraction=0.1), ExitSpec(max_hold=5))
    res = run_backtest(strat, (m.d(START), m.d(-1)), CFG, settings, code_version=clean)
    text = (res.run_dir / "summary.md").read_text()
    for key in ("ASSUMPTION borrow fee", "ASSUMPTION no short rebate", "ASSUMPTION long_short"):
        assert text.count(key) == 1, key
    assert "long_short" in res.metrics and res.metrics["long_short"]["min_cash"] <= 100_000
    assert DataPaths.from_settings(settings).runs.is_dir()


def test_t_la_eng_m7_long_short(tmp_path: Path, settings: Settings) -> None:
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
    strat = _ls_panel(base)
    a = run(settings, base, strat)
    s2 = load_settings(
        env_file=tmp_path / "empty.env",
        environ={"TRDL_RAW_ROOT": str(settings.raw_root), "TRDL_DATA_DIR": str(tmp_path / "d2")},
    )
    b = run(s2, pert, strat)

    def decided(st: Any) -> list[tuple]:
        keep = ("entry", "rebalance_out", "side_conflict", "not_shortable", "exit")
        return [(e.session, e.sid, e.event, e.detail) for e in st.events
                if e.session <= cut and e.event in keep]  # fmt: skip

    assert any(e[2] == "side_conflict" for e in decided(a))
    assert any("side=short" in e[3] for e in decided(a))
    assert decided(a) == decided(b)
    assert_same_trades([t for t in a.trades if t.exit_session <= cut],
                       [t for t in b.trades if t.exit_session <= cut])  # fmt: skip
    assert_same_equity([r for r in a.equity if r.session <= cut],
                       [r for r in b.equity if r.session <= cut])  # fmt: skip
