"""Engine: panel hook (§9.1), signal mode, rebalance mode (§9.3, P-7), P-6 tie-break
(T-ENG-1, T-ENG-5), chunk-wise == single chunk with a panel strategy, D-044 suspect trades.

Synthetic data only, written through the same tmp store helpers as `test_engine.py`.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from typing import Any

import polars as pl
import pytest
from test_engine import (
    CFG,
    LA_SESS,
    START,
    Mkt,
    Scripted,
    assert_same_equity,
    assert_same_trades,
    base_mkt,
    build,
    clean,
    random_mkt,
    sid,
)

from trdl.config import EngineConfig, Settings
from trdl.data.store import Store
from trdl.engine.engine import (
    EngineError,
    M1PanelAdapter,
    SimState,
    engine_strategy,
    is_rebalance_session,
    results_hash,
    simulate_store,
)
from trdl.engine.metrics import compute_metrics
from trdl.report.summary import suspect_lines
from trdl.strategies.base import finite
from trdl.strategies.panel import (
    PANEL_COLUMNS,
    ExitSpec,
    PanelContext,
    PanelStrategy,
    PortfolioSpec,
    SizingSpec,
    as_panel,
    hash_score,
)
from trdl.strategies.sma_dip import SmaDip

D = dt.date


# --------------------------------------------------------------------------- test strategies


def _finish_panel(df: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
    """Warm-up rows quiet, null-safe flags, `PANEL_COLUMNS` order, sorted (session, sid)."""
    live = pl.col("session") >= ctx.first_signal_session
    return (
        df.with_columns(
            *[(pl.col(f).fill_null(False) & live).alias(f) for f in ("u", "c", "e")],
            pl.lit(False).alias("x"),
        )
        .with_columns(pl.when(pl.col("c")).then(pl.col("score")).alias("score"))
        .with_columns(
            *[pl.lit(None).alias(c) for c in PANEL_COLUMNS if c not in df.columns and c != "x"]
        )
        .select(list(PANEL_COLUMNS))
        .cast(PANEL_COLUMNS)
        .sort(["session", "sid"])
    )


class VecDip:
    """Vectorised `sma_dip` as a PanelStrategy (same universe/entry/score as `SmaDip`).
    Options: `top_n` (e = top-N of c per session), `hash_rank` (P-6 score), rebalance."""

    name = "vec_dip"
    version = "1"
    rule_text = "vectorised sma_dip test strategy"
    warmup_sessions = 40

    def __init__(self, min_adv_usd: float = 1e6, **pf: Any) -> None:
        self.min_adv_usd = min_adv_usd
        self.pf = PortfolioSpec(**{"max_positions": 10, "max_position": 0.10, "max_gross": None,
                                   **pf})  # fmt: skip
        self.calls: list[tuple[int, dt.date, dt.date, dt.date]] = []

    @property
    def params(self) -> Mapping[str, Any]:
        return {"min_adv_usd": self.min_adv_usd, "pf": repr(self.pf)}

    def validate(self, cfg: EngineConfig) -> None:
        pass

    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        self.calls.append(
            (chunk.height, chunk["session"].min(), chunk["session"].max(), ctx.first_signal_session)
        )
        u = (
            finite("close", "adv20_usd")
            & (pl.col("close") > 5.0)
            & (pl.col("adv20_usd") > self.min_adv_usd)
            & pl.col("type").is_in(["CS"]).fill_null(False)
            & ~pl.col("identity_uncertain").fill_null(True)
        )
        ok = finite("close_tr", "sma20_tr") & (pl.col("sma20_tr") > 0)
        ratio = pl.col("close_tr") / pl.col("sma20_tr")
        df = chunk.select(
            "sid",
            "session",
            u.alias("u"),
            (u & ok & (ratio < 0.95)).fill_null(False).alias("c"),
            pl.when(ok).then(ratio).alias("score"),
        )
        df = df.with_columns(pl.when(pl.col("c")).then(pl.col("score")).alias("score"))
        e = pl.col("c")
        if self.pf.top_n is not None and self.pf.rebalance == "daily":
            rank = pl.struct("score", "sid").rank("ordinal").over("session", "c")
            e = e & (rank <= self.pf.top_n)
        return _finish_panel(df.with_columns(e.alias("e")), ctx)

    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        return None

    def exit_spec(self) -> ExitSpec:
        return ExitSpec(stop_pct=0.03, target_pct=0.06, max_hold=5)

    def sizing_spec(self) -> SizingSpec:
        return SizingSpec("fixed", fraction=0.10)

    def portfolio_spec(self) -> PortfolioSpec:
        return self.pf


class ScriptPanel:
    """Candidates exactly as scripted: `{session: {sid: score}}` → c (and e unless `e_top`).
    `hash_rank`: score = P-6 hash score instead of the scripted value."""

    name = "script_panel"
    version = "1"
    rule_text = "scripted panel test strategy"
    warmup_sessions = 40

    def __init__(
        self,
        script: Mapping[dt.date, Mapping[str, float]],
        pf: PortfolioSpec,
        *,
        ex: ExitSpec | None = None,
        sz: SizingSpec | None = None,
        hash_rank: bool = False,
        signal_in_warmup: bool = False,
    ) -> None:
        self.script = script
        self.pf = pf
        self.ex = ex or ExitSpec()
        self.sz = sz or SizingSpec("fixed", fraction=0.10)
        self.hash_rank = hash_rank
        self.signal_in_warmup = signal_in_warmup

    @property
    def params(self) -> Mapping[str, Any]:
        return {"n": len(self.script)}

    def validate(self, cfg: EngineConfig) -> None:
        pass

    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        rows = [(s, d, float(v)) for d, m in self.script.items() for s, v in m.items()]
        sc = pl.DataFrame(rows, schema={"sid": pl.Utf8, "session": pl.Date, "score": pl.Float64},
                          orient="row")  # fmt: skip
        df = chunk.select("sid", "session").join(sc, on=["sid", "session"], how="left")
        if self.hash_rank:
            df = df.with_columns(
                pl.when(pl.col("score").is_not_null())
                .then(pl.struct("sid", "session").map_elements(
                    lambda r: hash_score(r["sid"], r["session"]), return_dtype=pl.Float64))
                .alias("score")
            )  # fmt: skip
        c = pl.col("score").is_not_null()
        df = df.with_columns(c.alias("u"), c.alias("c"), c.alias("e"))
        if self.signal_in_warmup:
            return df.with_columns(pl.lit(True).alias("u"), pl.lit(True).alias("c"),
                                   pl.lit(True).alias("e"), pl.lit(1.0).alias("score"),
                                   pl.lit(False).alias("x")).with_columns(
                *[pl.lit(None).alias(k) for k in PANEL_COLUMNS if k not in
                  ("sid", "session", "u", "c", "e", "score", "x")]
            ).select(list(PANEL_COLUMNS)).cast(PANEL_COLUMNS).sort(["session", "sid"])  # fmt: skip
        return _finish_panel(df, ctx)

    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        return None

    def exit_spec(self) -> ExitSpec:
        return self.ex

    def sizing_spec(self) -> SizingSpec:
        return self.sz

    def portfolio_spec(self) -> PortfolioSpec:
        return self.pf


def run(settings: Settings, m: Mkt, strat: Any, lo: int = START) -> SimState:
    build(settings, m)
    state, _ = simulate_store(Store(settings, code_version=clean), strat, CFG, m.d(lo), m.d(-1))
    return state


def one_chunk(settings: Settings, m: Mkt, strat: Any) -> tuple[SimState, SimState]:
    """(year chunks, one multi-year chunk) for the same run."""
    build(settings, m)
    st = Store(settings, code_version=clean)
    lo, hi = m.d(START), m.d(-1)
    yearly, _ = simulate_store(st, strat, CFG, lo, hi)
    cal = st.sessions()
    own = tuple(d for d in cal if lo <= d <= hi)
    warm = tuple(d for d in cal if d < lo)[-40:]
    big = st._load_chunk(0, lo, hi, own, warm, CFG.dividend_min_factor)
    single, _ = simulate_store(st, strat, CFG, lo, hi, chunks=[big])
    assert len({d.year for d in own}) == 2
    return yearly, single


# --------------------------------------------------------------------------- legacy (§9.1)


def test_legacy_strategy_and_as_panel_give_m1_results(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=11)
    m.types["R03"] = "ETF"  # an excluded type, so exclusion counts are non-trivial
    a = run(settings, m, SmaDip(min_adv_usd=1e6))
    b = run(settings, m, as_panel(SmaDip(min_adv_usd=1e6)))
    v = run(settings, m, VecDip())
    assert len(a.trades) >= 10
    assert results_hash(a) == results_hash(b) == results_hash(v)
    assert_same_trades(a.trades, v.trades, rel=0.0)
    assert a.counters["signals"] == b.counters["signals"] == v.counters["signals"] > 0
    # M1 adapter keeps M1's exclusion counts (ETF rows: the security type is excluded)
    assert a.exclusions["null_type"] == 0 and a.exclusions["not_in_securities"] == 0
    assert isinstance(engine_strategy(SmaDip()), M1PanelAdapter)


def test_m1_adapter_accepts_signals_only_strategy(settings: Settings) -> None:
    m = base_mkt("A", "B")
    strat = Scripted({m.d(40): [sid("B"), sid("A")]}, tp=None, sl=None, max_hold=3)
    st = run(settings, m, strat)
    assert sorted((t.sid, t.entry_session, t.exit_reason) for t in st.trades) == [
        (sid("A"), m.d(41), "time"),
        (sid("B"), m.d(41), "time"),
    ]
    # rank order = the strategy's (score, sid) order: B (score 0) is queued first
    assert [e.sid for e in st.events if e.event == "entry"] == [sid("B"), sid("A")]


# --------------------------------------------------------------------------- panel hook


def test_prepare_once_per_chunk_with_warmup_rows(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=11)
    strat = VecDip()
    st = run(settings, m, strat)
    assert len(strat.calls) == 2  # two calendar-year chunks
    first_signal = [c[3] for c in strat.calls]
    assert first_signal[0] == m.d(START) and first_signal[1] == min(
        d for d in m.sessions if d.year == 2024
    )
    for _n, lo, _hi, fss in strat.calls:
        assert lo < fss  # the chunk frame includes warm-up rows
    assert all(t.signal_session >= m.d(START) for t in st.trades)


def test_warmup_rows_that_signal_are_rejected(settings: Settings) -> None:
    m = base_mkt("A")
    pf = PortfolioSpec(max_positions=5, max_gross=None)
    with pytest.raises(ValueError, match="warmup rows signal"):
        run(settings, m, ScriptPanel({}, pf, signal_in_warmup=True))


def test_chunkwise_equals_single_chunk_with_panel_strategy(settings: Settings) -> None:
    yearly, single = one_chunk(settings, random_mkt(LA_SESS, seed=11), VecDip(top_n=2))
    assert len(yearly.trades) >= 10
    assert any(t.signal_session.year == 2023 < t.entry_session.year for t in yearly.trades)
    assert_same_trades(yearly.trades, single.trades)
    assert_same_equity(yearly.equity, single.equity)
    assert results_hash(yearly) == results_hash(single)


def test_chunkwise_equals_single_chunk_rebalance(settings: Settings) -> None:
    strat = VecDip(rebalance="weekly", top_n=3, hold_rank=5)
    yearly, single = one_chunk(settings, random_mkt(LA_SESS, seed=11), strat)
    assert any(t.exit_reason == "rebalance_out" for t in yearly.trades)
    assert_same_trades(yearly.trades, single.trades)
    assert results_hash(yearly) == results_hash(single)


# --------------------------------------------------------------------------- signal mode


def _entries(st: SimState) -> list[tuple[str, dt.date]]:
    return sorted((t.sid, t.entry_session) for t in st.trades)


def test_signal_mode_top_n_from_e_column(settings: Settings) -> None:
    st = run(settings, random_mkt(LA_SESS, seed=11), VecDip(top_n=1))
    per_day: dict[dt.date, int] = {}
    for t in st.trades:
        per_day[t.signal_session] = per_day.get(t.signal_session, 0) + 1
    assert per_day and max(per_day.values()) == 1


def test_max_new_per_day_and_max_position_cap(settings: Settings) -> None:
    m = base_mkt(*"ABCDE")
    script = {m.d(40): {sid(t): float(k) for k, t in enumerate("EDCBA")}}
    pf = PortfolioSpec(max_positions=10, max_position=0.05, max_new_per_day=2, max_gross=None)
    st = run(settings, m, ScriptPanel(script, pf, sz=SizingSpec("fixed", fraction=0.5)))
    assert _entries(st) == [(sid("D"), m.d(41)), (sid("E"), m.d(41))]
    assert st.counters["signals_dropped_for_new_per_day"] == 3
    for t in st.trades:  # 5 % of 100k at 20.0 (fill a bit above 20) — not 50 %
        assert t.shares_entry * t.entry_open_raw <= 0.05 * CFG.initial_cash + 1e-6
        assert t.shares_entry >= 240


def test_max_gross_drops_entries(settings: Settings) -> None:
    m = base_mkt(*"ABCD")
    script = {m.d(40): {sid(t): float(k) for k, t in enumerate("ABCD")}}
    pf = PortfolioSpec(max_positions=10, max_position=0.10, max_gross=0.25)
    st = run(settings, m, ScriptPanel(script, pf))
    assert _entries(st) == [(sid("A"), m.d(41)), (sid("B"), m.d(41))]
    assert st.counters["gross_limited"] == 2
    assert sorted(e.sid for e in st.events if e.event == "gross_limited") == [sid("C"), sid("D")]


def test_equal_sizing_uses_one_over_max_positions(settings: Settings) -> None:
    m = base_mkt("A")
    pf = PortfolioSpec(max_positions=4, max_position=1.0, max_gross=None)
    st = run(settings, m, ScriptPanel({m.d(40): {sid("A"): 1.0}}, pf, sz=SizingSpec("equal")))
    (t,) = st.trades
    assert 0.24 * CFG.initial_cash < t.shares_entry * t.entry_open_raw <= 0.25 * CFG.initial_cash


# --------------------------------------------------------------------------- T-ENG-5 (P-6)


def test_t_eng_5_hash_tie_break_deterministic_not_sid_sorted(settings: Settings) -> None:
    names = [f"T{k:02d}" for k in range(12)]
    m = base_mkt(*names)
    d = m.d(40)
    script = {d: {sid(t): 0.0 for t in names}}  # all tied: the score is the P-6 hash
    pf = PortfolioSpec(max_positions=3, max_gross=None)
    a = run(settings, m, ScriptPanel(script, pf, hash_rank=True))
    b = run(settings, m, ScriptPanel(script, pf, hash_rank=True))
    want = sorted(sorted(sid(t) for t in names), key=lambda s: hash_score(s, d))[:3]
    assert sorted(s for s, _ in _entries(a)) == sorted(want)
    assert results_hash(a) == results_hash(b)
    assert sorted(want) != sorted(sid(t) for t in names)[:3]  # not alphabetical


# --------------------------------------------------------------------------- T-ENG-1 rebalance


def test_is_rebalance_session_weekly_monthly() -> None:
    assert is_rebalance_session(D(2023, 1, 6), D(2023, 1, 9), "weekly")  # Fri → Mon
    assert not is_rebalance_session(D(2023, 1, 9), D(2023, 1, 10), "weekly")
    assert is_rebalance_session(D(2023, 1, 13), D(2023, 1, 17), "weekly")  # Monday holiday
    assert is_rebalance_session(D(2020, 12, 31), D(2021, 1, 4), "weekly")  # ISO year change
    assert not is_rebalance_session(D(2020, 12, 28), D(2020, 12, 31), "weekly")
    assert not is_rebalance_session(D(2021, 1, 1), D(2021, 1, 4), "monthly")
    assert is_rebalance_session(D(2023, 1, 31), D(2023, 2, 1), "monthly")
    assert is_rebalance_session(D(2023, 3, 31), D(2023, 4, 3), "monthly")
    assert not is_rebalance_session(None, D(2023, 4, 3), "monthly")
    assert is_rebalance_session(None, D(2023, 4, 3), "daily")


def _rebal_sessions(m: Mkt, mode: str) -> list[int]:
    return [i for i in range(START, len(m.sessions))
            if is_rebalance_session(m.d(i - 1), m.d(i), mode)]  # fmt: skip


def test_t_eng_1_weekly_hold_rank_buffer_exits_before_entries(settings: Settings) -> None:
    m = base_mkt(*"ABCDE")
    r1, r2, r3, r4 = _rebal_sessions(m, "weekly")[:4]
    s = {t: sid(t) for t in "ABCDE"}
    script: dict[dt.date, dict[str, float]] = {}
    for i in range(START, len(m.sessions)):
        script[m.d(i)] = {s["E"]: 0.0}  # best-ranked every day: enters only on rebalances
    script[m.d(r1)] = {s["A"]: 1.0, s["B"]: 2.0, s["C"]: 3.0}
    script[m.d(r2)] = {s["D"]: 1.0, s["C"]: 2.0, s["B"]: 3.0}  # A out (no c), B rank 3 stays
    script[m.d(r3)] = {s["D"]: 1.0, s["C"]: 2.0, s["A"]: 3.0, s["B"]: 4.0}  # B rank 4 > 3: out
    pf = PortfolioSpec(max_positions=10, rebalance="weekly", top_n=2, hold_rank=3,
                       max_gross=None)  # fmt: skip
    st = run(settings, m, ScriptPanel(script, pf))
    tr = {(t.sid, t.entry_session): t for t in st.trades}
    # r1: A, B enter; E (a candidate between rebalances) waits for the r4 rebalance
    assert (s["A"], m.d(r1 + 1)) in tr and (s["B"], m.d(r1 + 1)) in tr
    assert min(t.signal_session for t in st.trades if t.sid == s["E"]) == m.d(r4)
    a = tr[(s["A"], m.d(r1 + 1))]
    assert (a.exit_reason, a.exit_signal_session, a.exit_session) == (
        "rebalance_out", m.d(r2), m.d(r2 + 1),
    )  # fmt: skip
    # r2: keep B (rank 3 ≤ hold_rank), fill to top_n=2 with the best unheld: D (not C)
    assert (s["D"], m.d(r2 + 1)) in tr and (s["C"], m.d(r2 + 1)) not in tr
    b = tr[(s["B"], m.d(r1 + 1))]
    assert (b.exit_reason, b.exit_session) == ("rebalance_out", m.d(r3 + 1))
    # r3: D kept (rank 1), B out, best unheld = C (rank 2) enters → 2 positions
    assert (s["C"], m.d(r3 + 1)) in tr
    assert len(st.equity) and st.equity[r3 + 1 - START].n_positions == 2
    # exits fill before entries at the same open
    day = [(e.sid, e.event) for e in st.events if e.session == m.d(r2 + 1)]
    assert day.index((s["A"], "exit")) < day.index((s["D"], "entry"))
    # no entries between rebalances
    assert {t.signal_session for t in st.trades} <= {m.d(r) for r in _rebal_sessions(m, "weekly")}


def test_t_eng_1_monthly_first_session_and_no_entries_between(settings: Settings) -> None:
    m = base_mkt("A", "B")
    script = {m.d(i): {sid("A"): 1.0, sid("B"): 2.0} for i in range(START, len(m.sessions))}
    pf = PortfolioSpec(max_positions=10, rebalance="monthly", top_n=1, max_gross=None)
    ex = ExitSpec(max_hold=3)  # frees the slot mid-month: stays empty until the next rebalance
    st = run(settings, m, ScriptPanel(script, pf, ex=ex))
    firsts = [m.d(i) for i in _rebal_sessions(m, "monthly")]
    assert [d.day for d in firsts] and all(d.day <= 3 for d in firsts)
    assert [t.signal_session for t in st.trades] == firsts
    assert all(t.sid == sid("A") and t.exit_reason in ("time", "end_of_period") for t in st.trades)


# --------------------------------------------------------------------------- unsupported


@pytest.mark.parametrize(
    ("kw", "msg"),
    [
        # Implemented shorts; a short target of 100 % or more is invalid
        ({"pf": PortfolioSpec(direction="short"), "ex": ExitSpec(target_pct=1.0)}, "short target"),
        # Implemented trailing / rule exits / risk sizing; risk without a stop is invalid
        ({"sz": SizingSpec("risk", risk=0.01)}, "needs an exit stop"),
    ],
)
def test_unsupported_features_fail_loudly(settings: Settings, kw: dict, msg: str) -> None:
    m = base_mkt("A")
    pf = kw.pop("pf", PortfolioSpec())
    with pytest.raises(EngineError, match=msg):
        run(settings, m, ScriptPanel({}, pf, **kw))


def test_panel_strategy_satisfies_protocol() -> None:
    assert isinstance(VecDip(), PanelStrategy)
    assert isinstance(ScriptPanel({}, PortfolioSpec()), PanelStrategy)


# --------------------------------------------------------------------------- D-044


def _missed_split_mkt() -> tuple[Mkt, int]:
    """A: 2:1 price drop with doubled volume on session k, no split recorded (D-044)."""
    m = base_mkt("A", "B")
    k = 45
    for i in range(k, len(m.sessions)):
        m.bar("A", i, 10.0, 10.0, 10.0, 10.0, vol=2e6)
    return m, k


def test_d044_trade_held_across_suspect_session_is_marked(settings: Settings) -> None:
    m, k = _missed_split_mkt()
    script = {m.d(40): [sid("A"), sid("B")], m.d(k - 1): [sid("A")], m.d(k + 2): [sid("A")]}
    st = run(settings, m, Scripted(script, tp=None, sl=None, max_hold=8))
    by = {(t.sid, t.entry_session): t for t in st.trades}
    held_across = by[(sid("A"), m.d(41))]
    assert held_across.suspect_corporate_action
    assert not by[(sid("B"), m.d(41))].suspect_corporate_action
    # entered at the open of k itself: entry fill session == d, not held across it
    assert (sid("A"), m.d(k)) not in by
    after = [t for t in st.trades if t.sid == sid("A") and t.entry_session > m.d(k)]
    assert after == [] or not any(t.suspect_corporate_action for t in after)
    ev = [e for e in st.events if e.event == "suspect_corporate_action"]
    assert [(e.session, e.sid) for e in ev] == [(m.d(k), sid("A"))]

    met = compute_metrics(st, CFG)["suspect_corporate_action"]
    assert met["count"] == 1
    assert met["with_suspect"]["n_trades"] == len(st.trades)
    assert met["without_suspect"]["n_trades"] == len(st.trades) - 1
    assert met["without_suspect"]["net_pnl"] == pytest.approx(
        sum(t.net_pnl for t in st.trades if not t.suspect_corporate_action)
    )
    lines = suspect_lines(st.trades)
    assert "suspect trades: 1" in lines[0] and "without suspect trades" in lines[2]


def test_d044_column_in_trades_csv(settings: Settings) -> None:
    from trdl.report.trades import trades_csv_bytes

    m, k = _missed_split_mkt()
    st = run(settings, m, Scripted({m.d(40): [sid("A")]}, tp=None, sl=None, max_hold=8))
    head, row = trades_csv_bytes(st.trades).decode().splitlines()[:2]
    assert head.split(",")[-1] == "suspect_corporate_action" and row.endswith(",true")
