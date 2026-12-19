"""Engine: `simulate` timeline (§8), `run_backtest` orchestration (§11/§12), metrics.

All data is synthetic, written straight into a tmp `data/parquet` (same tables `trdl build all`
produces), then read through the real `Store`.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import io
import json
import math
import os
import random
import subprocess
import sys
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from synth import business_days

from trdl.config import EngineConfig, Settings
from trdl.data.calendar import CALENDAR_SCHEMA
from trdl.data.identity import (
    ATTRS_SCHEMA,
    SECURITIES_SCHEMA,
    SUCCESSORS_SCHEMA,
    TICKER_MAP_SCHEMA,
)
from trdl.data.ingest import BARS_SCHEMA, parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, update_manifest
from trdl.data.reference import SCHEMAS
from trdl.data.store import Store
from trdl.engine.engine import (
    SimState,
    results_hash,
    run_backtest,
    simulate_store,
)
from trdl.engine.portfolio import TradeRecord
from trdl.hashing import sha256_bytes
from trdl.safeguards.holdout import HoldoutError, HoldoutLock
from trdl.safeguards.runlog import CodeVersion, RunLog
from trdl.strategies.base import ExitParams, Signals, SizingParams, sort_signals
from trdl.strategies.sma_dip import SmaDip

D = dt.date
SHA = "c0ffee"
FAR = D(2030, 1, 1)
CFG = EngineConfig()


def clean() -> CodeVersion:
    return CodeVersion(SHA, False)


# --------------------------------------------------------------------------- synthetic store


@dataclass
class Mkt:
    sessions: list[dt.date]
    bars: dict[str, dict[dt.date, tuple[float, float, float, float, float]]] = field(
        default_factory=dict
    )
    splits: list[tuple[str, dt.date, float, float]] = field(default_factory=list)
    divs: list[tuple[str, dt.date, float, str]] = field(default_factory=list)
    delisted: dict[str, dt.date] = field(default_factory=dict)
    successors: list[tuple[str, str]] = field(default_factory=list)
    types: dict[str, str] = field(default_factory=dict)

    def flat(self, t: str, px: float, lo: int = 0, hi: int | None = None, vol: float = 1e6) -> None:
        for d in self.sessions[lo:hi]:
            self.bars.setdefault(t, {})[d] = (px, px, px, px, vol)

    def bar(self, t: str, i: int, o: float, h: float, lo: float, c: float, vol: float = 1e6):
        self.bars.setdefault(t, {})[self.sessions[i]] = (o, h, lo, c, vol)

    def drop(self, t: str, *idx: int) -> None:
        for i in idx:
            self.bars[t].pop(self.sessions[i], None)

    def d(self, i: int) -> dt.date:
        return self.sessions[i]


def src_of(d: dt.date) -> str:
    return f"us_stocks_sip/day_aggs_v1/{d:%Y/%m/%Y-%m-%d}.csv.gz"


def sid(t: str) -> str:
    return f"S_{t}"


def _write(settings: Settings, path: Path, df: pl.DataFrame, rel: str) -> None:
    data = parquet_bytes(df)
    atomic_write_bytes(path, data, settings)
    update_manifest(DataPaths.from_settings(settings), settings, {rel: sha256_bytes(data)})


def build(settings: Settings, m: Mkt) -> Settings:
    p = DataPaths.from_settings(settings)
    cal = [(d, "f", 1, "h", 1) for d in m.sessions]
    _write(settings, p.calendar, pl.DataFrame(cal, schema=CALENDAR_SCHEMA, orient="row"),
           "calendar.parquet")  # fmt: skip
    rows = [
        (d, t, o, h, lo, c, v, 10, 0, src_of(d))
        for t, bs in m.bars.items()
        for d, (o, h, lo, c, v) in bs.items()
    ]
    bars = pl.DataFrame(rows, schema=BARS_SCHEMA, orient="row").sort("session", "ticker")
    for y in sorted({d.year for d in m.sessions}):
        _write(settings, p.bars_raw_year(y), bars.filter(pl.col("session").dt.year() == y),
               f"bars_raw/year={y}/data.parquet")  # fmt: skip
    tickers = sorted(m.bars)
    tm = [(t, sid(t), m.sessions[0], FAR, "reference", False) for t in tickers]
    _write(settings, p.identity("ticker_map"),
           pl.DataFrame(tm, schema=TICKER_MAP_SCHEMA, orient="row"),
           "identity/ticker_map.parquet")  # fmt: skip
    sp = [
        (f"s{k}", t, d, f, to, to / f, "forward_split", "f", "h", sid(t), "direct")
        for k, (t, d, f, to) in enumerate(m.splits)
    ]
    sp_schema = {**SCHEMAS["splits"], "sid": pl.String(), "map_note": pl.String()}
    _write(settings, p.identity("splits_sid"), pl.DataFrame(sp, schema=sp_schema, orient="row"),
           "identity/splits_sid.parquet")  # fmt: skip
    dv = [
        (f"d{k}", t, d, None, None, None, a, cur, "CD", 4, "f", "h", sid(t), "direct")
        for k, (t, d, a, cur) in enumerate(m.divs)
    ]
    dv_schema = {**SCHEMAS["dividends"], "sid": pl.String(), "map_note": pl.String()}
    _write(settings, p.identity("dividends_sid"),
           pl.DataFrame(dv, schema=dv_schema, orient="row"),
           "identity/dividends_sid.parquet")  # fmt: skip
    at = [
        (sid(t), m.sessions[0], t, t, m.types.get(t, "CS"), "XNAS", None, None, False)
        for t in tickers
    ]
    _write(settings, p.identity("security_attrs"),
           pl.DataFrame(at, schema=ATTRS_SCHEMA, orient="row"),
           "identity/security_attrs.parquet")  # fmt: skip
    secs = [
        (sid(t), "figi", sid(t), None, t, t, t, "CS", min(m.bars[t]), max(m.bars[t]),
         m.delisted.get(t), False, [])
        for t in tickers
    ]  # fmt: skip
    _write(settings, p.identity("securities"),
           pl.DataFrame(secs, schema=SECURITIES_SCHEMA, orient="row"),
           "identity/securities.parquet")  # fmt: skip
    su = [
        (sid(a), sid(b), "cik", max(m.bars[a]), min(m.bars[b]), 1, True, False, 0, False)
        for a, b in m.successors
    ]
    _write(settings, p.identity("successors"),
           pl.DataFrame(su, schema=SUCCESSORS_SCHEMA, orient="row"),
           "identity/successors.parquet")  # fmt: skip
    return settings


class Scripted:
    """Signals exactly the scripted (session → sids) list, in that rank order."""

    name = "scripted"
    version = "1"
    rule_text = "scripted test strategy"
    warmup_sessions = 40

    def __init__(
        self,
        script: Mapping[dt.date, list[str]],
        *,
        tp: float | None = 0.06,
        sl: float | None = 0.03,
        max_hold: int | None = 5,
        frac: float = 0.10,
        max_pos: int = 10,
    ) -> None:
        self.script = dict(script)
        self._ex = ExitParams(tp, sl, max_hold)
        self._sz = SizingParams(frac, max_pos)

    @property
    def params(self) -> dict[str, Any]:
        return {
            "script": {d.isoformat(): s for d, s in sorted(self.script.items())},
            "exit": [self._ex.take_profit, self._ex.stop_loss, self._ex.max_hold_sessions],
            "size": [self._sz.position_fraction, self._sz.max_positions],
        }

    def validate(self, cfg: EngineConfig) -> None:
        pass

    def signals(self, features_t: pl.DataFrame, securities: pl.DataFrame) -> Signals:
        d = features_t["session"][0]
        present = set(features_t["sid"].to_list())
        want = [s for s in self.script.get(d, []) if s in present]
        frame = pl.DataFrame({"sid": want, "score": [float(k) for k in range(len(want))]},
                             schema={"sid": pl.Utf8, "score": pl.Float64})  # fmt: skip
        return Signals(sort_signals(frame), {})

    def exit_params(self) -> ExitParams:
        return self._ex

    def sizing(self) -> SizingParams:
        return self._sz


SESS = business_days(D(2023, 1, 2), D(2023, 4, 28))  # 85 sessions, all in val (no holdout)
START = 30  # features (20 bars) are ready well before the first simulated session


def run(settings: Settings, m: Mkt, strat: Any, cfg: EngineConfig = CFG, lo: int = START,
        hi: int | None = None) -> SimState:  # fmt: skip
    build(settings, m)
    st = Store(settings, code_version=clean)
    end = m.sessions[-1] if hi is None else m.sessions[hi]
    state, _ = simulate_store(st, strat, cfg, m.sessions[lo], end)
    return state


def one(state: SimState) -> TradeRecord:
    assert len(state.trades) == 1, [(t.sid, t.exit_reason) for t in state.trades]
    return state.trades[0]


def events(state: SimState, name: str) -> list:
    return [e for e in state.events if e.event == name]


def base_mkt(*tickers: str, px: float = 20.0) -> Mkt:
    m = Mkt(list(SESS))
    for t in tickers:
        m.flat(t, px)
    return m


# --------------------------------------------------------------------------- fills (§8)


def test_t_fill_1_signal_fills_at_next_open_not_signal_close(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 40, 20.0, 20.0, 20.0, 19.0)  # signal close 19
    m.bar("AAA", 41, 19.5, 19.6, 19.4, 19.5)  # next open 19.5
    t = one(run(settings, m, Scripted({m.d(40): [sid("AAA")]})))
    assert (t.signal_session, t.signal_close_raw) == (m.d(40), 19.0)
    assert (t.entry_session, t.entry_open_raw) == (m.d(41), 19.5)
    assert t.entry_fill > 19.5  # buy costs on top of the open
    assert t.entry_src == src_of(m.d(41)) and t.signal_src == src_of(m.d(40))


def test_t_fill_1_no_bar_next_session_is_unfilled(settings: Settings) -> None:
    m = base_mkt("AAA", "BBB")
    m.drop("AAA", 41)
    st = run(settings, m, Scripted({m.d(40): [sid("AAA")]}))
    assert st.trades == []
    (e,) = events(st, "unfilled_no_bar")
    assert (e.session, e.sid) == (m.d(41), sid("AAA"))


def test_t_fill_4_time_exit_at_open_of_entry_plus_6(settings: Settings) -> None:
    m = base_mkt("AAA")
    t = one(run(settings, m, Scripted({m.d(40): [sid("AAA")]}), hi=60))
    assert t.entry_session == m.d(41)
    assert (t.exit_reason, t.exit_session, t.exit_signal_session) == ("time", m.d(47), m.d(46))
    assert t.holding_sessions == 6


def test_t_fill_4_pending_exit_carried_over_missing_bar(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.drop("AAA", 47)
    m.bar("AAA", 48, 20.5, 20.6, 20.4, 20.5)
    t = one(run(settings, m, Scripted({m.d(40): [sid("AAA")]}), hi=60))
    assert (t.exit_reason, t.exit_session, t.exit_ref_raw) == ("time", m.d(48), 20.5)


def test_gap_through_stop_fills_at_open(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 43, 19.0, 19.8, 18.5, 19.5)  # stop 19.40, open 19.00
    t = one(run(settings, m, Scripted({m.d(40): [sid("AAA")]})))
    assert (t.exit_reason, t.exit_session, t.exit_ref_raw) == ("stop_gap", m.d(43), 19.0)
    assert t.exit_fill < 19.0


def test_same_bar_stop_and_target_takes_stop(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 43, 20.1, 21.5, 19.3, 20.0)
    t = one(run(settings, m, Scripted({m.d(40): [sid("AAA")]})))
    assert t.exit_reason == "stop"
    assert t.exit_ref_raw == pytest.approx(19.4)
    assert t.stop_level_raw == pytest.approx(19.4) and t.target_level_raw == pytest.approx(21.2)


def test_gap_through_target_and_intraday_target(settings: Settings) -> None:
    m = base_mkt("AAA", "BBB")
    m.bar("AAA", 43, 21.5, 22.0, 21.0, 21.8)
    m.bar("BBB", 43, 20.5, 21.3, 20.0, 21.0)
    st = run(settings, m, Scripted({m.d(40): [sid("AAA"), sid("BBB")]}))
    got = {t.sid: (t.exit_reason, t.exit_ref_raw) for t in st.trades}
    assert got[sid("AAA")] == ("target_gap", 21.5)
    assert got[sid("BBB")][0] == "target" and got[sid("BBB")][1] == pytest.approx(21.2)


def test_entry_session_stop_allowed_but_no_gap(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 41, 20.0, 20.2, 19.3, 19.6)
    t = one(run(settings, m, Scripted({m.d(40): [sid("AAA")]})))
    assert (t.exit_reason, t.exit_session, t.holding_sessions) == ("stop", m.d(41), 0)


def test_volume_cap_and_adv_conversion_across_split_on_fill_day(settings: Settings) -> None:
    m = base_mkt("AAA", "BBB")
    m.flat("AAA", 20.0, vol=20_000)  # adv 20k sh → cap 200 sh < 500 wanted
    m.flat("BBB", 20.0, hi=41, vol=20_000)
    m.flat("BBB", 10.0, lo=41, vol=40_000)  # 2:1 split effective on the fill day (s41)
    m.splits.append(("BBB", m.d(41), 1.0, 2.0))
    st = run(settings, m, Scripted({m.d(40): [sid("AAA"), sid("BBB")]}, max_hold=None))
    pos = {t.sid: t for t in st.trades}
    assert pos[sid("AAA")].shares_entry == 200
    # signal-day ADV 20k pre-split shares = 40k post-split shares → cap 400 (not 200)
    assert pos[sid("BBB")].shares_entry == 400
    assert pos[sid("BBB")].split_ratio_during_hold == 1.0  # split was before the entry
    assert len(events(st, "volume_capped")) == 2


def test_t_pf_3_max_positions_rank_order_and_cash_never_negative(settings: Settings) -> None:
    names = [f"T{k:02d}" for k in range(15)]
    m = base_mkt(*names)
    script = {m.d(40): [sid(n) for n in reversed(names)]}  # rank = reversed name order
    st = run(settings, m, Scripted(script, frac=0.2, max_hold=None, sl=None, tp=None))
    assert st.counters["signals_dropped_for_slots"] == 5
    # fills happen in rank order; 10 × 20 % of equity > cash, so only the best ranks fill and
    # the rest are cash_limited / too_small — cash never goes negative
    entered = [e.sid for e in events(st, "entry")]
    ranked = [sid(n) for n in reversed(names)][:10]
    assert 4 <= len(entered) < 10 and entered == ranked[: len(entered)]
    assert events(st, "cash_limited") and events(st, "too_small")
    assert all(r.cash >= 0 for r in st.equity)


# --------------------------------------------------------------------------- corporate actions


def test_split_during_hold_no_fake_stop_then_real_stop(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.flat("AAA", 10.0, lo=43)
    m.bar("AAA", 43, 10.0, 10.1, 9.9, 10.0)  # split day: raw halves, no stop
    m.bar("AAA", 44, 10.0, 10.1, 9.6, 9.9)  # low 9.60 ≤ stop 9.70
    m.splits.append(("AAA", m.d(43), 1.0, 2.0))
    t = one(run(settings, m, Scripted({m.d(40): [sid("AAA")]})))
    assert (t.exit_reason, t.exit_session) == ("stop", m.d(44))
    assert t.exit_ref_raw == pytest.approx(9.70)
    assert t.split_ratio_during_hold == 2.0 and t.shares_exit == 2 * t.shares_entry
    assert t.gross_pnl == pytest.approx(t.shares_exit * 9.70 - t.shares_entry * 20.0)


def test_dividend_credited_once_on_ex_date(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.divs += [
        ("AAA", m.d(43), 0.25, "USD"),
        ("AAA", m.d(43), 0.25, "USD"),  # duplicate row (adjust dedupes)
        ("AAA", m.d(44), 9.99, "EUR"),  # non-USD: never credited (D-029)
    ]
    m.flat("AAA", 19.75, lo=43)
    st = run(settings, m, Scripted({m.d(40): [sid("AAA")]}), hi=60)
    t = one(st)
    assert t.dividends_cash == pytest.approx(0.25 * t.shares_entry)
    assert len(events(st, "dividend")) == 1
    assert st.portfolio.cash - CFG.initial_cash == pytest.approx(t.net_pnl)


# --------------------------------------------------------------------------- delisting


def _delist_mkt(*tickers: str) -> Mkt:
    m = base_mkt()
    for t in tickers:
        m.flat(t, 20.0, hi=46)  # last bar s45
        m.delisted[t] = m.d(46)
    m.flat("LIVE", 20.0)
    return m


def test_delisting_buyout_failure_unknown_and_sensitivity(settings: Settings) -> None:
    m = _delist_mkt("BUY", "FAIL", "UNK")
    p = DataPaths.from_settings(settings)
    p.delisting_classifications.parent.mkdir(parents=True, exist_ok=True)
    p.delisting_classifications.write_text(
        "sid,class,evidence_url,note\nS_BUY,cash_buyout,x,\nS_FAIL,failure,x,\n"
    )
    build(settings, m)
    strat = Scripted({m.d(40): [sid("BUY"), sid("FAIL"), sid("UNK")]}, max_hold=None)
    res = run_backtest(strat, (m.d(START), m.d(-1)), CFG, settings, code_version=clean)
    by = {t.sid: t for t in res.state.trades}
    buy, fail, unk = by["S_BUY"], by["S_FAIL"], by["S_UNK"]
    assert (buy.exit_reason, buy.exit_ref_raw, buy.haircut) == ("delist_cash_buyout", 20.0, 0.0)
    assert (fail.exit_reason, fail.exit_ref_raw, fail.net_pnl) == (
        "delist_failure", 0.0, -(fail.shares_entry * fail.entry_fill + fail.entry_commission)
    )  # fmt: skip
    assert unk.exit_reason == "delist_unknown"
    assert unk.exit_ref_raw == pytest.approx(14.0) and unk.haircut == 0.3
    for t in (buy, fail, unk):
        assert t.exit_session == m.d(46)
        assert (t.last_raw_close, t.last_raw_close_date) == (20.0, m.d(45))
        assert t.exit_src == src_of(m.d(45))
    ds = res.metrics["delist_stale"]
    assert ds["count"] == 3 and ds["unknown_count"] == 1
    assert ds["unknown_net_pnl_full_loss"] == pytest.approx(
        -(unk.shares_entry * unk.entry_fill + unk.entry_commission)
    )
    summary = (res.run_dir / "summary.md").read_text()
    assert "unknown-class sensitivity (full loss)" in summary
    rows = list(csv.DictReader(io.StringIO((res.run_dir / "trades.csv").read_text())))
    assert {r["delist_class"] for r in rows} == {"cash_buyout", "failure", "unknown"}


def test_stale_exit_after_10_missing_sessions_and_split_basis_note(settings: Settings) -> None:
    m = base_mkt("LIVE")
    m.flat("GONE", 20.0, hi=46)  # no reference delisting date
    m.splits.append(("GONE", m.d(48), 1.0, 2.0))  # split applied while not printing
    st = run(settings, m, Scripted({m.d(40): [sid("GONE")]}, max_hold=None))
    t = one(st)
    assert (t.exit_reason, t.exit_session) == ("stale_unknown", m.d(55))  # 10th missing
    assert t.last_raw_close == 20.0 and t.exit_ref_raw == pytest.approx(10.0 * 0.7)
    assert t.split_basis_note and "2.0" in t.split_basis_note


def test_d064_stale_exit_long_before_classified_buyout_stays_unknown(settings: Settings) -> None:
    """D-064: the buyout class applies only within 20 sessions of the classified event."""
    m = base_mkt("LIVE")
    m.flat("GAP", 20.0, hi=43)  # bars s0..s42, then a data gap s43..s52
    m.flat("GAP", 20.0, lo=53, hi=81)  # resumes s53..s80 (last bar), delisted s81
    m.delisted["GAP"] = m.d(81)
    p = DataPaths.from_settings(settings)
    p.delisting_classifications.parent.mkdir(parents=True, exist_ok=True)
    p.delisting_classifications.write_text("sid,class,evidence_url,note\nS_GAP,cash_buyout,x,\n")
    st = run(settings, m, Scripted({m.d(40): [sid("GAP")], m.d(70): [sid("GAP")]}, max_hold=None))
    first, second = sorted(st.trades, key=lambda t: t.entry_session)
    assert (first.exit_reason, first.exit_session) == ("stale_unknown", m.d(52))  # 28 sess early
    assert first.delist_class == "unknown" and first.haircut == 0.3
    assert (second.exit_reason, second.exit_session) == ("delist_cash_buyout", m.d(81))
    assert second.delist_class == "cash_buyout" and second.haircut == 0.0


def test_d064_window_edges() -> None:
    from trdl.engine.delist_window import DelistClasses

    cal = tuple(SESS)
    dc = DelistClasses({"A": "failure"}, {"A": (cal[50],)}, cal)
    assert dc.class_at("A", cal[70]) == "failure"  # exactly 20 sessions
    assert dc.class_at("A", cal[30]) == "failure"
    assert dc.class_at("A", cal[71]) == "unknown" and dc.class_at("A", cal[29]) == "unknown"
    assert dc.class_at("B", cal[50]) == "unknown"
    assert DelistClasses({"A": "failure"}, {}, cal).class_at("A", cal[50]) == "unknown"
    assert DelistClasses.of({"A": "failure"}).class_at("A", cal[0]) == "failure"  # no window


# --------------------------------------------------------------------------- rename (D-032)


@pytest.mark.parametrize("gap", [0, 2])
def test_rename_continuation_not_a_delisting(settings: Settings, gap: int) -> None:
    m = base_mkt()
    m.flat("OLD", 20.0, hi=44)  # last bar s43
    m.flat("NEW", 20.0, lo=44 + gap)
    m.delisted["OLD"] = m.d(44)  # reference says the old ticker died on the rename day
    m.successors.append(("OLD", "NEW"))
    st = run(settings, m, Scripted({m.d(40): [sid("OLD")]}), hi=70)
    t = one(st)
    assert t.exit_reason == "time" and t.sid == sid("NEW") and t.renamed_from == sid("OLD")
    assert (t.ticker_entry, t.ticker_exit) == ("OLD", "NEW")
    (e,) = events(st, "rename_continuation")
    assert e.session == m.d(44 + gap)


def test_rename_without_successor_is_a_delisting(settings: Settings) -> None:
    m = base_mkt()
    m.flat("OLD", 20.0, hi=44)
    m.flat("NEW", 20.0, lo=44)
    m.delisted["OLD"] = m.d(44)
    t = one(run(settings, m, Scripted({m.d(40): [sid("OLD")]}), hi=70))
    assert t.exit_reason == "delist_unknown"


# --------------------------------------------------------------------------- lookahead, chunks


def random_mkt(sessions: list[dt.date], n: int = 12, seed: int = 7) -> Mkt:
    rng = random.Random(seed)
    m = Mkt(list(sessions))
    for k in range(n):
        t = f"R{k:02d}"
        px = rng.uniform(15, 60)
        for d in sessions:
            o = px * math.exp(rng.gauss(0, 0.01))
            c = o * math.exp(rng.gauss(0, 0.03))
            h, lo = max(o, c) * (1 + rng.uniform(0, 0.02)), min(o, c) * (1 - rng.uniform(0, 0.02))
            m.bars.setdefault(t, {})[d] = (o, h, lo, c, rng.uniform(0.6e6, 1.5e6))
            px = c
        if k % 4 == 0:
            m.splits.append((t, sessions[len(sessions) // 2 + k], 1.0, 2.0))
            for d in sessions[len(sessions) // 2 + k :]:
                o, h, lo, c, v = m.bars[t][d]
                m.bars[t][d] = (o / 2, h / 2, lo / 2, c / 2, v * 2)
        if k % 3 == 1:
            d = sessions[len(sessions) // 3 + k]
            m.divs.append((t, d, round(m.bars[t][d][3] * 0.01, 2), "USD"))
    return m


# Floats derived from back-adjusted rolling features (`sma20_tr`, `adv20_sh_sa`) differ in the
# last bits when the adjustment basis or the loaded window differs (Polars sliding-window
# sums; dividends after the cut rescale `close_tr`). Decisions must be identical; floats equal
# to ~1e-12 relative (D-026).
DISCRETE = (
    "trade_id",
    "sid",
    "ticker_entry",
    "ticker_exit",
    "signal_session",
    "entry_session",
    "shares_entry",
    "entry_src",
    "exit_signal_session",
    "exit_session",
    "exit_reason",
    "exit_src",
    "holding_sessions",
    "signal_src",
    "signal_close_raw",
    "entry_open_raw",
    "exit_ref_raw",
    "split_ratio_during_hold",
)


def assert_same_trades(a: list[TradeRecord], b: list[TradeRecord], rel: float = 1e-9) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        for f in dataclasses.fields(x):
            u, v = getattr(x, f.name), getattr(y, f.name)
            if f.name in DISCRETE or not isinstance(u, float):
                assert u == v, (x.trade_id, f.name, u, v)
            else:
                assert v == pytest.approx(u, rel=rel, abs=1e-9), (x.trade_id, f.name, u, v)


def assert_same_equity(a: list, b: list, rel: float = 1e-9) -> None:
    assert [(r.session, r.n_positions) for r in a] == [(r.session, r.n_positions) for r in b]
    for x, y in zip(a, b, strict=True):
        assert y.equity == pytest.approx(x.equity, rel=rel)
        assert y.cash == pytest.approx(x.cash, rel=rel, abs=1e-6)


LA_SESS = business_days(D(2023, 6, 1), D(2024, 6, 28))


def _truncate(m: Mkt, cut: dt.date) -> Mkt:
    return Mkt(
        [d for d in m.sessions if d <= cut],
        {t: {d: b for d, b in bs.items() if d <= cut} for t, bs in m.bars.items()},
        [s for s in m.splits if s[1] <= cut],
        [x for x in m.divs if x[1] <= cut],
    )


def test_t_la_2_truncated_future_gives_identical_prefix(tmp_path: Path, settings: Settings):
    from trdl.config import load_settings

    m = random_mkt(LA_SESS)
    cut_i = 200
    cut = m.d(cut_i)
    for k, t in enumerate(sorted(m.bars)):
        # an absurd spike right after the cut must change nothing before it
        o, h, lo, c, v = m.bars[t][m.d(cut_i + 1)]
        m.bars[t][m.d(cut_i + 1)] = (o * 3, h * 3, lo, c * 3, v)
        if k % 2 == 0:  # corporate actions after the cut rescale the adjusted history
            m.splits.append((t, m.d(cut_i + 3 + k), 1.0, 3.0))
            for d in m.sessions[cut_i + 3 + k :]:
                o, h, lo, c, v = m.bars[t][d]
                m.bars[t][d] = (o / 3, h / 3, lo / 3, c / 3, v * 3)
        else:
            m.divs.append((t, m.d(cut_i + 2 + k), 0.5, "USD"))
    strat = SmaDip(min_adv_usd=1e6)
    full = run(settings, m, strat)
    s2 = load_settings(
        env_file=tmp_path / "empty.env",
        environ={"TRDL_RAW_ROOT": str(settings.raw_root), "TRDL_DATA_DIR": str(tmp_path / "d2")},
    )
    short = run(s2, _truncate(m, cut), strat)
    assert len(short.trades) >= 10, "test needs trades to be meaningful"
    pre_full = [t for t in full.trades if t.exit_session <= cut]
    pre_short = [t for t in short.trades if t.exit_reason != "end_of_period"]
    assert_same_trades(pre_full, pre_short)
    assert_same_equity([r for r in full.equity if r.session <= cut], short.equity)
    # positions open at the cut were the same positions (same entries)
    eop = [(t.sid, t.entry_session, t.shares_entry) for t in short.trades
           if t.exit_reason == "end_of_period"]  # fmt: skip
    later = [(t.sid, t.entry_session, t.shares_entry) for t in full.trades
             if t.exit_session > cut and t.entry_session <= cut]  # fmt: skip
    assert sorted(eop) == sorted(later)


def test_chunk_boundary_year_chunks_equal_one_multi_year_chunk(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=11)
    build(settings, m)
    st = Store(settings, code_version=clean)
    strat = SmaDip(min_adv_usd=1e6)
    lo, hi = m.d(START), m.d(-1)
    yearly, _ = simulate_store(st, strat, CFG, lo, hi)
    cal = st.sessions()
    own = tuple(d for d in cal if lo <= d <= hi)
    warm = tuple(d for d in cal if d < lo)[-40:]
    big = st._load_chunk(0, lo, hi, own, warm, CFG.dividend_min_factor)
    single, _ = simulate_store(st, strat, CFG, lo, hi, chunks=[big])
    assert len({d.year for d in own}) == 2
    assert len(yearly.trades) >= 10
    # state really crosses the boundary: held positions and pending entries signalled in 2023
    assert any(t.entry_session.year == 2023 < t.exit_session.year for t in yearly.trades)
    assert any(t.signal_session.year == 2023 < t.entry_session.year for t in yearly.trades)
    assert_same_trades(yearly.trades, single.trades)
    assert_same_equity(yearly.equity, single.equity)
    assert [(e.session, e.sid, e.event) for e in yearly.events] == [
        (e.session, e.sid, e.event) for e in single.events
    ]
    # accounting invariant: final cash − initial = Σ net_pnl
    assert yearly.portfolio.cash - CFG.initial_cash == pytest.approx(
        sum(t.net_pnl for t in yearly.trades), abs=1e-6
    )


def test_d047_results_hash_same_for_year_chunks_and_one_multi_year_chunk(
    settings: Settings,
) -> None:
    """D-047: `results_hash` rounds floats to 10 significant digits, so the ULP-level float
    differences between chunk layouts do not change it."""
    m = random_mkt(LA_SESS, seed=11)
    build(settings, m)
    st = Store(settings, code_version=clean)
    strat = SmaDip(min_adv_usd=1e6)
    lo, hi = m.d(START), m.d(-1)
    yearly, _ = simulate_store(st, strat, CFG, lo, hi)
    cal = st.sessions()
    own = tuple(d for d in cal if lo <= d <= hi)
    warm = tuple(d for d in cal if d < lo)[-40:]
    big = st._load_chunk(0, lo, hi, own, warm, CFG.dividend_min_factor)
    single, _ = simulate_store(st, strat, CFG, lo, hi, chunks=[big])
    assert len({d.year for d in own}) == 2 and len(yearly.trades) >= 10
    assert results_hash(yearly) == results_hash(single)


# --------------------------------------------------------------------------- determinism


def test_t_det_1_two_runs_identical_results_hash_and_single_thread(settings: Settings) -> None:
    m = random_mkt(LA_SESS[:150], seed=3)
    build(settings, m)
    strat = SmaDip(min_adv_usd=1e6)
    st = Store(settings, code_version=clean)
    a, _ = simulate_store(st, strat, CFG, m.d(START), m.d(-1))
    b, _ = simulate_store(Store(settings, code_version=clean), strat, CFG, m.d(START), m.d(-1))
    assert a.trades and results_hash(a) == results_hash(b)
    code = textwrap.dedent(f"""
        import datetime as dt
        from pathlib import Path
        from trdl.config import EngineConfig, load_settings
        from trdl.data.store import Store
        from trdl.engine.engine import results_hash, simulate_store
        from trdl.safeguards.runlog import CodeVersion
        from trdl.strategies.sma_dip import SmaDip
        s = load_settings(env_file=Path({str(settings.data_dir / "x.env")!r}),
            environ={{"TRDL_RAW_ROOT": {str(settings.raw_root)!r},
                      "TRDL_DATA_DIR": {str(settings.data_dir)!r}}})
        st = Store(s, code_version=lambda: CodeVersion("x", False))
        state, _ = simulate_store(st, SmaDip(min_adv_usd=1e6), EngineConfig(),
            dt.date.fromisoformat({m.d(START).isoformat()!r}),
            dt.date.fromisoformat({m.d(-1).isoformat()!r}))
        print(results_hash(state))
    """)
    (settings.data_dir / "x.env").write_text("")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRDL_", "MASSIVE_"))}
    env["POLARS_MAX_THREADS"] = "1"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True
    )
    assert out.stdout.strip() == results_hash(a)


# --------------------------------------------------------------------------- run_backtest


HO_SESS = business_days(D(2024, 9, 2), D(2025, 2, 28))


def _ho_mkt() -> Mkt:
    m = Mkt(list(HO_SESS))
    m.flat("AAA", 20.0)
    return m


def _ho_strat(m: Mkt) -> Scripted:
    return Scripted({m.d(90): [sid("AAA")], m.d(100): [sid("AAA")]})


def test_t_ho_1_holdout_refused_without_unlock_and_logged(settings: Settings) -> None:
    m = _ho_mkt()
    build(settings, m)
    with pytest.raises(HoldoutError):
        run_backtest(_ho_strat(m), "holdout", CFG, settings, code_version=clean)
    with pytest.raises(HoldoutError):  # a custom range reaching into the holdout too
        run_backtest(_ho_strat(m), (m.d(60), m.d(-1)), CFG, settings, code_version=clean)
    runs = RunLog.from_settings(settings).list_runs()
    assert [r.status for r in runs] == ["refused_holdout", "refused_holdout"]
    assert runs[0].period_name == "holdout" and runs[0].end_date == m.d(-1)  # D-028 latest
    assert not list(DataPaths.from_settings(settings).runs.glob("2*"))  # no run dirs


def test_holdout_with_unlock_one_ok_run_and_d022_checks(settings: Settings) -> None:
    m = _ho_mkt()
    build(settings, m)
    strat = _ho_strat(m)
    log = RunLog.from_settings(settings)
    from trdl.strategies.base import strategy_hash

    HoldoutLock(log, git_sha=lambda: SHA).unlock(strategy_hash(strat, CFG), "final", "scripted")
    with pytest.raises(HoldoutError, match="dirty"):
        run_backtest(strat, "holdout", CFG, settings,
                     code_version=lambda: CodeVersion(SHA, True))  # fmt: skip
    with pytest.raises(HoldoutError, match="differs"):
        run_backtest(strat, "holdout", CFG, settings,
                     code_version=lambda: CodeVersion("other", False))  # fmt: skip
    res = run_backtest(strat, "holdout", CFG, settings, code_version=clean)
    assert res.run.status == "ok" and res.run.run_kind == "holdout"
    assert res.run.holdout_unlock_id is not None and res.run.counts_as_trial is False
    with pytest.raises(HoldoutError, match="already has an ok holdout run"):
        run_backtest(strat, "holdout", CFG, settings, code_version=clean)
    # D-069 (M-1): the unlock admits exactly one strategy run; no other kind (baseline,
    # holdout_baseline) re-runs the unlocked strategy on the holdout
    for kind in ("holdout_baseline", "baseline"):
        with pytest.raises(ValueError, match="not allowed on a holdout period"):
            run_backtest(strat, "holdout", CFG, settings, code_version=clean, run_kind=kind)
    statuses = [(r.status, r.run_kind) for r in log.list_runs()]
    assert statuses == [
        ("refused_holdout", "holdout"),
        ("refused_holdout", "holdout"),
        ("ok", "holdout"),
        ("refused_holdout", "holdout"),
        ("error", "holdout_baseline"),
        ("error", "baseline"),
    ]


def test_run_backtest_outputs_runlog_and_results_hash(settings: Settings) -> None:
    m = base_mkt("AAA")
    build(settings, m)
    strat = Scripted({m.d(40): [sid("AAA")]})
    res = run_backtest(strat, (m.d(START), m.d(-1)), CFG, settings, family="fam",
                       code_version=clean)  # fmt: skip
    d = res.run_dir
    assert d.name == res.run.run_id
    for f in ("trades.csv", "trades.md", "equity.csv", "events.csv", "summary.md"):
        assert (d / f).is_file(), f
    from trdl.safeguards.runlog import results_hash_of

    assert (
        res.run.results_hash
        == res.results_hash
        == results_hash_of((d / "trades.csv").read_bytes(), (d / "equity.csv").read_bytes())
    )
    assert res.run.status == "ok" and res.run.run_kind == "backtest" and res.run.counts_as_trial
    assert res.run.n_trades == 1 and res.run.research_family == "fam"
    assert json.loads(res.run.metrics_json or "{}")["n_trades"] == 1
    assert RunLog.from_settings(settings).verify(deep=True).ok
    res2 = run_backtest(strat, (m.d(START), m.d(-1)), CFG, settings, family="fam",
                        code_version=clean)  # fmt: skip
    assert res2.results_hash == res.results_hash and res2.run.trial_number == 2


def test_run_backtest_error_is_logged(settings: Settings) -> None:
    m = base_mkt("AAA")
    build(settings, m)

    class Bad(Scripted):
        def validate(self, cfg: EngineConfig) -> None:
            raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        run_backtest(Bad({}), (m.d(START), m.d(-1)), CFG, settings, code_version=clean)
    (r,) = RunLog.from_settings(settings).list_runs()
    assert r.status == "error" and "boom" in (r.error or "")
    assert r.start_date == m.d(START)
