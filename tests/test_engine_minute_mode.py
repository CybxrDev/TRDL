"""Engine minute mode (M5 spec §6, §6.3): T-LA-MIN, T-DET-MIN, opening fills,
participation cap, minute stop/target walk (long and short), fallbacks, candidate-day loading,
run-log/summary records, and the real `MinuteSource` on synthetic minute files.

Synthetic data only. The daily-mode regression is the rest of the suite (`minute=None` runs
the unchanged daily code path)."""

from __future__ import annotations

import datetime as dt
import gzip
import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from test_engine import CFG, START, Mkt, Scripted, base_mkt, build, clean, events, one, sid
from test_engine_exits_v2 import Panel, sig
from test_engine_shorts import SPF

from trdl.config import EngineConfig, Settings
from trdl.data.store import Store
from trdl.engine.engine import SimState, results_hash, run_backtest, simulate_store
from trdl.engine.minute_fills import MinuteFillConfig
from trdl.engine.minute_mode import MinuteMode
from trdl.hashing import canonical_json
from trdl.minute.cache import GIB, MinuteCache, MinuteSource
from trdl.minute.read import minute_relpath
from trdl.minute.sessions import ET
from trdl.safeguards.runlog import RunLog
from trdl.strategies.base import strategy_hash
from trdl.strategies.panel import ExitSpec

Bar = tuple[float, float, float, float, float]  # o, h, l, c, v


def mframe(bars: dict[int, Bar]) -> pl.DataFrame:
    idx = sorted(bars)
    return pl.DataFrame(
        {
            "ticker": ["X"] * len(idx),
            "minute_idx": idx,
            "open": [bars[i][0] for i in idx],
            "high": [bars[i][1] for i in idx],
            "low": [bars[i][2] for i in idx],
            "close": [bars[i][3] for i in idx],
            "volume": [bars[i][4] for i in idx],
        },
        schema={"ticker": pl.Utf8, "minute_idx": pl.Int16, "open": pl.Float64,
                "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
                "volume": pl.Float64},
    )  # fmt: skip


def flat(px: float, n: int = 390, vol: float = 1000.0, **over: Bar) -> dict[int, Bar]:
    out: dict[int, Bar] = {i: (px, px, px, px, vol) for i in range(n)}
    for k, v in over.items():
        out[int(k.removeprefix("m"))] = v
    return out


class FakeSource:
    """In-memory `MinuteSource`: `data = {session: {sid: frame}}`; logs every request."""

    def __init__(self, data: dict[dt.date, dict[str, pl.DataFrame]]) -> None:
        self.data = data
        self.read_log: list[tuple[dt.date, str]] = []
        self.requests: list[tuple[dt.date, tuple[str, ...]]] = []

    def for_session(self, session: dt.date, sids: Any, ticker_map: pl.DataFrame) -> dict:
        want = tuple(sids)
        self.requests.append((session, want))
        day = self.data.get(session, {})
        self.read_log.append((session, f"sha-{session.isoformat()}"))
        return {s: day[s] for s in want if s in day}


def run_mode(
    settings: Settings,
    m: Mkt,
    strat: Any,
    data: dict[dt.date, dict[str, pl.DataFrame]] | None,
    cfg: EngineConfig = CFG,
    mcfg: MinuteFillConfig | None = None,
) -> tuple[SimState, MinuteMode | None]:
    """`data=None` ⇒ daily mode; else minute mode with a `FakeSource(data)`."""
    build(settings, m)
    st = Store(settings, code_version=clean)
    mm = None
    if data is not None:
        mm = MinuteMode(FakeSource(data), st.ticker_map(), mcfg or MinuteFillConfig())
    state, _ = simulate_store(st, strat, cfg, m.d(START), m.d(-1), minute=mm)
    return state, mm


A = sid("AAA")


# --------------------------------------------------------------------------- opening fills


def test_entry_uses_worse_of_first_open_and_vwap_k(settings: Settings) -> None:
    m = base_mkt("AAA")
    first = (20.0, 20.4, 20.0, 20.4, 1000.0)  # typical 20.2
    data = {m.d(41): {A: mframe(flat(20.4, m0=first))}}
    st, mm = run_mode(settings, m, Scripted({m.d(40): [A]}, sl=None, tp=None), data)
    t = one(st)
    vwap = (20.2 + 4 * 20.4) / 5
    assert t.entry_session == m.d(41) and t.entry_open_raw == pytest.approx(vwap)
    assert t.entry_fill > t.entry_open_raw  # M1 buy costs on top
    # time exit at the open of d47: no minutes there -> day open, counted fallback
    assert (t.exit_reason, t.exit_ref_raw) == ("time", 20.0)
    fb = events(st, "minute_fallback")
    assert [(e.session, e.detail) for e in fb] == [
        (m.d(47), "reason=no_open_minutes step=open_exit")
    ]
    assert st.counters["minute_fallback_no_open_minutes"] == 1
    # open_ref=first_open / vwap
    for ref, want in (("first_open", 20.0), ("vwap", vwap)):
        s2, _ = run_mode(settings, m, Scripted({m.d(40): [A]}, sl=None, tp=None), data,
                         mcfg=MinuteFillConfig(open_ref=ref))  # type: ignore[arg-type]  # fmt: skip
        assert one(s2).entry_open_raw == pytest.approx(want)


def test_entry_participation_cap_and_late_first_minute(settings: Settings) -> None:
    m = base_mkt("AAA")  # daily: 10 % of 100k at $20 = 500 sh (ADV cap 10k)
    data = {m.d(41): {A: mframe(flat(20.0, vol=200.0))}}  # 5 min x 200 sh -> cap 100
    st, _ = run_mode(settings, m, Scripted({m.d(40): [A]}, sl=None, tp=None), data)
    t = one(st)
    assert t.shares_entry == 100
    assert st.counters["open_participation_capped"] == 1
    assert len(events(st, "open_participation_capped")) == 1
    # no minute in the first K: the first minute <= 10:00 is the window alone
    late = {m.d(41): {A: mframe({12: (20.5, 20.6, 20.4, 20.5, 1e4), 13: (21, 21, 21, 21, 1e4)})}}
    t2 = one(run_mode(settings, m, Scripted({m.d(40): [A]}, sl=None, tp=None), late)[0])
    assert t2.entry_open_raw == pytest.approx(20.5)  # max(20.5, typical 20.5)
    # nothing until 10:00 -> daily open, fallback event
    none = {m.d(41): {A: mframe({31: (25, 25, 25, 25, 1e4)})}}
    s3, _ = run_mode(settings, m, Scripted({m.d(40): [A]}, sl=None, tp=None), none)
    assert one(s3).entry_open_raw == 20.0
    assert events(s3, "minute_fallback")[0].detail == "reason=no_open_minutes step=entry"


# --------------------------------------------------------------------------- minute path


def _walk_mkt() -> Mkt:
    m = base_mkt("AAA")  # entry d41 at 20 -> stop 19.40, target 21.20
    m.bar("AAA", 43, 20.1, 21.5, 19.3, 20.0)  # daily: both touched -> stop first
    return m


def test_minute_walk_target_before_stop_vs_daily_stop(settings: Settings) -> None:
    m = _walk_mkt()
    strat = Scripted({m.d(40): [A]})
    daily = one(run_mode(settings, m, strat, None)[0])
    assert daily.exit_reason == "stop"
    bars = flat(20.1, m100=(20.1, 21.3, 20.1, 21.0, 1e3), m200=(19.5, 19.5, 19.3, 19.4, 1e3))
    data = {m.d(41): {A: mframe(flat(20.0))}, m.d(42): {A: mframe(flat(20.0))},
            m.d(43): {A: mframe(bars)}}  # fmt: skip
    t = one(run_mode(settings, m, strat, data)[0])
    assert (t.exit_reason, t.exit_session) == ("target", m.d(43))
    assert t.exit_ref_raw == pytest.approx(21.2)
    # a touch of T is not enough: high must trade through by one tick
    touch = flat(20.1, m100=(20.1, 21.2, 20.1, 21.0, 1e3), m200=(19.5, 19.5, 19.3, 19.4, 1e3))
    data[m.d(43)] = {A: mframe(touch)}
    t2 = one(run_mode(settings, m, strat, data)[0])
    assert t2.exit_reason == "stop" and t2.exit_ref_raw == pytest.approx(19.4)


def test_minute_stop_pays_extra_half_spread(settings: Settings) -> None:
    m = base_mkt("AAA")
    m.bar("AAA", 43, 20.1, 20.2, 19.3, 20.0)
    strat = Scripted({m.d(40): [A]})
    daily = one(run_mode(settings, m, strat, None)[0])
    data = {m.d(41): {A: mframe(flat(20.0))},
            m.d(43): {A: mframe(flat(20.1, m50=(19.6, 19.6, 19.3, 19.5, 1e3)))}}  # fmt: skip
    st, _ = run_mode(settings, m, strat, data)
    t = one(st)
    assert (t.exit_reason, t.exit_ref_raw) == (daily.exit_reason, daily.exit_ref_raw)
    # mdv20 = $20M -> T3 half-spread 12 bps charged again on the stop
    assert t.exit_cost_bps == pytest.approx(daily.exit_cost_bps + 12.0)
    assert t.exit_fill < daily.exit_fill
    # d42 had no minutes: daily rule decided that bar (missing), counted
    assert st.counters["minute_fallback_missing"] == 1
    # explicit stop_extra_slippage_bps
    st2, _ = run_mode(settings, m, strat, data, mcfg=MinuteFillConfig(stop_extra_slippage_bps=5))
    assert one(st2).exit_cost_bps == pytest.approx(daily.exit_cost_bps + 5.0)


def test_entry_day_walk_skips_opening_window_and_thin_falls_back(settings: Settings) -> None:
    m = base_mkt("AAA")
    # entry day: a dip to 19.0 inside the opening window must not stop the position
    entry = flat(20.0, m2=(20.0, 20.0, 19.0, 20.0, 1000.0))
    data = {m.d(41): {A: mframe(entry)}}
    st, _ = run_mode(settings, m, Scripted({m.d(40): [A]}, tp=None), data)
    t = one(st)
    assert t.exit_reason == "time" and t.entry_open_raw == 20.0  # max(20.0, vwap 19.95)
    # thin (< min_minutes) -> daily rule on the day bar (low 19.3 <= stop)
    m.bar("AAA", 43, 20.0, 20.0, 19.3, 19.5)
    thin = {m.d(41): {A: mframe(flat(20.0))}, m.d(43): {A: mframe(flat(20.0, n=10))}}
    st2, _ = run_mode(settings, m, Scripted({m.d(40): [A]}, tp=None), thin)
    assert one(st2).exit_reason == "stop"
    assert [e.detail for e in events(st2, "minute_fallback") if e.session == m.d(43)] == [
        "reason=thin step=exit_walk"
    ]


def test_short_minute_walk_mirrored(settings: Settings) -> None:
    m = base_mkt("AAA")  # short at 20: stop 20.60, target 18.80
    m.bar("AAA", 43, 20.0, 20.7, 18.7, 20.0)  # daily: both -> stop (adverse side)
    ex = ExitSpec(stop_pct=0.03, target_pct=0.06, max_hold=5)
    strat = Panel(sig(m, 40), ex, pf=SPF)
    daily = one(run_mode(settings, m, strat, None)[0])
    assert daily.exit_reason == "stop" and daily.shares_entry < 0
    walk = flat(20.0, m60=(19.9, 19.9, 18.7, 18.8, 1e3), m90=(20.5, 20.7, 20.5, 20.6, 1e3))
    data = {m.d(41): {A: mframe(flat(20.0))}, m.d(43): {A: mframe(walk)}}
    t = one(run_mode(settings, m, Panel(sig(m, 40), ex, pf=SPF), data)[0])
    assert (t.exit_reason, t.exit_ref_raw) == ("target", pytest.approx(18.8))
    gap = flat(20.0, m10=(20.8, 20.9, 20.7, 20.8, 1e3))  # opens through the stop
    data[m.d(43)] = {A: mframe(gap)}
    t2 = one(run_mode(settings, m, Panel(sig(m, 40), ex, pf=SPF), data)[0])
    assert (t2.exit_reason, t2.exit_ref_raw) == ("stop_gap", 20.8)
    # short entry reference: sell side -> min(first_open, vwap)
    up = {m.d(41): {A: mframe(flat(20.4, m0=(20.0, 20.4, 20.0, 20.4, 1e3)))}}
    t3 = one(run_mode(settings, m, Panel(sig(m, 40), ExitSpec(max_hold=5), pf=SPF), up)[0])
    assert t3.entry_open_raw == 20.0


# --------------------------------------------------------------------------- §6.3


def test_candidate_day_loading_one_call_only_candidates(settings: Settings) -> None:
    m = base_mkt("AAA", "BBB", "CCC")
    strat = Scripted({m.d(40): [A, sid("BBB")], m.d(50): [sid("CCC")]}, sl=None, tp=None)
    st, mm = run_mode(settings, m, strat, {})
    assert mm is not None
    src: FakeSource = mm.source  # type: ignore[assignment]
    sessions = [d for d, _ in src.requests]
    assert sessions == sorted(set(sessions))  # at most one call per session, in time order
    # no stops/targets: minutes only for opening fills (entries d41, d51; time exits d47, d57)
    assert src.requests == [
        (m.d(41), (A, sid("BBB"))),
        (m.d(47), (A, sid("BBB"))),
        (m.d(51), (sid("CCC"),)),
        (m.d(57), (sid("CCC"),)),
    ]
    # with a stop every held session asks for the held sids only
    st2, mm2 = run_mode(settings, m, Scripted({m.d(40): [A]}, tp=None), {})
    req = mm2.source.requests  # type: ignore[union-attr]
    assert [d for d, _ in req] == [m.d(k) for k in range(41, 48)]
    assert all(s == (A,) for _, s in req)


def test_t_la_min_future_minutes_do_not_change_past(settings: Settings) -> None:
    """T-LA-MIN: perturbing minutes of sessions after k leaves every trade exited ≤ k (and
    every equity row ≤ k) unchanged; minutes of d are requested only while processing d."""
    m = base_mkt("AAA", "BBB")
    strat = Scripted({m.d(40): [A], m.d(48): [sid("BBB")]})
    base = {m.d(41): {A: mframe(flat(20.0))},
            m.d(43): {A: mframe(flat(20.1, m100=(20.1, 21.3, 20.1, 21.0, 1e3)))}}  # fmt: skip
    bumped = dict(base)
    bumped[m.d(49)] = {sid("BBB"): mframe(flat(19.0))}
    a, _ = run_mode(settings, m, strat, base)
    b, mm = run_mode(settings, m, strat, bumped)
    k = m.d(48)
    pa = [t for t in a.trades if t.exit_session <= k]
    pb = [t for t in b.trades if t.exit_session <= k]
    assert pa and [(t.sid, t.exit_reason, t.exit_fill) for t in pa] == [
        (t.sid, t.exit_reason, t.exit_fill) for t in pb
    ]
    assert [r for r in a.equity if r.session <= k] == [r for r in b.equity if r.session <= k]
    assert [t for t in b.trades if t.sid == sid("BBB")][0].entry_open_raw == 19.0
    assert all(d > m.d(START - 1) for d, _ in mm.source.requests)  # type: ignore[union-attr]


def test_t_det_min_identical_results_and_source_hash(settings: Settings) -> None:
    m = base_mkt("AAA", "BBB")
    strat = Scripted({m.d(40): [A, sid("BBB")], m.d(44): [A]})
    data = {m.d(41): {A: mframe(flat(20.0, m0=(20.0, 20.3, 19.9, 20.2, 900.0)))},
            m.d(43): {A: mframe(flat(20.1, m100=(20.1, 21.3, 20.1, 21.0, 1e3)))}}  # fmt: skip
    a, ma = run_mode(settings, m, strat, data)
    b, mb = run_mode(settings, m, strat, data)
    assert results_hash(a) == results_hash(b)
    assert ma is not None and mb is not None
    assert ma.source_hash() == mb.source_hash()
    assert ma.describe()["minute_source_hash"] == ma.source_hash()


def test_no_minutes_anywhere_equals_daily_trades(settings: Settings) -> None:
    m = _walk_mkt()
    strat = Scripted({m.d(40): [A]})
    d, _ = run_mode(settings, m, strat, None)
    mm, _ = run_mode(settings, m, strat, {})
    assert [(t.exit_reason, t.entry_fill, t.exit_fill, t.net_pnl) for t in d.trades] == [
        (t.exit_reason, t.entry_fill, t.exit_fill, t.net_pnl) for t in mm.trades
    ]
    assert d.equity == mm.equity
    assert mm.counters["minute_fallback_missing"] == 3  # walks on d41 (entry), d42, d43


# --------------------------------------------------------------------------- run_backtest


def _write_minutes(root: Path, session: dt.date, tk: str, px: float) -> None:
    def ns(hh: int, mm: int) -> int:
        t = dt.datetime(session.year, session.month, session.day, hh, mm, tzinfo=ET)
        return int(t.timestamp()) * 10**9

    rows = ["ticker,volume,open,close,high,low,window_start,transactions"]
    for k in range(390):
        hh, mm = divmod(9 * 60 + 30 + k, 60)
        p = px + 0.3 if k < 5 else px
        rows.append(f"{tk},1000,{p},{p},{p},{p},{ns(hh, mm)},3")
    p = root / minute_relpath(session)
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wt") as f:
        f.write("\n".join(rows) + "\n")


def test_run_backtest_minute_mode_records_and_real_source(
    settings: Settings, raw_root: Path
) -> None:
    m = base_mkt("AAA")
    _write_minutes(raw_root, m.d(41), "AAA", 20.0)
    build(settings, m)
    st = Store(settings, code_version=clean)
    strat = Scripted({m.d(40): [A]}, sl=None, tp=None)
    cache = MinuteCache(settings, free_bytes=lambda p: 500 * GIB)
    mm = MinuteMode(MinuteSource(cache), st.ticker_map())
    log = RunLog.from_settings(settings)
    res = run_backtest(strat, (m.d(START), m.d(-1)), CFG, settings, store=st, runlog=log,
                       code_version=clean, minute=mm)  # fmt: skip
    t = one(res.state)
    assert t.entry_open_raw == pytest.approx(20.3)  # real file: first 5 minutes at 20.30
    ec = json.loads(res.run.engine_config_json)
    fm = ec.pop("fill_model")
    assert ec == json.loads(canonical_json(CFG.to_dict()))
    assert fm["fill_model"] == "minute" and fm["open_ref"] == "worse_of"
    assert fm["minute_source_hash"] == mm.source_hash()
    assert len(mm.source.read_log) == 1  # d47 has no minute file: nothing read
    assert res.run.strategy_hash == strategy_hash(strat, CFG)  # type: ignore[arg-type]
    assert res.metrics["fill_model"]["minute_fallback"] == {"no_open_minutes": 1}
    summary = (res.run_dir / "summary.md").read_text()
    assert "minute_source" in summary and "open_ref=worse_of" in summary
    # daily run: no fill_model anywhere
    res2 = run_backtest(strat, (m.d(START), m.d(-1)), CFG, settings, store=st, runlog=log,
                        code_version=clean)  # fmt: skip
    assert res2.run.engine_config_json == canonical_json(CFG.to_dict())
    assert "fill_model" not in res2.metrics
    assert "minute_source" not in (res2.run_dir / "summary.md").read_text()
