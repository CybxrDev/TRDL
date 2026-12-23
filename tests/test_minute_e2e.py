"""T-E2E-M5 (`trdl minutes cache` + `trdl backtest --fill-model minute` +
`trdl compare-fills` on the M1 E2E fixture with synthetic minute files), the §7 comparison
logic (outcome changes, same-bar resolutions, the 'investigate' flag) and the D-059 cache cap.
Synthetic data only."""

from __future__ import annotations

import dataclasses
import datetime as dt
import gzip
import json
from pathlib import Path

import pytest
from synth import SynthMarket
from test_dsl_cli import SMA, _fields, _run
from test_e2e import N_SESSIONS, _market

from trdl.cli import main
from trdl.config import EngineConfig, Settings
from trdl.engine.portfolio import TradeRecord
from trdl.minute.cache import GIB
from trdl.minute.cli import cache_cap_bytes
from trdl.minute.read import minute_relpath
from trdl.minute.sessions import ET
from trdl.report.fill_compare import compare, entry_diff_bps, exit_category, render_md
from trdl.safeguards.runlog import RunLog

FIRST = 45  # first simulated session index (features ready)


def _ns(session: dt.date, k: int) -> int:
    hh, mm = divmod(9 * 60 + 30 + k, 60)
    t = dt.datetime(session.year, session.month, session.day, hh, mm, tzinfo=ET)
    return int(t.timestamp()) * 10**9


def write_minutes(m: SynthMarket, root: Path, lo: int, hi: int) -> list[dt.date]:
    """One minute file per session `lo..hi-1` consistent with the day bars and without
    artificial gaps (each minute opens at the day open): minutes 0–19 flat at the open, the
    high traded inside minute 20, the low inside minute 30, the close from minute 40 on
    (42 regular minutes ≥ `min_minutes`)."""
    days = m.sessions[lo:hi]
    for d in days:
        rows = ["ticker,volume,open,close,high,low,window_start,transactions"]
        for tk, b in m.rows_for(d):
            o = b.open
            bars = {k: (o, o, o, o) for k in range(20)}  # o, c, h, l
            bars[20] = (o, o, b.high, o)
            bars[30] = (o, o, o, b.low)
            bars[40] = (o, b.close, max(o, b.close), min(o, b.close))
            bars[389] = (b.close,) * 4
            for k, (bo, bc, bh, bl) in sorted(bars.items()):
                rows.append(f"{tk},1000,{bo},{bc},{bh},{bl},{_ns(d, k)},3")
        p = root / minute_relpath(d)
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt") as f:
            f.write("\n".join(rows) + "\n")
    return days


@pytest.fixture
def e2e(settings: Settings, raw_root: Path, monkeypatch: pytest.MonkeyPatch) -> SynthMarket:
    m = _market()
    m.write_raw_root(raw_root)
    m.write_api_source(settings.data_dir / "raw_api")
    write_minutes(m, raw_root, FIRST, N_SESSIONS)
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    assert main(["build", "all"]) == 0
    return m


def test_t_e2e_m5_cache_minute_backtest_and_compare_fills(
    e2e: SynthMarket, settings: Settings, capsys: pytest.CaptureFixture
) -> None:
    s = e2e.sessions
    lo, hi = s[FIRST].isoformat(), s[N_SESSIONS - 1].isoformat()
    rc, out, err = _run(capsys, "minutes", "cache", "--from", lo, "--to", lo, "--workers", "1")
    assert rc == 0, err
    rc, out, err = _run(capsys, "minutes", "cache", "--status")
    assert rc == 0 and "sessions=1 " in out, out

    span = ["--start", lo, "--end", hi, "--no-costs"]
    rc, out, err = _run(capsys, "backtest", "sma-dip", *span, "--family", "m1")
    assert rc == 0, err
    daily_dir = Path(_fields(out)["run_dir"])
    rc, out, err = _run(capsys, "backtest", "sma-dip", *span, "--family", "m1",
                        "--fill-model", "minute")  # fmt: skip
    assert rc == 0, err
    minute_dir = Path(_fields(out)["run_dir"])
    # minutes mirror the day bars (open = first 5 minutes): identical trade list
    assert (minute_dir / "trades.csv").read_bytes() == (daily_dir / "trades.csv").read_bytes()
    assert "minute_source" in (minute_dir / "summary.md").read_text()

    rc, out, err = _run(capsys, "compare-fills", str(SMA), *span, "--family", "cmp")
    assert rc == 0, err
    f = _fields(out)
    rep_dir = Path(f["report"])
    assert (rep_dir / "fill_compare.md").is_file()
    rep = json.loads((rep_dir / "fill_compare.json").read_text())
    assert rep["trades"] == {"daily": 4, "minute": 4, "matched": 4, "daily_only": 0,
                             "minute_only": 0}  # fmt: skip
    assert rep["entry_diff_bps_all"]["mean"] == pytest.approx(0.0)
    assert set(rep["entry_diff_bps_by_tier"]) <= {"T1", "T2", "T3", "T4", "T5", "T6"}
    assert rep["outcome_changes"] == {} and rep["investigate"] is False
    assert rep["net_pnl"]["difference"] == pytest.approx(0.0)
    assert rep["timings"]["minute_sessions_read"] >= 1
    assert f["verdict"] == "ok"
    rows = {r.run_id: r for r in RunLog.from_settings(settings).list_runs()}
    d_run, m_run = rows[f["daily_run_id"]], rows[f["minute_run_id"].split()[0]]
    assert (d_run.run_kind, m_run.run_kind) == ("backtest", "variant")
    assert d_run.research_family == m_run.research_family == "cmp"
    assert json.loads(m_run.engine_config_json)["fill_model"]["fill_model"] == "minute"
    assert "fill_model" not in json.loads(d_run.engine_config_json)
    for run in (d_run, m_run):
        assert (settings.data_dir / "runs" / run.run_id / "rule.trdl").is_file()
    assert main(["runs", "verify", "--deep"]) == 0


def test_compare_fills_usage_errors(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    rc, _, err = _run(capsys, "compare-fills", str(SMA))
    assert rc == 2 and "--period" in err
    bad = tmp_path / "bad.trdl"
    bad.write_text("name: x\n\nentry: close < smaa(20) * 0.95\nexit: held >= 5d\n")
    rc, _, err = _run(capsys, "compare-fills", str(bad), "--period", "dev")
    assert rc == 2 and "error" in err


# --------------------------------------------------------------------------- §7 logic

D = dt.date
_BASE = TradeRecord(
    trade_id=1, sid="S_A", ticker_entry="A", ticker_exit="A", signal_session=D(2020, 1, 2),
    signal_close_raw=10.0, signal_sma20_raw_equiv=None, entry_session=D(2020, 1, 3),
    entry_open_raw=10.0, entry_fill=10.0, shares_entry=100, entry_cost_bps=0.0,
    entry_commission=0.0, entry_src="x", stop_level_raw=9.7, target_level_raw=10.6,
    exit_signal_session=None, exit_session=D(2020, 1, 6), exit_reason="stop",
    exit_ref_raw=9.7, exit_fill=9.7, shares_exit=100, exit_cost_bps=0.0,
    exit_commission_and_fees=0.0, exit_src="x", split_ratio_during_hold=1.0,
    dividends_cash=0.0, holding_sessions=2, gross_pnl=-30.0, net_pnl=-30.0,
    net_return_pct=-3.0, identity_uncertain=False,
)  # fmt: skip
CFG = EngineConfig()


def tr(**kw: object) -> TradeRecord:
    return dataclasses.replace(_BASE, **kw)  # type: ignore[arg-type]


def test_entry_diff_sign_long_and_short() -> None:
    assert entry_diff_bps(tr(), tr(entry_fill=10.01)) == pytest.approx(10.0)  # long paid more
    sd, sm = tr(shares_entry=-100), tr(shares_entry=-100, entry_fill=9.99)
    assert entry_diff_bps(sd, sm) == pytest.approx(10.0)  # short received less
    assert exit_category("stop_gap") == "stop" and exit_category("target_gap") == "target"
    assert exit_category("time") == "time"


def test_same_bar_resolution_explains_gain_no_investigate() -> None:
    daily = [tr(), tr(sid="S_B", exit_reason="target", net_pnl=60.0)]
    minute = [tr(exit_reason="target", exit_ref_raw=10.6, net_pnl=60.0),
              tr(sid="S_B", exit_reason="target", net_pnl=60.0)]  # fmt: skip
    rep = compare(daily, minute, {"total_return": 0.0003}, {"total_return": 0.0012}, CFG)
    assert rep["daily_stop_minute_target"] == 1 and rep["daily_target_minute_stop"] == 0
    assert rep["same_bar_resolutions"] == {"count": 1, "pnl_gain": pytest.approx(90.0)}
    assert rep["net_pnl"]["difference"] == pytest.approx(90.0)
    assert rep["investigate"] is False
    assert rep["total_return"]["difference"] == pytest.approx(0.0009)
    assert "verdict: ok" in render_md(rep, {"rule": "x"})


def test_unexplained_improvement_flags_investigate() -> None:
    daily = [tr(), tr(sid="S_B", exit_reason="time", net_pnl=5.0)]
    # S_B: minute entry much better and a bigger time-exit gain -> not a same-bar resolution
    minute = [tr(), tr(sid="S_B", exit_reason="time", entry_fill=9.5, net_pnl=55.0)]
    rep = compare(daily, minute, {}, {"fill_model": {"minute_fallback": {"thin": 2}}}, CFG)
    assert rep["investigate"] is True and rep["minute_fallback"] == {"thin": 2}
    assert rep["entry_diff_bps_all"]["n"] == 2
    assert "**INVESTIGATE**" in render_md(rep, {})
    # minute stop where daily took the target: worse, never flagged
    worse = compare([tr(exit_reason="target", net_pnl=60.0)], [tr()], {}, {}, CFG)
    assert worse["daily_target_minute_stop"] == 1 and worse["investigate"] is False


def test_unmatched_trades_counted_and_in_totals() -> None:
    rep = compare([tr(), tr(sid="S_C")], [tr()], {}, {}, CFG, tier_of=lambda t: "T2")
    assert rep["trades"]["daily_only"] == 1 and rep["trades"]["matched"] == 1
    assert rep["net_pnl"]["difference"] == pytest.approx(30.0)  # missing loser: still counted
    assert rep["investigate"] is True  # an unexplained improvement, whatever its cause
    assert list(rep["entry_diff_bps_by_tier"]) == ["T2"]


def test_d059_cache_cap_low_disk(settings: Settings) -> None:
    six = int(settings.minute_cache_gib * GIB)
    assert cache_cap_bytes(settings, lambda p: 30 * GIB) == six
    assert cache_cap_bytes(settings, lambda p: 24 * GIB) == 4 * GIB
