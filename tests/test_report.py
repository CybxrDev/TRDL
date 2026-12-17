"""T-RPT-1 + trade list / summary rendering. Synthetic raw root only."""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import io
from pathlib import Path

import pytest
from synth import Bar, SynthMarket

from trdl.config import EngineConfig, RawRootWriteError, Settings
from trdl.engine.portfolio import Portfolio, TradeRecord
from trdl.report.summary import cost_totals, render_summary, write_summary
from trdl.report.trades import (
    MD_ROW_LIMIT,
    TRADE_COLUMNS,
    day_src,
    grep_hint,
    hold_events,
    trades_csv_bytes,
    trades_markdown,
    write_trades,
)

SPEC_COLUMNS = [
    "trade_id",
    "sid",
    "ticker_entry",
    "ticker_exit",
    "signal_session",
    "signal_close_raw",
    "signal_sma20_raw_equiv",
    "entry_session",
    "entry_open_raw",
    "entry_fill",
    "shares_entry",
    "entry_cost_bps",
    "entry_commission",
    "entry_src",
    "stop_level_raw",
    "target_level_raw",
    "exit_signal_session",
    "exit_session",
    "exit_reason",
    "exit_ref_raw",
    "exit_fill",
    "shares_exit",
    "exit_cost_bps",
    "exit_commission_and_fees",
    "exit_src",
    "split_ratio_during_hold",
    "dividends_cash",
    "holding_sessions",
    "gross_pnl",
    "net_pnl",
    "net_return_pct",
    "identity_uncertain",
]

MDV, ADV = 50e6, 1e6


def _market() -> SynthMarket:
    """AAA: entry 2020-01-07 at open 20.25, 2:1 split on 01-09, dividend 01-10, time exit at
    open 01-14. BBB (uncertain identity): renamed to BBX on 01-08, stop hit 01-09."""
    m = SynthMarket(dt.date(2020, 1, 6), dt.date(2020, 1, 17))
    s = m.sessions
    m.set_bar("AAA", s[0], Bar(20.0, 20.4, 19.6, 19.75))
    m.set_bar("AAA", s[1], Bar(20.25, 20.6, 20.0, 20.5))
    m.set_bar("AAA", s[2], Bar(20.5, 20.9, 20.3, 20.75))
    for i in range(3, 10):
        m.set_bar("AAA", s[i], Bar(10.5 + i / 8, 11.5, 10.0, 10.75 + i / 8))
    m.set_bar("BBB", s[0], Bar(50.0, 50.5, 49.5, 49.0))
    m.set_bar("BBB", s[1], Bar(50.0, 50.5, 49.5, 50.0))
    m.set_bar("BBX", s[2], Bar(50.0, 50.5, 49.5, 50.0))
    m.set_bar("BBX", s[3], Bar(49.0, 49.5, 47.0, 47.5))
    return m


def _simulate(m: SynthMarket, cfg: EngineConfig) -> Portfolio:
    """Drive Portfolio by hand with prices read from the synthetic market (what the engine
    does), so the report can be checked against the raw files."""
    s = m.sessions
    pf = Portfolio(cfg)
    for sid, tkr, unc in (("FIGI_A", "AAA", False), ("TKR:BBB:2020-01-06", "BBB", True)):
        o = m.bar(tkr, s[1]).open
        pf.open_position(
            sid=sid,
            ticker=tkr,
            signal_session=s[0],
            signal_close_raw=m.bar(tkr, s[0]).close,
            signal_sma20_raw_equiv=21.0,
            entry_session=s[1],
            entry_sidx=1,
            entry_open_raw=o,
            entry_fill=o * 1.001,
            shares=100,
            entry_cost_bps=10.0,
            entry_commission=1.0,
            entry_src=day_src(s[1]),
            stop_loss=0.03,
            take_profit=0.5,
            identity_uncertain=unc,
        )
    pf.mark_bar("TKR:BBB:2020-01-06", s[2], 50.0, day_src(s[2]), ticker="BBX")
    pf.apply_split("FIGI_A", 2.0, s[3])
    pf.apply_dividend("FIGI_A", 0.1, s[4])
    stop = pf.positions["TKR:BBB:2020-01-06"].levels.stop
    assert stop is not None
    pf.close_position(
        "TKR:BBB:2020-01-06",
        exit_session=s[3],
        exit_sidx=3,
        reason="stop",
        exit_ref_raw=stop,
        exit_src=day_src(s[3]),
        mdv20_usd=MDV,
        adv_sh_raw=ADV,
    )
    pf.set_exit_pending("FIGI_A", s[5])
    pf.close_position(
        "FIGI_A",
        exit_session=s[6],
        exit_sidx=6,
        reason="time",
        exit_ref_raw=m.bar("AAA", s[6]).open,
        exit_src=day_src(s[6]),
        mdv20_usd=MDV,
        adv_sh_raw=ADV,
    )
    return pf


def _raw_row(path: Path, ticker: str) -> dict[str, str]:
    """Python equivalent of `zcat < path | grep '^TICKER,'`."""
    text = gzip.decompress(path.read_bytes()).decode()
    rows = [r for r in csv.DictReader(io.StringIO(text)) if r["ticker"] == ticker]
    assert len(rows) == 1
    return rows[0]


@pytest.fixture
def run(settings: Settings, raw_root: Path):
    m = _market()
    m.write_raw_root(raw_root)
    pf = _simulate(m, EngineConfig())
    run_dir = settings.data_dir / "runs" / "r1"
    csv_p, md_p = write_trades(run_dir, pf.trades, settings, pf.events)
    return m, pf, csv_p, md_p


def test_columns_exactly_spec_order():
    # §12 columns first, in spec order; then the D-033 / D-032 / F-3 extras.
    assert list(TRADE_COLUMNS[: len(SPEC_COLUMNS)]) == SPEC_COLUMNS
    assert TRADE_COLUMNS[len(SPEC_COLUMNS) :] == (
        "delist_class",
        "haircut",
        "last_raw_close",
        "last_raw_close_date",
        "split_basis_note",
        "renamed_from",
        "signal_src",
        "suspect_corporate_action",
    )
    assert set(TRADE_COLUMNS) <= {f for f in TradeRecord.__dataclass_fields__}


def test_t_rpt_1_raw_prices_match_csv_and_src_exists(run, raw_root: Path):
    m, pf, csv_p, _ = run
    rows = list(csv.DictReader(io.StringIO(csv_p.read_text())))
    assert list(rows[0].keys()) == list(TRADE_COLUMNS)
    assert len(rows) == 2
    for r in rows:
        entry_path = raw_root / r["entry_src"]
        exit_path = raw_root / r["exit_src"]
        assert entry_path.is_file() and exit_path.is_file()
        raw_in = _raw_row(entry_path, r["ticker_entry"])
        assert float(r["entry_open_raw"]) == float(raw_in["open"])
        raw_out = _raw_row(exit_path, r["ticker_exit"])
        if r["exit_reason"] == "time":
            assert float(r["exit_ref_raw"]) == float(raw_out["open"])
        else:  # stop: level inside the bar's range, open above it
            assert float(raw_out["low"]) <= float(r["exit_ref_raw"]) < float(raw_out["open"])
        sig = _raw_row(raw_root / day_src(dt.date.fromisoformat(r["signal_session"])),
                       r["ticker_entry"])  # fmt: skip
        assert float(r["signal_close_raw"]) == float(sig["close"])
    bbb = rows[0]
    assert (bbb["ticker_entry"], bbb["ticker_exit"], bbb["identity_uncertain"]) == (
        "BBB",
        "BBX",
        "true",
    )
    aaa = rows[1]
    assert aaa["split_ratio_during_hold"] == "2.0"
    assert aaa["exit_signal_session"] == "2020-01-13"
    assert bbb["exit_signal_session"] == ""


def test_csv_is_repr_exact_and_deterministic(run):
    _, pf, csv_p, _ = run
    rows = list(csv.DictReader(io.StringIO(csv_p.read_text())))
    for t, r in zip(pf.trades, rows, strict=True):
        assert float(r["net_pnl"]) == t.net_pnl
        assert float(r["exit_fill"]) == t.exit_fill
    assert trades_csv_bytes(pf.trades) == csv_p.read_bytes()


def test_markdown_table_and_check_sheet(run, raw_root: Path):
    _, pf, _, md_p = run
    md = md_p.read_text()
    header = "| " + " | ".join(SPEC_COLUMNS) + " |"
    assert header in md
    aaa = pf.trades[1]
    assert f"| {aaa.trade_id} | FIGI_A | AAA | AAA | 2020-01-06 | 19.7500 |" in md
    assert f"{aaa.entry_fill:.4f}" in md
    # check card: grep commands with resolved absolute paths, events during hold, warnings
    assert f"zcat < {raw_root}/us_stocks_sip/day_aggs_v1/2020/01/2020-01-07.csv.gz" in md
    assert "| grep '^AAA,'" in md and "| grep '^BBX,'" in md
    assert "2020-01-09 split `AAA`: ratio=2.0" in md
    assert "2020-01-10 dividend `AAA`" in md
    assert "identity_uncertain" in md
    assert "time exit signalled" in md


def test_hold_events_window_excludes_entry_session():
    pf = _simulate(_market(), EngineConfig())
    aaa = pf.trades[1]
    evs = hold_events(aaa, pf.events)
    assert [e.event for e in evs] == ["split", "dividend"]
    # an action on the entry session belongs to nobody (applied before the fill)
    from trdl.engine.portfolio import PortfolioEvent

    extra = PortfolioEvent(aaa.entry_session, aaa.sid, "AAA", "split", "ratio=3.0")
    assert extra not in hold_events(aaa, [*pf.events, extra])


def test_markdown_limit_200_and_empty():
    t = _simulate(_market(), EngineConfig()).trades[0]
    many = [t] * (MD_ROW_LIMIT + 5)
    md = trades_markdown(many)
    assert f"first {MD_ROW_LIMIT} of {MD_ROW_LIMIT + 5}" in md
    assert md.count("\n| 1 | ") == MD_ROW_LIMIT
    assert "No trades." in trades_markdown([])
    assert trades_csv_bytes([]).decode() == ",".join(TRADE_COLUMNS) + "\n"


def test_grep_hint_quotes_and_prefers_existing_root(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b dir"
    src = day_src(dt.date(2021, 3, 4))
    (b / src).parent.mkdir(parents=True)
    (b / src).write_bytes(b"")
    assert grep_hint(src, "X", [a, b]) == f"zcat < '{b / src}' | grep '^X,'"
    assert grep_hint(src, "X", [a]) == f"zcat < {a / src} | grep '^X,'"


def test_summary_sections(run, raw_root: Path):
    _, pf, _, _ = run
    text = render_summary(
        run_id="20200101T000000Z-abcdef12",
        strategy_name="sma_dip",
        period_name="dev",
        start=dt.date(2020, 1, 6),
        end=dt.date(2020, 1, 17),
        hashes={"results_hash": "r" * 64, "data_snapshot_hash": "d" * 64},
        metrics={"n_trades": 2, "total_return": 0.0123456, "events": {"volume_capped": 1}},
        trades=pf.trades,
        events=pf.events,
        exclusions={"null_type": 3, "identity_uncertain": 1},
        warnings=["custom warning"],
        roots=[raw_root],
    )
    for s in (
        "period: `dev` 2020-01-06 → 2020-01-17",
        f"results_hash: `{'r' * 64}`",
        "- total_return: 0.0123",
        "  - volume_capped: 1",
        "| stop | 1 |",
        "| time | 1 |",
        "## Delisting / stale exits",
        "- count: 0",
        "- null_type: 3",
        "1 trade(s) on identity_uncertain sids: ids 1",
        "custom warning",
        "zcat < <raw_root>/<entry_src> | grep '^<ticker_entry>,'",
        f"zcat < {raw_root}/us_stocks_sip/day_aggs_v1/2020/01/2020-01-07.csv.gz | grep '^BBB,'",
    ):
        assert s in text, s
    tot = cost_totals(pf.trades)
    assert tot["total"] == pytest.approx(sum(v for k, v in tot.items() if k != "total"), rel=1e-12)
    assert tot["entry_commission"] == 2.0
    assert tot["exit_spread_slip_impact"] > 0


def test_summary_delist_sensitivity_and_split_mismatch():
    cfg = EngineConfig()
    pf = Portfolio(cfg)
    d = [dt.date(2020, 1, 6) + dt.timedelta(days=i) for i in range(20)]
    pf.open_position(
        sid="S", ticker="DL", signal_session=d[0], signal_close_raw=20.0,
        signal_sma20_raw_equiv=None, entry_session=d[1], entry_sidx=1, entry_open_raw=20.0,
        entry_fill=20.0, shares=10, entry_cost_bps=0.0, entry_commission=0.0,
        entry_src=day_src(d[1]), stop_loss=None, take_profit=None,
    )  # fmt: skip
    pf.mark_bar("S", d[2], 20.0, day_src(d[2]), mdv20_usd=MDV, adv_sh_raw=ADV)
    rec = pf.check_missing("S", d[3], 3, delisted_date=d[3])
    assert rec is not None and rec.exit_reason == "delist_unknown"
    text = render_summary(
        run_id="x", strategy_name="s", period_name="dev", start=d[0], end=d[5],
        hashes={}, metrics={}, trades=pf.trades, events=pf.events,
    )  # fmt: skip
    assert "- count: 1" in text
    assert "unknown-class sensitivity (full loss)" in text
    assert "exited at price 0" not in text
    # tampered split ratio vs events → warning
    import dataclasses

    bad = dataclasses.replace(rec, split_ratio_during_hold=2.0)
    text2 = render_summary(
        run_id="x", strategy_name="s", period_name="dev", start=d[0], end=d[5],
        hashes={}, metrics={}, trades=[bad], events=pf.events,
    )  # fmt: skip
    assert "split_ratio_during_hold disagrees" in text2


def test_writers_refuse_raw_root(settings: Settings, raw_root: Path):
    with pytest.raises(RawRootWriteError):
        write_trades(raw_root / "runs" / "x", [], settings, roots=[raw_root])
    with pytest.raises(RawRootWriteError):
        write_summary(raw_root, "x", settings)
    assert not (raw_root / "runs").exists()
