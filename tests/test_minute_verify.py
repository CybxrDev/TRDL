"""Comparison logic on synthetic minutes (no real files)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
from test_minute_read import write_minutes

from trdl.minute.read import read_minute_file
from trdl.minute.verify import (
    compare,
    match_table,
    minute_candidates,
    render_report,
    select_sample,
    volume_table,
)

S = dt.date(2025, 3, 10)  # first EDT session


def bar(tk: str, hh: int, mm: int, o: float, h: float, lo: float, c: float, v: float) -> tuple:
    from test_minute_read import ns

    return (tk, v, o, c, h, lo, ns(S, hh, mm), 1)


def _raw(tmp_path: Path) -> pl.DataFrame:
    rows = [
        # AAA: pre-market spike, regular session, 16:00 auction bar, after-hours drop
        bar("AAA", 4, 0, 9.0, 12.0, 9.0, 9.5, 50),
        bar("AAA", 9, 30, 10.0, 10.5, 9.8, 10.2, 1000),
        bar("AAA", 15, 59, 10.2, 10.6, 10.1, 10.3, 2000),
        bar("AAA", 16, 0, 10.35, 10.4, 10.3, 10.31, 500),
        bar("AAA", 19, 59, 10.0, 10.0, 8.0, 8.5, 10),
        # BBB: regular only, no 16:00 bar
        bar("BBB", 9, 31, 5.0, 5.2, 4.9, 5.1, 300),
        bar("BBB", 15, 0, 5.1, 5.1, 5.0, 5.05, 100),
    ]
    root = tmp_path / "root"
    p = write_minutes(root, S, rows)
    return read_minute_file(p)


def test_candidates(tmp_path: Path) -> None:
    c = minute_candidates(_raw(tmp_path), S).sort("ticker")
    a = c.row(0, named=True)
    assert (a["o_reg"], a["o_first"], a["first_et_minute"]) == (10.0, 9.0, 240)
    assert (a["c_reg"], a["c_1600"], a["o_1600"], a["c_ext"]) == (10.3, 10.31, 10.35, 8.5)
    assert (a["h_reg"], a["l_reg"], a["h_all"], a["l_all"]) == (10.6, 9.8, 12.0, 8.0)
    assert (a["h_reg16"], a["l_reg16"]) == (10.6, 9.8)
    assert (a["v_reg"], a["v_all"], a["n_reg"], a["n_pre"]) == (3000, 3560, 2, 1)
    b = c.row(1, named=True)
    assert b["c_1600"] is None and b["o_1600"] is None and b["n_pre"] == 0


def _day() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC"],
            "open": [10.0, 5.0, 1.0],
            "high": [10.6, 5.2, 1.0],
            "low": [9.8, 4.9, 1.0],
            "close": [10.35, 5.05, 1.0],
            "volume": [3600.0, 400.0, 10.0],
            "tier": ["liquid", "liquid", "random"],
        }
    )


def test_compare_flags_and_tables(tmp_path: Path) -> None:
    cmp = compare(_day(), minute_candidates(_raw(tmp_path), S)).sort("ticker")
    a, b, c = cmp.rows(named=True)
    assert a["m_open_a_first_regular"] and not a["m_open_b_first_of_file"]
    assert a["pre_differs"] and not b["pre_differs"]
    assert a["m_high_a_regular"] and not a["m_high_b_all_0400_1959"]
    assert a["m_close_d_1600_open_else_last_regular"] and not a["m_close_a_last_regular"]
    assert b["m_close_d_1600_open_else_last_regular"]  # falls back to last regular close
    assert abs(a["d_open_b_first_of_file"] - 1000.0) < 1e-9  # 9.0 vs 10.0 = 1000 bps
    assert a["vr_reg"] == 1.2 and abs(a["vr_all"] - 3600 / 3560) < 1e-12
    # CCC has no minutes: no candidate matches, open counted as "neither"
    assert not c["m_open_a_first_regular"] and c["m_open_c_neither"]
    t = match_table(cmp, "tier")
    r = t.filter(
        (pl.col("tier") == "liquid")
        & (pl.col("field") == "open")
        & (pl.col("candidate") == "a_first_regular")
    )
    assert r["match_rate"].item() == 1.0 and r["n"].item() == 2
    assert volume_table(cmp, "tier").height == 1  # CCC (no minutes) excluded


def test_tolerance_relative_and_absolute(tmp_path: Path) -> None:
    day = _day().with_columns(pl.Series("open", [10.00005, 5.0002, 1.0]))
    cmp = compare(day, minute_candidates(_raw(tmp_path), S)).sort("ticker")
    assert cmp["m_open_a_first_regular"].to_list() == [True, False, False]


def test_select_sample_deterministic() -> None:
    n = 50
    day = pl.DataFrame(
        {
            "ticker": [f"T{i:02d}" for i in range(n)],
            "close": [float(i + 1) for i in range(n)],
            "volume": [100.0] * n,
        }
    )
    a = select_sample(day, 5, 10, seed=7)
    b = select_sample(day.reverse(), 5, 10, seed=7)
    assert a.equals(b)
    assert a.filter(pl.col("tier") == "liquid")["ticker"].to_list() == [
        "T49",
        "T48",
        "T47",
        "T46",
        "T45",
    ]
    assert a.filter(pl.col("tier") == "random").height == 10
    assert not select_sample(day, 5, 10, seed=8).equals(a)


def test_render_report_smoke(tmp_path: Path) -> None:
    cmp = compare(_day(), minute_candidates(_raw(tmp_path), S)).with_columns(
        pl.lit(S).alias("session"),
        pl.lit(2025).alias("year"),
        pl.lit("full").alias("day_kind"),
        pl.lit("EDT").alias("dst"),
    )
    md = render_report(cmp, [{"session": S.isoformat(), "n": 3}], seed=1)
    assert "Proposed P-M5-1" in md and "pre-market" in md
