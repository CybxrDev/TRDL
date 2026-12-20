"""Regression tests for data fixes (D-079).

- M-5: a per-share value summed from facts of several filings (quarter-sum TTM EPS) is
  restated fact by fact from each fact's own filing session, then summed (D-073 per fact).
- M-6: `_ref_sid` prefers the row's own sid when it held the CIK at the fact date (share
  classes / overlapping vendor sids), and the D-032 successor map reaches `restate`.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl
import pytest
from test_dsl_fundamentals_m7 import CAL, EMPTY_EVENTS, _write, chunk, ctx, rule, xbrl_rows

from trdl.data.restate import NOTE_UNLINKED
from trdl.dsl.indicators.events import InMemoryEventProvider
from trdl.dsl.strategy import load_rule
from trdl.edgar.provider import EdgarEventProvider
from trdl.edgar.xbrl import per_share_parts, pit_parts, pit_values
from trdl.strategies.panel import PanelContext

D = dt.date
CAL2 = [
    D(2019, 1, 1) + dt.timedelta(days=i)
    for i in range((D(2021, 7, 30) - D(2019, 1, 1)).days + 1)
    if (D(2019, 1, 1) + dt.timedelta(days=i)).weekday() < 5
]
SPLIT2 = D(2021, 3, 1)  # A: 2-for-1
T = D(2021, 6, 1)


def _q(y: int, n: int) -> tuple[dt.date, dt.date]:
    m = 3 * (n - 1) + 1
    s = D(y, m, 1)
    e = (D(y + (m + 3 > 12), (m + 3 - 1) % 12 + 1, 1)) - dt.timedelta(days=1)
    return s, e


# (period, value, filing session): EPS 1.00 per quarter before the split; Q4'20 comes from the
# 10-K (standalone 3-month tag) before the split; Q1'21 = 0.50 after it, whose 10-Q also
# re-reports the Q1'20 comparative split-adjusted (0.50)
FACTS = [
    (_q(2019, 2), 1.0, D(2019, 8, 5)),
    (_q(2019, 3), 1.0, D(2019, 11, 4)),
    (_q(2019, 4), 1.0, D(2020, 2, 14)),
    (_q(2020, 1), 1.0, D(2020, 5, 4)),
    (_q(2020, 2), 1.0, D(2020, 8, 4)),
    (_q(2020, 3), 1.0, D(2020, 11, 4)),
    (_q(2020, 4), 1.0, D(2021, 2, 16)),
    (_q(2021, 1), 0.5, D(2021, 5, 4)),
    (_q(2020, 1), 0.5, D(2021, 5, 4)),
]


def facts(cik: str = "A") -> pl.DataFrame:
    rows = [("eps_diluted", s, e, v, f"a{d:%Y%m%d}", d) for (s, e), v, d in FACTS]
    return (
        pl.DataFrame(
            rows,
            orient="row",
            schema={
                "key": pl.String,
                "start": pl.Date,
                "end": pl.Date,
                "value": pl.Float64,
                "accn": pl.String,
                "available_session": pl.Date,
            },
        )  # fmt: skip
        .with_columns(pl.lit(cik).alias("cik"))
        .sort("cik", "key", "available_session", "accn", "end")
    )


def frame2() -> pl.DataFrame:
    rows = [("A", d, 100.0 if d < SPLIT2 else 50.0) for d in CAL2]
    return pl.DataFrame(
        rows, schema={"sid": pl.String, "session": pl.Date, "close": pl.Float64}, orient="row"
    ).with_columns(
        pl.col("close").alias("open"), pl.col("close").alias("high"),
        pl.col("close").alias("low"), pl.lit(1e6).alias("volume"), pl.lit(1.0).alias("k"),
        pl.col("close").alias("close_tr"), pl.lit(1.0).alias("S"), pl.lit("CS").alias("type"),
        pl.lit(False).alias("identity_uncertain"), pl.lit(False).alias("suspect_ca"),
    )  # fmt: skip


def ctx2(provider: object) -> PanelContext:
    sp = pl.DataFrame({"sid": ["A"], "ex_date": [SPLIT2], "ratio": [2.0]})
    return PanelContext(tuple(CAL2), D(2020, 1, 2), provider, splits=sp)  # type: ignore[arg-type]


def eps_at(provider: object, expr: str, day: dt.date = T) -> float | None:
    strat = load_rule(rule(expr))
    panel = strat.prepare(frame2(), ctx2(provider))
    v = panel.filter(pl.col("session") == day)["score"].item()
    return None if v is None else -v


def mem(with_facts: bool = True) -> InMemoryEventProvider:
    f = facts()
    return InMemoryEventProvider(
        EMPTY_EVENTS, CAL2, xbrl=pit_values(f), xbrl_facts=f if with_facts else None
    )


# ----------------------------------------------------------------------------- M-5


def test_m5_parts_sum_to_values_and_carry_each_filing() -> None:
    f = facts()
    vals, parts = pit_values(f), pit_parts(f)
    ttm = parts.filter((pl.col("basis") == "ttm") & (pl.col("years_ago") == 0))
    last = ttm.filter(pl.col("available_session") <= T).tail(1).row(0, named=True)
    assert last["part_values"] == [0.5, 1.0, 1.0, 1.0]
    assert last["part_sessions"] == [D(2021, 5, 4), D(2021, 2, 16), D(2020, 11, 4),
                                     D(2020, 8, 4)]  # fmt: skip
    # at every row the parts sum to the xbrl_values value (same replay)
    for (basis, ago), g in parts.group_by("basis", "years_ago"):
        v = vals.filter((pl.col("key") == "eps_diluted") & (pl.col("basis") == basis)
                        & (pl.col("years_ago") == ago))  # fmt: skip
        j = g.sort("available_session").join_asof(
            v.sort("available_session"), on="available_session"
        )
        for pv, x in j.select("part_values", "value").iter_rows():
            assert (pv is None) == (x is None)
            if pv is not None:
                assert sum(pv) == pytest.approx(x, rel=1e-12)


def test_m5_per_share_parts_fy_is_one_part() -> None:
    s, e = D(2020, 1, 1), D(2020, 12, 31)
    p = per_share_parts({(s, e): 4.0, _q(2020, 4): 1.0}, {(s, e): D(2021, 2, 1),
                        _q(2020, 4): D(2021, 2, 2)})  # fmt: skip
    assert p[("ttm", 0)] == ((4.0, D(2021, 2, 1)),)
    assert p[("q", 0)] == ((1.0, D(2021, 2, 2)),)


def test_m5_ttm_eps_restated_per_quarter_not_mixed() -> None:
    # review scenario: 3 pre-split quarters + 1 post-split one; was 3.5 (all anchored at the
    # newest filing), correct is 4 × 0.50 = 2.0
    assert eps_at(mem(), "eps()") == pytest.approx(2.0)
    assert eps_at(mem(with_facts=False), "eps()") == pytest.approx(3.5)  # the old anchoring
    # years_ago=1: Q2'19..Q4'19 pre-split (each halved) + the restated Q1'20 comparative
    assert eps_at(mem(), "eps(years_ago=1)") == pytest.approx(2.0)
    assert eps_at(mem(), 'eps(basis="q", years_ago=1)') == pytest.approx(0.5)
    # before the split nothing changes: 4 × 1.00
    assert eps_at(mem(), "eps()", D(2021, 2, 26)) == pytest.approx(4.0)
    # P/E continuous over the split (close halves, eps halves)
    pe0 = eps_at(mem(), "close / eps()", D(2021, 2, 26))
    pe1 = eps_at(mem(), "close / eps()", D(2021, 3, 1))
    assert pe0 == pytest.approx(25.0) and pe1 == pytest.approx(25.0)


def test_m5_part_after_t_never_used() -> None:
    # truncating the facts after T leaves eps at T unchanged (no lookahead through parts)
    cut = facts().filter(pl.col("available_session") <= T)
    p = InMemoryEventProvider(EMPTY_EVENTS, CAL2, xbrl=pit_values(cut), xbrl_facts=cut)
    for expr in ("eps()", "eps(years_ago=1)"):
        assert eps_at(p, expr) == eps_at(mem(), expr)


def _edgar_dir(tmp_path: Path, ciks: pl.DataFrame, f: pl.DataFrame, vals: pl.DataFrame,
               end: dt.date) -> Path:  # fmt: skip
    e = tmp_path / "edgar"
    _write(e / "cik_sid.parquet", ciks.with_columns(pl.lit("CS").alias("type")))
    _write(e / "xbrl_values.parquet", vals)
    _write(e / "xbrl_facts.parquet", f)
    build = {"edgar_xbrl": {"data_end": end.isoformat()}}
    (tmp_path / "_manifest.json").write_text(json.dumps({"build": build}))
    return e


def test_m5_edgar_matches_in_memory(tmp_path: Path) -> None:
    f = facts()
    ciks = pl.DataFrame({"sid": ["A"], "cik": ["A"], "start": [D(2015, 1, 1)], "end": [None]},
                        schema={"sid": pl.String, "cik": pl.String, "start": pl.Date,
                                "end": pl.Date})  # fmt: skip
    p = EdgarEventProvider(_edgar_dir(tmp_path, ciks, f, pit_values(f), CAL2[-1]), CAL2)
    keys = pl.DataFrame(
        {"sid": ["A"] * 4, "session": [D(2019, 6, 3), D(2021, 2, 26), T, D(2021, 7, 1)]}
    )
    for args in ({}, {"years_ago": 1}, {"basis": "q", "years_ago": 1}, {"basis": "fy"}):
        got, want = p.values_dated("eps", args, keys), mem().values_dated("eps", args, keys)
        assert got.equals(want), args
    assert eps_at(p, "eps()") == pytest.approx(2.0)


# ----------------------------------------------------------------------------- M-6


def test_m6_own_share_class_sid_is_ref_sid(tmp_path: Path) -> None:
    # two sids of one CIK over the whole period (GOOGL/GOOG-like); "CIK:X" sorts after "BBGX"
    ciks = pl.DataFrame(
        {"sid": ["BBGX", "CIK:X"], "cik": ["X", "X"], "start": [D(2015, 1, 1)] * 2,
         "end": [None, None]},
        schema={"sid": pl.String, "cik": pl.String, "start": pl.Date, "end": pl.Date},
    )  # fmt: skip
    rows = xbrl_rows().filter(pl.col("cik") == "A").with_columns(pl.lit("X").alias("cik"))
    vals = rows.select("cik", "key", "basis", "years_ago", "available_session", "value",
                       "period_end", pl.lit("x").alias("accn"))  # fmt: skip
    p = EdgarEventProvider(_edgar_dir(tmp_path, ciks, facts("X"), vals, CAL[-1]), CAL)
    keys = pl.DataFrame({"sid": ["BBGX", "CIK:X"], "session": [CAL[5], CAL[5]]})
    assert p.values_dated("shares_outstanding", {}, keys)["ref_sid"].to_list() == [
        "BBGX", "CIK:X"]  # fmt: skip
    strat = load_rule(rule("close * shares_outstanding(adjusted=true)"))
    frame = chunk().filter(pl.col("sid") != "C").with_columns(
        pl.col("sid").replace({"A": "CIK:X", "B": "BBGX"}))  # fmt: skip
    panel = strat.prepare(frame, ctx(provider=p))
    assert panel.filter(pl.col("session") >= CAL[3])["score"].null_count() == 0
    assert strat.data_notes.get(NOTE_UNLINKED, 0) == 0


def test_m6_successor_map_restates_renamed_sid(tmp_path: Path) -> None:
    # R1 held CIK R until 2020-12-31, R2 from 2021-01-01 (rename R1 → R2); R1 split 2-for-1
    # on 2020-06-01, between the year-ago fact (≈ 2020-01-05) and the rename
    ciks = pl.DataFrame(
        {"sid": ["R1", "R2"], "cik": ["R", "R"], "start": [D(2015, 1, 1), D(2021, 1, 1)],
         "end": [D(2020, 12, 31), None]},
        schema={"sid": pl.String, "cik": pl.String, "start": pl.Date, "end": pl.Date},
    )  # fmt: skip
    rows = xbrl_rows().filter(pl.col("cik") == "A").with_columns(pl.lit("R").alias("cik"))
    vals = rows.select("cik", "key", "basis", "years_ago", "available_session", "value",
                       "period_end", pl.lit("x").alias("accn"))  # fmt: skip
    e = _edgar_dir(tmp_path, ciks, facts("R"), vals, CAL[-1])
    frame = chunk().filter(pl.col("sid") == "C").with_columns(pl.lit("R2").alias("sid"))
    sp = pl.DataFrame({"sid": ["R1"], "ex_date": [D(2020, 6, 1)], "ratio": [2.0]})
    src = "close * shares_outstanding(years_ago=1, adjusted=true)"

    def run(succ: dict[str, str] | None) -> tuple[list[float | None], int]:
        strat = load_rule(rule(src))
        c = PanelContext(tuple(CAL), CAL[3], EdgarEventProvider(e, CAL, successors=succ),
                         splits=sp)  # fmt: skip
        panel = strat.prepare(frame, c)
        got = [None if v is None else -v for v in panel["score"].to_list()]
        return got, strat.data_notes.get(NOTE_UNLINKED, 0)

    got, unl = run(None)
    assert all(v is None for v in got) and unl == 37  # no chain R1 → R2: null, counted
    got, unl = run({"R1": "R2"})
    # close 10 × 8e5 year-ago shares × 2 (the R1 split on the chain)
    assert unl == 0 and all(v == pytest.approx(1.6e7) for v in got[3:])


def test_m6_from_settings_loads_successor_map(tmp_path: Path) -> None:
    from trdl.config import load_settings
    from trdl.data.paths import DataPaths

    (tmp_path / "raw").mkdir()
    env = {"TRDL_DATA_DIR": str(tmp_path / "data"), "TRDL_RAW_ROOT": str(tmp_path / "raw")}
    settings = load_settings(env_file=tmp_path / "none.env", environ=env)
    paths = DataPaths.from_settings(settings)
    _write(paths.calendar, pl.DataFrame({"session": CAL}))
    _write(paths.identity("successors"), pl.DataFrame({
        "sid": ["R1", "X1", "X1"], "successor_sid": ["R2", "Y", "Z"],
        "ambiguous": [False, False, False]}))  # fmt: skip
    p = EdgarEventProvider.from_settings(settings)
    assert p.successors == {"R1": "R2"}  # X1: two links, not unambiguous
