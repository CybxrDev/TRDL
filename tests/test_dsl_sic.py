"""`sic` / `sic2` / `sic3` in the DSL (M7 spec §2.1-§2.3) and D-069 M-6 (hindsight SIC
is opt-in: `universe: sic_hindsight: yes`; by default a row without a point-in-time SIC is
null)."""

from __future__ import annotations

import datetime as dt
from collections import Counter
from pathlib import Path

import polars as pl
import pytest
from test_engine import CFG, START, base_mkt, build, clean, sid

from trdl.config import Settings
from trdl.data.ingest import parquet_bytes
from trdl.dsl.check import check_source
from trdl.dsl.indicators.events import EventDataUnavailable, InMemoryEventProvider
from trdl.dsl.strategy import load_rule
from trdl.edgar.provider import EdgarEventProvider
from trdl.engine.engine import _data_notes, run_backtest
from trdl.strategies.panel import PanelContext

D = dt.date
CAL = [D(2020, 1, 1) + dt.timedelta(days=i) for i in range(40)]
T1, T2, T3 = CAL[10], CAL[20], CAL[30]

# cik C1: 3711 from T1, 3714 from T2 (pit); C2: only a filing at T3 (2834) and today 2836;
# C3: today's SIC only (6022); C4: nothing.
HIST = pl.DataFrame(
    {
        "cik": ["C1", "C1", "C2"],
        "sic": [3711, 3714, 2834],
        "available_session": [T1, T2, T3],
    },
    schema={"cik": pl.String, "sic": pl.Int32, "available_session": pl.Date},
)
NOW = pl.DataFrame({"cik": ["C1", "C2", "C3"], "sic": ["3714", "2836", "6022"]})
CIKS = pl.DataFrame(
    {
        "sid": ["A", "B", "C", "D", "E"],
        "cik": ["C1", "C2", "C3", "C4", "C1"],
        "start": [None, None, None, None, T2],  # E is mapped to C1 only from T2
        "end": [None, None, None, None, None],
    },
    schema={"sid": pl.String, "cik": pl.String, "start": pl.Date, "end": pl.Date},
)


def keys(*rows: tuple[str, dt.date]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema={"sid": pl.String, "session": pl.Date}, orient="row")


def prov(hist: pl.DataFrame | None = HIST, now: pl.DataFrame | None = NOW):
    return InMemoryEventProvider(
        pl.DataFrame(schema={"sid": pl.String, "kind": pl.String, "available_session": pl.Date}),
        CAL, sic_history=hist, sic_now=now, ciks=CIKS,
    )  # fmt: skip


K = keys(
    ("A", CAL[5]), ("A", T1), ("A", CAL[15]), ("A", T2), ("A", CAL[39]),
    ("B", CAL[5]), ("B", T3), ("C", T1), ("D", T1), ("E", T1), ("E", T2), ("Z", T1),
)  # fmt: skip


# ----------------------------------------------------------------------- InMemory provider


def test_in_memory_values_levels_basis_and_nulls() -> None:
    p = prov()
    basis = p.values("sic_basis", {}, K).to_list()
    assert basis == [
        "hindsight", "pit", "pit", "pit", "pit", "hindsight", "pit", "hindsight", None, None,
        "pit", None,
    ]  # fmt: skip
    strict = p.values("sic", {"level": 4}, K).to_list()  # default: hindsight → null
    assert strict == [None, 3711, 3711, 3714, 3714, None, 2834, None, None, None, 3714, None]
    full = p.values("sic", {"level": 4, "hindsight_ok": True}, K).to_list()
    assert full == [3711, 3711, 3711, 3714, 3714, 2834, 2834, 6022, None, None, 3714, None]
    assert p.values("sic", {"level": 3, "hindsight_ok": True}, K).to_list()[:3] == [371] * 3
    assert p.values("sic", {"level": 2}, K).to_list()[1:5] == [37.0] * 4
    assert p.values("sic", {"level": 4}, K).dtype == pl.Float64


def test_in_memory_without_history_is_all_hindsight_and_without_data_raises() -> None:
    p = prov(hist=None)
    assert set(p.values("sic_basis", {}, K).drop_nulls().to_list()) == {"hindsight"}
    assert p.values("sic", {"level": 4}, K).null_count() == K.height
    with pytest.raises(EventDataUnavailable):
        prov(hist=None, now=None).values("sic", {"level": 4}, K)
    with pytest.raises(ValueError, match="level"):
        prov().values("sic", {"level": 5}, K)


def test_in_memory_pit_values_are_truncation_invariant_hindsight_flagged() -> None:
    """T-LA (§2.1): with the history cut at c, `pit` rows ≤ c are unchanged; rows that differ
    are `hindsight` (with `hindsight_ok`) and so flagged; strict values are fully invariant."""
    args = {"level": 4, "hindsight_ok": True}
    full_v = prov().values("sic", args, K)
    full_b = prov().values("sic_basis", {}, K)
    for c in CAL:
        cut = prov(hist=HIST.filter(pl.col("available_session") <= c))
        kk = K.filter(pl.col("session") <= c)
        mask = (K.get_column("session") <= c).to_list()
        fv = [v for v, m in zip(full_v.to_list(), mask, strict=True) if m]
        fb = [b for b, m in zip(full_b.to_list(), mask, strict=True) if m]
        cv = cut.values("sic", args, kk).to_list()
        cb = cut.values("sic_basis", {}, kk).to_list()
        for a, b, basis, cbasis in zip(fv, cv, fb, cb, strict=True):
            if basis == "pit":
                assert cbasis == "pit" and a == b
            elif a != b:
                assert cbasis == "hindsight"
        strict_full = prov().values("sic", {"level": 4}, K).to_list()
        strict_cut = cut.values("sic", {"level": 4}, kk).to_list()
        assert strict_cut == [v for v, m in zip(strict_full, mask, strict=True) if m]


# ----------------------------------------------------------------------- EDGAR provider


def _write(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(parquet_bytes(df))


def test_edgar_provider_matches_in_memory(tmp_path: Path) -> None:
    e = tmp_path / "edgar"
    _write(e / "cik_sid.parquet", CIKS.with_columns(pl.lit("CS").alias("type"),
                                                    pl.col("start").fill_null(CAL[0])))  # fmt: skip
    _write(e / "companies.parquet", NOW)
    p = EdgarEventProvider(e, CAL)
    assert set(p.values("sic_basis", {}, K).drop_nulls().to_list()) == {"hindsight"}
    _write(e / "sic_history.parquet", HIST.with_columns(
        pl.lit("x").alias("adsh"), pl.lit(None, pl.Datetime("us", "America/New_York"))
        .alias("acceptance_et")))  # fmt: skip
    p = EdgarEventProvider(e, CAL)
    mem = prov()
    for args in ({"level": 4}, {"level": 2, "hindsight_ok": True}):
        assert p.values("sic", args, K).to_list() == mem.values("sic", args, K).to_list()
    assert p.values("sic_basis", {}, K).to_list() == mem.values("sic_basis", {}, K).to_list()
    assert p.values("sic", {"level": 4}, K.head(0)).len() == 0
    with pytest.raises(EventDataUnavailable):
        EdgarEventProvider(tmp_path / "none", CAL).values("sic", {"level": 4}, K)


# ----------------------------------------------------------------------- DSL / compiler

RULE = """\
name: sic_rule
universe:
{u}  where: close > 0
entry: close > 0
  rank by sic2 desc
exit: held >= 3d
size: 10% of equity
"""


def chunk() -> pl.DataFrame:
    rows = [(s, d, 10.0) for s in ("A", "B", "C", "D") for d in CAL]
    return pl.DataFrame(
        rows, schema={"sid": pl.String, "session": pl.Date, "close": pl.Float64}, orient="row"
    ).with_columns(
        pl.col("close").alias("open"), pl.col("close").alias("high"),
        pl.col("close").alias("low"), pl.lit(1e6).alias("volume"), pl.lit(1.0).alias("k"),
        pl.lit(1.0).alias("S"), pl.lit("CS").alias("type"),
        pl.lit(False).alias("identity_uncertain"), pl.lit(False).alias("suspect_ca"),
    )  # fmt: skip


@pytest.mark.parametrize(("u", "ok"), [("", False), ("  sic_hindsight: yes\n", True)])
def test_compiled_values_and_hindsight_rows_counted(u: str, ok: bool) -> None:
    strat = load_rule(RULE.format(u=u))
    plan = strat.plan
    ev = [n for n in plan.dag.nodes if n.kind == "event"]
    assert {n.key for n in ev} == {"sic2", "<sic basis>"} and plan.sic_basis_col is not None
    ctx = PanelContext(tuple(CAL), CAL[5], prov())
    panel = strat.prepare(chunk(), ctx)
    a = panel.filter(pl.col("sid") == "A", pl.col("session") == CAL[5])
    b = panel.filter(pl.col("sid") == "B", pl.col("session") == CAL[5])
    assert a["c"].item() is ok and b["c"].item() is ok  # hindsight rows: null score unless ok
    assert panel.filter(pl.col("sid") == "A", pl.col("session") == T2)["score"].item() == -37
    # own sessions CAL[5..39] = 35 per sid; A pit from T1 (idx 10), B pit from T3 (idx 30)
    want = Counter(sic_rows_pit=30 + 10, sic_rows_hindsight=5 + 25 + 35, sic_rows_null=35)
    assert plan.data_notes == want
    assert strat.data_notes is plan.data_notes and _data_notes(strat) == dict(sorted(want.items()))


def test_rules_without_sic_have_no_notes_and_no_basis_node() -> None:
    src = RULE.format(u="").replace("rank by sic2 desc", "rank by close desc")
    strat = load_rule(src)
    assert strat.plan.sic_basis_col is None
    strat.prepare(chunk(), PanelContext(tuple(CAL), CAL[5], prov()))
    assert _data_notes(strat) == {}


def test_sic_in_of_and_canonical_text() -> None:
    src = RULE.format(u="").replace("rank by sic2 desc", 'rank by of("A", sic3) desc')
    strat = load_rule(src)
    assert strat.plan.sic_basis_col is not None
    assert 'of("A", sic3)' in strat.rule_text and "sic_hindsight" not in strat.rule_text
    assert "sic_hindsight: yes" in load_rule(RULE.format(u="  sic_hindsight: yes\n")).rule_text


def test_check_w104_without_edgar_data() -> None:
    src = RULE.format(u="")
    rep = check_source(src)
    assert rep.ok and "W104" in [d.code for d in rep.warnings]
    assert "W104" not in [d.code for d in check_source(src, events_available=True).warnings]
    assert check_source(src.replace("sic2", "sic(4)")).errors  # identifier, not a call
    strat = load_rule(src)
    with pytest.raises(EventDataUnavailable):
        strat.prepare(chunk(), PanelContext(tuple(CAL), CAL[5]))


# ----------------------------------------------------------------------- engine run


def test_run_metrics_carry_sic_data_notes(settings: Settings) -> None:
    m = base_mkt("A", "B")
    build(settings, m)
    ciks = pl.DataFrame({"sid": [sid("A"), sid("B")], "cik": ["C1", "C3"]}).with_columns(
        pl.lit(None, pl.Date).alias("start"), pl.lit(None, pl.Date).alias("end")
    )
    hist = HIST.with_columns(pl.lit(m.sessions[START + 5]).alias("available_session"))
    strat = load_rule(RULE.format(u=""))
    strat.plan.event_provider = InMemoryEventProvider(
        pl.DataFrame(schema={"sid": pl.String, "kind": pl.String, "available_session": pl.Date}),
        m.sessions, sic_history=hist, sic_now=NOW, ciks=ciks,
    )  # fmt: skip
    res = run_backtest(strat, (m.sessions[START], m.sessions[-1]), CFG, settings,
                       code_version=clean)  # fmt: skip
    notes = res.metrics["data_notes"]
    n = len(m.sessions) - START
    assert notes == {"sic_rows_hindsight": 5 + n, "sic_rows_pit": n - 5}
