"""Split-adjusted share counts and `eps()` in the DSL (M7 spec §8, G8), the XBRL concept
concepts on `fundamental` (§10, G11), null event flags (D-069 M-3) and the data notes
(per-chunk counts, cache hits, the SIC assumption line)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from trdl.config import EngineConfig, Settings
from trdl.data.ingest import parquet_bytes
from trdl.data.restate import NOTE_SUSPECT, NOTE_UNLINKED
from trdl.dsl.check import check_source
from trdl.dsl.compile import NOTE_AGO_AMBIGUOUS
from trdl.dsl.indicators.events import InMemoryEventProvider
from trdl.dsl.strategy import load_rule
from trdl.edgar.provider import EdgarEventProvider
from trdl.engine.engine import _data_note_assumptions
from trdl.strategies.panel import PanelContext

D = dt.date
CAL = [D(2021, 1, 4) + dt.timedelta(days=i) for i in range(40)]
SPLIT = CAL[20]  # A: 2-for-1 on CAL[20] (close 10 → 5)
REF = CAL[1]  # fact date of every XBRL value below
AGO = D(2020, 1, 5)  # REF − 1 year: the year-ago fact date (± 20 days)
EMPTY_EVENTS = pl.DataFrame(
    schema={"sid": pl.String, "kind": pl.String, "available_session": pl.Date}
)


def chunk(cal: list[dt.date] = CAL) -> pl.DataFrame:
    rows = [(s, d, 10.0 if (s != "A" or d < SPLIT) else 5.0) for s in ("A", "B", "C") for d in cal]
    return pl.DataFrame(
        rows, schema={"sid": pl.String, "session": pl.Date, "close": pl.Float64}, orient="row"
    ).with_columns(
        pl.col("close").alias("open"), pl.col("close").alias("high"),
        pl.col("close").alias("low"), pl.lit(1e6).alias("volume"), pl.lit(1.0).alias("k"),
        pl.col("close").alias("close_tr"), pl.lit(1.0).alias("S"), pl.lit("CS").alias("type"),
        pl.lit(False).alias("identity_uncertain"), pl.lit(False).alias("suspect_ca"),
    )  # fmt: skip


def xbrl_rows() -> pl.DataFrame:
    """`xbrl_values`-shaped rows (cik = sid), all available from CAL[2]."""
    rows = []
    for s in ("A", "B", "C"):
        rows += [
            (s, "shares_outstanding", "instant", 0, 1e6, REF),
            (s, "shares_outstanding", "instant", 1, 8e5, REF),
            (s, "eps_diluted", "ttm", 0, 2.0, REF),
            (s, "eps_diluted", "q", 1, 0.5, REF),
        ]
        for key in ("gross_profit_full", "buybacks", "rnd", "cost_of_revenue"):
            rows.append((s, key, "ttm", 0, 100.0 + len(key), REF))
    return pl.DataFrame(
        rows, orient="row",
        schema={"cik": pl.String, "key": pl.String, "basis": pl.String, "years_ago": pl.Int8,
                "value": pl.Float64, "period_end": pl.Date},
    ).with_columns(pl.lit(CAL[2]).alias("available_session"))  # fmt: skip


def prov(xbrl: pl.DataFrame | None = None) -> InMemoryEventProvider:
    return InMemoryEventProvider(EMPTY_EVENTS, CAL, xbrl=xbrl_rows() if xbrl is None else xbrl)


def splits(*rows: tuple[str, dt.date, float]) -> pl.DataFrame:
    return pl.DataFrame(
        list(rows), orient="row", schema={"sid": pl.Utf8, "ex_date": pl.Date, "ratio": pl.Float64}
    )


def suspects(*rows: tuple[str, dt.date]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), orient="row", schema={"sid": pl.Utf8, "session": pl.Date})


SPLITS = splits(("A", SPLIT, 2.0))


def ctx(sp: pl.DataFrame = SPLITS, su: pl.DataFrame | None = None, provider: Any = None,
        cal: list[dt.date] = CAL) -> PanelContext:  # fmt: skip
    last = cal[-1]
    return PanelContext(
        tuple(cal), cal[3], provider or prov(), splits=sp.filter(pl.col("ex_date") <= last),
        suspects=None if su is None else su.filter(pl.col("session") <= last),
    )  # fmt: skip


def rule(score: str, extra: str = "") -> str:
    return (
        f"name: m715\nuniverse: price > 0{extra}\nentry: close > 0\n  rank by {score} desc\n"
        "exit: held >= 3d\nsize: 10% of equity\n"
    )


def scores(score: str, c: PanelContext | None = None, frame: pl.DataFrame | None = None):
    """{(sid, session): rank value} (the panel score is −value for `desc`)."""
    strat = load_rule(rule(score))
    panel = strat.prepare(chunk() if frame is None else frame, c or ctx())
    out = {}
    for s, d, v in panel.select("sid", "session", "score").iter_rows():
        out[(s, d)] = None if v is None else -v
    return out


def approx(a: float | None, b: float) -> bool:
    return a is not None and math.isclose(a, b, rel_tol=1e-12)


# ----------------------------------------------------------------------- G8 shares / eps


def test_market_cap_continuous_across_split_only_when_adjusted() -> None:
    adj = scores("close * shares_outstanding(adjusted=true)")
    raw = scores("close * shares_outstanding()")
    before, after = CAL[19], CAL[20]
    assert approx(adj[("A", before)], 10e6) and approx(adj[("A", after)], 10e6)
    assert raw[("A", before)] == 10e6 and raw[("A", after)] == 5e6  # unadjusted form jumps
    assert approx(adj[("B", after)], 10e6)  # no split: unchanged
    assert adj[("A", CAL[3])] == 10e6


def test_eps_halves_after_split_and_pe_is_unchanged() -> None:
    eps = scores("eps()")
    pe = scores("close / eps()")
    assert eps[("A", CAL[19])] == 2.0 and approx(eps[("A", CAL[20])], 1.0)
    assert approx(pe[("A", CAL[19])], 5.0) and approx(pe[("A", CAL[20])], 5.0)
    assert eps[("B", CAL[20])] == 2.0


def test_suspect_in_interval_is_null_and_counted() -> None:
    strat = load_rule(rule("close * shares_outstanding(adjusted=true)"))
    c = ctx(su=suspects(("B", CAL[25])))
    panel = strat.prepare(chunk(), c)
    b = panel.filter(pl.col("sid") == "B", pl.col("session") >= CAL[3]).sort("session")
    assert b.filter(pl.col("session") < CAL[25])["score"].null_count() == 0
    assert b.filter(pl.col("session") >= CAL[25])["score"].null_count() == 15
    assert strat.data_notes == Counter({NOTE_SUSPECT: 15})  # own sessions only


def test_years_ago_adjusted_and_ambiguous_window() -> None:
    sp = splits(("A", SPLIT, 2.0), ("B", AGO + dt.timedelta(days=5), 3.0),
                ("C", AGO - dt.timedelta(days=30), 4.0))  # fmt: skip
    strat = load_rule(rule("close * shares_outstanding(years_ago=1, adjusted=true)"))
    panel = strat.prepare(chunk(), ctx(sp))
    got = {(s, d): None if v is None else -v
           for s, d, v in panel.select("sid", "session", "score").iter_rows()}  # fmt: skip
    assert approx(got[("A", CAL[19])], 10 * 8e5) and approx(got[("A", CAL[20])], 5 * 1.6e6)
    assert got[("B", CAL[10])] is None  # split within ±20 days of the year-ago fact date
    assert approx(got[("C", CAL[10])], 10 * 8e5)  # split before the window: not applied
    assert strat.data_notes == Counter({NOTE_AGO_AMBIGUOUS: 37})
    eps1 = scores('eps("q", years_ago=1)', ctx(sp))
    # D-073: per-share values are anchored at the filing (CAL[2]), not the year-ago fact date,
    # so B's split near AGO is already in the filed units and C's too: neither is applied
    assert approx(eps1[("A", CAL[25])], 0.25)
    assert eps1[("B", CAL[25])] == 0.5 and eps1[("C", CAL[25])] == 0.5


def test_d073_split_between_period_end_and_filing_is_not_applied_twice() -> None:
    """D-073 regression: period end REF, split on CAL[2], filing available on CAL[4] already
    reports post-split EPS (1.0). Anchoring at the period end would halve it again (0.5);
    anchored at the filing it stays 1.0 and a later split still halves it."""
    filed = xbrl_rows().with_columns(
        pl.when(pl.col("key") == "eps_diluted").then(pl.lit(1.0)).otherwise("value")
        .alias("value"),
        pl.lit(CAL[4]).alias("available_session"),
    )  # fmt: skip
    sp = splits(("A", CAL[2], 2.0), ("B", CAL[30], 2.0))
    eps = scores("eps()", ctx(sp, provider=prov(filed)))
    assert eps[("A", CAL[3])] is None  # not filed yet
    assert eps[("A", CAL[4])] == 1.0 and eps[("A", CAL[39])] == 1.0  # no double adjustment
    assert eps[("B", CAL[29])] == 1.0 and approx(eps[("B", CAL[30])], 0.5)  # after filing
    eps1 = scores('eps("q", years_ago=1)', ctx(sp, provider=prov(filed)))
    assert eps1[("A", CAL[10])] == 1.0 and approx(eps1[("B", CAL[30])], 0.5)


def test_new_fundamental_concepts() -> None:
    for key in ("gross_profit_full", "buybacks", "rnd", "cost_of_revenue"):
        got = scores(f'fundamental("{key}")')
        assert got[("A", CAL[5])] == 100.0 + len(key), key
    rep = check_source(rule('fundamental("bogus")'))
    assert not rep.ok and "E302" in [d.code for d in rep.errors]


def test_truncation_invariance_with_split_after_the_cut() -> None:
    """T-LA-M7: values ≤ cut are the same when the data (calendar, splits, suspects, filings)
    stops at the cut; the split and the suspect after the cut are not read early."""
    sp = splits(("A", CAL[30], 2.0), ("B", CAL[12], 2.0))
    su = suspects(("C", CAL[33]))
    cut = 25
    late = xbrl_rows().with_columns(  # a refiling after the cut
        pl.when(pl.col("cik") == "B").then(pl.lit(CAL[28])).otherwise("available_session")
        .alias("available_session"))  # fmt: skip
    for score in ("close * shares_outstanding(adjusted=true)", "close / eps()"):
        full = scores(score, ctx(sp, su, prov(late)))
        cal = CAL[: cut + 1]
        short_prov = InMemoryEventProvider(EMPTY_EVENTS, cal, xbrl=late.filter(
            pl.col("available_session") <= cal[-1]))  # fmt: skip
        part = scores(score, ctx(sp, su, short_prov, cal), chunk(cal))
        assert part and all(part[k] == full[k] for k in part), score


def test_missing_split_table_raises() -> None:
    strat = load_rule(rule("eps()"))
    with pytest.raises(ValueError, match="PanelContext.splits"):
        strat.prepare(chunk(), PanelContext(tuple(CAL), CAL[3], prov()))


# ----------------------------------------------------------------------- hashes / W111


def test_shares_outstanding_hash_and_canonical_text_unchanged() -> None:
    base = load_rule(rule("close * shares_outstanding()"))
    explicit = load_rule(rule("close * shares_outstanding(adjusted=false)"))
    adjusted = load_rule(rule("close * shares_outstanding(adjusted=true)"))
    assert base.rule_body_hash == explicit.rule_body_hash != adjusted.rule_body_hash
    assert "adjusted" not in base.rule_text
    assert "shares_outstanding(adjusted=true)" in adjusted.rule_text


@pytest.mark.parametrize(
    ("expr", "warn"),
    [
        ("close * shares_outstanding()", True),
        ("close * shares_outstanding(years_ago=1)", True),
        ("close * shares_outstanding(adjusted=true)", False),
        ("close * shares_outstanding(years_ago=1, adjusted=true)", False),
        ("shares_outstanding() / shares_outstanding(years_ago=1)", False),
        ("close / eps()", False),
    ],
)
def test_w111_only_on_unadjusted_times_price(expr: str, warn: bool) -> None:
    codes = [d.code for d in check_source(rule(expr)).warnings]
    assert ("W111" in codes) is warn


# ----------------------------------------------------------------------- D-069 M-3 nulls


class _NullAfter:
    """Flags true on every session, unknown (null) from `end` on (after `data_end`)."""

    def __init__(self, end: dt.date) -> None:
        self.end = end

    def flags(self, kind: str, args: Any, keys: pl.DataFrame) -> pl.Series:
        s = keys.get_column("session")
        return pl.select(pl.when(s < self.end).then(pl.lit(True))).to_series().rename(kind)


@pytest.mark.parametrize(
    ("entry", "before", "after"),
    [
        ("not insider_buy(within=5d)", False, None),  # missing ≠ false: unknown, no candidate
        ("insider_buy(within=5d)", True, None),
        ("close > 0 or insider_buy(within=5d)", True, True),  # Kleene: unknown or true = true
        ('close > 0 and not filed("8-K", within=2d)', False, None),
    ],
)
def test_null_event_flags_propagate(entry: str, before: bool, after: bool | None) -> None:
    src = f"name: n\nuniverse: price > 0\nentry: {entry}\nexit: held >= 3d\nsize: 10% of equity\n"
    strat = load_rule(src)
    panel = strat.prepare(chunk(), PanelContext(tuple(CAL), CAL[3], _NullAfter(CAL[30])))
    a = panel.filter(pl.col("sid") == "A")
    assert a.filter(pl.col("session") == CAL[29])["c"].item() is before
    assert a.filter(pl.col("session") == CAL[30])["c"].item() is (after is True)


def test_exit_on_negated_event_does_not_fire_when_unknown() -> None:
    src = ("name: n\nuniverse: price > 0\nentry: close > 0\n"
           "exit: not insider_buy(within=5d) or held >= 30d\nsize: 10% of equity\n")  # fmt: skip
    panel = load_rule(src).prepare(chunk(), PanelContext(tuple(CAL), CAL[3], _NullAfter(CAL[30])))
    assert not panel.filter(pl.col("session") >= CAL[30])["x"].any()


# ----------------------------------------------------------------------- data notes


def test_notes_are_per_chunk_not_accumulated() -> None:
    strat = load_rule(rule("close * shares_outstanding(adjusted=true)"))
    c = ctx(su=suspects(("B", CAL[25])))
    for _ in range(3):  # re-runs on the same chunk replace its counts
        strat.prepare(chunk(), c)
    assert strat.data_notes == Counter({NOTE_SUSPECT: 15})
    assert strat.chunk_notes(c) == {NOTE_SUSPECT: 15}
    c2 = dataclasses.replace(c, first_signal_session=CAL[10])  # another chunk key: added
    strat.record_chunk_notes(c2, {NOTE_SUSPECT: 2})
    assert strat.data_notes[NOTE_SUSPECT] == 17
    strat.reset_data_notes()
    assert strat.data_notes == Counter()


def test_cache_hit_restores_chunk_notes(settings: Settings) -> None:
    from trdl.eval import cache as C

    strat = load_rule(rule("close * shares_outstanding(adjusted=true)"))
    dc = C.DiskCache(settings.data_dir / "cache", settings)
    stats: Counter[str] = Counter()
    knobs = C.FeatureKnobs.of(EngineConfig())
    wrapped = C.cached_panel_strategy(strat, dc, snapshot="s", knobs=knobs, stats=stats)
    c = ctx(su=suspects(("B", CAL[25])))
    p1 = wrapped.prepare(chunk(), c)
    strat.reset_data_notes()
    p2 = wrapped.prepare(chunk(), c)
    assert stats == Counter(panel_miss=1, panel_hit=1) and p1.equals(p2)
    assert strat.data_notes == Counter({NOTE_SUSPECT: 15})
    wrapped.prepare(chunk(), c)  # a second hit does not double the counts
    assert wrapped.data_notes == Counter({NOTE_SUSPECT: 15})


def test_assumption_lines_null_counts_and_sic_basis() -> None:
    strict = load_rule(rule("sic2"))
    yes = load_rule(rule("sic2", "\n  sic_hindsight: yes").replace(
        "universe: price > 0\n  sic", "universe:\n  where: price > 0\n  sic"))  # fmt: skip
    assert yes.plan.rule.universe.sic_hindsight is True
    notes = {"sic_rows_pit": 75, "sic_rows_hindsight": 20, "sic_rows_null": 5, NOTE_SUSPECT: 3}
    (a, b) = _data_note_assumptions(notes, yes)
    assert a == "ASSUMPTION data notes (values set to null, never guessed): restate_suspect_null 3"
    assert b.startswith("ASSUMPTION SIC: 20.0 % of universe rows use hindsight (current) SIC")
    (_, c) = _data_note_assumptions(notes, strict)
    assert "read as null" in c and "use hindsight" not in c
    generic = _data_note_assumptions({NOTE_SUSPECT: 3}, object())
    assert generic == ["ASSUMPTION data notes (values set to null, never guessed): "
                       "restate_suspect_null 3"]  # fmt: skip


# ----------------------------------------------------------------------- EDGAR provider


def _write(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(parquet_bytes(df))


def test_edgar_values_dated_matches_in_memory_and_ref_sid(tmp_path: Path) -> None:
    e = tmp_path / "edgar"
    # A and B as their own CIKs; R2 holds CIK "R" from CAL[0], R1 held it until 2020-12-31
    ciks = pl.DataFrame(
        {"sid": ["A", "B", "R1", "R2"], "cik": ["A", "B", "R", "R"],
         "start": [D(2015, 1, 1), D(2015, 1, 1), D(2015, 1, 1), D(2021, 1, 1)],
         "end": [None, None, D(2020, 12, 31), None]},
        schema={"sid": pl.String, "cik": pl.String, "start": pl.Date, "end": pl.Date},
    ).with_columns(pl.lit("CS").alias("type"))  # fmt: skip
    _write(e / "cik_sid.parquet", ciks)
    build = {"edgar_xbrl": {"data_end": CAL[-1].isoformat()}}  # coverage to the calendar end
    (tmp_path / "_manifest.json").write_text(json.dumps({"build": build}))
    rows = xbrl_rows()
    rows = pl.concat(
        [rows, rows.filter(pl.col("cik") == "A").with_columns(pl.lit("R").alias("cik"))]
    )
    _write(e / "xbrl_values.parquet", rows.select(
        "cik", "key", "basis", "years_ago", "available_session", "value", "period_end",
        pl.lit("x").alias("accn")))  # fmt: skip
    p = EdgarEventProvider(e, CAL)
    keys = pl.DataFrame({"sid": ["A", "B", "R2", "A"], "session": [CAL[5], CAL[5], CAL[5], CAL[1]]})
    mem = prov()
    # eps (per-share, D-079) needs xbrl_facts: compared in test_m5_edgar_matches_in_memory
    for kind, args in (("shares_outstanding", {}),):
        got = p.values_dated(kind, args, keys)
        want = mem.values_dated(kind, args, keys)
        assert got.head(2).equals(want.head(2)), kind
        assert got["value"][3] is None and got["ref_date"][3] is None  # not yet available
    sh = p.values_dated("shares_outstanding", {}, keys)
    assert sh["ref_sid"].to_list() == ["A", "B", "R2", None]  # REF 2021-01-05: R2 holds R
    ago = p.values_dated("shares_outstanding", {"years_ago": 1}, keys)
    assert ago["ref_sid"][2] == "R1" and ago["ref_tol_days"][2] == 20  # 2020: R1 held R
    assert ago["ref_date"][0] == AGO
    # restated through the compiler: R2's year-ago value is unlinked (no successor chain)
    strat = load_rule(rule("close * shares_outstanding(years_ago=1, adjusted=true)"))
    frame = chunk().with_columns(pl.col("sid").replace({"C": "R2"}))
    panel = strat.prepare(frame, ctx(provider=p))
    assert panel.filter(pl.col("sid") == "R2")["score"].null_count() == panel.filter(
        pl.col("sid") == "R2").height  # fmt: skip
    assert strat.data_notes[NOTE_UNLINKED] == 37
    assert p.values("eps", {}, keys).to_list()[:2] == [2.0, 2.0]  # raw, unrestated


# ----------------------------------------------------------------------- D-071 amendments

ROOT = Path(__file__).resolve().parents[1]
AMENDED = ("H02", "H05", "H06", "H07", "H08", "H18", "H19")


def test_d071_amended_texts_table_and_goldens() -> None:
    import re

    golden = json.loads((ROOT / "tests/golden/rule_hashes.json").read_text(encoding="utf-8"))
    doc = (ROOT / "specs/STRATEGY_SEARCH.md").read_text(encoding="utf-8")
    sec7 = doc.split("\n## 7. Amendments", 1)[1]
    table = dict(
        (h, (o, n))
        for h, o, n in re.findall(
            r"^\| (H\d\d) \| `([0-9a-f]{64})` \| `([0-9a-f]{64})` \|$", sec7, flags=re.M
        )
    )
    assert sorted(table) == list(AMENDED) == sorted(golden["amendments"])
    for h in AMENDED:
        orig = load_rule(ROOT / f"tests/golden/search/{h}.trdl")
        new = load_rule(ROOT / f"tests/golden/amended/{h}.trdl")
        assert (orig.rule_body_hash, new.rule_body_hash) == table[h]
        assert golden["amendments"][h]["new_rule_body_hash"] == new.rule_body_hash
        # params / grid unchanged; the only edit is `adjusted=true` on shares_outstanding
        assert new.params == orig.params
        assert new.source_text.replace(", adjusted=true)", ")").replace(
            "(adjusted=true)", "()") == orig.source_text  # fmt: skip
        assert "W111" in [d.code for d in orig.warnings]
        assert "W111" not in [d.code for d in new.warnings], h
