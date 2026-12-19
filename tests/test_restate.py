"""Split restatement core (spec M7 §8.1/§8.2) and the engine's `PanelContext.splits` /
`.suspects` / `data_notes` plumbing."""

from __future__ import annotations

import datetime as dt
from collections import Counter

import polars as pl
import pytest
from test_engine import CFG, LA_SESS, START, Mkt, base_mkt, build, clean, random_mkt, sid
from test_engine_panel import VecDip, run

from trdl.config import Settings
from trdl.data.restate import NOTE_SUSPECT, NOTE_UNLINKED, restate
from trdl.data.store import Store
from trdl.engine.engine import results_hash, run_backtest
from trdl.strategies.panel import SPLITS_SCHEMA, SUSPECTS_SCHEMA, PanelContext

D = dt.date


def vals(*rows: tuple) -> pl.DataFrame:
    """rows: (sid, session, ref_date, value[, ref_sid])."""
    cols = ["sid", "session", "ref_date", "value", "ref_sid"]
    data = [dict(zip(cols, r, strict=False)) for r in rows]
    return pl.DataFrame(
        data,
        schema={"sid": pl.Utf8, "session": pl.Date, "ref_date": pl.Date, "value": pl.Float64,
                "ref_sid": pl.Utf8},
        orient="row",
    ).with_columns(pl.coalesce("ref_sid", "sid").alias("ref_sid"))  # fmt: skip


def splits(*rows: tuple[str, dt.date, float]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=SPLITS_SCHEMA, orient="row")


def sus(*rows: tuple[str, dt.date]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=SUSPECTS_SCHEMA, orient="row")


REF, MID, T, LATER = D(2020, 3, 31), D(2020, 6, 15), D(2020, 9, 1), D(2020, 12, 1)


# --------------------------------------------------------------------------- restate


def test_split_between_ref_and_t_doubles_shares_and_halves_eps() -> None:
    v = vals(("A", T, REF, 100.0))
    sp = splits(("A", MID, 2.0))
    assert restate(v, sp, None, mode="mul").to_list() == [200.0]
    assert restate(v, sp, None, mode="div").to_list() == [50.0]


def test_split_boundaries_after_t_on_t_on_ref() -> None:
    v = vals(("A", T, REF, 100.0))
    assert restate(v, splits(("A", LATER, 2.0)), None).to_list() == [100.0]  # after t
    assert restate(v, splits(("A", T, 2.0)), None).to_list() == [200.0]  # ex-date == t
    assert restate(v, splits(("A", REF, 2.0)), None).to_list() == [100.0]  # ex-date == ref
    assert restate(v, splits(("B", MID, 2.0)), None).to_list() == [100.0]  # other sid


def test_reverse_split_stock_dividend_and_multiple() -> None:
    v = vals(("A", T, REF, 100.0))
    assert restate(v, splits(("A", MID, 0.1)), None).to_list() == pytest.approx([10.0])
    assert restate(v, splits(("A", MID, 1.05)), None).to_list() == pytest.approx([105.0])
    sp = splits(("A", D(2020, 4, 1), 2.0), ("A", MID, 3.0), ("A", LATER, 5.0))
    assert restate(v, sp, None).to_list() == pytest.approx([600.0])
    assert restate(v, sp, None, mode="div").to_list() == pytest.approx([100.0 / 6])


def test_per_row_filter_with_full_table_and_row_alignment() -> None:
    v = vals(
        ("A", LATER, REF, 1.0),
        ("A", T, REF, 1.0),
        ("A", MID, REF, 1.0),
        ("B", T, REF, 7.0),
        ("A", T, REF, None),
    )
    sp = splits(("A", MID, 2.0), ("A", LATER, 3.0))
    assert restate(v, sp, None).to_list() == [6.0, 2.0, 2.0, 7.0, None]


def test_d043_mismatch_absent_from_applied_table_is_not_applied() -> None:
    # the applied table (D-034) never holds a D-043 mismatch: only what is listed applies
    v = vals(("A", T, REF, 100.0))
    applied = splits(("A", MID, 2.0))  # the 87:1 mismatch on D(2020,5,1) is not in it
    assert restate(v, applied, None).to_list() == [200.0]


def test_suspect_in_interval_nulls_and_counts() -> None:
    v = vals(("A", T, REF, 100.0), ("B", T, REF, 5.0))
    notes: Counter[str] = Counter()
    sp = splits(("A", MID, 2.0))
    out = restate(v, sp, sus(("A", MID)), notes=notes)
    assert out.to_list() == [None, 5.0]
    assert notes == Counter({NOTE_SUSPECT: 1})
    # suspects on the boundaries: exactly at ref → outside; after t → outside; at t → inside
    assert restate(v, sp, sus(("A", REF), ("A", LATER))).to_list() == [200.0, 5.0]
    assert restate(v, sp, sus(("A", T))).to_list() == [None, 5.0]


def test_rename_chain_uses_splits_of_both_sids() -> None:
    succ = {"OLD": "MIDSID", "MIDSID": "NEW"}
    v = vals(("NEW", T, REF, 100.0, "OLD"), ("NEW", T, REF, 100.0, "MIDSID"))
    sp = splits(
        ("OLD", D(2020, 4, 1), 2.0),
        ("MIDSID", D(2020, 5, 1), 3.0),
        ("NEW", MID, 5.0),
        ("OLD", D(2020, 1, 1), 7.0),  # before ref: ignored
    )
    assert restate(v, sp, None, successors=succ).to_list() == pytest.approx([3000.0, 1500.0])
    notes: Counter[str] = Counter()
    s = restate(v, sp, sus(("OLD", D(2020, 4, 2))), successors=succ, notes=notes)
    assert s[0] is None and s[1] == pytest.approx(1500.0) and notes[NOTE_SUSPECT] == 1


def test_unlinked_sid_mismatch_is_null_and_counted() -> None:
    v = vals(("NEW", T, REF, 100.0, "OTHER"), ("NEW", T, REF, 100.0))
    notes: Counter[str] = Counter()
    out = restate(v, splits(), None, successors={"OLD": "NEW"}, notes=notes)
    assert out.to_list() == [None, 100.0]
    assert notes == Counter({NOTE_UNLINKED: 1})
    # a successor cycle never loops forever
    out = restate(v, splits(), None, successors={"OTHER": "X", "X": "OTHER"})
    assert out.to_list() == [None, 100.0]


def test_truncation_invariance_with_splits_after_the_cut() -> None:
    days = [D(2020, 1, 1) + dt.timedelta(days=i) for i in range(0, 400, 7)]
    rows = [(s, days[i], days[max(0, i - k)], 10.0 + i) for i, _ in enumerate(days)
            for s in ("A", "B") for k in (0, 3, 20)]  # fmt: skip
    v = vals(*rows)
    full = splits(*[(s, days[i], r) for s, i, r in
                    (("A", 5, 2.0), ("A", 30, 0.5), ("B", 12, 3.0), ("A", 50, 4.0))])  # fmt: skip
    sx = sus(("B", days[40]), ("A", days[52]))
    cut = days[35]
    a = restate(v, full, sx).to_list()
    keep = pl.col("ex_date") <= cut
    b = restate(v, full.filter(keep), sx.filter(pl.col("session") <= cut)).to_list()
    early = [i for i, r in enumerate(rows) if r[1] <= cut]
    assert len(early) > 50
    assert [a[i] for i in early] == [b[i] for i in early]
    assert a != b  # later splits do change later rows


def test_empty_inputs_and_bad_mode() -> None:
    assert restate(vals(), splits(), None).to_list() == []
    with pytest.raises(ValueError, match="mode"):
        restate(vals(("A", T, REF, 1.0)), splits(), None, mode="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ratios"):
        restate(vals(("A", T, REF, 1.0)), splits(("A", MID, 0.0)), None)


# --------------------------------------------------------------------------- engine plumbing


class CtxDip(VecDip):
    """VecDip recording the `PanelContext` of every chunk; optional `data_notes`."""

    def __init__(self, notes: Counter[str] | None = None) -> None:
        super().__init__()
        self.ctxs: list[PanelContext] = []
        if notes is not None:
            self.data_notes = notes

    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        self.ctxs.append(ctx)
        return super().prepare(chunk, ctx)


def test_prepare_panel_fills_splits_and_suspects_without_future_rows(
    settings: Settings,
) -> None:
    m = random_mkt(LA_SESS, seed=11)
    a, b, c = "R01", "R02", "R05"  # random_mkt splits only R00, R04, R08, ...
    k1 = next(i for i, d in enumerate(m.sessions) if d.year == 2024) + 10
    k0 = START + 20
    for t, k in ((a, k0), (b, k1)):  # consistent 2:1 splits (price halves on the ex-date)
        for i in range(k, len(m.sessions)):
            o, h, lo, cl, vol = m.bars[t][m.d(i)]
            m.bars[t][m.d(i)] = (o / 2, h / 2, lo / 2, cl / 2, vol * 2)
        m.splits.append((t, m.d(k), 1.0, 2.0))
    m.splits.append((c, m.d(k0 + 5), 1.0, 87.0))  # D-043 mismatch: prices unchanged
    ks = k1 + 15  # D-044 missed split: 2:1 drop + doubled volume, nothing recorded
    for i in range(ks, len(m.sessions)):
        o, h, lo, cl, vol = m.bars[c][m.d(i)]
        m.bars[c][m.d(i)] = (o / 2, h / 2, lo / 2, cl / 2, vol * 2)

    strat = CtxDip()
    run(settings, m, strat)
    assert len(strat.ctxs) == 2
    y1, y2 = strat.ctxs
    for ctx in strat.ctxs:
        assert ctx.splits is not None and ctx.suspects is not None
        assert ctx.splits.schema == pl.Schema(SPLITS_SCHEMA)
        last = ctx.sessions[-1]
        assert ctx.splits.filter(pl.col("ex_date") > last).height == 0
        assert ctx.suspects.filter(pl.col("session") > last).height == 0
        assert sid(c) not in ctx.splits["sid"].to_list()  # D-043 mismatch never applied
    applied = sorted((sid(t), d, to / f) for t, d, f, to in m.splits if t != c)
    for ctx in strat.ctxs:  # full applied table up to the chunk's last session (not only own)
        upto = [r for r in applied if r[1] <= ctx.sessions[-1]]
        assert ctx.splits.rows() == upto
    assert (sid(a), m.d(k0), 2.0) in y1.splits.rows()
    assert (sid(b), m.d(k1), 2.0) in y2.splits.rows()
    assert (sid(c), m.d(ks)) in y2.suspects.rows()
    assert (sid(c), m.d(ks)) not in y1.suspects.rows()
    assert (sid(a), m.d(k0), 2.0) in y2.splits.rows()  # earlier chunk's split carried forward


def _split_mkt(k: int, t: str = "R01") -> Mkt:
    m = random_mkt(LA_SESS, seed=11)
    for i in range(k, len(m.sessions)):  # consistent 2:1 split on session k
        o, h, lo, cl, vol = m.bars[t][m.d(i)]
        m.bars[t][m.d(i)] = (o / 2, h / 2, lo / 2, cl / 2, vol * 2)
    m.splits.append((t, m.d(k), 1.0, 2.0))
    return m


def test_ctx_has_split_before_chunk_start_and_restates_prior_year_fact(
    settings: Settings,
) -> None:
    """Regression (restatement review): a fact dated in the prior year, a January split, and a run
    starting after it: the split must be in ctx.splits, so the fact is restated."""
    jan = next(i for i, d in enumerate(LA_SESS) if d.year == 2024) + 5  # a January session
    start = next(i for i, d in enumerate(LA_SESS) if d >= dt.date(2024, 3, 1))
    m = _split_mkt(jan)
    strat = CtxDip()
    run(settings, m, strat, lo=start)
    (ctx,) = strat.ctxs
    assert ctx.first_signal_session > m.d(jan)
    assert ctx.splits is not None and ctx.suspects is not None
    assert (sid("R01"), m.d(jan), 2.0) in ctx.splits.rows()
    t, ref = ctx.sessions[-1], dt.date(2023, 10, 31)
    out = restate(vals((sid("R01"), t, ref, 100.0)), ctx.splits, ctx.suspects)
    assert out.to_list() == [200.0]


def test_store_ca_history_is_truncation_invariant(settings: Settings) -> None:
    k = next(i for i, d in enumerate(LA_SESS) if d.year == 2024) + 5
    m = _split_mkt(k)
    m.splits.append(("R05", m.d(START + 25), 1.0, 87.0))  # D-043 mismatch: never applied
    build(settings, m)
    st = Store(settings, code_version=clean)
    late, _ = st.ca_history(m.d(0), m.d(-1), before=m.d(-1))
    early, _ = st.ca_history(m.d(k), m.d(-1))
    assert (sid("R01"), m.d(k), 2.0) in late.rows()
    assert sid("R05") not in late["sid"].to_list()
    assert early.rows() == late.filter(pl.col("ex_date") < m.d(k)).rows()
    assert all(d < m.d(k) for d in early["ex_date"])
    sp, su = st.ca_history(m.d(0), m.d(-1))
    assert sp.height == su.height == 0
    assert sp.schema == pl.Schema(SPLITS_SCHEMA) and su.schema == pl.Schema(SUSPECTS_SCHEMA)


def test_ctx_fields_do_not_change_results(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=11)
    plain = run(settings, m, VecDip())
    noted = run(settings, m, CtxDip())
    assert results_hash(plain) == results_hash(noted)


def test_data_notes_hook_copies_non_empty_counter(settings: Settings) -> None:
    m = base_mkt("A", "B")
    build(settings, m)
    res = run_backtest(
        CtxDip(Counter({NOTE_SUSPECT: 3, "zero": 0})), (m.d(START), m.d(-1)), CFG, settings,
        code_version=clean,
    )  # fmt: skip
    assert res.metrics["data_notes"] == {NOTE_SUSPECT: 3}
    summary = (res.run_dir / "summary.md").read_text()
    assert f"{NOTE_SUSPECT} 3" in summary
    assert "## Assumptions" in summary  # long-only run: not under the short-side heading
    assert "Short-side assumptions" not in summary
    res2 = run_backtest(CtxDip(Counter()), (m.d(START), m.d(-1)), CFG, settings, code_version=clean)
    assert "data_notes" not in res2.metrics
    assert res.results_hash == res2.results_hash
