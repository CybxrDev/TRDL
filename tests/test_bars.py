"""Tests for engine/bars.py — adjustment factors + features (spec §6; T-ADJ-1..3, T-LA-1)."""

from __future__ import annotations

import datetime as dt
import random
import statistics

import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal
from synth import Bar, Dividend, Split, SynthMarket

from trdl.engine.bars import (
    FEATURE_COLUMNS,
    FLAG_SCHEMA,
    adjust,
    drop_bad_bars,
    features,
    to_raw_price,
    to_raw_shares,
)

D0 = dt.date(2021, 3, 1)  # a Monday


# --------------------------------------------------------------------------- helpers


def frames(m: SynthMarket) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """SynthMarket -> (bars, splits, dividends) frames with sid = ticker."""
    rows = [
        {
            "sid": t,
            "session": d,
            "open": b.open,
            "high": b.high,
            "low": b.low,
            "close": b.close,
            "volume": b.volume,
        }
        for t, by_day in m.bars.items()
        for d, b in by_day.items()
    ]
    bars = pl.DataFrame(
        rows,
        schema={
            "sid": pl.Utf8,
            "session": pl.Date,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
        },
    ).sort("sid", "session")
    splits = pl.DataFrame(
        [
            {
                "sid": s.ticker,
                "execution_date": s.execution_date,
                "split_from": s.split_from,
                "split_to": s.split_to,
            }
            for s in m.splits
        ],
        schema={
            "sid": pl.Utf8,
            "execution_date": pl.Date,
            "split_from": pl.Float64,
            "split_to": pl.Float64,
        },
    )
    divs = pl.DataFrame(
        [
            {
                "sid": v.ticker,
                "ex_date": v.ex_date,
                "cash_amount": v.cash_amount,
                "currency": v.currency,
            }
            for v in m.dividends
        ],
        schema={"sid": pl.Utf8, "ex_date": pl.Date, "cash_amount": pl.Float64, "currency": pl.Utf8},
    )
    return bars, splits, divs


def run(m: SynthMarket) -> tuple[pl.DataFrame, pl.DataFrame]:
    bars, splits, divs = frames(m)
    adj = adjust(bars, splits, divs)
    return features(adj.bars, m.sessions), adj.flags


def truncate(m: SynthMarket, cut: dt.date) -> SynthMarket:
    """Copy of `m` with every session, bar, split and dividend after `cut` deleted."""
    return SynthMarket(
        start=m.start,
        end=cut,
        holes=m.holes,
        bars={t: {d: b for d, b in bd.items() if d <= cut} for t, bd in m.bars.items()},
        splits=[s for s in m.splits if s.execution_date <= cut],
        dividends=[v for v in m.dividends if v.ex_date <= cut],
    )


def pit_view(f: pl.DataFrame) -> pl.DataFrame:
    """Point-in-time columns: raw values and ratios of adjusted values dated ≤ t (§6)."""
    return f.sort("sid", "session").select(
        "sid",
        "session",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adv20_usd",
        "mdv20_usd",
        (pl.col("close_tr") / pl.col("sma20_tr")).alias("tr_over_sma"),
        (pl.col("close_tr") / pl.col("close_tr").shift(1).over("sid")).alias("tr_ret"),
        (pl.col("close_sa") / pl.col("close_sa").shift(1).over("sid")).alias("sa_ret"),
        (pl.col("adv20_sh_sa") * pl.col("S")).alias("adv20_sh_raw_t"),
    )


def dip_signal(f: pl.DataFrame) -> pl.DataFrame:
    """The §9 sma_dip entry condition (null = false), plus the distance to its threshold."""
    ratio = pl.col("close_tr") / pl.col("sma20_tr")
    return f.sort("sid", "session").select(
        "sid",
        "session",
        ((pl.col("close") > 5) & (pl.col("adv20_usd") > 10e6) & (ratio < 0.95))
        .fill_null(False)
        .alias("signal"),
        (ratio - 0.95).abs().alias("margin"),
    )


# --------------------------------------------------------------------------- T-ADJ-1


def worked_example() -> SynthMarket:
    m = SynthMarket(D0, D0 + dt.timedelta(days=4))
    d = m.sessions
    for day, c, v in zip(
        d, [100.0, 102.0, 51.0, 52.0, 51.6], [1e6, 1.2e6, 2.5e6, 2e6, 2.1e6], strict=True
    ):
        m.set_bar("AAA", day, Bar(c, c, c, c, v))
    m.splits.append(Split("AAA", d[2], 1, 2))
    m.dividends.append(Dividend("AAA", d[4], 0.52))
    return m


def test_adj1_worked_example_exact() -> None:
    m = worked_example()
    bars, splits, divs = frames(m)
    adj = adjust(bars, splits, divs)
    got = adj.bars.select("S", "D", "close_sa", "close_tr", "volume_sa").rows()
    want = [
        (0.5, 0.99, 50.00, 49.50, 2_000_000),
        (0.5, 0.99, 51.00, 50.49, 2_400_000),
        (1.0, 0.99, 51.00, 50.49, 2_500_000),
        (1.0, 0.99, 52.00, 51.48, 2_000_000),
        (1.0, 1.00, 51.60, 51.60, 2_100_000),
    ]
    for g, w in zip(got, want, strict=True):
        assert g == pytest.approx(w, rel=1e-12)
    assert adj.flags.height == 0
    # raw columns untouched
    assert adj.bars["close"].to_list() == [100.0, 102.0, 51.0, 52.0, 51.6]
    sa = adj.bars["close_sa"].to_list()
    tr = adj.bars["close_tr"].to_list()
    assert sa[2] / sa[1] - 1 == pytest.approx(0.0, abs=1e-15)  # split is not a loss
    assert tr[4] / tr[3] - 1 == pytest.approx(51.60 / (52.00 - 0.52) - 1, rel=1e-12)
    assert round((tr[4] / tr[3] - 1) * 100, 4) == 0.2331
    # holder of 100 sh bought d2 at raw 102: 200 sh after d3, basis 51, 104.00 cash on d5
    s_d2 = adj.bars["S"][1]
    adj_qty = 100 / s_d2  # adjusted shares
    assert to_raw_shares(adj_qty, adj.bars["S"][2]) == 200
    assert to_raw_price(sa[1], adj.bars["S"][2]) == 51.0
    assert to_raw_price(sa[1], s_d2) == 102.0
    assert to_raw_shares(adj_qty, 1.0) * 0.52 == pytest.approx(104.0)


def test_raw_helpers_on_exprs_and_series() -> None:
    s = pl.Series([2.0, 4.0])
    assert to_raw_shares(s, 0.5).to_list() == [1.0, 2.0]
    df = pl.DataFrame({"a": [10.0], "S": [0.5]})
    assert df.select(to_raw_price(pl.col("a"), pl.col("S"))).item() == 20.0


# --------------------------------------------------------------------------- T-ADJ-2


def _closes_market(closes: list[float], ticker: str = "X") -> tuple[SynthMarket, list[dt.date]]:
    m = SynthMarket(D0, D0 + dt.timedelta(days=60))
    days = m.add_ticker(ticker, closes)
    return m, days


def test_adj2_reverse_split_and_3_for_2() -> None:
    # 3:2 on day 2, then 1:10 reverse on day 4.
    m, d = _closes_market([30.0, 30.0, 20.0, 20.0, 200.0, 200.0])
    m.splits += [Split("X", d[2], 2, 3), Split("X", d[4], 10, 1)]
    bars, splits, divs = frames(m)
    out = adjust(bars, splits, divs).bars
    s = out["S"].to_list()
    assert s == pytest.approx([(2 / 3) * 10, (2 / 3) * 10, 10, 10, 1, 1], rel=1e-12)
    assert out["close_sa"].to_list() == pytest.approx([200.0] * 6, rel=1e-12)
    assert out["volume_sa"].to_list() == pytest.approx(
        [1e6 / (20 / 3)] * 2 + [1e5] * 2 + [1e6] * 2, rel=1e-12
    )


def test_adj2_ratio_column_accepted_and_events_of_other_sids_ignored() -> None:
    m, d = _closes_market([10.0, 1.0])
    m.add_ticker("Y", [5.0, 5.0])
    bars, _, divs = frames(m)
    splits = pl.DataFrame(
        {"sid": ["X", None], "execution_date": [d[1], d[1]], "ratio": [10.0, 2.0]},
        schema={"sid": pl.Utf8, "execution_date": pl.Date, "ratio": pl.Float64},
    )
    out = adjust(bars, splits, divs).bars
    assert out.filter(pl.col("sid") == "X")["S"].to_list() == [0.1, 1.0]
    assert out.filter(pl.col("sid") == "Y")["S"].to_list() == [1.0, 1.0]


def test_dividend_on_split_exdate_uses_prev_close_in_new_basis() -> None:
    m, d = _closes_market([100.0, 49.5])
    m.splits.append(Split("X", d[1], 1, 2))
    m.dividends.append(Dividend("X", d[1], 0.5))
    bars, splits, divs = frames(m)
    out = adjust(bars, splits, divs).bars
    # f = 1 − 0.5 / (100 · 0.5 / 1) = 0.99
    assert out["D"].to_list() == pytest.approx([0.99, 1.0], rel=1e-12)
    assert out["close_tr"].to_list() == pytest.approx([49.5, 49.5], rel=1e-12)


def test_dividend_exdate_without_bar_and_prev_bar_gap() -> None:
    # X trades d0,d1, skips d2 (ex-date), trades d3: p = d1.
    m = SynthMarket(D0, D0 + dt.timedelta(days=10))
    d = m.sessions
    m.add_ticker("X", [40.0, 40.0, 39.0], skip=[d[2]])
    m.dividends.append(Dividend("X", d[2], 1.0))
    bars, splits, divs = frames(m)
    out = adjust(bars, splits, divs).bars
    assert out["D"].to_list() == pytest.approx([0.975, 0.975, 1.0], rel=1e-12)


def test_two_distinct_dividends_same_exdate_combine() -> None:
    m, d = _closes_market([50.0, 48.0])
    m.dividends += [Dividend("X", d[1], 1.0), Dividend("X", d[1], 0.5, dividend_type="SC")]
    out = adjust(*frames(m)).bars
    assert out["D"][0] == pytest.approx(1 - 1.5 / 50, rel=1e-12)


def test_flags_dividends_not_applied() -> None:
    m, d = _closes_market([50.0] * 8)
    m.dividends += [
        Dividend("X", d[0], 1.0),  # no previous bar
        Dividend("X", d[2], 25.0),  # f = 0.5 exactly -> not applied
        Dividend("X", d[3], 30.0),  # f = 0.4
        Dividend("X", d[4], 1.0, currency="CAD"),
        Dividend("X", d[5], 0.0),
        Dividend("X", d[6], 1.0),
        Dividend("X", d[6], 1.0, id="dup"),  # exact duplicate
    ]
    adj = adjust(*frames(m))
    f = adj.flags
    assert dict(f.schema) == FLAG_SCHEMA
    got = sorted(zip(f["date"].to_list(), f["reason"].to_list(), strict=True))
    assert got == [
        (d[0], "no_prev_bar"),
        (d[2], "factor_le_min"),
        (d[3], "factor_le_min"),
        (d[4], "non_usd"),
        (d[5], "bad_amount"),
        (d[6], "duplicate"),
    ]
    assert f.filter(pl.col("date") == d[3])["factor"].item() == pytest.approx(0.4)
    # only the d6 dividend is applied (once)
    assert adj.bars["D"].to_list() == pytest.approx([0.98] * 6 + [1.0] * 2, rel=1e-12)


def test_flags_splits() -> None:
    m, d = _closes_market([10.0] * 5)
    m.splits += [
        Split("X", d[1], 1, 2),
        Split("X", d[1], 1, 2, id="dup"),
        Split("X", d[2], 1, 3),
        Split("X", d[2], 1, 4),
        Split("X", d[3], 0, 2),  # ratio inf
        Split("X", d[4], 1, -2),
    ]
    adj = adjust(*frames(m))
    reasons = adj.flags.select("date", "reason").rows()
    assert sorted(reasons) == sorted(
        [
            (d[1], "duplicate"),
            (d[2], "conflict"),
            (d[2], "conflict"),
            (d[3], "bad_ratio"),
            (d[4], "bad_ratio"),
        ]
    )
    assert adj.bars["S"].to_list() == [0.5, 1.0, 1.0, 1.0, 1.0]


def test_input_validation_and_drop_bad_bars() -> None:
    m, d = _closes_market([10.0, 10.0])
    bars, splits, divs = frames(m)
    with pytest.raises(ValueError, match="one row"):
        adjust(pl.concat([bars, bars.head(1)]), splits, divs)
    bad = bars.with_columns(pl.Series("close", [10.0, 0.0]))
    with pytest.raises(ValueError, match="non-positive"):
        adjust(bad, splits, divs)
    bad2 = bars.with_columns(pl.Series("low", [10.0, 99.0]))
    kept, n = drop_bad_bars(pl.concat([bad, bad2]))
    assert n == 2 and kept.height == 2
    with pytest.raises(ValueError, match="calendar"):
        features(adjust(bars, splits, divs).bars, [d[0]])


# --------------------------------------------------------------------------- T-ADJ-3


def test_adj3_features_vs_hand_computation() -> None:
    rng = random.Random(7)
    closes = [round(20 + rng.uniform(-3, 3), 2) for _ in range(25)]
    vols = [float(rng.randint(100_000, 900_000)) for _ in range(25)]
    m = SynthMarket(D0, D0 + dt.timedelta(days=45))
    d = m.sessions
    for i in range(25):
        c = closes[i]
        m.set_bar("X", d[i], Bar(c, c * 1.01, c * 0.99, c, vols[i]))
    m.splits.append(Split("X", d[22], 1, 2))  # inside the window: sma must be split-adjusted
    m.dividends.append(Dividend("X", d[10], 0.3))
    f, _ = run(m)
    assert f.columns == list(FEATURE_COLUMNS)
    tr = f["close_tr"].to_list()
    for i in range(25):
        row = f.row(i, named=True)
        if i < 19:
            assert row["sma20_tr"] is None and row["adv20_usd"] is None
            assert row["mdv20_usd"] is None and row["adv20_sh_sa"] is None
            continue
        win = range(i - 19, i + 1)
        dv = [closes[k] * vols[k] for k in win]
        assert row["sma20_tr"] == pytest.approx(statistics.fmean(tr[k] for k in win), rel=1e-12)
        assert row["adv20_usd"] == pytest.approx(statistics.fmean(dv), rel=1e-12)
        assert row["mdv20_usd"] == pytest.approx(statistics.median(dv), rel=1e-12)
        sa = [vols[k] / (0.5 if k < 22 else 1.0) for k in win]
        assert row["adv20_sh_sa"] == pytest.approx(statistics.fmean(sa), rel=1e-12)


def test_adj3_stale_window_null() -> None:
    # bars on sessions 0..9 and 20..29: at session 29 the 20th bar back is session 0 (span 29,
    # within the last 30 sessions) -> valid. Shifted by one (21..30) -> span 30 -> null.
    m = SynthMarket(D0, D0 + dt.timedelta(days=60))
    d = m.sessions
    m.add_ticker("OK", [10.0] * 20, skip=d[10:20])
    m.add_ticker("STALE", [10.0] * 20, skip=d[10:21])
    f, _ = run(m)
    ok = f.filter(pl.col("sid") == "OK")
    assert ok["session"][-1] == d[29] and ok["sma20_tr"][-1] == 10.0
    stale = f.filter(pl.col("sid") == "STALE")
    assert stale["session"][-1] == d[30]
    assert stale["sma20_tr"].null_count() == 20 and stale["adv20_usd"].null_count() == 20


# --------------------------------------------------------------------------- T-LA-1 lookahead


def lookahead_market() -> tuple[SynthMarket, dt.date]:
    """DIP dips >5 % below its 20-day mean on session t=24; after t: a 2:1 split, a dividend,
    a price spike, and a brand-new listing."""
    m = SynthMarket(D0, D0 + dt.timedelta(days=60))
    d = m.sessions
    closes = [100.0 + (i % 3) for i in range(24)] + [90.0] + [45.0, 46.0, 300.0, 47.0, 47.5]
    m.add_ticker("DIP", closes, volume=500_000.0)
    m.splits.append(Split("DIP", d[25], 1, 2))
    m.dividends.append(Dividend("DIP", d[27], 2.0))
    m.dividends.append(Dividend("DIP", d[10], 0.5))  # before t: applies to both runs
    m.add_ticker("NEW", [20.0] * 4, start=26)
    return m, d[24]


def test_la1_signal_on_t_unchanged_when_future_deleted() -> None:
    m, t = lookahead_market()
    full, _ = run(m)
    trunc, _ = run(truncate(m, t))
    sig_full = dip_signal(full.filter(pl.col("session") <= t)).drop("margin")
    sig_trunc = dip_signal(trunc).drop("margin")
    assert_frame_equal(sig_full, sig_trunc, check_exact=True)
    row = sig_trunc.filter((pl.col("sid") == "DIP") & (pl.col("session") == t))
    assert row["signal"].item() is True
    # Non-vacuous: absolute adjusted levels at t DO differ (back-adjusted for the later split
    # and dividend), only the ratios are invariant.
    at_t = [x.filter((pl.col("sid") == "DIP") & (pl.col("session") == t)) for x in (full, trunc)]
    assert at_t[0]["close_sa"].item() == pytest.approx(at_t[1]["close_sa"].item() / 2)
    assert at_t[0]["sma20_tr"].item() != pytest.approx(at_t[1]["sma20_tr"].item())
    assert_frame_equal(
        pit_view(full.filter(pl.col("session") <= t)), pit_view(trunc), rel_tol=1e-12
    )


@st.composite
def panels(draw: st.DrawFn) -> tuple[SynthMarket, dt.date]:
    n_sess = draw(st.integers(25, 70))
    m = SynthMarket(D0, D0 + dt.timedelta(days=int(n_sess * 1.5) + 7))
    sess = m.sessions[:n_sess]
    rng = random.Random(draw(st.integers(0, 2**32 - 1)))
    for k in range(draw(st.integers(1, 3))):
        tkr = f"S{k}"
        start = draw(st.integers(0, n_sess - 2))
        days = [d for d in sess[start:] if rng.random() > 0.15] or [sess[start]]
        px = rng.uniform(3, 200)
        for day in days:
            px *= 1 + rng.gauss(0, 0.04)
            o = px * (1 + rng.gauss(0, 0.01))
            vol = float(rng.randint(10_000, 2_000_000))
            m.set_bar(tkr, day, Bar(o, max(o, px) * 1.01, min(o, px) * 0.99, px, vol))
        for _ in range(draw(st.integers(0, 3))):
            e = sess[rng.randrange(n_sess)]
            fr, to = rng.choice([(1, 2), (1, 3), (2, 3), (10, 1), (1, 4)])
            m.splits.append(Split(tkr, e, fr, to))
        for _ in range(draw(st.integers(0, 3))):
            x = sess[rng.randrange(n_sess)]
            m.dividends.append(Dividend(tkr, x, round(rng.uniform(0.01, 2.0), 2)))
    cut = sess[draw(st.integers(0, n_sess - 1))]
    return m, cut


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(panels())
def test_la1_truncation_invariance_property(case: tuple[SynthMarket, dt.date]) -> None:
    m, cut = case
    full, flags_full = run(m)
    trunc, flags_trunc = run(truncate(m, cut))
    full_c = full.filter(pl.col("session") <= cut)
    assert_frame_equal(pit_view(full_c), pit_view(trunc), rel_tol=1e-9, abs_tol=0.0)
    # Flag decisions for events ≤ cut never depend on later data.
    keep = pl.col("date") <= cut
    assert_frame_equal(flags_full.filter(keep), flags_trunc.filter(keep), rel_tol=1e-9)
    a, b = dip_signal(full_c), dip_signal(trunc)
    clear = (a["margin"].fill_null(1.0) > 1e-9) & (b["margin"].fill_null(1.0) > 1e-9)
    assert a.filter(clear)["signal"].to_list() == b.filter(clear)["signal"].to_list()


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(panels(), st.integers(29, 45))
def test_warmup_chunk_matches_full_history(case: tuple[SynthMarket, dt.date], warmup: int) -> None:
    """Year-chunking (§6 memory note): features for sessions ≥ chunk start computed from bars
    starting `warmup ≥ max_span − 1` sessions earlier equal full-history features (pit view)."""
    m, chunk_start = case
    sess = m.sessions
    i = sess.index(chunk_start)
    first = sess[max(0, i - warmup)]
    bars, splits, divs = frames(m)
    full = features(adjust(bars, splits, divs).bars, sess)
    part_adj = adjust(bars.filter(pl.col("session") >= first), splits, divs).bars
    part = features(part_adj, [d for d in sess if d >= first])
    keep = pl.col("session") >= chunk_start
    assert_frame_equal(
        pit_view(full.filter(keep)), pit_view(part.filter(keep)), rel_tol=1e-9, abs_tol=1e-6
    )
