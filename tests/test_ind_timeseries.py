"""Time-series indicator core: T-IND-1/2/3 and truncation invariance (T-LA-DSL subset).

All data is synthetic, built in code. Every function in `timeseries` has (a) a hand-computed
numeric check, (b) a naive-Python reference comparison on a panel with gaps, halts, a late
listing, splits and dividends, (c) right-truncation invariance (value at t unchanged when data
after t — bars and corporate actions — is deleted) and (d) left-truncation invariance.
"""

from __future__ import annotations

import datetime as dt
import math
import random
from collections.abc import Callable

import polars as pl
import pytest
from polars.testing import assert_series_equal

from trdl.dsl.indicators import timeseries as ts
from trdl.engine.bars import adjust, features
from trdl.strategies.base import point_in_time

D0 = dt.date(2024, 1, 1)


def _sessions(n: int) -> list[dt.date]:
    out, d = [], D0
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


_EMPTY_SPLITS = pl.DataFrame(
    schema={"sid": pl.Utf8, "execution_date": pl.Date, "ratio": pl.Float64}
)
_EMPTY_DIVS = pl.DataFrame(schema={"sid": pl.Utf8, "ex_date": pl.Date, "cash_amount": pl.Float64})


def _prep(
    rows: list[tuple[str, int, float, float, float, float, float]],
    sessions: list[dt.date],
    splits: list[tuple[str, int, float]] = (),  # type: ignore[assignment]
    divs: list[tuple[str, int, float]] = (),  # type: ignore[assignment]
) -> pl.DataFrame:
    """rows: (sid, session_i, open, high, low, close, volume); events: (sid, session_i, value)."""
    bars = pl.DataFrame(
        [(s, sessions[i], o, h, lo, c, v) for s, i, o, h, lo, c, v in rows],
        schema=["sid", "session", "open", "high", "low", "close", "volume"],
        orient="row",
    )
    sp = (
        pl.DataFrame(
            [(s, sessions[i], r) for s, i, r in splits],
            schema={"sid": pl.Utf8, "execution_date": pl.Date, "ratio": pl.Float64},
            orient="row",
        )
        if splits
        else _EMPTY_SPLITS
    )
    dv = (
        pl.DataFrame(
            [(s, sessions[i], c) for s, i, c in divs],
            schema={"sid": pl.Utf8, "ex_date": pl.Date, "cash_amount": pl.Float64},
            orient="row",
        )
        if divs
        else _EMPTY_DIVS
    )
    adj = adjust(bars, sp, dv).bars
    return ts.with_session_index(adj, sessions)


def _flat(closes: list[float], sid: str = "A", vol: float = 100.0, start: int = 0) -> list:
    return [(sid, start + i, c, c, c, c, vol) for i, c in enumerate(closes)]


def _col(df: pl.DataFrame, expr: pl.Expr) -> list:
    return df.select(expr.alias("v"))["v"].to_list()


def _approx(got: list, want: list, rel: float = 1e-12) -> None:
    assert len(got) == len(want)
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        if w is None or g is None:
            assert g is w or g == w, f"row {i}: got {g}, want {w}"
        elif isinstance(w, bool):
            assert g is w, f"row {i}: got {g}, want {w}"
        else:
            assert g == pytest.approx(w, rel=rel, abs=1e-12), f"row {i}: got {g}, want {w}"


# =========================================================================== hand-computed checks


def test_sma_hand() -> None:
    df = _prep(_flat([1, 2, 3, 4]), _sessions(4))
    _approx(_col(df, ts.sma(ts.adj_close(), 2)), [None, 1.5, 2.5, 3.5])


def test_stdev_hand() -> None:
    df = _prep(_flat([1, 2, 3, 5]), _sessions(4))
    # [1,2,3]: var = (1+0+1)/2 = 1 ; [2,3,5]: mean 10/3, var = (16/9+1/9+25/9)/2 = 7/3
    _approx(_col(df, ts.stdev(ts.adj_close(), 3)), [None, None, 1.0, math.sqrt(7 / 3)])
    with pytest.raises(ValueError):
        ts.stdev(ts.adj_close(), 1)


def test_highest_lowest_hand() -> None:
    rows = [("A", 0, 10, 12, 9, 11, 1), ("A", 1, 11, 15, 10, 14, 1), ("A", 2, 14, 14, 8, 9, 1)]
    df = _prep(rows, _sessions(3))
    _approx(_col(df, ts.highest(ts.adj_high(), 2)), [None, 15.0, 15.0])
    _approx(_col(df, ts.lowest(ts.adj_low(), 2)), [None, 9.0, 8.0])


def test_return_and_log_return_hand() -> None:
    df = _prep(_flat([100, 110, 99]), _sessions(3))
    _approx(_col(df, ts.total_return(1)), [None, 0.1, -0.1])
    _approx(_col(df, ts.total_return(2)), [None, None, -0.01])
    _approx(_col(df, ts.log_return(2)), [None, None, math.log(0.99)])


def test_dollar_and_share_volume_hand() -> None:
    rows = [("A", 0, 10, 10, 10, 10, 100), ("A", 1, 20, 20, 20, 20, 300), ("A", 2, 5, 5, 5, 5, 50)]
    df = _prep(rows, _sessions(3))
    # dv = 1000, 6000, 250
    _approx(_col(df, ts.avg_dollar_volume(2)), [None, 3500.0, 3125.0])
    _approx(_col(df, ts.median_dollar_volume(3)), [None, None, 1000.0])
    _approx(_col(df, ts.avg_volume(2)), [None, 200.0, 175.0])


def test_avg_volume_restated_across_split_hand() -> None:
    # 2:1 split at session 1: 100 old shares == 200 new shares
    rows = [("A", 0, 20, 20, 20, 20, 100), ("A", 1, 10, 10, 10, 10, 300)]
    df = _prep(rows, _sessions(2), splits=[("A", 1, 2.0)])
    _approx(_col(df, ts.avg_volume(2)), [None, 250.0])  # (200 + 300)/2 in today's shares


def test_lag_across_split_and_dividend_hand() -> None:
    """T-IND-3: close[1] across a 2:1 split = pre-split close / 2 (× dividend factor)."""
    rows = [("A", 0, 100, 100, 100, 100, 1), ("A", 1, 50, 50, 50, 50, 1)]
    df = _prep(rows, _sessions(2), splits=[("A", 1, 2.0)])
    _approx(_col(df, ts.to_asof_price(ts.lag(ts.adj_close(), 1))), [None, 50.0])
    # dividend 1.0 on ex-date 1, prev close 50: f = 1 − 1/50 = 0.98 ⇒ close[1] as-of-1 = 49
    rows = [("A", 0, 50, 50, 50, 50, 1), ("A", 1, 49, 49, 49, 49, 1)]
    df = _prep(rows, _sessions(2), divs=[("A", 1, 1.0)])
    _approx(_col(df, ts.to_asof_price(ts.lag(ts.adj_close(), 1))), [None, 49.0])
    # both: split 2:1 and 1.0 dividend on session 1, prev close 100 ⇒ in new basis 50, f = .98
    rows = [("A", 0, 100, 100, 100, 100, 1), ("A", 1, 49, 49, 49, 49, 1)]
    df = _prep(rows, _sessions(2), splits=[("A", 1, 2.0)], divs=[("A", 1, 1.0)])
    _approx(_col(df, ts.to_asof_price(ts.lag(ts.adj_close(), 1))), [None, 49.0])
    with pytest.raises(ValueError):
        ts.lag(ts.adj_close(), 0)


def test_gap_hand_and_ex_div_day() -> None:
    rows = [("A", 0, 10, 10, 10, 10, 1), ("A", 1, 11, 11, 11, 11, 1)]
    df = _prep(rows, _sessions(2))
    _approx(_col(df, ts.gap()), [None, 0.1])
    # T-IND-3: ex-div day, unchanged market: opens at prev close − dividend ⇒ gap 0
    rows = [("A", 0, 50, 50, 50, 50, 1), ("A", 1, 49, 49, 49, 49, 1)]
    df = _prep(rows, _sessions(2), divs=[("A", 1, 1.0)])
    _approx(_col(df, ts.gap()), [None, 0.0])
    raw_gap = 49 / 50 - 1
    assert abs(raw_gap) > 0.01  # the raw gap would be a fake −2 %


def test_range_pct_hand() -> None:
    rows = [("A", 0, 10, 12, 9, 10, 1)]
    df = _prep(rows, _sessions(1))
    _approx(_col(df, ts.range_pct()), [0.3])


def test_count_any_all_hand() -> None:
    df = _prep(_flat([1, 3, 2, 4, 5]), _sessions(5))
    up = ts.adj_close() > ts.lag(ts.adj_close(), 1)  # [null, T, F, T, T]
    _approx(_col(df, ts.count(up, 3)), [None, None, 1.0, 2.0, 2.0])  # null counts false
    _approx(_col(df, ts.any_(up, 2)), [None, True, True, True, True])
    _approx(_col(df, ts.all_(up, 2)), [None, False, False, False, True])


def test_crosses_hand() -> None:
    df = _prep(_flat([1, 3, 2, 4, 4]), _sessions(5))
    c = ts.adj_close()
    level = pl.lit(2.5)
    # Kleene: row 0 has no c[1]; `1 > 2.5` is already false, so crosses_above is false there
    _approx(_col(df, ts.crosses_above(c, level)), [False, True, False, True, False])
    _approx(_col(df, ts.crosses_below(c, level)), [None, False, True, False, False])


def test_days_since_hand() -> None:
    sess = _sessions(8)
    # bars on sessions 0..4 and 6,7 (session 5 missing: halt of one day)
    closes = {0: 1, 1: 5, 2: 1, 3: 1, 4: 1, 6: 1, 7: 5}
    rows = [("A", i, c, c, c, c, 1) for i, c in closes.items()]
    df = _prep(rows, sess)
    cond = ts.adj_close() > 3
    # D-039: last 4 existing bars, only those within ceil(6)=6 sessions. rows: idx 0..4, 6, 7
    # idx0: no hit → null ; idx1: hit at t → 0 (short history is fine) ; idx2: 1 ; idx3: 2 ;
    # idx4: bars 1-4 → 3 ; idx6: bars 2,3,4,6 no hit → null ; idx7: hit at t → 0
    _approx(_col(df, ts.days_since(cond, 4)), [None, 0.0, 1.0, 2.0, 3.0, None, 0.0])


def test_days_since_session_cap_after_halt() -> None:
    """D-039: a hit inside the last `max` bars but older than ceil(1.5·max) sessions is ignored
    (keeps left-truncation exact); a hit at t is 0 even with a 1-bar history."""
    sess = _sessions(12)
    # bars at 0 (hit), then a halt, then 9, 10, 11 (no hits): max=4 → span limit 6 sessions
    rows = [("A", i, c, c, c, c, 1) for i, c in ((0, 5.0), (9, 1.0), (10, 1.0), (11, 1.0))]
    df = _prep(rows, sess)
    _approx(_col(df, ts.days_since(ts.adj_close() > 3, 4)), [0.0, None, None, None])
    rows = [("B", i, c, c, c, c, 1) for i, c in ((3, 1.0), (5, 5.0), (8, 1.0), (10, 1.0))]
    df = _prep(rows, sess)
    # idx8: hit at 5 → 3 (span 3 < 6) ; idx10: 10 − 5 = 5 < 6 → 5
    _approx(_col(df, ts.days_since(ts.adj_close() > 3, 4)), [None, 0.0, 3.0, 5.0])


def test_return_zero_window_is_zero() -> None:
    df = _prep(_flat([100, 110, 99]), _sessions(3))
    _approx(_col(df, ts.total_return(0)), [0.0, 0.0, 0.0])
    _approx(_col(df, ts.log_return(0)), [0.0, 0.0, 0.0])


# =========================================================================== staleness (T-IND-2)


def test_staleness_rule_values() -> None:
    assert [ts.max_span(w) for w in (1, 2, 3, 20, 21)] == [2, 3, 5, 30, 32]


def test_window_null_when_oldest_bar_too_old() -> None:
    sess = _sessions(10)
    # sma(2): span limit 3 sessions. bars at 0, 2 (span 2 → ok), 5 (span 3 → stale)
    rows = [("A", i, c, c, c, c, 1) for i, c in ((0, 1.0), (2, 3.0), (5, 5.0), (6, 7.0))]
    df = _prep(rows, sess)
    _approx(_col(df, ts.sma(ts.adj_close(), 2)), [None, 2.0, None, 6.0])


def test_lag_across_halt() -> None:
    sess = _sessions(10)
    rows = [("A", i, c, c, c, c, 1) for i, c in ((0, 1.0), (1, 2.0), (4, 3.0), (5, 4.0))]
    df = _prep(rows, sess)
    # lag 1 = window 2 bars, limit 3 sessions: 1→4 spans 3 → stale
    _approx(_col(df, ts.lag(ts.adj_close(), 1)), [None, 1.0, None, 3.0])
    # lag 2 = window 3, limit 5 sessions: 0→4 spans 4 ok ; 1→5 spans 4 ok
    _approx(_col(df, ts.lag(ts.adj_close(), 2)), [None, None, 1.0, 2.0])


def test_null_input_nulls_window() -> None:
    df = _prep(_flat([1, 2, 3, 4]), _sessions(4))
    x = pl.when(ts.adj_close() == 2).then(None).otherwise(ts.adj_close())
    _approx(_col(df, ts.sma(x, 2)), [None, None, None, 3.5])
    _approx(_col(df, ts.count(x > 0, 2)), [None, 1.0, 1.0, 2.0])  # null counts false


def test_session_index_missing_session_raises() -> None:
    bars = pl.DataFrame({"sid": ["A"], "session": [dt.date(2024, 1, 6)]})
    with pytest.raises(ValueError):
        ts.with_session_index(bars, _sessions(3))


# =========================================================================== random panel


def _random_panel(seed: int = 7, n: int = 90):
    """Panel with a split, dividends, a halt, a late listing and scattered missing bars."""
    rng = random.Random(seed)
    sess = _sessions(n)
    rows: list = []
    splits: list = []
    divs: list = []
    specs = {
        "AAA": dict(start=0, missing=set()),
        "BBB": dict(start=0, missing=set(range(30, 52))),  # long halt → stale windows
        "CCC": dict(start=40, missing=set()),  # late listing
        "DDD": dict(start=0, missing={rng.randrange(n) for _ in range(12)}),
    }
    for sid, sp in specs.items():
        px = 50.0 + rng.random() * 50
        for i in range(sp["start"], n):
            px *= math.exp(rng.gauss(0, 0.02))
            if sid == "AAA" and i == 45:
                px /= 2.0  # 2:1 split at 45 (raw path jumps)
            if i in sp["missing"]:
                continue
            o = px * math.exp(rng.gauss(0, 0.01))
            h = max(o, px) * (1 + rng.random() * 0.01)
            lo = min(o, px) * (1 - rng.random() * 0.01)
            rows.append((sid, i, o, h, lo, px, float(rng.randrange(1_000, 100_000))))
    splits.append(("AAA", 45, 2.0))
    divs += [("AAA", 20, 0.5), ("AAA", 70, 0.4), ("DDD", 60, 1.0), ("CCC", 75, 0.3)]
    splits.append(("DDD", 80, 0.5))  # 1:2 reverse split (raw path not jumped: fine for tests)
    return rows, sess, splits, divs


# naive reference ------------------------------------------------------------------------


def _ref_window(
    df: pl.DataFrame, w: int, fn: Callable[[list], float | None], col: str, lag: bool = False
) -> list:
    """Naive window of w bars incl. t with the P-3 staleness rule; a lag needs only v[0]."""
    out = []
    for _sid, g in df.group_by("sid", maintain_order=True):
        sidx = g["_sidx"].to_list()
        vals = g[col].to_list()
        for i in range(len(vals)):
            j = i - w + 1
            if j < 0 or sidx[i] - sidx[j] >= math.ceil(1.5 * w):
                out.append(None)
                continue
            win = vals[j : i + 1]
            bad = win[0] is None if lag else any(v is None for v in win)
            out.append(None if bad else fn(win))
    return out


def _mean(v: list) -> float:
    return sum(v) / len(v)


def _sd(v: list) -> float:
    m = _mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def _median(v: list) -> float:
    s = sorted(v)
    k = len(s)
    return s[k // 2] if k % 2 else (s[k // 2 - 1] + s[k // 2]) / 2


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    rows, sess, sp, dv = _random_panel()
    df = _prep(rows, sess, sp, dv)
    return df.with_columns(
        (pl.col("high_sa") * pl.col("D")).alias("_h"),
        (pl.col("low_sa") * pl.col("D")).alias("_l"),
        (pl.col("open_sa") * pl.col("D")).alias("_o"),
        (pl.col("close") * pl.col("volume")).alias("_dv"),
    )


def test_reference_window_functions(panel: pl.DataFrame) -> None:
    """T-IND-1: window functions vs naive Python on gaps/halts/splits/dividends."""
    cases = [
        (ts.sma(ts.adj_close(), 5), 5, _mean, "close_tr"),
        (ts.stdev(ts.adj_close(), 7), 7, _sd, "close_tr"),
        (ts.highest(ts.adj_high(), 6), 6, max, "_h"),
        (ts.lowest(ts.adj_low(), 6), 6, min, "_l"),
        (ts.avg_dollar_volume(4), 4, _mean, "_dv"),
        (ts.median_dollar_volume(4), 4, _median, "_dv"),
        (ts.median_dollar_volume(5), 5, _median, "_dv"),
        (ts.lag(ts.adj_close(), 3), 4, lambda v: v[0], "close_tr"),
        (ts.total_return(3), 4, lambda v: v[-1] / v[0] - 1, "close_tr"),
        (ts.log_return(3), 4, lambda v: math.log(v[-1] / v[0]), "close_tr"),
    ]
    for expr, w, fn, col in cases:
        _approx(_col(panel, expr), _ref_window(panel, w, fn, col))
    vol = _ref_window(panel, 4, _mean, "volume_sa")
    s_now = panel["S"].to_list()
    _approx(
        _col(panel, ts.avg_volume(4)),
        [None if v is None else v * s for v, s in zip(vol, s_now, strict=True)],
    )
    got_gap = _col(panel, ts.gap())
    prev = _ref_window(panel, 2, lambda v: v[0], "close_tr")
    want_gap = [None if p is None else o / p - 1 for o, p in zip(panel["_o"], prev, strict=True)]
    _approx(got_gap, want_gap)
    want_rng = [
        (h - lo) / c for h, lo, c in zip(panel["high"], panel["low"], panel["close"], strict=True)
    ]
    _approx(_col(panel, ts.range_pct()), want_rng)


def test_reference_boolean_functions(panel: pl.DataFrame) -> None:
    up = (pl.col("close_tr") > pl.col("_o")).alias("up")
    p = panel.with_columns(up)
    upl = [bool(x) for x in p["up"].to_list()]
    p = p.with_columns(pl.Series("upf", [float(x) for x in upl]))
    cnt = _ref_window(p, 5, sum, "upf")
    _approx(_col(p, ts.count(pl.col("up"), 5)), cnt)
    _approx(_col(p, ts.any_(pl.col("up"), 5)), [None if c is None else c >= 1 for c in cnt])
    _approx(_col(p, ts.all_(pl.col("up"), 5)), [None if c is None else c == 5 for c in cnt])
    # crosses: close_tr vs sma3 of close_tr
    a, b = ts.adj_close(), ts.sma(ts.adj_close(), 3)
    q = p.with_columns(b.alias("_b"))
    bl = q["_b"].to_list()
    al = q["close_tr"].to_list()
    a1 = _ref_window(q, 2, lambda v: v[0], "close_tr")
    b1 = _ref_window(q, 2, lambda v: v[0], "_b", lag=True)

    def kleene_and(x, y):
        if x is False or y is False:
            return False
        if x is None or y is None:
            return None
        return True

    def gt(x, y):
        return None if x is None or y is None else x > y

    def le(x, y):
        return None if x is None or y is None else x <= y

    want_up = [
        kleene_and(gt(x, y), le(x1, y1)) for x, y, x1, y1 in zip(al, bl, a1, b1, strict=True)
    ]
    want_dn = [
        kleene_and(gt(y, x), le(y1, x1)) for x, y, x1, y1 in zip(al, bl, a1, b1, strict=True)
    ]
    _approx(_col(q, ts.crosses_above(a, b)), want_up)
    _approx(_col(q, ts.crosses_below(a, b)), want_dn)
    # days_since(up, 6) reference (D-039): last true among the sid's last 6 existing bars that
    # lie within ceil(1.5·6) = 9 sessions of t; a short history is fine.
    want_ds = []
    for _sid, g in p.group_by("sid", maintain_order=True):
        sidx, u = g["_sidx"].to_list(), g["up"].to_list()
        for i in range(len(u)):
            j = max(i - 5, 0)
            hits = [sidx[k] for k in range(j, i + 1) if u[k] and sidx[i] - sidx[k] < 9]
            want_ds.append(float(sidx[i] - hits[-1]) if hits else None)
    _approx(_col(p, ts.days_since(pl.col("up"), 6)), want_ds)


# =========================================================================== M1 equality (T-IND-3)


def test_sma20_and_adv20_bit_identical_to_m1(panel: pl.DataFrame) -> None:
    rows, sess, sp, dv = _random_panel(seed=11, n=120)
    df = _prep(rows, sess, sp, dv)
    m1 = point_in_time(features(df.drop("_sidx"), sess)).sort(["sid", "session"])
    mine = df.select(
        "sid",
        "session",
        ts.to_asof_price(ts.sma(ts.adj_close(), 20)).alias("sma20"),
        ts.avg_dollar_volume(20).alias("adv20_usd"),
        ts.median_dollar_volume(20).alias("mdv20_usd"),
    )
    assert mine["sma20"].null_count() < mine.height  # the test is not vacuous
    for c in ("sma20", "adv20_usd", "mdv20_usd"):
        assert_series_equal(mine[c], m1[c], check_exact=True)


# =========================================================================== truncation invariance

# Every function, expressed in as-of-t units (price levels converted with to_asof_price).
FUNCS: dict[str, Callable[[], pl.Expr]] = {
    "sma": lambda: ts.to_asof_price(ts.sma(ts.adj_close(), 5)),
    "stdev": lambda: ts.to_asof_price(ts.stdev(ts.adj_close(), 5)),
    "highest": lambda: ts.to_asof_price(ts.highest(ts.adj_high(), 5)),
    "lowest": lambda: ts.to_asof_price(ts.lowest(ts.adj_low(), 5)),
    "lag": lambda: ts.to_asof_price(ts.lag(ts.adj_close(), 2)),
    "return": lambda: ts.total_return(5),
    "log_return": lambda: ts.log_return(5),
    "avg_dollar_volume": lambda: ts.avg_dollar_volume(5),
    "median_dollar_volume": lambda: ts.median_dollar_volume(5),
    "avg_volume": lambda: ts.avg_volume(5),
    "gap": lambda: ts.gap(),
    "range_pct": lambda: ts.range_pct(),
    "count": lambda: ts.count(ts.adj_close() > ts.sma(ts.adj_close(), 3), 5),
    "any": lambda: ts.any_(ts.total_return(1) > 0.02, 5),
    "all": lambda: ts.all_(ts.total_return(1) > -0.03, 4),
    "crosses_above": lambda: ts.crosses_above(ts.adj_close(), ts.sma(ts.adj_close(), 4)),
    "crosses_below": lambda: ts.crosses_below(ts.adj_close(), ts.sma(ts.adj_close(), 4)),
    "days_since": lambda: ts.days_since(ts.total_return(1) > 0.01, 10),
    "k_factor_ratio": lambda: ts.adj_close() * ts.k_factor(),  # == raw close
}


def _eval_all(df: pl.DataFrame) -> pl.DataFrame:
    return df.select("sid", "session", *(f().alias(k) for k, f in FUNCS.items()))


def _assert_same(a: pl.DataFrame, b: pl.DataFrame, name: str) -> None:
    j = a.join(b, on=["sid", "session"], how="inner", suffix="_b")
    assert j.height == a.height == b.height
    for k in FUNCS:
        x, y = j[k].to_list(), j[f"{k}_b"].to_list()
        for i, (u, v) in enumerate(zip(x, y, strict=True)):
            if u is None or v is None or isinstance(u, bool):
                assert u == v, f"{name}/{k} row {i}: {u} vs {v}"
            else:
                assert u == pytest.approx(v, rel=1e-9, abs=1e-12), f"{name}/{k} row {i}"


@pytest.mark.parametrize("cut", [19, 44, 45, 60, 79])
def test_right_truncation_invariance(cut: int) -> None:
    """Value at t ≤ cut unchanged when all bars and corporate actions after cut are deleted."""
    rows, sess, sp, dv = _random_panel()
    full = _eval_all(_prep(rows, sess, sp, dv))
    tr = _prep(
        [r for r in rows if r[1] <= cut],
        sess[: cut + 1],
        [e for e in sp if e[1] <= cut],
        [e for e in dv if e[1] <= cut],
    )
    got = _eval_all(tr)
    want = full.filter(pl.col("session") <= sess[cut])
    _assert_same(got, want, f"cut={cut}")
    # not vacuous: every function produced non-null values before the cut
    for k in FUNCS:
        assert got[k].drop_nulls().len() > 0, k


def test_absolute_adjusted_levels_do_move() -> None:
    """Control: raw adjusted levels change with later events (so the test above has teeth)."""
    rows, sess, sp, dv = _random_panel()
    full = _prep(rows, sess, sp, dv)
    cut = 44
    tr = _prep(
        [r for r in rows if r[1] <= cut], sess[: cut + 1], [], [e for e in dv if e[1] <= cut]
    )
    a = full.filter((pl.col("sid") == "AAA") & (pl.col("session") == sess[cut]))
    b = tr.filter((pl.col("sid") == "AAA") & (pl.col("session") == sess[cut]))
    assert a["close_tr"].item() != pytest.approx(b["close_tr"].item(), rel=1e-6)


def test_left_truncation_invariance() -> None:
    """Chunk starting `ceil(1.5·(warmup+1))` sessions before s0 equals full history for t ≥ s0."""
    rows, sess, sp, dv = _random_panel()
    full = _eval_all(_prep(rows, sess, sp, dv))
    warmup_bars = 10 + 1  # days_since(return(1), 10) is the deepest node
    s0 = 60
    first = s0 - math.ceil(1.5 * (warmup_bars + 1))
    chunk = _prep(
        [(s, i - first, *rest) for s, i, *rest in rows if i >= first],
        sess[first:],
        [(s, i - first, r) for s, i, r in sp if i >= first],
        [(s, i - first, c) for s, i, c in dv if i >= first],
    )
    got = _eval_all(chunk).filter(pl.col("session") >= sess[s0])
    want = full.filter(pl.col("session") >= sess[s0])
    _assert_same(got, want, "left")
