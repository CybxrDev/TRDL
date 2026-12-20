"""Milestone lookahead suite (M7 spec §11): every M7 feature is truncation-invariant end
to end, on synthetic data and on a few real sids.

* **T-LA-M7 (panel).** Every `rules/examples/m7/*.trdl` example (sector groups, `by=sic2`,
  `winsorize`, `coalesce`, long_short legs, `weight`, `grp`, `beta_h`, `month_return`,
  `shares_outstanding(adjusted=true)`, `eps`, the new XBRL concepts) through the T-LA-DSL
  harness of `test_dsl_lookahead` (right cuts with splits / SIC changes / filings / listings
  after the cut; left truncation with the inferred warm-up). Every registry function (incl.
  the M7 ones) is swept there already (`test_registry_function_truncation_invariance`).
* **T-LA-ENG-M7 (engine).** Every example through `simulate_store` on a synthetic store with
  SIC + XBRL tables: the events (orders, fills, resizes, hedge orders, vol scales, side
  conflicts …) and trades decided at closes ≤ c and the equity rows ≤ c are identical when
  (a) every bar after c is perturbed (±50 % prices, volume × 0.1, an added split) and every
  filing / SIC row available after c is removed, and (b) every bar and filing after c is
  removed (the run ends at c).
* **T-LA-EXE.** next_close examples: perturbing only the bars of c+1 changes fill prices at
  c+1, never which orders were decided at closes ≤ c.
* **T-CHUNK-M7.** Year chunks vs one multi-year chunk: identical `results_hash` (D-047) for
  every example (vol-scale deque, hedge, leg and resize state carried across chunks).
* **Real sids (slow).** The panel harness on a few real tickers around the 2020-08-31 AAPL /
  TSLA splits with the real EDGAR tables (read-only), and the engine on the same few sids:
  trades / equity / decisions ≤ c unchanged when bars and splits after c are removed.

Synthetic data is built in code; the real tests read `data/parquet` read-only and log nothing.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import functools
import math
import random
import re
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import test_dsl_lookahead as LA
from synth import business_days
from test_engine import (
    CFG,
    Mkt,
    assert_same_equity,
    assert_same_trades,
    build,
    clean,
    sid,
)

from trdl.config import Settings, load_settings
from trdl.data.store import Store
from trdl.dsl.indicators.events import InMemoryEventProvider
from trdl.dsl.strategy import CompiledStrategy, load_rule
from trdl.edgar.xbrl import pit_values
from trdl.engine.engine import SimState, results_hash, simulate_store

ROOT = Path(__file__).resolve().parents[1]
M7_DIR = ROOT / "rules" / "examples" / "m7"
M7_EXAMPLES = sorted(M7_DIR.glob("*.trdl"))
IDS = [p.stem for p in M7_EXAMPLES]
NEXT_CLOSE = ("tom_next_close", "overnight_hold")

# every M7 gap has an example (spec §12) — G7 is the ensemble file (test_m7_e2e)
EXPECTED = {
    "industry_reversal", "momentum_ls", "lowvol_hedged", "value_capweight",
    "momentum_voltarget", "tom_next_close", "overnight_hold", "net_issuance_adj",
    "seasonality_month", "gp_full_value",
}  # fmt: skip


def test_every_m7_example_present() -> None:
    assert set(IDS) == EXPECTED
    assert (M7_DIR / "passers_demo.trdl-ens").is_file()


# =========================================================================== T-LA-M7 (panel)


@pytest.mark.parametrize("path", M7_EXAMPLES, ids=IDS)
def test_t_la_m7_example_panel_truncation_invariance(path: Path) -> None:
    strat = load_rule(path)
    errs, info = LA._check_rule(
        strat, LA.synth_world(*LA.EX_WORLD), LA.EX_FIRST, LA.EX_CUTS, LA.EX_S0
    )
    assert errs == [], f"{path.name}: lookahead\n" + "\n".join(errs)
    assert info, f"{path.name}: vacuous comparison"


# =========================================================================== synthetic store

D = dt.date
ENG_SESS = business_days(D(2021, 3, 1), D(2024, 6, 28))
ETFS = ("SPY", "QQQ", "IWM", "DIA")
N_STOCKS = 26
ENG_LO = ENG_SESS.index(D(2023, 7, 3))  # first simulated session (≥ 450 warm-up sessions)
ENG_CUT = ENG_SESS.index(D(2024, 5, 14))  # cut c (mid-month; 32 sessions after it)
EMPTY_EVENTS = pl.DataFrame(schema={"sid": pl.String, "kind": pl.String,
                                    "available_session": pl.Date})  # fmt: skip


def stocks() -> list[str]:
    return [f"R{k:02d}" for k in range(N_STOCKS)]


def m7_market(seed: int = 3) -> Mkt:
    """4 ETFs (SPY = hedge / `of`) + 26 stocks: random walks with trends (so momentum legs and
    both long_short sides exist), splits before and after the cut, dividends."""
    rng = random.Random(seed)
    m = Mkt(list(ENG_SESS))
    for k, t in enumerate([*ETFS, *stocks()]):
        px = rng.uniform(25, 90)
        drift = 0.0004 if t in ETFS else rng.choice((-1, 1)) * rng.uniform(0.0002, 0.0015)
        sig = 0.011 if t in ETFS else rng.uniform(0.02, 0.04)
        vol = rng.uniform(1.5e6, 4e6)
        for i, d in enumerate(m.sessions):
            if i and i % 260 == 0 and t not in ETFS:
                drift = -drift  # regime flips: winners become losers (both legs trade)
            o = px * math.exp(rng.gauss(0, 0.006))
            c = o * math.exp(rng.gauss(drift, sig))
            h, lo = max(o, c) * (1 + rng.uniform(0, 0.01)), min(o, c) * (1 - rng.uniform(0, 0.01))
            m.bars.setdefault(t, {})[d] = (o, h, lo, c, vol * rng.uniform(0.7, 1.3))
            px = c
        if t in ETFS:
            m.types[t] = "ETF"
        if k % 7 == 5:  # 2:1 splits before the run, inside it before the cut, and after the cut
            at = (300, ENG_LO + 60, ENG_CUT + 9)[k % 3]
            m.splits.append((t, m.sessions[at], 1.0, 2.0))
            for d in m.sessions[at:]:
                o, h, lo, c, v = m.bars[t][d]
                m.bars[t][d] = (o / 2, h / 2, lo / 2, c / 2, v * 2)
        if k % 5 == 2:
            for at in (ENG_LO - 40, ENG_LO + 90, ENG_CUT + 6):
                d = m.sessions[at]
                m.divs.append((t, d, round(m.bars[t][d][3] * 0.008, 2), "USD"))
    return m


def sic_tables(cal: list[dt.date], cut: dt.date | None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """`sic_history` (cik = sid): a SIC per stock from the start, a change for some inside
    the run and some after the cut; one stock only has today's SIC (hindsight → null in strict
    mode); ETFs have none."""
    hist, now = [], []
    for k, t in enumerate(stocks()):
        code = 2000 + 100 * (k % 6) + k % 4
        if k != 3:
            hist.append((sid(t), code, cal[0]))
        if k % 6 == 1:
            hist.append((sid(t), 3800 + k % 4, cal[ENG_LO + 30 + k]))
        if k % 6 == 4:
            hist.append((sid(t), 7300 + k % 4, cal[ENG_CUT + 2]))
        now.append((sid(t), str(code)))
    h = pl.DataFrame(hist, schema={"cik": pl.String, "sic": pl.Int32,
                                   "available_session": pl.Date}, orient="row")  # fmt: skip
    if cut is not None:
        h = h.filter(pl.col("available_session") <= cut)
    return h, pl.DataFrame(now, schema={"cik": pl.String, "sic": pl.String}, orient="row")


@functools.cache
def xbrl_facts(seed: int = 11) -> pl.DataFrame:
    """Quarterly filings (every 63 sessions, staggered) per stock: the last 6 quarters of every
    flow concept used by the examples (incl. the M7 ones and `eps_diluted`), balance instants
    and a share count (with net issuance / buybacks), restated in later filings."""
    rng = random.Random(seed)
    rows = []
    cal = ENG_SESS
    for k, t in enumerate(stocks()):
        s = sid(t)
        shares = rng.uniform(2e7, 9e7)
        growth = rng.uniform(-0.03, 0.04)
        for j in range(5 + 2 * k, len(cal), 63):
            avail = cal[j]
            q_end = avail - dt.timedelta(days=35 + k % 9)
            for q in range(6):
                e = q_end - dt.timedelta(days=91 * q)
                st = e - dt.timedelta(days=90)
                rev = rng.uniform(200, 900) * 1e6
                for key, v in (("revenue", rev), ("cost_of_revenue", rev * rng.uniform(0.4, 0.8)),
                               ("gross_profit", rev * rng.uniform(0.2, 0.6)),
                               ("gross_profit_full", rev * rng.uniform(0.2, 0.6)),
                               ("net_income", rev * rng.uniform(-0.05, 0.2)),
                               ("operating_cash_flow", rev * rng.uniform(0.0, 0.25)),
                               ("buybacks", rev * rng.uniform(0, 0.05)),
                               ("rnd", rev * rng.uniform(0, 0.1)),
                               ("eps_diluted", rng.uniform(-0.2, 1.5))):  # fmt: skip
                    rows.append((s, key, st, e, v, f"{s}-{j}", avail))
                for key in ("total_assets", "total_liabilities", "book_equity"):
                    rows.append((s, key, None, e, rng.uniform(1, 9) * 1e9, f"{s}-{j}", avail))
            shares *= 1 + growth
            rows.append((s, "shares_outstanding", None, q_end, shares, f"{s}-{j}", avail))
    return pl.DataFrame(
        rows, orient="row",
        schema={"cik": pl.String, "key": pl.String, "start": pl.Date, "end": pl.Date,
                "value": pl.Float64, "accn": pl.String, "available_session": pl.Date},
    ).with_columns(pl.lit(None, pl.Datetime("us", "America/New_York")).alias("acceptance_et")).sort(
        "cik", "key", "available_session", "acceptance_et", "accn", "end"
    )  # fmt: skip


def provider(m: Mkt, cut: dt.date | None = None) -> InMemoryEventProvider:
    """SIC + XBRL as known at `cut` (None = everything): rows available after it removed."""
    facts = xbrl_facts()
    if cut is not None:
        facts = facts.filter(pl.col("available_session") <= cut)
    hist, now = sic_tables(ENG_SESS, cut)
    return InMemoryEventProvider(EMPTY_EVENTS, m.sessions, sic_history=hist, sic_now=now,
                                 xbrl=pit_values(facts))  # fmt: skip


def strat_for(path: Path, m: Mkt, cut: dt.date | None = None) -> CompiledStrategy:
    strat = load_rule(path)
    strat.plan.event_provider = provider(m, cut)
    return strat


def scratch(tmp: Path, name: str, settings: Settings) -> Settings:
    return load_settings(env_file=tmp / "empty.env",
                         environ={"TRDL_RAW_ROOT": str(settings.raw_root),
                                  "TRDL_DATA_DIR": str(tmp / name)})  # fmt: skip


def run_m7(settings: Settings, m: Mkt, strat: Any, *, single_chunk: bool = False) -> SimState:
    build(settings, m)
    st = Store(settings, code_version=clean)
    lo, hi = m.sessions[ENG_LO], m.sessions[-1]
    if not single_chunk:
        return simulate_store(st, strat, CFG, lo, hi)[0]
    cal = st.sessions()
    own = tuple(d for d in cal if lo <= d <= hi)
    warm = tuple(d for d in cal if d < lo)
    assert len({d.year for d in own}) == 2
    big = st._load_chunk(0, lo, hi, own, warm, CFG.dividend_min_factor)
    return simulate_store(st, strat, CFG, lo, hi, chunks=[big])[0]


def perturbed_after(m: Mkt, cut_i: int) -> Mkt:
    """±50 % prices and volume × 0.1 on every bar after the cut, plus a 3:1 split."""
    p = Mkt(list(m.sessions), {t: dict(b) for t, b in m.bars.items()}, list(m.splits),
            list(m.divs), types=dict(m.types))  # fmt: skip
    cut = m.sessions[cut_i]
    for k, (_t, bs) in enumerate(sorted(p.bars.items())):
        f = 1.5 if k % 2 else 0.5
        for d in [d for d in bs if d > cut]:
            o, h, lo, c, v = bs[d]
            bs[d] = (o * f, h * f, lo * f, c * f, v * 0.1)
    t0 = stocks()[0]
    p.splits.append((t0, m.sessions[cut_i + 4], 1.0, 3.0))
    for d in m.sessions[cut_i + 4 :]:
        o, h, lo, c, v = p.bars[t0][d]
        p.bars[t0][d] = (o / 3, h / 3, lo / 3, c / 3, v * 3)
    return p


def truncated_at(m: Mkt, cut_i: int) -> Mkt:
    cut = m.sessions[cut_i]
    return Mkt(
        m.sessions[: cut_i + 1],
        {t: {d: b for d, b in bs.items() if d <= cut} for t, bs in m.bars.items()},
        [s for s in m.splits if s[1] <= cut], [x for x in m.divs if x[1] <= cut],
        types=dict(m.types),
    )  # fmt: skip


END_OF_PERIOD = ("pending_dropped_end_of_period", "resize_dropped_end_of_period",
                 "hedge_order_dropped_end_of_period", "end_of_period_stale")  # fmt: skip


_FLOAT = re.compile(r"-?\d+\.\d+(?:e[-+]?\d+)?")


def _approx(detail: str) -> str:
    """Floats in an event detail at 10 significant digits: β, weights and targets come from
    back-adjusted series that a later corporate action rescales in the last bits (D-026);
    the decision (shares, sids, reasons) must be identical."""
    return _FLOAT.sub(lambda x: f"{float(x.group()):.10g}", detail)


def decided(st: SimState, cut: dt.date) -> list[tuple]:
    """Every engine/portfolio event of sessions ≤ cut (orders, fills, resizes, hedge orders,
    vol scales, side conflicts, sector limits …), minus end-of-period bookkeeping."""
    return [(e.session, e.sid, e.event, _approx(e.detail)) for e in st.events
            if e.session <= cut and e.event not in END_OF_PERIOD]  # fmt: skip


def closed_by(st: SimState, cut: dt.date) -> list:
    return [t for t in st.trades if t.exit_session <= cut and t.exit_reason != "end_of_period"]


@functools.cache
def _market() -> Mkt:
    return m7_market()


@functools.cache
def _baseline(path: Path, tmp: Path) -> SimState:
    m = _market()
    return run_m7(scratch(tmp, f"full-{path.stem}", _settings_for(tmp)), m, strat_for(path, m))


def _settings_for(tmp: Path) -> Settings:
    raw = tmp / "raw"
    raw.mkdir(exist_ok=True)
    return load_settings(
        env_file=tmp / "empty.env",
        environ={"TRDL_RAW_ROOT": str(raw), "TRDL_DATA_DIR": str(tmp / "d0")},
    )


@pytest.fixture(scope="module")
def eng_tmp(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("m7eng")


def full_run(path: Path, eng_tmp: Path) -> SimState:
    st = _baseline(path, eng_tmp)
    assert st.trades, f"{path.stem}: no trades on the synthetic store (vacuous)"
    return st


# =========================================================================== T-LA-ENG-M7


FEATURE_EVENTS = {  # each example exercises its feature on the synthetic store
    "industry_reversal": "sector_limited",
    "momentum_ls": "side=short",
    "lowvol_hedged": "hedge_order",
    "value_capweight": "entry",  # cap weights self-rebalance: resizes are rare (see voltarget)
    "momentum_voltarget": "vol_scale",
    "tom_next_close": "venue=close",
    "overnight_hold": "venue=close",
}


def _feature_seen(path: Path, st: SimState, cut: dt.date) -> bool:
    key = FEATURE_EVENTS.get(path.stem)
    if key is None:
        return True
    return any(key in e[2] or key in e[3] for e in decided(st, cut))


@pytest.mark.parametrize("path", M7_EXAMPLES, ids=IDS)
def test_t_la_eng_m7_perturbed_future(path: Path, eng_tmp: Path) -> None:
    """Bars after c perturbed (±50 %, volume × 0.1, an added split) and filings / SIC rows
    available after c removed: everything decided at closes ≤ c is unchanged."""
    m, cut = _market(), ENG_SESS[ENG_CUT]
    a = full_run(path, eng_tmp)
    p = perturbed_after(m, ENG_CUT)
    b = run_m7(scratch(eng_tmp, f"pert-{path.stem}", _settings_for(eng_tmp)), p,
               strat_for(path, p, cut))  # fmt: skip
    assert _feature_seen(path, a, cut), f"{path.stem}: feature never exercised before the cut"
    assert decided(a, cut) == decided(b, cut)
    assert_same_trades(closed_by(a, cut), closed_by(b, cut))
    assert_same_equity([r for r in a.equity if r.session <= cut],
                       [r for r in b.equity if r.session <= cut])  # fmt: skip
    for x, y in zip([r for r in a.equity if r.session <= cut],
                    [r for r in b.equity if r.session <= cut], strict=True):  # fmt: skip
        assert (x.vol_scale, x.hedge_value) == (y.vol_scale, y.hedge_value)
    # entries decided at the close of c (filled at c+1) are the same orders
    side = {(t.sid, t.signal_session, t.side) for t in a.trades if t.signal_session <= cut}
    assert side == {(t.sid, t.signal_session, t.side) for t in b.trades
                    if t.signal_session <= cut}  # fmt: skip


@pytest.mark.slow
@pytest.mark.parametrize("path", M7_EXAMPLES, ids=IDS)
def test_t_la_eng_m7_truncated_future(path: Path, eng_tmp: Path) -> None:
    """All bars, corporate actions, filings and SIC rows after c removed (the run ends at c):
    the decisions, closed trades and equity rows before c are unchanged."""
    m, cut = _market(), ENG_SESS[ENG_CUT]
    a = full_run(path, eng_tmp)
    t = truncated_at(m, ENG_CUT)
    b = run_m7(scratch(eng_tmp, f"trunc-{path.stem}", _settings_for(eng_tmp)), t,
               strat_for(path, t, cut))  # fmt: skip
    before = lambda st: [e for e in decided(st, cut) if e[0] < cut]  # noqa: E731 (c: finish)
    assert before(a) == before(b)
    assert_same_trades(closed_by(a, cut), closed_by(b, cut))
    assert_same_equity([r for r in a.equity if r.session < cut],
                       [r for r in b.equity if r.session < cut])  # fmt: skip


@pytest.mark.parametrize("path", [p for p in M7_EXAMPLES if p.stem in NEXT_CLOSE],
                         ids=list(NEXT_CLOSE)[::-1])  # fmt: skip
def test_t_la_exe_next_close_perturbing_t1_changes_fill_prices_only(
    path: Path, eng_tmp: Path
) -> None:
    """T-LA-EXE: every bar of c+1 × 1.3: orders decided at closes ≤ c are the same; the fills
    at c+1 move (fill price = the c+1 close), never which orders exist."""
    m, cut, nxt = _market(), ENG_SESS[ENG_CUT], ENG_SESS[ENG_CUT + 1]
    a = full_run(path, eng_tmp)
    p = Mkt(list(m.sessions), {t: dict(b) for t, b in m.bars.items()}, list(m.splits),
            list(m.divs), types=dict(m.types))  # fmt: skip
    for bs in p.bars.values():
        if nxt in bs:
            o, h, lo, c, v = bs[nxt]
            bs[nxt] = (o * 1.3, h * 1.3, lo * 1.3, c * 1.3, v)
    b = run_m7(scratch(eng_tmp, f"exe-{path.stem}", _settings_for(eng_tmp)), p,
               strat_for(path, p))  # fmt: skip
    assert decided(a, cut) == decided(b, cut)
    orders = lambda st: sorted((t.sid, t.signal_session, t.entry_session)  # noqa: E731
                               for t in st.trades if t.signal_session <= cut)  # fmt: skip
    assert orders(a) == orders(b)
    filled = [t for t in a.trades if t.entry_session == nxt]
    if filled:  # a close fill at c+1 is priced at the (perturbed) c+1 close
        other = {(t.sid, t.signal_session): t for t in b.trades}
        for t in filled:
            u = other[(t.sid, t.signal_session)]
            assert u.entry_open_raw == pytest.approx(t.entry_open_raw * 1.3)


# =========================================================================== T-CHUNK-M7


# state carried across chunks in the default suite: two legs, the hedge, the vol-scale deque
CHUNK_FAST = ("momentum_ls", "lowvol_hedged", "momentum_voltarget")
CHUNK_CASES = [pytest.param(p, id=p.stem, marks=() if p.stem in CHUNK_FAST else pytest.mark.slow)
               for p in M7_EXAMPLES]  # fmt: skip


@pytest.mark.parametrize("path", CHUNK_CASES)
def test_t_chunk_m7_year_chunks_equal_one_chunk(path: Path, eng_tmp: Path) -> None:
    m = _market()
    a = full_run(path, eng_tmp)
    b = run_m7(scratch(eng_tmp, f"one-{path.stem}", _settings_for(eng_tmp)), m,
               strat_for(path, m), single_chunk=True)  # fmt: skip
    assert results_hash(a) == results_hash(b)
    assert [dataclasses.astuple(r) for r in a.equity] == [dataclasses.astuple(r) for r in b.equity]


# =========================================================================== real sids (slow)


def _edgar(cal: list[dt.date]) -> Any:
    from trdl.edgar.provider import EdgarEventProvider

    return EdgarEventProvider(ROOT / "data" / "parquet" / "edgar", cal)


@functools.cache
def _real_m7_case(lo: dt.date, first: dt.date, hi: dt.date, cut_splits: bool) -> LA.Case:
    """`LA._real_case` plus the engine's split/suspect context (`engine.panel_context`) and the
    real EDGAR tables (SIC history, XBRL values; read-only). A chunk that starts later than
    the data start gets the split / suspect history of the long chunk ≤ hi (the engine's
    `Store.ca_history` ∪ own tables, restatement follow-up)."""
    from trdl.engine.engine import panel_context

    base = LA._real_store()
    assert base is not None
    st = _M7Sids(base, hi if cut_splits else None)
    cal = [d for d in st.sessions() if lo <= d <= hi]
    own = tuple(d for d in cal if d >= first)
    warm = tuple(d for d in cal if d < first)
    chunk = st._load_chunk(hi.year, own[0], hi, own, warm, CFG.dividend_min_factor)
    from trdl.engine.engine import SimInputs

    inputs = SimInputs.from_chunk(chunk, CFG)
    frame = inputs.frame
    assert frame is not None
    ctx = dataclasses.replace(panel_context(inputs), event_provider=_edgar(cal))
    if lo != REAL_LO:
        long = _real_m7_case(REAL_LO, first, hi, cut_splits).ctx
        ctx = dataclasses.replace(ctx, splits=long.splits, suspects=long.suspects)
    return LA.Case(frame, ctx)


REAL_LO = dt.date(2018, 1, 2)  # ≥ the longest M7 example warm-up (450 sessions) before 2020
# `LA.REAL_TICKERS` plus peers in the same 2-digit SIC industries, so `by=sic2` groups reach the
# `xs_zscore` minimum group size (3) and the grouped ranks are informative
REAL_M7_TICKERS = (*LA.REAL_TICKERS, "QQQ", "ORCL", "ADBE", "INTC", "AMD", "CVX", "GM", "F")


class _M7Sids(LA._FewSids):
    def _scan_bars(self, first: dt.date, last: dt.date) -> pl.DataFrame:
        return Store._scan_bars(self, first, last).filter(pl.col("ticker").is_in(REAL_M7_TICKERS))


@pytest.mark.slow
@pytest.mark.parametrize("path", M7_EXAMPLES, ids=IDS)
def test_t_la_m7_real_sids_panel(path: Path) -> None:
    """Every M7 example on a few real tickers (`REAL_M7_TICKERS`: SPY, AAPL, TSLA, …) around the
    2020-08-31 AAPL/TSLA splits: right cuts with the splits after the cut removed, and left
    truncation with the inferred warm-up, real SIC/XBRL as of each row."""
    base = LA._real_store()
    if base is None or not (ROOT / "data/parquet/edgar/xbrl_values.parquet").is_file():
        pytest.skip("no derived data store / EDGAR tables under data/parquet")
    strat = load_rule(path)
    full = LA.panel_of(strat, _real_m7_case(REAL_LO, LA.REAL_FIRST, LA.REAL_END, False))
    errs, info = [], False
    for c in LA.REAL_CUTS:
        got = LA.panel_of(strat, _real_m7_case(REAL_LO, LA.REAL_FIRST, c, True))
        errs += [f"cut {c}: {m}" for m in LA.diff(got, full.filter(pl.col("session") <= c))]
        info |= LA.informative(got.filter(pl.col("session") >= LA.REAL_FIRST))
    cal = base.sessions()
    w0 = cal[cal.index(LA.REAL_S0) - strat.warmup_sessions]
    got = LA.panel_of(strat, _real_m7_case(w0, LA.REAL_S0, LA.REAL_END, False))
    want = LA.panel_of(strat, _real_m7_case(REAL_LO, LA.REAL_S0, LA.REAL_END, False))
    after = pl.col("session") >= LA.REAL_S0
    errs += [f"left: {m}" for m in LA.diff(got.filter(after), want.filter(after))]
    assert errs == [], f"{path.name}: lookahead on real sids\n" + "\n".join(errs)
    assert info or path.stem in REAL_VACUOUS_OK, f"{path.name}: vacuous on real sids"


# examples whose filters exclude the 7 tickers in 2020 (documented, not a lookahead check gap:
# the synthetic suite covers them)
REAL_VACUOUS_OK: set[str] = set()


@pytest.mark.slow
@pytest.mark.parametrize("path", M7_EXAMPLES, ids=IDS)
def test_t_la_eng_m7_real_sids(path: Path) -> None:
    """The engine on the same real tickers for 2020: a run that ends at the cut 2020-08-28
    (bars, splits and dividends after it absent — the AAPL/TSLA splits of 08-31 included)
    decides, trades and marks exactly what the full-year run did before the cut."""
    base = LA._real_store()
    if base is None or not (ROOT / "data/parquet/edgar/xbrl_values.parquet").is_file():
        pytest.skip("no derived data store / EDGAR tables under data/parquet")
    cut = LA.REAL_CUTS[0]

    class _Cut(_M7Sids):
        def _scan_bars(self, first: dt.date, last: dt.date) -> pl.DataFrame:
            return super()._scan_bars(first, last).filter(pl.col("session") <= cut)

    def run(st: Store, end: dt.date) -> SimState:
        strat = load_rule(path)
        strat.plan.event_provider = _edgar(st.sessions())
        return simulate_store(st, strat, CFG, LA.REAL_FIRST, end)[0]

    a = run(_M7Sids(base, None), LA.REAL_END)
    b = run(_Cut(base, cut), cut)
    before = lambda st: [e for e in decided(st, cut) if e[0] < cut]  # noqa: E731
    assert any(e[2] == "entry" for e in before(a)), f"{path.stem}: no entry before the cut"
    assert before(a) == before(b)
    assert_same_trades(closed_by(a, cut), closed_by(b, cut))
    assert_same_equity([r for r in a.equity if r.session < cut],
                       [r for r in b.equity if r.session < cut])  # fmt: skip
