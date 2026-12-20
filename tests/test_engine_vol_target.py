"""Engine: portfolio volatility targeting (spec M7 §6.2, P-M7-5).

`overlay.VolScaler` by hand (σ, warm-up, zero-gross skip, cap, chunked feed), and the engine
wiring with scripted v3 panels on synthetic stores: the scale at a rebalance close equals the
hand-computed value from the equity rows ≤ t (window inclusive of t, nothing later), warm-up
scale 1, the cap `max_gross/base_gross`, `vol_scale` resizes, `equity.csv` columns only when
used, chunk invariance, a T-LA-ENG-M7 case and a compiled DSL rule end to end."""

from __future__ import annotations

import dataclasses
import math
import pickle
import statistics
from pathlib import Path
from typing import Any

import pytest
from test_engine import (
    LA_SESS,
    Mkt,
    assert_same_equity,
    assert_same_trades,
    events,
    random_mkt,
    run,
)
from test_engine_panel import one_chunk
from test_engine_reweight import WPanel, _random_script

from trdl.config import Settings
from trdl.dsl.strategy import load_rule
from trdl.engine.engine import Plan, equity_csv_bytes, results_hash
from trdl.engine.overlay import VolScaler
from trdl.strategies.panel import ExitSpec, PortfolioSpec, SizingSpec, VolTargetSpec

EQ = SizingSpec("equal")
VT = VolTargetSpec(0.10, 10)  # min_obs = 5
PF = PortfolioSpec(max_positions=4, max_position=1.0, rebalance="weekly", top_n=4,
                   hold_rank=5, vol_target=VT, reweight_band=0.05)  # fmt: skip


def strat(m: Mkt, pf: PortfolioSpec = PF, sz: SizingSpec = EQ) -> WPanel:
    script = _random_script(m, weights=sz.kind == "weight")
    return WPanel(script, pf, sz, ex=ExitSpec(stop_pct=0.25))


# ----------------------------------------------------------------------- VolScaler


def test_scaler_hand_computed_sigma_and_scale() -> None:
    v = VolScaler(4, 2)
    v.update(1.0, 100.0)  # +1 %
    assert v.scale(0.1, 3.0) == (1.0, None)  # 1 < min_obs: warm-up
    v.update(-2.0, 100.0)
    v.update(5.0, 0.0)  # G_{d-1} = 0: skipped
    v.update(3.0, None)  # no previous close: skipped
    assert list(v.returns) == [0.01, -0.02]
    sigma = statistics.stdev([0.01, -0.02]) * math.sqrt(252)
    assert v.realised_vol() == pytest.approx(sigma)
    s, got = v.scale(0.10, 3.0)
    assert got == pytest.approx(sigma) and s == pytest.approx(0.10 / sigma)
    assert v.scale(100.0, 1.5) == (1.5, got)  # capped at max_gross/base_gross
    for x in (0.01, 0.02, 0.03):
        v.update(x * 50, 50.0)
    assert list(v.returns) == pytest.approx([-0.02, 0.01, 0.02, 0.03])  # fixed-length window


def test_scaler_chunked_feed_and_pickle_are_identical() -> None:
    xs = [(math.sin(k) * 3, 100.0 + k) for k in range(40)]
    one = VolScaler(10, 5)
    for p, g in xs:
        one.update(p, g)
    two = VolScaler(10, 5)
    for p, g in xs[:17]:
        two.update(p, g)
    two = pickle.loads(pickle.dumps(two))  # carried across a chunk boundary
    for p, g in xs[17:]:
        two.update(p, g)
    assert list(one.returns) == list(two.returns) and one.scale(0.1, 2) == two.scale(0.1, 2)
    assert two.returns.maxlen == 10
    with pytest.raises(ValueError):
        VolScaler(10, 11)


def test_cap_ratio_is_max_gross_over_base_gross() -> None:
    def plan(pf: PortfolioSpec, sz: SizingSpec = EQ) -> Plan:
        return Plan.of(WPanel({}, pf, sz))

    assert plan(PF).vol_cap_ratio() == pytest.approx(1.0)
    assert plan(dataclasses.replace(PF, max_gross=1.5)).vol_cap_ratio() == pytest.approx(1.5)
    fixed = SizingSpec("fixed", fraction=0.1)  # base 4 × 10 % = 40 %
    assert plan(PF, fixed).vol_cap_ratio() == pytest.approx(2.5)
    w = dataclasses.replace(PF, max_gross=1.5)
    assert plan(w, SizingSpec("weight")).vol_cap_ratio() == pytest.approx(1.0)


# ----------------------------------------------------------------------- engine


def _expected(st: Any, t_idx: int, vt: VolTargetSpec, cap: float) -> tuple[float, float | None]:
    """Hand computation from the equity rows ≤ t: u_d = ΔE_d / G_{d-1}, skip G = 0."""
    rows = st.equity[: t_idx + 1]
    u = [(b.equity - a.equity) / a.gross_value for a, b in zip(rows, rows[1:], strict=False)
         if a.gross_value > 0][-vt.window :]  # fmt: skip
    assert vt.min_obs is not None
    if len(u) < vt.min_obs:
        return 1.0, None
    sigma = statistics.stdev(u) * math.sqrt(252)
    return min(cap, vt.target / sigma), sigma


def test_scale_matches_hand_computation_at_each_rebalance(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=3)
    st = run(settings, m, strat(m))
    cap = Plan.of(strat(m)).vol_cap_ratio()
    decided = [e for e in st.events if e.event in ("vol_scale", "vol_scale_warmup")]
    assert len(decided) > 20 and st.counters["vol_scale_warmup"] >= 1
    idx = {r.session: k for k, r in enumerate(st.equity)}
    scales = set()
    for e in decided:
        s, sigma = _expected(st, idx[e.session], VT, cap)
        row = st.equity[idx[e.session]]
        assert row.vol_scale == pytest.approx(s, rel=1e-12)
        if sigma is None:
            assert e.event == "vol_scale_warmup" and row.vol_scale == 1.0
        else:
            assert row.realised_vol == pytest.approx(sigma, rel=1e-12)
        scales.add(round(s, 6))
    assert len(scales) > 3 and min(scales) < 1.0  # the scale moves and de-levers
    assert any(r.reason == "vol_scale" for r in st.portfolio.resizes)
    head = equity_csv_bytes(st.equity).split(b"\n")[0]
    assert head.endswith(b",vol_scale,realised_vol")


def test_entries_and_targets_are_scaled(settings: Settings) -> None:
    """The first post-warm-up rebalance sizes entries at s·(1/N)·equity and resizes the
    continuing ones toward it (band 5 %)."""
    m = random_mkt(LA_SESS, seed=3)
    st = run(settings, m, strat(m))
    first = next(e for e in st.events if e.event == "vol_scale")
    s = next(r.vol_scale for r in st.equity if r.session == first.session)
    eq = next(r.equity for r in st.equity if r.session == first.session)
    target = s * 0.25 * eq
    for e in events(st, "resize_order"):
        if e.session == first.session:
            assert f"target={target!r}" in e.detail
    new = [t for t in st.trades if t.signal_session == first.session]
    for t in new:
        assert abs(t.shares_entry * t.entry_open_raw) == pytest.approx(target, rel=0.1)


def test_high_target_hits_the_cap(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=3)
    pf = dataclasses.replace(PF, max_gross=2.0, vol_target=VolTargetSpec(50.0, 10))
    st = run(settings, m, strat(m, pf))
    post = [r for r in st.equity if r.realised_vol is not None and r.vol_scale != 1.0]
    assert post and {r.vol_scale for r in post} == {2.0}
    # targets at the cap: 2 × 1/4 of equity (a long-only book stays cash-limited at 100 %)
    eq = {r.session: r.equity for r in st.equity}
    orders = [e for e in events(st, "resize_order") if e.session in {r.session for r in post}]
    assert orders
    for e in orders:
        assert f"target={0.5 * eq[e.session]!r}" in e.detail


def test_warmup_scale_is_one(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=3)
    pf = dataclasses.replace(PF, vol_target=VolTargetSpec(0.10, 2000))  # never warm
    st = run(settings, m, strat(m, pf))
    assert {r.vol_scale for r in st.equity} == {1.0}
    assert {r.realised_vol for r in st.equity} == {None}
    assert not [r for r in st.portfolio.resizes if r.reason == "vol_scale"]
    assert st.counters["vol_scale_warmup"] == len(events(st, "vol_scale_warmup")) > 0


def test_without_vol_target_equity_csv_has_no_vol_columns(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=3)
    pf = dataclasses.replace(PF, vol_target=None, reweight=True)
    st = run(settings, m, strat(m, pf))
    assert {r.vol_scale for r in st.equity} == {None}
    assert b"vol_scale" not in equity_csv_bytes(st.equity)
    assert st.counters["vol_scale_warmup"] == 0


def test_chunk_boundary_inside_window_gives_identical_scale(settings: Settings) -> None:
    m = random_mkt(LA_SESS, seed=11)
    s = strat(m, sz=SizingSpec("weight"))
    yearly, single = one_chunk(settings, m, s)
    assert any(r.session.year == 2024 and r.realised_vol is not None for r in yearly.equity)
    assert [(r.vol_scale, r.realised_vol) for r in yearly.equity] == [
        (r.vol_scale, r.realised_vol) for r in single.equity
    ]
    assert_same_trades(yearly.trades, single.trades)
    assert results_hash(yearly) == results_hash(single)


def test_t_la_eng_m7_perturbing_after_t_keeps_scale(tmp_path: Path, settings: Settings) -> None:
    """Window inclusive of the decision close t and nothing later: perturbing every bar
    after t (incl. t+1, an added split) leaves every scale, order and equity row ≤ t."""
    from trdl.config import load_settings

    base = random_mkt(LA_SESS, seed=5)
    cut_i = 160
    cut = base.d(cut_i)
    pert = Mkt(list(base.sessions), {t: dict(b) for t, b in base.bars.items()},
               list(base.splits), list(base.divs))  # fmt: skip
    for k, (_t, bs) in enumerate(sorted(pert.bars.items())):
        f = 1.5 if k % 2 else 0.5
        for d in [d for d in bs if d > cut]:
            o, h, lo, c, v = bs[d]
            bs[d] = (o * f, h * f, lo * f, c * f, v * 0.1)
    t0 = sorted(pert.bars)[0]
    pert.splits.append((t0, base.d(cut_i + 3), 1.0, 2.0))
    for d in base.sessions[cut_i + 3 :]:
        o, h, lo, c, v = pert.bars[t0][d]
        pert.bars[t0][d] = (o / 2, h / 2, lo / 2, c / 2, v * 2)
    s = strat(base)
    a = run(settings, base, s)
    s2 = load_settings(
        env_file=tmp_path / "empty.env",
        environ={"TRDL_RAW_ROOT": str(settings.raw_root), "TRDL_DATA_DIR": str(tmp_path / "d2")},
    )
    b = run(s2, pert, s)

    def decided(st: Any) -> list[tuple]:
        keep = ("vol_scale", "vol_scale_warmup", "resize_order", "rebalance_out", "entry")
        return [(e.session, e.sid, e.event, e.detail) for e in st.events
                if e.session <= cut and e.event in keep]  # fmt: skip

    assert any(e[2] == "vol_scale" for e in decided(a))
    assert decided(a) == decided(b)
    ra = [r for r in a.equity if r.session <= cut]
    rb = [r for r in b.equity if r.session <= cut]
    assert_same_equity(ra, rb)
    assert [(r.vol_scale, r.realised_vol) for r in ra] == [
        (r.vol_scale, r.realised_vol) for r in rb
    ]
    assert_same_trades([t for t in a.trades if t.exit_session <= cut],
                       [t for t in b.trades if t.exit_session <= cut])  # fmt: skip


VOL_RULE = """name: m719_e2e
universe:
  where: close > 5
entry:
  when: close > 0
  rank: return(10) desc top 4
exit:
  stop: 20%
size: equal weight
portfolio:
  max_positions: 4
  max_position: 50%
  max_gross: 150%
  rebalance: weekly
  vol_target: 15% using 20
"""


def test_compiled_vol_target_end_to_end(settings: Settings) -> None:
    rule = load_rule(VOL_RULE)
    assert rule.portfolio_spec().vol_target == VolTargetSpec(0.15, 20)
    m = random_mkt(LA_SESS, seed=9)
    yearly, single = one_chunk(settings, m, rule)
    assert results_hash(yearly) == results_hash(single)
    assert events(yearly, "vol_scale") and events(yearly, "vol_scale_warmup")
    assert any(r.reason == "vol_scale" for r in yearly.portfolio.resizes)
