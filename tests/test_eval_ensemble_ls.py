"""D-077: a long_short rule with the same `when` on both legs trades both legs (engine side
conflict on SELECTED names), and ensemble random baselines with a long_short member are the
members' own baselines combined along the ensemble's weights path with the same seed index
(M7 §7a.3). Synthetic data only (the `test_engine` tmp-store helpers), tmp run log."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
from test_engine import START, Mkt, build, clean
from test_eval_baselines import LONG, _mkt

from trdl.config import EngineConfig, Settings
from trdl.dsl.canonical import rule_body_hash
from trdl.dsl.ensemble import load_ensemble
from trdl.dsl.parser import parse
from trdl.eval import baselines as B
from trdl.eval.ensemble import (
    PER_MEMBER_NOTE,
    EnsembleEvaluator,
    ensemble_baselines,
    replay,
    sleeve_returns,
    union_applicable,
)
from trdl.eval.runner import Evaluator
from trdl.safeguards.runlog import RunLog
from trdl.strategies import strategy_hash as strategy_hash_of
from trdl.strategies.panel import PortfolioSpec

SHA = "0" * 40

# long_short, weekly rebalance, the SAME `when: true` on both legs (P04/P05-like)
LS_SHARED = """name: ls_shared
direction: long_short
universe: price > 5 and avg_dollar_volume(20) > 5M
entry:
  when: true
  rank: return(5) desc top 3
entry_short:
  when: true
  rank: return(5) asc top 3
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: 3
  rebalance: weekly
"""

LONG_FIXED = (
    LONG.replace("  dip = 0.97 range 0.90..0.99 step 0.01\n", "")
    .replace("params:\n", "")
    .replace("sma(20) * dip", "sma(20) * 0.97")
)


@pytest.fixture
def mkt(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Mkt:
    m = _mkt()
    build(settings, m)
    monkeypatch.setenv(
        "TRDL_PERIODS_OVERRIDE",
        json.dumps({"dev": [str(m.d(START)), str(m.d(-1))], "val": ["2024-07-01", "2024-12-31"],
                    "reason": "synthetic D-077 test"}),
    )  # fmt: skip
    return m


def _ens(tmp: Path, settings: Settings, log: RunLog, texts: dict[str, str]) -> Path:
    lines = ["name: ls_pair", "members:"]
    for mid, text in texts.items():
        p = tmp / f"{mid}.trdl"
        p.write_text(text)
        lines.append(f'  {mid} = "{p}" hash "{rule_body_hash(parse(text), text)}" params ()')
    ens = tmp / "ls_pair.trdl-ens"
    ens.write_text("\n".join([*lines, "weights: equal", "rebalance: monthly", ""]))
    le = load_ensemble(ens.read_text(), root=settings.project_root)
    log.append_ensemble(le.ensemble_hash, le.canonical_text, dt.datetime.now(dt.UTC), SHA)
    return ens


def test_shared_when_long_short_rule_trades_both_legs(settings: Settings, mkt: Mkt) -> None:
    """Blocker regression through the DSL: before D-077 every name was a candidate on
    both legs, hence a `side_conflict`, and the rule traded nothing."""
    ev = Evaluator(LS_SHARED, settings, EngineConfig(), code_version=clean, eval_id="ev-d077")
    out = ev.run({}, (mkt.d(START), mkt.d(-1)))
    sides = {t.side for t in out.trades}
    assert sides == {"long", "short"}
    n_long = sum(t.side == "long" for t in out.trades)
    assert n_long >= 3 and len(out.trades) - n_long >= 3


def test_ensemble_baselines_long_short_member_combines_member_seeds(
    settings: Settings, mkt: Mkt, tmp_path: Path
) -> None:
    log = RunLog.from_settings(settings)
    ens = _ens(tmp_path, settings, log, {"a": LONG_FIXED, "b": LS_SHARED})
    ev = EnsembleEvaluator(ens, settings, runlog=log, code_version=clean)
    main = ev.run({}, "dev")
    assert all(s.trades for s in main.sleeves)
    assert not union_applicable(main)
    n0 = len(log.list_runs())
    seeds = 4
    b1 = ensemble_baselines(ev, main, seeds=seeds)
    b2 = ensemble_baselines(ev, main, seeds=seeds, log=False)
    new = log.list_runs()[n0:]
    assert {r.run_kind for r in new} == {"baseline"} and not any(r.counts_as_trial for r in new)
    assert b1.strategy_hash == main.strategy_hash
    comb = main.combination
    assert comb is not None
    e0 = float(ev.cfg.initial_cash)
    # expected: each member's own seeds (as its own baselines draw them), index i combined
    own = []
    for s in main.sleeves:
        store = s.evaluator._store(s.cfg)
        daily = _daily(s)
        own.append(B.seed_results(store, s.strategy, s.strategy, s.cfg, main.period.start,
                                  main.period.end, s.trades, daily,
                                  strategy_hash=strategy_hash_of(s.strategy, s.cfg),
                                  seeds=seeds))  # fmt: skip
    assert own[1].engines["random_select"] == "full"  # long_short → full engine
    for kind in B.RANDOM_KINDS:
        d = b1.distributions[kind]
        assert d.k == seeds and d.sharpe == b2.distributions[kind].sharpe
        assert d.notes[0] == PER_MEMBER_NOTE and d.engine == "full"
        tr = []
        for i in range(seeds):
            rets = [sleeve_returns(r.results[kind][i].equity, s.cfg.initial_cash)
                    for r, s in zip(own, main.sleeves, strict=True)]  # fmt: skip
            eq = replay(comb, rets, e0, "monthly").equity
            tr.append(eq[-1] / e0 - 1.0)
            assert d.n_trades[i] == sum(len(r.results[kind][i].trades) for r in own)
        assert d.total_return == pytest.approx(tuple(tr), rel=1e-12)
        # the long_short member's random books trade both legs
        assert any(t.side == "short" for i in range(seeds) for t in own[1].results[kind][i].trades)
    assert b1.band is not None and len(b1.band.sessions) == len(comb.sessions)


def test_member_seed_results_match_its_own_run_baselines(settings: Settings, mkt: Mkt) -> None:
    """`seed_results` draws exactly what the member's own `run_baselines` draws (both paths)."""
    for rule in (LONG_FIXED, LS_SHARED):
        ev = Evaluator(rule, settings, EngineConfig(), code_version=clean, eval_id="ev-sr",
                       cache=False)  # fmt: skip
        spec = ev.resolve((mkt.d(START), mkt.d(-1)))
        main = ev.run({}, spec)
        rep = B.run_baselines(ev, {}, spec, main=main, seeds=3, log=False)
        strat = ev.load({})
        got = B.seed_results(ev._store(ev.cfg), strat, strat, ev.cfg, spec.start, spec.end,
                             main.trades, main.daily, strategy_hash=main.strategy_hash,
                             seeds=3)  # fmt: skip
        for kind in B.RANDOM_KINDS:
            d = B.distribution(kind, got.results[kind], float(ev.cfg.initial_cash), None, None,
                               0, 0.0)  # fmt: skip
            assert d.sharpe == rep.distributions[kind].sharpe
            assert got.engines[kind] == rep.distributions[kind].engine


def test_union_applicable_only_for_one_single_side() -> None:
    class _Strat:
        def __init__(self, pf: PortfolioSpec) -> None:
            self.pf = pf

        def portfolio_spec(self) -> PortfolioSpec:
            return self.pf

    class _S:
        def __init__(self, d: str) -> None:
            kw = {"rebalance": "weekly", "top_n": 2, "top_n_short": 2} if d == "long_short" else {}
            self.strategy = _Strat(PortfolioSpec(direction=d, **kw))  # type: ignore[arg-type]

    class _M:
        def __init__(self, *dirs: str) -> None:
            self.sleeves = [_S(d) for d in dirs]

    assert union_applicable(_M("long", "long"))  # type: ignore[arg-type]
    assert union_applicable(_M("short"))  # type: ignore[arg-type]
    assert not union_applicable(_M("long", "long_short"))  # type: ignore[arg-type]
    assert not union_applicable(_M("long", "short"))  # type: ignore[arg-type]


def _daily(s):  # noqa: ANN001, ANN202
    from trdl.eval.ensemble import _sleeve_daily

    return _sleeve_daily(s)
