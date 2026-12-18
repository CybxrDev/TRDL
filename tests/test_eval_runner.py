"""Evaluator: holdout refusal, panel/inputs cache (T-CACHE-1), variants, eval_id tagging,
workers=1 vs 2. Synthetic data only (the `test_engine` tmp-store helpers)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import warnings
from pathlib import Path

import pytest
from test_engine import HO_SESS, LA_SESS, START, build, clean, random_mkt

from trdl.cli import main
from trdl.config import EngineConfig, Settings
from trdl.data.store import Store
from trdl.dsl.strategy import CompiledStrategy, load_rule
from trdl.engine import costs
from trdl.engine.engine import SimInputs, run_backtest
from trdl.eval import cache as C
from trdl.eval.runner import (
    VARIANTS,
    Evaluator,
    RunJob,
    scale_costs,
    variant_config,
)
from trdl.safeguards.holdout import HoldoutError
from trdl.safeguards.periods import PeriodSpec
from trdl.safeguards.runlog import RunLog

D = dt.date

SMA_DIP = """name: sma_dip_test
params:
  dip = 0.95 range 0.90..0.98 step 0.01
  tp  = 6%   range 4%..10% step 1%
  sl  = 3%   range 2%..5% step 0.5%
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close < sma(20) * dip
  rank by close / sma(20) asc
exit: gain > tp or loss > sl or held >= 5d
size: 10% of equity
portfolio:
  max_positions: 10
"""


@pytest.fixture
def mkt(settings: Settings):
    m = random_mkt(LA_SESS, seed=11)
    build(settings, m)
    return m


def _period(m) -> tuple[dt.date, dt.date]:
    return (m.d(START), m.d(-1))


def _ev(settings: Settings, **kw) -> Evaluator:
    kw.setdefault("eval_id", "ev-test")
    return Evaluator(SMA_DIP, settings, EngineConfig(), code_version=clean, **kw)


# --------------------------------------------------------------------------- holdout


def test_refuses_any_period_touching_holdout_outside_flow(settings: Settings) -> None:
    m = random_mkt(HO_SESS, n=3, seed=1)
    build(settings, m)
    ev = _ev(settings)
    for period in ("holdout", (D(2024, 10, 1), D(2025, 1, 2)), (D(2025, 1, 2), D(2025, 2, 3))):
        with pytest.raises(HoldoutError, match="touches the holdout"):
            ev.run({}, period)
    forged = PeriodSpec("custom", D(2024, 12, 1), D(2025, 1, 10), touches_holdout=False)
    with pytest.raises(HoldoutError):
        ev.run({}, forged)
    assert RunLog.from_settings(settings).list_runs() == []  # refused before any run/read
    assert not (settings.data_dir / "cache" / "inputs").exists()
    # research / dev / val resolve without touching the holdout
    assert ev.resolve("research").name == "research"
    assert ev.resolve("research").end == D(2024, 12, 31)
    assert not ev.resolve("val").touches_holdout


# --------------------------------------------------------------------------- cache


def _count_prepare(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls = [0]
    orig = CompiledStrategy._prepare

    def counted(self, chunk, ctx, *, state_inputs):
        calls[0] += 1
        return orig(self, chunk, ctx, state_inputs=state_inputs)

    monkeypatch.setattr(CompiledStrategy, "_prepare", counted)
    return calls


def test_t_cache_1_exit_param_reuses_panel_feature_param_recomputes(
    settings: Settings, mkt, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_prepare(monkeypatch)
    ev = _ev(settings)
    a = ev.run({}, _period(mkt))
    assert len(a.trades) >= 5, "test needs trades"
    assert a.cache == {"inputs_miss": 2, "panel_miss": 2} and calls[0] == 2  # two year chunks
    b = ev.run({"tp": 0.08, "sl": 0.02}, _period(mkt))  # exit-only params
    assert calls[0] == 2, "exit-only param change must not call prepare"
    assert b.cache == {"inputs_hit": 2, "panel_hit": 2}
    assert b.results_hash != a.results_hash
    c = ev.run({"dip": 0.93}, _period(mkt))  # feature param
    assert calls[0] == 4 and c.cache == {"inputs_hit": 2, "panel_miss": 2}
    again = ev.run({}, _period(mkt))
    assert again.results_hash == a.results_hash and calls[0] == 4

    # identical without the cache, and identical to a plain run_backtest
    plain = _ev(settings, cache=False)
    for params, out in (({}, a), ({"tp": 0.08, "sl": 0.02}, b), ({"dip": 0.93}, c)):
        assert plain.run(params, _period(mkt)).results_hash == out.results_hash
    ref = run_backtest(load_rule(SMA_DIP), _period(mkt), EngineConfig(), settings,
                       code_version=clean)  # fmt: skip
    assert ref.results_hash == a.results_hash


def test_panel_param_names_classification() -> None:
    assert C.panel_param_names(load_rule(SMA_DIP)) == {"dip"}
    atr = SMA_DIP.replace("exit: gain > tp or loss > sl or held >= 5d",
                          "exit:\n  stop: k * atr(14)\n  target: tp\n  max_hold: 5d")  # fmt: skip
    atr = atr.replace("  sl  = 3%   range 2%..5% step 0.5%", "  k = 2 range 1..3 step 1")
    assert C.panel_param_names(load_rule(atr)) == {"dip", "k"}
    when = SMA_DIP.replace("exit: gain > tp or loss > sl or held >= 5d",
                           "exit:\n  target: tp\n  when: held >= 5d and gain < 0 - sl")  # fmt: skip
    assert C.panel_param_names(load_rule(when)) == {"dip", "sl"}


def test_cached_chunk_gives_identical_sim_inputs(settings: Settings, mkt) -> None:
    cfg = EngineConfig()
    store = C.CachingStore(settings, C.DiskCache.from_settings(settings), cfg, code_version=clean)
    plain = Store(settings, code_version=clean)
    lo, hi = _period(mkt)
    for _pass in range(2):  # miss, then hit
        got = list(store.iter_chunks(lo, hi, 40, None, None))
        ref = list(plain.iter_chunks(lo, hi, 40, None, None))
        assert len(got) == len(ref) == 2
        for g, r in zip(got, ref, strict=True):
            a, b = SimInputs.from_chunk(g, cfg), SimInputs.from_chunk(r, cfg)
            assert a.frame is not None and b.frame is not None
            assert a.frame.equals(b.frame) and a.frame.columns == b.frame.columns
            assert a.panel.equals(b.panel) and a.attrs.equals(b.attrs)
            assert a.actions.equals(b.actions) and (a.sessions, a.warmup) == (b.sessions, b.warmup)
            assert g.stats == r.stats and g.flags.height == r.flags.height
    assert store.stats == {"inputs_miss": 2, "inputs_hit": 2}


def test_d058_iter_inputs_equal_from_chunk(settings: Settings, mkt) -> None:
    """The engine hook: `CachingStore.iter_inputs` (cached frame → `SimInputs.from_frame`)
    yields exactly the `SimInputs` and data counts of the plain store-chunk path."""
    cfg = EngineConfig()
    store = C.CachingStore(settings, C.DiskCache.from_settings(settings), cfg, code_version=clean)
    plain = Store(settings, code_version=clean)
    lo, hi = _period(mkt)
    kw = {
        "cfg": cfg,
        "delisted": {"X": lo},
        "successors": {"A": "B"},
        "uncertain_sids": frozenset({"U"}),
    }
    for _pass in range(2):  # miss, then hit
        got = list(store.iter_inputs(lo, hi, 40, None, None, **kw))
        ref = list(plain.iter_chunks(lo, hi, 40, None, None))
        assert len(got) == len(ref) == 2
        for (a, counts), r in zip(got, ref, strict=True):
            b = SimInputs.from_chunk(r, cfg, delisted=kw["delisted"],
                                     successors=kw["successors"], uncertain_sids={"U"})  # fmt: skip
            assert a.frame is not None and b.frame is not None
            assert a.frame.equals(b.frame) and a.frame.columns == b.frame.columns
            assert a.panel.equals(b.panel) and a.panel.columns == b.panel.columns
            assert a.attrs.equals(b.attrs) and a.actions.equals(b.actions)
            assert (a.sessions, a.warmup) == (b.sessions, b.warmup)
            assert (a.delisted, a.successors, a.uncertain_sids) == (
                b.delisted, b.successors, b.uncertain_sids)  # fmt: skip
            assert counts == {**dataclasses.asdict(r.stats), "corp_action_flags": r.flags.height}


def test_d058_warm_run_skips_from_chunk_same_hash_and_tags_rows(
    settings: Settings, mkt, monkeypatch: pytest.MonkeyPatch
) -> None:
    ev = _ev(settings)
    a = ev.run({}, _period(mkt))
    calls = [0]
    orig = SimInputs.from_chunk.__func__  # type: ignore[attr-defined]

    def counted(cls, *args, **kw):
        calls[0] += 1
        return orig(cls, *args, **kw)

    monkeypatch.setattr(SimInputs, "from_chunk", classmethod(counted))
    b = ev.run({}, _period(mkt))
    assert b.cache == {"inputs_hit": 2, "panel_hit": 2}
    assert calls[0] == 0, "a warm evaluator run must not re-derive inputs via from_chunk"
    assert b.results_hash == a.results_hash
    plain = run_backtest(load_rule(SMA_DIP), _period(mkt), EngineConfig(), settings,
                         code_version=clean)  # fmt: skip
    assert plain.results_hash == a.results_hash
    rows = {r.run_id: r for r in RunLog.from_settings(settings).list_runs()}
    assert rows[plain.run.run_id].eval_id is None
    for out in (a, b):
        row = rows[out.run_id]
        assert row.eval_id == "ev-test"
        assert row.rule_body_hash == load_rule(SMA_DIP).rule_body_hash


def test_d058_simulate_store_rejects_chunks_and_inputs(settings: Settings, mkt) -> None:
    from trdl.engine.engine import simulate_store

    cfg = EngineConfig()
    store = C.CachingStore(settings, C.DiskCache.from_settings(settings), cfg, code_version=clean)
    lo, hi = _period(mkt)
    with pytest.raises(ValueError, match="at most one"):
        simulate_store(store, load_rule(SMA_DIP), cfg, lo, hi, chunks=[], inputs=store)


def test_corrupt_entry_recomputed_with_warning(settings: Settings, mkt) -> None:
    ev = _ev(settings)
    a = ev.run({}, _period(mkt))
    files = sorted((settings.data_dir / "cache" / "inputs").rglob("frame.parquet"))
    assert len(files) == 2
    files[0].write_bytes(files[0].read_bytes()[:100])  # truncated
    meta = sorted((settings.data_dir / "cache" / "panel").rglob("meta.json"))[0]
    meta.write_text("{not json")
    with pytest.warns(C.CacheWarning, match="corrupt"):
        b = ev.run({}, _period(mkt))
    assert b.results_hash == a.results_hash
    assert b.cache == {"inputs_hit": 1, "inputs_miss": 1, "panel_hit": 1, "panel_miss": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ev.run({}, _period(mkt)).cache == {"inputs_hit": 2, "panel_hit": 2}


def test_snapshot_change_invalidates(settings: Settings, mkt) -> None:
    from trdl.data.paths import DataPaths, update_manifest

    ev = _ev(settings)
    a = ev.run({}, _period(mkt))
    # an unrelated derived file (EDGAR) keeps the inputs, invalidates panels (event functions)
    update_manifest(DataPaths.from_settings(settings), settings, {"edgar/x.parquet": "0" * 64})
    assert ev.run({}, _period(mkt)).cache == {"inputs_hit": 2, "panel_miss": 2}
    update_manifest(DataPaths.from_settings(settings), settings, {"bars_rth/y.parquet": "1" * 64})
    assert ev.run({}, _period(mkt)).cache == {"inputs_miss": 2, "panel_miss": 2}
    build(settings, random_mkt(LA_SESS, seed=12))  # new data → new snapshot hash
    b = ev.run({}, _period(mkt))
    assert b.cache == {"inputs_miss": 2, "panel_miss": 2}
    assert b.results_hash != a.results_hash


def test_size_cap_evicts_lru(settings: Settings, mkt) -> None:
    cache = C.DiskCache.from_settings(settings)
    ev = _ev(settings)
    ev.run({}, _period(mkt))
    full = cache.size()
    assert full > 0
    capped = _ev(settings, cache_max_bytes=full // 2)
    capped.run({"dip": 0.93}, _period(mkt))  # adds 2 panels, then evicts down to the cap
    assert 0 < cache.size() <= full // 2
    assert C.DiskCache.from_settings(settings, max_bytes=0).evict() > 0
    assert cache.size() == 0


def test_cache_never_under_raw_root(settings: Settings) -> None:
    from trdl.config import RawRootWriteError

    with pytest.raises(RawRootWriteError):
        C.DiskCache(settings.raw_root / "cache", settings)


# --------------------------------------------------------------------------- variants


def test_scale_costs_is_exact_multiple() -> None:
    cfg = EngineConfig()
    for m in (0.0, 2.0, 0.5):
        s = scale_costs(cfg, m)
        for price, mdv, n, adv in ((50.0, 3e7, 300, 1e6), (0.8, None, 10_000, None),
                                   (12.0, 2e8, 50, 5e5)):  # fmt: skip
            assert costs.cost_bps(price, mdv, n, adv, s).total == pytest.approx(
                m * costs.cost_bps(price, mdv, n, adv, cfg).total, rel=1e-12, abs=1e-12
            )
            for side in ("buy", "sell"):
                for notional in (n * price, 30.0):
                    assert costs.commission(n, notional, side, s).total == pytest.approx(
                        m * costs.commission(n, notional, side, cfg).total, abs=1e-12
                    )
    dv = variant_config(cfg, VARIANTS["delist"])
    assert (dv.haircut_unknown, dv.short_cover_mult_unknown) == (1.0, 2.0)
    assert dict(scale_costs(cfg, 2.0).borrow_rates) == {
        k: 2 * r for k, r in cfg.borrow_rates
    }  # shortable tiers unchanged, rates doubled
    with pytest.raises(ValueError, match="unknown variant"):
        variant_config(cfg, {"spread": 2})

    @dataclasses.dataclass(frozen=True)
    class Future(EngineConfig):
        short_borrow_bps: float = 30.0
        mystery_knob: float = 1.0

    with pytest.raises(ValueError, match="mystery_knob"):
        scale_costs(Future(), 2.0)


def test_variants_logged_and_metrics(settings: Settings, mkt, monkeypatch) -> None:
    calls = _count_prepare(monkeypatch)
    ev = _ev(settings)
    main_, vs = ev.evaluate({}, _period(mkt))
    assert calls[0] == 2  # variants reuse the panel
    assert set(vs) == {"cost0", "cost2", "delist"}
    assert all(v.run_kind == "variant" and v.cache.get("panel_hit") == 2 for v in vs.values())
    gross, net, x2 = (vs["cost0"].metrics.total_return, main_.metrics.total_return,
                      vs["cost2"].metrics.total_return)  # fmt: skip
    assert gross is not None and net is not None and x2 is not None and gross > net > x2
    assert main_.metrics.cost_drag_ann == pytest.approx(
        vs["cost0"].metrics.cagr - main_.metrics.cagr
    )
    assert (
        main_.metrics.cost_2x is not None
        and main_.metrics.cost_2x.sharpe == vs["cost2"].metrics.sharpe
    )
    assert main_.metrics.delist_sens.sharpe == vs["delist"].metrics.sharpe
    with pytest.raises(ValueError, match="variant run needs"):
        ev.run({}, _period(mkt), variant=VARIANTS["cost2"])

    runs = RunLog.from_settings(settings).list_runs()
    assert [r.run_kind for r in runs] == ["backtest", "variant", "variant", "variant"]
    assert {r.eval_id for r in runs} == {"ev-test"}
    rbh = load_rule(SMA_DIP).rule_body_hash
    assert {r.rule_body_hash for r in runs} == {rbh}
    assert [r.counts_as_trial for r in runs] == [True, False, False, False]
    cfgs = [json.loads(r.engine_config_json) for r in runs]
    assert cfgs[1]["commission_min"] == 0.0 and cfgs[2]["commission_min"] == 2.0
    assert cfgs[3]["haircut_unknown"] == 1.0 and cfgs[0]["haircut_unknown"] == 0.30
    assert RunLog.from_settings(settings).verify(deep=True).ok
    assert main_.daily.height == main_.metrics.T and main_.returns.len() == main_.metrics.T


# --------------------------------------------------------------------------- workers / CLI


def test_workers_1_vs_2_identical(settings: Settings, mkt, tmp_path: Path) -> None:
    jobs = [
        RunJob({}, _period(mkt)),
        RunJob({"tp": 0.08}, _period(mkt)),
        RunJob({"dip": 0.93}, _period(mkt)),
        RunJob({}, _period(mkt), run_kind="variant", variant=VARIANTS["cost2"]),
    ]
    one = _ev(settings, cache_dir=tmp_path / "c1").run_many(jobs, workers=1)
    two = _ev(settings, cache_dir=tmp_path / "c2").run_many(jobs, workers=2)
    nocache = _ev(settings, cache=False).run_many(jobs[:1], workers=1)
    assert [o.results_hash for o in one] == [o.results_hash for o in two]
    assert nocache[0].results_hash == one[0].results_hash
    assert [o.metrics for o in one] == [o.metrics for o in two]
    assert [o.run_kind for o in two] == ["backtest", "backtest", "backtest", "variant"]
    assert len({o.run_id for o in one + two}) == 8
    assert RunLog.from_settings(settings).verify().ok
    with pytest.raises(ValueError, match="workers"):
        _ev(settings).run_many(jobs, workers=4)


def test_cli_cache_status_and_clear(
    settings: Settings, mkt, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _ev(settings).run({}, _period(mkt))
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    assert main(["cache", "status"]) == 0
    out = capsys.readouterr().out
    assert "inputs: 2 entries" in out and "panel: 2 entries" in out
    assert main(["cache", "clear", "--kind", "panel"]) == 0
    assert main(["cache", "status"]) == 0
    out = capsys.readouterr().out
    assert "panel: 0 entries" in out and "inputs: 2 entries" in out
