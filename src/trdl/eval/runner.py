"""Evaluator: logged strategy runs with `run_kind` / `eval_id`, the evaluation cache, cost and
delisting variants, optional worker processes (M3 spec §2, §7).

Invariants.

* **Every run goes through `engine.run_backtest`** (holdout gate, run log row, run dir
  artifacts). Rows are tagged with this evaluation's `eval_id` and the rule's
  `rule_body_hash` (`run_backtest(eval_id=, rule_body_hash=)`, D-058); `counts_as_trial`
  stays derived from `run_kind` by the run log (D-023), never set here.
* **Holdout.** `resolve` refuses (raises `HoldoutError`, before any data is read) any period
  touching the holdout unless the evaluator was built with `allow_holdout=True`, which only
  the holdout workflow may pass. A `PeriodSpec` passed in is re-checked against the
  lock boundary, so a forged `touches_holdout=False` does not get through.
* **Cache transparency.** Cached and uncached runs give the same `results_hash` (see
  `eval.cache`); the cache only changes wall time. With the cache, the engine takes its
  inputs straight from the cached frames (`run_backtest(inputs=CachingStore)`, D-058).
* **Variants** (`run_kind="variant"`, or `holdout_baseline` under the holdout flow) differ only
  in the engine config: `cost_multiplier=m` scales every cost component (tier half-spread and
  slippage, half-tick floor, impact, commission incl. its min and cap, sell fee, borrow rates)
  by m, so each per-side cost is exactly m × the default one; `haircut_unknown=h` /
  `short_cover_mult_unknown=c` set the unknown-delisting haircut / short cover multiple.
  They reuse the cached inputs and panel.
* **Minute mode** (`run(..., minute=True)`, D-059 / M5 §6): the same run with the minute fill
  model (a fresh `MinuteMode` over the minute cache per run, so the logged minute-source hash
  covers exactly that run's reads); the strategy hash is unchanged, the logged engine config
  carries `fill_model`. The outcome's `variant` records `fill_model_minute=1`.
* **Workers.** `run_many(..., workers=K)` runs jobs in K ≤ 3 spawned processes; each job is an
  independent deterministic run, so outcomes equal the K=1 outcomes (order = job order).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import CostTier, EngineConfig, Secret, Settings
from trdl.data.store import Store
from trdl.engine.engine import RunResult, run_backtest
from trdl.engine.portfolio import PortfolioEvent, TradeRecord
from trdl.eval import metrics as em
from trdl.eval.cache import (
    DEFAULT_MAX_BYTES,
    PANEL_DATA_PREFIXES,
    CachingStore,
    DiskCache,
    FeatureKnobs,
    cached_panel_strategy,
    data_fingerprint,
)
from trdl.safeguards.holdout import HoldoutError
from trdl.safeguards.periods import (
    PERIOD_NAMES,
    PeriodSpec,
    effective_periods,
    holdout_lock_start,
    resolve_period,
)
from trdl.safeguards.runlog import CodeVersion, RunLog

RESEARCH = "research"
MAX_WORKERS = 3  # 8 GB RAM (spec §7)
VARIANT_KINDS = frozenset({"variant", "holdout_baseline"})
VARIANTS: dict[str, dict[str, float]] = {
    "cost0": {"cost_multiplier": 0.0},
    "cost2": {"cost_multiplier": 2.0},
    "delist": {"haircut_unknown": 1.0, "short_cover_mult_unknown": 2.0},
}
"""Standard variants (§4/§7): gross of costs, 2× costs, unknown delisting = total loss (longs)
/ cover at 2× the last close (shorts, D-019d)."""

MINUTE_TAG = "fill_model_minute"  # RunOutcome.variant key of a minute-mode run

PeriodArg = str | PeriodSpec | tuple[dt.date | str, dt.date | str]

# --------------------------------------------------------------------------- variants

_COST_SCALED = (
    "half_tick_usd",
    "impact_coeff_bps",
    "commission_per_share",
    "commission_min",
    "commission_max_frac",
    "sell_fee_bps",
)
_NOT_COST = frozenset(
    {
        "initial_cash",
        "warmup_sessions",
        "feature_window_bars",
        "feature_max_span_sessions",
        "dividend_min_factor",
        "costs_enabled",
        "cost_tiers",  # scaled tier by tier below
        "max_participation",
        "close_participation",  # next-close: volume cap like max_participation
        "stale_exit_sessions",
        "haircut_cash_buyout",
        "haircut_stock_merger",
        "haircut_unknown",
        "haircut_failure",
        "haircut_unknown_sensitivity",
        "short_min_price",
        "short_cover_mult_unknown",
        "short_cover_mult_unknown_sensitivity",
        "short_margin_max_ratio",
    }
)
_BORROW = re.compile(r"borrow.*(bps|fee|rate)")


def scale_costs(cfg: EngineConfig, multiplier: float) -> EngineConfig:
    """`cfg` with every cost component × `multiplier` (spec §7 `cost_multiplier`).

    Commission `min(max(cmin, ps·n), cap·notional)` scales exactly when cmin, ps and cap all
    scale; half-spread `max(tier, half_tick/price)` likewise. Fields of `EngineConfig` that
    are neither a known cost nor a known non-cost raise, so a new engine knob (e.g. short-selling
    short
    borrow) cannot silently escape the variant."""
    if not (multiplier >= 0 and multiplier < float("inf")):
        raise ValueError(f"cost_multiplier must be a finite number >= 0, got {multiplier!r}")
    m = float(multiplier)
    upd: dict[str, Any] = {}
    for f in dataclasses.fields(cfg):
        if f.name in _COST_SCALED or _BORROW.search(f.name):
            v = getattr(cfg, f.name)
            if isinstance(v, int | float) and not isinstance(v, bool):
                upd[f.name] = v * m
                continue
            if isinstance(v, tuple) and all(
                isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], int | float) for x in v
            ):  # per-tier rates, e.g. borrow_rates = (("T1", 0.005), ...)
                upd[f.name] = tuple((k, r * m) for k, r in v)
                continue
            raise ValueError(f"cannot scale cost field {f.name}={v!r}")
        elif f.name not in _NOT_COST:
            raise ValueError(f"EngineConfig.{f.name} is not classified as cost / non-cost; "
                             "classify it in eval.runner before running cost variants")  # fmt: skip
    tiers = tuple(
        CostTier(t.name, t.min_mdv20_usd, t.half_spread_bps * m, t.slippage_bps * m)
        for t in cfg.cost_tiers
    )
    return dataclasses.replace(cfg, cost_tiers=tiers, **upd)


def variant_config(cfg: EngineConfig, variant: Mapping[str, float]) -> EngineConfig:
    """Engine config of a variant: keys `cost_multiplier`, `haircut_unknown`,
    `short_cover_mult_unknown`."""
    unknown = set(variant) - {"cost_multiplier", "haircut_unknown", "short_cover_mult_unknown"}
    if unknown:
        raise ValueError(f"unknown variant keys {sorted(unknown)}")
    out = cfg
    if "cost_multiplier" in variant:
        out = scale_costs(out, float(variant["cost_multiplier"]))
    if "haircut_unknown" in variant:
        h = float(variant["haircut_unknown"])
        if not 0.0 <= h <= 1.0:
            raise ValueError(f"haircut_unknown must be in [0, 1], got {h!r}")
        out = dataclasses.replace(out, haircut_unknown=h)
    if "short_cover_mult_unknown" in variant:
        c = float(variant["short_cover_mult_unknown"])
        if not 1.0 <= c < float("inf"):
            raise ValueError(f"short_cover_mult_unknown must be >= 1, got {c!r}")
        out = dataclasses.replace(out, short_cover_mult_unknown=c)
    return out


# --------------------------------------------------------------------------- outcomes


@dataclasses.dataclass(frozen=True)
class RunOutcome:
    """One logged run. `daily`: session, equity, ret (simple daily return; the first vs
    `initial_cash`). `cache`: hit/miss counts of this run."""

    run_id: str
    run_dir: Path
    run_kind: str
    eval_id: str | None
    period: PeriodSpec
    params: Mapping[str, Any]
    variant: Mapping[str, float] | None
    strategy_hash: str
    results_hash: str
    metrics: em.Metrics
    daily: pl.DataFrame
    trades: tuple[TradeRecord, ...]
    events: tuple[PortfolioEvent, ...]
    seconds: float
    cache: Mapping[str, int]

    @property
    def returns(self) -> pl.Series:
        return self.daily.get_column("ret")

    def headline(self) -> em.VariantOutcome:
        return em.VariantOutcome(self.metrics.sharpe, self.metrics.cagr)


@dataclasses.dataclass(frozen=True)
class RunJob:
    """One `run_many` job (same arguments as `Evaluator.run`)."""

    params: Mapping[str, Any]
    period: PeriodArg
    run_kind: str = "backtest"
    variant: Mapping[str, float] | None = None
    minute: bool = False


# --------------------------------------------------------------------------- evaluator


class Evaluator:
    """Runs one rule (DSL file or text) with param overrides on resolved periods.

    `cache=False` disables the disk cache (plain `Store`, `prepare` every time).
    `allow_holdout=True` is reserved for the holdout workflow."""

    def __init__(
        self,
        rule: str | Path,
        settings: Settings,
        cfg: EngineConfig | None = None,
        eval_id: str | None = None,
        runlog: RunLog | None = None,
        *,
        family: str | None = None,
        cache: bool = True,
        cache_dir: Path | None = None,
        cache_max_bytes: int = DEFAULT_MAX_BYTES,
        allow_off_grid: bool = False,
        allow_holdout: bool = False,
        override_reason: str | None = None,
        code_version: Callable[[], CodeVersion] | None = None,
    ) -> None:
        from trdl.dsl.lexer import decode_source

        path = Path(rule) if isinstance(rule, Path) or "\n" not in rule else None
        self.rule_path = path
        self.source = decode_source(path.read_bytes()) if path is not None else str(rule)
        self.settings = settings
        self.cfg = cfg or EngineConfig()
        self.eval_id = eval_id
        self.runlog = runlog or RunLog.from_settings(settings)
        self.family = family
        self.use_cache = cache
        self.cache_dir = cache_dir
        self.cache_max_bytes = cache_max_bytes
        self.allow_off_grid = allow_off_grid
        self.allow_holdout = allow_holdout
        self.override_reason = override_reason
        self.code_version = code_version
        self.stats: Counter[str] = Counter()
        self._cache = (
            DiskCache.from_settings(settings, root=cache_dir, max_bytes=cache_max_bytes)
            if cache
            else None
        )
        self._stores: dict[FeatureKnobs, Store] = {}
        self.load({})  # fail fast on rule errors

    # ------------------------------------------------------------------ helpers
    def load(self, params: Mapping[str, Any]) -> Any:
        """The compiled rule with `params` overrides (`CompiledStrategy`)."""
        from trdl.dsl.strategy import load_rule
        from trdl.edgar.provider import attach_provider

        cs = load_rule(self.source, overrides=dict(params), allow_off_grid=self.allow_off_grid)
        attach_provider(cs, self.settings)  # event rules read the EDGAR tables
        return cs

    def _store(self, cfg: EngineConfig) -> Store:
        knobs = FeatureKnobs.of(cfg)
        if knobs not in self._stores:
            if self._cache is not None:
                self._stores[knobs] = CachingStore(
                    self.settings, self._cache, cfg, code_version=self.code_version
                )
            else:
                self._stores[knobs] = Store(self.settings, code_version=self.code_version)
        return self._stores[knobs]

    def resolve(self, period: PeriodArg) -> PeriodSpec:
        """`dev | val | research | holdout`, `(start, end)` or a `PeriodSpec`; raises
        `HoldoutError` for a period touching the holdout unless `allow_holdout`."""
        periods, _ = effective_periods(self.override_reason)
        lock = holdout_lock_start(periods)
        if isinstance(period, PeriodSpec):
            spec = period
        elif period == RESEARCH:
            r_end = periods["val"][1]
            assert r_end is not None
            spec = dataclasses.replace(
                resolve_period(
                    start=periods["dev"][0], end=r_end, override_reason=self.override_reason
                ),
                name=RESEARCH,
            )
        elif isinstance(period, str):
            if period not in PERIOD_NAMES:
                raise ValueError(f"unknown period {period!r}")
            latest = self._store(self.cfg).latest_session() if period == "holdout" else None
            spec = resolve_period(
                period, latest_session=latest, override_reason=self.override_reason
            )
        else:
            start, end = period
            spec = resolve_period(start=start, end=end, override_reason=self.override_reason)
        touches = spec.touches_holdout or spec.end >= lock
        if touches and not self.allow_holdout:
            raise HoldoutError(
                f"period {spec.name} {spec.start}..{spec.end} touches the holdout (from {lock}); "
                "only the holdout workflow may evaluate it (D-006, M3 §2)"
            )
        return dataclasses.replace(spec, touches_holdout=touches)

    # ------------------------------------------------------------------ runs
    def run(
        self,
        params: Mapping[str, Any],
        period: PeriodArg,
        *,
        run_kind: str = "backtest",
        variant: Mapping[str, float] | None = None,
        minute: bool = False,
    ) -> RunOutcome:
        """Load the rule with `params`, run it on `period`, log it (`minute=True`: minute fill
        model, D-059)."""
        return self.run_strategy(
            self.load(params),
            period,
            run_kind=run_kind,
            variant=variant,
            params=params,
            minute=minute,
        )

    def run_strategy(
        self,
        strategy: Any,
        period: PeriodArg,
        *,
        run_kind: str = "backtest",
        variant: Mapping[str, float] | None = None,
        params: Mapping[str, Any] | None = None,
        minute: bool = False,
    ) -> RunOutcome:
        """Run any engine strategy (e.g. a baseline's random strategy) with this evaluator's
        cache, run log tags and holdout policy."""
        t0 = time.perf_counter()
        spec = self.resolve(period)
        if variant is not None and run_kind not in VARIANT_KINDS:
            raise ValueError(f"a variant run needs run_kind in {sorted(VARIANT_KINDS)}")
        cfg = variant_config(self.cfg, variant) if variant else self.cfg
        store = self._store(cfg)
        before = Counter(getattr(store, "stats", Counter()))
        panel_stats: Counter[str] = Counter()
        strat = strategy
        if self._cache is not None:
            strat = cached_panel_strategy(
                strategy,
                self._cache,
                snapshot=data_fingerprint(store, PANEL_DATA_PREFIXES),
                knobs=FeatureKnobs.of(cfg),
                stats=panel_stats,
            )
        res: RunResult = run_backtest(
            strat,
            spec,
            cfg,
            self.settings,
            family=self.family or getattr(strategy, "display_name", None),
            run_kind=run_kind,
            store=store,
            runlog=self.runlog,
            code_version=self.code_version,
            inputs=store if isinstance(store, CachingStore) else None,
            eval_id=self.eval_id,
            rule_body_hash=getattr(strategy, "rule_body_hash", None),
            minute=self._minute_mode(store) if minute else None,
        )
        cache = Counter(getattr(store, "stats", Counter())) - before
        cache.update(panel_stats)
        self.stats.update(cache)
        tags = dict(variant) if variant else {}
        if minute:
            tags[MINUTE_TAG] = 1.0
        return _outcome(
            res,
            spec,
            cfg,
            run_kind=run_kind,
            eval_id=self.eval_id,
            params=dict(params if params is not None else getattr(strategy, "params", {})),
            variant=tags or None,
            seconds=time.perf_counter() - t0,
            cache=dict(cache),
        )

    def _minute_mode(self, store: Store) -> Any:
        """A fresh minute fill model over the minute cache (M5 §6)."""
        from trdl.engine.minute_mode import MinuteMode
        from trdl.minute.cache import MinuteCache, MinuteSource

        return MinuteMode(MinuteSource(MinuteCache(self.settings)), store.ticker_map())

    def run_variants(
        self,
        params: Mapping[str, Any],
        period: PeriodArg,
        *,
        run_kind: str = "variant",
        names: Sequence[str] = tuple(VARIANTS),
    ) -> dict[str, RunOutcome]:
        """The standard variants (`VARIANTS`) of one parameter point."""
        return {n: self.run(params, period, run_kind=run_kind, variant=VARIANTS[n]) for n in names}

    def evaluate(
        self, params: Mapping[str, Any], period: PeriodArg, *, run_kind: str = "backtest"
    ) -> tuple[RunOutcome, dict[str, RunOutcome]]:
        """Main run + the three variants; the main outcome's metrics carry `cost_drag_ann`,
        `cost_2x` and `delist_sens` (§4)."""
        main = self.run(params, period, run_kind=run_kind)
        var_kind = "holdout_baseline" if run_kind.startswith("holdout") else "variant"
        vs = self.run_variants(params, period, run_kind=var_kind)
        return with_variant_metrics(main, vs), vs

    def run_many(self, jobs: Sequence[RunJob], *, workers: int = 1) -> list[RunOutcome]:
        """Run `jobs`; with `workers > 1` in that many spawned processes (max 3)."""
        if not 1 <= workers <= MAX_WORKERS:
            raise ValueError(f"workers must be in 1..{MAX_WORKERS}")
        if workers == 1 or len(jobs) < 2:
            return [self.run(j.params, j.period, run_kind=j.run_kind, variant=j.variant,
                             minute=j.minute) for j in jobs]  # fmt: skip
        spec = self._worker_spec()
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)),
            mp_context=get_context("spawn"),
            initializer=_worker_init,
            initargs=(spec,),
        ) as pool:
            out = list(pool.map(_worker_run, jobs))
        for o in out:
            self.stats.update(o.cache)
        return out

    def _worker_spec(self) -> dict[str, Any]:
        settings = {
            f.name: (None if isinstance(getattr(self.settings, f.name), Secret)
                     else getattr(self.settings, f.name))
            for f in dataclasses.fields(self.settings)
        }  # fmt: skip
        return {
            "source": self.source,
            "settings": settings,
            "cfg": self.cfg,
            "eval_id": self.eval_id,
            "runlog_path": self.runlog.path,
            "family": self.family,
            "cache": self.use_cache,
            "cache_dir": self.cache_dir,
            "cache_max_bytes": self.cache_max_bytes,
            "allow_off_grid": self.allow_off_grid,
            "allow_holdout": self.allow_holdout,
            "override_reason": self.override_reason,
            "code_version": self.code_version,
        }


def _outcome(
    res: RunResult,
    spec: PeriodSpec,
    cfg: EngineConfig,
    **kw: Any,
) -> RunOutcome:
    st = res.state
    m = em.compute_metrics(st.equity, st.trades, cfg.initial_cash)
    eq = [r.equity for r in st.equity]
    daily = pl.DataFrame(
        {
            "session": [r.session for r in st.equity],
            "equity": eq,
            "ret": em.daily_returns(eq, cfg.initial_cash),
        },
        schema={"session": pl.Date, "equity": pl.Float64, "ret": pl.Float64},
    )
    return RunOutcome(
        run_id=res.run.run_id,
        run_dir=res.run_dir,
        period=spec,
        strategy_hash=res.run.strategy_hash,
        results_hash=res.results_hash,
        metrics=m,
        daily=daily,
        trades=tuple(st.trades),
        events=tuple(st.events),
        **kw,
    )


def with_variant_metrics(main: RunOutcome, variants: Mapping[str, RunOutcome]) -> RunOutcome:
    """`main` with the variant-derived §4 metrics filled in: `cost_drag_ann` (cost0),
    `cost_2x` (cost2), `delist_sens` (delist). Same formulas as `metrics.compute_metrics`."""
    m = main.metrics
    gross = variants["cost0"].headline() if "cost0" in variants else None
    drag = (
        gross.cagr - m.cagr
        if gross is not None and gross.cagr is not None and m.cagr is not None
        else None
    )
    m = dataclasses.replace(
        m,
        cost_drag_ann=drag,
        cost_2x=variants["cost2"].headline() if "cost2" in variants else None,
        delist_sens=em.delist_sensitivity(
            main.trades, variants["delist"].headline() if "delist" in variants else None
        ),
    )
    return dataclasses.replace(main, metrics=m)


# --------------------------------------------------------------------------- workers

_WORKER: Evaluator | None = None


def _rebuild_settings(spec: Mapping[str, Any]) -> Settings:
    """The parent's settings: `load_settings()` when it resolves to the same roots (keeps the
    secrets for run-log redaction), else the non-secret fields only (secrets never pickled)."""
    from trdl.config import load_settings

    try:
        s = load_settings()
        if (s.data_dir, s.raw_root) == (spec["data_dir"], spec["raw_root"]):
            return s
    except Exception:  # noqa: BLE001 - fall back to the explicit fields
        pass
    return Settings(**spec)


def _worker_init(spec: Mapping[str, Any]) -> None:
    global _WORKER
    settings = _rebuild_settings(spec["settings"])
    log = RunLog.from_settings(settings)
    if log.path != spec["runlog_path"]:
        log = RunLog(spec["runlog_path"], raw_root=settings.raw_root)
    _WORKER = Evaluator(
        spec["source"],
        settings,
        spec["cfg"],
        spec["eval_id"],
        log,
        family=spec["family"],
        cache=spec["cache"],
        cache_dir=spec["cache_dir"],
        cache_max_bytes=spec["cache_max_bytes"],
        allow_off_grid=spec["allow_off_grid"],
        allow_holdout=spec["allow_holdout"],
        override_reason=spec["override_reason"],
        code_version=spec["code_version"],
    )


def _worker_run(job: RunJob) -> RunOutcome:
    assert _WORKER is not None, "worker not initialised"
    return _WORKER.run(
        job.params, job.period, run_kind=job.run_kind, variant=job.variant, minute=job.minute
    )


__all__ = [
    "MAX_WORKERS",
    "RESEARCH",
    "VARIANTS",
    "Evaluator",
    "RunJob",
    "RunOutcome",
    "scale_costs",
    "variant_config",
    "with_variant_metrics",
]
