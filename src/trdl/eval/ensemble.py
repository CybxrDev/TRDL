"""Ensemble runner (M7 spec §7a.2/§7a.3, P-M7-7).

A registered `.trdl-ens` file is run as sleeves and combined into one equity curve that feeds
the normal verdict machinery (`eval screen`, `eval full`).

Invariants.

* **Registration first.** `EnsembleEvaluator` refuses (E602) a file whose `ensemble_hash` has no
  row in the chained `ensembles` table (an edited file is a new hash, so it is refused too) and
  any member whose rule body changed (E602 via `dsl.ensemble.load_ensemble`). There is no other
  way to combine rules: nothing here takes ad-hoc weights.
* **Trial accounting** (§7a.2). The ensemble's own run is ONE run-log row (`backtest` →
  counted trial; `variant` admitted through `safeguards.run_kinds.admit_run_kind` against the
  counted ensemble row with the same `rule_body_hash = ensemble_hash`; `holdout` under the
  unlock). Each member sleeve is logged AFTER that row as `run_kind = component` with
  `parent_run_id` = the ensemble run id (never a trial); under a holdout unlock the component
  rows carry the unlock id too.
* **Holdout** (D-006/D-022): the unlock binds to the ensemble `strategy_hash`; the gate is the
  engine's (`HoldoutLock.require` + clean tree at the unlock sha + one `ok` holdout run per
  unlock). Sleeves read data through `engine.simulate_store` with the ensemble's unlock and hash,
  so the store's own read check is bound to the ensemble too.
* **Sleeves** run the ordinary engine simulation (no logging inside) with initial cash
  `w_k,0 · E0` and the shared period, data and engine config.
* **Combination** (`combine`): sleeve capitals compound on their own sleeve's daily returns
  (weights drift). At each sleeve rebalance session t (first session of a new month /
  quarter, `never` = no reset), AFTER t's returns: target weights `w_t`, transfer cost
  `Σ_k |w_k,t·E_t − C_k,t| · c_k,t / 1e4` where `c_k,t` = sleeve k's average realised per-side
  cost (bps) over the sides of its trades exited ≤ t (default 10 bps when none), then
  `C_k = w_k,t · (E_t − cost)`. Returns are treated as scale-invariant (documented
  approximation, bounded by the volume caps applied at `w_k,0 · E0`).
* **Inverse-vol** weights at t use sleeve daily returns of the last N sessions ≤ t only
  (sample std, ddof 1); fewer than N/2 observations (or a non-positive / non-finite σ) →
  equal weights. The initial allocation (before any return) is equal.
* **Outputs**: `equity.csv` (engine format; cash/positions scaled from the sleeves),
  `trades.csv` (all sleeve trades, `sleeve` column first, P&L in sleeve units),
  `sleeves.csv`, `weights.csv`, `rebalance_costs.csv`, `ensemble.trdl-ens` (canonical text).
  `results_hash = results_hash_of(trades.csv, equity.csv)`; deterministic.
* **Random baselines** (`ensemble_baselines`): per member, the ordinary random-entry seeds
  (same seed derivation as for the member alone, templates from its sleeve), combined seed by
  seed with the ensemble's weights path and transfer-cost path. SPY / EW lines come from the
  first member's market. Logged as `baseline` summary rows (never trials).
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import io
import json
import math
import statistics
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from trdl.config import EngineConfig, Settings
from trdl.data.paths import DataPaths, atomic_write_bytes
from trdl.dsl.ensemble import LoadedEnsemble, Weights, ensemble_strategy_hash, load_ensemble
from trdl.dsl.errors import E601, E602, NO_SPAN, RuleErrors, diag
from trdl.engine.portfolio import EquityRow, PortfolioEvent, TradeRecord
from trdl.eval import metrics as em
from trdl.eval.runner import (
    VARIANT_KINDS,
    VARIANTS,
    Evaluator,
    PeriodArg,
    RunOutcome,
    variant_config,
    with_variant_metrics,
)
from trdl.hashing import canonical_json
from trdl.safeguards.periods import PeriodSpec
from trdl.safeguards.runlog import CodeVersion, RunInput, RunLog, code_git_sha, results_hash_of

ENSEMBLE_SUFFIX = ".trdl-ens"
DEFAULT_TRANSFER_BPS = 10.0
APPROXIMATION = (
    "ensemble combination: sleeve returns applied to reset capital (scale-invariant "
    "approximation); transfer cost = sum |delta| x realised per-side sleeve cost (default 10 bps)"
)


def is_ensemble_file(rule: str | Path) -> bool:
    """A path (not rule text) ending in `.trdl-ens`."""
    if isinstance(rule, Path):
        return rule.suffix == ENSEMBLE_SUFFIX
    return "\n" not in rule and rule.endswith(ENSEMBLE_SUFFIX)


# --------------------------------------------------------------------------- pure combination


def rebalance_due(prev: dt.date | None, d: dt.date, mode: str) -> bool:
    """Sleeve rebalance at `d` (P-7: first session of a new month / quarter); never at the
    first session (`prev is None`)."""
    if prev is None or mode == "never":
        return False
    if mode == "monthly":
        return (prev.year, prev.month) != (d.year, d.month)
    if mode == "quarterly":
        return (prev.year, (prev.month - 1) // 3) != (d.year, (d.month - 1) // 3)
    raise ValueError(f"unknown rebalance mode {mode!r}")


def sleeve_returns(equity: Sequence[float], initial: float) -> list[float]:
    """`E_t/E_{t−1} − 1` with `E_{−1} = initial`; 0 after a non-positive base (busted sleeve)."""
    out, prev = [], float(initial)
    for e in equity:
        out.append(e / prev - 1.0 if prev > 0 else 0.0)
        prev = e
    return out


def equal_weights(k: int) -> tuple[float, ...]:
    return tuple(1.0 / k for _ in range(k))


def inverse_vol_weights(
    returns: Sequence[Sequence[float]], i: int, lookback: int
) -> tuple[float, ...]:
    """`w_k ∝ 1/σ_k`, σ over returns `[i−N+1, i]` (past only, ≤ t). < N/2 observations or a
    non-positive / non-finite σ → equal weights."""
    lo = max(0, i - lookback + 1)
    n = i - lo + 1
    if n < max(2, math.ceil(lookback / 2)):
        return equal_weights(len(returns))
    sig = [statistics.stdev(r[lo : i + 1]) for r in returns]
    if any(not (math.isfinite(s) and s > 0) for s in sig):
        return equal_weights(len(returns))
    inv = [1.0 / s for s in sig]
    tot = math.fsum(inv)
    return tuple(x / tot for x in inv)


def initial_weights(w: Weights, ids: Sequence[str]) -> tuple[float, ...]:
    """Allocation before the first session (inverse-vol: no history → equal)."""
    if w.kind == "fixed":
        fx = dict(w.fixed)
        return tuple(float(fx[i]) for i in ids)
    return equal_weights(len(ids))


def target_weights_fn(
    w: Weights, ids: Sequence[str], returns: Sequence[Sequence[float]]
) -> Callable[[int], tuple[float, ...]]:
    if w.kind == "inverse_vol":
        assert w.lookback is not None
        n = w.lookback
        return lambda i: inverse_vol_weights(returns, i, n)
    const = initial_weights(w, ids)
    return lambda _i: const


def realised_cost_bps(trades: Sequence[Any], t: dt.date) -> float | None:
    """Mean per-side cost (bps) over both sides of the trades with `exit_session ≤ t`
    (`entry_cost_bps`, `exit_cost_bps`); None when there is none."""
    sides = [
        x
        for tr in trades
        if tr.exit_session <= t
        for x in (float(tr.entry_cost_bps), float(tr.exit_cost_bps))
    ]
    return math.fsum(sides) / len(sides) if sides else None


@dataclasses.dataclass(frozen=True)
class Combination:
    """`equity[i]` after any transfer cost at i; `capital[k][i]` = sleeve k's capital after i's
    return and BEFORE a reset at i (so `capital[k][i] / sleeve_equity[k][i]` scales sleeve
    rows); `weights` / `costs`: one entry per allocation (index −1 = initial)."""

    sessions: tuple[dt.date, ...]
    equity: tuple[float, ...]
    capital: tuple[tuple[float, ...], ...]
    weights: Mapping[int, tuple[float, ...]]
    costs: Mapping[int, tuple[float, tuple[float, ...]]]  # i -> (cost, per-sleeve bps)


def combine(
    sessions: Sequence[dt.date],
    returns: Sequence[Sequence[float]],
    e0: float,
    *,
    start_weights: Sequence[float],
    rebalance: str,
    target: Callable[[int], Sequence[float]],
    cost_bps: Callable[[int, int], float],
) -> Combination:
    """The §7a.3 combination (module doc). `cost_bps(k, i)` is sleeve k's per-side bps at i."""
    k_n = len(returns)
    if any(len(r) != len(sessions) for r in returns):
        raise ValueError("every sleeve needs one return per session")
    cap = [float(w) * e0 for w in start_weights]
    caps: list[list[float]] = [[] for _ in range(k_n)]
    eq: list[float] = []
    weights: dict[int, tuple[float, ...]] = {-1: tuple(float(w) for w in start_weights)}
    costs: dict[int, tuple[float, tuple[float, ...]]] = {}
    prev: dt.date | None = None
    for i, d in enumerate(sessions):
        cap = [c * (1.0 + returns[k][i]) for k, c in enumerate(cap)]
        for k in range(k_n):
            caps[k].append(cap[k])
        e = math.fsum(cap)
        if rebalance_due(prev, d, rebalance):
            w = tuple(float(x) for x in target(i))
            bps = tuple(float(cost_bps(k, i)) for k in range(k_n))
            cost = math.fsum(abs(w[k] * e - cap[k]) * bps[k] / 1e4 for k in range(k_n))
            e -= cost
            cap = [w[k] * e for k in range(k_n)]
            weights[i] = w
            costs[i] = (cost, bps)
        eq.append(e)
        prev = d
    return Combination(tuple(sessions), tuple(eq), tuple(tuple(c) for c in caps), weights, costs)


def replay(
    plan: Combination,
    returns: Sequence[Sequence[float]],
    e0: float,
    rebalance: str,
) -> Combination:
    """`returns` combined with `plan`'s weights path and per-sleeve cost path (baselines)."""
    return combine(
        plan.sessions,
        returns,
        e0,
        start_weights=plan.weights[-1],
        rebalance=rebalance,
        target=lambda i: plan.weights[i],
        cost_bps=lambda k, i: plan.costs[i][1][k],
    )


# --------------------------------------------------------------------------- evaluator


@dataclasses.dataclass(frozen=True)
class EnsembleInfo:
    """What screen / full read from `ev.load(params)` for an ensemble."""

    name: str
    display_name: str
    rule_body_hash: str  # = ensemble_hash
    canonical_full: str
    params: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class SleeveRun:
    id: str
    cfg: EngineConfig
    strategy: Any
    evaluator: Evaluator
    equity: tuple[EquityRow, ...]
    trades: tuple[TradeRecord, ...]
    events: tuple[PortfolioEvent, ...]
    snapshot: str


@dataclasses.dataclass(frozen=True)
class EnsembleOutcome(RunOutcome):
    """A `RunOutcome` of the ensemble row plus its sleeves and combination."""

    combination: Combination | None = None
    sleeves: tuple[SleeveRun, ...] = ()
    component_run_ids: tuple[str, ...] = ()


def _no_params(params: Mapping[str, Any] | None) -> None:
    if params:
        raise RuleErrors(
            [
                diag(
                    E601,
                    NO_SPAN,
                    "an ensemble's member params are fixed in the "
                    f"registered file; overrides {sorted(params)} are refused",
                )
            ]
        )


class EnsembleEvaluator:
    """`eval.runner.Evaluator`-shaped runner of one registered ensemble file (module doc)."""

    def __init__(
        self,
        path: str | Path,
        settings: Settings,
        cfg: EngineConfig | None = None,
        eval_id: str | None = None,
        runlog: RunLog | None = None,
        *,
        family: str | None = None,
        cache: bool = True,
        cache_dir: Path | None = None,
        allow_holdout: bool = False,
        override_reason: str | None = None,
        code_version: Callable[[], CodeVersion] | None = None,
        root: Path | None = None,
    ) -> None:
        from trdl.dsl.lexer import decode_source

        self.rule_path = Path(path)
        self.source = decode_source(self.rule_path.read_bytes())
        self.settings = settings
        self.cfg = cfg or EngineConfig()
        self.eval_id = eval_id
        self.runlog = runlog or RunLog.from_settings(settings)
        self.loaded: LoadedEnsemble = load_ensemble(self.source, root=root or settings.project_root)
        reg = self.runlog.get_ensemble(self.loaded.ensemble_hash)
        if reg is None or reg.canonical_text != self.loaded.canonical_text:
            raise RuleErrors([diag(
                E602, NO_SPAN,
                f"ensemble {self.loaded.ensemble_hash} is not registered (an edited file is a "
                "new ensemble); run `trdl ensemble register FILE` first (M7 §7a.2)",
            )])  # fmt: skip
        self.registration = reg
        self.name = self.loaded.ensemble.name
        self.family = family or f"ensemble_{self.name}"
        self.allow_holdout = allow_holdout
        self.override_reason = override_reason
        self.code_version = code_version
        self._cache = None  # members carry their own caches
        self.ids = tuple(lm.member.id for lm in self.loaded.members)
        self.members: dict[str, Evaluator] = {
            lm.member.id: Evaluator(
                lm.source, settings, self.cfg, eval_id, self.runlog, family=self.family,
                cache=cache, cache_dir=cache_dir, allow_holdout=allow_holdout,
                override_reason=override_reason, code_version=code_version,
            )
            for lm in self.loaded.members
        }  # fmt: skip
        self.member_params = {lm.member.id: dict(lm.member.params) for lm in self.loaded.members}

    # ------------------------------------------------------------------ Evaluator surface
    def _store(self, cfg: EngineConfig) -> Any:
        return self.members[self.ids[0]]._store(cfg)

    def resolve(self, period: PeriodArg) -> PeriodSpec:
        return Evaluator.resolve(self, period)  # type: ignore[arg-type]  # same attributes

    def load(self, params: Mapping[str, Any] | None = None) -> EnsembleInfo:
        _no_params(params)
        return EnsembleInfo(
            name=self.name,
            display_name=f"ensemble {self.name}",
            rule_body_hash=self.loaded.ensemble_hash,
            canonical_full=self.loaded.canonical_text,
        )

    def strategy_hash(self, cfg: EngineConfig | None = None) -> str:
        return ensemble_strategy_hash(self.loaded, cfg or self.cfg)

    def run(
        self,
        params: Mapping[str, Any] | None,
        period: PeriodArg,
        *,
        run_kind: str = "backtest",
        variant: Mapping[str, float] | None = None,
        minute: bool = False,
        unlock: Any = None,
    ) -> EnsembleOutcome:
        _no_params(params)
        return run_ensemble(self, period, run_kind=run_kind, variant=variant, minute=minute,
                            unlock=unlock)  # fmt: skip

    def run_variants(
        self, params: Mapping[str, Any] | None, period: PeriodArg, *, run_kind: str = "variant"
    ) -> dict[str, RunOutcome]:
        return {n: self.run(params, period, run_kind=run_kind, variant=v)
                for n, v in VARIANTS.items()}  # fmt: skip

    def evaluate(
        self, params: Mapping[str, Any] | None, period: PeriodArg, *, run_kind: str = "backtest"
    ) -> tuple[RunOutcome, dict[str, RunOutcome]]:
        main = self.run(params, period, run_kind=run_kind)
        vs = self.run_variants(params, period)
        return with_variant_metrics(main, vs), vs


# --------------------------------------------------------------------------- run


def _trades_csv(sleeves: Sequence[tuple[str, Sequence[TradeRecord]]]) -> bytes:
    """All sleeve trades (sleeve id order, then trade order) as one canonical `trades.csv`
    with a leading `sleeve` column."""
    from trdl.report.trades import trades_csv_bytes

    ids = [sid for sid, trades in sleeves for _ in trades]
    rows = list(csv.reader(io.StringIO(trades_csv_bytes(
        [t for _, trades in sleeves for t in trades]).decode())))  # fmt: skip
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["sleeve", *rows[0]])
    for sid, row in zip(ids, rows[1:], strict=True):
        w.writerow([sid, *row])
    return buf.getvalue().encode()


def _csv(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow([repr(x) if isinstance(x, float) else x for x in r])
    return buf.getvalue().encode()


def _fin(x: float | None) -> float | None:
    return x if x is not None and math.isfinite(x) else None


def combined_equity_rows(comb: Combination, sleeves: Sequence[SleeveRun]) -> list[EquityRow]:
    """Engine-format rows: positions scaled by `capital / sleeve equity`; cash = equity −
    positions (absorbs transfer costs)."""
    out = []
    for i, d in enumerate(comb.sessions):
        pv = gross = 0.0
        n = 0
        has_gross = False
        for k, s in enumerate(sleeves):
            r = s.equity[i]
            scale = comb.capital[k][i] / r.equity if r.equity > 0 else 0.0
            pv += scale * r.positions_value
            if r.gross_value is not None:
                has_gross = True
            gross += scale * (r.gross_value if r.gross_value is not None else r.positions_value)
            n += r.n_positions
        e = comb.equity[i]
        out.append(EquityRow(d, e - pv, pv, e, n, gross if has_gross else None,
                             pv if has_gross else None))  # fmt: skip
    return out


def run_ensemble(
    ev: EnsembleEvaluator,
    period: PeriodArg,
    *,
    run_kind: str = "backtest",
    variant: Mapping[str, float] | None = None,
    minute: bool = False,
    unlock: Any = None,
) -> EnsembleOutcome:
    """Gate, run the sleeves, combine, log the ensemble row, then the component rows."""
    from trdl.engine.engine import (
        HOLDOUT_KINDS,
        equity_csv_bytes,
        events_csv_bytes,
        simulate_store,
    )
    from trdl.eval.cache import (
        PANEL_DATA_PREFIXES,
        CachingStore,
        FeatureKnobs,
        cached_panel_strategy,
        data_fingerprint,
    )
    from trdl.report.trades import trades_csv_bytes
    from trdl.safeguards.holdout import REFUSED, HoldoutError, HoldoutLock
    from trdl.safeguards.run_kinds import admit_run_kind
    from trdl.strategies import strategy_hash as strategy_hash_of

    t0 = time.perf_counter()
    started = dt.datetime.now(dt.UTC)
    if variant is not None and run_kind not in VARIANT_KINDS:
        raise ValueError(f"a variant run needs run_kind in {sorted(VARIANT_KINDS)}")
    spec = ev.resolve(period)
    cfg = variant_config(ev.cfg, variant) if variant else ev.cfg
    log = ev.runlog
    cv = (ev.code_version or (lambda: code_git_sha(ev.settings.project_root)))()
    shash = ev.strategy_hash(cfg)
    ens = ev.loaded.ensemble
    cfg_rec: dict[str, Any] = cfg.to_dict()
    if minute:
        cfg_rec["fill_model"] = "minute (per sleeve, see component rows)"
    base = RunInput(
        started_at_utc=started, finished_at_utc=started, status="error",
        research_family=ev.family, strategy_name=ens.name, strategy_hash=shash,
        rule_text=ev.loaded.canonical_text, params_json="{}",
        engine_config_json=canonical_json(cfg_rec), period_name=spec.name,
        start_date=spec.start, end_date=spec.end,
        period_override_reason=spec.override_reason, code_git_sha=cv.sha,
        code_dirty=cv.dirty, run_kind=run_kind, eval_id=ev.eval_id,
        rule_body_hash=ev.loaded.ensemble_hash,
    )  # fmt: skip

    def refuse(msg: str) -> HoldoutError:
        now = dt.datetime.now(dt.UTC)
        log.append_run(dataclasses.replace(base, status=REFUSED, finished_at_utc=now, error=msg))
        return HoldoutError(msg)

    if spec.touches_holdout and run_kind not in HOLDOUT_KINDS:
        raise ValueError(f"run_kind {run_kind!r} not allowed on a holdout period")
    if not spec.touches_holdout and run_kind.startswith("holdout"):
        raise ValueError(f"run_kind {run_kind!r} needs a period touching the holdout")
    kind, admission = admit_run_kind(base, log.list_runs())  # D-069: kind not trusted
    base = dataclasses.replace(base, run_kind=kind)
    found = HoldoutLock(log, git_sha=lambda: cv.sha).require(spec, shash, base)
    if found is not None:
        base = dataclasses.replace(base, holdout_unlock_id=found.unlock_id)
        if unlock is not None and unlock.unlock_id != found.unlock_id:
            raise refuse("passed unlock is not the unlock row of this ensemble strategy hash")
        if cv.dirty:
            raise refuse("holdout run refused: code tree is dirty (D-022)")
        if cv.sha != found.code_git_sha:
            raise refuse(f"holdout run refused: code sha {cv.sha} differs from the unlock's "
                         f"{found.code_git_sha} (D-022)")  # fmt: skip
        if kind == "holdout" and any(
            (r.status, r.run_kind, r.holdout_unlock_id) == ("ok", "holdout", found.unlock_id)
            for r in log.list_runs()
        ):
            raise refuse(f"unlock {found.unlock_id} already has an ok holdout run (D-022)")

    e0 = float(cfg.initial_cash)
    w0 = initial_weights(ens.weights, ev.ids)
    try:
        sleeves: list[SleeveRun] = []
        for k, mid in enumerate(ev.ids):
            mev = ev.members[mid]
            cfg_k = dataclasses.replace(cfg, initial_cash=w0[k] * e0)
            store = mev._store(cfg_k)
            strat = mev.load(ev.member_params[mid])
            wrapped = strat
            if mev._cache is not None:
                wrapped = cached_panel_strategy(
                    strat, mev._cache, snapshot=data_fingerprint(store, PANEL_DATA_PREFIXES),
                    knobs=FeatureKnobs.of(cfg_k), stats=Counter(),
                )  # fmt: skip
            state, _ = simulate_store(
                store, wrapped, cfg_k, spec.start, spec.end, found,
                shash if found is not None else None,
                minute=mev._minute_mode(store) if minute else None,
                inputs=store if isinstance(store, CachingStore) else None,
            )  # fmt: skip
            sleeves.append(SleeveRun(mid, cfg_k, strat, mev, tuple(state.equity),
                                     tuple(state.trades), tuple(state.events),
                                     store.snapshot_hash()))  # fmt: skip
        sessions = [r.session for r in sleeves[0].equity]
        for s in sleeves[1:]:
            if [r.session for r in s.equity] != sessions:
                raise ValueError(f"sleeve {s.id} sessions differ from sleeve {sleeves[0].id}")
        rets = [sleeve_returns([r.equity for r in s.equity], s.cfg.initial_cash) for s in sleeves]

        def bps(k: int, i: int) -> float:
            c = realised_cost_bps(sleeves[k].trades, sessions[i])
            return DEFAULT_TRANSFER_BPS if c is None else c

        comb = combine(
            sessions,
            rets,
            e0,
            start_weights=w0,
            rebalance=ens.rebalance,
            target=target_weights_fn(ens.weights, ev.ids, rets),
            cost_bps=bps,
        )
        rows = combined_equity_rows(comb, sleeves)
        all_trades = [t for s in sleeves for t in s.trades]
        trades_csv = _trades_csv([(s.id, s.trades) for s in sleeves])
        equity_csv = equity_csv_bytes(rows)
        rh = results_hash_of(trades_csv, equity_csv)
        m = em.compute_metrics(rows, all_trades, e0)
        transfer = math.fsum(c for c, _ in comb.costs.values())
        metrics = {
            **json.loads(m.to_json()),  # sharpe_daily etc. (trials / DSR read it)
            "ensemble": {
                "ensemble_hash": ev.loaded.ensemble_hash,
                "registration_seq": ev.registration.seq,
                "members": list(ev.ids),
                "weights": ens.weights.kind,
                "rebalance": ens.rebalance,
                "n_rebalances": len(comb.costs),
                "transfer_cost_total": transfer,
                "approximation": APPROXIMATION,
            },
            **admission,
        }
        snapshot = sleeves[0].snapshot
        rec = log.append_run(dataclasses.replace(
            base, status="ok", finished_at_utc=dt.datetime.now(dt.UTC),
            data_snapshot_hash=snapshot, results_hash=rh, n_trades=len(all_trades),
            metrics_json=canonical_json(metrics),
        ))  # fmt: skip
    except HoldoutError:
        raise
    except Exception as exc:
        log.append_run(dataclasses.replace(
            base, status="error", finished_at_utc=dt.datetime.now(dt.UTC),
            error=f"{type(exc).__name__}: {exc}",
        ))  # fmt: skip
        raise

    paths = DataPaths.from_settings(ev.settings)
    run_dir = paths.run_dir(rec.run_id)
    events = sorted((e for s in sleeves for e in s.events), key=lambda e: e.session)
    w_rows = [[sessions[i] if i >= 0 else "initial", *w] for i, w in sorted(comb.weights.items())]
    files = {
        "trades.csv": trades_csv,
        "equity.csv": equity_csv,
        "events.csv": events_csv_bytes(events),
        "sleeves.csv": _csv(
            ["session", *ev.ids],
            [
                [d, *(comb.capital[k][i] for k in range(len(ev.ids)))]
                for i, d in enumerate(sessions)
            ],
        ),  # fmt: skip
        "weights.csv": _csv(["session", *ev.ids], w_rows),
        "rebalance_costs.csv": _csv(
            ["session", "cost", *(f"bps_{x}" for x in ev.ids)],
            [[sessions[i], c, *b] for i, (c, b) in sorted(comb.costs.items())],
        ),
        "ensemble.trdl-ens": ev.loaded.canonical_text.encode(),
    }
    for name, data in files.items():
        atomic_write_bytes(run_dir / name, data, ev.settings)

    comp_ids: list[str] = []
    for s in sleeves:
        t_csv = trades_csv_bytes(s.trades)
        e_csv = equity_csv_bytes(s.equity)
        sm = em.compute_metrics(list(s.equity), list(s.trades), s.cfg.initial_cash)
        crec = log.append_run(RunInput(
            started_at_utc=started, finished_at_utc=dt.datetime.now(dt.UTC), status="ok",
            research_family=ev.family, strategy_name=s.strategy.name,
            strategy_hash=strategy_hash_of(s.strategy, s.cfg), rule_text=s.strategy.rule_text,
            params_json=canonical_json(dict(s.strategy.params)),
            engine_config_json=canonical_json(s.cfg.to_dict()), period_name=spec.name,
            start_date=spec.start, end_date=spec.end,
            period_override_reason=spec.override_reason, code_git_sha=cv.sha,
            code_dirty=cv.dirty, holdout_unlock_id=base.holdout_unlock_id,
            data_snapshot_hash=s.snapshot, results_hash=results_hash_of(t_csv, e_csv),
            n_trades=len(s.trades),
            metrics_json=canonical_json({
                "sleeve": s.id, "ensemble_run_id": rec.run_id,
                "sharpe": _fin(sm.sharpe), "total_return": _fin(sm.total_return),
                "minute": minute,
            }),
            run_kind="component", eval_id=ev.eval_id,
            rule_body_hash=getattr(s.strategy, "rule_body_hash", None),
            parent_run_id=rec.run_id,
        ))  # fmt: skip
        d = paths.run_dir(crec.run_id)
        atomic_write_bytes(d / "trades.csv", t_csv, ev.settings)
        atomic_write_bytes(d / "equity.csv", e_csv, ev.settings)
        atomic_write_bytes(d / "events.csv", events_csv_bytes(s.events), ev.settings)
        comp_ids.append(crec.run_id)

    eq = [r.equity for r in rows]
    import polars as pl

    daily = pl.DataFrame(
        {"session": sessions, "equity": eq, "ret": em.daily_returns(eq, e0)},
        schema={"session": pl.Date, "equity": pl.Float64, "ret": pl.Float64},
    )
    tags = dict(variant) if variant else {}
    if minute:
        tags["fill_model_minute"] = 1.0
    return EnsembleOutcome(
        run_id=rec.run_id, run_dir=run_dir, run_kind=kind, eval_id=ev.eval_id, period=spec,
        params={}, variant=tags or None, strategy_hash=shash, results_hash=rh, metrics=m,
        daily=daily, trades=tuple(all_trades), events=tuple(events),
        seconds=time.perf_counter() - t0, cache={}, combination=comb,
        sleeves=tuple(sleeves), component_run_ids=tuple(comp_ids),
    )  # fmt: skip


# --------------------------------------------------------------------------- verdict

NO_PARAMS_IDS = ("C7", "C8")
NO_PARAMS = "N/A (no params)"


def no_params_verdict(v: Any) -> Any:
    """§7a.2: an ensemble has no grid, so C7 (walk-forward selection) and C8 (stability) are
    reported "N/A (no params)" (status `info`, never failing); the verdict is re-derived with
    `verdict.judge`'s rule (any failing → REJECT, else any pending → PENDING, else PROMISING)."""
    from trdl.eval.verdict import (
        INFO,
        PENDING,
        PENDING_VERDICT,
        PROMISING,
        REJECT,
        order_results,
    )

    res = tuple(
        dataclasses.replace(r, status=INFO, value=NO_PARAMS, detail="pre-registered ensemble")
        if r.id in NO_PARAMS_IDS
        else r
        for r in v.results
    )
    if any(r.failing for r in res):
        out = REJECT
    elif any(r.status == PENDING for r in res):
        out = PENDING_VERDICT
    else:
        out = PROMISING
    return dataclasses.replace(v, verdict=out, results=order_results(res))


# --------------------------------------------------------------------------- baselines


@dataclasses.dataclass(frozen=True)
class _Seed:
    equity: list[float]
    trades: list[Any]
    counters: Mapping[str, int]


def ensemble_baselines(
    ev: EnsembleEvaluator,
    main: EnsembleOutcome,
    *,
    seeds: int = 200,
    run_kind: str = "baseline",
    log: bool = True,
    unlock: Any = None,
) -> Any:
    """Random-entry baselines of an ensemble run (module doc) → `BaselineReport`."""
    from trdl.eval.baseline_sim import SimRules, load_market
    from trdl.eval.baselines import (
        BAND_KIND,
        RANDOM_KINDS,
        BaselineReport,
        SeedBand,
        _log,
        _rebalance_fraction,
        distribution,
        ew_index,
        period_key,
        run_random,
        spy_buy_and_hold,
        trade_templates,
    )
    from trdl.eval.cache import PANEL_DATA_PREFIXES, FeatureKnobs, cached_panel_strategy
    from trdl.eval.cache import data_fingerprint as _fp
    from trdl.strategies import strategy_hash as strategy_hash_of

    assert main.combination is not None
    t0 = time.perf_counter()
    spec = main.period
    comb = main.combination
    ens = ev.loaded.ensemble
    e0 = float(ev.cfg.initial_cash)
    per_kind: dict[str, list[list[list[float]]]] = {k: [] for k in RANDOM_KINDS}
    n_seed_trades: dict[str, list[int]] = {k: [0] * seeds for k in RANDOM_KINDS}
    counters: dict[str, Counter[str]] = {k: Counter() for k in RANDOM_KINDS}
    modes: dict[str, str] = {}
    first_market = None
    t_market = 0.0
    for s in main.sleeves:
        mev = s.evaluator
        store = mev._store(s.cfg)
        wrapped = s.strategy
        if mev._cache is not None:
            wrapped = cached_panel_strategy(
                s.strategy, mev._cache, snapshot=_fp(store, PANEL_DATA_PREFIXES),
                knobs=FeatureKnobs.of(s.cfg), stats=Counter(),
            )  # fmt: skip
        pf = s.strategy.portfolio_spec()
        tm = time.perf_counter()
        mk = load_market(store, wrapped, s.cfg, spec.start, spec.end, unlock=unlock,
                         benchmark=pf.benchmark)  # fmt: skip
        t_market += time.perf_counter() - tm
        if list(mk.sessions) != list(comb.sessions):
            raise ValueError(f"baseline market sessions of sleeve {s.id} differ from its run")
        if first_market is None:
            first_market = mk
        sh = strategy_hash_of(s.strategy, s.cfg)
        daily = _sleeve_daily(s)
        templates = trade_templates(s.trades, daily)
        frac = _rebalance_fraction(s.strategy) if pf.rebalance != "daily" else None
        for kind in RANDOM_KINDS:
            rebalance = kind == "random_select" and pf.rebalance != "daily"
            modes.setdefault(kind, "rebalance" if rebalance else "signal")
            rules = SimRules.of(pf, rebalance=rebalance, matched=not rebalance)
            res = run_random(mk, kind, templates, rules, s.cfg, strategy_hash=sh, seeds=seeds,
                             rebalance_frac=frac)  # fmt: skip
            per_kind[kind].append([sleeve_returns(r.equity, s.cfg.initial_cash) for _, r in res])
            for i, (_, r) in enumerate(res):
                counters[kind].update(r.counters)
                n_seed_trades[kind][i] += len(r.trades)
        del mk
    assert first_market is not None
    dists = {}
    band = None
    strat_tr = em.total_return(main.daily["equity"].to_list(), e0)
    for kind in RANDOM_KINDS:
        t1 = time.perf_counter()
        curves = [
            _Seed(list(replay(comb, [per_kind[kind][k][i] for k in range(len(main.sleeves))],
                              e0, ens.rebalance).equity), [None] * n_seed_trades[kind][i], {})
            for i in range(seeds)
        ]  # fmt: skip
        if kind == BAND_KIND:
            band = SeedBand.of(first_market.sessions, [c.equity for c in curves])
        d = distribution(kind, curves, e0, main.metrics.sharpe, strat_tr, len(main.trades),
                         time.perf_counter() - t1, mode=modes.get(kind, "signal"))  # fmt: skip
        dists[kind] = dataclasses.replace(d, counters=dict(counters[kind]))
    cfg0 = main.sleeves[0].cfg
    spy = spy_buy_and_hold(first_market, dataclasses.replace(cfg0, initial_cash=e0))
    ew_g, ew_n = ew_index(first_market, dataclasses.replace(cfg0, initial_cash=e0))
    report = BaselineReport(
        period=period_key(spec.start, spec.end), strategy_hash=main.strategy_hash,
        distributions=dists, spy=spy, ew_gross=ew_g, ew_net=ew_n,
        market_seconds=t_market, seconds=time.perf_counter() - t0, band=band,
    )  # fmt: skip
    if log:
        ids = _log(ev, spec, report, ev.load({}), run_kind, list(first_market.sessions))
        report = dataclasses.replace(report, run_ids=tuple(ids))
    return report


def _sleeve_daily(s: SleeveRun) -> Any:
    import polars as pl

    eq = [r.equity for r in s.equity]
    return pl.DataFrame(
        {
            "session": [r.session for r in s.equity],
            "equity": eq,
            "ret": sleeve_returns(eq, s.cfg.initial_cash),
        },
        schema={"session": pl.Date, "equity": pl.Float64, "ret": pl.Float64},
    )


__all__ = [
    "DEFAULT_TRANSFER_BPS",
    "ENSEMBLE_SUFFIX",
    "Combination",
    "EnsembleEvaluator",
    "EnsembleInfo",
    "EnsembleOutcome",
    "combine",
    "ensemble_baselines",
    "equal_weights",
    "initial_weights",
    "no_params_verdict",
    "inverse_vol_weights",
    "is_ensemble_file",
    "realised_cost_bps",
    "rebalance_due",
    "replay",
    "run_ensemble",
    "sleeve_returns",
    "target_weights_fn",
]
