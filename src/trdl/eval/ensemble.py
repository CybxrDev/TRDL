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
* **Sleeves** (D-075) run the ordinary engine simulation (no logging inside), EACH with the
  full sleeve capital `E0 = cfg.initial_cash` (default $100k, `--sleeve-capital`), so every
  sleeve trades the book its rule assumes (no commission-minimum or volume-cap distortion from
  a small sleeve), with the shared period, data and engine config. The sleeve capital enters
  the strategy hash (`initial_cash` + `dsl.ensemble.CAPITAL_MODEL`).
* **Combination** (`combine`): sleeve capitals compound on their own sleeve's daily returns
  (weights drift). At each sleeve rebalance session t (first session of a new month /
  quarter, `never` = no reset), AFTER t's returns: target weights `w_t`, transfer cost
  `Σ_k |w_k,t·E_t − C_k,t| · c_k,t / 1e4` where `c_k,t` = sleeve k's average realised per-side
  cost (bps) over the sides of its trades exited ≤ t (default 10 bps when none), then
  `C_k = w_k,t · (E_t − cost)`. So the ensemble return is the weighted sum of the sleeve
  returns, with weights drifting between resets; the ensemble starts at `E0` (its units).
* **Inverse-vol** weights at t use sleeve daily returns of the last N sessions ≤ t only
  (sample std, ddof 1); fewer than N/2 observations (or a non-positive / non-finite σ) →
  equal weights. The initial allocation (before any return) is equal.
* **Units** (D-075): the ensemble row, `equity.csv`, `trades.csv`, `EnsembleOutcome.trades`
  and its metrics are in ENSEMBLE units: sleeve `k` at session i is scaled by
  `capital[k][i] / sleeve equity[k][i]` (constant between resets); a trade takes the scale of
  its entry session (`ensemble_unit_trades`; money and share fields scaled). `component` rows
  and their run dirs keep the sleeve's own units ($E0 book).
* **Outputs**: `equity.csv` (engine format; cash/positions scaled from the sleeves),
  `trades.csv` (all sleeve trades, `sleeve` column first, ensemble units),
  `sleeves.csv`, `weights.csv`, `rebalance_costs.csv`, `ensemble.trdl-ens` (canonical text).
  `results_hash = results_hash_of(trades.csv, equity.csv)`; deterministic.
* **Random baselines** (`ensemble_baselines`, D-070): one random portfolio per seed over the
  UNION of all members' trades (each sleeve trade's signal session and hold, its size rescaled
  by the sleeve's capital share), drawn from the union of the members' point-in-time universes
  (`UnionUniverse`), seeds derived from the ensemble strategy hash. SPY / EW come from the same
  union market. Logged as `baseline` (holdout: `holdout_baseline`) summary rows, never trials;
  on the holdout the market read is gated by the ensemble's unlock and strategy hash.
* **Verdict** (D-070, replaces §7a.2 "N/A (no params)"): C7 = OOS consistency, ≥ 3 of the
  yearly folds 2020–2024 with net return > 0 (`oos_folds` on the R run's equity; every fold is
  out of sample since nothing is selected); C8 = no member fragile in its own §8.3 stability
  sweep (`member_stability`: reused from a verified research report of the member alone on
  the same R, else swept here as ordinary counted `sweep` trials and labelled so).
* **Holdout flow**: `eval.holdout_flow` freezes / unlocks / runs an ensemble by its
  strategy hash; `EnsembleEvaluator(source=…)` runs the frozen ensemble text.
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
from trdl.dsl.ensemble import (
    CAPITAL_MODEL,
    LoadedEnsemble,
    Weights,
    ensemble_strategy_hash,
    load_ensemble,
)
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
    "ensemble combination: every sleeve runs at the full sleeve capital (D-075); ensemble "
    "return = weight-drifted sum of sleeve returns, reset at sleeve rebalances; transfer cost = "
    "sum |delta| x realised per-side sleeve cost (default 10 bps)"
)
TRADE_UNITS = "ensemble (sleeve trade x sleeve scale at entry session)"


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
        source: str | None = None,
        sleeve_capital: float | None = None,
    ) -> None:
        from trdl.dsl.lexer import decode_source

        self.rule_path = Path(path)
        # `source` (ensemble verdict holdout flow): the frozen ensemble text; `path` is then only a
        # label
        self.source = source if source is not None else decode_source(self.rule_path.read_bytes())
        self.settings = settings
        self.cfg = cfg or EngineConfig()
        if sleeve_capital is not None:  # D-075: every sleeve's (and the ensemble's) E0
            self.cfg = dataclasses.replace(self.cfg, initial_cash=float(sleeve_capital))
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
        self._member_kw: dict[str, Any] = {
            "cache": cache, "cache_dir": cache_dir, "override_reason": override_reason,
            "code_version": code_version,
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


MONEY_FIELDS = (
    "gross_pnl", "net_pnl", "net_pnl_unknown_full_loss", "entry_commission",
    "exit_commission_and_fees", "dividends_cash", "borrow_fee_cash", "resize_cost",
)  # fmt: skip
SHARE_FIELDS = ("shares_entry", "shares_exit", "max_shares")


def sleeve_scales(comb: Combination, sleeves: Sequence[SleeveRun]) -> list[list[float]]:
    """`scale[k][i] = capital[k][i] / sleeve equity[k][i]`: ensemble dollars per sleeve
    dollar during session i (constant between sleeve resets; 0 for a busted sleeve)."""
    return [
        [comb.capital[k][i] / r.equity if r.equity > 0 else 0.0 for i, r in enumerate(s.equity)]
        for k, s in enumerate(sleeves)
    ]


def scale_trade(t: TradeRecord, f: float) -> TradeRecord:
    """`t` in units `f`× its own: money and share fields × f (shares become fractional);
    prices, bps, percentages, dates and flags unchanged."""
    upd: dict[str, Any] = {k: getattr(t, k) * f for k in MONEY_FIELDS}
    for k in SHARE_FIELDS:
        v = getattr(t, k)
        upd[k] = None if v is None else float(v) * f
    return dataclasses.replace(t, **upd)


def ensemble_unit_trades(
    comb: Combination, sleeves: Sequence[SleeveRun]
) -> list[list[TradeRecord]]:
    """Every sleeve's trades in ENSEMBLE units (D-075): each trade scaled by its sleeve's
    `sleeve_scales` at the trade's entry session (exact for a trade that does not span a sleeve
    reset; one held across a reset keeps its entry scale). Sleeve-unit trades stay on the
    `component` rows."""
    scales = sleeve_scales(comb, sleeves)
    sidx = {d: i for i, d in enumerate(comb.sessions)}
    return [
        [scale_trade(t, scales[k][sidx[t.entry_session]]) for t in s.trades]
        for k, s in enumerate(sleeves)
    ]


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

    e0 = float(cfg.initial_cash)  # D-075: the sleeve capital = the ensemble's E0
    w0 = initial_weights(ens.weights, ev.ids)
    try:
        sleeves: list[SleeveRun] = []
        for mid in ev.ids:
            mev = ev.members[mid]
            cfg_k = cfg  # D-075: every sleeve runs at the full sleeve capital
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
        scaled = ensemble_unit_trades(comb, sleeves)
        all_trades = [t for ts in scaled for t in ts]
        trades_csv = _trades_csv([(s.id, ts) for s, ts in zip(sleeves, scaled, strict=True)])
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
                "capital_model": CAPITAL_MODEL,
                "sleeve_capital": e0,
                "trade_units": TRADE_UNITS,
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


# --------------------------------------------------------------------------- verdict (D-070)

DEFAULT_FOLD_YEARS = (2020, 2021, 2022, 2023, 2024)
Fold = tuple[str, dt.date, dt.date]  # (name, start, end), both inclusive


def yearly_folds(years: Sequence[int] = DEFAULT_FOLD_YEARS) -> tuple[Fold, ...]:
    """D-070 C7 folds: one per calendar year (default 2020–2024)."""
    return tuple((str(y), dt.date(y, 1, 1), dt.date(y, 12, 31)) for y in years)


@dataclasses.dataclass(frozen=True)
class FoldResult:
    name: str
    start: dt.date
    end: dt.date
    sessions: int
    net_return: float | None  # None: no session of the fold in the run

    @property
    def positive(self) -> bool | None:
        return None if self.net_return is None else self.net_return > 0.0


def oos_folds(daily: Any, initial_cash: float, folds: Sequence[Fold]) -> tuple[FoldResult, ...]:
    """Net return of each fold sliced from one run's equity (`daily`: session, equity): the
    fold's last equity over the equity at the session before its first (or the initial cash).
    An ensemble has fixed members and weights (no IS selection), so every fold is out of
    sample; slicing the R run keeps the positions it carries across fold boundaries."""
    sess = daily.get_column("session").to_list()
    eq = daily.get_column("equity").to_list()
    out = []
    for name, lo, hi in folds:
        idx = [i for i, d in enumerate(sess) if lo <= d <= hi]
        if not idx:
            out.append(FoldResult(name, lo, hi, 0, None))
            continue
        base = eq[idx[0] - 1] if idx[0] > 0 else float(initial_cash)
        net = eq[idx[-1]] / base - 1.0 if base > 0 else None
        out.append(FoldResult(name, sess[idx[0]], sess[idx[-1]], len(idx), _fin(net)))
    return tuple(out)


def c7_oos_consistency(folds: Sequence[FoldResult], min_positive: int = 3) -> Any:
    """D-070 C7 for an ensemble: ≥ `min_positive` folds with net return > 0. Pass once that
    many are positive; fail when even the missing folds could not reach it; else
    insufficient (a fail too)."""
    from trdl.eval.verdict import FAIL, INSUFFICIENT, PASS, CriterionResult

    pos = sum(1 for f in folds if f.positive is True)
    missing = [f.name for f in folds if f.positive is None]
    if pos >= min_positive:
        status = PASS
    elif pos + len(missing) < min_positive:
        status = FAIL
    else:
        status = INSUFFICIENT
    cells = ", ".join(
        f"{f.name} {'n/a' if f.net_return is None else f'{100 * f.net_return:+.2f}%'}"
        for f in folds
    )
    detail = "fixed members and weights: every fold is out of sample (D-070)"
    if missing:
        detail += f"; no sessions in fold(s) {', '.join(missing)}"
    return CriterionResult(
        "C7", "OOS consistency (ensemble folds)", status,
        f"positive folds {pos}/{len(folds)} ({cells})",
        f"≥ {min_positive} of {len(folds)} folds with net return > 0", detail,
    )  # fmt: skip


@dataclasses.dataclass(frozen=True)
class MemberStability:
    """One member's own §8.3 stability assessment on R: `reused` from a verified research
    report of the same member strategy hash and R, or `swept` here (its sweep points are
    logged as counted `sweep` trials, `run_ids`)."""

    id: str
    strategy_hash: str
    source: str  # reused | swept
    eval_id: str | None
    run_ids: tuple[str, ...]
    applicable: bool
    fragile: bool | None
    reasons: tuple[str, ...]

    def label(self) -> str:
        what = ("no declared param range" if not self.applicable
                else "n/a" if self.fragile is None
                else "FRAGILE" if self.fragile else "not fragile")  # fmt: skip
        how = (f"reused from eval {self.eval_id}" if self.source == "reused"
               else f"swept here: {len(self.run_ids)} sweep run(s) logged as trials")  # fmt: skip
        return f"{self.id}: {what} ({how})"


def find_member_stability(
    log: RunLog, strategy_hash: str, start: dt.date, end: dt.date
) -> tuple[str, Mapping[str, Any]] | None:
    """The latest research eval of `strategy_hash` on exactly `[start, end]` whose verified
    `report.json` has a stability summary → (eval_id, summary)."""
    from trdl.eval.holdout_flow import FrozenError, research_report

    for row in reversed(log.list_evals()):
        if row.eval_kind != "research" or row.strategy_hash != strategy_hash:
            continue
        try:
            rep = research_report(log, row)
        except FrozenError:
            continue
        r = rep.get("research") or {}
        if (r.get("start"), r.get("end")) != (start.isoformat(), end.isoformat()):
            continue
        st = rep.get("stability")
        if isinstance(st, dict) and isinstance(st.get("applicable"), bool):
            return row.eval_id, st
    return None


def member_stability(
    ev: EnsembleEvaluator,
    research: tuple[dt.date, dt.date],
    *,
    workers: int = 1,
    say: Callable[[str], None] | None = None,
) -> tuple[MemberStability, ...]:
    """D-070 C8 inputs: each member's own stability on R at its registered params (module
    doc of `eval.stability`). Reused when a research report of the member alone (same
    strategy hash = same rule, params and engine config) on the same R has one; otherwise the
    member's neighbourhood is swept here as ordinary counted `sweep` trials (family: the
    member's own display name)."""
    from trdl.eval.stability import stability
    from trdl.strategies import strategy_hash as strategy_hash_of

    log = ev.runlog
    out = []
    for lm in ev.loaded.members:
        mid = lm.member.id
        params = ev.member_params[mid]
        strat = ev.members[mid].load(params)
        h = strategy_hash_of(strat, ev.cfg)
        found = find_member_stability(log, h, research[0], research[1])
        if found is not None:
            eid, st = found
            app = bool(st["applicable"])
            frag = st.get("fragile") if app else None
            out.append(MemberStability(mid, h, "reused", eid, (), app,
                                       frag if isinstance(frag, bool) else None,
                                       tuple(str(x) for x in st.get("reasons") or ())))  # fmt: skip
            continue
        if say:
            say(f"member {mid}: no stability result for {h[:12]} on R, sweeping (logged trials)")
        sev = Evaluator(lm.source, ev.settings, ev.cfg, ev.eval_id, log, **ev._member_kw)
        before = {r.run_id for r in log.list_runs()}
        res = stability(sev, params, period=research, workers=workers)
        ids = tuple(r.run_id for r in log.list_runs()
                    if r.run_id not in before and r.run_kind == "sweep")  # fmt: skip
        out.append(MemberStability(mid, h, "swept", None, ids, res.applicable,
                                   res.fragile if res.applicable else None,
                                   tuple(res.assessment.reasons)))  # fmt: skip
    return tuple(out)


def c8_members(ms: Sequence[MemberStability]) -> Any:
    """D-070 C8 for an ensemble: no member fragile in its own stability sweep. A member
    without a declared param range cannot be assessed and fails, exactly as C8 for a rule."""
    from trdl.eval.verdict import FAIL, INSUFFICIENT, PASS, CriterionResult

    if not ms:
        status = INSUFFICIENT
    elif any(not m.applicable or m.fragile is True for m in ms):
        status = FAIL
    elif any(m.fragile is None for m in ms):
        status = INSUFFICIENT
    else:
        status = PASS
    reasons = "; ".join(f"{m.id}: {r}" for m in ms for r in m.reasons)
    return CriterionResult(
        "C8", "stability (members)", status, "; ".join(m.label() for m in ms),
        "no member fragile in its own stability sweep (§8.3, D-070)", reasons,
    )  # fmt: skip


def ensemble_verdict(v: Any, *replacements: Any) -> Any:
    """`v` with the criteria of the same id replaced (D-070: C7, C8), the verdict re-derived
    with `verdict.judge`'s rule (any failing → REJECT, else any pending → PENDING, else
    PROMISING)."""
    from trdl.eval.verdict import PENDING, PENDING_VERDICT, PROMISING, REJECT, order_results

    by_id = {r.id: r for r in replacements}
    res = tuple(by_id.get(r.id, r) for r in v.results)
    if any(r.failing for r in res):
        out = REJECT
    elif any(r.status == PENDING for r in res):
        out = PENDING_VERDICT
    else:
        out = PROMISING
    return dataclasses.replace(v, verdict=out, results=order_results(res))


# --------------------------------------------------------------------------- baselines


class UnionUniverse:
    """Panel strategy whose `u` is the OR of every member's own point-in-time `u` (the
    members' `prepare`, same frame and context): the ensemble's random-baseline market
    (`load_market` reads only `sid, session, u`). Exit / sizing / portfolio specs are the first
    member's (only `Plan.of` reads them there); never run through the engine."""

    version = "1"

    def __init__(self, name: str, members: Sequence[Any]) -> None:
        from trdl.engine.engine import engine_strategy

        self.name = f"union_universe_{name}"
        self.members = [engine_strategy(m) for m in members]
        self.rule_text = "\n".join(getattr(m, "rule_text", "") for m in self.members)
        self.warmup_sessions = max(m.warmup_sessions for m in self.members)

    @property
    def params(self) -> Mapping[str, Any]:
        return {}

    def validate(self, cfg: EngineConfig) -> None:
        for m in self.members:
            m.validate(cfg)

    def prepare(self, chunk: Any, ctx: Any) -> Any:
        import polars as pl

        from trdl.engine.engine import Plan

        parts = []
        for m in self.members:
            fn = getattr(m, "prepare_with_state", None) if Plan.of(m).has_state_exit else None
            p = (fn or m.prepare)(chunk, ctx)
            parts.append(p.select("sid", "session", pl.col("u").fill_null(False)))
        return (
            pl.concat(parts)
            .group_by(["sid", "session"])
            .agg(pl.col("u").any())
            .sort(["session", "sid"])
        )

    def state_exit(self, held: Any) -> Any:
        return None

    def exit_spec(self) -> Any:
        return self.members[0].exit_spec()

    def sizing_spec(self) -> Any:
        return self.members[0].sizing_spec()

    def portfolio_spec(self) -> Any:
        return self.members[0].portfolio_spec()


def union_market(ev: EnsembleEvaluator, main: EnsembleOutcome, unlock: Any = None) -> Any:
    """The random-baseline `Market` over the union of the members' universes on the run's
    period; the store's holdout check is bound to the ENSEMBLE strategy hash (its unlock)."""
    from trdl.eval.baseline_sim import load_market
    from trdl.eval.cache import PANEL_DATA_PREFIXES, FeatureKnobs, cached_panel_strategy
    from trdl.eval.cache import data_fingerprint as _fp

    store = ev._store(ev.cfg)
    wrapped = []
    for s in main.sleeves:
        w = s.strategy
        if s.evaluator._cache is not None:
            w = cached_panel_strategy(
                s.strategy, s.evaluator._cache, snapshot=_fp(store, PANEL_DATA_PREFIXES),
                knobs=FeatureKnobs.of(s.cfg), stats=Counter(),
            )  # fmt: skip
        wrapped.append(w)
    bench = main.sleeves[0].strategy.portfolio_spec().benchmark
    return load_market(store, UnionUniverse(ev.name, wrapped), ev.cfg, main.period.start,
                       main.period.end, unlock=unlock, benchmark=bench,
                       gate_hash=main.strategy_hash)  # fmt: skip


def union_templates(main: EnsembleOutcome) -> list[Any]:
    """Trade templates of the union of all members' trades: each sleeve trade's signal
    session and realised hold, its size fraction rescaled from the sleeve's equity to the
    ensemble's (× the sleeve's capital share at the signal session, before any reset).
    Ordered by (signal session, sleeve id order, sleeve template order)."""
    from trdl.eval.baselines import TradeTemplate, trade_templates

    comb = main.combination
    assert comb is not None
    sidx = {d: i for i, d in enumerate(comb.sessions)}
    k_n = len(main.sleeves)
    keyed = []
    for k, s in enumerate(main.sleeves):
        for j, t in enumerate(trade_templates(s.trades, _sleeve_daily(s))):
            i = sidx[t.signal_session]
            tot = math.fsum(comb.capital[q][i] for q in range(k_n))
            share = comb.capital[k][i] / tot if tot > 0 else 0.0
            keyed.append(((t.signal_session, k, j),
                          TradeTemplate(t.signal_session, t.hold, t.frac * share)))  # fmt: skip
    keyed.sort(key=lambda x: x[0])
    return [t for _, t in keyed]


def union_rules(main: EnsembleOutcome) -> Any:
    """Matched (signal-mode) random-portfolio rules for the union: one direction (members must
    agree), the largest member `max_position`, gross capped at the largest member cap (none if
    any member has none)."""
    from trdl.eval.baseline_sim import SimRules

    pfs = [s.strategy.portfolio_spec() for s in main.sleeves]
    dirs = {pf.direction for pf in pfs}
    if len(dirs) != 1 or not dirs <= {"long", "short"}:
        raise ValueError(f"ensemble random baselines need members of one direction, got {dirs}")
    base = SimRules.of(pfs[0], rebalance=False, matched=True)
    gross = [pf.max_gross for pf in pfs]
    return dataclasses.replace(
        base,
        max_position=max(float(pf.max_position or 1.0) for pf in pfs),
        max_gross=None if any(g is None for g in gross) else max(gross),  # type: ignore[type-var]
    )


def union_applicable(main: EnsembleOutcome) -> bool:
    """The union path (`union_rules`) expresses the members: all single-sided, one
    direction. Else the per-member path (`member_seed_curves`, D-077)."""
    dirs = {s.strategy.portfolio_spec().direction for s in main.sleeves}
    return len(dirs) == 1 and dirs <= {"long", "short"}


PER_MEMBER_NOTE = (
    "per-member baselines (D-077, M7 §7a.3): each member's own random baselines (its own "
    "seeds and rules), seed index i of every member combined along the ensemble's weights "
    "and transfer-cost path"
)


def member_seed_curves(
    ev: EnsembleEvaluator,
    main: EnsembleOutcome,
    *,
    seeds: int,
    kinds: Sequence[str],
    unlock: Any = None,
) -> dict[str, tuple[list[Any], str, str, tuple[str, ...]]]:
    """D-077 / M7 §7a.3 ensemble random baselines: per kind, `seeds` combined results
    (`FastResult`: ensemble equity, all members' trades, summed counters) + mode, engine and
    notes. Member k's seed i is `seed_of(member k strategy hash, period, kind, i)` drawn by
    `baselines.seed_results` exactly as the member's own `run_baselines` (sleeve capital,
    D-075); seed i of every member is combined with `replay` on the ensemble's weights path
    and per-sleeve transfer-cost path. The store's holdout read check binds to the ENSEMBLE
    strategy hash (its unlock)."""
    from trdl.eval.baseline_sim import FastResult
    from trdl.eval.baselines import seed_results
    from trdl.eval.cache import PANEL_DATA_PREFIXES, FeatureKnobs, cached_panel_strategy
    from trdl.eval.cache import data_fingerprint as _fp
    from trdl.strategies import strategy_hash as strategy_hash_of

    comb = main.combination
    assert comb is not None
    spec = main.period
    e0 = float(ev.cfg.initial_cash)
    per = []
    for s in main.sleeves:
        store = s.evaluator._store(s.cfg)
        w = s.strategy
        if s.evaluator._cache is not None:
            w = cached_panel_strategy(
                s.strategy, s.evaluator._cache, snapshot=_fp(store, PANEL_DATA_PREFIXES),
                knobs=FeatureKnobs.of(s.cfg), stats=Counter(),
            )  # fmt: skip
        r = seed_results(store, s.strategy, w, s.cfg, spec.start, spec.end, s.trades,
                         _sleeve_daily(s), strategy_hash=strategy_hash_of(s.strategy, s.cfg),
                         seeds=seeds, kinds=kinds, unlock=unlock,
                         gate_hash=main.strategy_hash)  # fmt: skip
        if list(r.sessions) != list(comb.sessions):
            raise ValueError(f"member {s.id} baseline sessions differ from the ensemble run")
        per.append(r)
    rebalance = ev.loaded.ensemble.rebalance
    out: dict[str, tuple[list[Any], str, str, tuple[str, ...]]] = {}
    for kind in kinds:
        res = []
        for i in range(seeds):
            parts = [r.results[kind][i] for r in per]
            rets = [sleeve_returns(p.equity, s.cfg.initial_cash)
                    for p, s in zip(parts, main.sleeves, strict=True)]  # fmt: skip
            c = replay(comb, rets, e0, rebalance)
            cnt: Counter[str] = Counter()
            for p in parts:
                cnt.update(p.counters)
            res.append(FastResult(list(c.equity), [t for p in parts for t in p.trades], cnt))
        modes = {r.modes[kind] for r in per}
        engine = "full" if any(r.engines[kind] == "full" for r in per) else "fast"
        notes = [PER_MEMBER_NOTE]
        notes += [f"{s.id}: {n}" for s, r in zip(main.sleeves, per, strict=True)
                  for n in (f"mode {r.modes[kind]}, {r.engines[kind]} engine",
                            *r.notes[kind])]  # fmt: skip
        mode = modes.pop() if len(modes) == 1 else "mixed"
        out[kind] = (res, mode, engine, tuple(notes))
    return out


def ensemble_baselines(
    ev: EnsembleEvaluator,
    main: EnsembleOutcome,
    *,
    seeds: int = 200,
    run_kind: str = "baseline",
    log: bool = True,
    unlock: Any = None,
    kinds: Sequence[str] | None = None,
) -> Any:
    """Random-entry baselines of an ensemble run (D-070) → `BaselineReport`.

    * Single-sided members of one direction (`union_applicable`): ONE random portfolio per
      seed over the union of all members' trades (`union_templates`, matched signal mode for
      every kind) drawn from the union of the members' universes (`union_market`), simulated
      at the ensemble's capital with the ensemble's seeds (`seed_of(ensemble strategy hash,
      …)`). The random portfolio pays no sleeve transfer costs (conservative).
    * Otherwise (a long_short member, or members of different directions; D-077, M7 §7a.3):
      `member_seed_curves` — each member's own random baselines (its own seeds, its own
      rules), seed index i of every member combined along the ensemble's weights and
      transfer-cost path (`replay`).

    SPY / EW lines come from the union market in both cases."""
    from trdl.eval.baselines import (
        BAND_KIND,
        RANDOM_KINDS,
        BaselineReport,
        SeedBand,
        _log,
        distribution,
        ew_index,
        period_key,
        run_random,
        spy_buy_and_hold,
    )

    assert main.combination is not None
    t0 = time.perf_counter()
    spec = main.period
    e0 = float(ev.cfg.initial_cash)
    mk = union_market(ev, main, unlock)
    t_market = time.perf_counter() - t0
    if list(mk.sessions) != list(main.combination.sessions):
        raise ValueError("union baseline market sessions differ from the ensemble run")
    strat_tr = em.total_return(main.daily["equity"].to_list(), e0)
    dists = {}
    band = None
    if union_applicable(main):
        templates = union_templates(main)
        rules = union_rules(main)
        for kind in kinds or RANDOM_KINDS:
            t1 = time.perf_counter()
            res = run_random(mk, kind, templates, rules, ev.cfg,
                             strategy_hash=main.strategy_hash, seeds=seeds)  # fmt: skip
            if kind == BAND_KIND:
                band = SeedBand.of(mk.sessions, [r.equity for _, r in res])
            dists[kind] = distribution(kind, [r for _, r in res], e0, main.metrics.sharpe,
                                       strat_tr, len(main.trades), time.perf_counter() - t1,
                                       mode="signal")  # fmt: skip
    else:
        t1 = time.perf_counter()
        per = member_seed_curves(ev, main, seeds=seeds, kinds=kinds or RANDOM_KINDS,
                                 unlock=unlock)  # fmt: skip
        secs = (time.perf_counter() - t1) / max(1, len(per))
        for kind, (res, mode, engine, notes) in per.items():
            if kind == BAND_KIND:
                band = SeedBand.of(mk.sessions, [r.equity for r in res])
            dists[kind] = distribution(kind, res, e0, main.metrics.sharpe, strat_tr,
                                       len(main.trades), secs, mode=mode, engine=engine,
                                       notes=notes)  # fmt: skip
    spy = spy_buy_and_hold(mk, ev.cfg)
    ew_g, ew_n = ew_index(mk, ev.cfg)
    report = BaselineReport(
        period=period_key(spec.start, spec.end), strategy_hash=main.strategy_hash,
        distributions=dists, spy=spy, ew_gross=ew_g, ew_net=ew_n,
        market_seconds=t_market, seconds=time.perf_counter() - t0, band=band,
    )  # fmt: skip
    if log:
        ids = _log(ev, spec, report, ev.load({}), run_kind, list(mk.sessions))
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
    "DEFAULT_FOLD_YEARS",
    "DEFAULT_TRANSFER_BPS",
    "ENSEMBLE_SUFFIX",
    "Combination",
    "EnsembleEvaluator",
    "EnsembleInfo",
    "EnsembleOutcome",
    "FoldResult",
    "MemberStability",
    "UnionUniverse",
    "c7_oos_consistency",
    "c8_members",
    "combine",
    "ensemble_baselines",
    "ensemble_unit_trades",
    "ensemble_verdict",
    "equal_weights",
    "find_member_stability",
    "initial_weights",
    "inverse_vol_weights",
    "is_ensemble_file",
    "member_seed_curves",
    "member_stability",
    "oos_folds",
    "realised_cost_bps",
    "rebalance_due",
    "replay",
    "run_ensemble",
    "scale_trade",
    "sleeve_returns",
    "sleeve_scales",
    "target_weights_fn",
    "union_applicable",
    "union_market",
    "union_rules",
    "union_templates",
    "yearly_folds",
]
