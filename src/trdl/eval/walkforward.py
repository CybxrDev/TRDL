"""Walk-forward evaluation inside R (M3 spec §8.2).

Invariants.

* **Inside R only.** The research period is resolved through `Evaluator.resolve`, which raises
  `HoldoutError` for any period touching the holdout before anything is read or logged; every
  fold lies inside it, and every fold run is resolved again by the evaluator.
* **Folds** (`make_folds`): OOS = whole calendar years Y whose IS window fits in R (Jan 1 of
  Y − is_years ≥ R start; the last OOS year is cut at R end). Rolling IS = the `is_years`
  calendar years before Y, except that the first fold's IS starts at R start (absorbs the
  partial first year: R = 2016-12-08.. gives IS 2016-12-08..2019-12-31, OOS 2020). Anchored
  IS = R start .. Dec 31 of Y − 1. R = dev ∪ val ⇒ OOS years 2020..2024 in both modes.
* **No lookahead.** Selection uses IS runs only (IS ends the day before OOS starts). Each OOS
  run is a separate engine run on its fold (warmup may read before the fold start, nothing
  after its end); the engine's `finish` closes every open position at the fold end
  (`end_of_period`; D-051: a position without a bar on the last session closes via the stale
  rule with the unknown haircut). Documented bias: holds truncated at fold ends.
* **Grid** (`param_grid`, `thin_grid`): cartesian product of the declared param grids; if it
  has > `max_points` (64) points, each dimension keeps every k-th value counted from its
  default (so the default is always kept); k is raised one dimension at a time in name order,
  round-robin, until the product is ≤ 64 — the smallest k per dimension that reaches the cap.
* **Selection** (`select`): objective = IS Sharpe among points with ≥ `min_is_trades` IS
  trades (null Sharpe is ineligible); ties → smallest L1 distance to the defaults in grid
  steps of the declared (unthinned) grid, then lexicographic on the values in name order. No
  eligible point ⇒ the fold's OOS is cash (return 0 every session), flagged `cash`.
* **Trials** (D-023/D-037 strict): every IS grid point is logged as `run_kind="sweep"` by
  default (a counted trial per distinct param point, deduplicated by strategy hash across
  folds); `count_is_trials=False` asks for `wf_is` (spec §5), but the engine admits `wf_is` /
  `wf_oos` only with a counted parent run of the same rule + params (D-069 M-2,
  `safeguards.run_kinds`): a param point never counted before is logged as a `sweep`, an OOS
  run without one as a `backtest`. OOS runs are `wf_oos`; one
  `wf_summary` row (a counted trial) has `strategy_hash = sha256(rule_body_hash, grid, wf
  config)`. Its run dir holds the concatenated OOS `trades.csv` / `equity.csv` (results_hash
  verifiable by `runs verify --deep`) and `walkforward.csv`.
* Deterministic: same rule, data and config ⇒ same folds, choices and hashes.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import io
import itertools
import math
import secrets
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import polars as pl

from trdl.data.paths import DataPaths, atomic_write_bytes, utc_stamp
from trdl.eval import metrics as em
from trdl.eval.runner import RESEARCH, Evaluator, PeriodArg, RunJob, RunOutcome
from trdl.hashing import canonical_json, sha256_json
from trdl.report.trades import trades_csv_bytes
from trdl.safeguards.runlog import RunInput, RunRecord, code_git_sha, results_hash_of

Mode = Literal["rolling", "anchored"]
Value = int | float
MAX_GRID_POINTS = 64
MIN_IS_TRADES = 30
WF_VERSION = "m3-07/1"

# --------------------------------------------------------------------------- folds


@dataclasses.dataclass(frozen=True)
class Fold:
    index: int
    oos_year: int
    is_start: dt.date
    is_end: dt.date
    oos_start: dt.date
    oos_end: dt.date


def make_folds(r_start: dt.date, r_end: dt.date, mode: Mode, is_years: int = 3) -> tuple[Fold, ...]:
    """Folds per the module doc (rolling or anchored; one OOS calendar year per fold)."""
    if mode not in ("rolling", "anchored"):
        raise ValueError(f"mode must be rolling|anchored, got {mode!r}")
    if is_years < 1:
        raise ValueError("is_years must be >= 1")
    first = r_start.year + is_years + (0 if (r_start.month, r_start.day) == (1, 1) else 1)
    folds: list[Fold] = []
    for i, y in enumerate(range(first, r_end.year + 1)):
        is_start = r_start if mode == "anchored" or i == 0 else dt.date(y - is_years, 1, 1)
        folds.append(
            Fold(
                i,
                y,
                is_start,
                dt.date(y - 1, 12, 31),
                dt.date(y, 1, 1),
                min(dt.date(y, 12, 31), r_end),
            )
        )
    return tuple(folds)


# --------------------------------------------------------------------------- grid


@dataclasses.dataclass(frozen=True)
class ParamAxis:
    name: str
    default: Value
    values: tuple[Value, ...]  # the declared grid (unthinned), ascending

    def steps_from_default(self, v: Value) -> int:
        return abs(self.values.index(v) - self.values.index(self.default))


def param_grid(strategy: Any) -> tuple[ParamAxis, ...]:
    """Declared ranged params of a compiled DSL rule (name order); unranged params excluded."""
    params = strategy.report.params
    return tuple(
        ParamAxis(n, params[n].default, tuple(params[n].grid))
        for n in sorted(params)
        if params[n].ranged and len(params[n].grid) > 1
    )


def _thin_axis(axis: ParamAxis, k: int) -> tuple[Value, ...]:
    d = axis.values.index(axis.default)
    return tuple(v for i, v in enumerate(axis.values) if (i - d) % k == 0)


def thin_grid(
    axes: Sequence[ParamAxis], max_points: int = MAX_GRID_POINTS
) -> dict[str, tuple[Value, ...]]:
    """Per-dimension values after deterministic thinning (module doc); name order."""
    axes = sorted(axes, key=lambda a: a.name)
    ks = {a.name: 1 for a in axes}
    cur = {a.name: a.values for a in axes}
    while math.prod(len(v) for v in cur.values()) > max_points:
        progressed = False
        for a in axes:
            if math.prod(len(v) for v in cur.values()) <= max_points:
                break
            if len(cur[a.name]) > 1:
                ks[a.name] += 1
                cur[a.name] = _thin_axis(a, ks[a.name])
                progressed = True
        if not progressed:  # pragma: no cover - every axis is down to its default
            break
    return cur


def grid_points(grid: Mapping[str, Sequence[Value]]) -> list[dict[str, Value]]:
    """Cartesian product in name order (deterministic)."""
    names = sorted(grid)
    return [
        dict(zip(names, combo, strict=True))
        for combo in itertools.product(*(grid[n] for n in names))
    ]


# --------------------------------------------------------------------------- selection


@dataclasses.dataclass(frozen=True)
class ISPoint:
    params: Mapping[str, Value]
    sharpe: float | None
    n_trades: int
    run_id: str


def select(
    points: Sequence[ISPoint], axes: Sequence[ParamAxis], min_trades: int = MIN_IS_TRADES
) -> ISPoint | None:
    """Best IS point (module doc: Sharpe, then L1 grid steps to defaults, then lexicographic)."""
    by_name = {a.name: a for a in axes}
    eligible = [
        p
        for p in points
        if p.sharpe is not None and math.isfinite(p.sharpe) and p.n_trades >= min_trades
    ]
    if not eligible:
        return None

    def key(p: ISPoint) -> tuple[float, int, tuple[Value, ...]]:
        l1 = sum(by_name[n].steps_from_default(v) for n, v in p.params.items() if n in by_name)
        return (-float(p.sharpe), l1, tuple(p.params[n] for n in sorted(p.params)))  # type: ignore[arg-type]

    return min(eligible, key=key)


# --------------------------------------------------------------------------- results


@dataclasses.dataclass(frozen=True)
class WFConfig:
    mode: Mode = "rolling"
    is_years: int = 3
    max_grid_points: int = MAX_GRID_POINTS
    min_is_trades: int = MIN_IS_TRADES
    research: PeriodArg = RESEARCH
    count_is_trials: bool = True  # IS grid points logged as `sweep` (D-037 strict)


@dataclasses.dataclass(frozen=True)
class FoldResult:
    fold: Fold
    chosen: Mapping[str, Value] | None  # None ⇒ cash fold
    is_sharpe: float | None
    is_trades: int | None
    n_eligible: int
    is_points: tuple[ISPoint, ...]
    oos: RunOutcome | None
    daily: pl.DataFrame  # session, ret

    @property
    def cash(self) -> bool:
        return self.oos is None

    @property
    def oos_sharpe(self) -> float | None:
        return self.oos.metrics.sharpe if self.oos else None

    @property
    def oos_return(self) -> float:
        return (self.oos.metrics.total_return or 0.0) if self.oos else 0.0

    @property
    def oos_trades(self) -> int:
        return len(self.oos.trades) if self.oos else 0


@dataclasses.dataclass(frozen=True)
class WFResult:
    config: WFConfig
    research: tuple[dt.date, dt.date]
    grid: Mapping[str, tuple[Value, ...]]
    folds: tuple[FoldResult, ...]
    returns: pl.DataFrame  # concatenated OOS session, ret
    wf_sharpe: float | None
    wf_efficiency: float | None
    mean_is_sharpe: float | None
    positive_folds: int
    param_changes: Mapping[
        str, float
    ]  # share of consecutive non-cash folds where the choice changed
    summary_hash: str
    summary_run: RunRecord | None
    seconds: float

    def fold_rows(self) -> list[dict[str, Any]]:
        rows = []
        for f in self.folds:
            rows.append(
                {
                    "fold": f.fold.index,
                    "oos_year": f.fold.oos_year,
                    "is_start": f.fold.is_start.isoformat(),
                    "is_end": f.fold.is_end.isoformat(),
                    "oos_start": f.fold.oos_start.isoformat(),
                    "oos_end": f.fold.oos_end.isoformat(),
                    "chosen": canonical_json(dict(f.chosen)) if f.chosen is not None else "",
                    "cash": f.cash,
                    "n_eligible": f.n_eligible,
                    "is_sharpe": f.is_sharpe,
                    "is_trades": f.is_trades,
                    "oos_sharpe": f.oos_sharpe,
                    "oos_return": f.oos_return,
                    "oos_trades": f.oos_trades,
                    "oos_run_id": f.oos.run_id if f.oos else "",
                }
            )
        return rows

    def csv_bytes(self) -> bytes:
        rows = self.fold_rows()
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]) if rows else ["fold"], lineterminator="\n")
        w.writeheader()
        w.writerows({k: ("" if v is None else v) for k, v in r.items()} for r in rows)
        return buf.getvalue().encode()


# --------------------------------------------------------------------------- driver


def _cash_daily(ev: Evaluator, fold: Fold) -> pl.DataFrame:
    sessions = [d for d in ev._store(ev.cfg).sessions() if fold.oos_start <= d <= fold.oos_end]
    return pl.DataFrame(
        {"session": sessions, "ret": [0.0] * len(sessions)},
        schema={"session": pl.Date, "ret": pl.Float64},
    )


def walk_forward(ev: Evaluator, config: WFConfig = WFConfig(), *, workers: int = 1) -> WFResult:
    """Run the walk-forward (module doc) and log the IS / OOS / summary rows."""
    t0 = dt.datetime.now(dt.UTC)
    r = ev.resolve(config.research)  # raises HoldoutError before any read
    r_end = min(r.end, ev._store(ev.cfg).latest_session())  # a store refuses reads past data end
    folds = make_folds(r.start, r_end, config.mode, config.is_years)
    if not folds:
        raise ValueError(
            f"research period {r.start}..{r_end} too short for {config.is_years}y IS folds"
        )
    axes = param_grid(ev.load({}))
    grid = thin_grid(axes, config.max_grid_points)
    points = grid_points(grid) if axes else []
    is_kind = "sweep" if config.count_is_trials else "wf_is"

    is_jobs = [RunJob(p, (f.is_start, f.is_end), is_kind) for f in folds for p in points]
    is_out = ev.run_many(is_jobs, workers=workers) if is_jobs else []
    choices: list[tuple[Mapping[str, Value] | None, ISPoint | None, tuple[ISPoint, ...], int]] = []
    for i, _f in enumerate(folds):
        outs = is_out[i * len(points) : (i + 1) * len(points)]
        pts = tuple(
            ISPoint(dict(p), o.metrics.sharpe, len(o.trades), o.run_id)
            for p, o in zip(points, outs, strict=True)
        )
        n_elig = sum(1 for p in pts if p.sharpe is not None and p.n_trades >= config.min_is_trades)
        if not axes:  # no declared ranges: fixed-param per-fold OOS only
            choices.append(({}, None, (), 0))
        else:
            best = select(pts, axes, config.min_is_trades)
            choices.append((dict(best.params) if best else None, best, pts, n_elig))

    oos_idx = [i for i, c in enumerate(choices) if c[0] is not None]
    oos_jobs = [
        RunJob(dict(choices[i][0] or {}), (folds[i].oos_start, folds[i].oos_end), "wf_oos")
        for i in oos_idx
    ]
    oos_out = dict(
        zip(oos_idx, ev.run_many(oos_jobs, workers=workers) if oos_jobs else [], strict=True)
    )

    results: list[FoldResult] = []
    for i, f in enumerate(folds):
        chosen, best, pts, n_elig = choices[i]
        oos = oos_out.get(i)
        daily = oos.daily.select("session", "ret") if oos is not None else _cash_daily(ev, f)
        results.append(
            FoldResult(
                f,
                chosen,
                best.sharpe if best else None,
                best.n_trades if best else None,
                n_elig,
                pts,
                oos,
                daily,
            )
        )

    rets = pl.concat([fr.daily for fr in results]).sort("session")
    ret_list = rets.get_column("ret").to_list()
    wf_sharpe = em.sharpe(ret_list) if len(ret_list) > 1 else None
    is_sh = [fr.is_sharpe for fr in results if fr.is_sharpe is not None]
    mean_is = sum(is_sh) / len(is_sh) if is_sh else None
    eff = (
        wf_sharpe / mean_is
        if wf_sharpe is not None and mean_is is not None and mean_is > 0
        else None
    )
    chosen_seq = [fr.chosen for fr in results if fr.chosen is not None]
    changes = {
        a.name: (
            sum(1 for x, y in itertools.pairwise(chosen_seq) if x[a.name] != y[a.name])
            / (len(chosen_seq) - 1)
            if len(chosen_seq) > 1
            else 0.0
        )
        for a in axes
    }
    rule = ev.load({})
    cfg_record = {
        "version": WF_VERSION,
        "mode": config.mode,
        "is_years": config.is_years,
        "max_grid_points": config.max_grid_points,
        "min_is_trades": config.min_is_trades,
        "research": [r.start, r_end],
        "folds": [[f.is_start, f.is_end, f.oos_start, f.oos_end] for f in folds],
        "engine_config": ev.cfg.to_dict(),
    }
    summary_hash = sha256_json(
        {"rule_body_hash": rule.rule_body_hash, "grid": grid, "wf_config": cfg_record}
    )
    res = WFResult(
        config=config,
        research=(r.start, r_end),
        grid=grid,
        folds=tuple(results),
        returns=rets,
        wf_sharpe=wf_sharpe,
        wf_efficiency=eff,
        mean_is_sharpe=mean_is,
        positive_folds=sum(1 for fr in results if fr.oos_return > 0),
        param_changes=changes,
        summary_hash=summary_hash,
        summary_run=None,
        seconds=0.0,
    )
    rec = _log_summary(ev, res, rule, cfg_record, t0, ret_list)
    return dataclasses.replace(
        res, summary_run=rec, seconds=(dt.datetime.now(dt.UTC) - t0).total_seconds()
    )


def _log_summary(
    ev: Evaluator,
    res: WFResult,
    rule: Any,
    cfg_record: Mapping[str, Any],
    t0: dt.datetime,
    rets: list[float],
) -> RunRecord:
    """Append the single counted `wf_summary` row; its run dir holds the concatenated OOS
    trades/equity (so `runs verify --deep` can recompute its results_hash) and walkforward.csv."""
    trades = [t for fr in res.folds if fr.oos is not None for t in fr.oos.trades]
    trades_csv = trades_csv_bytes(trades)
    eq, lines = ev.cfg.initial_cash, ["session,equity"]
    for d, x in zip(res.returns.get_column("session").to_list(), rets, strict=True):
        eq *= 1.0 + x
        lines.append(f"{d.isoformat()},{eq!r}")
    equity_csv = ("\n".join(lines) + "\n").encode()
    metrics = {
        "wf_sharpe": res.wf_sharpe,
        "sharpe_daily": em.sharpe_daily(rets) if len(rets) > 1 else None,
        "wf_efficiency": res.wf_efficiency,
        "mean_is_sharpe": res.mean_is_sharpe,
        "positive_folds": res.positive_folds,
        "n_folds": len(res.folds),
        "cash_folds": sum(1 for fr in res.folds if fr.cash),
        "param_changes": dict(res.param_changes),
        "total_return": (eq / ev.cfg.initial_cash - 1.0) if rets else None,
        "folds": res.fold_rows(),
    }
    cv = (ev.code_version or (lambda: code_git_sha(ev.settings.project_root)))()
    paths = DataPaths.from_settings(ev.settings)
    staging = paths.runs / f".staging-wf-{utc_stamp(t0)}-{secrets.token_hex(4)}"
    for name, data in (
        ("trades.csv", trades_csv),
        ("equity.csv", equity_csv),
        ("walkforward.csv", res.csv_bytes()),
    ):
        atomic_write_bytes(staging / name, data, ev.settings)
    rec = ev.runlog.append_run(
        RunInput(
            started_at_utc=t0,
            finished_at_utc=dt.datetime.now(dt.UTC),
            status="ok",
            research_family=ev.family or rule.display_name,
            strategy_name=rule.display_name,
            strategy_hash=res.summary_hash,
            rule_text=rule.rule_text,
            params_json=canonical_json({"grid": res.grid}),
            engine_config_json=canonical_json(cfg_record),
            period_name=RESEARCH if res.config.research == RESEARCH else "custom",
            code_git_sha=cv.sha,
            code_dirty=cv.dirty,
            start_date=res.research[0],
            end_date=res.research[1],
            results_hash=results_hash_of(trades_csv, equity_csv),
            n_trades=len(trades),
            metrics_json=canonical_json(metrics),
            run_kind="wf_summary",
            eval_id=ev.eval_id,
            rule_body_hash=rule.rule_body_hash,
        )
    )
    staging.rename(paths.run_dir(rec.run_id))
    return rec


__all__ = [
    "MAX_GRID_POINTS",
    "MIN_IS_TRADES",
    "Fold",
    "FoldResult",
    "ISPoint",
    "ParamAxis",
    "WFConfig",
    "WFResult",
    "grid_points",
    "make_folds",
    "param_grid",
    "select",
    "thin_grid",
    "walk_forward",
]
