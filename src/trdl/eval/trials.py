"""Trial registry (M3 spec §5, D-023/D-037/D-040/D-048): N_raw, V[SR], N_eff and the DSR hurdle.

Invariants:
- A *counted trial* is a distinct `strategy_hash` with >= 1 `ok` run whose `counts_as_trial`
  is true. `counts_as_trial` is decided by the run log from `run_kind` (true only for
  `backtest | sweep | wf_summary` runs not bound to a holdout unlock), so variants, baselines,
  `wf_is`/`wf_oos` and every holdout run are never trials (D-040). This module never re-derives
  it from `run_kind`.
- `N_raw` is GLOBAL across research families (D-023): choosing a new family name never resets
  the bar. Re-running an identical hash does not add a trial; any param change does (D-048:
  extra hashes only make the bar stricter).
- Each trial is represented by its latest (highest `seq`) `ok` counted run.
- `V[SR]` (D-063, used by the verdict and as `var_sr` / `sr0`): the ROBUST variance
  `(1.4826·MAD)²` of per-session (non-annualised) Sharpe ratios across trials, floored at `1/T`
  (T = sessions of the sample being judged; R for `trials status`). Cost-killed or broken
  trials (SR far from the bulk) barely move it. The spec-§5 sample variance (ddof=1, same floor)
  is still reported as `var_sr_raw` / `sr0_raw`. Fewer than 2 trials with a Sharpe => floor.
- `V[SR]` uses one common sample (D-069 M-7): per trial hash its latest counted run whose
  period is exactly the sample being judged (`r_start..r_end`). With fewer than
  `MIN_PERIOD_TRIALS` such trials it falls back to every trial's latest counted run (any
  period) and flags it (`var_fallback`). `N_raw` is never affected.
- Units: every SR here is per-session; `sharpe_daily_of` converts the M1 annualised field
  (`/√252`); `*_ann` fields are `× √252`.
- `N_eff` is informational only (the verdict uses `N_raw`): participation ratio
  `(Σλ)²/Σλ²` of the correlation matrix of trials' daily returns, read from each trial's
  `equity.csv`, restricted to R sessions and aligned on their common sessions. Missing files
  are skipped and counted. Nothing here reads holdout-period data: returns outside R are dropped.
- *External trials* (D-090) were run on the same data by another installation. Their hashes live
  in `external_trials.json` beside the run log and join `N_raw` as a set union, so a rule run in
  both places counts once. They have no local equity, so they never enter `V[SR]` or `N_eff`.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from trdl.eval.stats import expected_max_sr
from trdl.safeguards.runlog import RunRecord

ANN = 252
MIN_COMMON_SESSIONS = 250
MIN_PERIOD_TRIALS = 5  # D-069 M-7: below this, V[SR] falls back to all periods (flagged)


@dataclass(frozen=True)
class Trial:
    """One counted trial, represented by its latest `ok` counted run."""

    strategy_hash: str
    strategy_name: str
    research_family: str
    run_id: str
    seq: int
    period_name: str
    sharpe_daily: float | None  # per-session SR of the representative run (None = unknown)


EXTERNAL_FILE = "external_trials.json"


def read_external(path: Path) -> dict[str, dict[str, object]]:
    """`{strategy_hash: entry}` of an external-trials ledger. A missing file is an empty ledger;
    a malformed one raises, because skipping entries would lower the bar."""
    if not path.is_file():
        return {}
    out: dict[str, dict[str, object]] = {}
    for e in json.loads(path.read_text(encoding="utf-8"))["trials"]:
        h = e["strategy_hash"]
        if not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h):
            raise ValueError(f"{path}: invalid strategy_hash {h!r}")
        if h in out:
            raise ValueError(f"{path}: duplicate strategy_hash {h}")
        out[h] = e
    return out


def external_hashes(runs_dir: Path) -> frozenset[str]:
    """Hashes in the ledger beside the run log (`<runs_dir>/external_trials.json`)."""
    return frozenset(read_external(runs_dir / EXTERNAL_FILE))


def merge_external(src: Path, runs_dir: Path) -> tuple[int, int]:
    """Add `src`'s trials to the ledger in `runs_dir`; `(n_added, n_total)`. Never removes or
    changes an entry, so the bar cannot fall."""
    new, cur = read_external(src), read_external(runs_dir / EXTERNAL_FILE)
    if not new:
        raise ValueError(f"no external trials in {src}")
    merged = new | cur
    path = runs_dir / EXTERNAL_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"trials": list(merged.values())}, indent=1) + "\n")
    tmp.replace(path)
    return len(merged) - len(cur), len(merged)


def count_raw(trials: Sequence[Trial], external: Collection[str] = ()) -> int:
    """Global `N_raw`: distinct hashes across the local log and the external ledger."""
    return len({t.strategy_hash for t in trials} | set(external))


@dataclass(frozen=True)
class NEff:
    value: float | None  # None when fewer than 1 trial is usable
    n_used: int
    n_excluded: int  # < MIN_COMMON_SESSIONS common R sessions, or constant returns


@dataclass(frozen=True)
class TrialStatus:
    n_raw: int
    by_family: dict[str, int]  # informational (D-023): family of each trial's latest run
    t_sessions: int
    var_sr: float
    var_floor: float
    var_floored: bool
    n_sharpe_missing: int
    n_eff: NEff
    n_equity_missing: int
    sr0: float  # per-session expected max SR under the null for N_raw trials (robust V, D-063)
    sr0_ann: float  # sr0 * sqrt(252)
    var_sr_raw: float = 0.0  # spec §5 sample variance (floored), informational since D-063
    var_raw_floored: bool = True
    sr0_raw: float = 0.0
    sr0_raw_ann: float = 0.0
    var_n_period: int = 0  # trials with a counted run on exactly the judged sample (M-7)
    n_external: int = 0  # part of n_raw that only the external ledger holds (D-090)
    var_fallback: bool = True  # V[SR] used trials from any period (< MIN_PERIOD_TRIALS)


def sharpe_daily_of(metrics_json: str | None) -> float | None:
    """Per-session Sharpe from a run's `metrics_json`.

    Prefers `sharpe_daily` (M3 metrics, non-annualised); falls back to the M1 runner's
    `sharpe_daily_ann / sqrt(252)`. Returns None when neither is present or finite."""
    if not metrics_json:
        return None
    m = json.loads(metrics_json)
    if not isinstance(m, dict):
        return None
    value = m.get("sharpe_daily")
    scale = 1.0
    if not isinstance(value, int | float):
        value = m.get("sharpe_daily_ann")
        scale = 1.0 / math.sqrt(ANN)
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        return None
    return float(value) * scale


def counted_trials(runs: Iterable[RunRecord]) -> list[Trial]:
    """Latest `ok` counted run per distinct `strategy_hash`, across ALL families (D-023),
    sorted by `strategy_hash`."""
    latest: dict[str, RunRecord] = {}
    for r in runs:
        if r.status != "ok" or not r.counts_as_trial:
            continue
        cur = latest.get(r.strategy_hash)
        if cur is None or r.seq > cur.seq:
            latest[r.strategy_hash] = r
    return [
        Trial(
            strategy_hash=h,
            strategy_name=r.strategy_name,
            research_family=r.research_family,
            run_id=r.run_id,
            seq=r.seq,
            period_name=r.period_name,
            sharpe_daily=sharpe_daily_of(r.metrics_json),
        )
        for h, r in sorted(latest.items())
    ]


def period_sharpes(
    runs: Iterable[RunRecord], start: dt.date, end: dt.date
) -> dict[str, float | None]:
    """Per-session Sharpe of each trial hash's latest `ok` counted run on exactly
    `start..end` (D-069 M-7)."""
    latest: dict[str, RunRecord] = {}
    for r in runs:
        if r.status != "ok" or not r.counts_as_trial:
            continue
        if (r.start_date, r.end_date) != (start, end):
            continue
        cur = latest.get(r.strategy_hash)
        if cur is None or r.seq > cur.seq:
            latest[r.strategy_hash] = r
    return {h: sharpe_daily_of(r.metrics_json) for h, r in sorted(latest.items())}


def var_sharpes(
    runs: Sequence[RunRecord], trials: Sequence[Trial], start: dt.date, end: dt.date
) -> tuple[list[float], int, bool]:
    """`(sharpes for V[SR], n trials on the sample, fallback)` (module doc, M-7)."""
    on = period_sharpes(runs, start, end)
    if len(on) >= MIN_PERIOD_TRIALS:
        return [v for v in on.values() if v is not None], len(on), False
    return [t.sharpe_daily for t in trials if t.sharpe_daily is not None], len(on), True


def var_sr(sharpes: Sequence[float], t_sessions: int) -> tuple[float, float, bool]:
    """`(V, floor, floored)`: sample variance of per-session SRs floored at `1/T`."""
    if t_sessions < 1:
        raise ValueError(f"t_sessions must be >= 1, got {t_sessions}")
    floor = 1.0 / t_sessions
    if len(sharpes) < 2:
        return floor, floor, True
    v = float(np.var(np.asarray(sharpes, dtype=float), ddof=1))
    return (floor, floor, True) if v < floor else (v, floor, False)


MAD_SCALE = 1.4826  # MAD → σ for normal data


def var_sr_robust(sharpes: Sequence[float], t_sessions: int) -> tuple[float, float, bool]:
    """`(V, floor, floored)`: `(1.4826·MAD)²` of per-session SRs floored at `1/T` (D-063)."""
    if t_sessions < 1:
        raise ValueError(f"t_sessions must be >= 1, got {t_sessions}")
    floor = 1.0 / t_sessions
    if len(sharpes) < 2:
        return floor, floor, True
    a = np.asarray(sharpes, dtype=float)
    mad = float(np.median(np.abs(a - np.median(a))))
    v = (MAD_SCALE * mad) ** 2
    return (floor, floor, True) if v < floor else (v, floor, False)


def participation_ratio(corr: np.ndarray) -> float:
    """`(Σλ)²/Σλ²` of a symmetric correlation matrix (1 for perfectly correlated, n for i.i.d.)."""
    lam = np.linalg.eigvalsh(corr)
    lam = np.clip(lam, 0.0, None)  # numerical noise on singular matrices
    return float(lam.sum() ** 2 / (lam**2).sum())


def n_eff(
    returns: Mapping[str, Mapping[dt.date, float]],
    min_common: int = MIN_COMMON_SESSIONS,
) -> NEff:
    """Participation ratio over trials' daily returns aligned on common sessions.

    Deterministic greedy selection: trials are considered by descending session count (ties by
    key); a trial is kept only if the common-session set stays >= `min_common`. Trials with
    constant returns on the common sessions are excluded (correlation undefined)."""
    order = sorted(returns, key=lambda k: (-len(returns[k]), k))
    kept: list[str] = []
    common: set[dt.date] | None = None
    for k in order:
        cand = set(returns[k]) if common is None else common & set(returns[k])
        if len(cand) >= min_common:
            kept.append(k)
            common = cand
    excluded = len(returns) - len(kept)
    if not kept or common is None:
        return NEff(None, 0, excluded)
    sessions = sorted(common)
    mat = np.array([[returns[k][s] for s in sessions] for k in kept], dtype=float)
    varying = mat.std(axis=1) > 0
    excluded += int((~varying).sum())
    mat = mat[varying]
    if mat.shape[0] == 0:
        return NEff(None, 0, excluded)
    if mat.shape[0] == 1:
        return NEff(1.0, 1, excluded)
    return NEff(participation_ratio(np.corrcoef(mat)), mat.shape[0], excluded)


def equity_returns(path: Path, start: dt.date, end: dt.date) -> dict[dt.date, float]:
    """Session -> simple return from `equity.csv` (`session, equity` columns), restricted to
    `start..end`. The first session of the file has no prior equity and is dropped."""
    df = (
        pl.read_csv(path, columns=["session", "equity"], try_parse_dates=True)
        .with_columns(pl.col("session").cast(pl.Date), pl.col("equity").cast(pl.Float64))
        .sort("session")
        .with_columns(ret=pl.col("equity") / pl.col("equity").shift(1) - 1.0)
        .filter(pl.col("ret").is_not_null() & pl.col("session").is_between(start, end))
    )
    return dict(zip(df["session"].to_list(), df["ret"].to_list(), strict=True))


def load_trial_returns(
    trials: Sequence[Trial], runs_dir: Path, start: dt.date, end: dt.date
) -> tuple[dict[str, dict[dt.date, float]], int]:
    """`({strategy_hash: returns}, n_missing)`; trials without `equity.csv` are skipped."""
    out: dict[str, dict[dt.date, float]] = {}
    missing = 0
    for t in trials:
        path = runs_dir / t.run_id / "equity.csv"
        if not path.is_file():
            missing += 1
            continue
        out[t.strategy_hash] = equity_returns(path, start, end)
    return out, missing


def research_sessions(calendar_path: Path, start: dt.date, end: dt.date) -> int:
    """Number of calendar sessions in `start..end` (T for the R sample)."""
    return int(
        pl.scan_parquet(calendar_path)
        .filter(pl.col("session").is_between(start, end))
        .select(pl.len())
        .collect()
        .item()
    )


def trial_status(
    runs: Iterable[RunRecord],
    runs_dir: Path,
    r_start: dt.date,
    r_end: dt.date,
    t_sessions: int,
    external: Collection[str] = (),
) -> TrialStatus:
    """Everything `trdl trials status` prints. `t_sessions` = sessions of R."""
    runs = list(runs)
    trials = counted_trials(runs)
    n_raw = count_raw(trials, external)
    by_family: dict[str, int] = {}
    for t in trials:
        by_family[t.research_family] = by_family.get(t.research_family, 0) + 1
    n_sharpe = sum(t.sharpe_daily is not None for t in trials)
    sharpes, n_period, fallback = var_sharpes(runs, trials, r_start, r_end)
    v, floor, floored = var_sr_robust(sharpes, t_sessions)
    v_raw, _, raw_floored = var_sr(sharpes, t_sessions)
    sr0_raw = expected_max_sr(max(n_raw, 1), v_raw)
    rets, missing = load_trial_returns(trials, runs_dir, r_start, r_end)
    sr0 = expected_max_sr(max(n_raw, 1), v)
    return TrialStatus(
        n_raw=n_raw,
        n_external=n_raw - len(trials),
        by_family=dict(sorted(by_family.items())),
        t_sessions=t_sessions,
        var_sr=v,
        var_floor=floor,
        var_floored=floored,
        n_sharpe_missing=len(trials) - n_sharpe,
        n_eff=n_eff(rets),
        n_equity_missing=missing,
        sr0=sr0,
        sr0_ann=sr0 * math.sqrt(ANN),
        var_sr_raw=v_raw,
        var_raw_floored=raw_floored,
        sr0_raw=sr0_raw,
        sr0_raw_ann=sr0_raw * math.sqrt(ANN),
        var_n_period=n_period,
        var_fallback=fallback,
    )


DSR_TARGET = 0.95


@dataclass(frozen=True)
class CurrentDSR:
    """DSR of one R result re-evaluated against the trial registry as it is NOW (B-1)."""

    dsr: float | None
    n_raw: int
    var_sr: float
    var_n_period: int
    var_fallback: bool


def current_dsr(
    runs: Iterable[RunRecord],
    metrics: Mapping[str, object],
    r_start: dt.date,
    r_end: dt.date,
    t_sessions: int,
    external: Collection[str] = (),
) -> CurrentDSR:
    """DSR of `metrics` (`sharpe_daily, T, skew, kurt` of a research report) with the current
    GLOBAL `N_raw` and robust, same-sample `V[SR]` (D-063, D-069 M-7). `dsr` is None when a
    metric is missing or the DSR is undefined. Reads no equity files."""
    from trdl.eval import stats as st

    runs = list(runs)
    trials = counted_trials(runs)
    n_raw = count_raw(trials, external)
    sharpes, n_period, fallback = var_sharpes(runs, trials, r_start, r_end)
    v, _, _ = var_sr_robust(sharpes, max(int(t_sessions), 1))
    sr, t, sk, ku = (metrics.get(k) for k in ("sharpe_daily", "T", "skew", "kurt"))
    value: float | None = None
    nums = (sr, t, sk, ku)
    if all(isinstance(x, int | float) and not isinstance(x, bool) for x in nums) and all(
        math.isfinite(float(x))
        for x in nums  # type: ignore[arg-type]
    ):
        try:
            value = st.dsr(float(sr), int(t), float(sk), float(ku),  # type: ignore[arg-type]
                           max(n_raw, 1), v)  # fmt: skip
        except ValueError:
            value = None
    return CurrentDSR(value, n_raw, v, n_period, fallback)


def sharpe_hurdle_for_dsr(
    n_trials: float,
    var_sr: float,
    t: int,
    *,
    skew: float = 0.0,
    kurt: float = 3.0,
    target: float = DSR_TARGET,
) -> float:
    """Per-session Sharpe at which DSR == `target` for `n_trials` trials of `t` sessions.

    Solves ``PSR(SR; SR0) = target`` with ``SR0 = expected_max_sr(n_trials, var_sr)``
    ([BLdP2014] Eq. 1-2), i.e. ``(SR − SR0)²·(T−1) = z²·(1 − γ3·SR + (γ4−1)/4·SR²)`` for the
    root above SR0. Defaults assume normal returns (skew 0, non-excess kurtosis 3); the
    dashboard header uses it with the GLOBAL `N_raw` (D-023). Annualise with `* sqrt(252)`.
    Raises `ValueError` when no such SR exists (T too short for the target)."""
    from scipy.stats import norm

    if t < 2:
        raise ValueError(f"need T >= 2 sessions, got {t}")
    if not 0.0 < target < 1.0:
        raise ValueError(f"target must be in (0, 1), got {target}")
    sr0 = expected_max_sr(max(n_trials, 1), var_sr)
    z = float(norm.ppf(target))
    n1 = t - 1
    a = n1 - z * z * (kurt - 1.0) / 4.0
    b = -2.0 * sr0 * n1 + z * z * skew
    c = sr0 * sr0 * n1 - z * z
    if a <= 0.0:
        raise ValueError(f"no Sharpe reaches DSR {target} with T={t}")
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        raise ValueError(f"no Sharpe reaches DSR {target} with T={t}")
    root = (-b + math.sqrt(disc)) / (2.0 * a)
    if root < sr0:
        raise ValueError(f"no Sharpe above SR0 reaches DSR {target} with T={t}")
    return float(root)
