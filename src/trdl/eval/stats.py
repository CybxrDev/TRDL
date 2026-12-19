"""Pure statistics for strategy evaluation (spec specs/M3-spec.md §6, D-023).

Everything here is a pure function of its inputs: no I/O, no global RNG state.
All Sharpe ratios passed to the SR-SE / PSR / DSR functions are **per-observation**
(daily, non-annualised) values; skewness ``γ3`` and kurtosis ``γ4`` are the
*non-excess* sample moments of the same return series (Normal ⇒ γ3 = 0, γ4 = 3).
Risk-free rate is 0 (spec §4 assumption).

References
----------
[BLdP2012] Bailey, D. H. and López de Prado, M. (2012), "The Sharpe Ratio Efficient
    Frontier", Journal of Risk 15(2). Probabilistic Sharpe Ratio.
[BLdP2014] Bailey, D. H. and López de Prado, M. (2014), "The Deflated Sharpe Ratio:
    Correcting for Selection Bias, Backtest Overfitting and Non-Normality", Journal of
    Portfolio Management 40(5). SSRN 2460551. Eq. (1) p. 7 (expected maximum SR),
    Eq. (2) p. 8 (DSR); numerical example pp. 9–10 (reproduced in the tests).
[NW1987] Newey, W. K. and West, K. D. (1987), "A Simple, Positive Semi-Definite,
    Heteroskedasticity and Autocorrelation Consistent Covariance Matrix",
    Econometrica 55(3). Bartlett-kernel HAC estimator.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

EULER_GAMMA = 0.5772156649  # Euler–Mascheroni constant, as fixed in spec §6
ANNUALISATION = 252
BOOT_BLOCK = 21
BOOT_B = 2000
NW_LAGS = 10
ALPHA = 0.05


# --------------------------------------------------------------------------- seeding


def derive_seed(*parts: object) -> int:
    """Deterministic 64-bit seed: ``int(sha256("|".join(parts)).hexdigest()[:16], 16)``.

    Shared by bootstrap (``derive_seed(strategy_hash, period, "bootstrap")``) and
    baselines (``derive_seed(strategy_hash, period, kind, i)``), spec §6 / §8.
    """
    key = "|".join(str(p) for p in parts)
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)


def make_rng(seed: int) -> np.random.Generator:
    """``numpy.random.Generator(PCG64(seed))`` — the only RNG constructor M3 uses."""
    return np.random.Generator(np.random.PCG64(seed))


def bootstrap_seed(strategy_hash: str, period: str) -> int:
    """Seed for the bootstrap CIs of one strategy on one period (spec §6)."""
    return derive_seed(strategy_hash, period, "bootstrap")


# --------------------------------------------------------------------------- PSR / DSR


def sharpe_se(sr: float, t: int, skew: float, kurt: float) -> float:
    """Standard error of a per-observation Sharpe estimate (Mertens 2002 / Lo 2002).

    ``σ(SR) = sqrt((1 − γ3·SR + (γ4 − 1)/4 · SR²) / (T − 1))`` — the denominator of
    the PSR/DSR z-score in [BLdP2014] Eq. (2). ``kurt`` is non-excess.
    """
    if t < 2:
        raise ValueError(f"need T >= 2 observations, got {t}")
    radicand = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if not radicand > 0.0:
        raise ValueError(f"non-positive SR variance term {radicand!r} (check skew/kurt)")
    return math.sqrt(radicand / (t - 1))


def psr(sr: float, t: int, skew: float, kurt: float, sr_star: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio [BLdP2012]: ``Φ((SR − SR*) / σ(SR))``.

    Equivalently ``Z[(SR − SR*)·√(T−1) / √(1 − γ3·SR + (γ4−1)/4·SR²)]``, the form
    written in [BLdP2014] Eq. (2). All SRs per-observation (non-annualised).
    """
    return float(norm.cdf((sr - sr_star) / sharpe_se(sr, t, skew, kurt)))


def expected_max_sr(n_trials: float, var_sr: float) -> float:
    """Expected maximum SR of N independent trials under the null, [BLdP2014] Eq. (1).

    ``SR0 = sqrt(V[SR]) · ((1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)))`` with the
    true mean SR = 0. N = 1 ⇒ SR0 = 0 (spec §6). ``var_sr`` is the variance of
    per-observation SR estimates across trials. ``n_trials`` may be fractional
    (effective N from trial registry); per D-023 it is the GLOBAL trial count.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if var_sr < 0:
        raise ValueError(f"var_sr must be >= 0, got {var_sr}")
    if n_trials == 1:
        return 0.0
    g = EULER_GAMMA
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    # N in (1, ~1.4) (fractional N_eff) gives a negative bracket: clamp at 0 so a "deflated"
    # Sharpe is never above the undeflated PSR(0).
    return max(0.0, float(math.sqrt(var_sr) * ((1.0 - g) * z1 + g * z2)))


def dsr(sr: float, t: int, skew: float, kurt: float, n_trials: float, var_sr: float) -> float:
    """Deflated Sharpe Ratio, [BLdP2014] Eq. (2): ``PSR(SR0)`` with SR0 from Eq. (1).

    Per D-023 ``n_trials`` is the global trial count across all families.
    ``DSR(N=1) == PSR(0)``.
    """
    return psr(sr, t, skew, kurt, sr_star=expected_max_sr(n_trials, var_sr))


def psr_pvalue(sr: float, t: int, skew: float, kurt: float) -> float:
    """One-sided p-value for H0: SR ≤ 0, ``p = 1 − PSR(0)`` (spec §6)."""
    return float(norm.sf(sr / sharpe_se(sr, t, skew, kurt)))


# --------------------------------------------------------------------------- multiple testing


def bonferroni(pvalues: Sequence[float], alpha: float = ALPHA) -> tuple[list[float], list[bool]]:
    """Bonferroni-adjusted p-values ``min(1, m·p)`` and rejections at ``alpha``."""
    p = np.asarray(pvalues, dtype=float)
    adj = np.minimum(1.0, p * len(p))
    return adj.tolist(), (adj <= alpha).tolist()


def holm(pvalues: Sequence[float], alpha: float = ALPHA) -> tuple[list[float], list[bool]]:
    """Holm (1979) step-down adjusted p-values and rejections, in input order.

    Sorted ascending p_(1..m): ``adj_(i) = max_{j≤i} min(1, (m − j + 1)·p_(j))``.
    Reject H_(i) iff adj_(i) ≤ alpha (equivalent to the sequential procedure).
    Ties are ordered stably by input position.
    """
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    if m == 0:
        return [], []
    order = np.argsort(p, kind="stable")
    stepped = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adj_sorted = np.maximum.accumulate(stepped)
    adj = np.empty(m)
    adj[order] = adj_sorted
    return adj.tolist(), (adj <= alpha).tolist()


# --------------------------------------------------------------------------- bootstrap


def _sharpe_ann(r: np.ndarray) -> np.ndarray:
    """Row-wise annualised Sharpe ``mean/std(ddof=1)·√252``; NaN where std == 0."""
    sd = r.std(axis=-1, ddof=1)
    mu = r.mean(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(sd > 0, mu / sd * math.sqrt(ANNUALISATION), np.nan)
    return out


def _cagr(r: np.ndarray) -> np.ndarray:
    t = r.shape[-1]
    growth = np.prod(1.0 + r, axis=-1)
    return growth ** (ANNUALISATION / t) - 1.0


def _max_dd(r: np.ndarray) -> np.ndarray:
    """Peak-to-trough drawdown (≤ 0) of ``E = cumprod(1+r)`` with ``E_0 = 1`` included."""
    eq = np.cumprod(1.0 + r, axis=-1)
    peak = np.maximum(np.maximum.accumulate(eq, axis=-1), 1.0)
    return (eq / peak - 1.0).min(axis=-1)


def circular_block_indices(t: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """``(n_boot, t)`` resample indices for the circular block bootstrap.

    Each resample concatenates blocks of ``block`` consecutive indices starting at
    uniform random positions, wrapping modulo ``t``, truncated to length ``t``.
    """
    if t < 1 or block < 1:
        raise ValueError("t and block must be >= 1")
    n_blocks = -(-t // block)
    starts = rng.integers(0, t, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % t
    return idx.reshape(n_boot, n_blocks * block)[:, :t]


@dataclass(frozen=True)
class BootstrapCI:
    """Percentile CIs (lo, hi) for annualised Sharpe, CAGR and max drawdown (≤ 0)."""

    sharpe: tuple[float, float]
    cagr: tuple[float, float]
    max_dd: tuple[float, float]
    seed: int
    n_boot: int
    block: int


def bootstrap_ci(
    returns: ArrayLike,
    seed: int,
    *,
    block: int = BOOT_BLOCK,
    n_boot: int = BOOT_B,
    level: float = 0.95,
) -> BootstrapCI:
    """Circular block bootstrap percentile CIs (spec §6: block 21, B 2000, 2.5/97.5).

    ``returns`` are daily simple returns. Same ``seed`` ⇒ identical result. Resamples
    with zero variance give NaN Sharpe and are ignored in the Sharpe percentile.
    Resampling is done in chunks to bound memory (8 GB budget).
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or len(r) < 2:
        raise ValueError("returns must be 1-D with at least 2 observations")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns contain non-finite values")
    rng = make_rng(seed)
    idx = circular_block_indices(len(r), block, n_boot, rng)
    sh = np.empty(n_boot)
    cg = np.empty(n_boot)
    dd = np.empty(n_boot)
    chunk = max(1, 2_000_000 // len(r))
    for a in range(0, n_boot, chunk):
        sample = r[idx[a : a + chunk]]
        sh[a : a + chunk] = _sharpe_ann(sample)
        cg[a : a + chunk] = _cagr(sample)
        dd[a : a + chunk] = _max_dd(sample)
    q = [50.0 * (1.0 - level), 100.0 - 50.0 * (1.0 - level)]

    def pct(x: np.ndarray) -> tuple[float, float]:
        x = x[np.isfinite(x)]
        if x.size == 0:
            return (math.nan, math.nan)
        lo, hi = np.percentile(x, q)
        return (float(lo), float(hi))

    return BootstrapCI(pct(sh), pct(cg), pct(dd), seed, n_boot, block)


# --------------------------------------------------------------------------- alpha (Newey–West)


@dataclass(frozen=True)
class AlphaResult:
    """OLS ``r = α + β·r_bench + ε`` with Newey–West HAC standard errors."""

    alpha_daily: float
    alpha_ann: float  # 252·α
    beta: float
    se_alpha: float  # daily units
    se_beta: float
    t_alpha: float
    lags: int
    n: int


def newey_west_cov(x: np.ndarray, resid: np.ndarray, lags: int) -> np.ndarray:
    """HAC covariance of OLS coefficients, Bartlett weights ``1 − l/(L+1)`` [NW1987].

    ``(X'X)⁻¹ S (X'X)⁻¹`` with ``S = Σ_t u_t u_tᵀ + Σ_{l=1..L} w_l Σ_t (u_t u_{t−l}ᵀ +
    u_{t−l} u_tᵀ)``, ``u_t = x_t ε_t``. No small-sample (n/(n−k)) correction.
    ``lags`` is capped at n − 1.
    """
    n = x.shape[0]
    lags = min(lags, n - 1)
    u = x * resid[:, None]
    s = u.T @ u
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        g = u[lag:].T @ u[:-lag]
        s += w * (g + g.T)
    xtx_inv = np.linalg.inv(x.T @ x)
    return xtx_inv @ s @ xtx_inv


def alpha_newey_west(returns: ArrayLike, bench: ArrayLike, *, lags: int = NW_LAGS) -> AlphaResult:
    """Daily OLS of strategy on benchmark (SPY) returns, NW-HAC SE with ``lags`` (10).

    Inputs must be aligned on the same sessions (caller's responsibility).
    """
    y = np.asarray(returns, dtype=float)
    b = np.asarray(bench, dtype=float)
    if y.shape != b.shape or y.ndim != 1:
        raise ValueError("returns and bench must be 1-D and the same length")
    if len(y) < 3:
        raise ValueError("need at least 3 observations")
    x = np.column_stack([np.ones_like(b), b])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    cov = newey_west_cov(x, resid, lags)
    se_a, se_b = (math.sqrt(max(v, 0.0)) for v in np.diag(cov))
    a, beta = float(coef[0]), float(coef[1])
    t_a = a / se_a if se_a > 0 else math.nan
    return AlphaResult(
        alpha_daily=a,
        alpha_ann=ANNUALISATION * a,
        beta=beta,
        se_alpha=se_a,
        se_beta=se_b,
        t_alpha=t_a,
        lags=min(lags, len(y) - 1),
        n=len(y),
    )
