"""Tests for trdl.eval.stats (T-STAT-1, T-STAT-2; spec specs/M3-spec.md §6).

Literature values used here were read from the paper itself, not from memory:
Bailey & López de Prado (2014), "The Deflated Sharpe Ratio", J. Portfolio Management
40(5), SSRN 2460551, "A Numerical Example", pp. 9–10.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from trdl.eval import stats as S

# ----------------------------------------------------------------- T-STAT-1: SE / PSR / DSR


def _ref_psr(sr, t, g3, g4, sr_star):
    return norm.cdf(
        (sr - sr_star) * math.sqrt(t - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    )


def _ref_sr0(n, v):
    g = 0.5772156649
    return math.sqrt(v) * ((1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * math.e)))


@pytest.mark.parametrize(
    "sr,t,g3,g4,star",
    [(0.05, 1000, 0.0, 3.0, 0.0), (0.08, 500, -1.2, 7.5, 0.02), (-0.03, 2030, 0.4, 4.0, 0.0)],
)
def test_psr_matches_independent_formula(sr, t, g3, g4, star):
    assert S.psr(sr, t, g3, g4, star) == pytest.approx(_ref_psr(sr, t, g3, g4, star), abs=1e-12)
    se = math.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr**2) / (t - 1))
    assert S.sharpe_se(sr, t, g3, g4) == pytest.approx(se, rel=1e-12)
    assert S.psr_pvalue(sr, t, g3, g4) == pytest.approx(1 - S.psr(sr, t, g3, g4, 0.0), abs=1e-12)


@pytest.mark.parametrize("n,v", [(2, 1e-3), (10, 5e-4), (100, 1 / 2030), (37.5, 2e-4)])
def test_dsr_matches_independent_formula(n, v):
    sr, t, g3, g4 = 0.07, 1500, -0.5, 5.0
    assert S.expected_max_sr(n, v) == pytest.approx(_ref_sr0(n, v), rel=1e-12)
    assert S.dsr(sr, t, g3, g4, n, v) == pytest.approx(
        _ref_psr(sr, t, g3, g4, _ref_sr0(n, v)), abs=1e-12
    )


def test_dsr_n1_equals_psr0():
    assert S.expected_max_sr(1, 0.01) == 0.0
    assert S.dsr(0.06, 800, -0.3, 4.2, 1, 0.01) == S.psr(0.06, 800, -0.3, 4.2, 0.0)


def test_dsr_monotone_decreasing_in_n_increasing_in_t():
    v = 1 / 1000
    by_n = [S.dsr(0.08, 1000, 0.0, 3.0, n, v) for n in (1, 2, 5, 10, 100, 1000, 10_000)]
    assert all(a > b for a, b in zip(by_n, by_n[1:], strict=False))
    by_t = [S.dsr(0.08, t, 0.0, 3.0, 50, v) for t in (250, 500, 1000, 2000, 5000)]
    assert all(a < b for a, b in zip(by_t, by_t[1:], strict=False))


def test_bailey_lopez_de_prado_2014_numerical_example():
    """Bailey & López de Prado (2014), "The Deflated Sharpe Ratio", JPM 40(5), pp. 9–10.

    Inputs copied from p. 9: annualised SR = 2.5, N = 100, V[{SR_n}] = 1/2 (annualised),
    T = 1250, skew = −3, kurt = 10; 250 observations per year (p. 10).
    Outputs from p. 10: SR0 ≈ 0.1132 (non-annualised), DSR = 0.9004; with N = 46,
    DSR = 0.9505; with Normal returns (skew 0, kurt 3), DSR = 0.9505 after N = 88.
    The paper rounds to 4 decimals, so we compare at 1e-4 (5e-5 for SR0).
    """
    sr = 2.5 / math.sqrt(250)
    v = 0.5 / 250
    assert S.expected_max_sr(100, v) == pytest.approx(0.1132, abs=5e-5)
    assert S.dsr(sr, 1250, -3.0, 10.0, 100, v) == pytest.approx(0.9004, abs=1e-4)
    assert S.dsr(sr, 1250, -3.0, 10.0, 46, v) == pytest.approx(0.9505, abs=1e-4)
    assert S.dsr(sr, 1250, 0.0, 3.0, 88, v) == pytest.approx(0.9505, abs=1e-4)


def test_spec_hurdle_intuition():
    """Spec §6 (rounded to 2 dp there): V at floor 1/T, T = 2030 ⇒ SR0·√252 ≈ 0.89 (N=100),
    ≈ 1.15 (N=1000)."""
    v = 1 / 2030
    assert S.expected_max_sr(100, v) * math.sqrt(252) == pytest.approx(0.89, abs=0.005)
    assert S.expected_max_sr(1000, v) * math.sqrt(252) == pytest.approx(1.15, abs=0.005)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        S.sharpe_se(0.1, 1, 0.0, 3.0)
    with pytest.raises(ValueError):
        S.expected_max_sr(0.5, 0.01)
    with pytest.raises(ValueError):
        S.expected_max_sr(10, -1.0)
    with pytest.raises(ValueError):
        S.sharpe_se(1.0, 100, 10.0, 1.0)  # radicand 1 - 10 + 0 < 0


# ----------------------------------------------------------------- multiple testing


def test_bonferroni():
    adj, rej = S.bonferroni([0.01, 0.02, 0.5])
    assert adj == pytest.approx([0.03, 0.06, 1.0])
    assert rej == [True, False, False]


def test_holm_hand_computed():
    # p sorted: 0.01 (×4=0.04), 0.012 (×3=0.036→max 0.04), 0.03 (×2=0.06), 0.04 (×1→max 0.06)
    adj, rej = S.holm([0.03, 0.01, 0.04, 0.012])
    assert adj == pytest.approx([0.06, 0.04, 0.06, 0.04])
    assert rej == [False, True, False, True]
    assert S.holm([]) == ([], [])


def test_holm_dominates_bonferroni():
    rng = S.make_rng(7)
    p = rng.uniform(0, 0.1, 20).tolist()
    h, _ = S.holm(p)
    b, _ = S.bonferroni(p)
    assert all(x <= y + 1e-15 for x, y in zip(h, b, strict=True))


# ----------------------------------------------------------------- T-STAT-2: seeding / bootstrap


def test_derive_seed_formula():
    import hashlib

    want = int(hashlib.sha256(b"abc|R|bootstrap").hexdigest()[:16], 16)
    assert S.bootstrap_seed("abc", "R") == want == S.derive_seed("abc", "R", "bootstrap")
    assert S.derive_seed("abc", "R", "random_select", 3) == int(
        hashlib.sha256(b"abc|R|random_select|3").hexdigest()[:16], 16
    )


def test_circular_block_indices_structure():
    idx = S.circular_block_indices(10, 4, 50, S.make_rng(1))
    assert idx.shape == (50, 10)
    assert idx.min() >= 0 and idx.max() < 10
    for row in idx:
        for k in (0, 4):  # each full block is consecutive modulo t
            blk = row[k : k + 4]
            assert all((blk[j + 1] - blk[j]) % 10 == 1 for j in range(3))


def test_bootstrap_deterministic_per_seed():
    r = S.make_rng(3).normal(0.0005, 0.01, 600)
    a = S.bootstrap_ci(r, 123, n_boot=300)
    b = S.bootstrap_ci(r, 123, n_boot=300)
    c = S.bootstrap_ci(r, 124, n_boot=300)
    assert a == b
    assert a != c
    assert a.sharpe[0] < a.sharpe[1] and a.cagr[0] < a.cagr[1]
    assert a.max_dd[0] <= a.max_dd[1] <= 0.0


def test_bootstrap_metric_helpers_hand_values():
    r = np.array([[0.1, -0.5, 0.2]])
    # E = 1.1, 0.55, 0.66; peak 1.1 ⇒ max_dd = 0.55/1.1 - 1 = -0.5
    assert S._max_dd(r)[0] == pytest.approx(-0.5)
    assert S._cagr(r)[0] == pytest.approx(0.66 ** (252 / 3) - 1)
    assert S._max_dd(np.array([[-0.1, 0.05]]))[0] == pytest.approx(-0.1)  # E_0 = 1 is a peak


@pytest.mark.slow
def test_bootstrap_coverage_iid_normal():
    """95 % CI covers the true annualised SR in 90–99 % of 200 i.i.d. normal series."""
    mu, sigma, t = 0.0005, 0.01, 750
    true_sr = mu / sigma * math.sqrt(252)
    gen = S.make_rng(S.derive_seed("coverage-test"))
    hits = 0
    for i in range(200):
        r = gen.normal(mu, sigma, t)
        ci = S.bootstrap_ci(r, S.derive_seed("coverage-test", i), n_boot=2000)
        hits += ci.sharpe[0] <= true_sr <= ci.sharpe[1]
    assert 180 <= hits <= 198


# ----------------------------------------------------------------- Newey–West alpha


def _nw_reference(x, e, lags):
    """Hand-coded double loop over (t, s) pairs with Bartlett weights."""
    n, k = x.shape
    s = np.zeros((k, k))
    for t in range(n):
        for u in range(n):
            lag = abs(t - u)
            if lag <= lags:
                s += (1 - lag / (lags + 1)) * e[t] * e[u] * np.outer(x[t], x[u])
    inv = np.linalg.inv(x.T @ x)
    return inv @ s @ inv


def test_nw_intercept_only_hand_value():
    # y = [1,-1,2,0]: mean 0.5, e = [.5,-1.5,1.5,-.5]; Σe² = 5, Σ e_t e_{t-1} = -3.75
    # S = 5 + 2·0.5·(-3.75) = 1.25; var(α) = S / n² = 1.25/16
    x = np.ones((4, 1))
    e = np.array([0.5, -1.5, 1.5, -0.5])
    assert S.newey_west_cov(x, e, 1)[0, 0] == pytest.approx(1.25 / 16)


def test_nw_matches_reference_tiny_series():
    gen = S.make_rng(11)
    b = gen.normal(0, 0.01, 15)
    y = 0.0002 + 0.8 * b + gen.normal(0, 0.005, 15)
    res = S.alpha_newey_west(y, b, lags=3)
    x = np.column_stack([np.ones(15), b])
    coef = np.linalg.solve(x.T @ x, x.T @ y)
    ref = _nw_reference(x, y - x @ coef, 3)
    assert res.alpha_daily == pytest.approx(coef[0])
    assert res.beta == pytest.approx(coef[1])
    assert res.se_alpha == pytest.approx(math.sqrt(ref[0, 0]), rel=1e-10)
    assert res.se_beta == pytest.approx(math.sqrt(ref[1, 1]), rel=1e-10)
    assert res.t_alpha == pytest.approx(coef[0] / math.sqrt(ref[0, 0]))
    assert res.alpha_ann == pytest.approx(252 * coef[0])


def test_nw_lags_capped_and_default():
    gen = S.make_rng(5)
    b = gen.normal(0, 0.01, 6)
    y = b + gen.normal(0, 0.01, 6)
    assert S.alpha_newey_west(y, b).lags == 5
    assert S.alpha_newey_west(np.r_[y, y, y], np.r_[b, b, b]).lags == 10
    with pytest.raises(ValueError):
        S.alpha_newey_west(y, b[:5])
