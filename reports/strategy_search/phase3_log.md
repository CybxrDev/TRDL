# Phase 3 research log

2026-12-20. Started at 117 trials. 85 tooling or examples, 32 prior research screens.

## Stage 0

All three rules passed the compiler with zero warnings. Reported warmups are 150, 96 and 96 sessions for R01 through R03. R03 also needs 253 bars for its hedge lookback. All 22 requested symbols including signal and benchmark symbols have 1,526 of 1,526 dev daily bars, each mapping to one sid per date with zero uncertain boundaries. UVXY and VIXY change identifiers on 2021-05-26. No return calculation in this check. Hashes in the preregistration.

## ETF results

Development only, December 8, 2016 through December 31, 2022. Annualized growth and Sharpe include modeled costs. Alpha t is relative to SPY.

| Rule | Trades | Growth | Max drawdown | Sharpe | Twice-cost Sharpe | Alpha t | Failed |
|---|---:|---:|---:|---:|---:|---:|---|
| r01_volatility_carry | 249 | 0.18% | -9.84% | 0.06 | -0.06 | -0.34 | S2, S3, S4, S6 |
| r02_credit_rotation | 203 | 5.87% | -30.67% | 0.49 | 0.37 | 0.76 | S2, S3, S6 |
| r03_sector_dislocation | 811 | -16.39% | -67.74% | -1.11 | -1.77 | -2.71 | S2, S3, S4, S6 |

- r01_volatility_carry: FAIL: S2, S3, S4, S6 (S5 not run: fail-fast).
- r02_credit_rotation: FAIL: S2, S3, S6 (S5 not run: fail-fast).
- r03_sector_dislocation: FAIL: S2, S3, S4, S6 (S5 not run: fail-fast).

R02 earned $58,266 in 2020 alone against $41,249 total on $100,000 initial capital. Its other years together lost $17,016. R01 includes a $737 stale-identity loss. R03 lost money at both cost levels. All three retired with S5 skipped because other criteria already failed. No validation or holdout. N_raw 120, N_eff 2.83 from three local equity curves only, robust SR0 0.914.
