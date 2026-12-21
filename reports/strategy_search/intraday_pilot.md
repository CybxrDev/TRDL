# TRDL V2 intraday pilot · December 20, 2026

**Retire all six hypotheses.** None passed the [registered development screen](../../specs/INTRADAY_PILOT.md). All six lost money at their modeled reference prices, before separate fees, borrow, spread, slippage and impact. Five lost in every year in which they traded. The volume shock short earned money in two years and lost money in four.

The [first 32](phase1_2_report.md) and [18 later](phase4_log.md) earlier research screens also yielded no qualifying strategy. This brings the search to **0 of 56**. These tests cover specific rules, clocks, costs and universes. They do not establish a general result about all intraday strategies.

## Development results

December 8, 2016 through December 31, 2022. Each simulation started with $100,000. Growth is compound annual growth after estimated costs. Drawdown is from daily closes. Alpha t uses a SPY regression with ten Newey–West lags. Twice-cost Sharpe includes twice the estimated spread, slippage, impact, fees and borrow.

| Rule | Trades | Growth | Max drawdown | Net Sharpe | Twice-cost Sharpe | Alpha t | Valid controls |
|---|---:|---:|---:|---:|---:|---:|---:|
| I01 Opening breakout | 3,491 | -9.38% | -46.84% | -1.07 | -2.05 | -3.06 | 44/50 |
| I02 Premarket gap | 1,041 | -4.73% | -26.20% | -0.68 | -1.03 | -1.96 | 47/50 |
| I03 VWAP recovery | 1,538 | -9.36% | -46.86% | -1.29 | -1.78 | -3.58 | 48/50 |
| I04 Volume shock short | 60 | -0.24% | -2.12% | -0.28 | -0.43 | -0.54 | 50/50 |
| I05 Late recovery | 2,136 | -6.53% | -33.59% | -4.15 | -6.66 | -10.49 | 44/50 |
| I06 Expanding ridge | 6,209 | -28.41% | -86.99% | -2.68 | -5.21 | -8.36 | 39/50 |

All six met S1, the minimum of 60 trades. All failed S2 (net Sharpe), S3 (alpha t), S4 (twice-cost Sharpe) and S6 (positive, diversified annual profit). I04 ranked at the 22nd percentile of matched random selections, failing S5. For the other five, at least one random selection lacked an exit before the close, so S5 was insufficient. None of those missing comparisons could change the decision. All actual entries had an exit. No leak-review trigger fired.

I04 came closest to breaking even. Its 60 short trades lost $1,429 net, or $2,230 at twice costs. Borrow availability was assumed. I06 started trading in 2018 once enough prior-year observations existed. Its capital fell far enough under the stress model for some orders to be too small to fill.

## Costs and fills

Dollar totals below use the quantities actually filled. Gross P&L includes the adverse minute price convention, which takes the worse of the minute open and the average of high, low and close. Modeled charges include the additional spread, slippage, impact, commissions, sell fees and borrow. The double-cost simulations size orders using their own equity paths. See the [execution assumptions](../../docs/INTRADAY.md).

| Rule | Gross P&L | Charges | Net P&L | Net at twice costs | Missed entries | Exits above 1% of minute volume |
|---|---:|---:|---:|---:|---:|---:|
| I01 | -7,960 | 36,982 | -44,942 | -67,521 | 10 | 33 |
| I02 | -12,332 | 13,077 | -25,409 | -35,614 | 0 | 2 |
| I03 | -28,439 | 16,416 | -44,855 | -55,900 | 9 | 28 |
| I04 | -612 | 817 | -1,429 | -2,230 | 0 | 1 |
| I05 | -9,021 | 24,526 | -33,548 | -51,436 | 1 | 3 |
| I06 | -40,031 | 46,750 | -86,782 | -97,855 | 21 | 27 |

### Annual net P&L in dollars

| Rule | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
|---|---:|---:|---:|---:|---:|---:|
| I01 | -5,134 | -10,772 | -3,255 | -8,073 | -9,272 | -8,437 |
| I02 | -1,069 | -2,056 | -689 | -6,808 | -3,618 | -11,168 |
| I03 | -3,073 | -8,013 | -2,625 | -6,685 | -18,200 | -6,258 |
| I04 | -224 | 153 | -245 | 368 | -1,080 | -401 |
| I05 | -1,879 | -4,479 | -4,700 | -8,352 | -7,489 | -6,649 |
| I06 | — | -25,675 | -13,511 | -18,995 | -18,151 | -10,449 |

No trades occurred during the short 2016 warmup. The dash denotes a training year with no trades. Each strategy was simulated separately.

## Reproduction and audit

All runs used clean source commit `cea5af8` on `v2`. The [registered TOML and hashes](../../specs/INTRADAY_PILOT.md) matched before each run.

- Counted trials rose from 135 to 141, including 85 historical tooling and example trials. The ceiling remains 200. The 6 stress variants and 300 requested random controls added no trials. The annualized SR0 hurdle is 0.934. Informational N_eff is 12.91 across the 24 local equity histories, with 117 historical equity files missing.
- `trdl runs verify --deep` returned `verify: ok` for the 905-row run log. The warnings concern 856 older runs missing trade and equity files and one missing historical evaluation report. No new run artifact was missing. The unlock table remains empty. All six screens used development data only. No validation or holdout performance was examined.
- Reconciled 14,475 standard trades and 14,335 stress trades to daily cash and equity. Checked session and minute ordering, signal closes, reference prices, participation and the direction of costs for all 28,810 round trips across 1,464 session files. Verified the cached file digests. Independently parsed 24 original compressed files to check 35 trades, the first standard trade of each active rule-year. All checks matched.
- Minute bars give neither executable quotes nor signed order flow. The volume cap constrains entry, and full exits assume sufficient liquidity. Before investigating another hypothesis, prioritize independent execution evidence, including quotes and a documented treatment for trading halts. Another threshold sweep on these six rules would reuse the same development evidence.

## Engineering checks

All 18 V2 tests passed, including the dashboard, timing, missing exits, prior-year model training, run-log integrity and cutoff guards. Ruff passed. The existing minute-cache prefill test exposed a Linux deadlock when forking after Polars initialization. A subsequent worker change uses fresh spawned processes. The two-worker test passed afterward. This change did not affect pilot execution.

The default suite was run in batches, including reruns with a disk large enough for the free-space requirement, outside a Git tree for the no-repository fixture, and a fresh process for the memory test. Of 2,637 default tests, 2,634 passed. Three existing daily baseline CSV hash assertions in `tests/test_eval_baselines_m7.py::test_fast_path_baselines_byte_identical` still fail for long, short and rebalance. All three produced the same actual hashes on an isolated copy of `main` at `e311dfc`. Their cause remains unresolved. The reference hashes are unchanged. The 54 tests marked slow were excluded.
