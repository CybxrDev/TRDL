# Strategy search — Phase 3 and filing study (2026-12-20)

**No qualifying strategy in six new tests.** Two made money in development. Both depended on one year. The remaining four lost money. No candidate cleared the development screen, so none has evidence from validation or a minute-fill check. The 2025+ holdout remains locked with zero unlocks.

## What drove the results

- **R02, credit rotation.** Switched between high and low market sensitivity using high-yield bonds versus short Treasuries. A $100,000 simulation finished at $141,249, but 2020 alone contributed $58,266. The other years combined lost $17,016 on the actual equity path. In 2022 the book lost $52,255. Annualized growth remained positive at twice the cost assumptions, but the alpha t-statistic was only 0.76 against a minimum of 1.50.
- **R01, short volatility.** Shorted volatility funds during equity uptrends when short-dated exposure lagged mid-term exposure. Account gain of $1,072 over the entire sample, with three consecutive losing years at the end. Doubling costs erased the gain. One stale exit with unknown cause cost $737.
- **R03, sector reversal.** Bought sectors that had recently lagged after accounting for market exposure, shorted those ahead and hedged with SPY. Lost money in all six full years. Annualized growth fell to −24.5% at double costs.
- **E01, merger convergence.** Bought potential takeover targets trading in a tight range following a jump and a tender or proxy filing. The 97 cash-buyout delisting exits made $2,665 gross and lost $697 net in the trade ledger. Two unknown exits lost another $2,902. Deal terms and actual payouts are missing, so these are modeled exits.
- **E02, repeat financing.** Shorted firms with negative operating cash flow, rising share counts and a new prospectus supplement. The last two years were profitable, but the book lost $8,252 overall. Actual stock borrow availability is unknown.
- **E03, new large shareholders.** Bought stocks after a fresh Schedule 13D filing and hedged with SPY. The hedge contributed −$62,725 to the total −$52,502 account result. This is accounting attribution. Removing the hedge would require a separate test. The combined book lost in every full year.

## Annual account gains and losses

Dollar changes in year-end equity on $100,000 starting capital, rounded independently. 2016 starts December 8. These are six separate accounts.

| Rule | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R01 | 0 | 4,604 | 687 | 4,455 | -3,478 | -2,751 | -2,446 | 1,072 |
| R02 | 0 | 16,465 | -6,427 | 23,493 | 58,266 | 1,708 | -52,255 | 41,249 |
| R03 | 0 | -2,181 | -4,117 | -13,568 | -8,394 | -20,742 | -17,171 | -66,173 |
| E01 | 0 | -3,266 | 60 | 689 | -2,684 | 580 | -1,134 | -5,754 |
| E02 | 0 | -1,815 | -3,007 | -2,859 | -8,889 | 5,830 | 2,488 | -8,252 |
| E03 | 0 | -5,523 | -4,274 | -11,744 | -11,330 | -12,189 | -7,441 | -52,502 |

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

## SEC filing results

Development only, December 8, 2016 through December 31, 2022. Annualized growth and Sharpe include modeled costs. Alpha t is relative to SPY.

| Rule | Trades | Growth | Max drawdown | Sharpe | Twice-cost Sharpe | Alpha t | Failed |
|---|---:|---:|---:|---:|---:|---:|---|
| e01_merger_convergence | 416 | -0.97% | -11.77% | -0.21 | -0.69 | -1.53 | S2, S3, S4, S6 |
| e02_financing_pressure | 305 | -1.41% | -33.26% | -0.07 | -0.19 | 0.44 | S2, S3, S4, S6 |
| e03_blockholder_disclosure | 566 | -11.57% | -56.93% | -0.79 | -1.09 | -1.95 | S2, S3, S4, S6 |

- e01_merger_convergence: FAIL: S2, S3, S4, S6 (S5 not run: fail-fast).
- e02_financing_pressure: FAIL: S2, S3, S4, S6 (S5 not run: fail-fast).
- e03_blockholder_disclosure: FAIL: S2, S3, S4, S6 (S5 not run: fail-fast).

## Test design and audit

I recorded the [ETF rules](../../specs/STRATEGY_SEARCH_PHASE3.md) at `eb41696` and the [filing rules](../../specs/FILING_STUDY.md) at `e929050` before their respective tests. The filing study began after the ETF results. These are sequential research decisions on the same development data. The specs give the prior research and exact parameters. No post-screen changes or retries.

Each rule needed at least 60 round trips (S1), net Sharpe ≥0.5 (S2), Newey-West alpha t versus SPY ≥1.5 (S3), positive Sharpe at twice costs (S4), at least the 90th percentile against random selections (S5), and positive net profit with no year over 60% of the total (S6). Every rule failed S2, S3 and S6, so TRDL skipped S5. All six passed S1. Only R02 passed S4.

I compared all 2,550 main-run trade records to 1,004 daily source files. Every recorded raw opening price matched its ticker's source open, and every entry occurred on the trading session after its signal. This verifies entry references and dates. Spreads, slippage, market impact and borrowing remain estimates. No intraday strategy was tested. Each reported net book gain reconciles to its equity file within a cent. Account changes include hedges and marking positions to market, so trade-level examples do not sum to book totals.

The registry grew from 117 to 123 counted trials. There are 85 pre-search tooling or example trials, 32 prior research screens and 6 new research screens. The six double-cost variants bring the log to 869 rows. The annualized robust SR0 hurdle is 0.917. N_eff is 5.24 using only six available curves, with 117 missing, so it cannot describe the entire search. Deep verification passed with missing historical output warnings for imported runs and the old evaluation. All 12 new runs used clean code. No freeze or unlock.

## Prior search

The [prior report, section 2](phase1_2_report.md#2-every-result) lists each of the 32 previous screens. Phase 1 covered 15 long-only strategies including earnings, insiders, valuation, momentum and calendar events. Phase 2 covered 13 individual rules including hedged factors, ETF rotation and execution changes, plus four portfolios. The combined record is now zero screen passes in 38 research screens on this installation.
