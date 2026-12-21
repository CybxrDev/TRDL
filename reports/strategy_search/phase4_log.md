# Phase 4 research log

2026-12-20. N_raw 123 at entry. Eight compiler checks passed without warnings. The warmups in rule order are 32, 192, 63, 95, 32, 30, 30 and 30 sessions. All input coverage gates passed.

| Input | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
|---|---:|---:|---:|---:|---:|---:|
| Daily sessions |251|251|252|253|252|251|
| SIC 6770 distinct CIKs |159|184|186|324|819|780|
| Item 2.01 distinct securities |785|785|740|613|899|649|
| 10-Q distinct securities |4465|4498|4532|4792|5586|5489|
| Late notice distinct securities |286|265|320|290|923|678|

Over dev, counts of distinct issuers with non-null financial fields are 5,106 and 5,041 for current and prior-year quarterly revenue, 5,274 and 5,195 for trailing revenue, 6,878 for trailing operating cash flow, and 6,781 and 6,113 for current and prior-year shares. Filing counts exclude amendments and use availability dates. These are marginal counts before trading filters.

## Attention, capital structure and reporting results

Development only, December 8, 2016 through December 31, 2022. Annualized growth and Sharpe include modeled costs. Alpha t is relative to SPY.

| Rule | Trades | Growth | Max drawdown | Sharpe | Twice-cost Sharpe | Alpha t | Failed |
|---|---:|---:|---:|---:|---:|---:|---|
| a01_failed_gap | 240 | 1.69% | -6.74% | 0.46 | 0.22 | 1.25 | S2, S3 |
| a02_lottery_reversal | 151 | 1.43% | -7.13% | 0.43 | 0.29 | 1.43 | S2, S3, S6 |
| a03_trust_discount | 326 | -3.63% | -20.08% | -2.04 | -4.38 | -4.04 | S2, S3, S4, S6 |
| a04_trust_expiry | 1 | -0.15% | -1.06% | -0.64 | -0.66 | -1.03 | S1, S2, S3, S4, S6 |
| a05_overnight_attention | 758 | -0.54% | -10.21% | -0.19 | -0.73 | -0.56 | S2, S3, S4, S6 |
| a06_sales_acceleration | 111 | 1.77% | -10.00% | 0.30 | 0.27 | 0.37 | S2, S3, S6 |
| h08_net_issuance | 380 | 7.76% | -41.28% | 0.44 | 0.41 | -0.41 | S2, S3, S6 |
| h15_nt10k_short | 318 | 0.14% | -40.21% | 0.09 | -0.08 | 1.51 | S2, S4, S6 |

- a01_failed_gap: FAIL: S2, S3 (S5 not run: fail-fast).
- a02_lottery_reversal: FAIL: S2, S3, S6 (S5 not run: fail-fast).
- a03_trust_discount: FAIL: S2, S3, S4, S6 (S5 not run: fail-fast).
- a04_trust_expiry: FAIL: S1, S2, S3, S4, S6 (S5 not run: fail-fast).
- a05_overnight_attention: FAIL: S2, S3, S4, S6 (S5 not run: fail-fast).
- a06_sales_acceleration: FAIL: S2, S3, S6 (S5 not run: fail-fast).
- h08_net_issuance: FAIL: S2, S3, S6 (S5 not run: fail-fast).
- h15_nt10k_short: FAIL: S2, S4, S6 (S5 not run: fail-fast).

The eight screens at commit `792d6be` all failed. S1 measures trade count, S2 Sharpe, S3 market-adjusted alpha, S4 doubled costs, S5 random selection and S6 concentration. S5 was skipped under the fail-fast protocol. H15 was the first research screen to meet S3 on this installation, but lost in 2017–2021 and lost money overall at double costs. H08 had a market beta of 0.98, negative estimated alpha and earned 89% of its net profit in 2021. A04 produced only one trade, insufficient to assess the mechanism.

I verified all 2,285 main-run entries against 935 daily source files. Each matched the following session's raw reference price, using the close for A05 and open for the others. The run log passed deep verification with missing historical output warnings. N_raw 131, N_eff 9.73 on 14 available curves, robust annualized SR0 0.925.

### How much do borrowing assumptions matter?

For each profitable short, I divided the recorded borrow fees by the corresponding annual rate to recover the engine's accumulated dollar-years of exposure. The table subtracts a hypothetical extra 25 percentage points a year on this fixed exposure. It is a sensitivity estimate and does not simulate resizing or failed locates. All accounts start at $100,000.

| Rule | Book profit | At higher borrow | Extra annual rate to erase profit | Ten largest trade gains |
|---|---:|---:|---:|---:|
| Failed gap | $10,709 | $6,736 | 67.4 pp | $13,592 |
| Lottery reversal | $8,967 | $3,170 | 38.7 pp | $11,320 |
| Late filings | $850 | −$46,087 | 0.45 pp | $22,226 |

The aggregate gains in the best ten trades exceed total book profits for all three. No claim of reliable entry availability follows from passing the engine's price and liquidity filters.
