# Short interest round 1 — results (2026-12-22)

**0 of 3 pass. All three rules are retired.** Pre-registration: specs/SHORTINT_ROUND1.md (D-100), code `7ef4bbe`,
development period only, 10 minutes for the batch. N_raw 149. Holdout untouched. S5 was not run (fail-fast).

| rule | trades | Sharpe | 2× cost | α t vs SPY (β) | α vs known factors | total return | max drawdown | fails |
|---|---|---|---|---|---|---|---|---|
| K01 lightly shorted, busy stocks | 693 | −0.42 | −0.55 | −0.99 (−0.00) | −2.1 %/yr, t −0.75 | −22.6 % | −27.4 % | S2 S3 S4 S6 |
| K02 days to cover, long/short | 1,399 | −0.43 | −0.59 | −1.04 (0.02) | −5.6 %/yr, t −0.92 | −37.2 % | −42.3 % | S2 S3 S4 S6 |
| K03 short covering | 1,682 | −0.51 | −0.72 | −1.20 (−0.01) | −4.8 %/yr, t −1.07 | −40.6 % | −51.6 % | S2 S3 S4 S6 |

## Why (accounting on the recorded runs, no new trial)

- **Not costs.** Doubling costs lowered the Sharpe by 0.13 to 0.21, so with no costs it would still be about −0.3 in
  each case (linear estimate).
- **K01 and K03:** the stocks made money ($26.2k and $20.7k net) but less than the market exposure they carried, so
  the hedged books lost $22.6k and $40.6k. The picks lagged SPY after beta.
- **K02:** the short leg lost $47.2k and the long leg made $1.0k. Shorting hard-to-exit stocks lost money even at the
  model's cheap borrow rates ($3.5k in fees), so the planned 5 % borrow check could only make it worse.
- GME and AMC did not matter: under $2k in every rule.
- None of the alphas is statistically different from zero, so reversing a rule is not a finding either.

## Caveats

- Trades start in February 2018, about five years. The flat year 2017 stays in the Sharpe (it shrinks it toward zero).
- One market regime: large growth stocks led for most of it, which hurts any equal-weighted hedged stock book.
- FINRA reports come twice a month with a 10-session delay. Paid daily lending data is a different signal.
