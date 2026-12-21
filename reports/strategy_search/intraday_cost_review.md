# Why the six V2 screens failed

**Keep the research tool and close this batch of trading ideas.** The best observed price move was too small to pay the modeled trading costs. We also cannot reliably distinguish that move from zero in these data. No rule advanced.

This is an after-the-fact accounting review of the [intraday pilot](intraday_pilot.md). It fixes the stocks, dates, order times and share quantities from the six original standard-cost runs. There are 14,475 round trips across 1,464 active sessions. It adds no strategy trials, changes no thresholds and uses no validation or holdout prices.

## Where the money went

Each amount is dollars per $10,000 of entry value, weighted by the value of the shares traded. Costs cover entry and exit together. Read each row from the price move, subtract the next three columns, and compare with the logged net result. Small differences reflect rounding.

| Original rule | Price move | Minute pricing cost | Spread, slippage and impact | Fees and borrow | Net |
|---|---:|---:|---:|---:|---:|
| Opening breakout | +6.63 | 9.66 | 10.70 | 3.38 | −17.11 |
| Premarket gap | +1.37 | 14.66 | 10.75 | 3.35 | −27.40 |
| VWAP recovery | −12.94 | 11.88 | 10.77 | 3.56 | −39.14 |
| Volume shock short | +1.26 | 11.69 | 10.82 | 3.11 | −24.36 |
| Late recovery | +1.47 | 6.75 | 10.84 | 3.50 | −19.62 |
| Expanding ridge | −4.08 | 8.95 | 10.64 | 4.57 | −28.24 |

The price move uses the first recorded prices of the actual entry and exit minutes, signed for long or short. It is an accounting reference. There is no evidence the orders could have filled at those prices. The [SEC's execution guide](https://www.investor.gov/introduction-investing/investing-basics/how-stock-markets-work/executing-order) explains why the available price can change with time and size.

The engine takes the less favorable of the minute open and the average of its high, low and close on each leg. That convention accounts for the minute pricing cost. The original report's gross P&L already includes it. We cannot measure how much the convention overlaps with the separate slippage assumption from these bars alone. Even removing the entire minute pricing cost in this accounting leaves all six rows negative.

## What the opening breakout tells us

The opening breakout had 3,491 trades on 1,185 days. Its $6.63 average move fell short of the $23.74 total modeled cost. Even the other charges alone were $14.08. Holding recorded quantities fixed, total costs would have to fall by about 72% just to reach the observed move.

For comparison, subtract the return of SPY in the same direction over the identical minutes, using the same entry value. The breakout exceeded that reference by $6.54 per $10,000 before costs. This comparison does not adjust for beta or industry exposure. The approximate 95% interval was −$3.39 to +$16.46. For the price move alone it was −$4.98 to +$18.25. Both intervals include zero. They are exploratory and do not correct for choosing the strongest of six after the fact.

## Decision and next step

Pause further tuning of these rules. If execution evidence is already available, compare historical bid and ask prices, quoted sizes and fees for the recorded orders with the modeled costs. Use those observations to evaluate the simulator. Leave the six original verdicts intact.

## Audit method

Verified the recorded results and source hashes, then matched both minute references and the final net P&L for every standard-cost trade. SPY observations were available for every pair of minutes. Each denominator is the sum of recorded shares times the entry minute open, including shorts at positive absolute value. These figures are neither portfolio returns nor new simulations with resized orders.

The uncertainty estimates group all trades on a date together. For each of the 1,526 development sessions, including idle days, let P be the signed price change in dollars and W the entry value. For the relative comparison, subtract the signed SPY move from P. Set m = 10,000 × sum(P) / sum(W). Use the standard error of the mean of (10,000 × P − m × W) / mean(W) with TRDL's Newey–West covariance, 10 lags and Bartlett weights. The displayed interval is m ± 1.96 standard errors.
