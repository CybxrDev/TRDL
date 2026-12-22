# In-play intraday round 1 — approved 2026-12-21 (D-096)

Written 2026-12-21, before any return of these rules was computed. Run with
`uv run trdl batch specs/batches/inplay-1.toml`. Costs were re-set and hashes re-registered before the run (D-095).

**Why this round.** The pilot (I01–I06) traded the 100 most liquid stocks, held to a fixed time and lost
even before costs. These rules trade the 50 stocks with the most unusual opening volume each day, mostly
names with news, and can cut losses with a stop. Prior: about 10 % that any one rule passes.

| rule | idea | closest past result |
|---|---|---|
| J01 | Buy names up in the first 5 minutes at 09:36, stop at 0.25 of a normal day's range, hold to 15:58 | I01 opening breakout, Sharpe −1.07 |
| J02 | The same, short, for names down in the first 5 minutes | I04 volume-shock short, −0.28 (60 trades) |
| J03 | Buy at 10:31 if price is above the 30-minute high and above VWAP | I01, −1.07 |
| J04 | Short a gap of 4 % or more that has fallen below its open and VWAP by 10:00 | A01 failed gap (daily bars), +0.46 |
| J05 | Buy the day's strong names near their highs at 15:31, sell at 15:58 | I05 late recovery, −4.15 (opposite sign) |

J01 and J02 follow Zarattini, Barbon and Aziz, "opening range breakout for stocks in play" (SSRN 4729284),
which reports a Sharpe of 2.81 for 2016–2023. Differences: they enter on a resting breakout order and trade
20 names from a wider list, with a stop at 10 % of ATR. We enter at a fixed minute, trade 10 and stop at 25 %,
because one-minute bars cannot resolve a tighter stop honestly. Their period overlaps ours, so a pass would
not be independent evidence.

**Protocol.** Development period only, one default point per rule, no grid. S1–S6 of D-074 unchanged:
at least 60 trades, net Sharpe ≥ 0.5, alpha t ≥ 1.5, Sharpe > 0 at twice the costs, at least the 90th
percentile of 50 random draws from the same day's in-play stocks, no year above 60 % of P&L. Costs: D-095.
Budget: 5 trials (141 → 146). A failed rule is retired without changes. A Sharpe above 2.5 stops the batch
for a leak review. Before any return is computed, check input coverage by counts only. A pass earns a
validation proposal, not a holdout look.

**Known limits.** Short locates are assumed. News-day spreads at 09:36 may be wider than the tier assumes.
There are no quotes to check that. Any pass by a short rule (J02, J04) is provisional.

Rule files: `rules/inplay/`. Registered strategy hashes: `specs/batches/inplay-1.toml`.

## Input coverage (counts only, no returns; 2026-12-21)

All 1,525 development days after the first are built. 29 have fewer than 50 in-play stocks. On every fifth day
(303 days) the rules would have placed this many orders, all with an exit:

| rule | orders in sample | had an entry bar | rough total over dev |
|---|---|---|---|
| J01 | 2,913 | 97 % | 14,600 |
| J02 | 2,898 | 97 % | 14,500 |
| J03 | 754 | 99 % | 3,800 |
| J04 | 573 | 99 % | 2,900 |
| J05 | 930 | 99.6 % | 4,700 |

J01 and J02 turn over about ten positions a day, so costs will decide them.
