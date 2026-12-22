# In-play intraday round 1 — results (2026-12-21)

**0 of 5 pass. All five rules are retired.** Pre-registration: specs/INPLAY_ROUND1.md (D-096), costs D-095,
code `4a2d341`, development period only, 5 min 54 s for the batch. N_raw 146. Holdout untouched.

| rule | trades | Sharpe | 2× cost | α t (β) | random pct | total return | fails |
|---|---|---|---|---|---|---|---|
| J01 opening drive, long | 9,268 | −9.96 | −10.05 | −14.84 (0.05) | 74 % | −99.9 % | S2–S6 |
| J02 opening drive, short | 10,485 | −9.31 | −9.85 | −12.91 (−0.06) | 100 % | −99.9 % | S2 S3 S4 S6 |
| J03 confirmed breakout | 3,736 | −3.13 | −4.98 | −7.97 (0.04) | 18 % | −69.6 % | S2–S6 |
| J04 failed gap, short | 2,835 | −1.50 | −2.88 | −3.19 (−0.06) | 76 % | −47.6 % | S2–S6 |
| J05 closing momentum | 4,698 | −5.19 | −8.96 | −12.56 (0.00) | 68 % | −50.1 % | S2–S6 |

## Was there anything before costs?

After-the-fact accounting on the recorded trades (no new trial). Move from the entry minute's open to the exit
minute's open, or to the stop fill, in bps per trade with equal weights. Intervals cluster by day and do not correct
for looking at five rules.

| rule | raw move | 95 % interval | stopped out |
|---|---|---|---|
| J01 | −0.3 | −6.3 to +5.8 | 76 % |
| J02 | +9.0 | +3.5 to +14.6 | 76 % |
| J03 | −11.0 | −21.6 to −0.4 | 46 % |
| J04 | +2.0 | −13.2 to +17.3 | 52 % |
| J05 | +0.7 | −2.7 to +4.0 | 0 % |

Only J02 moved the right way by a measurable amount, and it is less than its spread, stop and fee charges alone
(roughly 20 bps or more), before the worse-price rule. It also assumes news stocks can be borrowed at 09:36. It is
not a candidate, and re-running it with cheaper costs is ruled out by D-095.

## Caveats

- J01 and J02 lost most of the account in the first two or three years. After that, small positions made the $1
  minimum commission and unfilled orders (5,171 and 3,892) dominate. The verdicts do not depend on this: J01
  lost 55 % and J02 40 % in 2017 alone.
- J01 is not the published stocks-in-play strategy. That one enters on a resting breakout order with a tighter stop.
- 15 random trades were matched to the raw minute files: all reference prices agree.
