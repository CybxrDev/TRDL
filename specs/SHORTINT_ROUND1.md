# Short interest round 1 — K01–K03, registered 2026-12-22 before any return was computed (D-100)

Development period only, 3 trials (cap 149).
Run with `uv run trdl batch specs/batches/shortint-1.toml`. Rule texts: `rules/shortint/`. Hashes: the batch file.

Common to all: common stocks over $10 with a 20-day median dollar volume over $25M, 40 names a leg, monthly,
at most 6 per sector, SPY hedge at each stock's 126-day beta. Default costs. FINRA reports count 10 sessions after
settlement (D-097), so the first trades are in February 2018 and 2017 is flat.

| id | idea | why it might work | closest past result | prior |
|---|---|---|---|---|
| K01 | Buy the least-shorted (share of company) among the more heavily traded half | Short sellers are informed and could easily short these, but don't. Boehmer, Huszar and Jordan (2010): lightly shorted, heavily traded stocks beat their risk-adjusted benchmark, 1988–2005 | P05 / H09 low volatility (α t −0.01 / −0.69) | 5–8 % |
| K02 | Long lowest, short highest days-to-cover | Shorts pay more to hold hard-to-exit positions, so a high value signals conviction. Hong, Li, Ni, Scheinkman and Yan (2015): 1.2 % a month long-short | P02 / P04 long-short books (α t 0.95 / 0.18) | 5–8 % |
| K03 | Buy where shorts covered most in a month, from over 5 % of the company | Informed sellers dropping a bearish view | H03 no-news reversal (α t −2.25) | 2–4 % |

Notes on design:
- K02 uses `short_interest() / avg_volume(63)`, because FINRA's own figure is floored at 1 and would tie the long leg.
- K02 has a 60 % emergency stop and monthly re-weighting. Phase 2 showed 30 % stops hurt short legs (phase2_log O1).
- The published evidence ends before our data. Published effects usually shrink afterwards.

**Rejected without a trial:** buying heavily shorted stocks for a squeeze (GameStop in January 2021 is known, so a
pass would be hindsight), and timing the market with total short interest (about 58 monthly observations).

## Checks before running (signals only, no returns)

| | months | candidates, min / mean | new names per month | mean stock beta | largest sector |
|---|---|---|---|---|---|
| K01 | 59 | 458 / 532 | 48 % | 1.10 | 15 % |
| K02 long | 59 | 1,019 / 1,195 | 48 % | 1.12 | 19 % |
| K02 short | 59 | 1,019 / 1,195 | 40 % | 1.01 | 20 % |
| K03 | 58 | 263 / 314 | 85 % | 1.19 | 16 % |

The top 40 by rank, before the hold buffer. K01 and the K02 long leg share 29 % of names; every other pair 5 % or less.

## Pass rules, fixed now

- Screen S1–S6 as in docs/RESEARCH.md, unchanged. Any fail retires the rule. No tweaked re-runs.
- A pass is provisional until all of these hold, computed from the recorded run without a new trial:
  1. K02: Sharpe stays ≥ 0.5 after charging the short leg 5 % a year more borrow. The model's 0.5–1 % is too low for
     heavily shorted stocks.
  2. Net profit stays positive without GME and AMC.
  3. The alpha against known factors is reported next to the SPY alpha (D-098).
- A pass earns a full evaluation, which needs a new decision because it uses about 9 or more trials.
