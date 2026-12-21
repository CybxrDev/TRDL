# V2 intraday pilot · 2026-12-20

This preregistration covers a single development experiment per rule in order I01 to I06. Six attempted screens maximum . Start at N_raw 135 (85 historical tooling/examples, 50 research), maximum after the pilot 141, global cap 200. All earlier rejections stand. No pilot returns have been measured at registration. These tests address whether signals built and executed within a session warrant further work.

## Hypotheses in order

Sources motivate the hypotheses. Each implementation below is our own, with a low prior probability of passing all six criteria after costs.

1. **I01. Opening range.** If a high-volume push above the first 15-minute high reflects slow information diffusion, upside may persist. Rank the excess at 10:00 and hold until 15:50. False breaks and costs can erase it. See [Holmberg et al., opening-range strategies](https://www.sciencedirect.com/science/article/abs/pii/S1544612312000438). A01 traded failed gaps on a daily schedule.
2. **I02. Premarket participation.** Heavy premarket activity plus a sustained positive gap may identify continuing repricing. Gap exhaustion is the competing explanation. [Gao et al., market intraday momentum](https://www.sciencedirect.com/science/article/pii/S0304405X18301351) motivates examining early information. A05 and H16 used daily volume. Here only the prior close, premarket and first half-hour are known.
3. **I03. VWAP recovery.** A small overnight gap with an otherwise pronounced discount to the intraday price proxy may reflect temporary selling pressure. A fresh negative catalyst could cause sustained weakness. See [Heston, Korajczyk and Sadka](https://arxiv.org/abs/1005.3535). H03 used weekly reversal.
4. **I04. Volume shock.** Short a rapid volume acceleration near the morning high in an already rising stock. Transient demand may reverse, while news, short squeezes and unavailable locates can dominate. [Chordia, Roll and Subrahmanyam](https://www.sciencedirect.com/science/article/abs/pii/S0304405X02001368) motivate examining temporary liquidity effects. These bars cannot identify signed order imbalance. A05 held through the night.
5. **I05. Late recovery.** Buy the weakest SPY-relative names already rebounding in the last observed half hour. Test whether a dislocation continues to unwind over the remaining minutes. R03 traded sector ETFs. The hypothesis extrapolates from [short-horizon reversals](https://arxiv.org/abs/1005.3535) and has particularly high cost risk.
6. **I06. Expanding ridge.** Test whether a combination of small effects ranks stocks better than random selection. The [intraday cross-section study](https://arxiv.org/abs/1005.3535) motivates looking for predictable variation. Nonstationarity and transaction costs could swamp it. No model selection. Each January refit once on complete observations from prior calendar years only, with at least 200 training sessions. Standardize with those observations, clip z-scores to ±5, center the raw open-to-open trade-window target clipped to ±10%, solve ridge with penalty 0.1 times training row count, and restore the mean target. Inputs are gap, intraday, relative, volume_fraction, pre_fraction, burst, vwap_deviation, range_position and range_pct. Train on all complete rows and apply the eligibility filter at selection.

## Stage 0

Require matching text and hashes below and clean committed code, a valid run log, all 1,525 expected daily shards with a prior session, at least 80 eligible stocks in 95% of sessions after 20 days, at least 240 snapshot days per full year per schedule and at least 99% entry-bar availability. Defer a failed input gate. Coverage checks use counts only. No selection or strategy P&L is used to choose parameters.

All shards exist with 64,219,764 minute rows including SPY and premarket. The first development session stays in cash. After 20 sessions, 1,505 of 1,505 prior universes had 92 or more stocks. Snapshot days for 2017 through 2022 were 245, 248, 249, 248, 251, 250 in the morning and 245, 248, 249, 251, 251, 250 in the afternoon. Entry bars were missing on 269 of 143,289 morning snapshots and 38 of 141,536 late snapshots. Three and two respectively had an entry without a remaining exit bar. These remain in the pool. Daily input snapshot `e1a1b5bde596998e4808e65d92aa160209a46f1749f9f672a5799af729d29bfa`.

## Protocol and stopping rules

Use [the V2 clock and fill conventions](../docs/INTRADAY.md) and EngineConfig defaults. For each TOML below the fixed grid is its one default point. Five slots at 10% each, no replacement for missed orders, no re-entry, no overnight carry. Direction defaults to long and order to descending. One independent trial per distinct strategy hash. Use the full 2016-12-08 through 2022-12-31 development calendar, including cash days. Controls use 50 deterministic random draws from each session's available snapshot universe, matching side, number of submitted orders, schedule, fees and sizing. No discretionary changes after results.

Apply unchanged S1–S6 from D-074. Require ≥60 round trips, annualized net Sharpe ≥0.50, SPY regression alpha t ≥1.50 with Newey-West errors (10 lags), positive Sharpe at twice costs, at least 90th percentile among 50 matched random selections, and positive book P&L with no year above 60% of it. Any missing criterion blocks a pass. Stop the pilot for a leak review above Sharpe 2.5, unexpected code/data changes or a log integrity failure. For an unresolved main or double-cost exit record an error, retire the attempt and continue with the next scheduled rule. For any unresolved random exit or undefined comparison withhold the percentile and mark S5 insufficient. Never discard a stock because of future fills. Audit any pass before further research. End this pilot without validation, freezing, unlocking or trading.

## Registered rules and identities

### rules/intraday/I01.toml

~~~
i01_opening_breakout rule_body_hash 2e6c103982bbecc12f617444e82afda61c32a8db9889db0f9e996a1db2a41d6f
strategy_hash f46d3e12dd4fb01dedba5f6203bac5fe068c42d46cb31f644252b1f1520527b2
name = "i01_opening_breakout"
signal = "10:00"
exit = "15:50"
rank = "breakout_15"
[minimum]
breakout_15 = 0.002
volume_fraction = 0.15
~~~

### rules/intraday/I02.toml

~~~
i02_premarket_gap rule_body_hash 8d0b8c7eb965fb6417fadedd294b3e9410c733c76db3e9ff4a15d45820079b16
strategy_hash 83f8dc9fb051c3c14625840d8368f4853c5463f067bc80dd77010cdf613ce065
name = "i02_premarket_gap"
signal = "10:00"
exit = "15:50"
rank = "pre_fraction"
[minimum]
pre_fraction = 0.02
gap = 0.02
intraday = 0.0
~~~

### rules/intraday/I03.toml

~~~
i03_vwap_reversion rule_body_hash 3aa83e9ce43e14129f9778f3218bac0fdbfa9e4d22d1427090c18c885f212a39
strategy_hash 85e2b687ea7fdee34df846d3db76a38f84757954398d2eafce3698d69472fc9a
name = "i03_vwap_reversion"
signal = "10:00"
exit = "15:50"
rank = "vwap_deviation"
order = "asc"
[minimum]
gap = -0.01
[maximum]
gap = 0.01
vwap_deviation = -0.01
~~~

### rules/intraday/I04.toml

~~~
i04_volume_shock rule_body_hash bf642b8807a1fc7f3800b45a36ea09695b5610588af629657864b0baa4e25fa2
strategy_hash 7b8256e2a5eb97f7c05dce17f39cd58eff318fd217356ef34a3c2854f664bb96
name = "i04_volume_shock"
signal = "10:00"
exit = "15:50"
rank = "burst"
direction = "short"
[minimum]
burst = 2.0
intraday = 0.02
range_position = 0.9
~~~

### rules/intraday/I05.toml

~~~
i05_late_recovery rule_body_hash 929895350335085cd3721a664fa2cf95407fceccdb1086c28c001efa9de55685
strategy_hash c8ed3642a1334117d4d5e5e44ea9d3a02e7184e15946457ceb074e5b2deb1f0f
name = "i05_late_recovery"
signal = "15:45"
exit = "15:58"
rank = "relative"
order = "asc"
[minimum]
last_30 = 0.002
[maximum]
relative = -0.02
~~~

### rules/intraday/I06.toml

~~~
i06_expanding_ridge rule_body_hash d96580a196b0bb88a7eb920967dc652415cf11db7c04637387745372b80e93d6
strategy_hash 0501982ef356718142bb54fc8e4b3bee497c27acb1d4922c8d7064238f19b4a7
name = "i06_expanding_ridge"
signal = "10:00"
exit = "15:50"
rank = "ridge"
[minimum]
volume_fraction = 0.1
~~~
