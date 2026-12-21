# Phase 4 • attention, capital structure and reporting events

2026-12-20. Previous work rejected 38 screens. No old positive subsets, ensembles or parameter selection. Costs, concentration and the need for a distinct signal are the lessons taken forward. The studies below motivate hypotheses. They do not validate the exact implementations. I expect few, if any, to survive all criteria.

## Order and rationale

1. A01. Sell a failed gap after extraordinary attention and heavy volume. [Berkman et al.](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1625495) motivate costly opening demand. A next-open short needs pressure to persist after the first reversal. The earlier RSI short required a price below its moving average.
2. A02. Sell extreme one-day lottery gains in stocks that had fallen over the preceding half year. [Bali, Cakici and Whitelaw](https://www.nber.org/papers/w14804) motivate the MAX effect. This hypothesis concerns a realized jump rather than A01's failed gap or H16's near-flat volume event. Both shorts face squeeze and locate risk. Never interpret an assumed borrow rate as an actual locate.
3. A03. Buy blank-check companies at an apparent discount to a presumed $10 trust value. Exit before a proxy vote when possible. [Klausner, Ohlrogge and Ruan](https://corpgov.law.harvard.edu/2020/11/19/a-sober-look-at-spacs/) motivate this and A04. This uses a historical SIC and price proxy. It does not establish redemption eligibility, trust value or real spread. Different from E01's public target after a merger filing.
4. A04. Short apparent combinations trading below $10 once a completion notice follows a blank-check classification. Loss of redemption support and dilution may cause selling. Continual identifier coverage, stale SIC and borrow costs are risks.
5. A05. Buy unusually active winners at the next close and sell at the following open. Test whether attention lasts a second night. P13 held long and short positions across whole months. The delay may consume the effect. Same research motivation as A01.
6. A06. Buy firms with positive cash generation where quarterly sales growth exceeds trailing annual growth by over 20 points. [Revenue surprise research](https://www.sciencedirect.com/science/article/abs/pii/S0165410106000061) motivates delayed response. This is a growth proxy, with no analyst forecasts. H19 tested income changes. Acquisitions and reporting lags are confounders.
7. H08. Use the previously untested D-071 adjusted-share version of the original net issuance rule. See STRATEGY_SEARCH §H08 for buyback literature. Dilution from corporate events may obscure the signal.
8. H15. Use the previously untested late-report notice rule from STRATEGY_SEARCH §H15. Administrative delays may be harmless, while actual distress makes borrow uncertain.

## Protocol

Use the eight defaults once in order on development only (2016-12-08 through 2022-12-31). No retries of failed ideas, grid optimization or combined rules. Use the existing TRDL cost model and daily fills including next-close entry for A05. Sequential screens, 50 random seeds per kind, fail-fast. Match hashes before each run. Stop on leak flag (Sharpe above 2.5) for investigation. No cap extension.

All six screen tests required per docs/RESEARCH.md. At least 60 round trips, Sharpe ≥0.50, Newey-West alpha t vs SPY ≥1.50, positive Sharpe with costs doubled, random selection percentile ≥90%, and positive net profit with no year above 60% of it. No random tests needed after a deterministic failure. Any miss retires the rule.

Full evaluation in original order for survivors with 200 seeds, the three-point grids below, C1–C13 unchanged including minute fills, walk-forward and the final global trial count. No access to 2025 or later. Validate trade timing and inspect borrow sensitivity for any successful short strategy before interpreting the evidence. A passing screen alone is insufficient.

## Stage 0

No return calculation. Require checked rules with warmup under 200 sessions, at least 250 sessions of bars in each full dev year, at least 40 mapped securities per primary filing group per full year for the applicable filing rules, at least 40 blank-check CIKs per year for A03/A04 and at least 1,000 distinct reporting CIKs per required financial field over dev. These are input coverage gates before evaluating signals. Defer failures. Use only point-in-time SIC without fallback.

## rules/search4/A01.trdl
~~~
rule_body_hash: 283979c2d67fcc38cd02bef7e8e84403d583274d20db09d80bdd300f4adc569b
strategy_hash: 5351360727e73e63c7694817bc191d433365c7093bd15f6f18eb57cc85cc75ee
name: a01_failed_gap
direction: short
params:
  hold = 5d range 3d..7d step 2d
universe: price > 5 and median_dollar_volume(20) > 2M
entry:
  when: gap > 20% and close < open * 0.90 and volume > 3 * avg_volume(20)[1]
  rank: gap desc
exit:
  stop: 30%
  max_hold: hold
size: 3% of equity
portfolio:
  max_positions: 15
~~~

## rules/search4/A02.trdl
~~~
rule_body_hash: b608c2c8f935840fe22822c5c1cbc02046fa2e7e24ea38cd31dbbfc410196246
strategy_hash: 7f45133b1a6cd7f73a3ded38391ea965802e312fcf4d00595eab2bba3fa79a52
name: a02_lottery_reversal
direction: short
params:
  hold = 20d range 10d..30d step 10d
universe: price > 5 and median_dollar_volume(20) > 2M
entry:
  when: return(1) > 50% and return(126)[1] < 0 and volume > 5 * avg_volume(20)[1]
  rank: return(1) desc
exit:
  stop: 50%
  max_hold: hold
size: 2% of equity
portfolio:
  max_positions: 20
~~~

## rules/search4/A03.trdl
~~~
rule_body_hash: 7c8fe12786fec6ee11b22461c00cb34a5f5505ff8557e193fc1db60e8afa4fcd
strategy_hash: 7149f4f50ef047ef1794a132a807a9eaa063ab1b356bae84ca36e9bcbd084878
name: a03_trust_discount
params:
  hold = 63d range 42d..84d step 21d
universe: price > 5 and avg_dollar_volume(20) > 500k
entry:
  when: sic == 6770 and price > 9.50 and price < 9.90 and highest(close, 42) < 10.50 and lowest(close, 42) > 9.40 and not filed("8-K", within=42d, items=["2.01"])
  rank: price asc
exit:
  when: close > 10.10 or filed("PREM14A", within=5d) or filed("DEFM14A", within=5d) or sic != 6770
  stop: 5%
  max_hold: hold
size: 4% of equity
portfolio:
  max_positions: 25
~~~

## rules/search4/A04.trdl
~~~
rule_body_hash: e3f40268b21738509a59e4ab1773127e7e58bb72ca5fcc0ca7a5b6ef2960866a
strategy_hash: 23b589096ce54662d59fc30f33fbf7662a9f95e7f71a5408d486a5f3ff429666
name: a04_trust_expiry
direction: short
params:
  hold = 40d range 20d..60d step 20d
universe: price > 5 and median_dollar_volume(20) > 2M
entry:
  when: any(sic == 6770, 63) and filed("8-K", within=5d, items=["2.01"]) and close < 10
  rank: avg_dollar_volume(20) desc
exit:
  stop: 30%
  max_hold: hold
size: 3% of equity
portfolio:
  max_positions: 20
~~~

## rules/search4/A05.trdl
~~~
rule_body_hash: d19468f2eb677bb18fe1b95dc7cb8f77be1d13a65ca82c9d8861b3ae7bfcde07
strategy_hash: cef8bb2a66d8e652dcb5e9f4f0a3d27e4b2a9d2cb13b7f40cd283c9dcb077dea
name: a05_overnight_attention
params:
  multiple = 4 range 3..5 step 1
universe: price > 10 and median_dollar_volume(20) > 25M
entry:
  when: volume > multiple * avg_volume(20)[1] and return(1) > 10% and close > low + 0.8 * (high - low)
  rank: volume / avg_volume(20)[1] desc
exit:
  max_hold: 0d
size: 5% of equity
portfolio:
  max_positions: 10
  execution: next_close
  exit_execution: next_open
~~~

## rules/search4/A06.trdl
~~~
rule_body_hash: d8739ea06ec9070778f6e8bda2f6599a1d6181b2dc477a68c5dbcbc91f535d08
strategy_hash: b3120b1d0b18760d35ebafaeb5907a50599b79d65e3205335d50fcffdecc785e
name: a06_sales_acceleration
params:
  hold = 63d range 42d..84d step 21d
universe: price > 10 and median_dollar_volume(20) > 10M
entry:
  when: filed("10-Q", within=1d) and fundamental("revenue", "q", years_ago=1) > 10M and fundamental("revenue", "ttm", years_ago=1) > 40M and fundamental("revenue", "q") / fundamental("revenue", "q", years_ago=1) > 1.20 + fundamental("revenue") / fundamental("revenue", "ttm", years_ago=1) and fundamental("operating_cash_flow") > 0
  rank: fundamental("revenue", "q") / fundamental("revenue", "q", years_ago=1) desc
exit:
  max_hold: hold
size: 3% of equity
portfolio:
  max_positions: 30
  max_per_sector: 5
~~~

## rules/search/H08.trdl
~~~
rule_body_hash: 58e666b7cacf58757997be24e7a4f4e4e2b70f1fe9f4217b191605615313e8da
strategy_hash: 66da17289b5586b44134229ef110f9eca016765b7f0179b0ff9f9fdcae0b3c88
name: h08_net_issuance
params:
  n = 40 range 30..50 step 10
universe: price > 5 and avg_dollar_volume(20) > 10M and close * shares_outstanding(adjusted=true) > 1B
entry:
  when: shares_outstanding(years_ago=1, adjusted=true) > 0
  rank: shares_outstanding(adjusted=true) / shares_outstanding(years_ago=1, adjusted=true) asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 80
~~~

## rules/search/H15.trdl
~~~
rule_body_hash: 30cb8682cebce0228d68a5de7ff74a5168aa6c9bc5ddbf5b52115537ad0cf61f
strategy_hash: 7e7cdcc596c9bde3dba6eecdb76979b0c251bcfcd50f0c306503d401b30101ec
name: h15_nt10k_short
direction: short
params:
  hold = 40d range 20d..60d step 20d
universe: price > 5 and avg_dollar_volume(20) > 5M
entry: filed("NT 10-K", within=1d) or filed("NT 10-Q", within=1d)
  rank by avg_dollar_volume(20) desc
exit:
  stop: 30%
  max_hold: hold
size: 5% of equity
portfolio:
  max_positions: 20
~~~

## Amendments
