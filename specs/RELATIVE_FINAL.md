# Final research round · December 20, 2026

Start at 141 counted trials, including 85 examples and tooling trials and 56 rejected research hypotheses. Run three new mechanisms in order Q01, Q02, Q03. No retry of intraday failures, additional filters chosen from returns, or combinations of earlier rules. Low prior for each. The cited studies motivate the mechanisms. The choices of instruments and timing are exploratory.

1. Q01 buys the relatively cheap of two Alphabet share classes and shorts the other. Each class's fraction of the joint price has a rolling z-score equal and opposite to the other's on aligned data. Test whether an unusually wide gap closes. A persistent voting or liquidity premium, corporate events, execution differences or borrow costs can defeat it. The closest earlier rule, R03, traded unrelated sectors on a beta-adjusted cross-sectional ranking. See [dual-class pricing research](https://www.sciencedirect.com/science/article/pii/S0304405X1000156X).
2. Q02 tests delayed adjustment to an input price shock. A sharp oil fund rise favors producers over transport companies. A fall reverses the legs. Hold for five sessions. USO tracks futures imperfectly, demand shocks can move both industries together, and transport hedges can weaken the effect. R02 used credit to select a long equity beta exposure. Here two named industries take opposite sides at the same time. See [industry returns and oil prices](https://www.sciencedirect.com/science/article/abs/pii/S1059056011001109).
3. Q03 buys large trailing losers at year end and hedges market beta. Seasonally motivated selling may reverse in January. H03 used weekly no-news losers and H10/P11 traded broad funds every month. This rule depends on the interaction of long-horizon stock losses and the year boundary. See [tax-motivated trading](https://www.nber.org/papers/w10275). Turnarounds can fail and the small number of independent Decembers makes inference especially weak regardless of trade count.

## Protocol

Require clean committed code and matching rule text and hashes. Stage 0 requires no compiler warning, grid warmup at most 253 price bars, no ambiguous daily mapping and at least 99% named bar coverage on development dates. Allow successive identifiers with separate histories. Require each December from 2017 through 2022 to have a signal calendar date with at least 1,000 listed tickers before filtering. Defer gate failures. No strategy return is computed at this stage.

Use the existing daily engine, default costs and next-open fills. Paired rules use two independently executed 25% legs with a two-name universe check. Orders are not atomic. Check each paired entry and exit for mismatches before interpreting results. A mismatched pair prevents a claim of matched execution. Q03 uses the DSL's weekday calendar, which ignores holidays. Each rule has one default and three grid values shown below. Use only the default for the development screen.

Run sequentially on development from 2016-12-08 through 2022-12-31 using 50 seeds and D-081 fail-fast. Apply unchanged S1–S6 from D-074. Require at least 60 trades, net Sharpe ≥0.50, SPY alpha t ≥1.50 (Newey–West, ten lags), positive Sharpe at double costs, random-selection percentile ≥90% with at least 50 seeds and positive net P&L with no year over 60%. S5 is skipped if already rejected. No missing criterion passes. Retire failures without changing parameters. Stop on any leak flag (Sharpe over 2.5), integrity error or unexpected data change. Evaluate only passers through the end of 2024 using the full unchanged C1–C13 protocol in docs/RESEARCH.md, 200 seeds, minute checks and the declared grid. No holdout access or freezing. Stop at the end of the block or before exceeding 200 trials globally. The three default screens have a ceiling of 144 and the remaining budget is reserved solely for qualifying evaluations during this round.

## Stage 0 record

The log verified before registration. Snapshot `e1a1b5bde596998e4808e65d92aa160209a46f1749f9f672a5799af729d29bfa`. All three checks passed with zero warnings. Maximum lookbacks are 25, 7 and 231 bars, respectively. GOOG, GOOGL, XOP, IYT, USO and SPY each have one bar and one mapping per session on all 1,526 development sessions. XOP has two successive identifiers, with the second starting March 9, 2020 and its first known ETF attribute dated April 1. Q02 requires both legs to be eligible. December calendar dates in 2017–22 had 8,046 to 11,012 listed tickers before filters. The 2016 session is warmup and the December 2022 entry has no following January in development. Sample size is a real limitation.

## rules/relative/Q01.trdl
~~~
rule_body_hash: 2d0779e906110835f283a7d346df43ec52cb54c0cb366397938352aab5989845
strategy_hash: 4b857626d1543bb76da0b782b29ae8c8ec063adc2d74b19d399286059312a369
name: q01_share_class_spread
direction: long_short
params:
  window = 20 range 15..25 step 5
universe:
  types: CS
  tickers: GOOG, GOOGL
  where: true
entry:
  when: universe_count() == 2 and (zscore(close / (of("GOOG", close) + of("GOOGL", close)), window) < -1.5)
  rank: price asc top 1
entry_short:
  when: universe_count() == 2 and (zscore(close / (of("GOOG", close) + of("GOOGL", close)), window) > 1.5)
  rank: price desc top 1
exit:
  when: abs(zscore(close / (of("GOOG", close) + of("GOOGL", close)), window)) < 0.5 or zscore(close / (of("GOOG", close) + of("GOOGL", close)), window) * zscore(close / (of("GOOG", close) + of("GOOGL", close)), window)[1] <= 0
  max_hold: 10d
size: 25% of equity
portfolio:
  max_positions: 1
  max_short_positions: 1
~~~

## rules/relative/Q02.trdl
~~~
rule_body_hash: cf8b23924d1ead8e8a4956add1961eb932f287911d394de129aacd17b3ea2d0f
strategy_hash: 0ff4393b4afc613d02b64f4530c27a039a2cb7d77e010e44d8aa636787747e4f
name: q02_oil_cost_shock
direction: long_short
params:
  window = 5 range 3..7 step 2
universe:
  types: ETF
  tickers: XOP, IYT
  where: of("XOP", close) != of("IYT", close)
entry:
  when: universe_count() == 2 and ((of("USO", return(window)) > 4% and close == of("XOP", close)) or (of("USO", return(window)) < -4% and close == of("IYT", close)))
  rank: price desc top 1
entry_short:
  when: universe_count() == 2 and ((of("USO", return(window)) > 4% and close == of("IYT", close)) or (of("USO", return(window)) < -4% and close == of("XOP", close)))
  rank: price asc top 1
exit:
  max_hold: 5d
size: 25% of equity
portfolio:
  max_positions: 1
  max_short_positions: 1
~~~

## rules/relative/Q03.trdl
~~~
rule_body_hash: 673a7bf7d852fdf44f853741feb044b5d118ad6f9cfd03553f857eae889a3791
strategy_hash: 436eec50e3799ee32732c75253d8c616cafde98f7cb06fd6a64803ff3af0d681
name: q03_year_end_selling
params:
  n = 40 range 30..50 step 10
universe: price > 5 and median_dollar_volume(20) > 10M
entry:
  when: month == 12 and days_to_month_end == 1 and return(231) < -30%
  rank: return(231) asc top n
exit:
  max_hold: 10d
size: 1% of equity
portfolio:
  max_positions: n
  hedge: SPY
  hedge_ratio: beta(126)
~~~
