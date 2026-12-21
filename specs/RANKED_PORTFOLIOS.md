# Phase 4 supplement • portfolio rankings • 2026-12-20

Registered after eight initial failures. Four new portfolios, tested in order. No parameter reuse from the outcomes, combinations of selected winners or changes to earlier rules. The new question is whether monthly rankings that measure persistent characteristics work after trading frictions. Low prior for all. Studies motivate these mechanisms and do not evaluate the rules below.

1. B01. Short distressed firms with high leverage, losses, volatility and price weakness, hedging equity market risk. [Campbell, Hilscher and Szilagyi](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2008.01416.x). E02 addressed individual financing events. This is an ongoing multi-variable distress ranking. Borrow availability, volatility and hedge error are serious risks.
2. B02. Buy profitable cash generators with high research spending relative to valuation. [Chan, Lakonishok and Sougiannis](https://www.nber.org/papers/w7223). Unlike H05, expensed investment drives the ranking. Reporting omissions and industry concentration may dominate.
3. B03. Among stocks with positive six-month trends, buy those with gradual, frequent positive price changes. Skip the latest month. [Da, Gurun and Warachka](https://academic.oup.com/rfs/article-abstract/27/7/2171/1578455). H04 used cumulative performance. Here frequency drives the ranking. Market reversals may dominate.
4. B04. Rank financial strength using cash returns on assets, improvement and low leverage. [Asness, Frazzini and Pedersen](https://link.springer.com/article/10.1007/s11142-018-9470-2). P02 used gross profit alone. Cash generation may be cyclical and lagged statements may reduce relevance.

## Protocol and data checks

Eight previous rules remain retired. Use the unchanged protocol in STRATEGY_SEARCH_PHASE4.md, except the coverage gates and four separate grids below. Require a clean code version, matching hashes, successful checks, lookbacks no longer than 253 bars, 250+ sessions per full dev year and at least 1,000 issuers with each required non-null XBRL input in dev. Defer failures. No strategy returns in the input check.

All four compiler checks passed without warnings. Lookbacks in order are 253, 19, 253 and 253 bars including hedges. Minimum annual session count 251. Current and one-year-prior issuer counts are 7,198 and 6,857 for assets and 6,878 and 6,288 for operating cash flow. Current counts are 6,375 for liabilities, 6,676 for income, 2,986 for research expense, 6,781 for shares. These counts do not measure simultaneous eligibility.

One default dev screen per rule, sequential, 50 seeds per kind and fail-fast. All six criteria required. At least 60 trades, net Sharpe ≥0.50, alpha t ≥1.50, Sharpe >0 at twice costs, random selection percentile ≥90%, no year above 60% of positive book profit. Stop above Sharpe 2.5 for leak review. Full unchanged C1–C13 and minute checks with 200 seeds through 2024 for survivors only, in order. Stop after these four screens and qualifying evaluations or before the existing global cap. Keep the 2025+ holdout locked.

## rules/ranked/B01.trdl
~~~
rule_body_hash: c883d0d1e050b3f8bc993305676e7ea0aeaae8df12392a7d71035976fd7c1532
strategy_hash: 54e48a729d82bf445a90c23a62a175d90899b2a972c2cf859f037c85ea89803a
name: b01_funding_stress
direction: short
params:
  n = 30 range 20..40 step 10
universe: price > 5 and median_dollar_volume(20) > 5M and (sic2 < 60 or sic2 > 67)
entry:
  when: balance("total_assets") > 0 and fundamental("net_income") < 0 and return(126) < 0
  rank: percentile(balance("total_liabilities") / balance("total_assets")) + percentile(-fundamental("net_income") / balance("total_assets")) + percentile(volatility(63)) + percentile(-return(126)) desc top n
exit:
  stop: 40%
size: 2% of equity
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 60
  hedge: SPY
~~~

## rules/ranked/B02.trdl
~~~
rule_body_hash: 9446693cd88b340ed40ac1e510ebeb99d5194dca2fa51c9e751c63063b28d7da
strategy_hash: 6b26ffc06a203a52aeee1a402e884eb8ba228bb70fe5bf0bc5e94ddee67f35d7
name: b02_research_intensity
params:
  n = 25 range 20..30 step 5
universe: price > 10 and median_dollar_volume(20) > 10M and close * shares_outstanding(adjusted=true) > 1B
entry:
  when: fundamental("operating_cash_flow") > 0 and fundamental("rnd") > 0
  rank: fundamental("rnd") / (close * shares_outstanding(adjusted=true)) desc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 50
  max_per_sector: 8
~~~

## rules/ranked/B03.trdl
~~~
rule_body_hash: f8b9e8b8fdb85ac2d2d37c66e475858e9444bf838040599f046cc1738f855155
strategy_hash: 3644f633e17c9ccf8d872e3cdc44ca56ed5a82fe4e761ea5196bce7c5dbfbadf
name: b03_gradual_information
params:
  n = 30 range 20..40 step 10
universe: price > 10 and median_dollar_volume(20) > 25M
entry:
  when: return(126)[21] > 10%
  rank: count(return(1) > 0,126)[21] - count(return(1) < 0,126)[21] desc top n
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 60
  max_per_sector: 6
  hedge: SPY
~~~

## rules/ranked/B04.trdl
~~~
rule_body_hash: bc7ac731b627706dc3d4f53388b4cbc6e56d0323e7c3087a2f11b6e5ea73d118
strategy_hash: 2db901f26e95249b1d2b99a936470a0ecec02949a05cd81fa4113b0049108ee1
name: b04_cash_quality
params:
  n = 30 range 20..40 step 10
universe: price > 10 and median_dollar_volume(20) > 10M and (sic2 < 60 or sic2 > 67)
entry:
  when: balance("total_assets") > 0 and balance("total_assets",years_ago=1) > 0 and fundamental("operating_cash_flow") > 0
  rank: percentile(fundamental("operating_cash_flow") / balance("total_assets")) + percentile(fundamental("operating_cash_flow") / balance("total_assets") - fundamental("operating_cash_flow",years_ago=1) / balance("total_assets",years_ago=1)) - percentile(balance("total_liabilities") / balance("total_assets")) desc top n
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 60
  max_per_sector: 6
  hedge: SPY
~~~

## Amendments
