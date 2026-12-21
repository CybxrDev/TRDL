# Supplemental filing study • 2026-12-20

A separate, final block of three previously untested filing mechanisms uses the existing trial ceiling. No recycling or optimization of rejected strategies. No ensemble. Priors low for all three. Literature motivates the hypotheses, without validating these rules. Start only if the ETF block yields no passer.

1. **E01** buys a possible takeover target following a tender recommendation or a merger proxy if a large daily jump is followed by a narrow 10-session close range. Hypothesis based on [Mitchell and Pulvino](https://www.aqr.com/insights/research/journal-article/characteristics-of-risk-and-return-in-risk-arbitrage). Convergence to a cash payout can compensate for deal failure risk. No offer price or deal terms are observed. Forced exits may misprice final consideration and item 1.02 is an imperfect cancellation flag. Compare H01, an earnings jump, with a different event and mechanism.
2. **E02** shorts cash-consuming repeat issuers at a prospectus supplement. [Loughran and Ritter](https://onlinelibrary.wiley.com/doi/full/10.1111/j.1540-6261.1995.tb05166.x) studied long-term issuance effects. The 40-session supply pressure conjecture is new. A 424B5 may cover debt or a shelf, and borrow may be unavailable. Compare H08, an unrun long buyback rule.
3. **E03** buys a newly disclosed large stake after a six-month gap in original Schedule 13D filings. SPY hedge to isolate potential follow-through from governance changes. [Brav et al.](https://corpgov.law.harvard.edu/wp-content/uploads/2008/03/hedge_fund_activism-final.pdf) studied activist funds. These filings include passive situations too and announcement gains may be over before entry. H02 studied insiders, not outside blockholders.

## Before returns

Require matching body hashes, compiler success and at least 30 distinct mapped issuers (sid proxy) per primary event group per full development year, excluding amendments. E01 uses the union of tender and proxy forms. E02 also requires non-null trailing cash flow and both share records available by filing date for at least 100 unique prospectus issuers across dev. Defer failures without modification.

## Decision rules

Test defaults once each in E01, E02, E03 order, one at a time. Use the same Phase 3 protocol and global ceiling of 200. Three additional screens only, plus qualifying full evaluations. Development through 2022, next-open fills with costs. Require all S1–S6 per docs/RESEARCH.md, 50 seeds per kind with fail-fast. Stop and review for leaks above 2.5 Sharpe. No changes after results. Full C1–C13 with 200 seeds, minute check and the specified three-point grids only for passers. Validation through 2024, no holdout. No launch on backtests alone.

## rules/filings/E01.trdl
~~~
rule_body_hash: da4665362a7845d0bde78be22ccbc1b4e8cac20285169945a3d1a99b31c12645
strategy_hash: a16ca8cd61fc6bf4a41a1a4e264cd43d042cf3db60b27640fb1d9369d7d13f65
name: e01_merger_convergence
params:
  band = 3% range 2%..4% step 1%
universe: price > 5 and avg_dollar_volume(20) > 2M
entry:
  when: (filed("SC 14D9", within=5d) or filed("PREM14A", within=5d) or filed("DEFM14A", within=5d)) and highest(return(1), 63) > 10% and highest(close, 10) / lowest(close, 10) < 1 + band
  rank: avg_dollar_volume(20) desc
exit:
  when: filed("8-K", within=1d, items=["1.02"])
  max_hold: 63d
size: 5% of equity
portfolio:
  max_positions: 20
~~~

## rules/filings/E02.trdl
~~~
rule_body_hash: d4919d27c7f3db1a262802956d84d86711de01449dfda926cf100c7b1ccc932c
strategy_hash: 99c144a25b9cb98c39a11efd03db1d65d495b65f9912c39a69baa97af608cbb3
name: e02_financing_pressure
direction: short
params:
  hold = 40d range 20d..60d step 20d
universe: price > 5 and avg_dollar_volume(20) > 10M
entry:
  when: filed("424B5", within=1d) and fundamental("operating_cash_flow", basis="ttm") < 0 and shares_outstanding(adjusted=true) > 1.2 * shares_outstanding(years_ago=1, adjusted=true)
  rank: avg_dollar_volume(20) desc
exit:
  stop: 30%
  max_hold: hold
size: 3% of equity
portfolio:
  max_positions: 30
~~~

## rules/filings/E03.trdl
~~~
rule_body_hash: 12397a9ec88400e88157343a401b37210fd6159e7c0721301b35aaec1a0e5ff4
strategy_hash: a95f63f300ae2c610853b8676f1163fab0c37c534783a5e73d320fdcba74ce51
name: e03_blockholder_disclosure
params:
  hold = 63d range 42d..84d step 21d
universe: price > 5 and avg_dollar_volume(20) > 5M
entry:
  when: filed("SC 13D", within=1d) and not filed("SC 13D", within=126d)[1]
  rank: avg_dollar_volume(20) desc
exit:
  max_hold: hold
size: 4% of equity
portfolio:
  max_positions: 25
  hedge: SPY
~~~

## Coverage

Unique mapped securities by year 2017 through 2022, using the first available session, excluding amendments.

| Group | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
|---|---:|---:|---:|---:|---:|---:|
| Tender or proxy |296|298|272|255|376|303|
| Prospectus |1040|914|998|1386|1340|973|
| Blockholder |669|666|609|680|869|668|

For 2,313 of 2,754 prospectus issuer CIKs, an as-of join found all three required XBRL inputs at one or more available sessions over these years. This is coverage before liquidity, staleness and signal filters. Rule checks passed with zero warnings. Warmups in order are 96, 30 and 191 sessions. E03 also uses a 253-bar hedge lookback.

## Amendments
