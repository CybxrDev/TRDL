# Strategy search — Phase 3 (2026-12-20)

The previous phases passed 0/15 and 0/17. Use only the structural lessons about costs and market exposure. No selection of old winners, ensembles, tuning or retries. Low prior for all three rules. Sources motivate mechanisms, with no claim that these implementations reproduce their results.

1. R01. Short volatility exposure during equity uptrends when short-dated futures products underperform mid-term ones. The return spread is an imperfect carry proxy. [Eraker and Wu](https://www.sciencedirect.com/science/article/pii/S0304405X17300764) study volatility premia. Tail gaps, leverage changes and unobserved borrow availability are material risks. The closest prior stock short used RSI, without volatility products.
2. R02. A high-yield versus short Treasury return signal switches between high and low equity beta funds. Credit appetite may lead changes in risk exposure. Rate sensitivity confounds the proxy. [López-Salido, Stein and Zakrajšek](https://www.federalreserve.gov/econres/feds/credit-market-sentiment-and-the-business-cycle.htm) motivate the credit channel. P10 ranked assets on their own momentum.
3. R03. Hedge and fade recent sector returns unexplained by market beta, scaled by volatility. Temporary flow imbalances may reverse, but weekly trading costs and sector news can erase this. [Avellaneda and Lee](https://math.nyu.edu/~avellane/AvellanedaLeeStatArb20090616.pdf) motivate residual reversal. P09 followed sector trends and H03 bought individual losers.

## Protocol

Run in order. Before screening require checked body hashes, warmup below 200 sessions, one unambiguous ticker mapping per session with bar coverage on at least 99% of dev sessions for each instrument. Allow sequential identifiers with separate warmups. Defer on gate failure. Default engine, signals at close, fills next open. Three single-window grids below are reserved for full evaluation only.

One logged dev screen each, sequential, 50 seeds per kind and fail-fast. Require all S1–S6 per docs/RESEARCH.md. At least 60 round trips, net Sharpe ≥0.5, SPY alpha NW t ≥1.5, double-cost Sharpe >0, random selection percentile ≥90%, best year ≤60% of P&L. Stop for leak review above Sharpe 2.5. Retire every failure. Evaluate only passers with full C1–C13 unchanged including 200 seeds, walk-forward, final global trial accounting and minute fills through 2024. Stop at three screens plus their qualifying evals or before exceeding 200 trials. No holdout. Check any survivor for execution and concentration problems before reporting.

## rules/search3/R01.trdl
~~~
rule_body_hash: 962e6e803795dd4d98d4cbfcef53352257b91cf3f8f6bc73c5846dbad572e1bc
strategy_hash: 6d28e5f100534b8829a35c8bf5af6cab15bf3a5ba52b9a8a19f116c4e26afc6a
name: r01_volatility_carry
direction: short
params:
  window = 5 range 3..7 step 2
universe:
  types: ETF, ETV
  tickers: UVXY, VIXY, VIXM
  where: avg_dollar_volume(20) > 5M
entry:
  when: of("SPY", close > sma(100)) and of("VIXY", return(window)) < of("VIXM", return(window))
  rank: volatility(20) desc top 2
exit:
  when: of("SPY", close < sma(100)) or of("VIXY", return(window)) > of("VIXM", return(window))
  stop: 20%
  max_hold: 10d
size: 5% of equity
portfolio:
  max_positions: 2
~~~

## rules/search3/R02.trdl
~~~
rule_body_hash: 437ec3d014c8066815b57249cb8879774034cbefcb370a76d7cf7c8bf8c16168
strategy_hash: 93d32ed76ab88006d300a679b5a41f82d6efc57de0230c2c9e40c3ba159bd68d
name: r02_credit_rotation
params:
  window = 21 range 14..28 step 7
universe:
  types: ETF, ETV
  tickers: SPY, QQQ, IWM, EEM, EFA, IEF, TLT, GLD, SHY
  where: true
entry:
  when: true
  rank: if_else(of("HYG", return(window)) > of("SHY", return(window)), beta(63), -beta(63)) desc top 3
exit:
  stop: 20%
size: equal weight
portfolio:
  max_positions: 3
  rebalance: weekly
~~~

## rules/search3/R03.trdl
~~~
rule_body_hash: fba19bac720337c1128b4763e8b9d69e3e9e0ffe77a6f53b07651d2ebf1ca0ab
strategy_hash: 154625ff171cbf10e5ec212e1a705c516eb090e86eb5f1faca0636be8224f56b
name: r03_sector_dislocation
direction: long_short
params:
  window = 5 range 3..7 step 2
universe:
  types: ETF
  tickers: XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY
  where: true
entry:
  when: true
  rank: (return(window) - beta(63) * market_return(window)) / volatility(63) asc top 2
entry_short:
  when: true
  rank: (return(window) - beta(63) * market_return(window)) / volatility(63) desc top 2
exit:
  stop: 15%
size: equal weight
portfolio:
  max_positions: 2
  rebalance: weekly
  hedge: SPY
~~~

## Amendments
