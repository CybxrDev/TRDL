# Rule language

A rule is a text file with the extension `.trdl`. `trdl rule check FILE` validates it,
`trdl rule explain FILE` shows how it is computed and `trdl rule fmt FILE` prints the canonical form.
Examples are in `rules/examples/`. The full grammar is in [the language spec](../specs/M2-spec.md),
with [event functions](../specs/M4-spec.md) and [portfolio features](../specs/M7-spec.md) added later.

## A complete example

```
name: resid_momentum
direction: long_short
params:
  n = 40 range 30..50 step 10
universe: price > 10 and median_dollar_volume(20) > 25M
entry:
  when: true
  rank: xs_zscore(return(252) - return(21), by=sic2) desc top n
entry_short:
  when: true
  rank: xs_zscore(return(252) - return(21), by=sic2) asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  max_short_positions: n
  rebalance: monthly
  hedge: SPY
  vol_target: 5% using 126
```

Everything is evaluated at the close of a session and traded at the next open, unless `execution`
says otherwise. A rule has no way to refer to a future bar.

## Sections

| section | contents |
|---|---|
| `name`, `version`, `description` | labels; only the rule itself affects its hash |
| `direction` | `long` (default), `short` or `long_short` |
| `params` | `x = 20 range 10..30 step 5`; the range is the grid used for stability tests |
| `universe` | a condition, or `types`, `tickers`, `include_uncertain`, `where` |
| `entry`, `entry_short` | `when` condition, optional `rank: <expr> asc\|desc top N` |
| `exit` | `stop`, `target`, `trailing`, `max_hold`, `when` |
| `size` | see below |
| `portfolio` | position limits, rebalancing, hedging |

Short form for simple exits: `exit: gain > 6% or loss > 3% or held >= 5d`.

**Exits.** `stop`, `target` and `trailing` take a percentage or a price distance such as
`2 * atr(14)`. `when` can use `gain`, `held`, `entry_price`, `peak_close` and `trough_close`.

**Sizing.** `10% of equity`, `equal weight`, `risk 1% of equity` (needs a stop),
`target_vol 15% using volatility(60)`, `weight by <expr>`.

**Portfolio.** `max_positions`, `max_short_positions`, `max_position`, `max_new_per_day`,
`max_gross`, `net_target`, `rebalance` (daily, weekly, monthly), `hold_rank` and `hold_rank_short`
(keep a position until its rank falls past this), `reweight`, `reweight_band`, `max_per_sector`,
`sector_key`, `hedge`, `hedge_ratio`, `hedge_band`, `vol_target`, `benchmark`, `execution` and
`exit_execution` (`next_open` or `next_close`).

## Functions

`n` is a number of sessions. `x[k]` is the value of `x` k sessions ago.

| group | functions |
|---|---|
| Prices | `open` `high` `low` `close` `price` `volume` `dollar_volume` `gap` `range_pct` |
| Moving windows | `sma` `ema` `stdev` `highest` `lowest` `zscore` `rsi` `atr` `volatility` |
| Returns | `return(n)` `log_return` `month_return(k)` `market_return(n)` `rel_return` `beta(n)` |
| Liquidity | `avg_volume` `avg_dollar_volume` `median_dollar_volume` |
| Conditions | `count(cond, n)` `any(cond, n)` `all(cond, n)` `days_since(cond)` `crosses_above` `crosses_below` |
| Arithmetic | `abs` `sign` `log` `sqrt` `min` `max` `if_else` `coalesce` |
| Across stocks | `rank` `percentile` `xs_zscore` `xs_mean` `xs_median` `winsorize` `universe_count`; optional group such as `by=sic2` |
| Another security | `of("SPY", close > sma(200))` |
| Calendar | `day_of_week` `month` `day_of_month` `session_of_month` `days_to_month_end` |
| SEC filings | `filed(form, within, items)` `days_since_filed(form, items)` |
| Insiders | `insider_buy` `insider_sell` `insider_value` `insider_count` |
| Fundamentals | `fundamental(concept, basis, years_ago)` `balance(item)` `eps(basis)` `shares_outstanding(adjusted=true)` `sic` `sic2` `sic3` |
| Short interest | `short_interest()` `days_to_cover()` |

Prices behave as if adjusted only for splits known by that date. Fundamentals and filings become
visible after the filing was accepted by the SEC. A missing value makes a condition false.

`fundamental` takes `revenue`, `gross_profit`, `net_income`, `operating_cash_flow`, `accruals`,
`cost_of_revenue`, `buybacks` or `rnd`, with basis `ttm`, `q` or `fy`. `balance` takes
`total_assets`, `total_liabilities` or `book_equity`.

## Ensembles

A `.trdl-ens` file combines several rules, pinned by hash, with weights `equal`, `inverse_vol using N`
or `fixed`. It has to be registered with `trdl ensemble register FILE` before it can be run, and
counts as one trial. Example: `rules/examples/m7/passers_demo.trdl-ens`.

## Intraday rules

Rules on minute bars use a separate TOML format. See [INTRADAY.md](INTRADAY.md).
