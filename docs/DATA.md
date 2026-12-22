# Data

No data is stored in this repository. This page lists what was downloaded, what each dataset was
used for, and the problems found in it. Scripts are in `scripts/acquire/`; each keeps a manifest
with URLs (without keys), sizes and SHA-256 hashes.

## What was downloaded

### massive.com (formerly Polygon), paid stocks plan

| dataset | coverage | size | used for |
|---|---|---|---|
| Daily bars, flat files (`day_aggs_v1`) | 2016-12-08 to 2026-12-16, 2,500+ sessions, all US tickers | about 0.6 GB | every backtest |
| Minute bars, flat files (`minute_aggs_v1`) | same dates | the largest dataset | fill checks, regular-session prices, intraday rules |
| Splits | 2016-12 onward, 12,055 rows | 3 MB | adjustment inside the engine |
| Dividends | 2016-12 onward, 428,446 rows | 143 MB | cash credited to positions |
| Tickers, active and delisted | 13,293 active, 23,758 inactive | small | security master |
| Monthly ticker snapshots | 121 months | 928 MB | which security a ticker meant on a given date |
| Ticker change events | 1,665 securities | 13 MB | renames |
| Short interest | 215 settlement dates, 2017-12-29 to 2026-11-30, about 4.0M rows | small | short-interest rules (K01–K03) |
| Trades, sampled windows only | 2017 to 2022 | streamed, not kept | checking the cost assumptions |

### SEC EDGAR, free

| dataset | coverage | size | used for |
|---|---|---|---|
| `submissions.zip` | every filer, 13.4M filings | 1.6 GB | filing events, acceptance times, CIK mapping |
| Quarterly full index | 2015 Q1 to 2026 Q4 | 160 MB | completeness check of the above |
| Filing headers | 2,018 filings | small | audit of acceptance times |
| Insider transaction data sets | 2015 Q1 to 2026 Q3 | 47 quarters | insider functions |
| `companyfacts.zip` (XBRL) | all reporting companies | 1.4 GB | fundamentals |
| Financial statement data sets | 2015 Q1 onward | `sub.txt` kept | industry code history |

### Other free sources

| dataset | used for |
|---|---|
| Fama-French five factors and momentum, daily | factor attribution in evaluation reports |
| VIX close (FRED) | downloaded, **not used by any rule yet** |

Also available on the same plan but not used: second bars, daily short-sale volume (history starts
in 2024, too short) and full trade history (about 7 TB). Quotes were not available on this plan.

## Things worth knowing about this data

**Prices**
- Flat files are not adjusted for splits or dividends, in price or volume.
- Many ordinary splits are labelled `stock_dividend` (NVDA 2021, TSLA 2022, GOOGL 2022). All split
  types must be applied, not only `forward_split`.
- The daily files were re-issued on 2026-12-14. About 190,000 placeholder rows were removed and
  volume changed slightly on 3.2M rows. Prices changed on about 1,100 rows in ten years.
- The ten-year history is a rolling window. The oldest day becomes unavailable every day.
- Some splits are missing. The quality report flags suspicious jumps, and affected prices are not
  used for signals.

**Sessions**
- Timestamps are Unix nanoseconds. A day bar starts at 00:00 New York time up to 2026-12-04. From
  2026-12-07 it starts at 21:00 the previous evening and includes the overnight session.
- Minutes without trades have no row. Daily volume is larger than the sum of the minute volumes.
- The daily open is the regular-session open, not a pre-market print
  ([report](../reports/minute_vs_day_bars.md)).

**Securities**
- Tickers get reused: `FB` was Facebook and is now an ETF. A ticker is never treated as an identity.
- FIGI is missing for many delisted stocks (44% coverage), so the identity falls back to CIK and then
  to ticker. Uncertain cases are excluded from rules by default.
- Splits carry no announcement date, so a split is known only on its execution date.
- Some dividends are not in USD. Those are not credited.

**Filings**
- SEC acceptance times in the submissions file are UTC
  ([report](../reports/edgar_acceptance_times.md)). A filing accepted after the close is usable the
  next session.
- Short interest is dated by settlement, but published days later. Rules see it ten sessions after
  settlement.

## Are the assumed costs realistic?

There are no quotes, so half-spreads were estimated from trade-price bounces in 1,296 two-minute
windows (`scripts/estimate_spreads.py`). Basis points, median / 90th percentile:

| daily dollar volume | 09:35 | 10:01 | 15:50 | assumed by the engine |
|---|---|---|---|---|
| over $100M | 0.8 / 2.2 | 0.7 / 1.8 | 0.5 / 1.1 | 3 |
| $25M to $100M | 1.7 / 4.2 | 1.4 / 3.6 | 1.0 / 2.1 | 6 |
| $10M to $25M | 3.0 / 7.8 | 2.1 / 6.0 | 1.5 / 3.4 | 12 |
| $2M to $10M | 6.8 / 11.6 | 3.5 / 4.8 | 2.6 / 6.5 | 25 |

Treat the estimates as lower bounds: windows with too few trades drop out, and those are the ones
with wide spreads. The assumed costs look conservative for liquid stocks.

## Not covered

Quotes, historical borrow fees, analyst estimates, options, index membership history, futures.
