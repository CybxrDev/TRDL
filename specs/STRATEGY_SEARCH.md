# Strategy search — PRE-REGISTRATION

Status: **frozen before any strategy-search backtest** (written 2026-12-19). At writing time the global trial count is `N_raw = 20`: example and smoke rules only (`uv run trdl trials status`). No candidate below has been run. The only commands used were `trdl rule check`, which is not a trial, and `trdl trials status`.

Authoritative inputs: docs/DECISIONS.md. The ones that matter most here:
- D-005: periods.
- D-006/D-022: holdout.
- D-023: GLOBAL trial count.
- D-037/D-060: every sweep and walk-forward IS point is a trial.
- D-059: minute-mode check.
- D-063: robust DSR hurdle.
- D-065: the funnel.

The rule language is specs/M2-spec.md plus the M4 event and XBRL functions in `src/trdl/dsl/functions.py`. The verdict criteria C1–C13 are in specs/M3-spec.md §9.

**Rules of this document.**
1. Nothing in §2 may be edited after the first screen run. A change to any rule text, parameter default, grid, universe, exit or size is a *new hypothesis*. It must go in §7 "Amendments" (dated, with a reason written before running) and it costs trials.
2. The rule texts below are canonical. When the search starts, copy each one verbatim to `rules/search/<id>.trdl`, then run `trdl rule check`. The printed `rule_body_hash` must equal the hash recorded here; otherwise the text is wrong. The hashes were computed by `rule check` on 2026-12-19 at git `1c07754` and are param-independent.
3. Results never feed back into §2–§6. The final report cites this file and lists every trial: passes, failures and aborted runs.

---

## 0. Ground truth about the bar we must clear (read before the candidates)

**Sample.** The verdict sample is R = development + validation = 2016-12-08..2024-12-31, T = 2,028 sessions. The holdout (2025-01-01..) stays locked until freeze. Screens use development only (2016-12-08..2022-12-31).

**DSR hurdle.** We use the D-063 robust variant: V[SR] is the robust variance across trials, floored at 1/T. N is the global trial count. The table gives the expected-max-null Sharpe SR0 and the observed annualised Sharpe on R that DSR ≥ 0.95 (C3) needs. That second column assumes daily skew −0.5 and kurtosis 8, which is typical for equity strategies; fatter tails raise it. Computed from the M3 §4 formulas:

| N (global) | SR0 ann., V at floor | Sharpe needed (C3), V at floor | Sharpe needed, V = 2× floor | Sharpe needed, V = 4× floor |
|---|---|---|---|---|
| 20 (today) | 0.67 | 1.27 | 1.55 | 1.95 |
| 40 | 0.77 | 1.37 | 1.69 | 2.15 |
| 60 | 0.83 | 1.42 | 1.77 | 2.26 |
| 80 | 0.86 | 1.46 | 1.83 | 2.34 |
| 100 | 0.89 | 1.49 | 1.87 | 2.40 |
| 150 | 0.94 | 1.54 | 1.94 | 2.50 |
| 200 | 0.98 | 1.57 | 1.98 | 2.57 |

The robust V stays at the floor only while the trials' Sharpes are tightly clustered. A diverse candidate set (factor tilts near 0.7, event rules near 0, shorts below 0) can easily give a MAD-based σ(SR) of about 0.5 annualised. That makes V about 2× the floor, which is the middle column.

**Blunt implication.** The most a single published US equity anomaly can realistically deliver net of our costs, long-only, over 2017–2024, is a Sharpe of about **0.3–1.0**. A long-only Sharpe is mostly market beta: SPY's Sharpe over the window is roughly 0.7–0.8, to be measured by the SPY baseline rather than assumed. The bar at the end of this program is **about 1.5 (V at the floor) to 1.9 (V at 2× floor)**. Most of the candidates below are real, documented effects and are still **expected to fail C3 and/or C6**: C6 is alpha vs SPY with NW t ≥ 2, which over 8 years needs an alpha information ratio of about 0.7.

The most likely honest outcome of this program is therefore **0–2 PROMISING strategies, not 5**. We do not lower the hurdle to change that. The only legitimate ways to raise power are:
- (a) spend fewer trials;
- (b) find genuinely stronger edges;
- (c) combine *pre-registered* independent edges into one diversified ensemble, which is one trial (gap G7, §3).

The goal of finding at least five good strategies is subordinate to not faking any.

**Our costs** (M1 §7, per side, before impact and commission):

| tier (20-day median dollar volume) | cost per side |
|---|---|
| T1 (≥ $100M) | 5 bps |
| T2 ($25M–100M) | 10 bps |
| T3 ($10M–25M) | 20 bps |
| T4 ($2M–10M) | 40 bps |

Impact is ≤ 10 bps. Commission is $1 minimum on a $100k book, so 1–3 bps on a $3–10k position. Shorts add a borrow fee of 0.5–8 %/yr and are not allowed in T5/T6 or below $5. The C9 check doubles all of these.

**Literature priors, applied uniformly.**
- McLean & Pontiff (2016, JF 71(1)): anomaly returns are on average 26 % lower out of sample and 58 % lower after publication.
- Hou, Xue & Zhang (2020, RFS): most anomalies fail once microcaps are controlled for.
- Jensen, Kelly & Pedersen (2023, JF 78(5)): most factors do replicate, are global, and cluster into 13 themes. The point estimates are still small.
- Harvey, Liu & Zhu (2016, RFS): t > 3 for new factors.

We therefore assume every published gross premium is about **halved**, and then costs are applied.

---

## 1. How the candidates were chosen

**Inclusion criteria.**
1. A stated economic mechanism: who is on the other side and why it persists (risk premium, limits to arbitrage, or an institutional constraint).
2. At least one post-publication, out-of-sample or international replication.
3. Testable with our data, or flagged as blocked with a concrete fix.

**Excluded up front.** Technical rules without a documented mechanism (e.g. RSI/SMA dips; the `sma_dip` trial already showed no edge), and any LLM/text scoring of filings (data rule 6).

**Data available.**
- Daily OHLCV, split/dividend adjusted in the engine; minute bars (M5).
- EDGAR filings with acceptance-time availability (D-056), including 8-K items, NT filings and 10-Q/10-K.
- Form 4 open-market buys/sells with role, value and 10b5-1 flag (`AFF10B5ONE` from 2023).
- XBRL point-in-time values: revenue, gross_profit, net_income, operating_cash_flow, accruals (= NI − OCF), total_assets, total_liabilities, book_equity, shares_outstanding.

**Data we do not have.** Quotes, analyst estimates, short interest, borrow availability, index membership, SIC/sector (not yet in the DSL), CRSP-style market cap (we use close × XBRL shares).

**Common conventions** (all candidates unless stated):
- Long-only. The engine cannot hold long and short in one rule (gap G2).
- $100k book, default costs, default engine config.
- Factor tilts rebalance monthly (P-7: signal at the close of the first session of the month, fill at the next open).
- The catastrophic stop on factor tilts (25–30 %) is fixed, never swept. It exists because `exit` needs at least one key (E307) and as crash protection.
- Rules with 252-bar windows produce their first valid signals in about 2017-12, because data starts 2016-12-08 (P-3 staleness). Their effective R is about 7 years.

---

## 2. Candidates

Format per candidate:
- **Mechanism**: who pays and why it persists.
- **Evidence**: original paper, then post-publication / out-of-sample evidence.
- **Expected net Sharpe**: our prior for R (2017–2024), net of default costs, long-only including beta unless stated. It is a prior, not a measurement.
- **Capacity / turnover**.
- **Failure modes**.
- **Data dependence**.
- **Rule**: one pre-declared default; the grid exists only for C7/C8 (≤ 3 params, ≤ 9 points).

**Trial cost of a full evaluation.** Stability (M3 §8.3) and walk-forward IS points are counted per distinct param point and deduplicated by hash. Neighbours clip to the declared range. So a full evaluation adds about `grid_size − 1` sweep trials plus 1 `wf_summary` trial, i.e. **≈ grid_size** trials. The screen costs 1 trial (the default point).

### H01 — Post-earnings-announcement drift, announcement-return version (PEAD-EAR)
- **Mechanism.** Investors under-react to earnings news (limited attention, anchoring). The drift continues for about 60 days in the direction of the announcement-window abnormal return. The counterparty is slow-updating investors. It persists because the effect is concentrated in smaller, costlier-to-arbitrage names.
- **Evidence.**
  - Ball & Brown (1968); Bernard & Thomas (1989, 1990).
  - Chan, Jegadeesh & Lakonishok (1996, JF): drift measured on the announcement return, not only SUE.
  - Brandt, Kishore, Santa-Clara & Venkatachalam (2008): the announcement-return drift is distinct from SUE drift.
  - **Against:** Martineau (2022, Critical Finance Review 11(3–4)): the drift disappeared in non-microcaps from about 2001 and is roughly zero for large caps by 2006. A later replication through 2024 (Subrahmanyam, reported by UCLA Anderson Review) contests this.
  - The prior is therefore weak for liquid names.
- **Expected net Sharpe:** 0.3–0.8. Alpha t is likely < 2.
- **Capacity / turnover.** About $50–200M. Each slot turns about 6× a year (40-day hold); 20 slots. Costs are about 30–60 bps per round trip against a drift of perhaps 1–2 %.
- **Failure modes.**
  - The drift is gone (Martineau).
  - The open after a big move is expensive. D-059 found minute fills worse at such opens, so C13 is a real risk.
  - 8-K 2.02 timing: pre-market vs after-close filings both map to `available_session` = the reaction day. Verify on 20 filings by hand (not a trial).
- **Data dependence.** EDGAR 8-K item 2.02 (filer-declared item, acceptance-timed) plus daily bars. No estimates exist, so there is no SUE; H19 is the XBRL alternative.
```
name: h01_pead_ear
params:
  thr  = 4%  range 3%..5% step 1%
  hold = 40d range 20d..60d step 20d
universe: price > 5 and avg_dollar_volume(20) > 5M
entry: filed("8-K", within=1d, items=["2.02"]) and rel_return(1) > thr and volume > 2 * avg_volume(20)[1]
  rank by rel_return(1) desc
exit:
  stop: 15%
  max_hold: hold
size: 5% of equity
portfolio:
  max_positions: 20
```
rule_body_hash prefix `6374317b9a7a` (full hash in the table after H19) · grid 9

### H02 — Opportunistic insider purchase clusters
- **Mechanism.** Officers and directors hold private information. Open-market *purchases* are informative, unlike sales, which are often liquidity- or diversification-driven. When several insiders buy at once, the signal is stronger. Market makers and uninformed sellers pay. It persists because:
  - the names are small and illiquid, so capacity is small;
  - the data is noisy to process;
  - short-swing rules keep insiders from front-running their own signal.
- **Evidence.**
  - Seyhun (1986); Lakonishok & Lee (2001, RFS); Jeng, Metrick & Zeckhauser (2003, REStat).
  - Cohen, Malloy & Pomorski (2012, JF, "Decoding inside information"): opportunistic, non-routine trades carry the predictive power.
  - Alldredge & Blank (2019, JFQA): clustered trades by colleagues are more informative.
  - The effect survives after publication in small and mid caps; it is largest in small firms.
- **Expected net Sharpe:** 0.4–1.0. Exposure is partial.
- **Capacity / turnover.** About $10–50M. Hold 60 days, so about 4× a year per slot. Tiers T3/T4: about 40–80 bps per round trip against a documented 2–4 % abnormal return over 3 months.
- **Failure modes.**
  - We cannot flag *routine* insiders (gap G9). `exclude_planned` only uses the 10b5-1 flag, which is reliable from 2023.
  - The edge is concentrated in micro-caps that our filters exclude.
  - Delisted small caps take the −30 % unknown haircut. That is conservative, but C10 bites.
- **Data dependence.** Form 4 data sets (2015q1+), mapped by issuer CIK, timed by acceptance. Pre-check (not a trial): join rate ≥ 98 % and the count of qualifying clusters per year in the universe. Kill if < 40 a year.
```
name: h02_insider_cluster
params:
  win  = 10d range 5d..15d step 5d
  hold = 60d range 40d..80d step 20d
universe: price > 3 and avg_dollar_volume(20) > 2M
entry: insider_buy(within=win, min_value=50k, role="officer_or_director", min_insiders=2, exclude_planned=true)
  rank by insider_value("buy", within=win, role="officer_or_director") / (close * shares_outstanding()) desc
exit:
  stop: 25%
  max_hold: hold
size: 5% of equity
portfolio:
  max_positions: 20
```
rule_body_hash prefix `99349f313803` (full hash in the table after H19) · grid 9

### H03 — Weekly short-term reversal, no-news, liquid names
- **Mechanism.** Liquidity provision. Price pressure from uninformed or forced flows reverses, and the liquidity provider earns a premium that rises when liquidity is scarce. Restricting to names *without* a filing in the week removes the information-driven moves, which tend to drift rather than reverse.
- **Evidence.**
  - Jegadeesh (1990); Lehmann (1990).
  - Chan (2003, JFE): no-news moves reverse, news moves drift.
  - Nagel (2012, RFS): reversal returns are a time-varying liquidity premium.
  - Da, Liu & Schaumburg (2014, Management Science): the reversal survives when news and industry components are removed.
  - **Against:** Avramov, Chordia & Goyal (2006): profits in large caps mostly vanish after costs.
- **Expected net Sharpe:** −0.3–0.5. The most cost-fragile candidate.
- **Capacity / turnover.** Capacity is large. Turnover is weekly, about 50 replacements a year. T1 at about 10–12 bps per round trip gives a drag of about 5–6 %/yr, which the effect has to beat.
- **Failure modes.**
  - Costs.
  - The reversal is industry-driven; it needs industry adjustment (gap G1).
  - 2020-style momentum in losers.
  - `filed()` only sees mapped filings, so unmapped news leaks in.
- **Data dependence.** Daily bars and EDGAR (as a news proxy).
```
name: h03_nonews_reversal
params:
  n = 20 range 10..30 step 10
universe: price > 10 and avg_dollar_volume(20) > 50M
entry:
  when: return(5) < 0 and not filed("8-K", within=5d) and not filed("10-Q", within=5d) and not filed("10-K", within=5d)
  rank: return(5) asc top n
exit:
  stop: 20%
size: equal weight
portfolio:
  max_positions: n
  rebalance: weekly
```
rule_body_hash prefix `60e0cc7963a0` (full hash in the table after H19) · grid 3

### H04 — 12-1 momentum with market-state crash protection
- **Mechanism.** Under-reaction and gradual diffusion of information, the disposition effect, and herding. Momentum crashes happen in rebounds after bear markets, when the loser leg rallies. Holding only while the market is above its 200-day trend sidesteps most crash states.
- **Evidence.**
  - Jegadeesh & Titman (1993; 2001, JF: out of sample after publication).
  - Asness, Moskowitz & Pedersen (2013, JF): everywhere.
  - Cooper, Gutierrez & Hameed (2004, JF): momentum pays only after up markets.
  - Daniel & Moskowitz (2016, JFE) and Barroso & Santa-Clara (2015, JFE): crash risk and its management.
- **Expected net Sharpe:** 0.4–0.9. Beta is about 1.1. 2020-11 and 2022 are risk months.
- **Capacity / turnover.** Capacity in the billions. Turnover about 3–5× a year thanks to the `hold_rank` buffer. T1/T2.
- **Failure modes.**
  - Long-only momentum is mostly beta plus tech.
  - The regime filter whipsaws: when SPY crosses its SMA200 the book is liquidated at the next monthly rebalance.
  - We cannot vol-scale the portfolio (gap G5).
- **Data dependence.** Daily bars only; highest data quality. The `momentum_12_1` example is already one counted trial; this is a different rule.
```
name: h04_momentum_regime
params:
  n  = 30 range 20..40 step 10
  hr = 60 range 45..75 step 15
universe: price > 5 and avg_dollar_volume(20) > 20M
entry:
  when: of("SPY", close > sma(200))
  rank: (1 + return(252)) / (1 + return(21)) desc top n
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: hr
```
rule_body_hash prefix `d159ef27418c` (full hash in the table after H19) · grid 9

### H05 — Profitability + value composite (Novy-Marx)
- **Mechanism.** Profitable firms earn higher expected returns. This is either risk (q-theory: high-profitability firms have a high expected cost of capital) or under-pricing of persistent quality. Value is the classic distress/duration premium. The two are negatively correlated, so the composite is far more efficient than either alone.
- **Evidence.**
  - Novy-Marx (2013, JFE): gross profitability; the profitability+value combination.
  - Fama & French (2015, RMW).
  - Asness, Frazzini & Pedersen (2019, Review of Accounting Studies, QMJ).
  - Robust in Jensen-Kelly-Pedersen (2023).
  - **Against:** value had a historic drawdown in 2017–2020. See Israel, Laursen & Richardson (2021) on whether systematic value is dead.
- **Expected net Sharpe:** 0.5–0.9, mostly beta. Alpha t is probably < 2.
- **Capacity / turnover.** Capacity in the billions. Turnover about 1–2× a year. T1/T2.
- **Failure modes.**
  - Financials can't be excluded (gap G1). Their GP/A is meaningless, but their nulls mostly drop them because `gross_profit` is null.
  - Coverage of the XBRL `GrossProfit` tag is partial, because many filers report only revenue and COGS (gap G11). This biases the universe toward certain industries.
  - Multi-class companies get market cap = one class's price × all-class shares.
- **Data dependence.** XBRL point-in-time values (94 % acceptance-timed). Pre-check (not a trial): non-null GP/A share of universe dollar volume. Kill if < 60 %.
```
name: h05_profit_value
params:
  n = 40 range 30..50 step 10
universe: price > 5 and avg_dollar_volume(20) > 10M and close * shares_outstanding() > 1B
entry:
  when: balance("book_equity") > 0 and balance("total_assets") > 0
  rank: percentile(fundamental("gross_profit") / balance("total_assets")) + percentile(balance("book_equity") / (close * shares_outstanding())) desc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 80
```
rule_body_hash prefix `5fff9faa2a17` (full hash in the table after H19) · grid 3

### H06 — Low asset growth (investment effect)
- **Mechanism.** Two explanations, both persistent:
  - q-theory: firms invest more when their cost of capital is low, so low-investment firms earn more.
  - Behavioural: empire-building and over-extrapolation of growth.
- **Evidence.**
  - Cooper, Gulen & Schill (2008, JF).
  - Hou, Xue & Zhang (2015, RFS, q-factor); Fama & French (2015, CMA).
  - International replications exist. The investment factor was weak in the 2010s.
- **Expected net Sharpe:** 0.4–0.8 (beta). Alpha is weak.
- **Capacity / turnover.** Capacity in the billions. Turnover about 1–2× a year.
- **Failure modes.**
  - M&A-driven asset jumps.
  - A long-only low-growth basket tilts to value and distressed names.
  - 2017–2024 growth leadership.
- **Data dependence.** XBRL `Assets` (near-universal tag), `years_ago=1` matched ±20 days.
```
name: h06_asset_growth
params:
  n = 40 range 30..50 step 10
universe: price > 5 and avg_dollar_volume(20) > 10M and close * shares_outstanding() > 1B
entry:
  when: balance("total_assets", years_ago=1) > 0
  rank: balance("total_assets") / balance("total_assets", years_ago=1) asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 80
```
rule_body_hash prefix `76c07fd4f809` (full hash in the table after H19) · grid 3

### H07 — Low accruals (Sloan)
- **Mechanism.** Investors fixate on earnings and miss that accrual-heavy earnings are less persistent.
- **Evidence.**
  - Sloan (1996, The Accounting Review).
  - **Against:** Green, Hand & Soliman (2011, Management Science) find the effect largely gone after about 2000, attributed to arbitrage by hedge funds.
- **Expected net Sharpe:** 0.4–0.8, essentially market. Alpha is about 0.
- **Capacity / turnover.** Capacity in the billions. Turnover about 1–2× a year.
- **Failure modes.**
  - The documented demise.
  - Our accruals measure is NI − OCF (cash-flow definition, Hribar & Collins 2002), not the balance-sheet definition.
- **Data dependence.** XBRL NI and OCF over the same period.
```
name: h07_accruals
params:
  n = 40 range 30..50 step 10
universe: price > 5 and avg_dollar_volume(20) > 10M and close * shares_outstanding() > 1B
entry:
  when: balance("total_assets") > 0
  rank: fundamental("accruals") / balance("total_assets") asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 80
```
rule_body_hash prefix `ecbc6cab0c7d` (full hash in the table after H19) · grid 3

### H08 — Net share issuance / buybacks — BLOCKED (gap G8)
- **Mechanism.** Managers time the market: they issue shares when overvalued and buy back when undervalued, and the market under-reacts.
- **Evidence.**
  - Ikenberry, Lakonishok & Vermaelen (1995, JFE).
  - Daniel & Titman (2006, JF); Pontiff & Woodgate (2008, JF).
  - Fama & French (2008, JF, "Dissecting anomalies"): issuance is one of the robust anomalies across size groups.
  - Survives in Jensen-Kelly-Pedersen (2023).
- **Expected net Sharpe:** 0.5–0.9 (beta). Alpha t is about 1–2.
- **Capacity / turnover.** Capacity in the billions. Turnover about 1–2× a year.
- **Failure modes.** XBRL `shares_outstanding` is raw, *not split-adjusted*. A 2:1 split looks like 100 % issuance, so the rank is wrong for every splitter. **Not run until G8 ships** (or G11 buyback cash flows).
- **Data dependence.** XBRL dei shares.
```
name: h08_net_issuance
params:
  n = 40 range 30..50 step 10
universe: price > 5 and avg_dollar_volume(20) > 10M and close * shares_outstanding() > 1B
entry:
  when: shares_outstanding(years_ago=1) > 0
  rank: shares_outstanding() / shares_outstanding(years_ago=1) asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 80
```
rule_body_hash prefix `0dd2abf9f1bc` (full hash in the table after H19) · grid 3. After G8, the rule text changes (`adjusted=true`): that is an amendment with a new hash.

### H09 — Low volatility (long-only low-risk anomaly)
- **Mechanism.** Leverage-constrained investors and benchmarked managers bid up high-beta, high-vol stocks; lottery preferences add to this. Low-risk stocks earn about the same return with much less risk.
- **Evidence.**
  - Ang, Hodrick, Xing & Zhang (2006, JF).
  - Blitz & van Vliet (2007, JPM); Baker, Bradley & Wurgler (2011, FAJ).
  - Frazzini & Pedersen (2014, JFE, BAB).
  - **Against:** Novy-Marx & Velikov (2022, JFE): BAB's construction effectively equal-weights micro-caps. A value-weighted version remains significant. We use liquid names only.
- **Expected net Sharpe:** 0.5–0.9 with vol about 30 % below SPY. Alpha vs SPY over 2017–2024 is probably about 0 (low-vol lagged the 2020–2023 tech rally).
- **Capacity / turnover.** Capacity in the billions. Turnover about 1× a year.
- **Failure modes.**
  - Rate sensitivity: bond-proxy names in 2022.
  - Sector concentration in utilities and staples (gap G1).
- **Data dependence.** Daily bars only.
```
name: h09_low_vol
params:
  n   = 50  range 30..70 step 20
  win = 252 range 126..252 step 126
universe: price > 5 and avg_dollar_volume(20) > 20M
entry:
  when: true
  rank: volatility(win) asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 100
```
rule_body_hash prefix `ecf958f8e1ee` (full hash in the table after H19) · grid 6

### H10 — Turn-of-the-month (index ETFs)
- **Mechanism.** Month-end and start-of-month cash flows (pay-days, pension and 401k contributions, fund rebalancing) push demand into the last day and the first ~3 days of the month.
- **Evidence.**
  - Ariel (1987, JFE); Lakonishok & Smidt (1988, RFS: 90 years).
  - McConnell & Xu (2008, FAJ): persists after publication, 1987–2005, and in 30+ countries.
- **Expected net Sharpe:** 0.2–0.8 at about 25 % time exposure.
- **Capacity / turnover.** Capacity is huge. Costs are trivial (T1 ETFs).
- **Failure modes.**
  - Weakening since 2005 is plausible.
  - Only about 96 months, and the four ETFs are highly correlated, so the effective sample is small and alpha t ≥ 2 is a tall order.
  - `days_to_month_end` ignores holidays (documented approximation).
  - Fills are at the next open, not at the close the literature uses (gap G6).
- **Data dependence.** Daily bars. Verify the reference `type` code for ETFs is `ETF` (`rule explain` and a universe count, not a trial).
```
name: h10_turn_of_month
params:
  k = 3 range 2..4 step 1
universe:
  types: ETF
  tickers: SPY, QQQ, IWM, DIA
  where: true
entry: days_to_month_end == 1
exit:
  when: session_of_month >= k and session_of_month < 15
  max_hold: 8d
size: 25% of equity
portfolio:
  max_positions: 4
```
rule_body_hash prefix `96576d455a26` (full hash in the table after H19) · grid 3. W102 (no rank) is accepted: 4 slots, 4 ETFs.

### H11 — Earnings-announcement premium (buy before the expected announcement)
- **Mechanism.** Two explanations:
  - Announcements carry undiversifiable risk, so investors require a premium for holding through them.
  - Attention-driven buying pressure around scheduled announcements.
- **Evidence.**
  - Beaver (1968); Frazzini & Lamont (2007, NBER WP).
  - Barber, De George, Lehavy & Trueman (2013, JFE): around the globe.
  - Savor & Wilson (2016, JF): announcements carry systematic risk.
- **Expected net Sharpe:** 0.0–0.6.
- **Capacity / turnover.** Turnover is very high: a hold of about 5–12 days, about 4 round trips a year per name. In T1/T2, about 10–20 bps per round trip against a premium of perhaps 30–60 bps per window.
- **Failure modes.**
  - Predicting the date from the previous 8-K 2.02 misses delayed or Q4 (10-K) announcements; the max_hold covers this.
  - Holding through the announcement adds variance.
- **Data dependence.** EDGAR 8-K 2.02 history (`days_since_filed`).
```
name: h11_ea_premium
params:
  lo = 56 range 54..58 step 2
universe: price > 5 and avg_dollar_volume(20) > 20M
entry: days_since_filed("8-K", items=["2.02"], max=120) >= lo and days_since_filed("8-K", items=["2.02"], max=120) <= lo + 4
  rank by avg_dollar_volume(20) desc
exit:
  when: filed("8-K", within=1d, items=["2.02"])
  max_hold: 12d
size: 5% of equity
portfolio:
  max_positions: 20
```
rule_body_hash prefix `e1987a49b96a` (full hash in the table after H19) · grid 3

### H12 — 52-week-high proximity
- **Mechanism.** Anchoring: traders use the 52-week high as a reference point, so news pushing a stock to its high is under-reacted to.
- **Evidence.**
  - George & Hwang (2004, JF): dominates 12-1 momentum and does not reverse.
  - International confirmation (e.g. Liu, Liu & Ma 2011, JIMF).
- **Expected net Sharpe:** 0.4–0.9 (beta). Highly correlated with H04, so N_eff rises less than N.
- **Capacity / turnover.** Capacity in the billions. Turnover about 3× a year.
- **Failure modes.** Overlap with momentum, and the same crash states (hence the same SPY regime filter).
- **Data dependence.** Daily bars.
```
name: h12_52w_high
params:
  n = 30 range 20..40 step 10
universe: price > 5 and avg_dollar_volume(20) > 20M
entry:
  when: of("SPY", close > sma(200))
  rank: close / highest(high, 252) desc top n
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 60
```
rule_body_hash prefix `766b481cdeab` (full hash in the table after H19) · grid 3

### H13 — Overnight-return momentum (close-to-close holding; the pure overnight trade is BLOCKED, gap G6)
- **Mechanism.** Lou, Polk & Skouras's "tug of war" between clienteles. Overnight returns (retail and opening-auction demand) and intraday returns (institutions) are persistently different, and a stock's past overnight returns predict its future overnight returns. The pure trade is to buy at the close and sell at the next open. Daily round-trip costs (≥ 10 bps a day in T1) exceed the typical overnight premium (a few bps a day), so even with MOC execution it is very likely cost-killed. We test only the cheap cross-sectional version: monthly, holding close-to-close.
- **Evidence.**
  - Cliff, Cooper & Gulen (2008, WP: "like night and day").
  - Kelly & Clark (2011).
  - Lou, Polk & Skouras (2019, JFE).
- **Expected net Sharpe:** 0.2–0.7.
- **Capacity / turnover.** Capacity in the billions. Turnover about 3× a year.
- **Failure modes.** Holding close-to-close nets the intraday reversal against the overnight continuation.
- **Data dependence.** Daily bars (`gap` = adjusted overnight return).
```
name: h13_overnight_mom
params:
  n = 30 range 20..40 step 10
universe: price > 5 and avg_dollar_volume(20) > 20M
entry:
  when: true
  rank: sma(gap, 252) desc top n
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 60
```
rule_body_hash prefix `98bd5e190eaa` (full hash in the table after H19) · grid 3

### H14 — Return seasonality (same calendar month last year)
- **Mechanism.** Recurring seasonal flows (tax, fiscal-year, dividend and earnings calendars) and seasonal risk exposures.
- **Evidence.**
  - Heston & Sadka (2008, JFE).
  - Keloharju, Linnainmaa & Nyberg (2016, JF): seasonalities across asset classes and countries.
- **Expected net Sharpe:** 0.2–0.7.
- **Capacity / turnover.** Capacity is large. Turnover is near-complete every month: about 12× a year, at T1/T2 about 1.5–2.5 %/yr of cost drag.
- **Failure modes.**
  - Data starts in 2016-12, so we can use only the lag-1-year term. The literature averages years 1–5 (lag 1 is the strongest single term).
  - `return(21)[231]` is session-based, so the month alignment drifts by a few sessions (gap G10).
- **Data dependence.** Daily bars.
```
name: h14_seasonality
params:
  n = 30 range 20..40 step 10
universe: price > 5 and avg_dollar_volume(20) > 20M
entry:
  when: true
  rank: return(21)[231] desc top n
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
```
rule_body_hash prefix `5019d3e19960` (full hash in the table after H19) · grid 3

### H15 — Late-filing notice (NT 10-K / NT 10-Q), short
- **Mechanism.** A late filing signals accounting problems, internal-control failures or distress. Investors under-react to the bad news it implies.
- **Evidence.** Alford, Jones & Zmijewski (1994, JAE). Later accounting-literature evidence of negative returns after NT filings. The post-publication replication evidence is **thin**, so the prior is low.
- **Expected net Sharpe:** −0.5–0.5.
- **Capacity / turnover.** Capacity about $5–20M; few events.
- **Failure modes.**
  - Borrow is expensive or unavailable for exactly these names (our borrow fee is a tier assumption, not a real quote).
  - Short squeezes.
  - Many events are below $5 or in T5/T6, so they are not shortable in our engine and the trade count may fail C1.
- **Data dependence.** EDGAR NT forms (in `EVENT_FORMS`).
```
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
```
rule_body_hash prefix `30cb8682cebc` (full hash in the table after H19) · grid 3

### H16 — High-volume return premium (no-news volume shock)
- **Mechanism.** Visibility. An unusual volume shock without a price move raises investor attention and future demand.
- **Evidence.**
  - Gervais, Kaniel & Mingelgrin (2001, JF).
  - Kaniel, Ozoguz & Starks (2012, JFE): international.
- **Expected net Sharpe:** 0.2–0.7.
- **Capacity / turnover.** Medium capacity. Hold 20 days, so about 12× a year per slot.
- **Failure modes.**
  - Volume spikes from index events, which we cannot see.
  - Block trades.
  - The effect is weaker in large caps.
- **Data dependence.** Daily bars plus EDGAR (news filter). Day volume includes extended hours (D-054), which is acceptable.
```
name: h16_volume_premium
params:
  m    = 3   range 2..4 step 1
  hold = 20d range 10d..30d step 10d
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: volume > m * avg_volume(50)[1] and abs(rel_return(1)) < 1% and not filed("8-K", within=2d)
  rank by volume / avg_volume(50)[1] desc
exit:
  stop: 15%
  max_hold: hold
size: 5% of equity
portfolio:
  max_positions: 20
```
rule_body_hash prefix `c90c02bc9e38` (full hash in the table after H19) · grid 9

### H17 — Index addition/deletion effects — NOT TESTABLE, dropped
- **Mechanism.** Price pressure from index funds at reconstitution.
- **Evidence.**
  - Shleifer (1986); Harris & Gurel (1986).
  - Greenwood & Sammon (2025, JF, "The disappearing index effect"): the S&P 500 addition effect fell from about 7.4 % (1990s) to about 0.3 % in the last decade, with similar declines for deletions and other indices.
- We have no point-in-time index membership data, and the effect has largely vanished. **Not run; 0 trials.** It is listed so the omission is explicit.

### H18 — Value (book-to-market), standalone reference
- **Mechanism.** Distress/duration risk premium and over-extrapolation of growth.
- **Evidence.** Fama & French (1992); robust long-run and international. 2017–2020 was value's worst drawdown on record (Israel, Laursen & Richardson 2021).
- **Expected net Sharpe:** 0.2–0.7.
- **Capacity / turnover.** Capacity in the billions. Turnover about 1× a year.
- **Failure modes.** The regime; book equity misses intangibles; financials are included (G1).
- **Data dependence.** XBRL book equity and shares. This is the lowest-priority factor and is screened only if the budget allows (§4). It exists mainly to interpret H05.
```
name: h18_value_bm
params:
  n = 40 range 30..50 step 10
universe: price > 5 and avg_dollar_volume(20) > 10M and close * shares_outstanding() > 1B
entry:
  when: balance("book_equity") > 0
  rank: balance("book_equity") / (close * shares_outstanding()) desc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 80
```
rule_body_hash prefix `a629da62b884` (full hash in the table after H19) · grid 3

### H19 — Earnings surprise from XBRL (seasonal random walk SUE), entered at 10-Q/10-K filing
- **Mechanism.** The same as H01, but the surprise is measured from fundamentals: year-over-year change in quarterly net income scaled by market cap. A per-share SUE is not available because EPS is not exposed (G11). The XBRL value becomes available only at the 10-Q/10-K filing, typically 1–5 weeks after the 8-K 2.02. That timing loses part of the drift, but it is honest.
- **Evidence.** Foster, Olsen & Shevlin (1984); Bernard & Thomas (1989). Martineau (2022) is against it, as for H01.
- **Expected net Sharpe:** 0.3–0.8.
- **Capacity / turnover.** About $50–200M. Hold 50 days.
- **Failure modes.**
  - The delayed entry.
  - Net-income changes driven by one-offs.
  - Q4 derived as FY − 9M.
- **Data dependence.** XBRL plus EDGAR form timing.
```
name: h19_sue_xbrl
params:
  thr  = 1%  range 0.5%..1.5% step 0.5%
  hold = 50d range 30d..70d step 20d
universe: price > 5 and avg_dollar_volume(20) > 5M
entry: (filed("10-Q", within=1d) or filed("10-K", within=1d)) and (fundamental("net_income", "q") - fundamental("net_income", "q", years_ago=1)) / (close * shares_outstanding()) > thr
  rank by (fundamental("net_income", "q") - fundamental("net_income", "q", years_ago=1)) / (close * shares_outstanding()) desc
exit:
  stop: 20%
  max_hold: hold
size: 5% of equity
portfolio:
  max_positions: 20
```
rule_body_hash prefix `817e54bddcc3` (full hash in the table after H19) · grid 9

**Hash note.** Each candidate's hash prefix identifies its text. The full `rule_body_hash` values below were printed by `trdl rule check` for the exact draft texts above at `1c07754`. A verbatim copy must reproduce them exactly:

| candidate | rule_body_hash |
|---|---|
| H01 | `6374317b9a7a463d6a77bb5c41b85a49728464364aa783a76abd0b647d8d9f9e` |
| H02 | `99349f313803d679a5ffeddf91a337805d0950f0787cc7aadf39eb8614b750d9` |
| H03 | `60e0cc7963a09acfc47e49ef9d5a62de3d46dca4e6969a55c38231f3128bf1cd` |
| H04 | `d159ef27418c24c92465caa85117909fa6d0a7b9a03d77d32842d28bca24809f` |
| H05 | `5fff9faa2a1764c3d45e25f3484735031c7d58265fd53d5f89cda5be08c2d937` |
| H06 | `76c07fd4f80959d646ab6f329fc4c45cdd142c92e0ff6ce96736ea828fad0a85` |
| H07 | `ecbc6cab0c7ddd9779ab0b65c059845d7165698cce6797015abe385a2c2607f7` |
| H08 | `0dd2abf9f1bc389734f29b4c865d78102bd3c39a100662601a7a4165d662bdcb` |
| H09 | `ecf958f8e1eef0e89eb2ce92c78e495868ed2c48d4237d98c6bdde3da647c09e` |
| H10 | `96576d455a261f331e2ee9605f78f4e295336850c81defeb15c61b34c5e9627f` |
| H11 | `e1987a49b96ab431b000207250aa0c821b25e145f7db7a3df43c4802df7e48bf` |
| H12 | `766b481cdeab629a961c2c3b1a01d69ccda22b496edb166986376d35a6db9903` |
| H13 | `98bd5e190eaa5f6cdbd2d83aebbb87823d8520450ff2ffb2771436b330be713c` |
| H14 | `5019d3e199606fc45577a89da7ec0d07bcfec4ade8f6599def45b13bead6f96c` |
| H15 | `30cb8682cebce0228d68a5de7ff74a5168aa6c9bc5ddbf5b52115537ad0cf61f` |
| H16 | `c90c02bc9e38ccd84998da0b55c682b89a93b8374367503fcfb22a12636c5046` |
| H18 | `a629da62b884b545038f387c6f9168d0770f8179c0b9260ac14003bb2688653c` |
| H19 | `817e54bddcc3de15735b82ca0a1bd67988cc92e035a0b8d8f75cb6bda33de4ff` |

---

## 3. Expressiveness gaps (language / engine proposals)

| id | missing capability | candidates affected | concrete proposal |
|---|---|---|---|
| G1 | **Sector / industry**: neutrality, exclusion of financials, industry-adjusted signals | H03, H05, H06, H07, H09, H18 | Ingest SIC from `submissions.zip` (`sic` per CIK; current value only ⇒ flag as not point-in-time, changes are rare). DSL: number fields `sic` and `sic2` (2-digit). Add a `by=` group argument to cross-sectional functions: `percentile(x, by=sic2)`, `xs_mean(x, by=sic2)`, `xs_zscore(x, by=sic2)`. Implement the reserved `portfolio.max_per_sector: N`. |
| G2 | **Long and short in one rule**: rank-based market-neutral long/short (top-n long / bottom-n short) | every factor (H04–H14, H18); this is how the literature measures them | Un-reserve `entry_short:` (`when` + `rank`). `portfolio: long_n`, `short_n`, `max_gross: 200%`, `net_target: 0%`. Sizing `equal weight per side`. The engine already has short mechanics and borrow. The random baselines need a two-sided analogue. |
| G3 | **Beta-hedge overlay** (cheaper than G2; removes the beta that dominates long-only Sharpe) | all long-only tilts | `portfolio: hedge: "SPY" ratio beta(252)`. At each rebalance/close, short SPY for Σ wᵢ·βᵢ of equity, at T1 costs plus a 0.5 % borrow. βᵢ comes from data ≤ t. Report the hedged and unhedged series. |
| G4 | **Weighting by expression** (market-cap, signal or inverse-vol weights), and **re-weighting continuing positions at rebalance** | H05–H09 (value-weighted variants answer Novy-Marx-Velikov) | `size: weight by <expr>`, normalised over the target set at each rebalance and capped by `max_position`. `portfolio: reweight: yes` trades held names back to target (costed). Today M2 §9.3 never re-weights and lets weights drift. |
| G5 | **Portfolio-level volatility targeting** (Barroso-Santa-Clara; Moreira-Muir) | H04, H12, H09 | `portfolio: target_vol: 12% using 63`. Gross exposure at rebalance = min(cap, target / realised vol of the strategy's own daily returns up to t−1). Lookahead-safe: uses equity history only. |
| G6 | **Execution at the close (MOC)** and an open-exit for overnight holding | H13 (pure overnight), H10 (literature uses closes) | `portfolio: execution: moc`. Signals are evaluated on minute data up to 15:45 ET (M5 cache, a "15:45 snapshot" field set); fill at the official close plus tier cost. `exit_execution: next_open`. Signals must never see the closing print (separate feature set ⇒ static check). |
| G7 | **Ensembles / sleeves**: combine several pre-registered rules in one book with fixed weights | the program as a whole; the only honest power gain (§0) | A new file kind `.trdl-ensemble` listing frozen component `rule_body_hash` + params, with fixed weights (equal, or inverse-vol from t−1) and separate capital per sleeve. Counted as **one** trial; its component trials stay counted. The weights may not be optimised (no grid). Holdout unlock binds to the ensemble hash. |
| G8 | **Split-adjusted share counts** | H08 (blocked), H05/H06/H18 market cap across splits | `shares_outstanding(years_ago=1, adjusted=true)`: restate past share counts into t's units using the engine's applied split table (splits with ex-date ≤ t only, D-034), and honour D-043/D-044 flags. |
| G9 | **Insider routine vs opportunistic** (Cohen-Malloy-Pomorski) | H02 | Flag `insider_buy(..., opportunistic=true)`: exclude trades by insiders who traded in the same calendar month in each of the 3 prior years. Needs Form 4 history 3 years before 2017 ⇒ ingest the data sets from 2012q1 (they exist back to 2006q1). Insider history comes from filings available ≤ t only. |
| G10 | **Calendar-month returns** | H14, H10 | `month_return(k)` = total return of the complete calendar month k months before t's month (k ≥ 1; null if that month is incomplete). Avoids session-count drift. |
| G11 | **More XBRL concepts** | H05 (GP coverage), H08 (alternative), H19 (EPS) | Add `CostOfRevenue`/`CostOfGoodsAndServicesSold` (derive gross profit = revenue − COGS when the `GrossProfit` tag is missing), `EarningsPerShareDiluted` (already ingested, not exposed), `PaymentsForRepurchaseOfCommonStock` (buyback yield without the split problem), `ResearchAndDevelopmentExpense`. Same point-in-time machinery. |
| G12 | **Index membership** | H17 | No source in our data; not proposed. Approximating Russell reconstitution from our own market-cap ranks would be a new, unvalidated hypothesis. |
| G13 | **`trdl eval screen`** (D-065 stage 1) does not exist yet | the funnel itself | Implement before any screen: a dev-period backtest, SPY baseline, 50-seed `random_select`, the 2× cost variant, NW alpha, and a `screen.json` with the §4 S-criteria verdict. Logged as one trial. |

Already expressible, so not gaps: holding N names with monthly/weekly rebalance (`rebalance` + `rank … top n` + `hold_rank`), regime filters (`of("SPY", …)`), expected earnings dates (`days_since_filed`), market cap (`close * shares_outstanding()`), and per-position vol sizing (`size: target_vol`).

---

## 4. Testing order, funnel and trial budget

### 4.1 Ranking

Each factor is scored 1–5 and the score is their product:
- **P**: prior plausibility of a real *net-of-cost alpha* in 2017–2024 US data.
- **D**: data quality for this signal.
- **C**: cost robustness.

Ties are broken by lower expected beta (closer to the C6 alpha test).

| rank | id | P | D | C | score | screen trials | full-eval trials (≈ grid) |
|---|---|---|---|---|---|---|---|
| 1 | H10 turn-of-month ETFs | 3 | 5 | 5 | 75 | 1 | 3 |
| 2 | H02 insider clusters | 4 | 5 | 3 | 60 | 1 | 9 |
| 3 | H04 momentum + regime | 3 | 5 | 4 | 60 | 1 | 9 |
| 4 | H09 low volatility | 2 | 5 | 5 | 50 | 1 | 6 |
| 5 | H01 PEAD (announcement return) | 3 | 4 | 3 | 36 → tie-break up (event, low beta) | 1 | 9 |
| 6 | H05 profitability + value | 3 | 3 | 5 | 45 | 1 | 3 |
| 7 | H06 asset growth | 2 | 4 | 5 | 40 | 1 | 3 |
| 8 | H12 52-week high | 2 | 5 | 4 | 40 | 1 | 3 |
| 9 | H11 earnings-announcement premium | 3 | 4 | 3 | 36 | 1 | 3 |
| 10 | H16 high-volume premium | 2 | 5 | 3 | 30 | 1 | 9 |
| 11 | H13 overnight momentum (c-t-c) | 2 | 5 | 3 | 30 | 1 | 3 |
| 12 | H19 XBRL SUE | 3 | 3 | 3 | 27 | 1 | 9 |
| 13 | H14 seasonality | 3 | 3 | 3 | 27 | 1 | 3 |
| 14 | H03 no-news reversal | 3 | 4 | 2 | 24 | 1 | 3 |
| 15 | H07 accruals | 1 | 3 | 5 | 15 | 1 | 3 |
| 16 | H18 value (reference) | 1 | 3 | 5 | 15 | 1 | 3 |
| 17 | H15 NT filing short | 2 | 4 | 1 | 8 | 1 | 3 |
| — | H08 net issuance | 3 | 1 (blocked by G8) | 5 | — | after G8 | 3 |
| — | H17 index effects | — | 0 | — | not testable | 0 | 0 |

H01 is placed 5th by the declared tie-break rule: it is one of only three event strategies with low beta and a per-trade edge, the only route to C6. Without the tie-break it would sit 9th. Both positions are stated here so the reordering is not post hoc.

### 4.2 Funnel (D-065), per candidate, in rank order

**Stage 0 — data gates.** Free, not a trial. Must not compute any return of the rule.
- `rule check` hash matches §2.
- `rule explain` warmup is sane.
- Coverage counts:
  - events per year in the universe (H01/H02/H11/H15/H19 need ≥ 40 a year);
  - non-null share of the XBRL signal among universe dollar volume (≥ 60 %);
  - ETF type code (H10).
- A failed gate means the candidate is **deferred**, not modified.

**Stage 1 — screen** (1 trial, default params, development period only, needs G13). The candidate passes only if all hold:
- **S1** ≥ 60 round trips (rebalance rules: entries) in dev.
- **S2** net Sharpe(dev) ≥ 0.5.
- **S3** NW alpha vs SPY t ≥ 1.5 (dev).
- **S4** Sharpe > 0 at 2× costs.
- **S5** `random_select` percentile ≥ 90 % (50 quick seeds).
- **S6** no calendar year > 60 % of net P&L.

Any screen Sharpe > 2.5 ⇒ **stop and run the leak protocol** (T-LA tests, hand-check 10 trades against raw files) before anything else.

**Stage 2 — full evaluation** (`trdl eval full`, R = dev+val; ≈ grid_size trials). Pass = verdict PROMISING or PENDING (C13 only), with C1–C12 as specified. At most **6** full evaluations in this pre-registration.

**Stage 3 — minute check** (D-059, C13). This is a variant, not a trial. Must pass C2 thresholds in minute mode on dev+val. This matters most for H01/H02/H16, whose entries are at the open after a move.

**Stage 4 — freeze, then holdout.** Once per hash (D-006/D-022). Pre-declared holdout pass:
- net Sharpe > 0, total return > 0, and Sharpe > 0 at 2× costs on 2025-01-01..latest;
- no `margin_call` or delisting-sensitivity flip.

A holdout failure is reported as a failure. There is no re-tuning and no second unlock.

**Order effect.** DSR rises with N, so candidates judged early would face a lower bar. **Every PROMISING verdict is re-judged at program close with the final global N.** Only verdicts that still pass at the final N count; this applies to the freeze/holdout step too.

### 4.3 Trial budget

| item | trials |
|---|---|
| already counted (examples/smoke) | 20 |
| screens, 17 runnable candidates (H08 only after G8, +1) | 17 (18) |
| full evaluations, ≤ 6, ≈ grid each (worst case 6 × 9) | ≤ 54 |
| G7 ensemble of passers (pre-registered here: equal-weight sleeves of all candidates that pass Stage 2 and C13, no other choice) | 1 |
| amendments reserve (§7, max 5 new hypotheses, screens only unless they pass) | ≤ 5 (+ their full evals within the 6-cap) |
| **hard cap for this program** | **N_raw ≤ 100** |

**Expected N at close: about 55–75.** That gives a DSR hurdle of **SR0 ≈ 0.83–0.86**. The observed Sharpe on R needed for C3 is **≈ 1.42–1.46** with V at the floor, or **≈ 1.77–1.83** if the robust V doubles. At the cap (N = 100) the needed Sharpe is ≈ 1.49–1.87.

Compared with the §2 priors (0.0–1.0), this means **we expect at most one or two candidates, most plausibly an event strategy or the G7 ensemble, to clear C3. The prior for any given factor tilt is < 10 %.**

**Budget discipline.**
- **Re-runs.** Identical hashes are free (D-048). Any edit is a new trial.
- **No debugging runs.** No "quick look" runs on real data outside the funnel; synthetic data is for debugging.
- **Engine-config changes.** A change that alters every hash (e.g. a new engine field) is recorded in DECISIONS. Earlier trials stay counted (D-057 precedent).

---

## 5. Kill criteria (stated in advance)

**Per candidate.**
1. Stage-0 gate fails ⇒ deferred. It is re-tested only if the *data* is fixed, never the rule.
2. Any S1–S6 failure ⇒ **dead**. No re-parameterisation, no different universe, no "just add a regime filter". Such a change is a new hypothesis (§7) with its own trials and a written mechanism *before* running.
3. Full-eval REJECT ⇒ dead. It is reported with its failing criteria.
4. C13 minute failure ⇒ dead (D-059). An `execution:` variant is a new hypothesis.
5. Too-good result (screen Sharpe > 2.5, or R Sharpe > 3 per the M3 banner) ⇒ frozen until a leak investigation passes. If a bug is found, every affected trial stays counted and the fixed rerun is a new trial.
6. Holdout failure ⇒ dead, reported. One unlock per hash.
7. Re-judgement at final N fails C3 ⇒ downgraded to REJECT in the final report, with the provisional verdict shown.

**Program level.**
1. N_raw reaches 100 ⇒ stop all testing; write the report.
2. All runnable screens done and **zero** Stage-1 passers ⇒ stop. The report says plainly that no tested hypothesis showed a net edge at our costs. New ideas need a new pre-registration document, not amendments to this one.
3. Six full evaluations used ⇒ no more full evaluations, even for remaining screen passers. They are reported as "passed screen, not evaluated (budget)".
4. Any discovered data defect affecting completed trials (lookahead, an availability-timestamp error, a split error) ⇒ pause. Fix it, record a DECISION, and re-screen the affected candidates as new trials within the cap.
5. The final report must state:
   - the final N and hurdle;
   - the number of trials per stage;
   - every candidate's fate, including H08/H17;
   - whether the "≥ 5 good strategies" goal was met. **We expect it will not be, and we will say so.**

---

## 6. Open items before the first screen (none is a trial)
- G13 `trdl eval screen` implemented and reviewed.
- Copy each §2 rule verbatim to `rules/search/`, run `trdl rule check`, and compare with the hash table.
- Stage-0 coverage counts for H01, H02, H05, H10, H11, H15, H19.
- Hand-check 20 item-2.02 filings: acceptance time vs `available_session` vs the price reaction day (H01/H11).
- Decide G3 (beta hedge) before Stage 2 only if it is pre-registered as an amendment with its own hashes. Otherwise all Stage-2 runs are unhedged, as written.

## 7. Amendments (append-only; each dated, written BEFORE its runs)

### Amendments (D-071) — split-adjusted share counts, 2026-12-19, before any run of these candidates

- **What.** H02, H05, H06, H07, H08, H18 and H19 computed market cap (or, for H08, the share
  count ratio) from the unadjusted `shares_outstanding()`: an XBRL share count is in the units
  of its own fact date, so across a split `close * shares_outstanding()` mixes units (`rule
  check` warning W111). With split-adjusted counts (G8), every such call reads
  `shares_outstanding(adjusted=true)` / `shares_outstanding(years_ago=1, adjusted=true)`:
  the count restated into t's units with the applied split table (splits with ex-date ≤ t
  only, D-034; D-044 suspects → null).
- **Unchanged.** Hypotheses, mechanisms, params, grids, universes otherwise, exits, sizing
  and portfolio keys. The only text change is `adjusted=true` on each `shares_outstanding`
  call. H08 is no longer blocked by G8.
- **Which text runs.** The amended hash below is the pre-registered text from now on; the
  §2 texts and their hashes stay as history (the §2 hash table is not edited). The amended
  texts are copied verbatim to `tests/golden/amended/` (T-HASH-M7,
  `scripts/capture_golden_hashes.py --capture-amendments`).
- **Behaviour note (D-069 M-3).** Event flags after an EDGAR table's `data_end` are
  now unknown (null), not false; this changes no text or hash. It affects §2 texts that negate
  a flag (H03, H16 `not filed(...)`): past the filing-table coverage they select nothing
  instead of treating "no data" as "no news".

| candidate | old rule_body_hash (§2, history) | new rule_body_hash (D-071) |
|---|---|---|
| H02 | `99349f313803d679a5ffeddf91a337805d0950f0787cc7aadf39eb8614b750d9` | `98d7f585f4062be63907609701c0406b504d055f295f5aaab5b7ac711043c451` |
| H05 | `5fff9faa2a1764c3d45e25f3484735031c7d58265fd53d5f89cda5be08c2d937` | `4199869145bb274996f1a0d29c916f8ca4fee188b3884ece1fed555c287286a5` |
| H06 | `76c07fd4f80959d646ab6f329fc4c45cdd142c92e0ff6ce96736ea828fad0a85` | `ca095bd45f5740c55d9257ae0dbcfaefddb64f02cdcd6a0af38acb82dc4afe3a` |
| H07 | `ecbc6cab0c7ddd9779ab0b65c059845d7165698cce6797015abe385a2c2607f7` | `7af4311decbaf1c6af8e3f0ad2441c800e998ca41860f165b63fbd5e24048f0c` |
| H08 | `0dd2abf9f1bc389734f29b4c865d78102bd3c39a100662601a7a4165d662bdcb` | `58e666b7cacf58757997be24e7a4f4e4e2b70f1fe9f4217b191605615313e8da` |
| H18 | `a629da62b884b545038f387c6f9168d0770f8179c0b9260ac14003bb2688653c` | `a123d41b24f4876fa4011cebe595503615250e71a66db3657b8fccc8279fe1f4` |
| H19 | `817e54bddcc3de15735b82ca0a1bd67988cc92e035a0b8d8f75cb6bda33de4ff` | `7b7bef91bb8a1b01abd5f5565eb6f759460473f68ea84df681965b79af59c425` |

#### H02 — amended text (D-071)
```
name: h02_insider_cluster
params:
  win  = 10d range 5d..15d step 5d
  hold = 60d range 40d..80d step 20d
universe: price > 3 and avg_dollar_volume(20) > 2M
entry: insider_buy(within=win, min_value=50k, role="officer_or_director", min_insiders=2, exclude_planned=true)
  rank by insider_value("buy", within=win, role="officer_or_director") / (close * shares_outstanding(adjusted=true)) desc
exit:
  stop: 25%
  max_hold: hold
size: 5% of equity
portfolio:
  max_positions: 20
```
rule_body_hash `98d7f585f4062be63907609701c0406b504d055f295f5aaab5b7ac711043c451`

#### H05 — amended text (D-071)
```
name: h05_profit_value
params:
  n = 40 range 30..50 step 10
universe: price > 5 and avg_dollar_volume(20) > 10M and close * shares_outstanding(adjusted=true) > 1B
entry:
  when: balance("book_equity") > 0 and balance("total_assets") > 0
  rank: percentile(fundamental("gross_profit") / balance("total_assets")) + percentile(balance("book_equity") / (close * shares_outstanding(adjusted=true))) desc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 80
```
rule_body_hash `4199869145bb274996f1a0d29c916f8ca4fee188b3884ece1fed555c287286a5`

#### H06 — amended text (D-071)
```
name: h06_asset_growth
params:
  n = 40 range 30..50 step 10
universe: price > 5 and avg_dollar_volume(20) > 10M and close * shares_outstanding(adjusted=true) > 1B
entry:
  when: balance("total_assets", years_ago=1) > 0
  rank: balance("total_assets") / balance("total_assets", years_ago=1) asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 80
```
rule_body_hash `ca095bd45f5740c55d9257ae0dbcfaefddb64f02cdcd6a0af38acb82dc4afe3a`

#### H07 — amended text (D-071)
```
name: h07_accruals
params:
  n = 40 range 30..50 step 10
universe: price > 5 and avg_dollar_volume(20) > 10M and close * shares_outstanding(adjusted=true) > 1B
entry:
  when: balance("total_assets") > 0
  rank: fundamental("accruals") / balance("total_assets") asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 80
```
rule_body_hash `7af4311decbaf1c6af8e3f0ad2441c800e998ca41860f165b63fbd5e24048f0c`

#### H08 — amended text (D-071)
```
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
```
rule_body_hash `58e666b7cacf58757997be24e7a4f4e4e2b70f1fe9f4217b191605615313e8da`

#### H18 — amended text (D-071)
```
name: h18_value_bm
params:
  n = 40 range 30..50 step 10
universe: price > 5 and avg_dollar_volume(20) > 10M and close * shares_outstanding(adjusted=true) > 1B
entry:
  when: balance("book_equity") > 0
  rank: balance("book_equity") / (close * shares_outstanding(adjusted=true)) desc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 80
```
rule_body_hash `a123d41b24f4876fa4011cebe595503615250e71a66db3657b8fccc8279fe1f4`

#### H19 — amended text (D-071)
```
name: h19_sue_xbrl
params:
  thr  = 1%  range 0.5%..1.5% step 0.5%
  hold = 50d range 30d..70d step 20d
universe: price > 5 and avg_dollar_volume(20) > 5M
entry: (filed("10-Q", within=1d) or filed("10-K", within=1d)) and (fundamental("net_income", "q") - fundamental("net_income", "q", years_ago=1)) / (close * shares_outstanding(adjusted=true)) > thr
  rank by (fundamental("net_income", "q") - fundamental("net_income", "q", years_ago=1)) / (close * shares_outstanding(adjusted=true)) desc
exit:
  stop: 20%
  max_hold: hold
size: 5% of equity
portfolio:
  max_positions: 20
```
rule_body_hash `7b7bef91bb8a1b01abd5f5565eb6f759460473f68ea84df681965b79af59c425`

