# Strategy search — PHASE 2 PRE-REGISTRATION (D-074)

Status: **frozen before any Phase-2 run** (written 2026-12-19, code at git `91729ca`). At writing
time the global trial count is `N_raw = 100` (`uv run trdl trials status`): 85 pre-search tooling
and example runs (D-072) and 15 Phase-1 screens. No rule in this document has been run. The only
commands used were `trdl rule check`, `trdl rule hash`, `trdl ensemble check`, `trdl trials
status`, the library calls behind them (§8), and one metadata query of
`data/parquet/identity/securities.parquet` (ticker, type, first/last bar; no prices or returns) to
confirm that the ETFs named below exist as one sid for the whole period.

Authoritative inputs: docs/DECISIONS.md (esp. D-023, D-063, D-065,
D-066, D-069, D-070, D-072, **D-074**), specs/STRATEGY_SEARCH.md (Phase 1; its §0 cost table, §1
conventions, §4.2 funnel and §5 kill rules are reused here unless changed below),
reports/strategy_search/screen_log.md (the Phase-1 null result), specs/M7-spec.md (language).

**Rules of this document** (same as Phase 1 §"Rules", plus D-074):
1. Nothing in §2–§6 may change after the first Phase-2 run. A change to any rule text, param
   default, grid, universe, exit, size, ensemble member or weight is a *new hypothesis*. It goes in
   §9 "Amendments" (dated, reason written before running) and costs trials.
2. The rule files in `rules/search2/` are canonical. Before each screen, `trdl rule hash`
   (or `ensemble hash`) must reproduce the hash recorded in §8. Otherwise the file is wrong.
3. Results never feed back into §1–§7. The final report cites this file and lists every trial.

---

## 0. What Phase 1 is allowed to teach us (D-074 b)

**Phase 1 result** (reported, not re-analysed): 0 of 15 screened candidates passed S1–S6. Phase 1
is closed as pre-registered. H08, H15 and H18 were not screened (budget); H17 was not testable.

**The one lesson we use is structural.** It is a statement about how the candidates were *built*,
which was visible in the pre-registration before any run:
- Phase 1 was **long-only** (gap G2 was open). So every stock-selection candidate carried market
  beta of roughly 0.4–1.2. A long-only book's Sharpe is mostly the market's, and its alpha t-stat
  (S3) is diluted by beta noise.
- Many candidates were **high-turnover**: event holds of 20–60 days, weekly rebalancing, and
  near-complete monthly turnover. Our conservative costs are 5–40 bps per side plus a $1
  commission minimum. At these turnovers costs are of the same order as a halved published
  premium (Phase 1 §0, McLean & Pontiff 2016).

So the Phase-2 design rules are:
- (i) market-neutral by construction (dollar-neutral long/short and/or a SPY beta hedge), or
  low time-in-market;
- (ii) low turnover (monthly rebalancing, rank buffers, liquid T1/T2 names, or T1 ETFs);
- (iii) diversification across themes, through pre-declared composites and ensembles.

**What we explicitly do NOT do.** Phase-1 results are not used to pick members, params or filters.
- **No "keep the positive ones".** No Phase-1 rule is re-run individually with a hedge or a short
  leg added, because choosing which ones to hedge would be result-driven. In particular, H19 (the
  only Phase-1 S2 pass) gets **no** hedged Phase-2 twin.
- **Phase-1 rules enter Phase 2 only through ensemble ENS_A.** ENS_A holds *all* Phase-1 long-only
  stock-selection candidates, screened or not, with no selection.
- **The factor themes in §2A are fixed by the standard academic factor models, not by Phase-1
  outcomes.** They are the Fama-French (2015) five-factor model without size, plus Carhart (1997)
  momentum, plus the low-risk factor of Frazzini & Pedersen (2014) and Ang et al. (2006). This set
  includes themes whose Phase-1 long-only tilts did poorly (momentum, low volatility, investment).
  It excludes Phase-1 themes outside those models, whatever their result: accruals, the 52-week
  high, seasonality, the volume premium, insider clusters, and PEAD/SUE.
- **Params are set from mechanism, costs and the literature (§1), never from Phase-1 numbers.**
  Only one default per rule was run in Phase 1, so no Phase-1 grid information exists anyway.
- **Three Phase-2 rules are conceptually related to dead Phase-1 hypotheses:** P11 ~ H10, P12 ~
  H11, P13 ~ H13. Each is included because the Phase-1 pre-registration itself recorded, *before
  any run*, an execution or construction mismatch with the literature: H10 "fills at the next open,
  not at the close the literature uses (gap G6)"; H13 "pure overnight trade BLOCKED (G6)", and
  long-only; H11 long-only with a next-open fill. They are new hypotheses with new hashes and their
  own trials. H10, H11 and H13 stay dead, and the final report shows each pair side by side. No
  other Phase-1 rule has a Phase-2 relative.

---

## 1. Common conventions (all Phase-2 rules unless stated)

| item | choice | ex-ante reason |
|---|---|---|
| Book | $100k (D-019g), default costs and borrow (M1 §7, M2 §9.4), default engine config | Same economics as Phase 1. Ensembles: see §3 (E0) |
| Stock universe | `price > 10`, `median_dollar_volume(20) > 25M` (= cost tiers T1/T2: 5–10 bps per side; borrow 0.5–1 %/yr), market cap `close * shares_outstanding(adjusted=true) > 2B` | Shortable and cheap to trade. Avoids microcaps, where most anomalies live but cannot be traded (Hou, Xue & Zhang 2020; Novy-Marx & Velikov 2016). `price > 10` keeps the short leg well above the engine's $5 short minimum |
| Financials | Fundamental-ratio rules exclude SIC 6000–6999 (`sic2 < 60 or sic2 > 67`) | Book, gross profit and asset growth are not comparable for banks and insurers (Fama & French 1992; Novy-Marx 2013). Price-only rules (P04, P05, P13) keep them |
| Industry | Signals are standardised **within 2-digit SIC**: `xs_zscore(x, by=sic2)`. Point-in-time SIC only (default `sic_hindsight: no`); null SIC ⇒ null score ⇒ not a candidate | Industry-relative characteristics predict better and remove industry bets (Asness, Porter & Stevens 2000; Cohen & Polk 1998; Moskowitz & Grinblatt 1999). Within-group z-scores are bounded by about √(m−1) for a group of m names, which acts as a natural winsorisation. Groups with m < 3 give null |
| Skewed ratios | `log()` of B/M, asset growth, 12-1 gross return and volatility before z-scoring | Standard in cross-sectional regressions (Fama & French 1992; Fama & French 2008). Tames outliers; we have no winsorise function |
| Legs | `direction: long_short`, top `n` long / bottom `n` short, `equal weight` per leg (1/n of equity each), max_gross 200 % (P-M7-3; the Reg-T initial-margin limit) | Dollar-neutral factor portfolios, as the literature measures them (G2) |
| Breadth | `n = 40` per leg, grid 30..50 | $100k / 40 = $2.5k per name. The $1 commission minimum is then about 4 bps per side at any share price. That is the most names before commission dominates, and enough to diversify idiosyncratic risk |
| Turnover buffer | `hold_rank: 80`, `hold_rank_short: 80` (fixed) | Buy/hold banding is the single most effective cost mitigation for anomaly portfolios (Novy-Marx & Velikov 2016). Buffer = 2n at the default |
| Sector cap | `max_per_sector: 6` per leg (sic2, fixed) | No industry above 15 % of a leg at n = 40 |
| Beta hedge | `hedge: SPY` (ratio beta(252), band 2 %, defaults; G3) | Removes the residual beta left by dollar-neutral legs. Low-risk legs in particular have unequal betas (BAB, Frazzini & Pedersen 2014) |
| Rebalance | monthly (P-7: first session of the month, fill at the next open unless `execution:` says otherwise) | Lowest turnover consistent with monthly-updated fundamentals and 12-1 momentum |
| Stop | 30 % per position, fixed, never swept | Crash protection only; `exit` needs a key (E307). Same convention as Phase 1 |
| Vol targeting | `vol_target` is on **unit-gross** returns (M7 §6.2), capped at `max_gross` / base gross = 1. **It can only de-lever** | Reg-T caps gross at 200 %. Targets are set at about the literature's long-run vol per unit of gross, so the scale varies over time instead of sitting at the cap |

**Expected cost drag (assumption arithmetic, not a measurement).** All-in about 10–15 bps per
side: tier 5–10, commission about 4, impact ≤ 10. Borrow on the short leg is 0.5–1 %/yr.
- Value, profitability and investment books turn over roughly 100–150 % one-way per leg per
  year. That is a drag of about 0.5–0.9 %/yr plus about 0.75 %/yr borrow.
- Momentum turns over roughly 300–500 %, for about 1.5–3 %/yr plus borrow.
- ETF rules cost about 5 bps per side plus commission.

Halved gross premia (Phase 1 §0) for sector-neutral US large/mid-cap long/short factors are about
1–4 %/yr at 6–12 % vol. **Single-factor net Sharpe priors are therefore about 0.0–0.4.**

---

## 2. Candidates

Same format as Phase 1. Each has one default and a stability grid of ≤ 3 params and ≤ 9 points.
The full rule texts are in §7. Hashes are in §8.

### 2A. Sector-neutral, beta-hedged long/short factor books (stock selection)

**P01 — Value (HML-style), industry-relative B/M.**
- Signal: `xs_zscore(log(BE/ME), by=sic2)`, BE > 0, financials excluded.
- Mechanism: distress/duration risk premium and over-extrapolation of growth. The counterparty is
  growth-chasing investors.
- Evidence: Fama & French (1992, 1993); Lakonishok, Shleifer & Vishny (1994); Asness, Moskowitz &
  Pedersen (2013, JF, "everywhere").
- Against: the 2017–2020 drawdown (Israel, Laursen & Richardson 2021); book equity misses
  intangibles.
- Prior net Sharpe: −0.3 to 0.4. Turnover low. Grid: n (3).

**P02 — Gross profitability (RMW-style), industry-relative GP/A.**
- Signal: `xs_zscore(gross_profit_full / total_assets, by=sic2)`. Uses the M7 G11 concept
  (GrossProfit, or revenue − COGS from the same filing), which gives wider coverage than
  Phase 1's tag-only field.
- Mechanism: q-theory cost of capital, or under-pricing of persistent quality.
- Evidence: Novy-Marx (2013, JFE); Fama & French (2015); Ball, Gerakos, Linnainmaa & Nikolaev
  (2015); robust in Jensen, Kelly & Pedersen (2023).
- Prior: 0.0–0.5. Turnover low. Grid: n (3).

**P03 — Investment (CMA-style): low minus high asset growth, industry-relative.**
- Signal: `−xs_zscore(log(TA_t / TA_{t−1y}), by=sic2)`.
- Mechanism: q-theory (low investment ⇔ high cost of capital), plus empire building.
- Evidence: Cooper, Gulen & Schill (2008, JF); Hou, Xue & Zhang (2015, RFS); Fama & French (2015).
- Against: the factor was weak in the 2010s.
- Prior: −0.2 to 0.4. Turnover low. Grid: n (3).

**P04 — Residual, industry-relative momentum.**
- Signal: `xs_zscore(log 12-1 gross return − beta(252) · log 12-1 SPY gross return, by=sic2)`.
- Mechanism: under-reaction and slow information diffusion. Removing the market component (and
  the industry component, through `by=sic2`) strips the time-varying beta that causes momentum
  crashes.
- Evidence: Jegadeesh & Titman (1993, 2001); Grundy & Martin (2001, RFS: factor-adjusted
  momentum); Blitz, Huij & Martens (2011, JEF: residual momentum, about half the volatility and
  fewer crashes); Daniel & Moskowitz (2016, JFE: crashes).
- Deviation, declared: Blitz et al. use FF3 residuals scaled by residual volatility. We use a CAPM
  adjustment with no scaling, because a residual-stdev term doubles warmup to 504 bars (§6, L4).
- Prior: 0.0–0.5. Turnover about 3–5×/yr per leg. Grid: n (3).

**P05 — Low volatility, beta-hedged (BAB-style).**
- Signal: `−xs_zscore(log volatility(252), by=sic2)`.
- Mechanism: leverage constraints and benchmarking push investors into high-risk stocks; lottery
  preferences add to this. The SPY hedge turns the dollar-neutral low-minus-high-vol book (net
  beta < 0) into a beta-neutral one, as BAB does by levering the low-beta leg.
- Evidence: Ang, Hodrick, Xing & Zhang (2006, JF); Blitz & van Vliet (2007); Baker, Bradley &
  Wurgler (2011); Frazzini & Pedersen (2014, JFE).
- Against: Novy-Marx & Velikov (2022, JFE), which is why we use liquid names only.
- Prior: −0.2 to 0.4 (rate shock in 2022). Turnover low. Grid: n (3).

**P06 — Integrated four-factor composite (value + profitability + momentum + low-vol).**
- Score: `z_value + z_prof + z_mom − z_vol`. Each term is an industry-relative z-score with
  **equal weights, pre-declared**, using the textbook definitions:
  - value: B/M (Fama & French 1992);
  - profitability: GP/A (Novy-Marx 2013);
  - momentum: plain 12-1 (Jegadeesh & Titman 1993; Carhart 1997);
  - low-vol: volatility(252) (Ang et al. 2006).
- No weight is estimated, so nothing is fitted.
- Mechanism: the themes are weakly or negatively correlated, value with momentum strongly so
  (Asness, Moskowitz & Pedersen 2013). Integrating them at the security level gives a higher
  Sharpe and **lower turnover** than holding separate sleeves, because offsetting signals net out
  before trading (Fitzgibbons, Friedman, Pomorski & Serban 2017, JPM; Asness, Frazzini & Pedersen
  2019 QMJ for rank-then-z composites). That is the cost-robustness argument of §0.
- Prior: 0.2–0.8. This is the single most likely Phase-2 passer by prior. Grid: n (3).

**P07 — P06 with portfolio vol targeting (`vol_target: 3% using 63`).**
- 3 % per unit of gross is about 6 % book vol at 200 % gross. That is roughly the long-run vol of
  a diversified multi-factor long/short book.
- Mechanism: factor volatility is persistent, but expected factor returns do not rise
  proportionally with it. Scaling exposure inversely to recent vol therefore raises the Sharpe.
- Evidence: Moreira & Muir (2017, JF); Harvey et al. (2018, JPM).
- Against: Cederburg, O'Doherty, Wang & Yan (2020, JFE) find no reliable out-of-sample gain for
  many factors. We expect little difference from P06.
- Grid: n (3).

**P08 — P04 with vol targeting (`vol_target: 5% using 126`).**
- 5 % per unit of gross ≈ 10 % book vol, and 126 sessions ≈ 6 months, as in Barroso &
  Santa-Clara (2015, JFE).
- Mechanism: momentum's vol is predictable and its crashes cluster in high-vol states. Vol
  management is the best-documented use of the overlay (Barroso & Santa-Clara 2015; Daniel &
  Moskowitz 2016).
- Prior: 0.1–0.6. Grid: n (3).

### 2B. Low-cost ETF books (T1 instruments: about 5 bps per side, 0.5 % borrow)

**P09 — Sector ETF momentum, long/short, beta-hedged.**
- Instruments: the 10 Select Sector SPDRs that exist over the whole sample: XLB, XLE, XLF, XLI,
  XLK, XLP, XLRE, XLU, XLV, XLY. XLC is excluded because it starts on 2018-06-19.
- Rule: long the top k by `return(lb)`, short the bottom k, monthly, SPY hedge.
- Mechanism: industry momentum, i.e. slow diffusion of industry news. It drives much of
  stock-level momentum and, unlike stock momentum, is strongest without skipping a month.
- Evidence: Moskowitz & Grinblatt (1999, JF; the headline is 6-month formation, hence default
  lb = 126); Hong, Torous & Valkanov (2007, JFE).
- Failure modes: only 10 instruments, highly correlated; the effective sample is small. S1 risk:
  entries ≈ 100–150 in dev.
- Prior: −0.2 to 0.5. Grid: k ∈ {2,3,4} × lb ∈ {126, 252} (6).

**P10 — Cross-asset momentum, long/short, inverse-vol weighted, vol-targeted.**
- Instruments: 10 asset-class ETFs: SPY, IWM, EFA, EEM, VNQ, TLT, IEF, LQD, HYG, GLD. GLD is type
  ETV. DBC was excluded because its sid changes type on 2018-06-01 (identity break).
- Rule: long the top 3 / short the bottom 3 by 12-1 return; `weight by 1/volatility(63)` within
  each leg; `vol_target: 5% using 63`.
- Mechanism: under-reaction and slow-moving capital across asset classes. Inverse-vol weights
  stop the equity ETFs from dominating the risk.
- Evidence: Asness, Moskowitz & Pedersen (2013, JF: asset-class momentum); Moskowitz, Ooi &
  Pedersen (2012, JFE) and Hurst, Ooi & Pedersen (2017) for the time-series variant.
- Against: the 2012–2018 trend drought.
- Deviation, declared: true per-asset time-series momentum cannot be expressed because leg
  budgets are normalised per leg (§6, L3). The cross-sectional version is the expressible
  standard.
- Prior: 0.0–0.6. Low beta. Grid: k (3).

**P11 — Turn-of-the-month with close execution (`execution: next_close`).**
- Instruments: SPY, QQQ, IWM, DIA, the Phase-1 H10 list, fixed there before any run.
- Rule: the signal is `days_to_month_end == 2`, so the fill is at the close of the second-to-last
  weekday. The exit signal is at `session_of_month >= k`; with k = 2 the fill is at the close of
  session 3. That holds exactly the Lakonishok & Smidt (1988) window [−1, +3] close-to-close.
- Mechanism: month-end and start-of-month cash flows (pay-days, pension and 401k contributions,
  fund rebalancing).
- Evidence: Ariel (1987); Lakonishok & Smidt (1988); McConnell & Xu (2008, FAJ: out of sample,
  30+ countries).
- Why it is here: Phase-1 §2 H10 recorded the open-vs-close mismatch *before any run*.
- Market neutrality: not applicable. This is a timing effect with about 25 % time-in-market, so
  beta ≈ 0.2. A hedge would cancel it.
- Failure modes: `days_to_month_end` ignores holidays (off by one session in a few months); the
  effect may have weakened.
- Prior: 0.0–0.6. Grid: k ∈ {1,2,3} (3).

### 2C. Execution-timing / overnight / event (hedged)

**P12 — Earnings-announcement premium, close execution, beta-hedged.**
- Rule: buy liquid names (median $ volume > 50M) whose last 8-K item 2.02 was lo..lo+3 sessions
  ago. Fills at the next close, so the position is in before the expected announcement. A quarter
  is about 63 sessions, so a default lo = 58 fills 1–4 sessions before the anniversary. lo is
  derived from that calendar arithmetic, not from H11 (whose default 56 and 5-session window were
  never varied).
- Exit: the 8-K 2.02 becomes available (signal at the close of its `available_session`, fill at
  the next close, so the reaction day is held), or max_hold 12d. SPY hedge on.
- Mechanism: announcement risk is priced (Savor & Wilson 2016, JF), plus attention-driven buying
  (Frazzini & Lamont 2007; Barber, De George, Lehavy & Trueman 2013, JFE).
- Failure modes: high turnover (about 4 round trips per name per year); date-prediction misses
  (Q4/10-K timing).
- Prior: −0.3 to 0.4. The most cost-exposed Phase-2 rule, kept because the mechanism is a priced
  risk, not a mispricing. Grid: lo (3).

**P13 — Overnight-return clientele ("tug of war"), long/short, sector-neutral, hedged, close execution.**
- Signal: `xs_zscore(sma(gap, 252), by=sic2)`. Long high, short low past overnight returns;
  monthly; `execution: next_close`.
- Mechanism: overnight and intraday clienteles differ persistently, and past overnight returns
  predict future overnight returns (Lou, Polk & Skouras 2019, JFE; Cliff, Cooper & Gulen 2008).
  The close execution means each holding period starts with an overnight interval. At a monthly
  hold this is immaterial, and we say so; it is declared, not tuned.
- Failure mode: close-to-close holding nets the intraday reversal against the overnight
  continuation (as Phase 1 §2 noted).
- Prior: −0.2 to 0.3. Grid: n (3).

**P14 — Pure overnight hold (buy SPY at the close, sell at the next open). DECLARED, NOT RUN, 0 trials.**
- The literature says most of the US equity premium accrues overnight (Cliff et al. 2008; Kelly &
  Clark 2011). An equity premium of about 6 %/yr is about 2.5 bps a night.
- Our cost is ≥ 5 bps per side plus commission, i.e. ≥ 10 bps per night. Net ≈ −7.5 bps a night ≈
  −17 %/yr. **The rule is cost-infeasible before any data is seen.**
- It is expressible (`execution: next_close`, `exit_execution: next_open`, `max_hold: 0d`). No
  file is written, so that it cannot be run by accident.

---

## 3. Ensembles (G7; each one = one trial; members `run_kind=component`)

Weights are never optimised (P-M7-7). **Sleeve capital:** each ensemble runs with **E0 = (number
of members) × $100k**, so every sleeve starts with the same $100k book its rule assumes. At $100k
total, the 16-sleeve ENS_A would give $6.25k sleeves, where the $1 commission minimum would cost
about 60 bps per side for a 40-name sleeve. That artefact is a sizing error, not a finding. E0
enters the strategy hash through `initial_cash`. **E0 is not settable from the CLI today (§6,
L1); ensembles are deferred until it is, and are never run at $100k.**

| id | members | weights | why these members (no Phase-1 performance used) |
|---|---|---|---|
| **ENS_A** | **All 16 Phase-1 long-only stock-selection candidates** at their pre-registered defaults: H01, H02, H03, H04, H05, H06, H07, H08, H09, H11, H12, H13, H14, H16, H18, H19 (D-071 amended texts where they exist). Excluded by *category*, not result: H10 (ETF timing, not stock selection), H15 (short), H17 (untestable) | equal, monthly sleeve rebalance | D-074 (b): "all Phase-1 candidates of a pre-declared category". H08 and H18 (never screened) are included. Expectation: long-only ⇒ beta ≈ 0.8 ⇒ **S3 likely fails**. We run it because whether diversification rescues Phase 1 should be measured, not assumed |
| **ENS_F** | P01–P05 (the five single-factor long/short books) | `inverse_vol using 63`, monthly | "Mix" counterpart of the integrated P06 (Fitzgibbons et al. 2017: mix vs integrate). Inverse-vol from past sleeve returns only (M7 §7a.3) |
| **ENS_X** | P09, P10, P11 (all low-cost ETF rules) | `inverse_vol using 63`, monthly | Category = T1-ETF rules. Inverse-vol because their time-in-market and gross differ by design (25 % vs 200 %) |
| **ENS_ALL** | One sleeve per independent Phase-2 idea: P06, P09, P10, P11, P12, P13 | `inverse_vol using 63`, monthly | P06 represents the stock factors (integration beats mixing ex ante, §2A). The vol-targeted twins P07/P08 and the singles P01–P05 are excluded as duplicates of the same idea, a rule stated before any run |

Rules for all ensembles (D-070, M7 §7a):
- C7 = ≥ 3 of 5 positive OOS yearly folds 2020–2024; C8 = no member fragile in its own sweep.
- Random baselines are built from the union of the members' trades.
- Holdout binds to the ensemble hash.
- An ensemble is screened even if none of its members passes alone. **That is the point of an
  ensemble, and not a selection.**

---

## 4. Funnel, thresholds, order and budget

### 4.1 Stage 0 — data gates (free, no returns computed; failure ⇒ deferred, never modified)
- G0-1: `rule hash` / `ensemble hash` = §8. `strategy_hash` (compile-dependent) is recorded in the
  screen log before the first run.
- G0-2: all prerequisites in §4.5 are met at a clean, committed SHA.
- G0-3 (P01–P08, P13): rebalances with ≥ 2n non-null scores per leg in ≥ 90 % of dev months.
- G0-4 (P01–P08, P13): point-in-time `sic2` is non-null for ≥ 80 % of universe dollar volume.
- G0-5 (P02, P06, P07): non-null `gross_profit_full / total_assets` for ≥ 60 % of non-financial
  universe dollar volume.
- G0-6 (P09–P11): each ticker resolves to one sid with bars on ≥ 99 % of dev sessions.
- G0-7 (P12): ≥ 40 qualifying 8-K 2.02 windows per year.
- G0-8 (P11): hand-check the entry/exit sessions of 12 month-ends, including holiday months.

### 4.2 Stage 1 — screen (1 trial each, default params, development period only)
**Unchanged S1–S6 from Phase 1 §4.2:**
- S1 ≥ 60 round trips (rebalance rules: entries; both legs count).
- S2 net Sharpe(dev) ≥ 0.5.
- S3 NW alpha vs SPY t ≥ 1.5.
- S4 Sharpe > 0 at 2× costs (borrow and hedge costs doubled too).
- S5 `random_select` percentile ≥ 90 % (two-sided draws for long/short).
- S6 no calendar year > 60 % of net P&L (calendar-year book P&L from the equity curve, hedge and transfer costs included; D-079).
- Screen Sharpe > 2.5 ⇒ leak protocol.

Note: for a market-neutral book, S3 over about 5 effective dev years needs a Sharpe of about
0.6–0.7, so S3 rather than S2 will usually be the binding screen. S1 for ensembles counts the
union of member entries.

### 4.3 Order (declared now; all screens are run regardless of earlier outcomes)
1. P06, P07, P10, P04, P08, P02, P01, P05, P03, P09, P11, P12, P13.
2. Then ENS_ALL, ENS_F, ENS_X, ENS_A.

The order is by prior (P × D × C as in Phase 1), with the integrated composite first. Because
every screen is run and every verdict is re-judged at the final N, the order affects nothing but
the cap.

### 4.4 Stages 2–4
These are as in Phase 1 §4.2.
- Full eval (`eval full` on R = dev+val, ≈ grid-size trials, ensembles ≈ 2) for at most **6** screen
  passers, chosen in this priority: ensembles (ENS_ALL, ENS_F, ENS_X, ENS_A), then candidates in
  the §4.3 order.
- C13 minute check (D-059). Close-execution legs fill at the day close in minute mode, so C13
  bites only on open legs.
- Freeze, then one holdout run per hash with the Phase-1 holdout criteria.
- **Every verdict is re-judged at the final global N.**

### 4.5 Prerequisites before the first Phase-2 run (D-074 + this document)
1. `trdl eval screen` implements S1–S6 exactly (D-074; screen_log N3).
2. Delisting-classifier fix for known takeovers (D-074; screen_log N1).
3. M7 complete and reviewed:
   - the compile guard for `long_short` is lifted (still refused at `91729ca`);
   - `vol_target` and `hedge` are implemented;
   - two-sided, hedged and next-close baselines exist;
   - the end-to-end review is done.
4. `vol_target` × `hedge` interaction is specified: whether the hedge's notional enters `G` in the
   unit-gross vol series. **P07 and P08 use both.** If the specification changes any rule text,
   that is a §9 amendment.
5. Tooling gaps L1 and L2 (§6) are fixed for the ensembles.

### 4.6 Trial budget (hard cap: N_raw ≤ 200, D-074 a)

| item | trials |
|---|---|
| already counted (85 tooling + 15 Phase-1 screens) | 100 |
| Phase-2 screens: 13 candidates + 4 ensembles | 17 |
| full evals, ≤ 6 (max grid 6; ensembles ≈ 2) | ≤ 36 |
| amendments reserve (≤ 5 new hypotheses, screens only unless they pass) | ≤ 5 |
| re-screens after a discovered data defect (Phase 1 §5 program rule 4; Phase-2 rules only, D-074 forbids re-screening Phase 1) | ≤ 10 |
| **worst case** | **≤ 168 (cap 200)** |

**Expected N at close: about 120–135.** The robust hurdle (D-063) is computed with the
M3 §4 formulas, T = 2,028, daily skew −0.5, kurtosis 8. V[SR] is at its 1/T floor today
(`trials status`: SR0 = 0.892 at N = 100).

| N (global) | SR0 ann. (V floor) | Sharpe on R needed for C3 (DSR ≥ 0.95): V floor / 2× / 4× |
|---|---|---|
| 100 (today) | 0.892 | 1.49 / 1.87 / 2.40 |
| 117 (all screens done) | 0.911 | 1.51 / 1.89 / 2.44 |
| 130 | 0.924 | 1.52 / 1.91 / 2.46 |
| 150 | 0.941 | 1.54 / 1.94 / 2.50 |
| **200 (cap)** | **0.975** | **1.57 / 1.98 / 2.57** |

Phase-2 trials are deliberately diverse: market-neutral books near 0, ETF timing, ensembles. That
is likely to widen the robust σ(SR), so the **realistic bar at N ≈ 200 is a net Sharpe on R of
about 1.6–2.0**, and C6 needs an alpha t ≥ 2.

---

## 5. Kill rules (Phase 1 §5 applies; additions)

1. Any S1–S6 failure ⇒ dead. A failed long/short rule is not re-run unhedged or long-only, and
   vice versa. P07/P08 are pre-registered twins, not rescues: each is screened regardless of its
   base rule's outcome, and each lives or dies on its own.
2. A Stage-0 failure ⇒ deferred. It is re-tested only if the *data* is fixed.
3. If an M7 change makes a rule unexpressible as written ⇒ the rule is deferred. A rewritten text
   is a §9 amendment with a mechanism written before running.
4. **Program.** N_raw reaches 200 ⇒ stop. All 17 screens done with zero passers ⇒ stop and report
   "Phase 2 null". Any further phase needs an explicit decision
   recorded in DECISIONS.
5. The final report states:
   - Phase-1 null, the cap extension and why (D-074 c);
   - N_raw, N_eff, and tooling vs research trials;
   - every Phase-2 fate, including P14 (0 trials) and any deferral;
   - each related pair (H10/P11, H11/P12, H13/P13) side by side;
   - whether the "≥ 5 good strategies" goal was met.

---

## 5a. Honest prior: expected number of passers

These are per-candidate screen-pass probabilities, from the literature priors in §2 (all
pre-data). The candidates are positively correlated, so the sum overstates independent chances.

| | P(pass S1–S6) |
|---|---|
| P06 composite | 0.20 |
| P07 composite vol-target | 0.20 (≈ same event as P06) |
| P02, P04, P01, P10, P11 | 0.10–0.12 each |
| P08, P05, P03, P09, P12, P13 | 0.07–0.10 each |
| ENS_ALL | 0.20 |
| ENS_F | 0.15 |
| ENS_X | 0.12 |
| ENS_A | 0.05 (beta-diluted S3) |

- **Expected screen passers ≈ 2. P(zero screen passers) ≈ 30 %.**
- Given a screen pass, P(full-eval PROMISING at the final N, C3 at about 1.6–2.0 and C6 t ≥ 2)
  ≈ 10–15 %. Single long/short factors at our costs are not expected to reach a Sharpe of 1.6 on
  2017–2024.
- **Expected final passers ≈ 0.2–0.3; P(≥ 1 PROMISING) ≈ 20 %; P(≥ 5) ≈ 0.** The most likely
  single passer, if any, is ENS_ALL or P06/P07.
- **The goal of "≥ 5 good strategies" will almost certainly not be met. We will say so rather than
  lower the bar.**

---

## 6. Language and tooling gaps found while writing this (none changes a rule above)

| id | gap | effect | proposal |
|---|---|---|---|
| L1 | No way to set `initial_cash` (E0) for `ensemble screen/eval/run` from the CLI or ensemble file | ENS_* would run at $100k total, and commission minimums would dominate small sleeves | `trdl ensemble … --initial-cash` or an ensemble key `capital: per_member 100k` (enters the strategy hash). **Blocks all 4 ensembles** |
| L2 | `trdl ensemble check/hash` crash with a Python traceback (uncaught `CompileError`) when a member's compile is refused (`hedge` etc.) | Cannot print the hash of ENS_F/X/ALL today. §8 hashes come from `parse_ensemble` + `ensemble_hash` with the full `_load_member` validation (hash, params, on-grid) and only the final compile stubbed | Catch `CompileError` and report it as a diagnostic. Print `ensemble_hash` (compile-independent) even when `strategy_hash` cannot be computed |
| L3 | Per-leg budget normalisation (M7 §3.2/§5.2) cannot express per-asset fixed-risk time-series momentum (long if r > 0, short if r < 0, each asset with its own risk budget regardless of leg count) | P10 uses cross-sectional momentum instead | `size: fixed_risk` per position independent of leg counts, or `net_target: free` |
| L4 | No residual-volatility series without doubling warmup; no winsorise | P04 omits Blitz et al.'s residual-vol scaling; `log` + within-group z replaces winsorising | `winsor(x, p)` (xs) and an `resid_vol(n)` indicator with warmup n |
| L5 | `days_to_month_end` ignores holidays (known, M2) | P11 can be one session off in some months | A data-calendar version `sessions_to_month_end` |
| L6 | Rule/ensemble `strategy_hash` for rules using `long_short` (at `91729ca`), `hedge` or `vol_target` cannot be printed until compile accepts them | §8 records `rule_body_hash` (the pre-registration identity, as in Phase 1). `strategy_hash` is recorded at G0-1 | — |

---

## 7. Rule texts (canonical; copies of `rules/search2/*.trdl`)

P01 — `rules/search2/P01.trdl`
```
name: p01_value_ls
direction: long_short
params:
  n = 40 range 30..50 step 10
universe: price > 10 and median_dollar_volume(20) > 25M and close * shares_outstanding(adjusted=true) > 2B and (sic2 < 60 or sic2 > 67)
entry:
  when: balance("book_equity") > 0
  rank: xs_zscore(log(balance("book_equity") / (close * shares_outstanding(adjusted=true))), by=sic2) desc top n
entry_short:
  when: balance("book_equity") > 0
  rank: xs_zscore(log(balance("book_equity") / (close * shares_outstanding(adjusted=true))), by=sic2) asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  max_short_positions: n
  rebalance: monthly
  hold_rank: 80
  hold_rank_short: 80
  max_per_sector: 6
  hedge: SPY
```

P02 — `rules/search2/P02.trdl`
```
name: p02_profitability_ls
direction: long_short
params:
  n = 40 range 30..50 step 10
universe: price > 10 and median_dollar_volume(20) > 25M and close * shares_outstanding(adjusted=true) > 2B and (sic2 < 60 or sic2 > 67)
entry:
  when: balance("total_assets") > 0
  rank: xs_zscore(fundamental("gross_profit_full") / balance("total_assets"), by=sic2) desc top n
entry_short:
  when: balance("total_assets") > 0
  rank: xs_zscore(fundamental("gross_profit_full") / balance("total_assets"), by=sic2) asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  max_short_positions: n
  rebalance: monthly
  hold_rank: 80
  hold_rank_short: 80
  max_per_sector: 6
  hedge: SPY
```

P03 — `rules/search2/P03.trdl`
```
name: p03_investment_ls
direction: long_short
params:
  n = 40 range 30..50 step 10
universe: price > 10 and median_dollar_volume(20) > 25M and close * shares_outstanding(adjusted=true) > 2B and (sic2 < 60 or sic2 > 67)
entry:
  when: balance("total_assets") > 0 and balance("total_assets", years_ago=1) > 0
  rank: -xs_zscore(log(balance("total_assets") / balance("total_assets", years_ago=1)), by=sic2) desc top n
entry_short:
  when: balance("total_assets") > 0 and balance("total_assets", years_ago=1) > 0
  rank: -xs_zscore(log(balance("total_assets") / balance("total_assets", years_ago=1)), by=sic2) asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  max_short_positions: n
  rebalance: monthly
  hold_rank: 80
  hold_rank_short: 80
  max_per_sector: 6
  hedge: SPY
```

P04 — `rules/search2/P04.trdl`
```
name: p04_resid_mom_ls
direction: long_short
params:
  n = 40 range 30..50 step 10
universe: price > 10 and median_dollar_volume(20) > 25M and close * shares_outstanding(adjusted=true) > 2B
entry:
  when: true
  rank: xs_zscore(log((1 + return(252)) / (1 + return(21))) - beta(252) * log((1 + market_return(252)) / (1 + market_return(21))), by=sic2) desc top n
entry_short:
  when: true
  rank: xs_zscore(log((1 + return(252)) / (1 + return(21))) - beta(252) * log((1 + market_return(252)) / (1 + market_return(21))), by=sic2) asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  max_short_positions: n
  rebalance: monthly
  hold_rank: 80
  hold_rank_short: 80
  max_per_sector: 6
  hedge: SPY
```

P05 — `rules/search2/P05.trdl`
```
name: p05_low_vol_ls
direction: long_short
params:
  n = 40 range 30..50 step 10
universe: price > 10 and median_dollar_volume(20) > 25M and close * shares_outstanding(adjusted=true) > 2B
entry:
  when: true
  rank: -xs_zscore(log(volatility(252)), by=sic2) desc top n
entry_short:
  when: true
  rank: -xs_zscore(log(volatility(252)), by=sic2) asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  max_short_positions: n
  rebalance: monthly
  hold_rank: 80
  hold_rank_short: 80
  max_per_sector: 6
  hedge: SPY
```

P06 — `rules/search2/P06.trdl`
```
name: p06_composite_ls
direction: long_short
params:
  n = 40 range 30..50 step 10
universe: price > 10 and median_dollar_volume(20) > 25M and close * shares_outstanding(adjusted=true) > 2B and (sic2 < 60 or sic2 > 67)
entry:
  when: balance("book_equity") > 0 and balance("total_assets") > 0
  rank: xs_zscore(log(balance("book_equity") / (close * shares_outstanding(adjusted=true))), by=sic2) + xs_zscore(fundamental("gross_profit_full") / balance("total_assets"), by=sic2) + xs_zscore(log((1 + return(252)) / (1 + return(21))), by=sic2) - xs_zscore(log(volatility(252)), by=sic2) desc top n
entry_short:
  when: balance("book_equity") > 0 and balance("total_assets") > 0
  rank: xs_zscore(log(balance("book_equity") / (close * shares_outstanding(adjusted=true))), by=sic2) + xs_zscore(fundamental("gross_profit_full") / balance("total_assets"), by=sic2) + xs_zscore(log((1 + return(252)) / (1 + return(21))), by=sic2) - xs_zscore(log(volatility(252)), by=sic2) asc top n
exit:
  stop: 30%
size: equal weight
portfolio:
  max_positions: n
  max_short_positions: n
  rebalance: monthly
  hold_rank: 80
  hold_rank_short: 80
  max_per_sector: 6
  hedge: SPY
```

P07 — `rules/search2/P07.trdl`: the P06 text with `name: p07_composite_ls_vt` and one extra
portfolio line `  vol_target: 3% using 63` after `hedge: SPY` (W110: implies `reweight: yes`).

P08 — `rules/search2/P08.trdl`: the P04 text with `name: p08_resid_mom_ls_vt` and one extra
portfolio line `  vol_target: 5% using 126` after `hedge: SPY` (W110).

P13 — `rules/search2/P13.trdl`: the P04/P05 layout (price-only universe) with
`name: p13_overnight_ls`, both ranks `xs_zscore(sma(gap, 252), by=sic2)` (desc for `entry`, asc
for `entry_short`), and one extra portfolio line `  execution: next_close` after `hedge: SPY`.

P09 — `rules/search2/P09.trdl`
```
name: p09_sector_etf_mom_ls
direction: long_short
params:
  k  = 3   range 2..4 step 1
  lb = 126 range 126..252 step 126
universe:
  types: ETF
  tickers: XLB, XLE, XLF, XLI, XLK, XLP, XLRE, XLU, XLV, XLY
  where: true
entry:
  when: true
  rank: return(lb) desc top k
entry_short:
  when: true
  rank: return(lb) asc top k
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: k
  rebalance: monthly
  hedge: SPY
```

P10 — `rules/search2/P10.trdl`
```
name: p10_cross_asset_mom_ls
direction: long_short
params:
  k = 3 range 2..4 step 1
universe:
  types: ETF, ETV
  tickers: SPY, IWM, EFA, EEM, VNQ, TLT, IEF, LQD, HYG, GLD
  where: true
entry:
  when: true
  rank: (1 + return(252)) / (1 + return(21)) desc top k
entry_short:
  when: true
  rank: (1 + return(252)) / (1 + return(21)) asc top k
exit:
  stop: 25%
size: weight by 1 / volatility(63)
portfolio:
  max_positions: k
  rebalance: monthly
  reweight: yes
  vol_target: 5% using 63
```

P11 — `rules/search2/P11.trdl` (W102 accepted: 4 slots, 4 ETFs)
```
name: p11_turn_of_month_close
params:
  k = 2 range 1..3 step 1
universe:
  types: ETF
  tickers: SPY, QQQ, IWM, DIA
  where: true
entry: days_to_month_end == 2
exit:
  when: session_of_month >= k and session_of_month < 15
  max_hold: 8d
size: 25% of equity
portfolio:
  max_positions: 4
  execution: next_close
```

P12 — `rules/search2/P12.trdl`
```
name: p12_ea_premium_close_hedged
params:
  lo = 58 range 56..60 step 2
universe: price > 10 and median_dollar_volume(20) > 50M
entry: days_since_filed("8-K", items=["2.02"], max=120) >= lo and days_since_filed("8-K", items=["2.02"], max=120) <= lo + 3
  rank by median_dollar_volume(20) desc
exit:
  when: filed("8-K", within=1d, items=["2.02"])
  max_hold: 12d
size: 5% of equity
portfolio:
  max_positions: 20
  execution: next_close
  hedge: SPY
```

Ensemble files: `rules/search2/ENS_A_phase1_longonly.trdl-ens`,
`ENS_F_factor_mix.trdl-ens`, `ENS_X_etf_lowcost.trdl-ens` and `ENS_ALL_phase2_ideas.trdl-ens`.
Each lists every member with its full `rule_body_hash` and every param at its pre-registered
default. ENS_A's member paths are `rules/search/Hxx.trdl`, whose hashes equal the Phase-1
(D-071-amended) table.

---

## 8. Hashes (recorded 2026-12-19 at `91729ca`)

Each rule was checked in the main checkout and in a clean detached worktree at `91729ca`; both
gave identical results.
- **Rules.** `trdl rule check`: 0 errors for all 13. Warnings: W110 on P07/P08 (vol_target
  implies reweight), W102 on P11.
- **Compile refusals.** `rule check`/`rule hash` print hashes for P10 and P11 only. For the rest,
  compile is refused as pending: `long_short` (guard at `91729ca`), `vol_target`,
  `hedge`, so the CLI prints no hash. Their `rule_body_hash` was computed with the same
  library calls (`check_source` ok, then `rule_body_hash(parse(text), text)`). That route
  reproduces the CLI output exactly for P10 and P11.
- **Ensembles.** `trdl ensemble check` prints `ok` for ENS_A. For ENS_F/X/ALL it crashes on the
  pending member compile (L2). Their `ensemble_hash` was computed with `parse_ensemble` +
  `ensemble_hash`, after the full `_load_member` validation (member hash match, every param
  listed, on-grid) with only the final compile stubbed. That route reproduces the CLI's ENS_A hash
  exactly.

| id | file | grid | warmup bars | rule_body_hash / ensemble_hash |
|---|---|---|---|---|
| P01 | P01.trdl | 3 | 19 | `4b7f885302dfb0e719ad8097c1ac164c579ee6e56c6197cd12c77d76527e261a` |
| P02 | P02.trdl | 3 | 19 | `ad1023325d4b12ac9e23d456d367c813ad380a6170afe97715534a4381c30f65` |
| P03 | P03.trdl | 3 | 19 | `e2581199a5e95e6f9ce0b9154a65f5775619018b1fc1042a86afcd3258bc50a2` |
| P04 | P04.trdl | 3 | 252 | `3f0e10bbec5d3ff06eb32a54f8c3ea2eba3e75d6f4d7d450de38c81b5dcfba43` |
| P05 | P05.trdl | 3 | 252 | `cb2d9f9a3528d0d5ec5efde5c1f6b1f0d9ac7b38d557ae10753cf330a5421b8e` |
| P06 | P06.trdl | 3 | 252 | `489dd076912cfc6e4c9430a1966610ee74f673386d6c51bf510553e6b83950bd` |
| P07 | P07.trdl | 3 | 252 | `6481b460ff31cc11b86855ba9e7a3d707103cebf360143cbe512afd4beb1dd13` |
| P08 | P08.trdl | 3 | 252 | `cf723491fd15feb7324ae92a8a39543b6c680c5f9d45fb1b97131ede1965329d` |
| P09 | P09.trdl | 6 | 252 | `30fe24db4394d0f324c078f16ca6f97e0144a4ceed2ad5f75b3ee61d2606dd9a` |
| P10 | P10.trdl | 3 | 252 | `a0b025b13e3c1c38dca5ccc1d47380ca4759e44475f1dcfdba8c3dea3cce78c8` (strategy_hash `2b87c582…5ad0ff` in the main tree) |
| P11 | P11.trdl | 3 | 0 | `f0309e6e59403f692c1293f6c35e4b2afe34878bb5a830bb52ed51df6dc992d2` (strategy_hash `29873ed1…5d2876`) |
| P12 | P12.trdl | 3 | 120 | `93124d0c15757b4f0d14e945d123220309d6b4b5ee2a28e848076cead9841929` |
| P13 | P13.trdl | 3 | 252 | `b0323586cacdb5d6636384853b6a642000045efd78842f23a3e1f4916196c13a` |
| ENS_A | ENS_A_phase1_longonly.trdl-ens | — | — | `bc0847050de7225b5986100a03fe052359484cf8323a22fbdf815e370894c07a` (16 members) |
| ENS_F | ENS_F_factor_mix.trdl-ens | — | — | `ddab2a2ea1e7381eb7111121e757e7912be7601a45bc765b69a47cf2ab8dd981` (5) |
| ENS_X | ENS_X_etf_lowcost.trdl-ens | — | — | `5ec15a85daf0612f7e36a34e932b99455a7ea54417db401a4f93997b7d84f253` (3) |
| ENS_ALL | ENS_ALL_phase2_ideas.trdl-ens | — | — | `f02074b94f81286b492d20a480a6cb944829f00edf9eb12a56247c8cd8170f9e` (6) |

Warmup notes:
- Rules with 252-bar windows give their first signals around 2017-12, so their effective dev
  window is about 5 years.
- P01–P03 read fundamentals only, but their price filters still need the 20-session ADV.
- `strategy_hash` values depend on compile and on E0 (for ensembles). They are recorded at G0-1.

---

## 9. Amendments (append-only; each dated, written BEFORE its runs)

(none)
