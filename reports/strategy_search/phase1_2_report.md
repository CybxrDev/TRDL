# Strategy search — final report (Phase 1 + Phase 2)

Written 2026-12-19. Sources of record: `specs/STRATEGY_SEARCH.md` + `reports/strategy_search/screen_log.md`
(Phase 1), `specs/STRATEGY_SEARCH_PHASE2.md` + `reports/strategy_search/phase2_log.md` (Phase 2),
`docs/DECISIONS.md` (D-065 … D-082). Every number below is copied from those files or from
`uv run trdl trials status`. When this report and a log disagree, the log wins.

## Verdict (plain English)

**We found zero strategies with a real edge. The goal was at least five.** We tested 32 strategy
ideas: 28 single rules and 4 combinations, all taken from published finance research. None of them
passed the first, cheap test that we wrote down before running anything. The best ones made a
little money in the 2017–2022 test window. On inspection, that money came from riding the stock
market, from one lucky stretch (one GameStop trade made 47 % of the best rule's profit), or from a
single good year. None showed skill that the market itself, chance, or trading costs could not
explain. We did not lower the bar to manufacture winners. The data we kept locked away for a final
check (2025 onward) was never touched, so it is still clean for future ideas. With the current tool
(daily signals only, US stocks and ETFs, honest costs), the textbook ideas do not work well enough
to trade. A next attempt should change what we can see, mainly intraday data (see the end of this
report). It should not keep re-testing the same kind of idea.

## 1. Method in brief

- **Pre-registration.** Before any run, each phase wrote down every candidate: rule text,
  mechanism, literature, prior, default params and `rule_body_hash`, plus the pass criteria, kill
  rules, run order and trial budget (Phase 1: STRATEGY_SEARCH.md, 19 hypotheses; Phase 2:
  STRATEGY_SEARCH_PHASE2.md, 14 candidates + 4 ensembles). Every rule file's hash was re-checked
  against the spec before its screen. Results never fed back into the spec. Phase 2 used only a
  structural lesson from Phase 1 (long-only = beta, turnover = costs) and did not "keep the
  positive ones" (D-074 b).
- **Funnel (D-065).** Stage 0 data gates (no returns computed). Stage 1 screen on the dev period
  only (2016-12-08 .. 2022-12-31). Stage 2 full eval C1–C13 on dev+val. Then a minute-fill check,
  then freeze → one holdout run. **Nothing got past stage 1**, so stages 2–4 never ran.
- **Stage-1 criteria (pre-registered, all six required):** S1 ≥ 60 round trips; S2 net Sharpe ≥
  0.5; S3 Newey-West alpha vs SPY t ≥ 1.5; S4 Sharpe > 0 at 2× costs; S5 random-entry
  (`random_select`) percentile ≥ 90 %; S6 no calendar year > 60 % of net P&L. A screen Sharpe
  above 2.5 would have triggered the leak protocol; none came close.
- **Costs:** tiered half-spread + slippage + $0.005/sh commission ($1 min) + borrow on shorts,
  fills at the next open (or the next close where the rule says so). The costs are conservative
  assumptions, not measured spreads (D-008, D-019h).
- **Code hygiene:** every screen ran from a clean, detached git worktree (Phase 1 `dab883f`;
  Phase 2 `3f9d40a`, then `be20899` from screen 6 per A-2), so every run row carries
  `code_dirty=false`.
- **Phase-2 amendments (§9, both runtime-only, dated before the runs they affect):** A-1 cut the
  random seeds from 200 to 50 per kind after P08 (S5 allows K ≥ 50). A-2 = D-081 `--fail-fast`:
  if S1–S4/S6 already fail, the random baselines are skipped and S5 is "not run". That can only
  turn a FAIL into a FAIL.
- **Holdout (2025-01-01 → latest): untouched.** No freeze, unlock or holdout run was made in
  either phase. The lock is enforced in code (D-022, D-069).

### Trial accounting (D-023, D-063, D-072)

| | N_raw (global) | robust SR0 hurdle (annualised) |
|---|---|---|
| before the search (example rules, mostly tooling smoke runs) | 85 | 0.872 |
| after Phase 1 (+15 screens; Phase-1 cap 100) | 100 | 0.892 |
| after Phase 2 (+17 screens; Phase-2 cap 200, D-074) | **117** | **0.911** |

`trdl trials status` (2026-12-19): N_raw 117, N_eff 2.99, robust SR0 0.911 annualised (V[SR] at
its 1/T floor). Of the 117 trials, 85 are pre-search runs on example rules (sma_dip 67,
rsi2_meanrev 14, momentum_12_1, gap_down_reversal, short_overextended, event_8k_stub 1 each),
mostly tooling smoke tests that stay counted (D-072). The other 32 are research screens. (The
Phase-1 log's outcome line says "65 of the 100" were tooling; the run log shows 85 pre-search
rows, and the run log is the source of record.) The cap of 200 was not approached.

## 2. Every result

Sharpe = net annualised Sharpe on dev. α t = Newey-West alpha t vs SPY. "Fails" lists the failed
S-criteria (S5 "–" = not run because of fail-fast; it does not change the verdict).

| # | id | idea | trades | Sharpe | 2× cost | α t (β) | fails |
|---|---|---|---|---|---|---|---|
| 1 | H10 | turn of month, index ETFs (open fills) | 280 | 0.38 | 0.22 | 0.30 (0.18) | S2 S3 S5 S6 |
| 2 | H02 | insider buy clusters | 584 | 0.04 | −0.27 | −1.26 (1.04) | S2–S6 |
| 3 | H04 | 12-1 momentum + market filter | 508 | −0.05 | −0.08 | −0.87 (0.71) | S2–S6 |
| 4 | H09 | low volatility, long-only | 292 | 0.31 | 0.28 | −0.69 (0.55) | S2 S3 S5 S6 |
| 5 | H01 | PEAD (announcement return) | 856 | 0.24 | 0.13 | −0.78 (0.85) | S2 S3 S5 S6 |
| 6 | H05 | profitability + value | 271 | 0.39 | 0.36 | −0.27 (0.93) | S2 S3 S6 |
| 7 | H06 | low asset growth | 545 | 0.28 | 0.24 | −0.79 (0.92) | S2 S3 S5 S6 |
| 8 | H12 | 52-week-high proximity | 1160 | −0.19 | −0.34 | −1.90 (0.38) | S2–S6 |
| 9 | H11 | earnings-announcement premium | 3547 | −0.19 | −0.44 | −2.56 (0.87) | S2–S6 |
| 10 | H16 | high-volume return premium | 1459 | −0.72 | −0.98 | −4.36 (0.73) | S2–S6 |
| 11 | H13 | overnight-return momentum | 520 | 0.16 | 0.11 | −0.31 (0.93) | S2 S3 S5 S6 |
| 12 | H19 | XBRL earnings surprise (SUE) | 611 | **0.64** | 0.61 | 1.15 (0.69) | S3 S6 |
| 13 | H14 | same-month seasonality | 1628 | 0.18 | 0.09 | −0.72 (0.96) | S2 S3 S5 S6 |
| 14 | H03 | weekly no-news reversal | 5843 | −0.28 | −0.64 | −2.25 (1.16) | S2–S6 |
| 15 | H07 | low accruals | 443 | 0.37 | 0.36 | −0.42 (1.12) | S2 S3 S6 |
| 16 | P06 | 4-factor composite L/S, hedged | 993 | −0.22 | −0.36 | −0.61 (0.03) | S2–S6 |
| 17 | P07 | P06 + vol target | 1058 | −0.07 | −0.29 | −0.25 (0.02) | S2–S6 |
| 18 | P10 | cross-asset ETF momentum | 88 | −0.02 | −0.09 | 0.19 (−0.09) | S2–S6 |
| 19 | P04 | residual industry momentum L/S | 1412 | 0.09 | −0.02 | 0.18 (0.03) | S2 S3 S4 S6 |
| 20 | P08 | P04 + vol target | 1515 | 0.31 | 0.15 | 0.77 (−0.00) | S2 S3 |
| 21 | P02 | gross profitability L/S | 677 | 0.22 | 0.09 | 0.95 (−0.13) | S2 S3 S6 (S5 –) |
| 22 | P01 | industry-relative value L/S | 723 | −0.50 | −0.69 | −1.35 (0.05) | S2 S3 S4 S6 |
| 23 | P05 | low volatility, beta-hedged | 894 | 0.06 | −0.05 | −0.01 (0.09) | S2 S3 S4 S6 |
| 24 | P03 | investment (asset growth) L/S | 1267 | −0.43 | −0.67 | −0.73 (−0.14) | S2 S3 S4 S6 |
| 25 | P09 | sector-ETF momentum L/S | 110 | 0.34 | 0.22 | 0.74 (0.03) | S2 S3 S6 |
| 26 | P11 | turn of month, next-close fills | 280 | 0.18 | 0.02 | −0.19 (0.17) | S2 S3 S6 |
| 27 | P12 | earnings premium, close fills, hedged | 3449 | −0.41 | −1.00 | −1.28 (0.10) | S2 S3 S4 S6 |
| 28 | P13 | overnight clientele L/S | 1200 | −0.07 | −0.19 | −0.01 (−0.09) | S2 S3 S4 S6 |
| 29 | ENS_ALL | P06,P09–P13, inverse-vol | 6120 | −0.05 | −0.48 | −0.19 (0.01) | S2 S3 S4 S6 |
| 30 | ENS_F | P01–P05, inverse-vol | 4973 | −0.32 | −0.69 | −0.62 (−0.04) | S2 S3 S4 S6 |
| 31 | ENS_X | P09–P11, inverse-vol | 478 | 0.28 | 0.10 | 0.56 (0.02) | S2 S3 S6 |
| 32 | ENS_A | all 16 Phase-1 long-only rules, equal | 19036 | 0.20 | 0.06 | −1.33 (0.86) | S2 S3 S6 |

**Declared but not run (0 trials):** H08, H15, H18 (Phase-1 cap reached); H17 (no point-in-time
index membership); P14 (pure overnight SPY hold, cost-infeasible on paper: ≈ 2.5 bps/night premium
vs ≥ 10 bps/night cost).

**Earlier rejects (before the search, counted trials):** rsi2_meanrev got a full eval → REJECT:
Sharpe(R) −0.06, CAGR −2.5 %, 3,249 trades, gross-minus-net CAGR 15.0 %, Sharpe −0.85 at 2× costs. sma_dip: screen FAIL, Sharpe −5.96, CAGR
−71.5 %, 0 % percentile vs random. momentum_12_1, gap_down_reversal and short_overextended were
negative in backtests. For scale: SPY buy-and-hold over R had Sharpe 0.84 and CAGR 14.6 % (same
report).

**Related pairs** (Phase-2 rules built to fix a pre-declared execution mismatch in a dead Phase-1
rule): H10 0.38 / P11 0.18; H11 −0.19 / P12 −0.41; H13 0.16 / P13 −0.07. The fixes made all three
worse.

## 3. What the evidence says

- **No alpha anywhere (S3 failed 32 / 32).** The best alpha t was 1.15 (H19) in Phase 1 and 0.95
  (P02) in Phase 2, against a bar of 1.5. Only 8 of 32 had a positive alpha t at all.
- **The best raw Sharpes were beta, luck or one year.** Only H19 cleared S2 (0.64). Its top 10
  trades were 93 % of net P&L, and GME alone (a max-hold exit that landed on the 2021-02-25 spike)
  was 47 %. 2021 was 105 % of its P&L. It was checked against the raw files and no bug was found:
  the result is genuine but lucky (screen_log N2). The other long-only "positives" (H05 0.39, H10
  0.38, H07 0.37) had β 0.18–1.12, negative alpha t (except H10 0.30), and a single year above
  60 % of P&L.
- **Hedging worked; there was nothing under the beta.** Every market-neutral Phase-2 book had
  |β| ≤ 0.17, and their Sharpes ran from −0.50 to 0.34. The closest call, P08 (vol-targeted
  residual momentum), passed S4, S5 (97 %) and S6, but had Sharpe 0.31 and α t 0.77.
- **Short legs bled.** The short leg lost money in P01 (−$55.7k), P02 (−$53.5k), P03 (−$58.2k),
  P04 (−$45.2k), P05 (−$38.7k), P06 (−$51.6k), P07 (−$10.0k), P09 (−$43.6k), P10 (−$2.8k) and P13
  (−$51.9k). Only P08's short leg made money (+$3.3k). 2017–2022 was a strong, low-quality-led
  bull market. The short legs also pay borrow and dividends.
- **The fixed 30 % stop drove the composite losses.** In P06, stops and stop-gaps cost −$161k
  gross against +$94k from rebalance exits, and 208 of 629 shorts ended at a stop (−$132.5k). This
  follows from the pre-registered design (a hold_rank-80 buffer keeps shorts for months), not from
  an engine bug (phase2_log O1). A redesign would be a new hypothesis.
- **Costs kill turnover.** The highest-turnover rules were among the worst: H03 (5,843 trades,
  −0.28), H11 (3,547, −0.19), P12 (3,449, −0.41), and rsi2_meanrev (15 %/yr of CAGR lost to
  costs). Every one of the 32 had a lower Sharpe at 2× costs.
- **Bottom line.** Classic published anomalies, implemented as written on liquid US stocks and
  ETFs with daily signals, did not survive realistic costs over 2016–2022. That matches the
  pre-registered priors: Phase 2 §1 put single-factor net Sharpe at about 0.0–0.4, and §5a
  expected about 2 screen passers, with P(zero passers) ≈ 30 % and P(≥ 5 final) ≈ 0. The outcome
  is at the bad end of the prior, but it is not a surprise.

## 4. Why this is the tool working, not failing

An overfit or leaky backtester produces attractive curves. This one produced a max screen Sharpe of
0.64 (Phase 1) and 0.34 (Phase 2), never near the 2.5 leak flag. It also flagged its own best
result as luck. Checks that ran:

- **Lookahead:** full lookahead suite for every DSL function on synthetic and real data, plus
  truncation-invariance tests (M2; D-026, D-047). Indicators use as-of-t raw units (D-025).
- **Point-in-time data:** universe attributes from reference snapshots ≤ t (D-031); identity by
  FIGI/CIK with date ranges (D-004, D-038); EDGAR filings timed by acceptance + 5 h safety delay
  (D-056); XBRL and SIC point-in-time, hindsight SIC opt-in only (D-069 M-6).
- **Fills and corporate actions:** next-open/next-close fills, stop-first on daily bars (D-009),
  split sanity checks (D-043/D-044), delisting haircuts with a −100 % sensitivity (D-019d). 12
  trades hand-checked to the cent. H19's GME/JILL/EQT/APPS fills were
  matched to the raw day files.
- **Luck and beta:** random-entry baselines (S5), NW alpha vs SPY (S3), 2× costs (S4), yearly
  concentration (S6), and a global, never-reset trial count with a deflated-Sharpe hurdle (D-023,
  D-063).
- **Process integrity:** hash-chained append-only run log (`trdl runs verify`: ok after the last
  screen); rule hashes re-checked before every screen; clean worktrees; holdout lock in code; the
  tool's screen criteria were made to equal the pre-registration (D-074, after N3 showed a
  mismatch).

## 5. Honest limitations of this search

- **Daily signals only.** Minute bars were used only as a fill model (M5), never as rule input.
  Intraday and overnight effects could not be expressed properly. The H13/P13 and H10/P11 versions
  are daily approximations.
- **One short dev period.** About 6 years (2016-12 → 2022), and the 252-bar rules had about 5. At a
  standard error of roughly 1/√6 ≈ 0.4 in annual Sharpe, a true Sharpe-0.3 strategy can easily
  screen below 0.5. A null result here means "no edge large enough to detect", not "provably
  zero". The window is also one regime: a low-quality-led bull market with the 2020 crash and
  2022 drawdown.
- **Universe and data limits.** US stocks and ETFs only (Massive day/minute files + SEC EDGAR). No
  quotes, so costs are tier assumptions. No real borrow fees. No analyst estimates, options, short
  interest, futures or index membership. Phase-2 stock books were restricted to liquid large caps
  (price > 10, median ADV > $25M, cap > $2B), where anomalies are weakest. That was deliberate,
  because microcaps can't be traded at our costs. 56 % of delistings are still "unknown" and take
  a −30 % haircut (conservative).
- **Candidates came from the literature.** They are well-known, published and widely traded ideas.
  Post-publication decay (McLean & Pontiff 2016, cited in the pre-registration) is expected.
  Nothing original was tested.
- **Data fixes mid-search.** D-076 (wrong vendor CIKs) and D-078 (delisting reclassification, e.g.
  FGL→FNF) landed between the phases. Phase 1 ran on the old data and was not re-run (D-074,
  no forking). screen_log N1 estimates that removing the takeover haircuts flips no Phase-1 verdict.
- **Fail-fast (D-081)** left S5 unmeasured for Phase-2 screens 6–17. Those verdicts rest on the
  other five criteria, which is enough to fail them.
- **One default parameter set per idea.** No grid was searched at stage 1, by design, to save
  trials.

## 6. What stays available, and what would most plausibly change the outcome

- **The holdout (2025-01-01 → latest) is fully unused.** No freeze, unlock or holdout run was
  consumed in either phase, so any future pre-registered idea can still get one honest
  out-of-sample test. The global trial count (117) carries forward; it never resets.
- **Most plausible next lever: new information, not more variants of the same daily ideas.** See
  `docs/RESEARCH.md`:
  1. **Intraday / minute-bar rules first**: opening range, first/last-30-min returns, intraday
     VWAP, the overnight vs intraday split, and a 15:45 snapshot. We already have the minute data.
     With trades on our tier (docs/DATA.md, tier check), effective spreads can be
     estimated instead of assumed.
  2. Missing data: short interest/borrow, analyst estimates, options/IV, futures.
  3. Pairs / relative value with linked legs.
  4. Declared parameter sweeps with automatic trial counting, and faster baselines.
- **A Phase 3 requires an explicit, recorded decision** (Phase 2 §5.4, D-082). The search is
  closed until then.
