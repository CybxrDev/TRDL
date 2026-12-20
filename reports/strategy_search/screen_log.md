# Strategy search — stage-1 screen log (real run log)

Pre-registration: specs/STRATEGY_SEARCH.md (§4.2 S1–S6, §5 kill rules, §7 D-071 amendments).
Every screen below is a counted trial in `data/runs` (D-065, D-072). Append-only.

## Procedure (written before the first screen run, 2026-12-19)

- **Rule texts.** Copied verbatim from STRATEGY_SEARCH.md to `rules/search/Hxx.trdl` (§2 text,
  or the §7 D-071 amended text for H02/H05/H06/H07/H08/H18/H19; those are byte-identical to
  `tests/golden/amended/`). `trdl rule hash` was run on every file before screening: all 18
  `rule_body_hash` values equal the pre-registered (or D-071) hashes.
- **Code.** The main working tree had uncommitted, mid-edit changes (engine.py,
  portfolio.py, compile.py, …) that made `rule hash` crash for some rules
  (`CompiledPlan.__init__() got an unexpected keyword argument 'rank_order_short'`). Real
  trials must not run on half-written engine code, so every screen runs from a clean detached
  git worktree at HEAD `dab883f`, with `TRDL_DATA_DIR` pointing to the real
  `data/` dir (real run log) and `TRDL_ENV_FILE` to the project `.env`. Run rows therefore
  carry `code_git_sha=dab883f, code_dirty=false`. Hashes were re-checked in that worktree.
- **Command.** `uv run trdl eval screen rules/search/Hxx.trdl` with default params and default
  seeds (200 per kind ≥ the pre-registered 50). No `--workers` option exists; one screen at a
  time.
- **Verdict.** The tool's built-in criteria (`ScreenCriteria`: ≥100 trades, Sharpe > 0.3,
  ≥90 % vs random_select AND random_timing, 2× cost Sharpe/CAGR > 0) differ from the
  pre-registration. The **pre-registered S1–S6 decide**; the tool verdict is shown for
  reference. S3 (NW alpha t vs SPY, 10 lags, dev) and S6 (max calendar-year share of net
  P&L, by exit year) are computed read-only from the main run's `equity.csv`/`trades.csv`
  with `trdl.eval.stats.alpha_newey_west` and the SPY benchmark loader used by `eval full`
  (no extra run is logged).
  - S1 ≥ 60 round trips (rebalance rules: entries); S2 net Sharpe(dev) ≥ 0.5; S3 NW alpha t
    ≥ 1.5; S4 Sharpe > 0 at 2× costs; S5 random_select percentile ≥ 90 %; S6 no calendar
    year > 60 % of net P&L. Screen Sharpe > 2.5 ⇒ leak protocol.
- **Order.** §4.1 rank order: H10, H02, H04, H09, H01, H05, H06, H12, H11, H16, H13, H19,
  H14, H03, H07, H18, H15, then H08 (unblocked by D-071/G8, listed "after G8").
- **Budget (D-072).** N_raw = 85 before the first screen; the hard cap is 100 (§4.3, §5
  program rule 1), so at most 15 screens fit and none of the 18 runnable candidates' full
  evaluations would. Stopping rule declared now, before any result: screen in order while no
  candidate has passed S1–S6; if one passes, stop after recording it and hand the budget
  decision (screens vs. that passer's ≈grid-size full eval) over to a new entry in DECISIONS.md. In
  any case stop at N_raw = 100.
- **Deferred (M7).** No pre-registered candidate uses long_short / vol_target / hedge; all 18
  texts compile at `dab883f` (H15 uses `direction: short`, which already exists).

## Results

| # | cand | rule_body_hash (prefix) | trades | Sharpe | 2× Sharpe | NW α ann / t (β) | rs pct / rt pct | max yr share | top-10 share | S1 S2 S3 S4 S5 S6 | pre-reg verdict | tool verdict | runtime / RSS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | H10 | `96576d455a26` | 280 | 0.38 | 0.22 | +0.96 % / 0.30 (β 0.18) | 49.5 % / 75.5 % | 2020: 115 % | 80 % | P F F P F F | **FAIL → dead** | FAIL: S3 | 105 s / 2.5 GB |
| 2 | H02 | `98d7f585f406` (D-071) | 584 | 0.04 | −0.27 | −11.9 % / −1.26 (β 1.04) | 26.0 % / 10.0 % | net P&L < 0 (−$20.2k) | n/a | P F F F F F | **FAIL → dead** | FAIL: S2,S3,S4 | 122 s |
| 3 | H04 | `d159ef27418c` | 508 | −0.05 | −0.08 | −10.6 % / −0.87 (β 0.71) | 0.0 % / 1.5 % | net P&L < 0 (−$34.6k) | n/a | P F F F F F | **FAIL → dead** | FAIL: S2,S3,S4 | 256 s |
| 4 | H09 | `ecf958f8e1ee` | 292 | 0.31 | 0.28 | −2.6 % / −0.69 (β 0.55) | 81.0 % / 45.5 % | 2021: 62 % | 72 % | P F F P F F | **FAIL → dead** | FAIL: S3 | 180 s |
| 5 | H01 | `6374317b9a7a` | 856 | 0.24 | 0.13 | −5.2 % / −0.78 (β 0.85) | 37.5 % / 33.0 % | 2020: 116 % | 293 % | P F F P F F | **FAIL → dead** | FAIL: S2,S3 | 83 s |
| 6 | H05 | `4199869145bb` (D-071) | 271 | 0.39 | 0.36 | −1.7 % / −0.27 (β 0.93) | 92.5 % / 70.0 % | 2021: 95 % | 113 % | P F F P P F | **FAIL → dead** | FAIL: S3 | 161 s |
| 7 | H06 | `ca095bd45f57` (D-071) | 545 | 0.28 | 0.24 | −4.8 % / −0.79 (β 0.92) | 74.5 % / 10.5 % | 2021: 159 % | 172 % | P F F P F F | **FAIL → dead** | FAIL: S2,S3 | 114 s |
| 8 | H12 | `766b481cdeab` | 1160 | −0.19 | −0.34 | −7.1 % / −1.90 (β 0.38) | 0.0 % / 1.0 % | net P&L < 0 (−$17.1k) | n/a | P F F F F F | **FAIL → dead** (see note N1) | FAIL: S2,S3,S4 | 230 s |
| 9 | H11 | `e1987a49b96a` | 3547 | −0.19 | −0.44 | −15.3 % / −2.56 (β 0.87) | 33.0 % / 20.5 % | net P&L < 0 (−$34.9k) | n/a | P F F F F F | **FAIL → dead** | FAIL: S2,S3,S4 | 205 s |
| 10 | H16 | `c90c02bc9e38` | 1459 | −0.72 | −0.98 | −22.8 % / −4.36 (β 0.73) | 0.0 % / 0.0 % | net P&L < 0 (−$60.9k) | n/a | P F F F F F | **FAIL → dead** (see N1) | FAIL: S2,S3,S4 | 139 s |
| 11 | H13 | `98bd5e190eaa` | 520 | 0.16 | 0.11 | −5.4 % / −0.31 (β 0.93) | 29.5 % / 25.0 % | net P&L < 0 (−$9.9k; 2021 +$86.8k, 2022 −$75.3k) | n/a | P F F P F F | **FAIL → dead** | FAIL: S2,S3,S4 | 211 s |
| 12 | H19 | `7b7bef91bb8a` (D-071) | 611 | 0.64 | 0.61 | +16.0 % / 1.15 (β 0.69) | 98.5 % / 92.0 % | 2021: 105 % | 93 % (GME alone 47 %) | P P F P P F | **FAIL → dead** (S3, S6; see N2) | **PASS** (tool criteria) | 137 s |
| 13 | H14 | `5019d3e19960` | 1628 | 0.18 | 0.09 | −6.8 % / −0.72 (β 0.96) | 37.5 % / 38.0 % | 2020: 1203 % (net only +$5.9k) | 1158 % | P F F P F F | **FAIL → dead** | FAIL: S2,S3,S4 | 139 s |
| 14 | H03 | `60e0cc7963a0` | 5843 | −0.28 | −0.64 | −24.8 % / −2.25 (β 1.16) | 8.0 % / 5.0 % | net P&L < 0 (−$64.0k) | n/a | P F F F F F | **FAIL → dead** | FAIL: S2,S3,S4 | 151 s |
| 15 | H07 | `7af4311decba` (D-071) | 443 | 0.37 | 0.36 | −3.2 % / −0.42 (β 1.12) | 91.5 % / 19.0 % | 2021: 114 % | 216 % | P F F P P F | **FAIL → dead** | FAIL: S3 | 94 s |

Column notes: "rs/rt pct" = random_select / random_timing Sharpe percentile (K = 200 each).
S6 and "top-10 share" use net P&L by exit year / top-10 trades ÷ total net P&L; "n/a" when total
net P&L ≤ 0 (S6 then counts as fail). Exit code of a FAIL screen is 5 (by design, not a crash).
No screen crashed; peak RSS ≈ 2.5 GB.

## Not screened

- **Budget cap (§5 program rule 1).** After H07, N_raw = 100 (hard cap). Not screened: **H18,
  H15, H08** (ranks 16, 17, and H08 "after G8"). Their rule files and hashes are verified
  (`rules/search/`), but they cost trials the pre-registration no longer has.
- **Deferred (M7):** none — no pre-registered candidate needs long_short / vol_target / hedge.
- **H17:** not testable (pre-registered, 0 trials).

## Outcome

- 15 screens, **0 pre-registered stage-1 passers** (S1–S6). Every candidate is dead per §5.2.
  The only S2 pass (H19) fails S3 (alpha t 1.15) and S6 (2021 = 105 % of net P&L).
- The tool's own `ScreenCriteria` passed H19; that verdict is NOT the pre-registered one
  (note N3).
- §5 program rules 1 and 2 both now apply: N_raw reached 100 and there are zero stage-1
  passers ⇒ stop testing; write the final report. The final report must also say that 65 of
  the 100 trials were tooling/smoke runs (D-072). No full eval, holdout, freeze or unlock was
  run.
- Trial count: N_raw 85 → **100**; robust SR0 hurdle 0.872 → 0.892 (annualised).

## Notes and suspected issues

- **N1 — acquisitions booked as `delist_unknown` (−30 % haircut).** H12 has 19
  unknown/stale exits worth −$16.3k (its whole net loss is −$17.1k). They include well-known
  cash/stock takeovers: SNI, MON, PX, WGL, WPZ, SODA, ZAYO, VAR, ALXN, GRA, STMP, CSOD.
  H16 has 22 delist_unknown + 6 stale_unknown worth −$28.8k. They include YHOO/AABA, LVLT,
  FOXA, PBCT, ALXN, PX, CZR, and the PSTH SPAC liquidation. The delisting classifier
  (D-064 / delist_classes) misses many large M&A exits, so strategies that hold merger
  targets get a pessimistic bias. **No verdict flips**: without the haircut, H12 is about
  break-even and H16 is still about −$32k, mostly from stops. Fixed before
  Phase 2 (D-076, D-078).
- **N2 — H19 concentration check (the task's "too-good" protocol; Sharpe 0.64 < 2, but the
  top 10 trades are 93 % of net P&L).**
  - GME 2020-12-10 → 2021-02-25 is +$88.0k, 47 % of the total. It is a max_hold exit that
    happened to land on the 2021-02-25 spike.
  - Spot checks against the raw day files: the entry/exit opens of GME, JILL, EQT and APPS
    match the raw files exactly. GME: 13.12 and 169.56. JILL: 7.63 and 19.98. EQT: 23.02 and
    39.98. APPS: 8.74 and 25.31.
  - Signal timing is correct, with no lookahead. Each 10-Q/10-K was accepted after the
    close on t−1, its `available_session` is the signal day, and the fill is the next open.
    GME: accepted 2020-12-08 16:12 ET, available 12-09, entry 12-10.
  - The XBRL inputs match the filings. GME Q3 NI was −$18.8M vs −$83.4M a year earlier,
    which gives a surprise of about 6.8 % of market cap. JILL Q4 NI was −$26.9M vs −$38.6M
    on post-reverse-split adjusted shares.
  - **No bug found.** The result is genuine but lucky, which is exactly what S6 exists to
    reject.
- **N3 — tool screen criteria ≠ pre-registration.** `trdl.eval.screen.ScreenCriteria`
  implements a different S1–S4 than STRATEGY_SEARCH.md §4.2:
  - ≥ 100 trades, not ≥ 60.
  - Sharpe > 0.3, not ≥ 0.5.
  - No NW-alpha criterion (pre-registered S3) and no calendar-year concentration criterion
    (pre-registered S6).
  - Requires random_timing as well as random_select.

  The `screen.json` verdicts therefore disagree with the pre-registered verdict for H19
  (tool PASS, pre-registered FAIL). The pre-registered verdict above governs. The
  dashboard/`find_screen` will show H19 as a screen PASS unless this is reconciled.
- **N4 — working tree was mid-edit.** At run time, `rule hash` crashed in the main checkout
  for 4 rules, from uncommitted changes (`rank_order_short`). All screens ran from a
  clean worktree at `dab883f`, so the run rows carry `code_dirty=false`.
