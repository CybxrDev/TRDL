# Strategy search — Phase 2 log (real run log)

Pre-registration: specs/STRATEGY_SEARCH_PHASE2.md (§2 candidates, §3 ensembles, §4 funnel /
order / budget, §5 kill rules, §8 hashes; §9 amendments: none). Decisions D-074..D-080.
Every screen / full eval below is a counted trial in `data/runs` (D-065, D-072). Append-only.

## Procedure (written before the first Phase-2 run, 2026-12-19)

- **Code.** All runs from a clean detached git worktree at `3f9d40a` (HEAD of main, clean tree,
  newer than the pre-registration's `91729ca`; contains M7 + review fixes D-079/D-080), with
  `TRDL_DATA_DIR=<data dir>` (real run log) and `TRDL_ENV_FILE` = project `.env`.
  Run rows carry `code_git_sha=3f9d40a…, code_dirty=false`. The worktree is removed at the end (done 2026-12-19 22:25 UTC, `git worktree remove`).
- **Command.** `uv run trdl eval screen rules/search2/<X>` with default params and default seeds
  (200 per kind ≥ 50). Ensembles: same command on the `.trdl-ens` file, default sleeve capital
  (D-075: every sleeve gets the full $100k and the ensemble return is the weighted sum of sleeve
  returns — this replaces the §3 "E0 = members × $100k" device with the same economics; no
  `--sleeve-capital` flag is passed). One run at a time (8 GB machine). `trdl trials status`
  before each run; stop at N_raw = 200.
- **Verdict.** The tool now implements exactly S1–S6 (D-074 prerequisite; `ScreenCriteria` =
  60 trades / Sharpe ≥ 0.5 / NW-α t ≥ 1.5 / 2×-cost Sharpe > 0 / random_select pct ≥ 90 % /
  max calendar-year share of book P&L ≤ 60 %). The tool verdict is the pre-registered verdict.
  Screen Sharpe > 2.5 or the `leak_protocol` flag ⇒ leak protocol before anything else.
- **Stage 2.** Full eval (`eval full`, R = dev+val, walk-forward + stability + regimes) for at
  most 6 screen passers in the §4.4 priority (ensembles first, then §4.3 order); then C13
  (`--minute`) for those passing everything else. No freeze / unlock / holdout.

## G0-1 — hashes (re-checked in the worktree at `3f9d40a`, 2026-12-19)

All 13 `rule_body_hash` and all 4 `ensemble_hash` values equal §8 exactly. `strategy_hash`
(compile-dependent; now printable for every rule since M7 lifted the compile guards):

| id | rule_body_hash / ensemble_hash (prefix, = §8) | strategy_hash at `3f9d40a` |
|---|---|---|
| P01 | `4b7f885302df` | `76dcd2c8e7470efac50b61468a8815bb1520c817384dea345be46b690ca45d06` |
| P02 | `ad1023325d4b` | `940063cba438324f4930c32e7402df8a6ca82071e7375f7b225c268c2c2419f0` |
| P03 | `e2581199a5e9` | `efb61cca1da9b08a94c0237e6b3ad3c973554d1a40474ef9b1188fcb9400091d` |
| P04 | `3f0e10bbec5d` | `8ddaa5744875c67bd2603e824d241096f10a040e94841eaaba4200d77dc46fd0` |
| P05 | `cb2d9f9a3528` | `ac22449f215490c6cfdae1b2f2f79277df87920d4a3bf9837e9ea3569bc96f2d` |
| P06 | `489dd076912c` | `f48074d61395fe7f8f082f551e8de860c3d62cd161c4ac0b3eb20dd0a99da57f` |
| P07 | `6481b460ff31` | `c60530e282573b73eea67cf75e060c68135b9d2da51f3e5553b30e42dc195206` |
| P08 | `cf723491fd15` | `776e9cb114fc40b3155c09dc00046540e6930efaa9cafdb97a4be8efdfaa99ec` |
| P09 | `30fe24db4394` | `1bd78e86c6727978fcd59c2c2079a31ce76a098b90df8068b169a77a7b0a006d` |
| P10 | `a0b025b13e3c` | `2b87c5826f820e8c0e86aba83f3d472ea62d07e4568764ee3739d9995a5ad0ff` (= §8) |
| P11 | `f0309e6e5940` | `29873ed1779ef9f9cee55758b9ed39037d991ad5d1f4d3ce78e648956a5d2876` (= §8) |
| P12 | `93124d0c1575` | `016b3f0ef734191f621d96f42c1579572715da04e34594039f85277462c4e0f2` |
| P13 | `b0323586cacd` | `af88163eff49a499e8c9d71cc27cc049a5ab0a8448230dda59356021fcc73281` |
| ENS_ALL | `f02074b94f81` | `4c3ece0f07464a9049abf8f8fca0325c9e177eafaab9e2755eafe3855454d4ca` |
| ENS_F | `ddab2a2ea1e7` | `3b92e62c23ac77079b591fecf7b914b803c3757f6e87096892cef9d8d4b36748` |
| ENS_X | `5ec15a85daf0` | `930c374f5d3b25a6c579517a5fe9ef0e1500d872b5fdfe6ab1845afdf092590c` |
| ENS_A | `bc0847050de7` | `710921fdb33055309439635c4de386566207e7de5e23717ec632accf5646491d` |

Ensemble `strategy_hash` values reflect D-075's capital model (per-sleeve $100k); the ensemble
*file* hashes are unchanged from §8.

## Stage 0 — data gates (no returns computed, no run-log row; 2026-12-19)

Computed with a scratch script that calls the compiled rule's `prepare` on the engine's own
dev-period chunk inputs (`_prepared_inputs`, holdout-guarded) and counts flags/scores only; no
simulation, nothing written to `data/runs`. Ad-hoc coverage rules (`rank: sic2`, `rank: GP/A`)
were compiled in memory only.

| gate | result | verdict |
|---|---|---|
| G0-1 | all hashes = §8 (table above) | PASS |
| G0-2 | clean committed `3f9d40a`; M7 complete + reviewed (fixes D-079/D-080); screen = S1–S6 (D-074); delisting/CIK fixes (D-076/D-078); L1 (`--sleeve-capital`, D-075) and L2 (`ensemble hash` prints all four) fixed | PASS |
| G0-3 | candidates with a finite score per leg at each monthly rebalance session (first session of month), need ≥ 2n = 80. From each rule's first signal month: P01/P02/P03 71/71 months (from 2017-02; min 614 / 449 / 635); P04/P05/P13 60/60 (from 2018-01, 252-bar warmup; min 850); P06 60/60 (min 448). P07 = P06 and P08 = P04 panels (same universe/when/rank text; overlays only). **Interpretation, disclosed:** "dev months" read as months after the rule's warm-up (§8 warmup note: 252-bar rules have an effective ~5-year dev window). Over all 73 calendar dev months the shares are 97 % (P01–P03) and 82 % (252-bar rules) — the shortfall is entirely the warm-up months with zero scores, not a coverage defect | PASS |
| G0-4 | point-in-time `sic2` non-null for 99.998 % of universe dollar volume (price-only Phase-2 universe, dev; every year ≥ 99.99 %) | PASS |
| G0-5 | non-null `gross_profit_full / total_assets` for 78.1 % of non-financial universe dollar volume (dev; yearly 75.4–80.3 %) | PASS (≥ 60 %) |
| G0-6 | all 22 tickers (P09 10 sector SPDRs, P10 10 asset ETFs incl. GLD = ETV, P11 SPY/QQQ/IWM/DIA) resolve to exactly one sid each, `identity_uncertain = false`, bars on 1,526/1,526 dev sessions | PASS |
| G0-7 | P12 qualifying 8-K 2.02 windows (runs of consecutive entry-condition sessions per sid): 2017 1,430; 2018 2,151; 2019 2,088; 2020 2,145; 2021 2,562; 2022 2,515 | PASS (≥ 40/yr) |
| G0-8 | P11 hand-check of 13 month-ends against the session calendar (2017-08, 2017-11, 2017-12, 2018-03, 2018-05, 2018-08, 2019-12, 2020-12, 2021-04, 2021-05, 2021-12, 2022-05, 2022-12). Normal months: entry fill = close of the second-to-last session, exit signal = session 2 of the next month, exit fill = close of session 3 (incl. Labor-Day Septembers 2017/2018, New Year 2018/2020/2021/2022) ✓. Off by one session exactly as declared in L5 when the last weekday of the month is a holiday: 2018-03 (Good Friday 03-30 ⇒ fill 03-29 = last session), 2021-05 and 2022-05 (Memorial Day on 05-31 / 05-30 ⇒ fill on the last session). 2022-12: exit falls after dev end (closed at period end by the engine) | PASS (behaviour = rule text + declared L5) |

## §9 Amendments (log-level; dated, written before the runs they affect)

- **A-1 (2026-12-19 19:17 UTC, runtime decision): random-baseline seeds 200 → 50 per kind
  for every screen after P08** (P08 itself, already running, keeps 200). Reason: runtime only —
  P06's baselines took 5,485 s of 5,695 s; 16 more screens at ~95 min ≈ 25 h. The pre-registration
  (§4.2 S5, Phase 1 §4.2 "50 quick seeds"; `ScreenCriteria.s5_min_seeds = 50`) allows any K ≥ 50,
  so S1–S6 and their thresholds are unchanged. Decided before any result except P06's FAIL and
  independent of it. Effect: S5 percentiles now have a resolution of 2 % (1/50) instead of 0.5 %
  (1/200); the random_select percentile column states K for every row. Stage-2 full evals keep
  their default 200 seeds. Order, cap 200 and the no-freeze/unlock/holdout rule are unchanged.
  Command for screen 6 if run before A-2: `trdl eval screen --seeds 50 <file>`.
- **A-2 (2026-12-19 ~21:00 UTC, runtime decision, D-081): code sha `3f9d40a` → `be20899`,
  `--fail-fast` on for every remaining screen (from screen 6, P02).** Worktree moved with
  `git checkout --detach be20899` between screens (P08 finished, P02 not started); tree clean.
  The diff 3f9d40a..be20899 touches only `eval/screen.py`, `cli.py`, a dashboard template,
  tests and docs (no engine/DSL/data code). Re-checked in the worktree: all 13 `rule_body_hash`,
  all 4 `ensemble_hash` = §8, and every `strategy_hash` identical to the G0-1 table. Fail-fast:
  S1–S4 and S6 are judged first; if any fails, the random baselines are skipped and S5 is
  recorded `not_run` (`spy: null`, `baselines_skipped: true`). A FAIL stays FAIL; a PASS still
  needs all six with ≥ 50 seeds. Rows with fail-fast-skipped baselines show "not run" for
  rs/rt pct. Runtime-only change, decided before seeing any result other than screens 1–5 and
  independent of them. Full evals: no fail-fast, default 200 seeds. Command:
  `trdl eval screen --seeds 50 --fail-fast <file>`.

## Stage 1 — screens

All screens run in the §4.3 order. Exit code 5 = screen FAIL (by design, not a crash).
"L/S" = round trips (and net trade P&L) per leg; "yearly book P&L" from equity.csv (D-079 M-3).

| # | cand | hash (prefix) | trades L/S (net $) | Sharpe | 2× Sharpe | NW α ann / t (β) | rs / rt pct (K per kind) | S6 / yearly book P&L | S1 S2 S3 S4 S5 S6 | verdict | runtime / RSS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | P06 | `489dd076912c` | 993: 364 L (+$14.1k) / 629 S (−$51.6k) | −0.22 | −0.36 | −3.6 % / −0.61 (β 0.03) | 63.5 % / 54.5 % (K 200) | net −$22.3k ≤ 0 (2018 −3.8k, 2019 −11.3k, 2020 −21.0k, 2021 +13.0k, 2022 +0.9k; hedge +$15.0k) | P F F F F F | **FAIL → dead** | 5,695 s (backtest 194 s, baselines 5,485 s) / 3.8 GB |
| 2 | P07 | `6481b460ff31` | 1058: 423 L (+$1.3k) / 635 S (−$10.0k) | −0.07 | −0.29 | −0.6 % / −0.25 (β 0.02) | 82.5 % / 71.5 % (K 200) | net −$3.3k ≤ 0 (2018 −$3.1k, 2019 −$4.4k, 2020 −$5.9k, 2021 +$8.7k, 2022 +$1.2k; hedge +$5.3k) | P F F F F F | **FAIL → dead** | 6,142 s / 3.6 GB |
| 3 | P10 | `a0b025b13e3c` | 88: 46 L (−$2.2k) / 42 S (−$2.8k) | −0.02 | −0.09 | 0.9 % / 0.19 (β −0.09) | 56.0 % / 65.0 % (K 200) | net −$5.0k ≤ 0 (2018 −$6.5k, 2019 +$12.2k, 2020 −$4.8k, 2021 −$0.3k, 2022 −$5.5k) | P F F F F F | **FAIL → dead** | 2,128 s / 3.7 GB |
| 4 | P04 | `3f0e10bbec5d` | 1412: 636 L (+$51.2k) / 776 S (−$45.2k) | 0.09 | −0.02 | 1.8 % / 0.18 (β 0.03) | 94.0 % / 95.5 % (K 200) | net −$5.7k ≤ 0 (2018 +$0.9k, 2019 +$3.6k, 2020 +$14.1k, 2021 −$30.0k, 2022 +$5.8k; hedge −$12.0k) | P F F F P F | **FAIL → dead** | 5,868 s / 4.0 GB |
| 5 | P08 | `cf723491fd15` | 1515: 730 L (+$14.0k) / 785 S (+$3.3k) | 0.31 | 0.15 | 3.0 % / 0.77 (β −0.00) | 97.0 % / 99.5 % (K 200) | max 2020 44 % (2018 +$4.3k, 2019 +$3.2k, 2020 +$7.2k, 2021 −$1.4k, 2022 +$2.9k; hedge −$1.3k) | P F F P P P | **FAIL → dead** | 8,157 s / 3.8 GB |
| 6 | P02 | `ad1023325d4b` | 677: 240 L (+$84.1k) / 437 S (−$53.5k) | 0.22 | 0.09 | 4.2 % / 0.95 (β −0.13) | not run (fail-fast) | max 2018 164 % (2017 −$0.3k, 2018 +$19.7k, 2019 −$8.3k, 2020 −$7.1k, 2021 +$7.1k, 2022 +$0.9k; hedge −$18.9k) | P F F P – F | **FAIL → dead** | 136 s / 2.5 GB |
| 7 | P01 | `4b7f885302df` | 723: 274 L (+$22.7k) / 449 S (−$55.7k) | −0.50 | −0.69 | −8.4 % / −1.35 (β 0.05) | not run (fail-fast) | net −$42.0k ≤ 0 (2017 −$13.1k, 2018 −$16.8k, 2019 −$16.1k, 2020 −$1.3k, 2021 −$1.3k, 2022 +$6.7k; hedge −$9.2k) | P F F F – F | **FAIL → dead** | 104 s / 2.6 GB |
| 8 | P05 | `cb2d9f9a3528` | 894: 241 L (+$23.8k) / 653 S (−$38.7k) | 0.06 | −0.05 | −0.1 % / −0.01 (β 0.09) | not run (fail-fast) | net −$1.6k ≤ 0 (2018 +$0.7k, 2019 +$3.7k, 2020 −$33.5k, 2021 +$18.1k, 2022 +$9.4k; hedge +$13.0k) | P F F F – F | **FAIL → dead** | 161 s / 2.3 GB |
| 9 | P03 | `e2581199a5e9` | 1267: 593 L (+$33.6k) / 674 S (−$58.2k) | −0.43 | −0.67 | −4.1 % / −0.73 (β −0.14) | not run (fail-fast) | net −$33.3k ≤ 0 (2017 −$8.5k, 2018 −$8.1k, 2019 −$8.6k, 2020 −$20.9k, 2021 +$4.7k, 2022 +$8.1k; hedge −$8.9k) | P F F F – F | **FAIL → dead** | 93 s / 2.8 GB |
| 10 | P09 | `30fe24db4394` | 110: 53 L (+$78.9k) / 57 S (−$43.6k) | 0.34 | 0.22 | 4.0 % / 0.74 (β 0.03) | not run (fail-fast) | max 2020 90 % (2017 −$3.5k, 2018 +$5.4k, 2019 +$8.6k, 2020 +$21.2k, 2021 −$10.3k, 2022 +$2.2k; hedge −$11.7k) | P F F P – F | **FAIL → dead** | 100 s / 2.8 GB |
| 11 | P11 | `f0309e6e5940` | 280: 280 L (+$7.3k) | 0.18 | 0.02 | −0.6 % / −0.19 (β 0.17) | not run (fail-fast) | max 2020 165 % (2017 −$0.6k, 2018 −$2.9k, 2019 +$1.5k, 2020 +$12.1k, 2021 +$0.7k, 2022 −$3.5k) | P F F P – F | **FAIL → dead** | 27 s / 2.9 GB |
| 12 | P12 | `93124d0c1575` | 3449: 3449 L (+$11.0k) | −0.41 | −1.00 | −6.8 % / −1.28 (β 0.10) | not run (fail-fast) | net −$32.6k ≤ 0 (2017 −$1.7k, 2018 −$14.0k, 2019 −$4.3k, 2020 +$1.0k, 2021 −$18.4k, 2022 +$4.8k; hedge −$43.6k) | P F F F – F | **FAIL → dead** | 159 s / 3.4 GB |
| 13 | P13 | `b0323586cacd` | 1200: 514 L (+$57.7k) / 686 S (−$51.9k) | −0.07 | −0.19 | −0.1 % / −0.01 (β −0.09) | not run (fail-fast) | net −$15.9k ≤ 0 (2018 +$1.1k, 2019 −$7.9k, 2020 +$24.1k, 2021 −$36.9k, 2022 +$3.6k; hedge −$21.9k) | P F F F – F | **FAIL → dead** | 154 s / 2.9 GB |

Ensemble note (2026-12-19 21:17–21:18 UTC): the first attempt at the 4 ensemble screens exited
with code 2 in ~1.5 s each — usage error E602 "ensemble … is not registered; run `trdl ensemble
register FILE` first". Nothing was simulated and no run-log row was written (N_raw stayed 113).
The four files were then registered (`trdl ensemble register`, `ensembles` table seq 1–4, code
`be20899`; registration is not a trial), unchanged, and screened in the §4.3 order.
| 14 | ENS_ALL | `f02074b94f81` | 6120: 4706 L (+$34.0k) / 1414 S (−$23.2k) | −0.05 | −0.48 | −0.5 % / −0.19 (β 0.01) | not run (fail-fast) | net −$2.8k ≤ 0 (2017 −$0.8k, 2018 −$3.5k, 2019 +$0.5k, 2020 +$3.3k, 2021 −$3.1k, 2022 +$0.7k) | P F F F – F | **FAIL → dead** | 950 s / 3.6 GB |
| 15 | ENS_F | `ddab2a2ea1e7` | 4973: 1984 L (+$46.8k) / 2989 S (−$49.3k) | −0.32 | −0.69 | −1.6 % / −0.62 (β −0.04) | not run (fail-fast) | net −$13.1k ≤ 0 (2017 −$4.4k, 2018 −$1.1k, 2019 −$5.4k, 2020 −$13.2k, 2021 +$4.0k, 2022 +$6.9k) | P F F F – F | **FAIL → dead** | 440 s / 3.0 GB |
| 16 | ENS_X | `5ec15a85daf0` | 478: 379 L (+$31.9k) / 99 S (−$16.0k) | 0.28 | 0.10 | 1.6 % / 0.56 (β 0.02) | not run (fail-fast) | max 2019 84 % (2017 −$1.3k, 2018 −$1.5k, 2019 +$9.1k, 2020 +$8.2k, 2021 −$0.9k, 2022 −$2.8k) | P F F P – F | **FAIL → dead** | 170 s / 2.9 GB |
| 17 | ENS_A | `bc0847050de7` | 19036: 19036 L (+$12.4k) | 0.20 | 0.06 | −6.6 % / −1.33 (β 0.86) | not run (fail-fast) | max 2020 193 % (2017 +$5.4k, 2018 −$13.1k, 2019 +$11.7k, 2020 +$25.2k, 2021 +$13.8k, 2022 −$29.9k) | P F F P – F | **FAIL → dead** | 1,899 s / 3.5 GB |

Column notes. Ensemble rows: "trades" = union of member-sleeve round trips (sleeve-dollar P&L,
not weighted); the yearly book P&L is the ensemble's own equity curve. No screen crashed; no
`leak_protocol` flag (max screen Sharpe 0.34, P09). Peak RSS ≤ 4.0 GB. `trdl runs verify`: ok
after the last screen.

## Outcome (2026-12-19 22:20 UTC)

- **17 of 17 pre-registered screens run (13 candidates + 4 ensembles); 0 pass S1–S6.** Every
  candidate and ensemble is dead per §5.1. P14 was declared, not run (0 trials).
- **S3 (NW alpha t ≥ 1.5) failed for all 17**: the best alpha t is 0.95 (P02). S2 (Sharpe ≥
  0.5) failed for all 17: the best Sharpe is 0.34 (P09), then 0.31 (P08). The hedges worked as
  designed: every market-neutral book has |β| ≤ 0.17; ENS_A (Phase-1 long-only) has β 0.86 and
  α t −1.33, as §3 predicted.
- Closest to passing: P08 (residual momentum, vol-targeted) failed only S2 (0.31) and S3 (t 0.77).
  It passed S4, S5 (97 %, K 200) and S6 (2020 44 %). P04, its unscaled twin, failed S2/S3/S4/S6.
- **§5 program rule 4 applies: all 17 screens done with zero passers ⇒ stop and report "Phase 2
  null".** No stage-2 full eval, no C13 minute check, no freeze, unlock or holdout was run.
  No candidate is ready for freeze. There is no Phase 3 without an explicit recorded decision.
- Related pairs (for the final report): H10 Sharpe 0.38 / P11 0.18 (both fail S3);
  H11 −0.19 / P12 −0.41; H13 0.16 / P13 −0.07.
- **Trial count: N_raw 100 → 117** (17 Phase-2 screens; 85 tooling + 15 Phase-1 + 17 Phase-2).
  `trials status`: N_eff 2.99; robust SR0 hurdle 0.911 annualised (V[SR] at its 1/T floor).
  The cap of 200 was not approached.

## Notes and observations (no bug found)

- **O1 — 30 % stops dominate the stock long/short books.** In P06, 30 % stops and stop-gaps
  cost −$161k gross, against +$94k from rebalance exits. 208 of the 629 short trades ended at a
  stop (−$132.5k). Spot checks (AES short 2018-01-03, entry 10.84 → stop 14.12 = +30.3 %;
  IMMU, ENPH and BYND stop-gaps) match the rule as written: the hold_rank 80 buffer keeps shorts
  for many months, so a +30 % adverse drift is common. This is a property of the
  pre-registered design (the stop was fixed "for crash protection, never swept"), not an
  engine bug. Any future redesign is a new hypothesis.
- **O2 — short legs lose across the factor books.** The short leg lost in P01, P02, P03, P05,
  P06, P07 and P13 (P08 short +$3.3k is the exception). 2017–2022 was a strong, low-quality-led
  bull market, and the short legs also carry borrow and dividends. That matches the "Against"
  notes in §2 (the value drawdown and the 2020 junk rally). It is reported, not acted on.
- **O3 — fail-fast leaves S5 unmeasured for screens 6–17.** Those verdicts are FAIL on S1–S4/S6
  alone, which is sufficient (D-081). It means no random-entry percentile exists for those rules.
- **O4 — ensemble registration (E602)** is a required step that the pre-registration did not
  mention. See the note above; no trial was consumed.
