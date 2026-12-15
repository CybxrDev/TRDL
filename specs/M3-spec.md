# M3 spec — honest evaluation harness

Authoritative inputs: `docs/DECISIONS.md` (esp. D-005..D-007, D-019d/h, D-022..D-024), `specs/M1-spec.md`, `specs/M2-spec.md`.

Goal: given a rule (M2) decide, with numerically stated criteria, whether it has an edge that is **not luck, not overfit, not a cost/delisting artefact, not just market beta** — using only development + validation data — and then run the single locked-holdout confirmation. A pretty equity curve that fails any criterion is reported as a failure.

Out of scope: dashboard (M6), SEC data (M4), minute data (M5), portfolio-of-rules combination (v2).

---

## 1. Package layout

```
src/trdl/eval/
  metrics.py       # pure: returns/equity/trades -> Metrics (§4)
  stats.py         # pure: SR SE, PSR, DSR, bootstrap CIs, Holm/Bonferroni, NW alpha
  trials.py        # global trial registry from the run log: N_raw, N_eff, V[SR], hurdle
  runner.py        # Evaluator: cached panels, runs, variants, run_kind logging
  baselines.py     # SPY buy&hold, EW-universe index, random_select / random_timing
  walkforward.py   # anchored + rolling WF with in-sample param selection
  stability.py     # parameter neighbourhood sweep, surface, score, fragility
  regimes.py       # per-year, bull/bear, vol-regime splits
  verdict.py       # criteria C1..C12, H1..H3 (§9)
  report.py        # eval report md/json/csv
  holdout_flow.py  # freeze -> unlock -> single holdout eval -> final report
  spa.py           # optional: White's Reality Check / Hansen SPA
src/trdl/safeguards/runlog.py   # hash chain, run_kind, evals table, verify
```

## 2. Periods and samples

- **R (research sample)** = dev ∪ val = 2016-12-08 .. 2024-12-31 (D-005; resolved via `resolve_period` with custom bounds named `research`; never touches holdout).
- Every evaluation reports dev, val and R separately; criteria use R unless stated. WF, stability, baselines run inside R only. The runner calls `resolve_period` and refuses any period with `touches_holdout` (raises `HoldoutError`) outside `holdout_flow`.
- **H (holdout)** = 2025-01-01 .. data end (2026-12-04, D-028); only via §10.

## 3. Run log extensions — D-024 and trial accounting

Schema migration (idempotent `ALTER TABLE … ADD COLUMN IF NOT EXISTS`; DuckDB):

`runs` + columns: `seq BIGINT` (monotonic, assigned inside the existing fcntl lock = max+1), `run_kind VARCHAR` (default `backtest`), `eval_id VARCHAR NULL`, `counts_as_trial BOOLEAN`, `rule_body_hash VARCHAR NULL`, `prev_row_hash VARCHAR`, `row_hash VARCHAR`.
`holdout_unlocks` + `seq`, `prev_row_hash`, `row_hash`.
New table `evals`: `seq, eval_id, created_at_utc, eval_kind (research|holdout), strategy_hash, rule_body_hash, display_name, verdict, report_sha256, n_trials_raw, code_git_sha, code_dirty, prev_row_hash, row_hash`.
New table `meta(key, value)`: `chain_migrated_at_utc`, `schema_version`.

- `row_hash = sha256(canonical_json({every column except row_hash}))` with timestamps as ISO-8601 UTC and dates ISO; chain per table in `seq` order; genesis `prev_row_hash = "0"*64`.
- Migration of an existing DB: rows get `seq` in `(started_at_utc, run_id)` order and are chained once; `meta.chain_migrated_at_utc` set. `verify` reports how many rows predate the migration (their content before migration cannot be proven).
- `run_kind` ∈ `backtest | sweep | wf_is | wf_oos | wf_summary | variant | baseline | holdout | holdout_baseline`. `counts_as_trial` is set by the API from `run_kind` (§5), never by callers.
- `trdl runs verify [--deep]`: recompute every row hash and chain link for all chained tables; report the first broken `seq` per table; `--deep` also recomputes `results_hash` from each run dir's `trades.csv`/`equity.csv` and checks `report_sha256` of evals. Exit 0 ok, 4 on any mismatch.
- Still no update/delete API. Existing `trial_number` per family kept (informational, D-023).

## 4. Metrics — pure functions

Inputs: `equity` frame (`session, equity, cash, positions_value, gross_value, net_value`), trades (`TradeRecord`s), costs totals, events. Daily simple returns `r_t = E_t/E_{t−1} − 1` over the run's sessions (first session return = vs `initial_cash`). Annualisation 252. Risk-free = 0 (assumption, labelled; no T-bill data yet).

| metric | definition |
|---|---|
| `total_return` | `E_T/E_0 − 1` |
| `cagr` | `(E_T/E_0)^(252/T) − 1`, T = sessions |
| `vol_ann` | `std(r, ddof=1)·√252` |
| `sharpe` | `mean(r)/std(r)·√252`; std 0 → null |
| `sharpe_daily`, `skew`, `kurt` (non-excess), `T` | inputs for PSR/DSR (stored in `metrics_json`) |
| `sortino` | `mean(r)/sqrt(mean(min(r,0)²))·√252` |
| `max_dd`, `max_dd_sessions`, `calmar` | peak-to-trough on E; longest underwater span; `cagr/|max_dd|` |
| `exposure_gross`, `exposure_net` | mean of `gross_value/E`, `net_value/E` |
| `turnover_ann` | Σ traded notional (entries + exits) / (2·mean E) × 252/T |
| trade stats | n, win rate, avg win, avg loss, payoff, profit factor, expectancy/trade, median & mean hold sessions, max consecutive losses, top-10-trade share of net P&L |
| `cost_drag_ann` | `cagr(gross variant) − cagr(net)` (gross = `cost_multiplier=0` variant) |
| `cost_2x` | Sharpe/CAGR of the `cost_multiplier=2` variant |
| `delist_sens` | Sharpe/CAGR with `haircut_unknown = 1.0` (shorts: cover ×2.0), plus count & P&L of affected trades (D-019d) |
| `per_year` | per calendar year: return, Sharpe, max_dd, n_trades, net P&L share |

All metrics are pure functions of the frames, deterministic, and unit-tested against hand-computed values on tiny series.

## 5. Trial accounting — D-023

- **Counted trial** = a distinct `strategy_hash` with ≥ 1 `ok` run where `counts_as_trial` is true. `counts_as_trial` is true for `backtest`, `sweep`, `wf_summary`; false for `wf_is`, `wf_oos` (inside one WF procedure, represented by its single `wf_summary` row whose hash = `sha256(rule_body_hash, grid, wf config)`), `variant` (same strategy, different engine assumptions), `baseline*`, `holdout*`.
- `N_raw` = count of counted trials, **global across families** (D-023). Re-running an identical hash does not increase N; any param change does.
- `V[SR]` = sample variance of `sharpe_daily` over the latest `ok` counted run of each trial (any non-holdout period), floored at `1/T` where T = sessions of the sample being judged (the sampling variance of an SR estimate under the null). Fewer than 2 trials → floor.
- `N_eff` (informational): participation ratio `(Σλ)²/Σλ²` of the correlation matrix of trials' daily returns on their common sessions (from each run dir's `equity.csv`, latest run per trial, aligned on R sessions; trials with < 250 common sessions excluded). Reported next to `N_raw`; **the verdict uses `N_raw`**.
- `trdl trials status`: `N_raw`, `N_eff`, `V[SR]`, and the current annualised SR hurdle `SR0·√252` for T = R's sessions (so the user sees the bar rising).

## 6. Statistics — pure, scipy/numpy

Let `SR` = daily Sharpe, `γ3` skew, `γ4` non-excess kurtosis, T observations.

- **SR standard error (Mertens/Lo):** `σ(SR) = sqrt((1 − γ3·SR + (γ4−1)/4·SR²)/(T−1))`.
- **PSR(SR*)** = `Φ((SR − SR*)/σ(SR))` (Bailey & López de Prado 2012).
- **DSR** (Bailey & López de Prado 2014) = `PSR(SR0)`, `SR0 = sqrt(V[SR])·((1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)))`, γ = 0.5772156649 (Euler–Mascheroni); N = 1 ⇒ SR0 = 0.
- **p-values:** one-sided `p = 1 − PSR(0)`; **Holm** step-down and **Bonferroni** across the candidates reported together (final report, §10), α = 0.05.
- **Bootstrap CIs:** circular block bootstrap of daily returns, block length 21 sessions, B = 2000, percentile 2.5/97.5 for Sharpe, CAGR, max_dd; RNG `numpy.random.Generator(PCG64(seed))`, `seed = int(sha256(f"{strategy_hash}|{period}|bootstrap").hexdigest()[:16], 16)`.
- **Alpha vs benchmark:** OLS `r_t = α + β·r_SPY,t + ε` on daily returns; Newey–West HAC SE with 10 lags; report annualised α (`252·α`), β, t(α).
- Tests: PSR/DSR vs values computed independently in the test from the formulas (scipy.stats.norm), monotonicity (DSR ↓ in N, ↑ in T), `DSR(N=1) == PSR(0)`; bootstrap determinism (same seed → identical CI) and coverage sanity on i.i.d. normal data (95 % CI covers true SR in 90–99 % of 200 simulated series, slow-marked); NW SE vs a hand-coded reference on a tiny series. If the implementer reproduces the papers' numerical examples, inputs must be copied from the paper with a citation in the test docstring — never from memory.

Hurdle intuition (documented in report): with V at the floor, T ≈ 2,030 sessions (R), N = 100 ⇒ SR0 ≈ 0.89 annualised; N = 1,000 ⇒ ≈ 1.15.

## 7. Evaluator

```python
class Evaluator:
    def __init__(self, rule_path, settings, cfg: EngineConfig, eval_id: str, runlog): ...
    def run(self, params: Mapping, period: PeriodSpec, *, run_kind: str, variant: Mapping | None = None) -> RunOutcome
```
- `RunOutcome` = run_id, metrics (§4), daily returns Series, trades, events.
- **Panel cache:** `prepare()` output per (`rule_body_hash`, feature-affecting params, data snapshot hash, chunk year, warmup) cached as Parquet under `data/cache/panel/` (gitignored; never under raw root). Params that only affect exits/sizing/portfolio (determined from the DAG: params not referenced by any panel node) reuse the cached panel. Cache key mismatch → recompute; corrupt file → recompute + warning.
- **Variants** reuse the panel: `cost_multiplier ∈ {0, 2}` (new `EngineConfig.cost_multiplier: float = 1.0` scaling half-spread, slippage, impact, commissions, sell fee and borrow fee), `haircut_unknown = 1.0` (short cover ×2.0). Logged as `run_kind=variant`.
- **Targets:** one dev-period simulation with a warm panel cache ≤ 30 s on the full market; peak RSS < 3 GB. Optional `--workers K` (default 1, max 3 on 8 GB) using processes; results identical to K=1 (tested).
- Every run goes through `run_backtest` (holdout guard, run log, artifacts). Runs inside one evaluation share `eval_id`.

## 8. Evaluation components

### 8.1 Baselines — identical period, universe, costs
- **SPY buy-and-hold:** buy SPY (PIT ticker → sid) at the first session's open with T1 costs, hold, dividends reinvested via `close_tr`, sell at the last close with costs. Analytic (no engine) — tested against an engine run on a fixture.
- **EW-universe index:** daily mean total return of the rule's universe members as of t−1 (gross of costs; labelled "index, gross"), plus the same with an estimated cost drag = monthly 100 % turnover × the members' mean tier cost.
- **Random entries** (through the engine, same sizing caps, same costs, run_kind `baseline`), K ≥ 200 seeds (fewer allowed for exploration but then C5 = "insufficient"):
  - `random_select`: for every filled strategy trade j (signal session s_j, realised holding sessions h_j, position fraction f_j = entry notional / equity at s_j), the random portfolio signals at s_j a uniformly random sid from the universe at s_j that it does not hold; exit by per-row `max_hold = h_j` only (no stops/targets); size f_j. Rebalance-mode rules: at each rebalance session pick `top_n` random universe members and exit/replace on the same schedule.
  - `random_timing`: same count of trades, signal sessions drawn uniformly without replacement from R's sessions (weighted by universe size > 0), random sid, h_j and f_j matched by trade order.
  - Seeds: `seed_i = int(sha256(f"{strategy_hash}|{period}|{kind}|{i}").hexdigest()[:16], 16)`, PCG64. Same inputs ⇒ identical baseline distributions.
  - Report: strategy percentile among seeds for Sharpe and total return (`(#<) + 0.5·(#=)) / K`), seed distribution quantiles (5/25/50/75/95).

### 8.2 Walk-forward — inside R only
- **Rolling:** IS = 3 calendar years, OOS = next calendar year, step 1y ⇒ OOS years 2020, 2021, 2022, 2023, 2024 (first IS starts 2016-12-08). **Anchored:** IS = R start .. Dec 31 before the OOS year; same OOS years.
- **Selection in IS:** grid = cartesian product of declared param grids; if > 64 points, thin each dimension deterministically (keep every k-th value incl. the default, smallest k per dimension such that the product ≤ 64, dimensions thinned in name order). Objective = IS Sharpe among points with ≥ 30 IS trades; tie → nearest to defaults (L1 in grid steps), then lexicographic. No eligible point ⇒ fold OOS = cash (return 0), flagged.
- OOS run per fold uses the chosen params; warmup may read before the OOS start; positions closed `end_of_period` at fold end (documented bias: truncated holds).
- Outputs: per fold (chosen params, IS Sharpe, OOS Sharpe/return/trades), concatenated OOS daily return series ⇒ `wf_sharpe`, `wf_efficiency = OOS Sharpe / mean IS Sharpe`, positive-fold count, chosen-param stability (how often each param's choice changes). Rules with no declared ranges: fixed-param per-fold OOS performance only.
- Logging: IS runs `wf_is`, OOS `wf_oos`, one `wf_summary` row (counted trial; hash per §5).

### 8.3 Parameter-neighbourhood stability — on R
- Neighbours of the centre (default or given params): for each declared param, ±1 and ±2 grid steps one-at-a-time (clipped to range, duplicates removed); plus, if ≤ 3 declared params, the full ±1 grid (3^k − 1 points). Each point is a `sweep` run (counted trial — the researcher sees them).
- Surface CSV: params, Sharpe, CAGR, max_dd, n_trades, exposure. Markdown: one-at-a-time curves per param + 2-D heat table for the first two params.
- `stability_score` = fraction of neighbours with Sharpe ≥ max(0, 0.5·Sharpe_centre). `median_ratio` = median neighbour Sharpe / centre Sharpe.
- **Fragile** iff score < 0.7, or any ±1-step neighbour has Sharpe ≤ 0, or median_ratio < 0.5. **Isolated peak** warning iff centre Sharpe exceeds every neighbour and exceeds the neighbour median by > σ(SR) annualised.

### 8.4 Regimes
- Labels at t (for reporting only, from data ≤ t−1): **bull** iff SPY total-return close at t−1 > its 200-session SMA at t−1, else **bear**; **high-vol** iff SPY 21-session realised vol at t−1 > its trailing 252-session median, else low-vol.
- Per regime: sessions, strategy return (compounded over regime sessions), Sharpe, exposure, share of total P&L; per calendar year table (from §4). Warning if > 80 % of net P&L comes from one regime label or one year.

## 9. Verdict — explicit criteria

Computed on R, net of default costs, default engine config. Verdict `PROMISING` iff every criterion passes; otherwise `REJECT` with the failing criteria listed first. "insufficient" counts as fail.

| id | criterion | threshold |
|---|---|---|
| C1 | sample size | ≥ 100 round trips in R and ≥ 25 in val |
| C2 | performance | Sharpe(R) ≥ 0.5, CAGR(R) > 0, Sharpe(val) > 0 |
| C3 | deflated Sharpe | DSR(R; N_raw global, V[SR] §5) ≥ 0.95 |
| C4 | bootstrap | lower 2.5 % bound of Sharpe(R) CI > 0 |
| C5 | random entries | Sharpe percentile ≥ 95 % vs `random_select` AND vs `random_timing`, ≥ 200 seeds each |
| C6 | not just beta | annualised α vs SPY > 0 with NW t(α) ≥ 2.0 |
| C7 | walk-forward (rolling) | `wf_sharpe` ≥ 0.3, `wf_efficiency` ≥ 0.5, ≥ 3 of 5 OOS folds with positive return |
| C8 | stability | ≥ 1 declared param range, not fragile (§8.3) |
| C9 | costs | at 2× costs: Sharpe(R) > 0 and CAGR(R) > 0 |
| C10 | delisting | with unknown-delisting sensitivity (§4): Sharpe(R) > 0 |
| C11 | concentration | no calendar year > 50 % of net P&L; top-10 trades < 50 % of net P&L; positive net P&L in ≥ 50 % of calendar years |
| C12 | regimes | informational: warnings only (§8.4) |

Report also shows: anchored WF (informational), EW-universe and SPY comparisons, `N_eff` DSR, isolated-peak warning, cost-tier/borrow assumptions, delisting counts, universe exclusions. A result that passes everything with Sharpe(R) > 3 gets a mandatory **"too good — check for a leak"** banner (D-065) listing the T-LA tests to re-run.

Thresholds live in one frozen dataclass `VerdictCriteria` (serialised into the eval report and `evals` row); changing them requires a new decision entry.

Report (`data/evals/<eval_id>/`): `report.md` (verdict first, then a criteria table with value / threshold / pass, then sections), `report.json` (everything machine-readable, canonical JSON), `surface.csv`, `walkforward.csv`, `baselines.csv`, `per_year.csv`, `regimes.csv`, `rule.trdl` (source), `rule.canonical.trdl`. `report_sha256` stored in `evals`.

## 10. Holdout workflow — D-006, D-022

1. **Freeze:** `trdl rule freeze FILE [--param …] --eval EVAL_ID` requires an `evals` row with verdict `PROMISING` for the same `strategy_hash` (else refuse; `--force-reason TEXT` allowed, recorded and shown in the final report as "frozen despite verdict X"). Writes `data/frozen/<strategy_hash>.json` (canonical_full, source text, resolved params, engine cfg, code git sha, eval_id, verdict, criteria). Refuses to overwrite; file mode read-only.
2. **Unlock:** existing `trdl holdout unlock --strategy-hash H --reason TEXT` (binds hash + git sha; clean tree; once per hash). M3 additionally requires the frozen file to exist.
3. **Holdout evaluation:** `trdl eval holdout H` — loads only the frozen file (not the live rule file); verifies its content hash == H; runs exactly one strategy run on H (`run_kind=holdout`), the cost/delist variants and baselines derived from that single run (`holdout_baseline`, ≥ 200 random_select seeds + SPY) under the same unlock. A second `eval holdout` for H is refused (D-022).
4. **Holdout verdict:** `CONFIRMED` iff H1 holdout CAGR > 0 and Sharpe > 0; H2 `(Sharpe_R − Sharpe_H)/σ_ann(SR_H) < 1.645` (holdout not significantly worse than research); H3 holdout Sharpe percentile vs random_select ≥ 75 %; else `FAILED_HOLDOUT`. Holdout results never feed back into criteria tuning; the final report says so.
5. **Final report** (`data/evals/<eval_id>/final.md`): research verdict + all R evidence, holdout results, holdout verdict, trial count at freeze time, unlock row, git sha. For a batch of candidates (`trdl eval final H1 H2 …`): Holm and Bonferroni adjusted p-values (§6, on R) across them.

**Proposed decision:** D-022's "at most ONE ok holdout run per unlock" applies to `run_kind=holdout`; the variants and baselines in step 3 are derived from that run and logged as `holdout_baseline` under the same unlock.

## 11. CLI

```
trdl eval run FILE [--param k=v …] [--seeds 200] [--skip wf,stability,baselines] [--workers K]   # full research eval, prints verdict + report path
trdl eval walkforward FILE [--mode rolling|anchored]
trdl eval stability FILE [--param …]
trdl eval baselines FILE [--param …] [--seeds K]
trdl trials status
trdl rule freeze FILE [--param …] --eval EVAL_ID [--force-reason TEXT]
trdl eval holdout STRATEGY_HASH
trdl eval final STRATEGY_HASH [...]
trdl runs verify [--deep]
```
Exit codes: M1 §14, plus 5 = verdict REJECT / FAILED_HOLDOUT (so scripts can branch; still a successful evaluation).

## 12. Tests

| id | test |
|---|---|
| T-RL-CHAIN-1 | chain built on append; editing any column of any row via raw SQL → `verify` exit 4 naming the first broken seq; deleting a row detected; migration of a pre-M3 DB chains existing rows and records `chain_migrated_at_utc` |
| T-RL-CHAIN-2 | `counts_as_trial` derived from `run_kind`; callers cannot set it |
| T-MET-1 | every §4 metric vs hand computation on ≤ 10-session series; empty/zero-trade runs give nulls not crashes |
| T-STAT-1 | PSR/DSR/SR-SE formulas, monotonicity, N=1 identity; Holm/Bonferroni on textbook p-value vectors; NW alpha reference |
| T-STAT-2 | bootstrap deterministic per seed; coverage sanity (slow) |
| T-TRIAL-1 | N_raw global across families; duplicates by hash not double counted; variants/baselines/wf_is excluded; V floor; N_eff on synthetic correlated returns (identical trials → N_eff ≈ 1) |
| T-CACHE-1 | exit-only param change reuses the panel (no `prepare` call); feature param change recomputes; results identical with and without cache |
| T-BASE-1 | random_select matches trade count, signal sessions, hold lengths and fractions; deterministic per seed; random_timing count matched; SPY analytic == engine on fixture |
| T-WF-1 | fold boundaries exactly as §8.2 for both modes; IS selection objective/tie rules; OOS never reads after its end (store guard); no fold touches holdout |
| T-STAB-1 | neighbour generation (clipping, duplicates, 3^k grid); score/fragile/isolated-peak on a hand-built surface |
| T-REG-1 | regime labels use only t−1 data (truncation test); per-regime return compounding |
| T-VER-1 | each criterion flips the verdict at its threshold (boundary tests); too-good banner |
| T-HO-FLOW-1 | freeze refuses non-PROMISING without reason; frozen file immutable; holdout eval refuses without unlock, with dirty tree, with mismatched content hash, and on second attempt; baselines logged as `holdout_baseline` |
| T-SANITY-1 | **planted edge:** synthetic market where a rule-detectable pattern yields +x bps next day; the matching rule gets C2/C5/C7/C8 passing and DSR > 0.95 at small N |
| T-SANITY-2 | **pure noise:** random-walk market; sweep 50 parameter variants of a rule; the best variant's Sharpe looks positive but the verdict is REJECT (C3 and/or C5, C7) |
| T-SANITY-3 | **beta only:** strategy = always long the market proxy; C6 fails |
| T-E2E-M3 | `trdl eval run` on the synthetic fixture produces all report files; `trdl runs verify --deep` passes afterwards |

Lint and suite-time rules as M2; slow tests marked `@pytest.mark.slow` and excluded from default `pytest -q`.
