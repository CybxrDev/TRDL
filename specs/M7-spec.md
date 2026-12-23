# M7 spec — expressiveness (gaps G1–G8, G10, G11)

Authoritative inputs: `docs/DECISIONS.md` (esp. D-023, D-025, D-031, D-034, D-037, D-043/D-044, D-047, D-048, D-056, D-057, D-059, D-061, D-065, **D-066**), `specs/STRATEGY_SEARCH.md` §3 (gap table), `specs/M2-spec.md` (grammar, §6 price space, §8 protocol, §9 engine), `specs/M4-spec.md` §6.5/§7 (XBRL, events), `specs/M5-spec.md` (minute mode).

**Goal.** Before the first strategy-search screen (D-066), make the language and engine express what the pre-registered candidates and the literature need: sector data and grouping (G1), long and short legs in one rule (G2), a beta hedge (G3), weights by expression and re-weighting (G4), portfolio volatility targeting (G5), fills at the next close (G6), pre-registered ensembles that count as one trial (G7), split-adjusted share counts (G8), calendar-month returns (G10) and more XBRL concepts (G11).

**Out of scope.** G9 (Form 4 history before 2015, routine insiders), G12 (index membership), G13 (already built: `eval/screen.py`). Also out of scope: a same-day MOC order whose signal is computed from a 15:45 snapshot. STRATEGY_SEARCH G6 sketched that design; it needs a second feature set, and any leak of the closing print would be silent. G6 here is the honest next-close fill. Also out: an `exit_short` section (one `exit` serves both legs, mirrored), and optimised ensemble weights.

**Non-negotiables.**
1. **Hashes are stable.** Every `rule_body_hash` and every `strategy_hash` of an existing rule is unchanged at the default engine config. That covers `rules/examples/*.trdl`, the 18 STRATEGY_SEARCH texts and every rule already in the run log. New syntax appears in the canonical form only when it is written and differs from its default. New `EngineConfig` fields enter the hash only when they differ from their default (§1.2).
2. **No lookahead.** Every new value at (sid, t) uses only bars ≤ t, filings with `available_session ≤ t`, and corporate actions with ex-date ≤ t. Every new engine decision made at the close of t uses only the state and data of sessions ≤ t, and fills at t+1. Each feature gets a truncation-invariance test (T-LA-M7, §11).
3. **Determinism** (D-047). Every iteration is over sorted keys or rank order, and no floating sum depends on dict order (use `math.fsum` over sorted keys).
4. **Conservative costs.** Every new trade type (resize, hedge, next-close fill, sleeve rebalance) pays costs at least as large as an M1 open fill of the same size. Every new assumption is labelled in the report's assumptions block.

---

## 1. Hash stability and protocol plumbing

### 1.1 DSL syntax compatibility
- New function arguments use `Arg(omit_default=True)` (event-function mechanism). The canonical form drops them at their default.
- New `portfolio`/`universe`/`size` keys are `None` in `desugar` unless written. `_sections` prints only non-`None` keys. A key written with its default value is dropped by `desugar`, so `reweight: no` hashes the same as omitting it.
- New sections (`entry_short`) are printed only when present.
- `direction:` keeps printing `long` or `short` as today. The new value `long_short` is printed only for two-sided rules.
- New keywords are **contextual**: they are recognised only in the key position where they are valid. They are never added to the lexer's global keyword list, so a param or identifier named `hedge`, `ratio` or `by` in an existing rule keeps parsing.

### 1.2 Engine-config hash
- `strategy_hash` currently hashes `asdict(engine_cfg)`.
- M7 replaces this with `engine_cfg_for_hash(cfg)`, which equals `asdict(cfg)` minus every field listed in `config.HASH_OMIT_IF_DEFAULT` whose value equals the dataclass default.
- Every field M7 adds to `EngineConfig` must be listed there; an import-time check raises if one is missing.
- Fields that existed before M7 are never listed there.

### 1.3 Panel protocol v3
`PANEL_COLUMNS` is unchanged. Optional **extension columns** are present iff the strategy's specs ask for them; `validate_panel` checks for them by spec:

| column | dtype | present when | meaning (value at the signal close t) |
|---|---|---|---|
| `c_s` | Boolean | `direction == "long_short"` | short-side candidate: `u ∧ entry_short.when` |
| `e_s` | Boolean | same | `c_s` and within the short `top N` |
| `score_s` | Float64 | same | short-side score (lower = better), null unless `c_s` |
| `weight` | Float64 | `SizingSpec.kind == "weight"` | raw weight input (> 0, finite), else null |
| `grp` | Int64 | `PortfolioSpec.max_per_group` set | group key (e.g. `sic2`), null = own singleton group |
| `beta_h` | Float64 | `PortfolioSpec.hedge` set | `beta(n)` of the sid vs the hedge instrument, null allowed |

Spec dataclasses gain fields. All are defaulted, and every default reproduces M2 behaviour:
- `PortfolioSpec`: `direction` adds `"long_short"`; `max_short_positions: int|None` (None → `max_positions`); `top_n_short`, `hold_rank_short: int|None`; `net_target: float=0.0` (long_short only); `reweight: bool=False`; `reweight_band: float=0.20`; `max_per_group: int|None`; `execution: "next_open"|"next_close" = "next_open"`; `exit_execution` (None → same as `execution`); `hedge: HedgeSpec|None`; `vol_target: VolTargetSpec|None`.
- `SizingSpec.kind` adds `"weight"`.
- `PanelContext` gains `splits: pl.DataFrame|None` and `suspects: pl.DataFrame|None` (§8).
- `HedgeSpec(ticker, ratio: "beta"|float, band=0.02)` and `VolTargetSpec(target, window, min_obs)` validate themselves.

The legacy adapter and every existing strategy emit no extension columns and stay valid.

---

## 2. G1 — Sector / industry

### 2.1 Data and point-in-time rule
- **History source.** DERA Financial Statement Data Sets. Each quarterly zip contains `sub.txt`, with one row per XBRL submission: `adsh, cik, sic, form, accepted, …`. M4 §1 lists the source and gives the size as ~124 MB per quarter.
  - Quarters 2015q1..latest are fetched **one at a time** with the EDGAR client, with the disk guard and the declared UA.
  - Only the `sub.txt` member is read in-zip and stored verbatim, gzip-compressed, under `data/raw_api/sec/fsds/<q>/sub.txt.gz`. The zip's URL, size and sha256 are recorded in the manifest, and the zip is then deleted. This is re-downloadable (data rule 5). The deviation from D-002 "store verbatim" is proposal P-M7-2.
- **`edgar/sic_history.parquet`** has columns `cik, sic, adsh, available_session, src_q`.
  - `available_session` comes from the filing index for that accession: the latest acceptance, plus D-056's +5 h when unverified, mapped through `timing.available_sessions`.
  - When the accession is missing from the index, use `sub.txt accepted` with the D-056 +5 h, which can only delay availability. Rows with a null or `0000` SIC are dropped and counted.
- **As-of rule (normative).** `sic(sid, t)`:
  1. Map the sid to its point-in-time CIK at t (provider `_cik_at`; no CIK → null).
  2. Look for the SIC of that CIK's latest `sic_history` row with `available_session ≤ t` (ties: later acceptance, then `adsh`). If found, use it with basis `pit`.
  3. Otherwise use the CIK's earliest later history row, or failing that `companies.sic` (today's value). Basis is `hindsight`.
  4. Otherwise null.
- **Without FSDS.** If FSDS has not been ingested, every non-null SIC is basis `hindsight`. Runs still work, and the report says so.
- **Truncation invariance.** It holds for `pit` rows by construction. Hindsight values are by definition not truncation-invariant; the test asserts that equality holds on `pit` rows and that each `hindsight` row is flagged.

### 2.2 DSL
| syntax | dim | meaning |
|---|---|---|
| `sic` | number | 4-digit SIC at t (as-of rule above), null if unknown |
| `sic2`, `sic3` | number | `floor(sic/100)`, `floor(sic/10)` |
| `coalesce(x, y)` | dim x (= dim y) | `x` if not null else `y` (elementwise; lets `not coalesce(sic2 == 60, false)`-style filters keep unknown-SIC names deliberately) |
| `percentile(x, by=g)`, `rank(x, by=g)`, `xs_zscore(x, by=g)`, `xs_mean(x, by=g)`, `xs_median(x, by=g)`, `universe_count(by=g)` | as today | computed within each group of equal `g` over the same set as today (base set in `where`, universe elsewhere); rows with null `g` → null; group-size rules as today per group (`percentile` m = 1 → 0.5, `xs_zscore` m < 3 → null) |
| `universe: sic_hindsight: no` | — | rows whose SIC basis is `hindsight` get `sic/sic2/sic3 = null` (strict mode). Default `yes` (omitted) |
| `portfolio: max_per_sector: N` + optional `sector_key: sic2` (default `sic2`; allowed `sic`, `sic2`, `sic3`) | — | at most N held + pending positions per group (per side for `long_short`) |

- **`by=` argument.** A keyword-only `expr` argument with default `0` and `omit_default=True`, so `percentile(x)` keeps its canonical text. Any constant `by` means one group. `g` must be dimension `number`, must not contain cross-sectional calls or position state (E403-style error E410 below), and is compared after `round()` to an integer key. `by` is not limited to SIC: `by=month` or `by=if_else(close > sma(200), 1, 0)` are legal.
- **Registry.** `sic`, `sic2` and `sic3` are bare identifiers in category `event`, supplied by `EdgarEventProvider.values("sic", {"level": 4|2|3, "hindsight_ok": bool}, keys)`. The compiler routes event identifiers like event calls (`_event`) and counts hindsight rows (§2.3).
- **`max_per_sector`** un-reserves the M2 E305 key and maps to `PortfolioSpec.max_per_group`. The compiler emits `grp` = the `sector_key` expression. The engine applies the cap during selection (§5.2), in signal mode as well as rebalance mode. A sid's group is frozen at its entry signal.
- **Error codes.** E410: `by=` contains a cross-sectional call or position state.

### 2.3 Reporting
`CompiledPlan.data_notes: Counter` gains `sic_rows_pit`, `sic_rows_hindsight` and `sic_rows_null` over own-session universe rows. `run_backtest` copies `data_notes` into `metrics["data_notes"]`. Whenever the rule uses SIC and `hindsight > 0`, the summary carries an assumption line: "SIC: x % of universe rows use hindsight (current) SIC".

---

## 3. G2 — Long and short in one rule

### 3.1 Syntax
```
direction: long_short
entry:
  when: true
  rank: return(252) - return(21) desc top n
entry_short:
  when: true
  rank: return(252) - return(21) asc top n
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: n           # long side
  max_short_positions: n     # short side (default = max_positions)
  rebalance: monthly
  max_gross: 200%            # default for long_short only (P-M7-3)
```
- `entry_short` has the same shape as `entry` (`when`, optional `rank … top N`). It is legal only with `direction: long_short`, and `long_short` requires it (E311). The `rank` order is explicit; the short side is never inferred by mirroring.
- `exit`, `size` and the exit keys apply to both legs. Price levels are mirrored for shorts exactly as in M2 §9.4, and `gain` is sign-correct per leg.
- `hold_rank` applies per side. The new keys `hold_rank_short` (default = short `top`) and `max_new_per_day` cap the total across both sides.

### 3.2 Engine semantics
- Long and short legs are selected independently from `(c, e, score)` and `(c_s, e_s, score_s)`. In signal mode each leg has its own slots; in rebalance mode each leg runs its own `hold_rank` buffer.
- **Side conflict.** A sid SELECTED on both legs at t (after each leg's ranking, slots and group caps) is dropped from both (event `side_conflict`); the freed slots are not refilled. Being a candidate on both legs is no conflict (D-077).
  - A sid held on one leg is never entered on the other while it is held or its exit is pending.
  - A held sid whose own-leg rank drops out gets `rebalance_out`. It can enter the other leg at a later rebalance after the exit fills.
  - The portfolio is keyed by sid, so a sid can never hold two positions.
- **Sizing per leg.**
  - `equal weight`: long fraction `1/max_positions`, short fraction `1/max_short_positions`, each times equity at the close of t.
  - `fixed`, `risk` and `target_vol` work as for single-sided rules.
  - `weight by` (§5) normalises each leg separately, to a budget of `max_gross/2` per leg unless `net_target` is set (`net_target: 0%` is the default; long budget `(G+N)/2`, short budget `(G−N)/2`).
- **Shorts as in D-057 / M2 §9.4, unchanged.**
  - Borrow is charged by cost tier at signal (T1 0.5 %, T2 1 %, T3 3 %, T4 8 %/yr). T5/T6 or a price below $5 is `not_shortable`.
  - Shorts pay dividends, receive no rebate, and are covered pessimistically on delisting (×1.30, sensitivity ×2.0).
  - The margin call covers all shorts and blocks new entries that session.
- **Cash.**
  - Short-sale proceeds are credited to cash, and long entries may use them only within `max_gross` (`gross_limited` otherwise).
  - Negative cash is allowed only for `long_short` and is reported as `min_cash`. It is not flagged as an error, but it is still flagged for single-sided rules (D-057).
- **Reports.**
  - Metrics for the combined book, plus `long_leg` and `short_leg` P&L attribution, using per-trade P&L summed by leg and per-session leg value.
  - Gross and net exposure series in `equity.csv`. Total borrow paid.
  - The assumptions block lists the short assumptions once.

### 3.3 Baselines
- `random_select` for `long_short` draws longs uniformly from that session's long candidates `c` and shorts from the short candidates `c_s`. It uses the same per-leg counts and holding periods as the strategy's trades, and the same seeds scheme.
- `random_timing` mirrors this per leg. SPY buy-and-hold stays as the market baseline.
- The report adds a "zero-beta" note: a long_short rule's alpha vs SPY is judged by C6 as usual.

---

## 4. G3 — Beta hedge overlay

### 4.1 Syntax
```
portfolio:
  hedge: SPY                 # PIT ticker of the hedge instrument (default none)
  hedge_ratio: beta(252)     # or a constant number, e.g. 1.0 (default beta(252))
  hedge_band: 2%             # rebalance the hedge only when |target − current| > band·equity (default 2%)
```
### 4.2 Semantics
- **Target at the close of t.**
  - `H*_t = −Σ_i sign_i · |value_i,t| · β_i,t`, summed over open positions not exiting plus pending entries at their target notional.
  - `β_i,t` is `beta(n)` of sid i against the hedge instrument's daily total returns, from bars ≤ t. It is computed by the compiler as panel column `beta_h`, with the same function as `beta(n)` and the benchmark replaced by `hedge`.
  - Null β (fewer than ⌈n/2⌉ aligned pairs, D-041) → β = 1.0, counted as `hedge_beta_default`.
  - A constant `hedge_ratio: c` uses β ≡ c.
- **Rebalancing the hedge.** If `|H*_t − H_t| > band · equity_t`, a hedge order for the difference fills at the next fill point of the rule's `execution` (open or close of t+1), in whole shares of the hedge instrument.
  - If the hedge instrument has no bar that session, the order stays pending (event `hedge_no_bar`).
  - `H` negative is a short of the instrument; `H` positive (a net-short book) is a long.
- **Costs.** The instrument's own tier cost and commission apply, like any order. The short hedge pays borrow at the instrument's tier rate (D-057; SPY is T1 = 0.5 %/yr) and pays its dividends. There is no volume cap issue for T1, but the normal cap applies.
- **Book rules.**
  - The hedge is one engine-internal position (`is_hedge=true`, `reason=hedge`). It is not counted in `max_positions`, and it is exempt from the `max_gross` entry check.
  - It is included in reported gross, net and margin (the margin call covers it like any short).
  - The hedge sid is removed from the strategy's own candidates (event `hedge_instrument_excluded`).
  - At period end it is closed at the last close, like other positions.
- **Reporting.**
  - `equity.csv` gains `hedge_value` and `hedge_pnl_cum`.
  - Metrics are computed for the hedged book (the trial's result) and for an **unhedged attribution**: equity − cumulative hedge P&L including hedge costs. The report labels the attribution "attribution, not a separate run".
  - The hedge's trades are listed in `hedge_trades.csv`, never in `trades.csv`.
- **Lookahead.** β and values come from bars ≤ t; fills are at t+1.

---

## 5. G4 — Weighting by expression and re-weighting

### 5.1 Syntax
```
size: weight by close * shares_outstanding(adjusted=true)     # market-cap weights
size: weight by 1 / volatility(63)                             # inverse-vol
portfolio:
  reweight: yes            # trade continuing positions back to target at each rebalance (default no)
  reweight_band: 20%       # skip a resize whose |Δ value| < band × target value (default 20%)
```
- The `weight by` expression is evaluated at the signal close t. Its dimension must be `number` or `dollars` (E304 otherwise). It is legal only with `rebalance: weekly|monthly`, because normalisation needs the full target set (E312 for daily).
- A null, non-finite or ≤ 0 weight means the sid is not entered (`size_unavailable`), and a held sid with such a weight keeps its current size.
- `reweight: yes` is legal with `equal weight`, `weight by` and `fixed` sizing, rebalance mode only (E312).

### 5.2 Target book (pure, `engine/targets.py`)
- **Inputs at the close of a rebalance session t.** The target set S per leg (continuing holdings that survive `hold_rank`, plus new entries chosen as in M2 §9.3), raw weights `w_i` (weight column or 1 for equal), the leg budget B (fraction of equity), `max_position` m, the vol scale s (§6, default 1), and group caps.
- **Weights.** `f_i = s · B · w_i / Σ_S w`, then a **water-filling cap**: repeatedly clamp `f_i > m` to m and redistribute the excess pro-rata over the uncapped names until no name exceeds m (≤ |S| iterations, deterministic order by sid). If every name is capped, the leftover stays in cash (event `budget_unallocated`).
- **Selection order.** Group caps (`max_per_group`) are applied during selection, before weights: walk candidates in rank order, skip one whose group already holds N (event `sector_limited`), and keep walking. Continuing holdings count toward their group first.
- **Output.** `{sid: target_fraction}` per leg. Functions are pure and unit-tested without the engine.

### 5.3 Engine
- **New entries.** `target_notional = f_i · equity_t`. Existing caps apply (volume, cash, `max_gross`, `max_position`).
- **Re-weighting** (only if `reweight: yes`). For each continuing position, `Δ = f_i · equity_t − value_i,t`. If `|Δ| ≥ reweight_band · f_i · equity_t`, queue a **resize** order for `round_toward_zero(Δ / close_t)` shares.
  - Resizes fill at the next fill point. They fill after exits and before new entries; reductions come before increases (cash first).
  - Costs are the M1 side costs on the traded shares. Increases are capped by the participation cap (excess not filled, event `resize_capped`); reductions are not capped (like exits).
  - A resize never flips the sign of a position and never closes it. A full close is an exit.
- **Portfolio.** `Portfolio.resize(sid, delta_shares, price_raw, costs, session)` updates shares and cash. Realised P&L of a reduction is booked on the trade (average-cost basis). Stops and targets stay anchored to `entry_ref` (D-019b), and the position's `entry_ref` is unchanged.
  - `trades.csv` gains `n_resizes`, `resize_cost`, `max_shares`. The trade's P&L includes all resize cash flows.
  - `resizes.csv` lists every resize: session, sid, shares, price, cost, reason (`reweight` | `vol_scale`).
- **Without `reweight`,** weights drift between rebalances, as M2 §9.3 does today. The `weight` column only sizes new entries.

---

## 6. G5 — Portfolio volatility targeting

### 6.1 Syntax
```
portfolio:
  vol_target: 12% using 63      # annualised target; window in sessions (default 63)
```
Legal only in rebalance mode (E312). It needs `reweight: yes`, or it implies it: the compiler sets `reweight` to true and `check` emits W110 "vol_target re-weights continuing positions". The cap is `max_gross`.

### 6.2 Semantics (only past returns)
- **Unit-gross daily return.** `u_d = PnL_d / G_{d−1}`, where `PnL_d` is the book's P&L on session d after costs and borrow, excluding external cash, and `G_{d−1}` is gross value at the close of d−1. Sessions with `G_{d−1} = 0` are skipped.
- **At the close of rebalance session t:** `σ_t = stdev(u over the last `window` valid sessions ≤ t) · √252` (ddof 1).
  - At least `min_obs = ceil(window/2)` valid sessions are needed; otherwise `s_t = 1.0` (event `vol_scale_warmup`).
  - Otherwise `s_t = min(max_gross / base_gross, target / σ_t)`, where `base_gross` is the unscaled leg-budget sum (e.g. 100 % long-only, 200 % long_short).
- Every input is realised by the close of t (the decision close); the resulting orders fill at t+1. Returns of sessions > t are never read. The state carries a fixed-length deque across chunks, so chunked runs equal one-chunk runs.
- `s_t` multiplies every leg budget in §5.2. Continuing positions are resized (reason `vol_scale`) under the same band rule.
- `equity.csv` gains `vol_scale` and `realised_vol`.
- **Why the unit-gross series.** The equity curve's own vol collapses when the book is in cash, which would push scale to the cap on re-entry. The unit-gross series measures the strategy's risk per unit of exposure (Barroso & Santa-Clara use the unscaled strategy's returns).

---

## 7. G6 — Execution at the next close

### 7.1 Syntax
```
portfolio:
  execution: next_close        # default next_open (omitted from canonical form)
  exit_execution: next_open    # optional; default = execution
```
### 7.2 Semantics
- **Next close.** A decision at the close of t (entries, rule exits, `max_hold` time exits, `rebalance_out`, resizes, hedge orders) fills at the **official close of t+1** (day-bar `close`, which D-055 confirms is the auction close).
  - With no bar at t+1, entries become `unfilled_no_bar` and exits stay pending, as for open fills.
  - **Order within session t+1.** Steps 0–1 (renames, corporate actions); then open-time fills for legs whose execution is `next_open`; then intrabar stops/targets for positions held before t+1; then close-time fills (exits, then resizes, then entries); then the close bookkeeping of step 6. A position entered at the close of t+1 has no intrabar exposure on t+1. Its stop and target levels become active from t+2, measured from `entry_ref` = fill close.
- **`held` and `max_hold`.**
  - `held` counts sessions since the entry fill session, so it is 0 at the close of the fill session.
  - With `execution: next_close` and `exit_execution: next_open`, `max_hold: 0d` is legal (E309 otherwise). It means: exit signal at the close of the fill session, fill at the next open. This is the pure overnight hold (H13's blocked variant).
- **Costs (assumption P-M7-6).**
  - Close fills pay the same tier half-spread and slippage as open fills. No auction discount is claimed: we have no auction data, so this is conservative. Impact and commission are unchanged.
  - Participation cap for close fills: `close_participation` (new `EngineConfig` field, default 0.005 = 0.5 % of ADV, an assumption standing in for "≤ ~10 % of a closing auction of ~5–10 % of daily volume"). Excess is not filled (`close_participation_capped`).
  - All of this is labelled in the assumptions block, and M3's `cost_multiplier` scales it.
- **Splits.** If a split is effective at t+1, the target is converted with the t+1 ratio, as entries are today.
- **Minute mode** (`fill_model=minute`). Close fills use the day-bar close, not minute VWAP. Positions entered at a close skip the minute walk on their entry session. Open-time legs behave as in M5. The D-059 minute check therefore still applies and is meaningful for the open legs.
- **Lookahead.** The signal row of t never contains t+1 values. The fill price is the t+1 close, by design. T-LA-EXE shows that perturbing any bar of t+1 does not change the decisions of t.

---

## 7a. G7 — Pre-registered ensembles

### 7a.1 File format `.trdl-ens` (parsed by `dsl/ensemble.py`, reusing the lexer; never eval)
```
name: passers_equal
members:
  h04 = "rules/search/h04_momentum_regime.trdl" hash "d159ef27418c24c9…809f" params (n = 30, hr = 60)
  h06 = "rules/search/h06_asset_growth.trdl"    hash "76c07fd4f809…0a85"   params ()
weights: equal                 # | inverse_vol using 63 | fixed (h04 = 60%, h06 = 40%)
rebalance: monthly             # sleeve re-weighting: monthly | quarterly | never
```
- `hash` is the member's full 64-hex `rule_body_hash`, and `params` lists **every** param of the member with a value on its grid. Off-grid values, a `range`, or any grid in the ensemble file → E601 "ensemble weights/params may not be swept".
- `fixed` weights are constants that sum to 100 % (±1e-9).
- **Canonical form** (members sorted by id, params sorted, full hashes, normalised weights). `ensemble_hash = sha256(canonical ensemble text)`. Its `strategy_hash = sha256_json({ensemble_hash, member strategy_hashes in id order, engine_cfg_for_hash})`.
- At run time each member file is re-hashed. A mismatch with its declared `hash` aborts the run (E602).

### 7a.2 Trial accounting (normative)
- **Registration.** `trdl ensemble register FILE` appends a row to a new chained table `ensembles(seq, ensemble_hash, canonical_text, registered_at_utc, code_git_sha, prev_row_hash, row_hash)`. The table is append-only and chained like `runs` (D-024). An ensemble hash registers once.
- **One trial.** An ensemble counts as **one** trial only if it is registered and its file (all members, params and weights in one file) is unchanged. Any edit is a new hash: a new registration and a new trial. No other ensemble construction exists: the runner refuses unregistered files, and there is no CLI flag to combine rules ad hoc.
- **Member runs inside an ensemble run** are logged with the new `run_kind = component`, which is not in `TRIAL_RUN_KINDS`. They carry `parent_run_id` = the ensemble run's id. Under a holdout unlock they are logged with the unlock id and stay non-trials.
- **The ensemble's own run** is `run_kind = backtest` (screen/full) or `sweep`/`wf_summary` as appropriate. No grids exist, so stability is N/A: C7/C8 are reported "N/A (no params)". Walk-forward re-uses the fixed members and weights per fold (there is no IS selection), and it is logged as one `wf_summary` trial.
- **Past trials still count.** Members' earlier individual screen or full-eval trials stay counted; the global count only grows (D-023). STRATEGY_SEARCH §4.3 already budgets the ensemble as one trial.
- **Holdout.** The unlock binds to the ensemble's `strategy_hash` (D-006/D-022). The one allowed ok holdout run is the ensemble run; its component runs are `component` rows under the same unlock.

### 7a.3 Semantics (`eval/ensemble.py`)
- **Sleeves.** Each member runs as an ordinary backtest with initial cash `w_k · E0`, so volume caps and commission minimums are realistic per sleeve. All members share the period, data snapshot and engine config.
- **Combination.** Sleeve equity series are combined on the common calendar.
  - Between sleeve rebalances each sleeve compounds on its own (weights drift).
  - At each sleeve rebalance session t (P-7 first session of the month/quarter), sleeve capitals are reset to `w_k,t · E_t`. The transfer pays a cost `Σ_k |Δ_k| · c_k`, where `c_k` is sleeve k's average realised per-side cost in bps over its trades up to t (default 10 bps if it has no trades yet). This is an approximation, labelled as such.
  - Since member sims ran at fixed capital, a sleeve's return series is applied to its reset capital (returns are treated as scale-invariant; documented approximation, bounded by the volume caps already applied at `w_k · E0`).
- **Inverse-vol weights** at t: `w_k ∝ 1/σ_k`, with σ from sleeve daily returns over the last N sessions ≤ t (past only). Fewer than N/2 observations → equal weights.
- **Outputs.** Ensemble `equity.csv`, per-sleeve equity, the weights path, sleeve rebalance costs and the combined trade list (with a `sleeve` column). Metrics feed the normal verdict machinery.
- **Random baselines.** The weighted combination of the members' random baselines, with the same seeds per member and the same weights path. Implemented for ensembles with a long_short member (or members of different directions): each member's own seeds, seed index i of every member combined by `replay` on the weights and transfer-cost path (D-077); all-single-sided one-direction ensembles keep the union path (D-070).

---

## 8. G8 — Split-adjusted share counts (and per-share XBRL values)

### 8.1 Rule
- **Restating to t's units.** An XBRL share count (or per-share value) refers to its fact date `ref_date` (the `instant` end for shares; for per-share values the supplying filing's `available_session`, D-073 — filed EPS and its comparatives are already split-adjusted as of filing, so `years_ago` per-share values have no ±20-day window). Its value in **t's units** is
  `shares_t = shares_ref · Π r_j` over splits j of the same sid with `ref_date < ex_date_j ≤ t`,
  where `r_j` is the share ratio (2-for-1 → 2) of the **applied** split table: the one `bars.adjust` applied (D-034), with D-043 mismatches excluded exactly as for prices. Per-share values divide by the same product.
- **Suspects.** If a D-044 suspect missed split of the sid lies in `(ref_date, t]`, the value is **null** (counted `restate_suspect_null`). Never guess.
- **Sid continuity.** The sid is the one holding the CIK at t (`_cik_at`). Splits are taken from that sid only. A CIK that maps to a different sid at `ref_date` (rename, D-032) uses the splits of both sids over the interval. If the sids are not linked by a successor link, the value is null (counted).
- **Lookahead.** Only splits with `ex_date ≤ t` enter row t, even though every chunk receives the full split table (D-034). The function filters per row.

### 8.2 Where it lives
- `trdl/data/restate.py` (pure): `restate(values: DataFrame[_row, sid, session, ref_date, value], splits, suspects, mode="mul"|"div") -> Series`. It is vectorised: build cumulative log-ratio per sid over ex-dates, do as-of joins at `session` and at `ref_date`, and take the difference.
- `PanelContext.splits` and `.suspects` are filled by `engine.prepare_panel` from `SimInputs.actions` (splits only) and the store's suspect table (`Chunk.suspect_ca`). They contain no rows later than the chunk's last session.
- **Provider.** `values_dated(kind, args, keys) -> DataFrame{value, ref_date}` returns the fact date alongside the value. `xbrl_values.parquet` already carries `period_end`.

### 8.3 DSL
| syntax | dim | meaning |
|---|---|---|
| `shares_outstanding(years_ago=k, adjusted=true)` | shares | restated to t's units. `adjusted` defaults to `false` (omitted, so existing hashes are unchanged; raw value as today). `check` warns W111 when `shares_outstanding` is used unadjusted inside arithmetic with a price (e.g. `close * shares_outstanding()`) |
| `eps(basis="ttm", years_ago=0)` | price (as-of-t raw $/share) | diluted EPS (G11), always restated to t's units. The compiler treats it as a `raw`-space price node (like `of()` results), so `close / eps()` is a number and needs no conversion |

H08 (net issuance) can then be written with `shares_outstanding(adjusted=true) / shares_outstanding(years_ago=1, adjusted=true) − 1`. That rule is a STRATEGY_SEARCH §7 amendment with a new hash; this spec does not change the pre-registered text.

---

## 9. G10 — Calendar-month returns

`month_return(k)`, k an integer window 1..24 (E303 outside), dim number.
- **Definition.** Let `M(t)` be t's calendar month and `m = M(t) − k`. Let `e(m)` be the last data-calendar session of month m and `e(m−1)` the last session of month m−1. Then `month_return(k) = close_tr(e(m)) / close_tr(e(m−1)) − 1` for the sid.
- **Nulls.** The value is null if the sid has no bar exactly on `e(m)` or on `e(m−1)` ("incomplete month"), or if `e(m−1)` precedes the frame's history.
- **Lookahead.** `k ≥ 1` means month m ended before `M(t)` began, so `e(m)` is a session `< t` and is identified from sessions ≤ t only. A session's month is a function of its date, and "last session of month m" = the last calendar session before the first session of month m+1, which is ≤ t. No future calendar is needed.
- **Warmup.** `23·(k+1)` bars (registry `warmup`). The staleness rule (P-3) is replaced by the exact anchor rule above, which is truncation-invariant.
- **Use.** `of("SPY", month_return(1))` works. H14's lag-12 seasonal term is written `month_return(12)` evaluated at the P-7 first session of month M, which gives month M−12, the same calendar month last year. That is a new rule text (amendment, new hash).

---

## 10. G11 — More XBRL concepts

Added to `edgar/xbrl.py` `CONCEPTS`, with the same point-in-time machinery (acceptance → `available_session`, latest-filing-wins, `MAX_AGE_DAYS`):

| key | kind | tags (priority order) | DSL |
|---|---|---|---|
| `cost_of_revenue` | flow | `CostOfRevenue`, `CostOfGoodsAndServicesSold`, `CostOfGoodsSold` | `fundamental("cost_of_revenue", …)` |
| `gross_profit_full` | derived flow | `GrossProfit` if reported for the period, else `revenue − cost_of_revenue` from the **same filing and same period** (both present, else null) | `fundamental("gross_profit_full", …)` |
| `buybacks` | flow | `PaymentsForRepurchaseOfCommonStock` | `fundamental("buybacks", …)` |
| `rnd` | flow | `ResearchAndDevelopmentExpense`, `ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost` | `fundamental("rnd", …)` |
| `eps_diluted` | per-share flow | `EarningsPerShareDiluted` (unit USD/shares) | `eps(…)` (§8.3) |

- **`gross_profit` is unchanged** (tag only). This keeps the pre-registered H05/H06 results reproducible. `gross_profit_full` is a new concept, and using it in H05 is an amendment (P-M7-8).
- **Per-share rules.** EPS quarters are taken only from direct 80–100-day facts; per-share values are never derived by subtraction. `ttm` = FY value when the latest end is a fiscal-year end, else the sum of 4 contiguous direct quarters (documented approximation: it ignores share-count changes within the year). `q` and `fy` are as reported. EPS is restated by splits (§8) at read time and stored raw.
- **Concept lists.** The registry's concept choices mirror `xbrl.FUNDAMENTAL_CONCEPTS`. Adding choices does not change existing hashes.
- **Coverage report.** `trdl edgar quality` gains the share of universe dollar volume with a non-null value per new concept and year.

---

## 11. Tests (milestone-level suites)

| id | test |
|---|---|
| T-HASH-M7 | **Golden hashes.** `tests/golden/rule_hashes.json` is captured **before** any M7 change from: every `rules/examples/*.trdl`; the 18 STRATEGY_SEARCH texts, copied verbatim to `tests/golden/search/*.trdl` (hashes must equal the STRATEGY_SEARCH table); and a corpus of ≥ 30 generated rules covering every M2/M4 key. Each entry has `rule_body_hash` and `strategy_hash` at default `EngineConfig`. The test re-parses all of them and asserts equality, and runs on every later change. Also: setting any `HASH_OMIT_IF_DEFAULT` field to a non-default value changes `strategy_hash`. |
| T-CAN-M7 | Every new key and argument: `fmt` is idempotent, round-trips AST-equal, writing a key at its default has the same hash as omitting it, and a non-default value gives a new hash. |
| T-LA-M7 | **Truncation invariance** (D-026 tolerance) for every new function (`sic*` on `pit` rows, `by=` grouped xs, `coalesce`, `month_return`, `shares_outstanding(adjusted=true)`, `eps`, the new concepts, `beta_h`, `weight`, `grp`). Data after the cut c includes splits (including one between `ref_date` and c+5), new filings, SIC changes, new listings and month ends. Panel(≤ c) on truncated data equals panel on full data. Left-truncation also holds (chunk with inferred warmup = full history). |
| T-LA-ENG-M7 | Engine-level: for rules using long_short, reweight, vol_target, hedge and next_close, the trades and orders decided at closes ≤ c are identical when every bar after c is perturbed (±50 % prices, volume × 0.1, an added split). The equity rows ≤ c are identical. |
| T-LA-EXE | next_close: perturbing the bars of t+1 changes the fill prices only, never which orders were decided at t. |
| T-CHUNK-M7 | Year-chunked vs single-chunk runs: byte-identical results hash (D-047) for every feature, including the vol-scale deque and hedge state carried across chunks. |
| T-EQ-M7 | **Backward equivalence.** Every example rule and the M1 E2E fixture give identical `results_hash` before and after M7 (daily and minute fill models). |
| T-ENS | Ensemble parse/canonical/hash; E601/E602; register-once; component runs are not trials (`trials status` count +1 per ensemble run); holdout unlock binds to the ensemble hash; sleeve combination on hand-computed 3-sleeve data (drift, reset, transfer cost); inverse-vol uses only past returns (truncation). |

`pytest -q` stays < 90 s overall; heavy cases are marked slow.

## 12. Acceptance (milestone)
- [ ] T-HASH-M7 green after every change. No pre-registered STRATEGY_SEARCH hash and no example hash changed.
- [ ] Each gap G1–G8, G10, G11 has a working example rule in `rules/examples/m7/` that passes `trdl rule check`, runs `trdl backtest` on the synthetic fixture, and is explained by `rule explain`.
- [ ] T-LA-M7, T-LA-ENG-M7, T-LA-EXE, T-CHUNK-M7, T-EQ-M7 and T-ENS are green. Reviews look specifically for: lookahead in SIC/XBRL/restate, off-by-one at next-close fills, vol-scale window inclusivity, hedge state across chunks, ensemble trial-count bypass, and hash drift.
- [ ] The report assumptions block lists every new assumption: close-fill cost and participation, hedge β default, unhedged attribution, SIC hindsight share, sleeve transfer cost, and the EPS ttm approximation.

## 13. Proposed decisions
| id | proposal | why |
|---|---|---|
| P-M7-1 | Hash stability: omit-at-default for all new syntax; `HASH_OMIT_IF_DEFAULT` for new `EngineConfig` fields | D-066: pre-registered hashes must not drift; avoids repeating D-057's one-time hash change |
| P-M7-2 | SIC history from FSDS `sub.txt` (kept verbatim gzip + zip sha256; zip deleted); fallback current SIC flagged `hindsight`; strict mode `sic_hindsight: no` | Only bulk per-filing SIC source; ~5 GB of zips won't fit comfortably on 29 GiB free |
| P-M7-3 | `long_short` default `max_gross` 200 % (D-061's 100 % remains for single-sided); negative cash allowed only for long_short | A 100/100 book needs short proceeds; leverage is visible in gross/net columns |
| P-M7-4 | Hedge exempt from `max_positions`/`max_gross` entry checks; null β → 1.0; band 2 % | Hedge is an overlay, not a candidate; β = 1 is the neutral prior |
| P-M7-5 | Vol target on unit-gross returns through the decision close t, `min_obs = window/2`, warmup scale 1.0, cap `max_gross` | Causal; immune to cash-drag collapse of realised vol |
| P-M7-6 | next_close: same tier costs as open (no auction discount), participation cap 0.5 % ADV | No auction data; conservative |
| P-M7-7 | Ensemble = one trial iff registered single file; members `run_kind=component` (non-trial); fixed/equal/inverse-vol weights only | The only honest power gain (STRATEGY_SEARCH §0c) without a backdoor for weight fitting |
| P-M7-8 | `gross_profit` keeps tag-only meaning; derivation is the new `gross_profit_full` | Pre-registered H05 must stay reproducible |
| P-M7-9 | `month_return` uses strict month-end anchors (null when the sid lacks a bar on either anchor) | Exact truncation invariance; no fill-in of missing closes |

## 14. Module boundaries
```
edgar/sic.py              FSDS sub.txt ingest → sic_history.parquet; as-of lookup (pure fn)
edgar/xbrl.py             new concepts, gross_profit_full, per-share rules
edgar/provider.py         values("sic"), values_dated(...)
data/restate.py           split restatement (pure, vectorised)
dsl/indicators/crosssection.py  grouped xs (by=)
dsl/indicators/timeseries.py    month_return
dsl/{ast,parser,check,canonical}.py  grammar for §2–§7 keys and entry_short
dsl/functions.py          registry entries
dsl/compile.py            extension columns, event identifiers, eps raw-space
dsl/ensemble.py           .trdl-ens parser/canonical/hash
strategies/panel.py       protocol v3 (extension columns, spec fields, ctx.splits)
engine/targets.py         pure target-book maths (weights, caps, groups, budgets, scale)
engine/execution.py       fill-point schedule (open/close), close-fill costs & caps
engine/overlay.py         VolScaler + Hedge state machines (pure, carried in SimState)
engine/engine.py, portfolio.py, costs.py   wiring only; resize; legs
eval/ensemble.py          sleeves, weights path, combination, baselines
eval/baselines.py, baseline_sim.py   two-sided / weighted / hedged / next-close baselines
safeguards/runlog.py      run_kind component, parent_run_id, ensembles table
```
Rule: the DSL never imports `engine.*` (except `strategies.panel` specs). The engine never imports `dsl.*`. `targets.py`, `overlay.py`, `restate.py` and `sic.py`'s lookup are pure and unit-tested without the store.
