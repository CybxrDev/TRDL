# Decisions log

Append-only. Format: `D-NNN — decision. Why.` Decisions are superseded, not edited. Code and specs
refer to these numbers. Missing numbers are retired entries.

- D-001 — Python 3.12 via uv; Polars (primary dataframe), DuckDB (ad-hoc SQL + run log), pyarrow/Parquet; pytest; ruff. Package `trdl` under `src/`. Why: Polars lazy/streaming fits 8 GB RAM.
- D-002 — Raw data is read in place from `$TRDL_RAW_ROOT` (read-only). Derived data under `data/` (gitignored): `data/raw_api/` (new REST/SEC downloads, stored verbatim + sha256), `data/parquet/` (normalized), `data/runs/` (run log). Why: raw files stay untouched and every number can be re-checked.
- D-003 — Memory budget: every ingest step processes one file / one year at a time; never load full minute history. Why: 8 GB RAM.
- D-004 — Security identity: primary key `sid` = composite FIGI when available; else `CIK:<cik>:<ticker>`; else `TKR:<ticker>:<first_seen_date>` flagged `identity_uncertain=true`. Ticker→sid mapping is date-ranged (point-in-time). Why: tickers get renamed and reused.
- D-005 — Period split (fixed in code, config-overridable only with a logged reason): development 2016-12-08..2022-12-31 (~6y), validation 2023-01-01..2024-12-31 (2y), holdout 2025-01-01..latest (~2y, LOCKED). Indicator warm-up may read earlier bars but never later ones.
- D-006 — Holdout unlock = explicit CLI/API call naming one frozen strategy (hash of rule text + params); appended to `holdout_unlocks` log; a strategy hash may be unlocked once. Any engine call touching holdout dates without a valid unlock raises.
- D-007 — Every run is logged (append-only) with rule hash, params, period, data snapshot hash, code git sha, metrics. Trial count per "research family" drives a deflated-Sharpe / Bonferroni-style hurdle (M3).
- D-008 — Fills: signal at close of day t → fill at open of t+1. Costs default: half-spread estimated from liquidity tier (by 20d median dollar volume and price), plus slippage, commission $0.005/sh min $1 equivalent bps. Tiered, conservative. Exact numbers set in the M1 spec.
- D-009 — Stops/targets on daily bars: if both inside bar range → stop first. Open beyond stop → fill at open. Same for target gap (fill at open, which is favorable — allowed since it's real).
- D-010 — Position cap: order ≤ 1% of the 20-day average daily share volume (config). Excess is not filled.
- D-011 — Delisting: if a held security has no further bars and reference data shows it delisted, exit at last close with a pessimistic haircut unless classified as a cash buyout (evidence: reference data / later SEC 8-K, M4). Default haircut configurable (e.g. −30% for unknown, 0% for confirmed merger). Count affected trades in every report.
- D-012 — Splits/dividends: engine builds a per-security adjustment factor series from splits (and optionally dividends for total return). Indicators on adjusted series; universe filters on raw. Total return includes dividends on ex-date.
- D-014 — No LLM sentiment on filings; structured fields only.
- D-015 — SEC requests carry the User-Agent from `SEC_USER_AGENT` (name + contact e-mail, as the SEC asks). The client refuses to start without one and never logs the value.
- D-016 — Verified: Massive `/v3/quotes` → 403 (no quotes on tier); `/v3/reference/tickers` and `/v3/reference/splits` → 200; sec.gov reachable. Local raw day+minute flat files span 2016-12-08..2026-12-07.
- D-017 — The rule language must support cross-sectional ranking (rank/percentile across the universe per day), events, and portfolio constraints, so research is not limited by the DSL.
- D-019 — Engine conventions for M1:
  (a) Default universe = common stock with certain identity: accepted for the hardcoded rule, but must be a config/rule parameter (ETFs like SPY are needed for benchmarks).
  (b) Stop/target thresholds measured from the actual entry fill price before costs, BUT expressed in split-adjusted terms: if a split occurs during the hold, thresholds are rescaled by the split ratio. A split must never trigger a fake stop/target.
  (c) Exit triggers use price only (dividends don't count toward gain/loss triggers); dividends do count in reported total return.
  (d) Delisting: confirmed cash buyout → exit at last close; confirmed failure → −100%; unknown → last close −30%; forced exit after 10 sessions with no bars. Every report shows the count of affected trades AND a sensitivity line with unknown=−100%.
  (e) Trading calendar = dates present in the day flat files (data-driven); `exchange_calendars` may be used only to detect missing days in the quality report.
  (f) CIK-only renames unlinked until M4: accepted; flagged in the quality report.
  (g) Default portfolio $100k, 10% per position, max 10 positions: accepted (configurable).
  (h) Cost tiers are assumptions: accepted; labelled as assumptions in every report; M3 adds a 2× cost sensitivity.
- D-020 — Cost edge cases (missing ADV → max 100 bps impact; 1%-notional cap after $1 min) accepted as implemented.
- D-021 — Unknown/zero ADV ⇒ volume cap 0 ⇒ entry skipped (conservative). Exits still allowed (costed at max impact per D-020).
- D-022 — Holdout hardening: an unlock binds to the strategy hash AND the code git sha; holdout runs are refused if the tree is dirty or the sha differs from the unlock row; at most ONE ok holdout run per unlock. Every data read path (store + engine) derives the lock boundary from `holdout_lock_start(periods)` itself — callers cannot pass it in.
- D-023 — Multiple-testing hurdle (M3) uses the GLOBAL trial count across all families by default; family counts are informational only. Choosing a new family name must not reset the bar.
- D-024 — Run log rows carry a hash chain (prev_row_hash) so direct DB edits are detectable; `trdl runs verify` checks it.
- D-025 — Point-in-time price units: every price-valued indicator exposed to strategies/DSL is expressed in "as-of-t raw units" (adjusted value × raw_close_t / adjusted_close_t), so `sma(20) > 5` means today's raw dollars and absolute levels never depend on future corporate actions. Back-adjusted absolute levels are internal only. (Applies to built-in strategies and the DSL.)
- D-026 — Adjustment edge cases accepted as implemented (29-session span; same-date conflicting splits dropped+flagged). Float ties within 1e-9 relative of a threshold may differ between truncated and full runs; T-LA tests compare with that tolerance and report any flips.
- D-027 — Day-bar vintage: Massive re-issued day files differ from an older archive of the same files (e.g. 2017-01-03: 7980 vs 7959 rows). Use the freshly downloaded `data/flatfiles` (latest vintage) as the PRIMARY root for all dates once its download is verified complete; the raw root is the fallback for dates missing from it. Both are kept untouched. The quality report includes a vintage-diff section (row counts, changed OHLCV) so changes are visible. Run log's data snapshot hash pins which vintage a run used.
- D-028 — From 2026-12-07 Massive day/minute files include an overnight session starting 21:00 ET the prior evening, so day-bar `open` is no longer the regular-session open. Data end for daily backtests = 2026-12-04 (last pre-change session). M5 (minute data) will rebuild regular-session daily bars (09:30–16:00 ET) for later dates and lift this cap. Holdout loses ~8 sessions; negligible.
- D-029 — Splits endpoint types forward_split, reverse_split AND stock_dividend are all share-ratio adjustments. Non-USD dividends are stored but not applied (flagged, counted in the quality report). Future-dated corporate actions are stored but take effect only on/after their ex-date.
- D-030 — Day-bar vintage confirmed (supersedes nothing, refines D-027): current Massive vintage for 2016-12-19..2026-12-04; the older raw archive only for 2016-12-08..2016-12-16 (no longer downloadable). Development period start therefore effectively 2016-12-08 with the 7 earliest sessions from the older vintage (flagged in quality report).
- D-031 — Universe attributes are point-in-time: security type, active status and identity flags used on date t come only from reference info dated ≤ t (latest monthly snapshot ≤ t). Flags derived from later information (e.g. a ticker later reused) are for reporting only and never filter the universe.
- D-032 — If a held sid stops printing but a sid sharing its CIK (or FIGI via ticker events) starts printing within 5 sessions, treat it as a rename: the position continues under the successor sid (logged as a `rename_continuation` event), not a stale/delist exit.
- D-033 — Trade CSV adds columns: delist_class, haircut, last_raw_close, last_raw_close_date, split_basis_note, so delisting exits are hand-checkable.
- D-034 — Single source of truth for corporate actions: `bars.adjust` returns the table of events it actually applied; the portfolio consumes only that table. Every year-chunk receives the full split table (back-adjust ratios are scale-invariant ⇒ lookahead-safe).
- D-035 — Flat-file root order (D-027/D-030): data/flatfiles primary, raw archive fallback; quality report gets the vintage-diff section.
- D-036 — Reference sources: default = `data/raw_api` ONLY. The legacy cache under `$TRDL_RAW_ROOT` is a cross-check in the quality report (counts of legacy-only non-fund splits/dividends), never merged into engine tables — it could resurrect events Massive deleted/corrected.
