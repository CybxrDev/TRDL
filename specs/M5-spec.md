# M5 spec — minute data: candidate-day loading, regular-session bars, intraday fills

Authoritative inputs: `docs/DECISIONS.md` (D-003, D-008, D-009, D-010, D-019b, D-027, D-028, D-047), `docs/DATA.md`, `specs/M1-spec.md` (fills/costs), `specs/M2-spec.md` §9 (exits v2, P-8).

Goal: (1) make intraday fills more realistic without becoming less honest: entries at a measured opening price with participation limits, and stop/target exits resolved on the **actual minute path** instead of the pessimistic daily rule — while falling back to the daily rule whenever minutes are missing or thin; (2) rebuild **regular-session (09:30–16:00 ET) daily bars** for sessions ≥ 2026-12-07, lifting the D-028 data-end cap; (3) do it within 8 GB RAM and the disk floor, loading minute files only for sessions the engine needs.

Out of scope (v2): intraday *signals* (rules that look at today's minutes before acting today), intraday bar DSL fields, quotes (not on this tier — spreads stay estimated, D-016), extended-hours trading.

---

## 1. Source facts (re-verified on real files)

- Files: `us_stocks_sip/minute_aggs_v1/YYYY/MM/YYYY-MM-DD.csv.gz`. Roots in order: `data/flatfiles` (current vintage; 7 files 2026-12-08..16 at time of writing), then `$TRDL_RAW_ROOT` (2016-12-08..2026-12-07, 44 GB total, ~20 MB/day gz, ~2M rows/day; no sidecars in the raw minute tree — sha256 is computed on first use and recorded in the cache index). Minute files had **0 size differences** vs S3 (no re-issue), so no vintage choice is needed.
- Columns `ticker,volume,open,close,high,low,window_start,transactions`; `window_start` = Unix epoch **ns UTC**, start of the minute. Minutes with no trades are absent. Files span 04:00–19:59 ET until 2026-12-04; **from 2026-12-07 they also contain an overnight session from 21:00 ET of the previous evening**.
- Day-file volume ≠ sum of minute volumes (minute bars exclude some trade conditions); never reconcile volume from minutes without the minute verification rule.

## 2. Session and time handling (normative)

- Convert `window_start` → `ts_utc` (Datetime ns, UTC) → `ts_et` via tz database `America/New_York` (never a fixed offset; DST handled by the conversion). The **session date** of a regular minute is `ts_et.date()`.
- Regular session minute ⇔ `09:30 ≤ ts_et.time() < close_et(session)`, where `close_et` = 16:00, or 13:00 on early-close sessions from `exchange_calendars` XNYS (P-M4-1). `minute_idx = minutes since 09:30` (0..389).
- A session exists only if it is in the data calendar (day files). A minute file for a date not in the calendar is reported, not used.
- Tests must include the DST switch weeks (e.g. 2025-03-07/10, 2025-10-31/11-03) and an early close (e.g. 2025-11-28, 2025-12-24) on synthetic files.

## 3. Verification first (must run before the fill model is merged)

Empirically determine, on real files, how the **pre-2026-12-07 day bars** relate to minutes, because both the rebuilt bars (§5) and the fill model (§6) must be consistent with M1's day bars. Sample: 20 sessions spread over 2017–2026-12-04 (incl. DST and early-close days) × top-500 tickers by dollar volume + 200 random tickers. For each (ticker, session) compute candidates and report match rates (|Δ| ≤ max(0.0001, 1e-6·price)):

| field | candidates |
|---|---|
| open | (a) open of first regular minute (09:30 bar); (b) open of the first minute of the file (pre-market); (c) neither |
| close | (a) close of last regular minute (15:59 bar); (b) close of the 16:00 bar (closing-auction prints are often timestamped 16:00:00.x); (c) close of the last minute ≤ 19:59 |
| high/low | (a) regular-minute max/min; (b) all-minute (04:00–19:59) max/min; (c) regular + 16:00 bar |
| volume | ratio day / Σ regular-minute volume, day / Σ all-minute volume (distribution, by liquidity tier) |

Output: `reports/minute_vs_day_bars.md` with the tables, chosen definitions, and the share of liquid names whose **day-file open is a pre-market price** (if (b) matches often, M1's "fill at next open" has been using a pre-market price). The chosen definitions are proposed as decision **P-M5-1** and are then used by §5 and §6. Until ratified, §5/§6 use these defaults: open = first regular minute open; close = 16:00 bar close if present, else last regular minute close; high/low = regular minutes incl. a 16:00 bar; volume per §5.

## 4. Minute reader and per-day cache

- `minute.read_day(session, tickers=None) -> pl.DataFrame` reads one file with Polars (`pl.read_csv` on the gz, explicit schema: ticker Utf8, volume Float64 (fractional volume exists), OHLC Float64, window_start Int64, transactions Int64), filters regular minutes (§2), optional ticker filter, returns `ticker, minute_idx (Int16), ts_utc, open, high, low, close, volume, transactions`, sorted by (ticker, minute_idx). Peak RAM for one day ≤ 1.5 GB (measured in minute reader's test on a real file).
- **Cache** `data/cache/minutes/YYYY/YYYY-MM-DD.parquet`: all tickers, regular minutes only, sorted by ticker, zstd, row groups of 50k rows (so a ticker-filtered read touches few row groups), plus a 16:00 bar column flag if §3 keeps it. Key = (source file sha256, `CACHE_FORMAT` int). Index `data/cache/minutes/index.json` (session, bytes, src path, src sha256, created, last_access) updated under an `fcntl` lock with atomic replace.
- **LRU cap:** `minute_cache_gib` (default **6 GiB**, config). Eviction by `last_access` when over cap, and also whenever free disk would fall below `min_free_gib` (20 GiB, shared with M4). Estimated size per day ~8–15 MB (minute reader must measure on 5 real days and update this line); 6 GiB ≈ 400–700 sessions. The full 10-year cache (~20–35 GB) is intentionally **not** allowed by default.
- Cache is ticker-keyed (independent of identity versions); sid mapping happens at read time through the store's point-in-time `ticker_map` (same mapping as day bars, incl. D-042 one-ticker-per-sid rule). A minute row whose ticker does not map to the requested sid on that session is ignored.
- `trdl minutes cache --from D --to D [--workers 2]` pre-fills (2 workers max for RAM); `trdl minutes cache --status|--prune`.

## 5. Regular-session daily bars for sessions ≥ 2026-12-07 — lifts D-028

- For each session ≥ 2026-12-07 build `bars_rth` rows from minutes with the §3 definitions: `open, high, low, close` from regular minutes (incl. the 16:00 bar if chosen); `volume` = day-file volume − Σ volume of the file's overnight-session minutes (ts_et before 04:00 of the session date, i.e. 21:00–03:59) when the minute verification ratio study shows day volume ≈ extended-hours volume before 2026-12-07; otherwise the minute verification report states the rule chosen (P-M5-1). `transactions` analogous. A ticker with a day-file row but no regular minute ⇒ no `bars_rth` row (it did not trade in RTH) — counted.
- Storage `data/parquet/bars_rth/year=YYYY/…` with the same schema as `bars_raw` + `src='minute_rth'`, `src_sha256` of the minute file. Registered in `_manifest.json` (enters the snapshot hash).
- Store: `DAILY_DATA_END` becomes `effective_daily_end()` = last session with `bars_rth` (or 2026-12-04 if none); sessions ≥ 2026-12-07 are served from `bars_rth`. The seam is reported: count of indicator windows spanning 2026-12-04→07 for which the overlap-period check (below) failed.
- **Seam check:** for 2026-12-01..2026-12-04 build `bars_rth` too (not served) and compare with day files under the §3 definitions; the quality report shows match rates. If < 99 % of liquid names match on close, the lift is blocked and the report says why.
- Holdout gains the new sessions; nothing else in periods changes.

## 6. Intraday fill model (pure functions + engine integration)

`EngineConfig.fill_model ∈ {"daily", "minute"}` (default `"daily"` until the fill comparison is reviewed; recorded in the run log and in every report header). In `"minute"` mode:

### 6.1 Opening fills (entries and next-open exits)
- Reference window: the first `K` regular minutes (`open_window_min`, default 5: 09:30–09:34).
- `vwap_K` = Σ typical·v / Σ v over present minutes in the window, typical = (o+h+l+c)/4. `first_open` = open of the first regular minute.
- **Reference price = worse of the two** for the order side (buy: `max(first_open, vwap_K)`; sell/cover: `min`). (Config `open_ref ∈ {worse_of, vwap, first_open}`; default `worse_of`, conservative.) M1 costs (half-spread + slippage tier + commission) are applied on top, unchanged (`costs.fill_price`).
- **Participation cap:** shares ≤ `open_participation` (default 10 %) × Σ volume in the window, in addition to the D-010 ADV cap. Unfilled remainder is not carried (as D-010).
- No regular minute in the window ⇒ use the first regular minute ≤ 10:00 as `first_open` and window = that minute only; none until 10:00 ⇒ **fallback to the daily rule** (day-bar open, daily costs), event `minute_fallback(reason=no_open_minutes)`.
- Day-bar open vs minute open: none is "better"; the reference is always the minute-derived one in minute mode (consistency with §3 decision).

### 6.2 Stops and targets on the minute path
Applies to positions with an active stop/target/trailing level at the start of session s (levels computed exactly as in M2 §9.2 from data ≤ s−1; **trailing levels update once per day as in daily mode**; intraday ratcheting is v2). For a long (short mirrored):

1. Minutes considered: regular minutes of s; on the entry session only minutes with `minute_idx ≥ K` (after the opening fill window), so the entry and an exit never use the same price.
2. Walk minutes in time order; for minute m with (o, h, l): if `o ≤ S` ⇒ **stop at o** (gap through stop); elif `o ≥ T` ⇒ target at o (favourable gap, allowed as D-009); elif `l ≤ S` (whether or not `h ≥ T` in the same minute) ⇒ **stop at S** (both in one minute ⇒ stop first, engine rule 3); elif `h ≥ T + tick` ⇒ target at T (a touch is not enough: price must trade through by one tick; tick 0.01 if price ≥ $1 else 0.0001); else continue.
3. Stop fills pay M1 costs plus `stop_extra_slippage_bps` (default = the tier's half-spread again; stops are market orders into a falling book). Target fills pay M1 costs (limit orders; conservative not to credit rebates).
4. **Thin or missing minutes ⇒ daily rule:** if the sid has < `min_minutes` (default 30) regular minutes on s, or no minutes at all while a day bar exists, the D-009 daily pessimistic rule decides the bar (event `minute_fallback(reason=thin|missing)`). Gaps between present minutes need no special handling: the next minute's open is the next observable price and rule 2 applies.
5. Stops are assumed to work in the regular session only (minute mode). This differs from daily mode, where the day bar's range may include extended-hours prints; the difference is reported in fill comparison.
6. Exit priority within a session (unchanged from M2 §9.2 for the other exits): opening-fill exits (signals from s−1's close) happen in the opening window first; then the minute path; `exit.when` close signals fill next session.
7. Delisting, rename, split and dividend handling are unchanged (they are session-level). Split-adjusted thresholds (D-019b) are applied before the walk.

### 6.3 Determinism and lookahead
- The engine requests minutes for session s only while processing s, and only for sids with an opening fill on s or an active stop/target on s (**candidate-day loading**: `MinuteSource.for_session(s, sids) -> dict[sid, frame]`, one file read per session at most, through the cache). Minute data of s is never visible to signals of s (signals still use the day bar's close at s and fill at s+1).
- Same inputs + same cache contents ⇒ byte-identical results (D-047); the run log records `fill_model`, `open_ref`, K, `min_minutes`, and a hash over the (session, src_sha256) pairs actually read (part of the run's data snapshot).
- Memory: one session's minutes resident (+ one prefetched in a background thread, optional).

### 6.4 Performance target
Minute-mode backtest over the development period for a rule with ~7k trades: ≤ 30 min with a warm cache on the 8 GB Mac; first (cold) run bounded by ~3 s × touched sessions — fill comparison measures and records both. The pre-fill command (§4) is the documented way to warm the cache.

## 7. Comparison report
`trdl backtest FILE --fill-model minute` and `trdl compare-fills FILE` (runs both modes on the same rule/period; both runs logged; the comparison run pair counts as one trial: the second is `run_kind=variant`). Report: per-trade entry price difference (bps) by liquidity tier, stop/target outcome changes (daily said stop but minutes say target first, and vice versa), fallback counts by reason, net return difference. Sanity expectation: minute mode should rarely be **better** than daily on same-bar stop+target cases (daily assumes stop first); if total P&L improves by more than the explained same-bar resolutions, the report flags "investigate" (too good ⇒ assume a bug).

## 8. Optional: execution timing in the rule file
An `execution:` key in the rule's `portfolio` section: `next_open` (default, today's behaviour) | `open_vwap(N)` (N minutes, ≤ 30) | `at("10:00")` (first regular minute at/after the time; entries only; still the session after the signal). Requires minute mode; `rule check` errors `E3xx` otherwise. Canonicalisation omits the default so existing hashes do not change. Only after fill comparison is reviewed.

## 9. Tests (synthetic minute files built in code; real files only in the minute verification script)

| id | test |
|---|---|
| T-MIN-1 | reader: UTC→ET across DST switches; early close; overnight-session rows (2026-12-07 format) excluded from RTH; fractional volume; missing minutes; ticker filter |
| T-MIN-2 | cache: hit/miss keyed by source sha; corrupted cache file ⇒ rebuilt; LRU eviction order and cap; disk-floor eviction; concurrent writers (two processes) leave a valid index |
| T-RTH-1 | rebuilt bars from synthetic minutes (incl. overnight rows and a 16:00 bar); volume rule; ticker without RTH minutes ⇒ no row; store serves bars_rth ≥ 2026-12-07 and day files before |
| T-IFILL-1 | opening fill: worse_of, vwap, first_open; participation cap; no-open-minutes fallback; costs on top |
| T-IFILL-2 | minute path: gap through stop at minute open; stop and target in one minute ⇒ stop; target needs trade-through; entry-window minutes excluded on entry day; short mirror; thin/missing ⇒ daily rule; split-rescaled thresholds |
| T-IFILL-3 | **daily ≡ minute when minutes are degenerate**: a synthetic day with one regular minute whose OHLC equals the day bar gives the same exit decision as daily mode (except documented tick rule) |
| T-LA-MIN | lookahead: perturbing minutes of session s+1 never changes any decision or fill at ≤ s; minutes of s never change signals of s; truncating the minute files after s leaves results ≤ s identical |
| T-DET-MIN | determinism: same results with cold and warm cache, and with prefetch on/off |
| T-E2E-M5 | `trdl minutes cache` + `trdl backtest --fill-model minute` + `compare-fills` on a fixture; report files present |

## 10. Proposed decisions
- **P-M5-1** Day-bar/minute definitions (open/close/high/low/volume) as chosen by minute verification's report.
- **P-M5-2** Minute fill model defaults: `open_ref=worse_of`, K=5, `open_participation=10 %`, `min_minutes=30`, trade-through-by-one-tick targets, stop extra slippage = half-spread. `fill_model` default stays `daily` until the fill comparison is reviewed.
- **P-M5-3** Minute cache cap 6 GiB default; never below the 20 GiB free-disk floor.
- **P-M5-4** `DAILY_DATA_END` becomes data-driven via `bars_rth` (supersedes D-028's fixed date once the seam check passes).
