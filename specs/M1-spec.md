# M1 spec — daily data foundation + minimal honest engine

Authoritative inputs: `docs/DECISIONS.md` (D-001..D-016). This spec fills in the numbers and interfaces those leave open.

Scope: ingest daily flat files + reference data (splits, dividends, tickers) into Parquet; resolve permanent security IDs; data quality report; daily-bar engine with costs, fills, volume cap, delistings, holdout lock, run log; one hardcoded strategy (`sma_dip`); readable trade list; CLI; tests on synthetic data.
Out of scope: rule language (M2), walk-forward / baselines / deflated Sharpe (M3), SEC (M4), minute data (M5), dashboard (M6).

---

## 1. Package layout

```
pyproject.toml            # uv, python 3.12, ruff, pytest; console script `trdl = trdl.cli:main`
src/trdl/
  __init__.py
  config.py               # Settings (paths, secrets), EngineConfig defaults
  hashing.py              # canonical_json(), sha256_file(), sha256_bytes()
  cli.py                  # argparse CLI (§13)
  data/
    paths.py              # every derived-data path in one place (§3)
    calendar.py           # session calendar from flat-file dates
    ingest.py             # day flat files -> bars_raw parquet (per year)
    reference.py          # API page manifest reader -> splits/dividends/tickers parquet
    identity.py           # sid resolution (D-004) -> securities, ticker_map, *_sid
    store.py              # read API for the engine, holdout-guarded; snapshot hash
    quality.py            # data quality report
  engine/
    bars.py               # adjustment factors + features (D-012)
    costs.py              # cost model (D-008)
    fills.py              # entry/exit fill rules (D-009), volume cap (D-010)
    portfolio.py          # cash, positions, corporate actions, delisting exits (D-011)
    engine.py             # simulate() pure loop + run_backtest() orchestration
    metrics.py            # summary metrics
  safeguards/
    periods.py            # period definitions (D-005)
    holdout.py            # lock/unlock (D-006)
    runlog.py             # append-only DuckDB run log (D-007)
  strategies/
    base.py               # Strategy protocol, strategy_hash()
    sma_dip.py            # the M1 hardcoded rule (§9)
  report/
    trades.py             # trade list CSV + markdown
    summary.py            # run summary markdown
tests/
  synth.py                # synthetic raw-root + API-page builder (shared by all tests)
  conftest.py
  test_*.py
```

Rules for all modules: no module-level I/O; paths come from `Settings`; every public function has type hints; no `print` of `Settings` secrets anywhere (§2).

## 2. Config

`config.py`:

- `Secret(str-like)`: `__repr__`/`__str__` return `"Secret(***)"`; `.reveal()` returns the value. Never logged, never in run log, never in exceptions.
- `Settings` (frozen dataclass), built by `load_settings(env_file: Path | None = None)`:
  - precedence: process env > `.env` (project root, parsed with `python-dotenv` `dotenv_values`, not loaded into `os.environ`) > defaults.
  - `raw_root: Path` ← `TRDL_RAW_ROOT` (required; must exist; opened read-only only).
  - `project_root: Path` (dir containing `pyproject.toml`), `data_dir = project_root/"data"` ← overridable by `TRDL_DATA_DIR` (tests use tmp dirs).
  - `api_sources: tuple[Path, ...]` ← `TRDL_API_SOURCES` (os.pathsep-separated); default `(data_dir/"raw_api", raw_root/"legacy/massive-api")`, in precedence order (first wins).
  - `massive_api_key: Secret | None`, `massive_s3_access_key`, `massive_s3_secret_key: Secret | None`, `sec_user_agent: str` (not secret; default `"TRDL-research-bot example@example.com"`).
  - `Settings.describe() -> dict` returns non-secret fields plus `{"massive_api_key": "set"|"missing"}`.
- Guard: any write path computed under `raw_root` raises `RawRootWriteError` (helper `ensure_writable(path)` used by every writer).
- `EngineConfig` (frozen dataclass, all defaults below; serialized into strategy hash and run log). Fields listed in §6–§10.

## 3. Derived data layout (`data/`, gitignored)

```
data/raw_api/                         # written by the download scripts, see docs/DATA.md
data/parquet/calendar.parquet
data/parquet/bars_raw/year=YYYY/data.parquet
data/parquet/reference/{splits,dividends,ticker_snapshots,ticker_events}.parquet
data/parquet/identity/{securities,ticker_map,splits_sid,dividends_sid}.parquet
data/parquet/_manifest.json           # {relpath: sha256, ...} + build info; snapshot hash = sha256(canonical_json(files))
data/reports/quality/<YYYYMMDDTHHMMSSZ>/{quality.md,quality.json,*.csv}
data/runs/runlog.duckdb               # tables runs, holdout_unlocks
data/runs/<run_id>/{trades.csv,trades.md,equity.csv,events.csv,summary.md}
data/reference_manual/delisting_classifications.csv   # optional, hand-curated (§10)
```

All writers write `<file>.part` then `os.replace` (atomic). Re-running a build with unchanged inputs produces byte-identical Parquet (fixed row order, `compression="zstd"`, `statistics=True`, no timestamps inside files).

## 4. Parquet schemas

Types are Polars types. Sort order is part of the schema.

**calendar.parquet** — one row per flat file found. `session: Date`, `src: Utf8` (path relative to raw_root), `src_bytes: Int64`, `src_sha256: Utf8`, `n_rows: Int64`. Sorted by `session`. Sessions = dates for which a day flat file exists (the source of truth); quality report compares against `exchange_calendars` XNYS.

**bars_raw/year=YYYY/data.parquet** — `session: Date` (= filename date), `ticker: Utf8`, `open, high, low, close: Float64` (raw, as traded), `volume: Float64` (fractional from 2026-02-23 per prior observation — verify), `transactions: Int64` (nullable), `window_start_ns: Int64`, `src: Utf8`. Sorted by `(session, ticker)`. Rows kept verbatim (bad rows are flagged by quality, not dropped; engine drops rows with any non-positive price or `high<low`, counting them).

**reference/splits.parquet** — `split_id: Utf8` (API `id`), `ticker: Utf8`, `execution_date: Date`, `split_from: Float64`, `split_to: Float64`, `ratio: Float64` (= split_to/split_from, new shares per old share), `src_file: Utf8`, `src_sha256: Utf8`. Dedup on `split_id` (first source wins). Sorted `(execution_date, ticker, split_id)`.

**reference/dividends.parquet** — `dividend_id`, `ticker`, `ex_date: Date`, `pay_date, record_date, declaration_date: Date` (nullable), `cash_amount: Float64`, `currency: Utf8`, `dividend_type: Utf8` (CD/SC/LT/ST/…), `frequency: Int64`, `src_file`, `src_sha256`. Dedup on `dividend_id`. Sorted `(ex_date, ticker, dividend_id)`.

**reference/ticker_snapshots.parquet** — `snapshot_date: Date` (from query `date=`; for undated "all tickers incl. delisted" listings use `null` and set `listing_kind="all"`), `listing_kind: Utf8` (`dated`|`all`), `ticker`, `name`, `type: Utf8` (CS, ETF, ADRC, PFD, WARRANT, …), `active: Boolean`, `primary_exchange`, `cik: Utf8` (10-digit zero-padded, nullable), `composite_figi, share_class_figi: Utf8` (nullable), `list_date: Date` (nullable), `delisted_date: Date` (nullable, from `delisted_utc`), `src_file`. Sorted `(snapshot_date, ticker)`.

**reference/ticker_events.parquet** (only if downloaded) — `composite_figi`, `cik`, `event_date: Date`, `event_type: Utf8`, `ticker: Utf8`, `src_file`.

**identity/securities.parquet** — `sid: Utf8`, `sid_kind: Utf8` (`figi`|`cik`|`tkr`), `composite_figi`, `cik`, `first_ticker`, `last_ticker`, `name` (latest seen), `type` (latest non-null; null if never in reference), `first_bar, last_bar: Date`, `delisted_date: Date` (nullable; reference), `identity_uncertain: Boolean`, `uncertainty: List[Utf8]` (reason codes §5). Sorted by `sid`.

**identity/ticker_map.parquet** — `ticker`, `sid`, `start: Date`, `end: Date` (inclusive), `basis: Utf8` (`reference`|`bars_only`), `boundary_uncertain: Boolean`. Invariant: for each ticker, intervals don't overlap; every `(ticker, session)` in bars_raw falls in exactly one interval.

**identity/splits_sid.parquet / dividends_sid.parquet** — reference rows + `sid: Utf8` (nullable when unmapped) + `map_note: Utf8`.

## 5. Reference ingest + security identity

### 5.1 API page manifest interface (adapts to the download scripts' layout)

A *source* is a directory with a manifest; `reference.iter_pages(sources) -> Iterator[ApiPage]`:

```python
@dataclass(frozen=True)
class ApiPage:
    source: Path; file: Path; url: str
    endpoint: str          # URL path with path params templated, e.g. "/v3/reference/splits",
                           # "/v3/reference/tickers", "/vX/reference/tickers/{id}/events"
    query: dict[str, str]  # URL query merged with the decoded `cursor` (base64url query string)
    sha256: str
    seq: int               # line number in manifest (stable order)
```

- Manifest file: `manifest.jsonl` if present, else `urls.jsonl` (legacy cache). One JSON object per line; required keys `url`, `file` (relative to source dir); optional `sha256`, `fetched_at_utc`, `endpoint`. If `sha256` missing, read first token of `<file>.sha256`.
- Every page's bytes are hashed and compared before parsing; mismatch → `IntegrityError` (abort, never skip silently).
- `api_key`/`apiKey` query params are stripped from `url` and never stored.
- Unknown endpoints are counted and ignored. If `docs/DATA.md` describes a different layout, add an adapter that yields `ApiPage`; nothing downstream changes.
- Pagination chains: for `/v3/reference/tickers`, pages are grouped into a snapshot by `query["date"]` (decoded cursors carry it). For each snapshot date, take all pages from the **first source** that has that date (never mix sources within a snapshot). A chain is complete iff one page has no `next_url`; incomplete → recorded for quality report.
- Splits/dividends: union all pages from all sources, dedup by `id`, first source wins.

### 5.2 Security-ID resolution (D-004) — `identity.build()`

Inputs: `ticker_snapshots`, optional `ticker_events`, `bars_raw` (only `session, ticker`; streamed per year into a per-ticker list of sessions — ~25M (ticker,session) pairs as Int32 session indexes ≈ 100 MB).

Definitions: `sidx(d)` = session index in calendar. A ticker's **bar segments** = maximal runs of its bar sessions where consecutive bars are ≤ `GAP=30` sessions apart.

Algorithm (deterministic; iterate tickers in sorted order):

1. **Observations.** For each snapshot row → `obs(ticker, date=snapshot_date, key)`; key = `figi:<composite_figi>` if present, else `cik:<cik>` if present, else none. Rows from `listing_kind="all"` contribute an observation at `list_date` (if present) and at `delisted_date − 1 day` (if present), and give `delisted_date` to the key.
2. **Per-segment key assignment.** For each bar segment of ticker T, collect observations of T with `date ∈ [segment_start − 5 sessions, segment_end + 31 days]`.
   - No observation with a key → sid = `TKR:<T>:<segment_start ISO>`, `identity_uncertain`, reason `no_reference`.
   - Exactly one distinct FIGI key (CIK-only observations with the same CIK as that FIGI's observations, or with no conflicting CIK, are absorbed — reason `figi_backfilled` if any absorbed) → sid = the FIGI.
   - Only CIK keys, one distinct CIK → sid = `CIK:<cik>:<T>`; `identity_uncertain=false` but `sid_kind=cik`.
   - **Multiple distinct keys within a segment** (ticker reused without a trading gap, or FIGI reassigned): split the segment at boundaries. Order observations by date; between the last obs of key A and the first obs of key B, the boundary is the first session after the largest intra-window gap in T's bars (≥ 2 sessions) if one exists, else the first session ≥ the B observation date. Mark that map interval `boundary_uncertain=true` and both sids get reason `boundary_uncertain`.
3. **Ticker events (optional).** If `ticker_events` exist, a FIGI's listed ticker changes confirm the FIGI path; contradictions (event says FIGI F traded as T on d but step 2 gave a different sid) → reason `event_conflict` on both sids (no override in M1).
4. **Conflicts.** One FIGI mapped to ≥2 tickers with bars on the same session → reason `figi_multi_ticker` (both mapped, flagged). Same ticker with two FIGIs in one snapshot → keep lexicographically smallest, reason `snapshot_conflict`.
5. **Delisted date** of a sid = min `delisted_date` across its key's observations, ignored if before the sid's `last_bar` (then reason `delisted_before_last_bar`).
6. **Outputs.** `ticker_map` intervals = (segment or sub-segment) `[first bar, last bar]`, extended forward to the day before the next interval of the same ticker or to `last_bar + 30 sessions` (so corporate actions dated just after last bar map). `securities` aggregates per sid. `splits_sid`/`dividends_sid`: map `(ticker, execution_date|ex_date)` through `ticker_map`; if unmapped, try the previous session; still unmapped → `sid=null`, `map_note="unmapped"`.

Reason codes: `no_reference`, `figi_backfilled`, `boundary_uncertain`, `event_conflict`, `figi_multi_ticker`, `snapshot_conflict`, `delisted_before_last_bar`. `identity_uncertain = true` iff reason set ∩ {`no_reference`, `boundary_uncertain`, `event_conflict`, `snapshot_conflict`} ≠ ∅.

M1 does **not** link CIK-only renames (old and new ticker become two `CIK:` sids). Counted in quality report.

## 6. Adjustment factors + features (D-012) — `engine/bars.py`

Per sid, sorted by session. Split ratio `r_E = split_to/split_from` with execution (ex-) date `E`.

- **Split factor** `S(d) = Π_{E > d} 1/r_E` (product over that sid's splits strictly after d). `close_sa = close·S`, likewise O/H/L; `volume_sa = volume / S`.
- **Dividend factor.** For USD cash dividend with ex-date `X`, amount `c` (raw basis at X), previous bar session `p < X`: `f_X = 1 − c / (close(p)·S(p)/S(X))`. `D(d) = Π_{X > d} f_X`. `close_tr = close_sa · D`. If `f_X ≤ 0.5` or `p` missing → dividend not applied, flagged (quality).
- Factors are built per sid over the loaded window only. **Invariance (no lookahead):** any ratio of adjusted values whose dates are all ≤ t is unchanged by events after t (all such events multiply every date ≤ t by the same constant). Strategy logic may use only such ratios or raw values. Test T-LA-1 enforces this.
- To convert an adjusted share quantity to raw shares on session f: `raw = adj · S(f)`; adjusted price to raw on f: `raw = adj / S(f)`.

**Worked example** (one sid; 2:1 split on d3 `split_from=1, split_to=2, r=2`; dividend ex d5 `c=0.52`):

| session | raw close | raw vol | S | D | close_sa | close_tr | volume_sa |
|---|---|---|---|---|---|---|---|
| d1 | 100.00 | 1,000,000 | 0.5 | 0.99 | 50.00 | 49.50 | 2,000,000 |
| d2 | 102.00 | 1,200,000 | 0.5 | 0.99 | 51.00 | 50.49 | 2,400,000 |
| d3 (split) | 51.00 | 2,500,000 | 1 | 0.99 | 51.00 | 50.49 | 2,500,000 |
| d4 | 52.00 | 2,000,000 | 1 | 0.99 | 52.00 | 51.48 | 2,000,000 |
| d5 (ex-div) | 51.60 | 2,100,000 | 1 | 1 | 51.60 | 51.60 | 2,100,000 |

`f_d5 = 1 − 0.52/52.00 = 0.99`. d2→d3 adjusted return = 0 % (split is not a loss). d4→d5 total return = 51.60/51.48 − 1 = 0.2331 % (= P5/(P4 − c), dividend reinvested at ex-date). A holder of 100 sh bought on d2 at raw 102.00 has 200 sh after d3 with entry basis 51.00, and receives 200 × 0.52 = 104.00 cash on d5.

**Features** (as of the close of session t, trailing windows over the sid's last 20 *bars*; null unless the 20th-most-recent bar is within the last 30 sessions; universe and signals treat null as false):

| column | definition |
|---|---|
| `close`, `open`, `high`, `low`, `volume` | raw |
| `S`, `D`, `close_sa`, `close_tr` | above |
| `sma20_tr` | mean of `close_tr` over last 20 bars incl. t |
| `adv20_usd` | mean of raw `close·volume`, last 20 bars |
| `mdv20_usd` | median of raw `close·volume`, last 20 bars |
| `adv20_sh_sa` | mean of `volume_sa`, last 20 bars |

Memory: features are computed per calendar-year chunk with the previous `warmup_sessions` (default 40) sessions prepended; columns projected; chunk dropped before the next.

## 7. Cost model (D-008) — `engine/costs.py`

Tier from `mdv20_usd` at decision session t (unknown → T6). Per-side cost in bps:

| tier | mdv20_usd | half-spread | slippage |
|---|---|---|---|
| T1 | ≥ $100M | 3 | 2 |
| T2 | $25M – <100M | 6 | 4 |
| T3 | $10M – <25M | 12 | 8 |
| T4 | $2M – <10M | 25 | 15 |
| T5 | $0.5M – <2M | 50 | 30 |
| T6 | < $0.5M / null | 100 | 50 |

- `half_spread_bps = max(tier_half_spread, 50 / price_ref)` (half-tick floor: $0.005 on the reference price; $5 → 10 bps).
- `impact_bps = 100 · sqrt(shares / adv_sh_raw)` where `adv_sh_raw = adv20_sh_sa · S(fill session)`; ≤ 10 bps given the 1 % cap.
- `cost_bps = half_spread + slippage + impact`. Buy fill = `ref · (1 + cost_bps/1e4)`; sell fill = `ref · (1 − cost_bps/1e4)`.
- Commission per order: `max($1.00, $0.005 · shares)`, capped at 1 % of notional. Sells additionally pay `0.3 bps` of notional (regulatory-fee assumption, config).
- The tier for an exit uses the latest available `mdv20_usd` at or before the exit session's previous close.
- All numbers are `EngineConfig` fields (`cost_tiers`, `half_tick_usd=0.005`, `impact_coeff_bps=100`, `commission_per_share=0.005`, `commission_min=1.0`, `commission_max_frac=0.01`, `sell_fee_bps=0.3`). `costs_enabled=True` default; disabling is logged in the run.

Example: buy ref open $20.00, T3, 500 sh, `adv_sh_raw`=200,000 → impact = 100·√0.0025 = 5; cost = max(12, 2.5)+8+5 = 25 bps → fill $20.05; commission max(1, 2.50) = $2.50.

## 8. Fills, stops, targets, gaps, volume cap (D-008/9/10) — `engine/fills.py`

Timeline per session d (strict order, implemented in `simulate`):

1. **Corporate actions** for held positions with event on d: split → `shares *= r`, `entry_ref /= r`, `stop/target /= r`; then dividends with ex-date d → `cash += shares · c` (shares after any same-day split; same-day split+dividend flagged in quality). Dividends credited on ex-date (D-012).
2. **Pending exits** (time exits signalled at close d−1) fill at `open(d)` with sell costs. No bar on d → stays pending.
3. **Pending entries** (signals at close d−1) fill at `open(d)` with buy costs, in rank order (§9). No bar on d → cancelled (`unfilled_no_bar`). Sizing at fill: `shares = floor(target_notional / fill_price)`; volume cap `shares ≤ floor(max_participation · adv_sh_raw)` (`max_participation=0.01`; excess not filled, event `volume_capped`); cash cap so `shares·fill + commission ≤ cash` (event `cash_limited`); `shares < 1` → skipped (`too_small`).
4. **Stop/target** for every open position with a bar on d, including positions entered at today's open (the bar's high/low occur at or after the open). Levels: `stop = entry_ref·(1 − stop_loss)`, `target = entry_ref·(1 + take_profit)`, `entry_ref` = raw open of the entry session (pre-cost, so it matches the CSV). Evaluate in this order, first match wins:
   1. `open ≤ stop` and not entry session → exit at `open` (`stop_gap`)
   2. `open ≥ target` and not entry session → exit at `open` (`target_gap`)
   3. `low ≤ stop` → exit at `stop` (`stop`) — also when `high ≥ target` in the same bar (stop first)
   4. `high ≥ target` → exit at `target` (`target`)
   Exit price = level/open then sell costs applied.
5. **Delisting / stale check** (§10).
6. **Close:** mark equity at raw close (last available close for sids without a bar). Time-exit check: `held(d) = sidx(d) − sidx(entry)`; if `held(d) ≥ max_hold_sessions` (5) → pending exit for next open. Strategy signals computed on close d → pending entries for d+1.
7. **End of period:** after the last session, open positions are closed at that session's close with sell costs, reason `end_of_period`; pending orders dropped.

Examples (`entry_ref` 20.00 → stop 19.40, target 21.20; d after entry):

| bar O/H/L/C | result |
|---|---|
| 19.00 / 19.80 / 18.50 / 19.50 | `stop_gap` at 19.00 |
| 20.10 / 21.50 / 19.30 / 20.00 | both touched → `stop` at 19.40 |
| 21.50 / 22.00 / 21.00 / 21.80 | `target_gap` at 21.50 |
| 20.50 / 21.30 / 20.00 / 21.00 | `target` at 21.20 |
| 20.00 / 20.80 / 19.50 / 20.40 | hold |
| entry session 20.00 / 20.20 / 19.30 / 19.60 | `stop` at 19.40 (same-day stop allowed) |

Split during hold: 2:1 on d3 → `entry_ref` 10.00, stop 9.70, target 10.60; a raw bar L=9.60 on d3 → `stop` at 9.70 with doubled shares.

## 9. The M1 strategy — `strategies/sma_dip.py`

```python
RULE_TEXT = """universe: price > 5 and avg_dollar_volume(20) > 10M
entry:    close < sma(20) * 0.95
exit:     gain > 6% or loss > 3% or held > 5d
size:     fixed fraction 10% of equity, max 10 positions"""
PARAMS = dict(min_price=5.0, min_adv_usd=10e6, sma_len=20, dip=0.95,
              take_profit=0.06, stop_loss=0.03, max_hold_sessions=5,
              position_fraction=0.10, max_positions=10, universe_types=("CS",))
```

- **Universe at t:** raw `close > min_price` and `adv20_usd > min_adv_usd` and security `type ∈ universe_types` (sids with null type excluded, counted) and sid not `identity_uncertain` (counted).
- **Entry signal at t:** universe and `close_tr < dip · sma20_tr` and sid not held and no pending order for sid.
- **Rank:** `score = close_tr / sma20_tr` ascending, tie-break `sid` ascending. Take up to `max_positions − held − pending` signals.
- **Sizing:** `target_notional = position_fraction · equity(close t)`, fixed at t; shares computed at fill (§8.3).
- **Exits:** §8 levels + time exit. Gain/loss is price-only vs `entry_ref` (dividends go to cash, not to the trigger).
- `Strategy` protocol (`base.py`): `name`, `version`, `rule_text`, `params`, `warmup_sessions`, `signals(features_t: pl.DataFrame, securities) -> pl.DataFrame[sid, score]`, `exit_params() -> ExitParams`. `strategy_hash(strategy, engine_cfg) = sha256(canonical_json({name, version, rule_text, params, engine_cfg}))`.

Portfolio: `initial_cash=100_000` (config); long only; no leverage, no shorting, cash earns 0; positions count + pending entries ≤ `max_positions`.

## 10. Delisting (D-011) — `engine/portfolio.py`

A held sid with no bar on session d increments `missing_streak`. It is force-closed on the first session d where (a) `securities.delisted_date ≤ d`, or (b) `missing_streak ≥ stale_exit_sessions` (10). Exit price = `last_close · (1 − haircut)` then sell costs (tier from last known features); booked on d.

- Class from `data/reference_manual/delisting_classifications.csv` (`sid, class, evidence_url, note`; `class ∈ {cash_buyout, stock_merger, failure}`), else `unknown`. M4 adds 8-K evidence.
- Haircuts (config): `cash_buyout 0.0`, `stock_merger 0.0`, `unknown 0.30`, `failure 1.0`. Reasons: `delist_<class>` or `stale_<class>`.
- Every summary reports count and net P&L of trades per delist/stale reason.

## 11. Periods, holdout, run log (D-005/6/7) — `safeguards/`

**periods.py**: `PERIODS = {"dev": (2016-12-08, 2022-12-31), "val": (2023-01-01, 2024-12-31), "holdout": (2025-01-01, None=latest session)}`. `resolve_period(name|start,end, override_reason=None) -> PeriodSpec(name, start, end, touches_holdout)`. Changing the boundaries requires `TRDL_PERIODS_OVERRIDE` JSON + non-empty reason; recorded in every run.

**holdout.py**:
- `HoldoutLock(runlog)`. `unlock(strategy_hash, reason) -> HoldoutUnlock` appends to `holdout_unlocks(unlock_id, strategy_hash, strategy_name, reason, unlocked_at_utc, code_git_sha)`; raises `HoldoutError` if that hash was already unlocked.
- `require(period, strategy_hash) -> HoldoutUnlock | None`: if `period.touches_holdout` and no unlock row for the hash → raises `HoldoutError` and logs a run row with `status="refused_holdout"`.
- `store.load_features(start, end, unlock)` independently raises if `end ≥ holdout_start` and `unlock` is None or its hash ≠ the running strategy's hash (defense in depth). Warm-up reads before `start` are allowed; reads after `end` never.
- The quality report reads `bars_raw` directly (not via the store); it outputs no strategy results.

**runlog.py** — DuckDB `data/runs/runlog.duckdb`, append-only API (`append_run`, `list_runs`, `get_run`; no update/delete). Table `runs`:

| column | type | note |
|---|---|---|
| run_id | VARCHAR | `YYYYMMDDTHHMMSSZ-<8 hex of results_hash or random for errors>` |
| started_at_utc, finished_at_utc | TIMESTAMP | |
| status | VARCHAR | `ok` / `error` / `refused_holdout` |
| research_family | VARCHAR | CLI `--family`, default strategy name |
| trial_number | INTEGER | 1 + count of prior `ok` runs in family |
| strategy_name, strategy_hash, rule_text | VARCHAR | |
| params_json, engine_config_json | VARCHAR | canonical JSON |
| period_name | VARCHAR | |
| start_date, end_date | DATE | |
| period_override_reason | VARCHAR | nullable |
| holdout_unlock_id | VARCHAR | nullable |
| data_snapshot_hash | VARCHAR | sha256 of `_manifest.json` files map |
| code_git_sha | VARCHAR | `git rev-parse HEAD` or `nogit` |
| code_dirty | BOOLEAN | uncommitted changes in `src/` |
| results_hash | VARCHAR | sha256 of canonical trades + equity |
| n_trades | INTEGER | |
| metrics_json | VARCHAR | §12 |
| error | VARCHAR | nullable; no secrets |

## 12. Engine orchestration + outputs

- `engine.simulate(sessions, bars_by_session, features_by_session, corp_actions, delist_info, strategy, cfg) -> SimResult` — pure, in-memory, no I/O; all tests target it directly with tiny frames.
- `engine.run_backtest(strategy, period, cfg, settings, family, unlock=None) -> RunResult` — resolves period, checks holdout, streams year chunks from store, calls `simulate` chunk-wise (state carried), writes outputs, appends run log (also on error).
- **Determinism:** no randomness in M1; every frame sorted explicitly before iteration; `group_by(..., maintain_order=True)`; floats rounded only at report time; `results_hash` over canonical CSV (fixed column order, `repr`-exact floats). Same inputs → identical `results_hash` regardless of `POLARS_MAX_THREADS`.
- **Metrics (M1 minimal):** n_trades, win_rate, mean/median net return per trade, total_return, CAGR, max_drawdown, daily Sharpe (rf=0, √252), avg exposure, turnover, total costs (spread+slip+impact, commission, fees separately), counts of events (`volume_capped`, `cash_limited`, `too_small`, `unfilled_no_bar`, signals dropped for slots), exits by reason, delist/stale count + P&L, universe exclusions (null type, identity_uncertain).
- Performance target: dev period on full data < 15 min, peak RSS < 3 GB.

**Trade list** (`trades.csv`, plus `trades.md` first 200 rows) — one row per round trip, raw prices so each can be checked with `zcat <raw_root>/<src> | grep '^TICKER,'`:

`trade_id, sid, ticker_entry, ticker_exit, signal_session, signal_close_raw, signal_sma20_raw_equiv (= sma20_tr/(S·D) at t), entry_session, entry_open_raw, entry_fill, shares_entry, entry_cost_bps, entry_commission, entry_src, stop_level_raw, target_level_raw, exit_signal_session (time exits), exit_session, exit_reason, exit_ref_raw (open/stop/target/last close), exit_fill, shares_exit, exit_cost_bps, exit_commission_and_fees, exit_src, split_ratio_during_hold, dividends_cash, holding_sessions, gross_pnl, net_pnl, net_return_pct, identity_uncertain`.

`stop_level_raw/target_level_raw` are in the raw basis of the exit session. `*_src` = raw flat-file path relative to `raw_root`. `equity.csv`: `session, cash, positions_value, equity, n_positions`. `events.csv`: `session, sid, ticker, event, detail`.

## 13. Data quality report — `data/quality.py`

`quality.md` (human summary with counts and top-N tables), `quality.json` (all counts), detail CSVs. Sections:

1. **Sessions:** flat-file sessions vs `exchange_calendars` XNYS for the same range: missing sessions, extra sessions; per-session row count outliers (< 50 % or > 150 % of trailing 20-session median); `window_start` date (America/New_York) ≠ filename date.
2. **Bar sanity:** non-positive prices, `high<low`, open/close outside [low, high], zero volume, duplicate `(session, ticker)`, fractional-volume first date.
3. **Suspicious jumps (missed splits):** raw close-to-close ratio `q` between consecutive bars of a sid. `probable_missed_split`: `q` within 3 % of `1/k` or `k` for k ∈ {1.5, 2, 3, 4, 5, 8, 10, 20, 1/… reverse} and no split within ±3 sessions. `large_unexplained_move`: `q > 3` or `q < 1/3` otherwise unexplained. `split_without_jump`: recorded split where `q·r ∉ [0.67, 1.5]`. CSVs list sid, ticker, sessions, closes, src files.
4. **Splits/dividends:** counts; unmapped to sid; duplicates per (ticker, date); dividend yield > 25 % of prior close; non-USD; `f_X ≤ 0.5` not applied; same-day split+dividend; `suspect_pre_split_adjusted` (amount < 0.5× the sid's previous regular dividend and a split with r ≥ 1.5 within the next 400 days).
5. **Ticker reuse:** tickers mapping to ≥ 2 sids (list with intervals); `boundary_uncertain` count.
6. **Delisted coverage:** sids whose `last_bar` < data end − 5 sessions; how many have `delisted_date`; reference-delisted tickers with no bars; per-year counts; incomplete ticker snapshot chains; months without a snapshot.
7. **Identity:** sids by kind; `identity_uncertain` count; share of bar rows and of dollar volume by kind; top 50 uncertain sids by dollar volume; CIK-only renames count.

## 14. CLI — `trdl` (argparse)

```
trdl config show                         # Settings.describe(); secrets as set/missing
trdl ingest bars [--year Y ...] [--force]  # incremental per year (re-builds a year if any source file's size/mtime/sha changed)
trdl ingest reference
trdl build identity
trdl build all                           # calendar, bars, reference, identity, manifest
trdl quality report
trdl backtest sma-dip --period dev|val|holdout | --start D --end D  [--family F] [--no-costs]
trdl strategy hash sma-dip               # prints strategy_hash for the current config
trdl holdout unlock --strategy-hash H --reason TEXT
trdl holdout status
trdl runs list [--family F] | trdl runs show RUN_ID
```

Exit codes: 0 ok, 2 usage, 3 holdout refused, 4 integrity error, 1 other.

## 15. Tests (all on synthetic data via `tests/synth.py`; no network; no access to the real raw root)

`synth.py` builds in `tmp_path`: a raw root with `us_stocks_sip/day_aggs_v1/YYYY/MM/YYYY-MM-DD.csv.gz` (exact real column order and ns timestamps), and an API source dir with `urls.jsonl` or `manifest.jsonl`, page JSON files and `.sha256` sidecars, given a declarative spec of tickers, price paths, splits, dividends, snapshots.

| id | test |
|---|---|
| T-CFG-1 | `.env` parsed; env overrides `.env`; `repr`/`str`/`describe()`/exceptions never contain secret values (sentinel string search) |
| T-CFG-2 | writing under `raw_root` raises |
| T-ING-1 | flat files → bars_raw: row counts, types, dates from filename, `src` correct, sorted |
| T-ING-2 | incremental: unchanged rerun is a no-op and byte-identical; touching one file rebuilds only its year |
| T-ING-3 | fractional volume parsed as float; window_start/date mismatch preserved (flagged later) |
| T-REF-1 | manifest (both `manifest.jsonl` and legacy `urls.jsonl`) → pages; cursor decoding recovers `date` |
| T-REF-2 | sha256 mismatch → IntegrityError |
| T-REF-3 | split/dividend dedup by id across sources, first source wins; snapshot never mixes sources; incomplete chain detected |
| T-ID-1 | rename with same FIGI → one sid across both tickers |
| T-ID-2 | ticker reuse after gap → two sids, ticker_map non-overlapping, every bar maps to exactly one sid |
| T-ID-3 | ticker reuse without gap → split at boundary, `boundary_uncertain` |
| T-ID-4 | no reference → `TKR:` sid, uncertain; CIK-only → `CIK:` sid; CIK-only obs absorbed into FIGI |
| T-ID-5 | splits/dividends mapped to sid; renamed-on-ex-date mapping via previous session; unmapped reported |
| T-ADJ-1 | worked example in §6 reproduced exactly (S, D, close_sa, close_tr, volume_sa) |
| T-ADJ-2 | reverse split 1:10 and 3:2 split factors |
| T-ADJ-3 | features: sma20/adv20/mdv20 vs hand computation; null when < 20 bars or stale window |
| T-LA-1 | lookahead: features for all t ≤ c computed on data truncated at c equal those computed on full data (with splits/dividends/new listings after c) — property test over random synthetic panels |
| T-LA-2 | engine: trades + equity for a run ending at c equal the prefix (sessions ≤ c, excluding end_of_period exits) of a run on longer data; a price spike injected after c changes nothing |
| T-COST-1 | tier boundaries (exactly 10M, 25M, 100M…), half-tick floor, impact, commission min/max, sell fee; §7 example = $20.05 / $2.50 |
| T-FILL-1 | signal on close t fills at open t+1 (never t's close); no bar on t+1 → `unfilled_no_bar` |
| T-FILL-2 | each row of the §8 example table |
| T-FILL-3 | same-bar stop+target → stop; gap through stop → open; gap through target → open |
| T-FILL-4 | time exit: entry session i, exit fill at open of i+6; pending exit carried over a missing bar |
| T-FILL-5 | volume cap: order > 1 % of adv → capped, event logged; adv conversion across a split on the fill day |
| T-PF-1 | split during hold: shares×r, levels/r, P&L continuous; §8 split example |
| T-PF-2 | dividend during hold credited on ex-date to shares held |
| T-PF-3 | cash never negative; max_positions respected incl. pending; deterministic ranking tie-break |
| T-DL-1 | held sid delisted (reference date) → exit at last close × 0.70 minus costs, reason `delist_unknown`; with classification CSV `cash_buyout` → haircut 0 |
| T-DL-2 | no bars for 10 sessions, no reference → `stale_unknown`; 9 missing then bar resumes → still held |
| T-DL-3 | summary counts delist/stale trades |
| T-HO-1 | holdout run without unlock → HoldoutError, exit code 3, `refused_holdout` row logged |
| T-HO-2 | store refuses rows ≥ holdout start without matching unlock; warm-up before start allowed; no rows after end returned |
| T-HO-3 | unlock same hash twice → error; unlock logged with reason; changing any param/engine cfg changes hash → needs new unlock |
| T-RL-1 | every run (ok/error/refused) appended with all columns; trial_number increments per family; no update/delete API |
| T-DET-1 | two runs → identical results_hash; run with `POLARS_MAX_THREADS=1` (subprocess) → identical |
| T-Q-1 | quality report detects: missing session, duplicate row, high<low, planted missed 2:1 split, split_without_jump, ticker reuse, delisted sid without reference date, uncertain identity |
| T-RPT-1 | trade list columns present; raw entry open/exit ref equal synthetic CSV values for that ticker/date; `src` paths exist |
| T-E2E-1 | `trdl build all && trdl quality report && trdl backtest sma-dip --start … --end …` on synthetic raw root succeeds; a hand-computed expected trade list (3–5 trades covering split, dividend, stop, target, time exit, delisting) matches exactly |

Lint: `ruff check` and `ruff format --check` clean. `pytest -q` < 60 s.
