# TRDL

**V2** — See the [intraday workflow](docs/INTRADAY.md) for minute signals, same-session fills, dashboard results and development screening. The [six-rule pilot](reports/strategy_search/intraday_pilot.md) finished with no qualifiers. The original daily workflow remains available.

TRDL is a trading-rule definition language plus a backtesting engine built to be honest. It
tests rules on about 10 years of US stock daily bars from massive.com (formerly Polygon). Its
job is to reject bad ideas quickly. A good-looking equity curve proves nothing unless it holds
up on data it was never tuned on. See `docs/DECISIONS.md` for
binding decisions.

Milestone 1 ships one hard-coded rule, `sma_dip`:

```
universe: price > 5 and avg_dollar_volume(20) > 10M
entry:    close < sma(20) * 0.95
exit:     gain > 6% or loss > 3% or held > 5d
size:     fixed fraction 10% of equity, max 10 positions
```

## Install

```sh
uv sync
uv run trdl --help
```

Settings are read from the environment first, then from a gitignored `.env` file. Copy the
template with `cp .env.example .env` and fill in your own values:

- `TRDL_RAW_ROOT` (required): the read-only raw archive. TRDL never writes under it.
- `TRDL_DATA_DIR`: derived data. Default `./data`.
- `TRDL_API_SOURCES`: reference-data directories. Default `data/raw_api`.
- `MASSIVE_*` keys: used only by the download scripts.

`uv run trdl config show` prints the settings. Secret values show only as `set` or `missing`.

## Workflow: raw data to backtest

```sh
# 0. (optional) fetch newer flat files and reference data into data/ (needs MASSIVE_* keys)
uv run python scripts/acquire/flatfiles_sync.py --mode all
uv run python scripts/acquire/reference_sync.py splits dividends tickers_current tickers_inactive
uv run python scripts/acquire/reference_sync.py snapshots
uv run python scripts/acquire/reference_sync.py events

# 1. build the derived store: calendar + bars_raw, reference tables, security identity, manifest
uv run trdl build all              # or step by step: ingest bars / ingest reference / build identity

# 2. data quality report (read it before trusting any result)
uv run trdl quality report

# 3. backtest on the development period
uv run trdl backtest sma-dip --period dev            # or --start 2018-01-02 --end 2019-12-31
uv run trdl runs list
uv run trdl runs show <run_id>
uv run trdl runs verify --deep                       # re-hash run log chain + run outputs
```

`trdl backtest` prints the run id, the run directory and headline numbers: trades, CAGR,
Sharpe, max drawdown, costs, exits by reason and delisting count. `--no-costs` turns costs
off. Runs with costs off are flagged as such in the summary. `--family F` groups runs into a
research family for trial counting.

Exit codes: `0` ok, `1` other error, `2` usage/period error, `3` holdout refused, `4` integrity
error.

## Where outputs go (all gitignored, under `TRDL_DATA_DIR`)

| path | contents |
|---|---|
| `data/parquet/` | derived store (`bars_raw/`, `calendar.parquet`, `reference/`, `identity/`) + `_manifest.json` (its hash = `data_snapshot_hash`) |
| `data/reports/quality/<UTC stamp>/` | `quality.md`, `quality.json`, detail CSVs |
| `data/runs/<run_id>/` | `trades.csv` (one row per trade, raw prices, source file per fill), `trades.md` (hand-check cards), `equity.csv`, `events.csv`, `summary.md` |
| `data/runs/runlog.duckdb` | append-only run log |

## Safeguards

- **Periods.** dev 2016-12-08..2022-12-31, val 2023..2024, holdout 2025-01-01..latest. Any
  run that touches the holdout is refused with exit 3, and the refusal is logged. It runs only
  after `trdl holdout unlock --strategy-hash H --reason TEXT` for that exact strategy hash
  (`trdl strategy hash sma-dip`), on a clean git tree at the unlock's commit, and only once per
  unlock. Changing any parameter or engine setting changes the hash. Status:
  `trdl holdout status`.
- **Run log.** Every run is appended to a hash-chained DuckDB log, whether it succeeds, fails
  or is refused. Each row records the rule, params, engine config, period, code sha (and
  whether the tree was dirty), data snapshot hash, results hash, metrics and trial number. The
  log has no update or delete path, and `runs verify` detects tampering.
- **Determinism.** The same inputs give the same `results_hash`. The hash covers `trades.csv`
  and `equity.csv` with floats rounded to 10 significant digits (D-047).
- **Engine honesty.** Signals on close t fill at the open of t+1. Costs are on by default:
  spread, slippage and impact are estimated, because this data tier has no quotes. If the
  stop and the target are hit in the same bar, the stop wins. A gap through a stop fills at
  the open. Fills are capped at 1% of ADV. Splits and dividends are applied inside the engine
  and raw files are never adjusted. Delisted holdings are closed explicitly, with a
  pessimistic 30% haircut when the delisting cause is unknown.

## Dashboard

```sh
uv run trdl dashboard              # http://127.0.0.1:8765/ (opens a browser)
uv run trdl dashboard --port 8800 --no-browser
```

A local, single-user web UI over the same library functions as the CLI. It binds 127.0.0.1
only (there is no `--host`), checks the `Host`/`Origin` headers and a per-start CSRF token on
every POST, and writes only under `data/dashboard/` and `rules/user/` (plus what the library
itself writes: run log, run/eval dirs). Stop it with Ctrl+C; jobs left queued or running are
marked `interrupted` at the next start.

| page | what it does |
|---|---|
| Home, Rules | edit and live-check rules (`rules/examples/` read-only, `rules/user/` editable) |
| Run | queue a backtest (dev / validation), a stage-1 screen (dev) or a full research eval (R); shows "this will be trial #N+1" and the DSR hurdle first |
| Jobs | one job at a time in a background worker; progress, cancel, links to results |
| Evals / runs / trades | verdict before any chart; criteria, charts, per-trade check cards with raw bars |
| Trials | run-log history, global trial count, hurdle, `runs verify` |
| Screens | `trdl eval screen` records (PASS selects a rule for the full eval; it is not evidence) |
| Holdout | frozen candidates (`trdl rule freeze`), the typed unlock, the holdout verdict and final report |
| Data quality | the latest `trdl quality report`, regenerate as a job |

The header on every page shows the global trial count N_raw, the DSR hurdle, the last
run-log verification, the data snapshot hash and the holdout lock.

**Holdout.** Freezing stays on the command line (it needs a clean, committed tree). For a
frozen strategy, the Holdout page lists every frozen candidate with its trial count at freeze,
and the unlock form requires the typed phrase `UNLOCK <first 12 hex of the hash>`, a reason
of at least 20 characters and the "I will not modify this strategy after seeing holdout
results" box. The server then calls the library `unlock` (clean tree, once per hash, binds the
git sha); any refusal is shown verbatim. On success it queues exactly one holdout evaluation
job (`run_holdout` + `write_holdout`); no other page or API can start one, and nothing is ever
unlocked automatically. No page shows holdout-dated prices except the completed holdout
evaluation of that strategy; the data quality page hides report lines that name holdout
sessions.

## Data caveats

Read these before believing a number. `docs/DATA.md` covers what was verified about
the source, including vintages, the rolling 10-year window, and splits labelled as stock
dividends. `trdl quality report` writes the current quality report. Known issues include
probable missed splits, identity-uncertain securities, ticker reuse and non-USD dividends
(these are not credited). Cost tiers and delisting haircuts are assumptions. Every run
summary repeats these warnings.

## Development

```sh
uv run pytest -q && uv run ruff check && uv run ruff format --check
```

Tests use synthetic data only (`tests/synth.py`) and never read the real raw root.
