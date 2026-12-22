# TRDL

A small language for writing stock trading rules, and a backtester that tries hard to prove them
wrong.

Most backtests look good because of lookahead, missing delisted stocks, fees that are too low, or
trying a hundred ideas and showing the best one. TRDL is built around those four problems. It has
been used on 64 ideas from the academic literature and common trading lore. **None of them
passed.** The write-up is in [docs/RESEARCH.md](docs/RESEARCH.md).

```
name: insider_cluster
universe: price > 3 and avg_dollar_volume(20) > 1M
entry: insider_buy(within=10d, min_value=100000, role="officer_or_director", min_insiders=2)
  rank by insider_value("buy", within=10d, role="officer_or_director") desc
exit: held >= 60d or loss > 15%
size: 10% of equity
```

## What it does

- **Rule language** with price, volume, cross-sectional, calendar, SEC filing, insider,
  fundamental and short-interest functions; long, short, long/short, hedged and volatility-targeted
  books. The checker reports errors with line and column. Reference: [docs/LANGUAGE.md](docs/LANGUAGE.md).
- **Backtest engine.** A signal at the close of day t fills at the open of t+1. Spread, slippage,
  impact, fees and borrow are on by default. If stop and target are both hit in one bar, the stop
  wins; a gap through a stop fills at the open. Orders are capped at 1% of average daily volume.
  Fills can also be simulated on minute bars.
- **Point-in-time data.** Delisted stocks are included, tickers are followed through renames and
  reuse, and SEC filings count only from the time they were accepted.
- **Trial counting.** Every run goes into an append-only, hash-chained log. The Sharpe ratio a rule
  needs to pass rises with the number of things already tried (deflated Sharpe ratio).
- **Locked holdout.** Data from 2025 onward is refused by the engine until a rule has passed
  everything else and is frozen. Each frozen rule gets one look. So far it has never been opened.
- **Local dashboard** for editing rules, running tests and reading results.

## Install

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/CybxrDev/TRDL.git
cd TRDL
uv sync
uv run pytest                 # synthetic data only; no account or download needed
```

Checking a rule needs no market data, only an existing directory for `TRDL_RAW_ROOT`:

```sh
cp .env.example .env          # then set TRDL_RAW_ROOT
uv run trdl rule check rules/examples/sma_dip.trdl
uv run trdl rule explain rules/examples/momentum_12_1.trdl
```

## Running on real data

No market data is included. You need your own [massive.com](https://massive.com) (formerly
Polygon) stocks plan with flat-file access. SEC filings and the factor data are free.
[docs/DATA.md](docs/DATA.md) lists every dataset, what it is used for and its known problems.

```sh
# download (needs the MASSIVE_* keys in .env)
uv run python scripts/acquire/flatfiles_sync.py --mode all
uv run python scripts/acquire/reference_sync.py splits dividends tickers_current tickers_inactive
uv run python scripts/acquire/reference_sync.py snapshots
uv run python scripts/acquire/reference_sync.py events

# build the local store and read the quality report before trusting any result
uv run trdl build all
uv run trdl quality report

# optional: SEC filings, needed by event and fundamental functions
uv run trdl edgar sync --dry-run
uv run trdl edgar sync
uv run trdl edgar ingest

# test a rule on the development period
uv run trdl rule backtest rules/examples/sma_dip.trdl --period dev
uv run trdl eval screen rules/examples/sma_dip.trdl
uv run trdl runs list
```

`TRDL_RAW_ROOT` is never written to. Everything TRDL creates goes under `TRDL_DATA_DIR` (default
`./data`, gitignored). `uv run trdl config show` prints the settings with secrets masked. It was
developed on a laptop with 8 GB of RAM, so run one real backtest at a time on a small machine.

Exit codes: `0` ok, `1` error, `2` usage or period error, `3` holdout refused, `4` integrity error,
`5` a screen that ran and rejected the rule.

## Dashboard

```sh
uv run trdl dashboard         # http://127.0.0.1:8765
```

Single user, bound to 127.0.0.1 only. The trial count and the current Sharpe hurdle are shown on
every page, and a run page shows the verdict before any chart.

## Repository layout

| path | contents |
|---|---|
| `src/trdl/dsl` | lexer, parser, checker, compiler for the rule language |
| `src/trdl/data`, `edgar`, `minute` | ingest, security identity, SEC filings, minute bars |
| `src/trdl/engine` | fills, costs, portfolio accounting, hedging |
| `src/trdl/eval` | screens, baselines, walk-forward, verdicts, holdout flow |
| `src/trdl/safeguards` | run log, holdout lock |
| `src/trdl/dashboard` | local web app |
| `rules/` | example rules and every rule that was tested |
| `specs/` | design specs and the pre-registration of each research round |
| `reports/` | results, including all failures |

Docs: [language](docs/LANGUAGE.md), [data](docs/DATA.md), [research](docs/RESEARCH.md),
[intraday](docs/INTRADAY.md), [design decisions](docs/DECISIONS.md). Code comments cite decisions
as `D-NNN` and specs as `M2 spec §4`; those are the files in `docs/DECISIONS.md` and `specs/`.

## Limitations

- US stocks and ETFs only, from December 2016. No quotes, so spreads are estimated.
- Short-borrow fees and delisting haircuts are assumptions, set to be pessimistic.
- Ten years is short. A real but modest edge could fail these tests; see
  [what the results do and don't show](docs/RESEARCH.md#what-the-results-do-and-dont-show).
- Developed on macOS. On Linux the engine works, but one byte-for-byte equality test differs.

## Development

```sh
uv run pytest                 # about 2,700 tests
uv run pytest -m slow         # the long ones
uv run ruff check && uv run ruff format --check
```

This is a research tool, not investment advice. Nothing here connects to a broker.
