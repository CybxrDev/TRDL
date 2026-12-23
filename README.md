<p align="center">
  <img src="docs/images/banner.png" alt="TRDL: write a trading rule in a few lines, find out if it survives an honest test">
</p>

<p align="center">
  <a href="https://github.com/CybxrDev/TRDL/actions/workflows/ci.yml"><img src="https://github.com/CybxrDev/TRDL/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-3776ab" alt="Python 3.12+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#dashboard">Dashboard</a> ·
  <a href="docs/LANGUAGE.md">Language</a> ·
  <a href="docs/RESEARCH.md">Results</a> ·
  <a href="docs/DATA.md">Data</a>
</p>

TRDL is a small language for writing stock trading rules, and a backtester that tries hard to prove
them wrong.

Most backtests look good because of lookahead, missing delisted stocks, fees that are too low, or
trying a hundred ideas and showing the best one. TRDL is built around those four problems. It has
been used on 64 ideas, many from published research. **None of them passed**, and
[every result is written up](docs/RESEARCH.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/editor-dark.png">
  <img src="docs/images/editor-light.png" alt="Rule editor with live checking">
</picture>

## Highlights

| | |
|---|---|
| **Readable rules** | Price, volume, ranking, SEC filing, insider, fundamental and short-interest functions. Long, short, hedged and volatility-targeted books. |
| **No lookahead** | A signal at today's close trades at tomorrow's open. Filings count only from the time the SEC accepted them. |
| **Realistic trading** | Spread, slippage, impact, fees and borrow are on by default. If stop and target are both hit in one bar, the stop wins. Orders are capped at 1% of average daily volume. |
| **Dead companies included** | Delisted stocks stay in the data. Tickers are followed through renames and reuse. |
| **Every attempt counts** | Runs go into an append-only, hash-chained log. The more ideas you try, the higher the Sharpe ratio a new one needs. |
| **Locked holdout** | Data from 2025 onward is refused until a rule has passed everything else. Each rule gets one look. It has never been opened. |

## A rule

```
name: insider_cluster
universe: price > 3 and avg_dollar_volume(20) > 1M
entry: insider_buy(within=10d, min_value=100000, role="officer_or_director", min_insiders=2)
  rank by insider_value("buy", within=10d, role="officer_or_director") desc
exit: held >= 60d or loss > 15%
size: 10% of equity
```

Buy when two or more officers or directors bought at least $100,000 of their own company's stock in
the last ten sessions. More in the [language reference](docs/LANGUAGE.md) and `rules/examples/`.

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

Write rules, run tests and read results in the browser. It runs locally, for one user, and is bound to
127.0.0.1 only.

**The verdict comes first.** This is an example RSI rule, with the reasons it was rejected:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/verdict-dark.png">
  <img src="docs/images/verdict-light.png" alt="Verdict page listing each failed criterion">
</picture>

**Then the chart**, always against buying and holding SPY:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/equity-dark.png">
  <img src="docs/images/equity-light.png" alt="Equity curve of the rejected rule against SPY">
</picture>

**Every trial is counted**, and the hurdle for the next idea is on every page:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/trials-dark.png">
  <img src="docs/images/trials-light.png" alt="Trial history with the current Sharpe hurdle">
</picture>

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

## How it was built

The work was split into seven milestones: data, language, evaluation, SEC filings, minute bars,
dashboard, and long/short portfolios. Each one started with a written spec in [`specs/`](specs/), which
was then broken into small tickets with their own acceptance criteria and tests, about 100 in total.
Reviews of the finished code led to fixes that are recorded, with the reasons, in the
[decisions log](docs/DECISIONS.md).

Research followed the same order. The rules, pass criteria and stopping conditions of each round were
written down before it was run, and the results were logged whether they were good or not.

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

## License

[MIT](LICENSE). Market data is not included and has its own terms.
