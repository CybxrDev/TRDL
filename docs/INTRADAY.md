# V2 intraday research

V2 adds one scheduled decision per session using minute bars. The daily DSL, its hashes and the existing trial log stay in place. Use the [pilot](../specs/INTRADAY_PILOT.md) for six complete TOML examples and the research rules. The commands below use the existing TRDL installation and raw minute archive.

## Workflow

```bash
# Build the development cache once. Interrupted builds can resume.
uv run trdl intraday build --workers 2

# Inspect a completed snapshot or check a rule without adding trials.
uv run trdl intraday features 2022-12-30 --at 15:45 --ticker AAPL
uv run trdl intraday check rules/intraday/I01.toml

# Research command. Record and commit the hypothesis and hashes before running.
uv run trdl intraday screen rules/intraday/I01.toml --seeds 50
uv run trdl runs verify
uv run trdl trials status
```

The first two read-only checks have no performance output. Build accepts inclusive `--from` and `--to` within development for repairs. Screening needs the whole development cache. The screen prints the ID and the six decisions. Exit 0 means a screening pass, 5 means rejection or review, 1 means an error and 3 means a holdout refusal. Run one screen at a time. Repeating identical settings produces more log rows and costs compute, even though the strategy counts once.

Look under Screens on the dashboard or open `data/evals/<screen_id>/screen.md` and `screen.json`. Open a linked trade for its signal time, rank score, fills, fees and share of minute volume. Each run has `trades.csv`, `equity.csv`, `summary.md` and `sources.json` under `data/runs/<run_id>/`. The latter identifies the daily snapshot, raw minute files, SHA-256 digests and universe and cache hashes. Raw file checks use size and modification time after ingestion. Rebuild from a fresh cache if replacing sources while preserving both.

## Timing and eligibility

- All clocks are New York local time. Signal times run from 09:35 to 15:57. Only bars starting strictly before the cutoff are visible to the signal. A 10:00 decision uses 09:59 as its last bar, skips the entire 10:00 minute and sends the order for 10:01. Enter and exit at distinct times. Exit by 15:59. Skip sessions where the scheduled exit would be at or after the close. Carry all skipped days as cash.
- At the preceding close, take at most 100 common stocks by 20-session median dollar volume (at least $25 million), price over $5 and positive average share volume. Exclude uncertain identities and suspect corporate actions. Require the same valid symbol mapping and exclude split and ex-dividend days. SPY serves as a comparison series only.
- The minute file must identify one row per ticker and minute. Require positive, internally consistent OHLC and positive volume. Regular hours must include 09:30, the last completed minute and at least 90% of elapsed minutes. The fixed opening windows need every bar in that window. Sparse premarket volume is a sum of observed prints from 04:00 to 09:29. Zero observed volume can also reflect missing coverage.
- The cache under `data/cache/intraday/` contains a daily subset and reusable annual panels for each clock pair. The first development session has no prior universe. The disk floor still applies. Rebuild stale or damaged daily files with `build`. Timing panels regenerate from verified files on demand.

## In-play universe, stops and halts (D-094)

Build once with `uv run trdl intraday build --universe inplay` (date order, one worker, resumable). A rule opts in with `universe = "inplay"` and can then use:

- `rel_volume`: first-five-minute dollar volume over the mean of the stock's previous 14 openings (at least 10). `day_range`: mean of (high − low) / close over the prior 14 sessions.
- `stop_range`, `target_range`: exit distance from the entry open in multiples of `day_range`. The stop is live from the entry minute and wins ties. A gap through it fills at the minute's open. A target needs a trade beyond its level and is ignored in the entry minute.
- `halt_haircut`: fraction lost beyond the last minute's worst price when a stock never trades again that day. Without it such an exit is an error, as in the pilot.

Entries are still timed orders. A resting breakout order (enter whenever the range breaks) is not modeled.

## TOML inputs

Require a unique descriptive `name`, a `signal` and an `exit` in HH:MM, and a `rank`. The name is excluded from the strategy hash. Defaults are `direction = "long"`, `order = "desc"`, `positions = 5` and `fraction = 0.1` of prior book equity per position. Short and ascending order are supported. Gross requested allocation cannot exceed one. Optional `[minimum]` and `[maximum]` tables apply inclusive limits to finite fields. Break ties by security ID. Missing fills never promote another candidate.

| Rank or filter | Calculation at the cutoff |
|---|---|
| price, gap, intraday | Last close, 09:30 open over prior close minus one, and last close over 09:30 open minus one |
| spy_return, relative | SPY intraday return, and stock intraday return minus SPY's |
| pre_volume, pre_return, pre_fraction | Premarket shares, observed first-open to last-close change, and shares divided by prior 20-session ADV |
| volume_fraction, burst | Regular shares over prior ADV, and mean per minute over the latest five minutes divided by mean per minute over preceding regular minutes |
| vwap, vwap_deviation | Volume-weighted mean of each minute's (high + low + close) / 3, and price divided by that proxy minus one |
| range_pct, range_position | Regular high-low range over price, and fraction of range from low to price |
| opening_high_N, opening_low_N, first_N | High, low and opening return through the first N regular minutes, with N in 5, 15, 30 |
| breakout_N, breakdown_N | Price divided by the opening high or low minus one |
| last_30 | Last close over the open exactly 30 minutes before cutoff minus one |
| ridge (rank only) | Annual expanding-window regression of stock returns on nine completed inputs, as specified in the pilot |

## Fills and limits

Use the less favorable of each minute's open and average of high, low and close. Add TRDL spread, slippage, impact, commissions and sell fees. Short positions pass the existing eligibility model and pay one day of estimated borrow. The second run doubles modeled costs. Initial equity is $100,000. Cap entry shares by signal-price budget, prior ADV participation and 1% of the entry minute's volume. Reduce fills to fit the cash allocation. An absent entry expires. Exit at the first valid minute at or after the target. Flag any exit above 1% participation and any delay. If the market never reopens, the screen records an error. An unresolved random control invalidates S5.

All experiments are development-only. There are no quote or depth data, verified locates, auction rules, stop orders or overnight positions here. Volume is unsigned. Partial entry fills, aggressive exit capacity and the bar-price proxy are modeling choices. Drawdown is measured at daily closes and can understate intraday risk. This workflow ends at S1–S6. Independent validation, C1–C13, and any decision about a future holdout require separate work. No broker integration is involved.
