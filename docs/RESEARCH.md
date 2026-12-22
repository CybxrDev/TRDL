# Research

64 ideas were tested. None passed. This page explains the test, lists the results and says what they
do and don't show.

## Method

**Periods**

| period | dates | use |
|---|---|---|
| development | 2016-12-08 to 2022-12-31 | first screen |
| validation | 2023-01-01 to 2024-12-31 | full evaluation, together with development |
| holdout | 2025-01-01 onward | locked; never used so far |

**Before a run**, the rule text, its hash, its default parameters, the reason it might work, the
pass criteria and the stopping rules are written down in `specs/`. A failed rule is not adjusted and
re-run. A changed rule is a new idea and counts as another trial.

**Screen.** One run on the development period with default parameters. All six must pass:

| id | criterion | threshold |
|---|---|---|
| S1 | enough trades | at least 60 round trips |
| S2 | performance | Sharpe of at least 0.5 after costs |
| S3 | not just the market | alpha against SPY with t of at least 1.5 (Newey-West, 10 lags) |
| S4 | survives costs | Sharpe above 0 with all costs doubled |
| S5 | not luck | beats 90% of random selections from the same universe |
| S6 | not one good year | no year above 60% of net profit |

A screen Sharpe above 2.5 is treated as a probable bug and stops the process. With `--fail-fast`,
S5 is skipped when another criterion has already failed, since the verdict can no longer change.

**Full evaluation**, for rules that pass the screen, on development and validation together: at
least 100 trades, deflated Sharpe probability of at least 0.95 given every trial so far, a bootstrap
confidence interval above zero, random selection and random timing baselines, alpha t of at least
2.0, walk-forward, parameter stability, doubled costs, worst-case delistings, profit concentration
and minute-bar fills. Definitions are in [the evaluation spec](../specs/M3-spec.md#9-verdict--explicit-criteria).

**Holdout.** A rule that passes is frozen by hash and gets one run.

## Results

| round | ideas | passed | details |
|---|---|---|---|
| Phase 1: long-only rules from the literature | 15 | 0 | [log](../reports/strategy_search/screen_log.md) |
| Phase 2: market-neutral books and ensembles | 17 | 0 | [log](../reports/strategy_search/phase2_log.md), [summary of 1 and 2](../reports/strategy_search/phase1_2_report.md) |
| Phase 3: ETF timing and filing events | 6 | 0 | [report](../reports/strategy_search/phase3_report.md) |
| Phase 4: gaps, closed-end funds, issuance, R&D and others | 12 | 0 | [log](../reports/strategy_search/phase4_log.md) |
| Intraday pilot | 6 | 0 | [report](../reports/strategy_search/intraday_pilot.md), [costs](../reports/strategy_search/intraday_cost_review.md) |
| Intraday, stocks in play | 5 | 0 | [report](../reports/strategy_search/inplay_round1.md) |
| Short interest | 3 | 0 | [report](../reports/strategy_search/shortint_round1.md) |

The run log holds 149 counted trials: these 64, plus 85 runs of example rules made while building
the tool. They stay counted.

The closest results:

- **H19, earnings surprise at the filing date.** The only daily rule of the first two phases with a
  Sharpe above 0.5 (0.64). It failed on alpha and concentration. GameStop alone was 47% of the profit.
- **P08, industry-relative momentum with a volatility target.** Sharpe 0.31, better than 97% of
  random selections, no dominant year. It failed on Sharpe and alpha.

Patterns in the first two phases:

- Long-only rules were mostly the market. Their beta was usually 0.55 to 1.16.
- Hedging removed the beta, and little was left: Sharpes from -0.50 to 0.34.
- Short legs lost money from 2017 to 2022 in almost every long/short book.
- High turnover did badly. The rules with the most trades were among the worst after costs.
- Fixing the execution of failed rules did not rescue them.

For intraday rules, costs were the problem: the in-play rules moved -11 to +9 basis points per trade
before costs of 20 or more. The short-interest rules lost money even with costs removed.

## What the results do and don't show

They show that these rules, as written, on this data, are not worth trading. They don't show that
the underlying effects are false.

- **Ten years is short.** Six are used for screening. A strategy with a true Sharpe of 0.5 needs about
  16 years to look clearly different from luck. After 149 trials the full evaluation needs a Sharpe
  of roughly 1.5, so a modest real edge can be rejected.
- **One period.** 2017 to 2022 was led by a few very large stocks, which is hard on value, low
  volatility and short legs.
- **Costs are estimated**, on the pessimistic side.
- **Later data revisions** to splits, delistings and filings were fixed between Phases 1 and 2. Phase 1
  was not re-run; the affected rules were checked and no verdict would change.

## Lessons

- Testing each rule alone is a hard way to find anything. Published effects are weak, and are normally
  combined in large numbers.
- Hedging with SPY alone leaves sector, size and style exposure in the result.
- Public data that everyone has is unlikely to hold an obvious edge. A reason why someone is
  on the losing side of the trade is worth more than a good backtest in a paper.
- If starting again: one strategy that combines a few known signals with weights fixed in advance,
  better hedging and a longer history, instead of 64 separate rules.

## Testing your own idea

1. Write the rule and run `trdl rule check FILE`. Try it on synthetic data or in a separate
   `TRDL_DATA_DIR`, so that debugging runs don't count as trials.
2. Write down the hypothesis, the hash from `trdl rule hash FILE` and the pass criteria. Commit.
3. `trdl eval screen FILE`, from a clean git tree. For several rules, `trdl batch FILE.toml` checks
   the hashes and the trial budget first and runs them one by one.
4. Only if it passes: `trdl eval full --minute FILE`, then `trdl rule freeze`, `trdl holdout unlock`
   and `trdl eval holdout`.

`trdl trials status` shows the trial count and the current hurdle. `trdl runs verify` checks the log.
