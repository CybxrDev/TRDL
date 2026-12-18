"""Point-in-time regime labels and per-regime / per-year reporting (M3 spec §8.4).

Invariants.

* **No lookahead.** The label of session t uses only benchmark rows dated strictly before t
  (the latest benchmark bar < t, normally t−1). Every quantity on a benchmark row is a
  backward-looking rolling window over rows ≤ that row, so truncating the data at t−1 gives
  the same label for t (T-REG-1). No full-sample quantile is ever used.
* **Trend.** `bull` iff the benchmark total-return index at t−1 > its `sma_sessions` (200)
  simple moving average at t−1, else `bear`. The index is the cumulative product of
  `close_tr` ratios between consecutive bars of the same sid (inside one store chunk, hence
  one adjustment basis); the SMA comparison is invariant to the index's starting level.
* **Volatility.** `high` iff the `rv_sessions` (21) realised vol of daily log total returns at
  t−1 > the median of that realised vol over the trailing `vol_median_sessions` (252) rows
  ending at t−1, else `low`.
* **Insufficient history ⇒ `n/a`.** Before the windows are full a label is null (reported as
  `n/a`) rather than forced to bear / low.
  A benchmark sid change (ticker reuse) or a missing previous bar is a `break`: that day's
  return is treated as 0 (counted in `breaks`).
* **Reporting only.** Labels never feed a decision. Per regime: sessions, compounded strategy
  return over the regime's sessions, annualised Sharpe of those daily returns, mean gross
  exposure, mark-to-market P&L (Σ E_t − E_{t−1}) and its share of total P&L. The per-year
  table is `metrics.per_year` (trades bucketed by exit year). Warnings when total P&L > 0
  and a single trend / vol label or a single calendar year holds > 80 % of it.
* **Holdout.** Benchmark reads go through `Store.iter_chunks` with no unlock, so a period
  touching the holdout is refused by the store guard; `evaluate_regimes` additionally
  resolves the period through `Evaluator.resolve`.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import io
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import polars as pl

from trdl.data.store import Store
from trdl.eval import metrics as em

if TYPE_CHECKING:
    from trdl.config import Settings
    from trdl.eval.runner import Evaluator, RunOutcome

NA = "n/a"
DIMENSIONS = ("trend", "vol", "regime")
WARN_DIMENSIONS = ("trend", "vol")


@dataclasses.dataclass(frozen=True)
class RegimeConfig:
    benchmark: str = "SPY"
    sma_sessions: int = 200
    rv_sessions: int = 21
    vol_median_sessions: int = 252
    max_share: float = 0.8  # concentration warning threshold

    def __post_init__(self) -> None:
        if self.sma_sessions < 1 or self.rv_sessions < 2 or self.vol_median_sessions < 1:
            raise ValueError("regime windows must be >= 1 (rv >= 2)")
        if not 0 < self.max_share <= 1:
            raise ValueError("max_share must be in (0, 1]")

    @property
    def history_sessions(self) -> int:
        """Benchmark sessions needed before t for both labels to be defined."""
        return max(self.sma_sessions, self.rv_sessions + self.vol_median_sessions) + 1


# --------------------------------------------------------------------------- labels


def benchmark_states(bench: pl.DataFrame, cfg: RegimeConfig = RegimeConfig()) -> pl.DataFrame:
    """Per benchmark row (`session`, `ret` = simple daily total return vs the previous bar,
    null at a break): `index, sma, rv, rv_median, trend, vol`, each from rows ≤ that row."""
    b = bench.sort("session").select(
        "session", pl.col("ret").cast(pl.Float64).fill_null(0.0).alias("ret")
    )
    lr = (1.0 + pl.col("ret")).log()
    return (
        b.with_columns(lr.cum_sum().exp().alias("index"), lr.alias("lr"))
        .with_columns(
            pl.col("index")
            .rolling_mean(cfg.sma_sessions, min_samples=cfg.sma_sessions)
            .alias("sma"),
            (
                pl.col("lr").rolling_std(cfg.rv_sessions, min_samples=cfg.rv_sessions)
                * math.sqrt(em.ANN)
            ).alias("rv"),
        )
        .with_columns(
            pl.col("rv")
            .rolling_median(cfg.vol_median_sessions, min_samples=cfg.vol_median_sessions)
            .alias("rv_median")
        )
        .with_columns(
            pl.when(pl.col("sma").is_null())
            .then(None)
            .when(pl.col("index") > pl.col("sma"))
            .then(pl.lit("bull"))
            .otherwise(pl.lit("bear"))
            .alias("trend"),
            pl.when(pl.col("rv").is_null() | pl.col("rv_median").is_null())
            .then(None)
            .when(pl.col("rv") > pl.col("rv_median"))
            .then(pl.lit("high"))
            .otherwise(pl.lit("low"))
            .alias("vol"),
        )
        .drop("lr")
    )


def label_sessions(
    sessions: Sequence[dt.date], bench: pl.DataFrame, cfg: RegimeConfig = RegimeConfig()
) -> pl.DataFrame:
    """`session, asof, trend, vol, regime` for each strategy session t, from the latest
    benchmark row strictly before t (`asof`). Null labels are reported as `n/a`."""
    st = benchmark_states(bench, cfg).select(pl.col("session").alias("asof"), "trend", "vol")
    s = pl.DataFrame({"session": list(sessions)}, schema={"session": pl.Date}).sort("session")
    j = s.join_asof(
        st, left_on="session", right_on="asof", strategy="backward", allow_exact_matches=False
    )
    return j.with_columns(
        pl.col("trend").fill_null(NA),
        pl.col("vol").fill_null(NA),
    ).with_columns(
        pl.when((pl.col("trend") == NA) | (pl.col("vol") == NA))
        .then(pl.lit(NA))
        .otherwise(pl.col("trend") + pl.lit("/") + pl.col("vol"))
        .alias("regime")
    )


class BenchmarkStore(Store):
    """A `Store` whose chunks hold only the bars of one ticker (same guard, calendar, sid
    mapping, splits / dividends and D-043 checks — each adjustment is per sid, so the
    benchmark's `close_tr` is identical to a full read; ~50x less to load)."""

    def __init__(self, settings: Settings, ticker: str, **kw: Any) -> None:
        super().__init__(settings, **kw)
        self.ticker = ticker

    def _scan_bars(self, first: dt.date, last: dt.date) -> pl.DataFrame:
        return super()._scan_bars(first, last).filter(pl.col("ticker") == self.ticker)


def load_benchmark(
    store: Store,
    start: dt.date,
    end: dt.date,
    cfg: RegimeConfig = RegimeConfig(),
    *,
    warmup_sessions: int = 1,
) -> tuple[pl.DataFrame, int]:
    """Benchmark (`cfg.benchmark`, PIT ticker → sid) rows `session, sid, ret` for
    `history_sessions` calendar sessions before `start` through `end`, plus the break count.
    Reads year chunks one at a time (no unlock: holdout reads are refused by the store).
    Pass a `BenchmarkStore` to read only the benchmark's bars."""
    cal = [d for d in store.sessions() if d <= end]
    first_i = next((i for i, d in enumerate(cal) if d >= start), len(cal))
    lo = cal[max(0, first_i - cfg.history_sessions)] if cal else start
    parts: list[pl.DataFrame] = []
    for chunk in store.iter_chunks(lo, end, max(1, warmup_sessions), None, None):
        b = (
            chunk.bars.filter(pl.col("ticker") == cfg.benchmark)
            .select("session", "sid", "close_tr")
            .sort("session")
            .with_columns(
                pl.when(pl.col("sid") == pl.col("sid").shift(1))
                .then(pl.col("close_tr") / pl.col("close_tr").shift(1) - 1.0)
                .otherwise(None)
                .alias("ret")
            )
            .filter(pl.col("session") >= chunk.sessions[0])
            .select("session", "sid", "ret")
        )
        parts.append(b)
        del chunk
    if not parts:
        empty = pl.DataFrame(schema={"session": pl.Date, "sid": pl.Utf8, "ret": pl.Float64})
        return empty, 0
    out = pl.concat(parts).sort("session")
    breaks = out.get_column("ret").slice(1).null_count()  # row 0 may lack a previous bar
    return out, breaks


# --------------------------------------------------------------------------- report


@dataclasses.dataclass(frozen=True)
class RegimeRow:
    dimension: str  # trend | vol | regime (joint)
    label: str
    sessions: int
    ret: float | None  # compounded over the regime's sessions
    sharpe: float | None
    exposure: float | None  # mean gross_value / equity
    pnl: float  # Σ (E_t − E_{t−1}) over the regime's sessions
    pnl_share: float | None  # pnl / total MTM pnl (None if total == 0)


@dataclasses.dataclass(frozen=True)
class RegimeReport:
    rows: tuple[RegimeRow, ...]
    per_year: tuple[em.YearRow, ...]
    warnings: tuple[str, ...]
    labels: pl.DataFrame  # session, asof, trend, vol, regime
    breaks: int
    config: RegimeConfig

    def csv_bytes(self) -> bytes:
        """`regimes.csv`."""
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        fields = [f.name for f in dataclasses.fields(RegimeRow)]
        w.writerow(fields)
        for r in self.rows:
            w.writerow(["" if getattr(r, f) is None else _cell(getattr(r, f)) for f in fields])
        return buf.getvalue().encode()

    def summary(self) -> dict[str, Any]:
        return {
            "config": dataclasses.asdict(self.config),
            "rows": [dataclasses.asdict(r) for r in self.rows],
            "per_year": [dataclasses.asdict(y) for y in self.per_year],
            "warnings": list(self.warnings),
            "breaks": self.breaks,
        }

    def markdown(self) -> str:
        out = ["## Regimes (informational, labels from data ≤ t−1)", ""]
        out += ["| dimension | label | sessions | return | Sharpe | exposure | P&L share |",
                "|---|---|---:|---:|---:|---:|---:|"]  # fmt: skip
        for r in self.rows:
            out.append(
                f"| {r.dimension} | {r.label} | {r.sessions} | {_pct(r.ret)} | {_num(r.sharpe)} "
                f"| {_pct(r.exposure)} | {_pct(r.pnl_share)} |"
            )
        out += ["", "| year | sessions | return | Sharpe | max DD | trades | P&L share |",
                "|---:|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
        for y in self.per_year:
            out.append(
                f"| {y.year} | {y.sessions} | {_pct(y.ret)} | {_num(y.sharpe)} | "
                f"{_pct(y.max_dd)} | {y.n_trades} | {_pct(y.pnl_share)} |"
            )
        if self.warnings:
            out += ["", *(f"- **warning:** {w}" for w in self.warnings)]
        return "\n".join(out) + "\n"


def _cell(v: Any) -> str:
    return repr(v) if isinstance(v, float) else str(v)


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def _num(x: float | None) -> str:
    return "–" if x is None else f"{x:.2f}"


def regime_report(
    series: em.EquitySeries,
    initial_cash: float,
    labels: pl.DataFrame,
    per_year: Sequence[em.YearRow] = (),
    *,
    breaks: int = 0,
    cfg: RegimeConfig = RegimeConfig(),
) -> RegimeReport:
    """Per-regime rows for an equity curve, given `label_sessions` output for its sessions."""
    lab = {r["session"]: r for r in labels.iter_rows(named=True)}
    rets = em.daily_returns(series.equity, initial_cash)
    prev = [float(initial_cash), *series.equity[:-1]]
    pnl = [e - p for e, p in zip(series.equity, prev, strict=True)]
    total = math.fsum(pnl)
    rows: list[RegimeRow] = []
    for dim in DIMENSIONS:
        groups: dict[str, list[int]] = {}
        for i, s in enumerate(series.sessions):
            lbl = lab[s][dim] if s in lab else NA
            groups.setdefault(lbl, []).append(i)
        for lbl in sorted(groups, key=lambda x: (x == NA, x)):
            idx = groups[lbl]
            r = [rets[i] for i in idx] if rets else []
            p = math.fsum(pnl[i] for i in idx)
            rows.append(
                RegimeRow(
                    dimension=dim,
                    label=lbl,
                    sessions=len(idx),
                    ret=math.prod(1.0 + x for x in r) - 1.0 if r else None,
                    sharpe=em.sharpe(r),
                    exposure=em.exposure(
                        [series.gross_value[i] for i in idx], [series.equity[i] for i in idx]
                    ),
                    pnl=p,
                    pnl_share=p / total if total != 0 else None,
                )
            )
    warns: list[str] = []
    if total > 0:
        for r in rows:
            share = r.pnl_share
            if r.dimension in WARN_DIMENSIONS and share is not None and share > cfg.max_share:
                warns.append(
                    f"{share:.0%} of net P&L comes from {r.dimension}={r.label} "
                    f"({r.sessions} of {len(series)} sessions)"
                )
        yearly_total = math.fsum(y.net_pnl for y in per_year)
        if yearly_total > 0:
            for y in per_year:
                if y.pnl_share is not None and y.pnl_share > cfg.max_share:
                    warns.append(f"{y.pnl_share:.0%} of net P&L comes from calendar year {y.year}")
    return RegimeReport(tuple(rows), tuple(per_year), tuple(warns), labels, breaks, cfg)


def evaluate_regimes(
    ev: Evaluator, outcome: RunOutcome, cfg: RegimeConfig = RegimeConfig()
) -> RegimeReport:
    """Regime report of a finished evaluator run (reads its `equity.csv` for exposure)."""
    spec = ev.resolve(outcome.period)  # refuses the holdout outside the holdout flow
    store = BenchmarkStore(ev.settings, cfg.benchmark, code_version=ev.code_version)
    bench, breaks = load_benchmark(store, spec.start, spec.end, cfg)
    eq = pl.read_csv(outcome.run_dir / "equity.csv", try_parse_dates=True)
    series = em.equity_series(eq.with_columns(pl.col("session").cast(pl.Date)))
    labels = label_sessions(series.sessions, bench, cfg)
    return regime_report(
        series,
        ev.cfg.initial_cash,
        labels,
        outcome.metrics.per_year,
        breaks=breaks,
        cfg=cfg,
    )


__all__ = [
    "BenchmarkStore",
    "RegimeConfig",
    "RegimeReport",
    "RegimeRow",
    "benchmark_states",
    "evaluate_regimes",
    "label_sessions",
    "load_benchmark",
    "regime_report",
]
