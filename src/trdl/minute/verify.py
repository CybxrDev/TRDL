"""Day-bar vs minute-bar definitions, measured on real files (spec §3).

Answers: does the pre-2026-12-07 day bar's open/high/low/close come from the regular session
(09:30-16:00 ET) or from extended hours (04:00-19:59 ET)? And how does day volume relate to
summed minute volume?

Invariants:
- Read-only on all inputs; one minute file resident at a time (8 GB RAM).
- Deterministic: the sample depends only on the session list, the seed and the data.
- Day bars are read from `bars_raw` (exactly the values M1 trades on); prices are raw.
- Match rule (spec §3): |day - candidate| <= max(1e-4, 1e-6 * |day|).
"""

from __future__ import annotations

import argparse
import datetime as dt
import random
import resource
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from trdl.config import Settings, load_settings
from trdl.data.paths import DataPaths
from trdl.minute.read import find_minute_file, minute_roots, read_minute_file, regular_filter
from trdl.minute.sessions import NORMAL_CLOSE, close_et, is_early_close

ABS_TOL = 1e-4
REL_TOL = 1e-6
EXT_START_MIN = 4 * 60  # 04:00 ET
EXT_END_MIN = 20 * 60  # 20:00 ET (exclusive)

# 20 sessions 2017..2026-12-04: DST weeks (Fri before / Mon after each switch), early closes,
# plus ordinary days in every year. All dates are checked against bars_raw before use.
DEFAULT_SESSIONS: tuple[dt.date, ...] = tuple(
    dt.date.fromisoformat(s)
    for s in (
        "2017-03-10",  # Fri before DST start
        "2017-03-13",  # Mon after DST start
        "2017-11-24",  # early close (Black Friday)
        "2018-06-15",  # quad witching
        "2018-11-05",  # Mon after DST end
        "2019-07-03",  # early close
        "2019-09-18",
        "2020-03-09",  # Mon after DST start + Covid crash
        "2020-11-02",  # Mon after DST end
        "2021-05-12",
        "2021-11-26",  # early close
        "2022-03-11",  # Fri before DST start
        "2022-08-17",
        "2023-03-13",  # Mon after DST start
        "2023-10-26",
        "2024-06-12",
        "2024-12-24",  # early close
        "2025-03-10",  # Mon after DST start
        "2025-11-03",  # Mon after DST end
        "2026-12-04",  # last session before the overnight-session file format
    )
)


# --------------------------------------------------------------------------- pure logic


def minute_candidates(raw: pl.DataFrame, session: dt.date) -> pl.DataFrame:
    """Per ticker candidate OHLCV values from a `read_minute_file` frame for `session`.

    Columns (null when the ticker has no minute in that window):
      o_reg (first regular minute open), o_first (first minute of the session date, any time),
      first_et_minute, c_reg (last regular minute close), c_1600 (close of the 16:00 bar),
      o_1600 (open of the 16:00 bar), c_ext (close of last minute <= 19:59),
      h_reg/l_reg, h_all/l_all (04:00-19:59),
      h_reg16/l_reg16 (regular + 16:00 bar), v_reg, v_all, n_reg, n_pre (minutes < 09:30)."""
    c = close_et(session)
    close_min = c.hour * 60 + c.minute
    day = raw.filter(
        (pl.col("et_date") == session)
        & (pl.col("et_minute") >= EXT_START_MIN)
        & (pl.col("et_minute") < EXT_END_MIN)
    ).sort("ticker", "et_minute")
    reg = regular_filter(session)
    bar16 = pl.col("et_minute") == close_min
    reg16 = reg | bar16
    return day.group_by("ticker").agg(
        pl.col("open").filter(reg).first().alias("o_reg"),
        pl.col("open").first().alias("o_first"),
        pl.col("et_minute").first().alias("first_et_minute"),
        pl.col("close").filter(reg).last().alias("c_reg"),
        pl.col("close").filter(bar16).last().alias("c_1600"),
        pl.col("open").filter(bar16).first().alias("o_1600"),
        pl.col("close").last().alias("c_ext"),
        pl.col("high").filter(reg).max().alias("h_reg"),
        pl.col("low").filter(reg).min().alias("l_reg"),
        pl.col("high").max().alias("h_all"),
        pl.col("low").min().alias("l_all"),
        pl.col("high").filter(reg16).max().alias("h_reg16"),
        pl.col("low").filter(reg16).min().alias("l_reg16"),
        pl.col("volume").filter(reg).sum().alias("v_reg"),
        pl.col("volume").sum().alias("v_all"),
        reg.sum().alias("n_reg"),
        (pl.col("et_minute") < 570).sum().alias("n_pre"),
    )


def _match(day_col: str, cand: str) -> pl.Expr:
    d, x = pl.col(day_col), pl.col(cand)
    tol = pl.max_horizontal(pl.lit(ABS_TOL), d.abs() * REL_TOL)
    return pl.when(x.is_null()).then(False).otherwise((d - x).abs() <= tol)


def _dev_bps(day_col: str, cand: str) -> pl.Expr:
    return ((pl.col(cand) - pl.col(day_col)) / pl.col(day_col) * 1e4).abs()


FIELD_CANDIDATES: dict[str, tuple[tuple[str, str], ...]] = {
    "open": (("a_first_regular", "o_reg"), ("b_first_of_file", "o_first")),
    "close": (
        ("a_last_regular", "c_reg"),
        ("b_1600_bar", "c_1600"),
        ("c_last_le_1959", "c_ext"),
        ("d_1600_open_else_last_regular", "c_auction"),
    ),
    "high": (("a_regular", "h_reg"), ("b_all_0400_1959", "h_all"), ("c_regular+1600", "h_reg16")),
    "low": (("a_regular", "l_reg"), ("b_all_0400_1959", "l_all"), ("c_regular+1600", "l_reg16")),
}


def compare(day: pl.DataFrame, cand: pl.DataFrame) -> pl.DataFrame:
    """Join day bars (ticker, open, high, low, close, volume, + any tags) with candidates.

    Adds boolean `m_<field>_<label>` match flags, `d_<field>_<label>` |deviation| in bps,
    `pre_differs` (a pre-market first minute exists whose open != regular open), and volume
    ratios `vr_reg`, `vr_all`. Tickers without any minute keep null candidates (no match)."""
    out = day.join(cand, on="ticker", how="left").with_columns(
        pl.coalesce("o_1600", "c_reg").alias("c_auction")
    )
    exprs: list[pl.Expr] = []
    for f, cands in FIELD_CANDIDATES.items():
        for label, col in cands:
            exprs.append(_match(f, col).alias(f"m_{f}_{label}"))
            exprs.append(_dev_bps(f, col).alias(f"d_{f}_{label}"))
    exprs += [
        (
            (pl.col("first_et_minute") < 570)
            & pl.col("o_reg").is_not_null()
            & ((pl.col("o_first") - pl.col("o_reg")).abs() > ABS_TOL)
        )
        .fill_null(False)
        .alias("pre_differs"),
        (pl.col("volume") / pl.col("v_reg")).alias("vr_reg"),
        (pl.col("volume") / pl.col("v_all")).alias("vr_all"),
    ]
    out = out.with_columns(exprs)
    # open (c): neither candidate
    return out.with_columns(
        (~pl.col("m_open_a_first_regular") & ~pl.col("m_open_b_first_of_file")).alias(
            "m_open_c_neither"
        )
    )


def match_table(cmp: pl.DataFrame, by: str = "tier") -> pl.DataFrame:
    """Long table: by, field, candidate, n, match_rate, median and p90 |dev| bps of misses."""
    rows = []
    for key, g in cmp.group_by(by, maintain_order=True):
        for f, cands in FIELD_CANDIDATES.items():
            labels = [lab for lab, _ in cands] + (["c_neither"] if f == "open" else [])
            for label in labels:
                m = g[f"m_{f}_{label}"]
                dcol = f"d_{f}_{label}"
                miss = g.filter(~pl.col(f"m_{f}_{label}"))
                dev = miss[dcol].drop_nulls() if dcol in g.columns else pl.Series([], dtype=float)
                rows.append(
                    {
                        by: key[0],
                        "field": f,
                        "candidate": label,
                        "n": g.height,
                        "match_rate": float(m.mean() or 0.0),
                        "miss_med_bps": float(dev.median()) if len(dev) else None,
                        "miss_p90_bps": float(dev.quantile(0.9)) if len(dev) else None,
                    }
                )
    return pl.DataFrame(rows).sort(by, "field", "candidate")


def volume_table(cmp: pl.DataFrame, by: str = "tier") -> pl.DataFrame:
    qs = (0.1, 0.25, 0.5, 0.75, 0.9)
    aggs = []
    for col in ("vr_reg", "vr_all"):
        for q in qs:
            aggs.append(pl.col(col).quantile(q).alias(f"{col}_p{int(q * 100)}"))
    aggs.append(((pl.col("vr_all") - 1).abs() <= 0.01).mean().alias("share_vr_all_within_1pct"))
    return cmp.filter(pl.col("v_all").is_not_null()).group_by(by).agg(aggs).sort(by)


def select_sample(day: pl.DataFrame, n_top: int, n_random: int, seed: int) -> pl.DataFrame:
    """Top `n_top` tickers by dollar volume (tier 'liquid') + `n_random` random others
    (tier 'random', seeded by `seed`). Ties broken by ticker for determinism."""
    ranked = day.with_columns((pl.col("close") * pl.col("volume")).alias("dollar_vol")).sort(
        ["dollar_vol", "ticker"], descending=[True, False]
    )
    top = ranked.head(n_top).with_columns(pl.lit("liquid").alias("tier"))
    rest = sorted(ranked.slice(n_top)["ticker"].to_list())
    pick = set(random.Random(seed).sample(rest, min(n_random, len(rest))))
    rnd = ranked.filter(pl.col("ticker").is_in(sorted(pick))).with_columns(
        pl.lit("random").alias("tier")
    )
    return pl.concat([top, rnd]).drop("dollar_vol")


# --------------------------------------------------------------------------- real-data run


def _day_bars(settings: Settings, session: dt.date) -> pl.DataFrame:
    p = DataPaths.from_settings(settings).parquet / "bars_raw" / f"year={session.year}"
    return (
        pl.scan_parquet(p / "*.parquet")
        .filter(pl.col("session") == session)
        .select("ticker", "open", "high", "low", "close", "volume")
        .collect()
    )


def _peak_rss_mib() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


def run(
    settings: Settings,
    sessions: Sequence[dt.date] = DEFAULT_SESSIONS,
    n_top: int = 500,
    n_random: int = 200,
    seed: int = 20261218,
) -> tuple[pl.DataFrame, list[dict[str, object]]]:
    roots = minute_roots(settings)
    frames, log = [], []
    for s in sessions:
        t0 = time.monotonic()
        day = _day_bars(settings, s)
        if day.is_empty():
            log.append({"session": s.isoformat(), "skipped": "no day bars"})
            continue
        sample = select_sample(day, n_top, n_random, seed + s.toordinal())
        path = find_minute_file(s, roots)
        raw = read_minute_file(path, sample["ticker"].to_list())
        cand = minute_candidates(raw, s)
        del raw
        cmp = compare(sample, cand).with_columns(
            pl.lit(s).alias("session"),
            pl.lit(s.year).alias("year"),
            pl.lit("early_close" if is_early_close(s) else "full").alias("day_kind"),
            pl.lit(_dst_label(s)).alias("dst"),
        )
        frames.append(cmp)
        log.append(
            {
                "session": s.isoformat(),
                "n": cmp.height,
                "secs": round(time.monotonic() - t0, 1),
                "peak_rss_mib": round(_peak_rss_mib()),
            }
        )
    return pl.concat(frames, how="diagonal_relaxed"), log


def _dst_label(s: dt.date) -> str:
    from trdl.minute.sessions import ET

    off = dt.datetime.combine(s, NORMAL_CLOSE, tzinfo=ET).utcoffset()
    return "EDT" if off == dt.timedelta(hours=-4) else "EST"


def _md_table(df: pl.DataFrame) -> str:
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.iter_rows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}")
            else:
                cells.append("" if v is None else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_report(cmp: pl.DataFrame, log: list[dict[str, object]], seed: int) -> str:
    liquid = cmp.filter(pl.col("tier") == "liquid")
    pre = liquid.filter(pl.col("pre_differs"))
    share_pre_open = float(pre["m_open_b_first_of_file"].mean() or 0.0) if pre.height else 0.0
    share_reg_open = float(pre["m_open_a_first_regular"].mean() or 0.0) if pre.height else 0.0
    w: list[str] = []
    w.append("# Day bars vs minute bars (pre-2026-12-07)\n")
    w.append(
        f"Generated by `python -m trdl.minute.verify` (seed {seed}). Sample: "
        f"{len({r['session'] for r in log if 'n' in r})} sessions x (top-500 by dollar volume "
        f"'liquid' + 200 random 'random'); {cmp.height:,} ticker-days. Day bars from `bars_raw` "
        "(what M1 trades on). Match: |delta| <= max(1e-4, 1e-6*price).\n"
    )
    w.append("## Proposed P-M5-1 (definitions)\n")
    w.append(_proposal(cmp))
    w.append("\n## Key finding for M1 (pre-market open?)\n")
    w.append(
        f"Liquid ticker-days with a pre-market first minute whose open differs from the 09:30 "
        f"open: {pre.height:,} of {liquid.height:,}. Among them, day open = pre-market first "
        f"price in **{share_pre_open:.2%}**, day open = first regular minute open in "
        f"**{share_reg_open:.2%}**.\n"
    )
    w.append("\n## Match rates by tier\n")
    w.append(_md_table(match_table(cmp, "tier")))
    w.append("\n\n## Match rates by year (all tiers)\n")
    w.append(_md_table(_pivot_rates(cmp, "year")))
    w.append("\n\n## Match rates by DST label and day kind (all tiers)\n")
    w.append(_md_table(_pivot_rates(cmp, "dst")))
    w.append("\n\n")
    w.append(_md_table(_pivot_rates(cmp, "day_kind")))
    w.append("\n\n## Volume ratios (day volume / summed minute volume)\n")
    w.append(_md_table(volume_table(cmp, "tier")))
    no_min = cmp.filter(pl.col("n_reg").fill_null(0) == 0)
    w.append(
        f"\n\nTicker-days with a day bar but no regular minute: {no_min.height:,} "
        f"(of which with any minute: {no_min.filter(pl.col('v_all').is_not_null()).height:,}).\n"
    )
    w.append("\n## Run log\n")
    w.append(_md_table(pl.DataFrame(log)))
    w.append("\n")
    return "\n".join(w)


_KEY_RATES = (
    ("open", "a_first_regular"),
    ("open", "b_first_of_file"),
    ("high", "a_regular"),
    ("high", "b_all_0400_1959"),
    ("high", "c_regular+1600"),
    ("low", "a_regular"),
    ("low", "b_all_0400_1959"),
    ("low", "c_regular+1600"),
    ("close", "a_last_regular"),
    ("close", "b_1600_bar"),
    ("close", "c_last_le_1959"),
    ("close", "d_1600_open_else_last_regular"),
)


def _pivot_rates(cmp: pl.DataFrame, by: str) -> pl.DataFrame:
    return (
        cmp.group_by(by)
        .agg(
            pl.len().alias("n"),
            *[pl.col(f"m_{f}_{lab}").mean().alias(f"{f}:{lab}") for f, lab in _KEY_RATES],
        )
        .sort(by)
    )


def _rate(df: pl.DataFrame, expr: pl.Expr) -> float:
    return float(df.select(expr.fill_null(False).mean()).item() or 0.0) if df.height else 0.0


def _proposal(cmp: pl.DataFrame) -> str:
    """Normative P-M5-1 text plus the liquid-tier evidence behind each line."""
    liq = cmp.filter((pl.col("tier") == "liquid") & (pl.col("n_reg") > 0))

    def r(f: str, lab: str) -> str:
        return f"{float(liq[f'm_{f}_{lab}'].mean() or 0.0):.2%}"

    in_rng = _rate(
        liq,
        (pl.col("close") >= pl.col("l_reg16") - ABS_TOL)
        & (pl.col("close") <= pl.col("h_reg16") + ABS_TOL),
    )
    day_lt_all = _rate(liq, pl.col("volume") < pl.col("v_all"))
    vr_all = float(liq["vr_all"].drop_nulls().median() or 0.0)
    heavy = cmp.filter((pl.col("n_reg") > 0) & (pl.col("v_reg") / pl.col("v_all") < 0.8))
    h_all = float(heavy["vr_all"].median() or 0.0) if heavy.height else 0.0
    h_reg = float(heavy["vr_reg"].median() or 0.0) if heavy.height else 0.0
    vr_reg = float(liq["vr_reg"].drop_nulls().median() or 0.0)
    return "\n".join(
        [
            "Day bars before 2026-12-07 are **regular-session** bars for prices: extended-hours "
            "trades never set the day open/high/low/close (consistent with Massive's KB: "
            "Form T trades never set a daily bar's prices). Volume includes extended hours.",
            "",
            "- **open** = open of the first regular minute "
            f"(liquid match {r('open', 'a_first_regular')};"
            f" first-of-file/pre-market {r('open', 'b_first_of_file')}).",
            f"- **high/low** = max/min over regular minutes 09:30..close-1, *excluding* the 16:00 "
            f"bar (liquid high {r('high', 'a_regular')}, low {r('low', 'a_regular')}; "
            f"all-minute 04:00-19:59: high {r('high', 'b_all_0400_1959')}, low "
            f"{r('low', 'b_all_0400_1959')}). Adding the 16:00 bar is a wash on matches but its "
            "misses are large (it mixes in after-hours prints), so it is excluded. Misses are "
            "always day-high above / day-low below the minute range by a few bps (prints that "
            "update daily but not minute bars).",
            f"- **close** = open of the 16:00 bar if present, else close of the last regular "
            f"minute (liquid match {r('close', 'd_1600_open_else_last_regular')}; misses median "
            "~3 bps). The day close is the closing-auction/official-close print, which minute "
            "bars cannot reproduce exactly; it lies inside the regular+16:00 minute range in "
            f"{in_rng:.2%} of liquid ticker-days. The spec §3 default (16:00 bar *close*) is "
            f"worse ({r('close', 'b_1600_bar')}) because that bar continues into after-hours.",
            f"- **volume** = day-file volume (includes pre/after-hours; liquid median "
            f"day/Σall-minute {vr_all:.3f}, day/Σregular {vr_reg:.3f}; day < Σall-minute in only "
            f"{day_lt_all:.2%}; on the {heavy.height} ticker-days with >20% of minute volume "
            f"outside RTH: day/Σall {h_all:.3f} vs day/Σregular {h_reg:.3f}). "
            "Minute bars omit volume from trades that cannot set a price "
            "(odd lots etc.), so Σminute volume is never a substitute. For sessions >= "
            "2026-12-07 (§5): day-file volume − Σ overnight-session minute volume.",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Day-bar vs minute-bar verification")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--sessions", nargs="*", default=None)
    ap.add_argument("--parquet", type=Path, default=None, help="also dump the joined sample")
    a = ap.parse_args(argv)
    settings = load_settings()
    sessions = (
        [dt.date.fromisoformat(s) for s in a.sessions] if a.sessions else list(DEFAULT_SESSIONS)
    )
    cmp, log = run(settings, sessions, seed=a.seed)
    out = a.out or settings.project_root / "reports" / "M5-minute-verification.md"
    settings.ensure_writable(out)
    out.write_text(render_report(cmp, log, a.seed))
    if a.parquet is not None:
        settings.ensure_writable(a.parquet)
        cmp.write_parquet(a.parquet)
    print(f"wrote {out} ({cmp.height} ticker-days)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
