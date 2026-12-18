"""Regular-session daily bars rebuilt from minutes (M5 spec §5; lifts D-028).

Definitions (P-M5-1, `reports/minute_vs_day_bars.md`), per ticker and session:
- open  = open of the first regular minute (09:30 ET onward);
- close = open of the close-time bar (16:00, or 13:00 on early closes; the closing-auction
  proxy) if present, else close of the last regular minute;
- high/low = max/min over regular minutes, widened to include `close` so the bar is
  consistent (the auction print is a regular-session trade);
- volume = day-file volume − Σ volume of the file's overnight-session minutes (ET before
  04:00 of the session date, i.e. 21:00 ET of the previous evening onward), floored at the
  regular-minute volume; `transactions` the same way.

Invariants:
- A ticker with a day-file row but no regular minute gets no row (it did not trade in RTH);
  counted as `no_rth`. Minute tickers without a day-file row are ignored (counted).
- Sessions `RTH_START` (2026-12-07) onward are *served* by the store; seam sessions
  2026-12-01..04 are built too, only to compare with the day files (never served). Day bars
  up to 2026-12-04 stay exactly as before (D-054: they are regular-session already).
- The lift is blocked (`lift_ok = false`, store keeps the D-028 end) unless ≥ 99 % of liquid
  seam ticker-days match on close, where a match is |Δ| ≤ `SEAM_CLOSE_TOL_BPS` or the day
  close lies inside the regular + close-bar minute range (D-054: closing-auction tolerance).
- Read-only on minute and day files; outputs under `data/parquet/bars_rth` (atomic writes),
  registered in `_manifest.json` (enters the snapshot hash). Deterministic: fixed sort, no
  timestamps in the files. One minute file resident at a time.
- Prices are raw.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings, load_settings
from trdl.data.ingest import BARS_SCHEMA, parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, read_manifest, update_manifest
from trdl.hashing import canonical_json, sha256_bytes, sha256_file
from trdl.minute.read import (
    MinuteFileMissing,
    find_minute_file,
    minute_roots,
    read_minute_file,
    regular_filter,
)
from trdl.minute.sessions import close_et

log = logging.getLogger(__name__)

RTH_START = dt.date(2026, 12, 7)  # first session served from bars_rth (D-028 format change)
SEAM_FIRST = dt.date(2026, 12, 1)  # seam check sessions: SEAM_FIRST .. RTH_START (exclusive)
SRC = "minute_rth"
OVERNIGHT_END_MIN = 4 * 60  # 04:00 ET: minutes of the session date before this are overnight
SEAM_LIQUID_N = 500  # liquid = top-N by day-file dollar volume per seam session
SEAM_CLOSE_TOL_BPS = 10.0
SEAM_MIN_MATCH = 0.99
MATCH_ABS, MATCH_REL = 1e-4, 1e-6  # exact-match rule of minute verification
BUILDER = "bars_rth"

BARS_RTH_SCHEMA: dict[str, pl.DataType] = {**BARS_SCHEMA, "src_sha256": pl.String()}


# --------------------------------------------------------------------------- pure logic


def aggregate_minutes(raw: pl.DataFrame, session: dt.date) -> pl.DataFrame:
    """Per-ticker aggregates of a `read_minute_file` frame for `session`.

    Columns: ticker, n_reg, o_reg, h_reg, l_reg, c_reg, o_close (open of the close-time
    bar), h_reg16/l_reg16 (regular + close-time bar), v_reg, t_reg, v_ovn, t_ovn."""
    c = close_et(session)
    close_min = c.hour * 60 + c.minute
    reg = regular_filter(session)
    bar_c = (pl.col("et_date") == session) & (pl.col("et_minute") == close_min)
    ovn = (pl.col("et_date") < session) | (
        (pl.col("et_date") == session) & (pl.col("et_minute") < OVERNIGHT_END_MIN)
    )
    return (
        raw.sort("ticker", "window_start")
        .group_by("ticker")
        .agg(
            reg.sum().cast(pl.Int64).alias("n_reg"),
            pl.col("open").filter(reg).first().alias("o_reg"),
            pl.col("high").filter(reg).max().alias("h_reg"),
            pl.col("low").filter(reg).min().alias("l_reg"),
            pl.col("close").filter(reg).last().alias("c_reg"),
            pl.col("open").filter(bar_c).first().alias("o_close"),
            pl.col("high").filter(reg | bar_c).max().alias("h_reg16"),
            pl.col("low").filter(reg | bar_c).min().alias("l_reg16"),
            pl.col("volume").filter(reg).sum().alias("v_reg"),
            pl.col("transactions").filter(reg).sum().alias("t_reg"),
            pl.col("volume").filter(ovn).sum().alias("v_ovn"),
            pl.col("transactions").filter(ovn).sum().alias("t_ovn"),
        )
        .sort("ticker")
    )


@dataclass(frozen=True)
class SessionCounts:
    rows: int
    no_rth: int  # day-file tickers without any regular minute -> no row
    minute_only: int  # tickers with regular minutes but no day-file row (ignored)
    volume_floored: int  # day volume − overnight < regular-minute volume


def rth_rows(
    agg: pl.DataFrame, day: pl.DataFrame, session: dt.date, src_sha256: str
) -> tuple[pl.DataFrame, SessionCounts]:
    """`bars_rth` rows (`BARS_RTH_SCHEMA`, sorted by ticker) from `aggregate_minutes` output and
    the session's day-file rows (`bars_raw` columns)."""
    has = agg.filter(pl.col("n_reg") > 0)
    j = day.join(has, on="ticker", how="inner")
    close = pl.coalesce("o_close", "c_reg")
    vol = pl.col("volume") - pl.col("v_ovn")
    tx = pl.col("transactions") - pl.col("t_ovn")
    out = j.with_columns(close.alias("_c"), (vol < pl.col("v_reg")).alias("_floored")).with_columns(
        pl.lit(session, pl.Date()).alias("session"),
        pl.col("o_reg").alias("open"),
        pl.max_horizontal("h_reg", "_c").alias("high"),
        pl.min_horizontal("l_reg", "_c").alias("low"),
        pl.col("_c").alias("close"),
        pl.max_horizontal(vol, pl.col("v_reg")).alias("volume"),
        pl.max_horizontal(tx, pl.col("t_reg")).cast(pl.Int64).alias("transactions"),
        pl.lit(SRC).alias("src"),
        pl.lit(src_sha256).alias("src_sha256"),
    )
    counts = SessionCounts(
        rows=out.height,
        no_rth=day.join(has, on="ticker", how="anti").height,
        minute_only=has.join(day, on="ticker", how="anti").height,
        volume_floored=int(out["_floored"].sum() or 0),
    )
    out = out.select(list(BARS_RTH_SCHEMA)).cast(BARS_RTH_SCHEMA).sort("ticker")  # type: ignore[arg-type]
    return out, counts


def seam_compare(agg: pl.DataFrame, rth: pl.DataFrame, day: pl.DataFrame) -> pl.DataFrame:
    """Per day-file ticker of one seam session: rebuilt vs day-file values.

    Columns: ticker, liquid (top `SEAM_LIQUID_N` by close·volume), has_rth, m_open, m_high,
    m_low, m_close (exact, minute verification rule), close_bps (|Δ| in bps), close_in_range,
    close_ok."""
    dv = (pl.col("close") * pl.col("volume")).alias("_dv")
    d = day.select("ticker", "open", "high", "low", "close", "volume").with_columns(dv)
    d = d.sort(["_dv", "ticker"], descending=[True, False], nulls_last=True).with_row_index("_r")
    r = rth.select("ticker", *[pl.col(c).alias(f"r_{c}") for c in ("open", "high", "low", "close")])
    j = d.join(r, on="ticker", how="left").join(
        agg.select("ticker", "h_reg16", "l_reg16"), on="ticker", how="left"
    )

    def exact(f: str) -> pl.Expr:
        tol = pl.max_horizontal(pl.lit(MATCH_ABS), pl.col(f).abs() * MATCH_REL)
        return ((pl.col(f) - pl.col(f"r_{f}")).abs() <= tol).fill_null(False).alias(f"m_{f}")

    bps = ((pl.col("r_close") - pl.col("close")).abs() / pl.col("close") * 1e4).alias("close_bps")
    lo = pl.min_horizontal("l_reg16", "r_close")
    hi = pl.max_horizontal("h_reg16", "r_close")
    in_range = (
        (pl.col("close") >= lo - MATCH_ABS) & (pl.col("close") <= hi + MATCH_ABS)
    ).fill_null(False)
    out = j.with_columns(
        (pl.col("_r") < SEAM_LIQUID_N).alias("liquid"),
        pl.col("r_close").is_not_null().alias("has_rth"),
        *[exact(f) for f in ("open", "high", "low", "close")],
        bps,
        in_range.alias("close_in_range"),
    ).with_columns(
        (
            (pl.col("close_bps") <= SEAM_CLOSE_TOL_BPS).fill_null(False) | pl.col("close_in_range")
        ).alias("close_ok")
    )
    cols = ["ticker", "liquid", "has_rth", "m_open", "m_high", "m_low", "m_close", "close_bps",
            "close_in_range", "close_ok"]  # fmt: skip
    return out.select(cols).sort("ticker")


def seam_summary(per_session: dict[dt.date, pl.DataFrame]) -> dict[str, Any]:
    """Pooled liquid match rates over the seam sessions and the lift verdict."""
    rows = []
    for s in sorted(per_session):
        liq = per_session[s].filter(pl.col("liquid"))
        rows.append(
            {
                "session": s.isoformat(),
                "n_liquid": liq.height,
                **{
                    k: round(float(liq[k].mean() or 0.0), 6) if liq.height else None
                    for k in ("m_open", "m_high", "m_low", "m_close", "close_in_range", "close_ok")
                },
                "close_within_tol": round(
                    float((liq["close_bps"] <= SEAM_CLOSE_TOL_BPS).fill_null(False).mean() or 0.0),
                    6,
                )
                if liq.height
                else None,
            }
        )
    allliq = (
        pl.concat([f.filter(pl.col("liquid")) for f in per_session.values()])
        if per_session
        else pl.DataFrame({"close_ok": pl.Series([], dtype=pl.Boolean)})
    )
    n = allliq.height
    rate = float(allliq["close_ok"].mean() or 0.0) if n else 0.0
    if not per_session:
        ok, why = False, "no seam session could be built (minute files 2026-12-01..04 missing)"
    elif rate < SEAM_MIN_MATCH:
        ok, why = (
            False,
            (
                f"seam check failed: liquid close match {rate:.4f} < {SEAM_MIN_MATCH} "
                f"(tolerance {SEAM_CLOSE_TOL_BPS:g} bps or inside the minute range)"
            ),
        )
    else:
        ok, why = True, None
    return {
        "sessions": rows,
        "n_liquid": n,
        "close_match_rate": round(rate, 6),
        "min_match": SEAM_MIN_MATCH,
        "close_tol_bps": SEAM_CLOSE_TOL_BPS,
        "lift_ok": ok,
        "blocked_reason": why,
    }


# --------------------------------------------------------------------------- build


@dataclass
class RthResult:
    built: list[dt.date] = field(default_factory=list)
    reused: list[dt.date] = field(default_factory=list)
    missing_minutes: list[dt.date] = field(default_factory=list)
    served: list[dt.date] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)


def _state_path(paths: DataPaths, year: int) -> Path:
    return paths.state / BUILDER / f"year={year:04d}.json"


def _seam_path(paths: DataPaths) -> Path:
    return paths.state / BUILDER / "seam.json"


def build_rth_bars(
    settings: Settings,
    *,
    roots: Sequence[Path] | None = None,
    force: bool = False,
) -> RthResult:
    """Build `bars_rth` for every calendar session ≥ `SEAM_FIRST` that has a minute file.

    Incremental per session: rows are reused when the (minute sha256, day-file sha256) pair
    is unchanged. Writes one Parquet per year, the manifest entry and `build.bars_rth`."""
    paths = DataPaths.from_settings(settings)
    roots = tuple(roots) if roots is not None else minute_roots(settings)
    cal = pl.read_parquet(paths.calendar).sort("session")
    cal = cal.filter(pl.col("session") >= SEAM_FIRST)
    day_sha = dict(zip(cal["session"].to_list(), cal["src_sha256"].to_list(), strict=True))
    sessions: list[dt.date] = cal["session"].to_list()
    res = RthResult()
    seam_old = json.loads(_seam_path(paths).read_text()) if _seam_path(paths).is_file() else {}
    seam: dict[dt.date, pl.DataFrame] = {}
    counts: dict[str, dict[str, int]] = {}
    updates: dict[str, str | None] = {}

    for year in sorted({s.year for s in sessions}):
        out_p = paths.bars_rth_year(year)
        state_p = _state_path(paths, year)
        state_old = json.loads(state_p.read_text()) if state_p.is_file() else {}
        old = pl.read_parquet(out_p) if (out_p.is_file() and not force) else None
        bars_year = paths.bars_raw_year(year)
        parts: list[pl.DataFrame] = []
        state_new: dict[str, Any] = {}
        for s in (d for d in sessions if d.year == year):
            key = s.isoformat()
            try:
                mpath = find_minute_file(s, roots)
            except MinuteFileMissing:
                res.missing_minutes.append(s)
                continue
            st = mpath.stat()
            prev = state_old.get(key)
            same_src = (
                prev is not None
                and prev.get("src") == str(mpath)
                and prev.get("src_size") == st.st_size
                and prev.get("src_mtime_ns") == st.st_mtime_ns
                and prev.get("day_sha256") == day_sha[s]
            )
            if same_src and old is not None and (s >= RTH_START or key in seam_old):
                rows = old.filter(pl.col("session") == s)
                if rows.height == prev["counts"]["rows"]:
                    parts.append(rows)
                    state_new[key] = prev
                    counts[key] = prev["counts"]
                    if s < RTH_START:
                        seam[s] = pl.DataFrame(seam_old[key]).cast({"close_bps": pl.Float64})
                    res.reused.append(s)
                    continue
            msha = sha256_file(mpath)
            day = pl.read_parquet(bars_year).filter(pl.col("session") == s)
            raw = read_minute_file(mpath)
            agg = aggregate_minutes(raw, s)
            del raw
            rows, c = rth_rows(agg, day, s, msha)
            if s < RTH_START:
                seam[s] = seam_compare(agg, rows, day)
            del agg, day
            parts.append(rows)
            counts[key] = c.__dict__.copy()
            state_new[key] = {
                "src": str(mpath),
                "src_size": st.st_size,
                "src_mtime_ns": st.st_mtime_ns,
                "src_sha256": msha,
                "day_sha256": day_sha[s],
                "counts": counts[key],
            }
            res.built.append(s)
            log.info("bars_rth %s: %d rows (no_rth %d)", key, c.rows, c.no_rth)
        rel = out_p.relative_to(paths.parquet).as_posix()
        if not parts:
            settings.ensure_writable(out_p).unlink(missing_ok=True)
            updates[rel] = None
            continue
        df = pl.concat(parts).sort("session", "ticker")
        data = parquet_bytes(df)
        if not (out_p.is_file() and out_p.read_bytes() == data):
            atomic_write_bytes(out_p, data, settings)
        updates[rel] = sha256_bytes(data)
        atomic_write_bytes(state_p, (canonical_json(state_new) + "\n").encode(), settings)

    seam_doc = {
        s.isoformat(): f.with_columns(pl.col("close_bps").cast(pl.Float64)).to_dict(as_series=False)
        for s, f in sorted(seam.items())
    }
    atomic_write_bytes(_seam_path(paths), (json.dumps(seam_doc) + "\n").encode(), settings)
    summary = seam_summary(seam)
    built_all = sorted(res.built + res.reused)
    # served: contiguous run of calendar sessions from RTH_START with bars_rth
    served = []
    for s in (d for d in sessions if d >= RTH_START):
        if s not in built_all:
            break
        served.append(s)
    res.served = served if summary["lift_ok"] else []
    res.info = {
        "rth_start": RTH_START.isoformat(),
        "served_first": served[0].isoformat() if served else None,
        "served_last": served[-1].isoformat() if served else None,
        "n_served": len(served),
        "lift_ok": bool(summary["lift_ok"] and served),
        "blocked_reason": summary["blocked_reason"]
        or (None if served else "no bars_rth session from 2026-12-07 on"),
        "missing_minute_sessions": [d.isoformat() for d in res.missing_minutes],
        "seam": summary,
        "seam_failed_liquid_tickers_spanning": _failed_spanning(seam, parts_tickers(paths)),
        "counts": dict(sorted(counts.items())),
        "definitions": "P-M5-1: open=first regular open; close=close-bar open else last regular "
        "close; high/low=regular minutes widened by close; volume=day-overnight (floor RTH)",
    }
    update_manifest(paths, settings, updates, builder=BUILDER, build_info=res.info)
    return res


def parts_tickers(paths: DataPaths) -> set[str]:
    """Tickers with a served-range bars_rth row (≥ RTH_START), from the written files."""
    files = sorted(paths.bars_rth.glob("year=*/data.parquet"))
    if not files:
        return set()
    lf = pl.scan_parquet(files).filter(pl.col("session") >= RTH_START).select("ticker").unique()
    return set(lf.collect()["ticker"].to_list())


def _failed_spanning(seam: dict[dt.date, pl.DataFrame], after: set[str]) -> int:
    """Liquid tickers whose seam close check failed on some seam session and that have bars on
    the served side: their indicator windows span 2026-12-04 -> 07 across a failed check."""
    bad: set[str] = set()
    for f in seam.values():
        bad |= set(f.filter(pl.col("liquid") & ~pl.col("close_ok"))["ticker"].to_list())
    return len(bad & after)


def rth_build_info(paths: DataPaths) -> dict[str, Any] | None:
    """`build.bars_rth` from the manifest (None if never built)."""
    info = read_manifest(paths)["build"].get(BUILDER)
    return dict(info) if isinstance(info, dict) else None


def seam_frame(paths: DataPaths) -> pl.DataFrame:
    """Per-session seam rows (session + `seam_compare` columns) from the last build."""
    p = _seam_path(paths)
    if not p.is_file():
        return pl.DataFrame()
    doc = json.loads(p.read_text())
    parts = [
        pl.DataFrame(v).with_columns(pl.lit(dt.date.fromisoformat(k)).alias("session"))
        for k, v in sorted(doc.items())
    ]
    return pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trdl.minute.rth_bars")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    res = build_rth_bars(load_settings(), force=a.force)
    i = res.info
    print(f"built {len(res.built)}, reused {len(res.reused)}, "
          f"missing minutes {[d.isoformat() for d in res.missing_minutes]}")  # fmt: skip
    print(f"seam: liquid close match {i['seam']['close_match_rate']:.4f} "
          f"(n={i['seam']['n_liquid']}); lift_ok={i['lift_ok']}")  # fmt: skip
    if i["blocked_reason"]:
        print(f"blocked: {i['blocked_reason']}")
    print(f"served: {i['served_first']} .. {i['served_last']} ({i['n_served']} sessions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
