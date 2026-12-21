"""Estimate half-spreads from exchange trades and compare them with the cost-tier assumptions.

There are no quotes on our plan. On an exchange, a price that goes p -> q -> p between consecutive
trades is usually the bid and the ask taking turns, so |q - p| approximates the quoted spread.
Off-exchange prints (they have `trf_id`) can fill inside the spread and are dropped.

Sample: development period only, common stocks, seeded. Tiers use the prior 20 sessions' median
dollar volume, as the engine does. Output: a CSV of windows plus a printed summary.
Usage: uv run python scripts/estimate_spreads.py [--per-year 6] [--names 3]
"""

from __future__ import annotations

import argparse
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent / "acquire"))
from _common import API_BASE, DATA, MassiveClient

NY = ZoneInfo("America/New_York")
WINDOWS = ("09:35", "10:01", "15:50")
MINUTES = 2
TIERS = {"T1": (100e6, 1e15), "T2": (25e6, 100e6), "T3": (10e6, 25e6), "T4": (2e6, 10e6)}
ASSUMED = {"T1": (3.0, 2.0), "T2": (6.0, 4.0), "T3": (12.0, 8.0), "T4": (25.0, 15.0)}
KEEP = {3, 14, 37, 41}  # automatic, sweep, odd lot, trade-through exempt
_local = threading.local()


def sample(per_year: int, names: int, seed: int = 20261221) -> list[dict]:
    rng = random.Random(seed)
    types = pl.read_parquet(DATA / "parquet/identity/securities.parquet", columns=["sid", "type"])
    stocks = (
        pl.read_parquet(DATA / "parquet/identity/ticker_map.parquet")
        .join(types.filter(pl.col("type") == "CS"), on="sid")
        .select("ticker", "start", "end")
    )
    out = []
    for year in range(2017, 2023):
        bars = pl.read_parquet(
            DATA / f"parquet/bars_raw/year={year}/data.parquet",
            columns=["session", "ticker", "close", "volume"],
        )
        days = bars["session"].unique().sort().to_list()
        for i in sorted(rng.sample(range(20, len(days)), per_year)):
            prior = (
                bars.filter(pl.col("session").is_in(days[i - 20 : i]))
                .group_by("ticker")
                .agg(
                    mdv=(pl.col("close") * pl.col("volume")).median(),
                    n=pl.len(),
                    price=pl.col("close").sort_by("session").last(),
                )
                .filter((pl.col("n") == 20) & (pl.col("price") > 5))
                .join(stocks, on="ticker")
                .filter(pl.lit(days[i]).is_between(pl.col("start"), pl.col("end")))
                .sort("ticker")
            )
            for tier, (lo, hi) in TIERS.items():
                pool = prior.filter((pl.col("mdv") >= lo) & (pl.col("mdv") < hi)).to_dicts()
                for r in rng.sample(pool, min(names, len(pool))):
                    for w in WINDOWS:
                        out.append(dict(session=days[i], ticker=r["ticker"], tier=tier, window=w))
    return out


def ns(day: date, clock: str, plus: int = 0) -> int:
    t = datetime.fromisoformat(f"{day}T{clock}:00").replace(tzinfo=NY) + timedelta(minutes=plus)
    return int(t.timestamp()) * 10**9


def measure(job: dict) -> dict:
    if not hasattr(_local, "client"):
        _local.client = MassiveClient(min_interval=0.1)
    r = _local.client.get(
        f"{API_BASE}/v3/trades/{job['ticker']}",
        {"timestamp.gte": ns(job["session"], job["window"]),
         "timestamp.lt": ns(job["session"], job["window"], MINUTES),
         "order": "asc", "sort": "timestamp", "limit": 50000},
    )  # fmt: skip
    r.raise_for_status()
    p = np.array(
        [t["price"] for t in r.json().get("results", [])
         if "trf_id" not in t and set(t.get("conditions", [])) <= KEEP]
    )  # fmt: skip
    out = job | dict(n_trades=len(p), n_bounces=0, half_bps=None, price=None)
    if len(p) >= 3:
        q = p[np.r_[True, np.diff(p) != 0]]  # one entry per price change
        out["price"] = float(np.median(p))
        if len(q) >= 3:
            b = np.abs(q[1:-1] - q[:-2])[q[2:] == q[:-2]]
            out["n_bounces"] = len(b)
            if len(b) >= 3:
                out["half_bps"] = float(np.median(b) / 2 / out["price"] * 1e4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-year", type=int, default=6)
    ap.add_argument("--names", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    jobs = sample(a.per_year, a.names)
    with ThreadPoolExecutor(8) as ex:
        df = pl.DataFrame(list(ex.map(measure, jobs)), infer_schema_length=None)
    out = DATA / "reports" / "spread_estimate.csv"
    df.write_csv(out)
    print(f"{df.height} windows, {time.time() - t0:.0f}s -> {out}")
    print("tier window  n  usable  p25  median  p75  p90 | assumed half-spread, + slippage (bps)")
    for (tier, w), g in sorted(df.group_by("tier", "window")):
        h = g["half_bps"].drop_nulls()
        qs = "  ".join(f"{h.quantile(x):6.1f}" for x in (0.25, 0.5, 0.75, 0.9)) if len(h) else "-"
        s, sl = ASSUMED[tier]
        print(f"{tier} {w} {g.height:4d} {len(h):4d}  {qs} | {s:.0f}, {s + sl:.0f}")


if __name__ == "__main__":
    main()
