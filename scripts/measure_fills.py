# ruff: noqa: E402
"""Compare modelled fills with exchange trades on the orders the in-play rules would place.

Per leg: `ref` is the engine's price before cost bps (worse of the minute's open and average for
timed orders, the level or gap open for stops). Real prices come from exchange trades in the first
SECONDS after the order. `typical` = their VWAP plus the estimated half-spread; `bad` = the worst
of them. Both are signed bps beyond `ref` (positive = the engine needs at least that much cost).
Prints fill quality only, never returns, so it costs no trial. Development period only.
Usage: uv run python scripts/measure_fills.py [--orders 100]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent / "acquire")]
from _common import API_BASE, DATA, MassiveClient
from estimate_spreads import KEEP, TIERS, ns

from trdl.config import EngineConfig, load_settings
from trdl.data.store import Store
from trdl.engine.costs import cost_bps
from trdl.intraday.data import _paths, dev_days
from trdl.intraday.engine import select
from trdl.intraday.signals import Rule, clock, execution, snapshot
from trdl.minute.sessions import n_regular_minutes

SECONDS = 10
CFG = EngineConfig()


def orders(per_rule: int) -> list[dict]:
    rng = random.Random(20261222)
    s = load_settings()
    days = dev_days(Store(s))[15:]
    out = []
    for path in sorted(Path("rules/inplay").glob("J*.toml")):
        rule = Rule.load(path)
        sign = -1 if rule.direction == "short" else 1
        n = 0
        for d in rng.sample(days, len(days)):
            if n == per_rule:
                break
            if rule.leave >= n_regular_minutes(d):
                continue
            bars_path, meta = _paths(s, d, "inplay")
            names = json.loads(meta.read_text())["universe"]
            bars = pl.read_parquet(bars_path)
            snap = snapshot(bars, names, rule.cutoff).with_columns(session=pl.lit(d))
            picks = select(snap, rule)
            ranges = {r["ticker"]: r["day_range"] for r in names if r["day_range"]}
            mine = bars.filter(pl.col("ticker").is_in(picks["ticker"].to_list()))
            fills = execution(mine, rule.enter, rule.leave, rule, ranges)
            rows = fills.join(picks.select("ticker", "mdv", "adv"), on="ticker").sort("ticker")
            if not rows.height:
                continue
            r = rng.choice(rows.to_dicts())
            n += 1
            base = dict(rule=path.stem, session=d, ticker=r["ticker"], mdv=r["mdv"], adv=r["adv"])
            for leg, side in (("entry", sign), ("exit", -sign)):
                worse = max if side == 1 else min
                kind = "entry" if leg == "entry" else r["exit_reason"]
                out.append(base | dict(kind=kind, side=side, minute=r[leg + "_minute"],
                                       ref=worse(r[leg + "_open"], r[leg + "_typical"])))  # fmt: skip
    return out


def measure(job: dict) -> dict:
    c = MassiveClient(min_interval=0.0)
    start = ns(job["session"], clock(job["minute"]))
    r = c.get(f"{API_BASE}/v3/trades/{job['ticker']}",
              {"timestamp.gte": start, "timestamp.lt": start + 60 * 10**9, "order": "asc",
               "sort": "timestamp", "limit": 50000})  # fmt: skip
    r.raise_for_status()
    t = [
        (x["sip_timestamp"], x["price"], x["size"])
        for x in r.json().get("results", [])
        if "trf_id" not in x and set(x.get("conditions", [])) <= KEEP
    ]
    side, ref = job["side"], job["ref"]
    tier = next((k for k, (lo, hi) in TIERS.items() if lo <= job["mdv"] < hi), "T4")
    cost = cost_bps(ref, job["mdv"], math.ceil(10_000 / ref), job["adv"], CFG).total
    out = job | dict(tier=tier, model=cost, typical=None, bad=None, trades=len(t))
    if not t:
        return out
    ts, p, q = (np.array(v, dtype=float) for v in zip(*t, strict=True))
    begin = float(start)
    if job["kind"] == "stop":  # the order goes in when a trade first reaches the level
        hit = np.flatnonzero(side * (p - ref) >= -1e-9)
        if not len(hit):
            return out
        begin = ts[hit[0]]
    window = (ts >= begin) & (ts < begin + SECONDS * 1e9)
    if not window.any():
        window = np.arange(len(ts)) == np.flatnonzero(ts >= begin)[0]
    moves = p[np.r_[True, np.diff(p) != 0]]
    bounce = np.abs(moves[1:-1] - moves[:-2])[moves[2:] == moves[:-2]] if len(moves) > 2 else []
    half = float(np.median(bounce)) / 2 if len(bounce) else 0.005
    vwap = float((p[window] * q[window]).sum() / q[window].sum())
    worst = float((p[window] * side).max() * side)
    out["half"] = half / ref * 1e4
    out["typical"] = side * (vwap + side * half - ref) / ref * 1e4
    out["bad"] = side * (worst - ref) / ref * 1e4
    return out


def table(df: pl.DataFrame, by: list[str]) -> None:
    g = (
        df.filter(pl.col("typical").is_not_null())
        .group_by(by)
        .agg(
            n=pl.len(),
            half=pl.col("half").median(),
            half_p90=pl.col("half").quantile(0.9),
            typ_mean=pl.col("typical").clip(-300, 300).mean(),
            typ_se=pl.col("typical").clip(-300, 300).std() / pl.len().sqrt(),
            typ_med=pl.col("typical").median(),
            typ_p75=pl.col("typical").quantile(0.75),
            bad_mean=pl.col("bad").clip(-300, 300).mean(),
            bad_p75=pl.col("bad").quantile(0.75),
            model=pl.col("model").mean(),
        )
        .sort(by)
    )
    with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=170, float_precision=1):
        print(g)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", type=int, default=100)
    a = ap.parse_args()
    t0 = time.time()
    jobs = orders(a.orders)
    print(f"{len(jobs)} legs picked, {time.time() - t0:.0f}s", flush=True)
    with ThreadPoolExecutor(8) as ex:
        df = pl.DataFrame(list(ex.map(measure, jobs)), infer_schema_length=None)
    df = df.with_columns(
        when=pl.when(pl.col("kind") == "stop").then(pl.lit("stop"))
        .when(pl.col("minute") < 10).then(pl.lit("09:36"))
        .when(pl.col("minute") < 100).then(pl.lit("10:01/10:31"))
        .otherwise(pl.lit("15:31+"))
    )  # fmt: skip
    df.write_csv(DATA / "reports" / "fill_measurement.csv")
    print(f"{time.time() - t0:.0f}s; no usable trades: {df['typical'].null_count()} of {df.height}")
    table(df, ["when"])
    table(df, ["when", "tier"])
    table(df, ["rule", "kind"])


if __name__ == "__main__":
    main()
