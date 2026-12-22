"""Download the free v2 sources: short interest (Massive, current plan), French factors, FRED VIX.

Bodies are stored verbatim under data/raw_api/ with .sha256 sidecars and manifest lines.
Short interest is one file per settlement date; dates already stored and verified are skipped.
Usage: uv run python scripts/acquire/free_sync.py [--from-year 2017]
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import requests
from _common import (
    API_BASE,
    RAW_API,
    MassiveClient,
    append_manifest,
    now_utc,
    verified,
    write_verbatim,
)

SI = "/stocks/v1/short-interest"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "french/ff5_daily.zip": FRENCH + "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "french/mom_daily.zip": FRENCH + "F-F_Momentum_Factor_daily_CSV.zip",
    "fred/VIXCLS.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS",
}


def settlement_dates(c: MassiveClient, year: int) -> list[str]:
    """FINRA settlement dates of `year`, from liquid tickers that print on every one."""
    out: set[str] = set()
    for t in ("SPY", "AAPL", "MSFT"):
        r = c.get(API_BASE + SI, {"ticker": t, "settlement_date.gte": f"{year}-01-01",
                                  "settlement_date.lte": f"{year}-12-31", "limit": 1000})  # fmt: skip
        r.raise_for_status()
        out |= {x["settlement_date"] for x in r.json()["results"]}
    return sorted(out)


def short_interest(c: MassiveClient, year: int) -> tuple[int, int]:
    """One request per settlement date. Never page across dates: the vendor cursor skips the rest
    of a date when a page ends inside it (seen 2026-12-21: 1,334 of 16,583 rows kept)."""
    rows = dates = 0
    for d in settlement_dates(c, year):
        path = RAW_API / "short_interest" / f"settlement_date={d}.json"
        dates += 1
        if verified(path):
            continue
        params = {"settlement_date": d, "limit": 50000}
        js, status = c.fetch_store(API_BASE + SI, params, path, RAW_API / "manifest.jsonl", SI)
        if status != 200 or js is None or js.get("next_url"):
            path.unlink()
            raise SystemExit(f"short interest {d}: HTTP {status} or more than one page")
        rows += len(js["results"])
    return dates, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-year", type=int, default=2017)
    a = ap.parse_args()
    for rel, url in FILES.items():
        r = requests.get(url, timeout=60, headers={"User-Agent": "TRDL-research-bot"})
        r.raise_for_status()
        sha = write_verbatim(RAW_API / rel, r.content)
        append_manifest(
            RAW_API / "manifest.jsonl",
            {"endpoint": rel, "url": url, "fetched_at": now_utc(), "sha256": sha,
             "path": f"data/raw_api/{rel}", "bytes": len(r.content), "http_status": 200},
        )  # fmt: skip
        print(rel, len(r.content))
    c, today = MassiveClient(min_interval=0.2), datetime.now(UTC).date()
    for y in range(a.from_year, today.year + 1):
        dates, n = short_interest(c, y)
        print(f"short interest {y}: {dates} dates, {n} new rows", flush=True)


if __name__ == "__main__":
    main()
