"""Download Massive reference data (verbatim, paginated) into data/raw_api/.

Usage:
  uv run python scripts/acquire/reference_sync.py splits dividends tickers_current tickers_inactive
  uv run python scripts/acquire/reference_sync.py snapshots [--start 2016-12-01] [--end today] [--active true,false]
  uv run python scripts/acquire/reference_sync.py events     # needs snapshots + tickers_* done first

Layout: data/raw_api/<dataset>/<slice>/page_00001.json (+ .sha256). A slice is complete when
_COMPLETE.json exists and every page matches its sha256; complete slices are skipped on rerun,
incomplete ones are re-fetched from page 1 (cursors are not resumable).
Manifest (one line per HTTP response): data/raw_api/manifest.jsonl
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import API_BASE, RAW_API, MassiveClient, now_utc, verified, write_verbatim  # noqa: E402

MANIFEST = RAW_API / "manifest.jsonl"
START = "2016-12-01"


def slice_complete(d: Path) -> bool:
    m = d / "_COMPLETE.json"
    if not m.exists():
        return False
    info = json.loads(m.read_text())
    pages = sorted(d.glob("page_*.json"))
    return len(pages) == info["pages"] and all(verified(p) for p in pages)


def paginate(
    c: MassiveClient, d: Path, endpoint: str, params: dict, extra: dict | None = None
) -> int:
    """Fetch all pages of endpoint into directory d. Returns number of result rows."""
    if slice_complete(d):
        info = json.loads((d / "_COMPLETE.json").read_text())
        print(f"  skip {d.relative_to(RAW_API)} ({info['pages']} pages, {info['rows']} rows)")
        return info["rows"]
    if d.exists():
        shutil.rmtree(d)
    url, p, page, rows = API_BASE + endpoint, dict(params), 0, 0
    while url:
        page += 1
        j, status = c.fetch_store(
            url,
            p,
            d / f"page_{page:05d}.json",
            MANIFEST,
            endpoint,
            {"slice": str(d.relative_to(RAW_API)), "page": page, **(extra or {})},
        )
        if status != 200 or j is None:
            raise RuntimeError(f"HTTP {status} on {endpoint} {p} page {page}")
        res = j.get("results")
        rows += len(res) if isinstance(res, list) else (1 if res else 0)
        url, p = j.get("next_url"), None  # next_url carries the cursor + original params
    write_verbatim(
        d / "_COMPLETE.json",
        json.dumps(
            {
                "endpoint": endpoint,
                "params": params,
                "pages": page,
                "rows": rows,
                "completed_at": now_utc(),
            },
            indent=1,
        ).encode(),
    )
    print(f"  done {d.relative_to(RAW_API)}: {page} pages, {rows} rows")
    return rows


def month_starts(start: str, end: str):
    y, m = int(start[:4]), int(start[5:7])
    while f"{y:04d}-{m:02d}-01" <= end:
        yield f"{y:04d}-{m:02d}-01"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "what",
        nargs="+",
        choices=[
            "splits",
            "dividends",
            "tickers_current",
            "tickers_inactive",
            "snapshots",
            "events",
        ],
    )
    ap.add_argument("--start", default=START)
    ap.add_argument("--end", default=date.today().isoformat())
    ap.add_argument("--active", default="true,false")
    ap.add_argument("--rps", type=float, default=5.0, help="max requests per second")
    a = ap.parse_args()
    c = MassiveClient(min_interval=1.0 / a.rps)
    today = date.today().isoformat()
    for w in a.what:
        print(w)
        if w == "splits":
            # all splits incl. announced future ones; execution_date >= start
            paginate(
                c,
                RAW_API / "splits" / f"execdate_gte_{a.start}_as_of_{today}",
                "/stocks/v1/splits",
                {"execution_date.gte": a.start, "limit": 5000, "sort": "execution_date.asc"},
            )
        elif w == "dividends":
            paginate(
                c,
                RAW_API / "dividends" / f"exdate_gte_{a.start}_as_of_{today}",
                "/stocks/v1/dividends",
                {"ex_dividend_date.gte": a.start, "limit": 5000, "sort": "ex_dividend_date.asc"},
            )
        elif w == "tickers_current":
            paginate(
                c,
                RAW_API / "tickers" / f"current_active_as_of_{today}",
                "/v3/reference/tickers",
                {
                    "market": "stocks",
                    "active": "true",
                    "limit": 1000,
                    "sort": "ticker",
                    "order": "asc",
                },
            )
        elif w == "tickers_inactive":
            paginate(
                c,
                RAW_API / "tickers" / f"all_inactive_as_of_{today}",
                "/v3/reference/tickers",
                {
                    "market": "stocks",
                    "active": "false",
                    "limit": 1000,
                    "sort": "ticker",
                    "order": "asc",
                },
            )
        elif w == "snapshots":
            for d in month_starts(a.start, a.end):
                for act in a.active.split(","):
                    paginate(
                        c,
                        RAW_API / "ticker_snapshots" / f"date={d}" / f"active={act}",
                        "/v3/reference/tickers",
                        {
                            "market": "stocks",
                            "active": act,
                            "date": d,
                            "limit": 1000,
                            "sort": "ticker",
                            "order": "asc",
                        },
                    )
        elif w == "events":
            run_events(c)
        print(f"  requests so far: {c.n_requests}")


def iter_ticker_rows():
    for f in sorted(RAW_API.glob("ticker_snapshots/*/*/page_*.json")) + sorted(
        RAW_API.glob("tickers/*/page_*.json")
    ):
        yield from json.loads(f.read_bytes()).get("results") or []


def run_events(c: MassiveClient) -> None:
    """Ticker-change events only for composite FIGIs seen under >1 ticker in the reference data.

    Fetching events for every FIGI would be ~tens of thousands of requests; a FIGI whose ticker
    never changed across monthly snapshots + current + inactive lists has no ticker_change of interest
    in the window except possibly a change and change-back inside one month (accepted gap, documented).
    """
    figi_tickers: dict[str, set[str]] = {}
    for r in iter_ticker_rows():
        f = r.get("composite_figi")
        if f:
            figi_tickers.setdefault(f, set()).add(r["ticker"])
    multi = sorted(f for f, t in figi_tickers.items() if len(t) > 1)
    print(
        f"  {len(figi_tickers)} composite FIGIs, {len(multi)} seen under >1 ticker -> {len(multi)} event requests"
    )
    base = RAW_API / "ticker_events"
    for i, f in enumerate(multi, 1):
        p = base / f"{f}.json"
        if verified(p):
            continue
        j, status = c.fetch_store(
            API_BASE + f"/vX/reference/tickers/{f}/events",
            {"types": "ticker_change"},
            p,
            MANIFEST,
            "/vX/reference/tickers/{id}/events",
            {"composite_figi": f},
        )
        if status not in (200, 404):
            print(f"  WARN {f}: HTTP {status}")
        if i % 200 == 0:
            print(f"  {i}/{len(multi)}")
    (base / "_FIGIS_REQUESTED.txt").write_text("\n".join(multi) + "\n")


if __name__ == "__main__":
    main()
