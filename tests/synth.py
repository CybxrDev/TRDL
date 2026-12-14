"""Synthetic market builder shared by every test (spec §15).

A `SynthMarket` is a declarative spec of sessions, tickers with OHLCV paths, splits,
dividends, ticker snapshots and ticker events. It writes:

* a raw root: `us_stocks_sip/day_aggs_v1/YYYY/MM/YYYY-MM-DD.csv.gz` with the real header
  `ticker,volume,open,close,high,low,window_start,transactions` and `window_start` = ns UTC of
  midnight America/New_York (05:00Z in winter, 04:00Z in summer);
* an API source dir in either layout: legacy `urls.jsonl` + `<sha256(url)>.json` +
  `<file>.sha256` sidecars, or `manifest.jsonl` with inline `sha256`. Paginated endpoints are
  real chains: page 1 has the plain query, later pages `?cursor=<base64url(query string)>`, every
  page but the last has `next_url`.

Invariants: output depends only on the spec (gzip mtime=0, fixed key order, no clocks); prices
are raw as traded (the spec author is responsible for applying the split jump to the path);
nothing is ever written under the real `$TRDL_RAW_ROOT`.
"""

from __future__ import annotations

import base64
import datetime as dt
import gzip
import hashlib
import io
import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit
from zoneinfo import ZoneInfo

HEADER = "ticker,volume,open,close,high,low,window_start,transactions"
API_BASE = "https://api.massive.com"
FETCHED_AT = "2026-01-01T00:00:00Z"
_NY = ZoneInfo("America/New_York")

# --------------------------------------------------------------------------- spec types


@dataclass
class Bar:
    open: float
    high: float
    low: float
    close: float
    volume: float = 1_000_000.0
    transactions: int | None = 1000
    window_start_ns: int | None = None  # None -> derived from the session date


@dataclass(frozen=True)
class Split:
    ticker: str
    execution_date: dt.date
    split_from: float
    split_to: float
    id: str = ""


@dataclass(frozen=True)
class Dividend:
    ticker: str
    ex_date: dt.date
    cash_amount: float
    pay_date: dt.date | None = None
    record_date: dt.date | None = None
    declaration_date: dt.date | None = None
    currency: str = "USD"
    dividend_type: str = "CD"
    frequency: int = 4
    id: str = ""


@dataclass(frozen=True)
class TickerRef:
    """One row of a `/v3/reference/tickers` listing. None fields are omitted, like the API."""

    ticker: str
    composite_figi: str | None = None
    cik: str | None = None
    name: str | None = None
    type: str = "CS"
    active: bool = True
    share_class_figi: str | None = None
    primary_exchange: str = "XNAS"
    list_date: dt.date | None = None
    delisted_utc: str | None = None

    def to_json(self) -> dict[str, object]:
        d: dict[str, object] = {
            "ticker": self.ticker,
            "name": self.name or f"{self.ticker} Synthetic Inc",
            "market": "stocks",
            "locale": "us",
            "primary_exchange": self.primary_exchange,
            "type": self.type,
            "active": self.active,
            "currency_name": "usd",
            "cik": self.cik,
            "composite_figi": self.composite_figi,
            "share_class_figi": self.share_class_figi,
            "list_date": self.list_date.isoformat() if self.list_date else None,
            "delisted_utc": self.delisted_utc,
            "last_updated_utc": FETCHED_AT,
        }
        return {k: v for k, v in d.items() if v is not None}


@dataclass(frozen=True)
class TickerEvent:
    composite_figi: str
    date: dt.date
    ticker: str


def business_days(start: dt.date, end: dt.date, holes: Iterable[dt.date] = ()) -> list[dt.date]:
    """Mon–Fri in [start, end] minus `holes`."""
    skip = set(holes)
    out, d = [], start
    while d <= end:
        if d.weekday() < 5 and d not in skip:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def window_start_ns(session: dt.date) -> int:
    """ns since epoch of midnight America/New_York on `session` (DST-aware)."""
    local = dt.datetime(session.year, session.month, session.day, tzinfo=_NY)
    return int(local.timestamp()) * 1_000_000_000


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def _id(prefix: str, *parts: object) -> str:
    return prefix + hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:40]


def _gzip(data: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        gz.write(data)
    return buf.getvalue()


def _guard(target: Path) -> None:
    real = os.environ.get("TRDL_RAW_ROOT")
    if real and target.resolve().is_relative_to(Path(real).resolve()):
        raise RuntimeError(f"synth refuses to write under TRDL_RAW_ROOT: {target}")


# --------------------------------------------------------------------------- market


@dataclass
class SynthMarket:
    start: dt.date
    end: dt.date
    holes: frozenset[dt.date] = frozenset()
    bars: dict[str, dict[dt.date, Bar]] = field(default_factory=dict)
    duplicate_rows: list[tuple[str, dt.date]] = field(default_factory=list)
    splits: list[Split] = field(default_factory=list)
    dividends: list[Dividend] = field(default_factory=list)
    snapshots: dict[dt.date | None, list[TickerRef]] = field(default_factory=dict)
    events: list[TickerEvent] = field(default_factory=list)

    @property
    def sessions(self) -> list[dt.date]:
        return business_days(self.start, self.end, self.holes)

    def session(self, i: int) -> dt.date:
        return self.sessions[i]

    # ---- bars
    def add_ticker(
        self,
        ticker: str,
        closes: Sequence[float],
        *,
        start: int | dt.date = 0,
        opens: Sequence[float] | None = None,
        volume: float = 1_000_000.0,
        skip: Iterable[dt.date] = (),
    ) -> list[dt.date]:
        """Add one bar per close on consecutive sessions from `start` (index or date), skipping
        `skip`. open defaults to the previous close (first: close); high/low = max/min(o,c)±1%.
        Returns the sessions used."""
        sess = self.sessions
        i = sess.index(start) if isinstance(start, dt.date) else start
        skipped = set(skip)
        days = [d for d in sess[i:] if d not in skipped][: len(closes)]
        if len(days) < len(closes):
            raise ValueError(f"{ticker}: price path longer than remaining sessions")
        prev = closes[0]
        for k, (d, c) in enumerate(zip(days, closes, strict=True)):
            o = opens[k] if opens is not None else prev
            self.set_bar(ticker, d, Bar(o, max(o, c) * 1.01, min(o, c) * 0.99, c, volume))
            prev = c
        return days

    def set_bar(self, ticker: str, session: dt.date, bar: Bar) -> None:
        self.bars.setdefault(ticker, {})[session] = bar

    def bar(self, ticker: str, session: dt.date) -> Bar:
        return self.bars[ticker][session]

    def ref(self, snapshot_date: dt.date | None, *refs: TickerRef) -> None:
        """Add rows to the dated snapshot (or the undated all-tickers listing if None)."""
        self.snapshots.setdefault(snapshot_date, []).extend(refs)

    def rows_for(self, session: dt.date) -> list[tuple[str, Bar]]:
        rows = [(t, b[session]) for t, b in sorted(self.bars.items()) if session in b]
        rows += [(t, self.bars[t][session]) for t, d in self.duplicate_rows if d == session]
        return rows

    # ---- writers
    def write_raw_root(self, root: Path) -> list[Path]:
        """Write one day flat file per session (also sessions with zero rows)."""
        _guard(root)
        out = []
        for d in self.sessions:
            lines = [HEADER]
            for t, b in self.rows_for(d):
                ws = b.window_start_ns if b.window_start_ns is not None else window_start_ns(d)
                tx = "" if b.transactions is None else str(b.transactions)
                nums = ",".join(_num(x) for x in (b.volume, b.open, b.close, b.high, b.low))
                lines.append(f"{t},{nums},{ws},{tx}")
            p = (
                root
                / "us_stocks_sip/day_aggs_v1"
                / f"{d:%Y}"
                / f"{d:%m}"
                / f"{d.isoformat()}.csv.gz"
            )
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(_gzip(("\n".join(lines) + "\n").encode()))
            out.append(p)
        return out

    def write_api_source(self, src: Path, layout: str = "manifest", **kw: object) -> list[Page]:
        return write_api_source(
            src,
            layout=layout,
            start=self.start,
            end=self.end,
            splits=self.splits,
            dividends=self.dividends,
            snapshots=self.snapshots,
            events=self.events,
            **kw,  # type: ignore[arg-type]
        )


# --------------------------------------------------------------------------- API source


@dataclass(frozen=True)
class Page:
    url: str  # as recorded in the manifest (may carry apiKey if requested)
    file: Path  # absolute
    sha256: str
    endpoint: str
    query: dict[str, str]  # decoded: plain query merged with cursor contents
    next_url: str | None


def encode_cursor(query: dict[str, str]) -> str:
    return base64.urlsafe_b64encode(urlencode(sorted(query.items())).encode()).decode().rstrip("=")


def decode_cursor(cursor: str) -> dict[str, str]:
    raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode()
    return dict(parse_qsl(raw, keep_blank_values=True))


def _chain(path: str, query: dict[str, str], results: list[dict], page_size: int):
    """Yield (url, body, decoded_query) for each page of a paginated listing."""
    chunks = [results[i : i + page_size] for i in range(0, len(results), page_size)] or [[]]
    urls = [f"{API_BASE}{path}?{urlencode(query)}"]
    for k in range(1, len(chunks)):
        cur = encode_cursor({"ap": str(k * page_size), "as": "", **query})
        urls.append(f"{API_BASE}{path}?cursor={cur}")
    for k, chunk in enumerate(chunks):
        body: dict[str, object] = {"results": chunk, "status": "OK"}
        body["request_id"] = hashlib.sha256(urls[k].encode()).hexdigest()[:32]
        if path.endswith("/tickers"):
            body["count"] = len(chunk)
        if k + 1 < len(chunks):
            body["next_url"] = urls[k + 1]
        yield urls[k], body, {**query, **({"ap": str(k * page_size), "as": ""} if k else {})}


def _d(x: dt.date | None) -> str | None:
    return x.isoformat() if x else None


def write_api_source(
    src: Path,
    *,
    layout: str = "manifest",
    start: dt.date,
    end: dt.date,
    splits: Sequence[Split] = (),
    dividends: Sequence[Dividend] = (),
    snapshots: dict[dt.date | None, list[TickerRef]] | None = None,
    events: Sequence[TickerEvent] = (),
    page_size: int = 2,
    drop_last_page: Iterable[dt.date | None] = (),
    api_key: str | None = None,
) -> list[Page]:
    """Write an API source dir. `layout` is "manifest" or "legacy".

    `drop_last_page`: snapshot dates whose final page is omitted (incomplete chain).
    `api_key`: appended as `apiKey=` to manifest URLs (to test that readers strip it).
    """
    if layout not in ("manifest", "legacy"):
        raise ValueError(layout)
    _guard(src)
    src.mkdir(parents=True, exist_ok=True)
    rng = {"order": "asc", "limit": str(page_size)}
    chains: list[tuple[str, dt.date | None, list]] = []

    split_rows = [
        {
            "execution_date": s.execution_date.isoformat(),
            "id": s.id or _id("E", "split", s.ticker, s.execution_date, s.split_from, s.split_to),
            "split_from": s.split_from,
            "split_to": s.split_to,
            "ticker": s.ticker,
        }
        for s in sorted(splits, key=lambda s: (s.execution_date, s.ticker))
    ]
    q = {"execution_date.gte": start.isoformat(), "execution_date.lte": end.isoformat()}
    chains.append(
        (
            "splits",
            None,
            list(
                _chain(
                    "/v3/reference/splits",
                    {**q, **rng, "sort": "execution_date"},
                    split_rows,
                    page_size,
                )
            ),
        )
    )

    div_rows = []
    for v in sorted(dividends, key=lambda v: (v.ex_date, v.ticker)):
        row = {
            "cash_amount": v.cash_amount,
            "currency": v.currency,
            "declaration_date": _d(v.declaration_date),
            "dividend_type": v.dividend_type,
            "ex_dividend_date": v.ex_date.isoformat(),
            "frequency": v.frequency,
            "id": v.id or _id("E", "div", v.ticker, v.ex_date, v.cash_amount),
            "pay_date": _d(v.pay_date),
            "record_date": _d(v.record_date),
            "ticker": v.ticker,
        }
        div_rows.append({k: x for k, x in row.items() if x is not None})
    q = {"ex_dividend_date.gte": start.isoformat(), "ex_dividend_date.lte": end.isoformat()}
    chains.append(
        (
            "dividends",
            None,
            list(
                _chain(
                    "/v3/reference/dividends",
                    {**q, **rng, "sort": "ex_dividend_date"},
                    div_rows,
                    page_size,
                )
            ),
        )
    )

    for snap_date, refs in sorted(
        (snapshots or {}).items(), key=lambda kv: (kv[0] is not None, kv[0])
    ):
        rows = [r.to_json() for r in sorted(refs, key=lambda r: r.ticker)]
        if snap_date is None:
            q = {"market": "stocks", "active": "false"}
        else:
            q = {"market": "stocks", "date": snap_date.isoformat()}
        pages = list(
            _chain("/v3/reference/tickers", {**q, **rng, "sort": "ticker"}, rows, page_size)
        )
        if snap_date in set(drop_last_page):
            pages = pages[:-1]
        chains.append(("tickers", snap_date, pages))

    by_figi: dict[str, list[TickerEvent]] = {}
    for e in events:
        by_figi.setdefault(e.composite_figi, []).append(e)
    for figi, evs in sorted(by_figi.items()):
        url = f"{API_BASE}/vX/reference/tickers/{figi}/events"
        body = {
            "results": {
                "composite_figi": figi,
                "events": [
                    {
                        "date": e.date.isoformat(),
                        "ticker_change": {"ticker": e.ticker},
                        "type": "ticker_change",
                    }
                    for e in sorted(evs, key=lambda e: e.date, reverse=True)
                ],
            },
            "status": "OK",
            "request_id": hashlib.sha256(url.encode()).hexdigest()[:32],
        }
        chains.append(("events", None, [(url, body, {})]))

    out: list[Page] = []
    lines: list[str] = []
    for _kind, _date, pages in chains:
        for url, body, query in pages:
            data = json.dumps(body, separators=(",", ":")).encode()
            digest = hashlib.sha256(data).hexdigest()
            name = hashlib.sha256(url.encode()).hexdigest() + ".json"
            rel = name if layout == "legacy" else f"pages/{name}"
            f = src / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
            rec_url = url + (("&" if "?" in url else "?") + f"apiKey={api_key}" if api_key else "")
            endpoint = urlsplit(url).path
            if layout == "legacy":
                (src / f"{rel}.sha256").write_text(digest + "\n")
                rec = {"url": rec_url, "file": rel}
            else:
                rec = {
                    "url": rec_url,
                    "file": rel,
                    "sha256": digest,
                    "fetched_at_utc": FETCHED_AT,
                    "endpoint": endpoint,
                }
            lines.append(json.dumps(rec))
            nxt = body.get("next_url")
            out.append(
                Page(rec_url, f, digest, endpoint, query, nxt if isinstance(nxt, str) else None)
            )
    manifest = src / ("urls.jsonl" if layout == "legacy" else "manifest.jsonl")
    manifest.write_text("".join(line + "\n" for line in lines))
    return out


# --------------------------------------------------------------------------- presets
# Each preset mutates `m` and returns the key dates. Indexes are session indexes.


def _flat(n: int, px: float) -> list[float]:
    return [px] * n


def split_2_for_1(m: SynthMarket, ticker: str = "SPLT", at: int = 25, n: int = 40) -> dt.date:
    """Close 100 before `at`, 50 from `at` (execution date) on; 1->2 split record + snapshot."""
    days = m.add_ticker(ticker, _flat(at, 100.0) + _flat(n - at, 50.0))
    ex = days[at]
    m.splits.append(Split(ticker, ex, 1, 2))
    m.ref(days[0], TickerRef(ticker, "BBGSPLT00001", "0000000101"))
    return ex


def dividend(
    m: SynthMarket, ticker: str = "DIVY", at: int = 25, n: int = 40, amount: float = 1.0
) -> dt.date:
    """Close 50 before ex-date `at`, 50-amount from it; dividend record + snapshot."""
    days = m.add_ticker(ticker, _flat(at, 50.0) + _flat(n - at, 50.0 - amount))
    ex = days[at]
    m.dividends.append(Dividend(ticker, ex, amount, pay_date=ex + dt.timedelta(days=14)))
    m.ref(days[0], TickerRef(ticker, "BBGDIVY00001", "0000000102"))
    return ex


def delisting(m: SynthMarket, ticker: str = "DLST", last: int = 30) -> dt.date:
    """Bars through session `last`, then none; listed in the undated all-tickers listing as
    inactive with `delisted_utc` the next calendar day. Returns the last bar date."""
    days = m.add_ticker(ticker, _flat(last + 1, 20.0))
    m.ref(days[0], TickerRef(ticker, "BBGDLST00001", "0000000103"))
    gone = days[-1] + dt.timedelta(days=1)
    m.ref(
        None,
        TickerRef(
            ticker,
            "BBGDLST00001",
            "0000000103",
            active=False,
            delisted_utc=f"{gone.isoformat()}T00:00:00Z",
        ),
    )
    return days[-1]


def ticker_reuse(
    m: SynthMarket, ticker: str = "REUS", first_n: int = 15, gap: int = 40, second_n: int = 15
) -> tuple[dt.date, dt.date]:
    """Two securities share a ticker: FIGI A trades `first_n` sessions, `gap` sessions without
    bars, then FIGI B. Each has a dated snapshot inside its segment. Returns the starts."""
    a = m.add_ticker(ticker, _flat(first_n, 10.0))
    b = m.add_ticker(ticker, _flat(second_n, 30.0), start=first_n + gap)
    m.ref(a[0], TickerRef(ticker, "BBGREUSA0001", "0000000104"))
    m.ref(b[0], TickerRef(ticker, "BBGREUSB0001", "0000000105"))
    return a[0], b[0]


def rename_same_figi(
    m: SynthMarket, old: str = "OLDN", new: str = "NEWN", at: int = 20, n: int = 40
) -> dt.date:
    """One FIGI trades as `old` before session `at` and as `new` from it (snapshots on both
    sides + a ticker_change event). Returns the first session under the new ticker."""
    sess = m.sessions
    m.add_ticker(old, _flat(at, 40.0))
    m.add_ticker(new, _flat(n - at, 40.0), start=at)
    figi, cik = "BBGRENM00001", "0000000106"
    m.ref(sess[0], TickerRef(old, figi, cik))
    m.ref(sess[at], TickerRef(new, figi, cik))
    m.events += [TickerEvent(figi, sess[0], old), TickerEvent(figi, sess[at], new)]
    return sess[at]


def gap_through_stop(
    m: SynthMarket, ticker: str = "GAPS", at: int = 25, n: int = 40, gap_pct: float = 0.15
) -> dt.date:
    """Flat at 100, then on session `at` the open gaps down `gap_pct` (bar entirely below the
    prior close) and the path stays there. Returns the gap session."""
    lo = 100.0 * (1 - gap_pct)
    days = m.add_ticker(ticker, _flat(at, 100.0) + _flat(n - at, lo))
    m.set_bar(ticker, days[at], Bar(lo, lo * 1.01, lo * 0.98, lo))
    m.ref(days[0], TickerRef(ticker, "BBGGAPS00001", "0000000107"))
    return days[at]
