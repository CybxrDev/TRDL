"""API page manifests -> `reference/{splits,dividends,ticker_snapshots,ticker_events}.parquet`
(spec §4, §5.1).

Two on-disk layouts are read (both yield `ApiPage`; nothing downstream depends on the layout):

* **spec / legacy**: `manifest.jsonl` or `urls.jsonl` with `url` + `file` (relative to the source
  dir), optional `sha256`, else the first token of `<file>.sha256`. Pages of one listing are
  grouped by their decoded query (cursor = base64url query string).
* **acquisition** (`data/raw_api`, docs/DATA.md §2.2): `manifest.jsonl` lines carry
  `path` (relative to the project root), `slice`, `page`, `params`, `http_status`. Cursors of the
  `/stocks/v1/*` endpoints are opaque, so a chain is the `slice`; its query is the slice's page-1
  `params`. Splits/dividends come from `/stocks/v1/*` (dividend type = `distribution_type`).

Invariants:
- Sources are only read. Every page's bytes are sha256-checked before parsing; a mismatch raises
  `IntegrityError` (never skipped). Pages listed in no manifest are ignored, so a download that is
  still running is safe to ingest: half-written slices show up as incomplete chains.
- `api_key`/`apiKey` are stripped from every stored URL. Unknown endpoints are counted, not fatal.
- Ticker listings: per snapshot key `(date, active)` all pages come from ONE source (the first
  with a complete chain, else the first with any pages); sources are never mixed in a snapshot.
- Default sources (D-036): `data/raw_api` only. The legacy cache is never merged by default;
  `legacy_cross_check` compares it with the built tables for the quality report.
- Splits/dividends: union over sources, dedup by `id` (first source wins). In addition a row from
  a later source is dropped when an earlier source already has a row for the same
  `(ticker, date)` (the legacy cache re-issues some events under a different id).
- Output is deterministic: fixed sort with full tie-breakers, no timestamps, rewritten only if
  the bytes change.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

import polars as pl

from trdl.config import Settings
from trdl.data.calendar import IngestIntegrityError
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, update_manifest
from trdl.hashing import sha256_bytes

log = logging.getLogger(__name__)

SECRET_PARAMS = frozenset({"apikey", "api_key"})
PAGINATION_PARAMS = frozenset({"cursor", "ap", "as"})
REPORT_NAME = "reference_ingest_report.json"

# endpoint path (templated) -> dataset
ENDPOINTS: dict[str, str] = {
    "/v3/reference/splits": "splits",
    "/stocks/v1/splits": "splits",
    "/v3/reference/dividends": "dividends",
    "/stocks/v1/dividends": "dividends",
    "/v3/reference/tickers": "tickers",
    "/vX/reference/tickers/{id}/events": "ticker_events",
}
_EVENTS_RE = re.compile(r"^/vX/reference/tickers/([^/]+)/events$")

SPLITS_SCHEMA: dict[str, pl.DataType] = {
    "split_id": pl.String(),
    "ticker": pl.String(),
    "execution_date": pl.Date(),
    "split_from": pl.Float64(),
    "split_to": pl.Float64(),
    "ratio": pl.Float64(),
    "adjustment_type": pl.String(),  # forward_split|reverse_split|stock_dividend (null: legacy)
    "src_file": pl.String(),
    "src_sha256": pl.String(),
}
DIVIDENDS_SCHEMA: dict[str, pl.DataType] = {
    "dividend_id": pl.String(),
    "ticker": pl.String(),
    "ex_date": pl.Date(),
    "pay_date": pl.Date(),
    "record_date": pl.Date(),
    "declaration_date": pl.Date(),
    "cash_amount": pl.Float64(),
    "currency": pl.String(),
    "dividend_type": pl.String(),
    "frequency": pl.Int64(),
    "src_file": pl.String(),
    "src_sha256": pl.String(),
}
SNAPSHOTS_SCHEMA: dict[str, pl.DataType] = {
    "snapshot_date": pl.Date(),
    "listing_kind": pl.String(),
    "ticker": pl.String(),
    "name": pl.String(),
    "type": pl.String(),
    "active": pl.Boolean(),
    "primary_exchange": pl.String(),
    "cik": pl.String(),
    "composite_figi": pl.String(),
    "share_class_figi": pl.String(),
    "list_date": pl.Date(),
    "delisted_date": pl.Date(),
    "src_file": pl.String(),
}
EVENTS_SCHEMA: dict[str, pl.DataType] = {
    "composite_figi": pl.String(),
    "cik": pl.String(),
    "event_date": pl.Date(),
    "event_type": pl.String(),
    "ticker": pl.String(),
    "src_file": pl.String(),
}
SCHEMAS = {
    "splits": SPLITS_SCHEMA,
    "dividends": DIVIDENDS_SCHEMA,
    "ticker_snapshots": SNAPSHOTS_SCHEMA,
    "ticker_events": EVENTS_SCHEMA,
}
SORT_KEYS = {
    "splits": ["execution_date", "ticker", "split_id", "src_file"],
    "dividends": ["ex_date", "ticker", "dividend_id", "src_file"],
    # spec order (snapshot_date, ticker) + tie-breakers for determinism; undated rows first
    "ticker_snapshots": [
        "snapshot_date",
        "ticker",
        "listing_kind",
        "active",
        "composite_figi",
        "cik",
        "src_file",
    ],
    "ticker_events": ["composite_figi", "event_date", "event_type", "ticker", "src_file"],
}


class IntegrityError(IngestIntegrityError):
    """A page's bytes do not match its recorded sha256, or no checksum exists."""


# --------------------------------------------------------------------------- pages


@dataclass(frozen=True)
class ApiPage:
    """One stored HTTP response, as listed in a source manifest (spec §5.1)."""

    source: Path
    file: Path  # absolute
    url: str  # api keys stripped
    endpoint: str  # templated path, e.g. "/vX/reference/tickers/{id}/events"
    query: dict[str, str]  # chain params < URL query < decoded cursor
    sha256: str
    seq: int  # line number in the manifest (1-based)
    chain: str | None = None  # acquisition-layout `slice`
    page: int | None = None  # acquisition-layout page number (1-based)
    http_status: int | None = None
    fetched_at: str | None = None

    @property
    def dataset(self) -> str | None:
        return ENDPOINTS.get(self.endpoint)

    @property
    def rel(self) -> str:
        """`<source dir name>/<path in source>`: stable, machine-independent `src_file`."""
        return f"{self.source.name}/{self.file.relative_to(self.source).as_posix()}"


@dataclass
class SourceStats:
    source: str
    manifest: str | None = None
    lines: int = 0
    pages: int = 0
    pages_by_endpoint: Counter[str] = field(default_factory=Counter)
    unknown_endpoints: Counter[str] = field(default_factory=Counter)
    missing_files: int = 0
    superseded_lines: int = 0
    bad_lines: int = 0
    http_status: Counter[str] = field(default_factory=Counter)

    def to_json(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "manifest": self.manifest,
            "lines": self.lines,
            "pages": self.pages,
            "pages_by_endpoint": dict(sorted(self.pages_by_endpoint.items())),
            "unknown_endpoints": dict(sorted(self.unknown_endpoints.items())),
            "missing_files": self.missing_files,
            "superseded_lines": self.superseded_lines,
            "bad_lines": self.bad_lines,
            "http_status": dict(sorted(self.http_status.items())),
        }


def strip_secrets(url: str) -> str:
    """Remove `apiKey`/`api_key` query params (case-insensitive) from `url`."""
    u = urlsplit(url)
    q = [
        (k, v)
        for k, v in parse_qsl(u.query, keep_blank_values=True)
        if k.lower() not in SECRET_PARAMS
    ]
    return urlunsplit(u._replace(query=urlencode(q)))


def decode_cursor(cursor: str) -> dict[str, str]:
    """Decode a base64url query-string cursor; opaque cursors decode to `{}`."""
    raw = unquote(cursor)
    try:
        text = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode("ascii")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return {}
    if "=" not in text or not text.isprintable():
        return {}
    try:
        pairs = parse_qsl(text, keep_blank_values=True, strict_parsing=True)
    except ValueError:
        return {}
    return {k: v for k, v in pairs if k.lower() not in SECRET_PARAMS}


def template_endpoint(path: str) -> str:
    m = _EVENTS_RE.match(path)
    return "/vX/reference/tickers/{id}/events" if m else path


def _url_query(url: str) -> dict[str, str]:
    q = {
        k: v
        for k, v in parse_qsl(urlsplit(url).query, keep_blank_values=True)
        if k.lower() not in SECRET_PARAMS
    }
    cursor = q.pop("cursor", None)
    if cursor is not None:
        q.update(decode_cursor(cursor))
    return q


def _resolve_path(source: Path, rec: dict[str, Any]) -> Path:
    if "file" in rec:
        return source / rec["file"]
    p = Path(rec["path"])
    if p.is_absolute():
        return p
    parts = p.parts
    if source.name in parts:  # "data/raw_api/splits/..." relative to the project root
        idx = len(parts) - 1 - parts[::-1].index(source.name)
        return source.joinpath(*parts[idx + 1 :])
    return source / p


def _manifest_file(source: Path) -> Path | None:
    for name in ("manifest.jsonl", "urls.jsonl"):
        if (source / name).is_file():
            return source / name
    return None


def iter_pages(
    sources: Sequence[Path], stats: list[SourceStats] | None = None
) -> Iterator[ApiPage]:
    """Yield the pages listed in each source's manifest, sources in order, manifest order within.

    The last manifest line for a file wins (re-fetches). For acquisition-layout slices, lines
    older than the slice's latest page-1 fetch are dropped (a restarted slice never mixes
    attempts). Missing files are counted, not fatal. Unknown endpoints are yielded with
    `dataset is None`. Bytes are NOT read here; use `read_page`.
    """
    for source in sources:
        st = SourceStats(source=source.as_posix())
        if stats is not None:
            stats.append(st)
        mf = _manifest_file(source)
        if mf is None:
            continue
        st.manifest = mf.name
        recs: dict[Path, tuple[int, dict[str, Any]]] = {}
        with open(mf) as fh:
            for seq, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                st.lines += 1
                try:
                    rec = json.loads(line)
                    path = _resolve_path(source, rec)
                    rec["url"]  # noqa: B018 - required key
                except (ValueError, KeyError, TypeError):
                    st.bad_lines += 1
                    continue
                if path in recs:
                    st.superseded_lines += 1
                recs[path] = (seq, rec)
        restart: dict[str, str] = {}
        for _seq, rec in recs.values():
            if rec.get("slice") is not None and rec.get("page") == 1:
                restart[rec["slice"]] = max(
                    restart.get(rec["slice"], ""), rec.get("fetched_at", "")
                )
        params_p1: dict[str, dict[str, str]] = {}
        for _seq, rec in recs.values():
            if rec.get("slice") is not None and rec.get("page") == 1:
                params_p1[rec["slice"]] = {
                    str(k): str(v)
                    for k, v in (rec.get("params") or {}).items()
                    if str(k).lower() not in SECRET_PARAMS
                }
        for path, (seq, rec) in sorted(recs.items(), key=lambda kv: kv[1][0]):
            chain = rec.get("slice")
            if chain is not None and rec.get("fetched_at", "") < restart.get(chain, ""):
                st.superseded_lines += 1
                continue
            if not path.is_file():
                st.missing_files += 1
                continue
            url = strip_secrets(str(rec["url"]))
            endpoint = template_endpoint(urlsplit(url).path)
            query = {**params_p1.get(chain, {}), **_url_query(url)} if chain else _url_query(url)
            if "params" in rec and chain is None:
                query = {
                    **{str(k): str(v) for k, v in (rec["params"] or {}).items()},
                    **query,
                }
            query = {k: v for k, v in query.items() if k.lower() not in SECRET_PARAMS}
            sha = rec.get("sha256") or _sidecar_sha(path)
            status = rec.get("http_status")
            st.pages += 1
            st.pages_by_endpoint[endpoint] += 1
            st.http_status[str(status if status is not None else "unknown")] += 1
            if endpoint not in ENDPOINTS:
                st.unknown_endpoints[endpoint] += 1
            yield ApiPage(
                source=source,
                file=path,
                url=url,
                endpoint=endpoint,
                query=query,
                sha256=sha,
                seq=seq,
                chain=chain,
                page=rec.get("page"),
                http_status=int(status) if status is not None else None,
                fetched_at=rec.get("fetched_at") or rec.get("fetched_at_utc"),
            )


def _sidecar_sha(path: Path) -> str:
    side = path.with_name(path.name + ".sha256")
    if side.is_file():
        tokens = side.read_text().split()
        if tokens:
            return tokens[0].lower()
    return ""


def read_page(page: ApiPage) -> Any:
    """The page's JSON body, after checking its sha256. Raises `IntegrityError`."""
    data = page.file.read_bytes()
    if not page.sha256:
        raise IntegrityError(f"no sha256 recorded for {page.rel}")
    if sha256_bytes(data) != page.sha256.lower():
        raise IntegrityError(f"sha256 mismatch for {page.rel}")
    try:
        return json.loads(data)
    except ValueError as e:
        raise IntegrityError(f"invalid JSON in {page.rel}") from e


# --------------------------------------------------------------------------- chains


@dataclass
class Chain:
    """Pages of one paginated listing within one source."""

    source: Path
    dataset: str
    key: tuple[tuple[str, str], ...]  # identifying query params (sorted)
    pages: list[ApiPage]
    complete: bool = False
    problem: str | None = None
    used: bool = True

    def describe(self) -> dict[str, Any]:
        return {
            "source": self.source.as_posix(),
            "dataset": self.dataset,
            "key": dict(self.key),
            "pages": len(self.pages),
            "complete": self.complete,
            "problem": self.problem,
            "used": self.used,
        }


def _chain_key(page: ApiPage) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((k, v) for k, v in page.query.items() if k not in PAGINATION_PARAMS))


def snapshot_key(chain: Chain) -> tuple[str | None, str]:
    """(date or None, active) of a ticker listing; API default for `active` is true."""
    q = dict(chain.key)
    return q.get("date"), q.get("active", "true").lower()


def build_chains(pages: Iterable[tuple[ApiPage, Any]]) -> list[Chain]:
    """Group (page, body) pairs into chains and judge completeness.

    Acquisition layout: chain = slice; complete iff pages are 1..n, every page but the last
    has `next_url`, and the last has none. Other layouts: chain = (endpoint, non-pagination
    query); complete iff exactly one page has no cursor and exactly one has no `next_url`.
    """
    groups: dict[tuple[Path, str, Any], list[tuple[ApiPage, Any]]] = defaultdict(list)
    for page, body in pages:
        ident = ("slice", page.chain) if page.chain else ("query", _chain_key(page))
        groups[(page.source, page.endpoint, ident)].append((page, body))
    out = []
    for (source, endpoint, ident), items in groups.items():
        items.sort(key=lambda pb: (pb[0].page or 0, pb[0].seq))
        plist = [p for p, _ in items]
        has_next = [isinstance(b, dict) and bool(b.get("next_url")) for _, b in items]
        ch = Chain(source, ENDPOINTS[endpoint], _chain_key(plist[0]), plist)
        if ident[0] == "slice":
            nums = [p.page for p in plist]
            if nums != list(range(1, len(plist) + 1)):
                ch.problem = "page_numbers_not_contiguous"
            elif has_next[-1]:
                ch.problem = "last_page_has_next_url"
            elif not all(has_next[:-1]):
                ch.problem = "chain_ends_early"
        else:
            firsts = sum("cursor=" not in p.url for p in plist)
            ends = sum(not h for h in has_next)
            if firsts != 1:
                ch.problem = f"first_pages={firsts}"
            elif ends != 1:
                ch.problem = "no_final_page" if ends == 0 else f"final_pages={ends}"
        ch.complete = ch.problem is None
        out.append(ch)
    out.sort(key=lambda c: (str(c.source), c.dataset, c.key, c.pages[0].seq))
    return out


# --------------------------------------------------------------------------- parsers


def _results(body: Any) -> list[dict[str, Any]]:
    res = body.get("results") if isinstance(body, dict) else None
    return [r for r in res if isinstance(r, dict)] if isinstance(res, list) else []


def _frame(rows: list[dict[str, Any]], schema: dict[str, pl.DataType]) -> pl.DataFrame:
    """Rows of raw strings/numbers -> frame; date columns parsed from ISO strings."""
    raw_schema = {k: (pl.String() if v == pl.Date() else v) for k, v in schema.items()}
    df = (
        pl.DataFrame(rows, schema=raw_schema, orient="row")
        if rows
        else pl.DataFrame(schema=raw_schema)
    )
    dates = [k for k, v in schema.items() if v == pl.Date()]
    return df.with_columns(
        [pl.col(c).str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False) for c in dates]
    )


def _f(x: Any) -> float | None:
    return float(x) if isinstance(x, int | float) and not isinstance(x, bool) else None


def _cik(x: Any) -> str | None:
    if x is None or x == "":
        return None
    s = str(x).strip()
    return s.zfill(10) if s.isdigit() else s


def parse_splits(page: ApiPage, body: Any) -> pl.DataFrame:
    rows = []
    for r in _results(body):
        a, b = _f(r.get("split_from")), _f(r.get("split_to"))
        ratio = b / a if a and b and a > 0 and b > 0 else None
        rows.append(
            [
                r.get("id"),
                r.get("ticker"),
                r.get("execution_date"),
                a,
                b,
                ratio,
                r.get("adjustment_type"),
                page.rel,
                page.sha256,
            ]
        )
    return _frame(rows, SPLITS_SCHEMA)


def parse_dividends(page: ApiPage, body: Any) -> pl.DataFrame:
    rows = []
    for r in _results(body):
        freq = r.get("frequency")
        rows.append(
            [
                r.get("id"),
                r.get("ticker"),
                r.get("ex_dividend_date"),
                r.get("pay_date"),
                r.get("record_date"),
                r.get("declaration_date"),
                _f(r.get("cash_amount")),
                r.get("currency"),
                r.get("dividend_type") or r.get("distribution_type"),
                int(freq) if isinstance(freq, int | float) and not isinstance(freq, bool) else None,
                page.rel,
                page.sha256,
            ]
        )
    return _frame(rows, DIVIDENDS_SCHEMA)


def parse_tickers(page: ApiPage, body: Any, snapshot_date: str | None) -> pl.DataFrame:
    default_active = page.query.get("active", "true").lower() == "true"
    kind = "dated" if snapshot_date else "all"
    rows = []
    for r in _results(body):
        active = r.get("active")
        rows.append(
            [
                snapshot_date,
                kind,
                r.get("ticker"),
                r.get("name"),
                r.get("type"),
                active if isinstance(active, bool) else default_active,
                r.get("primary_exchange"),
                _cik(r.get("cik")),
                r.get("composite_figi") or None,
                r.get("share_class_figi") or None,
                r.get("list_date"),
                r.get("delisted_utc"),  # UTC date part (Massive stamps 00:00 ET = 04/05:00Z)
                page.rel,
            ]
        )
    return _frame(rows, SNAPSHOTS_SCHEMA)


def parse_events(page: ApiPage, body: Any) -> pl.DataFrame:
    res = body.get("results") if isinstance(body, dict) else None
    if not isinstance(res, dict):
        return _frame([], EVENTS_SCHEMA)
    m = _EVENTS_RE.match(urlsplit(page.url).path)
    figi = res.get("composite_figi") or (m.group(1) if m else None)
    cik = _cik(res.get("cik"))
    rows = []
    for e in res.get("events") or []:
        if not isinstance(e, dict):
            continue
        etype = e.get("type")
        payload = e.get(etype) if isinstance(etype, str) else None
        ticker = payload.get("ticker") if isinstance(payload, dict) else None
        rows.append([figi, cik, e.get("date"), etype, ticker, page.rel])
    return _frame(rows, EVENTS_SCHEMA)


# --------------------------------------------------------------------------- build


@dataclass
class ReferenceResult:
    rows: dict[str, int] = field(default_factory=dict)
    written: dict[str, bool] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)


def report_path(paths: DataPaths) -> Path:
    return paths.parquet / "reference" / REPORT_NAME


def _finish(df: pl.DataFrame, table: str) -> pl.DataFrame:
    schema = SCHEMAS[table]
    return df.select([pl.col(c).cast(t) for c, t in schema.items()]).sort(
        SORT_KEYS[table], nulls_last=False, maintain_order=True
    )


def _union_events(
    frames: list[tuple[int, pl.DataFrame]], id_col: str, date_col: str
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Union per-source frames: dedup by id (first source wins), then drop later-source rows
    whose (ticker, date) an earlier source already has."""
    schema = frames[0][1].schema if frames else None
    if not frames:
        return pl.DataFrame(), {"rows_in": 0, "dup_id": 0, "secondary_same_ticker_date": 0}
    df = pl.concat([f.with_columns(pl.lit(i, pl.Int32).alias("_src")) for i, f in frames])
    n_in = df.height
    df = df.sort(["_src"], maintain_order=True).unique(
        subset=[id_col], keep="first", maintain_order=True
    )
    n_dup = n_in - df.height
    first_src = df.group_by(["ticker", date_col]).agg(pl.col("_src").min().alias("_first"))
    df = df.join(first_src, on=["ticker", date_col], how="left", nulls_equal=True)
    keep = (pl.col("_src") == pl.col("_first")) | pl.col("_first").is_null()
    n_sec = df.height - df.filter(keep).height
    df = df.filter(keep).drop(["_src", "_first"])
    assert schema is not None
    return df, {"rows_in": n_in, "dup_id": n_dup, "secondary_same_ticker_date": n_sec}


def load_reference(
    sources: Sequence[Path], datasets: frozenset[str] | None = None
) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    """Read and parse every page of `sources` (precedence order). Returns tables + report.
    `datasets` (e.g. `{"splits", "dividends"}`) skips pages of other datasets."""
    stats: list[SourceStats] = []
    src_index = {s: i for i, s in enumerate(sources)}
    # Only `next_url` is kept per page; splits/dividends are parsed to frames at once and ticker
    # pages (~1 GB of JSON) are re-read chain by chain once the source for a snapshot is chosen.
    metas: list[tuple[ApiPage, Any]] = []
    frames: dict[int, pl.DataFrame] = {}
    events_pages: dict[str, tuple[ApiPage, Any]] = {}
    not_found: set[str] = set()
    non_ok: Counter[str] = Counter()
    for page in iter_pages(sources, stats):
        ds = page.dataset
        if ds is None or (datasets is not None and ds not in datasets):
            continue
        figi_m = _EVENTS_RE.match(urlsplit(page.url).path)
        if page.http_status not in (None, 200):
            if ds == "ticker_events" and page.http_status == 404:
                read_page(page)  # integrity still checked
                if figi_m:
                    not_found.add(figi_m.group(1))
            else:
                non_ok[f"{ds}:{page.http_status}"] += 1
            continue
        body = read_page(page)
        if ds == "ticker_events":
            key = figi_m.group(1) if figi_m else page.rel
            if key not in events_pages:  # first source wins
                events_pages[key] = (page, body)
            continue
        nxt = body.get("next_url") if isinstance(body, dict) else None
        metas.append((page, {"next_url": nxt} if nxt else {}))
        if ds == "splits":
            frames[id(page)] = parse_splits(page, body)
        elif ds == "dividends":
            frames[id(page)] = parse_dividends(page, body)
        del body

    chains = build_chains(metas)
    report: dict[str, Any] = {}

    # splits / dividends: union of all chains, complete or not
    per_src: dict[str, list[tuple[int, pl.DataFrame]]] = {"splits": [], "dividends": []}
    for ch in chains:
        if ch.dataset in per_src:
            df = pl.concat([frames.pop(id(p)) for p in ch.pages])
            per_src[ch.dataset].append((src_index[ch.source], df))
    tables: dict[str, pl.DataFrame] = {}
    for ds, id_col, date_col in (
        ("splits", "split_id", "execution_date"),
        ("dividends", "dividend_id", "ex_date"),
    ):
        df, counts = _union_events(per_src.pop(ds), id_col, date_col)
        tables[ds] = _finish(df, ds) if df.width else pl.DataFrame(schema=SCHEMAS[ds])
        counts["rows"] = tables[ds].height
        counts["null_id"] = tables[ds].filter(pl.col(id_col).is_null()).height
        if ds == "splits":
            counts["invalid_ratio"] = tables[ds].filter(pl.col("ratio").is_null()).height
        report[ds] = counts

    # ticker listings: one source per snapshot key
    by_key: dict[tuple[str | None, str], list[Chain]] = defaultdict(list)
    for ch in chains:
        if ch.dataset == "tickers":
            by_key[snapshot_key(ch)].append(ch)
    snap_frames = []
    for key in sorted(by_key, key=lambda k: (k[0] is not None, k[0] or "", k[1])):
        cands = sorted(by_key[key], key=lambda c: (src_index[c.source], c.pages[0].seq))
        complete = [c for c in cands if c.complete]
        chosen = complete[0] if complete else cands[0]
        for c in cands:
            c.used = c is chosen
            if c is not chosen and c.problem is None:
                c.problem = (
                    "superseded_by_earlier_source"
                    if src_index[c.source] != src_index[chosen.source]
                    else "duplicate_chain"
                )
        for p in chosen.pages:
            body = read_page(p)
            snap_frames.append(parse_tickers(p, body, key[0]))
    snaps = pl.concat(snap_frames) if snap_frames else pl.DataFrame(schema=SNAPSHOTS_SCHEMA)
    tables["ticker_snapshots"] = _finish(snaps, "ticker_snapshots")
    del snap_frames, snaps

    ev_frames = [parse_events(p, b) for p, b in events_pages.values()]
    ev = pl.concat(ev_frames) if ev_frames else pl.DataFrame(schema=EVENTS_SCHEMA)
    tables["ticker_events"] = _finish(ev, "ticker_events")

    t = tables["ticker_snapshots"]
    dated = t.filter(pl.col("listing_kind") == "dated")
    report["ticker_snapshots"] = {
        "rows": t.height,
        "snapshot_keys": [
            {"date": k[0], "active": k[1]}
            for k in sorted(by_key, key=lambda k: (k[0] is not None, k[0] or "", k[1]))
        ],
        "dated_dates": dated.select(pl.col("snapshot_date").unique().sort().dt.to_string())
        .to_series()
        .to_list(),
        "distinct_tickers": t.select(pl.col("ticker").n_unique()).item(),
        "distinct_composite_figi": t.select(
            pl.col("composite_figi").drop_nulls().n_unique()
        ).item(),
    }
    report["ticker_events"] = {
        "figis_with_page": len(events_pages),
        "figis_not_found": len(not_found),
        "rows": tables["ticker_events"].height,
    }
    requested = _requested_figis(sources)
    if requested is not None:
        fetched = set(events_pages) | not_found
        missing = sorted(requested - fetched)
        report["ticker_events"]["figis_requested"] = len(requested)
        report["ticker_events"]["figis_missing"] = len(missing)
        report["ticker_events"]["complete"] = not missing
    report["chains"] = [c.describe() for c in chains]
    report["incomplete_chains"] = [c.describe() for c in chains if not c.complete]
    report["non_ok_pages"] = dict(sorted(non_ok.items()))
    report["sources"] = [s.to_json() for s in stats]
    report["unknown_endpoints"] = dict(
        sorted(sum((s.unknown_endpoints for s in stats), Counter()).items())
    )
    return tables, report


def _requested_figis(sources: Sequence[Path]) -> set[str] | None:
    out: set[str] | None = None
    for s in sources:
        f = s / "ticker_events" / "_FIGIS_REQUESTED.txt"
        if f.is_file():
            out = (out or set()) | {x.strip() for x in f.read_text().split() if x.strip()}
    return out


def _label(p: Path, settings: Settings) -> str:
    for root, name in (
        (settings.data_dir, "$TRDL_DATA_DIR"),
        (settings.raw_root, "$TRDL_RAW_ROOT"),
    ):
        if p.resolve().is_relative_to(root.resolve()):
            return f"{name}/{p.resolve().relative_to(root.resolve()).as_posix()}".rstrip("/.")
    return p.as_posix()


def _relabel(obj: Any, mapping: dict[str, str]) -> Any:
    if isinstance(obj, dict):
        return {k: _relabel(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_relabel(v, mapping) for v in obj]
    if isinstance(obj, str) and obj in mapping:
        return mapping[obj]
    return obj


def is_fund_ticker(col: str = "ticker") -> pl.Expr:
    """Mutual-fund style symbol (5 letters ending in X); funds have no exchange bars."""
    return pl.col(col).str.contains(r"^[A-Z]{4}X$")


def legacy_cross_check(
    primary: dict[str, pl.DataFrame], legacy_sources: Sequence[Path]
) -> dict[str, Any]:
    """D-036: compare the legacy API cache with the engine tables WITHOUT merging it.

    A legacy row is *legacy-only* if neither its id nor its `(ticker, date)` occurs in the
    primary table. Counts are split into fund-like tickers (`is_fund_ticker`) and the rest; the
    non-fund ones are what a reviewer should look at (Massive may have deleted/corrected them).
    """
    existing = [s for s in legacy_sources if s.is_dir()]
    out: dict[str, Any] = {"legacy_sources": [s.as_posix() for s in existing]}
    if not existing:
        out["available"] = False
        return out
    out["available"] = True
    legacy, _ = load_reference(existing, datasets=frozenset({"splits", "dividends"}))
    for ds, id_col, date_col in (
        ("splits", "split_id", "execution_date"),
        ("dividends", "dividend_id", "ex_date"),
    ):
        prim, leg = primary[ds], legacy[ds]
        only = leg.join(prim.select(id_col), on=id_col, how="anti").join(
            prim.select("ticker", date_col).unique(), on=["ticker", date_col], how="anti"
        )
        non_fund = only.filter(~is_fund_ticker())
        out[ds] = {
            "legacy_rows": leg.height,
            "legacy_only": only.height,
            "legacy_only_non_fund": non_fund.height,
            "sample_non_fund": [
                {"ticker": r["ticker"], "date": r[date_col].isoformat() if r[date_col] else None}
                for r in non_fund.sort([date_col, "ticker"]).head(20).iter_rows(named=True)
            ],
        }
    return out


def cross_check_path(paths: DataPaths) -> Path:
    return paths.parquet / "reference" / "legacy_cross_check.json"


def ingest_reference(
    settings: Settings,
    sources: Sequence[Path] | None = None,
    legacy_check: bool = False,
) -> ReferenceResult:
    """Build the four reference tables + `reference_ingest_report.json`. Rerunnable; a table is
    rewritten only if its bytes change. Sources default to `settings.api_sources` (D-036:
    `data/raw_api` only). `legacy_check` additionally writes `legacy_cross_check.json`
    comparing the legacy cache with the built tables (never merged into them)."""
    paths = DataPaths.from_settings(settings)
    srcs = tuple(sources if sources is not None else settings.api_sources)
    tables, report = load_reference(srcs)
    report = _relabel(report, {s.as_posix(): _label(s, settings) for s in srcs})
    res = ReferenceResult(report=report)
    updates: dict[str, str | None] = {}
    for table, df in tables.items():
        out = paths.reference(table)
        data = parquet_bytes(df)
        changed = not (out.is_file() and out.read_bytes() == data)
        if changed:
            atomic_write_bytes(out, data, settings)
        res.rows[table] = df.height
        res.written[table] = changed
        updates[out.relative_to(paths.parquet).as_posix()] = sha256_bytes(data)
    doc = (json.dumps(report, indent=1, sort_keys=True) + "\n").encode()
    rp = report_path(paths)
    if not (rp.is_file() and rp.read_bytes() == doc):
        atomic_write_bytes(rp, doc, settings)
    info = {
        "rows": dict(sorted(res.rows.items())),
        "incomplete_chains": len(report["incomplete_chains"]),
        "sources": [s["source"] for s in report["sources"]],
    }
    update_manifest(paths, settings, updates, builder="reference", build_info=info)
    if legacy_check:
        legacy = settings.legacy_api_source
        check = _relabel(
            legacy_cross_check(tables, [legacy]), {legacy.as_posix(): _label(legacy, settings)}
        )
        res.report["legacy_cross_check"] = check
        doc = (json.dumps(check, indent=1, sort_keys=True) + "\n").encode()
        cp = cross_check_path(paths)
        if not (cp.is_file() and cp.read_bytes() == doc):
            atomic_write_bytes(cp, doc, settings)
    return res


def summarize(res: ReferenceResult) -> list[str]:
    r = res.report
    lines = []
    for s in r["sources"]:
        eps = ", ".join(f"{k}={v}" for k, v in s["pages_by_endpoint"].items()) or "-"
        lines.append(f"source {s['source']} ({s['manifest'] or 'no manifest'}): {s['pages']} pages")
        lines.append(f"  {eps}")
        if s["missing_files"] or s["unknown_endpoints"] or s["bad_lines"]:
            lines.append(
                f"  missing files: {s['missing_files']}, unknown endpoints: "
                f"{sum(s['unknown_endpoints'].values())}, bad lines: {s['bad_lines']}"
            )
    for table, n in sorted(res.rows.items()):
        lines.append(f"{table}: {n} rows ({'written' if res.written[table] else 'unchanged'})")
    for ds in ("splits", "dividends"):
        c = r[ds]
        lines.append(
            f"  {ds}: dup ids dropped {c['dup_id']}, later-source same (ticker,date) dropped "
            f"{c['secondary_same_ticker_date']}"
        )
    ev = r["ticker_events"]
    if "figis_requested" in ev:
        lines.append(
            f"ticker_events: {ev['figis_with_page']} pages + {ev['figis_not_found']} not found of "
            f"{ev['figis_requested']} requested ({ev['figis_missing']} missing)"
        )
    lc = r.get("legacy_cross_check")
    if lc is not None and lc.get("available"):
        for ds in ("splits", "dividends"):
            c = lc[ds]
            lines.append(
                f"legacy cross-check {ds}: {c['legacy_only']} legacy-only rows "
                f"({c['legacy_only_non_fund']} non-fund), not merged (D-036)"
            )
    elif lc is not None:
        lines.append("legacy cross-check: legacy cache not found")
    inc = r["incomplete_chains"]
    lines.append(f"incomplete chains: {len(inc)}")
    for c in inc[:10]:
        lines.append(
            f"  {c['source']} {c['dataset']} {c['key']}: {c['problem']} ({c['pages']} pages)"
        )
    return lines
