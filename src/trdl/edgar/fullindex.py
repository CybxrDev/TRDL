"""Full-index completeness + header fallback + acceptance audit (M4 spec §2, §6.1;
D-056).

1. `sync_master` fetches quarterly `full-index/YYYY/QTRn/master.gz` (2015Q1..current) with the
   Client (declared UA, rate limit, verbatim + sha256; the current quarter is mutable and
   goes to a dated `as_of_*` slice). `parse_master` reads `CIK|Company Name|Form Type|Date
   Filed|Filename`; the accession is the file name stem.
2. `diff_quarter` compares accession sets per (quarter, form) with `filings` and lists
   accessions present in the index but missing from submissions.
3. Missing `EVENT_FORMS` accessions (Form 3/4/5 excluded) with a CIK that maps to an event-type
   sid on the filing date get a `.hdr.sgml` header fetch (cap `gap_cap`, default 5,000) ->
   `ACCEPTANCE-DATETIME` (America/New_York wall time), `<ITEMS>` (8-K), per-company file
   numbers. They are written to `edgar/filings_extra.parquet` (FILINGS_SCHEMA, one row per
   index listing) with `ts_basis=header`; beyond the cap `filing_date_only`.
4. D-056 audit: a deterministic sample (sha256 order of the accession) of ≤ `audit_n`
   (default 2,000) timestamped event accessions is checked against headers; the report gives
   the residual error rate (submissions acceptance earlier than the header) with a Wilson 95 %
   interval and whether every error is covered by the +5 h delay. NO blanket header crawl.
5. `edgar/acceptance_verified.parquet` (`accession, source, acceptance_utc`): accessions whose
   time was verified against the read-only per-CIK mirror (D-056) or a fetched header; header
   wins when both exist. `filing_events` uses it to skip the +5 h delay; it always
   takes the latest acceptance, so a verified value can only delay availability.

Invariants: headers are parsed for structured fields only (times, form, item numbers, CIKs,
file numbers) — no text. `$TRDL_RAW_ROOT` is only read. Same inputs => byte-identical outputs.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import logging
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import polars as pl

from trdl.config import Settings
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, update_manifest
from trdl.edgar.cikmap import DEFAULT_EVENT_TYPES
from trdl.edgar.client import FetchResult
from trdl.edgar.filing_events import (
    EVENT_FORMS,
    SUBJECT_FORMS,
    VERIFIED_SCHEMA,
    extra_path,
    form_base_expr,
    is_event_form,
    verified_path,
)
from trdl.edgar.submissions import (
    FILINGS_SCHEMA,
    MIN_FILING_DATE,
    MIRROR_SUBDIR,
    availability_calendar,
    mirror_keys,
)
from trdl.edgar.timing import (
    TimingConfig,
    available_sessions,
    parse_header_ts,
    to_et,
    xnys_close_times,
)
from trdl.hashing import sha256_bytes

log = logging.getLogger(__name__)

BASE = "https://www.sec.gov/Archives/edgar"
GAP_CAP = 5_000
AUDIT_N = 2_000
AUDIT_MIRROR_SHARE = 0.1  # part of the audit spent on mirror-verified accessions
INDEX_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.String(),
    "company": pl.String(),
    "form": pl.String(),
    "date_filed": pl.Date(),
    "accession": pl.String(),
}
_ACC_RE = re.compile(r"(\d{10}-\d{2}-\d{6,})\.txt$")  # 7+ digit sequences exist (2025+)


class Fetcher(Protocol):
    def get(self, url: str, *, refresh: bool = False) -> FetchResult: ...


# ---- quarters / master index -----------------------------------------------------------------


def quarters(start: dt.date, end: dt.date) -> list[tuple[int, int]]:
    """(year, quarter) from `start`'s quarter through `end`'s quarter inclusive."""
    out: list[tuple[int, int]] = []
    y, q = start.year, (start.month - 1) // 3 + 1
    while (y, q) <= (end.year, (end.month - 1) // 3 + 1):
        out.append((y, q))
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)
    return out


def master_url(y: int, q: int) -> str:
    return f"{BASE}/full-index/{y}/QTR{q}/master.gz"


def parse_master(data: bytes) -> pl.DataFrame:
    """`master.gz` (or plain `master.idx`) bytes -> INDEX_SCHEMA rows (cik zero-padded)."""
    raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
    lines = raw.decode("latin-1").splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.startswith("-----")) + 1
    except StopIteration:
        raise ValueError("master index: header separator not found") from None
    cols: dict[str, list[str]] = {k: [] for k in ("cik", "company", "form", "date", "file")}
    for ln in lines[start:]:
        if not ln.strip():
            continue
        parts = ln.split("|")
        if len(parts) != 5:
            raise ValueError(f"master index: bad line {ln[:80]!r}")
        for k, v in zip(cols, parts, strict=True):
            cols[k].append(v.strip())
    df = pl.DataFrame(cols, schema={k: pl.String() for k in cols})
    out = df.select(
        pl.col("cik").str.zfill(10).alias("cik"),
        "company",
        "form",
        pl.col("date").str.to_date("%Y-%m-%d").alias("date_filed"),
        pl.col("file").str.extract(_ACC_RE.pattern, 1).alias("accession"),
    )
    bad = out.filter(pl.col("accession").is_null())
    if bad.height:
        raise ValueError(f"master index: {bad.height} file names without an accession")
    return out


def sync_master(
    client: Fetcher, qs: Iterable[tuple[int, int]], today: dt.date
) -> dict[tuple[int, int], FetchResult]:
    """Fetch every quarter's master.gz (current quarter -> dated refresh slice)."""
    cur = ((today.month - 1) // 3) + 1
    out: dict[tuple[int, int], FetchResult] = {}
    for y, q in qs:
        r = client.get(master_url(y, q), refresh=(y, q) == (today.year, cur))
        if r.status != 200:
            raise RuntimeError(f"full-index {y}Q{q}: HTTP {r.status}")
        out[(y, q)] = r
    return out


# ---- diff ------------------------------------------------------------------------------------


def diff_quarter(index: pl.DataFrame, filings: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(counts per form, missing index rows). `filings` = `accession, cik, form` of the same
    quarter's filing dates (any CIK). Counts are distinct accessions."""
    have = filings.select("accession").unique()
    missing = index.join(have, on="accession", how="anti")
    idx_acc = index.select("accession", "form").unique("accession", keep="first")
    fil_acc = filings.select("accession", "form").unique("accession", keep="first")
    extra = fil_acc.join(index.select("accession").unique(), on="accession", how="anti")
    counts = (
        idx_acc.group_by("form")
        .len("index")
        .join(fil_acc.group_by("form").len("filings"), on="form", how="full", coalesce=True)
        .join(
            missing.unique("accession").group_by("form").len("missing"),
            on="form", how="full", coalesce=True,
        )
        .join(extra.group_by("form").len("not_in_index"), on="form", how="full", coalesce=True)
        .fill_null(0)
        .sort("form")
    )  # fmt: skip
    return counts, missing.sort("accession", "cik")


def mappable(rows: pl.DataFrame, cik_sid: pl.DataFrame, event_types: Iterable[str]) -> pl.Series:
    """True where `cik` maps to an event-type sid on `date_filed` (interval contains it)."""
    iv = cik_sid.filter(pl.col("type").is_in(sorted(set(event_types)))).select(
        "cik", "start", "end"
    )
    hit = (
        rows.select("accession", "cik", "date_filed")
        .with_row_index("_r")
        .join(iv, on="cik", how="inner")
        .filter(
            (pl.col("start").is_null() | (pl.col("start") <= pl.col("date_filed")))
            & (pl.col("end").is_null() | (pl.col("date_filed") <= pl.col("end")))
        )
        .select("_r")
        .unique()
    )
    idx = pl.Series(range(rows.height), dtype=pl.UInt32)
    return idx.is_in(hit["_r"].implode())


# ---- headers ---------------------------------------------------------------------------------


def header_url(cik: str, accession: str) -> str:
    return f"{BASE}/data/{int(cik)}/{accession.replace('-', '')}/{accession}.hdr.sgml"


@dataclass
class Header:
    accession: str | None
    acceptance: str | None  # YYYYMMDDHHMMSS, America/New_York wall time
    form: str | None
    items: list[str]
    filing_date: str | None
    companies: list[tuple[str, str, str | None]] = field(default_factory=list)
    # (role, cik10, file_number); role in FILER, SUBJECT-COMPANY, FILED-BY, REPORTING-OWNER,
    # ISSUER

    def subject_ciks(self) -> list[str]:
        return [c for r, c, _ in self.companies if r == "SUBJECT-COMPANY"]

    def file_number(self, cik: str) -> str | None:
        for _, c, fn in self.companies:
            if c == cik and fn:
                return fn
        return None


_ROLES = ("FILER", "SUBJECT-COMPANY", "FILED-BY", "REPORTING-OWNER", "ISSUER")
_TAG = re.compile(r"^<([A-Z0-9-]+)>(.*)$")


def _norm_item(s: str) -> str:
    s = s.strip()
    m = re.match(r"^(\d+)\.(\d)$", s)
    return f"{m.group(1)}.0{m.group(2)}" if m else s


def parse_header(data: bytes) -> Header:
    """Structured fields of a `.hdr.sgml` header (no free text is interpreted). Top-level
    tags give the filing fields; `<FILER>`/`<SUBJECT-COMPANY>`/... blocks give companies."""
    h = Header(None, None, None, [], None)
    role: str | None = None
    cik: str | None = None
    fn: str | None = None
    for raw in data.decode("latin-1").splitlines():
        s = raw.strip()
        if s.startswith("</"):
            if role is not None and s == f"</{role}>":
                if cik:
                    h.companies.append((role, cik, fn))
                role, cik, fn = None, None, None
            continue
        m = _TAG.match(s)
        if not m:
            continue
        tag, val = m.group(1), m.group(2).strip()
        if tag in _ROLES and not val:
            role, cik, fn = tag, None, None
        elif role is not None:
            if tag == "CIK":
                cik = val.zfill(10)
            elif tag == "FILE-NUMBER" and fn is None:
                fn = val or None
        elif tag == "ACCEPTANCE-DATETIME":
            h.acceptance = val
        elif tag == "ACCESSION-NUMBER":
            h.accession = val
        elif tag == "TYPE":
            h.form = val
        elif tag == "ITEMS" and val:
            h.items.append(_norm_item(val))
        elif tag == "FILING-DATE":
            h.filing_date = val
    return h


def header_acceptance_utc(acceptance: Iterable[str | None]) -> pl.Series:
    s = pl.Series("a", list(acceptance), dtype=pl.String)
    return parse_header_ts(s).dt.convert_time_zone("UTC")


# ---- sampling --------------------------------------------------------------------------------


def hash_order(accessions: Iterable[str]) -> list[str]:
    """Deterministic pseudo-random order: by sha256 of the accession string."""
    return sorted(accessions, key=lambda a: hashlib.sha256(a.encode()).hexdigest())


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


# ---- gap rows --------------------------------------------------------------------------------


def gap_rows(
    missing: pl.DataFrame,
    headers: dict[str, tuple[Header, FetchResult] | None],
    sessions: pl.Series,
    buffer_min: int,
    src_root: Path,
) -> pl.DataFrame:
    """FILINGS_SCHEMA rows for missing index listings; header fields where fetched."""
    recs: list[dict[str, Any]] = []
    for acc, cik, form, fd in missing.select("accession", "cik", "form", "date_filed").iter_rows():
        got = headers.get(acc)
        hdr, res = got if got is not None else (None, None)
        is8k = form in ("8-K", "8-K/A")
        recs.append(
            {
                "accession": acc, "cik": cik, "form": form, "filing_date": fd,
                "report_date": None, "acceptance_et": None, "acceptance_utc": None,
                "_hts": hdr.acceptance if hdr else None,
                "ts_basis": "header" if hdr and hdr.acceptance else "filing_date_only",
                "items": (hdr.items if hdr else None) if is8k else None,
                "file_number": hdr.file_number(cik) if hdr else None,
                "primary_doc": None, "is_xbrl": None, "available_session": None,
                "src_file": (_rel(res.path, src_root) if res else "full-index"),
                "src_sha256": res.sha256 if res else None,
            }
        )  # fmt: skip
    if not recs:
        return pl.DataFrame(schema=FILINGS_SCHEMA)
    df = pl.DataFrame(recs, schema={**FILINGS_SCHEMA, "_hts": pl.String()})
    acc_utc = parse_header_ts(df["_hts"]).dt.convert_time_zone("UTC")
    df = df.with_columns(acc_utc.alias("acceptance_utc")).with_columns(
        to_et(acc_utc).alias("acceptance_et")
    )
    df = df.with_columns(
        pl.when(pl.col("acceptance_utc").is_null())
        .then(pl.lit("filing_date_only"))
        .otherwise(pl.lit("header"))
        .alias("ts_basis")
    )
    avail = available_sessions(
        df["acceptance_et"], df["ts_basis"], df["filing_date"], sessions,
        xnys_close_times(sessions), buffer_min,
    )  # fmt: skip
    return (
        df.with_columns(avail.alias("available_session"))
        .select([pl.col(c).cast(t) for c, t in FILINGS_SCHEMA.items()])
        .sort("accession", "cik")
    )


def _rel(p: Path, root: Path) -> str:
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return "local_mirror:" + p.name


# ---- driver ----------------------------------------------------------------------------------


def report_path(paths: DataPaths) -> Path:
    return paths.data_dir / "reports" / "edgar" / "fullindex.json"


def _fetch_headers(
    client: Fetcher, todo: list[tuple[str, str]], label: str, workers: int = 2
) -> dict[str, tuple[Header, FetchResult] | None]:
    """Fetch + parse headers. `workers` threads share the client's rate limiter and its
    2-request concurrency cap, so the rps ceiling still holds."""
    from concurrent.futures import ThreadPoolExecutor

    def one(item: tuple[str, str]) -> tuple[str, tuple[Header, FetchResult] | None]:
        acc, cik = item
        r = client.get(header_url(cik, acc))
        return acc, ((parse_header(r.path.read_bytes()), r) if r.status == 200 else None)

    out: dict[str, tuple[Header, FetchResult] | None] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, (acc, got) in enumerate(ex.map(one, todo)):
            out[acc] = got
            if (i + 1) % 250 == 0:
                log.info("%s headers: %d/%d", label, i + 1, len(todo))
    return out


def run_fullindex(
    settings: Settings,
    client: Fetcher,
    *,
    today: dt.date | None = None,
    gap_cap: int = GAP_CAP,
    audit_n: int = AUDIT_N,
    mirror_dir: Path | None = None,
    timing: TimingConfig | None = None,
    event_forms: Iterable[str] = EVENT_FORMS,
    event_types: Iterable[str] = DEFAULT_EVENT_TYPES,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Steps 1–5 of the module docstring; returns the report (also written as JSON)."""
    timing = timing or TimingConfig()
    today = today or dt.datetime.now(dt.UTC).date()
    say = progress or log.info
    paths = DataPaths.from_settings(settings)
    event_forms = tuple(event_forms)
    qs = quarters(dt.date.fromisoformat(MIN_FILING_DATE), today)
    fetched = sync_master(client, qs, today)
    say(f"full-index: {len(fetched)} quarters available")
    filings_lf = pl.scan_parquet(paths.edgar / "filings" / "year=*" / "data.parquet")
    cik_sid = pl.read_parquet(paths.edgar / "cik_sid.parquet")

    # -- 1/2 completeness ------------------------------------------------------------------
    per_q: dict[str, Any] = {}
    by_year_form: dict[str, dict[str, dict[str, int]]] = {}
    missing_frames: list[pl.DataFrame] = []
    for (y, q), res in sorted(fetched.items()):
        idx = parse_master(res.path.read_bytes())
        lo = dt.date(y, 3 * q - 2, 1)
        hi = dt.date(y + (q == 4), 1 if q == 4 else 3 * q + 1, 1)
        fil = (
            filings_lf.filter((pl.col("filing_date") >= lo) & (pl.col("filing_date") < hi))
            .select("accession", "cik", "form")
            .collect()
        )
        counts, missing = diff_quarter(idx, fil)
        per_q[f"{y}Q{q}"] = {
            "index_accessions": idx["accession"].n_unique(),
            "filings_accessions": fil["accession"].n_unique(),
            "missing": missing["accession"].n_unique(),
            "not_in_index": int(counts["not_in_index"].sum()),
            "src": _rel(res.path, paths.data_dir),
            "sha256": res.sha256,
        }
        yf = by_year_form.setdefault(str(y), {})
        for form, n_i, n_f, n_m, n_x in counts.select(
            "form", "index", "filings", "missing", "not_in_index"
        ).iter_rows():
            d = yf.setdefault(form, {"index": 0, "filings": 0, "missing": 0, "not_in_index": 0})
            d["index"] += n_i
            d["filings"] += n_f
            d["missing"] += n_m
            d["not_in_index"] += n_x
        missing_frames.append(missing)
        say(f"full-index {y}Q{q}: missing {per_q[f'{y}Q{q}']['missing']}")
    missing_all = pl.concat(missing_frames) if missing_frames else pl.DataFrame(
        schema=INDEX_SCHEMA
    )  # fmt: skip

    # -- 3 gaps with headers -----------------------------------------------------------------
    gaps = missing_all.with_columns(form_base_expr().alias("form_base")).filter(
        is_event_form(pl.col("form_base"), event_forms)
    )
    gaps = gaps.with_columns(mappable(gaps, cik_sid, event_types).alias("_map"))
    gap_acc = gaps.filter(pl.col("_map").any().over("accession"))
    gap_list = hash_order(gap_acc["accession"].unique().to_list())
    first_cik = dict(
        gap_acc.sort("accession", "cik").unique("accession", keep="first")
        .select("accession", "cik").iter_rows()
    )  # fmt: skip
    todo = [(a, first_cik[a]) for a in sorted(gap_list[:gap_cap])]
    say(f"gap headers: {len(todo)} of {len(gap_list)} mappable missing event accessions")
    gap_headers = _fetch_headers(client, todo, "gap")
    data_sessions = pl.read_parquet(paths.calendar, columns=["session"])["session"].to_list()
    sessions = availability_calendar(data_sessions, dt.date.fromisoformat(MIN_FILING_DATE))
    extra = gap_rows(
        gap_acc.drop("form_base", "_map"), gap_headers, sessions, timing.buffer_min,
        paths.data_dir,
    )  # fmt: skip

    # -- 4 audit sample ------------------------------------------------------------------------
    mdir = mirror_dir if mirror_dir is not None else settings.raw_root / MIRROR_SUBDIR
    mirror = mirror_keys(mdir) if mdir.is_dir() else pl.DataFrame(
        schema={"accession": pl.String(), "acc_m": pl.Datetime("us", "UTC")}
    )  # fmt: skip
    mirror_acc = (
        mirror.filter(pl.col("acc_m").is_not_null())
        .group_by("accession")
        .agg(pl.col("acc_m").max().alias("acceptance_utc"))
    )
    base = form_base_expr()
    ev = (
        filings_lf.filter(is_event_form(base, event_forms))
        .with_columns(base.alias("form_base"))
        .filter(
            ~pl.col("form_base").is_in(sorted(SUBJECT_FORMS)) | pl.col("file_number").is_not_null()
        )
        .filter(pl.col("acceptance_utc").is_not_null())
        .select("accession", "cik", "form", "form_base", "filing_date", "acceptance_utc", "items",
                "file_number")
        .collect()
    )  # fmt: skip
    ev = ev.with_columns(
        mappable(ev.rename({"filing_date": "date_filed"}), cik_sid, event_types).alias("_map")
    ).filter(pl.col("_map").any().over("accession"))
    final = ev.group_by("accession").agg(
        pl.col("acceptance_utc").max().alias("final_utc"),
        pl.col("cik").sort().first().alias("cik"),
        pl.col("form").first(),
        pl.col("form_base").first(),
        pl.col("filing_date").first(),
        pl.col("items").first(),
        pl.col("cik").filter(pl.col("file_number").is_not_null()).sort().alias("fn_ciks"),
    )
    in_mirror = final["accession"].is_in(mirror_acc["accession"].implode())
    unv = hash_order(final.filter(~in_mirror)["accession"].to_list())
    ver = hash_order(final.filter(in_mirror)["accession"].to_list())
    n_m = min(len(ver), int(round(audit_n * AUDIT_MIRROR_SHARE)))
    sample = set(unv[: audit_n - n_m]) | set(ver[:n_m])
    aud = final.filter(pl.col("accession").is_in(sorted(sample))).sort("accession")
    say(f"audit headers: {aud.height} ({n_m} mirror-verified)")
    aud_headers = _fetch_headers(
        client, [(a, c) for a, c in aud.select("accession", "cik").iter_rows()], "audit"
    )
    audit = audit_frame(aud, aud_headers, in_mirror_set=set(ver[:n_m]))

    # -- 5 verified table ----------------------------------------------------------------------
    hdr_rows = [
        (a, "header", h.acceptance)
        for a, got in sorted({**aud_headers, **gap_headers}.items())
        if got is not None and (h := got[0]).acceptance
    ]
    hv = pl.DataFrame(
        {"accession": [r[0] for r in hdr_rows], "source": [r[1] for r in hdr_rows],
         "acceptance_utc": header_acceptance_utc(r[2] for r in hdr_rows)},
        schema=VERIFIED_SCHEMA,
    )  # fmt: skip
    mv = mirror_acc.join(hv.select("accession"), on="accession", how="anti").select(
        "accession", pl.lit("mirror").alias("source"), "acceptance_utc"
    )
    verified = (
        pl.concat([hv, mv])
        .select([pl.col(c).cast(t) for c, t in VERIFIED_SCHEMA.items()])
        .sort("accession")
    )

    updates: dict[str, str | None] = {}
    for target, df in ((extra_path(paths), extra), (verified_path(paths), verified)):
        data = parquet_bytes(df)
        if not (target.is_file() and target.read_bytes() == data):
            atomic_write_bytes(target, data, settings)
        updates[target.relative_to(paths.parquet).as_posix()] = sha256_bytes(data)

    report: dict[str, Any] = {
        "quarters": per_q,
        "completeness_by_year_form": by_year_form,
        "missing_accessions_total": missing_all["accession"].n_unique(),
        "missing_listed": missing_all.unique("accession")
        .head(5_000)
        .select("accession", "cik", "form", pl.col("date_filed").cast(pl.String))
        .rows(),
        "gaps": {
            "event_form_missing_accessions": gaps["accession"].n_unique(),
            "mappable_accessions": len(gap_list),
            "header_cap": gap_cap,
            "headers_fetched": len(todo),
            "headers_ok": sum(v is not None for v in gap_headers.values()),
            "extra_rows": extra.height,
            "extra_by_basis": dict(sorted(extra.group_by("ts_basis").len().rows())),
            "by_form": dict(sorted(gap_acc.unique("accession").group_by("form").len().rows())),
        },  # fmt: skip
        "audit": audit_summary(audit),
        "verified": {
            "rows": verified.height,
            "by_source": dict(sorted(verified.group_by("source").len().rows())),
        },
        "timing": timing.to_dict(),
    }
    doc = (json.dumps(report, indent=1, sort_keys=True, default=str) + "\n").encode()
    rp = report_path(paths)
    if not (rp.is_file() and rp.read_bytes() == doc):
        atomic_write_bytes(rp, doc, settings)
    audit_p = paths.data_dir / "reports" / "edgar" / "header_audit.parquet"
    adata = parquet_bytes(audit)
    if not (audit_p.is_file() and audit_p.read_bytes() == adata):
        atomic_write_bytes(audit_p, adata, settings)
    summary = {
        "missing_accessions_total": report["missing_accessions_total"],
        "gaps": {k: v for k, v in report["gaps"].items() if k != "by_form"},
        "audit": {k: v for k, v in report["audit"].items() if k != "errors"},
        "verified": report["verified"],
    }
    update_manifest(paths, settings, updates, builder="edgar_fullindex", build_info=summary)
    return report


def audit_frame(
    aud: pl.DataFrame,
    headers: dict[str, tuple[Header, FetchResult] | None],
    in_mirror_set: set[str],
) -> pl.DataFrame:
    """Per audited accession: header vs final submissions acceptance, items, subject CIK."""
    recs: list[dict[str, Any]] = []
    for row in aud.iter_rows(named=True):
        got = headers.get(row["accession"])
        h = got[0] if got else None
        subj = h.subject_ciks() if h else []
        recs.append(
            {
                "accession": row["accession"], "form": row["form"],
                "form_base": row["form_base"], "year": row["filing_date"].year,
                "mirror_verified": row["accession"] in in_mirror_set,
                "final_utc": row["final_utc"], "hdr": h.acceptance if h else None,
                "items_sub": row["items"], "items_hdr": h.items if h else None,
                "subject_hdr": subj, "fn_ciks": row["fn_ciks"],
            }
        )  # fmt: skip
    schema = {
        "accession": pl.String(), "form": pl.String(), "form_base": pl.String(),
        "year": pl.Int32(), "mirror_verified": pl.Boolean(),
        "final_utc": pl.Datetime("us", "UTC"), "hdr": pl.String(),
        "items_sub": pl.List(pl.String()), "items_hdr": pl.List(pl.String()),
        "subject_hdr": pl.List(pl.String()), "fn_ciks": pl.List(pl.String()),
    }  # fmt: skip
    df = pl.DataFrame(recs, schema=schema)
    hdr_utc = header_acceptance_utc(df["hdr"].to_list()) if df.height else pl.Series(
        [], dtype=pl.Datetime("us", "UTC")
    )  # fmt: skip
    return df.with_columns(hdr_utc.alias("header_utc")).with_columns(
        (pl.col("header_utc") - pl.col("final_utc")).dt.total_seconds().alias("delta_s")
    )


def audit_summary(a: pl.DataFrame) -> dict[str, Any]:
    ok = a.filter(pl.col("header_utc").is_not_null())

    def block(g: pl.DataFrame) -> dict[str, Any]:
        n = g.height
        early = g.filter(pl.col("delta_s") > 0)
        late = g.filter(pl.col("delta_s") < 0)
        lo, hi = wilson(early.height, n)
        return {
            "n": n,
            "submissions_too_early": early.height,
            "submissions_later_than_header": late.height,
            "error_rate": early.height / n if n else None,
            "error_rate_wilson95": [lo, hi],
            "max_early_hours": (float(early["delta_s"].max()) / 3600) if early.height else 0.0,
            "covered_by_5h_delay": int(early.filter(pl.col("delta_s") <= 5 * 3600).height),
        }

    k8 = ok.filter(pl.col("form_base") == "8-K")
    items_eq = k8.filter(
        pl.col("items_sub").list.sort().fill_null([]) == pl.col("items_hdr").list.sort()
    ).height
    subj = ok.filter(pl.col("subject_hdr").list.len() > 0)
    subj_ok = subj.filter(
        pl.col("fn_ciks").list.set_intersection(pl.col("subject_hdr")).list.len() > 0
    ).height
    errors = ok.filter(pl.col("delta_s") != 0).select(
        "accession", "form", pl.col("final_utc").cast(pl.String), "hdr", "delta_s"
    )
    return {
        "requested": a.height,
        "header_ok": ok.height,
        "unverified": block(ok.filter(~pl.col("mirror_verified"))),
        "mirror_verified": block(ok.filter(pl.col("mirror_verified"))),
        "by_year_unverified": {
            str(y): block(g)
            for (y,), g in sorted(
                ok.filter(~pl.col("mirror_verified")).group_by("year"), key=lambda t: t[0][0]
            )
        },  # fmt: skip
        "items_8k": {"n": k8.height, "equal": items_eq},
        "subject_rule": {"n": subj.height, "file_number_listing_is_subject": subj_ok},
        "errors": errors.head(500).rows(),
    }
