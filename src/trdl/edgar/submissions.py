"""Filing index from SEC `submissions.zip` (M4 spec §2, §4, §6.1).

Outputs (under `data/parquet/edgar/`, registered in `_manifest.json`):
- `filings/year=YYYY/data.parquet` (year of `filing_date`): one row per `(accession, cik)` —
  `cik` is the CIK whose submissions file lists the filing. Columns: FILINGS_SCHEMA.
- `companies.parquet`: one row per CIK main file. `tickers_current`/`exchanges_current` are
  **today's** lists (hindsight): reporting only, never used for CIK -> sid mapping (spec §5).
- `data/reports/edgar/submissions_ingest.json`: counts + cross-check against the local
  read-only per-CIK mirror (mismatches on `(accession, cik)` -> form / acceptanceDateTime).

Invariants
- Members are read in-zip (never extracted), in sorted name order; rows are buffered and
  flushed to a part file every `FLUSH_ROWS` rows (8 GB RAM rule). Output is sorted by
  `(accession, cik)` and encoded deterministically: same inputs => byte-identical Parquet.
- Only `filing_date >= MIN_FILING_DATE` is kept. Missing optional keys => null.
- `acceptance_utc` is the submissions `acceptanceDateTime` (genuine UTC, acceptance-time
  verification);
  missing/empty => `ts_basis = "filing_date_only"`. `available_session` comes only from
  `trdl.edgar.timing.available_sessions` (acceptance strictly before close - buffer); never
  from `reportDate`. Sessions are the data calendar; before its first session (warm-up
  filings 2015-01..) XNYS sessions from `exchange_calendars` are used so old filings are not
  stamped onto the first data session.
- `items` (8-K / 8-K/A only): comma list -> `list[str]`; `"2.2"`-style tokens are normalised
  to `"2.02"` and counted in the report; empty string -> empty list.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import shutil
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, read_manifest, update_manifest
from trdl.edgar.timing import (
    TimingConfig,
    available_sessions,
    parse_submissions_ts,
    to_et,
    xnys_close_times,
)
from trdl.hashing import sha256_bytes, sha256_file

log = logging.getLogger(__name__)

SUBMISSIONS_URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
ZIP_RELPATH = Path("www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip")
MIRROR_SUBDIR = Path("mirror/edgar/data.sec.gov/submissions")
MIN_FILING_DATE = "2015-01-01"
FLUSH_ROWS = 500_000
MAX_LISTED_MISMATCHES = 5_000

MAIN_RE = re.compile(r"^CIK(\d{10})\.json$")
CONT_RE = re.compile(r"^CIK(\d{10})-submissions-(\d{3})\.json$")
ITEM_SHORT_RE = re.compile(r"^(\d+)\.(\d)$")

# submissions JSON key -> raw column name (all kept as strings / ints until typed)
_KEYS = (
    "accessionNumber",
    "filingDate",
    "reportDate",
    "acceptanceDateTime",
    "form",
    "fileNumber",
    "items",
    "isXBRL",
    "primaryDocument",
)
_RAW_SCHEMA: dict[str, pl.DataType] = {
    "accessionNumber": pl.String(),
    "filingDate": pl.String(),
    "reportDate": pl.String(),
    "acceptanceDateTime": pl.String(),
    "form": pl.String(),
    "fileNumber": pl.String(),
    "items": pl.String(),
    "isXBRL": pl.Int64(),
    "primaryDocument": pl.String(),
    "cik": pl.String(),
    "src_file": pl.String(),
}

FILINGS_SCHEMA: dict[str, pl.DataType] = {
    "accession": pl.String(),
    "cik": pl.String(),
    "form": pl.String(),
    "filing_date": pl.Date(),
    "report_date": pl.Date(),
    "acceptance_utc": pl.Datetime("us", "UTC"),
    "acceptance_et": pl.Datetime("us", "America/New_York"),
    "ts_basis": pl.String(),
    "items": pl.List(pl.String()),
    "file_number": pl.String(),
    "primary_doc": pl.String(),
    "is_xbrl": pl.Boolean(),
    "available_session": pl.Date(),
    "src_file": pl.String(),
    "src_sha256": pl.String(),
}
FORMER_NAME = pl.Struct({"name": pl.String(), "from": pl.String(), "to": pl.String()})
COMPANIES_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.String(),
    "name": pl.String(),
    "entity_type": pl.String(),
    "sic": pl.String(),
    "former_names": pl.List(FORMER_NAME),
    "tickers_current": pl.List(pl.String()),  # hindsight: today's list, never for mapping
    "exchanges_current": pl.List(pl.String()),  # hindsight
    "src_file": pl.String(),
    "src_sha256": pl.String(),
}


# ---- member parsing (pure) -------------------------------------------------------------------


def classify_member(name: str) -> tuple[str, str] | None:
    """`("main"|"cont", cik10)` for a submissions member name, else None."""
    m = MAIN_RE.match(name)
    if m:
        return "main", m.group(1)
    m = CONT_RE.match(name)
    if m:
        return "cont", m.group(1)
    return None


def filing_arrays(doc: dict[str, Any], kind: str) -> dict[str, list[Any]]:
    """Columnar filing arrays of a main (`filings.recent`) or continuation (top level) doc.
    Missing keys => lists of None of the common length."""
    src = (doc.get("filings") or {}).get("recent") or {} if kind == "main" else doc
    n = len(src.get("accessionNumber") or [])
    out: dict[str, list[Any]] = {}
    for k in _KEYS:
        v = src.get(k)
        if v is None:
            out[k] = [None] * n
        elif len(v) != n:
            raise ValueError(f"column {k!r} has {len(v)} values, expected {n}")
        else:
            out[k] = list(v)
    return out


def company_row(doc: dict[str, Any], cik: str, src_file: str, src_sha: str) -> dict[str, Any]:
    former = [
        {"name": f.get("name"), "from": f.get("from"), "to": f.get("to")}
        for f in (doc.get("formerNames") or [])
    ]
    return {
        "cik": cik,
        "name": doc.get("name"),
        "entity_type": doc.get("entityType") or None,
        "sic": doc.get("sic") or None,
        "former_names": former,
        "tickers_current": [t for t in (doc.get("tickers") or []) if t is not None],
        "exchanges_current": [e if e is not None else "" for e in (doc.get("exchanges") or [])],
        "src_file": src_file,
        "src_sha256": src_sha,
    }


def parse_items(items: pl.Series, form: pl.Series) -> tuple[pl.Series, int]:
    """8-K/8-K/A item string -> normalised list; other forms -> null. Returns (list, n_padded)."""
    is_8k = form.is_in(["8-K", "8-K/A"])
    toks = (
        items.fill_null("")
        .str.split(",")
        .list.eval(pl.element().str.strip_chars())
        .list.eval(pl.element().filter(pl.element() != ""))
    )
    short = toks.list.eval(pl.element().str.contains(r"^\d+\.\d$").cast(pl.Int64)).list.sum()
    n_short = int(short.filter(is_8k).sum() or 0)
    norm = toks.list.eval(pl.element().str.replace(r"^(\d+)\.(\d)$", "${1}.0${2}"))
    out = pl.DataFrame({"t": norm, "k": is_8k}).select(
        pl.when(pl.col("k")).then(pl.col("t")).alias("items")
    )
    return out.to_series().cast(pl.List(pl.String())), n_short


def raw_frame(cols: dict[str, list[Any]]) -> pl.DataFrame:
    """Buffered raw columns -> typed raw frame filtered to `filing_date >= MIN_FILING_DATE`."""
    df = pl.DataFrame(
        {k: cols[k] for k in _RAW_SCHEMA}, schema=_RAW_SCHEMA, strict=False
    )  # fmt: skip
    return df.filter(pl.col("filingDate") >= MIN_FILING_DATE)


def _date(c: str) -> pl.Expr:
    return pl.col(c).replace("", None).str.to_date("%Y-%m-%d", strict=False)


def type_rows(raw: pl.DataFrame, zip_sha: str) -> tuple[pl.DataFrame, int]:
    """Raw string columns -> FILINGS_SCHEMA minus `available_session`/`acceptance_et`."""
    acc = parse_submissions_ts(raw["acceptanceDateTime"].replace("", None).cast(pl.String)).alias(
        "acceptance_utc"
    )
    items, n_short = parse_items(raw["items"], raw["form"])
    df = raw.select(
        pl.col("accessionNumber").alias("accession"),
        "cik",
        pl.col("form").replace("", None).alias("form"),
        _date("filingDate").alias("filing_date"),
        _date("reportDate").alias("report_date"),
        pl.col("fileNumber").replace("", None).alias("file_number"),
        pl.col("primaryDocument").replace("", None).alias("primary_doc"),
        (pl.col("isXBRL").cast(pl.Int64) == 1).alias("is_xbrl"),
        "src_file",
    ).with_columns(acc, items.alias("items"), pl.lit(zip_sha).alias("src_sha256"))
    return df, n_short


# ---- sessions --------------------------------------------------------------------------------


def availability_calendar(data_sessions: list[dt.date], start: dt.date) -> pl.Series:
    """Data-calendar sessions, preceded by XNYS sessions in `[start, first data session)` so
    warm-up filings get their real first session instead of the first data session."""
    import exchange_calendars as xcals

    pre: list[dt.date] = []
    if data_sessions and start < data_sessions[0]:
        end = data_sessions[0] - dt.timedelta(days=1)
        cal = xcals.get_calendar("XNYS", start=start.isoformat(), end=end.isoformat())
        pre = [d.date() for d in cal.sessions]
    return pl.Series("session", [*pre, *data_sessions], dtype=pl.Date)


def add_availability(df: pl.DataFrame, sessions: pl.Series, buffer_min: int) -> pl.DataFrame:
    acc_et = to_et(df["acceptance_utc"])
    basis = (
        pl.when(pl.col("acceptance_utc").is_null())
        .then(pl.lit("filing_date_only"))
        .otherwise(pl.lit("submissions"))
    )
    df = df.with_columns(acc_et.alias("acceptance_et"), basis.alias("ts_basis"))
    avail = available_sessions(
        df["acceptance_et"],
        df["ts_basis"],
        df["filing_date"],
        sessions,
        xnys_close_times(sessions),
        buffer_min,
    )
    return df.with_columns(avail.alias("available_session")).select(
        [pl.col(c).cast(t) for c, t in FILINGS_SCHEMA.items()]
    )


# ---- zip streaming ---------------------------------------------------------------------------


@dataclass
class IngestStats:
    members: int = 0
    main_files: int = 0
    cont_files: int = 0
    skipped_members: list[str] = field(default_factory=list)
    raw_rows: int = 0
    kept_rows: int = 0
    duplicate_rows: int = 0
    items_padded: int = 0
    parts: int = 0


def iter_members(zf: zipfile.ZipFile) -> Iterator[tuple[str, str, str, dict[str, Any]]]:
    """`(kind, cik, name, doc)` per submissions member, sorted by name (deterministic)."""
    for name in sorted(zf.namelist()):
        c = classify_member(name)
        if c is None:
            yield "skip", "", name, {}
            continue
        yield c[0], c[1], name, json.loads(zf.read(name))


class _Buffer:
    def __init__(self) -> None:
        self.cols: dict[str, list[Any]] = {k: [] for k in _RAW_SCHEMA}
        self.n = 0

    def add(self, arrays: dict[str, list[Any]], cik: str, src: str) -> None:
        n = len(arrays["accessionNumber"])
        for k in _KEYS:
            self.cols[k].extend(arrays[k])
        self.cols["cik"].extend([cik] * n)
        self.cols["src_file"].extend([src] * n)
        self.n += n


def stream_zip(
    zip_path: Path, src_prefix: str, zip_sha: str, parts_dir: Path, flush_rows: int = FLUSH_ROWS
) -> tuple[pl.DataFrame, IngestStats]:
    """Stream members into typed part files under `parts_dir`; return (companies, stats)."""
    stats = IngestStats()
    parts_dir.mkdir(parents=True, exist_ok=True)
    buf = _Buffer()
    companies: list[dict[str, Any]] = []
    comp_frames: list[pl.DataFrame] = []

    def flush() -> None:
        nonlocal buf
        if buf.n == 0:
            return
        stats.raw_rows += buf.n
        df, n_short = type_rows(raw_frame(buf.cols), zip_sha)
        stats.items_padded += n_short
        stats.kept_rows += df.height
        df.write_parquet(parts_dir / f"part-{stats.parts:05d}.parquet")
        stats.parts += 1
        buf = _Buffer()

    with zipfile.ZipFile(zip_path) as zf:
        for kind, cik, name, doc in iter_members(zf):
            stats.members += 1
            if kind == "skip":
                stats.skipped_members.append(name)
                continue
            src = f"{src_prefix}!{name}"
            if kind == "main":
                stats.main_files += 1
                companies.append(company_row(doc, cik, src, zip_sha))
                if len(companies) >= 100_000:
                    comp_frames.append(pl.DataFrame(companies, schema=COMPANIES_SCHEMA))
                    companies = []
            else:
                stats.cont_files += 1
            buf.add(filing_arrays(doc, kind), cik, src)
            if buf.n >= flush_rows:
                flush()
            if stats.members % 100_000 == 0:
                log.info("members %d, rows %d", stats.members, stats.raw_rows + buf.n)
        flush()
    comp_frames.append(pl.DataFrame(companies, schema=COMPANIES_SCHEMA))
    return pl.concat(comp_frames).sort("cik"), stats


# ---- mirror cross-check ----------------------------------------------------------------------


MIRROR_SCHEMA: dict[str, pl.DataType] = {
    "accession": pl.String(),
    "cik": pl.String(),
    "year": pl.Int32(),
    "form_m": pl.String(),
    "acc_m": pl.Datetime("us", "UTC"),
}


def mirror_keys(mirror_dir: Path) -> pl.DataFrame:
    """`accession, cik, year, form_m, acc_m` (filing_date >= MIN) from the per-CIK mirror.
    Read-only: files are only opened for reading."""
    frames: list[pl.DataFrame] = []
    for p in sorted(mirror_dir.glob("CIK*.json")):
        c = classify_member(p.name)
        if c is None:
            continue
        arrays = filing_arrays(json.loads(p.read_bytes()), c[0])
        frames.append(
            pl.DataFrame(
                {
                    "accession": arrays["accessionNumber"],
                    "cik": [c[1]] * len(arrays["accessionNumber"]),
                    "filing_date": arrays["filingDate"],
                    "form_m": arrays["form"],
                    "acc_m": arrays["acceptanceDateTime"],
                },
                schema={k: pl.String() for k in
                        ("accession", "cik", "filing_date", "form_m", "acc_m")},
            ).filter(pl.col("filing_date") >= MIN_FILING_DATE)
        )  # fmt: skip
    if not frames:
        return pl.DataFrame(schema=MIRROR_SCHEMA)
    m = pl.concat(frames).unique(["accession", "cik"], keep="first", maintain_order=True)
    return m.select(
        "accession",
        "cik",
        pl.col("filing_date").str.slice(0, 4).cast(pl.Int32).alias("year"),
        pl.col("form_m").replace("", None),
        parse_submissions_ts(m["acc_m"].replace("", None).cast(pl.String)).alias("acc_m"),
    )


def cross_check(df: pl.DataFrame, mirror: pl.DataFrame) -> tuple[int, pl.DataFrame]:
    """Shared `(accession, cik)` rows of one year: (n_shared, mismatches on form or
    acceptanceDateTime), comparing the zip's own values (before harmonisation)."""
    j = df.select("accession", "cik", "form", "acceptance_utc").join(
        mirror.drop("year"), on=["accession", "cik"], how="inner"
    )
    bad = j.filter(
        pl.col("form").ne_missing(pl.col("form_m"))
        | pl.col("acceptance_utc").ne_missing(pl.col("acc_m"))
    ).sort("accession", "cik")
    return j.height, bad


def harmonise_acceptance(df: pl.DataFrame, mirror: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """Conservative fix for inconsistent `acceptanceDateTime`: the
    bulk zip lists some accessions under one CIK with ET wall time labelled `Z` (4-5 h too
    early, verified against `.hdr.sgml`). Acceptance per accession := the LATEST value seen
    under any CIK in the zip or the mirror. It can only delay availability, never advance it.
    Returns (df, rows changed)."""
    m = mirror.group_by("accession").agg(pl.col("acc_m").max().alias("_m"))
    out = (
        df.join(m, on="accession", how="left")
        .with_columns(
            pl.max_horizontal(pl.col("acceptance_utc").max().over("accession"), "_m").alias("_x")
        )
        .with_columns(
            pl.when(pl.col("acceptance_utc").is_null())
            .then(pl.col("acceptance_utc"))
            .otherwise(pl.col("_x"))
            .alias("_new")
        )
    )
    changed = int(out.filter(pl.col("_new").ne_missing(pl.col("acceptance_utc"))).height)
    out = out.with_columns(pl.col("_new").alias("acceptance_utc")).drop("_m", "_x", "_new")
    return out.select(df.columns), changed


# ---- driver ----------------------------------------------------------------------------------


def _xcheck_report(mirror: pl.DataFrame, shared: int, bad: pl.DataFrame) -> dict[str, Any]:
    def iso(x: dt.datetime | None) -> str | None:
        return None if x is None else x.isoformat()

    listed = [
        {"accession": a, "cik": c, "form_zip": f, "form_mirror": fm,
         "acceptance_zip": iso(au), "acceptance_mirror": iso(am)}
        for a, c, f, fm, au, am in bad.select(
            "accession", "cik", "form", "form_m", "acceptance_utc", "acc_m"
        ).head(MAX_LISTED_MISMATCHES).iter_rows()
    ]  # fmt: skip
    n_bad = bad.height
    return {
        "mirror_rows": mirror.height,
        "mirror_ciks": mirror["cik"].n_unique() if mirror.height else 0,
        "shared": shared,
        "mirror_only": mirror.height - shared,
        "mismatches": n_bad,
        "mismatch_form": int(bad.filter(pl.col("form").ne_missing(pl.col("form_m"))).height)
        if n_bad
        else 0,
        "mismatch_ciks": sorted(set(bad["cik"].to_list())) if n_bad else [],
        "listed": listed,
    }


def find_zip(paths: DataPaths) -> Path:
    """Canonical `submissions.zip` (with verified sidecar) or the newest `as_of_*` slice."""
    canonical = paths.sec_raw / ZIP_RELPATH
    cands = [canonical, *sorted(canonical.parent.glob("as_of_*/submissions.zip"), reverse=True)]
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError(f"submissions.zip not found under {canonical.parent} (run sync)")


def _sidecar_or_hash(p: Path) -> str:
    side = p.with_name(p.name + ".sha256")
    sha = sha256_file(p)
    if side.is_file():
        want = side.read_text().split()[0]
        if want != sha:
            raise ValueError(f"sha256 mismatch for {p}")
    return sha


def report_path(paths: DataPaths) -> Path:
    return paths.data_dir / "reports" / "edgar" / "submissions_ingest.json"


def ingest_submissions(
    settings: Settings,
    *,
    zip_path: Path | None = None,
    mirror_dir: Path | None = None,
    timing: TimingConfig | None = None,
    flush_rows: int = FLUSH_ROWS,
) -> dict[str, Any]:
    """Build `edgar/filings/year=*/data.parquet` + `edgar/companies.parquet` (module doc)."""
    timing = timing or TimingConfig()
    paths = DataPaths.from_settings(settings)
    zp = zip_path or find_zip(paths)
    zip_sha = _sidecar_or_hash(zp)
    try:
        src_prefix = zp.resolve().relative_to(paths.data_dir.resolve()).as_posix()
    except ValueError:
        src_prefix = zp.name
    parts_dir = settings.ensure_writable(paths.state / "edgar_submission_parts")
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    companies, stats = stream_zip(zp, src_prefix, zip_sha, parts_dir, flush_rows)

    data_sessions = pl.read_parquet(paths.calendar, columns=["session"])["session"].to_list()
    sessions = availability_calendar(data_sessions, dt.date.fromisoformat(MIN_FILING_DATE))

    edgar = paths.edgar
    updates: dict[str, str | None] = {}
    lf = pl.scan_parquet(parts_dir / "part-*.parquet")
    years = sorted(
        y for y in lf.select(pl.col("filing_date").dt.year().unique()).collect().to_series() if y
    )
    by_year: dict[str, Any] = {}
    after_last = 0
    mdir = mirror_dir if mirror_dir is not None else settings.raw_root / MIRROR_SUBDIR
    mirror = mirror_keys(mdir) if mdir.is_dir() else pl.DataFrame(schema=MIRROR_SCHEMA)
    shared = 0
    harmonised = 0
    bad_frames: list[pl.DataFrame] = []
    for y in years:
        df = (
            lf.filter(pl.col("filing_date").dt.year() == y)
            .collect()
            .sort("accession", "cik", "src_file")
        )
        n0 = df.height
        df = df.unique(["accession", "cik"], keep="first", maintain_order=True)
        stats.duplicate_rows += n0 - df.height
        my = mirror.filter(pl.col("year") == y)
        n_sh, bad = cross_check(df, my)
        shared += n_sh
        bad_frames.append(bad)
        df, n_h = harmonise_acceptance(df, my)
        harmonised += n_h
        df = add_availability(df, sessions, timing.buffer_min)
        after_last += int(df["available_session"].null_count())
        target = edgar / "filings" / f"year={y:04d}" / "data.parquet"
        data = parquet_bytes(df)
        if not (target.is_file() and target.read_bytes() == data):
            atomic_write_bytes(target, data, settings)
        updates[target.relative_to(paths.parquet).as_posix()] = sha256_bytes(data)
        by_year[str(y)] = {
            "rows": df.height,
            "acceptance_harmonised": n_h,
            "ts_basis": dict(sorted(df.group_by("ts_basis").len().rows())),
            "pre_data_calendar": int(
                df.filter(pl.col("available_session") < data_sessions[0]).height
            )
            if data_sessions
            else 0,
        }
        del df
    # drop stale year files from an earlier build
    for old in sorted((edgar / "filings").glob("year=*/data.parquet")):
        rel = old.relative_to(paths.parquet).as_posix()
        if rel not in updates:
            settings.ensure_writable(old).unlink()
            updates[rel] = None
    for rel in read_manifest(paths)["files"]:
        if rel.startswith("edgar/filings/") and rel not in updates:
            updates[rel] = None

    cdata = parquet_bytes(companies)
    ctarget = edgar / "companies.parquet"
    if not (ctarget.is_file() and ctarget.read_bytes() == cdata):
        atomic_write_bytes(ctarget, cdata, settings)
    updates[ctarget.relative_to(paths.parquet).as_posix()] = sha256_bytes(cdata)

    filings_lf = pl.scan_parquet(edgar / "filings" / "year=*" / "data.parquet")
    bad = pl.concat(bad_frames) if bad_frames else pl.DataFrame()
    xcheck = _xcheck_report(mirror, shared, bad) if mdir.is_dir() else {"mirror": None}
    forms = filings_lf.group_by("form").len().sort("len", descending=True).collect().rows()
    report: dict[str, Any] = {
        "source": {"zip": src_prefix, "sha256": zip_sha},
        "timing": timing.to_dict(),
        "min_filing_date": MIN_FILING_DATE,
        "members": stats.members,
        "main_files": stats.main_files,
        "continuation_files": stats.cont_files,
        "skipped_members": stats.skipped_members,
        "raw_rows": stats.raw_rows,
        "kept_rows": stats.kept_rows,
        "duplicate_rows_dropped": stats.duplicate_rows,
        "rows": sum(v["rows"] for v in by_year.values()),
        "after_last_session": after_last,
        "items_padded_tokens": stats.items_padded,
        "acceptance_harmonised_rows": harmonised,
        "companies": companies.height,
        "by_year": by_year,
        "by_form": {str(f): int(n) for f, n in forms},
        "tickers_current": "hindsight (today's list); never used for CIK->sid mapping",
        "mirror_cross_check": xcheck,
    }
    shutil.rmtree(parts_dir)
    doc = (json.dumps(report, indent=1, sort_keys=True, default=str) + "\n").encode()
    rp = report_path(paths)
    if not (rp.is_file() and rp.read_bytes() == doc):
        atomic_write_bytes(rp, doc, settings)
    summary = {k: v for k, v in report.items() if k not in ("by_form", "mirror_cross_check")}
    summary["mirror_mismatches"] = xcheck.get("mismatches")
    update_manifest(paths, settings, updates, builder="edgar_submissions", build_info=summary)
    return report
