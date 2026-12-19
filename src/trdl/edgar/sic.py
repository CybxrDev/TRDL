"""Point-in-time SIC codes per CIK from DERA FSDS `sub.txt` (M7 spec §2.1).

Sync (`sync_fsds`, `trdl edgar sync --what fsds`), **one quarter at a time** (D-067):
1. Abort (`FsdsDiskAbort`) if free disk < `FSDS_MIN_FREE_GIB` (22 GiB) before a download; the
   Client also applies its own `min_free_gib` guard, the declared UA and the rate limit.
2. Only the `sub.txt` member is read in-zip and written verbatim, gzip-compressed (mtime 0,
   no name ⇒ byte-identical on re-run), to `raw_api/sec/fsds/<q>/sub.txt.gz`.
3. `<q>/source.json` records URL, zip bytes and zip sha256 (the client's `manifest.jsonl` has
   the same line); then the zip and its sidecar are deleted. Done quarters (`sub.txt.gz` +
   `source.json`) are skipped. A zip that came from the read-only mirror is never deleted.

Build (`build_sic_history`, `trdl edgar ingest --what sic`) → `edgar/sic_history.parquet`:
`cik, sic, adsh, available_session, src_q` plus `acceptance_et` (tie-break of the as-of rule)
and `avail_basis` (`index` | `sub_accepted_5h`).
- Availability: the accession's filing-index acceptance (latest listing, +5 h when unverified,
  close − buffer cutoff; D-056 via `xbrl.accession_availability`). Accessions missing from the
  index use `sub.txt accepted` (ET wall time) + 5 h, which can only delay availability.
- Rows with a null / `0000` SIC are dropped and counted; output is sorted and deterministic.

As-of (`sic_asof`, pure; normative §2.1): latest history row with `available_session ≤ t`
(ties: later acceptance, then adsh) → basis `pit`; else the earliest later row, else
`companies.sic` (today's value) → basis `hindsight`; no CIK / nothing known → null.
`pit` values use only rows with `available_session ≤ t` (truncation invariant); `hindsight`
values are by definition not, and are flagged.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import io
import json
import logging
import os
import re
import shutil
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, update_manifest
from trdl.edgar.client import GIB, SecClient, SecClientError, SecDiskGuardError
from trdl.edgar.timing import ET, TimingConfig
from trdl.hashing import sha256_bytes

log = logging.getLogger(__name__)

FSDS_BASE = "https://www.sec.gov/files/dera/data/financial-statement-data-sets"
FSDS_FIRST = (2015, 1)
FSDS_MIN_FREE_GIB = 22.0  # D-067 addendum
SUB_MEMBER = "sub.txt"
UNVERIFIED_DELAY_H = 5  # D-056
_Q_RE = re.compile(r"^(\d{4})q([1-4])$")
_CHUNK = 1 << 20

HISTORY_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.String(),
    "sic": pl.Int32(),
    "adsh": pl.String(),
    "available_session": pl.Date(),
    "src_q": pl.String(),
    "acceptance_et": pl.Datetime("us", ET),
    "avail_basis": pl.String(),
}
SUB_SCHEMA: dict[str, pl.DataType] = {
    "adsh": pl.String(),
    "cik": pl.String(),
    "sic": pl.Int32(),
    "accepted_et": pl.Datetime("us", ET),
    "src_q": pl.String(),
}


class FsdsDiskAbort(SecDiskGuardError):
    """Free disk below `FSDS_MIN_FREE_GIB` before an FSDS download (D-067)."""


# ---- quarters / paths -------------------------------------------------------------------------


def quarter_name(y: int, q: int) -> str:
    return f"{y:04d}q{q}"


def parse_q(name: str) -> tuple[int, int]:
    m = _Q_RE.match(name)
    if m is None:
        raise ValueError(f"bad FSDS quarter {name!r} (expected YYYYqN)")
    return int(m.group(1)), int(m.group(2))


def ended_quarters(today: dt.date, first: tuple[int, int] = FSDS_FIRST) -> list[str]:
    """FSDS quarters from `first` through the last quarter that ended before `today`."""
    y, q = today.year, (today.month - 1) // 3 + 1
    last = (y - 1, 4) if q == 1 else (y, q - 1)
    out: list[str] = []
    cy, cq = first
    while (cy, cq) <= last:
        out.append(quarter_name(cy, cq))
        cy, cq = (cy + 1, 1) if cq == 4 else (cy, cq + 1)
    return out


def fsds_url(q: str) -> str:
    parse_q(q)
    return f"{FSDS_BASE}/{q}.zip"


def sub_path(paths: DataPaths, q: str) -> Path:
    return paths.fsds_raw / q / "sub.txt.gz"


def source_path(paths: DataPaths, q: str) -> Path:
    return paths.fsds_raw / q / "source.json"


def done_quarters(paths: DataPaths) -> list[str]:
    """Quarters with both `sub.txt.gz` and `source.json`, in calendar order."""
    root = paths.fsds_raw
    if not root.is_dir():
        return []
    qs = [
        p.name
        for p in root.iterdir()
        if _Q_RE.match(p.name) and sub_path(paths, p.name).is_file()
        and source_path(paths, p.name).is_file()
    ]  # fmt: skip
    return sorted(qs, key=parse_q)


def history_path(paths: DataPaths) -> Path:
    return paths.edgar / "sic_history.parquet"


def report_path(paths: DataPaths) -> Path:
    return paths.data_dir / "reports" / "edgar" / "sic_ingest.json"


# ---- sync -------------------------------------------------------------------------------------


def extract_sub_gz(zip_path: Path, dest: Path, settings: Settings) -> dict[str, Any]:
    """Stream the `sub.txt` member of `zip_path` into `dest` (gzip, mtime 0, no file name).
    Returns `sub_bytes` and `sub_sha256` of the uncompressed member."""
    target = settings.ensure_writable(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    h = hashlib.sha256()
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        names = [i.filename for i in z.infolist() if i.filename.rsplit("/", 1)[-1] == SUB_MEMBER]
        if len(names) != 1:
            raise SecClientError(f"{zip_path.name}: expected one {SUB_MEMBER}, found {names}")
        with z.open(names[0]) as src, open(part, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
                for chunk in iter(lambda: src.read(_CHUNK), b""):
                    gz.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
            raw.flush()
            os.fsync(raw.fileno())
    os.replace(part, target)
    return {"sub_bytes": n, "sub_sha256": h.hexdigest()}


def _delete_zip(client: SecClient, path: Path) -> bool:
    """Delete a downloaded zip + sidecar; never touches anything outside the client cache."""
    if not path.resolve().is_relative_to(client.root.resolve()):
        return False
    for p in (path, path.with_name(path.name + ".sha256")):
        p.unlink(missing_ok=True)
    return True


def sync_fsds(
    settings: Settings,
    quarters: Iterable[str],
    *,
    client: SecClient | None = None,
    free_bytes: Callable[[Path], int] | None = None,
    say: Callable[[str], None] = log.info,
) -> dict[str, Any]:
    """Fetch the FSDS zips of `quarters` one at a time, keep `sub.txt` (gzip), delete the zip.

    Returns `{"done": [...], "skipped": [...], "missing": [...], "zip_bytes": int,
    "requests": int}`. Raises `FsdsDiskAbort` when free disk < 22 GiB before a download.
    """
    paths = DataPaths.from_settings(settings)
    client = client or SecClient(settings)
    free_bytes = free_bytes or (lambda p: shutil.disk_usage(p).free)
    floor = int(FSDS_MIN_FREE_GIB * GIB)
    out: dict[str, Any] = {"done": [], "skipped": [], "missing": [], "zip_bytes": 0}
    req0 = client.requests_sent
    have = set(done_quarters(paths))
    for q in sorted(set(quarters), key=parse_q):
        if q in have:
            out["skipped"].append(q)
            continue
        probe = paths.data_dir
        probe.mkdir(parents=True, exist_ok=True)
        free = free_bytes(probe)
        if free < floor:
            raise FsdsDiskAbort(
                f"FSDS {q}: free disk {free / GIB:.2f} GiB < {FSDS_MIN_FREE_GIB:g} GiB floor"
            )
        url = fsds_url(q)
        r = client.get(url)
        if r.status == 404:
            _delete_zip(client, r.path)  # unpublished quarter: do not cache the 404
            out["missing"].append(q)
            say(f"fsds {q}: 404 (not published)")
            continue
        if r.status != 200:
            raise SecClientError(f"FSDS {q}: HTTP {r.status} ({url})")
        info = extract_sub_gz(r.path, sub_path(paths, q), settings)
        src = {
            "quarter": q,
            "url": url,
            "zip_bytes": r.bytes,
            "zip_sha256": r.sha256,
            "zip_source": r.source,
            **info,
            "gz_sha256": sha256_bytes(sub_path(paths, q).read_bytes()),
        }
        doc = (json.dumps(src, indent=1, sort_keys=True) + "\n").encode()
        atomic_write_bytes(source_path(paths, q), doc, settings)
        deleted = _delete_zip(client, r.path)
        out["done"].append(q)
        out["zip_bytes"] += r.bytes
        say(
            f"fsds {q}: zip {r.bytes / 1e6:,.1f} MB ({r.source}), sub.txt "
            f"{info['sub_bytes'] / 1e6:,.1f} MB; zip deleted: {deleted}; "
            f"free {free_bytes(probe) / GIB:,.1f} GiB"
        )
    out["requests"] = client.requests_sent - req0
    return out


# ---- build ------------------------------------------------------------------------------------


def read_sub(path: Path, q: str) -> pl.DataFrame:
    """`SUB_SCHEMA` rows of one quarter's `sub.txt.gz` (tab-separated, header row).
    `accepted` is EDGAR's ET wall time (`YYYY-MM-DD HH:MM:SS.0`)."""
    with gzip.open(path, "rb") as f:
        data = f.read()
    raw = pl.read_csv(
        io.BytesIO(data),
        separator="\t",
        infer_schema=False,
        quote_char=None,
        columns=["adsh", "cik", "sic", "accepted"],
        encoding="utf8-lossy",
    )
    del data
    acc = (
        pl.col("accepted").str.strip_chars().str.slice(0, 19)
        .str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="us", strict=False)
        .dt.replace_time_zone(ET, ambiguous="latest", non_existent="null")
    )  # fmt: skip
    sic = pl.col("sic").str.strip_chars()
    return raw.select(
        pl.col("adsh").str.strip_chars(),
        pl.col("cik").str.strip_chars().str.zfill(10),
        pl.when(sic == "").then(None).otherwise(sic).cast(pl.Int32, strict=False).alias("sic"),
        acc.alias("accepted_et"),
        pl.lit(q).alias("src_q"),
    ).cast(SUB_SCHEMA)  # type: ignore[arg-type]


def sic_history_frame(
    subs: pl.DataFrame,
    acc: pl.DataFrame,
    sessions: pl.Series,
    timing: TimingConfig,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """`HISTORY_SCHEMA` rows from `SUB_SCHEMA` rows and the index availability `acc`
    (`xbrl.accession_availability` output: `accn, acceptance_et, ts_basis,
    available_session`). Pure; returns (history, counts)."""
    from trdl.edgar.filing_events import delayed_available_sessions

    counts = {"sub_rows": subs.height}
    s = subs.sort("src_q", "adsh").unique("adsh", keep="first", maintain_order=True)
    counts["duplicate_adsh"] = subs.height - s.height
    bad = s["sic"].is_null() | (s["sic"] == 0)
    counts["dropped_sic_null_or_0000"] = int(bad.sum())
    s = s.filter(~bad)
    a = acc.select(
        pl.col("accn").alias("adsh"),
        pl.col("acceptance_et").alias("_iacc"),
        pl.col("available_session").alias("_isess"),
        pl.lit(True).alias("_in_index"),
    )
    j = s.join(a, on="adsh", how="left")
    miss = j["_in_index"].is_null()
    fb_acc = j["accepted_et"].dt.convert_time_zone("UTC")
    fb_basis = pl.Series(["submissions"] * j.height, dtype=pl.String)
    fb = delayed_available_sessions(
        fb_acc.fill_null(dt.datetime(1970, 1, 1, tzinfo=dt.UTC)),
        fb_basis,
        pl.Series([False] * j.height, dtype=pl.Boolean),
        pl.Series([None] * j.height, dtype=pl.Date),
        sessions,
        timing.buffer_min,
        delay_h=UNVERIFIED_DELAY_H,
    )
    fb = pl.DataFrame({"f": fb, "n": fb_acc.is_null()}).select(
        pl.when(pl.col("n")).then(None).otherwise(pl.col("f"))
    ).to_series()  # fmt: skip
    j = j.with_columns(
        pl.when(pl.Series(miss)).then(fb).otherwise(pl.col("_isess")).alias("available_session"),
        pl.when(pl.Series(miss)).then(pl.col("accepted_et")).otherwise(pl.col("_iacc"))
        .alias("acceptance_et"),
        pl.when(pl.Series(miss)).then(pl.lit("sub_accepted_5h")).otherwise(pl.lit("index"))
        .alias("avail_basis"),
    )  # fmt: skip
    counts["avail_index"] = int((~miss).sum())
    counts["avail_sub_accepted_5h"] = int(miss.sum())
    nul = j["available_session"].is_null()
    counts["dropped_no_session"] = int(nul.sum())
    out = (
        j.filter(~nul)
        .select([pl.col(c).cast(t) for c, t in HISTORY_SCHEMA.items()])
        .sort("cik", "available_session", "acceptance_et", "adsh", nulls_last=False)
    )
    counts["rows"] = out.height
    return out, counts


def history_stats(history: pl.DataFrame, mapped_ciks: Iterable[str] | None) -> dict[str, Any]:
    """CIKs, CIKs with ≥ 1 SIC change over time, and mapped CIKs without any history row."""
    ch = (
        history.group_by("cik", maintain_order=True)
        .agg((pl.col("sic").diff().fill_null(0) != 0).any().alias("changed"))
    )  # fmt: skip
    out: dict[str, Any] = {
        "ciks": ch.height,
        "ciks_with_sic_change": int(ch["changed"].sum()),
    }
    if mapped_ciks is not None:
        m = set(mapped_ciks)
        out["mapped_ciks"] = len(m)
        out["mapped_ciks_hindsight_only"] = len(m - set(ch["cik"].to_list()))
    return out


def build_sic_history(settings: Settings, *, timing: TimingConfig | None = None) -> dict[str, Any]:
    """Build `edgar/sic_history.parquet` + `reports/edgar/sic_ingest.json` from the synced
    quarters; register the table in the manifest. Idempotent (byte-identical output)."""
    from trdl.edgar.filing_events import load_filings, verified_path
    from trdl.edgar.submissions import MIN_FILING_DATE, availability_calendar
    from trdl.edgar.xbrl import accession_availability

    timing = timing or TimingConfig()
    paths = DataPaths.from_settings(settings)
    qs = done_quarters(paths)
    if not qs:
        raise FileNotFoundError("no FSDS quarters synced (run `trdl edgar sync --what fsds`)")
    parts = [read_sub(sub_path(paths, q), q) for q in qs]  # 5 columns per quarter only
    subs = pl.concat(parts) if parts else pl.DataFrame(schema=SUB_SCHEMA)
    del parts
    data_sessions = pl.read_parquet(paths.calendar, columns=["session"])["session"].to_list()
    sessions = availability_calendar(data_sessions, dt.date.fromisoformat(MIN_FILING_DATE))
    adsh = subs["adsh"].unique()
    filings = (
        load_filings(paths).filter(pl.col("accession").is_in(adsh.implode())).collect()
        if (paths.edgar / "filings").is_dir()
        else None
    )
    vp = verified_path(paths)
    verified = pl.read_parquet(vp) if vp.is_file() else None
    if filings is not None and filings.height:
        acc = accession_availability(adsh, filings, verified, sessions, timing)
    else:
        acc = pl.DataFrame(
            schema={"accn": pl.String(), "acceptance_et": pl.Datetime("us", ET),
                    "ts_basis": pl.String(), "available_session": pl.Date()}
        )  # fmt: skip
    del filings
    hist, counts = sic_history_frame(subs, acc, sessions, timing)
    del subs
    p = history_path(paths)
    data = parquet_bytes(hist)
    if not (p.is_file() and p.read_bytes() == data):
        atomic_write_bytes(p, data, settings)
    cs = paths.edgar / "cik_sid.parquet"
    mapped = (
        pl.read_parquet(cs, columns=["cik"])["cik"].drop_nulls().unique() if cs.is_file() else None
    )
    report = {
        "quarters": qs,
        "n_quarters": len(qs),
        "timing": timing.to_dict(),
        "unverified_delay_h": UNVERIFIED_DELAY_H,
        **counts,
        **history_stats(hist, None if mapped is None else mapped.to_list()),
        "by_src_q": {q: n for q, n in sorted(hist.group_by("src_q").len().rows())},
    }
    doc = (json.dumps(report, indent=1, sort_keys=True) + "\n").encode()
    rp = report_path(paths)
    if not (rp.is_file() and rp.read_bytes() == doc):
        atomic_write_bytes(rp, doc, settings)
    update_manifest(
        paths, settings, {p.relative_to(paths.parquet).as_posix(): sha256_bytes(data)},
        builder="edgar_sic_history", build_info={"quarters": qs, "timing": timing.to_dict()},
    )  # fmt: skip
    return report


# ---- as-of lookup (pure) ----------------------------------------------------------------------


def sic_asof(
    history: pl.DataFrame, companies: pl.DataFrame, keys_with_cik: pl.DataFrame
) -> pl.DataFrame:
    """`sic` (Int32) and `basis` (`pit` | `hindsight` | null) per row of `keys_with_cik`
    (`session: Date`, `cik: String|null`), aligned to it (§2.1 as-of rule).

    `history`: `sic_history` rows (`cik, sic, available_session`, optional `acceptance_et`,
    `adsh` for tie-breaks); may be empty (no FSDS ⇒ every non-null SIC is `hindsight`).
    `companies`: `cik, sic` (today's SIC as string or int; null/0 ignored)."""
    k = keys_with_cik.select(
        pl.col("session").cast(pl.Date), pl.col("cik").cast(pl.String)
    ).with_row_index("_row")
    h = history.select(
        pl.col("cik").cast(pl.String),
        pl.col("sic").cast(pl.Int32),
        pl.col("available_session").cast(pl.Date),
        (
            pl.col("acceptance_et")
            if "acceptance_et" in history.columns
            else pl.lit(None, pl.Datetime("us", ET))
        ).alias("_acc"),
        (pl.col("adsh") if "adsh" in history.columns else pl.lit("")).cast(pl.String).alias("_a"),
    ).filter(pl.col("sic").is_not_null() & (pl.col("sic") != 0) & pl.col("cik").is_not_null())
    h = h.sort("cik", "available_session", "_acc", "_a", nulls_last=False)
    g = h.group_by("cik", "available_session", maintain_order=True)
    last = g.agg(pl.col("sic").last().alias("_pit")).sort("available_session")
    first = g.agg(pl.col("sic").first().alias("_later")).sort("available_session")
    mapped = k.filter(pl.col("cik").is_not_null()).sort("session")
    pit = mapped.join_asof(
        last, left_on="session", right_on="available_session", by="cik", strategy="backward",
        check_sortedness=False,
    ).select("_row", "_pit")  # fmt: skip
    later = mapped.join_asof(
        first, left_on="session", right_on="available_session", by="cik", strategy="forward",
        check_sortedness=False,
    ).select("_row", "_later")  # fmt: skip
    comp = (
        companies.select(
            pl.col("cik").cast(pl.String),
            pl.col("sic").cast(pl.String).str.strip_chars().cast(pl.Int32, strict=False)
            .alias("_now"),
        )
        .filter(pl.col("_now").is_not_null() & (pl.col("_now") != 0))
        .unique("cik", keep="first", maintain_order=True)
    )  # fmt: skip
    out = (
        k.join(pit, on="_row", how="left")
        .join(later, on="_row", how="left")
        .join(comp, on="cik", how="left")
        .sort("_row")
    )
    hind = pl.coalesce("_later", "_now")
    return out.select(
        pl.when(pl.col("cik").is_null()).then(None)
        .otherwise(pl.coalesce("_pit", hind)).cast(pl.Int32).alias("sic"),
        pl.when(pl.col("cik").is_null()).then(None)
        .when(pl.col("_pit").is_not_null()).then(pl.lit("pit"))
        .when(hind.is_not_null()).then(pl.lit("hindsight"))
        .otherwise(None).cast(pl.String).alias("basis"),
    )  # fmt: skip


__all__ = [
    "FSDS_MIN_FREE_GIB",
    "HISTORY_SCHEMA",
    "FsdsDiskAbort",
    "build_sic_history",
    "done_quarters",
    "ended_quarters",
    "extract_sub_gz",
    "fsds_url",
    "history_stats",
    "read_sub",
    "sic_asof",
    "sic_history_frame",
    "sync_fsds",
]
