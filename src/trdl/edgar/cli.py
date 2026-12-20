"""`trdl edgar sync|ingest|status|show` (M4 spec §10).

- `sync [--what ...] [--refresh] [--dry-run]`: prints the planned downloads, their sizes (HEAD
  for the bulk zip, estimates otherwise) and free disk BEFORE any GET; `--dry-run` stops there.
  Downloads go through the EDGAR client (declared UA, rate limit, verbatim + sha256, disk guard).
  Filing headers are not a sync target: `ingest --what fullindex` fetches the capped gap and
  audit headers (D-056), cached after the first run.
- `ingest [--what ...]`: builds the §4 tables in dependency order; every builder is idempotent
  (same inputs => byte-identical files, manifest unchanged).
- `status`: tables, files, rows, bytes, combined sha256, source vintages.
- `show CIK|TICKER [--date D]`: the events of a company available on or before D, with
  `acceptance_et`, `available_session` and `src_file` for hand-checking.

Exit codes: 0 ok, 2 usage / not implemented, 3 data, disk or throttle problem (spec §10).
Never prints `SEC_USER_AGENT` or any secret (the client logs `UA=<configured>`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_DATA = 3

SYNC_WHAT = ("submissions", "full-index", "insider", "headers", "companyfacts", "fsds")
SYNC_DEFAULT = ("submissions", "full-index", "insider")
INGEST_STEPS = (
    "filings", "identity-cik", "cik-sid", "fullindex", "filing-events", "insider", "delist",
    "xbrl", "sic",
)  # fmt: skip
INGEST_DEFAULT = (
    "filings", "identity-cik", "cik-sid", "fullindex", "filing-events", "insider", "delist",
)  # fmt: skip
EST_MASTER_BYTES = 3_400_000  # observed mean of master.gz 2015Q1..2026Q4
EST_INSIDER_BYTES = 10_000_000  # spec §2
EST_FSDS_BYTES = 80_000_000  # SIC history: FSDS quarterly zip (deleted after sub.txt is kept)
GIB = 1024**3


def _csv_choice(allowed: tuple[str, ...]) -> Callable[[str], tuple[str, ...]]:
    def parse(s: str) -> tuple[str, ...]:
        items = tuple(x.strip() for x in s.split(",") if x.strip())
        bad = [x for x in items if x not in allowed]
        if bad or not items:
            raise argparse.ArgumentTypeError(f"choose from {','.join(allowed)} (got {s!r})")
        return items

    return parse


def _settings() -> Any:
    from trdl.config import load_settings

    return load_settings()


# ---- sync ------------------------------------------------------------------------------------


@dataclass
class PlanItem:
    what: str
    url: str
    cached: bool
    size: int | None  # bytes (HEAD or estimate); None = unknown
    estimate: bool = False
    note: str = ""


def _insider_dirs(settings: Any) -> list[tuple[Path, str]]:
    from trdl.data.paths import DataPaths
    from trdl.edgar.insider import _SET_DIR, MIRROR_SUBDIR

    paths = DataPaths.from_settings(settings)
    cached = sorted((paths.sec_raw / "www.sec.gov/files").glob(f"*/data/{_SET_DIR}"))
    return [(settings.raw_root / MIRROR_SUBDIR, "local_mirror")] + [
        (d, "sec_cache") for d in cached
    ]


def _latest_insider_quarter(settings: Any) -> str | None:
    from trdl.edgar.insider import _ZIP_RE, parse_quarter

    qs = [
        m.group(1)
        for d, _ in _insider_dirs(settings)
        if d.is_dir()
        for p in d.iterdir()
        if (m := _ZIP_RE.match(p.name))
    ]
    return max(qs, key=parse_quarter) if qs else None


def plan_sync(
    settings: Any, client: Any, what: tuple[str, ...], refresh: bool, today: dt.date
) -> list[PlanItem]:
    """What `sync` would fetch. Only the bulk zip gets a HEAD (when not cached)."""
    from trdl.data.paths import DataPaths
    from trdl.edgar.fullindex import master_url, quarters
    from trdl.edgar.insider import DATASET_PAGE, candidate_new_quarters
    from trdl.edgar.submissions import MIN_FILING_DATE, SUBMISSIONS_URL, find_zip

    paths = DataPaths.from_settings(settings)
    plan: list[PlanItem] = []
    if "submissions" in what:
        try:
            zp: Path | None = find_zip(paths)
        except FileNotFoundError:
            zp = None
        if zp is not None and not refresh:
            plan.append(PlanItem("submissions", SUBMISSIONS_URL, True, zp.stat().st_size))
        else:
            status, headers = client.head(SUBMISSIONS_URL)
            size = int(headers.get("Content-Length") or headers.get("content-length") or 0)
            plan.append(
                PlanItem("submissions", SUBMISSIONS_URL, False, size or None, note=f"HEAD {status}")
            )
    if "full-index" in what:
        cur = (today.year, (today.month - 1) // 3 + 1)
        for y, q in quarters(dt.date.fromisoformat(MIN_FILING_DATE), today):
            url = master_url(y, q)
            if (y, q) == cur:
                p = client.slice_path(url, today)
                note = "current quarter: dated refresh slice"
            else:
                p = client.local_path(url)
                note = ""
            hit = p.is_file() and p.with_name(p.name + ".sha256").is_file()
            plan.append(
                PlanItem(
                    "full-index",
                    url,
                    hit,
                    p.stat().st_size if hit else EST_MASTER_BYTES,
                    estimate=not hit,
                    note=note,
                )
            )
    if "insider" in what:
        latest = _latest_insider_quarter(settings)
        cands = candidate_new_quarters(latest, today) if latest else []
        if cands:
            plan.append(
                PlanItem(
                    "insider",
                    DATASET_PAGE,
                    False,
                    None,
                    note="data-set page (lists published quarters)",
                )
            )
        for q in cands:
            plan.append(
                PlanItem(
                    "insider",
                    f"{q}_form345.zip",
                    False,
                    EST_INSIDER_BYTES,
                    estimate=True,
                    note="only if listed on the page",
                )
            )
        if not cands:
            plan.append(
                PlanItem(
                    "insider",
                    f"latest local {latest}",
                    True,
                    None,
                    note="no ended quarter newer than the local ones",
                )
            )
    if "headers" in what:
        plan.append(
            PlanItem(
                "headers",
                "Archives/edgar/data/<cik>/<acc>.hdr.sgml",
                True,
                None,
                note="fetched by `trdl edgar ingest --what fullindex` "
                "(gap cap 5,000 + audit <= 2,000, D-056)",
            )
        )
    if "companyfacts" in what:
        from trdl.edgar.xbrl import COMPANYFACTS_URL, find_companyfacts

        cf = find_companyfacts(paths)
        if cf is not None and not refresh:
            plan.append(PlanItem("companyfacts", COMPANYFACTS_URL, True, cf.stat().st_size))
        else:
            status, headers = client.head(COMPANYFACTS_URL)
            size = int(headers.get("Content-Length") or headers.get("content-length") or 0)
            plan.append(PlanItem("companyfacts", COMPANYFACTS_URL, False, size or None,
                                 note=f"HEAD {status}"))  # fmt: skip
    if "fsds" in what:
        from trdl.edgar.sic import done_quarters, ended_quarters, fsds_url

        have = set(done_quarters(paths))
        for q in ended_quarters(today):
            plan.append(PlanItem("fsds", fsds_url(q), q in have, None if q in have
                                 else EST_FSDS_BYTES, estimate=q not in have,
                                 note="sub.txt kept, zip deleted"))  # fmt: skip
    return plan


def print_plan(plan: list[PlanItem], free: int, min_free_gib: float) -> int:
    """Print the plan; returns the planned byte total (known sizes + estimates)."""
    todo = [p for p in plan if not p.cached]
    by: dict[str, list[PlanItem]] = {}
    for p in plan:
        by.setdefault(p.what, []).append(p)
    for what, items in by.items():
        new = [p for p in items if not p.cached]
        print(f"{what}: {len(items) - len(new)} cached, {len(new)} to fetch")
        many = what in ("full-index", "fsds")
        for p in new[:6] if many else items:
            size = "size unknown" if p.size is None else f"{p.size / 1e6:,.1f} MB"
            size += " (est.)" if p.estimate else ""
            state = "cached" if p.cached else "fetch"
            print(f"  {state:6} {p.url}  {size}{'  ' + p.note if p.note else ''}")
        if many and len(new) > 6:
            print(f"  ... {len(new) - 6} more")
    total = sum(p.size or 0 for p in todo)
    print(f"planned download: {total / 1e6:,.1f} MB in {len(todo)} file(s)")
    print(
        f"free disk: {free / GIB:,.1f} GiB; after: {(free - total) / GIB:,.1f} GiB "
        f"(floor {min_free_gib:g} GiB, checked again before every download)"
    )
    return total


def cmd_sync(args: argparse.Namespace) -> int:
    from trdl.config import ConfigError
    from trdl.data.paths import DataPaths
    from trdl.edgar.client import SecClient, SecClientError, SecDiskGuardError, SecThrottleAbort

    what: tuple[str, ...] = args.what or SYNC_DEFAULT
    today = dt.datetime.now(dt.UTC).date()
    try:
        settings = _settings()
        client = SecClient(settings)
    except (ConfigError, SecClientError) as e:
        print(f"edgar sync: {e}", file=sys.stderr)
        return EXIT_DATA
    paths = DataPaths.from_settings(settings)
    root = paths.data_dir
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    try:
        plan = plan_sync(settings, client, what, args.refresh, today)
        total = print_plan(plan, free, settings.min_free_gib)
        if free - total < settings.min_free_gib * GIB:
            print(
                f"edgar sync: free disk after the plan would be below "
                f"{settings.min_free_gib:g} GiB",
                file=sys.stderr,
            )
            return EXIT_DATA
        if args.dry_run:
            print("dry run: nothing fetched")
            return EXIT_OK
        _execute_sync(settings, client, what, args.refresh, today)
    except (SecDiskGuardError, SecThrottleAbort) as e:
        print(f"edgar sync aborted: {e}", file=sys.stderr)
        return EXIT_DATA
    except (SecClientError, RuntimeError, OSError) as e:
        print(f"edgar sync failed: {e}", file=sys.stderr)
        return EXIT_DATA
    print(
        f"requests sent: {client.requests_sent}; free disk now "
        f"{shutil.disk_usage(root).free / GIB:,.1f} GiB"
    )
    return EXIT_OK


def _execute_sync(
    settings: Any, client: Any, what: tuple[str, ...], refresh: bool, today: dt.date
) -> None:
    from trdl.edgar.fullindex import quarters, sync_master
    from trdl.edgar.insider import fetch_missing
    from trdl.edgar.submissions import MIN_FILING_DATE, SUBMISSIONS_URL

    if "submissions" in what:
        r = client.get(SUBMISSIONS_URL, refresh=refresh)
        print(f"submissions.zip: {r.source}, {r.bytes:,} B, sha256 {r.sha256[:16]}…")
    if "full-index" in what:
        got = sync_master(client, quarters(dt.date.fromisoformat(MIN_FILING_DATE), today), today)
        print(f"full-index: {len(got)} quarters")
    if "insider" in what:
        latest = _latest_insider_quarter(settings)
        fetched = fetch_missing(client, latest, today) if latest else []
        print(f"insider: fetched {fetched or 'nothing new'}")
    if "companyfacts" in what:
        from trdl.edgar.xbrl import COMPANYFACTS_URL

        r = client.get(COMPANYFACTS_URL, refresh=refresh)
        print(f"companyfacts.zip: {r.source}, {r.bytes:,} B, sha256 {r.sha256[:16]}…")
    if "fsds" in what:
        from trdl.edgar.sic import ended_quarters, sync_fsds

        res = sync_fsds(settings, ended_quarters(today), client=client, say=print)
        print(
            f"fsds: {len(res['done'])} fetched ({res['zip_bytes'] / 1e6:,.1f} MB of zips, "
            f"deleted), {len(res['skipped'])} already done, missing {res['missing'] or 'none'}"
        )


# ---- ingest ----------------------------------------------------------------------------------


def _ingest_insider(settings: Any) -> dict[str, Any]:
    from trdl.data.paths import DataPaths, read_manifest, update_manifest
    from trdl.edgar.insider import build_insider_tx
    from trdl.edgar.insider_events import write_insider_events

    paths = DataPaths.from_settings(settings)
    res = build_insider_tx(settings)
    updates: dict[str, str | None] = dict(res.files)
    for rel in read_manifest(paths)["files"]:
        if rel.startswith("edgar/insider_tx/") and rel not in updates:
            updates[rel] = None
    info = {
        "first_aff10b5one_quarter": res.first_aff10b5one_quarter,
        "quarters": [s.quarter for s in res.quarters],
    }
    update_manifest(paths, settings, updates, builder="edgar_insider_tx", build_info=info)
    rep = write_insider_events(settings)
    return {"quarters": len(res.quarters), "events": rep.get("events")}


def _identity_cik(settings: Any) -> dict[str, Any]:
    """D-076: validate the identity tables' vendor CIKs against SEC names + filing activity."""
    from trdl.data.identity import refresh_identity_ciks

    rep = refresh_identity_ciks(settings)
    return {k: rep[k] for k in ("sids_cik_changed", "sids_cik_nulled", "rename_links")}


def run_ingest(settings: Any, steps: tuple[str, ...], say: Callable[[str], None] = print) -> None:
    """Run the requested builders in dependency order (INGEST_STEPS order)."""
    from trdl.edgar.cikmap import write_cik_sid
    from trdl.edgar.client import SecClient
    from trdl.edgar.delist import build_delist_classes
    from trdl.edgar.filing_events import write_filing_events
    from trdl.edgar.fullindex import run_fullindex
    from trdl.edgar.submissions import ingest_submissions

    def fullindex() -> dict[str, Any]:
        rep = run_fullindex(settings, SecClient(settings), progress=say)
        return {"missing_accessions": rep.get("missing_accessions_total")}

    def xbrl() -> dict[str, Any]:
        from trdl.edgar.xbrl import build_xbrl

        rep = build_xbrl(settings)
        return {k: rep[k] for k in ("ciks_with_facts", "facts", "values_rows")}

    def sic() -> dict[str, Any]:
        from trdl.edgar.sic import build_sic_history

        rep = build_sic_history(settings)
        keys = ("n_quarters", "rows", "ciks_with_sic_change", "mapped_ciks_hindsight_only")
        return {k: rep.get(k) for k in keys}

    builders: dict[str, Callable[[], Any]] = {
        "sic": sic,
        "xbrl": xbrl,
        "filings": lambda: {"rows": ingest_submissions(settings).get("rows")},
        "identity-cik": lambda: _identity_cik(settings),
        "cik-sid": lambda: {"rows": write_cik_sid(settings).get("rows")},
        "fullindex": fullindex,
        "filing-events": lambda: {"events": write_filing_events(settings).get("events")},
        "insider": lambda: _ingest_insider(settings),
        "delist": lambda: {
            k: v
            for k, v in build_delist_classes(settings).items()
            if k in ("candidates", "classified", "by_class")
        },
    }
    for step in INGEST_STEPS:
        if step not in steps:
            continue
        t0 = time.monotonic()
        out = builders[step]()
        say(f"{step}: {out} ({time.monotonic() - t0:,.0f} s)")


def cmd_ingest(args: argparse.Namespace) -> int:
    from trdl.config import ConfigError
    from trdl.edgar.client import SecClientError
    from trdl.edgar.insider import InsiderSourceError

    steps: tuple[str, ...] = args.what or INGEST_DEFAULT
    try:
        run_ingest(_settings(), steps)
    except NotImplementedError as e:
        print(f"edgar ingest: {e}", file=sys.stderr)
        return EXIT_USAGE
    except (ConfigError, SecClientError, InsiderSourceError, FileNotFoundError) as e:
        print(f"edgar ingest: {e}", file=sys.stderr)
        return EXIT_DATA
    return EXIT_OK


# ---- status ----------------------------------------------------------------------------------


def _group(rel: str) -> str:
    parts = rel.split("/")
    return parts[1] if len(parts) > 2 else parts[1].removesuffix(".parquet")


def status_rows(settings: Any) -> list[dict[str, Any]]:
    """One row per EDGAR table: files, rows, bytes, combined sha256 of its manifest entries."""
    import polars as pl

    from trdl.data.paths import DataPaths, read_manifest
    from trdl.hashing import sha256_json

    paths = DataPaths.from_settings(settings)
    files = {k: v for k, v in read_manifest(paths)["files"].items() if k.startswith("edgar/")}
    groups: dict[str, dict[str, str]] = {}
    for rel, sha in sorted(files.items()):
        groups.setdefault(_group(rel), {})[rel] = sha
    out = []
    for name, fs in sorted(groups.items()):
        ps = [paths.parquet / r for r in fs]
        present = [p for p in ps if p.is_file()]
        rows = pl.scan_parquet(present).select(pl.len()).collect().item() if present else 0
        out.append(
            {
                "table": name,
                "files": len(fs),
                "missing": len(ps) - len(present),
                "rows": rows,
                "bytes": sum(p.stat().st_size for p in present),
                "sha256": sha256_json(fs)[:16],
            }
        )
    return out


def cmd_status(args: argparse.Namespace) -> int:
    from trdl.config import ConfigError
    from trdl.data.paths import DataPaths, read_manifest
    from trdl.edgar.provider import edgar_events_available
    from trdl.edgar.submissions import find_zip

    try:
        settings = _settings()
    except ConfigError as e:
        print(f"edgar status: {e}", file=sys.stderr)
        return EXIT_DATA
    paths = DataPaths.from_settings(settings)
    rows = status_rows(settings)
    print(f"{'table':22} {'files':>5} {'rows':>12} {'MB':>9}  sha256(manifest)")
    for r in rows:
        miss = f"  MISSING {r['missing']}" if r["missing"] else ""
        print(
            f"{r['table']:22} {r['files']:>5} {r['rows']:>12,} {r['bytes'] / 1e6:>9,.1f}  "
            f"{r['sha256']}{miss}"
        )
    if not rows:
        print("no EDGAR tables (run `trdl edgar sync` then `trdl edgar ingest`)")
    try:
        zp = find_zip(paths)
        side = zp.with_name(zp.name + ".sha256")
        sha = side.read_text().split()[0][:16] if side.is_file() else "?"
        vintage = zp.parent.name if zp.parent.name.startswith("as_of_") else "canonical"
        print(f"source submissions.zip: {zp.stat().st_size:,} B, sha256 {sha}…, {vintage}")
    except FileNotFoundError:
        print("source submissions.zip: not downloaded")
    build = read_manifest(paths)["build"]
    qs = (build.get("edgar_insider_tx") or {}).get("quarters") or []
    if qs:
        print(f"source insider data sets: {qs[0]}..{qs[-1]} ({len(qs)} quarters)")
    fi = build.get("edgar_fullindex") or {}
    if fi:
        u = (fi.get("audit") or {}).get("unverified") or {}
        lo, hi = u.get("error_rate_wilson95") or (None, None)
        print(
            f"full-index: {fi.get('missing_accessions_total')} index accessions missing from "
            f"submissions; verified acceptances {(fi.get('verified') or {}).get('rows'):,}; "
            f"audit {u.get('submissions_too_early')}/{u.get('n')} too early "
            f"(Wilson 95 % {lo:.3%}..{hi:.3%})"
            if u
            else ""
        )
    if "edgar_delist_classes" in build:
        print(f"delist classes: {build['edgar_delist_classes']}")
    print(f"events available to rules: {'yes' if edgar_events_available(settings) else 'no'}")
    return EXIT_OK


# ---- show ------------------------------------------------------------------------------------


def resolve(settings: Any, query: str, day: dt.date) -> tuple[list[str], list[str]]:
    """(sids, ciks) for a CIK (digits) or a ticker, point in time at `day`."""
    import polars as pl

    from trdl.data.paths import DataPaths

    paths = DataPaths.from_settings(settings)
    cs = pl.read_parquet(paths.edgar / "cik_sid.parquet")
    at = (pl.col("start").is_null() | (pl.col("start") <= day)) & (
        pl.col("end").is_null() | (pl.col("end") >= day)
    )
    if query.isdigit():
        cik = query.zfill(10)
        sids = cs.filter((pl.col("cik") == cik) & at)["sid"].unique().sort().to_list()
        return sids, [cik]
    tm = pl.read_parquet(paths.identity("ticker_map"))
    sids = (
        tm.filter(
            (pl.col("ticker") == query.upper())
            & (pl.col("start") <= day)
            & (pl.col("end").is_null() | (pl.col("end") >= day))
        )["sid"]
        .unique()
        .sort()
        .to_list()
    )
    ciks = cs.filter(pl.col("sid").is_in(sids) & at)["cik"].unique().sort().to_list()
    return sids, ciks


def show_frames(settings: Any, sids: list[str], day: dt.date, limit: int) -> dict[str, Any]:
    """Latest `limit` filing / insider events of `sids` with available_session <= day."""
    import polars as pl

    from trdl.data.paths import DataPaths
    from trdl.edgar.delist import classes_path

    paths = DataPaths.from_settings(settings)
    out: dict[str, Any] = {}
    cols = {
        "filing_events": [
            "available_session",
            "sid",
            "form",
            "items",
            "acceptance_et",
            "ts_verified",
            "accession",
            "src_file",
        ],
        "insider_events": [
            "available_session",
            "sid",
            "side",
            "value",
            "n_owners",
            "roles",
            "acceptance_et",
            "ts_verified",
            "accession",
            "src_file",
        ],
    }
    for table, keep in cols.items():
        files = sorted((paths.edgar / table).glob("year=*/data.parquet"))
        if not files:
            out[table] = None
            continue
        out[table] = (
            pl.scan_parquet(files)
            .filter(pl.col("sid").is_in(sids) & (pl.col("available_session") <= day))
            .select(keep)
            .sort(["available_session", "accession"], descending=True)
            .head(limit)
            .collect()
        )
    cp = classes_path(paths)
    out["delist_classes"] = (
        pl.read_parquet(cp).filter(pl.col("sid").is_in(sids)).drop("evidence")
        if cp.is_file()
        else None
    )
    return out


def cmd_show(args: argparse.Namespace) -> int:
    import polars as pl

    from trdl.config import ConfigError

    try:
        settings = _settings()
        day = dt.date.fromisoformat(args.date) if args.date else dt.date.today()
    except ConfigError as e:
        print(f"edgar show: {e}", file=sys.stderr)
        return EXIT_DATA
    except ValueError:
        print(f"edgar show: bad --date {args.date!r} (YYYY-MM-DD)", file=sys.stderr)
        return EXIT_USAGE
    try:
        sids, ciks = resolve(settings, args.query, day)
        frames = show_frames(settings, sids, day, args.limit)
    except FileNotFoundError as e:
        print(f"edgar show: {e} (run `trdl edgar ingest`)", file=sys.stderr)
        return EXIT_DATA
    print(f"query {args.query} as of {day}: sids {sids or '-'}; CIKs {ciks or '-'}")
    if not sids:
        print("no event-type sid mapped at that date")
        return EXIT_OK
    with pl.Config(
        tbl_rows=args.limit,
        fmt_str_lengths=130,
        tbl_width_chars=250,
        tbl_hide_dataframe_shape=True,
        fmt_table_cell_list_len=8,
    ):
        for name, df in frames.items():
            print(f"\n{name}:")
            print("  (table not built)" if df is None else df if df.height else "  none")
    return EXIT_OK


# ---- parser ----------------------------------------------------------------------------------


def register(top: Any, add: Callable[..., argparse.ArgumentParser]) -> None:
    """Add `trdl edgar ...` to the top-level subparsers; `add` is `trdl.cli._add`."""
    edgar = top.add_parser("edgar", help="SEC EDGAR filings (M4)").add_subparsers(
        dest="sub", required=True
    )
    p = add(edgar, "sync", "edgar sync", cmd_sync, "download SEC sources (plan printed first)")
    p.add_argument(
        "--what",
        type=_csv_choice(SYNC_WHAT),
        help=f"comma list of {','.join(SYNC_WHAT)} (default {','.join(SYNC_DEFAULT)})",
    )
    p.add_argument("--refresh", action="store_true", help="re-fetch mutable bulk files")
    p.add_argument("--dry-run", action="store_true", help="print the plan only")
    p = add(edgar, "ingest", "edgar ingest", cmd_ingest, "build the EDGAR tables (idempotent)")
    p.add_argument(
        "--what",
        type=_csv_choice(INGEST_STEPS),
        help=f"comma list of {','.join(INGEST_STEPS)} (default: all but xbrl, sic)",
    )
    add(edgar, "status", "edgar status", cmd_status, "tables, rows, hashes, vintages")
    p = add(edgar, "show", "edgar show", cmd_show, "events of a company, for hand-checks")
    p.add_argument("query", help="CIK (digits) or ticker")
    p.add_argument("--date", help="as of this date (default today)")
    p.add_argument("--limit", type=int, default=20)


__all__ = ["plan_sync", "register", "resolve", "run_ingest", "show_frames", "status_rows"]
