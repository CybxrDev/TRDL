"""SEC Insider Transactions Data Sets (Form 3/4/5) -> `insider_tx` (M4 spec §2, §6.3).

Invariants:
- Source zips are read one quarter at a time: the read-only mirror
  `$TRDL_RAW_ROOT/mirror/edgar/insider-data-sets/YYYYqN_form345.zip` first (sha256
  sidecar must verify, else the quarter is refused), then the SEC client's verbatim cache for
  quarters fetched later (URLs taken from the SEC data-set page).
  Nothing is ever written under `raw_root`.
- TSVs are read with no quoting and every column as a string, then cast explicitly; dates are
  `DD-MON-YYYY`. A value that does not parse becomes null (counted), never guessed.
- One output row per transaction line (`table` = `nonderiv` | `deriv`), keyed by
  (`accession`, `table`, `line_sk`). Owner roles are aggregated per accession (any owner).
- `value = shares * price`, null when price is null or <= 0. `aff10b5one` is null when the
  quarter's SUBMISSION file has no `AFF10B5ONE` column (never assumed false).
- An accession present in several quarterly files is kept only from the latest file.
- No acceptance time here: `filing_date` is a date only; the acceptance join and
  `available_session` are insider-events's job (no lookahead is introduced by this table).
"""

from __future__ import annotations

import datetime as dt
import io
import logging
import os
import re
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import polars as pl

from trdl.config import Settings
from trdl.data.paths import DataPaths

log = logging.getLogger(__name__)

MIRROR_SUBDIR = Path("mirror/edgar/insider-data-sets")
_SET_DIR = "insider-transactions-data-sets"
DATASET_PAGE = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
# Zip paths are taken from the data-set page: the SEC moved them from `/files/structureddata/`
# (<= 2026q1) to `/files/datastandardsinnovation/` (2026q2+).
_HREF_RE = re.compile(r'href="(/files/[A-Za-z0-9_/-]+/(\d{4}q[1-4])_form345\.zip)"')
FIRST_QUARTER = "2015q1"
_QRE = re.compile(r"^(\d{4})q([1-4])$")
_ZIP_RE = re.compile(r"^(\d{4}q[1-4])_form345\.zip$")

# ---- quarters --------------------------------------------------------------------------------


def parse_quarter(q: str) -> tuple[int, int]:
    m = _QRE.match(q)
    if not m:
        raise ValueError(f"bad quarter: {q!r}")
    return int(m.group(1)), int(m.group(2))


def next_quarter(q: str) -> str:
    y, n = parse_quarter(q)
    return f"{y + 1}q1" if n == 4 else f"{y}q{n + 1}"


def quarter_end(q: str) -> dt.date:
    y, n = parse_quarter(q)
    first_of_next = dt.date(y + 1, 1, 1) if n == 4 else dt.date(y, 3 * n + 1, 1)
    return first_of_next - dt.timedelta(days=1)


def candidate_new_quarters(latest_local: str, today: dt.date) -> list[str]:
    """Quarters after `latest_local` that have ended before `today` (may be unpublished)."""
    out, q = [], next_quarter(latest_local)
    while quarter_end(q) < today:
        out.append(q)
        q = next_quarter(q)
    return out


# ---- local sources ---------------------------------------------------------------------------


class InsiderSourceError(Exception):
    """A source zip is missing its sidecar or fails sha256 verification."""

    exit_code = 3


@dataclass(frozen=True)
class QuarterSource:
    quarter: str
    path: Path
    sha256: str
    origin: str  # local_mirror | sec_cache


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_zip(path: Path) -> str:
    side = path.with_name(path.name + ".sha256")
    if not side.is_file():
        raise InsiderSourceError(f"missing sha256 sidecar: {path.name}")
    parts = side.read_text().split()
    expected = parts[0].lower() if parts else ""
    actual = _sha256(path)
    if actual != expected:
        raise InsiderSourceError(f"sha256 mismatch: {path.name}")
    return actual


def find_sources(
    dirs: Iterable[tuple[Path, str]], first: str = FIRST_QUARTER
) -> list[QuarterSource]:
    """Verified zips for quarters >= `first`, oldest first. Earlier dirs win on duplicates."""
    found: dict[str, QuarterSource] = {}
    fy = parse_quarter(first)
    for d, origin in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            m = _ZIP_RE.match(p.name)
            if not m or m.group(1) in found or parse_quarter(m.group(1)) < fy:
                continue
            found[m.group(1)] = QuarterSource(m.group(1), p, verify_zip(p), origin)
    return [found[q] for q in sorted(found, key=parse_quarter)]


# ---- fetching new quarters -------------------------------------------------------------------


class _Fetched(Protocol):
    status: int
    path: Path


class _Fetcher(Protocol):
    def get(self, url: str, *, refresh: bool = False) -> _Fetched: ...


def published_urls(page_html: str) -> dict[str, str]:
    """`{quarter: absolute zip URL}` for every data-set link on the SEC page."""
    return {q: "https://www.sec.gov" + href for href, q in _HREF_RE.findall(page_html)}


def fetch_missing(client: _Fetcher, latest_local: str, today: dt.date) -> list[str]:
    """Fetch ended quarters newer than `latest_local` that the SEC data-set page lists.

    The page is re-read (`refresh=True`, stored as a dated slice) only when some quarter newer
    than the local ones has ended; a quarter not listed there is unpublished and stops the loop.
    Returns the quarters fetched (stored verbatim by the client)."""
    cands = candidate_new_quarters(latest_local, today)
    if not cands:
        return []
    page = client.get(DATASET_PAGE, refresh=True)
    if page.status != 200:
        raise InsiderSourceError(f"SEC data-set page returned HTTP {page.status}")
    urls = published_urls(page.path.read_text(errors="replace"))
    got = []
    for q in cands:
        if q not in urls:
            log.info("insider data set %s not published yet", q)
            break
        res = client.get(urls[q])
        if res.status != 200:
            raise InsiderSourceError(f"{q}: HTTP {res.status} for a listed data set")
        got.append(q)
    return got


# ---- parsing ---------------------------------------------------------------------------------


def read_tsv(zf: zipfile.ZipFile, table: str) -> pl.DataFrame:
    """One TSV member as all-string columns (no quoting; empty string -> null)."""
    raw = zf.read(f"{table}.tsv")
    return pl.read_csv(
        io.BytesIO(raw),
        separator="\t",
        quote_char=None,
        infer_schema=False,
    )


def sec_date(col: str) -> pl.Expr:
    """`DD-MON-YYYY` (e.g. `31-JUL-2026`) -> Date; anything else -> null."""
    e = pl.col(col).str.strip_chars().str.to_titlecase()
    return e.str.strptime(pl.Date, "%d-%b-%Y", strict=False).alias(col)


def sec_bool(col: str) -> pl.Expr:
    """`1`/`true` -> True, `0`/`false` -> False, anything else (incl. empty) -> null."""
    e = pl.col(col).str.strip_chars().str.to_lowercase()
    return (
        pl.when(e.is_in(["1", "true"]))
        .then(True)
        .when(e.is_in(["0", "false"]))
        .then(False)
        .otherwise(None)
        .cast(pl.Boolean)
        .alias(col)
    )


def num(col: str) -> pl.Expr:
    return pl.col(col).str.strip_chars().cast(pl.Float64, strict=False).alias(col)


def cik(col: str) -> pl.Expr:
    return pl.col(col).str.strip_chars().cast(pl.Int64, strict=False).alias(col)


def owners_by_accession(ro: pl.DataFrame) -> pl.DataFrame:
    """REPORTINGOWNER -> one row per accession with owner CIK list and any-owner role flags.

    Roles come from the comma list `RPTOWNER_RELATIONSHIP` (Director, Officer, TenPercentOwner,
    Other); `officer_title` joins the distinct non-empty `RPTOWNER_TITLE`s with "; "."""
    roles = (
        pl.col("RPTOWNER_RELATIONSHIP")
        .fill_null("")
        .str.split(",")
        .list.eval(pl.element().str.strip_chars().str.to_lowercase())
    )
    title = pl.col("RPTOWNER_TITLE").str.strip_chars()
    return (
        ro.with_columns(
            cik("RPTOWNERCIK"),
            roles.list.contains("director").alias("_d"),
            roles.list.contains("officer").alias("_o"),
            roles.list.contains("tenpercentowner").alias("_t"),
            roles.list.contains("other").alias("_x"),
            pl.when(title == "").then(None).otherwise(title).alias("_title"),
        )
        .group_by("ACCESSION_NUMBER")
        .agg(
            pl.col("RPTOWNERCIK").drop_nulls().unique().sort().alias("owner_ciks"),
            pl.col("_d").any().alias("is_director"),
            pl.col("_o").any().alias("is_officer"),
            pl.col("_t").any().alias("is_ten_pct"),
            pl.col("_x").any().alias("is_other"),
            pl.col("_title").drop_nulls().unique().sort().str.join("; ").alias("officer_title"),
        )
        .with_columns(
            pl.col("owner_ciks").list.len().cast(pl.Int32).alias("n_owners"),
            pl.when(pl.col("officer_title") == "")
            .then(None)
            .otherwise(pl.col("officer_title"))
            .alias("officer_title"),
        )
    )


def _trans_lines(tr: pl.DataFrame, table: str) -> pl.DataFrame:
    sk = "NONDERIV_TRANS_SK" if table == "nonderiv" else "DERIV_TRANS_SK"
    fn_cols = [c for c in tr.columns if c.endswith("_FN")]
    has_fn = (
        pl.any_horizontal(
            [pl.col(c).is_not_null() & (pl.col(c).str.strip_chars() != "") for c in fn_cols]
        )
        if fn_cols
        else pl.lit(False)
    )

    def opt(c: str, e: Callable[[str], pl.Expr], dtype: type[pl.DataType]) -> pl.Expr:
        return e(c) if c in tr.columns else pl.lit(None, dtype=dtype).alias(c)

    out = tr.select(
        pl.col("ACCESSION_NUMBER").str.strip_chars().alias("accession"),
        pl.lit(table).alias("table"),
        pl.col(sk).str.strip_chars().cast(pl.Int64, strict=False).alias("line_sk"),
        pl.col("SECURITY_TITLE").alias("security_title"),
        sec_date("TRANS_DATE").alias("trans_date"),
        sec_date("DEEMED_EXECUTION_DATE").alias("deemed_execution_date"),
        pl.col("TRANS_FORM_TYPE").str.strip_chars().alias("trans_form_type"),
        pl.col("TRANS_CODE").str.strip_chars().alias("trans_code"),
        sec_bool("EQUITY_SWAP_INVOLVED").alias("equity_swap"),
        pl.col("TRANS_TIMELINESS").str.strip_chars().alias("trans_timeliness"),
        num("TRANS_SHARES").alias("shares"),
        num("TRANS_PRICEPERSHARE").alias("price"),
        pl.col("TRANS_ACQUIRED_DISP_CD").str.strip_chars().alias("acq_disp"),
        num("SHRS_OWND_FOLWNG_TRANS").alias("shares_owned_after"),
        pl.col("DIRECT_INDIRECT_OWNERSHIP").str.strip_chars().alias("direct_indirect"),
        opt("CONV_EXERCISE_PRICE", num, pl.Float64).alias("conv_exercise_price"),
        opt("UNDLYNG_SEC_SHARES", num, pl.Float64).alias("underlying_shares"),
        has_fn.alias("has_footnotes"),
    )
    return out.with_columns(
        pl.when(pl.col("price").is_not_null() & (pl.col("price") > 0))
        .then(pl.col("shares") * pl.col("price"))
        .otherwise(None)
        .alias("value")
    )


SCHEMA: dict[str, pl.DataType] = {
    "quarter": pl.String(),
    "accession": pl.String(),
    "table": pl.String(),
    "line_sk": pl.Int64(),
    "filing_date": pl.Date(),
    "period_of_report": pl.Date(),
    "document_type": pl.String(),
    "issuer_cik": pl.Int64(),
    "issuer_name": pl.String(),
    "issuer_ticker": pl.String(),
    "aff10b5one": pl.Boolean(),
    "owner_ciks": pl.List(pl.Int64()),
    "n_owners": pl.Int32(),
    "is_director": pl.Boolean(),
    "is_officer": pl.Boolean(),
    "is_ten_pct": pl.Boolean(),
    "is_other": pl.Boolean(),
    "officer_title": pl.String(),
    "security_title": pl.String(),
    "trans_date": pl.Date(),
    "deemed_execution_date": pl.Date(),
    "trans_form_type": pl.String(),
    "trans_code": pl.String(),
    "equity_swap": pl.Boolean(),
    "trans_timeliness": pl.String(),
    "shares": pl.Float64(),
    "price": pl.Float64(),
    "value": pl.Float64(),
    "acq_disp": pl.String(),
    "shares_owned_after": pl.Float64(),
    "direct_indirect": pl.String(),
    "conv_exercise_price": pl.Float64(),
    "underlying_shares": pl.Float64(),
    "has_footnotes": pl.Boolean(),
}


@dataclass
class QuarterStats:
    quarter: str
    lines: int = 0
    nonderiv: int = 0
    deriv: int = 0
    accessions: int = 0
    has_aff10b5one: bool = False
    lines_without_submission: int = 0
    accessions_without_owner: int = 0
    dup_accessions_dropped: int = 0
    dup_lines_dropped: int = 0
    bad_filing_date: int = 0
    bad_trans_date: int = 0
    price_null_or_nonpos: int = 0
    p_lines: int = 0
    s_lines: int = 0


def parse_quarter_zip(path: Path, quarter: str) -> tuple[pl.DataFrame, QuarterStats]:
    """Parse one quarterly zip into `insider_tx` rows (no cross-quarter dedup here)."""
    st = QuarterStats(quarter)
    with zipfile.ZipFile(path) as zf:
        sub = read_tsv(zf, "SUBMISSION")
        ro = read_tsv(zf, "REPORTINGOWNER")
        nd = _trans_lines(read_tsv(zf, "NONDERIV_TRANS"), "nonderiv")
        de = _trans_lines(read_tsv(zf, "DERIV_TRANS"), "deriv")
    st.has_aff10b5one = "AFF10B5ONE" in sub.columns
    subs = sub.select(
        pl.col("ACCESSION_NUMBER").str.strip_chars().alias("accession"),
        sec_date("FILING_DATE").alias("filing_date"),
        sec_date("PERIOD_OF_REPORT").alias("period_of_report"),
        pl.col("DOCUMENT_TYPE").str.strip_chars().alias("document_type"),
        cik("ISSUERCIK").alias("issuer_cik"),
        pl.col("ISSUERNAME").str.strip_chars().alias("issuer_name"),
        pl.col("ISSUERTRADINGSYMBOL").str.strip_chars().str.to_uppercase().alias("issuer_ticker"),
        (sec_bool("AFF10B5ONE") if st.has_aff10b5one else pl.lit(None, pl.Boolean)).alias(
            "aff10b5one"
        ),
    ).unique("accession", keep="first", maintain_order=True)
    own = (
        owners_by_accession(ro)
        .rename({"ACCESSION_NUMBER": "accession"})
        .with_columns(pl.col("accession").str.strip_chars())
    )
    lines = pl.concat([nd, de], how="vertical")
    joined = lines.join(subs, on="accession", how="inner").join(own, on="accession", how="left")
    st.lines_without_submission = lines.height - joined.height
    st.accessions_without_owner = joined.filter(pl.col("owner_ciks").is_null())[
        "accession"
    ].n_unique()
    df = joined.with_columns(pl.lit(quarter).alias("quarter")).select(
        [pl.col(c).cast(t) for c, t in SCHEMA.items()]
    )
    df = df.sort(["filing_date", "accession", "table", "line_sk"], nulls_last=True)
    _fill_stats(st, df, sub.height)
    return df, st


def _fill_stats(st: QuarterStats, df: pl.DataFrame, n_sub_raw: int) -> None:
    st.lines = df.height
    st.nonderiv = df.filter(pl.col("table") == "nonderiv").height
    st.deriv = st.lines - st.nonderiv
    st.accessions = df["accession"].n_unique()
    st.bad_filing_date = df["filing_date"].null_count()
    st.bad_trans_date = df["trans_date"].null_count()
    st.price_null_or_nonpos = df["value"].null_count()
    nd = df.filter(pl.col("table") == "nonderiv")
    st.p_lines = nd.filter((pl.col("trans_code") == "P") & (pl.col("acq_disp") == "A")).height
    st.s_lines = nd.filter((pl.col("trans_code") == "S") & (pl.col("acq_disp") == "D")).height


# ---- build -----------------------------------------------------------------------------------


def insider_tx_dir(paths: DataPaths) -> Path:
    return paths.parquet / "edgar" / "insider_tx"


@dataclass
class IngestResult:
    out_dir: Path
    quarters: list[QuarterStats] = field(default_factory=list)
    fetched: list[str] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)  # relpath (to parquet/) -> sha256

    @property
    def first_aff10b5one_quarter(self) -> str | None:
        qs = sorted((s.quarter for s in self.quarters if s.has_aff10b5one), key=parse_quarter)
        return qs[0] if qs else None


def _write_parquet(df: pl.DataFrame, path: Path, settings: Settings) -> str:
    target = settings.ensure_writable(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    df.write_parquet(part, compression="zstd", statistics=True)
    os.replace(part, target)
    return _sha256(target)


def build_insider_tx(
    settings: Settings,
    *,
    sources: list[QuarterSource] | None = None,
    client: _Fetcher | None = None,
    today: dt.date | None = None,
    first: str = FIRST_QUARTER,
) -> IngestResult:
    """Rebuild `parquet/edgar/insider_tx/YYYYqN.parquet` (one file per source quarter).

    Quarters are processed newest first so the latest file keeps a duplicated accession.
    With `client`, ended quarters newer than the newest local one are fetched first (404 =>
    not yet published, stop). Idempotent: output depends only on the source zips."""
    paths = DataPaths.from_settings(settings)

    def dirs() -> list[tuple[Path, str]]:
        cached = sorted((paths.sec_raw / "www.sec.gov/files").glob(f"*/data/{_SET_DIR}"))
        return [(settings.raw_root / MIRROR_SUBDIR, "local_mirror")] + [
            (d, "sec_cache") for d in cached
        ]

    res = IngestResult(insider_tx_dir(paths))
    if sources is None:
        sources = find_sources(dirs(), first)
        if client is not None and sources:
            res.fetched = fetch_missing(client, sources[-1].quarter, today or dt.date.today())
            if res.fetched:
                sources = find_sources(dirs(), first)
    if not sources:
        raise InsiderSourceError("no insider data set zips found")
    seen = pl.Series("accession", [], dtype=pl.String)
    keep_names: set[str] = set()
    for src in sorted(sources, key=lambda s: parse_quarter(s.quarter), reverse=True):
        df, st = parse_quarter_zip(src.path, src.quarter)
        dup = df["accession"].is_in(seen.implode())
        st.dup_lines_dropped = int(dup.sum())
        st.dup_accessions_dropped = df.filter(dup)["accession"].n_unique()
        df = df.filter(~dup)
        _fill_stats(st, df, 0)
        seen = pl.concat([seen, df["accession"].unique()])
        name = f"{src.quarter}.parquet"
        keep_names.add(name)
        sha = _write_parquet(df, res.out_dir / name, settings)
        res.files[(res.out_dir / name).relative_to(paths.parquet).as_posix()] = sha
        res.quarters.append(st)
        log.info(
            "insider %s: %d lines (%d P) dup_acc=%d",
            st.quarter,
            st.lines,
            st.p_lines,
            st.dup_accessions_dropped,
        )
        del df
    for stale in res.out_dir.glob("*.parquet"):
        if stale.name not in keep_names:
            settings.ensure_writable(stale).unlink()
    res.quarters.sort(key=lambda s: parse_quarter(s.quarter))
    return res


def year_summary(out_dir: Path) -> pl.DataFrame:
    """Rows, P-buy and S-sell lines per filing year (lazy scan of the built table)."""
    lf = pl.scan_parquet(out_dir / "*.parquet")
    nd = pl.col("table") == "nonderiv"
    return (
        lf.group_by(pl.col("filing_date").dt.year().alias("year"))
        .agg(
            pl.len().alias("rows"),
            nd.sum().alias("nonderiv"),
            (nd & (pl.col("trans_code") == "P")).sum().alias("p_lines"),
            (nd & (pl.col("trans_code") == "P") & (pl.col("acq_disp") == "A")).sum().alias("p_buy"),
            (nd & (pl.col("trans_code") == "S") & (pl.col("acq_disp") == "D"))
            .sum()
            .alias("s_sell"),
            pl.col("accession").n_unique().alias("accessions"),
            pl.col("aff10b5one").is_not_null().sum().alias("aff10b5one_set"),
        )
        .sort("year")
        .collect()
    )
