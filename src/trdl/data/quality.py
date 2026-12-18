"""Data quality report (spec §13; decisions D-019f, D-027..D-030, D-035, D-036,
D-038).

`build_report(settings)` reads the derived Parquet tables (`calendar`, `bars_raw`, reference,
identity) plus the raw day flat files for the vintage diff, and writes
`data/reports/quality/<stamp>/{quality.md, quality.json, *.csv}`.

Invariants:
* Read-only with respect to every input; writes only under `data_dir` (guarded by
  `Settings.ensure_writable`), never under `$TRDL_RAW_ROOT`.
* Prices are RAW (as traded). Jump ratios `q = close_t / close_prev` use raw closes of
  consecutive bars of one sid, so a missed split shows up as `q ≈ 1/k` (forward) or `k`
  (reverse).
* Memory: bars are streamed one calendar year at a time (plus a warm-up tail of the previous
  year so consecutive-bar statistics cross year boundaries).
* No strategy results, no secrets; file paths are relabelled (`data/…`, `$TRDL_RAW_ROOT/…`) so
  the markdown can be committed.
"""

from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings
from trdl.data.paths import DataPaths, atomic_write_bytes
from trdl.engine.bars import adjust, suspect_corporate_actions

log = logging.getLogger(__name__)

WARM_SESSIONS = 45  # previous-year tail prepended to each year chunk
WARM_FWD_SESSIONS = 15  # next-year head appended (for q_next / post-jump volume only)
VOL_AFTER_BARS = 10
SPLIT_KS = (1.5, 2.0, 3.0, 4.0, 5.0, 8.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 100.0)
SPLIT_TOL = 0.03  # q within 3 % of 1/k or k
NEAR_SPLIT_SESSIONS = 3
CANDIDATE_Q = 1.4  # only moves with q ≥ 1.4 or q ≤ 1/1.4 are classified
LARGE_Q = 3.0
SPLIT_OK = (0.67, 1.5)  # q·r inside this band ⇒ the recorded split shows up in prices
DIV_YIELD_FLAG = 0.25
DIV_MIN_FACTOR = 0.5
PRE_SPLIT_DAYS = 400
DELIST_SLACK = 5
ROWCOUNT_BAND = (0.5, 1.5)
TOP_N = 25
D028_LAST_REGULAR = dt.date(2026, 12, 4)  # last session before the overnight-session change
NY = "America/New_York"


# --------------------------------------------------------------------------- helpers


@dataclass
class Labeler:
    """Relabel absolute paths so outputs carry no home-directory paths."""

    settings: Settings

    def _prefixes(self) -> list[tuple[str, str]]:
        s = self.settings
        data = s.data_dir.resolve().as_posix()
        proj = s.project_root.resolve().as_posix() if s.project_root else None
        data_label = (
            Path(data).relative_to(proj).as_posix()
            if proj and Path(data).is_relative_to(proj)
            else "$TRDL_DATA_DIR"
        )
        return [
            (data + "/", data_label + "/"),
            (s.raw_root.resolve().as_posix() + "/", "$TRDL_RAW_ROOT/"),
        ]

    def path(self, p: str | Path) -> str:
        s = Path(p).as_posix()
        for pre, lab in self._prefixes():
            if s.startswith(pre):
                return lab + s[len(pre) :]
        return s if s.startswith("/") or s.startswith("$") else "$TRDL_RAW_ROOT/" + s

    def expr(self, col: str) -> pl.Expr:
        e = pl.col(col)
        out = pl.when(~e.str.starts_with("/")).then(pl.lit("$TRDL_RAW_ROOT/") + e).otherwise(e)
        for pre, lab in self._prefixes():
            out = out.str.replace(pre, lab, literal=True)
        return out.alias(col)


def _csv_bytes(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_csv(buf)
    return buf.getvalue()


def _session_index(sessions: list[dt.date]) -> pl.DataFrame:
    return pl.DataFrame({"session": sessions, "sidx": list(range(len(sessions)))}).with_columns(
        pl.col("session").cast(pl.Date), pl.col("sidx").cast(pl.Int32)
    )


def _sidx_of(dates: pl.Series, sessions: pl.Series) -> pl.Series:
    """Index of the first session ≥ date (len(sessions) if none)."""
    return sessions.search_sorted(dates, side="left").cast(pl.Int32)


def _split_match(q: pl.Expr) -> list[pl.Expr]:
    """Best common split ratio k for raw close ratio q: err = min |q·k − 1|, |q/k − 1|."""
    errs = []
    for k in SPLIT_KS:
        errs.append(
            pl.struct(
                pl.min_horizontal((q * k - 1).abs(), (q / k - 1).abs()).alias("err"),
                pl.lit(k).alias("k"),
            )
        )
    best = pl.concat_list(errs).list.sort().list.first()
    return [
        best.struct.field("k").alias("matched_k"),
        best.struct.field("err").alias("match_err"),
        pl.when(q < 1).then(pl.lit("forward")).otherwise(pl.lit("reverse")).alias("direction"),
    ]


# --------------------------------------------------------------------------- inputs


@dataclass
class Inputs:
    calendar: pl.DataFrame
    sessions: list[dt.date]
    securities: pl.DataFrame
    ticker_map: pl.DataFrame
    splits: pl.DataFrame  # reference (all, incl. unmapped) with sid column
    dividends: pl.DataFrame
    sid_merges: pl.DataFrame | None
    successors: pl.DataFrame | None
    years: list[int]

    @property
    def sess_series(self) -> pl.Series:
        return pl.Series("session", self.sessions, dtype=pl.Date)


def load_inputs(paths: DataPaths) -> Inputs:
    cal = pl.read_parquet(paths.calendar).sort("session")
    sessions = cal["session"].to_list()

    def opt(t: str) -> pl.DataFrame | None:
        p = paths.identity(t)
        return pl.read_parquet(p) if p.is_file() else None

    years = sorted(
        int(p.parent.name.split("=")[1]) for p in paths.bars_raw.glob("year=*/data.parquet")
    )
    return Inputs(
        calendar=cal,
        sessions=sessions,
        securities=pl.read_parquet(paths.identity("securities")),
        ticker_map=pl.read_parquet(paths.identity("ticker_map")).sort("start"),
        splits=pl.read_parquet(paths.identity("splits_sid")),
        dividends=pl.read_parquet(
            paths.identity("dividends_sid"),
            columns=[
                "dividend_id",
                "ticker",
                "ex_date",
                "cash_amount",
                "currency",
                "dividend_type",
                "sid",
                "map_note",
            ],
        ),
        sid_merges=opt("sid_merges"),
        successors=opt("successors"),
        years=years,
    )


# --------------------------------------------------------------------------- §1 sessions


def sessions_section(inp: Inputs) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    import exchange_calendars as xcals

    cal = inp.calendar
    first, last = inp.sessions[0], inp.sessions[-1]
    xnys = xcals.get_calendar("XNYS", start=first.isoformat(), end=last.isoformat())
    expected = {d.date() for d in xnys.sessions_in_range(first.isoformat(), last.isoformat())}
    have = set(inp.sessions)
    missing = sorted(expected - have)
    extra = sorted(have - expected)
    rc = cal.select("session", "n_rows", "src").with_columns(
        pl.col("n_rows").shift(1).rolling_median(20).alias("trailing_median_20")
    )
    rc = rc.with_columns((pl.col("n_rows") / pl.col("trailing_median_20")).alias("ratio"))
    out = rc.filter(
        (pl.col("ratio") < ROWCOUNT_BAND[0]) | (pl.col("ratio") > ROWCOUNT_BAND[1])
    ).drop("src")
    counts = {
        "first_session": first.isoformat(),
        "last_session": last.isoformat(),
        "n_sessions": len(inp.sessions),
        "xnys_sessions": len(expected),
        "missing_sessions": len(missing),
        "extra_sessions": len(extra),
        "rowcount_outliers": out.height,
        "missing_list": [d.isoformat() for d in missing],
        "extra_list": [d.isoformat() for d in extra],
    }
    frames = {
        "sessions_missing_extra": pl.DataFrame(
            {
                "session": missing + extra,
                "kind": ["missing_vs_xnys"] * len(missing) + ["extra_vs_xnys"] * len(extra),
            },
            schema={"session": pl.Date, "kind": pl.Utf8},
        ),
        "sessions_rowcount_outliers": out,
    }
    return counts, frames


# --------------------------------------------------------------------------- bar pass


def _year_frames(paths: DataPaths, inp: Inputs) -> Iterator[tuple[int, pl.DataFrame]]:
    """Each year's bars plus `_warm` rows (tail of the previous year, head of the next one),
    sorted by (session, ticker). Statistics are emitted only for non-warm rows."""
    sess = inp.sessions
    for y in inp.years:
        cur = pl.scan_parquet(paths.bars_raw_year(y)).with_columns(pl.lit(False).alias("_warm"))
        parts = [cur]
        prev = paths.bars_raw_year(y - 1)
        if prev.is_file():
            first_idx = next((i for i, d in enumerate(sess) if d.year == y), None)
            if first_idx is not None:
                ws = sess[max(0, first_idx - WARM_SESSIONS)]
                parts.insert(
                    0,
                    pl.scan_parquet(prev)
                    .filter(pl.col("session") >= ws)
                    .with_columns(pl.lit(True).alias("_warm")),
                )
        nxt = paths.bars_raw_year(y + 1)
        if nxt.is_file():
            last_idx = max((i for i, d in enumerate(sess) if d.year == y), default=None)
            if last_idx is not None and last_idx + 1 < len(sess):
                we = sess[min(len(sess) - 1, last_idx + WARM_FWD_SESSIONS)]
                parts.append(
                    pl.scan_parquet(nxt)
                    .filter(pl.col("session") <= we)
                    .with_columns(pl.lit(True).alias("_warm"))
                )
        yield y, pl.concat(parts).collect().sort(["session", "ticker"], maintain_order=True)


@dataclass
class BarPass:
    sanity: dict[str, int] = field(default_factory=dict)
    sanity_by_year: list[dict[str, Any]] = field(default_factory=list)
    bad_rows: list[pl.DataFrame] = field(default_factory=list)
    dup_rows: list[pl.DataFrame] = field(default_factory=list)
    ws_mismatch: list[pl.DataFrame] = field(default_factory=list)
    fractional_first: dt.date | None = None
    jumps: list[pl.DataFrame] = field(default_factory=list)
    split_checks: list[pl.DataFrame] = field(default_factory=list)
    div_prev: list[pl.DataFrame] = field(default_factory=list)
    per_sid: list[pl.DataFrame] = field(default_factory=list)
    split_mismatch: list[pl.DataFrame] = field(default_factory=list)  # D-043
    suspects: list[pl.DataFrame] = field(default_factory=list)  # D-044


def _map_sid(df: pl.DataFrame, tmap: pl.DataFrame) -> pl.DataFrame:
    m = df.join_asof(
        tmap.select("ticker", "start", "end", "sid"),
        left_on="session",
        right_on="start",
        by="ticker",
        strategy="backward",
        check_sortedness=False,
    )
    return m.with_columns(
        pl.when(pl.col("session") <= pl.col("end")).then(pl.col("sid")).alias("sid")
    ).drop("start", "end")


def bar_pass(paths: DataPaths, inp: Inputs, lab: Labeler) -> BarPass:
    bp = BarPass()
    sidx = _session_index(inp.sessions)
    sess = inp.sess_series
    sp = inp.splits.filter(pl.col("sid").is_not_null()).select(
        "sid", "execution_date", "ratio", "adjustment_type"
    )
    dv = inp.dividends.filter(pl.col("sid").is_not_null()).select(
        "dividend_id", "sid", "ex_date", "cash_amount", "currency"
    )
    sp_engine = sp.select("sid", "execution_date", "ratio")
    no_divs = pl.DataFrame(schema={"sid": pl.Utf8, "ex_date": pl.Date, "cash_amount": pl.Float64})
    for y, raw in _year_frames(paths, inp):
        log.info("quality: bars %d (%d rows)", y, raw.height)
        cur = raw.filter(~pl.col("_warm"))
        px = [pl.col(c) for c in ("open", "high", "low", "close")]
        flags = {
            "non_positive_price": pl.any_horizontal([(c <= 0) | c.is_null() for c in px]),
            "high_lt_low": pl.col("high") < pl.col("low"),
            "open_outside_range": (pl.col("open") > pl.col("high"))
            | (pl.col("open") < pl.col("low")),
            "close_outside_range": (pl.col("close") > pl.col("high"))
            | (pl.col("close") < pl.col("low")),
            "zero_volume": (pl.col("volume") <= 0) | pl.col("volume").is_null(),
        }
        f = cur.with_columns(**{k: v.fill_null(False) for k, v in flags.items()}).with_columns(
            pl.struct("session", "ticker").is_duplicated().alias("duplicate")
        )
        row = {"year": y, "rows": cur.height}
        for k in [*flags, "duplicate"]:
            row[k] = int(f[k].sum())
        bp.sanity_by_year.append(row)
        bad = f.filter(pl.any_horizontal([pl.col(k) for k in flags if k != "zero_volume"]))
        if bad.height:
            bp.bad_rows.append(
                bad.select(
                    "session",
                    "ticker",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    *[k for k in flags if k != "zero_volume"],
                    lab.expr("src"),
                )
            )
        dup = f.filter(pl.col("duplicate"))
        if dup.height:
            bp.dup_rows.append(
                dup.select(
                    "session", "ticker", "open", "high", "low", "close", "volume", lab.expr("src")
                )
            )
        if bp.fractional_first is None:
            fr = cur.filter(pl.col("volume") != pl.col("volume").floor())
            if fr.height:
                bp.fractional_first = fr["session"].min()  # type: ignore[assignment]
        ws_date = (
            pl.from_epoch("window_start_ns", time_unit="ns")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone(NY)
        )
        wm = (
            cur.filter(pl.col("window_start_ns").is_not_null())
            .with_columns(ws_date.alias("_ws"))
            .filter(pl.col("_ws").dt.date() != pl.col("session"))
        )
        if wm.height:
            bp.ws_mismatch.append(
                wm.group_by("session").agg(
                    pl.len().alias("rows_mismatch"),
                    pl.col("_ws")
                    .dt.strftime("%Y-%m-%d %H:%M %Z")
                    .mode()
                    .first()
                    .alias("typical_window_start_ny"),
                )
            )

        # ---- clean, sid-mapped, one row per (sid, session)
        good = ~pl.any_horizontal([pl.col(k) for k in ("non_positive_price", "high_lt_low")])
        m = raw.with_columns(
            **{k: flags[k].fill_null(False) for k in ("non_positive_price", "high_lt_low")}
        ).filter(good)
        m = _map_sid(m, inp.ticker_map).filter(pl.col("sid").is_not_null())
        m = m.join(sidx, on="session", how="left").unique(
            ["sid", "session"], keep="first", maintain_order=True
        )
        m = m.sort(["sid", "session"]).with_columns(
            (pl.col("close") * pl.col("volume")).alias("dv")
        )
        by = "sid"
        m = m.with_columns(
            pl.col("session").shift(1).over(by).alias("prev_session"),
            pl.col("close").shift(1).over(by).alias("prev_close"),
            pl.col("ticker").shift(1).over(by).alias("prev_ticker"),
            pl.col("src").shift(1).over(by).alias("prev_src"),
            (pl.col("sidx") - pl.col("sidx").shift(1).over(by)).alias("gap_sessions"),
            pl.col("close").shift(-1).over(by).alias("next_close"),
            pl.col("dv").shift(1).rolling_median(20, min_samples=5).over(by).alias("mdv20_prev"),
            pl.col("volume")
            .shift(1)
            .rolling_median(20, min_samples=5)
            .over(by)
            .alias("mvol20_prev"),
            pl.col("volume")
            .shift(-1)
            .reverse()
            .rolling_median(VOL_AFTER_BARS, min_samples=3)
            .reverse()
            .over(by)
            .alias("mvol_after"),
        ).with_columns((pl.col("close") / pl.col("prev_close")).alias("q"))

        mc = m.filter(~pl.col("_warm"))
        bp.per_sid.append(
            mc.group_by("sid").agg(
                pl.len().alias("rows"),
                pl.col("dv").sum().alias("dollar_volume"),
                pl.col("ticker").last().alias("ticker_last"),
            )
        )
        cand = mc.filter(
            pl.col("q").is_not_null()
            & ((pl.col("q") >= CANDIDATE_Q) | (pl.col("q") <= 1 / CANDIDATE_Q))
        )
        bp.jumps.append(
            cand.select(
                "sid",
                "ticker",
                "prev_ticker",
                "prev_session",
                "session",
                "sidx",
                "gap_sessions",
                "prev_close",
                "open",
                "close",
                "q",
                (pl.col("next_close") / pl.col("close")).alias("q_next"),
                (pl.col("mvol_after") / pl.col("mvol20_prev")).alias("vol_ratio"),
                "volume",
                "mdv20_prev",
                lab.expr("prev_src"),
                lab.expr("src"),
            )
        )

        # ---- D-043 / D-044 exactly as the engine sees them (bars ≤ year end only)
        lo, hi = mc["session"].min(), mc["session"].max()
        if lo is not None:
            pit = m.filter(pl.col("session") <= hi).select(
                "sid", "session", "open", "high", "low", "close", "volume"
            )
            adj = adjust(pit, sp_engine, no_divs)
            ctx = m.select("sid", "session", "ticker", "prev_close", "close", "mdv20_prev")
            bp.split_mismatch.append(
                adj.flags.filter(
                    (pl.col("reason") == "split_price_mismatch") & pl.col("date").is_between(lo, hi)
                )
                .select(
                    "sid",
                    pl.col("date").alias("session"),
                    pl.col("value").alias("ratio"),
                    pl.col("factor").alias("q_times_r"),
                )  # fmt: skip
                .join(ctx, on=["sid", "session"], how="left")
            )
            sus = suspect_corporate_actions(adj.bars, inp.sessions).filter(
                pl.col("session").is_between(lo, hi)
            )
            bp.suspects.append(sus.join(ctx, on=["sid", "session"], how="left"))
            del pit, adj

        # ---- recorded splits: does the price jump show up? (first bar on/after E)
        if lo is not None:
            sy = sp.filter(pl.col("execution_date").is_between(lo, hi)).sort("execution_date")
            if sy.height:
                chk = sy.join_asof(
                    m.select(
                        "sid",
                        "session",
                        "sidx",
                        "q",
                        "prev_close",
                        "close",
                        "ticker",
                        "mdv20_prev",
                        lab.expr("src"),
                    ).sort("session"),
                    left_on="execution_date",
                    right_on="session",
                    by="sid",
                    strategy="forward",
                    check_sortedness=False,
                )
                chk = chk.with_columns(
                    _sidx_of(chk["execution_date"], sess).alias("sidx_e")
                ).with_columns(
                    pl.when((pl.col("sidx") - pl.col("sidx_e")) <= NEAR_SPLIT_SESSIONS)
                    .then(pl.col("q"))
                    .alias("q")
                )
                bp.split_checks.append(chk.drop("sidx_e"))
            dy = dv.filter(pl.col("ex_date").is_between(lo, hi)).sort("ex_date")
            if dy.height:
                bp.div_prev.append(
                    dy.join_asof(
                        m.select(
                            "sid", pl.col("session").alias("p"), pl.col("close").alias("cp")
                        ).sort("p"),
                        left_on="ex_date",
                        right_on="p",
                        by="sid",
                        strategy="backward",
                        allow_exact_matches=False,
                        check_sortedness=False,
                    )
                )
        del raw, m, mc, f
    return bp


# --------------------------------------------------------------------------- §3 jumps


def classify_jumps(jumps: pl.DataFrame, inp: Inputs) -> tuple[pl.DataFrame, dict[str, int]]:
    """Add `matched_k`, `near_split_sid`, `near_split_ticker`, `reverts`, `category`."""
    sess = inp.sess_series
    sp = inp.splits.select("sid", "ticker", "execution_date").with_columns(
        _sidx_of(inp.splits["execution_date"], sess).alias("sidx_e")
    )
    j = jumps.with_row_index("_id").with_columns(*_split_match(pl.col("q")))

    def near(key: str, left_key: str) -> pl.Series:
        s = sp.filter(pl.col(key).is_not_null()).select(pl.col(key).alias(left_key), "sidx_e")
        hit = (
            j.select("_id", left_key, "sidx")
            .join(s, on=left_key, how="inner")
            .filter((pl.col("sidx") - pl.col("sidx_e")).abs() <= NEAR_SPLIT_SESSIONS)
        )
        return j["_id"].is_in(hit["_id"].unique().implode())

    j = j.with_columns(
        near("sid", "sid").alias("near_split_sid"),
        (near("ticker", "ticker") | near("ticker", "prev_ticker")).alias("near_split_ticker"),
        ((pl.col("q") * pl.col("q_next")).is_between(0.8, 1.25)).fill_null(False).alias("reverts"),
    )
    matched = pl.col("match_err") <= SPLIT_TOL
    large = (pl.col("q") > LARGE_Q) | (pl.col("q") < 1 / LARGE_Q)
    j = j.with_columns(
        pl.when(pl.col("near_split_sid"))
        .then(pl.lit("explained_by_split"))
        .when(pl.col("near_split_ticker"))
        .then(pl.lit("unmapped_split_nearby"))
        .when(matched)
        .then(pl.lit("probable_missed_split"))
        .when(large)
        .then(pl.lit("large_unexplained_move"))
        .otherwise(pl.lit("moderate_move"))
        .alias("category")
    )
    # High-confidence missed split: k ≥ 2, the OPEN already gapped by the same ratio, the level
    # holds on the next bar, and share volume shifted the way a split would move it
    # (forward ×k, reverse ×1/k; accepted within a factor 3).
    k = pl.col("matched_k")
    qo = pl.col("open") / pl.col("prev_close")
    fwd = pl.col("direction") == "forward"
    open_err = pl.when(fwd).then((qo * k - 1).abs()).otherwise((qo / k - 1).abs())
    vr = pl.col("vol_ratio")
    vol_ok = (
        pl.when(fwd).then(vr.is_between(k / 3, 3 * k)).otherwise(vr.is_between(1 / (3 * k), 3 / k))
    )
    j = j.with_columns(
        ((k >= 2) & (open_err <= SPLIT_TOL) & ~pl.col("reverts") & vol_ok.fill_null(True)).alias(
            "high_confidence"
        )
    ).drop("_id", "sidx")
    j = j.sort(["mdv20_prev", "session", "sid"], descending=[True, False, False], nulls_last=True)
    counts = {
        str(r["category"]): int(r["len"])
        for r in j.group_by("category").len().iter_rows(named=True)
    }
    pm = j.filter(pl.col("category") == "probable_missed_split")
    counts["probable_missed_split_persistent"] = int((~pm["reverts"]).sum())
    hc = pm.filter(pl.col("high_confidence"))
    counts["probable_missed_split_high_confidence"] = hc.height
    counts["probable_missed_split_high_confidence_mdv_ge_1m"] = int((hc["mdv20_prev"] >= 1e6).sum())
    counts["probable_missed_split_mdv_ge_1m"] = int((pm["mdv20_prev"] >= 1e6).sum())
    lu = j.filter(pl.col("category") == "large_unexplained_move")
    counts["large_unexplained_move_mdv_ge_1m"] = int((lu["mdv20_prev"] >= 1e6).sum())
    return j, counts


# --------------------------------------------------------------------------- §4 corp actions


def corporate_actions_section(
    inp: Inputs, bp: BarPass
) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    first, last = inp.sessions[0], inp.sessions[-1]
    sp, dv = inp.splits, inp.dividends
    in_range_sp = pl.col("execution_date").is_between(first, last)
    in_range_dv = pl.col("ex_date").is_between(first, last)
    bar_tickers = inp.ticker_map["ticker"].unique().implode()
    c: dict[str, Any] = {}
    c["splits_rows"] = sp.height
    c["splits_by_type"] = {
        f"{r['adjustment_type']}": int(r["len"])
        for r in sp.group_by("adjustment_type").len().sort("adjustment_type").iter_rows(named=True)
    }
    mapped_sp = sp.filter(pl.col("sid").is_not_null() & (pl.col("execution_date") <= last))
    c["splits_applied_by_type"] = {
        f"{r['adjustment_type']}": int(r["len"])
        for r in mapped_sp.group_by("adjustment_type")
        .len()
        .sort("adjustment_type")
        .iter_rows(named=True)
    }
    c["splits_unmapped"] = int(sp["sid"].is_null().sum())
    c["splits_unmapped_in_range"] = int(sp.filter(pl.col("sid").is_null() & in_range_sp).height)
    unm_sp_bars = sp.filter(
        pl.col("sid").is_null() & in_range_sp & pl.col("ticker").is_in(bar_tickers)
    )
    c["splits_unmapped_in_range_ticker_has_bars"] = unm_sp_bars.height
    c["splits_future_dated"] = int((sp["execution_date"] > last).sum())
    c["splits_before_data"] = int((sp["execution_date"] < first).sum())
    dup_sp = sp.filter(pl.len().over("ticker", "execution_date") > 1)
    c["splits_dup_ticker_date"] = dup_sp.height

    c["dividends_rows"] = dv.height
    c["dividends_unmapped"] = int(dv["sid"].is_null().sum())
    c["dividends_unmapped_in_range"] = int(dv.filter(pl.col("sid").is_null() & in_range_dv).height)
    c["dividends_unmapped_in_range_ticker_has_bars"] = int(
        dv.filter(
            pl.col("sid").is_null() & in_range_dv & pl.col("ticker").is_in(bar_tickers)
        ).height
    )
    usd = pl.col("currency").str.to_uppercase() == "USD"
    nonusd = dv.filter(~usd.fill_null(False))
    c["dividends_non_usd"] = nonusd.height
    c["dividends_non_usd_mapped_not_applied"] = int(nonusd["sid"].is_not_null().sum())
    c["dividends_non_usd_by_currency_top"] = {
        str(r["currency"]): int(r["len"])
        for r in nonusd.group_by("currency")
        .len()
        .sort("len", descending=True)
        .head(8)
        .iter_rows(named=True)
    }
    c["dividends_future_dated"] = int((dv["ex_date"] > last).sum())
    dup_dv = dv.filter(pl.len().over("ticker", "ex_date") > 1)
    c["dividends_dup_ticker_date"] = dup_dv.height

    # yield vs previous close in the ex-date basis (USD, mapped)
    frames: dict[str, pl.DataFrame] = {}
    if bp.div_prev:
        d = pl.concat(bp.div_prev).filter(usd.fill_null(False))
        spm = sp.filter(pl.col("sid").is_not_null()).select("sid", "execution_date", "ratio")
        between = (
            d.select("dividend_id", "sid", "p", "ex_date")
            .join(spm, on="sid")
            .filter(
                (pl.col("execution_date") > pl.col("p"))
                & (pl.col("execution_date") <= pl.col("ex_date"))
            )
            .group_by("dividend_id")
            .agg(pl.col("ratio").product().alias("r_between"))
        )
        d = d.join(between, on="dividend_id", how="left").with_columns(
            pl.col("r_between").fill_null(1.0)
        )
        d = d.with_columns(
            (pl.col("cash_amount") / (pl.col("cp") / pl.col("r_between"))).alias("yield_prev_close")
        ).with_columns((1 - pl.col("yield_prev_close")).alias("f"))
        c["dividends_usd_mapped_in_bars"] = d.height
        c["dividends_no_prev_bar"] = int(d["p"].is_null().sum())
        hi_y = d.filter(pl.col("yield_prev_close") > DIV_YIELD_FLAG)
        c["dividends_yield_gt_25pct"] = hi_y.height
        lowf = d.filter(pl.col("f") <= DIV_MIN_FACTOR)
        c["dividends_factor_le_0_5_not_applied"] = lowf.height
        frames["dividends_high_yield"] = hi_y.sort("yield_prev_close", descending=True)
    # same-day split + dividend
    same = (
        sp.filter(pl.col("sid").is_not_null())
        .select("sid", pl.col("execution_date").alias("date"), "ratio")
        .join(
            dv.filter(pl.col("sid").is_not_null()).select(
                "sid", pl.col("ex_date").alias("date"), "cash_amount", "currency"
            ),
            on=["sid", "date"],
        )
    )
    c["same_day_split_dividend"] = same.height
    # suspect_pre_split_adjusted
    reg = (
        dv.filter(pl.col("sid").is_not_null() & usd.fill_null(False))
        .filter(pl.col("dividend_type").is_in(["CD", "recurring"]))
        .sort(["sid", "ex_date"])
        .with_columns(pl.col("cash_amount").shift(1).over("sid").alias("prev_regular"))
        .filter(pl.col("cash_amount") < 0.5 * pl.col("prev_regular"))
    )
    sus = (
        reg.join(
            sp.filter(pl.col("sid").is_not_null() & (pl.col("ratio") >= 1.5)).select(
                "sid", "execution_date", "ratio"
            ),
            on="sid",
        )
        .filter(
            (pl.col("execution_date") > pl.col("ex_date"))
            & (pl.col("execution_date") <= pl.col("ex_date") + pl.duration(days=PRE_SPLIT_DAYS))
        )
        .unique("dividend_id", keep="first")
    )
    c["suspect_pre_split_adjusted"] = sus.height
    frames.update(
        {
            "splits_unmapped_ticker_has_bars": unm_sp_bars.drop("src_file", "src_sha256"),
            "splits_dup_ticker_date": dup_sp.drop("src_file", "src_sha256"),
            "dividends_non_usd": nonusd,
            "same_day_split_dividend": same,
            "dividends_suspect_pre_split_adjusted": sus,
        }
    )
    return c, frames


# --------------------------------------------------------------------------- §5-7, D-038


def identity_sections(
    inp: Inputs, bp: BarPass, paths: DataPaths, settings: Settings
) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    sec, tm = inp.securities, inp.ticker_map
    last = inp.sessions[-1]
    c: dict[str, Any] = {}
    f: dict[str, pl.DataFrame] = {}
    # §5 ticker reuse
    multi = tm.filter(pl.col("sid").n_unique().over("ticker") >= 2).sort(["ticker", "start"])
    c["tickers"] = tm["ticker"].n_unique()
    c["tickers_reused"] = multi["ticker"].n_unique()
    c["ticker_map_intervals_boundary_uncertain"] = int(tm["boundary_uncertain"].sum())
    f["ticker_reuse"] = multi
    # §7 identity
    c["sids"] = sec.height
    c["sids_by_kind"] = {
        str(r["sid_kind"]): int(r["len"])
        for r in sec.group_by("sid_kind").len().sort("sid_kind").iter_rows(named=True)
    }
    c["identity_uncertain"] = int(sec["identity_uncertain"].sum())
    c["uncertainty_reasons"] = {
        str(r["uncertainty"]): int(r["len"])
        for r in sec.select(pl.col("uncertainty").explode())
        .drop_nulls()
        .group_by("uncertainty")
        .len()
        .sort("uncertainty")
        .iter_rows(named=True)
    }
    per_sid = (
        pl.concat(bp.per_sid)
        .group_by("sid")
        .agg(pl.col("rows").sum(), pl.col("dollar_volume").sum(), pl.col("ticker_last").last())
    )
    s2 = sec.join(per_sid, on="sid", how="left").with_columns(
        pl.col("rows").fill_null(0), pl.col("dollar_volume").fill_null(0.0)
    )
    tot_rows, tot_dv = s2["rows"].sum(), s2["dollar_volume"].sum()
    by_kind = s2.group_by("sid_kind").agg(
        pl.col("rows").sum(), pl.col("dollar_volume").sum(), pl.len().alias("sids")
    )
    c["bar_share_by_kind"] = {
        str(r["sid_kind"]): {
            "sids": int(r["sids"]),
            "bar_rows_pct": round(100 * r["rows"] / max(tot_rows, 1), 3),
            "dollar_volume_pct": round(100 * r["dollar_volume"] / max(tot_dv, 1), 3),
        }
        for r in by_kind.sort("sid_kind").iter_rows(named=True)
    }
    unc = s2.filter(pl.col("identity_uncertain"))
    c["uncertain_bar_rows_pct"] = round(100 * unc["rows"].sum() / max(tot_rows, 1), 3)
    c["uncertain_dollar_volume_pct"] = round(100 * unc["dollar_volume"].sum() / max(tot_dv, 1), 3)
    f["identity_uncertain_by_dollar_volume"] = (
        unc.sort("dollar_volume", descending=True)
        .with_columns(pl.col("uncertainty").list.join(";"))
        .select(
            "sid",
            "sid_kind",
            "first_ticker",
            "last_ticker",
            "name",
            "type",
            "first_bar",
            "last_bar",
            "rows",
            "dollar_volume",
            "uncertainty",
        )
    )
    # CIK-only renames (D-019f) + D-032 successor links
    if inp.successors is not None:
        su = inp.successors
        kinds = sec.select("sid", "sid_kind")
        su2 = su.join(kinds, on="sid").join(
            kinds.rename({"sid": "successor_sid", "sid_kind": "successor_kind"}), on="successor_sid"
        )
        cik_only = su2.filter((pl.col("sid_kind") == "cik") & (pl.col("successor_kind") == "cik"))
        c["rename_links"] = su.height
        c["rename_links_by_basis"] = {
            str(r["basis"]): int(r["len"]) for r in su.group_by("basis").len().iter_rows(named=True)
        }
        c["rename_links_ambiguous"] = int(su["ambiguous"].sum())
        c["cik_only_renames"] = cik_only.height
        c["cik_only_renames_unambiguous"] = int((~cik_only["ambiguous"]).sum())
        f["rename_links"] = su2
    # D-038 sid merges
    if inp.sid_merges is not None:
        c["sid_merges"] = inp.sid_merges.height
        c["sid_merges_boundary_uncertain"] = int(inp.sid_merges["boundary_uncertain"].sum())
        f["sid_merges"] = inp.sid_merges
    # §6 delisted coverage / survivorship
    end_idx = len(inp.sessions) - 1
    cutoff = inp.sessions[max(0, end_idx - DELIST_SLACK)]
    gone = s2.filter(pl.col("last_bar") < cutoff)
    c["data_end"] = last.isoformat()
    c["delisted_cutoff_last_bar_before"] = cutoff.isoformat()
    c["sids_stopped_printing"] = gone.height
    c["sids_stopped_with_delisted_date"] = int(gone["delisted_date"].is_not_null().sum())
    c["sids_stopped_without_delisted_date"] = int(gone["delisted_date"].is_null().sum())
    c["sids_stopped_type_cs"] = int((gone["type"] == "CS").sum())
    c["sids_stopped_with_rename_successor"] = (
        int(gone["sid"].is_in(inp.successors["sid"].implode()).sum())
        if inp.successors is not None
        else 0
    )
    c["sids_stopped_bar_rows_pct"] = round(100 * gone["rows"].sum() / max(tot_rows, 1), 3)
    c["sids_stopped_by_last_bar_year"] = {
        str(r["y"]): int(r["len"])
        for r in gone.group_by(pl.col("last_bar").dt.year().alias("y"))
        .len()
        .sort("y")
        .iter_rows(named=True)
    }
    dc = paths.delisting_classifications
    n_cls = pl.read_csv(dc).height if dc.is_file() else 0
    c["delisting_classifications_rows"] = n_cls
    f["delisted_sids"] = gone.with_columns(pl.col("uncertainty").list.join(";")).select(
        "sid",
        "sid_kind",
        "last_ticker",
        "name",
        "type",
        "first_bar",
        "last_bar",
        "delisted_date",
        "rows",
        "dollar_volume",
        "identity_uncertain",
        "uncertainty",
    )
    snap_p = paths.reference("ticker_snapshots")
    snaps = pl.scan_parquet(snap_p)
    first = inp.sessions[0]
    ref_del = (
        snaps.filter(pl.col("delisted_date").is_between(first, last))
        .select("ticker", "type", "delisted_date")
        .unique(["ticker", "delisted_date"])
        .collect()
    )
    nobars = ref_del.filter(~pl.col("ticker").is_in(tm["ticker"].unique().implode()))
    c["reference_delisted_tickers_in_range"] = ref_del["ticker"].n_unique()
    c["reference_delisted_tickers_no_bars"] = nobars["ticker"].n_unique()
    c["reference_delisted_no_bars_by_type"] = {
        str(r["type"]): int(r["len"])
        for r in nobars.group_by("type")
        .len()
        .sort("len", descending=True)
        .head(8)
        .iter_rows(named=True)
    }
    f["reference_delisted_no_bars"] = nobars.sort("delisted_date")
    months_have = set(
        snaps.filter(pl.col("listing_kind") == "dated")
        .select(pl.col("snapshot_date").dt.strftime("%Y-%m"))
        .unique()
        .collect()["snapshot_date"]
        .to_list()
    )
    all_months = sorted({d.strftime("%Y-%m") for d in inp.sessions})
    c["months_without_snapshot"] = [m for m in all_months if m not in months_have]
    rep_p = paths.parquet / "reference" / "reference_ingest_report.json"
    if rep_p.is_file():
        c["incomplete_snapshot_chains"] = len(
            json.loads(rep_p.read_text()).get("incomplete_chains", [])
        )
    return c, f


# --------------------------------------------------------------------------- D-027/D-035 vintage


def _read_flat(path: Path) -> pl.DataFrame:
    with gzip.open(path, "rb") as gz:
        data = gz.read()
    return pl.read_csv(
        data,
        schema_overrides={
            "ticker": pl.Utf8,
            "volume": pl.Float64,
            "open": pl.Float64,
            "close": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
        },
        null_values=[""],
    ).unique("ticker", keep="first", maintain_order=True)


def vintage_section(
    paths: DataPaths, settings: Settings, inp: Inputs, lab: Labeler, max_sessions: int | None = None
) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """Current vintage (kept, `data/flatfiles`) vs backup raw archive for every date both
    have with differing bytes (D-027/D-035), plus the archive-only sessions (D-030)."""
    cp = paths.state / "bars_source_conflicts.json"
    conflicts = json.loads(cp.read_text()) if cp.is_file() else []
    if max_sessions is not None:
        conflicts = conflicts[:max_sessions]
    flat = paths.flatfiles.resolve().as_posix()
    arch = inp.calendar.filter(~pl.col("src").str.starts_with(flat)).select(
        "session", "n_rows", lab.expr("src")
    )
    rows, changed_samples = [], []
    cols = ("open", "high", "low", "close", "volume")
    for i, cf in enumerate(conflicts):
        if i % 250 == 0:
            log.info("quality: vintage diff %d/%d", i, len(conflicts))

        def resolve(s: str) -> Path:
            return Path(s) if s.startswith("/") else settings.raw_root / s

        new, old = _read_flat(resolve(cf["kept"])), _read_flat(resolve(cf["rejected"]))
        j = new.select("ticker", *cols).join(
            old.select("ticker", *cols), on="ticker", how="full", suffix="_old", coalesce=True
        )
        both = j.filter(pl.col("close").is_not_null() & pl.col("close_old").is_not_null())
        px_chg = pl.any_horizontal(
            [
                (pl.col(c) - pl.col(f"{c}_old")).abs() > 1e-9 * pl.col(f"{c}_old").abs().clip(1.0)
                for c in cols[:4]
            ]
        )
        vol_chg = (pl.col("volume") - pl.col("volume_old")).abs() > 1e-6 * pl.col(
            "volume_old"
        ).abs().clip(1.0)
        both = both.with_columns(px_chg.alias("px"), vol_chg.alias("vol"))
        mat = both.filter(
            ((pl.col("close") / pl.col("close_old") - 1).abs() > 0.01)
            | ((pl.col("volume") / pl.col("volume_old").clip(1.0) - 1).abs() > 0.5)
        )
        if mat.height:
            changed_samples.append(
                mat.drop("px", "vol").with_columns(
                    pl.lit(cf["session"]).str.to_date().alias("session")
                )
            )
        rows.append(
            {
                "session": dt.date.fromisoformat(cf["session"]),
                "rows_current": new.height,
                "rows_backup": old.height,
                "only_current": int(j.filter(pl.col("close_old").is_null()).height),
                "only_backup": int(j.filter(pl.col("close").is_null()).height),
                "only_backup_zero_volume": int(
                    j.filter(pl.col("close").is_null() & (pl.col("volume_old") <= 0)).height
                ),
                "volume_changed_gt_1pct": int(
                    both.filter(
                        (pl.col("volume") / pl.col("volume_old").clip(1.0) - 1).abs() > 0.01
                    ).height
                ),
                "both": both.height,
                "changed_ohlcv": int((both["px"] | both["vol"]).sum()),
                "changed_price": int(both["px"].sum()),
                "changed_volume_only": int((both["vol"] & ~both["px"]).sum()),
                "material_changes": mat.height,
            }
        )
    per = pl.DataFrame(rows) if rows else pl.DataFrame()
    c: dict[str, Any] = {
        "dates_compared": len(conflicts),
        "archive_only_sessions": arch.height,
        "archive_only_list": [d.isoformat() for d in arch["session"].to_list()],
    }
    if per.height:
        for k in (
            "rows_current",
            "rows_backup",
            "only_current",
            "only_backup",
            "only_backup_zero_volume",
            "volume_changed_gt_1pct",
            "both",
            "changed_ohlcv",
            "changed_price",
            "changed_volume_only",
            "material_changes",
        ):
            c[k] = int(per[k].sum())
        c["first_date"] = per["session"].min().isoformat()  # type: ignore[union-attr]
        c["last_date"] = per["session"].max().isoformat()  # type: ignore[union-attr]
        c["dates_with_row_count_change"] = int((per["rows_current"] != per["rows_backup"]).sum())
    frames = {"vintage_diff_by_date": per, "vintage_archive_only_sessions": arch}
    if changed_samples:
        s = pl.concat(changed_samples, how="diagonal_relaxed").with_columns(
            (pl.col("close_old") * pl.col("volume_old")).alias("dollar_volume_old"),
            (pl.col("close") / pl.col("close_old") - 1).alias("close_rel_change"),
        )
        frames["vintage_material_changes"] = s.sort(
            "dollar_volume_old", descending=True, nulls_last=True
        )
    return c, frames


# --------------------------------------------------------------------------- orchestration


@dataclass
class QualityResult:
    out_dir: Path
    counts: dict[str, Any]
    headline: dict[str, Any]


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, dt.date):
        return obj.isoformat()
    return obj


def build_report(
    settings: Settings,
    now: dt.datetime | None = None,
    *,
    vintage: bool = True,
    vintage_max_sessions: int | None = None,
    docs_out: Path | None = None,
) -> QualityResult:
    """Compute every section, write `quality.md`, `quality.json`, CSVs into a timestamped dir
    under `data/reports/quality/`, optionally copy the markdown to `docs_out`."""
    from trdl.data.quality_md import render_markdown

    paths = DataPaths.from_settings(settings)
    lab = Labeler(settings)
    now = now or dt.datetime.now(dt.UTC)
    out = paths.quality_report_dir(now)
    inp = load_inputs(paths)
    counts: dict[str, Any] = {}
    frames: dict[str, pl.DataFrame] = {}

    c, f = sessions_section(inp)
    counts["sessions"], frames = c, {**frames, **f}
    bp = bar_pass(paths, inp, lab)
    tot: dict[str, int] = {}
    for r in bp.sanity_by_year:
        for k, v in r.items():
            if k != "year":
                tot[k] = tot.get(k, 0) + int(v)
    ws = pl.concat(bp.ws_mismatch).sort("session") if bp.ws_mismatch else pl.DataFrame()
    counts["sessions"]["window_start_date_mismatch_sessions"] = ws.height
    counts["sessions"]["window_start_date_mismatch_rows"] = (
        int(ws["rows_mismatch"].sum()) if ws.height else 0
    )
    after = [d for d in inp.sessions if d > D028_LAST_REGULAR]
    counts["d028"] = {
        "last_regular_session": D028_LAST_REGULAR.isoformat(),
        "sessions_after_cutoff": len(after),
        "sessions_after_cutoff_list": [d.isoformat() for d in after],
        "mismatch_sessions_after_cutoff": int((ws["session"] > D028_LAST_REGULAR).sum())
        if ws.height
        else 0,
    }
    # Seam: bars_rth (minute-rebuilt) vs day files on 2026-12-01..04; lift status.
    from trdl.minute.rth_bars import rth_build_info, seam_frame

    rth = rth_build_info(paths)
    counts["d028"]["rth_seam"] = (
        {k: rth.get(k) for k in ("lift_ok", "blocked_reason", "served_first", "served_last",
                                 "n_served", "seam", "seam_failed_liquid_tickers_spanning")}
        if rth
        else None
    )  # fmt: skip
    frames["d028_rth_seam"] = seam_frame(paths)
    counts["bar_sanity"] = {**tot, "fractional_volume_first_session": bp.fractional_first}
    frames["sessions_window_start_mismatch"] = ws
    frames["bar_sanity_by_year"] = pl.DataFrame(bp.sanity_by_year)
    frames["bar_sanity_bad_rows"] = pl.concat(bp.bad_rows) if bp.bad_rows else pl.DataFrame()
    frames["bar_duplicates"] = pl.concat(bp.dup_rows) if bp.dup_rows else pl.DataFrame()

    jumps = pl.concat(bp.jumps)
    j, jc = classify_jumps(jumps, inp)
    sc = pl.concat(bp.split_checks, how="diagonal_relaxed") if bp.split_checks else None
    if sc is not None and sc.height:
        prod = pl.col("q") * pl.col("ratio")
        sc = sc.with_columns(prod.alias("q_times_r")).with_columns(
            pl.when(pl.col("q").is_null())
            .then(pl.lit("no_bar_near_split"))
            .when(~prod.is_between(*SPLIT_OK))
            .then(pl.lit("split_without_jump"))
            .otherwise(pl.lit("ok"))
            .alias("status")
        )
        jc["recorded_splits_checked"] = sc.height
        for st in ("ok", "split_without_jump", "no_bar_near_split"):
            jc[f"recorded_splits_{st}"] = int((sc["status"] == st).sum())
        jc["split_without_jump_by_type"] = {
            str(r["adjustment_type"]): int(r["len"])
            for r in sc.filter(pl.col("status") == "split_without_jump")
            .group_by("adjustment_type")
            .len()
            .sort("adjustment_type")
            .iter_rows(named=True)
        }
        frames["split_checks"] = sc.filter(pl.col("status") != "ok").sort("execution_date")
    mism = pl.concat(bp.split_mismatch, how="diagonal_relaxed") if bp.split_mismatch else None
    sus = pl.concat(bp.suspects, how="diagonal_relaxed") if bp.suspects else None
    jc["d043_split_price_mismatch"] = mism.height if mism is not None else 0
    jc["d044_suspect_ca"] = sus.height if sus is not None else 0
    jc["d044_suspect_ca_mdv_ge_1m"] = (
        int((sus["mdv20_prev"].fill_null(0) >= 1e6).sum()) if sus is not None else 0
    )
    if mism is not None:
        frames["d043_split_price_mismatch"] = mism.sort("mdv20_prev", descending=True,
                                                        nulls_last=True)  # fmt: skip
    if sus is not None:
        frames["d044_suspect_ca"] = sus.sort("mdv20_prev", descending=True, nulls_last=True)
    counts["jumps"] = jc
    for cat in ("probable_missed_split", "large_unexplained_move", "unmapped_split_nearby"):
        frames[f"jumps_{cat}"] = j.filter(pl.col("category") == cat)

    c, f = corporate_actions_section(inp, bp)
    counts["corporate_actions"], frames = c, {**frames, **f}
    c, f = identity_sections(inp, bp, paths, settings)
    counts["identity"], frames = c, {**frames, **f}
    legacy = paths.parquet / "reference" / "legacy_cross_check.json"
    if legacy.is_file():
        lj = json.loads(legacy.read_text())
        counts["legacy_cross_check"] = {
            k: {kk: vv for kk, vv in v.items() if kk != "sample_non_fund"}
            for k, v in lj.items()
            if isinstance(v, dict)
        }
        counts["legacy_cross_check"]["sources"] = lj.get("legacy_sources", [])
    else:
        counts["legacy_cross_check"] = None
    if vintage:
        c, f = vintage_section(paths, settings, inp, lab, vintage_max_sessions)
        counts["vintage"], frames = c, {**frames, **f}
    else:
        counts["vintage"] = None

    from trdl.edgar.quality import edgar_section  # EDGAR CLI EDGAR section

    c, f = edgar_section(paths)
    counts["edgar"], frames = c, {**frames, **f}

    counts = _sanitize(counts)
    headline = headline_counts(counts)
    csv_names = []
    for name, df in sorted(frames.items()):
        if df.width == 0:
            continue
        atomic_write_bytes(out / f"{name}.csv", _csv_bytes(df), settings)
        csv_names.append(f"{name}.csv")
    rel_dir = lab.path(out)
    doc = {
        "generated_at_utc": now.astimezone(dt.UTC).isoformat(timespec="seconds"),
        "headline": headline,
        "counts": counts,
        "csv": csv_names,
        "csv_dir": rel_dir,
    }
    atomic_write_bytes(
        out / "quality.json", (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode(), settings
    )
    md = render_markdown(doc, frames)
    atomic_write_bytes(out / "quality.md", md.encode(), settings)
    if docs_out is not None:
        atomic_write_bytes(docs_out, md.encode(), settings)
    return QualityResult(out, counts, headline)


def headline_counts(c: dict[str, Any]) -> dict[str, Any]:
    j, ca, idn = c["jumps"], c["corporate_actions"], c["identity"]
    v = c.get("vintage") or {}
    return {
        "sessions": c["sessions"]["n_sessions"],
        "missing_vs_xnys": c["sessions"]["missing_sessions"],
        "extra_vs_xnys": c["sessions"]["extra_sessions"],
        "bar_rows": c["bar_sanity"]["rows"],
        "bad_rows_high_lt_low": c["bar_sanity"]["high_lt_low"],
        "bad_rows_non_positive": c["bar_sanity"]["non_positive_price"],
        "duplicate_rows": c["bar_sanity"]["duplicate"],
        "probable_missed_splits": j.get("probable_missed_split", 0),
        "probable_missed_splits_high_confidence": j.get("probable_missed_split_high_confidence", 0),
        "large_unexplained_moves": j.get("large_unexplained_move", 0),
        "unmapped_split_nearby": j.get("unmapped_split_nearby", 0),
        "split_without_jump": j.get("recorded_splits_split_without_jump", 0),
        "d043_splits_not_applied_price_mismatch": j.get("d043_split_price_mismatch", 0),
        "d044_suspect_ca": j.get("d044_suspect_ca", 0),
        "d044_suspect_ca_mdv_ge_1m": j.get("d044_suspect_ca_mdv_ge_1m", 0),
        "splits_unmapped_in_range_ticker_has_bars": ca["splits_unmapped_in_range_ticker_has_bars"],
        "dividends_non_usd_not_applied": ca["dividends_non_usd"],
        "tickers_reused": idn["tickers_reused"],
        "identity_uncertain": idn["identity_uncertain"],
        "sids_stopped_printing": idn["sids_stopped_printing"],
        "sid_merges": idn.get("sid_merges"),
        "cik_only_renames": idn.get("cik_only_renames"),
        "vintage_dates_compared": v.get("dates_compared"),
        "vintage_rows_changed_ohlcv": v.get("changed_ohlcv"),
        "archive_only_sessions": v.get("archive_only_sessions"),
    }
