"""Security-ID resolution (D-004, spec §5.2) -> `identity/*.parquet`.

Outputs
- `securities`: one row per sid. `sid` = composite FIGI, else `CIK:<cik>:<ticker>`, else
  `TKR:<ticker>:<segment start>`. Its `name`/`type`/`identity_uncertain`/`uncertainty` use ALL
  reference data incl. later snapshots (hindsight): **reporting only, never universe filters**
  (D-031).
- `ticker_map`: date-ranged ticker -> sid. Per ticker no two intervals overlap, and every
  `(ticker, session)` in bars_raw falls in exactly one interval (`validate_ticker_map`).
- `security_attrs`: point-in-time attributes (D-031). Each row is the sid's latest *active*
  dated snapshot row as of `as_of` (rows identical to the previous one are dropped). On date t
  use the latest row with `as_of <= t` (`pit_attributes`); no row => type unknown and
  `identity_uncertain = true`. Nothing dated after t can change a value used on t.
- `successors`: rename links for continuing a held position (D-032): a sid that stops printing
  and a sid with the same CIK, or linked by a FIGI ticker-change event, that starts printing
  within `SUCCESSOR_MAX_GAP` sessions. Use `successor_of`. CIK links may rest on reference data
  dated up to ~1 month after the successor's first bar: accepted by D-038(b) (a holder learns of
  a rename the day it happens); it only affects position continuation, never signals.
- `sid_merges` (D-038a): same-ticker FIGI re-assignments with contiguous trading and no
  conflicting CIK are merged into the earlier FIGI's sid; one row per absorbed FIGI.
- D-042: on every session at most one ticker maps to a sid (`_enforce_one_ticker_per_sid`;
  checked again by `validate_ticker_map`, which fails the build).
- `splits_sid` / `dividends_sid`: reference rows + `sid` + `map_note`.
- `cik_check` (D-076): with EDGAR data present (`edgar/companies`, `edgar/filings`), every
  vendor CIK of an event-type sid is validated against SEC names + filing activity
  (`data.cikcheck`); `securities.cik` / `security_attrs.cik` then hold the validated CIK
  (replaced by name, or null when no unique match) and `successors` uses it. This table keeps
  each changed-or-checked row's vendor CIK (`refresh_identity_ciks` re-runs from it). Sid
  strings and D-038 merges still use vendor CIKs (identity resolution is unchanged).
- D-045 (narrow `identity_uncertain`): with bar closes (`build_identity` always passes them),
  a key switch inside one ticker's bars that snapshots date only to the month is judged on
  split-adjusted prices (`_refine_boundaries`): placed at a ≥ 1.4x break (`boundary_by_price`,
  e.g. IR 2020-03-02) or, if the line trades continuously, kept at the snapshot date
  (`boundary_approx`, e.g. AVGO/XOM/BLK holding-company FIGI re-issues). Both are
  informational. D-038 merges across a ≥ 3x non-split break are refused (WOLF 2025) and
  rename links across a ≥ 1.4x break are ambiguous. A ticker event of another FIGI that
  dated snapshots (same ticker AND FIGI) contradict flags only that FIGI (`event_conflict`);
  the holder gets the informational `event_contradicted`.

Evidence (observations) used to say "ticker T traded as security K on date d":
- dated `active=true` snapshot rows (`snap`);
- ticker-change events: F became T on d (`evt_start`), F stopped being T the day before its
  next event (`evt_end`);
- inactive rows (dated `active=false` and the undated listings) ONLY at `delisted_date - 1`
  (`end`). A dated `active=false` listing holds every ticker inactive on that date, incl.
  long-dead ones, so its snapshot date is NOT evidence that the ticker traded then.
- Not used: `list_date` (it is the security's listing date, not the ticker's, so after a
  rename it points into another ticker's history).

Invariants: deterministic (sorted iteration, fixed tie-breaks, no clocks); bars are streamed one
year at a time and only `(ticker, session)` pairs are kept as `(UInt32 tid, Int32 sidx)`.
"""

from __future__ import annotations

import bisect
import datetime as dt
import json
import logging
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, update_manifest
from trdl.engine.bars import SUSPECT_KS, SUSPECT_PRICE_TOL
from trdl.hashing import sha256_bytes

log = logging.getLogger(__name__)

GAP = 30  # sessions between bars that still belong to one bar segment
WINDOW_BEFORE = 5  # sessions before a segment in which observations count
WINDOW_AFTER_DAYS = 31  # calendar days after a segment in which observations count
EXTEND_SESSIONS = 30  # ticker_map interval extends this far past the last bar
SUCCESSOR_MAX_GAP = 5  # D-032: successor must start printing within this many sessions
D042_MAX_ROUNDS = 8  # D-042 conflict resolution rounds before giving up (raises)
PRICE_BREAK = 1.4  # D-045: |close ratio| ≥ this between consecutive bars = a price break
MERGE_BREAK = 3.0  # D-045: a same-CIK FIGI re-issue jumping ≥ this is a new equity, not merged

CloseLookup = Callable[[pl.DataFrame], pl.DataFrame]
"""D-045: `(ticker, session)` request frame -> `ticker, session, close` (raw) for the rows
found in bars_raw. Used only to place / judge boundaries between keys of one ticker."""

UNCERTAIN_REASONS = frozenset(
    {"no_reference", "boundary_uncertain", "event_conflict", "snapshot_conflict", "conflict_split"}
)
REASONS = (
    "no_reference",
    "figi_backfilled",
    "boundary_uncertain",  # switch between two keys of one ticker unconfirmed (no evidence)
    "event_conflict",
    "conflict_split",  # D-042: own sid for bars whose FIGI another ticker held that day
    "snapshot_conflict",
    "delisted_before_last_bar",
    "figi_merged",  # informational (D-038): absorbed a same-ticker FIGI re-assignment
    "ticker_reused",  # informational (hindsight): one of its tickers maps to other sids too
    "ticker_conflict",  # informational (D-042): kept, or received, bars of a contested FIGI
    "boundary_by_bars",  # informational (D-045): key switch placed where a key prints elsewhere
    "boundary_by_price",  # informational (D-045): key switch placed at a price break
    "boundary_approx",  # informational (D-045): no price break around the switch (same line)
    "merge_blocked_price_break",  # informational (D-045): D-038 merge refused, prices jump
    "event_contradicted",  # informational (D-045): another FIGI's event claims bars that
    # dated snapshots (same ticker AND this FIGI) give to this sid
)

SECURITIES_SCHEMA: dict[str, pl.DataType] = {
    "sid": pl.String(),
    "sid_kind": pl.String(),
    "composite_figi": pl.String(),
    "cik": pl.String(),
    "first_ticker": pl.String(),
    "last_ticker": pl.String(),
    "name": pl.String(),
    "type": pl.String(),
    "first_bar": pl.Date(),
    "last_bar": pl.Date(),
    "delisted_date": pl.Date(),
    "identity_uncertain": pl.Boolean(),
    "uncertainty": pl.List(pl.String()),
}
TICKER_MAP_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.String(),
    "sid": pl.String(),
    "start": pl.Date(),
    "end": pl.Date(),
    "basis": pl.String(),
    "boundary_uncertain": pl.Boolean(),
}
ATTRS_SCHEMA: dict[str, pl.DataType] = {
    "sid": pl.String(),
    "as_of": pl.Date(),
    "ticker": pl.String(),
    "name": pl.String(),
    "type": pl.String(),
    "primary_exchange": pl.String(),
    "cik": pl.String(),
    "composite_figi": pl.String(),
    "identity_uncertain": pl.Boolean(),
}
SUCCESSORS_SCHEMA: dict[str, pl.DataType] = {
    "sid": pl.String(),
    "successor_sid": pl.String(),
    "basis": pl.String(),  # cik | figi_event
    "last_bar": pl.Date(),
    "successor_first_bar": pl.Date(),
    "gap_sessions": pl.Int32(),
    "type_known": pl.Boolean(),
    "same_ticker": pl.Boolean(),  # FIGI re-assigned while the ticker kept trading
    "siblings": pl.Int32(),  # other same-CIK, same-type sids printing on `last_bar`
    "ambiguous": pl.Boolean(),  # >1 candidate either way, or CIK link with siblings
}
SID_MERGES_SCHEMA: dict[str, pl.DataType] = {
    "merged_sid": pl.String(),  # the later FIGI, no longer a sid
    "into_sid": pl.String(),  # the earlier FIGI (sid kept)
    "ticker": pl.String(),
    "into_last_bar": pl.Date(),  # last bar attributed to the earlier FIGI
    "merged_first_bar": pl.Date(),  # first bar attributed to the later FIGI
    "boundary_uncertain": pl.Boolean(),  # switch date only known to snapshot granularity
}
_ATTR_COLS = ["ticker", "name", "type", "primary_exchange", "cik", "composite_figi"]
_KIND_ORDER = {"end": 0, "evt_end": 1, "evt_start": 2, "snap": 3}


class IdentityValidationError(Exception):
    """ticker_map violates its invariants (overlap, a bar maps to 0 intervals, or two tickers
    map to one sid on one session (D-042))."""


# --------------------------------------------------------------------------- bars -> pairs


@dataclass(frozen=True)
class BarPairs:
    """Unique `(ticker, session)` pairs of bars_raw as integers.

    `tickers`: `tid: UInt32, ticker: Utf8`, tid = rank in sorted order. `pairs`: `tid, sidx:
    Int32` sorted by (tid, sidx). `sessions`: the calendar (sidx = position)."""

    sessions: list[dt.date]
    tickers: pl.DataFrame
    pairs: pl.DataFrame
    null_ticker_rows: int = 0


def pairs_from_frame(bars: pl.DataFrame, sessions: Sequence[dt.date]) -> BarPairs:
    """BarPairs from an in-memory frame with `ticker, session` (tests, small data)."""
    return _pairs([bars.select("ticker", "session")], list(sessions))


def _sidx_frame(sessions: Sequence[dt.date]) -> pl.DataFrame:
    return pl.DataFrame(
        {"session": list(sessions), "sidx": range(len(sessions))},
        schema={"session": pl.Date(), "sidx": pl.Int32()},
    )


def _pairs(frames: Sequence[pl.DataFrame | pl.LazyFrame], sessions: list[dt.date]) -> BarPairs:
    lazies = [f.lazy() for f in frames]
    names: set[str] = set()
    nulls = 0
    for lf in lazies:
        t = lf.select("ticker").unique().collect()
        names |= set(t["ticker"].drop_nulls().to_list())
        nulls += lf.filter(pl.col("ticker").is_null()).select(pl.len()).collect().item()
    tickers = pl.DataFrame(
        {"ticker": sorted(names)}, schema={"ticker": pl.String()}
    ).with_row_index("tid")
    sidx = _sidx_frame(sessions)
    parts = []
    for lf in lazies:
        part = (
            lf.select("ticker", "session")
            .drop_nulls()
            .unique()
            .join(tickers.lazy(), on="ticker")
            .join(sidx.lazy(), on="session")
            .select("tid", "sidx")
            .collect()
        )
        parts.append(part)
    pairs = (
        pl.concat(parts).unique().sort(["tid", "sidx"])
        if parts
        else pl.DataFrame(schema={"tid": pl.UInt32(), "sidx": pl.Int32()})
    )
    return BarPairs(sessions, tickers, pairs, nulls)


def stream_bar_pairs(paths: DataPaths, sessions: list[dt.date]) -> BarPairs:
    """Read bars_raw one year at a time (only `ticker, session`)."""
    files = sorted(paths.bars_raw.glob("year=*/data.parquet"))
    return _pairs([pl.scan_parquet(f).select("ticker", "session") for f in files], sessions)


# --------------------------------------------------------------------------- observations


def observations(snapshots: pl.DataFrame, events: pl.DataFrame | None) -> pl.DataFrame:
    """Evidence rows `ticker, date, key, kind, cik, conflict` (see module docstring)."""
    s = snapshots.with_columns(
        pl.when(pl.col("composite_figi").is_not_null())
        .then(pl.lit("figi:") + pl.col("composite_figi"))
        .when(pl.col("cik").is_not_null())
        .then(pl.lit("cik:") + pl.col("cik"))
        .alias("key")
    )
    act = s.filter(
        (pl.col("listing_kind") == "dated") & pl.col("active") & pl.col("key").is_not_null()
    )
    # same ticker with two FIGIs in one snapshot -> keep the smallest FIGI, flag
    nfigi = act.group_by("ticker", "snapshot_date").agg(
        pl.col("composite_figi").drop_nulls().n_unique().alias("_nf"),
        pl.col("composite_figi").drop_nulls().min().alias("_minf"),
    )
    act = (
        act.join(nfigi, on=["ticker", "snapshot_date"], how="left")
        .filter(
            (pl.col("_nf") <= 1)
            | pl.col("composite_figi").is_null()
            | (pl.col("composite_figi") == pl.col("_minf"))
        )
        .select(
            "ticker",
            pl.col("snapshot_date").alias("date"),
            "key",
            pl.lit("snap").alias("kind"),
            "cik",
            (pl.col("_nf") > 1).alias("conflict"),
        )
    )
    ends = s.filter(
        (~pl.col("active")) & pl.col("delisted_date").is_not_null() & pl.col("key").is_not_null()
    ).select(
        "ticker",
        (pl.col("delisted_date") - pl.duration(days=1)).alias("date"),
        "key",
        pl.lit("end").alias("kind"),
        "cik",
        pl.lit(False).alias("conflict"),
    )
    parts = [act, ends]
    if events is not None and events.height:
        ev = (
            events.filter(
                (pl.col("event_type") == "ticker_change")
                & pl.col("composite_figi").is_not_null()
                & pl.col("ticker").is_not_null()
                & pl.col("event_date").is_not_null()
            )
            .unique(["composite_figi", "event_date", "ticker"])
            .sort(["composite_figi", "event_date", "ticker"])
            .with_columns(
                pl.col("event_date").shift(-1).over("composite_figi").alias("_next"),
                pl.col("ticker").shift(-1).over("composite_figi").alias("_next_t"),
            )
        )
        key = pl.lit("figi:") + pl.col("composite_figi")
        parts.append(
            ev.select(
                "ticker",
                pl.col("event_date").alias("date"),
                key.alias("key"),
                pl.lit("evt_start").alias("kind"),
                "cik",
                pl.lit(False).alias("conflict"),
            )
        )
        parts.append(
            ev.filter(
                pl.col("_next").is_not_null() & (pl.col("_next_t") != pl.col("ticker"))
            ).select(
                "ticker",
                (pl.col("_next") - pl.duration(days=1)).alias("date"),
                key.alias("key"),
                pl.lit("evt_end").alias("kind"),
                "cik",
                pl.lit(False).alias("conflict"),
            )
        )
    out = pl.concat(parts, how="vertical_relaxed").unique(
        ["ticker", "date", "key", "kind"], keep="first", maintain_order=True
    )
    # several CIKs for one (ticker, date, key, kind) can't survive `unique`; fine: cik is a hint
    return out.sort(["ticker", "date", "kind", "key"])


# --------------------------------------------------------------------------- segments


@dataclass
class Obs:
    date: dt.date
    ge: int  # first sidx with session >= date
    gt: int  # first sidx with session > date
    key: str
    kind: str
    cik: str | None


@dataclass
class Piece:
    key: str | None
    start: int  # index into the segment's bar list
    unc_left: bool = False
    unc_right: bool = False
    win: tuple[int, int] | None = None  # admissible start bar indexes of an uncertain boundary


@dataclass
class SegResult:
    keys: list[str | None]  # one per piece
    starts: list[int]  # bar index of each piece start
    uncertain: list[bool]
    backfilled: set[str] = field(default_factory=set)
    blips: set[str] = field(default_factory=set)  # keys that absorbed a one-snapshot blip
    unc_left: list[bool] | None = None  # per piece; None -> same as `uncertain`
    unc_right: list[bool] | None = None
    # D-045: per piece, the bar-index range [lo, hi] its start may lie in when its left
    # boundary is only known to snapshot granularity (None = certain / first piece)
    windows: list[tuple[int, int] | None] | None = None


def _absorb(obs: list[Obs], figi_ciks: dict[str, set[str]]) -> tuple[list[Obs], set[str]]:
    """Re-key CIK-only observations to a compatible FIGI of the same segment."""
    figis = sorted({o.key for o in obs if o.key.startswith("figi:")})
    if not figis:
        return obs, set()
    by_figi_dates: dict[str, list[dt.date]] = defaultdict(list)
    for o in obs:
        if o.key.startswith("figi:"):
            by_figi_dates[o.key].append(o.date)
    absorbed: set[str] = set()
    out = []
    for o in obs:
        if o.key.startswith("cik:"):
            c = o.key[4:]
            cands = [f for f in figis if c in figi_ciks.get(f, set())]
            if not cands:
                cands = [f for f in figis if not figi_ciks.get(f)]
            if cands:
                best = min(
                    cands,
                    key=lambda f: (min(abs((d - o.date).days) for d in by_figi_dates[f]), f),
                )
                o = Obs(o.date, o.ge, o.gt, best, o.kind, o.cik)
                absorbed.add(best)
        out.append(o)
    return out, absorbed


def _drop_out_of_range(obs: list[Obs], start: dt.date, end: dt.date) -> list[Obs]:
    """Keys seen only before the segment's first bar (a previous incarnation) or only after its
    last bar (the next one) are dropped when another key has in-range evidence."""
    by_key: dict[str, list[Obs]] = defaultdict(list)
    for o in obs:
        by_key[o.key].append(o)
    inside = {k for k, v in by_key.items() if any(start <= o.date <= end for o in v)}
    if inside:
        return [o for o in obs if o.key in inside]

    def dist(k: str) -> tuple[int, str]:
        return (min(abs((o.date - start).days) if o.date < start else abs((o.date - end).days)
                    for o in by_key[k]), k)  # fmt: skip

    keep = min(by_key, key=dist)
    return [o for o in obs if o.key == keep]


def resolve_segment(
    obs: list[Obs],
    figi_ciks: dict[str, set[str]],
    start: dt.date,
    end: dt.date,
    bars: list[int] | None,
) -> SegResult | None:
    """Assign keys to one bar segment. Returns None if the segment needs its bar list (several
    keys) and `bars` was not given. `bars` = sorted sidx of the segment's bars."""
    if not obs:
        return SegResult([None], [0], [False])
    obs, backfilled = _absorb(obs, figi_ciks)
    obs = _drop_out_of_range(obs, start, end)
    keys = {o.key for o in obs}
    if len(keys) == 1:
        k = obs[0].key
        return SegResult([k], [0], [False], backfilled & {k})
    if bars is None:
        return None
    obs = sorted(obs, key=lambda o: (o.date, _KIND_ORDER[o.kind], o.key))
    runs: list[list[Obs]] = []
    for o in obs:
        if runs and runs[-1][0].key == o.key:
            runs[-1].append(o)
        else:
            runs.append([o])
    runs, blips = _drop_blips(runs)
    pieces = [Piece(runs[0][0].key, 0)]
    for prev, run in zip(runs, runs[1:], strict=False):
        a, b = prev[-1], run[0]
        certain = True
        win: tuple[int, int] | None = None
        if b.kind == "evt_start":
            bi = bisect.bisect_left(bars, b.ge)
        elif a.kind in ("evt_end", "end"):
            bi = bisect.bisect_left(bars, a.gt)
        else:
            certain = False
            lo = bisect.bisect_left(bars, a.gt)  # first bar after A's last observation
            hi = bisect.bisect_left(bars, b.gt)  # bars up to B's first observation
            best, bi = 1, bisect.bisect_left(bars, b.ge)
            for j in range(max(lo, 1), hi):
                g = bars[j] - bars[j - 1]
                if g >= 2 and g > best:
                    best, bi = g, j
            w_lo = max(lo, 1, pieces[-1].start + 1)
            w_hi = min(max(hi - 1, bi), len(bars) - 1)
            win = (min(w_lo, bi), max(w_hi, bi))
        last = pieces[-1]
        if bi >= len(bars):  # B has no bars here
            last.unc_right = True
            continue
        if bi <= last.start:  # A has no bars left: B replaces it
            if len(pieces) == 1 or pieces[-2].key != b.key:
                pieces[-1] = Piece(b.key, last.start, unc_left=True)
            else:
                pieces.pop()
                pieces[-1].unc_right = True
            continue
        if last.key == b.key:
            continue
        last.unc_right = last.unc_right or not certain
        pieces.append(Piece(b.key, bi, unc_left=not certain, win=None if certain else win))
    return SegResult(
        [p.key for p in pieces],
        [p.start for p in pieces],
        [p.unc_left or p.unc_right for p in pieces],
        backfilled & {p.key for p in pieces if p.key},
        blips & {p.key for p in pieces if p.key},
        [p.unc_left for p in pieces],
        [p.unc_right for p in pieces],
        [p.win for p in pieces],
    )


def _drop_blips(runs: list[list[Obs]]) -> tuple[list[list[Obs]], set[str]]:
    """A run of key B seen in ONE snapshot only, between two runs of the same key A, is a
    reference-data blip (e.g. a new share class's FIGI tagged on the old ticker for a month):
    merge it into A. Returns the merged runs and the keys that absorbed a blip."""
    blips: set[str] = set()
    changed = True
    while changed:
        changed = False
        for i in range(1, len(runs) - 1):
            r = runs[i]
            if (
                runs[i - 1][0].key == runs[i + 1][0].key
                and all(o.kind == "snap" for o in r)
                and len({o.date for o in r}) == 1
            ):
                blips.add(runs[i - 1][0].key)
                runs = [*runs[: i - 1], runs[i - 1] + runs[i + 1], *runs[i + 2 :]]
                changed = True
                break
    return runs, blips


# --------------------------------------------------------------------------- resolve


@dataclass
class Resolved:
    securities: pl.DataFrame
    ticker_map: pl.DataFrame
    security_attrs: pl.DataFrame
    successors: pl.DataFrame
    report: dict[str, Any]
    pieces: pl.DataFrame  # internal: tid, sid, start_sidx, last_sidx (bar indexes)
    sid_merges: pl.DataFrame


def _sid_for(key: str | None, ticker: str, seg_start: dt.date) -> tuple[str, str]:
    if key is None:
        return f"TKR:{ticker}:{seg_start.isoformat()}", "tkr"
    if key.startswith("figi:"):
        return key[5:], "figi"
    return f"CIK:{key[4:]}:{ticker}", "cik"


def _search(sessions: pl.Series, dates: pl.Expr | pl.Series, side: str) -> pl.Series:
    return sessions.search_sorted(dates, side=side).cast(pl.Int32)  # type: ignore[arg-type]


def closes_from_frame(bars: pl.DataFrame) -> CloseLookup:
    """`CloseLookup` over an in-memory frame with `ticker, session, close` (tests)."""
    src = bars.select("ticker", "session", "close").unique(["ticker", "session"], keep="first")

    def lookup(req: pl.DataFrame) -> pl.DataFrame:
        return src.join(req.select("ticker", "session").unique(), on=["ticker", "session"])

    return lookup


def stream_closes(paths: DataPaths) -> CloseLookup:
    """`CloseLookup` reading bars_raw one year at a time (only the requested rows kept)."""
    files = sorted(paths.bars_raw.glob("year=*/data.parquet"))

    def lookup(req: pl.DataFrame) -> pl.DataFrame:
        r = req.select("ticker", "session").unique()
        parts = [
            pl.scan_parquet(f)
            .select("ticker", "session", "close")
            .join(r.lazy(), on=["ticker", "session"], how="semi")
            .collect()
            for f in files
        ]
        return pl.concat(parts).unique(["ticker", "session"], keep="first")

    return lookup


def _split_like(log_move: float) -> bool:
    """|log move| within `SUSPECT_PRICE_TOL` of a common split ratio: an unrecorded split on a
    re-issued FIGI, merged anyway (D-044 then flags it `suspect_ca` inside the sid)."""
    return any(abs(log_move - math.log(k)) <= math.log(1 + SUSPECT_PRICE_TOL) for k in SUSPECT_KS)


class _Prices:
    """D-045 price evidence: raw closes on demand + recorded splits by ticker. `move` is the
    split-adjusted |log| close move between two bars: splits recorded (for either ticker) with
    execution date in (date_a, date_b] are divided out, so a reverse split that came with a
    new FIGI is not a "price break"."""

    def __init__(self, closes: CloseLookup, splits: pl.DataFrame | None) -> None:
        self._lookup = closes
        self._c: dict[tuple[str, dt.date], float] = {}
        self._splits: dict[str, list[tuple[dt.date, float]]] = defaultdict(list)
        if splits is not None and splits.height:
            sp = splits
            if "ratio" not in sp.columns:
                sp = sp.with_columns((pl.col("split_to") / pl.col("split_from")).alias("ratio"))
            sp = (
                sp.select("ticker", "execution_date", "ratio")
                .drop_nulls()
                .filter(pl.col("ratio").is_finite() & (pl.col("ratio") > 0))
                .unique()
                .sort("ticker", "execution_date", "ratio")
            )
            for t, d, r in sp.rows():
                self._splits[t].append((d, r))

    def fetch(self, req: list[tuple[str, dt.date]]) -> None:
        req = [k for k in req if k not in self._c]
        if not req:
            return
        df = pl.DataFrame(req, schema={"ticker": pl.String(), "session": pl.Date()}, orient="row")
        out = self._lookup(df.unique())
        self._c.update(
            {(t, d): c for t, d, c in out.select("ticker", "session", "close").iter_rows()}
        )

    def splits(self, ticker: str) -> list[tuple[dt.date, float]]:
        return self._splits.get(ticker, [])

    def move(self, a: tuple[str, dt.date], b: tuple[str, dt.date]) -> float | None:
        ca, cb = self._c.get(a), self._c.get(b)
        if ca is None or cb is None or not ca > 0 or not cb > 0:
            return None
        ev = {(d, r) for t in {a[0], b[0]} for d, r in self._splits.get(t, ()) if a[1] < d <= b[1]}
        r = math.prod(x for _, x in ev)
        return abs(math.log(cb / ca * r))


def _bar_evidence(
    spans: dict[str, list[tuple[int, int, int]]],
    seg: int,
    key_a: str | None,
    key_b: str | None,
    bars: list[int],
    win: tuple[int, int],
) -> int | None:
    """Bar index in `win` where A starts printing elsewhere / just after B stops elsewhere."""
    lo_s, hi_s = bars[win[0] - 1], bars[win[1]]
    for f_seg, f0, _f1 in spans.get(key_a or "", []):
        if f_seg != seg and lo_s < f0 <= hi_s:
            return bisect.bisect_left(bars, f0)
    for f_seg, _f0, f1 in spans.get(key_b or "", []):
        if f_seg != seg and lo_s <= f1 < hi_s:
            return bisect.bisect_right(bars, f1)
    return None


def _refine_boundaries(
    results: dict[int, SegResult],
    bars_of: dict[int, list[int]],
    seg_ticker: dict[int, str],
    sessions: list[dt.date],
    prices: _Prices,
    spans: dict[str, list[tuple[int, int, int]]] | None = None,
) -> dict[tuple[int, int], str]:
    """D-045: an uncertain key switch inside one ticker's bars (window = the bars between the
    last observation of key A and the first of key B) is judged on prices. The largest close
    move between consecutive bars in the window ≥ `PRICE_BREAK` => the switch is placed there
    (`by_price`: e.g. IR 2020-03-02, where Gardner Denver took the ticker and the old IR plc's
    129 -> GDI's 33 jump sat inside the sid). Otherwise the line trades continuously across
    the window (`approx`: a redomicile / holding-company FIGI re-issue such as AVGO 2018, BLK
    2024): the bars on both sides are the same instrument's prints, only the label switch date
    is approximate (if a recorded split falls inside the window, the switch is placed on it:
    FIGIs are often re-issued with a reverse split). Moves are split-adjusted
    (`_Prices.move`). Both resolve the uncertainty; missing closes leave it. Returns
    `(seg, piece) -> "by_bars" | "by_price" | "approx"` and updates `results` in place.

    First, bar evidence (`by_bars`, needs `spans`: key -> (seg, first sidx, last sidx) of its
    pieces): one security prints under one ticker at a time, so if key A starts printing
    under another ticker inside the window, its piece here ends just before; if key B stops
    printing under another ticker inside the window, its piece here starts just after (FOX
    2019-03-19: old 21st Century Fox continued as TFCF while Fox Corp took FOX at a −23 %
    move, below the price-break threshold)."""
    log_break = math.log(PRICE_BREAK)
    req: list[tuple[str, dt.date]] = []
    for seg, r in results.items():
        for w in r.windows or []:
            if w is not None:
                b, t = bars_of[seg], seg_ticker[seg]
                req += [(t, sessions[b[j]]) for j in range(w[0] - 1, w[1] + 1)]
    prices.fetch(req)
    status: dict[tuple[int, int], str] = {}
    for seg in sorted(results):
        r = results[seg]
        if not r.windows or r.unc_left is None or r.unc_right is None:
            continue
        b, t = bars_of[seg], seg_ticker[seg]
        for i, w in enumerate(r.windows):
            if w is None or i == 0:
                continue
            if spans is not None:
                j_bars = _bar_evidence(spans, seg, r.keys[i - 1], r.keys[i], b, w)
                nxt = r.starts[i + 1] if i + 1 < len(r.starts) else len(b)
                if j_bars is not None and r.starts[i - 1] < j_bars < nxt:
                    r.starts[i] = j_bars
                    status[(seg, i)] = "by_bars"
                    r.unc_left[i] = False
                    r.unc_right[i - 1] = False
                    r.uncertain[i] = r.unc_left[i] or r.unc_right[i]
                    r.uncertain[i - 1] = r.unc_left[i - 1] or r.unc_right[i - 1]
                    continue
            moves = [prices.move((t, sessions[b[j - 1]]), (t, sessions[b[j]]))
                     for j in range(w[0], w[1] + 1)]  # fmt: skip
            if any(m is None for m in moves) or not moves:
                continue
            best = max(range(len(moves)), key=lambda k: (moves[k], -k))
            j = w[0] + best
            nxt = r.starts[i + 1] if i + 1 < len(r.starts) else len(b)
            split_js = [
                jj for jj in range(w[0], w[1] + 1)
                if any(sessions[b[jj - 1]] < d <= sessions[b[jj]] for d, _ in prices.splits(t))
            ]  # fmt: skip
            if moves[best] >= log_break and r.starts[i - 1] < j < nxt:  # type: ignore[operator]
                r.starts[i] = j
                status[(seg, i)] = "by_price"
            else:
                if split_js and r.starts[i - 1] < split_js[0] < nxt:
                    r.starts[i] = split_js[0]
                status[(seg, i)] = "approx"
            r.unc_left[i] = False
            r.unc_right[i - 1] = False
            r.uncertain[i] = r.unc_left[i] or r.unc_right[i]
            r.uncertain[i - 1] = r.unc_left[i - 1] or r.unc_right[i - 1]
    return status


def resolve(
    bp: BarPairs,
    snapshots: pl.DataFrame,
    events: pl.DataFrame | None = None,
    closes: CloseLookup | None = None,
    splits: pl.DataFrame | None = None,
) -> Resolved:
    """Run D-004 resolution on in-memory inputs (see module docstring). With `closes`
    (D-045) uncertain key switches are judged on split-adjusted prices (`_refine_boundaries`;
    `splits`: reference rows `ticker, execution_date, ratio | split_from, split_to`), D-038
    merges across a price break are refused and rename links across one are ambiguous."""
    prices = _Prices(closes, splits) if closes is not None else None
    sessions = bp.sessions
    sess = pl.Series("session", sessions, dtype=pl.Date())
    n_sess = len(sessions)
    p = bp.pairs.with_columns(
        (pl.col("sidx").diff().over("tid").fill_null(GAP + 1) > GAP).alias("_new")
    ).with_columns((pl.col("_new").cum_sum() - 1).cast(pl.UInt32).alias("seg"))
    pairs = p.select("tid", "sidx", "seg")
    del p
    segs = (
        pairs.group_by("seg")
        .agg(
            pl.col("tid").first(),
            pl.col("sidx").min().alias("s0"),
            pl.col("sidx").max().alias("s1"),
        )
        .sort("seg")
        .join(bp.tickers, on="tid")
        .sort("seg")
    )
    segs = segs.with_columns(
        _session_dates(sessions, segs["s0"] - WINDOW_BEFORE).alias("lo"),
        sess.gather(segs["s0"]).alias("d0"),
        sess.gather(segs["s1"]).alias("d1"),
    ).with_columns((pl.col("d1") + pl.duration(days=WINDOW_AFTER_DAYS)).alias("hi"))

    obs = observations(snapshots, events).join(bp.tickers, on="ticker")
    obs = obs.with_columns(
        _search(sess, obs["date"], "left").alias("ge"),
        _search(sess, obs["date"], "right").alias("gt"),
    )
    so = (
        obs.join(segs.select("tid", "seg", "lo", "hi"), on="tid")
        .filter((pl.col("date") >= pl.col("lo")) & (pl.col("date") <= pl.col("hi")))
        .drop("lo", "hi")
    )
    del obs
    seg_key = so.group_by("seg", "key").agg(
        pl.col("conflict").any().alias("conflict"),
        pl.col("cik").drop_nulls().unique().sort().alias("ciks"),
    )
    # compress: keep first + last observation of each run of one key (non-snap kinds all kept)
    so = so.with_columns(
        pl.col("kind").replace_strict(_KIND_ORDER, return_dtype=pl.Int8).alias("_k")
    )
    so = so.sort(["seg", "date", "_k", "key"])
    so = so.with_columns(
        (pl.col("key") != pl.col("key").shift(1)).over("seg").fill_null(True).alias("_rs")
    ).with_columns(pl.col("_rs").cum_sum().over("seg").alias("_run"))
    so = so.with_columns(
        (
            (pl.col("kind") != "snap")
            | (pl.int_range(pl.len()).over("seg", "_run") == 0)
            | (pl.int_range(pl.len()).over("seg", "_run") == pl.len().over("seg", "_run") - 1)
        ).alias("_keep")
    ).filter("_keep")

    obs_by_seg: dict[int, list[Obs]] = defaultdict(list)
    for seg, d, ge, gt, key, kind, cik in so.select(
        "seg", "date", "ge", "gt", "key", "kind", "cik"
    ).iter_rows():
        obs_by_seg[seg].append(Obs(d, ge, gt, key, kind, cik))
    del so
    figi_ciks: dict[int, dict[str, set[str]]] = defaultdict(dict)
    conflicts: set[tuple[int, str]] = set()
    for seg, key, conflict, ciks in seg_key.iter_rows():
        if key.startswith("figi:"):
            figi_ciks[seg][key] = set(ciks)
        if conflict:
            conflicts.add((seg, key))

    seg_rows = segs.select("seg", "ticker", "s0", "s1", "d0", "d1").rows()
    results: dict[int, SegResult] = {}
    need_bars: list[int] = []
    for seg, _t, _s0, _s1, d0, d1 in seg_rows:
        r = resolve_segment(obs_by_seg.get(seg, []), figi_ciks.get(seg, {}), d0, d1, None)
        if r is None:
            need_bars.append(seg)
        else:
            results[seg] = r
    if need_bars:
        sub = pairs.filter(pl.col("seg").is_in(need_bars)).group_by("seg").agg(pl.col("sidx"))
        bars_of = {s: sorted(v) for s, v in sub.iter_rows()}
        for seg, _t, _s0, _s1, d0, d1 in seg_rows:
            if seg in bars_of:
                res = resolve_segment(obs_by_seg[seg], figi_ciks.get(seg, {}), d0, d1,
                                      bars_of[seg])  # fmt: skip
                assert res is not None
                results[seg] = res
    else:
        bars_of = {}
    seg_ticker = {seg: t for seg, t, *_ in seg_rows}
    spans: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for seg, _t, s0, s1, _d0, _d1 in seg_rows:
        r, sb = results[seg], bars_of.get(seg)
        for i, key in enumerate(r.keys):
            if key is None:
                continue
            f0 = s0 if sb is None else sb[r.starts[i]]
            f1 = s1 if sb is None or i + 1 >= len(r.keys) else sb[r.starts[i + 1] - 1]
            spans[key].append((seg, f0, f1))
    bstatus = (
        _refine_boundaries(results, bars_of, seg_ticker, sessions, prices, spans)
        if prices is not None
        else {}
    )

    # pieces
    rows = []
    reasons: dict[str, set[str]] = defaultdict(set)
    kinds: dict[str, str] = {}
    for seg, ticker, s0, s1, d0, _d1 in seg_rows:
        r = results[seg]
        bars = bars_of.get(seg)
        for i, key in enumerate(r.keys):
            sid, kind = _sid_for(key, ticker, d0)
            kinds[sid] = kind
            start_sidx = s0 if bars is None else bars[r.starts[i]]
            if i + 1 < len(r.keys):
                assert bars is not None
                last_sidx = bars[r.starts[i + 1] - 1]
            else:
                last_sidx = s1
            ul = r.uncertain[i] if r.unc_left is None else r.unc_left[i]
            ur = r.uncertain[i] if r.unc_right is None else r.unc_right[i]
            rows.append((seg, ticker, sid, kind, start_sidx, last_sidx, ul, ur))
            if key is None:
                reasons[sid].add("no_reference")
            if key in r.backfilled:
                reasons[sid].add("figi_backfilled")
            if key is not None and ((seg, key) in conflicts or key in r.blips):
                reasons[sid].add("snapshot_conflict")
            for st in (bstatus.get((seg, i)), bstatus.get((seg, i + 1))):
                if st is not None:
                    reasons[sid].add(f"boundary_{st}")
    pieces = pl.DataFrame(
        rows,
        schema={
            "seg": pl.UInt32(),
            "ticker": pl.String(),
            "sid": pl.String(),
            "sid_kind": pl.String(),
            "start_sidx": pl.Int32(),
            "last_sidx": pl.Int32(),
            "_ul": pl.Boolean(),
            "_ur": pl.Boolean(),
        },
        orient="row",
    ).sort(["ticker", "start_sidx"])
    pieces, merges, blocked = _merge_figi_reassignments(pieces, snapshots, sessions, prices)
    for sid in blocked:
        reasons[sid].add("merge_blocked_price_break")
    for sid in merges["into_sid"].to_list():
        reasons[sid].add("figi_merged")
    for sid in merges["merged_sid"].to_list():
        kinds.pop(sid, None)
        for rs in reasons.pop(sid, set()):
            reasons[merges.filter(pl.col("merged_sid") == sid)["into_sid"].item()].add(rs)
    pieces, d042 = _enforce_one_ticker_per_sid(pieces, pairs, bp.tickers, snapshots, sessions)
    for sid in d042.contested:
        reasons[sid].add("ticker_conflict")
    for sid, kind in d042.new_sids.items():
        kinds[sid] = kind
        reasons[sid].add("conflict_split")
    pieces = pieces.with_columns((pl.col("_ul") | pl.col("_ur")).alias("boundary_uncertain"))
    for (sid,) in pieces.filter("boundary_uncertain").select("sid").unique().sort("sid").rows():
        reasons[sid].add("boundary_uncertain")
    merge_map = dict(merges.select("merged_sid", "into_sid").rows())
    pieces = pieces.join(bp.tickers, on="ticker").sort(["ticker", "start_sidx"])

    # ticker reuse (hindsight, informational)
    reused = (
        pieces.group_by("ticker").agg(pl.col("sid").n_unique().alias("n")).filter(pl.col("n") > 1)
    )
    reused_tickers = set(reused["ticker"].to_list())
    for (sid,) in pieces.filter(pl.col("ticker").is_in(reused_tickers)).select("sid").rows():
        reasons[sid].add("ticker_reused")

    # map every bar pair to its piece: figi_multi_ticker
    pc = pieces.with_row_index("piece").select("piece", "tid", "start_sidx", "sid")
    sid_codes = pl.DataFrame({"sid": sorted(kinds)}).with_row_index("sid_code")
    pc = pc.join(sid_codes, on="sid").sort("start_sidx")
    mapped = (
        pairs.select("tid", "sidx")
        .sort("sidx")
        .join_asof(
            pc.select("tid", "start_sidx", "sid_code"),
            left_on="sidx",
            right_on="start_sidx",
            by="tid",
            strategy="backward",
            check_sortedness=False,
        )
    )
    multi = mapped.group_by("sid_code", "sidx").agg(pl.col("tid").n_unique().alias("n"))
    if multi.filter(pl.col("n") > 1).height:  # cannot happen after _enforce_one_ticker_per_sid
        raise IdentityValidationError("D-042: a sid has >1 ticker on a session after resolution")
    del multi

    # event conflicts: F traded as T over [d, next event) but T's bars there map elsewhere
    sid_last = pieces.group_by("sid").agg(pl.col("last_sidx").max())
    last_of = dict(sid_last.rows())
    if events is not None and events.height:
        ev = (
            events.filter(
                (pl.col("event_type") == "ticker_change") & pl.col("ticker").is_not_null()
            )
            .unique(["composite_figi", "event_date", "ticker"])
            .sort(["composite_figi", "event_date", "ticker"])
            .with_columns(pl.col("event_date").shift(-1).over("composite_figi").alias("_next"))
            .with_columns(pl.col("composite_figi").replace(merge_map))
            .join(bp.tickers, on="ticker")
            .filter(pl.col("composite_figi").is_in(list(last_of)))
        )
        ev = ev.with_columns(
            _search(sess, ev["event_date"], "left").alias("e0"),
            pl.when(pl.col("_next").is_null())
            .then(pl.lit(n_sess, pl.Int32))
            .otherwise(_search(sess, ev["_next"], "left"))
            .alias("e1"),
        )
        ev = ev.with_columns(
            pl.min_horizontal(
                pl.col("e1") - 1,
                pl.col("composite_figi").replace_strict(last_of, return_dtype=pl.Int32),
            ).alias("e1")
        )
        chk = (
            mapped.join(ev.select("tid", "composite_figi", "e0", "e1"), on="tid")
            .filter((pl.col("sidx") >= pl.col("e0")) & (pl.col("sidx") <= pl.col("e1")))
            .join(sid_codes, on="sid_code")
            .filter(pl.col("sid") != pl.col("composite_figi"))
            .group_by("sid", "composite_figi", "tid")
            .agg(pl.col("sidx").min().alias("c0"), pl.col("sidx").max().alias("c1"))
            .join(bp.tickers, on="tid")
            .sort(["sid", "composite_figi", "ticker"])
        )
        # D-045: the holder of the contested bars is not uncertain when dated snapshots list
        # the same ticker WITH its FIGI over the contested bars (OXY vs its warrant's FIGI
        # whose event says "became OXY"; TAP vs TAP.A's 2005 event). The event's FIGI is.
        snap_ok = snapshots.filter(
            (pl.col("listing_kind") == "dated")
            & pl.col("active")
            & pl.col("composite_figi").is_not_null()
        ).select(
            pl.col("composite_figi").alias("sid"), "ticker", pl.col("snapshot_date").alias("d")
        )
        chk = chk.with_columns(
            _session_dates(sessions, chk["c0"]).alias("d0"),
            _session_dates(sessions, chk["c1"]).alias("d1"),
        )
        held = (
            chk.join(snap_ok, on=["sid", "ticker"])
            .filter(
                (pl.col("d") >= pl.col("d0") - pl.duration(days=WINDOW_AFTER_DAYS))
                & (pl.col("d") <= pl.col("d1") + pl.duration(days=WINDOW_AFTER_DAYS))
            )
            .select("sid", "composite_figi", "ticker")
            .unique()
        )
        held_set = set(held.rows())
        for sid, figi, ticker in chk.select("sid", "composite_figi", "ticker").rows():
            if (sid, figi, ticker) in held_set:
                reasons[sid].add("event_contradicted")
            else:
                reasons[sid].add("event_conflict")
            reasons[figi].add("event_conflict")
    n_mapped_pairs = mapped.height
    del mapped

    ticker_map = _ticker_map(pieces, sessions)
    attrs = _attrs(snapshots, ticker_map, set(kinds), sessions)
    securities = _securities(pieces, kinds, reasons, snapshots, attrs, sessions)
    successors = _successors(securities, ticker_map, events, sessions, prices)

    report = _report(securities, ticker_map, successors, pieces, bp, n_mapped_pairs)
    report["sid_merges"] = merges.height
    report["sid_merges_blocked_price_break"] = len(blocked) // 2
    report["boundaries_judged_on_prices"] = dict(sorted(_count(bstatus.values()).items()))
    report["ticker_conflicts"] = d042.report()
    return Resolved(securities, ticker_map, attrs, successors, report, pieces, merges)


def _count(values: Any) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for v in values:
        out[v] += 1
    return dict(out)


def _merge_figi_reassignments(
    pieces: pl.DataFrame,
    snapshots: pl.DataFrame,
    sessions: list[dt.date],
    prices: _Prices | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, set[str]]:
    """D-038: within one ticker, FIGI A's piece followed by FIGI B's piece with no missing
    session in between (B's first bar = the session after A's last bar) and no conflicting CIK
    (interpreted strictly: A and B share a CIK) is a re-assignment of the same security:
    B is renamed to A everywhere and the two pieces become one. Guards: B has no earlier piece
    anywhere, A no later one. Chains (A->B->C) collapse into A. D-045: with `prices`, a pair
    whose split-adjusted close jumps by ≥ `MERGE_BREAK` (and not by a common split ratio,
    `_split_like`) from A's last to B's first bar is NOT merged (smaller jumps on a same-CIK
    re-issue are ordinary market moves inside the boundary window) (e.g.
    WOLF 2025-09-29: old equity cancelled in Chapter 11, new shares 1.21 -> 22.1); both sids
    are returned in the third value."""
    ciks: dict[str, set[str]] = defaultdict(set)
    for f, c in (
        snapshots.filter(pl.col("composite_figi").is_not_null() & pl.col("cik").is_not_null())
        .select("composite_figi", "cik")
        .unique()
        .rows()
    ):
        ciks[f].add(c)
    first = dict(pieces.group_by("sid").agg(pl.col("start_sidx").min()).rows())
    last = dict(pieces.group_by("sid").agg(pl.col("last_sidx").max()).rows())
    rows = pieces.sort(["ticker", "start_sidx"]).rows(named=True)
    target: dict[str, str] = {}
    merges = []
    blocked: set[str] = set()
    if prices is not None:
        req = []
        for a, b in zip(rows, rows[1:], strict=False):
            if a["ticker"] == b["ticker"] and b["start_sidx"] == a["last_sidx"] + 1:
                req += [(a["ticker"], sessions[a["last_sidx"]]),
                        (b["ticker"], sessions[b["start_sidx"]])]  # fmt: skip
        prices.fetch(req)
    for a, b in zip(rows, rows[1:], strict=False):
        if (
            a["ticker"] != b["ticker"]
            or a["sid_kind"] != "figi"
            or b["sid_kind"] != "figi"
            or a["sid"] == b["sid"]
            or b["start_sidx"] != a["last_sidx"] + 1
            or first[b["sid"]] != b["start_sidx"]
            or last[a["sid"]] != a["last_sidx"]
            or b["sid"] in target
        ):
            continue
        ca, cb = ciks.get(a["sid"], set()), ciks.get(b["sid"], set())
        if not (ca & cb):  # need a shared CIK: without one, a no-gap ticker reuse looks alike
            continue
        mv = (
            prices.move((a["ticker"], sessions[a["last_sidx"]]),
                        (b["ticker"], sessions[b["start_sidx"]]))
            if prices is not None
            else None
        )  # fmt: skip
        if mv is not None and mv >= math.log(MERGE_BREAK) and not _split_like(mv):
            blocked |= {a["sid"], b["sid"]}
            continue
        into = target.get(a["sid"], a["sid"])
        target[b["sid"]] = into
        merges.append((b["sid"], into, b["ticker"], sessions[a["last_sidx"]],
                       sessions[b["start_sidx"]], bool(a["_ur"] or b["_ul"])))  # fmt: skip
    mdf = pl.DataFrame(merges, schema=SID_MERGES_SCHEMA, orient="row").sort("merged_sid")
    if not merges:
        return pieces, mdf, blocked
    p = pieces.with_columns(pl.col("sid").replace(target)).sort(["ticker", "start_sidx"])
    # coalesce adjacent pieces of one ticker that now share a sid (the merged boundary vanishes)
    p = p.with_columns(
        (
            (pl.col("sid") != pl.col("sid").shift(1).over("ticker"))
            | (pl.col("start_sidx") != pl.col("last_sidx").shift(1).over("ticker") + 1)
        )
        .fill_null(True)
        .cum_sum()
        .over("ticker")
        .alias("_grp")
    )
    p = (
        p.group_by("ticker", "_grp", maintain_order=True)
        .agg(
            pl.col("seg").first(),
            pl.col("sid").first(),
            pl.col("sid_kind").first(),
            pl.col("start_sidx").first(),
            pl.col("last_sidx").last(),
            pl.col("_ul").first(),
            pl.col("_ur").last(),
        )
        .drop("_grp")
        .select(pieces.columns)
        .sort(["ticker", "start_sidx"])
    )
    return p, mdf, blocked


@dataclass
class _D042:
    """What `_enforce_one_ticker_per_sid` changed."""

    sid_sessions: int = 0  # (sid, session) pairs with >1 ticker before resolution
    conflicting_sids: int = 0  # sids with >1 ticker on some session before resolution
    rounds: int = 0
    bars_to_neighbor: int = 0  # bars given to the same ticker's adjacent piece
    bars_split_off: int = 0  # bars given a new `TKR:` sid
    contested: set[str] = field(default_factory=set)  # FIGI sids that had >1 ticker / neighbors
    new_sids: dict[str, str] = field(default_factory=dict)  # sid -> sid_kind

    def report(self) -> dict[str, int]:
        return {
            "sid_sessions": self.sid_sessions,
            "conflicting_sids": self.conflicting_sids,
            "sids_touched": len(self.contested - set(self.new_sids)),
            "rounds": self.rounds,
            "bars_to_neighbor": self.bars_to_neighbor,
            "bars_split_off": self.bars_split_off,
            "split_off_sids": len(self.new_sids),
        }


def _conflicting_sids(
    pairs: pl.DataFrame, pieces: pl.DataFrame, tickers: pl.DataFrame
) -> tuple[list[str], int]:
    """Sids that >1 ticker maps to on some session, and the number of such (sid, session)."""
    pc = pieces.join(tickers, on="ticker").select("tid", "start_sidx", "sid")
    codes = pc.select("sid").unique().sort("sid").with_row_index("sc")
    pc = pc.join(codes, on="sid").select("tid", "start_sidx", "sc").sort("start_sidx")
    m = (
        pairs.select("tid", "sidx")
        .sort("sidx")
        .join_asof(
            pc,
            left_on="sidx",
            right_on="start_sidx",
            by="tid",
            strategy="backward",
            check_sortedness=False,
        )  # fmt: skip
        .group_by("sc", "sidx")
        .agg(pl.col("tid").n_unique().alias("n"))
        .filter(pl.col("n") > 1)
    )
    bad = m.select("sc").unique().join(codes, on="sc")["sid"].sort().to_list()
    return bad, m.height


def _supported(
    pieces: pl.DataFrame, snapshots: pl.DataFrame, sessions: list[dt.date]
) -> set[tuple[str, str, int]]:
    """`(ticker, sid, start_sidx)` of FIGI pieces backed by a dated active snapshot row with the
    same ticker AND FIGI in the piece's observation window. A piece without one rests on a
    ticker event or CIK absorption only."""
    if not pieces.height:
        return set()
    p = pieces.select("ticker", "sid", "start_sidx", "last_sidx").with_columns(
        _session_dates(sessions, pieces["start_sidx"] - WINDOW_BEFORE).alias("lo"),
        (_session_dates(sessions, pieces["last_sidx"]) + dt.timedelta(days=WINDOW_AFTER_DAYS))
        .alias("hi"),
    )  # fmt: skip
    sn = snapshots.filter(
        (pl.col("listing_kind") == "dated")
        & pl.col("active")
        & pl.col("composite_figi").is_not_null()
    ).select("ticker", pl.col("composite_figi").alias("sid"), pl.col("snapshot_date").alias("d"))
    hit = (
        p.join(sn, on=["ticker", "sid"])
        .filter((pl.col("d") >= pl.col("lo")) & (pl.col("d") <= pl.col("hi")))
        .select("ticker", "sid", "start_sidx")
        .unique()
    )
    return {(t, s, int(i)) for t, s, i in hit.rows()}


def _enforce_one_ticker_per_sid(
    pieces: pl.DataFrame,
    pairs: pl.DataFrame,
    tickers: pl.DataFrame,
    snapshots: pl.DataFrame,
    sessions: list[dt.date],
) -> tuple[pl.DataFrame, _D042]:
    """D-042: on every session at most one ticker maps to a sid.

    Root causes seen in real data (all FIGI sids): (1) a ticker-change event on a warrant's or
    unit's FIGI carrying the common's ticker (NUKKW's FIGI "became NUKK" on the de-SPAC day);
    (2) when-issued / temporary tickers (HLTw, DISHV, MMM.WD) listed with the parent's FIGI;
    (3) a rename event dated before the old ticker's last bar (STAR -> SAFE).

    For each contested sid X its pieces are ranked: snapshot-supported (same ticker + FIGI) first,
    then earlier start (the incumbent), more bars, ticker. In rank order a piece keeps its bars
    on sessions no better piece has claimed. A losing piece without snapshot support gives up all
    its bars (its only evidence is contradicted); a supported one only the contested bars. Each
    run of given-up bars goes to the same ticker's adjacent piece in the same bar segment (start
    of piece -> previous, end -> next) if that piece's sid is not X, else to a new sid
    `TKR:<ticker>:<run start>` (reason `conflict_split`). Repeated until no conflict is left
    (a neighbor may itself be contested); raises after `D042_MAX_ROUNDS`. Deterministic."""
    info = _D042()
    kinds = dict(pieces.select("sid", "sid_kind").unique().rows())
    for rnd in range(D042_MAX_ROUNDS + 1):
        bad, n_bad = _conflicting_sids(pairs, pieces, tickers)
        if rnd == 0:
            info.sid_sessions, info.conflicting_sids = n_bad, len(bad)
        if not bad:
            info.rounds = rnd
            return pieces, info
        if rnd == D042_MAX_ROUNDS:
            break
        info.contested |= set(bad)
        aff_t = sorted(set(pieces.filter(pl.col("sid").is_in(bad))["ticker"].to_list()))
        aff = pieces.filter(pl.col("ticker").is_in(aff_t)).sort(["ticker", "start_sidx"])
        rest = pieces.filter(~pl.col("ticker").is_in(aff_t))
        tid_of = dict(tickers.filter(pl.col("ticker").is_in(aff_t)).select("ticker", "tid").rows())
        sub = (
            pairs.filter(pl.col("tid").is_in(list(tid_of.values())))
            .group_by("tid")
            .agg(pl.col("sidx").sort())
        )
        bars_by_tid = dict(sub.rows())
        # per ticker: bar sidx list, per-bar sid label and segment
        bars: dict[str, list[int]] = {t: bars_by_tid[tid_of[t]] for t in aff_t}
        label: dict[str, list[str]] = {t: [""] * len(bars[t]) for t in aff_t}
        segof: dict[str, list[int]] = {t: [-1] * len(bars[t]) for t in aff_t}
        spans: dict[tuple[str, str, int], tuple[int, int]] = {}  # piece -> bar index range
        flags: dict[tuple[str, str, int, str], bool] = {}
        for seg, t, sid, _k, s0, s1, ul, ur in aff.rows():
            b = bars[t]
            i0, i1 = bisect.bisect_left(b, s0), bisect.bisect_right(b, s1) - 1
            for i in range(i0, i1 + 1):
                label[t][i], segof[t][i] = sid, seg
            spans[(t, sid, s0)] = (i0, i1)
            flags[(t, sid, s0, "ul")], flags[(t, sid, b[i1], "ur")] = ul, ur
        support = _supported(aff.filter(pl.col("sid").is_in(bad)), snapshots, sessions)
        for x in bad:
            ps = [(t, s0) for t, sid, s0 in spans if sid == x]
            nb = {(t, s0): spans[(t, x, s0)][1] - spans[(t, x, s0)][0] + 1 for t, s0 in ps}
            ps.sort(key=lambda p: ((p[0], x, p[1]) not in support, p[1], -nb[p], p[0]))
            claimed: set[int] = set()
            for t, s0 in ps:
                i0, i1 = spans[(t, x, s0)]
                idx = [i for i in range(i0, i1 + 1) if label[t][i] == x]
                lost = [i for i in idx if bars[t][i] in claimed]
                if lost and (t, x, s0) not in support:
                    lost = idx
                lost_set = set(lost)
                claimed |= {bars[t][i] for i in idx if i not in lost_set}
                for run in _runs(lost):
                    a, z = run[0], run[-1]
                    lab, seg = label[t], segof[t]
                    if a > 0 and seg[a - 1] == seg[a] and lab[a - 1] not in ("", x):
                        to = lab[a - 1]
                        info.bars_to_neighbor += len(run)
                    elif z + 1 < len(lab) and seg[z + 1] == seg[z] and lab[z + 1] not in ("", x):
                        to = lab[z + 1]
                        info.bars_to_neighbor += len(run)
                    else:
                        to = f"TKR:{t}:{sessions[bars[t][a]].isoformat()}"
                        info.new_sids[to] = kinds[to] = "tkr"
                        info.bars_split_off += len(run)
                    info.contested.add(to)
                    for i in run:
                        lab[i] = to
        # rebuild the affected tickers' pieces from the bar labels
        rows = []
        for t in aff_t:
            b, lab, seg = bars[t], label[t], segof[t]
            start = 0
            for i in range(1, len(b) + 1):
                if i == len(b) or lab[i] != lab[start] or seg[i] != seg[start]:
                    if lab[start]:
                        sid, s0, s1 = lab[start], b[start], b[i - 1]
                        rows.append((seg[start], t, sid, kinds[sid], s0, s1,
                                     flags.get((t, sid, s0, "ul"), True),
                                     flags.get((t, sid, s1, "ur"), True)))  # fmt: skip
                    start = i
        new = pl.DataFrame(rows, schema=pieces.schema, orient="row")
        pieces = pl.concat([rest, new]).sort(["ticker", "start_sidx"])
    raise IdentityValidationError(
        f"D-042: sids with >1 ticker per session left after {D042_MAX_ROUNDS} rounds: {bad[:20]}"
    )


def _runs(idx: list[int]) -> list[list[int]]:
    """Split sorted ints into runs of consecutive values."""
    out: list[list[int]] = []
    for i in idx:
        if out and out[-1][-1] + 1 == i:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def _session_dates(sessions: list[dt.date], idx: pl.Series) -> pl.Series:
    """Date of session index; indexes outside the calendar continue at ~5 sessions per 7
    calendar days (only used for observation windows and the +30-session extension)."""
    n = len(sessions)
    first, last = sessions[0], sessions[-1]

    def one(i: int) -> dt.date:
        if i < 0:
            return first - dt.timedelta(days=(-i) * 7 // 5 + 1)
        if i >= n:
            return last + dt.timedelta(days=(i - n + 1) * 7 // 5 + 1)
        return sessions[i]

    return pl.Series([one(i) for i in idx.to_list()], dtype=pl.Date())


def _ticker_map(pieces: pl.DataFrame, sessions: list[dt.date]) -> pl.DataFrame:
    t = pieces.sort(["ticker", "start_sidx"]).with_columns(
        pl.col("start_sidx").shift(-1).over("ticker").alias("_next")
    )
    start = _session_dates(sessions, t["start_sidx"])
    ext = _session_dates(sessions, t["last_sidx"] + EXTEND_SESSIONS)
    nxt = t["_next"]
    next_start = _session_dates(sessions, nxt.fill_null(0))
    end = [
        e if n is None else min(e, ns - dt.timedelta(days=1))
        for e, n, ns in zip(ext.to_list(), nxt.to_list(), next_start.to_list(), strict=True)
    ]
    return (
        pl.DataFrame(
            {
                "ticker": t["ticker"],
                "sid": t["sid"],
                "start": start,
                "end": pl.Series(end, dtype=pl.Date()),
                "basis": (t["sid_kind"] == "tkr").replace_strict(
                    {True: "bars_only", False: "reference"}, return_dtype=pl.String()
                ),
                "boundary_uncertain": t["boundary_uncertain"],
            }
        )
        .select([pl.col(c).cast(tp) for c, tp in TICKER_MAP_SCHEMA.items()])
        .sort(["ticker", "start"])
    )


def map_dates(
    ticker_map: pl.DataFrame, df: pl.DataFrame, date_col: str, out: str = "sid"
) -> pl.DataFrame:
    """Add `out` = sid of the ticker_map interval containing `(ticker, date_col)` (null if none).
    Row order of `df` is preserved."""
    tm = ticker_map.select("ticker", "start", "end", "sid").sort("start")
    left = df.with_row_index("_row").select("_row", "ticker", pl.col(date_col).alias("_d"))
    hit = (
        left.filter(pl.col("_d").is_not_null() & pl.col("ticker").is_not_null())
        .sort("_d")
        .join_asof(
            tm,
            left_on="_d",
            right_on="start",
            by="ticker",
            strategy="backward",
            check_sortedness=False,
        )
        .filter(pl.col("_d") <= pl.col("end"))
        .select("_row", pl.col("sid").alias(out))
    )
    return df.with_row_index("_row").join(hit, on="_row", how="left").sort("_row").drop("_row")


def _attrs(
    snapshots: pl.DataFrame, ticker_map: pl.DataFrame, sids: set[str], sessions: list[dt.date]
) -> pl.DataFrame:
    """Point-in-time attributes from dated active snapshots (D-031)."""
    sess = pl.Series(sessions, dtype=pl.Date())
    act = snapshots.filter((pl.col("listing_kind") == "dated") & pl.col("active")).select(
        pl.col("snapshot_date").alias("as_of"), *_ATTR_COLS
    )
    nxt = _search(sess, act["as_of"], "left")
    act = act.with_columns(
        pl.Series(
            "_next",
            [sessions[i] if i < len(sessions) else None for i in nxt.to_list()],
            dtype=pl.Date(),
        )  # fmt: skip
    )
    act = map_dates(ticker_map, act, "as_of", "_s1")
    act = map_dates(ticker_map, act, "_next", "_s2")
    by_figi = pl.when(pl.col("composite_figi").is_in(list(sids))).then(pl.col("composite_figi"))
    act = act.with_columns(pl.coalesce(by_figi, "_s1", "_s2").alias("sid")).filter(
        pl.col("sid").is_not_null()
    )
    act = act.with_columns(
        (pl.col("composite_figi").is_null() & pl.col("cik").is_null()).alias("identity_uncertain")
    )
    act = (
        act.sort(["sid", "as_of", pl.col("type").is_null(), "ticker"])
        .unique(["sid", "as_of"], keep="first", maintain_order=True)
        .select(list(ATTRS_SCHEMA))
    )
    vals = [*_ATTR_COLS, "identity_uncertain"]
    changed = pl.any_horizontal(
        [pl.col(c).ne_missing(pl.col(c).shift(1).over("sid")) for c in vals]
    ) | (pl.col("sid") != pl.col("sid").shift(1)).fill_null(True)
    return (
        act.filter(changed)
        .select([pl.col(c).cast(t) for c, t in ATTRS_SCHEMA.items()])
        .sort(["sid", "as_of"])
    )


def pit_attributes(
    attrs: pl.DataFrame, frame: pl.DataFrame, date_col: str = "session"
) -> pl.DataFrame:
    """Join each `(sid, date_col)` row of `frame` with the attributes known on that date
    (latest `as_of <= date`). Unknown -> `type` null, `identity_uncertain` true. Row order kept."""
    a = attrs.select("sid", "as_of", "type", "name", "identity_uncertain").sort("as_of")
    left = frame.with_row_index("_row")
    j = (
        left.sort(date_col)
        .join_asof(
            a,
            left_on=date_col,
            right_on="as_of",
            by="sid",
            strategy="backward",
            check_sortedness=False,
        )
        .sort("_row")
        .drop("_row")
    )
    return j.with_columns(pl.col("identity_uncertain").fill_null(True))


def securities_asof(attrs: pl.DataFrame, day: dt.date) -> pl.DataFrame:
    """`sid, type, identity_uncertain` as known on `day` (D-031) for every sid with an attrs
    row dated <= day: the `securities` frame a strategy's universe filter receives on `day`.
    Sids without such a row are absent (the universe counts them as `not_in_securities`)."""
    return (
        attrs.filter(pl.col("as_of") <= day)
        .sort(["sid", "as_of"])
        .group_by("sid", maintain_order=True)
        .last()
        .select("sid", "type", "identity_uncertain")
    )


def _securities(
    pieces: pl.DataFrame,
    kinds: dict[str, str],
    reasons: dict[str, set[str]],
    snapshots: pl.DataFrame,
    attrs: pl.DataFrame,
    sessions: list[dt.date],
) -> pl.DataFrame:
    agg = (
        pieces.sort(["sid", "start_sidx", "ticker"])
        .group_by("sid", maintain_order=True)
        .agg(
            pl.col("sid_kind").first(),
            pl.col("ticker").first().alias("first_ticker"),
            pl.col("ticker").sort_by(["last_sidx", "ticker"]).last().alias("last_ticker"),
            pl.col("start_sidx").min().alias("s0"),
            pl.col("last_sidx").max().alias("s1"),
        )
    )
    sess = pl.Series(sessions, dtype=pl.Date())
    agg = agg.with_columns(
        sess.gather(agg["s0"]).alias("first_bar"), sess.gather(agg["s1"]).alias("last_bar")
    )
    # latest known attributes (hindsight; reporting only)
    latest = (
        attrs.sort(["sid", "as_of"])
        .group_by("sid", maintain_order=True)
        .agg(
            pl.col("name").drop_nulls().last(),
            pl.col("type").drop_nulls().last(),
            pl.col("cik").drop_nulls().last().alias("_cik_a"),
        )
    )
    inactive = snapshots.filter(~pl.col("active"))
    agg = agg.with_columns(
        pl.when(pl.col("sid_kind") == "figi").then(pl.col("sid")).alias("composite_figi"),
        pl.when(pl.col("sid_kind") == "cik")
        .then(pl.col("sid").str.split(":").list.get(1))
        .alias("_cik_k"),
    )
    agg = agg.join(latest, on="sid", how="left")
    # fallback name/type/cik + delisting from inactive rows of the same key and last ticker
    inact = inactive.select(
        pl.col("ticker").alias("last_ticker"),
        "composite_figi",
        "cik",
        "name",
        "type",
        "delisted_date",
    )
    by_f = (
        inact.filter(pl.col("composite_figi").is_not_null())
        .sort(["delisted_date"], nulls_last=False)
        .group_by("composite_figi", "last_ticker", maintain_order=True)
        .agg(
            pl.col("delisted_date").drop_nulls().max().alias("_del_f"),
            pl.col("name").drop_nulls().last().alias("_name_f"),
            pl.col("type").drop_nulls().last().alias("_type_f"),
            pl.col("cik").drop_nulls().last().alias("_cik_f"),
        )
    )
    by_c = (
        inact.filter(pl.col("cik").is_not_null() & pl.col("composite_figi").is_null())
        .sort(["delisted_date"], nulls_last=False)
        .group_by(pl.col("cik").alias("_cik_k"), "last_ticker", maintain_order=True)
        .agg(
            pl.col("delisted_date").drop_nulls().max().alias("_del_c"),
            pl.col("name").drop_nulls().last().alias("_name_c"),
            pl.col("type").drop_nulls().last().alias("_type_c"),
        )
    )
    active_now = snapshots.filter((pl.col("listing_kind") == "all") & pl.col("active"))
    act_f = (
        active_now.filter(pl.col("composite_figi").is_not_null())
        .select("composite_figi", pl.lit(True).alias("_act_f"))
        .unique()
    )
    agg = (
        agg.join(by_f, on=["composite_figi", "last_ticker"], how="left")
        .join(by_c, on=["_cik_k", "last_ticker"], how="left")
        .join(act_f, on="composite_figi", how="left")
    )
    agg = agg.with_columns(
        pl.coalesce("name", "_name_f", "_name_c").alias("name"),
        pl.coalesce("type", "_type_f", "_type_c").alias("type"),
        pl.coalesce("_cik_k", "_cik_a", "_cik_f").alias("cik"),
        pl.when(pl.col("_act_f").fill_null(False))
        .then(pl.lit(None, pl.Date()))
        .otherwise(pl.coalesce("_del_f", "_del_c"))
        .alias("_del"),
    )
    bad_del = agg.filter(pl.col("_del") < pl.col("last_bar"))["sid"].to_list()
    for sid in bad_del:
        reasons[sid].add("delisted_before_last_bar")
    agg = agg.with_columns(
        pl.when(pl.col("_del") >= pl.col("last_bar")).then(pl.col("_del")).alias("delisted_date")
    )
    order = {r: i for i, r in enumerate(REASONS)}
    unc = [sorted(reasons.get(s, set()), key=order.__getitem__) for s in agg["sid"].to_list()]
    agg = agg.with_columns(
        pl.Series("uncertainty", unc, dtype=pl.List(pl.String())),
    ).with_columns(
        pl.col("uncertainty")
        .list.eval(pl.element().is_in(list(UNCERTAIN_REASONS)))
        .list.any()
        .fill_null(False)
        .alias("identity_uncertain")
    )
    return agg.select([pl.col(c).cast(t) for c, t in SECURITIES_SCHEMA.items()]).sort("sid")


def _successors(
    securities: pl.DataFrame,
    ticker_map: pl.DataFrame,
    events: pl.DataFrame | None,
    sessions: list[dt.date],
    prices: _Prices | None = None,
) -> pl.DataFrame:
    """D-032 rename candidates; `ambiguous` when a sid has >1 candidate or vice versa. D-045:
    with `prices`, also when the split-adjusted close jumps by ≥ `PRICE_BREAK` from the sid's
    last bar to the successor's first (a rename does not move the price; a cancelled and
    re-issued equity, e.g. WOLF out of Chapter 11, does: holding 1:1 through it would invent a
    gain)."""
    sidx = {d: i for i, d in enumerate(sessions)}
    sec = securities.select(
        "sid", "cik", "type", "first_bar", "last_bar", "first_ticker", "last_ticker"
    ).with_columns(
        pl.col("first_bar").replace_strict(sidx, return_dtype=pl.Int32).alias("f"),
        pl.col("last_bar").replace_strict(sidx, return_dtype=pl.Int32).alias("l"),
    )
    a = sec.filter(pl.col("cik").is_not_null())
    cand = a.join(a, on="cik", suffix="_s").filter(
        (pl.col("sid") != pl.col("sid_s"))
        & (pl.col("f_s") - pl.col("l") >= 0)
        & (pl.col("f_s") - pl.col("l") <= SUCCESSOR_MAX_GAP)
        & (pl.col("f_s") > pl.col("f"))
        & (pl.col("l_s") > pl.col("l"))
        & (
            pl.col("type").is_null()
            | pl.col("type_s").is_null()
            | (pl.col("type") == pl.col("type_s"))
        )
    )
    links = [
        cand.select("sid", pl.col("sid_s").alias("successor_sid"), pl.lit("cik").alias("basis"))
    ]
    if events is not None and events.height:
        ev = (
            events.filter(
                (pl.col("event_type") == "ticker_change") & pl.col("ticker").is_not_null()
            )
            .unique(["composite_figi", "event_date", "ticker"])
            .sort(["composite_figi", "event_date", "ticker"])
            .with_columns(pl.col("ticker").shift(1).over("composite_figi").alias("old"))
            .filter(pl.col("old").is_not_null() & (pl.col("old") != pl.col("ticker")))
        )
        ev = ev.with_columns((pl.col("event_date") - pl.duration(days=1)).alias("_prev"))
        ev = map_dates(
            ticker_map, ev.rename({"ticker": "_new"}).rename({"old": "ticker"}), "_prev", "p"
        )
        ev = map_dates(
            ticker_map, ev.rename({"ticker": "_old"}).rename({"_new": "ticker"}), "event_date", "s"
        )
        el = ev.filter(
            pl.col("p").is_not_null() & pl.col("s").is_not_null() & (pl.col("p") != pl.col("s"))
        ).select(
            pl.col("p").alias("sid"),
            pl.col("s").alias("successor_sid"),
            pl.lit("figi_event").alias("basis"),
        )
        el = (
            el.join(sec.select("sid", "l", "f", "type"), on="sid")
            .join(
                sec.select(
                    pl.col("sid").alias("successor_sid"),
                    pl.col("f").alias("f_s"),
                    pl.col("l").alias("l_s"),
                    pl.col("type").alias("type_s"),
                ),
                on="successor_sid",
            )  # fmt: skip
            .filter(
                (pl.col("f_s") - pl.col("l") >= 0)
                & (pl.col("f_s") - pl.col("l") <= SUCCESSOR_MAX_GAP)
                & (pl.col("f_s") > pl.col("f"))
            )
            .select("sid", "successor_sid", "basis")
        )
        links.append(el)
    lk = pl.concat(links).sort(["sid", "successor_sid", "basis"])
    # one row per pair; prefer figi_event evidence
    lk = lk.sort(["sid", "successor_sid", pl.col("basis") != "figi_event"]).unique(
        ["sid", "successor_sid"], keep="first", maintain_order=True
    )
    lk = lk.join(sec.select("sid", "last_bar", "type", "l", "cik", "last_ticker"), on="sid").join(
        sec.select(
            pl.col("sid").alias("successor_sid"),
            pl.col("first_bar").alias("successor_first_bar"),
            pl.col("type").alias("type_s"),
            pl.col("f").alias("f_s"),
            pl.col("first_ticker").alias("t_s"),
        ),
        on="successor_sid",
    )
    # siblings: other same-issuer, same-type sids printing on P's last bar (ETF trusts, a bank's
    # preferred series...). Then "same CIK starts printing" is no evidence of a rename.
    sib = (
        lk.select("sid", "successor_sid", "cik", "type", "l")
        .join(
            a.select(
                "cik",
                pl.col("sid").alias("o"),
                pl.col("type").alias("type_o"),
                pl.col("f").alias("f_o"),
                pl.col("l").alias("l_o"),
            ),
            on="cik",
        )  # fmt: skip
        .filter(
            (pl.col("o") != pl.col("sid"))
            & (pl.col("o") != pl.col("successor_sid"))
            & (pl.col("f_o") <= pl.col("l"))
            & (pl.col("l_o") >= pl.col("l"))
            & (
                pl.col("type").is_null()
                | pl.col("type_o").is_null()
                | (pl.col("type") == pl.col("type_o"))
            )
        )
        .group_by("sid", "successor_sid")
        .agg(pl.len().cast(pl.Int32).alias("siblings"))
    )
    lk = lk.join(sib, on=["sid", "successor_sid"], how="left").with_columns(
        pl.col("siblings").fill_null(0)
    )
    brk = pl.lit(False)
    if prices is not None and lk.height:
        req = [(t, d) for t, d in lk.select("last_ticker", "last_bar").rows()]
        req += [(t, d) for t, d in lk.select("t_s", "successor_first_bar").rows()]
        prices.fetch(req)
        moves = [
            prices.move((t, d), (ts, ds))
            for t, d, ts, ds in lk.select(
                "last_ticker", "last_bar", "t_s", "successor_first_bar"
            ).rows()
        ]
        lk = lk.with_columns(
            pl.Series("_brk", [m is not None and m >= math.log(PRICE_BREAK) for m in moves])
        )
        brk = pl.col("_brk")
    lk = lk.with_columns(
        (pl.col("f_s") - pl.col("l")).cast(pl.Int32).alias("gap_sessions"),
        (pl.col("type").is_not_null() & pl.col("type_s").is_not_null()).alias("type_known"),
        (pl.col("last_ticker") == pl.col("t_s")).alias("same_ticker"),
    ).with_columns(
        (
            (pl.len().over("sid") > 1)
            | (pl.len().over("successor_sid") > 1)
            | ((pl.col("basis") == "cik") & (pl.col("siblings") > 0) & ~pl.col("same_ticker"))
            | brk
        ).alias("ambiguous"),
    )
    return lk.select([pl.col(c).cast(t) for c, t in SUCCESSORS_SCHEMA.items()]).sort(
        ["sid", "successor_sid"]
    )


def successor_of(successors: pl.DataFrame, sid: str) -> str | None:
    """Unambiguous successor of `sid` (D-032), else None."""
    r = successors.filter((pl.col("sid") == sid) & ~pl.col("ambiguous"))
    return r["successor_sid"].item() if r.height == 1 else None


def _report(
    securities: pl.DataFrame,
    ticker_map: pl.DataFrame,
    successors: pl.DataFrame,
    pieces: pl.DataFrame,
    bp: BarPairs,
    n_mapped_pairs: int,
) -> dict[str, Any]:
    by_kind = dict(sorted(securities.group_by("sid_kind").len().rows()))
    reason_counts = dict(
        sorted(
            securities.select(pl.col("uncertainty").explode())
            .drop_nulls()
            .group_by("uncertainty")
            .len()
            .rows()
        )
    )
    per_t = ticker_map.group_by("ticker").agg(pl.col("sid").n_unique().alias("n"))
    multi_ticker = (
        pieces.group_by("sid").agg(pl.col("ticker").n_unique().alias("n")).filter(pl.col("n") > 1)
    )
    return {
        "sids": securities.height,
        "sids_by_kind": by_kind,
        "identity_uncertain": int(securities["identity_uncertain"].sum()),
        "reasons": reason_counts,
        "tickers": bp.tickers.height,
        "tickers_reused": per_t.filter(pl.col("n") > 1).height,
        "sids_with_multiple_tickers": multi_ticker.height,
        "ticker_map_intervals": ticker_map.height,
        "intervals_boundary_uncertain": int(ticker_map["boundary_uncertain"].sum()),
        "rename_links": successors.height,
        "rename_links_unambiguous": successors.filter(~pl.col("ambiguous")).height,
        "rename_links_same_ticker_figi_change": successors.filter(pl.col("same_ticker")).height,
        "rename_links_by_basis": dict(sorted(successors.group_by("basis").len().rows())),
        "bar_pairs": bp.pairs.height,
        "bar_pairs_mapped": n_mapped_pairs,
        "bar_rows_null_ticker": bp.null_ticker_rows,
    }


# --------------------------------------------------------------------------- corporate actions


def map_actions(
    ticker_map: pl.DataFrame, df: pl.DataFrame, date_col: str, sessions: list[dt.date]
) -> pl.DataFrame:
    """Add `sid`, `map_note` (direct | prev_session | unmapped) to splits/dividends rows."""
    sess = pl.Series(sessions, dtype=pl.Date())
    pos = _search(sess, df[date_col].fill_null(dt.date(1900, 1, 1)), "left") - 1
    prev = [sessions[i] if 0 <= i < len(sessions) else None for i in pos.to_list()]
    out = map_dates(ticker_map, df, date_col, "_s1")
    out = out.with_columns(pl.Series("_prev", prev, dtype=pl.Date()))
    out = map_dates(ticker_map, out, "_prev", "_s2")
    return out.with_columns(
        pl.coalesce("_s1", "_s2").alias("sid"),
        pl.when(pl.col("_s1").is_not_null())
        .then(pl.lit("direct"))
        .when(pl.col("_s2").is_not_null())
        .then(pl.lit("prev_session"))
        .otherwise(pl.lit("unmapped"))
        .alias("map_note"),
    ).drop("_s1", "_s2", "_prev")


# --------------------------------------------------------------------------- validation


def validate_ticker_map(
    ticker_map: pl.DataFrame, bars: Sequence[pl.DataFrame | pl.LazyFrame]
) -> dict[str, int]:
    """Check invariants; raise `IdentityValidationError` on any violation. `bars`: frames with
    `ticker, session` (e.g. one lazy scan per year; every ROW is checked, duplicates included)."""
    tm = ticker_map.sort(["ticker", "start"])
    bad_order = tm.filter(pl.col("start") > pl.col("end")).height
    overlaps = tm.filter(
        (pl.col("ticker") == pl.col("ticker").shift(1))
        & (pl.col("start") <= pl.col("end").shift(1))
    ).height
    rows = unmapped = nulls = multi = 0
    m = tm.select("ticker", "start", "end", "sid").sort("start")
    for f in bars:
        lf = f.lazy().select("ticker", "session")
        b = lf.collect()
        rows += b.height
        nulls += b.filter(pl.col("ticker").is_null()).height
        b = b.drop_nulls().sort("session")
        j = b.join_asof(
            m,
            left_on="session",
            right_on="start",
            by="ticker",
            strategy="backward",
            check_sortedness=False,
        )
        ok = pl.col("end").is_not_null() & (pl.col("session") <= pl.col("end"))
        unmapped += j.filter(~ok).height
        multi += (
            j.filter(ok)
            .group_by("sid", "session")
            .agg(pl.col("ticker").n_unique().alias("n"))
            .filter(pl.col("n") > 1)
            .height
        )  # D-042 (a session lies in one year file, so per-file grouping is complete)
        del b, j
    out = {
        "bar_rows": rows,
        "bar_rows_null_ticker": nulls,
        "bar_rows_unmapped": unmapped,
        "intervals_overlapping": overlaps,
        "intervals_inverted": bad_order,
        "sid_sessions_multi_ticker": multi,
    }
    if overlaps or bad_order or unmapped or multi:
        raise IdentityValidationError(f"ticker_map invalid: {out}")
    return out


# --------------------------------------------------------------------------- build


# --------------------------------------------------------------------------- CIK check (D-076)

CIK_EVENT_TYPES: tuple[str, ...] = ("CS", "ADRC", "OS")  # = edgar.cikmap.DEFAULT_EVENT_TYPES
LIVE_SLACK_DAYS = 7  # a sid whose last bar is this close to the data end still trades
CIK_AUDIT_SCHEMA: dict[str, pl.DataType] = {
    "table": pl.String(),  # securities | security_attrs
    "sid": pl.String(),
    "as_of": pl.Date(),  # security_attrs row date; null for the securities row
    "cik_vendor": pl.String(),
    "cik": pl.String(),
    "check": pl.String(),
    "basis": pl.String(),
}


@dataclass
class CikInputs:
    """EDGAR reference data for the D-076 CIK check: `names = cikcheck.sec_names(companies)`
    and `activity[cik]` = sorted filing dates (any form)."""

    names: dict[str, list[Any]]
    activity: dict[str, list[dt.date]]
    tickers: dict[str, list[str]] = field(default_factory=dict)  # companies.tickers_current


def _cik_pairs(
    securities: pl.DataFrame, attrs: pl.DataFrame, event_types: Sequence[str]
) -> tuple[pl.DataFrame, dict[str, list[tuple[str | None, dt.date]]]]:
    """`(sid, cik_vendor, first_bar, last_bar)` for every vendor CIK of an event-type sid (type
    in `event_types` on the securities row or on any attrs row), and the sid's names with the
    date each was seen."""
    types = sorted(set(event_types))
    ev = set(securities.filter(pl.col("type").is_in(types))["sid"].to_list()) | set(
        attrs.filter(pl.col("type").is_in(types))["sid"].to_list()
    )
    sec = securities.filter(pl.col("sid").is_in(sorted(ev)) & pl.col("first_bar").is_not_null())
    end = securities["last_bar"].max()
    live = pl.col("last_bar") >= pl.lit(end) - pl.duration(days=LIVE_SLACK_DAYS)
    life = sec.select(
        "sid",
        "first_bar",
        "last_bar",
        live_ticker=pl.when(live).then(pl.col("last_ticker")).otherwise(pl.lit(None)),
    )
    pairs = (
        pl.concat(
            [
                sec.select("sid", pl.col("cik").alias("cik_vendor")),
                attrs.filter(pl.col("sid").is_in(sorted(ev))).select(
                    "sid", pl.col("cik").alias("cik_vendor")
                ),
            ]
        )  # fmt: skip
        .drop_nulls()
        .unique()
        .join(life, on="sid")
        .sort("sid", "cik_vendor")
    )
    names: dict[str, list[tuple[str | None, dt.date]]] = defaultdict(list)
    for sid, name, d in (
        attrs.filter(pl.col("sid").is_in(sorted(ev)))
        .select("sid", "name", "as_of")
        .sort("sid", "as_of")
        .iter_rows()
    ):
        names[sid].append((name, d))
    for sid, name, d in sec.select("sid", "name", "last_bar").iter_rows():
        names[sid].append((name, d))
    return pairs, dict(names)


def load_cik_inputs(paths: DataPaths) -> CikInputs | None:
    """SEC names + filing activity from `edgar/` (None when EDGAR data is not ingested yet:
    the vendor CIKs are then kept unchecked)."""
    from trdl.data.cikcheck import sec_names

    cp = paths.edgar / "companies.parquet"
    if not cp.is_file() or not any((paths.edgar / "filings").glob("year=*/data.parquet")):
        return None
    from trdl.edgar.filing_events import load_filings

    comp = pl.read_parquet(cp, columns=["cik", "name", "former_names", "tickers_current"])
    names = sec_names(comp)
    tickers = {k: list(v) for k, v in comp.select("cik", "tickers_current").iter_rows() if v}
    act = (
        load_filings(paths)
        .select("cik", "filing_date")
        .unique()
        .sort("cik", "filing_date")
        .collect()
    )
    activity = {
        k: g["filing_date"].to_list() for (k,), g in act.group_by("cik", maintain_order=True)
    }
    return CikInputs(names, activity, tickers)


def check_ciks(
    securities: pl.DataFrame,
    attrs: pl.DataFrame,
    inputs: CikInputs,
    event_types: Sequence[str] = CIK_EVENT_TYPES,
) -> pl.DataFrame:
    """D-076 verdict per `(sid, cik_vendor)` of event-type sids (`cikcheck.validate_sid_ciks`;
    schema `cikcheck.CIK_CHECK_SCHEMA`). Other types (ETFs, warrants, preferreds…) are not
    checked: their vendor CIK is the issuer/trust's and they carry no EDGAR events."""
    from trdl.data.cikcheck import validate_sid_ciks

    pairs, names = _cik_pairs(securities, attrs, event_types)
    return validate_sid_ciks(pairs, names, inputs.names, inputs.activity, inputs.tickers)


def apply_cik_check(
    securities: pl.DataFrame, attrs: pl.DataFrame, decisions: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Replace `cik` in `securities` / `security_attrs` by the validated CIK of its
    `(sid, cik_vendor)` decision (rows without a decision keep the vendor CIK). Returns
    `(securities, security_attrs, audit)`; `audit` (`CIK_AUDIT_SCHEMA`) keeps every checked row's
    vendor CIK so `refresh_identity_ciks` can re-run from vendor values (idempotent). Sids are
    never renamed: a `CIK:<cik>:<ticker>` sid keeps the vendor CIK in its name."""
    d = decisions.select(
        "sid", pl.col("cik_vendor").alias("cik"), pl.col("cik").alias("_new"), "check", "basis"
    )

    def fix(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
        j = df.with_row_index("_r").join(d, on=["sid", "cik"], how="left").sort("_r")
        out = j.with_columns(
            pl.when(pl.col("check").is_not_null()).then(pl.col("_new")).otherwise(pl.col("cik"))
            .alias("cik")
        ).select(df.columns)  # fmt: skip
        return out, j.filter(pl.col("check").is_not_null()).select(
            pl.col("sid"), pl.col("cik").alias("cik_vendor"), pl.col("_new").alias("cik"),
            "check", "basis", *(["as_of"] if "as_of" in df.columns else []),
        )  # fmt: skip

    sec, a1 = fix(securities)
    att, a2 = fix(attrs)
    audit = pl.concat([
        a1.with_columns(table=pl.lit("securities"), as_of=pl.lit(None, dtype=pl.Date())),
        a2.with_columns(table=pl.lit("security_attrs")),
    ], how="diagonal")  # fmt: skip
    audit = audit.select([pl.col(c).cast(t) for c, t in CIK_AUDIT_SCHEMA.items()]).sort(
        "table", "sid", "as_of", nulls_last=False
    )
    return sec, att, audit


def restore_vendor_ciks(
    securities: pl.DataFrame, attrs: pl.DataFrame, audit: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Undo `apply_cik_check` with its audit (vendor CIK back on every audited row)."""
    s = audit.filter(pl.col("table") == "securities").select("sid", pl.col("cik_vendor"))
    a = audit.filter(pl.col("table") == "security_attrs").select("sid", "as_of", "cik_vendor")
    sec = (
        securities.join(s, on="sid", how="left", maintain_order="left")
        .with_columns(
            pl.when(pl.col("sid").is_in(s["sid"].implode()))
            .then(pl.col("cik_vendor"))
            .otherwise(pl.col("cik"))
            .alias("cik")
        )  # fmt: skip
        .select(securities.columns)
    )
    keys = a.select("sid", "as_of").with_columns(_hit=pl.lit(True))
    att = (
        attrs.join(a, on=["sid", "as_of"], how="left", maintain_order="left")
        .join(keys, on=["sid", "as_of"], how="left", maintain_order="left")
        .with_columns(
            pl.when(pl.col("_hit").fill_null(False))
            .then(pl.col("cik_vendor"))
            .otherwise(pl.col("cik"))
            .alias("cik")
        )  # fmt: skip
        .select(attrs.columns)
    )
    return sec, att


def cik_check_report(decisions: pl.DataFrame, successors: pl.DataFrame) -> dict[str, Any]:
    changed = decisions.filter(pl.col("cik").ne_missing(pl.col("cik_vendor")))
    return {
        "pairs": decisions.height,
        "by_check": dict(sorted(decisions.group_by("check").len().rows())),
        "sids_checked": decisions["sid"].n_unique(),
        "sids_cik_changed": changed["sid"].n_unique(),
        "sids_cik_nulled": changed.filter(pl.col("cik").is_null())["sid"].n_unique(),
        "rename_links": successors.height,
        "rename_links_unambiguous": successors.filter(~pl.col("ambiguous")).height,
    }


def cik_audit_path(paths: DataPaths) -> Path:
    return paths.identity("cik_check")


def refresh_identity_ciks(
    settings: Settings, event_types: Sequence[str] = CIK_EVENT_TYPES
) -> dict[str, Any]:
    """D-076 post-pass on the built identity tables (no re-resolution from the raw reference
    data, so sids and ticker_map are unchanged): restore vendor CIKs from the previous audit,
    re-check them against SEC names + filing activity, rewrite `securities.cik` /
    `security_attrs.cik`, recompute `successors` (D-032/D-050 rules unchanged, now on validated
    CIKs) and write `identity/cik_check.parquet`. Idempotent (byte-identical outputs)."""
    paths = DataPaths.from_settings(settings)
    inputs = load_cik_inputs(paths)
    if inputs is None:
        raise FileNotFoundError("edgar/companies.parquet or edgar/filings missing")
    sec = pl.read_parquet(paths.identity("securities"))
    attrs = pl.read_parquet(paths.identity("security_attrs"))
    ap = cik_audit_path(paths)
    if ap.is_file():
        sec, attrs = restore_vendor_ciks(sec, attrs, pl.read_parquet(ap))
    decisions = check_ciks(sec, attrs, inputs, event_types)
    sec, attrs, audit = apply_cik_check(sec, attrs, decisions)
    sessions = pl.read_parquet(paths.calendar, columns=["session"])["session"].to_list()
    ev_path = paths.reference("ticker_events")
    events = pl.read_parquet(ev_path) if ev_path.is_file() else None
    ref_splits = pl.read_parquet(
        paths.reference("splits"), columns=["ticker", "execution_date", "ratio"]
    )
    tm = pl.read_parquet(paths.identity("ticker_map"))
    succ = _successors(sec, tm, events, sessions, _Prices(stream_closes(paths), ref_splits))
    rep = cik_check_report(decisions, succ)
    updates: dict[str, str | None] = {}
    for name, df in (
        ("securities", sec), ("security_attrs", attrs), ("successors", succ), ("cik_check", audit)
    ):  # fmt: skip
        p = paths.identity(name)
        data = parquet_bytes(df)
        if not (p.is_file() and p.read_bytes() == data):
            atomic_write_bytes(p, data, settings)
        updates[p.relative_to(paths.parquet).as_posix()] = sha256_bytes(data)
    rp = report_path(paths)
    if rp.is_file():
        doc = json.loads(rp.read_text())
        doc["cik_check"] = rep
        doc["rename_links"] = succ.height
        doc["rename_links_unambiguous"] = succ.filter(~pl.col("ambiguous")).height
        doc["rename_links_same_ticker_figi_change"] = succ.filter(pl.col("same_ticker")).height
        doc["rename_links_by_basis"] = dict(sorted(succ.group_by("basis").len().rows()))
        b = (json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n").encode()
        if rp.read_bytes() != b:
            atomic_write_bytes(rp, b, settings)
    update_manifest(paths, settings, updates, builder="identity_cik_check", build_info=rep)
    return rep


@dataclass
class IdentityResult:
    rows: dict[str, int]
    written: dict[str, bool]
    report: dict[str, Any]


def report_path(paths: DataPaths) -> Path:
    return paths.parquet / "identity" / "identity_report.json"


def build_identity(settings: Settings) -> IdentityResult:
    """`trdl build identity`: reference + bars_raw -> identity tables (+ validation + report)."""
    paths = DataPaths.from_settings(settings)
    cal = pl.read_parquet(paths.calendar, columns=["session"])
    sessions = cal["session"].to_list()
    snaps = pl.read_parquet(paths.reference("ticker_snapshots")).drop("src_file")
    ev_path = paths.reference("ticker_events")
    events = pl.read_parquet(ev_path) if ev_path.is_file() else None
    bp = stream_bar_pairs(paths, sessions)
    log.info("bar pairs: %d, tickers: %d", bp.pairs.height, bp.tickers.height)
    ref_splits = pl.read_parquet(
        paths.reference("splits"), columns=["ticker", "execution_date", "ratio"]
    )
    res = resolve(bp, snaps, events, stream_closes(paths), ref_splits)
    del bp, snaps
    tables_extra: dict[str, pl.DataFrame] = {}
    inputs = load_cik_inputs(paths)
    if inputs is not None:  # D-076: validated CIKs (vendor kept in identity/cik_check)
        decisions = check_ciks(res.securities, res.security_attrs, inputs)
        sec, attrs, audit = apply_cik_check(res.securities, res.security_attrs, decisions)
        succ = _successors(
            sec, res.ticker_map, events, sessions, _Prices(stream_closes(paths), ref_splits)
        )
        res.securities, res.security_attrs, res.successors = sec, attrs, succ
        res.report["cik_check"] = cik_check_report(decisions, succ)
        for k in ("rename_links", "rename_links_unambiguous"):
            res.report[k] = res.report["cik_check"][k]
        res.report["rename_links_same_ticker_figi_change"] = succ.filter(
            pl.col("same_ticker")
        ).height
        res.report["rename_links_by_basis"] = dict(sorted(succ.group_by("basis").len().rows()))
        tables_extra["cik_check"] = audit
    year_files = sorted(paths.bars_raw.glob("year=*/data.parquet"))
    validation = validate_ticker_map(res.ticker_map, [pl.scan_parquet(f) for f in year_files])
    splits = map_actions(
        res.ticker_map, pl.read_parquet(paths.reference("splits")), "execution_date", sessions
    )
    divs = map_actions(
        res.ticker_map, pl.read_parquet(paths.reference("dividends")), "ex_date", sessions
    )
    tables = {
        "securities": res.securities,
        "ticker_map": res.ticker_map,
        "security_attrs": res.security_attrs,
        "successors": res.successors,
        "sid_merges": res.sid_merges,
        "splits_sid": splits,
        "dividends_sid": divs,
        **tables_extra,
    }
    report = {
        **res.report,
        "validation": validation,
        "splits": dict(sorted(splits.group_by("map_note").len().rows())),
        "dividends": dict(sorted(divs.group_by("map_note").len().rows())),
        "security_attrs_rows": res.security_attrs.height,
    }
    out = IdentityResult({}, {}, report)
    updates: dict[str, str | None] = {}
    for name, df in tables.items():
        p = paths.identity(name)
        data = parquet_bytes(df)
        changed = not (p.is_file() and p.read_bytes() == data)
        if changed:
            atomic_write_bytes(p, data, settings)
        out.rows[name] = df.height
        out.written[name] = changed
        updates[p.relative_to(paths.parquet).as_posix()] = sha256_bytes(data)
    doc = (json.dumps(report, indent=1, sort_keys=True, default=str) + "\n").encode()
    rp = report_path(paths)
    if not (rp.is_file() and rp.read_bytes() == doc):
        atomic_write_bytes(rp, doc, settings)
    update_manifest(paths, settings, updates, builder="identity", build_info=report)
    return out


def summarize(res: IdentityResult) -> list[str]:
    r = res.report
    v = r["validation"]
    lines = [
        f"sids: {r['sids']} by kind {r['sids_by_kind']}",
        f"identity_uncertain (hindsight, reporting only): {r['identity_uncertain']}",
        f"reasons: {r['reasons']}",
        f"tickers: {r['tickers']}, reused: {r['tickers_reused']}, "
        f"sids with >1 ticker: {r['sids_with_multiple_tickers']}",
        f"ticker_map intervals: {r['ticker_map_intervals']} "
        f"({r['intervals_boundary_uncertain']} boundary_uncertain)",
        f"sid merges (D-038, same-ticker FIGI re-assignments): {r['sid_merges']}",
        f"ticker conflicts resolved (D-042): {r['ticker_conflicts']}",
        f"rename links (D-032): {r['rename_links']} ({r['rename_links_unambiguous']} unambiguous, "
        f"{r['rename_links_same_ticker_figi_change']} same-ticker FIGI changes) "
        f"{r['rename_links_by_basis']}",
        f"bar rows: {v['bar_rows']}, unmapped: {v['bar_rows_unmapped']}, "
        f"null ticker: {v['bar_rows_null_ticker']}, "
        f"(sid, session) with >1 ticker: {v['sid_sessions_multi_ticker']}",
        f"splits: {r['splits']}",
        f"dividends: {r['dividends']}",
    ]
    for name in sorted(res.rows):
        lines.append(
            f"{name}: {res.rows[name]} rows ({'written' if res.written[name] else 'unchanged'})"
        )
    return lines
