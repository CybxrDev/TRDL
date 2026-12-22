"""Read API for the engine (spec §3, §11, §12).

The store streams year-chunked bars joined to the permanent security id (`sid`), adjusts them
with `engine.bars.adjust`, and guards every read range against the holdout.

Invariants:
- **Holdout (D-006, D-022).** Every guarded read derives the lock boundary itself from
  `holdout_lock_start(effective_periods())`; no caller can pass or move it. A read whose `end`
  reaches the boundary needs an unlock for exactly the running strategy hash, AND the current
  code must be the clean git sha recorded on that unlock. Warm-up reads before `start` are
  allowed; rows after `end` are never returned (not even in warm-up or adjustment input).
- **Data end (D-055, supersedes D-028).** Day files carry regular-session OHLC for every
  date (verified minute verification; from 2026-12-07 only `window_start` moved), so `bars_raw` is
  served directly for all sessions up to the latest calendar session. The minute-rebuilt
  `bars_rth` is a verification artefact only and is never read here.
- **Raw vs adjusted.** `Chunk.bars` keeps raw `open, high, low, close, volume` as traded and
  adds the back-adjusted columns of `bars.adjust`. Absolute adjusted levels depend on later
  splits (each chunk gets the full split table, D-034); only ratios of adjusted values dated
  ≤ t, or raw values, are point-in-time (see `engine/bars.py`).
- **Corporate actions (D-034).** `Chunk.actions` is the table `bars.adjust` actually applied,
  restricted to events whose effective session (first session ≥ event date) lies in the
  chunk's own sessions, so each event is handed to the portfolio exactly once across chunks.
- **Split sanity / suspects (D-043, D-044).** `bars.adjust` skips splits contradicted by
  their ex-date prices (`flags` reason `split_price_mismatch`). `Chunk.suspect_ca()` lists
  missed-split candidates in the chunk's own sessions (each event exactly once across
  chunks); `Chunk.features()` carries the same per-(sid, session) `suspect_ca` column and
  treats each candidate as a series break. Decided from the bar and its previous bar only
  (≤ `feature_max_span_sessions` back), so chunked == full history given that warm-up.
- **Universe attributes (D-031/D-038c).** `Chunk.securities_asof(day)` serves point-in-time
  `security_attrs` (`identity.securities_asof`), never the hindsight `securities` table.
- **Bad rows** (non-positive/null price, `high < low`), **unmapped** rows (no ticker_map
  interval) and **duplicate (sid, session)** rows are dropped and counted in `ChunkStats`.
  Duplicates (two tickers mapped to one sid on a day) keep the row whose ticker equals the
  sid's point-in-time attribute ticker, else all rows of that (sid, session) are dropped.
- Read-only: the store never writes. Deterministic: every frame is explicitly sorted.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import polars as pl

from trdl.config import EngineConfig, Settings
from trdl.data.identity import securities_asof
from trdl.data.paths import DataPaths, read_manifest
from trdl.engine.bars import (
    APPLIED_SCHEMA,
    adjust,
    drop_bad_bars,
    features,
    suspect_corporate_actions,
)
from trdl.engine.delist_window import DelistClasses
from trdl.hashing import sha256_file, sha256_json
from trdl.safeguards.holdout import HoldoutError, HoldoutUnlock, assert_read_allowed
from trdl.safeguards.periods import effective_periods, holdout_lock_start
from trdl.safeguards.runlog import CodeVersion, UnlockLike, code_git_sha

DAILY_DATA_END = dt.date(2026, 12, 4)
"""Former D-028 cap (last session before the day-file format change); kept for reference and
the regular-session bar seam check only. Since D-055 the store serves day files for every
session."""
RTH_START = dt.date(2026, 12, 7)
"""First session with the moved day-file `window_start`; informational since D-055."""


def effective_daily_end(paths: DataPaths) -> dt.date:
    """D-055: the latest calendar session (dates with a day flat file)."""
    if not paths.calendar.is_file():
        raise StoreError(f"derived data missing (run `trdl build all`): {paths.calendar}")
    last = pl.read_parquet(paths.calendar, columns=["session"])["session"].max()
    if last is None:
        raise StoreError("calendar is empty")
    return last  # type: ignore[return-value]


BAR_COLUMNS: tuple[str, ...] = (
    "sid", "session", "ticker", "open", "high", "low", "close", "volume", "src",
)  # fmt: skip
"""Raw columns of `Chunk.bars` before the adjusted columns added by `bars.adjust`."""

ACTIONS_SCHEMA: dict[str, pl.DataType] = {**APPLIED_SCHEMA, "session": pl.Date()}
"""`APPLIED_SCHEMA` + `session`: first calendar session ≥ `date` (when the portfolio acts)."""

_DEFAULTS = EngineConfig()

CA_HISTORY_WARMUP = _DEFAULTS.feature_max_span_sessions
"""Warm-up sessions of the per-year loads behind `Store.ca_history` (enough for D-044's
previous-bar gap; D-043 then sees the same previous bar as a default chunk)."""

HISTORY_SPLITS_SCHEMA: dict[str, pl.DataType] = {
    "sid": pl.Utf8(),
    "ex_date": pl.Date(),  # session the portfolio acts on (first session ≥ execution date)
    "ratio": pl.Float64(),  # applied share ratio r (2-for-1 → 2)
}
"""`Store.ca_history` splits (same columns as `strategies.panel.SPLITS_SCHEMA`)."""
HISTORY_SUSPECTS_SCHEMA: dict[str, pl.DataType] = {"sid": pl.Utf8(), "session": pl.Date()}
"""`Store.ca_history` D-044 suspects (same columns as `strategies.panel.SUSPECTS_SCHEMA`)."""


class StoreError(Exception):
    """Invalid read request or missing/corrupt derived data."""


@dataclass(frozen=True)
class ChunkStats:
    rows_read: int  # bars_raw rows in the loaded window (warm-up included)
    bad_dropped: int  # non-positive/null price or high < low
    unmapped_dropped: int  # (ticker, session) in no ticker_map interval
    duplicate_dropped: int  # rows dropped resolving duplicate (sid, session)


@dataclass(frozen=True)
class Chunk:
    """One calendar-year slice `[start, end]` of a read plus its warm-up.

    `sessions`: own sessions (the engine simulates only these). `warmup`: up to
    `warmup_sessions` calendar sessions before `start` (rows present in `bars`).
    `bars`: `BAR_COLUMNS` + adjusted columns, sorted by (sid, session), warm-up included,
    nothing after `end`. `actions`: `ACTIONS_SCHEMA`, applied events acted on in `sessions`.
    `flags`: events NOT applied (`bars.FLAG_SCHEMA`, incl. D-043 `split_price_mismatch`).
    `suspect_ca()`: D-044 missed-split candidates in `sessions`."""

    year: int
    start: dt.date
    end: dt.date
    sessions: tuple[dt.date, ...]
    warmup: tuple[dt.date, ...]
    bars: pl.DataFrame
    actions: pl.DataFrame
    flags: pl.DataFrame
    stats: ChunkStats
    attrs: pl.DataFrame

    @property
    def calendar(self) -> tuple[dt.date, ...]:
        return self.warmup + self.sessions

    def features(
        self,
        *,
        window_bars: int = _DEFAULTS.feature_window_bars,
        max_span_sessions: int = _DEFAULTS.feature_max_span_sessions,
    ) -> pl.DataFrame:
        """`bars.features` over warm-up + own sessions (`FEATURE_COLUMNS`)."""
        return features(
            self.bars,
            self.calendar,
            window_bars=window_bars,
            max_span_sessions=max_span_sessions,
        )

    def suspect_ca(
        self, *, max_gap_sessions: int = _DEFAULTS.feature_max_span_sessions
    ) -> pl.DataFrame:
        """D-044 missed-split candidates on this chunk's own sessions (`bars.SUSPECT_SCHEMA`:
        `sid, session, prev_session, k, direction, q_close, q_open, vol_ratio`).

        A row (sid, d) means the prices of d moved by a common split ratio vs the previous bar
        with a matching volume shift, but no split was applied: the adjusted series may be
        wrong across d. Engine contract: a trade on `sid` held across d (entry fill session
        < d ≤ exit fill session) is marked `suspect_corporate_action`, and reports show
        metrics with and without such trades. Never auto-applied; computed from bars ≤ d."""
        out = suspect_corporate_actions(self.bars, self.calendar, max_gap_sessions=max_gap_sessions)
        return out.filter(pl.col("session").is_between(self.sessions[0], self.sessions[-1]))

    def securities_asof(self, day: dt.date) -> pl.DataFrame:
        """Point-in-time `sid, type, identity_uncertain` known on `day` (D-031); `day` must be
        one of this chunk's own sessions."""
        if day not in self.sessions:
            raise StoreError(f"{day} is not a session of chunk {self.year}")
        return securities_asof(self.attrs, day)


def _check_date(d: object, what: str) -> dt.date:
    if isinstance(d, dt.datetime) or not isinstance(d, dt.date):
        raise StoreError(f"{what} must be a datetime.date, got {type(d).__name__}")
    return d


def snapshot_hash(paths: DataPaths, without: Collection[str] = ()) -> str:
    """sha256 of the canonical JSON of `_manifest.json`'s `files` map (spec §3), leaving out the
    files named in `without`: only for a reader that cannot see them (intraday, D-097)."""
    if not paths.manifest.is_file():
        raise StoreError(f"no data manifest: {paths.manifest}")
    files = read_manifest(paths)["files"]
    return sha256_json({k: v for k, v in files.items() if k not in without})


def verify_manifest(paths: DataPaths) -> list[str]:
    """Re-hash every file listed in `_manifest.json`; return problems (empty = consistent)."""
    problems = []
    for rel, sha in sorted(read_manifest(paths)["files"].items()):
        p = paths.parquet / rel
        if not p.is_file():
            problems.append(f"missing: {rel}")
        elif sha256_file(p) != sha:
            problems.append(f"sha256 mismatch: {rel}")
    return problems


class Store:
    """Holdout-guarded, year-chunked read access to `data/parquet` (read-only)."""

    def __init__(
        self,
        settings: Settings,
        *,
        code_version: Callable[[], CodeVersion] | None = None,
    ) -> None:
        self.paths = DataPaths.from_settings(settings)
        root = settings.project_root
        self._code_version = code_version or (lambda: code_git_sha(root))
        self._ca_years: dict[tuple[int, dt.date], tuple[pl.DataFrame, pl.DataFrame]] = {}

    # ------------------------------------------------------------------ static tables

    def _read(self, path: Path) -> pl.DataFrame:
        if not path.is_file():
            raise StoreError(f"derived data missing (run `trdl build all`): {path}")
        return pl.read_parquet(path)

    @cached_property
    def _calendar(self) -> tuple[dt.date, ...]:
        cal = self._read(self.paths.calendar).get_column("session").sort()
        return tuple(d for d in cal.to_list() if d <= self.data_end)

    @cached_property
    def data_end(self) -> dt.date:
        """Latest calendar session (D-055)."""
        return effective_daily_end(self.paths)

    def sessions(self) -> tuple[dt.date, ...]:
        """Calendar sessions (dates with a day flat file), capped at `data_end`."""
        return self._calendar

    def latest_session(self) -> dt.date:
        if not self._calendar:
            raise StoreError("calendar is empty")
        return self._calendar[-1]

    @cached_property
    def _ticker_map(self) -> pl.DataFrame:
        return self._read(self.paths.identity("ticker_map")).select("ticker", "sid", "start", "end")

    def ticker_map(self) -> pl.DataFrame:
        """`ticker, sid, start, end` intervals (inclusive) for point-in-time ticker→sid."""
        return self._ticker_map

    @cached_property
    def _attrs(self) -> pl.DataFrame:
        return self._read(self.paths.identity("security_attrs")).sort(["sid", "as_of"])

    @cached_property
    def _splits(self) -> pl.DataFrame:
        return (
            self._read(self.paths.identity("splits_sid"))
            .filter(pl.col("sid").is_not_null())
            .select(
                "sid", "execution_date", "split_from", "split_to", "ratio", "split_id", "ticker"
            )
            .sort(["execution_date", "sid", "split_id"])
        )

    @cached_property
    def _dividends(self) -> pl.DataFrame:
        cols = ("sid", "ex_date", "cash_amount", "currency", "dividend_type", "dividend_id",
                "ticker")  # fmt: skip
        return (
            self._read(self.paths.identity("dividends_sid"))
            .filter(pl.col("sid").is_not_null())
            .select(cols)
            .sort(["ex_date", "sid", "dividend_id"])
        )

    def security_attrs(self) -> pl.DataFrame:
        """All point-in-time attribute rows (D-031); filter with `as_of <= day`."""
        return self._attrs

    def delist_info(self) -> pl.DataFrame:
        """`sid, delisted_date` for sids with a reference delisting date (spec §10). The
        portfolio uses a date only once `delisted_date ≤ session`, so it carries no lookahead."""
        return (
            self._read(self.paths.identity("securities"))
            .filter(pl.col("delisted_date").is_not_null())
            .select("sid", "delisted_date")
            .sort("sid")
        )

    def successors(self) -> pl.DataFrame:
        """Rename links for continuing held positions (D-032); see `identity.successor_of`."""
        return self._read(self.paths.identity("successors"))

    def delisting_classes(self) -> dict[str, str]:
        """`{sid: class}`: the EDGAR-generated `edgar/delist_classes.parquet` merged
        UNDER the hand-curated `reference_manual/delisting_classifications.csv` (manual wins).
        Sids in neither are `unknown` (D-011, D-019d, D-046)."""
        return self.delisting_classes_merged()[0]

    def delist_classifier(self) -> DelistClasses:
        """`delisting_classes` with D-064 event anchors (each classified sid's `last_bar` and
        reference `delisted_date` from `identity/securities`) and the session calendar: the
        class applies only to forced exits within 20 sessions of an anchor. Valuation only
        (never a signal input), so anchors after the exit session carry no lookahead."""
        classes = self.delisting_classes()
        if not classes:
            return DelistClasses({}, {}, ())
        secs = (
            self._read(self.paths.identity("securities"))
            .filter(pl.col("sid").is_in(list(classes)))
            .select("sid", "last_bar", "delisted_date")
        )
        anchors: dict[str, tuple[dt.date, ...]] = {}
        for s, lb, dd in secs.iter_rows():
            anchors[s] = tuple(sorted({d for d in (lb, dd) if d is not None}))
        return DelistClasses(classes, anchors, self._calendar)

    def delisting_classes_merged(self) -> tuple[dict[str, str], list[tuple[str, str, str]]]:
        """(merged classes, conflicts `(sid, generated, manual)`); see `delisting_classes`."""
        from trdl.edgar.delist import classes_path, merge_classes, read_classes
        from trdl.engine.portfolio import load_delisting_classes

        manual = load_delisting_classes(self.paths.delisting_classifications)
        return merge_classes(read_classes(classes_path(self.paths)), manual)

    def snapshot_hash(self, without: Collection[str] = ()) -> str:
        return snapshot_hash(self.paths, without)

    # ------------------------------------------------------------------ guard

    @property
    def lock_start(self) -> dt.date:
        """First locked date, derived from the (possibly overridden) periods (D-022)."""
        periods, _ = effective_periods()
        return holdout_lock_start(periods)

    def _guard(
        self,
        start: object,
        end: object,
        unlock: HoldoutUnlock | UnlockLike | None,
        strategy_hash: str | None,
    ) -> tuple[dt.date, dt.date]:
        s = _check_date(start, "start")
        e = _check_date(end, "end")
        if e < s:
            raise StoreError(f"empty read: end {e} < start {s}")
        if e > self.data_end:
            raise StoreError(f"read end {e} is after the data end {self.data_end} (D-055)")
        boundary = self.lock_start
        assert_read_allowed(e, unlock, strategy_hash, lock_start=boundary)
        if e >= boundary:
            assert unlock is not None  # assert_read_allowed raised otherwise
            cv = self._code_version()
            if cv.dirty:
                raise HoldoutError("holdout read refused: code tree is dirty (D-022)")
            if cv.sha != unlock.code_git_sha:
                raise HoldoutError(
                    f"holdout read refused: code sha {cv.sha} differs from the unlock's "
                    f"{unlock.code_git_sha} (D-022)"
                )
        return s, e

    # ------------------------------------------------------------------ guarded reads

    def corp_actions(
        self,
        start: dt.date,
        end: dt.date,
        *,
        unlock: HoldoutUnlock | UnlockLike | None = None,
        strategy_hash: str | None = None,
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Reference `(splits, dividends)` mapped to a sid with event date in `[start, end]`.

        These are the *inputs*; the events the portfolio acts on are `Chunk.actions` (D-034).
        """
        s, e = self._guard(start, end, unlock, strategy_hash)
        sp = self._splits.filter(pl.col("execution_date").is_between(s, e))
        dv = self._dividends.filter(pl.col("ex_date").is_between(s, e))
        return sp, dv

    def ca_history(
        self,
        start: dt.date,
        end: dt.date,
        unlock: HoldoutUnlock | UnlockLike | None = None,
        strategy_hash: str | None = None,
        *,
        before: dt.date | None = None,
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """(splits `HISTORY_SPLITS_SCHEMA`, suspects `HISTORY_SUSPECTS_SCHEMA`) acting on the
        calendar sessions strictly before `before` (default `start`), sorted by (sid, date).

        Guarded as the read `[start, end]` it belongs to (like `iter_chunks`, whose warm-up
        also lies before `start`); `before` must lie in `[start, end]`, so nothing after the
        read's end — in practice nothing at or after the chunk's first session — is loaded.

        Splits are the ones `bars.adjust` applied (D-034; D-043 mismatches excluded), keyed by
        the session the portfolio acts on; suspects are `Chunk.suspect_ca()` rows (D-044).
        Year y is computed from a load of y's sessions `< before` with `CA_HISTORY_WARMUP`
        warm-up sessions, i.e. from bars dated before `before` only (no lookahead; the
        result for any date d < before does not depend on `before`). Holdout-guarded like
        every read."""
        s, e = self._guard(start, end, unlock, strategy_hash)
        b = s if before is None else _check_date(before, "before")
        if not s <= b <= e:
            raise StoreError(f"before {b} is outside the guarded read {s}..{e}")
        prior = [d for d in self._calendar if d < b]
        if not prior:
            return (
                pl.DataFrame(schema=HISTORY_SPLITS_SCHEMA),
                pl.DataFrame(schema=HISTORY_SUSPECTS_SCHEMA),
            )
        parts = [
            self._ca_year(y, min(prior[-1], dt.date(y, 12, 31)))
            for y in range(prior[0].year, prior[-1].year + 1)
        ]
        sp = pl.concat([p[0] for p in parts]).sort("sid", "ex_date")
        su = pl.concat([p[1] for p in parts]).sort("sid", "session")
        return sp, su

    def _ca_year(self, year: int, hi: dt.date) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Applied splits and suspects of `year`'s sessions ≤ `hi` (cached; caller guards)."""
        key = (year, hi)
        got = self._ca_years.get(key)
        if got is not None:
            return got
        cal = self._calendar
        idx = [i for i, d in enumerate(cal) if dt.date(year, 1, 1) <= d <= hi]
        if not idx:
            out = (
                pl.DataFrame(schema=HISTORY_SPLITS_SCHEMA),
                pl.DataFrame(schema=HISTORY_SUSPECTS_SCHEMA),
            )
        else:
            own = cal[idx[0] : idx[-1] + 1]
            warm = cal[max(0, idx[0] - CA_HISTORY_WARMUP) : idx[0]]
            ch = self._load_chunk(year, own[0], own[-1], own, warm, _DEFAULTS.dividend_min_factor)
            sp = ch.actions.filter(pl.col("kind") == "split").select(
                pl.col("sid").cast(pl.Utf8),
                pl.col("session").alias("ex_date"),
                pl.col("value").cast(pl.Float64).alias("ratio"),
            )
            su = ch.suspect_ca(max_gap_sessions=CA_HISTORY_WARMUP).select(
                pl.col("sid").cast(pl.Utf8), "session"
            )
            del ch
            out = (
                sp.cast(HISTORY_SPLITS_SCHEMA).sort("sid", "ex_date"),  # type: ignore[arg-type]
                su.cast(HISTORY_SUSPECTS_SCHEMA).sort("sid", "session"),  # type: ignore[arg-type]
            )
        self._ca_years[key] = out
        return out

    def iter_chunks(
        self,
        start: dt.date,
        end: dt.date,
        warmup_sessions: int,
        unlock: HoldoutUnlock | UnlockLike | None,
        strategy_hash: str | None,
        *,
        min_factor: float = _DEFAULTS.dividend_min_factor,
    ) -> Iterator[Chunk]:
        """Yield one `Chunk` per calendar year overlapping `[start, end]` (holdout-guarded).

        Each chunk loads its own sessions plus the `warmup_sessions` calendar sessions before
        them (possibly from the previous year's file); nothing after `min(end, Dec 31)`.
        """
        s, e = self._guard(start, end, unlock, strategy_hash)
        if not isinstance(warmup_sessions, int) or warmup_sessions < 0:
            raise StoreError("warmup_sessions must be a non-negative int")
        cal = self._calendar
        for year in range(s.year, e.year + 1):
            lo, hi = max(s, dt.date(year, 1, 1)), min(e, dt.date(year, 12, 31))
            idx = [i for i, d in enumerate(cal) if lo <= d <= hi]
            if not idx:
                continue
            own = cal[idx[0] : idx[-1] + 1]
            warm = cal[max(0, idx[0] - warmup_sessions) : idx[0]]
            yield self._load_chunk(year, lo, hi, own, warm, min_factor)

    # ------------------------------------------------------------------ loading

    def _scan_bars(self, first: dt.date, last: dt.date) -> pl.DataFrame:
        """Day-file bars of `[first, last]` from `bars_raw` (D-055: all dates)."""
        cols = ("session", "ticker", "open", "high", "low", "close", "volume", "src")
        files = [self.paths.bars_raw_year(y) for y in range(first.year, last.year + 1)]
        missing = [f for f in files if not f.is_file()]
        if missing:
            raise StoreError(f"bars_raw missing (run `trdl build all`): {missing[0]}")
        return (
            pl.scan_parquet(files)
            .filter(pl.col("session").is_between(first, last))
            .select(cols)
            .collect()
        )

    def _map_sids(self, bars: pl.DataFrame) -> tuple[pl.DataFrame, int]:
        tm = self._ticker_map.sort(["ticker", "start"])
        j = bars.sort(["ticker", "session"]).join_asof(
            tm,
            left_on="session",
            right_on="start",
            by="ticker",
            strategy="backward",
            check_sortedness=False,
        )
        ok = pl.col("sid").is_not_null() & (pl.col("session") <= pl.col("end"))
        mapped = j.filter(ok).drop("start", "end")
        return mapped, bars.height - mapped.height

    def _dedupe(self, bars: pl.DataFrame) -> tuple[pl.DataFrame, int]:
        dup = pl.struct("sid", "session").is_duplicated()
        d = bars.filter(dup)
        if d.height == 0:
            return bars, 0
        a = self._attrs.select("sid", "as_of", pl.col("ticker").alias("_pit_ticker"))
        d = d.sort("session").join_asof(
            a.sort("as_of"),
            left_on="session",
            right_on="as_of",
            by="sid",
            strategy="backward",
            check_sortedness=False,
        )
        keep = (
            d.filter(pl.col("ticker") == pl.col("_pit_ticker"))
            .filter(pl.len().over("sid", "session") == 1)
            .select(bars.columns)
        )
        out = pl.concat([bars.filter(~dup), keep])
        return out, bars.height - out.height

    def _load_chunk(
        self,
        year: int,
        lo: dt.date,
        hi: dt.date,
        own: tuple[dt.date, ...],
        warm: tuple[dt.date, ...],
        min_factor: float,
    ) -> Chunk:
        first, last = (warm or own)[0], own[-1]
        raw = self._scan_bars(first, last)
        rows_read = raw.height
        raw, n_bad = drop_bad_bars(raw)
        mapped, n_unmapped = self._map_sids(raw)
        del raw
        mapped, n_dup = self._dedupe(mapped)
        mapped = mapped.select(BAR_COLUMNS).sort(["sid", "session"])
        # D-034: full split table; dividends only with ex-date inside the loaded window (a
        # later ex-date has no true previous bar here and must not be read beyond `end`).
        divs = self._dividends.filter(pl.col("ex_date").is_between(first, hi))
        adj = adjust(mapped, self._splits, divs, min_factor=min_factor)
        del mapped
        cal = pl.DataFrame({"session": pl.Series(self._calendar, dtype=pl.Date())})
        acts = (
            adj.applied.sort("date")
            .join_asof(
                cal.with_columns(pl.col("session").alias("_s")),
                left_on="date",
                right_on="session",
                strategy="forward",
            )
            .drop("session")
            .rename({"_s": "session"})
            .filter(pl.col("session").is_between(own[0], own[-1]))
            .select(list(ACTIONS_SCHEMA))
            .sort(["session", "sid", "kind"])
        )
        return Chunk(
            year=year,
            start=lo,
            end=hi,
            sessions=own,
            warmup=warm,
            bars=adj.bars,
            actions=acts,
            flags=adj.flags,
            stats=ChunkStats(rows_read, n_bad, n_unmapped, n_dup),
            attrs=self._attrs,
        )
