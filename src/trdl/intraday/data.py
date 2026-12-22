"""Prior-session universe and daily minute shards. Never select on today's daily bar."""

from __future__ import annotations

import datetime as dt
import io
import json
import shutil
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

from trdl.config import Settings
from trdl.data import short_interest
from trdl.data.store import Store
from trdl.engine.engine import with_pit_attrs
from trdl.hashing import canonical_json, sha256_bytes, sha256_file, sha256_json
from trdl.intraday.signals import OPENING
from trdl.minute.cache import GIB, _atomic_write
from trdl.minute.read import find_minute_file, minute_roots, read_minute_file
from trdl.minute.sessions import n_regular_minutes
from trdl.safeguards.holdout import assert_read_allowed
from trdl.safeguards.periods import PERIODS, effective_periods, holdout_lock_start, resolve_period

UNREAD = (short_interest.TABLE,)  # no intraday rule reads it, so it does not stale the caches

FORMAT = 2
LIMIT = 100
MIN_MDV = 25e6
# In play: among stocks over INPLAY_MDV, the INPLAY_LIMIT with the highest opening dollar volume
# relative to their own previous INPLAY_LOOKBACK openings (at least INPLAY_MIN of them).
INPLAY_MDV, INPLAY_LIMIT, INPLAY_LOOKBACK, INPLAY_MIN = 10e6, 50, 14, 10
RANGE_SESSIONS = 14


def guard(day: dt.date) -> None:
    periods, _ = effective_periods()
    assert_read_allowed(day, None, None, lock_start=holdout_lock_start(periods))
    if (
        not PERIODS["dev"][0] <= day <= PERIODS["dev"][1]
        or not periods["dev"][0] <= day <= periods["dev"][1]
    ):
        raise ValueError("intraday research is limited to the development period")


def minute_slice(settings: Settings, day: dt.date, tickers: list[str]) -> pl.DataFrame:
    guard(day)
    path = find_minute_file(day, minute_roots(settings))
    frame = (
        read_minute_file(path, tickers)
        .filter(
            (pl.col("et_date") == day)
            & pl.col("et_minute").is_between(240, 569 + n_regular_minutes(day))
        )
        .select(
            "ticker",
            (pl.col("et_minute") - 570).alias("minute"),
            "open",
            "high",
            "low",
            "close",
            "volume",
        )
        .sort("ticker", "minute")
    )
    if frame.select(pl.struct("ticker", "minute").is_duplicated().any()).item():
        raise ValueError(f"duplicate minute in {path}")
    return frame


def prior_universe(
    rows: pl.DataFrame,
    following: dict[dt.date, dt.date],
    limit: int | None = LIMIT,
    min_mdv: float = MIN_MDV,
    extra: tuple[str, ...] = (),
) -> pl.DataFrame:
    """Freeze the universe at the previous close. SPY is a comparison series only."""
    eligible = (
        (pl.col("type") == "CS")
        & (pl.col("close") > 5)
        & (pl.col("mdv20_usd") >= min_mdv)
        & ~pl.col("identity_uncertain")
        & ~pl.col("suspect_ca")
        & (pl.col("adv20_sh_sa") > 0)
    )
    return (
        rows.filter(
            pl.col("session").is_in(list(following)) & (eligible | (pl.col("ticker") == "SPY"))
        )
        .with_columns((pl.col("ticker") == "SPY").alias("benchmark"))
        .sort(["session", "benchmark", "mdv20_usd", "sid"], descending=[False, False, True, False])
        .filter(
            pl.lit(True)
            if limit is None
            else pl.int_range(pl.len()).over(["session", "benchmark"]) < limit
        )
        .select(
            pl.col("session").replace_strict(following).alias("session"),
            "sid",
            "ticker",
            pl.col("close").alias("previous"),
            pl.col("mdv20_usd").alias("mdv"),
            (pl.col("adv20_sh_sa") * pl.col("S")).round(6).alias("adv"),
            *extra,
        )
        .sort("session", "ticker")
    )


def universes(
    store: Store, days: list[dt.date], inplay: bool = False
) -> Iterator[tuple[dt.date, pl.DataFrame]]:
    """Require the same valid symbol mapping. Exclude split and ex-dividend sessions."""
    guard(days[-1])
    calendar = store.sessions()
    targets = set(days)
    following = {a: b for a, b in zip(calendar, calendar[1:], strict=False) if b in targets}
    if not following:
        return
    mapping = store.ticker_map()
    splits, divs = store.corp_actions(days[0], days[-1])
    excluded = pl.concat(
        [splits.select("sid", session="execution_date"), divs.select("sid", session="ex_date")]
    ).unique()
    for chunk in store.iter_chunks(min(following), max(following), 32, None, None):
        frame = chunk.features().join(
            chunk.bars.sort("sid", "session").select(
                "sid",
                "session",
                "ticker",
                # a ratio, so splits do not matter
                day_range=((pl.col("high") - pl.col("low")) / pl.col("close"))
                .rolling_mean(RANGE_SESSIONS)
                .over("sid"),
            ),
            on=["sid", "session"],
        )
        prior = prior_universe(
            with_pit_attrs(frame, chunk.attrs),
            {d: following[d] for d in chunk.sessions if d in following},
            **(dict(limit=None, min_mdv=INPLAY_MDV, extra=("day_range",)) if inplay else {}),
        )
        del frame
        active = (
            prior.join(mapping, on=["sid", "ticker"])
            .filter(pl.col("session").is_between(pl.col("start"), pl.col("end")))
            .drop("start", "end")
            .join(excluded.with_columns(action=pl.lit(True)), on=["sid", "session"], how="left")
            .filter(pl.col("action").is_null() | (pl.col("ticker") == "SPY"))
            .drop("action")
            .sort("session", "ticker")
        )
        if active.select(pl.struct("session", "ticker").is_duplicated().any()).item():
            raise ValueError("ambiguous intraday symbol")
        blocks = active.partition_by("session", as_dict=True)
        for d in chunk.sessions:
            if d in following:
                day = following[d]
                yield day, blocks.get((day,), active.head(0))


def _paths(settings: Settings, day: dt.date, universe: str = "liquid") -> tuple[Path, Path]:
    guard(day)
    base = settings.data_dir / "cache" / "intraday"
    base = base if universe == "liquid" else base / universe
    root = settings.ensure_writable(base / str(day.year))
    return root / f"{day}.parquet", root / f"{day}.json"


def _source(settings: Settings, day: dt.date) -> tuple[Path, dict]:
    src = find_minute_file(day, minute_roots(settings))
    stat = src.stat()
    return src, dict(path=str(src), size=stat.st_size, mtime=stat.st_mtime_ns)


def inspect_day(settings: Settings, day: dt.date, snapshot: str, universe: str = "liquid") -> dict:
    path, side = _paths(settings, day, universe)
    meta = json.loads(side.read_text())
    _, source = _source(settings, day)
    if (
        meta["format"] != FORMAT
        or meta["day"] != day.isoformat()
        or meta["snapshot"] != snapshot
        or meta["source"] != source
        or meta["universe_hash"] != sha256_json(meta["universe"])
        or sha256_file(path) != meta["parquet_sha256"]
    ):
        raise ValueError(f"stale intraday data for {day}, rebuild with trdl intraday build")
    return meta


def build_day(settings: Settings, day: dt.date, prior: pl.DataFrame, snapshot: str) -> dict:
    records = prior.drop("session").to_dicts()
    try:
        cached = inspect_day(settings, day, snapshot)
        if cached["universe"] == records:
            return cached
    except (ValueError, KeyError, OSError):
        pass
    source = _source(settings, day)[1]
    data = minute_slice(settings, day, prior["ticker"].to_list())
    return _store(settings, day, snapshot, "liquid", source, data, records)


def _store(
    settings: Settings,
    day: dt.date,
    snapshot: str,
    universe: str,
    source: dict,
    data: pl.DataFrame,
    records: list[dict],
    **more: object,
) -> dict:
    """Write one day's bars and sidecar. `source` was taken before the raw file was read."""
    path, side = _paths(settings, day, universe)
    buf = io.BytesIO()
    data.write_parquet(buf, compression="zstd")
    payload = buf.getvalue()
    meta = dict(
        format=FORMAT,
        day=day,
        snapshot=snapshot,
        source=source,
        universe=records,
        universe_hash=sha256_json(records),
        sha256=sha256_file(Path(source["path"])),
        parquet_sha256=sha256_bytes(payload),
        rows=data.height,
        **more,
    )
    if source != _source(settings, day)[1]:
        raise ValueError(f"source changed during read: {day}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(settings.data_dir).free - len(payload) < settings.min_free_gib * GIB:
        raise OSError("intraday build would exceed disk free-space floor")
    _atomic_write(path, payload, settings)
    _atomic_write(side, canonical_json(meta).encode(), settings)
    return meta


def opening_volume(minutes: pl.DataFrame, prior: pl.DataFrame) -> dict[str, float]:
    """Dollar volume per sid over the first OPENING regular minutes (split-invariant)."""
    first = minutes.filter(pl.col("minute").is_between(0, OPENING - 1) & (pl.col("volume") > 0))
    value = (pl.col("close") * pl.col("volume")).sum()
    joined = first.join(prior.select("ticker", "sid"), on="ticker")
    return dict(joined.group_by("sid").agg(value).sort("sid").iter_rows())


def choose_inplay(
    prior: pl.DataFrame, today: dict[str, float], history: dict[str, deque[float]]
) -> pl.DataFrame:
    """The day's in-play names with `rel_volume`. Uses today's first OPENING minutes and earlier
    days only, so it is known by 09:35, the earliest signal time a rule may have."""
    rel = {
        s: v / (sum(history[s]) / len(history[s]))
        for s, v in today.items()
        if len(history.get(s, ())) >= INPLAY_MIN and sum(history[s]) > 0
    }
    table = pl.DataFrame(
        list(rel.items()), schema={"sid": pl.String, "rel_volume": pl.Float64}, orient="row"
    )
    named = prior.join(table, on="sid", how="left")
    best = (
        named.filter((pl.col("ticker") != "SPY") & pl.col("rel_volume").is_not_null())
        .sort(["rel_volume", "sid"], descending=[True, False])
        .head(INPLAY_LIMIT)
    )
    return pl.concat([best, named.filter(pl.col("ticker") == "SPY")]).sort("ticker")


def build_inplay(
    settings: Settings,
    *,
    start: dt.date | None = None,
    end: dt.date | None = None,
    workers: int = 1,
    progress: Callable[[str], None] = print,
) -> int:
    """Build the in-play days in order. Each day's choice needs the openings before it, which are
    kept in the sidecars, so an interrupted build resumes. `start`/`workers` are not supported."""
    if start is not None or workers != 1:
        raise ValueError("the in-play build runs in date order from the start with one worker")
    store = Store(settings)
    days = [d for d in dev_days(store) if end is None or d <= end]
    if not days:
        raise ValueError("no dev sessions in requested interval")
    snapshot = store.snapshot_hash(UNREAD)
    history: dict[str, deque[float]] = {}
    count = 0
    for day, prior in universes(store, days, inplay=True):
        want = sha256_json(
            [prior.drop("session").to_dicts(), {s: list(history[s]) for s in history}]
        )
        try:
            meta = inspect_day(settings, day, snapshot, "inplay")
            if meta["inputs"] != want:
                raise ValueError("inputs changed")
        except (ValueError, KeyError, OSError):
            source = _source(settings, day)[1]
            minutes = minute_slice(settings, day, prior["ticker"].to_list())
            today = opening_volume(minutes, prior)
            chosen = choose_inplay(prior, today, history)
            data = minutes.filter(pl.col("ticker").is_in(chosen["ticker"].to_list()))
            records = chosen.drop("session").to_dicts()
            meta = _store(settings, day, snapshot, "inplay", source, data, records,
                          inputs=want, openings=today, eligible=prior.height)  # fmt: skip
        for s, v in meta["openings"].items():
            history.setdefault(s, deque(maxlen=INPLAY_LOOKBACK)).append(v)
        count += 1
        if count == 1 or count % 100 == 0:
            progress(f"{count}/{len(days)} {day}: {meta['eligible']} eligible, {meta['rows']} rows")
    return count


def dev_days(store: Store) -> list[dt.date]:
    spec = resolve_period("dev", latest_session=store.latest_session())
    guard(spec.end)
    return [day for day in store.sessions() if spec.start <= day <= spec.end]


def build(
    settings: Settings,
    *,
    start: dt.date | None = None,
    end: dt.date | None = None,
    workers: int = 1,
    progress: Callable[[str], None] = print,
) -> int:
    """Resumable. Limit in-flight day files and release yearly frames between batches."""
    if workers not in (1, 2):
        raise ValueError("workers must be 1 or 2")
    if end is not None:
        guard(end)
    store = Store(settings)
    days = dev_days(store)
    if not days or (start and start < days[0]) or (end and end > resolve_period("dev").end):
        raise ValueError("intraday build is limited to dev")
    days = [day for day in days if (not start or day >= start) and (not end or day <= end)]
    if not days:
        raise ValueError("no dev sessions in requested interval")
    snapshot = store.snapshot_hash(UNREAD)
    count = 0

    def process(pair: tuple[dt.date, pl.DataFrame]) -> dict:
        return build_day(settings, *pair, snapshot)

    from itertools import batched

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in batched(universes(store, days), workers * 4):
            for meta in pool.map(process, batch):
                count += 1
                if count == 1 or count % 25 == 0:
                    progress(f"{count}/{len(days)} latest {meta['day']} rows {meta['rows']}")
    return count
