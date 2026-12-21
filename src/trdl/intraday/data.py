"""Prior-session universe and daily minute shards. Never select on today's daily bar."""

from __future__ import annotations

import datetime as dt
import io
import json
import shutil
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

from trdl.config import Settings
from trdl.data.store import Store
from trdl.engine.engine import with_pit_attrs
from trdl.hashing import canonical_json, sha256_bytes, sha256_file, sha256_json
from trdl.minute.cache import GIB, _atomic_write
from trdl.minute.read import find_minute_file, minute_roots, read_minute_file
from trdl.minute.sessions import n_regular_minutes
from trdl.safeguards.holdout import assert_read_allowed
from trdl.safeguards.periods import PERIODS, effective_periods, holdout_lock_start, resolve_period

FORMAT = 2
LIMIT = 100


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
    rows: pl.DataFrame, following: dict[dt.date, dt.date], limit: int = LIMIT
) -> pl.DataFrame:
    """Freeze the universe at the previous close. SPY is a comparison series only."""
    eligible = (
        (pl.col("type") == "CS")
        & (pl.col("close") > 5)
        & (pl.col("mdv20_usd") >= 25e6)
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
        .filter(pl.int_range(pl.len()).over(["session", "benchmark"]) < limit)
        .select(
            pl.col("session").replace_strict(following).alias("session"),
            "sid",
            "ticker",
            pl.col("close").alias("previous"),
            pl.col("mdv20_usd").alias("mdv"),
            (pl.col("adv20_sh_sa") * pl.col("S")).round(6).alias("adv"),
        )
        .sort("session", "ticker")
    )


def universes(store: Store, days: list[dt.date]) -> Iterator[tuple[dt.date, pl.DataFrame]]:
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
            chunk.bars.select("sid", "session", "ticker"), on=["sid", "session"]
        )
        prior = prior_universe(
            with_pit_attrs(frame, chunk.attrs),
            {d: following[d] for d in chunk.sessions if d in following},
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


def _paths(settings: Settings, day: dt.date) -> tuple[Path, Path]:
    guard(day)
    root = settings.ensure_writable(settings.data_dir / "cache" / "intraday" / str(day.year))
    return root / f"{day}.parquet", root / f"{day}.json"


def _source(settings: Settings, day: dt.date) -> tuple[Path, dict]:
    src = find_minute_file(day, minute_roots(settings))
    stat = src.stat()
    return src, dict(path=str(src), size=stat.st_size, mtime=stat.st_mtime_ns)


def inspect_day(settings: Settings, day: dt.date, snapshot: str) -> dict:
    path, side = _paths(settings, day)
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
    path, side = _paths(settings, day)
    records = prior.drop("session").to_dicts()
    try:
        cached = inspect_day(settings, day, snapshot)
        if cached["universe"] == records:
            return cached
    except (ValueError, KeyError, OSError):
        pass
    src, source = _source(settings, day)
    data = minute_slice(settings, day, prior["ticker"].to_list())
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
        sha256=sha256_file(src),
        parquet_sha256=sha256_bytes(payload),
        rows=data.height,
    )
    if source != _source(settings, day)[1]:
        raise ValueError(f"source changed during read: {day}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(settings.data_dir).free - len(payload) < settings.min_free_gib * GIB:
        raise OSError("intraday build would exceed disk free-space floor")
    _atomic_write(path, payload, settings)
    _atomic_write(side, canonical_json(meta).encode(), settings)
    return meta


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
    snapshot = store.snapshot_hash()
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
