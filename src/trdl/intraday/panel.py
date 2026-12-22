"""Read verified day shards and cache completed feature panels by execution schedule."""

from __future__ import annotations

import datetime as dt
import io
import json
import shutil
from collections.abc import Sequence
from itertools import groupby

import polars as pl

from trdl.config import Settings
from trdl.data.store import Store
from trdl.hashing import canonical_json, sha256_bytes, sha256_file, sha256_json
from trdl.intraday.data import UNREAD, _paths, dev_days, guard, inspect_day
from trdl.intraday.signals import Rule, execution, snapshot
from trdl.minute.cache import GIB, _atomic_write
from trdl.minute.sessions import n_regular_minutes


def load_day(
    settings: Settings, day: dt.date, manifest: str, universe: str = "liquid"
) -> tuple[pl.DataFrame, list[dict]]:
    meta = inspect_day(settings, day, manifest, universe)
    return pl.read_parquet(_paths(settings, day, universe)[0]), meta["universe"]


def features(
    settings: Settings, day: dt.date, cutoff: int, universe: str = "liquid"
) -> pl.DataFrame:
    guard(day)
    if cutoff > n_regular_minutes(day):
        raise ValueError("snapshot follows the session close")
    frame, names = load_day(settings, day, Store(settings).snapshot_hash(UNREAD), universe)
    return snapshot(frame, names, cutoff)


def _year(
    settings: Settings, days: Sequence[dt.date], manifest: str, rule: Rule
) -> tuple[pl.DataFrame, list[dict]]:
    records = []
    for day in days:
        meta = inspect_day(settings, day, manifest, rule.universe)
        records.append(
            {
                key: meta[key]
                for key in ("day", "source", "sha256", "universe_hash", "parquet_sha256")
            }
        )
    # Execution columns are joined on the left only after the feature cutoff.
    exits = [rule.direction, rule.stop_range, rule.target_range, rule.halt_haircut]
    plain = exits[1:] == [None] * 3
    key = sha256_json([2, manifest, records, rule.cutoff, rule.leave, None if plain else exits])
    root = settings.ensure_writable(settings.data_dir / "cache" / "intraday" / "panels")
    tag = rule.universe + ("" if plain else "-" + sha256_json(exits)[:8])
    target = root / f"{days[0].year}-{tag}-{rule.cutoff}-{rule.leave}.parquet"
    side = target.with_suffix(".json")
    if side.is_file() and target.is_file():
        try:
            stamp = json.loads(side.read_text())
            if stamp["key"] == key and sha256_file(target) == stamp["sha"]:
                return pl.read_parquet(target), records
        except (KeyError, ValueError):
            pass
    frames = []
    for day, record in zip(days, records, strict=True):
        if rule.leave >= n_regular_minutes(day):
            continue
        path, meta_path = _paths(settings, day, rule.universe)
        payload = path.read_bytes()
        names = json.loads(meta_path.read_text())["universe"]
        if (
            sha256_bytes(payload) != record["parquet_sha256"]
            or sha256_json(names) != record["universe_hash"]
        ):
            raise ValueError(f"intraday cache changed while reading {day}")
        minutes = pl.read_parquet(io.BytesIO(payload))
        signals = snapshot(minutes, names, rule.cutoff)
        ranges = {r["ticker"]: r["day_range"] for r in names if r.get("day_range")}
        fills = execution(minutes, rule.enter, rule.leave, rule, ranges)
        frames.append(
            signals.join(fills, on="ticker", how="left", validate="1:1").with_columns(
                session=pl.lit(day)
            )
        )
    if not frames:
        return pl.DataFrame(), records
    panel = pl.concat(frames, rechunk=True).sort("session", "sid")
    buf = io.BytesIO()
    panel.write_parquet(buf, compression="zstd")
    data = buf.getvalue()
    if shutil.disk_usage(settings.data_dir).free > settings.min_free_gib * GIB + len(data):
        _atomic_write(target, data, settings)
        _atomic_write(
            side, canonical_json(dict(key=key, sha=sha256_bytes(data))).encode(), settings
        )
    return panel, records


def load_panel(settings: Settings, rule: Rule) -> tuple[list[dt.date], pl.DataFrame, dict]:
    store = Store(settings)
    days = dev_days(store)
    if len(days) < 2:
        raise ValueError("no usable development sessions")
    manifest = store.snapshot_hash(UNREAD)
    parts = []
    sources = []
    # The first day of the archive has no prior session. Retain it as cash.
    for _, group in groupby([d for d in days if d != store.sessions()[0]], key=lambda d: d.year):
        panel, records = _year(settings, list(group), manifest, rule)
        sources.extend(records)
        if panel.height:
            parts.append(panel)
    if not parts:
        raise ValueError("no eligible stock snapshots")
    return days, pl.concat(parts, rechunk=True), dict(daily=manifest, minutes=sources)
