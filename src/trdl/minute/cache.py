"""Per-day regular-minute Parquet cache with LRU cap and disk floor (M5 spec §4).

Layout: `data/cache/minutes/YYYY/YYYY-MM-DD.parquet` (all tickers, regular minutes only,
sorted by (ticker, minute_idx), zstd, row groups of 50k rows) and `index.json`.

Invariants:
- Read-only on the source minute files; every write goes under `data_dir` (raw-root guard).
- Key = (source file sha256, `CACHE_FORMAT`). The index also stores the source size and
  mtime so the sha is recomputed only when those change. A cache file that is missing, has
  the wrong size or fails to parse is rebuilt from the source.
- The index is read-modify-written under an exclusive `fcntl` lock on `index.lock` and
  replaced atomically (unique temp file + `os.replace`); cache files are written the same way,
  so concurrent processes leave a valid index and valid files.
- Eviction: oldest `last_access` first, while the cache exceeds `minute_cache_gib` or free
  disk is below `min_free_gib`. If the floor cannot be kept even with an empty cache, the day
  is served from memory without being cached.
- The cache is ticker-keyed (independent of identity versions). sid mapping happens at read
  time (`MinuteSource.for_session`) through the point-in-time `ticker_map`.
- `ts_utc` is not stored (derivable): frames returned carry it, recomputed from the session
  and `minute_idx` through the tz database. Prices are raw.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import io
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings, load_settings
from trdl.data.paths import DataPaths
from trdl.hashing import sha256_file
from trdl.minute.read import (
    OUT_COLUMNS,
    MinuteFileMissing,
    find_minute_file,
    minute_roots,
    read_minute_file,
    regular_minutes,
)
from trdl.minute.sessions import ET, RTH_OPEN

CACHE_FORMAT = 1
ROW_GROUP_ROWS = 50_000
MAX_WORKERS = 2  # 8 GB RAM: at most two day files resident in parallel
GIB = 2**30
CACHED_COLUMNS = tuple(c for c in OUT_COLUMNS if c != "ts_utc")

FreeBytes = Callable[[Path], int]


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="microseconds")


def _atomic_write(path: Path, data: bytes, settings: Settings) -> None:
    """Unique temp file in the target dir + fsync + `os.replace` (safe across processes)."""
    target = settings.ensure_writable(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def add_ts_utc(frame: pl.DataFrame, session: dt.date) -> pl.DataFrame:
    """Recompute `ts_utc` from `minute_idx` (09:30 ET of `session` + minutes) and put the
    columns in `OUT_COLUMNS` order."""
    open_et = dt.datetime.combine(session, RTH_OPEN, tzinfo=ET)
    open_utc = open_et.astimezone(dt.UTC)
    base = pl.lit(open_utc).cast(pl.Datetime("ns", "UTC"))
    ts = base + pl.duration(minutes=pl.col("minute_idx").cast(pl.Int64))
    ts = ts.cast(pl.Datetime("ns", "UTC"))
    return frame.with_columns(ts.alias("ts_utc")).select(OUT_COLUMNS)


def encode_day(frame: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    frame.select(CACHED_COLUMNS).sort("ticker", "minute_idx").write_parquet(
        buf, compression="zstd", statistics=True, row_group_size=ROW_GROUP_ROWS
    )
    return buf.getvalue()


@dataclass(frozen=True)
class CacheStatus:
    sessions: int
    bytes: int
    cap_bytes: int
    free_bytes: int
    min_free_bytes: int


class MinuteCache:
    """The on-disk cache. `get(session)` returns the regular minutes of one session."""

    def __init__(
        self,
        settings: Settings,
        *,
        roots: Sequence[Path] | None = None,
        cap_bytes: int | None = None,
        free_bytes: FreeBytes | None = None,
    ) -> None:
        self.settings = settings
        self.dir = DataPaths.from_settings(settings).minute_cache
        self.roots = tuple(roots) if roots is not None else minute_roots(settings)
        self.cap_bytes = (
            int(cap_bytes) if cap_bytes is not None else int(settings.minute_cache_gib * GIB)
        )
        self.min_free_bytes = int(settings.min_free_gib * GIB)
        self._free_bytes = free_bytes or (lambda p: shutil.disk_usage(p).free)

    # ------------------------------------------------------------------ paths / index

    @property
    def index_path(self) -> Path:
        return self.dir / "index.json"

    def file_path(self, session: dt.date) -> Path:
        return self.dir / f"{session:%Y}" / f"{session:%Y-%m-%d}.parquet"

    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict[str, Any]]:
        """Exclusive lock; yields the index dict, which is written back atomically on exit."""
        self.settings.ensure_writable(self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / "index.lock", "a+") as lk:
            fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
            try:
                idx = self._read_index()
                before = json.dumps(idx, sort_keys=True)
                yield idx
                after = json.dumps(idx, sort_keys=True, indent=1) + "\n"
                if json.dumps(idx, sort_keys=True) != before:
                    _atomic_write(self.index_path, after.encode(), self.settings)
            finally:
                fcntl.flock(lk.fileno(), fcntl.LOCK_UN)

    def _read_index(self) -> dict[str, Any]:
        try:
            idx = json.loads(self.index_path.read_text())
            if not isinstance(idx, dict) or not isinstance(idx.get("entries"), dict):
                raise ValueError
        except (FileNotFoundError, ValueError):
            idx = {"entries": {}}
        idx["cache_format"] = CACHE_FORMAT
        return idx

    def entries(self) -> dict[str, dict[str, Any]]:
        return dict(self._read_index()["entries"])

    # ------------------------------------------------------------------ lookup

    def _source(self, session: dt.date, entry: dict[str, Any] | None) -> tuple[Path, str]:
        """Source path and sha256 (reused from `entry` when path, size and mtime match)."""
        src = find_minute_file(session, self.roots)
        st = src.stat()
        if (
            entry is not None
            and entry.get("src") == str(src)
            and entry.get("src_size") == st.st_size
            and entry.get("src_mtime_ns") == st.st_mtime_ns
        ):
            return src, str(entry["src_sha256"])
        return src, sha256_file(src)

    def _load_valid(self, session: dt.date, entry: dict[str, Any], sha: str) -> pl.DataFrame | None:
        if entry.get("src_sha256") != sha or entry.get("format") != CACHE_FORMAT:
            return None
        p = self.file_path(session)
        try:
            if p.stat().st_size != entry.get("bytes"):
                return None
            return pl.read_parquet(p)
        except Exception:  # missing, truncated, corrupt -> rebuild
            return None

    def get(self, session: dt.date) -> tuple[pl.DataFrame, str]:
        """Regular minutes of `session` (`OUT_COLUMNS`, sorted by ticker, minute_idx) and the
        source sha256. Hit: read the cache file; miss/stale/corrupt: read the source, cache."""
        key = session.isoformat()
        entry = self.entries().get(key)
        src, sha = self._source(session, entry)
        if entry is not None:
            df = self._load_valid(session, entry, sha)
            if df is not None:
                with self._locked() as idx:
                    e = idx["entries"].get(key)
                    if e is not None and e.get("src_sha256") == sha:
                        e["last_access"] = _now()
                return add_ts_utc(df, session), sha
        frame = regular_minutes(read_minute_file(src), session)
        self._store(session, frame, src, sha)
        return frame, sha

    def _store(self, session: dt.date, frame: pl.DataFrame, src: Path, sha: str) -> None:
        data = encode_day(frame)
        key = session.isoformat()
        st = src.stat()
        with self._locked() as idx:
            ents = idx["entries"]
            ents.pop(key, None)
            self._evict(ents, need=len(data))
            if not self._fits(ents, len(data)):
                self._unlink(session)  # stale file of an old entry, if any
                return
            _atomic_write(self.file_path(session), data, self.settings)
            now = _now()
            ents[key] = {
                "session": key,
                "bytes": len(data),
                "src": str(src),
                "src_size": st.st_size,
                "src_mtime_ns": st.st_mtime_ns,
                "src_sha256": sha,
                "format": CACHE_FORMAT,
                "created": now,
                "last_access": now,
            }

    # ------------------------------------------------------------------ eviction

    def _free(self) -> int:
        probe = self.dir if self.dir.exists() else self.settings.data_dir
        return int(self._free_bytes(probe))

    def _fits(self, ents: dict[str, dict[str, Any]], need: int) -> bool:
        total = sum(int(e["bytes"]) for e in ents.values())
        return total + need <= self.cap_bytes and self._free() - need >= self.min_free_bytes

    def _unlink(self, session: dt.date) -> None:
        with contextlib.suppress(FileNotFoundError):
            self.settings.ensure_writable(self.file_path(session)).unlink()

    def _evict(self, ents: dict[str, dict[str, Any]], need: int = 0) -> list[str]:
        """Evict oldest `last_access` (ties: session) until `need` more bytes fit."""
        evicted = []
        order = sorted(ents, key=lambda k: (ents[k]["last_access"], k))
        for k in order:
            if self._fits(ents, need):
                break
            self._unlink(dt.date.fromisoformat(k))
            del ents[k]
            evicted.append(k)
        return evicted

    def prune(self) -> list[str]:
        """Enforce cap and disk floor; drop entries whose file is missing/wrong size and
        delete stray cache files not in the index. Returns the evicted sessions."""
        with self._locked() as idx:
            ents = idx["entries"]
            gone = []
            for k in sorted(ents):
                p = self.file_path(dt.date.fromisoformat(k))
                if not p.is_file() or p.stat().st_size != ents[k]["bytes"]:
                    del ents[k]
                    gone.append(k)
            gone += self._evict(ents)
            known = {self.file_path(dt.date.fromisoformat(k)) for k in ents}
            for p in sorted(self.dir.glob("*/*.parquet")):
                if p not in known:
                    self.settings.ensure_writable(p).unlink()
            return gone

    def status(self) -> CacheStatus:
        ents = self.entries()
        return CacheStatus(
            sessions=len(ents),
            bytes=sum(int(e["bytes"]) for e in ents.values()),
            cap_bytes=self.cap_bytes,
            free_bytes=self._free(),
            min_free_bytes=self.min_free_bytes,
        )


# ---------------------------------------------------------------------- sid mapping


class MinuteSource:
    """Candidate-day minute access for the engine (spec §6.3): one cache read per session."""

    def __init__(self, cache: MinuteCache) -> None:
        self.cache = cache
        self.read_log: list[tuple[dt.date, str]] = []  # (session, src_sha256) actually read

    def for_session(
        self, session: dt.date, sids: Iterable[str], ticker_map: pl.DataFrame
    ) -> dict[str, pl.DataFrame]:
        """Regular minutes of `session` per requested sid.

        `ticker_map` has `ticker, sid, start, end` (inclusive interval). A ticker maps to a sid
        only if its interval contains `session`; a sid reached by more than one ticker on that
        session is ambiguous (D-042) and omitted (the engine then uses the daily rule). Sids
        without minutes (or without a minute file for the session) are omitted."""
        want = sorted(set(sids))
        if not want:
            return {}
        tm = (
            ticker_map.filter(
                pl.col("sid").is_in(want)
                & (pl.col("start") <= session)
                & (pl.col("end") >= session)
            )
            .select("ticker", "sid")
            .unique()
        )
        tm = tm.filter(pl.len().over("sid") == 1)
        if tm.height == 0:
            return {}
        try:
            frame, sha = self.cache.get(session)
        except MinuteFileMissing:
            return {}
        self.read_log.append((session, sha))
        sub = frame.filter(pl.col("ticker").is_in(tm["ticker"].to_list())).join(
            tm, on="ticker", how="inner"
        )
        out: dict[str, pl.DataFrame] = {}
        for (sid,), g in sub.sort("sid", "minute_idx").group_by("sid", maintain_order=True):
            out[str(sid)] = g.select(OUT_COLUMNS)
        return out


# ---------------------------------------------------------------------- prefill / CLI


def _prefill_one(settings: Settings, session: dt.date) -> tuple[str, str]:
    cache = MinuteCache(settings)
    try:
        cache.get(session)
    except MinuteFileMissing:
        return session.isoformat(), "missing"
    return session.isoformat(), "ok"


def prefill(
    settings: Settings, sessions: Sequence[dt.date], workers: int = MAX_WORKERS
) -> dict[str, str]:
    """Warm the cache for `sessions` with at most `MAX_WORKERS` processes."""
    n = max(1, min(int(workers), MAX_WORKERS))
    if n == 1:
        return dict(_prefill_one(settings, s) for s in sessions)
    # Secrets never cross the process boundary (and `Secret` refuses to pickle).
    bare = replace(
        settings, massive_api_key=None, massive_s3_access_key=None, massive_s3_secret_key=None
    )
    # Forking a process after Polars starts its thread pool can deadlock on Linux.
    # Use fresh workers, as in the evaluation runner.
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as ex:
        return dict(ex.map(_prefill_one, [bare] * len(sessions), sessions))


def _calendar_sessions(settings: Settings, lo: dt.date, hi: dt.date) -> list[dt.date]:
    cal = pl.read_parquet(DataPaths.from_settings(settings).calendar)
    return sorted(d for d in cal["session"].to_list() if lo <= d <= hi)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trdl.minute.cache")
    ap.add_argument("--from", dest="lo", type=dt.date.fromisoformat)
    ap.add_argument("--to", dest="hi", type=dt.date.fromisoformat)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--prune", action="store_true")
    a = ap.parse_args(argv)
    settings = load_settings()
    cache = MinuteCache(settings)
    if a.prune:
        print(f"evicted: {len(cache.prune())}")
    if a.lo and a.hi:
        res = prefill(settings, _calendar_sessions(settings, a.lo, a.hi), a.workers)
        print(f"prefill: {sum(v == 'ok' for v in res.values())} ok, "
              f"{sum(v != 'ok' for v in res.values())} missing")  # fmt: skip
    if a.status or not (a.prune or (a.lo and a.hi)):
        s = cache.status()
        print(
            f"sessions={s.sessions} size={s.bytes / GIB:.2f} GiB cap={s.cap_bytes / GIB:.2f} GiB "
            f"free={s.free_bytes / GIB:.1f} GiB floor={s.min_free_bytes / GIB:.1f} GiB"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
