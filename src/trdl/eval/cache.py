"""Evaluator disk cache (M3 spec §7): engine inputs per year chunk and
`prepare()` panels, as Parquet under `data/cache/{inputs,panel}/` (never under raw root).

Two layers, both keyed by sha256 of a canonical-JSON payload:

* **inputs** (strategy independent): the strategy frame `SimInputs.frame` of one store chunk
  (adjusted bars + `bars.features` + point-in-time attributes, warm-up included), its applied
  corporate actions, flags and data counts. Key = data fingerprint (the `_manifest.json`
  sha256 of every file the store reads: calendar, bars, identity, reference — NOT unrelated
  derived files such as EDGAR tables, whose rebuilds would otherwise invalidate the whole
  cache; panels add `edgar/` since event functions read it), chunk window (year, own
  sessions, warm-up sessions), feature knobs (`feature_window_bars`,
  `feature_max_span_sessions`, `dividend_min_factor`) and a fingerprint of the source code
  that builds them. The rule's warm-up enters through the warm-up window.
* **panel** (DSL rules only): `CompiledStrategy.prepare[_with_state]` output for one chunk.
  Key = the inputs key ingredients + `rule_body_hash` + the values of the params that feed a
  panel node (`panel_param_names`) + the DSL code fingerprint. A param used only by exit
  percentages, `max_hold`, fixed/risk sizing amounts or portfolio keys never enters the key,
  so changing it reuses the cached panel.

Invariants.

* **Same results with or without the cache.** A miss computes the chunk exactly as the engine
  would (`Store._load_chunk` → `SimInputs.from_chunk`) and then serves the SAME object path as
  a hit (`CachedChunk`), so hits and misses feed the engine identical frames. The engine's
  `SimInputs.from_chunk` re-derives the panel and PIT attributes from the cached frame
  (tested equal to the uncached inputs).
* **Holdout guard first.** `CachingStore.iter_chunks` runs `Store._guard` (holdout lock, dirty
  tree, data end) before any cache lookup, exactly like `Store.iter_chunks`.
* **Fail closed.** A key mismatch recomputes; an unreadable / truncated / inconsistent entry
  is deleted, recomputed and reported with a `CacheWarning`. Entries are written to a temp
  dir and renamed into place (atomic; concurrent workers never see partial entries).
* **Bounded.** After each write, least-recently-used entries are evicted until the total size
  is ≤ `max_bytes`; nothing is written when free disk would drop below the D-053 floor.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import functools
import hashlib
import importlib
import json
import os
import secrets
import shutil
import time
import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import EngineConfig, Settings
from trdl.data.store import Chunk, ChunkStats, Store, StoreError
from trdl.engine.bars import FEATURE_COLUMNS
from trdl.engine.engine import SimInputs
from trdl.hashing import sha256_json
from trdl.safeguards.runlog import CodeVersion
from trdl.strategies.panel import PanelContext

CACHE_VERSION = 1
KINDS = ("inputs", "panel")
DEFAULT_MAX_BYTES = 6 * 2**30
"""Default size cap (6 GiB): about four full research-sample input sets."""
MIN_FREE_GIB_DEFAULT = 20.0  # D-053 disk floor (used if Settings has no `min_free_gib`)
STALE_TMP_SECONDS = 3600
_COMPRESSION = "lz4"  # ~3x faster to write than zstd, 1.5x larger; reads are similar

INPUT_MODULES: tuple[str, ...] = (
    "trdl.data.store",
    "trdl.data.identity",
    "trdl.engine.bars",
    "trdl.engine.engine",
    "trdl.eval.cache",
)
PANEL_MODULES: tuple[str, ...] = (
    *INPUT_MODULES,
    "trdl.dsl",
    "trdl.strategies.panel",
    "trdl.edgar",  # event / XBRL / CIK / SIC readers compute panel columns (D-069 M-4)
    "trdl.data",  # data readers (store, identity, reference, paths)
)


INPUT_DATA_PREFIXES: tuple[str, ...] = (
    "calendar.parquet",
    "bars_raw/",
    "bars_rth/",
    "identity/",
    "reference/",
)
PANEL_DATA_PREFIXES: tuple[str, ...] = (*INPUT_DATA_PREFIXES, "edgar/")


def data_fingerprint(store: Store, prefixes: Sequence[str]) -> str:
    """sha256 of the manifest entries (path → sha256) under `prefixes`: changes iff a file the
    cached result depends on was rebuilt."""
    from trdl.data.paths import read_manifest

    files = read_manifest(store.paths)["files"]
    if not files:
        raise StoreError(f"no data manifest: {store.paths.manifest}")
    return sha256_json({k: v for k, v in sorted(files.items()) if k.startswith(tuple(prefixes))})


class CacheWarning(UserWarning):
    """A cache entry was unreadable or inconsistent and has been recomputed."""


@functools.cache
def code_fingerprint(modules: tuple[str, ...]) -> str:
    """sha256 over the source bytes of `modules` (a package contributes every `.py` below it),
    so a code change invalidates every entry built by the old code."""
    h = hashlib.sha256()
    for name, f in fingerprint_files(modules):
        h.update(f"{name}:{f.name}:".encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def fingerprint_files(modules: Sequence[str]) -> list[tuple[str, Path]]:
    """`(module, file)` pairs `code_fingerprint` hashes, in hashing order."""
    out: list[tuple[str, Path]] = []
    for name in modules:
        mod = importlib.import_module(name)
        file = Path(mod.__file__ or "")
        files = sorted(file.parent.rglob("*.py")) if file.name == "__init__.py" else [file]
        out += [(name, f) for f in files]
    return out


# --------------------------------------------------------------------------- disk store


def _dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


class DiskCache:
    """Key → directory of Parquet files + `meta.json` (written last), LRU-evicted by size."""

    def __init__(self, root: Path, settings: Settings, *, max_bytes: int = DEFAULT_MAX_BYTES):
        if max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        self.root = settings.ensure_writable(Path(root))
        self.max_bytes = int(max_bytes)
        self.min_free_bytes = int(
            float(getattr(settings, "min_free_gib", MIN_FREE_GIB_DEFAULT)) * 2**30
        )

    @classmethod
    def from_settings(
        cls, settings: Settings, *, root: Path | None = None, max_bytes: int = DEFAULT_MAX_BYTES
    ) -> DiskCache:
        return cls(root or settings.data_dir / "cache", settings, max_bytes=max_bytes)

    def entry(self, kind: str, key: str) -> Path:
        if kind not in KINDS:
            raise ValueError(f"unknown cache kind {kind!r}")
        return self.root / kind / key[:2] / key

    # ------------------------------------------------------------------ read
    def get(self, kind: str, key: str) -> tuple[dict[str, pl.DataFrame], dict[str, Any]] | None:
        """Frames + meta of a complete entry, or None (absent / corrupt → deleted + warning)."""
        d = self.entry(kind, key)
        meta_path = d / "meta.json"
        try:
            meta = json.loads(meta_path.read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            return self._corrupt(d, f"meta.json unreadable: {exc}")
        try:
            if meta.get("key") != key or meta.get("version") != CACHE_VERSION:
                return self._corrupt(d, "meta.json does not match its key")
            frames: dict[str, pl.DataFrame] = {}
            for name, info in sorted(meta["files"].items()):
                p = d / f"{name}.parquet"
                if p.stat().st_size != info["bytes"]:
                    return self._corrupt(d, f"{name}.parquet has the wrong size")
                df = pl.read_parquet(p)
                if df.height != info["rows"] or df.columns != info["columns"]:
                    return self._corrupt(d, f"{name}.parquet rows/columns differ from meta")
                frames[name] = df
        except FileNotFoundError:  # evicted by a concurrent process between list and read
            return None
        except Exception as exc:  # noqa: BLE001 - any unreadable file → recompute
            return self._corrupt(d, f"{type(exc).__name__}: {exc}")
        with contextlib.suppress(OSError):
            os.utime(meta_path)  # LRU stamp
        return frames, meta

    def _corrupt(self, d: Path, why: str) -> None:
        warnings.warn(f"cache entry {d.name[:12]}… ({d.parent.parent.name}) is corrupt, "
                      f"recomputing: {why}", CacheWarning, stacklevel=3)  # fmt: skip
        shutil.rmtree(d, ignore_errors=True)
        return None

    # ------------------------------------------------------------------ write
    def put(
        self,
        kind: str,
        key: str,
        frames: Mapping[str, pl.DataFrame],
        meta: Mapping[str, Any] | None = None,
    ) -> bool:
        """Write an entry atomically; False if skipped (disk floor, or already present)."""
        d = self.entry(kind, key)
        if (d / "meta.json").is_file():
            return False
        est = sum(int(f.estimated_size()) for f in frames.values())
        d.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(d.parent).free - est < self.min_free_bytes:
            warnings.warn("cache write skipped: free disk would drop below the floor",
                          CacheWarning, stacklevel=2)  # fmt: skip
            return False
        tmp = d.parent / f".tmp-{key}-{os.getpid()}-{secrets.token_hex(4)}"
        tmp.mkdir()
        try:
            files: dict[str, Any] = {}
            for name, df in sorted(frames.items()):
                p = tmp / f"{name}.parquet"
                df.write_parquet(p, compression=_COMPRESSION, statistics=False)
                files[name] = {"bytes": p.stat().st_size, "rows": df.height,
                               "columns": df.columns}  # fmt: skip
            body = {"version": CACHE_VERSION, "key": key, "kind": kind, "files": files,
                    "meta": dict(meta or {})}  # fmt: skip
            (tmp / "meta.json").write_text(json.dumps(body, sort_keys=True, default=str))
            try:
                os.rename(tmp, d)
            except OSError:  # a concurrent writer won; its entry is equivalent
                shutil.rmtree(tmp, ignore_errors=True)
                return False
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        self.evict()
        return True

    # ------------------------------------------------------------------ housekeeping
    def entries(self, kind: str | None = None) -> list[tuple[Path, int, float]]:
        """`(dir, bytes, last_used)` of complete entries, oldest use first."""
        out = []
        for k in (kind,) if kind else KINDS:
            base = self.root / k
            if not base.is_dir():
                continue
            for meta in base.glob("*/*/meta.json"):
                try:
                    out.append((meta.parent, _dir_size(meta.parent), meta.stat().st_mtime))
                except FileNotFoundError:
                    continue
        return sorted(out, key=lambda e: (e[2], e[0].name))

    def evict(self) -> int:
        """Drop stale temp dirs and least-recently-used entries until size ≤ cap. Returns the
        number of entries removed."""
        now = time.time()
        for k in KINDS:
            for tmp in (self.root / k).glob("*/.tmp-*"):
                try:
                    if now - tmp.stat().st_mtime > STALE_TMP_SECONDS:
                        shutil.rmtree(tmp, ignore_errors=True)
                except FileNotFoundError:
                    continue
        ents = self.entries()
        total = sum(e[1] for e in ents)
        removed = 0
        for d, size, _ in ents:
            if total <= self.max_bytes:
                break
            shutil.rmtree(d, ignore_errors=True)
            total -= size
            removed += 1
        return removed

    def size(self, kind: str | None = None) -> int:
        return sum(e[1] for e in self.entries(kind))

    def clear(self, kind: str | None = None) -> int:
        n = 0
        for d, _, _ in self.entries(kind):
            shutil.rmtree(d, ignore_errors=True)
            n += 1
        return n


# --------------------------------------------------------------------------- inputs layer


@dataclasses.dataclass(frozen=True)
class FeatureKnobs:
    """EngineConfig fields that shape the engine inputs (everything else is cost/fill/sizing)."""

    window_bars: int
    max_span_sessions: int
    dividend_min_factor: float

    @classmethod
    def of(cls, cfg: EngineConfig) -> FeatureKnobs:
        return cls(cfg.feature_window_bars, cfg.feature_max_span_sessions, cfg.dividend_min_factor)


@dataclasses.dataclass(frozen=True)
class CachedChunk(Chunk):
    """A `Chunk` served from the cache. `bars` is the cached strategy frame (adjusted bars +
    features + PIT attributes, sorted by (session, sid)); `features()` returns its
    `FEATURE_COLUMNS` instead of recomputing them. `SimInputs.from_chunk` on it equals
    `SimInputs.from_chunk` on the original chunk."""

    knobs: FeatureKnobs

    def features(self, *, window_bars: int = 20, max_span_sessions: int = 30) -> pl.DataFrame:
        if (window_bars, max_span_sessions) != (self.knobs.window_bars,
                                                self.knobs.max_span_sessions):  # fmt: skip
            raise StoreError("cached chunk built with other feature knobs")
        return self.bars.select(FEATURE_COLUMNS)


def _window(sessions: Sequence[Any]) -> list[Any] | None:
    return [sessions[0], sessions[-1], len(sessions)] if sessions else None


class CachingStore(Store):
    """`Store` whose `iter_chunks` serves year chunks from the inputs cache (see module doc).
    `stats` counts `inputs_hit` / `inputs_miss`."""

    def __init__(
        self,
        settings: Settings,
        cache: DiskCache,
        cfg: EngineConfig,
        *,
        code_version: Callable[[], CodeVersion] | None = None,
    ) -> None:
        super().__init__(settings, code_version=code_version)
        self.cache = cache
        self.knobs = FeatureKnobs.of(cfg)
        self._cfg = cfg
        self.stats: Counter[str] = Counter()

    def chunk_key(
        self, snapshot: str, year: int, own: Sequence[Any], warm: Sequence[Any], min_factor: float
    ) -> str:
        return sha256_json(
            {
                "kind": "inputs",
                "version": CACHE_VERSION,
                "code": code_fingerprint(INPUT_MODULES),
                "snapshot": snapshot,
                "year": year,
                "own": _window(own),
                "warm": _window(warm),
                "knobs": dataclasses.asdict(
                    dataclasses.replace(self.knobs, dividend_min_factor=min_factor)
                ),
            }
        )

    def iter_chunks(  # type: ignore[override]
        self,
        start: Any,
        end: Any,
        warmup_sessions: int,
        unlock: Any,
        strategy_hash: str | None,
        *,
        min_factor: float | None = None,
    ) -> Iterator[Chunk]:
        """As `Store.iter_chunks` (same guard, same year windows), served through the cache."""
        mf = self.knobs.dividend_min_factor if min_factor is None else min_factor
        s, e = self._guard(start, end, unlock, strategy_hash)
        if not isinstance(warmup_sessions, int) or warmup_sessions < 0:
            raise StoreError("warmup_sessions must be a non-negative int")
        snapshot = data_fingerprint(self, INPUT_DATA_PREFIXES)
        cal = self._calendar
        for year in range(s.year, e.year + 1):
            lo, hi = max(s, dt.date(year, 1, 1)), min(e, dt.date(year, 12, 31))
            idx = [i for i, d in enumerate(cal) if lo <= d <= hi]
            if not idx:
                continue
            own = cal[idx[0] : idx[-1] + 1]
            warm = cal[max(0, idx[0] - warmup_sessions) : idx[0]]
            yield self._cached_chunk(snapshot, year, lo, hi, own, warm, mf)

    def iter_inputs(
        self,
        start: Any,
        end: Any,
        warmup_sessions: int,
        unlock: Any,
        strategy_hash: str | None,
        *,
        cfg: EngineConfig,
        delisted: Mapping[str, dt.date],
        successors: Mapping[str, str],
        uncertain_sids: frozenset[str],
    ) -> Iterator[tuple[SimInputs, dict[str, int]]]:
        """Engine `InputSource` (D-058): `iter_chunks` (guard first) turned into `SimInputs`
        straight from the cached frame (`SimInputs.from_frame`), skipping `from_chunk`'s
        feature join and as-of attribute join; equal to `from_chunk` on the chunk."""
        for ch in self.iter_chunks(
            start, end, warmup_sessions, unlock, strategy_hash, min_factor=cfg.dividend_min_factor
        ):
            counts = dataclasses.asdict(ch.stats)
            counts["corp_action_flags"] = ch.flags.height
            inputs = SimInputs.from_frame(
                ch.bars,
                sessions=ch.sessions,
                warmup=ch.warmup,
                actions=ch.actions,
                attrs=ch.attrs,
                delisted=delisted,
                successors=successors,
                uncertain_sids=uncertain_sids,
            )
            del ch
            yield inputs, counts

    def _cached_chunk(
        self,
        snapshot: str,
        year: int,
        lo: Any,
        hi: Any,
        own: tuple[Any, ...],
        warm: tuple[Any, ...],
        min_factor: float,
    ) -> CachedChunk:
        key = self.chunk_key(snapshot, year, own, warm, min_factor)
        got = self.cache.get("inputs", key)
        if got is not None:
            self.stats["inputs_hit"] += 1
            frames, meta = got
            stats = ChunkStats(**meta["meta"]["stats"])
        else:
            self.stats["inputs_miss"] += 1
            chunk = self._load_chunk(year, lo, hi, own, warm, min_factor)
            cfg = dataclasses.replace(self._cfg, dividend_min_factor=min_factor)
            inputs = SimInputs.from_chunk(chunk, cfg)
            assert inputs.frame is not None
            frames = {"frame": inputs.frame, "actions": chunk.actions, "flags": chunk.flags}
            stats = chunk.stats
            self.cache.put("inputs", key, frames, {"stats": dataclasses.asdict(stats)})
            del chunk, inputs
        return CachedChunk(
            year=year,
            start=lo,
            end=hi,
            sessions=own,
            warmup=warm,
            bars=frames["frame"],
            actions=frames["actions"],
            flags=frames["flags"],
            stats=stats,
            attrs=self._attrs,
            knobs=dataclasses.replace(self.knobs, dividend_min_factor=min_factor),
        )


# --------------------------------------------------------------------------- panel layer


def panel_param_names(strategy: Any) -> frozenset[str]:
    """Params of a `CompiledStrategy` whose value can change `prepare()` output.

    A param is EXCLUDED only if every reference to it sits in a slot the panel never reads:
    constant-fraction stop/target/trailing legs, `max_hold`, the sizing amount of
    fixed/equal/risk sizing, portfolio keys. Everything else (universe, entry, rank/top,
    `exit.when`, price-form exit legs, target_vol `using`/amount, unknown uses) is included —
    conservative: a wrong inclusion only costs a recompute."""
    from trdl.dsl import ast as A
    from trdl.dsl.canonical import desugar
    from trdl.dsl.parser import parse

    names = {k for k in strategy.report.resolved_params() if not k.startswith("_")}
    rule = desugar(parse(strategy.source_text))
    spec = strategy.exit_spec()

    def idents(*nodes: Any) -> set[str]:
        out: set[str] = set()
        for n in nodes:
            if n is not None:
                out |= {x.name for x in A.walk(n) if isinstance(x, A.Ident)}
        return out & names

    ex, size = rule.exit, rule.size
    quiet: list[Any] = [ex.max_hold, rule.portfolio]
    loud: list[Any] = [rule.universe, rule.entry, ex.when, size.using]
    for leg, price_form in (("stop", spec.uses_stop_dist), ("target", spec.uses_target_dist),
                            ("trailing", spec.uses_trail_dist)):  # fmt: skip
        (loud if price_form else quiet).append(getattr(ex, leg))
    (loud if size.kind == "target_vol" else quiet).append(size.amount)
    return frozenset(idents(*loud) | (names - idents(*quiet)))


def panel_identity(strategy: Any) -> dict[str, Any] | None:
    """What a DSL strategy's panel depends on besides the chunk (None: not cacheable)."""
    from trdl.dsl.strategy import CompiledStrategy

    if not isinstance(strategy, CompiledStrategy):
        return None
    params = dict(strategy.params)
    keep = panel_param_names(strategy)
    return {
        "rule_body_hash": strategy.rule_body_hash,
        "panel_params": {k: params[k] for k in sorted(keep)},
        "lookback_bars": strategy.lookback_bars,
        "warmup_sessions": strategy.warmup_sessions,
    }


class CachedPanelStrategy:
    """Wraps a `PanelStrategy`; `prepare` serves the panel from the cache. Identity (`name`,
    `version`, `rule_text`, `params` → `strategy_hash`), specs, `validate` and `state_exit`
    are the wrapped strategy's. `stats` counts `panel_hit` / `panel_miss`."""

    def __init__(
        self,
        inner: Any,
        cache: DiskCache,
        identity: Mapping[str, Any],
        *,
        snapshot: str,
        knobs: FeatureKnobs,
        stats: Counter[str],
    ) -> None:
        self.inner = inner
        self.cache = cache
        self._base = {
            "kind": "panel",
            "version": CACHE_VERSION,
            "code": code_fingerprint(PANEL_MODULES),
            "snapshot": snapshot,
            "knobs": dataclasses.asdict(knobs),
            "strategy": dict(identity),
        }
        self.stats = stats

    # identity / specs (delegated)
    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def version(self) -> str:
        return self.inner.version

    @property
    def rule_text(self) -> str:
        return self.inner.rule_text

    @property
    def warmup_sessions(self) -> int:
        return self.inner.warmup_sessions

    @property
    def params(self) -> Mapping[str, Any]:
        return self.inner.params

    def validate(self, cfg: EngineConfig) -> None:
        self.inner.validate(cfg)

    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        return self.inner.state_exit(held)

    def exit_spec(self) -> Any:
        return self.inner.exit_spec()

    def sizing_spec(self) -> Any:
        return self.inner.sizing_spec()

    def portfolio_spec(self) -> Any:
        return self.inner.portfolio_spec()

    def __getattr__(self, name: str) -> Any:  # display_name, rule_body_hash, …
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    def panel_key(self, ctx: PanelContext, frame_height: int, with_state: bool) -> str:
        return sha256_json(
            {
                **self._base,
                "ctx": [*(_window(ctx.sessions) or []), ctx.first_signal_session],
                "rows": frame_height,
                "with_state": with_state,
            }
        )

    def _cached(self, chunk: pl.DataFrame, ctx: PanelContext, with_state: bool) -> pl.DataFrame:
        key = self.panel_key(ctx, chunk.height, with_state)
        got = self.cache.get("panel", key)
        record = getattr(self.inner, "record_chunk_notes", None)
        if got is not None:
            self.stats["panel_hit"] += 1
            # fundamentals: a hit restores the chunk's data notes (set, not add)
            if callable(record):
                record(ctx, (got[1].get("meta") or {}).get("data_notes") or {})
            return got[0]["panel"]
        self.stats["panel_miss"] += 1
        fn = self.inner.prepare_with_state if with_state else self.inner.prepare
        panel = fn(chunk, ctx)
        notes = self.inner.chunk_notes(ctx) if callable(record) else {}
        self.cache.put("panel", key, {"panel": panel}, {"data_notes": notes})
        return panel

    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        return self._cached(chunk, ctx, False)


class CachedStatePanelStrategy(CachedPanelStrategy):
    """`CachedPanelStrategy` for strategies with `prepare_with_state` (stateful exits)."""

    def prepare_with_state(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        return self._cached(chunk, ctx, True)


def cached_panel_strategy(
    strategy: Any,
    cache: DiskCache,
    *,
    snapshot: str,
    knobs: FeatureKnobs,
    stats: Counter[str],
) -> Any:
    """`strategy` wrapped for panel caching, or unchanged if its panel is not cacheable."""
    identity = panel_identity(strategy)
    if identity is None:
        return strategy
    cls = (
        CachedStatePanelStrategy
        if hasattr(strategy, "prepare_with_state")
        else (CachedPanelStrategy)
    )
    return cls(strategy, cache, identity, snapshot=snapshot, knobs=knobs, stats=stats)


__all__ = [
    "CacheWarning",
    "CachedChunk",
    "CachedPanelStrategy",
    "CachingStore",
    "DiskCache",
    "FeatureKnobs",
    "cached_panel_strategy",
    "code_fingerprint",
    "panel_identity",
    "panel_param_names",
]
