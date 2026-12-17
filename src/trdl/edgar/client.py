"""SEC fair-access HTTP client with a verbatim on-disk cache (M4 spec §1).

Invariants:
- `User-Agent` is the validated `SEC_USER_AGENT` (D-015); it is never logged
  or printed (logs say `UA=<configured>`). Construction fails without it.
- Request starts are spaced by `1 / rps` (token bucket of capacity 1), so any half-open 1-s
  window holds at most `rps` starts; `rps ≤ sec_max_rps ≤ 10`. At most 2 requests in flight.
- Every network response body is stored verbatim (after transport decoding) with a `.sha256`
  sidecar and one `manifest.jsonl` line; writes are atomic (`.part` + rename). 200/404 bodies
  live at the canonical path `sec_raw/<host>/<path>`; other statuses at an audit name
  `<name>.http<status>.<UTC stamp>` (stored, never used as a cache hit).
- A canonical file whose sidecar verifies is never re-fetched or overwritten; `refresh=True`
  writes a new `as_of_YYYY-MM-DD/` slice next to it instead.
- The read-only mirror `$TRDL_RAW_ROOT/mirror/edgar/<host>/<path>` is consulted before
  the network; a verified hit is used in place and nothing is ever written under it.
- Disk guard: a download is refused (exit 3) if `free − Content-Length < min_free_gib`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import quote, urlsplit

from trdl.config import SEC_MAX_RPS_CEILING, Settings, sec_user_agent
from trdl.data.paths import DataPaths

log = logging.getLogger(__name__)

ALLOWED_HOSTS = frozenset({"www.sec.gov", "data.sec.gov"})
MIRROR_SUBDIR = Path("mirror/edgar")
THROTTLE_MARKER = b"Request Rate Threshold Exceeded"
MAX_TRIES = 6
MAX_BACKOFF_S = 64.0
THROTTLE_COOLDOWN_S = 600.0
MAX_THROTTLE_EVENTS = 3
MAX_CONCURRENT = 2
GIB = 1024**3
CACHEABLE_STATUSES = frozenset({200, 404})
_CHUNK = 1 << 20


class SecClientError(Exception):
    """Fatal SEC access problem; CLI maps it to `exit_code` (3 = data/disk/throttle)."""

    exit_code = 3


class SecDiskGuardError(SecClientError):
    """Download would leave less than `min_free_gib` free."""


class SecThrottleAbort(SecClientError):
    """SEC throttled us `MAX_THROTTLE_EVENTS` times in one run."""


class SecUrlError(SecClientError):
    """URL outside the allowed SEC hosts or not mappable to a safe local path."""


# ---- injectable layers ----------------------------------------------------------------------


class Response(Protocol):
    status: int
    headers: Mapping[str, str]  # lower-case keys

    def iter_bytes(self) -> Iterator[bytes]: ...

    def close(self) -> None: ...


class Transport(Protocol):
    def request(self, method: str, url: str, headers: Mapping[str, str]) -> Response: ...


class Clock(Protocol):
    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...

    def now_utc(self) -> dt.datetime: ...


class SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)

    def now_utc(self) -> dt.datetime:
        return dt.datetime.now(dt.UTC)


class _RequestsResponse:
    def __init__(self, r: object) -> None:
        self._r = r
        self.status: int = r.status_code  # type: ignore[attr-defined]
        self.headers = {k.lower(): v for k, v in r.headers.items()}  # type: ignore[attr-defined]

    def iter_bytes(self) -> Iterator[bytes]:
        # iter_content decodes Content-Encoding (gzip/deflate): body "after transport decoding".
        yield from self._r.iter_content(_CHUNK)  # type: ignore[attr-defined]

    def close(self) -> None:
        self._r.close()  # type: ignore[attr-defined]


class _SlotResponse:
    """Releases the client's concurrency slot exactly once, on `close()`."""

    def __init__(self, inner: Response, sem: threading.BoundedSemaphore) -> None:
        self._inner = inner
        self._sem: threading.BoundedSemaphore | None = sem
        self.status = inner.status
        self.headers = inner.headers

    def iter_bytes(self) -> Iterator[bytes]:
        return self._inner.iter_bytes()

    def close(self) -> None:
        try:
            self._inner.close()
        finally:
            if self._sem is not None:
                self._sem.release()
                self._sem = None


class RequestsTransport:
    """One `requests` connection pool, at most `MAX_CONCURRENT` connections."""

    def __init__(self, timeout: tuple[float, float] = (15.0, 300.0)) -> None:
        import requests
        from requests.adapters import HTTPAdapter

        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=1, pool_maxsize=MAX_CONCURRENT, pool_block=True)
        self._session.mount("https://", adapter)
        self._timeout = timeout

    def request(self, method: str, url: str, headers: Mapping[str, str]) -> Response:
        r = self._session.request(
            method, url, headers=dict(headers), stream=True, timeout=self._timeout
        )
        return _RequestsResponse(r)


class RateLimiter:
    """Token bucket of capacity 1: consecutive request starts are ≥ `1/rps` apart."""

    def __init__(self, rps: float, clock: Clock) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._next = float("-inf")
        self.rps = 0.0
        self.set_rate(rps)

    def set_rate(self, rps: float) -> None:
        if not 0 < rps <= SEC_MAX_RPS_CEILING:
            raise ValueError(f"rps must be in (0, {SEC_MAX_RPS_CEILING}]")
        self.rps = rps

    def acquire(self) -> None:
        with self._lock:
            now = self._clock.monotonic()
            start = max(now, self._next)
            self._next = start + 1.0 / self.rps
        self._clock.sleep(start - now)

    def pause(self, seconds: float) -> None:
        """Block all future request starts for `seconds` from now."""
        with self._lock:
            self._next = max(self._next, self._clock.monotonic() + seconds)


# ---- results / helpers ----------------------------------------------------------------------


@dataclass(frozen=True)
class FetchResult:
    url: str
    status: int
    path: Path  # absolute path of the stored (or mirrored) body
    source: str  # network | cache | local_mirror
    sha256: str
    bytes: int


def _read_sidecar(path: Path) -> str | None:
    side = path.with_name(path.name + ".sha256")
    if not side.is_file():
        return None
    parts = side.read_text().split()
    return parts[0].lower() if parts else None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _verified(path: Path) -> str | None:
    """sha256 if `path` and its sidecar exist and agree, else None."""
    if not path.is_file():
        return None
    expected = _read_sidecar(path)
    if expected is None:
        return None
    actual = _sha256_file(path)
    return actual if actual == expected else None


def url_relpath(url: str) -> Path:
    """`<host>/<url path>` with the query string (if any) encoded into the file name."""
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in ALLOWED_HOSTS:
        raise SecUrlError(f"not an allowed SEC https URL: {url}")
    segs = [s for s in parts.path.split("/") if s]
    if any(s in (".", "..") for s in segs):
        raise SecUrlError(f"unsafe URL path: {url}")
    if not segs or parts.path.endswith("/"):
        segs.append("index")
    if parts.query:
        segs[-1] = f"{segs[-1]}@{quote(parts.query, safe='')}"
    return Path(parts.hostname, *segs)


# ---- the client -----------------------------------------------------------------------------


class SecClient:
    """Fair-access, caching SEC client. Use `get(url)`; see module docstring for invariants."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: Transport | None = None,
        clock: Clock | None = None,
        free_bytes: Callable[[Path], int] | None = None,
        mirror_root: Path | None = None,
    ) -> None:
        self._ua = sec_user_agent(settings)  # raises ConfigError; value never logged
        self._settings = settings
        rps = settings.sec_max_rps
        if not 0 < rps <= SEC_MAX_RPS_CEILING:
            raise SecClientError(f"sec_max_rps must be in (0, {SEC_MAX_RPS_CEILING}]")
        self._clock = clock or SystemClock()
        self.limiter = RateLimiter(rps, self._clock)
        self._transport = transport or RequestsTransport()
        self._free_bytes = free_bytes or (lambda p: shutil.disk_usage(p).free)
        self._min_free = int(settings.min_free_gib * GIB)
        self.root = DataPaths.from_settings(settings).sec_raw
        self.mirror_root = mirror_root or settings.raw_root / MIRROR_SUBDIR
        self.manifest_path = self.root / "manifest.jsonl"
        self._sem = threading.BoundedSemaphore(MAX_CONCURRENT)
        self._mlock = threading.Lock()
        self._manifest_index: dict[str, tuple[int, str, str]] | None = None
        self.throttle_events = 0
        self.requests_sent = 0
        log.info("SEC client ready: rps=%s UA=<configured>", rps)

    # -- paths --

    def local_path(self, url: str) -> Path:
        return self.root / url_relpath(url)

    def mirror_path(self, url: str) -> Path:
        return self.mirror_root / url_relpath(url)

    def slice_path(self, url: str, as_of: dt.date) -> Path:
        p = self.local_path(url)
        return p.parent / f"as_of_{as_of.isoformat()}" / p.name

    # -- manifest --

    def _index(self) -> dict[str, tuple[int, str, str]]:
        if self._manifest_index is None:
            idx: dict[str, tuple[int, str, str]] = {}
            if self.manifest_path.is_file():
                with open(self.manifest_path) as f:
                    for line in f:
                        if line.strip():
                            m = json.loads(line)
                            idx[m["path"]] = (m["status"], m["sha256"], m["source"])
            self._manifest_index = idx
        return self._manifest_index

    def _record(self, entry: dict[str, object]) -> None:
        line = json.dumps(entry, sort_keys=True) + "\n"
        with self._mlock:
            target = self._settings.ensure_writable(self.manifest_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "a") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            self._index()[str(entry["path"])] = (
                int(entry["status"]),  # type: ignore[call-overload]
                str(entry["sha256"]),
                str(entry["source"]),
            )

    def _rel(self, path: Path) -> str:
        if path.is_relative_to(self.mirror_root):
            return "local_mirror:" + path.relative_to(self.mirror_root).as_posix()
        return path.relative_to(self.root).as_posix()

    # -- public API --

    def get(self, url: str, *, refresh: bool = False) -> FetchResult:
        """Return the stored body for `url`, fetching it (once) if needed.

        Lookup order without `refresh`: verified canonical file → newest verified
        `as_of_*` slice → verified local mirror → network (stored at the canonical path).
        With `refresh`: today's slice if verified, else network into today's slice.
        """
        canonical = self.local_path(url)
        if refresh:
            target = self.slice_path(url, self._clock.now_utc().date())
            hit = self._cached(url, target)
            return hit if hit is not None else self._fetch(url, target)
        hit = self._cached(url, canonical)
        if hit is not None:
            return hit
        for sl in sorted(canonical.parent.glob(f"as_of_*/{canonical.name}"), reverse=True):
            hit = self._cached(url, sl)
            if hit is not None:
                return hit
        mirrored = self._from_mirror(url)
        if mirrored is not None:
            return mirrored
        return self._fetch(url, canonical)

    def head(self, url: str) -> tuple[int, dict[str, str]]:
        """HEAD request (rate-limited, not stored) — for size checks before bulk downloads."""
        url_relpath(url)
        resp = self._send("HEAD", url)
        try:
            return resp.status, dict(resp.headers)
        finally:
            resp.close()

    # -- internals --

    def _cached(self, url: str, path: Path) -> FetchResult | None:
        sha = _verified(path)
        if sha is None:
            return None
        status = self._index().get(self._rel(path), (200, sha, "network"))[0]
        return FetchResult(url, status, path, "cache", sha, path.stat().st_size)

    def _from_mirror(self, url: str) -> FetchResult | None:
        path = self.mirror_path(url)
        sha = _verified(path)
        if sha is None:
            return None
        rel = self._rel(path)
        size = path.stat().st_size
        if self._index().get(rel) != (200, sha, "local_mirror"):
            self._record(
                {
                    "url": url,
                    "fetched_at_utc": self._clock.now_utc().isoformat(),
                    "status": 200,
                    "bytes": size,
                    "sha256": sha,
                    "last_modified": None,
                    "etag": None,
                    "path": rel,
                    "source": "local_mirror",
                }
            )
        return FetchResult(url, 200, path, "local_mirror", sha, size)

    def _send(self, method: str, url: str) -> Response:
        """Rate-limited request; the concurrency slot is held until the response is closed."""
        self.limiter.acquire()
        self._sem.acquire()
        try:
            log.info("%s %s UA=<configured>", method, url)
            self.requests_sent += 1
            resp = self._transport.request(
                method, url, {"User-Agent": self._ua, "Accept-Encoding": "gzip, deflate"}
            )
        except BaseException:
            self._sem.release()
            raise
        return _SlotResponse(resp, self._sem)

    def _fetch(self, url: str, target: Path) -> FetchResult:
        tries = 0
        while True:
            resp = self._send("GET", url)
            status = resp.status
            if status == 403:
                stored = self._store(url, resp, self._audit_path(target, status))
                if THROTTLE_MARKER in stored.path.read_bytes()[:1_000_000]:
                    self._on_throttle()
                    continue
                return stored
            if status == 429 or 500 <= status < 600:
                tries += 1
                retry_after = _retry_after(resp.headers)
                stored = self._store(url, resp, self._audit_path(target, status))
                if tries >= MAX_TRIES:
                    log.warning("giving up on %s after %d tries (HTTP %d)", url, tries, status)
                    return stored
                wait = min(max(2.0 ** (tries - 1), retry_after), MAX_BACKOFF_S)
                log.warning("HTTP %d for %s; retry %d in %.0fs", status, url, tries, wait)
                self._clock.sleep(wait)
                continue
            dest = target if status in CACHEABLE_STATUSES else self._audit_path(target, status)
            return self._store(url, resp, dest)

    def _on_throttle(self) -> None:
        self.throttle_events += 1
        if self.throttle_events >= MAX_THROTTLE_EVENTS:
            raise SecThrottleAbort(
                f"SEC rate-threshold page received {self.throttle_events} times; aborting"
            )
        new_rps = self.limiter.rps / 2
        log.warning(
            "SEC throttle (%d/%d): cooling down %.0fs, rate %.2f -> %.2f req/s",
            self.throttle_events,
            MAX_THROTTLE_EVENTS,
            THROTTLE_COOLDOWN_S,
            self.limiter.rps,
            new_rps,
        )
        self.limiter.set_rate(new_rps)
        self.limiter.pause(THROTTLE_COOLDOWN_S)

    def _audit_path(self, target: Path, status: int) -> Path:
        stamp = self._clock.now_utc().strftime("%Y%m%dT%H%M%S%fZ")
        return target.with_name(f"{target.name}.http{status}.{stamp}")

    def _disk_guard(self, url: str, dest: Path, content_length: int) -> None:
        probe = dest.parent
        while not probe.exists():
            probe = probe.parent
        free = self._free_bytes(probe)
        if free - content_length < self._min_free:
            short = (self._min_free - (free - content_length)) / GIB
            raise SecDiskGuardError(
                f"disk guard: downloading {url} ({content_length / GIB:.2f} GiB) would leave "
                f"{(free - content_length) / GIB:.2f} GiB free, below the "
                f"{self._settings.min_free_gib:g} GiB floor (short by {short:.2f} GiB)"
            )

    def _store(self, url: str, resp: Response, dest: Path) -> FetchResult:
        try:
            target = self._settings.ensure_writable(dest)
            length = int(resp.headers.get("content-length") or 0)
            self._disk_guard(url, target, length)
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            h = hashlib.sha256()
            n = 0
            with open(part, "wb") as f:
                for chunk in resp.iter_bytes():
                    f.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
                f.flush()
                os.fsync(f.fileno())
        finally:
            resp.close()
        sha = h.hexdigest()
        os.replace(part, target)
        side = target.with_name(target.name + ".sha256")
        side_part = side.with_name(side.name + ".part")
        side_part.write_text(f"{sha}  {target.name}\n")
        os.replace(side_part, side)
        self._record(
            {
                "url": url,
                "fetched_at_utc": self._clock.now_utc().isoformat(),
                "status": resp.status,
                "bytes": n,
                "sha256": sha,
                "last_modified": resp.headers.get("last-modified"),
                "etag": resp.headers.get("etag"),
                "path": self._rel(target),
                "source": "network",
            }
        )
        return FetchResult(url, resp.status, target, "network", sha, n)


def _retry_after(headers: Mapping[str, str]) -> float:
    v = headers.get("retry-after", "")
    try:
        return float(v)
    except ValueError:
        return 0.0
