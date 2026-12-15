"""Shared helpers for TRDL data acquisition scripts.

Credentials are read from .env and never printed, logged or stored.
Every response is stored verbatim with a .sha256 sidecar and a manifest line.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import requests
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW_API = DATA / "raw_api"
FLATFILES = DATA / "flatfiles"
API_BASE = "https://api.massive.com"

_ENV = {
    **dotenv_values(ROOT / ".env"),
    **{k: v for k, v in os.environ.items() if k.startswith(("MASSIVE_", "SEC_", "TRDL_"))},
}


def env(name: str) -> str:
    v = _ENV.get(name)
    if not v:
        raise SystemExit(f"missing env var {name} in .env")
    return v


def raw_root() -> Path:
    return Path(env("TRDL_RAW_ROOT")).expanduser()


def assert_not_raw(path: Path) -> None:
    rr = raw_root().resolve()
    p = Path(path).resolve()
    if p == rr or rr in p.parents:
        raise RuntimeError(f"refusing to write inside read-only raw root: {p}")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_key(url: str) -> str:
    """Remove apiKey from a URL before it is stored anywhere."""
    u = urlparse(url)
    q = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if k.lower() != "apikey"]
    return urlunparse(u._replace(query=urlencode(q)))


def scrub(text: str) -> str:
    for name in ("MASSIVE_API_KEY", "MASSIVE_S3_ACCESS_KEY", "MASSIVE_S3_SECRET_KEY"):
        v = _ENV.get(name)
        if v:
            text = text.replace(v, "***")
    return re.sub(r"apiKey=[^&\"\s]+", "apiKey=***", text)


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_verbatim(path: Path, body: bytes) -> str:
    """Write body + .sha256 sidecar atomically. Returns sha256."""
    assert_not_raw(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_bytes(body)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(body)
    tmp.replace(path)
    path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {path.name}\n")
    return digest


def verified(path: Path) -> bool:
    """True if path exists and matches its .sha256 sidecar."""
    side = path.with_suffix(path.suffix + ".sha256")
    if not path.exists() or not side.exists():
        return False
    return side.read_text().split()[0] == sha256_file(path)


def append_manifest(manifest: Path, rec: dict) -> None:
    assert_not_raw(manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    line = scrub(json.dumps(rec, sort_keys=True))
    with open(manifest, "a") as f:
        f.write(line + "\n")


class MassiveClient:
    """Minimal REST client: key in header, backoff on 429/5xx, verbatim storage."""

    def __init__(self, min_interval: float = 0.0):
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {env('MASSIVE_API_KEY')}"
        self.s.headers["User-Agent"] = "TRDL-research-bot"
        self.min_interval = min_interval
        self._last = 0.0
        self.n_requests = 0

    def get(self, url: str, params: dict | None = None) -> requests.Response:
        delay = 2.0
        for _attempt in range(8):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.s.get(url, params=params, timeout=60)
            except requests.RequestException as e:
                print(f"  network error ({type(e).__name__}); retry in {delay:.0f}s")
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            self.n_requests += 1
            if r.status_code == 429 or r.status_code >= 500:
                ra = r.headers.get("Retry-After")
                w = float(ra) if ra and ra.isdigit() else delay
                print(f"  HTTP {r.status_code}; backoff {w:.0f}s")
                time.sleep(w)
                delay = min(delay * 2, 120)
                continue
            return r
        raise RuntimeError(f"giving up on {strip_key(url)}")

    def fetch_store(
        self,
        url: str,
        params: dict | None,
        path: Path,
        manifest: Path,
        endpoint: str,
        extra: dict | None = None,
    ) -> tuple[dict | None, int]:
        """GET url, store the body verbatim at path, record manifest. Returns (json, status)."""
        r = self.get(url, params)
        body = r.content
        digest = write_verbatim(path, body)
        rec = {
            "endpoint": endpoint,
            "url": strip_key(r.url),
            "params": {k: v for k, v in (params or {}).items() if k.lower() != "apikey"},
            "fetched_at": now_utc(),
            "path": str(path.relative_to(ROOT)),
            "sha256": digest,
            "bytes": len(body),
            "http_status": r.status_code,
        }
        if extra:
            rec.update(extra)
        append_manifest(manifest, rec)
        try:
            return r.json(), r.status_code
        except ValueError:
            return None, r.status_code
