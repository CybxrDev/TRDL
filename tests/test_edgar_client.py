"""T-SEC-1: SEC fair-access client (no network; HTTP layer and clock are faked)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import stat
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from trdl.config import DEFAULT_SEC_USER_AGENT, ConfigError, Settings, load_settings
from trdl.edgar.client import (
    GIB,
    MAX_TRIES,
    THROTTLE_COOLDOWN_S,
    SecClient,
    SecDiskGuardError,
    SecThrottleAbort,
    SecUrlError,
    url_relpath,
)

UA = DEFAULT_SEC_USER_AGENT
URL = "https://www.sec.gov/Archives/edgar/data/1/000000000124000001/0000000001-24-000001.hdr.sgml"
THROTTLE_BODY = b"<html><h1>Request Rate Threshold Exceeded</h1></html>"


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0
        self.base = dt.datetime(2026, 12, 18, 12, 0, tzinfo=dt.UTC)
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self.sleeps.append(seconds)
            self.t += seconds

    def now_utc(self) -> dt.datetime:
        return self.base + dt.timedelta(seconds=self.t - 1000.0)


@dataclass
class FakeResp:
    status: int
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict)
    closed: bool = False

    def iter_bytes(self) -> Iterator[bytes]:
        for i in range(0, len(self.body), 7):
            yield self.body[i : i + 7]

    def close(self) -> None:
        self.closed = True


class FakeTransport:
    """Scripted per-URL responses (queue; last one repeats). Records send times + headers."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.script: dict[str, list[tuple[int, bytes, dict[str, str]]]] = {}
        self.calls: list[tuple[str, str, dict[str, str], float]] = []

    def add(self, url: str, status: int, body: bytes, headers: dict[str, str] | None = None):
        self.script.setdefault(url, []).append((status, body, headers or {}))

    def request(self, method: str, url: str, headers: Mapping[str, str]) -> FakeResp:
        self.calls.append((method, url, dict(headers), self.clock.t))
        q = self.script.get(url) or [(200, b"default body " + url.encode(), {})]
        status, body, hdrs = q.pop(0) if len(q) > 1 else q[0]
        h = {"content-length": str(len(body)), **hdrs}
        return FakeResp(status, body, h)


@pytest.fixture
def sec_settings(tmp_path: Path, raw_root: Path) -> Settings:
    env = tmp_path / "sec.env"
    env.write_text(f"TRDL_RAW_ROOT={raw_root}\nTRDL_DATA_DIR={tmp_path / 'data'}\n")
    return load_settings(env_file=env, environ={"SEC_USER_AGENT": UA})


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def transport(clock: FakeClock) -> FakeTransport:
    return FakeTransport(clock)


def make(settings: Settings, transport: FakeTransport, clock: FakeClock, free: int = 500 * GIB):
    return SecClient(settings, transport=transport, clock=clock, free_bytes=lambda p: free)


def manifest(c: SecClient) -> list[dict]:
    return [json.loads(x) for x in c.manifest_path.read_text().splitlines() if x]


# ---- UA -------------------------------------------------------------------------------------


def test_ua_required(tmp_path: Path, raw_root: Path, transport, clock) -> None:
    env = tmp_path / "e.env"
    env.write_text(f"TRDL_RAW_ROOT={raw_root}\n")
    s = load_settings(env_file=env, environ={})
    with pytest.raises(ConfigError, match="SEC_USER_AGENT is not set"):
        make(s, transport, clock)


@pytest.mark.parametrize("bad", ["nobody", "x@y.com", "TRDL-research-bot no-email"])
def test_ua_malformed_refused(tmp_path, raw_root, transport, clock, bad) -> None:
    env = tmp_path / "e.env"
    env.write_text(f"TRDL_RAW_ROOT={raw_root}\n")
    s = load_settings(env_file=env, environ={"SEC_USER_AGENT": bad})
    with pytest.raises(ConfigError) as ei:
        make(s, transport, clock)
    assert bad not in str(ei.value)


def test_ua_sent_but_never_logged_or_printed(
    sec_settings, transport, clock, caplog: pytest.LogCaptureFixture, capsys
) -> None:
    caplog.set_level(logging.DEBUG)
    c = make(sec_settings, transport, clock)
    transport.add(URL, 503, b"busy")
    transport.add(URL, 200, b"ok")
    c.get(URL)
    assert transport.calls[0][2]["User-Agent"] == UA
    assert transport.calls[0][2]["Accept-Encoding"] == "gzip, deflate"
    out = capsys.readouterr()
    assert UA not in caplog.text and UA not in out.out and UA not in out.err
    assert "UA=<configured>" in caplog.text
    assert UA not in c.manifest_path.read_text()


# ---- rate / concurrency ---------------------------------------------------------------------


def test_token_bucket_caps_rate(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock)
    for i in range(40):
        c.get(f"https://data.sec.gov/submissions/CIK{i:010d}.json")
    times = [t for *_, t in transport.calls]
    assert len(times) == 40
    for t0 in times:
        assert sum(1 for t in times if t0 <= t < t0 + 1.0) <= 8
    assert times[-1] - times[0] == pytest.approx(39 / 8)


def test_rps_ceiling(tmp_path, raw_root, transport, clock) -> None:
    env = tmp_path / "e.env"
    env.write_text(f"TRDL_RAW_ROOT={raw_root}\nTRDL_SEC_MAX_RPS=12\n")
    s = load_settings(env_file=env, environ={"SEC_USER_AGENT": UA})
    with pytest.raises(Exception, match="sec_max_rps"):
        make(s, transport, clock)


def test_at_most_two_in_flight(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock)
    r1 = c._send("GET", URL)
    r2 = c._send("GET", URL)
    assert not c._sem.acquire(blocking=False)  # third slot unavailable
    r1.close()
    r1.close()  # idempotent release
    assert c._sem.acquire(blocking=False)
    c._sem.release()
    r2.close()


# ---- backoff / throttle ---------------------------------------------------------------------


def test_429_5xx_exponential_backoff(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock)
    transport.add(URL, 429, b"slow down")
    transport.add(URL, 500, b"err")
    transport.add(URL, 503, b"err")
    transport.add(URL, 200, b"header")
    r = c.get(URL)
    assert r.status == 200 and r.path.read_bytes() == b"header"
    assert [s for s in clock.sleeps if s >= 1] == [1.0, 2.0, 4.0]
    statuses = [m["status"] for m in manifest(c)]
    assert statuses == [429, 500, 503, 200]  # non-200 bodies stored too
    audit = [m for m in manifest(c) if m["status"] != 200]
    assert all(".http" in m["path"] for m in audit)


def test_backoff_gives_up_after_max_tries(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock)
    transport.add(URL, 502, b"bad gateway")
    r = c.get(URL)
    assert r.status == 502 and len(transport.calls) == MAX_TRIES
    assert not c.local_path(URL).exists()  # never cached at the canonical path


def test_throttle_cooldown_half_rate_then_abort(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock)
    transport.add(URL, 403, THROTTLE_BODY)
    transport.add(URL, 200, b"ok")
    t0 = clock.t
    assert c.get(URL).status == 200
    assert c.throttle_events == 1 and c.limiter.rps == 4.0
    assert transport.calls[1][3] - t0 >= THROTTLE_COOLDOWN_S
    url2 = URL.replace("hdr.sgml", "txt")
    transport.add(url2, 403, THROTTLE_BODY)
    transport.add(url2, 403, THROTTLE_BODY)
    with pytest.raises(SecThrottleAbort) as ei:
        c.get(url2)
    assert ei.value.exit_code == 3 and c.throttle_events == 3


def test_plain_403_not_throttle(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock)
    transport.add(URL, 403, b"forbidden")
    r = c.get(URL)
    assert r.status == 403 and c.throttle_events == 0 and len(transport.calls) == 1


# ---- storage --------------------------------------------------------------------------------


def test_verbatim_sha_manifest_and_idempotent(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock)
    body = bytes(range(256)) * 3
    transport.add(URL, 200, body, {"last-modified": "Mon, 01 Jan 2024 00:00:00 GMT", "etag": "x1"})
    r = c.get(URL)
    assert r.source == "network" and r.path == c.local_path(URL)
    assert r.path.read_bytes() == body
    sha = hashlib.sha256(body).hexdigest()
    assert r.path.with_name(r.path.name + ".sha256").read_text().split()[0] == sha
    (m,) = manifest(c)
    assert m == {
        "url": URL,
        "fetched_at_utc": m["fetched_at_utc"],
        "status": 200,
        "bytes": len(body),
        "sha256": sha,
        "last_modified": "Mon, 01 Jan 2024 00:00:00 GMT",
        "etag": "x1",
        "path": "www.sec.gov/" + URL.split("www.sec.gov/")[1],
        "source": "network",
    }
    assert not list(r.path.parent.glob("*.part"))
    again = c.get(URL)
    assert again.source == "cache" and again.sha256 == sha and len(transport.calls) == 1
    assert len(manifest(c)) == 1


def test_corrupt_cache_refetched(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock)
    c.get(URL)
    c.local_path(URL).write_bytes(b"tampered")
    r = c.get(URL)
    assert r.source == "network" and len(transport.calls) == 2


def test_404_cached_with_status(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock)
    transport.add(URL, 404, b"not found")
    assert c.get(URL).status == 404
    r = c.get(URL)
    assert r.source == "cache" and r.status == 404 and len(transport.calls) == 1


def test_refresh_writes_dated_slice_never_overwrites(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock)
    url = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
    transport.add(url, 200, b"v1")
    transport.add(url, 200, b"v2")
    first = c.get(url)
    second = c.get(url, refresh=True)
    assert first.path.read_bytes() == b"v1" and second.path.read_bytes() == b"v2"
    assert second.path.parent.name == "as_of_2026-12-18"
    assert c.get(url, refresh=True).source == "cache"  # same-day slice reused
    assert len(transport.calls) == 2


def test_query_string_in_filename() -> None:
    p = url_relpath("https://data.sec.gov/api/x/y.json?a=1&b=2")
    assert p == Path("data.sec.gov/api/x/y.json@a%3D1%26b%3D2")
    with pytest.raises(SecUrlError):
        url_relpath("https://example.com/x")
    with pytest.raises(SecUrlError):
        url_relpath("http://www.sec.gov/x")


# ---- local mirror ---------------------------------------------------------------------------


def _chmod_tree(root: Path, writable: bool) -> None:
    for d, dirs, files in os.walk(root):
        for name in [*dirs, *files]:
            p = Path(d) / name
            mode = p.stat().st_mode
            p.chmod(mode | stat.S_IWUSR if writable else mode & ~0o222)
    mode = root.stat().st_mode
    root.chmod(mode | stat.S_IWUSR if writable else mode & ~0o222)


def test_local_mirror_hit_read_only(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock)
    mp = c.mirror_path(URL)
    mp.parent.mkdir(parents=True)
    body = b"<SEC-HEADER>ACCEPTANCE-DATETIME:20240110163000"
    mp.write_bytes(body)
    mp.with_name(mp.name + ".sha256").write_text(hashlib.sha256(body).hexdigest() + "\n")
    raw = sec_settings.raw_root
    before = {p: p.stat().st_mtime_ns for p in raw.rglob("*")}
    _chmod_tree(raw, writable=False)
    try:
        r = c.get(URL)
        r2 = c.get(URL)
    finally:
        _chmod_tree(raw, writable=True)
    assert r.source == "local_mirror" and r.path == mp and r2.source == "local_mirror"
    assert transport.calls == []
    assert {p: p.stat().st_mtime_ns for p in raw.rglob("*")} == before
    (m,) = manifest(c)  # recorded once
    assert m["source"] == "local_mirror" and m["path"].startswith("local_mirror:www.sec.gov/")
    assert not c.local_path(URL).exists()


def test_mirror_bad_sidecar_falls_back_to_network(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock)
    mp = c.mirror_path(URL)
    mp.parent.mkdir(parents=True)
    mp.write_bytes(b"x")
    mp.with_name(mp.name + ".sha256").write_text("0" * 64)
    assert c.get(URL).source == "network"


# ---- disk guard -----------------------------------------------------------------------------


def test_disk_guard_aborts(sec_settings, transport, clock) -> None:
    c = make(sec_settings, transport, clock, free=int(20.5 * GIB))
    big = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
    transport.add(big, 200, b"zip", {"content-length": str(GIB)})
    with pytest.raises(SecDiskGuardError) as ei:
        c.get(big)
    msg = str(ei.value)
    assert ei.value.exit_code == 3 and "companyfacts.zip" in msg and "short by 0.50 GiB" in msg
    assert not c.local_path(big).exists()
    assert not c.manifest_path.exists()
    c2 = make(sec_settings, transport, clock, free=int(21.5 * GIB))
    assert c2.get(big).status == 200
