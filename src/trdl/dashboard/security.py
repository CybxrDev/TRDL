"""Localhost hardening for the dashboard (M6 spec §2).

Invariants:
- Every request must carry a `Host` of `127.0.0.1:<port>` or `localhost:<port>` (DNS-rebinding
  defence); anything else gets 400 before any route runs.
- Every non-safe request (anything but GET/HEAD/OPTIONS) needs: an `Origin` equal to the served
  origin when the header is present, the CSRF cookie, and the same token in the `X-CSRF-Token`
  header or the `csrf_token` form field. The token is random per server start and is compared
  against the server copy as well as the cookie (double submit + server check).
- Every response carries the CSP / nosniff / same-origin referrer / frame headers; no CORS headers.
- `Scrubber` replaces configured secret values and `Authorization` / `key=` style patterns with
  `***`; it is applied to error pages and to every log line (tracebacks included).
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import secrets
from collections.abc import Iterable, Mapping
from urllib.parse import parse_qs

from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from trdl.config import Settings

ALLOWED_BIND_HOST = "127.0.0.1"
CSRF_COOKIE = "trdl_csrf"
CSRF_HEADER = "x-csrf-token"
CSRF_FIELD = "csrf_token"
MAX_BODY_BYTES = 1 << 20  # 1 MiB: rule texts and small forms only
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
MIN_SECRET_LEN = 4  # shorter values would scrub ordinary words

SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    (
        "content-security-policy",
        "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
        "frame-ancestors 'none'",
    ),
    ("x-content-type-options", "nosniff"),
    # same-origin, not no-referrer: with no-referrer browsers send `Origin: null` on plain
    # form POSTs, which the Origin check rejects. No referrer ever leaves the origin.
    ("referrer-policy", "same-origin"),
    ("x-frame-options", "DENY"),
    ("cache-control", "no-store"),
)

_SECRET_ENV_NAME = re.compile(r"(KEY|SECRET|TOKEN|PASSWORD|PASSWD|AGENT|CREDENTIAL)", re.I)
_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)(authorization[\"']?\s*[:=]\s*[\"']?)(?:(?:bearer|basic|token)\s+)?[^\s\"',;]+"
        ),
        r"\1***",
    ),
    (
        re.compile(
            r"(?i)\b((?:api[_-]?)?key|apikey|access[_-]?key|secret(?:[_-]?key)?|token|password)"
            r"([\"']?\s*[=:]\s*[\"']?)[^\s&\"',;]+"
        ),
        r"\1\2***",
    ),
)


class BindRefused(RuntimeError):
    """The dashboard was asked to bind an address other than 127.0.0.1."""


def check_bind(host: str, port: int) -> None:
    """Raise `BindRefused` unless `host` is exactly 127.0.0.1 and `port` is unprivileged."""
    if host != ALLOWED_BIND_HOST:
        raise BindRefused(f"dashboard binds {ALLOWED_BIND_HOST} only (refusing {host!r})")
    if not 1024 <= port <= 65535:
        raise BindRefused(f"port must be in 1024..65535 (got {port})")


def new_csrf_token() -> str:
    return secrets.token_urlsafe(32)


# --------------------------------------------------------------------------------------------
# Secret scrubbing
# --------------------------------------------------------------------------------------------


def secret_values(settings: Settings | None, environ: Mapping[str, str] | None = None) -> list[str]:
    """Values to scrub: Settings secrets, SEC user agent, and secret-looking env vars."""
    env = os.environ if environ is None else environ
    vals: list[str] = []
    if settings is not None:
        for s in (
            settings.massive_api_key,
            settings.massive_s3_access_key,
            settings.massive_s3_secret_key,
        ):
            if s:
                vals.append(s.reveal())
        vals.append(settings.sec_user_agent)
    vals.extend(v for k, v in env.items() if _SECRET_ENV_NAME.search(k) and v)
    return vals


class Scrubber:
    """Replace known secret values and credential-looking patterns with `***`."""

    def __init__(self, values: Iterable[str] = ()) -> None:
        uniq = {v for v in values if isinstance(v, str) and len(v) >= MIN_SECRET_LEN}
        self._values = sorted(uniq, key=len, reverse=True)

    def __call__(self, text: object) -> str:
        out = str(text)
        for v in self._values:
            out = out.replace(v, "***")
        for pat, repl in _PATTERNS:
            out = pat.sub(repl, out)
        return out


class ScrubbingFormatter(logging.Formatter):
    """Formatter whose whole output (message + traceback) passes through a `Scrubber`."""

    def __init__(self, scrubber: Scrubber, fmt: str | None = None) -> None:
        super().__init__(fmt or "%(asctime)s %(levelname)s %(name)s: %(message)s")
        self._scrub = scrubber

    def format(self, record: logging.LogRecord) -> str:
        return self._scrub(super().format(record))


# --------------------------------------------------------------------------------------------
# ASGI middleware
# --------------------------------------------------------------------------------------------


def _plain(status: int, text: str) -> tuple[Message, Message]:
    body = text.encode()
    headers = [
        (b"content-type", b"text/plain; charset=utf-8"),
        (b"content-length", str(len(body)).encode()),
        *((k.encode(), v.encode()) for k, v in SECURITY_HEADERS),
    ]
    return (
        {"type": "http.response.start", "status": status, "headers": headers},
        {"type": "http.response.body", "body": body},
    )


class SecurityMiddleware:
    """Host / Origin / CSRF enforcement and security headers (pure ASGI)."""

    def __init__(self, app: ASGIApp, *, port: int, csrf_token: str) -> None:
        self.app = app
        self.port = port
        self.token = csrf_token
        self.allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        host = headers.get("host", "")
        if host not in self.allowed_hosts:
            await self._reject(send, 400, "bad host")
            return

        method = scope["method"].upper()
        if method not in SAFE_METHODS:
            origin = headers.get("origin")
            if origin is not None and origin != f"http://{host}":
                await self._reject(send, 403, "origin mismatch")
                return
            body = await self._read_body(receive)
            if body is None:
                await self._reject(send, 413, "request body too large")
                return
            if not await self._csrf_ok(scope, headers, body):
                await self._reject(send, 403, "CSRF token missing or invalid")
                return
            receive = _replay(body, receive)

        token = self.token

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                h = MutableHeaders(scope=message)
                for k, v in SECURITY_HEADERS:
                    h[k] = v
                h.append(
                    "set-cookie",
                    f"{CSRF_COOKIE}={token}; Path=/; SameSite=Strict; HttpOnly",
                )
            await send(message)

        await self.app(scope, receive, send_wrapper)

    async def _reject(self, send: Send, status: int, text: str) -> None:
        start, body = _plain(status, text)
        await send(start)
        await send(body)

    async def _read_body(self, receive: Receive) -> bytes | None:
        chunks: list[bytes] = []
        size = 0
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                break
            chunk = msg.get("body", b"")
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                return None
            chunks.append(chunk)
            if not msg.get("more_body", False):
                break
        return b"".join(chunks)

    async def _csrf_ok(self, scope: Scope, headers: dict[str, str], body: bytes) -> bool:
        cookie = Request(scope).cookies.get(CSRF_COOKIE, "")
        if not hmac.compare_digest(cookie.encode(), self.token.encode()):
            return False
        submitted = headers.get(CSRF_HEADER)
        if submitted is None:
            submitted = await _form_token(scope, headers, body)
        return submitted is not None and hmac.compare_digest(
            submitted.encode(), self.token.encode()
        )


async def _form_token(scope: Scope, headers: dict[str, str], body: bytes) -> str | None:
    ctype = headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype == "application/x-www-form-urlencoded":
        vals = parse_qs(body.decode("utf-8", "replace")).get(CSRF_FIELD)
        return vals[0] if vals else None
    if ctype == "multipart/form-data":
        form = await Request(scope, _replay(body)).form()
        val = form.get(CSRF_FIELD)
        return val if isinstance(val, str) else None
    return None


def _replay(body: bytes, upstream: Receive | None = None) -> Receive:
    """Receive callable yielding `body` once, then deferring to `upstream` (disconnects)."""
    sent = False

    async def receive() -> Message:
        nonlocal sent
        if sent:
            if upstream is not None:
                return await upstream()
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return receive
