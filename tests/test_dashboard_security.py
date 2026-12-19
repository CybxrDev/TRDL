"""Dashboard skeleton + security (T-DASH-SEC subset)."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from trdl import cli
from trdl.config import load_settings
from trdl.dashboard import app as app_mod
from trdl.dashboard.app import STATIC_DIR, TEMPLATES_DIR, create_app, serve
from trdl.dashboard.security import CSRF_COOKIE, BindRefused, Scrubber, check_bind

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "test-csrf-token-0123456789abcdef"
FAKE_KEY = "FAKEKEY_zz9Qx7Lm2Np4"
FAKE_S3_ACCESS = "FAKEACCESS_aa1Bb2Cc3"
FAKE_S3_SECRET = "FAKESECRET_dd4Ee5Ff6Gg7"
FAKE_UA = "Jane Fakeperson fake.person@example.org"
FAKE_SECRETS = (FAKE_KEY, FAKE_S3_ACCESS, FAKE_S3_SECRET, FAKE_UA)


@pytest.fixture
def env(tmp_path: Path, raw_root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    e = {
        "TRDL_RAW_ROOT": str(raw_root),
        "TRDL_DATA_DIR": str(tmp_path / "data"),
        "MASSIVE_API_KEY": FAKE_KEY,
        "MASSIVE_S3_ACCESS_KEY": FAKE_S3_ACCESS,
        "MASSIVE_S3_SECRET_KEY": FAKE_S3_SECRET,
        "SEC_USER_AGENT": FAKE_UA,
    }
    for k, v in e.items():
        monkeypatch.setenv(k, v)
    return e


@pytest.fixture
def app(env: dict[str, str], tmp_path: Path) -> FastAPI:
    settings = load_settings(environ=env, project_root=tmp_path)
    a = create_app(settings, port=PORT, csrf_token=TOKEN, environ=env)

    boom = APIRouter()

    @boom.get("/boom")
    async def _boom() -> None:
        raise RuntimeError(f"upstream said apiKey={FAKE_KEY} for {FAKE_UA}")

    @boom.post("/echo")
    async def _echo() -> dict[str, bool]:
        return {"ok": True}

    a.include_router(boom)
    return a


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    c = TestClient(app, base_url=BASE, raise_server_exceptions=False)
    c.cookies.set(CSRF_COOKIE, TOKEN)
    return c


# --- bind address -----------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "localhost", "192.168.1.10", "127.0.0.2"])
def test_bind_refuses_non_loopback(host: str) -> None:
    with pytest.raises(BindRefused):
        check_bind(host, PORT)


def test_bind_accepts_loopback_and_rejects_privileged_port() -> None:
    check_bind("127.0.0.1", PORT)
    with pytest.raises(BindRefused):
        check_bind("127.0.0.1", 80)


def test_serve_refuses_before_starting(env: dict[str, str], tmp_path: Path) -> None:
    settings = load_settings(environ=env, project_root=tmp_path)
    with pytest.raises(BindRefused):
        serve(settings, port=PORT, host="0.0.0.0", open_browser=False)


def test_cli_has_no_host_option() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["dashboard", "--port", "9000", "--no-browser"])
    assert args.port == 9000 and args.no_browser
    assert cli.main(["dashboard", "--host", "0.0.0.0"]) == cli.EXIT_USAGE


# --- Host / Origin / CSRF ---------------------------------------------------------------------


def test_host_check(app: FastAPI) -> None:
    for base in (BASE, f"http://localhost:{PORT}"):
        assert TestClient(app, base_url=base).get("/healthz").status_code == 200
    for base in ("http://evil.com", f"http://evil.com:{PORT}", "http://127.0.0.1:9999"):
        r = TestClient(app, base_url=base).get("/healthz")
        assert r.status_code == 400
        assert "content-security-policy" in r.headers


def test_post_requires_csrf(client: TestClient) -> None:
    assert client.post("/echo").status_code == 403
    assert client.post("/echo", data={"csrf_token": "wrong"}).status_code == 403
    assert client.post("/echo", headers={"X-CSRF-Token": "wrong"}).status_code == 403
    assert client.post("/echo", data={"csrf_token": TOKEN}).status_code == 200
    assert client.post("/echo", headers={"X-CSRF-Token": TOKEN}).status_code == 200
    multipart = client.post("/echo", data={"csrf_token": TOKEN}, files={"f": ("a.txt", b"x")})
    assert multipart.status_code == 200


def test_post_requires_cookie(app: FastAPI) -> None:
    c = TestClient(app, base_url=BASE)
    assert c.post("/echo", headers={"X-CSRF-Token": TOKEN}).status_code == 403
    c.get("/healthz")  # the server sets the cookie on any response
    assert c.post("/echo", headers={"X-CSRF-Token": TOKEN}).status_code == 200


def test_unknown_post_route_still_needs_csrf(client: TestClient) -> None:
    assert client.post("/nope").status_code == 403
    assert client.post("/nope", headers={"X-CSRF-Token": TOKEN}).status_code in (404, 405)


def test_origin_check(client: TestClient) -> None:
    ok = {"X-CSRF-Token": TOKEN}
    assert client.post("/echo", headers={**ok, "Origin": BASE}).status_code == 200
    bad = client.post("/echo", headers={**ok, "Origin": "http://evil.com"})
    assert bad.status_code == 403
    other_port = client.post("/echo", headers={**ok, "Origin": "http://127.0.0.1:1"})
    assert other_port.status_code == 403


def test_body_size_limit(client: TestClient) -> None:
    r = client.post("/echo", headers={"X-CSRF-Token": TOKEN}, content=b"x" * (2 << 20))
    assert r.status_code == 413


def test_security_headers_and_no_cors(client: TestClient) -> None:
    r = client.get("/settings", headers={"Origin": "http://evil.com"})
    assert r.status_code == 200
    csp = r.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "script-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp and "style-src 'self'" in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "same-origin"  # no-referrer breaks form Origin
    assert not any(h.startswith("access-control-") for h in r.headers)
    cookie = r.headers["set-cookie"]
    assert "SameSite=Strict" in cookie and "HttpOnly" in cookie


# --- pages ------------------------------------------------------------------------------------


def test_healthz(client: TestClient) -> None:
    r = client.get("/healthz")
    assert r.json() == {"ok": True, "version": cli_version()}


def cli_version() -> str:
    from trdl import __version__

    return __version__


def test_settings_page_allowlist(client: TestClient, tmp_path: Path, raw_root: Path) -> None:
    r = client.get("/settings")
    body = r.text
    assert r.status_code == 200
    for heading in ("Settings", "Research periods", "Cost tiers", "Fill model"):
        assert heading in body
    assert "2025-01-01" in body  # holdout lock start
    assert "T6" in body
    assert str(raw_root) not in body and str(tmp_path) not in body
    assert f'content="{TOKEN}"' in body


def test_index_and_static(client: TestClient) -> None:
    assert client.get("/").status_code == 200
    js = client.get("/static/htmx.min.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    css = client.get("/static/app.css")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    assert client.get("/static/app.js").status_code == 200


def test_no_api_docs_exposed(client: TestClient) -> None:
    for p in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(p).status_code == 404


# --- vendoring --------------------------------------------------------------------------------


def test_htmx_vendored_hash_matches() -> None:
    doc = (STATIC_DIR / "VENDORED.md").read_text()
    m = re.search(r"`htmx\.min\.js` \|[^|]*\| ([\d.]+) \| `([0-9a-f]{64})`", doc)
    assert m, "VENDORED.md must record htmx version and sha256"
    digest = hashlib.sha256((STATIC_DIR / "htmx.min.js").read_bytes()).hexdigest()
    assert digest == m.group(2)
    assert f'version:"{m.group(1)}"' in (STATIC_DIR / "htmx.min.js").read_text()


def test_templates_have_no_external_urls_or_inline_scripts() -> None:
    for t in TEMPLATES_DIR.glob("*.html"):
        text = t.read_text()
        assert "http://" not in text and "https://" not in text, t.name
        assert "//" not in re.sub(r"<!--.*?-->", "", text).replace("://", ""), t.name
        for tag in re.findall(r"<script\b[^>]*>", text):
            assert 'src="/static/' in tag, f"{t.name}: inline script {tag}"
        assert " style=" not in text, f"{t.name}: inline style (CSP)"


# --- secrets (T-DASH-SEC) ---------------------------------------------------------------------


def test_scrubber_patterns() -> None:
    s = Scrubber(["s3cr3tvalue"])
    assert s("x s3cr3tvalue y") == "x *** y"
    assert s("GET /v3?apiKey=abc123&x=1") == "GET /v3?apiKey=***&x=1"
    assert s("url?key=abc&ok=1") == "url?key=***&ok=1"
    assert s("Authorization: Bearer tok.en") == "Authorization: ***"
    assert s("{'authorization': 'Basic Zm9v'}") == "{'authorization': '***'}"
    assert s("password=hunter2") == "password=***"
    assert Scrubber(["ab"])("ab cab") == "ab cab"  # too short to scrub safely


def test_fake_secrets_absent_from_pages_and_log(client: TestClient, app: FastAPI) -> None:
    bodies = [client.get(p).text for p in ("/", "/settings", "/healthz", "/nope")]
    err = client.get("/boom")
    assert err.status_code == 500
    assert "RuntimeError" in err.text and "***" in err.text
    assert "Traceback" not in err.text
    bodies.append(err.text)
    bodies.append(client.get("/boom", headers={"Accept": "application/json"}).text)
    bodies.append(client.post("/echo").text)
    logging.getLogger(app_mod.LOGGER_NAME).warning("leak attempt %s key=%s", FAKE_UA, FAKE_KEY)
    for h in logging.getLogger(app_mod.LOGGER_NAME).handlers:
        h.flush()
    log_text = Path(app.state.log_path).read_text()
    assert "Traceback" in log_text and "RuntimeError" in log_text  # traceback logged locally
    for secret in FAKE_SECRETS:
        for b in bodies:
            assert secret not in b
        assert secret not in log_text


def test_log_lives_under_data_dashboard(app: FastAPI, env: dict[str, str]) -> None:
    log_path = Path(app.state.log_path)
    assert log_path.is_relative_to(Path(env["TRDL_DATA_DIR"]) / "dashboard")
    assert not log_path.resolve().is_relative_to(Path(env["TRDL_RAW_ROOT"]).resolve())


def test_views_mounted_when_present(
    env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    pkg = types.ModuleType("trdl.dashboard.views")
    pkg.__path__ = []  # type: ignore[attr-defined]
    mod = types.ModuleType("trdl.dashboard.views.rules")
    router = APIRouter()

    @router.get("/rules")
    async def _rules() -> dict[str, str]:
        return {"view": "rules"}

    mod.router = router  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trdl.dashboard.views", pkg)
    monkeypatch.setitem(sys.modules, "trdl.dashboard.views.rules", mod)
    settings = load_settings(environ=env, project_root=tmp_path)
    a = create_app(settings, port=PORT, csrf_token=TOKEN, environ=env)
    assert "rules" in a.state.views
    assert TestClient(a, base_url=BASE).get("/rules").json() == {"view": "rules"}
