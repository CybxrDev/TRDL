"""Rules list, editor, save, and `/api/check` (T-DASH-API check part; T-DASH-SEC names)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from trdl.config import load_settings
from trdl.dashboard.app import create_app
from trdl.dashboard.security import CSRF_COOKIE
from trdl.dashboard.views import rules as R
from trdl.dsl import errors as E
from trdl.dsl.canonical import canonical_full, rule_body_hash
from trdl.dsl.check import check_source
from trdl.dsl.parser import parse

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "test-csrf-token-rules-0123456789"
HDR = {"X-CSRF-Token": TOKEN}

# M2 §12 example rules (synthetic copies; the real files arrive with rule CLI).
EXAMPLES = {
    "sma_dip.trdl": """name: sma_dip
params:
  dip = 0.95 range 0.90..0.98 step 0.01
  tp  = 6%   range 4%..10% step 1%
  sl  = 3%   range 2%..5% step 0.5%
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close < sma(20) * dip
  rank by close / sma(20) asc
exit: gain > tp or loss > sl or held >= 5d
size: 10% of equity
portfolio:
  max_positions: 10
""",
    "momentum_12_1.trdl": """name: momentum_12_1
params:
  lookback = 252 range 189..315 step 21
  skip     = 21  range 0..42 step 21
  n        = 20  range 10..40 step 10
universe:
  where: price > 5 and avg_dollar_volume(20) > 20M
entry:
  when: of("SPY", close > sma(200))
  rank: return(lookback) - return(skip) desc top n
exit:
  stop: 15%
size: equal weight
portfolio:
  max_positions: n
  rebalance: monthly
  hold_rank: 40
""",
    "rsi2_meanrev.trdl": """name: rsi2_meanrev
params:
  lo   = 10  range 5..20 step 5
  hold = 10d range 5d..15d step 5d
universe: price > 10 and avg_dollar_volume(20) > 25M
entry: rsi(2) < lo and close > sma(200)
  rank by rsi(2) asc
exit:
  stop: 2 * atr(14)
  max_hold: hold
  when: close > sma(5)
size: risk 1% of equity
portfolio:
  max_positions: 10
  max_position: 20%
""",
    "gap_down_reversal.trdl": """name: gap_down_reversal
params:
  g = -4% range -8%..-2% step 1%
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: gap < g and close > open and close > lowest(low, 20)[1]
  rank by gap asc
exit: gain > 5% or loss > 4% or held >= 3d
size: 10% of equity
""",
    "event_8k_stub.trdl": """name: event_8k_stub
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: filed("8-K", within=2d, items=["2.02"]) and gap > 2%
exit: gain > 8% or loss > 4% or held >= 5d
size: 10% of equity
""",
}

# M2 §7 rendering example: E301 at line 3, col 16 ('smaa').
BAD = "name: x\n\nentry: close < smaa(20) * 0.95\nexit: held >= 5d\nsize: 10% of equity\n"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    ex = tmp_path / "rules" / "examples"
    ex.mkdir(parents=True)
    for name, text in EXAMPLES.items():
        (ex / name).write_text(text)
    return tmp_path


@pytest.fixture
def app(project: Path, raw_root: Path) -> FastAPI:
    env = {"TRDL_RAW_ROOT": str(raw_root), "TRDL_DATA_DIR": str(project / "data")}
    settings = load_settings(environ=env, project_root=project)
    return create_app(settings, port=PORT, csrf_token=TOKEN, environ=env)


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    c = TestClient(app, base_url=BASE, raise_server_exceptions=False, follow_redirects=False)
    c.cookies.set(CSRF_COOKIE, TOKEN)
    return c


def _user(project: Path) -> Path:
    return project / "rules" / "user"


def _snapshot(d: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(d.iterdir())}


# --- /api/check ------------------------------------------------------------------------------


def test_view_mounted(app: FastAPI) -> None:
    assert "rules" in app.state.views


def test_check_e301_matches_library_and_cli_rendering(client: TestClient) -> None:
    r = client.post("/api/check", json={"text": BAD}, headers=HDR)
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["canonical_hash"] is None and body["canonical"] is None
    report = check_source(BAD)
    expected = [
        {
            "severity": d.severity,
            "code": d.code,
            "line": d.span.line,
            "col": d.span.col,
            "end_line": d.span.end_line,
            "end_col": d.span.end_col,
            "message": d.message,
            "hint": d.hint,
        }
        for d in report.diagnostics
    ]
    assert body["diagnostics"] == expected
    e301 = next(d for d in body["diagnostics"] if d["code"] == "E301")
    assert (e301["line"], e301["col"]) == (3, 16)
    assert e301["severity"] == "error"
    assert e301["message"] == "unknown function 'smaa'"
    assert e301["hint"] == "did you mean 'sma'?"
    assert body["rendered"] == E.render(BAD, None, report.diagnostics)
    assert "<rule>:3:16: error[E301]: unknown function 'smaa'\n" in body["rendered"]
    assert "  3 | entry: close < smaa(20) * 0.95\n" in body["rendered"]


def test_check_crlf_text_has_same_positions(client: TestClient) -> None:
    lf = client.post("/api/check", json={"text": BAD}, headers=HDR).json()
    crlf = client.post("/api/check", json={"text": BAD.replace("\n", "\r\n")}, headers=HDR).json()
    assert crlf["diagnostics"] == lf["diagnostics"]


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_examples_check_ok_with_canonical_hash(client: TestClient, name: str) -> None:
    text = EXAMPLES[name]
    body = client.post("/api/check", json={"text": text}, headers=HDR).json()
    assert body["ok"] is True, body["rendered"]
    assert all(d["severity"] == "warning" for d in body["diagnostics"])
    rule = parse(text)
    assert body["canonical_hash"] == rule_body_hash(rule, text)
    assert body["canonical"] == canonical_full(rule, text)
    report = check_source(text)
    assert body["warmup_bars"] == report.warmup_bars
    assert body["params"] == report.resolved_params()


def test_event_stub_reports_w104(client: TestClient) -> None:
    body = client.post(
        "/api/check", json={"text": EXAMPLES["event_8k_stub.trdl"]}, headers=HDR
    ).json()
    assert "W104" in {d["code"] for d in body["diagnostics"]}


def test_check_form_with_params(client: TestClient) -> None:
    text = EXAMPLES["sma_dip.trdl"]
    r = client.post("/api/check", data={"text": text, "params": "dip=0.93, tp=5%"}, headers=HDR)
    body = r.json()
    assert body["ok"] is True
    assert body["params"]["dip"] == pytest.approx(0.93)
    assert body["params"]["tp"] == pytest.approx(0.05)
    # hash identifies the rule body, independent of overrides
    assert body["canonical_hash"] == rule_body_hash(parse(text), text)


@pytest.mark.parametrize(
    ("params", "code"),
    [("dip=0.5", "E502"), ("nope=1", "E505"), ("dip", "E505"), ({"dip": "0.931"}, "E502")],
)
def test_check_bad_params(client: TestClient, params: object, code: str) -> None:
    body = client.post(
        "/api/check", json={"text": EXAMPLES["sma_dip.trdl"], "params": params}, headers=HDR
    ).json()
    assert body["ok"] is False
    assert code in {d["code"] for d in body["diagnostics"]}


def test_check_htmx_returns_fragment(client: TestClient) -> None:
    r = client.post("/api/check", data={"text": BAD}, headers={**HDR, "HX-Request": "true"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "<html" not in r.text
    assert 'data-line="3" data-col="16"' in r.text
    assert 'data-error-lines="3"' in r.text
    assert "error[E301]" in r.text and "did you mean &#39;sma&#39;?" in r.text


def test_check_htmx_ok_shows_hash_and_canonical(client: TestClient) -> None:
    text = EXAMPLES["sma_dip.trdl"]
    r = client.post("/api/check", data={"text": text}, headers={**HDR, "HX-Request": "true"})
    assert rule_body_hash(parse(text), text) in r.text
    assert "Canonical form" in r.text


def test_check_requires_csrf(client: TestClient) -> None:
    assert client.post("/api/check", json={"text": BAD}).status_code == 403


@pytest.mark.parametrize("body", [{}, {"text": 3}, {"text": "x", "params": 5}])
def test_check_rejects_bad_body(client: TestClient, body: dict) -> None:
    r = client.post("/api/check", json=body, headers=HDR)
    assert r.status_code == 422
    assert r.json()["ok"] is False


# --- pages -----------------------------------------------------------------------------------


def test_rules_list_shows_examples_and_user(client: TestClient, project: Path) -> None:
    _user(project).mkdir(parents=True)
    (_user(project) / "mine.trdl").write_text(BAD)
    r = client.get("/rules")
    assert r.status_code == 200
    for name in EXAMPLES:
        assert f'href="/rules/{name}"' in r.text
    assert 'href="/rules/mine.trdl"' in r.text
    assert "1 error" in r.text


def test_editor_page_example_is_read_only(client: TestClient) -> None:
    r = client.get("/rules/sma_dip.trdl")
    assert r.status_code == 200
    text = EXAMPLES["sma_dip.trdl"]
    assert rule_body_hash(parse(text), text) in r.text
    assert "read-only" in r.text
    assert 'action="/rules/new"' in r.text
    assert 'hx-post="/api/check"' in r.text
    assert "delay:400ms" in r.text
    assert f'value="{TOKEN}"' in r.text


def test_editor_missing_rule_404(client: TestClient) -> None:
    assert client.get("/rules/missing.trdl").status_code == 404


# --- saving ----------------------------------------------------------------------------------


def _post(client: TestClient, url: str, **data: str):
    return client.post(url, data={"csrf_token": TOKEN, **data})


def test_new_save_and_overwrite(client: TestClient, project: Path) -> None:
    r = _post(client, "/rules/new", name="my_rule")
    assert r.status_code == 303 and r.headers["location"] == "/rules/my_rule.trdl?saved=1"
    path = _user(project) / "my_rule.trdl"
    starter = path.read_text()
    assert starter.startswith("name: my_rule\n")
    assert check_source(starter).ok
    page = client.get(r.headers["location"])
    assert page.status_code == 200 and "Saved to" in page.text
    assert 'action="/rules/my_rule.trdl"' in page.text

    r = _post(client, "/rules/my_rule.trdl", text=BAD.replace("\n", "\r\n"))
    assert r.status_code == 303
    assert path.read_bytes() == BAD.encode()
    assert not [p for p in _user(project).iterdir() if p.name.endswith(".tmp")]

    assert _post(client, "/rules/new", name="my_rule.trdl", text="x").status_code == 409
    assert path.read_text() == BAD


def test_save_as_copy_of_example(client: TestClient, project: Path) -> None:
    text = EXAMPLES["sma_dip.trdl"]
    r = _post(client, "/rules/new", name="my_dip", text=text)
    assert r.status_code == 303
    assert (_user(project) / "my_dip.trdl").read_text() == text


def test_examples_are_read_only(client: TestClient, project: Path) -> None:
    ex = project / "rules" / "examples"
    before = _snapshot(ex)
    assert _post(client, "/rules/sma_dip.trdl", text="name: hacked\n").status_code == 403
    assert _post(client, "/rules/new", name="sma_dip", text="name: hacked\n").status_code == 403
    assert _snapshot(ex) == before
    assert not (_user(project) / "sma_dip.trdl").exists()


def test_save_requires_csrf(client: TestClient, project: Path) -> None:
    r = client.post("/rules/new", data={"name": "x"})
    assert r.status_code == 403
    assert not _user(project).exists()


@pytest.mark.parametrize(
    "name",
    [
        "Upper.trdl",
        "a.txt",
        "a",
        "..trdl",
        "a-b.trdl",
        "a b.trdl",
        "x" * 65 + ".trdl",
        ".hidden.trdl",
        "..%2Fevil.trdl",
        "%2e%2e%2fevil.trdl",
    ],
)
def test_invalid_names_rejected(client: TestClient, project: Path, name: str) -> None:
    get = client.get(f"/rules/{name}")
    post = _post(client, f"/rules/{name}", text=BAD)
    assert get.status_code in (400, 404)
    assert post.status_code in (400, 404, 405)
    if name != "a":  # bare stems are completed to "<stem>.trdl" by the new-rule form
        assert _post(client, "/rules/new", name=name, text=BAD).status_code == 400
    written = [p for p in project.rglob("*") if p.is_file() and p.read_bytes() == BAD.encode()]
    assert written == []


def test_traversal_names_unit() -> None:
    for bad in ("../x.trdl", "..\\x.trdl", "/etc/x.trdl", "x.trdl/", "x.trdl\n", ""):
        assert not R.valid_name(bad)
    assert R.valid_name("sma_dip_2.trdl")


def test_symlinks_not_followed(client: TestClient, project: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.trdl"
    outside.write_text(EXAMPLES["sma_dip.trdl"])
    user = _user(project)
    user.mkdir(parents=True)
    (user / "link.trdl").symlink_to(outside)
    assert client.get("/rules/link.trdl").status_code == 404
    assert "link.trdl" not in client.get("/rules").text
    assert _post(client, "/rules/link.trdl", text=BAD).status_code == 403
    assert outside.read_text() == EXAMPLES["sma_dip.trdl"]


def test_symlinked_user_dir_refused(client: TestClient, project: Path, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _user(project).symlink_to(elsewhere, target_is_directory=True)
    assert _post(client, "/rules/new", name="x", text=BAD).status_code == 403
    assert list(elsewhere.iterdir()) == []


def test_user_dir_under_raw_root_refused(project: Path, raw_root: Path) -> None:
    env = {"TRDL_RAW_ROOT": str(project / "rules"), "TRDL_DATA_DIR": str(raw_root)}
    settings = load_settings(environ=env, project_root=project)
    from trdl.config import RawRootWriteError

    with pytest.raises(RawRootWriteError):
        R.save_user_rule(settings, "x.trdl", BAD, create=True)
    assert not _user(project).exists()
