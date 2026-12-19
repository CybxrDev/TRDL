"""Rules list, editor and live check (M6 spec §2 Files, §4.2, §4.3).

Invariants:
- Checking calls `trdl.dsl.check.check_source` exactly (the library `rule check` uses); the
  diagnostics keep its codes and 1-based ``line``/``col`` (``end_col`` exclusive), and
  ``rendered`` is `trdl.dsl.errors.render` of the same diagnostics (the M2 §7 CLI format).
- ``canonical_hash`` is `rule_body_hash` (sha256 of the canonical body), only when the rule has
  no errors; the canonical form shown is `canonical_full`.
- Files: rules are listed from ``rules/examples`` (read-only) and ``rules/user``; only
  ``rules/user`` is ever written. Names must match ``^[a-z0-9_]{1,64}\\.trdl$``; symlinks are
  never followed and resolved paths must stay inside their directory. No endpoint takes a path.
- A user rule may not take an example's name (so ``/rules/{name}`` is unambiguous).
- Browser text is normalised to ``\\n`` line endings before checking or saving, so line/col
  match what ``trdl rule check`` reports for the saved file.
"""

from __future__ import annotations

import json
import os
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from trdl.config import Settings
from trdl.dashboard.app import render
from trdl.dsl import errors as E
from trdl.dsl.canonical import canonical_full, rule_body_hash
from trdl.dsl.check import check_source
from trdl.dsl.parser import parse
from trdl.edgar.provider import edgar_events_available

router = APIRouter()

NAME_RE = re.compile(r"^[a-z0-9_]{1,64}\.trdl$")
MAX_RULE_BYTES = 256 * 1024
EXAMPLES = "examples"
USER = "user"

STARTER = """name: {stem}
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: close < sma(20) * 0.95
  rank by close / sma(20) asc
exit: gain > 6% or loss > 3% or held >= 5d
size: 10% of equity
"""


# --------------------------------------------------------------------------------------------
# Files


def rules_root(settings: Settings) -> Path:
    return settings.project_root / "rules"


def _dir(settings: Settings, kind: str) -> Path:
    return rules_root(settings) / kind


def valid_name(name: str) -> bool:
    return bool(NAME_RE.fullmatch(name))


def _require_name(name: str) -> str:
    if not valid_name(name):
        raise HTTPException(400, "invalid rule name: use 1-64 of a-z 0-9 _ and end in .trdl")
    return name


def _safe_path(directory: Path, name: str) -> Path | None:
    """``directory/name`` if it is a regular file (no symlink) inside ``directory``."""
    if not valid_name(name) or not directory.is_dir() or directory.is_symlink():
        return None
    path = directory / name
    if path.is_symlink() or not path.is_file():
        return None
    if path.resolve().parent != directory.resolve():
        return None
    return path


def _read(path: Path) -> str:
    data = path.read_bytes()[: MAX_RULE_BYTES + 1]
    if len(data) > MAX_RULE_BYTES:
        raise HTTPException(413, "rule file too large")
    return normalise(data.decode("utf-8", errors="replace"))


@dataclass(frozen=True, slots=True)
class RuleFile:
    name: str
    kind: str  # EXAMPLES | USER
    text: str

    @property
    def read_only(self) -> bool:
        return self.kind == EXAMPLES


def find_rule(settings: Settings, name: str) -> RuleFile | None:
    """Example first (examples shadow nothing: user rules cannot take example names)."""
    for kind in (EXAMPLES, USER):
        path = _safe_path(_dir(settings, kind), name)
        if path is not None:
            return RuleFile(name, kind, _read(path))
    return None


def list_rules(settings: Settings) -> list[RuleFile]:
    out: list[RuleFile] = []
    for kind in (EXAMPLES, USER):
        d = _dir(settings, kind)
        if not d.is_dir() or d.is_symlink():
            continue
        for name in sorted(p.name for p in d.iterdir()):
            path = _safe_path(d, name)
            if path is not None:
                out.append(RuleFile(name, kind, _read(path)))
    return out


def save_user_rule(settings: Settings, name: str, text: str, *, create: bool) -> Path:
    """Atomically write ``rules/user/<name>``. ``create`` refuses an existing name (409)."""
    _require_name(name)
    if _dir(settings, EXAMPLES).joinpath(name).exists():
        raise HTTPException(403, f"'{name}' is an example rule (read-only); save under a new name")
    root = rules_root(settings)
    if root.is_symlink():
        raise HTTPException(403, "rules directory is a symlink; refusing to write")
    d = _dir(settings, USER)
    if d.is_symlink():
        raise HTTPException(403, "rules/user is a symlink; refusing to write")
    d = settings.ensure_writable(d)
    d.mkdir(parents=True, exist_ok=True)
    target = d / name
    if target.is_symlink():
        raise HTTPException(403, "refusing to overwrite a symlink")
    if create and target.exists():
        raise HTTPException(409, f"rule '{name}' already exists")
    data = normalise(text).encode("utf-8")
    if len(data) > MAX_RULE_BYTES:
        raise HTTPException(413, "rule text too large")
    tmp = d / f".{name}.{secrets.token_hex(6)}.tmp"
    try:
        with open(tmp, "xb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


# --------------------------------------------------------------------------------------------
# Check


def normalise(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def parse_params(raw: Any) -> tuple[dict[str, str], list[E.Diagnostic]]:
    """``params`` as a mapping or ``"k=v, k=v"`` text → overrides + E505 for malformed items."""
    if raw is None or raw == "":
        return {}, []
    if isinstance(raw, Mapping):
        return {str(k): str(v) for k, v in raw.items()}, []
    out: dict[str, str] = {}
    bad: list[E.Diagnostic] = []
    for item in re.split(r"[,\n]", str(raw)):
        item = item.strip()
        if not item:
            continue
        key, sep, value = item.partition("=")
        if not sep or not key.strip() or not value.strip():
            bad.append(E.diag(E.E505, E.NO_SPAN, f"param override {item!r}: expected k=v"))
            continue
        out[key.strip()] = value.strip()
    return out, bad


def check_text(text: str, params: Any = None, *, events_available: bool = False) -> dict[str, Any]:
    """§4.3 payload for ``text`` (plus ``canonical`` and the CLI ``rendered`` text).
    ``events_available``: the EDGAR event tables exist (suppresses W104), as `trdl rule check`
    passes it (`edgar_events_available(settings)`)."""
    text = normalise(text)
    overrides, bad = parse_params(params)
    report = check_source(text, overrides=overrides, events_available=events_available)
    diags = E.sort_diagnostics([*report.diagnostics, *bad]) if bad else report.diagnostics
    ok = report.ok and not bad
    canonical = canonical_hash = None
    if ok:
        rule = parse(text)
        canonical = canonical_full(rule, text)
        canonical_hash = rule_body_hash(rule, text)
    return {
        "ok": ok,
        "diagnostics": [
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
            for d in diags
        ],
        "warmup_bars": report.warmup_bars if ok else None,
        "params": report.resolved_params() if ok else {},
        "canonical_hash": canonical_hash,
        "canonical": canonical,
        "rendered": E.render(text, None, diags),
    }


def _summary(rule: RuleFile, events: bool) -> dict[str, Any]:
    c = check_text(rule.text, events_available=events)
    errors = sum(d["severity"] == "error" for d in c["diagnostics"])
    return {
        "name": rule.name,
        "kind": rule.kind,
        "ok": c["ok"],
        "errors": errors,
        "warnings": len(c["diagnostics"]) - errors,
        "hash": c["canonical_hash"],
    }


# --------------------------------------------------------------------------------------------
# Routes


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _events(request: Request) -> bool:
    """Whether the EDGAR event tables exist (same check as `trdl rule check`)."""
    return edgar_events_available(_settings(request))


@router.get("/rules", response_class=HTMLResponse)
async def rules_page(request: Request) -> HTMLResponse:
    events = _events(request)
    rows = [_summary(r, events) for r in list_rules(_settings(request))]
    return render(request, "rules.html", {"rules": rows})


@router.post("/rules/new")
async def new_rule(request: Request) -> Response:
    form = await request.form()
    name = str(form.get("name", "")).strip()
    if name and not name.endswith(".trdl"):
        name += ".trdl"
    _require_name(name)
    text = form.get("text")
    body = str(text) if text else STARTER.format(stem=name.removesuffix(".trdl"))
    save_user_rule(_settings(request), name, body, create=True)
    return RedirectResponse(f"/rules/{name}?saved=1", status_code=303)


@router.get("/rules/{name}", response_class=HTMLResponse)
async def editor_page(request: Request, name: str) -> HTMLResponse:
    _require_name(name)
    rule = find_rule(_settings(request), name)
    if rule is None:
        raise HTTPException(404, f"rule '{name}' not found")
    return render(
        request,
        "editor.html",
        {
            "rule": rule,
            "c": check_text(rule.text, events_available=_events(request)),
            "saved": request.query_params.get("saved") == "1",
        },
    )


@router.post("/rules/{name}")
async def save_rule(request: Request, name: str) -> Response:
    _require_name(name)
    form = await request.form()
    text = form.get("text")
    if not isinstance(text, str):
        raise HTTPException(422, "missing rule text")
    save_user_rule(_settings(request), name, text, create=False)
    return RedirectResponse(f"/rules/{name}?saved=1", status_code=303)


@router.post("/api/check")
async def api_check(request: Request) -> Response:
    """JSON (``{"text", "params"?}``) or form; HTMX requests get the diagnostics fragment."""
    if "application/json" in request.headers.get("content-type", ""):
        try:
            body = json.loads(await request.body())
        except ValueError as e:
            raise HTTPException(422, "invalid JSON body") from e
        if not isinstance(body, dict):
            raise HTTPException(422, "JSON body must be an object")
        text, params = body.get("text"), body.get("params")
    else:
        form = await request.form()
        text, params = form.get("text"), form.get("params")
    if not isinstance(text, str):
        raise HTTPException(422, "missing 'text'")
    if len(text.encode("utf-8")) > MAX_RULE_BYTES:
        raise HTTPException(413, "rule text too large")
    if params is not None and not isinstance(params, str | Mapping):
        raise HTTPException(422, "'params' must be an object or 'k=v, ...' text")
    result = check_text(text, params, events_available=_events(request))
    if request.headers.get("hx-request") == "true":
        return render(request, "_diagnostics.html", {"c": result})
    return JSONResponse(result)
