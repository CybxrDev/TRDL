"""Dashboard app factory and server entry point (M6 spec §1, §2, §4.10, §4.11).

Invariants:
- `serve` binds 127.0.0.1 only (`check_bind` refuses anything else), single worker, no proxy
  headers trusted.
- Templates never receive `.env` values: the settings page renders a fixed allowlist built by
  `allowlisted_settings`; error pages show the exception class + a scrubbed message only.
- Tracebacks go only to the local log file `<data_dir>/dashboard/dashboard.log`, scrubbed.
- The dashboard writes only under `<data_dir>/dashboard/` (checked against `raw_root`).
- Background jobs: `app.state.jobs` (`JobManager`, one spawned worker), shut down with the
  app lifespan.
- View modules under `trdl.dashboard.views` are mounted when present; each exposes `router`.
"""

from __future__ import annotations

import importlib
import logging
import threading
import webbrowser
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from trdl import __version__
from trdl.config import EngineConfig, Settings
from trdl.dashboard.security import (
    CSRF_FIELD,
    Scrubber,
    ScrubbingFormatter,
    SecurityMiddleware,
    check_bind,
    new_csrf_token,
    secret_values,
)
from trdl.safeguards.periods import PeriodError, effective_periods, holdout_lock_start

PKG_DIR = Path(__file__).parent
TEMPLATES_DIR = PKG_DIR / "templates"
STATIC_DIR = PKG_DIR / "static"
DEFAULT_PORT = 8765
LOGGER_NAME = "trdl.dashboard"
VIEW_MODULES = (
    "rules",
    "jobs",
    "results",
    "trades",
    "trials",
    "screen",
    "holdout",
    "quality",
)

log = logging.getLogger(LOGGER_NAME)


def dashboard_dir(settings: Settings) -> Path:
    """`<data_dir>/dashboard`, verified to be outside the read-only raw root."""
    return settings.ensure_writable(settings.data_dir / "dashboard")


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())) or "."
    except ValueError:
        return "(outside repository)"


def allowlisted_settings(
    settings: Settings, environ: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Non-secret settings for the settings page. Fixed allowlist; never reads secrets.

    Paths are shown relative to the repository (the raw root only as configured/read-only).
    """
    cfg = EngineConfig()
    try:
        periods, reason = effective_periods(environ=environ)
        period_rows = [
            {"name": n, "start": s.isoformat(), "end": e.isoformat() if e else "latest session"}
            for n, (s, e) in periods.items()
        ]
        period_error = None
        lock = holdout_lock_start(periods).isoformat()
    except PeriodError as e:
        period_rows, reason, lock, period_error = [], None, None, type(e).__name__
    return {
        "paths": [
            ("Data directory", _rel(settings.data_dir, settings.project_root)),
            ("Dashboard state", _rel(settings.data_dir / "dashboard", settings.project_root)),
            ("User rules", "rules/user"),
            ("Example rules (read-only)", "rules/examples"),
            ("Raw data root", "configured, read-only"),
        ],
        "periods": period_rows,
        "period_override": bool(reason),
        "period_error": period_error,
        "holdout_lock_start": lock,
        "cost_tiers": [
            {
                "name": t.name,
                "min_mdv20_musd": f"{t.min_mdv20_usd / 1e6:g}",
                "half_spread_bps": f"{t.half_spread_bps:g}",
                "slippage_bps": f"{t.slippage_bps:g}",
            }
            for t in cfg.cost_tiers
        ],
        "costs": [
            ("Costs enabled by default", "yes" if cfg.costs_enabled else "no"),
            ("Commission per share", f"${cfg.commission_per_share:g}"),
            ("Commission minimum", f"${cfg.commission_min:g}"),
            ("Commission cap (fraction of notional)", f"{cfg.commission_max_frac:.2%}"),
            ("Sell fee", f"{cfg.sell_fee_bps:g} bps"),
            ("Impact coefficient", f"{cfg.impact_coeff_bps:g} bps"),
        ],
        "fill_model": [
            ("Signal timing", "decided on a session's close, filled at the next session's open"),
            ("Max participation", f"{cfg.max_participation:.2%} of average daily volume"),
            ("Stop and target in one bar", "stop assumed hit first"),
            ("Gap through stop", "filled at the open, not the stop price"),
            ("Initial cash", f"${cfg.initial_cash:,.0f}"),
            ("Unknown delisting haircut", f"{cfg.haircut_unknown:.0%}"),
            ("Stale-exit sessions", str(cfg.stale_exit_sessions)),
        ],
    }


def _setup_log(settings: Settings, scrubber: Scrubber, log_path: Path | None) -> Path:
    path = log_path or dashboard_dir(settings) / "dashboard.log"
    path = settings.ensure_writable(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for h in list(log.handlers):
        if getattr(h, "_trdl_dashboard", False):
            log.removeHandler(h)
            h.close()
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(ScrubbingFormatter(scrubber))
    handler._trdl_dashboard = True  # type: ignore[attr-defined]
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    return path


def render(
    request: Request, name: str, context: Mapping[str, Any] | None = None, status: int = 200
) -> HTMLResponse:
    """Render a template with the CSRF token, version and nav context injected."""
    app = request.app
    ctx: dict[str, Any] = {
        "csrf_token": app.state.csrf_token,
        "csrf_field": CSRF_FIELD,
        "version": __version__,
        "path": request.url.path,
        **(context or {}),
    }
    header = getattr(app.state, "header_context", None)  # trials page header bar (views.trials)
    if header is not None and "header" not in ctx:
        ctx["header"] = header(request)
    return app.state.templates.TemplateResponse(request, name, ctx, status_code=status)


def create_app(
    settings: Settings,
    *,
    port: int = DEFAULT_PORT,
    csrf_token: str | None = None,
    log_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> FastAPI:
    """Build the dashboard app. `environ` (tests) defaults to `os.environ`."""
    scrubber = Scrubber(secret_values(settings, environ))
    token = csrf_token or new_csrf_token()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            app.state.jobs.shutdown()

    app = FastAPI(
        title="TRDL dashboard",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.environ = environ
    app.state.scrubber = scrubber
    app.state.csrf_token = token
    app.state.port = port
    app.state.log_path = _setup_log(settings, scrubber, log_path)
    # Job queue: marks jobs a previous server left queued/running as interrupted.
    from trdl.dashboard.jobs import JobManager

    app.state.jobs = JobManager.for_settings(settings, environ=environ, scrub=scrubber)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    app.state.templates = templates

    app.add_middleware(SecurityMiddleware, port=port, csrf_token=token)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> Response:
        message = scrubber(exc.detail) if exc.detail else ""
        if _wants_json(request):
            return JSONResponse({"ok": False, "error": message}, status_code=exc.status_code)
        return render(
            request,
            "error.html",
            {"status": exc.status_code, "error_type": "HTTP error", "message": message},
            status=exc.status_code,
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> Response:
        log.error("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
        message = scrubber(exc)
        if _wants_json(request):
            return JSONResponse(
                {"ok": False, "error": {"type": type(exc).__name__, "message": message}},
                status_code=500,
            )
        return render(
            request,
            "error.html",
            {"status": 500, "error_type": type(exc).__name__, "message": message},
            status=500,
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"ok": True, "version": __version__}

    @app.get("/settings", response_class=HTMLResponse)
    async def settings_page(request: Request) -> HTMLResponse:
        return render(request, "settings.html", {"s": allowlisted_settings(settings, environ)})

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return render(request, "index.html", {"views": app.state.views})

    app.state.views = _mount_views(app)
    return app


def _wants_json(request: Request) -> bool:
    return request.url.path.startswith("/api/") or "application/json" in request.headers.get(
        "accept", ""
    )


def _mount_views(app: FastAPI) -> list[str]:
    mounted = []
    for name in VIEW_MODULES:
        modname = f"trdl.dashboard.views.{name}"
        try:
            mod = importlib.import_module(modname)
        except ModuleNotFoundError as e:
            if e.name in (modname, "trdl.dashboard.views"):
                continue
            raise
        app.include_router(mod.router)
        install = getattr(mod, "install", None)  # optional per-view app hook (trials page header)
        if install is not None:
            install(app)
        mounted.append(name)
    return mounted


def serve(
    settings: Settings,
    *,
    port: int = DEFAULT_PORT,
    host: str = "127.0.0.1",
    open_browser: bool = True,
) -> None:
    """Run the dashboard with uvicorn. Refuses any bind address other than 127.0.0.1."""
    check_bind(host, port)
    import uvicorn

    app = create_app(settings, port=port)
    console = logging.StreamHandler()
    console.setFormatter(ScrubbingFormatter(app.state.scrubber, "%(levelname)s %(message)s"))
    root = logging.getLogger()
    root.addHandler(console)
    root.setLevel(logging.INFO)
    url = f"http://127.0.0.1:{port}/"
    if open_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    print(f"TRDL dashboard on {url} (Ctrl+C to stop)")
    uvicorn.run(
        app,
        host=host,
        port=port,
        workers=1,
        proxy_headers=False,
        server_header=False,
        log_config=None,
    )
