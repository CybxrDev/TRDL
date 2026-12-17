# M6 spec — local dashboard

Authoritative inputs: `docs/DECISIONS.md` (D-005..D-007, D-022, D-023, D-040), `specs/M2-spec.md` §7 (diagnostics), `specs/M3-spec.md` §3, §5, §9, §10, §11.

Goal: a local, single-user web UI over the existing CLI capabilities. **The dashboard adds no new research logic**: every computation calls the same library functions the CLI uses (rule check, evaluator, holdout flow, trial registry, quality report). It must make the honest path the easy path: trial counts and the deflated-Sharpe hurdle are always visible, holdout use requires a deliberate typed confirmation, and a failing verdict is shown before any chart.

Out of scope: multi-user, authentication beyond localhost hardening, remote access, live data, editing past runs.

---

## 1. Technology choice

**FastAPI + Jinja2 server-rendered HTML + HTMX (vendored) + server-side SVG charts.**

Why (vs a Vite/React SPA):
- One language and toolchain (Python/uv) — no Node build, no `node_modules`, nothing to keep in sync between a JS bundle and Python types.
- Testable end-to-end with FastAPI's `TestClient` (API + rendered HTML assertions) — required smoke/API tests need no browser.
- No external CDN at runtime: `htmx.min.js` (one file, pinned version, sha256 recorded in `static/VENDORED.md`) and our CSS are served from package static files; charts are SVG strings produced by Python, so there is no JS chart library at all.
- The UI is forms + tables + a few charts + one polling progress bar: HTMX partial swaps cover this; an SPA's client state is unnecessary complexity.
- Trade-off accepted: chart interactivity is limited (hover tooltips via SVG `<title>` and a ~60-line vanilla JS file for the editor gutter); good enough for a research tool.

Dependencies (added with `uv add`): `fastapi`, `uvicorn` (no `[standard]` extras needed), `jinja2`, `python-multipart`, `markdown-it-py`; dev: `httpx` (TestClient).

Package: `src/trdl/dashboard/{app.py, security.py, jobs.py, worker.py, charts.py, views/*.py, templates/*.html, static/{htmx.min.js, app.js, app.css}}`.

## 2. Process model and security (normative)

- `trdl dashboard [--port 8765] [--no-browser]` starts uvicorn bound to **127.0.0.1 only**; there is no `--host` option and the app refuses to start if asked to bind anything else (check in `app.serve`). Single uvicorn worker.
- **DNS-rebinding / cross-site defence:** middleware rejects (400) any request whose `Host` is not `127.0.0.1:<port>` or `localhost:<port>`; every state-changing request is `POST` and must carry a CSRF token (random per server start, double-submit: cookie `SameSite=Strict` + hidden form field / `HX-` header) and an `Origin` (when present) equal to the served origin. No CORS headers. Response headers: `Content-Security-Policy: default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`.
- **Secrets:** the app never reads `.env` values into templates. A settings page shows a fixed allowlist of non-secret settings (data paths relative to the repo, periods, cost tiers, fill model). Error pages show an error class + message passed through a scrubber that replaces any configured secret value and any `Authorization`/`key=` pattern with `***`; tracebacks go only to the local log file (also scrubbed). Test T-DASH-SEC sets fake secret env values and asserts they appear in no response body or log.
- **Files:** rules are read/written only inside `rules/user/` (new; `rules/examples/` is read-only in the UI). Names must match `^[a-z0-9_]{1,64}\.trdl$`; resolved paths must stay inside the directory (no traversal, no symlinks followed). No endpoint takes a filesystem path.
- **Raw data stays read-only**; the dashboard writes only under `data/dashboard/` and `rules/user/`, plus what the called library functions already write (run log, run dirs, eval dirs, frozen files).
- **Holdout information hygiene:** no page renders prices, returns or bars dated in the holdout period (D-005) unless they come from a completed holdout evaluation of that strategy. Trade check cards for development/validation runs fetch raw bars only up to the run's end date (via the store's guarded read path, so the guard enforces it).

## 3. Background jobs

- One worker **process** (`ProcessPoolExecutor(max_workers=1, mp_context="spawn")`) — one heavy job at a time (8 GB RAM); FIFO queue in the server process; max queue length 5 (further submissions 429).
- Job record `data/dashboard/jobs/<job_id>.json` (atomic writes): `job_id, kind ∈ {check_data, backtest, eval, holdout_eval, runs_verify, quality_report}, created/started/finished_utc, status ∈ {queued, running, done, failed, cancelled, interrupted}, rule_name, rule_sha256, params, period, progress {phase, done, total, message}, result {run_id | eval_id}, error {type, message (scrubbed)}`.
- Progress: the worker passes a `progress(phase, done, total, message="")` callable into the evaluator/engine; it writes `progress` into the job file at most every 0.5 s. Requires an optional `progress` parameter in `eval/runner.py` and `engine.run` (default `None`, no behaviour change) — added by job worker.
- Cancel: `POST /jobs/{id}/cancel` sets a cancel flag (file) checked in the progress hook ⇒ `JobCancelled` raised in the worker ⇒ status `cancelled`. If the worker does not react within 10 s, the process is terminated and the pool recreated. Partially completed runs are whatever the library already logged (the run log is append-only; a cancelled job never fabricates or deletes rows).
- Server start marks jobs left `running`/`queued` as `interrupted`.
- Periods allowed for `backtest`/`eval` jobs: `dev`, `validation`, `research` (M3 §2). A request naming `holdout` or dates touching the holdout is rejected 403 before queuing (and the library guard would refuse anyway — defence in depth). Holdout evaluation exists only as the `holdout_eval` job created by the §4.7 flow.

## 4. Pages and endpoints

All pages share a header bar: **global trial count N_raw**, current **DSR hurdle** (the Sharpe ratio at which DSR = 0.95 for N_raw and the median track length of logged runs — computed by `eval/trials.py`), run-log chain status (last verify result), data snapshot hash (short), and a "holdout locked" indicator.

| # | route | content |
|---|---|---|
| 4.1 | `GET /` | recent jobs, recent evals (verdict first), quick links |
| 4.2 | `GET /rules`, `GET /rules/{name}`, `POST /rules/{name}` (save), `POST /rules/new` | list of example + user rules; editor page: `<textarea>` with line-number gutter; diagnostics panel |
| 4.3 | `POST /api/check` (form/JSON: `text`, optional `params`) → JSON `{ok, diagnostics:[{severity, code, line, col, end_line, end_col, message, hint}], warmup_bars, params, canonical_hash}`; HTMX variant returns the diagnostics fragment | live check, debounced 400 ms; uses `dsl.check` exactly; line/col are 1-based as in the M2 §7 rendering; clicking a diagnostic moves the caret (app.js) |
| 4.4 | `POST /api/jobs` (`kind`, `rule_name`, `params`, `period`) → `{job_id}`; `GET /jobs/{id}` (page) and `GET /jobs/{id}/progress` (fragment, polled every 1 s via `hx-trigger="every 1s"` until terminal) | run backtest (dev/validation) or full research eval (R); shows the trial count **before** submission ("this will be trial #N+1; hurdle now X") |
| 4.5 | `GET /evals/{eval_id}`, `GET /runs/{run_id}` | **results**: verdict banner first (PROMISING / REJECT with failing criteria listed first; "too good — check for a leak" banner when present), criteria table C1–C12 (value / threshold / pass, from `report.json`), equity chart: strategy vs SPY buy-and-hold vs random-entry band (p5–p95 and median of `random_select` seeds), drawdown chart, per-year table, metrics table (dev / val / R columns), cost & delisting sensitivity lines, assumptions labels (cost tiers, borrow, unknown-delisting haircut), links to artefacts (report.md, csvs) |
| 4.6 | `GET /runs/{run_id}/trades?page=&sid=&exit_reason=&sort=`, `GET /runs/{run_id}/trades/{n}` | trade list (paged 100, sortable, filter by exit reason/delist class/suspect flag); **check card** per trade: entry/exit sessions, signal session, raw and adjusted prices, costs breakdown, exit reason, split_basis_note, delist_class/haircut (D-033), suspect_corporate_action, raw OHLCV bars from signal−3 to exit+1 (guarded; capped at run end), the M1 re-run/verify command for this trade |
| 4.7 | `GET /holdout`, `GET /holdout/{strategy_hash}`, `POST /holdout/{strategy_hash}/unlock` | frozen strategies (from `data/frozen/`), research verdict, unlock state, trial count at freeze. Unlock form requires: (a) typed confirmation exactly `UNLOCK <first 12 hex of hash>`, (b) reason ≥ 20 characters, (c) checkbox "I will not modify this strategy after seeing holdout results". On submit the server calls the holdout-flow unlock function (which enforces D-006/D-022: clean tree, git sha binding, once per hash) and shows any refusal verbatim; on success it queues exactly one `holdout_eval` job. A second attempt shows the refusal. No other route can start a holdout run |
| 4.8 | `GET /trials` (paged), `POST /api/runs/verify` (job) | run-log history: seq, time, run_kind, counts_as_trial, family, rule/strategy hash, period, Sharpe, trades, verdict link; global N_raw, N_eff, V[SR], hurdle; family counts shown as informational (D-023); chain verify result |
| 4.9 | `GET /quality` | latest `data/reports/quality/*/data_quality.md` (or `reports/data_quality.md`) rendered with `markdown-it-py` (`html=False`, so no raw HTML injection) + EDGAR (M4) and minute (M5) sections when present; button to regenerate (job) |
| 4.10 | `GET /settings` | allowlisted non-secret settings (§2) |
| 4.11 | `GET /healthz` | `{"ok": true, "version": …}` |

Read access to DuckDB: the dashboard opens the run log `read_only=True` per request; if the writer holds the lock, retry 3× with 200 ms backoff, then render "run log busy" (never block the UI for long). All writes go through the library functions in the worker process.

## 5. Charts — pure functions → SVG strings

- `equity_chart(series: dict[str, list[(date, float)]], band: (dates, p5, p50, p95) | None, log_scale=False) -> str`, `drawdown_chart(...)`, `bar_table` helpers. Deterministic output (fixed float formatting) so tests can snapshot.
- Inputs normalised to 1.0 at the first common session; missing values break the polyline (no interpolation). Axes: date ticks by year/month; y ticks 5–7 nice numbers. Colours: strategy, SPY, band — colour-blind-safe palette, plus line style differences (dash for SPY) so it reads in greyscale.
- Random band data: baselines must persist per-session p5/p50/p95 equity of `random_select` seeds as `baseline_band.csv` in the eval dir; this belongs in `eval/report.py` (one function, no change to criteria).

## 6. Tests

| id | test |
|---|---|
| T-DASH-API | `/api/check` returns diagnostics with correct line/col for a known-bad rule (E301 example of M2 §7) and ok for examples; `/api/jobs` validates kind/period, rejects holdout (403), queue limit (429); job lifecycle with a fake fast job: queued→running→done, progress updates, cancel, interrupted-on-restart |
| T-DASH-SEC | Host header check (400 for `evil.com`), CSRF required on every POST (403 without token), Origin mismatch 403, CSP header present, bind address refusal, path traversal names rejected, fake secret env values absent from all page bodies and the log |
| T-DASH-HO | unlock requires exact typed phrase, reason length, checkbox; calls the library unlock once; library refusal surfaced; second unlock refused; no other endpoint can start a holdout job |
| T-DASH-CHART | SVG snapshot tests (normalisation, gaps, band, log scale) and validity (parses as XML) |
| T-DASH-HYG | dev-run trade check card never includes bars after the run end; no holdout-dated numbers on any page of a fixture with a dev run |
| T-DASH-SMOKE | on the synthetic fixture (synthetic data + one completed eval + one run + one frozen strategy): GET every page → 200, no `Traceback`, no `http://`/`https://` URLs in `<script src>`/`<link href>`, each page contains its key headings; static files served with correct content types |

## 7. Proposed decisions
- **P-M6-1** Stack: FastAPI + Jinja2 + vendored HTMX + server-side SVG (§1).
- **P-M6-2** Dashboard binds 127.0.0.1 only, CSRF + Host checks mandatory (§2).
- **P-M6-3** Holdout unlock via typed confirmation in the UI is allowed, but only through the holdout-flow library path, and only one holdout job per unlock (§4.7).
- **P-M6-4** Holdout information hygiene (§2): no holdout-dated prices/returns shown outside completed holdout evaluations.
