"""Trade list + per-trade check cards (M6 spec §2 hygiene, §4.6).

Routes: ``GET /runs/{run_id}/trades`` (paged 100; filters exit reason, delist class, suspect,
side, year, sid/ticker; sortable) and ``GET /runs/{run_id}/trades/{n}`` (check card).

Invariants:
- `trades.csv` is read by its header: the D-050 extras and short columns are conditional
  (`report.trades`), so every column except `trade_id` may be absent and is treated as such.
  Values are shown as written (raw prices, as traded); nothing is recomputed except the
  cost breakdown, which uses the same formulas as the M1 check card (`report.trades`).
- Only runs that are in the run log are shown (the run id must match the run-dir pattern;
  it is never a path). A non-holdout run never shows a trade dated in the holdout (D-005).
- Raw bars on a card span signal−3 .. exit+1 calendar sessions, capped at the run's logged
  end date and the data end. The range is first passed through the store's guarded read
  path (`Store.corp_actions`, which runs the holdout guard with no unlock), so a range that
  reaches the holdout is refused by the guard itself; nothing is read past the cap.
- Paths in grep hints are shown relative to the project (`data/...`) or as
  ``"$TRDL_RAW_ROOT"/...``; absolute machine paths are never rendered.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import math
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from trdl.config import Settings
from trdl.dashboard.runlog_ro import RunLogBusy
from trdl.dashboard.views.trials import calendar_sessions, reader, research_bounds, settings_of
from trdl.data.paths import DataPaths
from trdl.report.trades import day_src, exit_basis
from trdl.safeguards.runlog import RunRecord

router = APIRouter()

PAGE_SIZE = 100
RUN_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$")
BARS_BEFORE = 3  # sessions before the signal session
BARS_AFTER = 1  # sessions after the exit session
HOLDOUT_KINDS = frozenset({"holdout", "holdout_baseline"})

DATE_COLS = frozenset(
    {"signal_session", "entry_session", "exit_signal_session", "exit_session",
     "last_raw_close_date"}
)  # fmt: skip
BOOL_COLS = frozenset(
    {"identity_uncertain", "suspect_corporate_action", "rename_basis_mismatch", "delayed"}
)
INT_COLS = frozenset({"trade_id", "holding_sessions", "holding_minutes"})
TEXT_COLS = frozenset(
    {"sid", "ticker_entry", "ticker_exit", "entry_src", "exit_src", "exit_reason",
     "delist_class", "split_basis_note", "renamed_from", "signal_src", "exit_levels_kind",
     "size_kind", "side"}
)  # fmt: skip
SORTS = {
    "trade": "trade_id",
    "entry": "entry_session",
    "exit": "exit_session",
    "pnl": "net_pnl",
    "ret": "net_return_pct",
    "hold": "holding_sessions",
}


# --------------------------------------------------------------------------- parsing


def _cell(col: str, raw: str) -> Any:
    if raw == "":
        return None
    if col in DATE_COLS:
        try:
            return dt.date.fromisoformat(raw)
        except ValueError:
            return raw
    if col in BOOL_COLS:
        return raw.lower() == "true"
    if col in TEXT_COLS:
        return raw
    if col in INT_COLS:
        try:
            return int(raw)
        except ValueError:
            pass
    try:
        return float(raw)
    except ValueError:
        return raw


@dataclass(frozen=True)
class TradeFile:
    columns: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]


def parse_trades(text: str) -> TradeFile:
    """Rows keyed by the file's own header; conditional columns simply absent."""
    rd = csv.reader(io.StringIO(text))
    header = next(rd, None)
    if not header or "trade_id" not in header:
        raise ValueError("trades.csv has no trade_id header")
    rows = []
    for rec in rd:
        if not rec:
            continue
        rows.append({c: _cell(c, v) for c, v in zip(header, rec, strict=False)})
    return TradeFile(tuple(header), tuple(rows))


def _run_dir(settings: Settings, run_id: str) -> Path:
    if not RUN_ID_RE.fullmatch(run_id):
        raise HTTPException(404, "unknown run")
    return DataPaths.from_settings(settings).runs / run_id


def load_trades(request: Request, run_id: str) -> TradeFile:
    path = _run_dir(settings_of(request), run_id) / "trades.csv"
    if path.is_symlink() or not path.is_file():
        raise HTTPException(404, "this run has no trades.csv")
    st = path.stat()
    key = (run_id, st.st_mtime_ns, st.st_size)
    return reader(request).memo(
        "trades", key, lambda: parse_trades(path.read_text(encoding="utf-8"))
    )


def _run_record(request: Request, run_id: str) -> RunRecord:
    """The run's log row; 404 when not logged, 503 when the run log is busy."""
    try:
        run = reader(request).snapshot().run(run_id)
    except RunLogBusy:
        raise HTTPException(503, "run log busy; reload in a moment") from None
    if run is None:
        raise HTTPException(404, "run not in the run log")
    return run


def _visible(rows: Sequence[dict[str, Any]], run: RunRecord, lock: dt.date) -> list[dict[str, Any]]:
    """Hide holdout-dated trades of non-holdout runs (D-005); holdout runs show all."""
    if run.run_kind in HOLDOUT_KINDS:
        return list(rows)

    def ok(r: Mapping[str, Any]) -> bool:
        return all(
            not isinstance(r.get(c), dt.date) or r[c] < lock
            for c in ("signal_session", "entry_session", "exit_session")
        )

    return [r for r in rows if ok(r)]


# --------------------------------------------------------------------------- list


@dataclass(frozen=True)
class Query:
    exit_reason: str = ""
    delist: str = ""
    suspect: str = ""
    side: str = ""
    year: str = ""
    sid: str = ""
    sort: str = "trade"
    order: str = "asc"

    @classmethod
    def from_params(cls, qp: Mapping[str, str]) -> Query:
        g = {k: (qp.get(k) or "").strip()[:64] for k in cls.__dataclass_fields__}
        if g["sort"] not in SORTS:
            g["sort"] = "trade"
        if g["order"] not in ("asc", "desc"):
            g["order"] = "asc"
        return cls(**g)

    def params(self) -> dict[str, str]:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__ if getattr(self, k)}
        if out.get("sort") == "trade":
            out.pop("sort")
        if out.get("order") == "asc":
            out.pop("order")
        return out


def _side(r: Mapping[str, Any]) -> str:
    return r.get("side") or "long"


def filter_rows(rows: Sequence[dict[str, Any]], q: Query) -> list[dict[str, Any]]:
    out = []
    needle = q.sid.upper()
    for r in rows:
        if q.exit_reason and r.get("exit_reason") != q.exit_reason:
            continue
        if q.delist == "any" and not r.get("delist_class"):
            continue
        if q.delist == "none" and r.get("delist_class"):
            continue
        if q.delist not in ("", "any", "none") and r.get("delist_class") != q.delist:
            continue
        if q.suspect == "yes" and not r.get("suspect_corporate_action"):
            continue
        if q.suspect == "no" and r.get("suspect_corporate_action"):
            continue
        if q.side and _side(r) != q.side:
            continue
        if q.year:
            d = r.get("entry_session")
            if not isinstance(d, dt.date) or str(d.year) != q.year:
                continue
        if needle and needle not in {
            str(r.get(c) or "").upper() for c in ("sid", "ticker_entry", "ticker_exit")
        }:
            continue
        out.append(r)
    col = SORTS[q.sort]

    def key(r: Mapping[str, Any]) -> tuple[int, Any]:
        v = r.get("holding_minutes", r.get(col)) if q.sort == "hold" else r.get(col)
        bad = v is None or (isinstance(v, float) and math.isnan(v))
        return (1, 0) if bad else (0, v)

    out.sort(key=key, reverse=q.order == "desc")
    if q.order == "desc":  # keep missing values last either way
        out.sort(key=lambda r: key(r)[0])
    return out


def stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pnl = [r["net_pnl"] for r in rows if isinstance(r.get("net_pnl"), float)]
    ret = [r["net_return_pct"] for r in rows if isinstance(r.get("net_return_pct"), float)]
    holds = (r.get("holding_minutes", r.get("holding_sessions")) for r in rows)
    hold = sorted(v for v in holds if isinstance(v, int))
    return {
        "n": len(rows),
        "net_pnl": sum(pnl) if pnl else None,
        "win_rate": (sum(1 for p in pnl if p > 0) / len(pnl)) if pnl else None,
        "avg_ret": (sum(ret) / len(ret)) if ret else None,
        "median_hold": hold[len(hold) // 2] if hold else None,
    }


@router.get("/runs/{run_id}/trades", response_class=HTMLResponse)
async def trades_page(request: Request, run_id: str) -> HTMLResponse:
    from trdl.dashboard.app import render

    _run_dir(settings_of(request), run_id)
    run = _run_record(request, run_id)
    tf = load_trades(request, run_id)
    lock = research_bounds(request)[2]
    rows_all = _visible(tf.rows, run, lock)
    hidden = len(tf.rows) - len(rows_all)
    q = Query.from_params(request.query_params)
    try:
        page = max(1, int(request.query_params.get("page") or 1))
    except ValueError:
        raise HTTPException(422, "page must be an integer") from None
    rows = filter_rows(rows_all, q)
    pages = max(1, math.ceil(len(rows) / PAGE_SIZE))
    page = min(page, pages)
    years = sorted(
        {r["entry_session"].year for r in rows_all if isinstance(r.get("entry_session"), dt.date)}
    )
    options = {
        "exit_reason": sorted({r["exit_reason"] for r in rows_all if r.get("exit_reason")}),
        "delist": sorted({r["delist_class"] for r in rows_all if r.get("delist_class")}),
        "year": [str(y) for y in years],
        "side": sorted({_side(r) for r in rows_all}) if "side" in tf.columns else [],
        "has_suspect": "suspect_corporate_action" in tf.columns,
        "has_delist": "delist_class" in tf.columns,
    }
    return render(
        request,
        "trades.html",
        {
            "run": run,
            "run_id": run_id,
            "rows": rows[(page - 1) * PAGE_SIZE : page * PAGE_SIZE],
            "n_rows": len(rows),
            "n_all": len(rows_all),
            "hidden": hidden,
            "stats": stats(rows),
            "q": q,
            "base_q": q.params(),
            "page": page,
            "pages": pages,
            "options": options,
            "has_side": "side" in tf.columns,
            "results": "results" in getattr(request.app.state, "views", []),
        },
    )


# --------------------------------------------------------------------------- card


def display_src(src: str | None, settings: Settings) -> str | None:
    """Project-relative path, or `"$TRDL_RAW_ROOT"/<rel>`; never an absolute machine path."""
    if not src:
        return None
    p = Path(src)
    if not p.is_absolute():
        return f'"$TRDL_RAW_ROOT"/{shlex.quote(src)}'
    for root, label in ((settings.raw_root, '"$TRDL_RAW_ROOT"/'), (settings.project_root, "")):
        try:
            rel = p.resolve().relative_to(Path(root).resolve())
        except (ValueError, OSError):
            continue
        return label + shlex.quote(rel.as_posix())
    return shlex.quote(p.name)


def grep_cmd(src: str | None, ticker: str | None, settings: Settings) -> str | None:
    shown = display_src(src, settings)
    if shown is None or not ticker:
        return None
    return f"zcat < {shown} | grep {shlex.quote('^' + ticker + ',')}"


def costs(t: Mapping[str, Any]) -> dict[str, float | None]:
    """Cost breakdown exactly as the M1 check card (`report.trades._check_card`)."""

    def f(k: str) -> float | None:
        v = t.get(k)
        return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None

    se, fe, oe = f("shares_entry"), f("entry_fill"), f("entry_open_raw")
    sx, rx, fx = f("shares_exit"), f("exit_ref_raw"), f("exit_fill")
    entry_slip = se * (fe - oe) if None not in (se, fe, oe) else None
    exit_slip = sx * (rx - fx) if None not in (sx, rx, fx) else None
    parts = [entry_slip, f("entry_commission"), exit_slip, f("exit_commission_and_fees")]
    total = sum(p for p in parts if p is not None) if all(p is not None for p in parts) else None
    return {
        "entry_slip": entry_slip,
        "entry_commission": f("entry_commission"),
        "exit_slip": exit_slip,
        "exit_fees": f("exit_commission_and_fees"),
        "borrow": f("borrow_fee_cash"),
        "total": total,
    }


@dataclass(frozen=True)
class Bars:
    rows: tuple[dict[str, Any], ...]
    start: dt.date | None
    end: dt.date | None  # inclusive cap actually read
    wanted_end: dt.date | None  # exit + 1 before capping
    capped_by: str | None  # "run end" | "data end" | None
    note: str | None  # why no bars are shown
    actions: tuple[dict[str, Any], ...] = ()


def bar_window(
    cal: Sequence[dt.date], signal: dt.date, exit_: dt.date
) -> tuple[dt.date, dt.date] | None:
    """`(signal − 3 sessions, exit + 1 session)` on the calendar (clipped to its ends)."""
    import bisect

    if not cal:
        return None
    i = bisect.bisect_left(cal, signal)
    j = bisect.bisect_right(cal, exit_) - 1
    if j < 0 or i >= len(cal):
        return None
    return cal[max(0, i - BARS_BEFORE)], cal[min(len(cal) - 1, j + BARS_AFTER)]


def guarded_bars(
    settings: Settings,
    run: RunRecord,
    trade: Mapping[str, Any],
    cal: Sequence[dt.date],
) -> Bars:
    """Raw OHLCV bars of the trade's security, signal−3 .. min(exit+1, run end, data end)."""
    import polars as pl

    from trdl.data.store import Store, StoreError
    from trdl.safeguards.holdout import HoldoutError

    signal, exit_ = trade.get("signal_session"), trade.get("exit_session")
    if not isinstance(signal, dt.date) or not isinstance(exit_, dt.date):
        return Bars((), None, None, None, None, "trade has no signal/exit session")
    if run.end_date is None:
        return Bars((), None, None, None, None, "run has no logged end date")
    win = bar_window(cal, signal, exit_)
    if win is None:
        return Bars((), None, None, None, None, "calendar not available")
    start, wanted = win
    store = Store(settings)
    try:
        data_end = store.data_end
    except StoreError:
        return Bars((), start, None, wanted, None, "data not built")
    end, capped = wanted, None
    if run.end_date < end:
        end, capped = run.end_date, "run end"
    if data_end < end:
        end, capped = data_end, "data end"
    if end < start:
        return Bars((), start, None, wanted, capped, "window is after the run end")
    try:
        # The store's guarded path: holdout guard with no unlock (refuses end >= lock start).
        splits, divs = store.corp_actions(start, end)
    except HoldoutError:
        return Bars((), start, None, wanted, capped, "refused by the holdout guard")
    except StoreError as e:
        return Bars((), start, None, wanted, capped, f"store refused the read ({e})")
    sids = {s for s in (trade.get("sid"), trade.get("renamed_from")) if s}
    tickers = {t for t in (trade.get("ticker_entry"), trade.get("ticker_exit")) if t}
    paths = DataPaths.from_settings(settings)
    files = [paths.bars_raw_year(y) for y in range(start.year, end.year + 1)]
    if not all(f.is_file() for f in files):
        return Bars((), start, end, wanted, capped, "bars_raw missing (run `trdl build all`)")
    raw = (
        pl.scan_parquet(files)
        .filter(pl.col("session").is_between(start, end) & pl.col("ticker").is_in(list(tickers)))
        .select("session", "ticker", "open", "high", "low", "close", "volume", "src")
        .collect()
        .sort("session", "ticker")
    )
    try:
        tm = store.ticker_map().filter(pl.col("sid").is_in(list(sids)))
        mapped = raw.join_asof(
            tm.sort("start"), left_on="session", right_on="start", by="ticker",
            strategy="backward", check_sortedness=False,
        ).filter(pl.col("sid").is_not_null() & (pl.col("session") <= pl.col("end")))  # fmt: skip
    except StoreError:
        return Bars((), start, end, wanted, capped, "identity tables missing")
    assert mapped.is_empty() or mapped["session"].max() <= end  # never past the cap
    rows = tuple(mapped.sort("session", "ticker").to_dicts())
    acts: list[dict[str, Any]] = []
    for r in splits.filter(pl.col("sid").is_in(list(sids))).to_dicts():
        acts.append({"date": r["execution_date"], "kind": "split", "ticker": r.get("ticker"),
                     "detail": f"{r['split_from']:g} → {r['split_to']:g}"})  # fmt: skip
    for r in divs.filter(pl.col("sid").is_in(list(sids))).to_dicts():
        detail = f"{r['cash_amount']:g} {r.get('currency') or ''}".strip()
        acts.append({"date": r["ex_date"], "kind": "dividend", "ticker": r.get("ticker"),
                     "detail": detail})  # fmt: skip
    acts.sort(key=lambda a: (a["date"], a["kind"]))
    return Bars(rows, start, end, wanted, capped, None, tuple(acts))


def _role(session: dt.date, t: Mapping[str, Any]) -> str:
    if session == t.get("exit_session"):
        return "entry · exit" if session == t.get("entry_session") else "exit"
    if session == t.get("entry_session"):
        return "entry"
    if session == t.get("signal_session"):
        return "signal"
    entry, exit_ = t.get("entry_session"), t.get("exit_session")
    if isinstance(entry, dt.date) and isinstance(exit_, dt.date) and entry < session < exit_:
        return "hold"
    return ""


def _touches(bar: Mapping[str, Any], t: Mapping[str, Any], role: str) -> list[str]:
    """Which level a hold/entry/exit bar touched (raw basis; informational marks only)."""
    if role not in ("entry", "hold", "exit"):
        return []
    out = []
    stop, target = t.get("stop_level_raw"), t.get("target_level_raw")
    if isinstance(stop, float) and bar["low"] <= stop:
        out.append("low ≤ stop")
    if isinstance(target, float) and bar["high"] >= target:
        out.append("high ≥ target")
    return out


@router.get("/runs/{run_id}/trades/{n}", response_class=HTMLResponse)
async def trade_card(request: Request, run_id: str, n: int) -> HTMLResponse:
    from trdl.dashboard.app import render

    settings = settings_of(request)
    _run_dir(settings, run_id)
    run = _run_record(request, run_id)
    tf = load_trades(request, run_id)
    lock = research_bounds(request)[2]
    rows = _visible(tf.rows, run, lock)
    idx = next((i for i, r in enumerate(rows) if r.get("trade_id") == n), None)
    if idx is None:
        raise HTTPException(404, "no such trade in this run")
    t = rows[idx]
    if "entry_time" in tf.columns:
        return render(
            request,
            "trade_card.html",
            {
                "run": run,
                "run_id": run_id,
                "t": t,
                "side": _side(t),
                "has": set(tf.columns),
                "prev_id": rows[idx - 1].get("trade_id") if idx > 0 else None,
                "next_id": rows[idx + 1].get("trade_id") if idx + 1 < len(rows) else None,
            },
        )
    bars = guarded_bars(settings, run, t, calendar_sessions(request))
    bar_rows = []
    for b in bars.rows:
        role = _role(b["session"], t)
        bar_rows.append({**b, "role": role, "cls": "role-" + role.split(" ")[-1] if role else "",
                         "touch": _touches(b, t, "exit" if "exit" in role else role),
                         "src_shown": display_src(b.get("src"), settings)})  # fmt: skip
    cmds = [c for b in bars.rows if (c := grep_cmd(b.get("src"), b.get("ticker"), settings))]
    if not cmds:  # fall back to the trade's own file references
        sig_src = t.get("signal_src") or (
            day_src(t["signal_session"]) if isinstance(t.get("signal_session"), dt.date) else None
        )
        cmds = [
            c
            for c in (
                grep_cmd(sig_src, t.get("ticker_entry"), settings),
                grep_cmd(t.get("entry_src"), t.get("ticker_entry"), settings),
                grep_cmd(t.get("exit_src"), t.get("ticker_exit"), settings),
            )
            if c
        ]
    known = {
        "trade_id", "sid", "ticker_entry", "ticker_exit", "side",
    }  # fmt: skip
    extra_cols = [c for c in tf.columns if c not in known]
    return render(
        request,
        "trade_card.html",
        {
            "run": run,
            "run_id": run_id,
            "t": t,
            "side": _side(t),
            "costs": costs(t),
            "basis": exit_basis(str(t.get("exit_reason") or "")),
            "bars": bars,
            "bar_rows": bar_rows,
            "cmds": cmds,
            "src": {
                k: display_src(t.get(k), settings) for k in ("signal_src", "entry_src", "exit_src")
            },  # fmt: skip
            "prev_id": rows[idx - 1].get("trade_id") if idx > 0 else None,
            "next_id": rows[idx + 1].get("trade_id") if idx + 1 < len(rows) else None,
            "columns": extra_cols,
            "has": set(tf.columns),
        },
    )
