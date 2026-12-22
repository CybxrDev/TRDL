"""Evaluation report files + the `evals` row (M3 spec §9).

`write_report(fe, out_dir)` writes into `data/evals/<eval_id>/`:
`report.md` (verdict first, criteria table failing first, then sections), `report.json`
(canonical JSON, NaN/inf → null), `surface.csv`, `walkforward.csv`, `baselines.csv`,
`per_year.csv`, `regimes.csv`, `periods.csv`, `rule.trdl` (source), `rule.canonical.trdl`.
`record_eval` appends the `evals` row with `report_sha256` = sha256 of the exact `report.json`
bytes (`runlog.EVAL_REPORT_FILE`, checked by `trdl runs verify --deep`).

Invariants: the report is written only under the given directory (never the raw root);
existing report directories are not overwritten (`eval_id` is unique).
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import enum
import io
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePath
from typing import Any

from trdl.eval.baselines import BAND_FILE
from trdl.eval.full import FullEval
from trdl.eval.metrics import YearRow
from trdl.eval.verdict import FAILING, PENDING, PROMISING, T_LA_TESTS, fmt
from trdl.hashing import canonical_json, sha256_bytes
from trdl.safeguards.runlog import EVAL_REPORT_FILE, CodeVersion, EvalInput, EvalRecord, RunLog

EVAL_KIND = "research"


# --------------------------------------------------------------------------- json


def plain(obj: Any) -> Any:
    """JSON-safe copy: dataclasses → dicts, non-finite floats → None, dates ISO."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [plain(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dt.datetime | dt.date):
        return obj.isoformat()
    if isinstance(obj, PurePath):
        return obj.as_posix()
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, set | frozenset):
        return sorted(plain(v) for v in obj)
    if obj is None or isinstance(obj, bool | int | str):
        return obj
    return str(obj)


def report_dict(fe: FullEval) -> dict[str, Any]:
    m = fe.main.metrics
    t = fe.trials
    return plain(
        {
            "eval_id": fe.eval_id,
            "eval_kind": EVAL_KIND,
            "display_name": fe.display_name,
            "strategy_hash": fe.strategy_hash,
            "rule_body_hash": fe.rule_body_hash,
            "params": dict(fe.params),
            "research": {"start": fe.main.period.start, "end": fe.main.period.end},
            "verdict": fe.verdict.to_dict(),
            "evidence": fe.evidence,
            "main_run_id": fe.main.run_id,
            "variant_run_ids": {k: v.run_id for k, v in fe.variants.items()},
            "metrics": m.to_dict(),
            "periods": list(fe.periods),
            "trials": {
                "n_raw": t.n_raw,
                "by_family": dict(t.by_family),
                "n_eff": t.n_eff,
                "var_sr": t.var_sr,
                "var_floored": t.var_floored,
                "var_n_period": t.var_n_period,  # D-069 M-7
                "var_fallback": t.var_fallback,
                "t_sessions": t.t_sessions,
                "sr0_ann": t.sr0_ann,
                "var_sr_raw": t.var_sr_raw,
                "sr0_raw_ann": t.sr0_raw_ann,
                "dsr_raw_var": fe.dsr_raw,
                "dsr": fe.dsr,
                "dsr_n_eff": fe.dsr_neff,
            },
            "bootstrap": fe.boot,
            "alpha": fe.alpha,
            "baselines": fe.baselines.summary() if fe.baselines else None,
            "walkforward": _wf(fe.wf),
            "walkforward_anchored": _wf(fe.wf_anchored),
            "stability": fe.stability.summary() if fe.stability else None,
            "regimes": fe.regimes.summary() if fe.regimes else None,
            "minute": fe.minute,
            "suspect_corporate_action": fe.suspect,
            "engine_config": fe.cfg.to_dict(),
            "notes": list(fe.notes),
            "timings_s": dict(fe.timings),
            "screen": dict(fe.screen) if fe.screen else None,
            **({"factors": fe.factors} if fe.factors else {}),  # D-098
            **({"ensemble": dict(fe.ensemble)} if fe.ensemble else {}),  # ensemble verdict, D-070
        }
    )


def _wf(w: Any) -> dict[str, Any] | None:
    if w is None:
        return None
    return {
        "mode": w.config.mode,
        "grid": {k: list(v) for k, v in w.grid.items()},
        "folds": w.fold_rows(),
        "wf_sharpe": w.wf_sharpe,
        "wf_efficiency": w.wf_efficiency,
        "mean_is_sharpe": w.mean_is_sharpe,
        "positive_folds": w.positive_folds,
        "param_changes": dict(w.param_changes),
        "summary_hash": w.summary_hash,
    }


# --------------------------------------------------------------------------- csv


def _csv(rows: Sequence[Mapping[str, Any]], header: Sequence[str] | None = None) -> bytes:
    cols = list(header or dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: _cell(r.get(c)) for c in cols})
    return buf.getvalue().encode()


def _cell(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    return repr(v) if isinstance(v, float) else str(v)


def csv_files(fe: FullEval) -> dict[str, bytes]:
    py = [dataclasses.asdict(y) for y in fe.main.metrics.per_year]
    py_cols = [f.name for f in dataclasses.fields(YearRow)]
    return {
        "surface.csv": fe.stability.csv_bytes() if fe.stability else _csv([], ["kind"]),
        "walkforward.csv": fe.wf.csv_bytes() if fe.wf else _csv([], ["fold"]),
        "baselines.csv": fe.baselines.csv_bytes() if fe.baselines else _csv([], ["baseline"]),
        "per_year.csv": _csv(py, py_cols),
        "regimes.csv": fe.regimes.csv_bytes() if fe.regimes else _csv([], ["dimension"]),
        "periods.csv": _csv([dataclasses.asdict(p) for p in fe.periods]),
        **(
            {BAND_FILE: band}
            if fe.baselines is not None and (band := fe.baselines.band_csv_bytes()) is not None
            else {}
        ),
    }


# --------------------------------------------------------------------------- markdown


def _p(x: float | None) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{100 * x:.1f}%"


def _n(x: float | None, nd: int = 2) -> str:
    return fmt(x, nd)


def _mark(status: str) -> str:
    return {"pass": "PASS", "fail": "**FAIL**", "insufficient": "**INSUFFICIENT**",
            "pending": "**PENDING**", "info": "info"}[status]  # fmt: skip


def render_markdown(fe: FullEval) -> str:
    v = fe.verdict
    m = fe.main.metrics
    out: list[str] = [f"# Evaluation {fe.eval_id} — {fe.display_name}", ""]
    out.append(f"**Verdict: {v.verdict}** — {v.one_line()}")
    out.append("")
    if v.too_good:
        out += [
            f"> **TOO GOOD — CHECK FOR A LEAK.** Sharpe(R) {_n(m.sharpe)} > "
            f"{v.criteria.too_good_sharpe}. Re-run the lookahead tests before trusting this:",
            *(f"> - `uv run pytest {t}`" for t in T_LA_TESTS),
            "",
        ]
    out += [
        f"- strategy_hash `{fe.strategy_hash}`; rule_body_hash `{fe.rule_body_hash}`",
        f"- params {canonical_json(dict(fe.params)) if fe.params else '(defaults)'}",
        f"- R = {fe.main.period.start}..{fe.main.period.end} ({m.T} sessions), net of default "
        "costs, default engine config; main run `" + fe.main.run_id + "`",
        f"- trials: N_raw {fe.trials.n_raw} (global, D-023), N_eff "
        f"{_n(fe.trials.n_eff.value)}; DSR(N_raw) {_n(fe.dsr, 3)}, DSR(N_eff) "
        f"{_n(fe.dsr_neff, 3)} (informational); SR0 hurdle {_n(fe.trials.sr0_ann)} ann. "
        "(robust V[SR], D-063; "
        f"raw-variance hurdle {_n(fe.trials.sr0_raw_ann)}, DSR {_n(fe.dsr_raw, 3)}); V[SR] "
        f"from {fe.trials.var_n_period} trials on R"
        + (
            " — **fallback: fewer than 5, all periods used** (D-069 M-7)"
            if fe.trials.var_fallback
            else ""
        ),
        "- stage-1 screen (D-065, dev only): "
        + (
            f"**{fe.screen['one_line']}** (`{fe.screen['screen_id']}`, dev Sharpe "
            f"{_n(fe.screen['metrics']['sharpe'])}, {fe.screen['metrics']['n_trades']} trades)"
            if fe.screen
            else "none on record"
        ),
        "",
        "## Criteria (failing first)",
        "",
        "| id | criterion | status | value | threshold |",
        "|---|---|---|---|---|",
    ]
    for r in v.results:
        out.append(f"| {r.id} | {r.name} | {_mark(r.status)} | {r.value} | {r.threshold} |")
    details = [r for r in v.results if r.detail and (r.status in FAILING or r.status in
                                                      (PENDING, "info"))]  # fmt: skip
    if details:
        out += ["", *(f"- {r.id}: {r.detail}" for r in details)]
    out += ["", "## Periods (slices of the R run)", "",
            "| period | dates | sessions | return | CAGR | Sharpe | max DD | trades | net P&L |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
    for p in fe.periods:
        out.append(
            f"| {p.name} | {p.start}..{p.end} | {p.sessions} | {_p(p.total_return)} | "
            f"{_p(p.cagr)} | {_n(p.sharpe)} | {_p(p.max_dd)} | {p.n_trades} | {p.net_pnl:,.0f} |"
        )
    ts = m.trades
    out += [
        "",
        "## Metrics (R)",
        "",
        f"- CAGR {_p(m.cagr)}, vol {_p(m.vol_ann)}, Sharpe {_n(m.sharpe)}, Sortino "
        f"{_n(m.sortino)}, max DD {_p(m.max_dd)} ({m.max_dd_sessions} sessions), Calmar "
        f"{_n(m.calmar)}",
        f"- exposure gross {_p(m.exposure_gross)}, turnover {_n(m.turnover_ann)}×/yr, cost drag "
        f"{_p(m.cost_drag_ann)}/yr",
        f"- trades {ts.n}, win rate {_p(ts.win_rate)}, payoff {_n(ts.payoff)}, profit factor "
        f"{_n(ts.profit_factor)}, expectancy {_n(ts.expectancy)}, median hold "
        f"{_n(ts.median_hold_sessions, 1)} sessions, max losing streak "
        f"{ts.max_consecutive_losses}",
        f"- **top-10 trade share of net P&L (D-052): {_p(ts.top10_share)}** "
        f"(net P&L {ts.net_pnl:,.0f})",
    ]
    if fe.boot:
        b = fe.boot
        out.append(
            f"- bootstrap 95% CI (block {b.block}, B {b.n_boot}): Sharpe [{_n(b.sharpe[0])}, "
            f"{_n(b.sharpe[1])}], CAGR [{_p(b.cagr[0])}, {_p(b.cagr[1])}], max DD "
            f"[{_p(b.max_dd[0])}, {_p(b.max_dd[1])}]"
        )
    if fe.alpha:
        a = fe.alpha
        out.append(
            f"- vs SPY (NW {a.lags} lags, n={a.n}): α {_p(a.alpha_ann)}/yr, β {_n(a.beta)}, "
            f"t(α) {_n(a.t_alpha)}"
        )
    if fe.factors:
        out.append(f"- {fe.factors.line()}")
    c2 = m.cost_2x
    d = m.delist_sens
    s = fe.suspect
    out += [
        "",
        "## Costs, delistings, suspect corporate actions",
        "",
        f"- costs ×2: Sharpe {_n(c2.sharpe if c2 else None)}, CAGR "
        f"{_p(c2.cagr if c2 else None)}; gross (costs ×0) CAGR minus net = {_p(m.cost_drag_ann)}",
        f"- delisting sensitivity (D-019d; unknown → −100 %, shorts cover ×2.0): Sharpe "
        f"{_n(d.sharpe)}, CAGR {_p(d.cagr)}; {d.n_affected} trades with unknown delisting, "
        f"P&L {d.pnl_affected:,.0f} (full-loss {d.pnl_affected_full_loss:,.0f})",
        f"- D-044 suspect corporate-action trades: {s.n_suspect} (P&L {s.pnl_suspect:,.0f}). "
        f"Without them: Sharpe {_n(s.sharpe_ex)}, CAGR {_p(s.cagr_ex)}, {s.n_trades_ex} trades, "
        f"net P&L {s.net_pnl_ex:,.0f}, top-10 share {_p(s.top10_share_ex)} (equity minus the "
        "suspect trades' P&L from their exit session; approximation)",
        f"- cost model: tiers by mdv20 (half-spread + slippage + impact), commission "
        f"{fe.cfg.commission_per_share}/sh; borrow rates {fe.cfg.borrow_rates}",
    ]
    if fe.baselines:
        b = fe.baselines
        out += ["", "## Baselines (same period, universe, costs)", "",
                "| baseline | K | strategy Sharpe | percentile | seed Sharpe q05 / q50 / q95 |",
                "|---|---:|---:|---:|---|"]  # fmt: skip
        for dd in b.distributions.values():
            q = dd.sharpe_q
            out.append(
                f"| {dd.kind} | {dd.k} | {_n(dd.strategy_sharpe)} | {_p(dd.sharpe_pct)} | "
                f"{_n(q.get('q05'))} / {_n(q.get('q50'))} / {_n(q.get('q95'))} |"
            )
        for bb in (b.spy, b.ew_gross, b.ew_net):
            out.append(f"- {bb.name}: Sharpe {_n(bb.sharpe)}, total return "
                       f"{_p(bb.total_return)}, CAGR {_p(bb.cagr)}")  # fmt: skip
    for title, w in (("rolling", fe.wf), ("anchored (informational)", fe.wf_anchored)):
        if w is None:
            continue
        out += ["", f"## Walk-forward — {title}", "",
                f"wf_sharpe {_n(w.wf_sharpe)}, efficiency {_n(w.wf_efficiency)}, mean IS Sharpe "
                f"{_n(w.mean_is_sharpe)}, positive folds {w.positive_folds}/{len(w.folds)}", "",
                "| OOS year | chosen | IS Sharpe | OOS Sharpe | OOS return | OOS trades |",
                "|---:|---|---:|---:|---:|---:|"]  # fmt: skip
        for f in w.folds:
            ch = canonical_json(dict(f.chosen)) if f.chosen is not None else "cash"
            out.append(f"| {f.fold.oos_year} | {ch} | {_n(f.is_sharpe)} | {_n(f.oos_sharpe)} | "
                       f"{_p(f.oos_return)} | {f.oos_trades} |")  # fmt: skip
    if fe.stability and not fe.stability.applicable:
        sa = fe.stability.assessment
        out += ["", "## Parameter stability", "",
                f"score {_n(sa.stability_score)}, median ratio {_n(sa.median_ratio)}, fragile "
                f"{sa.fragile}{' — ' + '; '.join(sa.reasons) if sa.reasons else ''}; "
                f"isolated peak: {sa.isolated_peak}", ""]  # fmt: skip
    if fe.stability and fe.stability.applicable:
        out += ["", fe.stability.markdown()]
    if fe.regimes:
        out += ["", fe.regimes.markdown()]
    out += ["", "## Minute mode (D-059)", ""]
    if fe.minute is None:
        out.append("Not run — C13 pending. Required before any holdout unlock "
                   "(`trdl eval full FILE --minute`).")  # fmt: skip
    else:
        mm = fe.minute
        out.append(f"run `{mm.run_id}`: Sharpe(R) {_n(mm.sharpe_r)}, CAGR {_p(mm.cagr_r)}, "
                   f"Sharpe(val) {_n(mm.sharpe_val)}, {mm.n_trades} trades")  # fmt: skip
    if fe.notes:
        out += ["", "## Notes", "", *(f"- {n}" for n in fe.notes)]
    out += ["", "## Timings", "", ", ".join(f"{k} {v:.0f}s" for k, v in fe.timings.items())]
    if v.verdict != PROMISING:
        out += ["", "A result that fails any criterion is a failure, however good the equity "
                "curve looks (M3 §9)."]  # fmt: skip
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- write + record


def write_report(fe: FullEval, out_dir: Path) -> str:
    """Write every report file into `out_dir` (must not exist yet); return `report_sha256`."""
    out_dir.mkdir(parents=True, exist_ok=False)
    rep = canonical_json(report_dict(fe)).encode("utf-8")
    files: dict[str, bytes] = {
        EVAL_REPORT_FILE: rep,
        "report.md": render_markdown(fe).encode("utf-8"),
        **csv_files(fe),
        "rule.trdl": fe.source.encode("utf-8"),
        "rule.canonical.trdl": fe.canonical_full.encode("utf-8"),
    }
    for name, data in files.items():
        (out_dir / name).write_bytes(data)
    return sha256_bytes(rep)


def evals_dir_of(runlog: RunLog) -> Path:
    """`data/evals` (sibling of `data/runs`, as `RunLog.verify` expects)."""
    return runlog.path.parent.parent / "evals"


def record_eval(
    runlog: RunLog,
    fe: FullEval,
    report_sha256: str,
    code_version: Callable[[], CodeVersion],
    now: dt.datetime | None = None,
) -> EvalRecord:
    cv = code_version()
    return runlog.append_eval(
        EvalInput(
            eval_id=fe.eval_id,
            created_at_utc=now or dt.datetime.now(dt.UTC),
            eval_kind=EVAL_KIND,
            strategy_hash=fe.strategy_hash,
            display_name=fe.display_name,
            verdict=fe.verdict.verdict,
            code_git_sha=cv.sha,
            code_dirty=cv.dirty,
            rule_body_hash=fe.rule_body_hash,
            report_sha256=report_sha256,
            n_trials_raw=fe.trials.n_raw,
        )
    )


__all__ = [
    "EVAL_KIND",
    "csv_files",
    "evals_dir_of",
    "plain",
    "record_eval",
    "render_markdown",
    "report_dict",
    "write_report",
]
