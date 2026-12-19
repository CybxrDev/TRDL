"""Job execution inside the spawned worker process (M6 spec §3).

Invariants:
- Every handler calls the same library functions as the CLI (`Evaluator`, `RunLog.verify`,
  `verify_manifest`/`snapshot_hash`, `quality.build_report`); the dashboard adds no research
  logic.
- Holdout: `holdout_eval` runs `holdout_flow.run_holdout` for the record's strategy hash only
  when the run log's unlock for it is the record's unlock id (records are created only by the
  Unlock view); `run_holdout` itself refuses without an unlock, on a dirty tree or a
  second attempt. Every other handler builds the `Evaluator` with `allow_holdout=False`, so
  its guard refuses any period touching the holdout whatever the record says.
- The rule run is the source snapshot taken at submission; its sha256 must still match
  `rule_sha256` (a tampered record fails instead of running something else).
- `Progress` writes the record's `progress` at most every `throttle` seconds and raises
  `JobCancelled` once the cancel flag exists; it never writes any other field.
- Secrets are never received (the server sends non-secret settings only); the worker reloads
  them via `load_settings()` when it resolves to the same roots, as `eval.runner` does.
"""

from __future__ import annotations

import hashlib
import importlib
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from trdl.config import Settings
from trdl.dashboard.jobs import JobStore

Handler = Callable[[Mapping[str, Any], Settings, "Progress"], dict[str, Any]]


class JobCancelled(Exception):
    """Raised by the progress hook when the job's cancel flag is set."""


class Progress:
    """`progress(phase, done, total, message="")`: throttled progress + cancel check."""

    def __init__(
        self,
        store: JobStore,
        job_id: str,
        throttle: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.job_id = job_id
        self.throttle = throttle
        self.clock = clock
        self._last: float | None = None
        self._pending: dict[str, Any] | None = None
        self.writes = 0

    def check_cancel(self) -> None:
        if self.store.cancel_flag(self.job_id).exists():
            raise JobCancelled("cancelled by user")

    def __call__(self, phase: str, done: int, total: int, message: str = "") -> None:
        self.check_cancel()
        self._pending = {"phase": str(phase), "done": int(done), "total": int(total),
                         "message": str(message)[:200]}  # fmt: skip
        now = self.clock()
        if self._last is None or now - self._last >= self.throttle:
            self.flush()
            self._last = now

    def flush(self) -> None:
        if self._pending is not None:
            self.store.update(self.job_id, progress=self._pending)
            self._pending = None
            self.writes += 1


# --------------------------------------------------------------------------------- settings


def rebuild_settings(spec: Mapping[str, Any]) -> Settings:
    """`load_settings()` if it resolves to the parent's roots (keeps secrets for redaction),
    else the non-secret fields the parent sent."""
    from trdl.config import load_settings

    try:
        s = load_settings()
        if (s.data_dir, s.raw_root) == (spec["data_dir"], spec["raw_root"]):
            return s
    except Exception:  # noqa: BLE001 - fall back to the explicit fields
        pass
    return Settings(**spec)


# --------------------------------------------------------------------------------- handlers


def _period_arg(period: str) -> str | tuple[str, str]:
    if ".." in period:
        a, b = period.split("..", 1)
        return (a, b)
    return period


def _source(rec: Mapping[str, Any]) -> str:
    src = rec.get("rule_source")
    if not isinstance(src, str):
        raise ValueError("job record has no rule source")
    if hashlib.sha256(src.encode("utf-8")).hexdigest() != rec.get("rule_sha256"):
        raise ValueError("rule source does not match rule_sha256")
    return src


def _evaluator(rec: Mapping[str, Any], settings: Settings, eval_id: str | None) -> Any:
    from trdl.eval.runner import Evaluator

    family = str(rec["rule_name"]).removesuffix(".trdl")
    return Evaluator(_source(rec), settings, eval_id=eval_id, family=family, allow_holdout=False)


def _outcome(o: Any) -> dict[str, Any]:
    m = o.metrics
    return {
        "run_id": o.run_id,
        "results_hash": o.results_hash,
        "strategy_hash": o.strategy_hash,
        "period": f"{o.period.start}..{o.period.end}",
        "sharpe": getattr(m, "sharpe", None),
        "cagr": getattr(m, "cagr", None),
    }


def backtest(rec: Mapping[str, Any], settings: Settings, progress: Progress) -> dict[str, Any]:
    """One logged backtest (`run_kind="backtest"`, a trial) on dev / val / a dated range."""
    progress("load", 0, 1, "loading rule and data")
    ev = _evaluator(rec, settings, None)
    out = ev.run(dict(rec["params"]), _period_arg(rec["period"]), run_kind="backtest")
    progress("done", 1, 1)
    return _outcome(out)


EVAL_STEPS = ("main+variants", "baselines", "walkforward_rolling", "walkforward_anchored",
              "stability", "regimes")  # fmt: skip
"""`eval.full.run_full` components announced through its `progress` messages (for done/total)."""


def research_eval(rec: Mapping[str, Any], settings: Settings, progress: Progress) -> dict[str, Any]:
    """`trdl eval full` on the research period: `eval.full.run_full` + `eval.report.write_report`
    + `record_eval`, exactly as the CLI does. `run_full`'s text progress messages are
    mapped to (phase, done, total); a cancel raises from inside that callback."""
    from functools import partial

    from trdl.eval.full import FullConfig, run_full
    from trdl.eval.report import evals_dir_of, record_eval, write_report
    from trdl.safeguards.runlog import RunLog, code_git_sha

    if rec.get("period") != "research":
        raise ValueError("eval jobs run on the research period only")
    total = len(EVAL_STEPS)
    done = 0

    def say(message: str) -> None:
        nonlocal done
        name = message.split(" ", 1)[0]
        if " done in " in message and name in EVAL_STEPS:
            done = min(done + 1, total)
        progress(name, done, total, message)

    cv = partial(code_git_sha, settings.project_root)
    progress("load", 0, total, "loading rule and data")
    fe = run_full(_source(rec), settings, FullConfig(params=dict(rec["params"])),
                  code_version=cv, progress=say)  # fmt: skip
    progress("report", total, total, "writing report")
    log = RunLog.from_settings(settings)
    sha = write_report(fe, evals_dir_of(log) / fe.eval_id)
    record_eval(log, fe, sha, cv)
    return {
        "eval_id": fe.eval_id,
        "run_id": fe.main.run_id,
        "verdict": fe.verdict.verdict,
        "verdict_line": fe.verdict.one_line(),
        "report_sha256": sha,
    }


def check_data(rec: Mapping[str, Any], settings: Settings, progress: Progress) -> dict[str, Any]:
    """Read-only data check: manifest verification + snapshot hash (as `trdl build all` ends)."""
    from trdl.data.paths import DataPaths
    from trdl.data.store import snapshot_hash, verify_manifest

    progress("manifest", 0, 1)
    paths = DataPaths.from_settings(settings)
    problems = [str(p) for p in verify_manifest(paths)]
    progress("done", 1, 1)
    return {"ok": not problems, "problems": problems[:200],
            "snapshot_hash": None if problems else snapshot_hash(paths)}  # fmt: skip


def runs_verify(rec: Mapping[str, Any], settings: Settings, progress: Progress) -> dict[str, Any]:
    """`trdl runs verify [--deep]`."""
    from trdl.safeguards.runlog import RunLog

    progress("verify", 0, 1)
    rep = RunLog.from_settings(settings).verify(deep=rec.get("params", {}).get("deep") == "true")
    progress("done", 1, 1)
    return {
        "ok": rep.ok,
        "chains": [{"table": c.table, "rows": c.n_rows, "problem": c.problem} for c in rep.chains],
        "deep_problems": list(rep.deep_problems)[:200],
        "deep_warnings": list(rep.deep_warnings)[:200],
    }


def quality_report(
    rec: Mapping[str, Any], settings: Settings, progress: Progress
) -> dict[str, Any]:
    """`trdl quality report`."""
    from trdl.data.quality import build_report

    progress("build", 0, 1)
    res = build_report(settings)
    progress("done", 1, 1)
    try:
        out_dir = str(Path(res.out_dir).resolve().relative_to(settings.project_root.resolve()))
    except ValueError:
        out_dir = Path(res.out_dir).name
    return {"out_dir": out_dir, "headline": {str(k): str(v) for k, v in res.headline.items()}}


def _failing_line(what: str, results: Any) -> str:
    bad = [r.id for r in results if r.status != "pass"]
    return f"{what}: " + (f"not passed {', '.join(bad)}" if bad else "every criterion passed")


SCREEN_STEPS = ("dev backtest", "dev 2x costs", "baselines")
"""`eval.screen.run_screen` steps, announced as ``"<step> …"`` through its `progress`."""


def screen(rec: Mapping[str, Any], settings: Settings, progress: Progress) -> dict[str, Any]:
    """`trdl eval screen` (D-065 stage 1, development period only): `eval.screen.run_screen`
    + `write_screen`, exactly as the CLI does."""
    from trdl.eval.screen import run_screen, write_screen
    from trdl.safeguards.runlog import RunLog

    if rec.get("period") != "dev":
        raise ValueError("screen jobs run on the development period only")
    total = len(SCREEN_STEPS)

    def say(message: str) -> None:
        step = message.rstrip(" …").strip()
        done = SCREEN_STEPS.index(step) if step in SCREEN_STEPS else 0
        progress(step or "screen", done, total, message)

    progress("load", 0, total, "loading rule and data")
    log = RunLog.from_settings(settings)
    res = run_screen(_source(rec), settings, dict(rec["params"]), runlog=log, progress=say)
    progress("write", total, total, "writing screen record")
    out, _ = write_screen(res, log, settings)
    return {
        "screen_id": res.screen_id,
        "run_id": res.main.run_id,
        "verdict": res.verdict,
        "verdict_line": _failing_line("stage-1 screen on dev", res.results),
        "strategy_hash": res.strategy_hash,
    }


def holdout_eval(
    rec: Mapping[str, Any],
    settings: Settings,
    progress: Progress,
    *,
    code_version: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """The single holdout evaluation of a frozen, unlocked strategy: `eval.holdout_flow`
    `run_holdout` + `write_holdout`, exactly as `trdl eval holdout H` does.

    The record must name the strategy hash and the unlock id it was created for; the unlock
    in the run log must be that one. Everything else (frozen record, clean tree, code sha =
    unlock sha, no earlier attempt) is enforced by `run_holdout` itself. `code_version` is
    for tests only (the job record can never carry one)."""
    from trdl.eval.holdout_flow import run_holdout, write_holdout
    from trdl.safeguards.holdout import HoldoutError, HoldoutLock
    from trdl.safeguards.runlog import RunLog

    h, uid = rec.get("strategy_hash"), rec.get("unlock_id")
    if rec.get("kind") != "holdout_eval" or not isinstance(h, str) or not isinstance(uid, str):
        raise HoldoutError("holdout evaluation runs only through the holdout unlock flow")
    log = RunLog.from_settings(settings)
    ul = HoldoutLock(log).get(h)
    if ul is None or ul.unlock_id != uid:
        raise HoldoutError(f"no holdout unlock {uid} for {h} (D-006)")
    steps = ("holdout strategy run", "holdout baselines")

    def say(message: str) -> None:
        done = 1 if message.startswith("holdout baselines") else 0
        progress(steps[done], done, len(steps), message)

    progress("load", 0, len(steps), "loading the frozen rule")
    res = run_holdout(settings, h, runlog=log, code_version=code_version, progress=say)
    progress("write", len(steps), len(steps), "writing holdout report")
    write_holdout(res, log, settings)
    return {
        "holdout_eval_id": res.eval_id,
        "run_id": res.main.run_id,
        "strategy_hash": h,
        "verdict": res.verdict.verdict,
        "verdict_line": _failing_line("holdout evaluation", res.verdict.results),
    }


HANDLERS: dict[str, Handler] = {
    "backtest": backtest,
    "eval": research_eval,
    "screen": screen,
    "check_data": check_data,
    "runs_verify": runs_verify,
    "quality_report": quality_report,
    "holdout_eval": holdout_eval,
}


def _resolve(ref: str) -> Handler:
    mod, _, name = ref.partition(":")
    return getattr(importlib.import_module(mod), name)


# --------------------------------------------------------------------------------- entry point


def run_job(
    store_dir: str,
    job_id: str,
    settings_spec: Mapping[str, Any],
    handler_ref: str | None = None,
    throttle: float = 0.5,
) -> dict[str, Any]:
    """Run one job (in the worker process). Returns `{status, result?, error?}`; the server
    writes the final record. Exceptions are reported, never raised (except process death)."""
    store = JobStore(Path(store_dir))
    progress = Progress(store, job_id, throttle)
    try:
        rec = store.read(job_id)
        handler = _resolve(handler_ref) if handler_ref else HANDLERS[rec["kind"]]
        progress.check_cancel()
        settings = rebuild_settings(settings_spec)
        result = handler(rec, settings, progress)
        progress.flush()
        return {"status": "done", "result": result}
    except JobCancelled:
        progress.flush()
        return {"status": "cancelled"}
    except Exception as e:  # noqa: BLE001 - reported to the server, message scrubbed there
        progress.flush()
        return {"status": "failed", "error": {"type": type(e).__name__, "message": str(e)}}


__all__ = ["HANDLERS", "JobCancelled", "Progress", "rebuild_settings", "run_job"]
