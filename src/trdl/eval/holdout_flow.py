"""Holdout workflow: freeze → unlock → single holdout evaluation → holdout verdict → final
report (M3 spec §10; D-006, D-022, D-037, D-059, D-065).

Invariants.

* **Freeze** (`freeze`) needs a clean code tree (not `nogit`, nothing uncommitted under `src/`)
  and a research `evals` row for exactly the rule + params being frozen (strategy hash
  recomputed from the file with the engine config recorded in that eval's `report.json`,
  whose sha256 must match the row). Verdict `PROMISING` freezes; `PENDING` is always refused
  (D-065: the D-059 minute check is missing); any other verdict only with `force_reason`,
  which is recorded and shown in the final report as "frozen despite verdict X".
  Whatever the verdict, C3 is re-checked at freeze time (`recheck_c3`, D-069 B-1): the
  report's DSR is recomputed against the CURRENT global `N_raw` and same-sample V[SR]; below
  `c3_min_dsr` (≥ 0.95) the freeze is refused and `force_reason` does not override it. Both
  DSRs (at eval, at freeze) are recorded (`dsr_at_eval`, `dsr_at_freeze`).
  The frozen record (`data/frozen/<strategy_hash>.json`) carries the rule source, canonical
  form, param overrides and resolved params, engine config, rule body hash, code git sha,
  eval id, verdict, criteria and the global trial count at freeze time, plus
  `content_sha256` = sha256 of the canonical JSON of every other field. It is created with
  exclusive-create (never overwritten) and made read-only (mode 0444).
* **Loading a frozen record** (`load_frozen`) checks the file name, `content_sha256` and —
  with `recompile=True` — that compiling the stored source with the stored overrides and
  engine config gives exactly the strategy hash and rule body hash. Any mismatch raises
  `FrozenError` (a `HoldoutError`).
* **Unlock** (`unlock`) = the existing append-only `HoldoutLock.unlock` (once per hash, binds
  the code git sha, D-006/D-022) gated additionally on a valid frozen record and a clean tree.
  D-079 (M-2): an ensemble consumes the holdout of every member. An unlock is refused when
  any rule it runs (the rule itself, or each member of an ensemble) — identified by strategy
  hash or by (rule body hash, resolved params) — already has a holdout-touching run-log row
  (`component` rows included) or belongs to another unlocked strategy.
* **Holdout evaluation** (`run_holdout`) reads only the frozen record — never the live rule
  file. It refuses (before any data read) without an unlock, with a dirty tree or a code sha
  different from the unlock's, on a second attempt (an earlier `holdout` eval row or `ok`
  holdout run for that unlock), or if the research report no longer matches its `evals` row.
  It then runs exactly ONE strategy run on the holdout (`run_kind=holdout`) and baselines
  derived from that run (≥ 200 `random_select` seeds + SPY / EW via the fast simulator,
  logged as `holdout_baseline` under the same unlock, D-037). The cost / delisting variants
  are NOT run on the holdout: each changes the engine config and so the strategy hash, which
  has no unlock. No disk cache is used, so no holdout
  data is persisted outside the run dirs.
* **Holdout verdict** (`judge_holdout`): `CONFIRMED` iff H1 (holdout CAGR > 0 and Sharpe > 0),
  H2 (`(Sharpe_R − Sharpe_H) / σ_ann(SR_H) < 1.645`) and H3 (holdout Sharpe percentile vs
  `random_select` ≥ 75 % with ≥ 200 seeds) all pass; a missing input fails. Holdout results
  never feed back into the research criteria (the final report says so).
* **Consumed but incomplete** (D-069 M-5): an `ok` holdout strategy run under the unlock with
  no holdout `evals` row (baselines failed, process died) is reported as `INCOMPLETE`
  ("holdout run done, baselines failed"), never as "not run".
* **Ensembles** (D-070): a registered `.trdl-ens` freezes, unlocks and runs by its
  ensemble `strategy_hash` with every guarantee above (C3 re-check at the current N_raw, one
  ok holdout run per unlock, clean tree at the unlock sha). The frozen record (`kind =
  "ensemble"`) stores the ensemble text and every member's source; loading it re-checks that
  the ensemble is still registered with the same canonical text, that it recompiles to the
  same ensemble hash and strategy hash, and that each live member file equals its frozen
  source (members are read by path, so any edit refuses the holdout). The holdout run is the
  ensemble run (`run_kind = holdout`); its sleeves are `component` rows under the same unlock;
  baselines are the union `random_select` seeds through the unlock-gated union market.
* **Final report** (`final_report`): per candidate the research verdict and R evidence, the
  holdout results and verdict, trial count at freeze time, the unlock row and git shas; across
  candidates Holm and Bonferroni adjusted one-sided p-values of Sharpe(R) > 0 (§6, on R).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import os
import secrets
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from trdl.config import CostTier, EngineConfig, Settings
from trdl.eval.verdict import (
    FAIL,
    INSUFFICIENT,
    PASS,
    PENDING_VERDICT,
    PROMISING,
    CriterionResult,
    fmt,
)
from trdl.hashing import canonical_json, sha256_bytes, sha256_file, sha256_json
from trdl.safeguards.holdout import HoldoutError, HoldoutLock, HoldoutUnlock, validate_strategy_hash
from trdl.safeguards.runlog import (
    EVAL_REPORT_FILE,
    CodeVersion,
    EvalInput,
    EvalRecord,
    RunLog,
    code_git_sha,
)

FROZEN_VERSION = 1
HOLDOUT_EVAL_KIND = "holdout"
RESEARCH_EVAL_KIND = "research"
CONFIRMED, FAILED_HOLDOUT = "CONFIRMED", "FAILED_HOLDOUT"
INCOMPLETE = "INCOMPLETE"  # holdout run consumed, evaluation (baselines / evals row) missing
FINAL_FILE = "final.md"
NO_FEEDBACK = (
    "Holdout results never feed back into criteria tuning or rule changes: any change to the "
    "rule, its params, the engine config or the thresholds is a new strategy that needs a new "
    "research evaluation and cannot be evaluated on this holdout again (D-006, D-022)."
)


_OPTIONAL_FIELDS = ("dsr_at_eval", "dsr_at_freeze", "kind", "member_sources")
ENSEMBLE_KIND = "ensemble"


class FreezeError(Exception):
    """`rule freeze` refused (verdict, dirty tree, hash mismatch, existing frozen file)."""


class FrozenError(HoldoutError):
    """A frozen record is missing, malformed or does not match its content hash."""


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _cv_of(settings: Settings, code_version: Callable[[], CodeVersion] | None) -> CodeVersion:
    return (code_version or (lambda: code_git_sha(settings.project_root)))()


def _require_clean(cv: CodeVersion, what: str, exc: type[Exception]) -> None:
    if cv.sha == "nogit":
        raise exc(f"{what} refused: no git commit (code version unknown, D-022)")
    if cv.dirty:
        raise exc(f"{what} refused: code tree is dirty — commit first (D-022)")


# --------------------------------------------------------------------------- engine config


def engine_config_from_dict(d: Mapping[str, Any]) -> EngineConfig:
    """Rebuild an `EngineConfig` from its `to_dict()` JSON form; the result must serialise
    back to exactly `d` (unknown or missing keys raise `FrozenError`)."""
    names = [f.name for f in dataclasses.fields(EngineConfig)]
    if set(d) != set(names):
        extra, missing = sorted(set(d) - set(names)), sorted(set(names) - set(d))
        raise FrozenError(f"engine config keys differ (unknown {extra}, missing {missing})")

    def tup(v: Any) -> Any:
        return tuple(tup(x) for x in v) if isinstance(v, list) else v

    kw: dict[str, Any] = {}
    for n in names:
        v = d[n]
        if n == "cost_tiers":
            v = tuple(CostTier(**t) for t in v)
        kw[n] = tup(v)
    cfg = EngineConfig(**kw)
    if canonical_json(cfg.to_dict()) != canonical_json(dict(d)):
        raise FrozenError("engine config does not round-trip")
    return cfg


# --------------------------------------------------------------------------- frozen record


@dataclasses.dataclass(frozen=True)
class FrozenRule:
    """The content of `data/frozen/<strategy_hash>.json` (module doc)."""

    version: int
    strategy_hash: str
    rule_body_hash: str
    display_name: str
    source: str
    canonical_full: str
    overrides: Mapping[str, str]
    params: Mapping[str, Any]
    allow_off_grid: bool
    engine_config: Mapping[str, Any]
    code_git_sha: str
    frozen_at_utc: str
    eval_id: str
    verdict: str
    criteria: Mapping[str, Any]
    force_reason: str | None
    n_trials_raw_eval: int | None
    n_trials_raw_at_freeze: int
    # D-069 B-1: C3 re-checked at freeze time (None in files frozen before the fix; such
    # None fields are omitted from the body so their content hash is unchanged)
    dsr_at_eval: float | None = None
    dsr_at_freeze: float | None = None
    # ensemble verdict: "ensemble" for a frozen `.trdl-ens` (None = a rule); member id → source text
    kind: str | None = None
    member_sources: Mapping[str, str] | None = None

    def body(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        for k in _OPTIONAL_FIELDS:
            if d[k] is None:
                del d[k]
        return json.loads(canonical_json(d))

    @property
    def content_sha256(self) -> str:
        return sha256_json(self.body())

    def to_bytes(self) -> bytes:
        return canonical_json({**self.body(), "content_sha256": self.content_sha256}).encode()

    @property
    def is_ensemble(self) -> bool:
        return self.kind == ENSEMBLE_KIND

    @property
    def forced(self) -> bool:
        return self.verdict != PROMISING

    def cfg(self) -> EngineConfig:
        return engine_config_from_dict(self.engine_config)


def frozen_dir(settings: Settings) -> Path:
    return settings.data_dir / "frozen"


def frozen_path(settings: Settings, strategy_hash: str) -> Path:
    return frozen_dir(settings) / f"{validate_strategy_hash(strategy_hash)}.json"


def write_frozen(settings: Settings, fr: FrozenRule) -> Path:
    """Create the frozen file (exclusive create: never overwrites), fsync, mode 0444."""
    path = settings.ensure_writable(frozen_path(settings, fr.strategy_hash))
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        raise FreezeError(f"already frozen: {path} (frozen files are never overwritten)") from None
    with os.fdopen(fd, "wb") as f:
        f.write(fr.to_bytes())
        f.flush()
        os.fsync(f.fileno())
    os.chmod(path, 0o444)
    return path


def load_frozen(settings: Settings, strategy_hash: str, *, recompile: bool = True) -> FrozenRule:
    """Read and verify a frozen record (module doc). Raises `FrozenError`."""
    try:
        path = frozen_path(settings, strategy_hash)
    except HoldoutError as e:
        raise FrozenError(str(e)) from None
    if not path.is_file():
        raise FrozenError(f"no frozen rule for {strategy_hash} (run `trdl rule freeze` first)")
    try:
        raw = json.loads(path.read_bytes())
        stored = raw.pop("content_sha256")
        fr = FrozenRule(**raw)
    except (ValueError, KeyError, TypeError) as e:
        raise FrozenError(f"frozen file {path} is malformed: {e}") from None
    if fr.content_sha256 != stored or canonical_json(fr.body()) != canonical_json(raw):
        raise FrozenError(f"frozen file {path}: content does not match content_sha256")
    if fr.strategy_hash != strategy_hash:
        raise FrozenError(f"frozen file {path} is for strategy hash {fr.strategy_hash}")
    if fr.version != FROZEN_VERSION:
        raise FrozenError(f"frozen file version {fr.version} unsupported")
    if recompile and fr.is_ensemble:
        _recompile_ensemble(settings, fr, strategy_hash)
    elif recompile:
        from trdl.dsl.strategy import load_rule
        from trdl.strategies import strategy_hash as shash_of

        cs = load_rule(fr.source, overrides=dict(fr.overrides), allow_off_grid=fr.allow_off_grid)
        got = shash_of(cs, fr.cfg())  # type: ignore[arg-type]
        if got != strategy_hash or cs.rule_body_hash != fr.rule_body_hash:
            raise FrozenError(f"frozen rule recompiles to strategy hash {got}, not {strategy_hash}")
    return fr


def _load_ensemble_checked(settings: Settings, text: str, log: RunLog | None) -> Any:
    """`load_ensemble` (members re-hashed: E602 on an edited member) + registration check."""
    from trdl.dsl.ensemble import load_ensemble
    from trdl.dsl.errors import RuleErrors

    try:
        le = load_ensemble(text, root=settings.project_root)
    except RuleErrors as e:
        raise FrozenError(f"ensemble does not load: {e}") from None
    if log is not None:
        reg = log.get_ensemble(le.ensemble_hash)
        if reg is None or reg.canonical_text != le.canonical_text:
            raise FrozenError(f"ensemble {le.ensemble_hash} is not registered (M7 §7a.2)")
    return le


def _recompile_ensemble(settings: Settings, fr: FrozenRule, strategy_hash: str) -> None:
    from trdl.dsl.ensemble import ensemble_strategy_hash

    le = _load_ensemble_checked(settings, fr.source, None)
    got = ensemble_strategy_hash(le, fr.cfg())
    if le.ensemble_hash != fr.rule_body_hash or got != strategy_hash:
        raise FrozenError(f"frozen ensemble recompiles to strategy hash {got}, not {strategy_hash}")
    live = {lm.member.id: lm.source for lm in le.members}
    if live != dict(fr.member_sources or {}):
        changed = sorted(k for k in set(live) | set(fr.member_sources or {})
                         if live.get(k) != (fr.member_sources or {}).get(k))  # fmt: skip
        raise FrozenError(f"ensemble member file(s) {changed} differ from the frozen sources")


# --------------------------------------------------------------------------- freeze


def _evals_dir(log: RunLog) -> Path:
    return log.path.parent.parent / "evals"


def research_report(log: RunLog, row: EvalRecord) -> dict[str, Any]:
    """The research eval's `report.json`, verified against the row's `report_sha256`."""
    p = _evals_dir(log) / row.eval_id / EVAL_REPORT_FILE
    if row.report_sha256 is None or not p.is_file():
        raise FrozenError(f"eval {row.eval_id}: {EVAL_REPORT_FILE} missing")
    if sha256_file(p) != row.report_sha256:
        raise FrozenError(f"eval {row.eval_id}: {EVAL_REPORT_FILE} does not match report_sha256")
    rep: dict[str, Any] = json.loads(p.read_bytes())
    return rep


def freeze(
    rule_path: Path,
    settings: Settings,
    eval_id: str,
    overrides: Mapping[str, str] | None = None,
    *,
    force_reason: str | None = None,
    allow_off_grid: bool = False,
    runlog: RunLog | None = None,
    code_version: Callable[[], CodeVersion] | None = None,
    clock: Callable[[], dt.datetime] = _utcnow,
) -> tuple[FrozenRule, Path]:
    """Freeze `rule_path` + `overrides` as evaluated by research eval `eval_id` (module doc)."""
    from trdl.dsl.lexer import decode_source
    from trdl.dsl.strategy import load_rule
    from trdl.eval.ensemble import is_ensemble_file
    from trdl.eval.trials import count_raw, counted_trials, external_hashes
    from trdl.strategies import strategy_hash as shash_of

    log = runlog or RunLog.from_settings(settings)
    cv = _cv_of(settings, code_version)
    _require_clean(cv, "freeze", FreezeError)
    row = log.get_eval(eval_id)
    if row is None:
        raise FreezeError(f"no evaluation {eval_id!r} in the run log")
    if row.eval_kind != RESEARCH_EVAL_KIND:
        raise FreezeError(f"eval {eval_id} is a {row.eval_kind} eval, not a research eval")
    if row.verdict == PENDING_VERDICT:
        raise FreezeError(
            f"eval {eval_id} verdict is PENDING (minute-mode check C13 missing, D-059/D-065); "
            "freeze refuses PENDING — rerun `trdl eval full --minute`"
        )
    reason = force_reason.strip() if force_reason else None
    if row.verdict != PROMISING and not reason:
        raise FreezeError(
            f"eval {eval_id} verdict is {row.verdict}, not PROMISING; refusing to freeze "
            "(--force-reason TEXT overrides and is shown in the final report)"
        )
    try:
        rep = research_report(log, row)
    except FrozenError as e:
        raise FreezeError(str(e)) from None
    cfg = engine_config_from_dict(rep["engine_config"])
    text = decode_source(Path(rule_path).read_bytes())
    ov = {str(k): str(v) for k, v in (overrides or {}).items()}
    ens_fields: dict[str, Any] = {}
    if is_ensemble_file(Path(rule_path)):
        from trdl.dsl.ensemble import ensemble_strategy_hash

        if ov or allow_off_grid:
            raise FreezeError("an ensemble's member params are fixed in its file (no overrides)")
        try:
            le = _load_ensemble_checked(settings, text, log)
        except FrozenError as e:
            raise FreezeError(str(e)) from None
        shash = ensemble_strategy_hash(le, cfg)
        cs: Any = SimpleNamespace(
            rule_body_hash=le.ensemble_hash,
            canonical_full=le.canonical_text,
            display_name=f"ensemble {le.ensemble.name}",
            params={},
        )
        ens_fields = {
            "kind": ENSEMBLE_KIND,
            "member_sources": {lm.member.id: lm.source for lm in le.members},
        }
    else:
        cs = load_rule(text, overrides=ov, allow_off_grid=allow_off_grid)
        shash = shash_of(cs, cfg)  # type: ignore[arg-type]
    if shash != row.strategy_hash:
        raise FreezeError(
            f"rule + params hash to {shash}, but eval {eval_id} evaluated {row.strategy_hash}"
        )
    if frozen_path(settings, shash).exists():
        raise FreezeError(f"already frozen: {frozen_path(settings, shash)}")
    runs = log.list_runs()
    external = external_hashes(log.path.parent)
    c3 = recheck_c3(runs, rep, external)
    fr = FrozenRule(
        version=FROZEN_VERSION,
        strategy_hash=shash,
        rule_body_hash=cs.rule_body_hash,
        display_name=cs.display_name,
        source=text,
        canonical_full=cs.canonical_full,
        overrides=ov,
        params=json.loads(canonical_json(dict(cs.params))),
        allow_off_grid=allow_off_grid,
        engine_config=json.loads(canonical_json(cfg.to_dict())),
        code_git_sha=cv.sha,
        frozen_at_utc=clock().astimezone(dt.UTC).isoformat(),
        eval_id=eval_id,
        verdict=row.verdict,
        criteria=rep.get("verdict", {}).get("criteria", {}),
        force_reason=reason if row.verdict != PROMISING else None,
        n_trials_raw_eval=row.n_trials_raw,
        n_trials_raw_at_freeze=count_raw(counted_trials(runs), external),
        dsr_at_eval=_finite((rep.get("trials") or {}).get("dsr")),
        dsr_at_freeze=c3.dsr,
        **ens_fields,
    )
    return fr, write_frozen(settings, fr)


def _finite(x: Any) -> float | None:
    ok = isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)
    return float(x) if ok else None


def recheck_c3(runs: Sequence[Any], rep: Mapping[str, Any], external: Collection[str] = ()) -> Any:
    """D-069 B-1: re-evaluate C3 (DSR ≥ `c3_min_dsr`, default 0.95) of a research report
    against the trial registry as it is now (global `N_raw`, robust same-sample V[SR]).
    Raises `FreezeError` when it fails or cannot be computed; `--force-reason` does NOT
    override it. Returns the `trials.CurrentDSR`."""
    from trdl.eval.trials import current_dsr
    from trdl.eval.verdict import VerdictCriteria

    crit = (rep.get("verdict") or {}).get("criteria") or {}
    thr = max(float(crit.get("c3_min_dsr", VerdictCriteria().c3_min_dsr)),
              VerdictCriteria().c3_min_dsr)  # fmt: skip
    metrics = rep.get("metrics") or {}
    research = rep.get("research") or {}
    try:
        r_start = dt.date.fromisoformat(str(research["start"]))
        r_end = dt.date.fromisoformat(str(research["end"]))
    except (KeyError, ValueError):
        raise FreezeError("research report has no research period; cannot re-check C3") from None
    t_sessions = (rep.get("trials") or {}).get("t_sessions") or metrics.get("T") or 2
    cur = current_dsr(runs, metrics, r_start, r_end, int(t_sessions), external)
    if cur.dsr is None or cur.dsr < thr:
        raise FreezeError(
            f"C3 re-checked at freeze: DSR {fmt(cur.dsr, 3)} < {thr} with the current global "
            f"N_raw {cur.n_raw} (D-069 B-1: the bar rises with every trial; --force-reason does "
            "not override C3)"
        )
    return cur


# --------------------------------------------------------------------------- unlock


def unlock(
    settings: Settings,
    strategy_hash: str,
    reason: str,
    *,
    runlog: RunLog | None = None,
    code_version: Callable[[], CodeVersion] | None = None,
    clock: Callable[[], dt.datetime] = _utcnow,
) -> HoldoutUnlock:
    """Unlock the holdout for a frozen strategy (once per hash; clean tree; binds the git sha)."""
    validate_strategy_hash(strategy_hash)
    fr = load_frozen(settings, strategy_hash, recompile=True)
    cv = _cv_of(settings, code_version)
    _require_clean(cv, "unlock", HoldoutError)
    log = runlog or RunLog.from_settings(settings)
    if fr.is_ensemble:
        _load_ensemble_checked(settings, fr.source, log)  # still registered
    if log.get_unlock(strategy_hash) is None:  # a repeat unlock keeps its own error
        _refuse_consumed_members(settings, fr, log)
    return HoldoutLock(log, clock=clock, git_sha=lambda: cv.sha).unlock(
        strategy_hash, reason, fr.display_name
    )


Identity = tuple[str, str]  # (rule_body_hash, canonical resolved params)


def _rules_of(settings: Settings, fr: FrozenRule) -> tuple[set[str], set[Identity]]:
    """D-079 (M-2): strategy hashes and (rule body hash, params) of every rule `fr` runs on
    the holdout: the rule itself, or every member of a frozen ensemble (hashes under the
    ensemble's engine config, as its `component` rows log them)."""
    from trdl.dsl.strategy import load_rule
    from trdl.strategies import strategy_hash as shash_of

    hashes, ids = {fr.strategy_hash}, set()
    if fr.is_ensemble:
        le = _load_ensemble_checked(settings, fr.source, None)
        strats = [lm.strategy for lm in le.members]
    else:
        strats = [load_rule(fr.source, overrides=dict(fr.overrides),
                            allow_off_grid=fr.allow_off_grid)]  # fmt: skip
    for st in strats:
        hashes.add(shash_of(st, fr.cfg()))  # type: ignore[arg-type]
        ids.add((str(st.rule_body_hash), canonical_json(dict(st.params))))
    return hashes, ids


def _refuse_consumed_members(settings: Settings, fr: FrozenRule, log: RunLog) -> None:
    """D-079 (M-2): refuse an unlock whose rules already touched the holdout (any run-log row
    under an unlock, `component` rows included) or belong to another unlocked strategy (an
    unlocked ensemble consumes its members; an unlocked member blocks the ensemble)."""
    hashes, ids = _rules_of(settings, fr)
    for r in log.list_runs():
        if r.holdout_unlock_id is None:
            continue
        if r.strategy_hash in hashes or (str(r.rule_body_hash), r.params_json) in ids:
            raise HoldoutError(
                f"holdout already consumed: run {r.run_id} ({r.run_kind}, "
                f"{r.strategy_name}) ran a rule of strategy {fr.strategy_hash} on the holdout "
                "(D-079: an ensemble consumes the holdout of every member)"
            )
    for u in log.list_unlocks():
        if u.strategy_hash == fr.strategy_hash:
            continue
        try:
            o_hashes, o_ids = _rules_of(settings, load_frozen(settings, u.strategy_hash,
                                                              recompile=False))  # fmt: skip
        except Exception:  # noqa: BLE001 - no usable frozen record: compare the hash only
            o_hashes, o_ids = {u.strategy_hash}, set()
        if hashes & o_hashes or ids & o_ids:
            raise HoldoutError(
                f"holdout already consumed: unlock {u.unlock_id} ({u.strategy_name}) shares a "
                f"rule with strategy {fr.strategy_hash} (D-079: an ensemble consumes the "
                "holdout of every member)"
            )


# --------------------------------------------------------------------------- verdict


@dataclasses.dataclass(frozen=True)
class HoldoutCriteria:
    """Spec §10 step 4 thresholds."""

    h1_min_cagr: float = 0.0  # >
    h1_min_sharpe: float = 0.0  # >
    h2_max_z: float = 1.645  # <
    h3_min_percentile: float = 0.75  # ≥ vs random_select
    h3_min_seeds: int = 200

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class HoldoutEvidence:
    cagr_h: float | None
    sharpe_h: float | None
    sharpe_r: float | None
    sigma_sr_h_ann: float | None  # standard error of the annualised holdout Sharpe
    random_select_pct: float | None
    random_select_k: int | None

    @property
    def h2_z(self) -> float | None:
        vals = (self.sharpe_r, self.sharpe_h, self.sigma_sr_h_ann)
        if any(v is None or not math.isfinite(v) for v in vals) or not self.sigma_sr_h_ann:
            return None
        return (self.sharpe_r - self.sharpe_h) / self.sigma_sr_h_ann  # type: ignore[operator]


@dataclasses.dataclass(frozen=True)
class HoldoutVerdict:
    verdict: str
    results: tuple[CriterionResult, ...]
    criteria: HoldoutCriteria

    @property
    def failing(self) -> tuple[str, ...]:
        return tuple(r.id for r in self.results if r.failing)

    def one_line(self) -> str:
        if self.verdict == CONFIRMED:
            return "CONFIRMED"
        return f"{FAILED_HOLDOUT}: " + ", ".join(self.failing)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "one_line": self.one_line(),
            "failing": list(self.failing),
            "criteria": self.criteria.to_dict(),
            "results": [dataclasses.asdict(r) for r in self.results],
        }


def _fin(x: float | int | None) -> bool:
    return x is not None and math.isfinite(x)


def _st(*conds: bool | None) -> str:
    if any(c is None for c in conds):
        return INSUFFICIENT
    return PASS if all(conds) else FAIL


def judge_holdout(e: HoldoutEvidence, c: HoldoutCriteria = HoldoutCriteria()) -> HoldoutVerdict:
    """H1..H3 (module doc); `insufficient` (missing input) counts as a fail."""

    def gt(x: float | None, t: float) -> bool | None:
        return x > t if _fin(x) else None  # type: ignore[operator]

    z = e.h2_z
    h3 = _st(
        e.random_select_pct >= c.h3_min_percentile if _fin(e.random_select_pct) else None  # type: ignore[operator]
    )
    if h3 != FAIL and (e.random_select_k is None or e.random_select_k < c.h3_min_seeds):
        h3 = INSUFFICIENT
    pct = "n/a" if not _fin(e.random_select_pct) else f"{100 * e.random_select_pct:.1f}%"  # type: ignore[operator]
    cagr = "n/a" if not _fin(e.cagr_h) else f"{100 * e.cagr_h:.2f}%"  # type: ignore[operator]
    results = (
        CriterionResult(
            "H1", "holdout performance",
            _st(gt(e.cagr_h, c.h1_min_cagr), gt(e.sharpe_h, c.h1_min_sharpe)),
            f"CAGR {cagr}, Sharpe {fmt(e.sharpe_h, 2)}",
            f"CAGR > {c.h1_min_cagr:g} and Sharpe > {c.h1_min_sharpe:g}",
        ),
        CriterionResult(
            "H2", "not significantly worse than research",
            _st(z < c.h2_max_z if z is not None else None),
            f"(Sharpe_R {fmt(e.sharpe_r, 2)} − Sharpe_H {fmt(e.sharpe_h, 2)}) / "
            f"σ {fmt(e.sigma_sr_h_ann, 2)} = {fmt(z, 2)}",
            f"< {c.h2_max_z}",
        ),
        CriterionResult(
            "H3", "random entries (holdout)", h3,
            f"Sharpe percentile vs random_select {pct} (K={fmt(e.random_select_k)})",
            f"≥ {c.h3_min_percentile:.0%}, ≥ {c.h3_min_seeds} seeds",
        ),
    )  # fmt: skip
    v = CONFIRMED if all(r.status == PASS for r in results) else FAILED_HOLDOUT
    return HoldoutVerdict(v, results, c)


# --------------------------------------------------------------------------- holdout eval


@dataclasses.dataclass(frozen=True)
class HoldoutResult:
    eval_id: str
    frozen: FrozenRule
    unlock: HoldoutUnlock
    research_eval_id: str
    research: Mapping[str, Any]  # the research report.json
    main: Any  # RunOutcome of the single holdout run
    baselines: Any  # BaselineReport (holdout_baseline)
    evidence: HoldoutEvidence
    verdict: HoldoutVerdict
    code_git_sha: str
    timings: Mapping[str, float]

    def report_dict(self) -> dict[str, Any]:
        from trdl.eval.report import plain

        m = self.main.metrics
        b = self.baselines
        return plain(
            {
                "eval_id": self.eval_id,
                "eval_kind": HOLDOUT_EVAL_KIND,
                "strategy_hash": self.frozen.strategy_hash,
                "rule_body_hash": self.frozen.rule_body_hash,
                "display_name": self.frozen.display_name,
                "research_eval_id": self.research_eval_id,
                "frozen_content_sha256": self.frozen.content_sha256,
                "holdout": {"start": self.main.period.start, "end": self.main.period.end},
                "unlock": self.unlock,
                "main_run_id": self.main.run_id,
                "metrics": m.to_dict(),
                "baselines": b.summary() if b is not None else None,
                "evidence": self.evidence,
                "h2_z": self.evidence.h2_z,
                "verdict": self.verdict.to_dict(),
                "code_git_sha": self.code_git_sha,
                "timings_s": dict(self.timings),
                "note": NO_FEEDBACK,
            }
        )


def _prior_attempt(log: RunLog, strategy_hash: str, unlock_id: str) -> str | None:
    for e in log.list_evals():
        if e.eval_kind == HOLDOUT_EVAL_KIND and e.strategy_hash == strategy_hash:
            return f"holdout eval {e.eval_id} already exists for {strategy_hash}"
    for r in log.list_runs():
        if (r.status, r.run_kind, r.holdout_unlock_id) == ("ok", "holdout", unlock_id):
            return f"unlock {unlock_id} already has an ok holdout run {r.run_id}"
    return None


def new_holdout_eval_id(now: dt.datetime | None = None) -> str:
    now = now or _utcnow()
    return f"ho-{now:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


def run_holdout(
    settings: Settings,
    strategy_hash: str,
    *,
    seeds: int = 200,
    criteria: HoldoutCriteria = HoldoutCriteria(),
    runlog: RunLog | None = None,
    code_version: Callable[[], CodeVersion] | None = None,
    eval_id: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> HoldoutResult:
    """The single holdout evaluation of a frozen, unlocked strategy (module doc). Writes the
    run dirs and run-log rows only; `write_holdout` writes the report + `evals` row."""
    from trdl.eval.baselines import run_baselines
    from trdl.eval.runner import Evaluator

    say = progress or (lambda _m: None)
    log = runlog or RunLog.from_settings(settings)
    fr = load_frozen(settings, strategy_hash, recompile=True)
    ul = HoldoutLock(log).get(strategy_hash)
    if ul is None:
        raise HoldoutError(
            f"no holdout unlock for {strategy_hash} (`trdl holdout unlock` first, D-006)"
        )
    prior = _prior_attempt(log, strategy_hash, ul.unlock_id)
    if prior is not None:
        raise HoldoutError(f"second holdout attempt refused: {prior} (D-022)")
    cv = _cv_of(settings, code_version)
    _require_clean(cv, "holdout evaluation", HoldoutError)
    if cv.sha != ul.code_git_sha:
        raise HoldoutError(
            f"holdout evaluation refused: code sha {cv.sha} differs from the unlock's "
            f"{ul.code_git_sha} (D-022)"
        )
    row = log.get_eval(fr.eval_id)
    if row is None or row.strategy_hash != strategy_hash:
        raise FrozenError(f"research eval {fr.eval_id} of the frozen rule is missing")
    research = research_report(log, row)
    eval_id = eval_id or new_holdout_eval_id()
    if fr.is_ensemble:
        return _run_holdout_ensemble(settings, fr, ul, log, cv, research, seeds, criteria,
                                     eval_id, say)  # fmt: skip
    ev = Evaluator(
        fr.source,
        settings,
        fr.cfg(),
        eval_id=eval_id,
        runlog=log,
        family=fr.display_name,
        cache=False,  # no holdout data persisted in the evaluator cache
        allow_off_grid=fr.allow_off_grid,
        allow_holdout=True,
        code_version=lambda: cv,
    )
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    say("holdout strategy run …")
    main = ev.run(dict(fr.overrides), "holdout", run_kind="holdout")
    timings["holdout_run"] = time.perf_counter() - t0
    if main.strategy_hash != strategy_hash:  # cannot happen: the engine gate checks it
        raise HoldoutError("holdout run strategy hash differs from the frozen hash")
    say(f"holdout baselines ({seeds} random_select seeds) …")
    t1 = time.perf_counter()
    base = run_baselines(
        ev,
        dict(fr.overrides),
        main.period,
        main=main,
        seeds=seeds,
        kinds=("random_select",),
        run_kind="holdout_baseline",
        unlock=ul,
    )
    timings["holdout_baselines"] = time.perf_counter() - t1
    evidence = _evidence(main, base, research)
    return HoldoutResult(
        eval_id=eval_id,
        frozen=fr,
        unlock=ul,
        research_eval_id=fr.eval_id,
        research=research,
        main=main,
        baselines=base,
        evidence=evidence,
        verdict=judge_holdout(evidence, criteria),
        code_git_sha=cv.sha,
        timings=timings,
    )


def _evidence(main: Any, base: Any, research: Mapping[str, Any]) -> HoldoutEvidence:
    from trdl.eval import stats as st

    m = main.metrics
    sigma = None
    if m.sharpe_daily is not None and m.skew is not None and m.kurt is not None and m.T >= 2:
        try:
            sigma = st.sharpe_se(m.sharpe_daily, m.T, m.skew, m.kurt) * math.sqrt(252)
        except ValueError:
            sigma = None
    rs = base.distributions.get("random_select")
    return HoldoutEvidence(
        cagr_h=m.cagr,
        sharpe_h=m.sharpe,
        sharpe_r=(research.get("metrics") or {}).get("sharpe"),
        sigma_sr_h_ann=sigma,
        random_select_pct=rs.sharpe_pct if rs else None,
        random_select_k=rs.k if rs else None,
    )


def _run_holdout_ensemble(
    settings: Settings,
    fr: FrozenRule,
    ul: HoldoutUnlock,
    log: RunLog,
    cv: CodeVersion,
    research: Mapping[str, Any],
    seeds: int,
    criteria: HoldoutCriteria,
    eval_id: str,
    say: Callable[[str], None],
) -> HoldoutResult:
    """`run_holdout` for a frozen ensemble (module doc): the frozen ensemble text (never the
    live `.trdl-ens` file; members verified equal to their frozen sources by `load_frozen`)."""
    from trdl.eval.ensemble import EnsembleEvaluator, ensemble_baselines

    ev = EnsembleEvaluator(
        Path(f"frozen-{fr.strategy_hash[:12]}.trdl-ens"), settings, fr.cfg(), eval_id=eval_id,
        runlog=log, cache=False, allow_holdout=True, code_version=lambda: cv, source=fr.source,
    )  # fmt: skip
    if ev.strategy_hash() != fr.strategy_hash:  # load_frozen checked it; belt and braces
        raise HoldoutError("ensemble strategy hash differs from the frozen hash")
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    say("holdout ensemble run …")
    main = ev.run({}, "holdout", run_kind="holdout", unlock=ul)
    timings["holdout_run"] = time.perf_counter() - t0
    say(f"holdout baselines ({seeds} union random_select seeds) …")
    t1 = time.perf_counter()
    base = ensemble_baselines(ev, main, seeds=seeds, run_kind="holdout_baseline", unlock=ul,
                              kinds=("random_select",))  # fmt: skip
    timings["holdout_baselines"] = time.perf_counter() - t1
    evidence = _evidence(main, base, research)
    return HoldoutResult(
        eval_id=eval_id, frozen=fr, unlock=ul, research_eval_id=fr.eval_id, research=research,
        main=main, baselines=base, evidence=evidence, verdict=judge_holdout(evidence, criteria),
        code_git_sha=cv.sha, timings=timings,
    )  # fmt: skip


def write_holdout(
    res: HoldoutResult, log: RunLog, settings: Settings, now: dt.datetime | None = None
) -> tuple[Path, str]:
    """Write `data/evals/<holdout eval_id>/{report.json,final.md,baselines.csv}` and append
    the `evals` row (`eval_kind=holdout`). Returns (dir, report_sha256)."""
    out = settings.ensure_writable(_evals_dir(log) / res.eval_id)
    out.mkdir(parents=True, exist_ok=False)
    rep = canonical_json(res.report_dict()).encode()
    (out / EVAL_REPORT_FILE).write_bytes(rep)
    if res.baselines is not None:
        (out / "baselines.csv").write_bytes(res.baselines.csv_bytes())
        band = res.baselines.band_csv_bytes()
        if band is not None:
            (out / "baseline_band.csv").write_bytes(band)
    sha = sha256_bytes(rep)
    log.append_eval(
        EvalInput(
            eval_id=res.eval_id,
            created_at_utc=now or _utcnow(),
            eval_kind=HOLDOUT_EVAL_KIND,
            strategy_hash=res.frozen.strategy_hash,
            display_name=res.frozen.display_name,
            verdict=res.verdict.verdict,
            code_git_sha=res.code_git_sha,
            code_dirty=False,
            rule_body_hash=res.frozen.rule_body_hash,
            report_sha256=sha,
            n_trials_raw=res.frozen.n_trials_raw_at_freeze,
        )
    )
    cand = load_candidate(settings, log, res.frozen.strategy_hash)
    (out / FINAL_FILE).write_text(render_final([cand]), encoding="utf-8")
    return out, sha


# --------------------------------------------------------------------------- final report


@dataclasses.dataclass(frozen=True)
class Candidate:
    frozen: FrozenRule
    research: Mapping[str, Any]
    unlock: HoldoutUnlock | None
    holdout_eval: EvalRecord | None
    holdout: Mapping[str, Any] | None  # holdout report.json
    p_value_r: float | None  # one-sided p of Sharpe(R) > 0 (§6: 1 − PSR(0))
    # D-069 M-5: ok `holdout` strategy run(s) under the unlock (the holdout is consumed even
    # when the evaluation — baselines, evals row — never completed)
    holdout_run_ids: tuple[str, ...] = ()

    @property
    def holdout_status(self) -> str:
        if self.holdout is not None:
            return str((self.holdout.get("verdict") or {}).get("verdict"))
        return INCOMPLETE if self.holdout_run_ids else "not run"


def _p_value_r(metrics: Mapping[str, Any]) -> float | None:
    from trdl.eval import stats as st

    sr, t, sk, ku = (metrics.get(k) for k in ("sharpe_daily", "T", "skew", "kurt"))
    if not all(isinstance(x, int | float) and math.isfinite(x) for x in (sr, t, sk, ku)):
        return None
    try:
        return st.psr_pvalue(float(sr), int(t), float(sk), float(ku))  # type: ignore[arg-type]
    except ValueError:
        return None


def load_candidate(settings: Settings, log: RunLog, strategy_hash: str) -> Candidate:
    """Everything the final report shows for one frozen strategy (reports verified)."""
    fr = load_frozen(settings, strategy_hash, recompile=False)
    row = log.get_eval(fr.eval_id)
    if row is None:
        raise FrozenError(f"research eval {fr.eval_id} missing from the run log")
    research = research_report(log, row)
    ho = [
        e
        for e in log.list_evals()
        if e.eval_kind == HOLDOUT_EVAL_KIND and e.strategy_hash == strategy_hash
    ]
    hrow = ho[0] if ho else None
    hrep = research_report(log, hrow) if hrow is not None else None
    u = HoldoutLock(log).get(strategy_hash)
    runs = (
        tuple(
            r.run_id
            for r in log.list_runs()
            if (r.status, r.run_kind, r.holdout_unlock_id) == ("ok", "holdout", u.unlock_id)
        )
        if u is not None
        else ()
    )
    return Candidate(fr, research, u, hrow, hrep, _p_value_r(research.get("metrics") or {}),
                     runs)  # fmt: skip


def multiple_testing(cands: Sequence[Candidate]) -> list[dict[str, Any]]:
    """Holm and Bonferroni adjusted p-values of Sharpe(R) > 0 across the candidates (§6)."""
    from trdl.eval import stats as st

    idx = [i for i, c in enumerate(cands) if c.p_value_r is not None]
    ps = [cands[i].p_value_r for i in idx]
    holm, holm_rej = st.holm(ps) if ps else ([], [])  # type: ignore[arg-type]
    bonf, bonf_rej = st.bonferroni(ps) if ps else ([], [])  # type: ignore[arg-type]
    out = []
    for i, c in enumerate(cands):
        j = idx.index(i) if i in idx else None
        out.append(
            {
                "strategy_hash": c.frozen.strategy_hash,
                "display_name": c.frozen.display_name,
                "p_raw": c.p_value_r,
                "p_holm": holm[j] if j is not None else None,
                "reject_holm": holm_rej[j] if j is not None else None,
                "p_bonferroni": bonf[j] if j is not None else None,
                "reject_bonferroni": bonf_rej[j] if j is not None else None,
            }
        )
    return out


def _pct(x: Any) -> str:
    return "n/a" if not isinstance(x, int | float) or not math.isfinite(x) else f"{100 * x:.2f}%"


def _num(x: Any, nd: int = 3) -> str:
    return "n/a" if not isinstance(x, int | float) or not math.isfinite(x) else f"{x:.{nd}f}"


def _mark(s: str) -> str:
    return {"pass": "PASS", "fail": "**FAIL**", "insufficient": "**INSUFFICIENT**",
            "pending": "**PENDING**", "info": "info"}.get(s, s)  # fmt: skip


def _candidate_md(c: Candidate) -> list[str]:
    fr, r = c.frozen, c.research
    rv = r.get("verdict") or {}
    rm = r.get("metrics") or {}
    lines = [f"## {fr.display_name}", ""]
    if c.holdout is not None:
        one = (c.holdout.get("verdict") or {}).get("one_line")
        lines += [f"**Holdout verdict: {one}**", ""]
    elif c.holdout_run_ids:
        lines += [
            f"**Holdout verdict: {INCOMPLETE}** — holdout run done "
            f"({', '.join(f'`{r}`' for r in c.holdout_run_ids)}), baselines / evaluation "
            "failed; the holdout is consumed and cannot be re-run (D-022, D-069 M-5)",
            "",
        ]
    else:
        lines += ["**Holdout verdict: not run**", ""]
    lines += [
        f"- strategy_hash: `{fr.strategy_hash}`",
        f"- rule_body_hash: `{fr.rule_body_hash}`",
        f"- params: `{canonical_json(dict(fr.params))}`",
        f"- research eval: `{fr.eval_id}` — verdict **{fr.verdict}** "
        f"({rv.get('one_line', fr.verdict)})",
    ]
    if fr.forced:
        lines.append(f"- **frozen despite verdict {fr.verdict}**: {fr.force_reason}")
    lines += [
        f"- frozen at {fr.frozen_at_utc}, code git sha `{fr.code_git_sha}`, "
        f"frozen content sha256 `{fr.content_sha256}`",
        f"- trial count (N_raw, global, D-023): at research eval {fr.n_trials_raw_eval}, "
        f"at freeze {fr.n_trials_raw_at_freeze}; DSR at research eval {_num(fr.dsr_at_eval)}, "
        f"re-checked at freeze {_num(fr.dsr_at_freeze)} (D-069 B-1)",
    ]
    if c.unlock is not None:
        u = c.unlock
        lines.append(
            f"- unlock `{u.unlock_id}` at {u.unlocked_at_utc.isoformat()} (code git sha "
            f"`{u.code_git_sha}`), reason: {u.reason}"
        )
    else:
        lines.append("- unlock: none")
    research = r.get("research") or {}
    lines += [
        "",
        f"### Research sample R ({research.get('start')} .. {research.get('end')})",
        "",
        f"Sharpe {_num(rm.get('sharpe'), 2)}, CAGR {_pct(rm.get('cagr'))}, max DD "
        f"{_pct(rm.get('max_dd'))}, trades {(rm.get('trades') or {}).get('n', 'n/a')}, "
        f"one-sided p(Sharpe ≤ 0) {_num(c.p_value_r, 4)}",
        "",
        "| id | criterion | status | value | threshold |",
        "|---|---|---|---|---|",
    ]
    for x in rv.get("results", []):
        lines.append(f"| {x['id']} | {x['name']} | {_mark(x['status'])} | {x['value']} | "
                     f"{x['threshold']} |")  # fmt: skip
    lines += ["", f"Full research report: `data/evals/{fr.eval_id}/report.md`", ""]
    h = c.holdout
    if h is not None:
        hm = h.get("metrics") or {}
        hp = h.get("holdout") or {}
        hv = h.get("verdict") or {}
        b = ((h.get("baselines") or {}).get("random") or {}).get("random_select") or {}
        spy = (h.get("baselines") or {}).get("spy") or {}
        lines += [
            f"### Holdout H ({hp.get('start')} .. {hp.get('end')}) — eval `{h.get('eval_id')}`",
            "",
            f"Single holdout run `{h.get('main_run_id')}` (code git sha "
            f"`{h.get('code_git_sha')}`): Sharpe {_num(hm.get('sharpe'), 2)}, CAGR "
            f"{_pct(hm.get('cagr'))}, total return {_pct(hm.get('total_return'))}, max DD "
            f"{_pct(hm.get('max_dd'))}, trades {(hm.get('trades') or {}).get('n', 'n/a')}",
            f"random_select: K={b.get('k', 'n/a')}, Sharpe percentile "
            f"{_pct(b.get('sharpe_pct'))}, seed median Sharpe "
            f"{_num((b.get('sharpe_q') or {}).get('q50'), 2)}; SPY buy & hold total return "
            f"{_pct(spy.get('total_return'))}",
            "",
            "| id | criterion | status | value | threshold |",
            "|---|---|---|---|---|",
        ]
        for x in hv.get("results", []):
            lines.append(f"| {x['id']} | {x['name']} | {_mark(x['status'])} | {x['value']} | "
                         f"{x['threshold']} |")  # fmt: skip
        lines += [
            "",
            "Not run on the holdout: cost ×2 / delisting variants (their engine configs change "
            "the strategy hash, which has no unlock). H2's σ is "
            "the holdout Sharpe's standard error only (spec §10); it ignores the research "
            "Sharpe's own sampling error, so H2 is stricter than its 1.645 label suggests.",
            "",
        ]
    return lines


def render_final(cands: Sequence[Candidate], now: dt.datetime | None = None) -> str:
    now = now or _utcnow()
    lines = [
        "# Final report",
        "",
        f"Generated {now.astimezone(dt.UTC).isoformat()} for {len(cands)} candidate(s).",
        "",
        f"> {NO_FEEDBACK}",
        "",
    ]
    if cands:
        mt = multiple_testing(cands)
        lines += [
            f"## Multiple testing across the {len(cands)} candidate(s) reported together",
            "",
            "One-sided p-value of Sharpe(R) > 0 (1 − PSR(0), on R; §6); Holm and Bonferroni "
            "adjusted at α = 0.05.",
            "",
            "| candidate | strategy_hash | p raw | p Holm | reject (Holm) | p Bonferroni | "
            "reject (Bonf.) |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in mt:
            lines.append(
                f"| {row['display_name']} | `{row['strategy_hash'][:12]}` | "
                f"{_num(row['p_raw'], 4)} | {_num(row['p_holm'], 4)} | {row['reject_holm']} | "
                f"{_num(row['p_bonferroni'], 4)} | {row['reject_bonferroni']} |"
            )
        lines.append("")
    for c in cands:
        lines += _candidate_md(c)
    return "\n".join(lines).rstrip() + "\n"


def final_report(
    settings: Settings,
    strategy_hashes: Sequence[str],
    *,
    runlog: RunLog | None = None,
    now: dt.datetime | None = None,
) -> tuple[Path, list[Candidate]]:
    """`trdl eval final H [H …]`: write `data/evals/final-<stamp>-<hex>/{final.md,final.json}`
    (a new directory per call; nothing is overwritten)."""
    if not strategy_hashes:
        raise ValueError("give at least one strategy hash")
    if len(set(strategy_hashes)) != len(strategy_hashes):  # each candidate counted once
        raise ValueError("duplicate strategy hash")
    log = runlog or RunLog.from_settings(settings)
    cands = [load_candidate(settings, log, h) for h in strategy_hashes]
    now = now or _utcnow()
    out = settings.ensure_writable(
        _evals_dir(log) / f"final-{now:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / FINAL_FILE).write_text(render_final(cands, now), encoding="utf-8")
    summary = {
        "generated_at_utc": now,
        "candidates": [
            {
                "strategy_hash": c.frozen.strategy_hash,
                "research_eval_id": c.frozen.eval_id,
                "research_verdict": c.frozen.verdict,
                "holdout_eval_id": c.holdout_eval.eval_id if c.holdout_eval else None,
                "holdout_verdict": c.holdout_eval.verdict
                if c.holdout_eval
                else (INCOMPLETE if c.holdout_run_ids else None),
                "holdout_run_ids": list(c.holdout_run_ids),
            }
            for c in cands
        ],
        "multiple_testing": multiple_testing(cands),
    }
    from trdl.eval.report import plain

    (out / "final.json").write_text(canonical_json(plain(summary)), encoding="utf-8")
    return out, cands


__all__ = [
    "CONFIRMED",
    "FAILED_HOLDOUT",
    "INCOMPLETE",
    "Candidate",
    "FreezeError",
    "FrozenError",
    "FrozenRule",
    "HoldoutCriteria",
    "HoldoutEvidence",
    "HoldoutResult",
    "HoldoutVerdict",
    "engine_config_from_dict",
    "final_report",
    "freeze",
    "frozen_path",
    "judge_holdout",
    "load_candidate",
    "load_frozen",
    "multiple_testing",
    "recheck_c3",
    "render_final",
    "run_holdout",
    "unlock",
    "write_frozen",
    "write_holdout",
]
