"""Run-kind admission (D-069 M-1/M-2): `run_kind` is not caller-trusted.

Invariants.

* Trial kinds (`backtest | sweep | wf_summary`), `holdout` and `component` (ensemble sleeves,
  gated by the run log's own `parent_run_id` rule) pass unchanged.
* A non-trial kind `variant | wf_is | wf_oos | baseline` is admitted only with a *parent*: an
  earlier `ok` run with `counts_as_trial` true that
  - for `variant | wf_is | wf_oos`: has the same rule (`rule_body_hash` when the run has one,
    else `rule_text`) AND the same `params_json`, and an engine config that is identical
    except for the variant knobs (cost fields, `haircut_unknown`, `short_cover_mult_unknown`;
    only for `variant`) and the minute `fill_model` record;
  - for `baseline`: is the run whose `strategy_hash` equals the baseline's
    `params.base_strategy_hash` (random-entry seeds only run through the engine for an
    already counted strategy).
  Without a parent the run is logged as a counted trial instead (`wf_is` → `sweep`, any other
  → `backtest`): a param or rule change can never run uncounted. The admission (parent run id,
  or the requested kind when it was overridden) is returned for the run's metrics.
* `holdout_baseline` is never admitted through the engine: on the holdout the unlock admits
  exactly one strategy run (`run_kind = holdout`, engine `HOLDOUT_KINDS`); its random-entry
  baselines run in the gated fast simulator and are logged as summary rows, so no baseline
  ever re-runs the strategy's own entries on holdout data.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from trdl.safeguards.runlog import TRIAL_RUN_KINDS, RunInput, RunRecord

PASS_THROUGH = frozenset({*TRIAL_RUN_KINDS, "holdout", "component"})
PARENT_KINDS = frozenset({"variant", "wf_is", "wf_oos", "baseline"})
COERCED_KIND = {"wf_is": "sweep"}  # default: "backtest"
VARIANT_FIXED_KEYS = frozenset({"cost_tiers", "haircut_unknown", "short_cover_mult_unknown"})
IGNORED_CFG_KEYS = frozenset({"fill_model"})


class RunKindError(ValueError):
    """A run kind that can never be admitted (e.g. `holdout_baseline` through the engine)."""


def _variant_keys() -> set[str]:
    """Engine-config keys a `variant` may change (the cost fields scaled by
    `eval.runner.scale_costs` + the delisting knobs). Lazy import: eval sits above safeguards."""
    import dataclasses

    from trdl.config import EngineConfig
    from trdl.eval.runner import _BORROW, _COST_SCALED

    keys = set(VARIANT_FIXED_KEYS)
    for f in dataclasses.fields(EngineConfig):
        if f.name in _COST_SCALED or _BORROW.search(f.name):
            keys.add(f.name)
    return keys


def _cfg(js: str) -> dict[str, Any]:
    d = json.loads(js)
    return {k: v for k, v in d.items() if k not in IGNORED_CFG_KEYS} if isinstance(d, dict) else {}


def _cfg_compatible(child: str, parent: str, allowed: set[str]) -> bool:
    a, b = _cfg(child), _cfg(parent)
    if set(a) != set(b):
        return False
    return all(a[k] == b[k] for k in a if k not in allowed)


def find_parent(run: RunInput, runs: Iterable[RunRecord]) -> RunRecord | None:
    """The latest counted `ok` run that admits `run` as a non-trial kind (module doc)."""
    kind = run.run_kind
    best: RunRecord | None = None
    if kind == "baseline":
        try:
            base = json.loads(run.params_json).get("base_strategy_hash")
        except (ValueError, AttributeError):
            base = None
        if not isinstance(base, str):
            return None
        for r in runs:
            if r.status == "ok" and r.counts_as_trial and r.strategy_hash == base:
                best = r if best is None or r.seq > best.seq else best
        return best
    allowed = _variant_keys() if kind == "variant" else set()
    for r in runs:
        if r.status != "ok" or not r.counts_as_trial or r.params_json != run.params_json:
            continue
        same_rule = (
            r.rule_body_hash == run.rule_body_hash
            if run.rule_body_hash
            else (r.rule_body_hash is None and r.rule_text == run.rule_text)
        )
        if not same_rule or not _cfg_compatible(run.engine_config_json, r.engine_config_json,
                                                allowed):  # fmt: skip
            continue
        best = r if best is None or r.seq > best.seq else best
    return best


def admit_run_kind(run: RunInput, runs: Iterable[RunRecord]) -> tuple[str, dict[str, Any]]:
    """`(kind to log, admission note)` for `run` (module doc). Raises `RunKindError` for
    `holdout_baseline`. The note is empty for pass-through kinds."""
    kind = run.run_kind
    if kind in PASS_THROUGH:
        return kind, {}
    if kind == "holdout_baseline":
        raise RunKindError(
            "run_kind 'holdout_baseline' is not admitted through the engine: the unlock admits "
            "one strategy run; holdout baselines run in the gated simulator (D-069)"
        )
    if kind not in PARENT_KINDS:
        raise RunKindError(f"unknown run_kind {kind!r}")
    parent = find_parent(run, runs)
    if parent is not None:
        return kind, {"run_kind_admission": {"parent_run_id": parent.run_id}}
    logged = COERCED_KIND.get(kind, "backtest")
    return logged, {
        "run_kind_admission": {
            "requested": kind,
            "logged_as": logged,
            "reason": "no counted parent run with the same rule, params and engine config "
            "(D-069: run_kind is not caller-trusted)",
        }
    }


__all__ = ["RunKindError", "admit_run_kind", "find_parent"]
