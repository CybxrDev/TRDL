"""`trdl batch FILE.toml`: run a pre-registered block of screens unattended (D-091).

The file lists rules with the strategy hashes registered for them. Every hash, the run-log chain,
the clean tree and the trial budget are checked before the first screen, so a bad batch costs no
trials. Screens then run one at a time, each in its own process (memory is released in between).

Invariants:
- A rule whose hash is already a counted trial (here or in the external ledger) is never re-run.
- The batch stops on a leak flag, an unexpected exit code or a changed tree. A FAIL is a normal
  result and the batch continues.
- Progress goes under `data/evals/batches/` (gitignored), so the tree stays clean while running.
"""

from __future__ import annotations

import fcntl
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trdl.config import EngineConfig, Settings
from trdl.data.paths import DataPaths
from trdl.eval.trials import count_raw, counted_trials, external_hashes
from trdl.safeguards.runlog import RunLog, code_git_sha

MAX_CAP = 200  # D-074: a batch may lower the global ceiling, never raise it
EXIT_PASS, EXIT_FAIL = 0, 5


class BatchError(ValueError):
    """The batch may not start, or had to stop."""


@dataclass(frozen=True)
class Item:
    path: Path
    strategy_hash: str


@dataclass(frozen=True)
class Batch:
    name: str
    items: tuple[Item, ...]
    seeds: int = 50
    cap: int = MAX_CAP

    @classmethod
    def load(cls, path: Path, root: Path) -> Batch:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        if extra := set(raw) - {"name", "seeds", "cap", "rule"}:
            raise BatchError(f"unknown keys: {sorted(extra)}")
        name, seeds, cap = raw.get("name", ""), raw.get("seeds", 50), raw.get("cap", MAX_CAP)
        if not re.fullmatch("[a-z0-9][a-z0-9_-]{0,62}", str(name)):
            raise BatchError("name must be lower-case letters, digits, - or _")
        if type(seeds) is not int or not 50 <= seeds <= 1000:
            raise BatchError("seeds must be 50 to 1000 (S5 needs at least 50)")
        if type(cap) is not int or not 1 <= cap <= MAX_CAP:
            raise BatchError(f"cap must be 1 to {MAX_CAP}")
        items = []
        for r in raw.get("rule", []):
            p = (root / r["file"]).resolve()
            if not p.is_relative_to(root.resolve()) or not p.is_file():
                raise BatchError(f"no such rule file in the project: {r['file']}")
            items.append(Item(p, r["strategy_hash"]))
        hashes = [i.strategy_hash for i in items]
        if not items or len(set(hashes)) != len(hashes):
            raise BatchError("a batch needs at least one rule and no repeated hashes")
        return cls(name, tuple(items), seeds, cap)


def rule_hash(path: Path) -> str:
    """The strategy hash the screen would log (default params, default engine config)."""
    if path.suffix == ".toml":
        from trdl.intraday.screen import strategy_hash
        from trdl.intraday.signals import Rule

        return strategy_hash(Rule.load(path))
    from trdl.dsl.strategy import load_rule
    from trdl.strategies import strategy_hash as daily_hash

    return daily_hash(load_rule(path), EngineConfig())


def command(item: Item, seeds: int) -> list[str]:
    kind = ["intraday"] if item.path.suffix == ".toml" else ["eval"]
    return [sys.executable, "-m", "trdl.cli", *kind, "screen", str(item.path), "--seeds",
            str(seeds)]  # fmt: skip


def _known(log: RunLog) -> tuple[set[str], int]:
    trials, ext = counted_trials(log.list_runs()), external_hashes(log.path.parent)
    return {t.strategy_hash for t in trials} | set(ext), count_raw(trials, ext)


def preflight(batch: Batch, settings: Settings, log: RunLog) -> list[Item]:
    """Every check that can refuse the batch, before any trial is spent. Returns what to run."""
    if code_git_sha(settings.project_root).dirty:
        raise BatchError("uncommitted changes: commit the rules and the batch file first")
    if not log.verify().ok:
        raise BatchError("the run log does not verify")
    for i in batch.items:
        if i.path.suffix not in (".toml", ".trdl"):
            raise BatchError(f"{i.path.name}: only .trdl and intraday .toml rules can be batched")
        if (actual := rule_hash(i.path)) != i.strategy_hash:
            raise BatchError(f"{i.path.name}: hash {actual} is not the registered one")
    known, n = _known(log)
    todo = [i for i in batch.items if i.strategy_hash not in known]
    if n + len(todo) > batch.cap:
        raise BatchError(f"{n} trials + {len(todo)} new would exceed the cap of {batch.cap}")
    return todo


@contextmanager
def _exclusive(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BatchError("another batch is running (real runs go one at a time)") from None
        yield


def newest_screen(evals: Path, strategy_hash: str, before: set[str]) -> dict[str, Any]:
    for d in sorted(evals.glob("sc-*"), reverse=True):
        if d.name not in before and (d / "screen.json").is_file():
            rec = json.loads((d / "screen.json").read_text())
            if rec["strategy_hash"] == strategy_hash:
                return rec
    raise BatchError("the screen finished without a record")


def row(rec: dict[str, Any]) -> str:
    e = rec["evidence"]

    def f(k: str) -> str:
        return "–" if e.get(k) is None else f"{e[k]:.2f}"

    cells = [rec["display_name"], e["n_trades"], f("sharpe"), f("sharpe_2x"),
             f"{f('alpha_t')} ({f('beta')})", rec["one_line"], f"`{rec['screen_id']}`"]  # fmt: skip
    return "| " + " | ".join(map(str, cells)) + " |"


HEADER = (
    "| rule | trades | Sharpe | 2× cost | α t (β) | result | screen |\n"
    "|---|---|---|---|---|---|---|"
)


def run_batch(
    batch: Batch,
    settings: Settings,
    *,
    execute: Callable[..., Any] = subprocess.run,
    say: Callable[[str], None] = print,
) -> Path:
    """Run what is left of `batch`; returns the results table."""
    evals = settings.ensure_writable(DataPaths.from_settings(settings).runs.parent / "evals")
    out = evals / "batches" / batch.name
    with _exclusive(evals / "batches" / ".lock"):
        log = RunLog.from_settings(settings)
        todo = preflight(batch, settings, log)
        sha = code_git_sha(settings.project_root).sha
        out.mkdir(parents=True, exist_ok=True)
        table = out / "results.md"
        if not table.is_file():
            table.write_text(f"# {batch.name}\n\n{HEADER}\n")
        say(f"{batch.name}: {len(todo)} to run, {len(batch.items) - len(todo)} already counted")
        for n, item in enumerate(todo, 1):
            cv = code_git_sha(settings.project_root)
            if cv.dirty or cv.sha != sha:
                raise BatchError("the code changed while the batch was running")
            before = {d.name for d in evals.glob("sc-*")}
            with (out / f"{item.path.stem}.log").open("w") as f:
                p = execute(command(item, batch.seeds), stdout=f, stderr=subprocess.STDOUT)
            if p.returncode not in (EXIT_PASS, EXIT_FAIL):
                raise BatchError(f"{item.path.name}: exit {p.returncode}, see {f.name}")
            rec = newest_screen(evals, item.strategy_hash, before)
            with table.open("a") as t:
                t.write(row(rec) + "\n")
            say(f"[{n}/{len(todo)}] {rec['display_name']}: {rec['one_line']}")
            if rec.get("leak_protocol"):
                raise BatchError(f"{item.path.name}: leak review needed before anything else runs")
        if not log.verify().ok:
            raise BatchError("the run log does not verify after the batch")
        say(f"N_raw {_known(log)[1]} of {batch.cap}. Results: {table}")
    return table
