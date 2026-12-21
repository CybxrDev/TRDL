"""D-090 external trials and D-091 batch runner."""

import json
from types import SimpleNamespace

import pytest

from trdl.eval import batch as B
from trdl.eval.trials import count_raw, external_hashes, merge_external, read_external
from trdl.safeguards.runlog import RunLog

H = [f"{i:064x}" for i in range(6)]


def ledger(path, hashes):
    path.write_text(json.dumps({"trials": [{"strategy_hash": h, "name": "n"} for h in hashes]}))
    return path


def test_external_trials_are_a_union_and_never_shrink(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    assert external_hashes(runs) == frozenset()
    assert merge_external(ledger(tmp_path / "a.json", H[:3]), runs) == (3, 3)
    assert merge_external(ledger(tmp_path / "b.json", H[2:4]), runs) == (1, 4)
    local = [SimpleNamespace(strategy_hash=h) for h in (H[0], H[5])]
    assert count_raw(local, external_hashes(runs)) == 5


@pytest.mark.parametrize("hashes", [["xyz"], [H[0], H[0]]])
def test_malformed_ledger_raises(tmp_path, hashes):
    with pytest.raises(ValueError):
        read_external(ledger(tmp_path / "bad.json", hashes))


@pytest.fixture
def world(tmp_path, settings, monkeypatch):
    root = settings.project_root
    monkeypatch.setattr(B, "code_git_sha", lambda _r: SimpleNamespace(sha="abc", dirty=False))
    monkeypatch.setattr(B, "rule_hash", lambda p: H[int(p.stem[1])])
    rules = tmp_path / "rules"
    rules.mkdir()
    items = []
    for i in range(3):
        (rules / f"r{i}.trdl").write_text("x")
        items.append(B.Item(rules / f"r{i}.trdl", H[i]))
    RunLog.from_settings(settings)
    return SimpleNamespace(settings=settings, items=tuple(items), root=root)


def screener(world, codes, leak=()):
    calls = []

    def execute(cmd, **_):
        i = len(calls)
        calls.append(cmd)
        stem = cmd[cmd.index("screen") + 1].rsplit("/", 1)[-1][:2]
        d = world.settings.data_dir / "evals" / f"sc-{i}"
        d.mkdir(parents=True)
        rec = dict(strategy_hash=H[int(stem[1])], display_name=stem, one_line="FAIL: S2",
                   screen_id=d.name, evidence=dict(n_trades=9, sharpe=0.1),
                   leak_protocol=stem in leak)  # fmt: skip
        (d / "screen.json").write_text(json.dumps(rec))
        return SimpleNamespace(returncode=codes[i])

    return execute, calls


def test_failures_continue_and_table_is_written(world):
    execute, calls = screener(world, [5, 0, 5])
    table = B.run_batch(B.Batch("b", world.items), world.settings, execute=execute)
    assert len(calls) == 3 and table.read_text().count("FAIL: S2") == 3


def test_stops_on_error_and_on_leak(world):
    execute, calls = screener(world, [5, 1, 5])
    with pytest.raises(B.BatchError, match="exit 1"):
        B.run_batch(B.Batch("b", world.items), world.settings, execute=execute)
    assert len(calls) == 2


def test_stops_on_leak(world):
    execute, calls = screener(world, [0, 5, 5], leak=("r0",))
    with pytest.raises(B.BatchError, match="leak"):
        B.run_batch(B.Batch("b", world.items), world.settings, execute=execute)
    assert len(calls) == 1


def test_preflight_refuses_before_spending(world, monkeypatch):
    log = RunLog.from_settings(world.settings)
    with pytest.raises(B.BatchError, match="cap"):
        B.preflight(B.Batch("b", world.items, cap=2), world.settings, log)
    with pytest.raises(B.BatchError, match="registered"):
        B.preflight(B.Batch("b", (B.Item(world.items[0].path, H[5]),)), world.settings, log)
    log.path.parent.mkdir(parents=True, exist_ok=True)
    ledger(log.path.parent / "external_trials.json", H[:1])
    assert B.preflight(B.Batch("b", world.items), world.settings, log) == list(world.items[1:])
    monkeypatch.setattr(B, "code_git_sha", lambda _r: SimpleNamespace(sha="abc", dirty=True))
    with pytest.raises(B.BatchError, match="uncommitted"):
        B.preflight(B.Batch("b", world.items), world.settings, log)


def test_cap_cannot_be_raised(tmp_path):
    (tmp_path / "r.trdl").write_text("x")
    f = tmp_path / "b.toml"
    f.write_text(f'name="b"\ncap=201\n[[rule]]\nfile="r.trdl"\nstrategy_hash="{H[0]}"\n')
    with pytest.raises(B.BatchError, match="cap"):
        B.Batch.load(f, tmp_path)


def test_real_hash_matches_registration():
    from trdl.config import find_project_root

    root = find_project_root()
    reg = read_external(root / "reports/strategy_search/external_trials.json")
    names = {e["name"]: h for h, e in reg.items()}
    assert len(names) == 24
    assert B.rule_hash(root / "rules/search4/A01.trdl") == names["a01_failed_gap"]
    assert B.rule_hash(root / "rules/intraday/I01.toml") == names["i01_opening_breakout"]
