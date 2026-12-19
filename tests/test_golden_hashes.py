"""T-HASH-M7 golden hashes (spec M7 §1.2/§11).

`tests/golden/rule_hashes.json` was captured on the pre-M7 tree by
`scripts/capture_golden_hashes.py`. Every later change must keep this file green: no
existing `rule_body_hash` or `strategy_hash` may move at the default engine config.
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
import types
from pathlib import Path

import pytest

from trdl import config
from trdl.config import EngineConfig
from trdl.dsl.strategy import load_rule
from trdl.strategies import REGISTRY, base, strategy_hash

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
DATA = json.loads((GOLDEN / "rule_hashes.json").read_text(encoding="utf-8"))
RULES: dict[str, dict[str, str]] = DATA["rules"]


def _files() -> list[str]:
    files = sorted((ROOT / "rules" / "examples").glob("*.trdl")) + sorted(GOLDEN.rglob("*.trdl"))
    return [p.relative_to(ROOT).as_posix() for p in files]


def test_capture_metadata() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", DATA["captured_at_sha"])
    search = [k for k in RULES if k.startswith("tests/golden/search/")]
    corpus = [k for k in RULES if k.startswith("tests/golden/corpus/")]
    assert len(search) == 18 and "tests/golden/search/H17.trdl" not in RULES
    assert len(corpus) >= 30


def test_every_rule_file_is_in_golden() -> None:
    assert sorted(RULES) == _files()


def test_search_hashes_match_preregistration() -> None:
    text = (ROOT / "specs" / "STRATEGY_SEARCH.md").read_text(encoding="utf-8")
    table = dict(re.findall(r"^\| (H\d\d) \| `([0-9a-f]{64})` \|$", text, flags=re.M))
    assert len(table) == 18
    for hid, want in sorted(table.items()):
        cs = load_rule(GOLDEN / "search" / f"{hid}.trdl")
        assert cs.rule_body_hash == want, hid


@pytest.mark.parametrize("rel", sorted(RULES))
def test_golden_rule_and_strategy_hashes(rel: str) -> None:
    cs = load_rule(ROOT / rel)
    want = RULES[rel]
    assert cs.rule_body_hash == want["rule_body_hash"]
    assert strategy_hash(cs, EngineConfig()) == want["strategy_hash"]  # type: ignore[arg-type]


def test_builtin_strategy_hashes() -> None:
    got = {n: strategy_hash(REGISTRY[n](), EngineConfig()) for n in sorted(REGISTRY)}
    assert got == DATA["builtin_strategies"]


def test_engine_cfg_for_hash_is_asdict_today() -> None:
    """At the default config the hashed dict is exactly the pre-M7 `asdict` (M7 fields drop)."""
    full = dataclasses.asdict(EngineConfig())
    pre = {k: v for k, v in full.items() if k in config.PRE_M7_FIELDS}
    assert base.engine_cfg_for_hash(EngineConfig()) == pre
    assert set(full) - set(pre) == config.M7_FIELDS


@dataclasses.dataclass(frozen=True)
class _FakeM7Config(EngineConfig):
    fake_m7_knob: float = 0.5
    fake_m7_tiers: tuple[str, ...] = dataclasses.field(default_factory=lambda: ("a",))


def test_hash_omit_if_default(monkeypatch: pytest.MonkeyPatch) -> None:
    rel = "rules/examples/sma_dip.trdl"
    cs = load_rule(ROOT / rel)
    omit = frozenset({"fake_m7_knob", "fake_m7_tiers"}) | config.HASH_OMIT_IF_DEFAULT
    monkeypatch.setattr(base, "HASH_OMIT_IF_DEFAULT", omit)
    # at its default the extra field is invisible: same dict, same golden hash
    assert base.engine_cfg_for_hash(_FakeM7Config()) == base.engine_cfg_for_hash(EngineConfig())
    assert strategy_hash(cs, _FakeM7Config()) == RULES[rel]["strategy_hash"]  # type: ignore[arg-type]
    # at another value it enters the hash
    for changed in (_FakeM7Config(fake_m7_knob=0.6), _FakeM7Config(fake_m7_tiers=("b",))):
        assert strategy_hash(cs, changed) != RULES[rel]["strategy_hash"]  # type: ignore[arg-type]
    # an unlisted extra field always enters the hash
    monkeypatch.setattr(base, "HASH_OMIT_IF_DEFAULT", config.HASH_OMIT_IF_DEFAULT)
    assert strategy_hash(cs, _FakeM7Config()) != RULES[rel]["strategy_hash"]  # type: ignore[arg-type]


def test_pre_m7_fields_change_hash() -> None:
    cs = load_rule(ROOT / "rules/examples/sma_dip.trdl")
    h0 = strategy_hash(cs, EngineConfig())  # type: ignore[arg-type]
    assert strategy_hash(cs, EngineConfig(max_participation=0.02)) != h0  # type: ignore[arg-type]


def test_registry_check_on_real_config() -> None:
    names = {f.name for f in dataclasses.fields(EngineConfig)}
    config.check_hash_omit(names, config.M7_FIELDS, config.HASH_OMIT_IF_DEFAULT)
    assert config.M7_FIELDS <= config.HASH_OMIT_IF_DEFAULT
    assert not (config.HASH_OMIT_IF_DEFAULT & config.PRE_M7_FIELDS)


def test_registry_check_raises() -> None:
    names = {f.name for f in dataclasses.fields(_FakeM7Config)}
    new = frozenset({"fake_m7_knob", "fake_m7_tiers"}) | config.M7_FIELDS
    config.check_hash_omit(names, new, new)  # consistent
    with pytest.raises(RuntimeError, match="not registered in M7_FIELDS"):
        config.check_hash_omit(names, config.M7_FIELDS, config.M7_FIELDS)
    with pytest.raises(RuntimeError, match="missing from HASH_OMIT_IF_DEFAULT"):
        config.check_hash_omit(names, new, new - {"fake_m7_tiers"})
    with pytest.raises(RuntimeError, match="pre-M7"):
        config.check_hash_omit(names, new, new | {"max_participation"})


def test_import_time_check_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unlisted M7 field raises at import: re-executing config's module-level check with a
    new field on `EngineConfig` must fail."""
    src = (ROOT / "src" / "trdl" / "config.py").read_text(encoding="utf-8")
    assert re.search(r"^check_hash_omit\(", src, flags=re.M)
    patched = src.replace(
        "    short_margin_max_ratio: float = 2.0",
        "    short_margin_max_ratio: float = 2.0\n    m7_unregistered_probe: float = 0.005",
    )
    assert patched != src
    mod = types.ModuleType("_trdl_config_patched")
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    with pytest.raises(RuntimeError, match="m7_unregistered_probe"):
        exec(compile(patched, "config_patched", "exec"), mod.__dict__)
