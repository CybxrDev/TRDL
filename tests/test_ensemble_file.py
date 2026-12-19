"""`.trdl-ens` parse / canonical form / hashes / E601-E603 (spec M7 §7a.1, T-ENS)."""

from __future__ import annotations

from pathlib import Path

import pytest

from trdl.config import EngineConfig
from trdl.dsl.canonical import rule_body_hash
from trdl.dsl.ensemble import (
    canonical_ensemble,
    ensemble_hash,
    ensemble_strategy_hash,
    load_ensemble,
    parse_ensemble,
)
from trdl.dsl.errors import E204, E205, E206, E309, E601, E602, E603, RuleErrors
from trdl.dsl.parser import parse

RULE_A = """name: a
params:
  n = 20 range 10..30 step 5
  dip = 5% range 3%..7% step 1%
universe: price > 5
entry: close < sma(n) * (1 - dip)
exit: held >= 5d
size: 10% of equity
"""
RULE_B = """name: b
universe: price > 5
entry: close > open
exit: held >= 3d
size: 10% of equity
"""


def _h(text: str) -> str:
    return rule_body_hash(parse(text), text)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "rules").mkdir()
    (tmp_path / "rules" / "a.trdl").write_text(RULE_A)
    (tmp_path / "rules" / "b.trdl").write_text(RULE_B)
    return tmp_path


def ens(
    *,
    a_params: str = "n = 25, dip = 4%",
    weights: str = "equal",
    rebalance: str = "monthly",
    a_hash: str | None = None,
    order: str = "ab",
) -> str:
    lines = {
        "a": f'  a = "rules/a.trdl" hash "{a_hash or _h(RULE_A)}" params ({a_params})',
        "b": f'  b = "rules/b.trdl" hash "{_h(RULE_B)}" params ()',
    }
    body = "\n".join(lines[k] for k in order)
    return f"name: pair\nmembers:\n{body}\nweights: {weights}\nrebalance: {rebalance}\n"


def codes(fn, *a, **kw) -> list[str]:
    with pytest.raises(RuleErrors) as ei:
        fn(*a, **kw)
    return [d.code for d in ei.value.diagnostics]


# --------------------------------------------------------------------------- parse/canonical


def test_parse_and_canonical_form(root: Path) -> None:
    e = parse_ensemble(ens(weights="fixed (b = 40%, a = 60%)"))
    assert e.name == "pair" and [m.id for m in e.members] == ["a", "b"]
    assert e.members[0].params == (("dip", "4%"), ("n", "25"))
    assert e.weights.kind == "fixed" and e.weights.fixed == (("a", 0.6), ("b", 0.4))
    text = canonical_ensemble(e)
    assert text == (
        "name: pair\nmembers:\n"
        f'  a = "rules/a.trdl" hash "{_h(RULE_A)}" params (dip = 4%, n = 25)\n'
        f'  b = "rules/b.trdl" hash "{_h(RULE_B)}" params ()\n'
        "weights: fixed (a = 60%, b = 40%)\nrebalance: monthly\n"
    )
    assert canonical_ensemble(parse_ensemble(text)) == text  # idempotent


def test_canonical_is_order_independent() -> None:
    base = ens(a_params="n = 25, dip = 4%", weights="fixed (a = 60%, b = 40%)")
    other = ens(a_params="dip = 4.0%, n = 25.0", weights="fixed (b = 0.4, a = 0.6)", order="ba")
    other = other.replace("name: pair", "# comment\nname: pair") + "# trailing\n"
    assert ensemble_hash(parse_ensemble(base)) == ensemble_hash(parse_ensemble(other))


@pytest.mark.parametrize(
    "change",
    [
        {"a_params": "n = 30, dip = 4%"},
        {"weights": "fixed (a = 50%, b = 50%)"},
        {"weights": "inverse_vol using 63"},
        {"rebalance": "quarterly"},
    ],
)
def test_changed_weight_param_or_rebalance_gives_new_hash(change: dict) -> None:
    base = ensemble_hash(parse_ensemble(ens(weights="fixed (a = 60%, b = 40%)")))
    kw = {"weights": "fixed (a = 60%, b = 40%)", **change}
    assert ensemble_hash(parse_ensemble(ens(**kw))) != base


def test_inverse_vol_weights() -> None:
    e = parse_ensemble(ens(weights="inverse_vol using 63"))
    assert (e.weights.kind, e.weights.lookback) == ("inverse_vol", 63)
    assert "weights: inverse_vol using 63\n" in canonical_ensemble(e)
    assert E309 in codes(parse_ensemble, ens(weights="inverse_vol using 1"))
    assert E309 in codes(parse_ensemble, ens(weights="inverse_vol using 2.5"))


@pytest.mark.parametrize(
    "weights",
    [
        "fixed (a = 60%, b = 30%)",  # sums to 90 %
        "fixed (a = 100%)",  # b missing
        "fixed (a = 60%, c = 40%)",  # unknown member
        "fixed (a = 0%, b = 100%)",  # non-positive
        "optimal",
    ],
)
def test_bad_weights_e309(weights: str) -> None:
    assert E309 in codes(parse_ensemble, ens(weights=weights))


def test_fixed_weights_sum_tolerance() -> None:
    parse_ensemble(ens(weights="fixed (a = 0.3333333333, b = 0.6666666667)"))


@pytest.mark.parametrize(
    "kw",
    [
        {"a_params": "n = 20 range 10..30 step 5, dip = 4%"},
        {"a_params": "n = 10..30, dip = 4%"},
        {"a_params": "n = [10, 20], dip = 4%"},
        {"weights": "fixed (a = 50%..70%, b = 40%)"},
        {"weights": "inverse_vol using 21..63"},
    ],
)
def test_sweeps_are_e601(kw: dict) -> None:
    assert E601 in codes(parse_ensemble, ens(**kw))


def test_syntax_errors() -> None:
    assert E205 in codes(parse_ensemble, "name: x\nweights: equal\nrebalance: never\n")
    assert E206 in codes(parse_ensemble, ens() + "rebalance: never\n")
    dup = ens().replace("  b = ", "  a = ")
    assert E206 in codes(parse_ensemble, dup)
    assert E309 in codes(parse_ensemble, ens(rebalance="weekly"))
    assert E309 in codes(parse_ensemble, ens(a_hash="abc"))
    assert E204 in codes(parse_ensemble, ens().replace(" params ()", ""))


# --------------------------------------------------------------------------- loading


def test_load_and_strategy_hash(root: Path) -> None:
    loaded = load_ensemble(ens(), root=root)
    assert [lm.member.id for lm in loaded.members] == ["a", "b"]
    assert dict(loaded.members[0].strategy.params) == {"n": 25, "dip": 0.04}
    cfg = EngineConfig()
    h = ensemble_strategy_hash(loaded, cfg)
    assert h == ensemble_strategy_hash(load_ensemble(ens(order="ba"), root=root), cfg)
    assert h != ensemble_strategy_hash(load_ensemble(ens(a_params="n = 30, dip = 4%"), root=root),
                                       cfg)  # fmt: skip
    import dataclasses

    other_cfg = dataclasses.replace(cfg, initial_cash=cfg.initial_cash * 2)
    assert ensemble_strategy_hash(loaded, other_cfg) != h


def test_e602_member_hash_mismatch(root: Path) -> None:
    assert E602 in codes(load_ensemble, ens(a_hash="0" * 64), root=root)
    (root / "rules" / "a.trdl").write_text(RULE_A.replace("price > 5", "price > 6"))
    assert E602 in codes(load_ensemble, ens(), root=root)
    (root / "rules" / "a.trdl").unlink()
    assert E602 in codes(load_ensemble, ens(), root=root)


def test_e603_unknown_or_missing_param(root: Path) -> None:
    assert E603 in codes(load_ensemble, ens(a_params="n = 25"), root=root)
    assert E603 in codes(load_ensemble, ens(a_params="n = 25, dip = 4%, x = 1"), root=root)


@pytest.mark.parametrize("params", ["n = 23, dip = 4%", "n = 25, dip = 4.5%", "n = 25, dip = 4"])
def test_e601_off_grid_or_wrong_kind(root: Path, params: str) -> None:
    assert E601 in codes(load_ensemble, ens(a_params=params), root=root)
