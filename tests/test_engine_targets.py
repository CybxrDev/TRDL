"""Pure target-book maths (engine/targets.py)."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trdl.engine.targets import (
    SECTOR_LIMITED,
    leg_budgets,
    resize_orders,
    select_with_groups,
    target_fractions,
)

# ---------------------------------------------------------------- target_fractions


def test_equal_weights() -> None:
    f, un = target_fractions(["C", "A", "B", "D"], None, 1.0, 0.5)
    assert f == {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}
    assert list(f) == ["A", "B", "C", "D"]
    assert un == 0.0


def test_water_filling_cascades() -> None:
    f, un = target_fractions(["A", "B", "C"], {"A": 6.0, "B": 3.0, "C": 1.0}, 1.0, 0.4)
    # round 1 caps A; round 2: B = 0.6·3/4 = 0.45 > 0.4 → capped; C gets 0.2.
    assert f == {"A": 0.4, "B": 0.4, "C": pytest.approx(0.2)}
    assert un == pytest.approx(0.0)


def test_market_cap_weights_one_capped_excess_redistributed() -> None:
    f, un = target_fractions(["A", "B", "C"], {"A": 8.0, "B": 1.0, "C": 1.0}, 1.0, 0.5)
    assert f["A"] == 0.5
    assert f["B"] == pytest.approx(0.25)
    assert f["C"] == pytest.approx(0.25)
    assert un == pytest.approx(0.0)


def test_all_capped_leaves_unallocated_cash() -> None:
    f, un = target_fractions(["A", "B"], {"A": 1.0, "B": 3.0}, 1.0, 0.3)
    assert f == {"A": 0.3, "B": 0.3}
    assert un == pytest.approx(0.4)


def test_scale_and_budget() -> None:
    f, un = target_fractions(["A", "B"], None, 0.5, None, scale=1.5)
    assert f == {"A": 0.375, "B": 0.375}
    assert un == 0.0


def test_empty_set_all_unallocated() -> None:
    assert target_fractions([], None, 1.0, 0.1, scale=0.5) == ({}, 0.5)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_weights_must_be_positive_finite(bad: float) -> None:
    with pytest.raises(ValueError, match="weight"):
        target_fractions(["A", "B"], {"A": 1.0, "B": bad}, 1.0, None)


def test_missing_weight_rejected() -> None:
    with pytest.raises(ValueError, match="weight"):
        target_fractions(["A", "B"], {"A": 1.0}, 1.0, None)


def test_bad_budget_scale_cap_rejected() -> None:
    with pytest.raises(ValueError):
        target_fractions(["A"], None, -0.1, None)
    with pytest.raises(ValueError):
        target_fractions(["A"], None, 1.0, None, scale=math.nan)
    with pytest.raises(ValueError):
        target_fractions(["A"], None, 1.0, 0.0)


names = st.lists(
    st.text("ABCDEFGHIJ", min_size=1, max_size=3), min_size=0, max_size=12, unique=True
)


@settings(max_examples=200, deadline=None)
@given(
    data=st.data(),
    sids=names,
    budget=st.floats(0.0, 2.0),
    cap=st.one_of(st.none(), st.floats(0.01, 1.0)),
    scale=st.floats(0.0, 3.0),
)
def test_property_bounds_and_permutation(
    data: st.DataObject, sids: list[str], budget: float, cap: float | None, scale: float
) -> None:
    weights = {
        s: data.draw(st.floats(1e-6, 1e9, allow_nan=False, allow_infinity=False)) for s in sids
    }
    f, un = target_fractions(sids, weights, budget, cap, scale)
    total = budget * scale
    assert set(f) == set(sids)
    assert math.fsum(f.values()) <= total * (1 + 1e-12) + 1e-15
    assert math.fsum(f.values()) + un == pytest.approx(total, abs=1e-12)
    assert un >= 0.0
    if cap is not None:
        assert all(v <= cap for v in f.values())
    perm = data.draw(st.permutations(sids))
    f2, un2 = target_fractions(perm, dict(reversed(list(weights.items()))), budget, cap, scale)
    assert f2 == f and list(f2) == list(f) and un2 == un


# ---------------------------------------------------------------- select_with_groups


def test_select_no_cap_takes_top_slots() -> None:
    chosen, skipped = select_with_groups(["A", "B", "C", "D"], [], 2, {}, None)
    assert chosen == ["A", "B"] and skipped == []


def test_select_group_cap_skips_and_keeps_walking() -> None:
    groups = {"A": 60, "B": 60, "C": 60, "D": 73, "E": 73}
    chosen, skipped = select_with_groups(["A", "B", "C", "D", "E"], [], 3, groups, 2)
    assert chosen == ["A", "B", "D"]
    assert skipped == [("C", SECTOR_LIMITED)]


def test_select_holdings_fill_group_first() -> None:
    groups = {"H1": 60, "H2": 60, "A": 60, "B": 35, "C": 60}
    chosen, skipped = select_with_groups(["A", "B", "C"], ["H2", "H1"], 2, groups, 2)
    assert chosen == ["B"]
    assert skipped == [("A", SECTOR_LIMITED), ("C", SECTOR_LIMITED)]


def test_select_held_candidates_not_rechosen() -> None:
    chosen, skipped = select_with_groups(["H", "A", "A", "B"], ["H"], 5, {}, 1)
    assert chosen == ["A", "B"] and skipped == []


def test_select_null_group_is_singleton() -> None:
    groups = {"A": None, "B": None, "H": None}
    chosen, skipped = select_with_groups(["A", "B", "C"], ["H"], 3, groups, 1)
    assert chosen == ["A", "B", "C"] and skipped == []


def test_select_zero_slots_and_validation() -> None:
    assert select_with_groups(["A"], [], 0, {}, 1) == ([], [])
    with pytest.raises(ValueError):
        select_with_groups(["A"], [], -1, {}, None)
    with pytest.raises(ValueError):
        select_with_groups(["A"], [], 1, {}, 0)


# ---------------------------------------------------------------- leg_budgets


def test_leg_budgets_single_sided() -> None:
    assert leg_budgets("long", 1.0) == (1.0, 0.0)
    assert leg_budgets("short", 0.8) == (0.0, 0.8)
    assert leg_budgets("long", None) == (1.0, 0.0)
    with pytest.raises(ValueError, match="net_target"):
        leg_budgets("long", 1.0, 0.1)


@pytest.mark.parametrize(
    ("g", "n", "expected"),
    [
        (2.0, 0.0, (1.0, 1.0)),
        (2.0, 0.5, (1.25, 0.75)),
        (2.0, -0.5, (0.75, 1.25)),
        (None, 0.0, (1.0, 1.0)),
    ],
)
def test_leg_budgets_long_short(g: float | None, n: float, expected: tuple[float, float]) -> None:
    assert leg_budgets("long_short", g, n) == expected


def test_leg_budgets_rejects_bad_net_and_gross() -> None:
    with pytest.raises(ValueError):
        leg_budgets("long_short", 2.0, 2.0)
    with pytest.raises(ValueError):
        leg_budgets("long_short", 2.0, -2.5)
    with pytest.raises(ValueError):
        leg_budgets("long", 0.0)
    with pytest.raises(ValueError):
        leg_budgets("both", 1.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------- resize_orders


def test_resize_band_edge_exactly_at_band_resizes() -> None:
    # target 500, band 25 % → threshold 125
    assert resize_orders({"A": 0.5}, {"A": 375.0}, 1000.0, 0.25) == [("A", 125.0)]
    assert resize_orders({"A": 0.5}, {"A": 625.0}, 1000.0, 0.25) == [("A", -125.0)]
    assert resize_orders({"A": 0.5}, {"A": 376.0}, 1000.0, 0.25) == []


def test_resize_reductions_first_then_increases_by_sid() -> None:
    targets = {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25, "N": 0.25}
    values = {"A": 100.0, "B": 400.0, "C": 250.0, "D": 500.0, "X": 300.0}
    out = resize_orders(targets, values, 1000.0, 0.2)
    # C on target, N new (not a resize), X exiting (not a resize)
    assert out == [("B", -150.0), ("D", -250.0), ("A", 150.0)]


def test_resize_validation() -> None:
    with pytest.raises(ValueError):
        resize_orders({"A": 0.5}, {"A": 1.0}, 1000.0, 1.0)
    with pytest.raises(ValueError):
        resize_orders({"A": 0.5}, {"A": -1.0}, 1000.0, 0.2)
    with pytest.raises(ValueError):
        resize_orders({"A": 0.5}, {"A": 1.0}, math.nan, 0.2)
