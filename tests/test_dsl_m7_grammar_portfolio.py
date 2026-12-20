"""Portfolio overlay keys (G1 sector cap, G3 hedge, G5 vol target, G6 execution).

Parser, checker and canonical form only; hash stability for written defaults (M7 §1.1).
"""

from __future__ import annotations

import pytest

from trdl.dsl import ast as A
from trdl.dsl.canonical import canonical_body, canonical_full, desugar, fmt, rule_body_hash
from trdl.dsl.check import check_source
from trdl.dsl.compile import CompileError, compile_rule
from trdl.dsl.errors import render
from trdl.dsl.parser import parse, parse_partial

BASE = """\
name: overlay
universe:
  where: close > 5
{universe}entry:
  when: close > sma(200)
  rank: return(126) desc top 20
exit:
  {exit}
size: equal weight
portfolio:
  max_positions: 20
  rebalance: monthly
{extra}"""


def rule(extra: str = "", *, exit: str = "max_hold: 60d", universe: str = "") -> str:
    return BASE.format(extra=extra, exit=exit, universe=universe)


def codes(src: str) -> list[str]:
    return [d.code for d in check_source(src).errors]


def warn_codes(src: str) -> list[str]:
    return [d.code for d in check_source(src).warnings if d.code != "W104"]


def body_hash(src: str) -> str:
    return rule_body_hash(parse(src), src)


# ----------------------------------------------------------------------------- parse / AST


def test_parse_all_keys() -> None:
    r = parse(
        rule(
            "  max_per_sector: 3\n  sector_key: sic3\n  hedge: SPY\n  hedge_ratio: beta(126)\n"
            "  hedge_band: 5%\n  vol_target: 12% using 42\n  execution: next_close\n"
            "  exit_execution: next_open\n",
            universe="  sic_hindsight: yes\n",
        )
    )
    p = r.portfolio
    assert p is not None
    assert p.max_per_sector == A.Number(3.0)
    assert p.sector_key == "sic3"
    assert p.hedge == "SPY"
    assert p.hedge_ratio == A.Call("beta", (A.Number(126.0),))
    assert p.hedge_band == A.Number(0.05, "fraction")
    assert p.vol_target == A.Number(0.12, "fraction")
    assert p.vol_target_window == A.Number(42.0)
    assert (p.execution, p.exit_execution) == ("next_close", "next_open")
    assert r.universe is not None and r.universe.sic_hindsight is True


def test_parse_vol_target_without_window_and_constant_ratio() -> None:
    p = parse(rule("  vol_target: 10%\n  hedge: QQQ\n  hedge_ratio: 0.8\n")).portfolio
    assert p is not None
    assert p.vol_target == A.Number(0.1, "fraction") and p.vol_target_window is None
    assert p.hedge_ratio == A.Number(0.8)


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("portfolio:\n  execution: next_week\n", "E309"),
        ("portfolio:\n  exit_execution: open\n", "E309"),
        ("portfolio:\n  sector_key: sic4\n", "E309"),
        ("portfolio:\n  hedge: SPY, QQQ\n", "E309"),
        ("portfolio:\n  vol_target: 12% using\n", "E204"),
        ("portfolio:\n  vol_target: 12% 63\n", "E204"),
        ("universe:\n  sic_hindsight: maybe\n", "E309"),
    ],
)
def test_parse_errors(text: str, code: str) -> None:
    src = "name: t\nentry: close > 1\nexit: held >= 5d\nsize: equal weight\n" + text
    assert code in [d.code for d in parse_partial(src).diagnostics]


def test_max_per_sector_is_no_longer_reserved() -> None:
    src = "name: t\nentry: close > 1\nexit: held >= 5d\nsize: equal weight\n"
    src += "portfolio:\n  max_per_sector: 2\n"
    assert parse_partial(src).diagnostics == []
    assert check_source(src).errors == []


@pytest.mark.parametrize(
    "name", ["hedge", "execution", "vol_target", "sector_key", "max_per_sector", "next_close"]
)
def test_new_words_are_contextual(name: str) -> None:
    src = f"name: t\nparams:\n  {name} = 5\nentry: close > {name}\nexit: held >= 5d\n"
    src += "size: equal weight\n"
    assert check_source(src).errors == []


# ----------------------------------------------------------------------------- canonical form


def test_canonical_text() -> None:
    src = rule(
        "  execution: next_close\n  vol_target: 0.12 using 42\n  hedge_band: 0.05\n"
        "  hedge_ratio: 1\n  hedge: spy\n  sector_key: sic\n  max_per_sector: 2\n",
        universe="  sic_hindsight: yes\n",
    )
    out = canonical_body(parse(src), src)
    assert "  include_uncertain: no\n  sic_hindsight: yes\n  where: close > 5\n" in out
    assert out.endswith(
        "  benchmark: SPY\n  max_per_sector: 2\n  sector_key: sic\n  hedge: spy\n"
        "  hedge_ratio: 1\n  hedge_band: 5%\n  vol_target: 12% using 42\n"
        "  execution: next_close\n"
    )


def test_hedge_ratio_and_band_printed_only_with_hedge() -> None:
    out = fmt(rule("  hedge: SPY\n  hedge_ratio: beta(252)\n  hedge_band: 2%\n"))
    assert out.endswith("  benchmark: SPY\n  hedge: SPY\n")


SETS = [
    rule(),
    rule("  max_per_sector: 2\n  sector_key: sic3\n"),
    rule("  hedge: SPY\n  hedge_ratio: beta(63)\n  hedge_band: 1%\n"),
    rule("  hedge: IWM\n  hedge_ratio: 1.5\n"),
    rule("  vol_target: 15%\n  reweight: yes\n"),
    rule("  vol_target: 10% using 126\n  reweight: yes\n"),
    rule("  execution: next_close\n"),
    rule("  execution: next_close\n  exit_execution: next_open\n", exit="max_hold: 0d"),
    rule("  exit_execution: next_close\n"),
    rule(universe="  sic_hindsight: yes\n"),
]


@pytest.mark.parametrize("src", SETS)
def test_round_trip(src: str) -> None:
    r = parse(src)
    report = check_source(src)
    assert report.ok, render(src, None, report.errors)
    text = canonical_full(r, src)
    assert A.ast_equal(parse(text), desugar(r))
    assert fmt(text) == text
    assert desugar(desugar(r)) == desugar(r)
    assert body_hash(text) == body_hash(src)


@pytest.mark.parametrize(
    ("base", "extra", "universe"),
    [
        (rule(), "  execution: next_open\n", ""),
        (rule(), "  exit_execution: next_open\n", ""),
        (rule(), "  execution: next_open\n  exit_execution: next_open\n", ""),
        (rule(), "", "  sic_hindsight: no\n"),
        (rule("  max_per_sector: 2\n"), "  max_per_sector: 2\n  sector_key: sic2\n", ""),
        (rule("  hedge: SPY\n"), "  hedge: SPY\n  hedge_band: 2%\n", ""),
        (rule("  hedge: SPY\n"), "  hedge: SPY\n  hedge_band: 0.02\n", ""),
        (rule("  hedge: SPY\n"), "  hedge: SPY\n  hedge_ratio: beta(252)\n", ""),
        (
            rule("  vol_target: 12%\n  reweight: yes\n"),
            "  vol_target: 12% using 63\n  reweight: yes\n",
            "",
        ),
        (
            rule("  execution: next_close\n"),
            "  execution: next_close\n  exit_execution: next_close\n",
            "",
        ),
    ],
)
def test_default_keys_hash_like_omitted(base: str, extra: str, universe: str) -> None:
    src = rule(extra, universe=universe)
    assert body_hash(src) == body_hash(base)
    assert canonical_full(parse(src), src) == canonical_full(parse(base), base)


def test_non_default_keys_change_hash() -> None:
    base = body_hash(rule())
    seen = {base}
    for src in SETS[1:]:
        h = body_hash(src)
        assert h not in seen
        seen.add(h)


def test_existing_rules_have_no_new_keys_in_canonical_form() -> None:
    out = fmt(rule())
    for key in ("hedge", "vol_target", "execution", "sector", "sic_hindsight"):
        assert key not in out


# ----------------------------------------------------------------------------- check


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        (rule("  max_per_sector: 0\n"), ["E309"]),
        (rule("  max_per_sector: 1.5\n"), ["E309"]),
        (rule("  max_per_sector: close\n"), ["E309"]),
        (rule("  sector_key: sic3\n"), ["E309"]),  # needs max_per_sector
        (rule("  hedge_ratio: 1\n"), ["E309"]),  # needs hedge
        (rule("  hedge_band: 1%\n"), ["E309"]),
        (rule("  hedge: SPY\n  hedge_ratio: beta(5)\n"), ["E303"]),
        (rule("  hedge: SPY\n  hedge_ratio: sma(20)\n"), ["E309"]),
        (rule("  hedge: SPY\n  hedge_ratio: beta(252, x=1)\n"), ["E309"]),
        (rule("  hedge: SPY\n  hedge_ratio: 0\n"), ["E309"]),
        (rule("  hedge: SPY\n  hedge_ratio: close\n"), ["E304"]),
        (rule("  hedge: SPY\n  hedge_ratio: return(5)\n"), ["E309"]),
        (rule("  hedge: SPY\n  hedge_band: 0%\n"), ["E309"]),
        (rule("  hedge: SPY\n  hedge_band: 100%\n"), ["E309"]),
        (rule("  hedge: SPY\n  hedge_band: 5d\n"), ["E304"]),
        (rule("  vol_target: 0%\n  reweight: yes\n"), ["E309"]),
        (rule("  vol_target: close\n  reweight: yes\n"), ["E304"]),
        (rule("  vol_target: 12% using 1\n  reweight: yes\n"), ["E309"]),
        (rule("  vol_target: volatility(20)\n  reweight: yes\n"), ["E309"]),
        (rule("  vol_target: 12%\n").replace("  rebalance: monthly\n", ""), ["E312"]),
        (
            rule("  vol_target: 12%\n").replace(
                "size: equal weight", "size: target_vol 20% using volatility(20)"
            ),
            ["E312"],
        ),
        (rule(exit="max_hold: 0d"), ["E309"]),
        (rule("  execution: next_close\n", exit="max_hold: 0d"), ["E309"]),
        (rule("  exit_execution: next_open\n", exit="max_hold: 0d"), ["E309"]),
    ],
)
def test_check_errors(src: str, expected: list[str]) -> None:
    assert codes(src) == expected, render(src, None, check_source(src).errors)


@pytest.mark.parametrize(
    "src",
    [
        *SETS,
        rule("  max_per_sector: k\n").replace(
            "name: overlay\n", "name: o\nparams:\n  k = 2 range 1..4 step 1\n"
        ),
        rule("  hedge: SPY\n  hedge_ratio: b\n").replace(
            "name: overlay\n", "name: o\nparams:\n  b = 1.0 range 0.5..1.5 step 0.5\n"
        ),
        rule("  vol_target: 12%\n"),  # W110 only
        rule("  hedge: SPY\n").replace("  rebalance: monthly\n", ""),  # signal mode is fine
        rule("  execution: next_close\n").replace("  rebalance: monthly\n", ""),
    ],
)
def test_check_ok(src: str) -> None:
    report = check_source(src)
    assert report.ok, render(src, None, report.errors)


def test_max_hold_zero_with_param_extremes() -> None:
    src = rule("  execution: next_close\n  exit_execution: next_open\n", exit="max_hold: h")
    src = src.replace("name: overlay\n", "name: o\nparams:\n  h = 0d range 0d..5d step 1d\n")
    assert codes(src) == []
    src = src.replace("execution: next_close\n  exit_", "")
    assert codes(src) == ["E309"]


def test_hedge_beta_window_sets_warmup() -> None:
    base = check_source(rule("  hedge: SPY\n  hedge_ratio: 1\n")).warmup_bars
    hedged = check_source(rule("  hedge: SPY\n  hedge_ratio: beta(400)\n")).warmup_bars
    assert hedged > base


def test_w110_vol_target_implies_reweight() -> None:
    assert warn_codes(rule("  vol_target: 12%\n")) == ["W110"]
    assert warn_codes(rule("  vol_target: 12%\n  reweight: yes\n")) == []


def test_w111_unadjusted_shares_times_price() -> None:
    src = rule().replace("where: close > 5", "where: close * shares_outstanding() > 1B")
    assert codes(src) == [] and warn_codes(src) == ["W111"]
    src = rule().replace("where: close > 5", "where: shares_outstanding() * sma(20) > 1B")
    assert warn_codes(src) == ["W111"]
    src = rule().replace("where: close > 5", "where: shares_outstanding() > 1M")
    assert warn_codes(src) == []
    src = rule().replace("where: close > 5", "where: volume * close > 1M")
    assert warn_codes(src) == []


# ----------------------------------------------------------------------------- rendering


def test_render_w110_golden() -> None:
    src = rule("  vol_target: 12%\n")
    out = render(src, "r.trdl", check_source(src).warnings)
    assert out == (
        "r.trdl:13:15: warning[W110]: vol_target re-weights continuing positions "
        "(implies reweight: yes)\n"
        "  13 |   vol_target: 12%\n"
        "     |               ^^^\n"
    )


def test_render_max_hold_zero_golden() -> None:
    src = rule(exit="max_hold: 0d")
    out = render(src, "r.trdl", check_source(src).errors)
    assert out == (
        "r.trdl:8:13: error[E309]: max_hold must be a constant whole number of sessions >= 1\n"
        "  8 |   max_hold: 0d\n"
        "    |             ^^\n"
        "  hint: max_hold: 0d needs execution: next_close and exit_execution: next_open\n"
    )


# ----------------------------------------------------------------------------- compile guard


@pytest.mark.parametrize("src", SETS[2:6])  # hedge, vol_target
def test_compile_refuses_until_engine_ticket(src: str) -> None:
    with pytest.raises(CompileError, match="vol-target|beta-hedge"):
        compile_rule(parse(src), check_source(src))


@pytest.mark.parametrize("src", [SETS[1], *SETS[6:]])  # sector cap, next_close
def test_compile_accepts_engine_supported_overlays(src: str) -> None:
    compile_rule(parse(src), check_source(src))
