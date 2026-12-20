"""`entry_short`, `direction: long_short`, `size: weight by`, re-weighting keys (G2, G4).

Parser, checker (E311/E312, dims, net_target) and canonical form; hash stability (M7 §1.1).
"""

from __future__ import annotations

import pytest

from trdl.dsl import ast as A
from trdl.dsl.canonical import canonical_body, canonical_full, desugar, fmt, rule_body_hash
from trdl.dsl.check import check_source
from trdl.dsl.compile import CompileError, compile_rule
from trdl.dsl.errors import render
from trdl.dsl.parser import parse, parse_partial

LS = """\
name: mom-ls
direction: long_short
entry:
  when: true
  rank: return(252) - return(21) desc top 5
entry_short:
  when: true
  rank: return(252) - return(21) asc top 5
exit:
  stop: 25%
size: equal weight
portfolio:
  max_positions: 5
  rebalance: monthly
{extra}"""

WEIGHT = """\
name: inv-vol
entry:
  when: close > sma(200)
  rank: return(126) desc top 20
exit:
  max_hold: 60d
size: weight by {expr}
portfolio:
  max_positions: 20
  rebalance: {rebalance}
{extra}"""


def ls(extra: str = "") -> str:
    return LS.format(extra=extra)


def wt(expr: str = "1 / volatility(63)", rebalance: str = "monthly", extra: str = "") -> str:
    return WEIGHT.format(expr=expr, rebalance=rebalance, extra=extra)


def codes(src: str) -> list[str]:
    return [d.code for d in check_source(src).errors]


def body_hash(src: str) -> str:
    return rule_body_hash(parse(src), src)


# ----------------------------------------------------------------------------- parse / AST


def test_parse_long_short() -> None:
    r = parse(ls("  max_short_positions: 3\n  hold_rank_short: 8\n  net_target: 10%\n"))
    assert r.direction == "long_short"
    assert r.entry_short is not None and r.entry_short.rank is not None
    assert r.entry_short.rank.order == "asc"
    assert r.entry_short.rank.top == A.Number(5.0)
    p = r.portfolio
    assert p is not None
    assert p.max_short_positions == A.Number(3.0)
    assert p.hold_rank_short == A.Number(8.0)
    assert p.net_target == A.Number(0.1, "fraction")


def test_parse_entry_short_bare_form() -> None:
    src = ls().replace(
        "entry_short:\n  when: true\n  rank: return(252) - return(21) asc top 5\n",
        "entry_short: close < sma(50)\n  rank by return(252) asc top 5\n",
    )
    r = parse(src)
    assert r.entry_short is not None and isinstance(r.entry_short.when, A.Compare)
    assert check_source(src).ok


def test_parse_weight_and_reweight() -> None:
    r = parse(wt(extra="  reweight: yes\n  reweight_band: 10%\n"))
    assert r.size.kind == "weight" and isinstance(r.size.amount, A.Binary)
    assert r.portfolio is not None
    assert r.portfolio.reweight is True
    assert r.portfolio.reweight_band == A.Number(0.1, "fraction")


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("size: weight 1 / volatility(63)\n", "E204"),  # 'by' required
        ("size: weight by\n", "E204"),
        ("size: weight by 1 extra\n", "E204"),
        ("portfolio:\n  reweight: maybe\n", "E309"),
        ("direction: both\n", "E309"),
    ],
)
def test_parse_errors(text: str, code: str) -> None:
    base = "name: t\nentry: close > 1\nexit: held >= 5d\n"
    src = base + (text if text.startswith(("portfolio", "direction")) else text)
    if not text.startswith("size"):
        src += "size: equal weight\n"
    assert code in [d.code for d in parse_partial(src).diagnostics]


@pytest.mark.parametrize(
    "name", ["ratio", "hedge", "reweight", "net_target", "max_short_positions", "long_short"]
)
def test_new_words_are_contextual(name: str) -> None:
    """New key names are not lexer keywords: a param/identifier with that name still parses."""
    src = f"name: t\nparams:\n  {name} = 5\nentry: close > {name}\nexit: held >= 5d\n"
    src += "size: equal weight\n"
    assert check_source(src).errors == []


def test_by_and_weight_keep_their_existing_meaning() -> None:
    """`by`/`weight` were keywords before M7 (`rank by`, `equal weight`); both still work."""
    src = "name: t\nentry: close > 1\n  rank by close desc top 3\nexit: held >= 5d\n"
    src += "size: equal weight\n"
    r = parse(src)
    assert r.size.kind == "equal" and r.entry.rank is not None


# ----------------------------------------------------------------------------- canonical form


def test_canonical_long_short_text() -> None:
    out = fmt(ls("  max_short_positions: 3\n  net_target: -10%\n"))
    assert out == (
        "name: mom-ls\n"
        "direction: long_short\n"
        "universe:\n  types: CS\n  include_uncertain: no\n  where: true\n"
        "entry:\n  when: true\n  rank: return(252) - return(21) desc top 5\n"
        "entry_short:\n  when: true\n  rank: return(252) - return(21) asc top 5\n"
        "exit:\n  stop: 25%\n"
        "size: equal weight\n"
        "portfolio:\n  max_positions: 5\n  max_position: 20%\n  rebalance: monthly\n"
        "  hold_rank: 5\n  max_gross: 200%\n  benchmark: SPY\n"
        "  max_short_positions: 3\n  net_target: -10%\n"
    )


def test_canonical_weight_reweight_text() -> None:
    out = canonical_body(parse(wt(extra="  reweight: yes\n  reweight_band: 0.1\n")))
    assert "size: weight by 1 / volatility(63)\n" in out
    assert out.endswith("  benchmark: SPY\n  reweight: yes\n  reweight_band: 10%\n")
    assert "max_gross: 100%" in out  # single-sided default unchanged


@pytest.mark.parametrize(
    "src",
    [
        ls(),
        ls("  max_short_positions: 3\n  hold_rank_short: 8\n  net_target: 10%\n"),
        ls("  max_gross: 150%\n  reweight: yes\n  reweight_band: 5%\n"),
        wt(),
        wt("close * volume", "weekly", "  reweight: yes\n"),
        wt(extra="  reweight: yes\n  reweight_band: 35%\n"),
    ],
)
def test_round_trip(src: str) -> None:
    rule = parse(src)
    assert check_source(src).ok, render(src, None, check_source(src).errors)
    text = canonical_full(rule, src)
    assert A.ast_equal(parse(text), desugar(rule))
    assert fmt(text) == text
    assert desugar(desugar(rule)) == desugar(rule)
    assert body_hash(text) == body_hash(src)


@pytest.mark.parametrize(
    ("base", "extra"),
    [
        (wt(), "  reweight: no\n"),
        (wt(), "  reweight_band: 20%\n"),
        (wt(), "  reweight_band: 0.2\n"),
        (wt(), "  reweight: no\n  reweight_band: 20%\n"),
        (ls(), "  max_short_positions: 5\n"),  # = max_positions
        (ls(), "  hold_rank_short: 5\n"),  # = short top
        (ls(), "  net_target: 0%\n"),
        (ls(), "  net_target: 0\n"),
        (ls(), "  max_gross: 200%\n"),  # long_short default
        (ls(), "  reweight: no\n  reweight_band: 20%\n  net_target: 0%\n"),
    ],
)
def test_default_keys_hash_like_omitted(base: str, extra: str) -> None:
    src = base + extra
    assert body_hash(src) == body_hash(base)
    assert canonical_full(parse(src), src) == canonical_full(parse(base), base)


def test_non_default_keys_change_hash() -> None:
    base = body_hash(wt())
    for extra in ("  reweight: yes\n", "  reweight_band: 10%\n"):
        assert body_hash(wt(extra=extra)) != base
    base = body_hash(ls())
    for extra in ("  max_short_positions: 4\n", "  hold_rank_short: 7\n", "  net_target: 5%\n"):
        assert body_hash(ls(extra)) != base


def test_max_short_positions_default_follows_max_positions() -> None:
    """Default max_positions is 10: `max_short_positions: 10` is dropped when unwritten."""
    base = ls().replace("  max_positions: 5\n", "")
    assert body_hash(base + "  max_short_positions: 10\n") == body_hash(base)


def test_single_sided_rules_unchanged() -> None:
    src = "name: t\nentry: close > 1\nexit: held >= 5d\nsize: equal weight\n"
    out = fmt(src)
    assert "direction: long\n" in out and "max_gross: 100%" in out
    assert "entry_short" not in out and "reweight" not in out


# ----------------------------------------------------------------------------- check


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        (ls().replace("direction: long_short", "direction: long"), ["E311"]),
        (ls().replace("direction: long_short\n", ""), ["E311"]),
        (
            ls().replace(
                "entry_short:\n  when: true\n  rank: return(252) - return(21) asc top 5\n", ""
            ),
            ["E311"],
        ),
        (wt(extra="  net_target: 10%\n"), ["E311"]),
        (wt(extra="  max_short_positions: 3\n"), ["E311"]),
        (wt(extra="  hold_rank_short: 3\n"), ["E311"]),
        (wt(rebalance="daily"), ["E312"]),
        (wt().replace("  rebalance: monthly\n", "  max_gross: 100%\n"), ["E312"]),
        (
            wt(rebalance="daily").replace(
                "size: weight by 1 / volatility(63)", "size: equal weight"
            )
            + "  reweight: yes\n",
            ["E312"],
        ),
        (
            ls("  reweight: yes\n")
            .replace("size: equal weight", "size: risk 1% of equity")
            .replace("stop: 25%", "stop: 5%"),
            ["E312"],
        ),
        (wt("close"), ["E304"]),  # price
        (wt("volume"), ["E304"]),  # shares
        (wt("close > 1"), ["E304"]),
        (ls("  net_target: 200%\n"), ["E309"]),  # |N| < max_gross (200 % default)
        (ls("  max_gross: 100%\n  net_target: -100%\n"), ["E309"]),
        (ls("  net_target: close\n"), ["E304"]),
        (ls("  net_target: return(5)\n"), ["E309"]),
        (ls("  max_short_positions: 0\n"), ["E309"]),
        (ls("  hold_rank_short: 2.5\n"), ["E309"]),
        (wt(extra="  reweight_band: 100%\n"), ["E309"]),
        (wt(extra="  reweight_band: 0%\n"), ["E309"]),
        (ls().replace("asc top 5", "asc"), ["E205"]),  # rebalance needs a short top N
        (
            ls().replace("  rank: return(252) - return(21) asc top 5\n", ""),
            ["E205"],
        ),
    ],
)
def test_check_errors(src: str, expected: list[str]) -> None:
    assert codes(src) == expected


@pytest.mark.parametrize(
    "src",
    [
        ls(),
        ls().replace("  rebalance: monthly\n", ""),  # signal mode: short top optional
        ls("  net_target: -50%\n  max_gross: 150%\n"),
        ls("  reweight: yes\n"),
        wt(),
        wt("close * volume", "weekly"),  # dollars
        wt("2"),
        wt(extra="  reweight: yes\n  reweight_band: 50%\n"),
        wt().replace("size: weight by 1 / volatility(63)", "size: 5% of equity")
        + "  reweight: yes\n",
    ],
)
def test_check_ok(src: str) -> None:
    report = check_source(src)
    assert report.ok, render(src, None, report.errors)


def test_signal_mode_long_short_without_short_top_is_ok() -> None:
    src = ls().replace("  rebalance: monthly\n", "").replace("asc top 5", "asc")
    assert codes(src) == []


def test_weight_expression_sets_warmup() -> None:
    short = check_source(wt("1 / volatility(63)")).warmup_bars
    long_ = check_source(wt("1 / volatility(300)")).warmup_bars
    assert long_ > short


def test_entry_short_is_checked() -> None:
    src = ls().replace("entry_short:\n  when: true", "entry_short:\n  when: foo > 1")
    assert codes(src) == ["E301"]
    src = ls().replace("entry_short:\n  when: true", "entry_short:\n  when: close")
    assert codes(src) == ["E308"]


def test_net_target_param_range_checked_at_extremes() -> None:
    src = ls("  net_target: nt\n").replace(
        "direction: long_short\n",
        "direction: long_short\nparams:\n  nt = 0% range -250%..0% step 50%\n",
    )
    assert codes(src) == ["E309"]


# ----------------------------------------------------------------------------- rendering


def test_render_e311_golden() -> None:
    src = ls().replace("direction: long_short", "direction: long")
    out = render(src, "r.trdl", check_source(src).errors)
    assert out == (
        "r.trdl:6:1: error[E311]: entry_short needs direction: long_short\n"
        "  6 | entry_short:\n"
        "    | ^^^^^^^^^^^^\n"
    )


def test_render_e312_golden() -> None:
    src = wt(rebalance="daily")
    out = render(src, "r.trdl", check_source(src).errors)
    assert out == (
        "r.trdl:7:1: error[E312]: size: weight by needs rebalance: weekly or monthly "
        "(weights are normalised over the full target set)\n"
        "  7 | size: weight by 1 / volatility(63)\n"
        "    | ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n"
    )


def test_render_e311_missing_entry_short_has_hint() -> None:
    src = ls().replace(
        "entry_short:\n  when: true\n  rank: return(252) - return(21) asc top 5\n", ""
    )
    out = render(src, "r.trdl", check_source(src).errors)
    assert out.startswith("r.trdl:3:1: error[E311]: direction: long_short needs an entry_short")
    assert "hint: add 'entry_short:'" in out


# ----------------------------------------------------------------------------- compile guard


def test_compile_refuses_long_short_until_m7_18() -> None:
    src = ls()
    with pytest.raises(CompileError, match="long-short"):
        compile_rule(parse(src), check_source(src))


@pytest.mark.parametrize(
    "src",
    [
        wt(),
        wt().replace("size: weight by 1 / volatility(63)", "size: equal weight")
        + "  reweight: yes\n",
    ],
)
def test_compile_accepts_weights_and_reweight(src: str) -> None:
    compile_rule(parse(src), check_source(src))
