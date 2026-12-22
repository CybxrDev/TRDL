"""Function registry + semantic check (T-CHK-1..4, §12 examples, §7 phases)."""

from __future__ import annotations

import math

import pytest
from test_dsl_parser import EXAMPLES, SHORT

from trdl.dsl import ast as A
from trdl.dsl import functions as F
from trdl.dsl.check import check, check_source, warmup_sessions
from trdl.dsl.errors import render
from trdl.dsl.indicators.smoothing import ew_window
from trdl.dsl.parser import parse

BASE = "name: r\n{params}entry: {entry}\nexit: {exit}\nsize: 10% of equity\n{extra}"


def rule(
    entry: str = "close > 5", exit: str = "held >= 5d", params: str = "", extra: str = ""
) -> str:
    p = f"params:\n{params}\n" if params else ""
    return BASE.format(params=p, entry=entry, exit=exit, extra=extra)


def codes(src: str, **kw) -> list[str]:
    """All diagnostic codes except W102 (the `rule()` helper has no rank clause)."""
    report = check_source(src, **kw)
    return [d.code for d in report.diagnostics if d.code != "W102"]


def errors(src: str, **kw) -> list[str]:
    return [d.code for d in check_source(src, **kw).errors]


# ---------------------------------------------------------------------------- registry


def test_registry_all_lookback_only_and_documented_names() -> None:
    assert all(f.lookback_only for f in F.FUNCTIONS.values())
    spec_names = {
        "open", "high", "low", "close", "price", "volume", "dollar_volume", "sma", "ema",
        "stdev", "highest", "lowest", "return", "log_return", "volatility", "zscore", "rsi",
        "atr", "avg_dollar_volume", "median_dollar_volume", "avg_volume", "gap", "range_pct",
        "count", "any", "all", "crosses_above", "crosses_below", "days_since", "beta", "abs",
        "min", "max", "log", "sqrt", "sign", "if_else", "percentile", "rank", "xs_zscore",
        "xs_mean", "xs_median", "universe_count", "of", "market_return", "rel_return",
        "day_of_week", "month", "day_of_month", "session_of_month", "days_to_month_end",
        "filed", "insider_buy", "insider_sell", "gain", "held", "entry_price", "peak_close",
        "trough_close",
        "insider_value", "insider_count", "days_since_filed",  # event-function
        "fundamental", "balance", "shares_outstanding",  # XBRL
        "month_return",  # month_return
        "coalesce",  # grouped cross-section
        "sic", "sic2", "sic3",  # SIC
        "eps",  # fundamentals
        "winsorize",  # L4
        "short_interest", "days_to_cover",  # D-097
    }  # fmt: skip
    assert set(F.FUNCTIONS) == spec_names
    assert "vwap" in F.RESERVED
    for f in F.FUNCTIONS.values():
        if f.category not in ("state", "market", "event"):
            assert f.impl is not None, f.name
    assert F.FUNCTIONS["sma"].signature() == "sma([x=close], n)"
    assert F.FUNCTIONS["days_since"].signature() == "days_since(cond, max=252)"
    assert F.ALIASES == {"price": "close"}


def test_registry_rejects_non_lookback_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = F.FunctionSpec(name="peek", category="series", result=F.NUMBER, lookback_only=False)
    monkeypatch.setitem(F.FUNCTIONS, "peek", bad)
    with pytest.raises(RuntimeError, match="lookback-only"):
        F._validate_registry()


# ---------------------------------------------------------------------------- examples (§12)


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_examples_check_clean_except_expected_warnings(name: str) -> None:
    report = check_source(EXAMPLES[name])
    expected = ["W102", "W104"] if name == "event" else []
    assert [d.code for d in report.diagnostics] == expected, render(
        EXAMPLES[name], name, report.diagnostics
    )
    assert report.ok


def test_short_example_checks_clean() -> None:
    assert [d.code for d in check_source(SHORT).diagnostics] == ["W102"]


def test_example_warmups() -> None:
    assert check_source(EXAMPLES["sma_dip"]).warmup_bars == 19
    m = check_source(EXAMPLES["momentum"])
    assert m.warmup_bars == 315  # return(lookback) at grid max, > sma(200)'s 199
    assert m.warmup_sessions() == math.ceil(1.5 * 316)
    assert check_source(EXAMPLES["rsi2"]).warmup_bars == 199
    assert check_source(EXAMPLES["gap"]).warmup_bars == 20  # lowest(low, 20)[1]
    assert check_source(EXAMPLES["event"]).uses_events
    assert check_source(EXAMPLES["momentum"]).of_tickers == ("SPY",)


# ---------------------------------------------------------------------------- T-CHK-1 dims

ALLOWED = [
    "close > 5",  # bare literal adopts price
    "close + open > high",
    "close * 2 > high",
    "2 * close > high",
    "close / 2 > low",
    "close / open > 1.02",
    "close / open > 102%",
    "avg_dollar_volume(20) / dollar_volume > 1",
    "avg_volume(20) / volume > 1",
    "close * volume > 10M",  # price * shares = dollars
    "dollar_volume / close > 1k",  # dollars / price = shares
    "dollar_volume / volume > 5",  # dollars / shares = price
    "dollar_volume / close > volume",
    "avg_dollar_volume(20) > 10M",
    "return(20) > 5%",
    "gap < -2%",
    "rsi(2) < 10",
    "days_since(close > open) >= 3d",
    "days_since(close > open, max=10) < 3",
    "not (close > 5) or (volume > 1M and gap > 0)",
    "crosses_above(close, sma(50))",
    "crosses_below(sma(10), 20)",
    "if_else(gap > 0, close, open) > 5",
    "max(close, 5) > min(open, high)",
    "abs(gap) < 3% and sign(gap) == 1",
    "log(close / open) > 0 and sqrt(volatility(20)) < 1",
    "percentile(return(20)) > 0.9 and rank(volume) <= 10",
    "xs_zscore(gap) > 2 and xs_mean(close) > 5 and xs_median(dollar_volume) > 1M",
    "universe_count() > 100",
    'of("SPY", close > sma(200))',
    'of("SPY", close) > 400',
    "market_return(20) > 0 and rel_return(20) > 0 and beta(60) < 1.5",
    "day_of_week == 1 and month != 12 and day_of_month > 1",
    "session_of_month <= 3 and days_to_month_end > 2",
    "count(close > open, 10) >= 7 and any(gap > 2%, 5) and all(close > 1, 3)",
    "zscore(close, 20) < -2 and stdev(close, 20) > 0.5",
    "ema(20) > sma(close, 50) and highest(20) > lowest(low, 20)",
    "atr(14) / close < 5%",
    "close[1] < close and volume[2] < volume",
    "range_pct > 1% and log_return(5) < 0",
    "median_dollar_volume(20) > 1M",
    "insider_buy(within=5d, min_value=100k)",
    "insider_sell(5d)",
    "price > 5",
]

DISALLOWED = [
    ("close > 5%", "5% is a fraction"),
    ("close * close > 5", "price * price"),
    ("price > avg_dollar_volume(20)", "price > dollars"),
    ("close + volume > 5", "price + shares"),
    ("volume > 5%", "shares > number"),
    ("dollar_volume > 5%", "5% is a fraction"),
    ("5 / close > 1", "number / price"),
    ("days_since(close > open) > 5%", "sessions > number"),
    ("close > open and 5", "needs true/false"),
    ("not close", "needs true/false"),
    ('close > "x"', "price > string"),
    ("(close > 5) > 1", "bool > number"),
    ("close == true", "price == bool"),
    ("rsi(2) > close", "number > price"),
    ("max(close, volume) > 1", "same dimension"),
    ("if_else(close, 1, 2) > 1", "expected bool"),
    ("count(close, 5) > 1", "expected bool"),
    ("log(close) > 1", "expected number"),
    ("sma(close > 5, 3) > 1", "expected"),
    ("insider_buy(5d, min_value=5%)", "expected dollars"),
    ("close - 2% > 1", "is a fraction"),
]


@pytest.mark.parametrize("entry", ALLOWED)
def test_dimension_allowed(entry: str) -> None:
    report = check_source(rule(entry))
    assert report.ok, render(rule(entry), None, report.diagnostics)


@pytest.mark.parametrize(("entry", "fragment"), DISALLOWED)
def test_dimension_disallowed(entry: str, fragment: str) -> None:
    report = check_source(rule(entry))
    assert [d.code for d in report.errors] == ["E304"], render(rule(entry), None, report.errors)
    assert fragment in report.errors[0].message


def test_e304_fraction_message_and_span() -> None:
    src = rule("close > 5%")
    (d,) = check_source(src).errors
    assert d.message == (
        "dimension mismatch: 5% is a fraction; compare price with a $ amount or use a ratio"
    )
    assert (d.span.line, d.span.col) == (2, 8)


def test_condition_must_be_bool() -> None:
    (d,) = check_source(rule("close")).errors
    assert (d.code, d.message) == ("E308", "entry condition must be true/false, got price")
    assert errors(rule(extra="universe: avg_dollar_volume(20)\n")) == ["E308"]
    # sugar maps `gain > 6%` to target; the rest (`close`) becomes exit.when
    assert errors(rule(exit="gain > 6% or close")) == ["E308"]
    assert errors(rule(exit="held >= 5d or (gain > 1% and close)")) == ["E304"]  # `and` operand
    keyed = rule(exit="\n  when: sma(5)")
    assert errors(keyed) == ["E308"]


def test_section_dimension_rules() -> None:
    assert errors(rule(exit="\n  stop: 3 * atr(14)\n  target: 6%\n  trailing: 10%")) == []
    assert errors(rule(exit="\n  stop: 5d")) == ["E304"]
    assert errors(rule(exit="\n  stop: 150%")) == ["E309"]
    assert errors(rule(exit="\n  stop: 0")) == ["E309"]
    assert errors(rule(exit="\n  max_hold: 5")) == []
    assert errors(rule(exit="\n  max_hold: 5%")) == ["E304"]
    assert errors(rule(exit="\n  max_hold: 0d")) == ["E309"]
    assert errors(rule(entry="close > 5\n  rank by close > 5 asc")) == ["E304"]
    assert errors(rule(entry="close > 5\n  rank by gap asc top 2.5")) == ["E303"]
    src = rule().replace("size: 10% of equity", "size: target_vol 15% using volatility(60)")
    assert errors(src) == []
    assert errors(src.replace("volatility(60)", "atr(14)")) == ["E304"]
    assert errors(rule().replace("10% of equity", "150% of equity")) == ["E309"]
    assert errors(rule().replace("10% of equity", "risk 1% of equity")) == ["E309"]
    bad_pf = rule(extra="portfolio:\n  max_positions: 2.5\n  max_position: 2\n  max_gross: 0\n")
    assert errors(bad_pf) == ["E309", "E309", "E309"]


def test_rebalance_needs_rank_top() -> None:
    src = rule(extra="portfolio:\n  rebalance: weekly\n")
    assert errors(src) == ["E205"]
    ok = rule(entry="close > 5\n  rank by return(20) desc top 5", extra="portfolio:\n"
              "  rebalance: weekly\n")  # fmt: skip
    assert codes(ok) == []


def test_no_exit_rule_e307() -> None:
    r = parse(rule())
    empty = A.Rule(r.name, r.entry, A.Exit(), r.size)
    assert [d.code for d in check(empty).errors] == ["E307"]


# ---------------------------------------------------------------------------- names / signatures


def test_unknown_names_with_suggestions() -> None:
    src = "name: r\nentry: close < smaa(20) * 0.95\nexit: held >= 5d\nsize: 10% of equity\n"
    report = check_source(src)
    (d,) = report.errors
    assert (d.code, d.hint, d.span.line, d.span.col) == ("E301", "did you mean 'sma'?", 2, 16)
    assert render(src, "rules/x.trdl", report.errors) == (
        "rules/x.trdl:2:16: error[E301]: unknown function 'smaa'\n"
        "  2 | entry: close < smaa(20) * 0.95\n"
        "    |                ^^^^^^^^\n"
        "  hint: did you mean 'sma'?\n"
    )
    (d,) = check_source(rule("closee > 5")).errors
    assert (d.code, d.hint) == ("E301", "did you mean 'close'?")
    (d,) = check_source(rule(exit="loss > 3% and held > 2")).errors
    assert d.code == "E301" and "exit sugar" in (d.hint or "")
    assert errors(rule("vwap > 5")) == ["E305"]


@pytest.mark.parametrize(
    ("entry", "code"),
    [
        ("sma() > 1", "E302"),
        ("sma(close, 20, 3) > 1", "E302"),
        ("sma(close, n=20, k=1) > 1", "E302"),
        ("sma(close, 20, n=20) > 1", "E302"),
        ("sma > 1", "E302"),
        ("gap() > 1", "E302"),
        ("of(SPY, close) > 1", "E302"),  # the ticker must be a string literal
        ("of(close, close) > 1", "E302"),
        ('filed("8-K") and gap > 0', "E302"),
        ('filed("8-K", within=2d, items="2.02")', "E302"),
        ('filed("8-K", within=2d, items=[1])', "E302"),
        ("[1, 2] == 1", "E302"),
        ("sma(close, 20.5) > 1", "E303"),
        ("sma(close, 0) > 1", "E303"),
        ("sma(close, 20d) > 1", "E303"),
        ("stdev(close, 1) > 1", "E303"),
        ("beta(10) > 1", "E303"),
        ("sma(close, close) > 1", "E303"),
        ("days_since(gap > 0, max=0) > 1", "E303"),
        ('filed("8-K", within=0d)', "E303"),
        ('of("SPY", rank(close)) > 1', "E302"),
    ],
)
def test_signature_errors(entry: str, code: str) -> None:
    report = check_source(rule(entry))
    assert [d.code for d in report.errors] == [code], render(rule(entry), None, report.errors)


def test_e302_shows_signature() -> None:
    (d,) = check_source(rule("sma() > 1")).errors
    assert d.hint == "signature: sma([x=close], n)"


def test_window_params() -> None:
    p = "  n = 20 range 10..40 step 5\n  f = 0.5 range 0.1..0.9 step 0.1\n  z = 2 range 0..4 step 1"
    assert errors(rule("sma(close, n) > 1 and f > 0 and z > 0", params=p)) == []
    assert errors(rule("sma(close, f) > 1 and n > 0 and z > 0", params=p)) == ["E303"]
    # grid reaches 0 → invalid window for sma, fine for return (return(0) ≡ 0)
    assert errors(rule("sma(close, z) > 1 and n > 0 and f > 0", params=p)) == ["E303"]
    assert errors(rule("return(z) > 1 and n > 0 and f > 0", params=p)) == []
    one = "  w = 1.0"  # decimal point ⇒ float param, even though integral
    assert errors(rule("sma(close, w) > 1", params=one)) == ["E303"]


# ---------------------------------------------------------------------------- T-CHK-2 lookahead


@pytest.mark.parametrize(
    ("entry", "exit", "params", "code"),
    [
        ("close[-1] > 1", "held >= 5d", "", "E401"),
        ("close[0] > 1", "held >= 5d", "", "E401"),
        ("close[1.5] > 1", "held >= 5d", "", "E401"),
        ("close[2d] > 1", "held >= 5d", "", "E401"),
        ("close[x] > 1", "held >= 5d", "  x = 1.5 range 1..2 step 0.5", "E401"),
        ("close[x] > 1", "held >= 5d", "  x = 1 range 0..2 step 1", "E401"),
        ("close[close] > 1", "held >= 5d", "", "E401"),
        ("gain > 0", "held >= 5d", "", "E402"),
        ("sma(gain, 3) > 0", "held >= 5d", "", "E402"),
        ("close > 5", "\n  stop: entry_price * 2%", "", "E402"),
        ("close > 5", "\n  when: sma(gain, 3) > 0", "", "E403"),
        ("close > 5", "\n  when: gain[1] > 0", "", "E403"),
        ("close > 5", "\n  when: rank(gain) > 0", "", "E403"),
        ("close > 5", '\n  when: of("SPY", gain) > 0', "", "E403"),
        ("close > 5", "\n  when: days_since(gain > 0) > 2", "", "E403"),
    ],
)
def test_lookahead_static(entry: str, exit: str, params: str, code: str) -> None:
    src = rule(entry, exit, params)
    report = check_source(src)
    assert [d.code for d in report.errors] == [code], render(src, None, report.errors)


def test_state_allowed_in_exit_when() -> None:
    src = rule(exit="\n  when: held >= 3d and gain < 0 or close < peak_close * 0.9 or "
               "entry_price > trough_close or abs(gain) > 10%")  # fmt: skip
    assert codes(src) == []
    assert codes(rule(exit="gain > 6% or (held >= 3d and gain < 0)")) == []


def test_lag_param_ok() -> None:
    assert codes(rule("close[k] > 1", params="  k = 2 range 1..5 step 1")) == []


def test_unknown_ast_node_raises() -> None:
    r = parse(rule())

    class Weird:
        span = r.entry.when.span

    bad = A.Rule(r.name, A.Entry(Weird()), r.exit, r.size)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="outside the registry"):
        check(bad)


# ---------------------------------------------------------------------------- T-CHK-3 warmup


def _w(entry: str, params: str = "") -> int:
    report = check_source(rule(entry, params=params))
    assert report.ok, render(rule(entry, params=params), None, report.diagnostics)
    return report.warmup_bars


W2 = ew_window(2 / 21)  # ema(20)
WR14 = ew_window(1 / 14)  # rsi/atr(14)


@pytest.mark.parametrize(
    ("entry", "want"),
    [
        ("close > 5", 0),
        ("sma(20) > 1", 19),
        ("ema(20) > 1", W2 - 1),
        ("stdev(close, 20) > 1", 19),
        ("highest(20) > 1", 19),
        ("lowest(low, 20) > 1", 19),
        ("return(20) > 0", 20),
        ("log_return(20) > 0", 20),
        ("volatility(20) > 0", 20),
        ("zscore(close, 20) > 0", 19),
        ("rsi(14) > 0", WR14),
        ("atr(14) > 1", WR14),
        ("avg_dollar_volume(20) > 1", 19),
        ("median_dollar_volume(20) > 1", 19),
        ("avg_volume(20) > 1", 19),
        ("gap > 0", 1),
        ("range_pct > 0", 0),
        ("count(gap > 0, 10) > 1", 10),  # 9 + gap's 1
        ("any(close > 1, 10)", 9),
        ("all(close > 1, 10)", 9),
        ("crosses_above(close, sma(50))", 50),
        ("days_since(close > 1) > 1", 252),
        ("days_since(close > 1, max=20) > 1", 20),
        ("beta(60) > 1", 60),
        ("abs(gap) > 0 and max(close, 1) > 1 and if_else(gap > 0, 1, 2) > 1", 1),
        ("percentile(return(20)) > 0.5", 20),
        ('of("SPY", sma(200)) > 1', 199),
        ("market_return(63) > 0", 63),
        ("rel_return(21) > 0", 21),
        ("day_of_week == 1", 0),
        ("insider_buy(within=5d)", 4),
        ("close[3] > 1", 3),
        ("sma(rsi(14), 5)[2] > 1", WR14 + 4 + 2),
        ("sma(return(10), 5) > 0 and close[30] > 1", 30),
    ],
)
def test_warmup_inference(entry: str, want: int) -> None:
    assert _w(entry) == want


def test_warmup_uses_param_grid_max() -> None:
    p = "  n = 20 range 10..50 step 10"
    assert _w("sma(close, n) > 1", p) == 49
    assert _w("close[n] > 1", p) == 50
    report = check_source(rule("sma(close, n) > 1", params=p), overrides={"n": "10"})
    assert report.warmup_bars == 49 and report.params["n"].value == 10  # one warmup per grid
    off = check_source(rule("sma(close, n) > 1", params=p), overrides={"n": 70}, off_grid=True)
    assert (
        off.ok and off.warmup_bars == 69 and off.resolved_params() == {"n": 70, "_off_grid": True}
    )


def test_warmup_counts_all_sections() -> None:
    src = rule(exit="\n  stop: 2 * atr(14)\n  when: close < sma(300)",
               extra="universe: avg_dollar_volume(50) > 1M\n")  # fmt: skip
    assert check_source(src).warmup_bars == 299


def test_warmup_sessions_formula() -> None:
    assert warmup_sessions(0) == 29
    assert warmup_sessions(19) == 30
    assert warmup_sessions(199) == 300
    assert warmup_sessions(19, feature_max_span_sessions=60) == 59


# ---------------------------------------------------------------------------- T-CHK-4 params


def _p(decls: str, entry: str = "close > 5", **kw) -> list[str]:
    return codes(rule(entry, params=decls), **kw)


def test_params_grid_and_int_detection() -> None:
    report = check_source(
        rule("sma(close, n) * f > 1 and gap > g and held_ok", params=(
            "  n = 20 range 10..30 step 10\n  f = 0.95 range 0.9..1 step 0.05\n"
            "  g = -4% range -8%..-2% step 1%\n  big = 10M range 5M..20M step 5M\n"
            "  h = 5d range 3d..9d step 2d\n  e = 1e2")).replace("held_ok", "volume > big"),
    )  # fmt: skip
    ps = report.params
    assert ps["n"].grid == (10, 20, 30) and ps["n"].is_int and isinstance(ps["n"].value, int)
    assert ps["f"].grid == (0.9, 0.95, 1.0) and not ps["f"].is_int
    assert ps["g"].grid == (-0.08, -0.07, -0.06, -0.05, -0.04, -0.03, -0.02)
    assert not ps["g"].is_int and ps["g"].dim == F.FRAC
    assert ps["big"].is_int and ps["big"].grid == (5_000_000, 10_000_000, 15_000_000, 20_000_000)
    assert ps["h"].is_int and ps["h"].dim == F.SESSIONS and ps["h"].grid == (3, 5, 7, 9)
    assert not ps["e"].is_int  # exponent form is not an integer literal
    assert [d.code for d in report.diagnostics] == ["W101", "W101", "W103", "W102"]


def test_params_errors() -> None:
    assert _p("  x = 0.95 range 0.90..0.98 step 0.03", "close > x") == ["E502"]
    assert _p("  x = 5 range 6..9 step 1", "close > x") == ["E501"]
    assert _p("  x = 5 range 1..9 step 0", "close > x") == ["E503"]
    assert _p("  x = 5% range 1..9 step 1", "close > 1 and gap > x") == ["E504"]
    assert _p("  x = 5d range 1d..9d step 1", "close > 1") == ["E504", "W101"]
    assert _p("  x = 5\n  x = 6", "close > x") == ["W103", "E505"]
    assert errors(rule("close > 1", params="  close = 5")) == ["E505"]
    # grid end within 1e-9·step is included
    assert _p("  x = 0.3 range 0.1..0.3 step 0.1", "gap > x") == []


def test_params_warnings() -> None:
    assert _p("  x = 5 range 1..9 step 1") == ["W101"]
    assert _p("  lev = 1.0", "close > lev") == ["W103"]
    assert _p("  x = 5", "close > x") == ["W103"]


def test_overrides() -> None:
    decl = "  n = 20 range 10..30 step 5\n  tp = 6% range 4%..10% step 1%"
    entry = "sma(close, n) > 1 and gap > tp"
    ok = check_source(rule(entry, params=decl), overrides={"n": "25", "tp": "7%"})
    assert ok.ok and ok.resolved_params() == {"n": 25, "tp": 0.07}
    assert ok.params["tp"].value == 0.07 and not ok.off_grid
    assert check_source(rule(entry, params=decl), overrides={"tp": 0.08}).ok
    assert errors(rule(entry, params=decl), overrides={"n": "22"}) == ["E502"]
    assert errors(rule(entry, params=decl), overrides={"n": "22"}, off_grid=True) == []
    assert errors(rule(entry, params=decl), overrides={"n": "22.5"}, off_grid=True) == ["E505"]
    assert errors(rule(entry, params=decl), overrides={"tp": "7d"}) == ["E504"]
    assert errors(rule(entry, params=decl), overrides={"nn": "20"}) == ["E505"]
    assert errors(rule(entry, params=decl), overrides={"n": "abc"}) == ["E505"]
    (d,) = check_source(rule(entry, params=decl), overrides={"nn": 20}).errors
    assert d.hint == "did you mean 'n'?"


def test_constant_ranges_checked_over_param_grid() -> None:
    decl = "  sl = 3% range 2%..120% step 1%"
    assert errors(rule(exit="\n  stop: sl", params=decl)) == ["E309"]
    decl = "  h = 5d range 1d..9d step 1d"
    assert errors(rule(exit="held > h", params=decl)) == []  # sugar → max_hold: h + 1
    assert errors(rule(exit="held >= h - 1d", params=decl)) == ["E309"]  # grid min → 0


# ---------------------------------------------------------------------------- warnings / misc


def test_w102_w104_w105() -> None:
    assert [d.code for d in check_source(rule()).diagnostics] == ["W102"]
    with_rank = rule("close > 5\n  rank by gap asc")
    assert codes(with_rank) == []
    src = rule('of("SPY", close > 1) and of("ZZZ", close > 1)\n  rank by gap asc')
    assert codes(src) == []
    assert codes(src, known_tickers={"SPY"}) == ["W105"]
    assert codes(rule("insider_buy(within=5d)\n  rank by gap asc")) == ["W104"]


def test_errors_collected_sorted_and_capped() -> None:
    entry = " and ".join(f"bad{i} > 1" for i in range(30))
    report = check_source(rule(entry))
    assert len(report.errors) == 20
    cols = [d.span.col for d in report.errors]
    assert cols == sorted(cols)
    src = rule("smaa(20) > 1 and close > 5%", exit="\n  when: gain[1] > 0\n  stop: 5d")
    assert errors(src) == ["E301", "E304", "E403", "E304"]


def test_parse_errors_stop_semantic_phases() -> None:
    report = check_source("name: r\nentry: close >\nexit: held >= 5d\nsize: 10% of equity\n")
    assert report.errors and all(d.code.startswith("E2") for d in report.errors)
    assert report.params == {}


def test_report_raise_on_error() -> None:
    from trdl.dsl.errors import RuleErrors

    with pytest.raises(RuleErrors):
        check_source(rule("close > 5%")).raise_on_error()
    check_source(rule()).raise_on_error()
