"""DSL event functions: registry/checker/compiler/canonical form (spec M4 §7, M2 §5/§7/§11).

Synthetic data only."""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from test_dsl_compile import ctx_for, make_chunk, rule

from trdl.dsl import functions as F
from trdl.dsl.canonical import canonical_body, fmt, rule_body_hash
from trdl.dsl.check import check_source
from trdl.dsl.compile import compile_source
from trdl.dsl.indicators.events import EventDataUnavailable, InMemoryEventProvider
from trdl.dsl.parser import parse
from trdl.edgar.filing_events import delayed_available_sessions

ET = ZoneInfo("America/New_York")


def full(entry: str) -> str:
    return f"name: x\nuniverse: price > 5\nentry: {entry}\nexit: held >= 5d\nsize: 10% of equity\n"


def codes(text: str, **kw) -> list[str]:
    return [d.code for d in check_source(text, **kw).diagnostics]


# canonical hashes of M2 signatures are unchanged (golden, computed before event-function)

GOLDEN = {
    'filed("8-K", within=2d, items=["2.02"]) and gap > 2%':
        "04f64d27b617968b01ded405c29970f8bae8e3a445f2a7bb8459fc9795e9893f",
    'filed("10-Q", 5d)': "9b175bcbc606b936197112a2c58bd97fbcceb979033bc5db41d9bcd950fd8ed0",
    "insider_buy(within=10d, min_value=100k)":
        "f9ab05812f48a0043ae88bfa09c544e1bd3f82f9d18ffd6d6a49aafe1b589755",
    "insider_sell(5d)": "8eea6ca0382d2b801322f6e9d707bd8fe22781e08218c06e650e24860fcf405d",
    "insider_buy(within=3)": "03cd408714a6069d6b7c0f6878960f3ccb82e2b489efea61931fbd58462d1553",
}  # fmt: skip
EVENT_8K_STUB = """# event_8k_stub.trdl
name: event_8k_stub
universe: price > 5 and avg_dollar_volume(20) > 10M
entry: filed("8-K", within=2d, items=["2.02"]) and gap > 2%
exit: gain > 8% or loss > 4% or held >= 5d
size: 10% of equity
"""


@pytest.mark.parametrize("entry", list(GOLDEN))
def test_m2_signature_hashes_unchanged(entry: str) -> None:
    t = full(entry)
    assert rule_body_hash(parse(t), t) == GOLDEN[entry]


def test_example_rule_hash_unchanged() -> None:
    h = rule_body_hash(parse(EVENT_8K_STUB), EVENT_8K_STUB)
    assert h == "8eb48b8149f2b178c2a261946b4c3c3b807bcb16542e3fcba237b651d41c2ee8"


def test_explicit_new_defaults_hash_like_omitted() -> None:
    a = full('filed("8-K", 2d, amended=false)')
    b = full('filed("8-K", 2d)')
    assert rule_body_hash(parse(a), a) == rule_body_hash(parse(b), b)
    c = full('insider_buy(5d, role="any", min_insiders=1, exclude_planned=false)')
    d = full("insider_buy(5d)")
    assert rule_body_hash(parse(c), c) == rule_body_hash(parse(d), d)
    e = full('insider_buy(5d, role="officer", min_insiders=2, exclude_planned=true)')
    body = canonical_body(parse(e), e)
    assert (
        'insider_buy(5d, min_value=0, role="officer", min_insiders=2, exclude_planned=true)' in body
    )
    assert rule_body_hash(parse(e), e) != rule_body_hash(parse(d), d)
    # round trip of the new functions through the canonical printer
    g = full('insider_value("buy", 10d) > 1M and insider_count("sell", within=5d, '
             'role="director") >= 2 and days_since_filed("8-K", items=["2.02"]) < 3d')  # fmt: skip
    once = fmt(g)
    assert fmt(once) == once
    assert 'insider_value("buy", 10d, role="any")' in once
    assert 'days_since_filed("8-K", items=["2.02"], max=252d)' in once


# ---- checker ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "code"),
    [
        ('insider_value("both", 5d) > 0', "E302"),
        ("insider_value(5d) > 0", "E302"),
        ('insider_buy(5d, role="ceo")', "E302"),
        ('insider_buy(5d, exclude_planned="yes")', "E302"),
        ('filed("8-K", 5d, amended=1)', "E302"),
        ("insider_buy(253d)", "E303"),
        ('filed("8-K", within=300d)', "E303"),
        ('days_since_filed("8-K", max=500) < 5d', "E303"),
        ("insider_buy(5d, min_insiders=0)", "E303"),
        ('insider_value("buy", 5d) > 5%', "E304"),
        ('insider_count("buy", 5d) > 1M and days_since_filed("8-K") > close', "E304"),
    ],
)
def test_checker_errors(entry: str, code: str) -> None:
    assert code in codes(full(entry))


def test_checker_ok_dims_and_warmup() -> None:
    ok = full('insider_value("buy", 10d) > 1M and insider_count("sell", 20d) >= 2 '
              'and days_since_filed("8-K", items=["2.02"], max=30) <= 2d '
              'and insider_buy(5d, role="ceo_cfo", min_insiders=2, exclude_planned=true) '
              'and filed("8-K", 1d, amended=true)')  # fmt: skip
    rep = check_source(ok)
    assert not rep.errors, rep.diagnostics
    assert rep.uses_events
    assert rep.warmup_bars >= 30  # days_since_filed max
    assert F.FUNCTIONS["insider_value"].result == F.DOLLARS
    assert F.FUNCTIONS["insider_count"].result == F.NUMBER
    assert F.FUNCTIONS["days_since_filed"].result == F.SESSIONS


def test_w104_only_without_edgar_data() -> None:
    t = full("insider_buy(5d)")
    assert "W104" in codes(t)
    assert "W104" not in codes(t, events_available=True)
    # types are still checked with data available
    assert "E302" in codes(full('insider_buy(5d, role="x")'), events_available=True)


# ---- compiler --------------------------------------------------------------------------------


def _events(sessions: list[dt.date]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "sid": ["S001", "S001", "S002", "S001"],
            "kind": ["insider_buy", "insider_buy", "insider_buy", "filed"],
            "available_session": [sessions[30], sessions[32], sessions[31], sessions[33]],
            "value": [400_000.0, 700_000.0, 2e6, None],
            "owners": [["o1"], ["o2"], ["o3"], None],
            "form": [None, None, None, "8-K"],
            "items": [None, None, None, ["2.02"]],
        },
        schema_overrides={
            "items": pl.List(pl.String),
            "owners": pl.List(pl.String),
            "form": pl.String,
        },  # fmt: skip
    )


def test_compile_numeric_event_nodes_through_values() -> None:
    chunk, sessions = make_chunk(n_sids=3, seed=21, holes=0.0)
    plan = compile_source(rule('insider_value("buy", 5d) > 1M and insider_count("buy", 5d) >= 2'))
    with pytest.raises(EventDataUnavailable):
        plan.prepare(chunk, ctx_for(sessions))
    prov = InMemoryEventProvider(_events(sessions), sessions)
    panel = plan.prepare(chunk, ctx_for(sessions, event_provider=prov))
    got = sorted(panel.filter("c").select("sid", "session").rows())
    # S001: 0.4M@30 + 0.7M@32 = 1.1M with 2 owners on sessions 32..34; S002 has one owner
    assert got == [("S001", sessions[i]) for i in (32, 33, 34)]
    ds = compile_source(rule('days_since_filed("8-K", items=["2.02"]) <= 1d'))
    p2 = ds.prepare(chunk, ctx_for(sessions, event_provider=prov))
    assert sorted(p2.filter("c").select("sid", "session").rows()) == [
        ("S001", sessions[33]), ("S001", sessions[34])
    ]  # fmt: skip


def test_plan_level_provider_used_when_ctx_has_none() -> None:
    chunk, sessions = make_chunk(n_sids=3, seed=21, holes=0.0)
    plan = compile_source(rule("insider_buy(1d, min_value=1M)"))
    plan.event_provider = InMemoryEventProvider(_events(sessions), sessions)
    panel = plan.prepare(chunk, ctx_for(sessions))
    assert panel.filter("c").select("sid", "session").rows() == [("S002", sessions[31])]


@pytest.mark.parametrize(("hh", "mm", "shift"), [(15, 44, 0), (15, 46, 1)])
def test_t_la_evt_acceptance_cutoff_moves_signal_one_session(hh: int, mm: int, shift: int) -> None:
    """Acceptance 15:44 ET is usable at that session's close (cutoff 15:45); 15:46 is not and
    moves the first signal (and hence the next-open fill, D-008) by exactly one session."""
    chunk, sessions = make_chunk(n_sids=2, seed=5, holes=0.0)
    day = sessions[40]
    acc = dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=ET)
    avail = delayed_available_sessions(
        pl.Series([acc]).dt.convert_time_zone("UTC"), pl.Series(["submissions"]),
        pl.Series([True]), pl.Series([day], dtype=pl.Date),
        pl.Series(sessions, dtype=pl.Date), 15,
    )  # fmt: skip
    events = pl.DataFrame({"sid": ["S001"], "kind": ["filed"], "available_session": avail,
                           "form": ["8-K"], "items": [["2.02"]]})  # fmt: skip
    plan = compile_source(rule('filed("8-K", within=1d, items=["2.02"])'))
    ctx = ctx_for(sessions, event_provider=InMemoryEventProvider(events, sessions))
    panel = plan.prepare(chunk, ctx)
    sig = panel.filter("c").select("sid", "session").rows()
    assert sig == [("S001", sessions[40 + shift])]
    # an event available after the last session never signals
    late = events.with_columns(
        pl.lit(sessions[-1] + dt.timedelta(days=3)).alias("available_session")
    )
    ctx2 = ctx_for(sessions, event_provider=InMemoryEventProvider(late, sessions))
    assert plan.prepare(chunk, ctx2).filter("c").height == 0
