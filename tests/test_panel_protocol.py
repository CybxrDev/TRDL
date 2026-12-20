"""PanelStrategy protocol v2, specs, validate_panel, hash score, M1 adapter."""

from __future__ import annotations

import dataclasses
import datetime as dt
import random

import polars as pl
import pytest

from trdl.config import EngineConfig
from trdl.dsl.indicators.events import NullEventProvider
from trdl.strategies.base import EXCLUSION_REASONS, strategy_hash
from trdl.strategies.panel import (
    PANEL_COLUMNS,
    ExitSpec,
    LegacyPanelAdapter,
    PanelContext,
    PanelStrategy,
    PortfolioSpec,
    SizingSpec,
    as_panel,
    hash_score,
    hash_scores,
    quiet_rows,
    validate_panel,
)
from trdl.strategies.sma_dip import SmaDip

SESSIONS = tuple(dt.date(2021, 1, 4) + dt.timedelta(days=i) for i in range(12))
FIRST = SESSIONS[3]
SIDS = [f"S{i:02d}" for i in range(14)]
CTX = PanelContext(SESSIONS, FIRST)


def synth_chunk(seed: int = 7) -> pl.DataFrame:
    """Random features + PIT attributes; some rows missing, null, NaN, odd types/identity."""
    rng = random.Random(seed)
    rows = []
    for d in SESSIONS:
        for sid in SIDS:
            if rng.random() < 0.1:
                continue  # no bar for this sid at d
            close = rng.choice([3.0, 8.0, 12.0, 40.0, None, float("nan")])
            sma = rng.choice([None, 0.0, 9.0, 10.0, 12.5, 50.0])
            rows.append(
                {
                    "sid": sid,
                    "session": d,
                    "close": close,
                    "close_tr": None if close is None else close * rng.choice([0.5, 1.0, 1.3]),
                    "sma20_tr": sma,
                    "adv20_usd": rng.choice([5e6, 20e6, 50e6, None]),
                    "ticker": f"T{sid}",
                    "type": rng.choice(["CS", "CS", "CS", "ETF", None]),
                    "identity_uncertain": rng.choice([False, False, False, True, None]),
                }
            )
    rng.shuffle(rows)  # prepare must not rely on input order
    return pl.DataFrame(
        rows,
        schema={
            "sid": pl.Utf8,
            "session": pl.Date,
            "close": pl.Float64,
            "close_tr": pl.Float64,
            "sma20_tr": pl.Float64,
            "adv20_usd": pl.Float64,
            "ticker": pl.Utf8,
            "type": pl.Utf8,
            "identity_uncertain": pl.Boolean,
        },
    )


def session_slice(chunk: pl.DataFrame, d: dt.date) -> tuple[pl.DataFrame, pl.DataFrame]:
    part = chunk.filter(pl.col("session") == d).sort("sid")
    return part.drop("type", "identity_uncertain"), part.select("sid", "type", "identity_uncertain")


# --------------------------------------------------------------------------- adapter


def test_as_panel_reproduces_sma_dip_signals_exactly() -> None:
    chunk = synth_chunk()
    s = SmaDip()
    panel = as_panel(s).prepare(chunk, CTX)
    validate_panel(panel, chunk, CTX)
    n_signals = 0
    for d in SESSIONS[3:]:
        feats, secs = session_slice(chunk, d)
        m1 = s.signals(feats, secs)
        uni = s.universe(feats, secs)
        day = panel.filter(pl.col("session") == d)
        got = day.filter("e").select("sid", "score").sort(["score", "sid"])
        assert got.equals(m1.frame), d
        assert day.filter("c").height == day.filter("e").height
        assert sorted(day.filter("u")["sid"]) == sorted(uni.sids["sid"])
        n_signals += got.height
        # one reason per row; equals M1 counts except rows counted under two reasons
        both = (
            secs.join(day.filter(pl.col("u_excl").is_not_null()), on="sid", how="semi")
            .filter(pl.col("type").is_null() & pl.col("identity_uncertain").fill_null(True))
            .height
        )
        counts = {r: day.filter(pl.col("u_excl") == r).height for r in EXCLUSION_REASONS}
        assert counts["not_in_securities"] == m1.excluded["not_in_securities"] == 0
        assert counts["null_type"] == m1.excluded["null_type"]
        assert counts["identity_uncertain"] + both == m1.excluded["identity_uncertain"]
    assert n_signals > 5  # the synthetic panel actually exercises signals


def test_adapter_warmup_rows_never_signal_and_are_quiet() -> None:
    panel = as_panel(SmaDip(dip=10.0, min_price=0.0, min_adv_usd=0.0)).prepare(synth_chunk(), CTX)
    warm = panel.filter(pl.col("session") < FIRST)
    assert warm.height > 0
    assert not warm.select(pl.any_horizontal("u", "c", "e", "x").any()).item()
    assert warm["score"].null_count() == warm["u_excl"].null_count() == warm.height
    assert panel.filter(pl.col("session") >= FIRST)["e"].any()


def test_adapter_with_m1_securities_counts_not_in_securities() -> None:
    chunk = synth_chunk(3).drop("type", "identity_uncertain")
    secs = pl.DataFrame(
        {"sid": SIDS[:10], "type": ["CS"] * 9 + [None], "identity_uncertain": [False] * 10}
    )
    s = SmaDip()
    panel = as_panel(s, secs).prepare(chunk, CTX)
    validate_panel(panel, chunk, CTX)
    for d in SESSIONS[3:]:
        feats = chunk.filter(pl.col("session") == d).sort("sid")
        m1 = s.signals(feats, secs)
        day = panel.filter(pl.col("session") == d)
        assert day.filter("e").select("sid", "score").sort(["score", "sid"]).equals(m1.frame)
        for r in EXCLUSION_REASONS:
            assert day.filter(pl.col("u_excl") == r).height == m1.excluded[r], (d, r)


def test_adapter_needs_attributes() -> None:
    with pytest.raises(ValueError, match="identity_uncertain"):
        as_panel(SmaDip()).prepare(synth_chunk().drop("identity_uncertain"), CTX)


def test_adapter_rejects_duplicate_keys() -> None:
    chunk = synth_chunk()
    with pytest.raises(ValueError, match="duplicate"):
        as_panel(SmaDip()).prepare(pl.concat([chunk, chunk.head(1)]), CTX)


def test_adapter_empty_chunk() -> None:
    panel = as_panel(SmaDip()).prepare(synth_chunk().head(0), CTX)
    assert panel.height == 0 and dict(panel.schema) == PANEL_COLUMNS


def test_adapter_identity_specs_and_hash() -> None:
    s = SmaDip(dip=0.9)
    p = as_panel(s)
    assert isinstance(p, PanelStrategy) and isinstance(p, LegacyPanelAdapter)
    assert as_panel(p) is p
    assert (p.name, p.version, p.rule_text, p.warmup_sessions) == (
        s.name, s.version, s.rule_text, s.warmup_sessions,
    )  # fmt: skip
    assert dict(p.params) == dict(s.params)
    cfg = EngineConfig()
    assert strategy_hash(p, cfg) == strategy_hash(s, cfg)  # type: ignore[arg-type]
    p.validate(cfg)
    with pytest.raises(ValueError):
        p.validate(EngineConfig(feature_window_bars=10))
    assert p.exit_spec() == ExitSpec(stop_pct=0.03, target_pct=0.06, max_hold=5)
    assert p.sizing_spec() == SizingSpec("fixed", fraction=0.10)
    ps = p.portfolio_spec()
    assert (ps.direction, ps.rebalance, ps.max_positions) == ("long", "daily", 10)
    assert ps.max_position == 0.10 and ps.max_gross is None and ps.top_n is None
    assert ps.max_new_per_day is None
    assert p.state_exit(pl.DataFrame()) is None
    with pytest.raises(TypeError):
        as_panel(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        as_panel(p, pl.DataFrame())


def test_sma_dip_untouched_by_v2() -> None:
    assert not isinstance(SmaDip(), PanelStrategy)


# --------------------------------------------------------------------------- validate_panel


def good_panel() -> tuple[pl.DataFrame, pl.DataFrame]:
    chunk = synth_chunk()
    return as_panel(SmaDip()).prepare(chunk, CTX), chunk


def test_validate_panel_schema_and_rows() -> None:
    panel, chunk = good_panel()
    validate_panel(panel, chunk, CTX)
    with pytest.raises(ValueError, match="schema"):
        validate_panel(panel.drop("max_hold"))
    with pytest.raises(ValueError, match="schema"):
        validate_panel(panel.with_columns(pl.col("max_hold").cast(pl.Int64)))
    with pytest.raises(ValueError, match="schema"):
        validate_panel(panel.with_columns(pl.lit(1).alias("extra")))
    with pytest.raises(ValueError, match="do not match chunk"):
        validate_panel(panel.slice(1), chunk)
    with pytest.raises(ValueError, match="sorted"):
        validate_panel(panel.reverse())
    with pytest.raises(ValueError, match="duplicate"):
        validate_panel(pl.concat([panel.head(1), panel]))


def test_validate_panel_invariants() -> None:
    panel, _ = good_panel()
    row = (pl.col("session") == SESSIONS[-1]) & (pl.col("sid") == panel["sid"][-1])

    def broken(**cols: pl.Expr) -> pl.DataFrame:
        return panel.with_columns(
            **{k: pl.when(row).then(v).otherwise(pl.col(k)) for k, v in cols.items()}
        )

    with pytest.raises(ValueError, match="c⇒u"):
        validate_panel(broken(u=pl.lit(False), c=pl.lit(True), score=pl.lit(0.5)))
    with pytest.raises(ValueError, match="c⇒u"):
        validate_panel(broken(u=pl.lit(True), c=pl.lit(False), e=pl.lit(True)))
    with pytest.raises(ValueError, match="c⇒u"):
        validate_panel(broken(u=pl.lit(True), c=pl.lit(True), score=pl.lit(float("nan"))))
    with pytest.raises(ValueError, match="u_excl"):
        validate_panel(broken(u=pl.lit(True), u_excl=pl.lit("null_type")))
    with pytest.raises(ValueError, match="u_excl"):
        validate_panel(broken(u=pl.lit(False), u_excl=pl.lit("bogus")))
    with pytest.raises(ValueError, match="non-null"):
        validate_panel(broken(x=pl.lit(None, dtype=pl.Boolean)))


def test_validate_panel_warmup_and_sessions() -> None:
    panel, _ = good_panel()
    warm = (pl.col("session") == SESSIONS[0]) & (pl.col("sid") == panel["sid"][0])
    bad = panel.with_columns(x=pl.when(warm).then(True).otherwise(pl.col("x")))
    validate_panel(bad)  # fine without ctx
    with pytest.raises(ValueError, match="warmup"):
        validate_panel(bad, ctx=CTX)
    with pytest.raises(ValueError, match="outside"):
        validate_panel(panel, ctx=PanelContext(SESSIONS[1:], FIRST))


def test_quiet_rows_schema() -> None:
    keys = pl.DataFrame({"sid": ["A"], "session": [SESSIONS[0]]})
    q = quiet_rows(keys)
    assert dict(q.schema) == PANEL_COLUMNS
    assert q.row(0, named=True)["u"] is False and q.row(0, named=True)["score"] is None


# --------------------------------------------------------------------------- hash score


def test_hash_score_deterministic_range_and_not_sid_ordered() -> None:
    d = dt.date(2021, 3, 1)
    assert hash_score("A", d) == hash_score("A", d)
    assert hash_score("A", d) != hash_score("A", d + dt.timedelta(days=1))
    sids = [f"S{i:04d}" for i in range(500)]
    vals = [hash_score(s, d) for s in sids]
    assert all(0.0 <= v < 1.0 for v in vals)
    assert len(set(vals)) == len(vals)
    assert sorted(sids, key=lambda s: hash_score(s, d)) != sids
    assert 0.4 < sum(vals) / len(vals) < 0.6
    # pinned value: guards against silent changes of the hashing recipe
    import hashlib

    h = hashlib.sha256(b"A|2021-03-01").digest()
    assert hash_score("A", d) == (int.from_bytes(h[:8], "big") >> 11) / 2.0**53
    keys = pl.DataFrame({"sid": sids[:3], "session": [d] * 3})
    s = hash_scores(keys)
    assert s.dtype == pl.Float64 and s.to_list() == vals[:3]


# --------------------------------------------------------------------------- specs


def test_exit_spec_validation() -> None:
    e = ExitSpec(stop_pct=0.03, target_pct=0.06, max_hold=5)
    assert dataclasses.is_dataclass(e)
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.stop_pct = 0.1  # type: ignore[misc]
    ExitSpec(uses_stop_dist=True, uses_trail_dist=True, uses_x=True, has_state_exit=True)
    for bad in (
        {"stop_pct": 0.0},
        {"target_pct": -0.1},
        {"trail_pct": float("nan")},
        {"stop_pct": True},
        {"stop_pct": 0.03, "uses_stop_dist": True},
        {"trail_pct": 0.1, "uses_trail_dist": True},
        {"max_hold": -1},
        {"max_hold": 2.5},
        {"uses_x": 1},
    ):
        with pytest.raises(ValueError):
            ExitSpec(**bad)  # type: ignore[arg-type]


def test_sizing_spec_validation() -> None:
    SizingSpec("fixed", fraction=0.1)
    SizingSpec("equal")
    SizingSpec("equal", fraction=0.2)
    SizingSpec("risk", risk=0.01)
    SizingSpec("target_vol", fraction=0.15)
    SizingSpec("target_vol")
    for args, kw in (
        (("fixed",), {}),
        (("fixed",), {"fraction": 1.5}),
        (("fixed",), {"fraction": 0.1, "risk": 0.01}),
        (("risk",), {}),
        (("risk",), {"risk": 0.01, "fraction": 0.1}),
        (("equal",), {"risk": 0.01}),
        (("kelly",), {"fraction": 0.1}),
    ):
        with pytest.raises(ValueError):
            SizingSpec(*args, **kw)  # type: ignore[arg-type]


def test_portfolio_spec_defaults_and_validation() -> None:
    p = PortfolioSpec()
    assert (p.direction, p.max_positions, p.rebalance, p.max_gross, p.benchmark) == (
        "long", 10, "daily", 1.0, "SPY",
    )  # fmt: skip
    assert p.max_position == 0.10 and p.hold_rank is None
    assert PortfolioSpec(max_positions=4).max_position == 0.25
    assert PortfolioSpec(max_positions=40).max_position == 0.10
    assert PortfolioSpec(max_positions=1).max_position == 1.0
    m = PortfolioSpec(rebalance="monthly", top_n=20)
    assert m.hold_rank == 20
    assert PortfolioSpec(rebalance="weekly", top_n=5, hold_rank=8).hold_rank == 8
    PortfolioSpec(direction="short", max_new_per_day=2, max_gross=None)
    for bad in (
        {"direction": "both"},
        {"rebalance": "yearly"},
        {"rebalance": "monthly"},
        {"hold_rank": 3},
        {"max_positions": 0},
        {"max_position": 1.5},
        {"max_gross": 0.0},
        {"max_new_per_day": 0},
        {"top_n": True},
        {"benchmark": ""},
    ):
        with pytest.raises(ValueError):
            PortfolioSpec(**bad)  # type: ignore[arg-type]


def test_panel_context_validation() -> None:
    ctx = PanelContext(list(SESSIONS), FIRST, NullEventProvider())  # type: ignore[arg-type]
    assert isinstance(ctx.sessions, tuple)
    for args in (
        ((), FIRST),
        (SESSIONS, dt.date(2030, 1, 1)),
        ((SESSIONS[1], SESSIONS[0]), SESSIONS[0]),
        ((SESSIONS[0], SESSIONS[0]), SESSIONS[0]),
        ((dt.datetime(2021, 1, 4),), dt.datetime(2021, 1, 4)),
    ):
        with pytest.raises(ValueError):
            PanelContext(*args)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PanelContext(SESSIONS, FIRST, object())  # type: ignore[arg-type]
