"""Panel protocol v3 — extension columns, new spec fields, PanelContext splits/suspects."""

from __future__ import annotations

import dataclasses
import datetime as dt
import math

import polars as pl
import pytest

from trdl.strategies.panel import (
    EXTENSION_COLUMNS,
    PANEL_COLUMNS,
    SPLITS_SCHEMA,
    SUSPECTS_SCHEMA,
    HedgeSpec,
    LegacyPanelAdapter,
    PanelContext,
    PortfolioSpec,
    SizingSpec,
    VolTargetSpec,
    panel_schema,
    quiet_rows,
    required_extensions,
    validate_panel,
    validate_specs,
)
from trdl.strategies.sma_dip import SmaDip

SESSIONS = tuple(dt.date(2021, 1, 4) + dt.timedelta(days=i) for i in range(6))
FIRST = SESSIONS[2]
CTX = PanelContext(SESSIONS, FIRST)
SIDS = ("A", "B", "C")

M2_PORTFOLIO = {
    "direction": "long",
    "max_positions": 10,
    "max_position": 0.10,
    "rebalance": "daily",
    "top_n": None,
    "hold_rank": None,
    "max_new_per_day": None,
    "max_gross": 1.0,
    "benchmark": "SPY",
}


# --------------------------------------------------------------------------- specs: defaults


def test_default_portfolio_spec_is_m2() -> None:
    pf = PortfolioSpec()
    got = dataclasses.asdict(pf)
    for k, v in M2_PORTFOLIO.items():
        assert got[k] == v, k
    # M7 fields at their M2-neutral defaults
    assert pf.max_short_positions is None and pf.top_n_short is None
    assert pf.hold_rank_short is None and pf.net_target == 0.0
    assert pf.reweight is False and pf.reweight_band == 0.20 and pf.max_per_group is None
    assert pf.execution == "next_open" and pf.exit_execution == "next_open"
    assert pf.hedge is None and pf.vol_target is None
    assert required_extensions(pf, SizingSpec("fixed", fraction=0.1)) == ()


def test_m2_specs_unchanged_by_v3() -> None:
    """Every M2 construction keeps its meaning (incl. rebalance and short)."""
    pf = PortfolioSpec(direction="short", max_positions=5, rebalance="weekly", top_n=5)
    assert pf.hold_rank == 5 and pf.max_gross == 1.0 and pf.max_short_positions is None
    assert PortfolioSpec(max_gross=None).max_gross is None  # single-sided None = unlimited
    for kind, kw in (
        ("fixed", {"fraction": 0.1}),
        ("equal", {}),
        ("risk", {"risk": 0.01}),
        ("target_vol", {"fraction": 0.2}),
    ):
        SizingSpec(kind, **kw)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- long_short


def test_long_short_fields_and_resolution() -> None:
    pf = PortfolioSpec(direction="long_short", max_positions=20, rebalance="monthly", top_n=20,
                       top_n_short=15)  # fmt: skip
    assert pf.max_gross == 1.0  # explicit default kept
    assert pf.max_short_positions == 20 and pf.hold_rank_short == 15
    ls = PortfolioSpec(direction="long_short", max_gross=None)
    assert ls.max_gross == 2.0  # P-M7-3
    ls = PortfolioSpec(direction="long_short", max_short_positions=4, net_target=0.5,
                       max_gross=None, rebalance="weekly", top_n=3, top_n_short=4,
                       hold_rank_short=8)  # fmt: skip
    assert ls.max_short_positions == 4 and ls.hold_rank_short == 8 and ls.net_target == 0.5


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"direction": "both"}, "direction"),
        ({"max_short_positions": 3}, "long_short"),
        ({"top_n_short": 3}, "long_short"),
        ({"hold_rank_short": 3}, "long_short"),
        ({"net_target": 0.1}, "long_short"),
        ({"direction": "long_short", "rebalance": "monthly", "top_n": 5}, "top_n_short"),
        ({"direction": "long_short", "hold_rank_short": 3}, "hold_rank_short needs"),
        ({"direction": "long_short", "max_short_positions": 0}, "max_short_positions"),
        ({"direction": "long_short", "top_n_short": 1.5}, "top_n_short"),
        ({"direction": "long_short", "net_target": 2.0, "max_gross": None}, "net_target"),
        ({"direction": "long_short", "net_target": -1.0, "max_gross": 1.0}, "net_target"),
        ({"direction": "long_short", "net_target": math.nan}, "net_target"),
        ({"direction": "long_short", "net_target": True}, "net_target"),
    ],
)
def test_long_short_invalid(kw: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PortfolioSpec(**kw)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- reweight, groups


def test_reweight_group_execution_valid() -> None:
    pf = PortfolioSpec(rebalance="monthly", top_n=10, reweight=True, reweight_band=0.05,
                       max_per_group=3, execution="next_close")  # fmt: skip
    assert pf.reweight and pf.reweight_band == 0.05 and pf.max_per_group == 3
    assert pf.execution == "next_close" and pf.exit_execution == "next_close"
    pf = PortfolioSpec(execution="next_close", exit_execution="next_open")
    assert pf.exit_execution == "next_open"
    assert PortfolioSpec(exit_execution="next_close").execution == "next_open"


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"reweight": True}, "reweight needs rebalance"),
        ({"reweight": 1, "rebalance": "weekly", "top_n": 3}, "reweight must be a bool"),
        ({"reweight_band": 0.0}, "reweight_band"),
        ({"reweight_band": 1.0}, "reweight_band"),
        ({"reweight_band": -0.1}, "reweight_band"),
        ({"reweight_band": math.inf}, "reweight_band"),
        ({"max_per_group": 0}, "max_per_group"),
        ({"max_per_group": 2.0}, "max_per_group"),
        ({"execution": "next_vwap"}, "execution"),
        ({"exit_execution": "open"}, "exit_execution"),
        ({"vol_target": VolTargetSpec(0.12)}, "vol_target needs rebalance"),
        ({"vol_target": 0.12, "rebalance": "monthly", "top_n": 3}, "VolTargetSpec"),
        ({"hedge": "SPY"}, "HedgeSpec"),
    ],
)
def test_portfolio_m7_invalid(kw: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PortfolioSpec(**kw)  # type: ignore[arg-type]


def test_vol_target_implies_reweight() -> None:
    pf = PortfolioSpec(rebalance="weekly", top_n=5, vol_target=VolTargetSpec(0.12))
    assert pf.reweight is True and pf.vol_target is not None


# --------------------------------------------------------------------------- hedge, vol target


def test_hedge_spec() -> None:
    h = HedgeSpec("SPY")
    assert (h.ratio, h.beta_window, h.band) == ("beta", 252, 0.02)
    assert HedgeSpec("SPY", ratio=1.0, band=0.0).ratio == 1.0
    assert HedgeSpec("IWM", ratio=2, beta_window=63, band=0.05).beta_window == 63
    pf = PortfolioSpec(hedge=h)
    assert pf.hedge == h


@pytest.mark.parametrize(
    "kw",
    [
        {"ticker": ""},
        {"ticker": "  "},
        {"ticker": 5},
        {"ticker": "SPY", "ratio": "beta(252)"},
        {"ticker": "SPY", "ratio": 0.0},
        {"ticker": "SPY", "ratio": -1.0},
        {"ticker": "SPY", "ratio": math.nan},
        {"ticker": "SPY", "ratio": True},
        {"ticker": "SPY", "beta_window": 1},
        {"ticker": "SPY", "beta_window": 252.0},
        {"ticker": "SPY", "band": 1.0},
        {"ticker": "SPY", "band": -0.01},
    ],
)
def test_hedge_spec_invalid(kw: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        HedgeSpec(**kw)  # type: ignore[arg-type]


def test_vol_target_spec() -> None:
    v = VolTargetSpec(0.12)
    assert (v.window, v.min_obs) == (63, 32)
    assert VolTargetSpec(0.1, window=20).min_obs == 10
    assert VolTargetSpec(0.1, window=3).min_obs == 2
    assert VolTargetSpec(0.1, window=20, min_obs=20).min_obs == 20


@pytest.mark.parametrize(
    "kw",
    [
        {"target": 0.0},
        {"target": -0.1},
        {"target": math.inf},
        {"target": 0.1, "window": 1},
        {"target": 0.1, "window": 63.0},
        {"target": 0.1, "window": 20, "min_obs": 21},
        {"target": 0.1, "window": 20, "min_obs": 1},
    ],
)
def test_vol_target_spec_invalid(kw: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        VolTargetSpec(**kw)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- sizing


def test_sizing_weight() -> None:
    s = SizingSpec("weight")
    assert s.kind == "weight" and s.fraction is None and s.risk is None
    with pytest.raises(ValueError, match="no fraction"):
        SizingSpec("weight", fraction=0.1)
    with pytest.raises(ValueError, match="no risk"):
        SizingSpec("weight", risk=0.1)
    with pytest.raises(ValueError, match="unknown"):
        SizingSpec("weights")  # type: ignore[arg-type]


def test_validate_specs_cross_rules() -> None:
    monthly = PortfolioSpec(rebalance="monthly", top_n=5)
    validate_specs(monthly, SizingSpec("weight"))
    with pytest.raises(ValueError, match="weight"):
        validate_specs(PortfolioSpec(), SizingSpec("weight"))
    rw = PortfolioSpec(rebalance="monthly", top_n=5, reweight=True)
    for s in (SizingSpec("weight"), SizingSpec("equal"), SizingSpec("fixed", fraction=0.1)):
        validate_specs(rw, s)
    for s in (SizingSpec("risk", risk=0.01), SizingSpec("target_vol", fraction=0.1)):
        with pytest.raises(ValueError, match="reweight"):
            validate_specs(rw, s)


# --------------------------------------------------------------------------- extensions


def test_required_extensions() -> None:
    fixed = SizingSpec("fixed", fraction=0.1)
    assert required_extensions(None, None) == ()
    assert required_extensions(PortfolioSpec(direction="short"), fixed) == ()
    ls = PortfolioSpec(direction="long_short")
    assert required_extensions(ls, fixed) == ("c_s", "e_s", "score_s")
    full = PortfolioSpec(direction="long_short", rebalance="monthly", top_n=5, top_n_short=5,
                         max_per_group=2, hedge=HedgeSpec("SPY"))  # fmt: skip
    assert required_extensions(full, SizingSpec("weight")) == tuple(EXTENSION_COLUMNS)
    assert required_extensions(None, SizingSpec("weight")) == ("weight",)
    assert required_extensions(PortfolioSpec(max_per_group=1), None) == ("grp",)
    assert required_extensions(PortfolioSpec(hedge=HedgeSpec("SPY")), None) == ("beta_h",)
    with pytest.raises(ValueError):
        required_extensions(PortfolioSpec(), SizingSpec("weight"))
    assert list(panel_schema(("beta_h", "c_s"))) == [*PANEL_COLUMNS, "c_s", "beta_h"]
    with pytest.raises(ValueError, match="unknown"):
        panel_schema(("nope",))


def _keys() -> pl.DataFrame:
    return pl.DataFrame(
        [{"session": d, "sid": s} for d in SESSIONS for s in SIDS],
        schema={"session": pl.Date, "sid": pl.Utf8},
    )


def m2_panel() -> pl.DataFrame:
    """Valid M2 panel: A is a long candidate from FIRST on, everyone in the universe."""
    p = quiet_rows(_keys())
    sig = (pl.col("session") >= FIRST) & (pl.col("sid") == "A")
    return p.with_columns(
        u=pl.col("session") >= FIRST,
        c=sig,
        e=sig,
        score=pl.when(sig).then(0.5),
    )


def v3_panel(ext: tuple[str, ...]) -> pl.DataFrame:
    """Valid panel for `ext`: B is a short candidate from FIRST on."""
    p = m2_panel()
    short = (pl.col("session") >= FIRST) & (pl.col("sid") == "B")
    cols = {
        "c_s": short,
        "e_s": short,
        "score_s": pl.when(short).then(pl.lit(-1.0)),
        "weight": pl.when(pl.col("sid") != "C").then(pl.lit(2.5)),
        "grp": pl.when(pl.col("sid") != "C").then(pl.lit(60)),
        "beta_h": pl.when(pl.col("sid") != "C").then(pl.lit(1.2)),
    }
    return p.with_columns(**{c: cols[c] for c in ext}).cast(panel_schema(ext))  # type: ignore[arg-type]


FULL_PF = PortfolioSpec(direction="long_short", rebalance="monthly", top_n=5, top_n_short=5,
                        max_per_group=2, hedge=HedgeSpec("SPY"))  # fmt: skip
WEIGHT = SizingSpec("weight")


def test_validate_panel_m2_unchanged() -> None:
    p = m2_panel()
    validate_panel(p, _keys(), CTX)
    validate_panel(p, _keys(), CTX, portfolio=PortfolioSpec(), sizing=SizingSpec("equal"))
    # an M2 spec forbids extension columns
    with pytest.raises(ValueError, match="schema"):
        validate_panel(v3_panel(("grp",)), _keys(), CTX)


def test_validate_panel_v3_full() -> None:
    ext = tuple(EXTENSION_COLUMNS)
    p = v3_panel(ext)
    validate_panel(p, _keys(), CTX, portfolio=FULL_PF, sizing=WEIGHT)
    # missing any required extension column fails
    for c in ext:
        with pytest.raises(ValueError, match="schema"):
            validate_panel(p.drop(c), _keys(), CTX, portfolio=FULL_PF, sizing=WEIGHT)
    # wrong order / dtype fails
    reordered = p.select([*PANEL_COLUMNS, *reversed(ext)])
    with pytest.raises(ValueError, match="schema"):
        validate_panel(reordered, _keys(), CTX, portfolio=FULL_PF, sizing=WEIGHT)
    with pytest.raises(ValueError, match="schema"):
        validate_panel(p.with_columns(pl.col("grp").cast(pl.Int32)), portfolio=FULL_PF,
                       sizing=WEIGHT)  # fmt: skip
    with pytest.raises(ValueError, match="schema"):
        validate_panel(p.with_columns(pl.col("weight").cast(pl.Float32)), portfolio=FULL_PF,
                       sizing=WEIGHT)  # fmt: skip


def _row_mask(sid: str, d: dt.date) -> pl.Expr:
    return (pl.col("sid") == sid) & (pl.col("session") == d)


@pytest.mark.parametrize(
    "mutation, match",
    [
        # c_s without u (warmup-row u is false)
        ({"c_s": ("C", SESSIONS[0], True), "score_s": ("C", SESSIONS[0], 1.0)}, "c_s"),
        ({"e_s": ("C", SESSIONS[4], True)}, "e_s"),  # e_s without c_s
        ({"score_s": ("B", SESSIONS[4], None)}, "score_s"),  # c_s without score
        ({"score_s": ("B", SESSIONS[4], math.nan)}, "score_s"),
        ({"score_s": ("C", SESSIONS[4], 0.3)}, "score_s"),  # score without c_s
        ({"c_s": ("B", SESSIONS[4], None)}, "non-null"),
        ({"weight": ("A", SESSIONS[4], 0.0)}, "weight"),
        ({"weight": ("A", SESSIONS[4], -1.0)}, "weight"),
        ({"weight": ("A", SESSIONS[4], math.inf)}, "weight"),
        ({"weight": ("A", SESSIONS[4], math.nan)}, "weight"),
        ({"beta_h": ("A", SESSIONS[4], math.inf)}, "beta_h"),
    ],
)
def test_validate_panel_v3_invalid(mutation: dict[str, tuple[str, dt.date, object]],
                                   match: str) -> None:  # fmt: skip
    p = v3_panel(tuple(EXTENSION_COLUMNS))
    for col, (sid, d, val) in mutation.items():
        p = p.with_columns(
            pl.when(_row_mask(sid, d)).then(pl.lit(val)).otherwise(pl.col(col)).alias(col)
        ).cast(p.schema)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=match):
        validate_panel(p, portfolio=FULL_PF, sizing=WEIGHT)


def test_validate_panel_v3_warmup_short_flags() -> None:
    ext = ("c_s", "e_s", "score_s")
    pf = PortfolioSpec(direction="long_short")
    p = v3_panel(ext)
    validate_panel(p, _keys(), CTX, portfolio=pf)
    warm = _row_mask("C", SESSIONS[0])
    bad = p.with_columns(
        u=pl.col("u") | warm,
        c_s=pl.col("c_s") | warm,
        score_s=pl.when(warm).then(0.1).otherwise(pl.col("score_s")),
    )
    validate_panel(bad, _keys(), portfolio=pf)  # fine without ctx
    with pytest.raises(ValueError, match="warmup"):
        validate_panel(bad, _keys(), CTX, portfolio=pf)


def test_nulls_allowed_in_grp_beta_weight() -> None:
    ext = ("weight", "grp", "beta_h")
    pf = PortfolioSpec(rebalance="weekly", top_n=3, max_per_group=1, hedge=HedgeSpec("SPY"))
    p = v3_panel(ext)
    assert p["weight"].null_count() and p["grp"].null_count() and p["beta_h"].null_count()
    validate_panel(p, _keys(), CTX, portfolio=pf, sizing=WEIGHT)
    # grp may be any integer, incl. negative
    validate_panel(p.with_columns(grp=pl.lit(-7, pl.Int64)), portfolio=pf, sizing=WEIGHT)


# --------------------------------------------------------------------------- PanelContext


def _splits(*rows: tuple[str, dt.date, float]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=SPLITS_SCHEMA, orient="row")


def test_panel_context_splits_suspects() -> None:
    assert CTX.splits is None and CTX.suspects is None
    sp = _splits(("A", SESSIONS[1], 2.0), ("B", SESSIONS[-1], 0.1))
    su = pl.DataFrame(
        {"sid": ["A"], "session": [SESSIONS[3]], "k": [3.0]},
        schema={**SUSPECTS_SCHEMA, "k": pl.Float64},
    )
    ctx = PanelContext(SESSIONS, FIRST, splits=sp, suspects=su)
    assert ctx.splits is sp and ctx.suspects is su
    PanelContext(SESSIONS, FIRST, splits=_splits(), suspects=su.head(0))  # empty is fine
    # extra columns allowed (e.g. bars.APPLIED-style kind/factor)
    PanelContext(SESSIONS, FIRST, splits=sp.with_columns(factor=1 / pl.col("ratio")))


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"splits": "x"}, "DataFrame"),
        ({"splits": pl.DataFrame({"sid": ["A"], "ex_date": [SESSIONS[0]]})}, "ratio"),
        (
            {"splits": pl.DataFrame({"sid": ["A"], "ex_date": ["2021-01-04"], "ratio": [2.0]})},
            "ex_date",
        ),
        ({"suspects": pl.DataFrame({"sid": ["A"]})}, "session"),
        ({"splits": _splits(("A", SESSIONS[-1] + dt.timedelta(days=1), 2.0))}, "after"),
        (
            {"suspects": pl.DataFrame({"sid": ["A"], "session": [dt.date(2030, 1, 1)]})},
            "after",
        ),
    ],
)
def test_panel_context_splits_invalid(kw: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PanelContext(SESSIONS, FIRST, **kw)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- legacy adapter


def test_legacy_adapter_unchanged() -> None:
    a = LegacyPanelAdapter(SmaDip())
    pf, sz = a.portfolio_spec(), a.sizing_spec()
    assert pf.max_gross is None and pf.direction == "long" and pf.execution == "next_open"
    assert pf.max_short_positions is None and pf.hedge is None and not pf.reweight
    assert sz.kind == "fixed"
    assert required_extensions(pf, sz) == ()
