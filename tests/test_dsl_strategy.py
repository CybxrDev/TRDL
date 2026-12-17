"""CompiledStrategy + load_rule: protocol, overrides/_off_grid, P-5 hash, D-049 series
breaks, T-EQ-1 (signal level) vs `as_panel(SmaDip())`. All data is synthetic, built in code."""

from __future__ import annotations

import datetime as dt
import math
import random
from pathlib import Path

import polars as pl
import pytest
from test_dsl_compile import SMA_DIP, ctx_for, make_chunk, rule

from trdl.config import EngineConfig
from trdl.dsl import CompiledStrategy, load_rule
from trdl.dsl.canonical import dsl_strategy_hash
from trdl.dsl.compile import compile_source
from trdl.dsl.errors import RuleErrors
from trdl.engine.bars import adjust, features
from trdl.strategies.base import strategy_hash
from trdl.strategies.panel import PanelStrategy, as_panel, validate_panel
from trdl.strategies.sma_dip import SmaDip

CFG = EngineConfig()


def _sessions(n: int) -> list[dt.date]:
    out, d = [], dt.date(2023, 1, 2)
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def missed_split_chunk(
    n_sids: int, n_sessions: int, seed: int, missed: tuple[tuple[int, int, float], ...]
) -> tuple[pl.DataFrame, list[dt.date]]:
    """Low-noise random walks; `missed` = (sid_index, session_index, k): raw prices before the
    session are ×k and volume ÷k, but no split is recorded (a D-044 missed-split candidate)."""
    rng = random.Random(seed)
    sessions = _sessions(n_sessions)
    rows = []
    for i in range(n_sids):
        p, vol = rng.uniform(8.0, 60.0), rng.uniform(4e5, 3e6)
        for j, d in enumerate(sessions):
            p *= math.exp(rng.gauss(0.0, 0.008))
            if j > 0 and rng.random() < 0.02:
                continue
            m = math.prod(k for (s, e, k) in missed if s == i and j < e)
            o = p * math.exp(rng.gauss(0, 0.003))
            rows.append((f"S{i:03d}", d, o * m, max(o, p) * m * 1.01, min(o, p) * m * 0.99,
                         p * m, vol / m))  # fmt: skip
    bars = pl.DataFrame(
        rows, schema=["sid", "session", "open", "high", "low", "close", "volume"], orient="row"
    )
    no_splits = pl.DataFrame(
        schema={"sid": pl.Utf8, "execution_date": pl.Date, "ratio": pl.Float64}
    )
    no_divs = pl.DataFrame(schema={"sid": pl.Utf8, "ex_date": pl.Date, "cash_amount": pl.Float64})
    adj = adjust(bars, no_splits, no_divs).bars
    feats = features(adj, sessions).select(
        "sid", "session", "sma20_tr", "adv20_usd", "mdv20_usd", "adv20_sh_sa", "suspect_ca"
    )
    chunk = adj.join(feats, on=["sid", "session"], how="left").with_columns(
        pl.lit("CS").alias("type"),
        pl.lit(False).alias("identity_uncertain"),
        pl.concat_str(pl.lit("T"), pl.col("sid")).alias("ticker"),
    )
    return chunk, sessions


def _assert_same_signals(dsl: pl.DataFrame, m1: pl.DataFrame) -> None:
    assert dsl.select("sid", "session").equals(m1.select("sid", "session"))
    for col in ("u", "u_excl", "c", "e"):
        assert dsl[col].to_list() == m1[col].to_list(), col
    assert dsl.filter("c")["score"].to_list() == m1.filter("c")["score"].to_list()


# --------------------------------------------------------------------------------------------
# load_rule + protocol


def test_load_rule_from_text_path_and_str_path(tmp_path: Path) -> None:
    f = tmp_path / "sma_dip.trdl"
    f.write_text(SMA_DIP)
    a, b, c = load_rule(SMA_DIP), load_rule(f), load_rule(str(f))
    assert isinstance(a, CompiledStrategy) and isinstance(a, PanelStrategy)
    assert as_panel(a) is a
    assert a.rule_text == b.rule_text == c.rule_text
    assert b.path == f and a.path is None
    assert a.display_name == "sma_dip" and a.name == "dsl" and a.version == "dsl-v1"
    with pytest.raises(FileNotFoundError):
        load_rule(str(tmp_path / "missing.trdl"))


def test_load_rule_reports_errors() -> None:
    with pytest.raises(RuleErrors):
        load_rule(SMA_DIP.replace("sma(20) * dip", "smaa(20) * dip"))


def test_params_resolved_and_specs() -> None:
    s = load_rule(SMA_DIP, {"dip": "0.93", "tp": 0.05})
    assert dict(s.params) == {"dip": 0.93, "sl": 0.03, "tp": 0.05}
    assert not s.off_grid
    ex = s.exit_spec()
    assert (ex.stop_pct, ex.target_pct, ex.max_hold) == (0.03, 0.05, 5)
    assert s.sizing_spec().fraction == 0.1 and s.portfolio_spec().max_positions == 10
    assert s.state_exit(pl.DataFrame({"sid": ["a"]})) is None
    assert "lookback_bars=19" in s.explain()


def test_overrides_validated_on_grid_and_off_grid_recorded() -> None:
    with pytest.raises(RuleErrors) as ei:
        load_rule(SMA_DIP, {"dip": 0.935})
    assert any(d.code == "E502" for d in ei.value.diagnostics)
    with pytest.raises(RuleErrors):
        load_rule(SMA_DIP, {"nope": 1})
    s = load_rule(SMA_DIP, {"dip": 0.935}, allow_off_grid=True)
    assert s.off_grid and s.params["_off_grid"] is True and s.params["dip"] == 0.935
    on = load_rule(SMA_DIP, {"dip": 0.93}, allow_off_grid=True)
    assert "_off_grid" not in on.params  # the flag alone does not change identity


def test_warmup_sessions_and_validate() -> None:
    s = load_rule(SMA_DIP)
    assert s.warmup_bars == 19 and s.warmup_sessions == max(29, math.ceil(1.5 * 20))
    s.validate(CFG)
    with pytest.raises(ValueError, match="warmup_sessions"):
        s.validate(EngineConfig(feature_max_span_sessions=60))
    gap = load_rule(rule("gap < -2%"))
    gap.validate(CFG)  # exits-and-sizing: the engine frame carries open_sa/high_sa/low_sa/volume_sa


# --------------------------------------------------------------------------------------------
# P-5 strategy_hash


def test_strategy_hash_p5_rename_and_comments_invariant() -> None:
    s = load_rule(SMA_DIP)
    h = strategy_hash(s, CFG)  # type: ignore[arg-type]
    assert h == dsl_strategy_hash(s.rule_text, {"dip": 0.95, "sl": 0.03, "tp": 0.06}, CFG)
    renamed = SMA_DIP.replace("name: sma_dip", "name: my_dip_v2").replace(
        "size: 10% of equity", "size: 10% of equity   # sizing comment\n# a full-line comment"
    )
    r = load_rule(renamed)
    assert r.display_name == "my_dip_v2"
    assert strategy_hash(r, CFG) == h  # type: ignore[arg-type]
    assert strategy_hash(load_rule(SMA_DIP, {"dip": 0.93}), CFG) != h  # type: ignore[arg-type]
    off = load_rule(SMA_DIP, {"dip": 0.935}, allow_off_grid=True)
    assert strategy_hash(off, CFG) == dsl_strategy_hash(  # type: ignore[arg-type]
        s.rule_text, {"dip": 0.935, "sl": 0.03, "tp": 0.06}, CFG, off_grid=True
    )
    edited = load_rule(SMA_DIP.replace("held >= 5d", "held >= 6d"))
    assert strategy_hash(edited, CFG) != h  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------
# T-EQ-1 (signal level) and D-049


@pytest.mark.parametrize("seed", [31, 32, 33])
def test_t_eq_1_signals_match_m1_on_random_panels(seed: int) -> None:
    splits = ((1, 50, 2.0), (4, 70, 3.0), (7, 33, 0.5))
    divs = ((2, 45, 0.3), (5, 60, 1.0), (1, 30, 0.2))
    chunk, sessions = make_chunk(n_sids=60, n_sessions=120, seed=seed, splits=splits, divs=divs)
    ctx = ctx_for(sessions, first=30)
    s = load_rule(SMA_DIP)
    dsl = s.prepare(chunk, ctx)
    validate_panel(dsl, chunk, ctx)
    m1 = as_panel(SmaDip()).prepare(chunk, ctx)
    _assert_same_signals(dsl, m1)
    assert dsl["e"].sum() > 20


def test_d049_missed_split_makes_windows_ineligible_like_m1() -> None:
    missed = ((0, 40, 2.0), (3, 55, 0.25), (6, 70, 10.0))
    chunk, sessions = missed_split_chunk(12, 120, seed=5, missed=missed)
    sus = chunk.filter("suspect_ca")
    assert sus.height >= 2  # the synthetic candidates are detected
    ctx = ctx_for(sessions, first=25)
    s = load_rule(SMA_DIP.replace("dip = 0.95", "dip = 0.98").replace("0.90..0.98", "0.90..0.99"))
    dsl = s.prepare(chunk, ctx)
    validate_panel(dsl, chunk, ctx)
    m1 = as_panel(SmaDip(dip=0.98)).prepare(chunk, ctx)
    _assert_same_signals(dsl, m1)
    # the unmasked plan differs: it would signal across the break
    raw = compile_source(s.source_text).prepare(chunk, ctx)
    assert raw["u"].sum() > dsl["u"].sum()
    # rows inside the break: the 19 bars from d (incl.) are ineligible, d+19 is eligible again
    sid, d = sus.row(0, named=True)["sid"], sus.row(0, named=True)["session"]
    bars = dsl.filter(pl.col("sid") == sid).sort("session")
    i = bars["session"].to_list().index(d)
    assert not any(bars["u"][i : i + 19].to_list())
    assert bars["u"][i + 19] == m1.filter(pl.col("sid") == sid).sort("session")["u"][i + 19]


def test_d049_top_n_reselected_after_mask() -> None:
    missed = ((0, 40, 2.0), (1, 40, 2.0), (2, 40, 2.0))
    chunk, sessions = missed_split_chunk(10, 90, seed=8, missed=missed)
    ctx = ctx_for(sessions, first=25)
    s = load_rule(rule("close > 0\n  rank by close / sma(5) asc top 3"))
    out = s.prepare(chunk, ctx)
    validate_panel(out, chunk, ctx)
    live = out.filter(pl.col("session") >= sessions[25])
    per = live.group_by("session").agg(pl.col("e").sum().alias("n"), pl.col("c").sum().alias("c"))
    assert (per["n"] == per["c"].clip(upper_bound=3)).all()
    broken = live.filter(pl.col("sid").is_in(["S000", "S001", "S002"]))
    d = sessions[40]
    assert not broken.filter(pl.col("session") == d)["u"].any()
    assert s.lookback_bars == 4


def test_prepare_requires_suspect_column() -> None:
    chunk, sessions = make_chunk(n_sids=5, n_sessions=40, seed=1)
    with pytest.raises(ValueError, match="suspect_ca"):
        load_rule(SMA_DIP).prepare(chunk.drop("suspect_ca"), ctx_for(sessions, first=30))


def test_prepare_with_state_exposes_state_inputs() -> None:
    src = rule("close > 0", exit_="held >= 2d and close < sma(3) or gain > 5%")
    s = load_rule(src)
    chunk, sessions = make_chunk(n_sids=5, n_sessions=40, seed=2)
    ctx = ctx_for(sessions, first=10)
    full = s.prepare_with_state(chunk, ctx)
    assert s.state_columns and set(s.state_columns) <= set(full.columns)
    assert full.drop(list(s.state_columns)).equals(s.prepare(chunk, ctx))
    held = full.head(3).with_columns(
        pl.lit(0.0).alias("gain"),
        pl.lit(3).alias("held"),
        pl.col("_st_k").alias("entry_price_adj") if "_st_k" in full.columns else pl.lit(1.0),
        pl.lit(1.0).alias("peak_close_adj"),
        pl.lit(1.0).alias("trough_close_adj"),
    )
    res = s.state_exit(held)
    assert res is not None and res.dtype == pl.Boolean and res.len() == 3
