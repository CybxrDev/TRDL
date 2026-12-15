"""Strategy protocol, sma_dip rule (§9), strategy hash, CLI."""

from __future__ import annotations

import dataclasses
import datetime as dt
import math

import polars as pl
import pytest

from trdl.cli import main
from trdl.config import EngineConfig
from trdl.strategies import REGISTRY
from trdl.strategies.base import (
    EXCLUSION_REASONS,
    ExitParams,
    SizingParams,
    Strategy,
    point_in_time,
    select_entries,
    strategy_hash,
)
from trdl.strategies.sma_dip import PARAMS, RULE_TEXT, SmaDip

T = dt.date(2020, 3, 2)


def feats(rows: list[dict]) -> pl.DataFrame:
    """Features rows of one session; S = D = 1 unless close_tr given."""
    base = {"session": T, "close": 10.0, "adv20_usd": 20e6, "sma20_tr": 11.0}
    out = []
    for r in rows:
        d = {**base, **r}
        d.setdefault("close_tr", d["close"])
        out.append(d)
    return pl.DataFrame(
        out,
        schema={
            "sid": pl.Utf8,
            "session": pl.Date,
            "close": pl.Float64,
            "close_tr": pl.Float64,
            "sma20_tr": pl.Float64,
            "adv20_usd": pl.Float64,
        },
    )


def secs(rows: list[tuple[str, str | None, bool | None]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"sid": pl.Utf8, "type": pl.Utf8, "identity_uncertain": pl.Boolean},
        orient="row",
    )


def sec_cs(*sids: str) -> pl.DataFrame:
    return secs([(s, "CS", False) for s in sids])


def test_params_and_rule_text_match_spec() -> None:
    assert dict(PARAMS) == dict(
        min_price=5.0, min_adv_usd=10e6, sma_len=20, dip=0.95, take_profit=0.06,
        stop_loss=0.03, max_hold_sessions=5, position_fraction=0.10, max_positions=10,
        universe_types=("CS",),
    )  # fmt: skip
    s = SmaDip()
    assert isinstance(s, Strategy)
    assert s.rule_text == RULE_TEXT and "close < sma(20) * 0.95" in RULE_TEXT
    assert s.exit_params() == ExitParams(0.06, 0.03, 5)
    assert s.sizing() == SizingParams(0.10, 10)
    assert s.sizing().target_notional(50_000.0) == pytest.approx(5_000.0)
    s.validate(EngineConfig())
    with pytest.raises(ValueError):
        s.validate(EngineConfig(feature_window_bars=10))
    with pytest.raises(ValueError):
        SmaDip(position_fraction=0.0)


def test_universe_boundaries_are_strict() -> None:
    f = feats(
        [
            {"sid": "A", "close": 5.0, "sma20_tr": 10.0},  # price == 5: out
            {"sid": "B", "close": 5.01, "sma20_tr": 10.0},  # in
            {"sid": "C", "adv20_usd": 10e6},  # adv == 10M: out
            {"sid": "D", "adv20_usd": 10e6 + 1},  # in
        ]
    )
    u = SmaDip().universe(f, sec_cs("A", "B", "C", "D"))
    assert u.sids["sid"].to_list() == ["B", "D"]
    assert u.excluded == dict.fromkeys(EXCLUSION_REASONS, 0)


def test_universe_uses_raw_close_not_adjusted() -> None:
    # raw close 4 (out) though adjusted close is 8; raw 6 (in) though adjusted is 3.
    f = feats(
        [
            {"sid": "A", "close": 4.0, "close_tr": 8.0, "sma20_tr": 100.0},
            {"sid": "B", "close": 6.0, "close_tr": 3.0, "sma20_tr": 100.0},
        ]
    )
    assert SmaDip().universe(f, sec_cs("A", "B")).sids["sid"].to_list() == ["B"]


def test_type_identity_exclusions_counted() -> None:
    f = feats([{"sid": s} for s in ("CS1", "ETF", "NT", "UNC", "NTU", "MISS", "UN")])
    f = pl.concat([f, feats([{"sid": "LOWPX_NT", "close": 1.0}])])
    sec = secs(
        [
            ("CS1", "CS", False),
            ("ETF", "ETF", False),
            ("NT", None, False),
            ("UNC", "CS", True),
            ("NTU", None, True),
            ("UN", "CS", None),  # unknown certainty -> treated as uncertain
            ("LOWPX_NT", None, False),  # fails price filter: not counted
        ]
    )
    sig = SmaDip().signals(f, sec)
    assert sig.frame["sid"].to_list() == ["CS1"]
    assert sig.excluded == {"null_type": 2, "identity_uncertain": 3, "not_in_securities": 1}
    etf = SmaDip(universe_types=("CS", "ETF")).universe(f, sec)
    assert etf.sids["sid"].to_list() == ["CS1", "ETF"]


def test_entry_threshold_strict_and_score() -> None:
    f = feats(
        [
            {"sid": "EQ", "close": 9.5, "sma20_tr": 10.0},  # ratio == 0.95: no signal
            {"sid": "LO", "close": 9.0, "sma20_tr": 10.0},  # 0.90
            {"sid": "HI", "close": 9.4, "sma20_tr": 10.0},  # 0.94
            {"sid": "UP", "close": 11.0, "sma20_tr": 10.0},
        ]
    )
    sig = SmaDip().signals(f, sec_cs("EQ", "LO", "HI", "UP")).frame
    assert sig.schema == pl.Schema({"sid": pl.Utf8, "score": pl.Float64})
    assert sig["sid"].to_list() == ["LO", "HI"]
    assert sig["score"].to_list() == pytest.approx([0.9, 0.94])


def test_entry_uses_adjusted_ratio_not_raw_vs_adjusted_mix() -> None:
    # After a future 2:1 split the back-adjusted series are halved (S = 0.5); raw close 9 vs
    # sma20_tr 5 must NOT signal-compare raw to adjusted: ratio close_tr/sma20_tr = 4.5/5 = 0.9.
    f = feats([{"sid": "A", "close": 9.0, "close_tr": 4.5, "sma20_tr": 5.0}])
    sig = SmaDip().signals(f, sec_cs("A")).frame
    assert sig["score"].to_list() == pytest.approx([0.9])
    pit = point_in_time(f)
    assert pit["sma20"].to_list() == pytest.approx([10.0])  # as-of-t raw dollars (D-025)


def test_null_and_nonfinite_features_never_signal() -> None:
    nan, inf = math.nan, math.inf
    f = feats(
        [
            {"sid": "N1", "sma20_tr": None},
            {"sid": "N2", "close_tr": None},
            {"sid": "N3", "adv20_usd": None},
            {"sid": "N4", "close": None, "close_tr": 5.0},
            {"sid": "N5", "sma20_tr": nan},
            {"sid": "N6", "adv20_usd": nan},
            {"sid": "N7", "close_tr": -inf},
            {"sid": "N8", "sma20_tr": 0.0},
            {"sid": "OK", "close": 9.0, "sma20_tr": 10.0},
        ]
    )
    sids = [f"N{i}" for i in range(1, 9)] + ["OK"]
    sig = SmaDip().signals(f, sec_cs(*sids))
    assert sig.frame["sid"].to_list() == ["OK"]
    assert point_in_time(f.filter(pl.col("sid") == "N1"))["sma20"].to_list() == [None]


def test_empty_features() -> None:
    sig = SmaDip().signals(feats([]), sec_cs())
    assert sig.frame.height == 0 and list(sig.frame.columns) == ["sid", "score"]
    assert sig.excluded == dict.fromkeys(EXCLUSION_REASONS, 0)


def test_rank_tie_break_by_sid_and_input_order_irrelevant() -> None:
    rows = [{"sid": s, "close": 9.0, "sma20_tr": 10.0} for s in ("C", "A", "B")]
    rows.append({"sid": "Z", "close": 8.0, "sma20_tr": 10.0})
    sec = sec_cs("A", "B", "C", "Z")
    a = SmaDip().signals(feats(rows), sec).frame
    b = SmaDip().signals(feats(rows[::-1]), sec.reverse()).frame
    assert a["sid"].to_list() == ["Z", "A", "B", "C"]
    assert a.equals(b)


def test_select_entries_slots_held_pending() -> None:
    sig = pl.DataFrame({"sid": ["A", "B", "C", "D", "E"], "score": [0.8, 0.85, 0.9, 0.91, 0.92]})
    chosen, dropped = select_entries(sig, held={"A", "X"}, pending={"C"}, max_positions=5)
    # held 2 + pending 1 -> 2 slots; A, C excluded -> B, D chosen, E dropped
    assert chosen["sid"].to_list() == ["B", "D"] and dropped == 1
    chosen, dropped = select_entries(sig, held=set("XYZWV"), pending=set(), max_positions=5)
    assert chosen.height == 0 and dropped == 5


def test_strategy_hash_stable_and_sensitive() -> None:
    cfg = EngineConfig()
    h = strategy_hash(SmaDip(), cfg)
    assert h == strategy_hash(SmaDip(), EngineConfig()) and len(h) == 64
    seen = {h}
    for name, value in PARAMS.items():
        new = (
            ("CS", "ETF")
            if name == "universe_types"
            else value + (1 if isinstance(value, int) else 0.01)
        )
        hp = strategy_hash(SmaDip(**{name: new}), cfg)
        assert hp not in seen, name
        seen.add(hp)
    for f in dataclasses.fields(EngineConfig):
        v = getattr(cfg, f.name)
        if isinstance(v, bool):
            new = not v
        elif isinstance(v, int | float):
            new = v + 1
        else:  # cost tiers
            new = v[:-1]
        hc = strategy_hash(SmaDip(), dataclasses.replace(cfg, **{f.name: new}))
        assert hc not in seen, f.name
        seen.add(hc)

    class V2(SmaDip):
        version = "2"

    class RT(SmaDip):
        rule_text = RULE_TEXT + " "

    for cls in (V2, RT):
        hv = strategy_hash(cls(), cfg)
        assert hv not in seen
        seen.add(hv)


def test_cli_strategy_hash(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["strategy", "hash", "sma-dip"]) == 0
    out = capsys.readouterr().out.strip()
    assert out == strategy_hash(REGISTRY["sma-dip"](), EngineConfig())


def test_signals_truncation_invariant_with_future_split_and_dividend() -> None:
    """T-LA: signals and as-of-t raw sma20 at t identical whether or not post-t data exist."""
    from trdl.engine.bars import adjust, features

    sessions = [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(40)]
    t = sessions[25]
    rows = []
    for sid, base in (("DIP", 20.0), ("FLAT", 30.0)):
        for i, d in enumerate(sessions):
            px = base * (1 + 0.01 * (i % 3))
            if sid == "DIP" and i == 25:
                px = base * 0.9
            if sid == "DIP" and i > 30:
                px /= 2  # raw price halves after the 2:1 split on session 31
            rows.append({"sid": sid, "session": d, "open": px, "high": px, "low": px,
                         "close": px, "volume": 2e6})  # fmt: skip
    bars = pl.DataFrame(rows)
    splits = pl.DataFrame(
        {"sid": ["DIP"], "execution_date": [sessions[31]], "split_from": [1.0], "split_to": [2.0]}
    )
    divs = pl.DataFrame({"sid": ["DIP"], "ex_date": [sessions[28]], "cash_amount": [0.5]})
    sec = sec_cs("DIP", "FLAT")

    def at_t(b: pl.DataFrame, sp: pl.DataFrame, dv: pl.DataFrame) -> pl.DataFrame:
        f = features(adjust(b, sp, dv).bars, sessions)
        return f.filter(pl.col("session") == t)

    full = at_t(bars, splits, divs)
    trunc = at_t(bars.filter(pl.col("session") <= t), splits.clear(), divs.clear())
    s_full, s_trunc = SmaDip().signals(full, sec), SmaDip().signals(trunc, sec)
    assert s_full.frame["sid"].to_list() == s_trunc.frame["sid"].to_list() == ["DIP"]
    assert s_full.frame["score"].to_list() == pytest.approx(
        s_trunc.frame["score"].to_list(), rel=1e-12
    )
    # non-vacuous: absolute adjusted level moved, as-of-t raw view did not
    assert full["sma20_tr"][0] != pytest.approx(trunc["sma20_tr"][0])
    assert point_in_time(full)["sma20"].to_list() == pytest.approx(
        point_in_time(trunc)["sma20"].to_list(), rel=1e-12
    )
