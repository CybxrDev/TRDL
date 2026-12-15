"""The hardcoded M1 rule `sma_dip` (spec §9).

universe at t: raw `close > min_price`, raw `adv20_usd > min_adv_usd`, `type ∈ universe_types`,
               identity certain;
entry at t:    `close_tr < dip · sma20_tr` — equivalently `close < dip · sma20` in as-of-t raw
               units (D-025); evaluated as the ratio `close_tr / sma20_tr`, which uses only
               adjusted values dated ≤ t and is therefore lookahead-free;
rank:          `score = close_tr / sma20_tr` ascending, tie-break sid;
exit/size:     static params (§8, §9).

Null or non-finite inputs never signal.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType
from typing import Any

import polars as pl

from trdl.config import EngineConfig
from trdl.strategies.base import (
    ExitParams,
    Signals,
    SizingParams,
    Universe,
    apply_universe,
    default_signals,
    finite,
)

RULE_TEXT = """universe: price > 5 and avg_dollar_volume(20) > 10M
entry:    close < sma(20) * 0.95
exit:     gain > 6% or loss > 3% or held > 5d
size:     fixed fraction 10% of equity, max 10 positions"""


@dataclass(frozen=True)
class SmaDipParams:
    min_price: float = 5.0
    min_adv_usd: float = 10e6
    sma_len: int = 20
    dip: float = 0.95
    take_profit: float = 0.06
    stop_loss: float = 0.03
    max_hold_sessions: int = 5
    position_fraction: float = 0.10
    max_positions: int = 10
    universe_types: tuple[str, ...] = ("CS",)

    def __post_init__(self) -> None:
        if not self.dip > 0:
            raise ValueError("dip must be > 0")
        if not 0 < self.position_fraction <= 1:
            raise ValueError("position_fraction must be in (0, 1]")
        if self.max_positions < 1 or self.max_hold_sessions < 1 or self.sma_len < 1:
            raise ValueError("max_positions, max_hold_sessions, sma_len must be >= 1")
        if not self.universe_types:
            raise ValueError("universe_types must be non-empty")


PARAMS: Mapping[str, Any] = MappingProxyType(asdict(SmaDipParams()))


class SmaDip:
    """`Strategy` implementation of §9. Construct with overrides: `SmaDip(dip=0.9)`."""

    name = "sma_dip"
    version = "1"
    rule_text = RULE_TEXT
    warmup_sessions = 40  # ≥ feature_max_span_sessions − 1 (bars.py left-truncation invariance)

    def __init__(self, **overrides: Any) -> None:
        self.p = replace(SmaDipParams(), **overrides)

    @property
    def params(self) -> Mapping[str, Any]:
        return asdict(self.p)

    def validate(self, cfg: EngineConfig) -> None:
        if cfg.feature_window_bars != self.p.sma_len:
            raise ValueError(
                f"sma_len={self.p.sma_len} but engine features use "
                f"feature_window_bars={cfg.feature_window_bars}"
            )
        if self.warmup_sessions < cfg.feature_max_span_sessions - 1:
            raise ValueError("warmup_sessions shorter than feature_max_span_sessions - 1")

    def universe(self, features_t: pl.DataFrame, securities: pl.DataFrame) -> Universe:
        tradable = (
            finite("close", "adv20_usd")
            & (pl.col("close") > self.p.min_price)
            & (pl.col("adv20_usd") > self.p.min_adv_usd)
        )
        return apply_universe(features_t, securities, tradable, self.p.universe_types)

    def entries(self, features_t: pl.DataFrame) -> pl.DataFrame:
        ok = finite("close_tr", "sma20_tr") & (pl.col("sma20_tr") > 0)
        return (
            features_t.filter(ok)
            .with_columns((pl.col("close_tr") / pl.col("sma20_tr")).alias("score"))
            .filter(pl.col("score") < self.p.dip)
            .select("sid", "score")
        )

    def signals(self, features_t: pl.DataFrame, securities: pl.DataFrame) -> Signals:
        return default_signals(self, features_t, securities)

    def exit_params(self) -> ExitParams:
        return ExitParams(self.p.take_profit, self.p.stop_loss, self.p.max_hold_sessions)

    def sizing(self) -> SizingParams:
        return SizingParams(self.p.position_fraction, self.p.max_positions)
