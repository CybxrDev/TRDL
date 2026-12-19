"""Strategy protocol, point-in-time feature view, entry selection and strategy hash (spec §9).

A strategy is four pure decisions over the features of ONE session t (as of its close):

* **universe** — which sids are tradable at t (raw filters + security reference data);
* **entries** — which universe sids signal at t, each with a `score` (lower = better);
* **exits** — static `ExitParams` (stop/target fractions, time exit);
* **sizing** — static `SizingParams` (fraction of equity per entry, max concurrent positions).

Invariants every implementation must keep (M2's DSL compiles to this same protocol):

* No lookahead: inputs are only `features_t` (rows of a single session, from
  `engine.bars.features`) and `securities` (static reference attributes). Never absolute
  back-adjusted levels (`close_sa`, `close_tr`, `sma20_tr`, `S`, `D` alone): these depend on
  corporate actions after t. Use raw columns, ratios of adjusted columns dated ≤ t, or the
  as-of-t raw view from `point_in_time` (D-025).
* Null / non-finite inputs never produce a signal (a comparison against null is "false").
* Pure and deterministic: no I/O, no clocks, outputs sorted by (`score`, `sid`).
* Held/pending sids and slot limits are portfolio state, applied by the engine through
  `select_entries`, not inside the strategy.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import MISSING, asdict, dataclass, fields
from typing import Any, NamedTuple, Protocol, runtime_checkable

import polars as pl

from trdl.config import HASH_OMIT_IF_DEFAULT, EngineConfig
from trdl.hashing import sha256_json

SIGNAL_SCHEMA: dict[str, pl.DataType] = {"sid": pl.Utf8(), "score": pl.Float64()}
SECURITIES_COLUMNS: tuple[str, ...] = ("sid", "type", "identity_uncertain")
EXCLUSION_REASONS: tuple[str, ...] = ("null_type", "identity_uncertain", "not_in_securities")


@dataclass(frozen=True)
class ExitParams:
    """Exit rules (§8). Fractions are price-only vs `entry_ref`; `None` disables the rule."""

    take_profit: float | None
    stop_loss: float | None
    max_hold_sessions: int | None


@dataclass(frozen=True)
class SizingParams:
    """`target_notional = position_fraction · equity(close t)`; held + pending ≤ max_positions."""

    position_fraction: float
    max_positions: int

    def target_notional(self, equity: float) -> float:
        return self.position_fraction * equity


class Universe(NamedTuple):
    """`sids`: tradable sids at t (sorted). `excluded`: count per reason in `EXCLUSION_REASONS`
    among rows that passed the price/liquidity filters. A sid absent from `securities` counts
    only as `not_in_securities`; a known sid with null type AND uncertain identity counts
    under both `null_type` and `identity_uncertain`."""

    sids: pl.DataFrame
    excluded: dict[str, int]


class Signals(NamedTuple):
    """`frame`: `SIGNAL_SCHEMA`, sorted by (`score`, `sid`) ascending, one row per sid.
    `excluded`: the universe exclusion counts of the session."""

    frame: pl.DataFrame
    excluded: dict[str, int]


@runtime_checkable
class Strategy(Protocol):
    """What the engine needs from a strategy. See module docstring for the invariants."""

    name: str
    version: str
    rule_text: str
    warmup_sessions: int

    @property
    def params(self) -> Mapping[str, Any]: ...

    def validate(self, cfg: EngineConfig) -> None:
        """Raise `ValueError` if the strategy cannot run with the engine's features/config."""
        ...

    def universe(self, features_t: pl.DataFrame, securities: pl.DataFrame) -> Universe: ...

    def entries(self, features_t: pl.DataFrame) -> pl.DataFrame:
        """Scored entry candidates among the given (universe) rows, `SIGNAL_SCHEMA`."""
        ...

    def signals(self, features_t: pl.DataFrame, securities: pl.DataFrame) -> Signals: ...

    def exit_params(self) -> ExitParams: ...

    def sizing(self) -> SizingParams: ...


# --------------------------------------------------------------------------- helpers


def finite(*cols: str) -> pl.Expr:
    """True iff every column is non-null and finite (null → False, never null)."""
    expr = pl.lit(True)
    for c in cols:
        expr = expr & pl.col(c).is_not_null() & pl.col(c).is_finite()
    return expr.fill_null(False)


def point_in_time(features_t: pl.DataFrame) -> pl.DataFrame:
    """Add price indicators in as-of-t raw units (D-025): `x_pit = x_tr · close / close_tr`.

    Adds `sma20` (= sma20_tr in today's raw dollars). Exactly point-in-time: it is a ratio of
    adjusted values dated ≤ t times the raw close of t. Null if any input is null/non-finite.
    """
    ok = finite("close", "close_tr", "sma20_tr") & (pl.col("close_tr") > 0)
    return features_t.with_columns(
        pl.when(ok)
        .then(pl.col("sma20_tr") * pl.col("close") / pl.col("close_tr"))
        .otherwise(None)
        .alias("sma20")
    )


def apply_universe(
    features_t: pl.DataFrame,
    securities: pl.DataFrame,
    tradable: pl.Expr,
    universe_types: Collection[str],
) -> Universe:
    """Generic universe step: raw-feature filter `tradable`, then security type ∈
    `universe_types` and certain identity. Null/missing reference data excludes the sid."""
    sec = securities.select(SECURITIES_COLUMNS).unique("sid", keep="first")
    sec = sec.with_columns(pl.lit(True).alias("_in_sec"))
    df = features_t.filter(tradable.fill_null(False)).join(sec, on="sid", how="left")
    missing = pl.col("_in_sec").is_null()
    null_type = pl.col("type").is_null()
    uncertain = pl.col("identity_uncertain").fill_null(True)
    counts = df.select(
        (null_type & ~missing).sum().alias("null_type"),
        (uncertain & ~missing).sum().alias("identity_uncertain"),
        missing.sum().alias("not_in_securities"),
    ).row(0, named=True)
    keep = ~null_type & pl.col("type").is_in(list(universe_types)) & ~uncertain
    sids = df.filter(keep).select("sid").unique().sort("sid")
    return Universe(sids, {k: int(counts[k]) for k in EXCLUSION_REASONS})


def sort_signals(frame: pl.DataFrame) -> pl.DataFrame:
    """Cast to `SIGNAL_SCHEMA` and sort by (`score`, `sid`) ascending (deterministic rank)."""
    return frame.select(pl.col("sid").cast(pl.Utf8), pl.col("score").cast(pl.Float64)).sort(
        ["score", "sid"]
    )


def default_signals(
    strategy: Strategy, features_t: pl.DataFrame, securities: pl.DataFrame
) -> Signals:
    """universe → entries on universe rows → ranked signals."""
    uni = strategy.universe(features_t, securities)
    rows = features_t.join(uni.sids, on="sid", how="semi")
    return Signals(sort_signals(strategy.entries(rows)), uni.excluded)


def select_entries(
    signals: pl.DataFrame,
    held: Collection[str],
    pending: Collection[str],
    max_positions: int,
) -> tuple[pl.DataFrame, int]:
    """Drop held/pending sids, take the best `max_positions − len(held) − len(pending)` rows.

    Returns (selected rows in rank order, number of eligible signals dropped for lack of slots).
    """
    busy = set(held) | set(pending)
    eligible = sort_signals(signals).filter(~pl.col("sid").is_in(sorted(busy)))
    slots = max(0, max_positions - len(held) - len(pending))
    chosen = eligible.head(slots)
    return chosen, eligible.height - chosen.height


def engine_cfg_for_hash(cfg: Any, omit_if_default: Collection[str] | None = None) -> dict[str, Any]:
    """`asdict(cfg)` minus every field in `omit_if_default` whose value equals its dataclass
    default (spec M7 §1.2, P-M7-1). New `EngineConfig` fields are listed there, so they enter
    the strategy hash only when set to a non-default value; pre-M7 fields never are, so every
    existing `strategy_hash` is unchanged."""
    if omit_if_default is None:
        omit_if_default = HASH_OMIT_IF_DEFAULT
    out = asdict(cfg)
    for f in fields(cfg):
        if f.name not in omit_if_default:
            continue
        if f.default is not MISSING:
            default = f.default
        elif f.default_factory is not MISSING:
            default = f.default_factory()
        else:
            continue  # no default: always hashed
        if getattr(cfg, f.name) == default:
            del out[f.name]
    return out


def strategy_hash(strategy: Strategy, engine_cfg: EngineConfig) -> str:
    """`sha256(canonical_json({name, version, rule_text, params, engine_cfg}))` (§9, D-006);
    `engine_cfg` is serialised by `engine_cfg_for_hash`."""
    return sha256_json(
        {
            "name": strategy.name,
            "version": strategy.version,
            "rule_text": strategy.rule_text,
            "params": dict(strategy.params),
            "engine_cfg": engine_cfg_for_hash(engine_cfg),
        }
    )
