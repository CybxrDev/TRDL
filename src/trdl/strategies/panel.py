"""Strategy protocol v2: vectorised panel strategies (spec M2 §8.1).

A `PanelStrategy` computes all its decisions for a whole year chunk at once: `prepare(chunk,
ctx)` returns one `PANEL_COLUMNS` row per input (sid, session) row, sorted by (session, sid).
Static exit / sizing / portfolio rules come from `exit_spec`, `sizing_spec`, `portfolio_spec`.

Invariants every implementation must keep:

* **No lookahead.** The row of session t depends only on chunk rows dated ≤ t (and PIT
  attributes valid at t). Price-valued outputs (`stop_dist`, …) are raw $ as of t (D-025).
* **Warmup never signals.** Rows before `ctx.first_signal_session` have `u = c = e = x =
  false` (and null `score`, `u_excl`).
* **Pure, deterministic, row-count preserving.** No I/O, no clocks; output keys equal input
  keys; `c ⇒ u`, `e ⇒ c`, `c ⇒ score` finite, `u_excl` only on non-universe rows.

M1 strategies (`base.Strategy`) keep working unchanged: `as_panel(strategy)` wraps one in a
`LegacyPanelAdapter` that calls `universe` / `signals` once per session (slow, exact). The M1
`strategy_hash` of the adapter equals that of the wrapped strategy.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import polars as pl

from trdl.config import EngineConfig
from trdl.strategies.base import (
    EXCLUSION_REASONS,
    SECURITIES_COLUMNS,
    Strategy,
    sort_signals,
)

if TYPE_CHECKING:
    from trdl.dsl.indicators.events import EventProvider

PANEL_COLUMNS: dict[str, pl.DataType] = {
    "sid": pl.Utf8(),
    "session": pl.Date(),
    "u": pl.Boolean(),  # universe member at t
    "u_excl": pl.Utf8(),  # null | one of EXCLUSION_REASONS (passed `where`, excluded by attrs)
    "c": pl.Boolean(),  # candidate at t: u ∧ entry.when (before top-N)
    "e": pl.Boolean(),  # entry candidate at t: c ∧ within top-N by score
    "score": pl.Float64(),  # lower = better; null unless c
    "x": pl.Boolean(),  # stateless part of exit.when at t
    "stop_dist": pl.Float64(),  # raw $ at t (price-form exits) or null
    "target_dist": pl.Float64(),
    "trail_dist": pl.Float64(),
    "size_frac": pl.Float64(),  # target_vol fraction at t or null
    "max_hold": pl.Int32(),  # per-row override (null = ExitSpec.max_hold)
}
FLAG_COLUMNS: tuple[str, ...] = ("u", "c", "e", "x")
KEY_COLUMNS: tuple[str, ...] = ("session", "sid")

Direction = Literal["long", "short"]
Rebalance = Literal["daily", "weekly", "monthly"]
SizingKind = Literal["fixed", "equal", "risk", "target_vol"]

# --------------------------------------------------------------------------- validation helpers


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _pos_finite(name: str, v: float | None, *, upper: float | None = None) -> None:
    """None, or a finite number > 0 (and ≤ `upper` if given)."""
    if v is None:
        return
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {v!r}")
    if upper is not None and v > upper:
        raise ValueError(f"{name} must be ≤ {upper}, got {v!r}")


def _pos_int(name: str, v: int | None) -> None:
    if v is not None and (not _is_int(v) or v < 1):
        raise ValueError(f"{name} must be an integer ≥ 1, got {v!r}")


def _bools(obj: object, *names: str) -> None:
    for n in names:
        if not isinstance(getattr(obj, n), bool):
            raise ValueError(f"{n} must be a bool")


# --------------------------------------------------------------------------- specs


@dataclass(frozen=True)
class ExitSpec:
    """Static exit rules (§3.3, §9.2). `*_pct` are fractions of `entry_ref`; `uses_*_dist` say
    the price-form distance is read (frozen at signal) from the panel column of the same name.
    A leg is either pct or dist, never both. `max_hold` = sessions (P-8: exit signalled at the
    close where `held` reaches it). `uses_x`: panel `x` is a close exit; `has_state_exit`:
    `state_exit` must be called. "At least one rule" is enforced by the DSL checker (E307)."""

    stop_pct: float | None = None
    target_pct: float | None = None
    trail_pct: float | None = None
    uses_stop_dist: bool = False
    uses_target_dist: bool = False
    uses_trail_dist: bool = False
    max_hold: int | None = None
    uses_x: bool = False
    has_state_exit: bool = False

    def __post_init__(self) -> None:
        _bools(self, "uses_stop_dist", "uses_target_dist", "uses_trail_dist", "uses_x")
        _bools(self, "has_state_exit")
        for leg in ("stop", "target", "trail"):
            pct = getattr(self, f"{leg}_pct")
            _pos_finite(f"{leg}_pct", pct)
            if pct is not None and getattr(self, f"uses_{leg}_dist"):
                raise ValueError(f"{leg}: give either {leg}_pct or uses_{leg}_dist, not both")
        _pos_int("max_hold", self.max_hold)


@dataclass(frozen=True)
class SizingSpec:
    """Entry sizing (§3.4). `fixed`: `fraction` of equity (required). `equal`: 1/max_positions
    (`fraction` optional, the resolved value). `risk`: `risk` fraction of equity per stop
    distance (required). `target_vol`: per-row `size_frac` column; `fraction` optional (the
    target volatility, informational). All forms are capped by `PortfolioSpec.max_position`."""

    kind: SizingKind
    fraction: float | None = None
    risk: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("fixed", "equal", "risk", "target_vol"):
            raise ValueError(f"unknown sizing kind {self.kind!r}")
        if self.kind == "target_vol":
            _pos_finite("fraction", self.fraction)
        else:
            _pos_finite("fraction", self.fraction, upper=1.0)
        _pos_finite("risk", self.risk, upper=1.0)
        if self.kind == "fixed" and self.fraction is None:
            raise ValueError("sizing 'fixed' needs fraction")
        if self.kind == "risk" and (self.risk is None or self.fraction is not None):
            raise ValueError("sizing 'risk' needs risk and no fraction")
        if self.kind != "risk" and self.risk is not None:
            raise ValueError(f"sizing {self.kind!r} takes no risk")


@dataclass(frozen=True)
class PortfolioSpec:
    """Portfolio rules (§3.5). Defaults are the DSL defaults; `max_position=None` resolves to
    `min(1, max(1/max_positions, 0.10))`, `hold_rank=None` to `top_n`. `top_n` is required when
    `rebalance` ≠ daily. `max_new_per_day=None` / `max_gross=None` = unlimited."""

    direction: Direction = "long"
    max_positions: int = 10
    max_position: float | None = None
    rebalance: Rebalance = "daily"
    top_n: int | None = None
    hold_rank: int | None = None
    max_new_per_day: int | None = None
    max_gross: float | None = 1.0
    benchmark: str = "SPY"

    def __post_init__(self) -> None:
        if self.direction not in ("long", "short"):
            raise ValueError(f"direction must be long|short, got {self.direction!r}")
        if self.rebalance not in ("daily", "weekly", "monthly"):
            raise ValueError(f"rebalance must be daily|weekly|monthly, got {self.rebalance!r}")
        _pos_int("max_positions", self.max_positions)
        if self.max_positions is None:
            raise ValueError("max_positions is required")
        if self.max_position is None:
            default = min(1.0, max(1.0 / self.max_positions, 0.10))
            object.__setattr__(self, "max_position", default)
        _pos_finite("max_position", self.max_position, upper=1.0)
        _pos_int("top_n", self.top_n)
        _pos_int("hold_rank", self.hold_rank)
        _pos_int("max_new_per_day", self.max_new_per_day)
        _pos_finite("max_gross", self.max_gross)
        if self.rebalance != "daily" and self.top_n is None:
            raise ValueError(f"rebalance {self.rebalance!r} needs top_n")
        if self.hold_rank is not None and self.top_n is None:
            raise ValueError("hold_rank needs top_n")
        if self.hold_rank is None and self.top_n is not None:
            object.__setattr__(self, "hold_rank", self.top_n)
        if not isinstance(self.benchmark, str) or not self.benchmark:
            raise ValueError("benchmark must be a non-empty ticker")


@dataclass(frozen=True)
class PanelContext:
    """`sessions`: the chunk's data calendar (strictly increasing, warmup included).
    `first_signal_session` ∈ sessions: earlier rows are warmup and never signal.
    `event_provider`: source for event predicates (None ⇒ rules using events fail)."""

    sessions: tuple[dt.date, ...]
    first_signal_session: dt.date
    event_provider: EventProvider | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sessions", tuple(self.sessions))
        if not self.sessions:
            raise ValueError("sessions must be non-empty")
        for s in (*self.sessions, self.first_signal_session):
            if not isinstance(s, dt.date) or isinstance(s, dt.datetime):
                raise ValueError(f"sessions must be dates, got {s!r}")
        if any(a >= b for a, b in zip(self.sessions, self.sessions[1:], strict=False)):
            raise ValueError("sessions must be strictly increasing")
        if self.first_signal_session not in self.sessions:
            raise ValueError("first_signal_session must be one of sessions")
        if self.event_provider is not None and not callable(
            getattr(self.event_provider, "flags", None)
        ):
            raise ValueError("event_provider must implement flags(kind, args, keys)")


# --------------------------------------------------------------------------- protocol


@runtime_checkable
class PanelStrategy(Protocol):
    """What the v2 engine needs from a strategy. See module docstring for the invariants."""

    name: str
    version: str
    rule_text: str
    warmup_sessions: int

    @property
    def params(self) -> Mapping[str, Any]: ...

    def validate(self, cfg: EngineConfig) -> None:
        """Raise `ValueError` if the strategy cannot run with the engine's features/config."""
        ...

    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        """`PANEL_COLUMNS`, one row per chunk row, sorted by (session, sid)."""
        ...

    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        """Boolean per `held` row (null → false), or None when there is no stateful exit."""
        ...

    def exit_spec(self) -> ExitSpec: ...

    def sizing_spec(self) -> SizingSpec: ...

    def portfolio_spec(self) -> PortfolioSpec: ...


# --------------------------------------------------------------------------- helpers


def empty_panel() -> pl.DataFrame:
    return pl.DataFrame(schema=PANEL_COLUMNS)


def quiet_rows(keys: pl.DataFrame) -> pl.DataFrame:
    """`PANEL_COLUMNS` rows for `keys` (sid, session) that never signal: flags false, rest null."""
    return keys.select(
        pl.col("sid").cast(pl.Utf8),
        pl.col("session").cast(pl.Date),
        *[pl.lit(False).alias(c) if c in FLAG_COLUMNS else pl.lit(None).alias(c)
          for c in PANEL_COLUMNS if c not in ("sid", "session")],
    ).cast(PANEL_COLUMNS)  # fmt: skip


def hash_score(sid: str, session: dt.date) -> float:
    """P-6 tie-break score: `sha256(sid ‖ "|" ‖ session.isoformat())` → float in [0, 1).

    The top 53 bits of the digest are used, so the value is exact in a float64 and stable
    across platforms and runs. Not sid-ordered (avoids alphabetical selection bias)."""
    digest = hashlib.sha256(f"{sid}|{session.isoformat()}".encode()).digest()
    return (int.from_bytes(digest[:8], "big") >> 11) / float(1 << 53)


def hash_scores(keys: pl.DataFrame) -> pl.Series:
    """`hash_score` for each (sid, session) row of `keys`, as Float64 named `score`.
    Python-level hashing: apply to candidate rows only, not to the full panel."""
    vals = [hash_score(s, d) for s, d in zip(keys["sid"], keys["session"], strict=True)]
    return pl.Series("score", vals, dtype=pl.Float64)


def validate_panel(
    panel: pl.DataFrame,
    chunk: pl.DataFrame | None = None,
    ctx: PanelContext | None = None,
) -> None:
    """Raise `ValueError` unless `panel` satisfies the §8.1 contract.

    Checks: exact schema (names, order, dtypes); unique (sid, session) sorted by (session,
    sid); flags non-null; `c ⇒ u`, `e ⇒ c`; `c ⇒ score` finite; `u_excl` ∈ EXCLUSION_REASONS
    and only on non-universe rows. With `chunk`: same keys (row-count preserving). With `ctx`:
    warmup rows (session < first_signal_session) never signal and sessions ∈ ctx.sessions.
    """
    if dict(panel.schema) != PANEL_COLUMNS:
        raise ValueError(f"panel schema {dict(panel.schema)} != PANEL_COLUMNS")
    keys = panel.select(KEY_COLUMNS)
    if keys.is_duplicated().any():
        raise ValueError("panel has duplicate (sid, session) rows")
    if not keys.equals(keys.sort(KEY_COLUMNS)):
        raise ValueError("panel must be sorted by (session, sid)")
    if panel.select(pl.any_horizontal(pl.col(*FLAG_COLUMNS).is_null()).any()).item():
        raise ValueError("flags u, c, e, x must be non-null")
    bad = panel.filter(
        (pl.col("c") & ~pl.col("u"))
        | (pl.col("e") & ~pl.col("c"))
        | (pl.col("c") & ~(pl.col("score").is_not_null() & pl.col("score").is_finite()))
        | (pl.col("u_excl").is_not_null() & pl.col("u"))
        | ~pl.col("u_excl").is_in(list(EXCLUSION_REASONS)).fill_null(True)
    )
    if bad.height:
        raise ValueError(f"panel violates c⇒u, e⇒c, c⇒score, u_excl rules:\n{bad.head(5)}")
    if chunk is not None:
        want = chunk.select(pl.col("session").cast(pl.Date), pl.col("sid").cast(pl.Utf8))
        if panel.height != chunk.height or not keys.equals(want.sort(KEY_COLUMNS)):
            raise ValueError(f"panel rows ({panel.height}) do not match chunk ({chunk.height})")
    if ctx is not None:
        if not panel["session"].is_in(list(ctx.sessions)).all():
            raise ValueError("panel has sessions outside ctx.sessions")
        warm = panel.filter(
            (pl.col("session") < ctx.first_signal_session) & pl.any_horizontal(*FLAG_COLUMNS)
        )
        if warm.height:
            raise ValueError(f"warmup rows signal:\n{warm.head(5)}")


# --------------------------------------------------------------------------- M1 adapter

_ATTR_COLUMNS = tuple(c for c in SECURITIES_COLUMNS if c != "sid")


class LegacyPanelAdapter:
    """`PanelStrategy` view of an M1 `Strategy` (per-session calls; slow, exact).

    Per signal session t: `u` = `strategy.universe(...)` membership, `c = e` = membership in
    `strategy.signals(...)` with its `score` (M1 has no top-N), `x` false, distances /
    `size_frac` / `max_hold` null. Security attributes come from `securities` if given (exact
    M1 semantics incl. `not_in_securities`), else from the chunk's PIT `type`,
    `identity_uncertain` columns. `u_excl` (one reason per row, priority not_in_securities >
    null_type > identity_uncertain) marks rows passing the strategy's raw filter but excluded
    by attributes; the raw filter is probed by re-running `universe` with clean attributes of
    an allowed type. M1 counts a row with null type AND uncertain identity under both reasons.
    """

    def __init__(self, strategy: Strategy, securities: pl.DataFrame | None = None) -> None:
        self.strategy = strategy
        self.securities = None if securities is None else securities.select(SECURITIES_COLUMNS)
        self.name = strategy.name
        self.version = strategy.version
        self.rule_text = strategy.rule_text
        self.warmup_sessions = strategy.warmup_sessions

    @property
    def params(self) -> Mapping[str, Any]:
        return self.strategy.params

    def validate(self, cfg: EngineConfig) -> None:
        self.strategy.validate(cfg)

    def prepare(self, chunk: pl.DataFrame, ctx: PanelContext) -> pl.DataFrame:
        missing = {"sid", "session"} - set(chunk.columns)
        if self.securities is None:
            missing |= set(_ATTR_COLUMNS) - set(chunk.columns)
        if missing:
            raise ValueError(f"chunk lacks columns {sorted(missing)}")
        base = chunk.sort(KEY_COLUMNS)
        if base.select(KEY_COLUMNS).is_duplicated().any():
            raise ValueError("chunk has duplicate (sid, session) rows")
        pieces = [empty_panel()]
        for part in base.partition_by("session", maintain_order=True):
            session = part["session"][0]
            if session < ctx.first_signal_session:
                pieces.append(quiet_rows(part))
            else:
                pieces.append(self._session(part))
        return pl.concat(pieces, how="vertical")

    def _session(self, part: pl.DataFrame) -> pl.DataFrame:
        feats = part.drop([c for c in _ATTR_COLUMNS if c in part.columns])
        secs = self.securities if self.securities is not None else part.select(SECURITIES_COLUMNS)
        uni = self.strategy.universe(feats, secs)
        sig = sort_signals(self.strategy.signals(feats, secs).frame)
        u_set = uni.sids.select(pl.col("sid").cast(pl.Utf8))
        out = (
            quiet_rows(part)
            .drop("score")
            .join(sig, on="sid", how="left", maintain_order="left")
            .with_columns(
                pl.col("sid").is_in(u_set["sid"].implode()).alias("u"),
                pl.col("score").is_not_null().alias("c"),
                pl.col("score").is_not_null().alias("e"),
            )
        )
        reason = self._attr_reasons(feats, secs)
        if reason.is_not_null().any():
            passed = self._passed_filter(feats, secs, u_set)
            mask = feats["sid"].is_in(passed.implode())
            reason = pl.DataFrame({"m": mask, "r": reason}).select(pl.when("m").then("r"))
            out = out.with_columns(u_excl=reason.to_series())
        return out.select(list(PANEL_COLUMNS)).cast(PANEL_COLUMNS)

    @staticmethod
    def _attr_reasons(feats: pl.DataFrame, secs: pl.DataFrame) -> pl.Series:
        """Per row: the attribute reason that excludes it (null if attributes are fine)."""
        sec = secs.unique("sid", keep="first").with_columns(pl.lit(True).alias("_in_sec"))
        df = feats.select("sid").join(sec, on="sid", how="left", maintain_order="left")
        return df.select(
            pl.when(pl.col("_in_sec").is_null())
            .then(pl.lit("not_in_securities"))
            .when(pl.col("type").is_null())
            .then(pl.lit("null_type"))
            .when(pl.col("identity_uncertain").fill_null(True))
            .then(pl.lit("identity_uncertain"))
            .otherwise(None)
            .alias("u_excl")
        ).to_series()

    def _passed_filter(
        self, feats: pl.DataFrame, secs: pl.DataFrame, u_set: pl.DataFrame
    ) -> pl.Series:
        """Sids passing the strategy's raw filter: re-run `universe` with every sid given the
        same clean attributes (type T, certain identity) for candidate types T, first one that
        is allowed wins. Empty if no allowed type is known."""
        first_u = secs.join(u_set, on="sid", how="semi")["type"].drop_nulls().head(1)
        declared = self.strategy.params.get("universe_types", ())
        types = _unique([*first_u, *declared, *secs["type"].drop_nulls().unique().sort()])
        for t in types:
            probe = feats.select(
                pl.col("sid"),
                pl.lit(t, dtype=pl.Utf8).alias("type"),
                pl.lit(False).alias("identity_uncertain"),
            )
            sids = self.strategy.universe(feats, probe).sids["sid"]
            if sids.len():
                return sids
        return pl.Series("sid", [], dtype=pl.Utf8)

    def state_exit(self, held: pl.DataFrame) -> pl.Series | None:
        return None

    def exit_spec(self) -> ExitSpec:
        p = self.strategy.exit_params()
        return ExitSpec(
            stop_pct=p.stop_loss, target_pct=p.take_profit, max_hold=p.max_hold_sessions
        )

    def sizing_spec(self) -> SizingSpec:
        return SizingSpec("fixed", fraction=self.strategy.sizing().position_fraction)

    def portfolio_spec(self) -> PortfolioSpec:
        """M1 semantics: long, daily, no top-N, no per-day/gross caps; the position cap equals
        the fixed fraction so it never binds."""
        s = self.strategy.sizing()
        return PortfolioSpec(
            max_positions=s.max_positions,
            max_position=s.position_fraction,
            max_gross=None,
        )


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


def as_panel(
    strategy: Strategy | PanelStrategy, securities: pl.DataFrame | None = None
) -> PanelStrategy:
    """Return a `PanelStrategy`: panel strategies unchanged, M1 strategies wrapped in a
    `LegacyPanelAdapter` (optionally with an M1 `securities` frame for exact M1 attributes)."""
    if isinstance(strategy, PanelStrategy):
        if securities is not None:
            raise ValueError("securities only applies to M1 strategies")
        return strategy
    if isinstance(strategy, Strategy):
        return LegacyPanelAdapter(strategy, securities)
    raise TypeError(f"not a Strategy or PanelStrategy: {type(strategy).__name__}")
