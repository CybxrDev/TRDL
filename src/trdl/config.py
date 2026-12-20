"""Settings (paths, secrets) and EngineConfig defaults.

Invariants:
- Secret values never appear in `repr`/`str`/`format`, in `Settings.describe()`, or in any
  exception raised here. Only `Secret.reveal()` returns the value.
- Precedence: process environment > `.env` file > defaults. The `.env` file is parsed with
  `dotenv_values`; its values are never injected into `os.environ`.
- Nothing may be written under `raw_root` (`ensure_writable` raises `RawRootWriteError`).
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

DEFAULT_SEC_USER_AGENT = "TRDL-research-bot example@example.com"
SEC_MAX_RPS_DEFAULT = 8.0  # 20 % below SEC's published 10 req/s (M4 spec §1)
SEC_MAX_RPS_CEILING = 10.0  # hard ceiling enforced in code
MIN_FREE_GIB_DEFAULT = 20.0  # disk floor (D-053)
MINUTE_CACHE_GIB_DEFAULT = 6.0  # minute cache LRU cap (P-M5-3)
_UA_SHAPE = re.compile(r"^\S.*\s\S+@\S+\.\S+$")
LEGACY_API_SUBDIR = Path("legacy/massive-api")


class ConfigError(Exception):
    """Invalid or missing configuration. Messages name variables, never their values."""


class RawRootWriteError(Exception):
    """Attempted write under the read-only raw data root."""


class Secret:
    """Opaque wrapper for a secret string. Only `reveal()` exposes the value."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("Secret value must be a str")
        object.__setattr__(self, "_value", value)

    def reveal(self) -> str:
        return self._value

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("Secret is immutable")

    def __repr__(self) -> str:
        return "Secret(***)"

    __str__ = __repr__

    def __format__(self, spec: str) -> str:
        return "Secret(***)"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Secret) and other._value == self._value

    def __hash__(self) -> int:
        return hash(("Secret", self._value))

    def __reduce__(self) -> Any:
        raise TypeError("Secret cannot be pickled")

    def __bool__(self) -> bool:
        return bool(self._value)


def find_project_root(start: Path | None = None) -> Path:
    """Nearest ancestor of `start` (default: this file) containing `pyproject.toml`."""
    candidates = [start] if start is not None else [Path(__file__), Path.cwd()]
    for c in candidates:
        p = c.resolve()
        for d in (p, *p.parents):
            if (d / "pyproject.toml").is_file():
                return d
    raise ConfigError("could not locate project root (no pyproject.toml found)")


def ensure_writable(path: Path, raw_root: Path) -> Path:
    """Return `path` resolved; raise `RawRootWriteError` if it is at or under `raw_root`.

    Both paths are resolved (symlinks followed), so a symlink pointing into the raw root is
    caught too.
    """
    target = Path(path).expanduser().resolve()
    root = Path(raw_root).expanduser().resolve()
    if target == root or target.is_relative_to(root):
        raise RawRootWriteError(f"refusing to write under raw_root: {target}")
    return target


@dataclass(frozen=True)
class Settings:
    """Resolved paths and credentials. Build with `load_settings()`."""

    raw_root: Path
    project_root: Path
    data_dir: Path
    api_sources: tuple[Path, ...]
    massive_api_key: Secret | None = field(default=None, repr=False)
    massive_s3_access_key: Secret | None = field(default=None, repr=False)
    massive_s3_secret_key: Secret | None = field(default=None, repr=False)
    sec_user_agent: str = DEFAULT_SEC_USER_AGENT
    sec_user_agent_set: bool = False  # True only if SEC_USER_AGENT came from env/.env
    sec_max_rps: float = SEC_MAX_RPS_DEFAULT
    min_free_gib: float = MIN_FREE_GIB_DEFAULT
    minute_cache_gib: float = MINUTE_CACHE_GIB_DEFAULT

    def ensure_writable(self, path: Path) -> Path:
        return ensure_writable(path, self.raw_root)

    @property
    def legacy_api_source(self) -> Path:
        """Old cached API pages (read-only; cross-check only, D-036)."""
        return self.raw_root / LEGACY_API_SUBDIR

    def describe(self) -> dict[str, str | list[str]]:
        """Non-secret fields as strings; secrets reported only as 'set' / 'missing'."""

        def state(s: Secret | None) -> str:
            return "set" if s else "missing"

        return {
            "raw_root": str(self.raw_root),
            "project_root": str(self.project_root),
            "data_dir": str(self.data_dir),
            "api_sources": [str(p) for p in self.api_sources],
            "sec_user_agent": self.sec_user_agent,
            "sec_max_rps": str(self.sec_max_rps),
            "min_free_gib": str(self.min_free_gib),
            "minute_cache_gib": str(self.minute_cache_gib),
            "massive_api_key": state(self.massive_api_key),
            "massive_s3_access_key": state(self.massive_s3_access_key),
            "massive_s3_secret_key": state(self.massive_s3_secret_key),
        }


def _secret(values: Mapping[str, str | None], key: str) -> Secret | None:
    v = values.get(key)
    return Secret(v) if v else None


def load_settings(
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
    project_root: Path | None = None,
) -> Settings:
    """Build `Settings` from process env > `.env` > defaults.

    `env_file` defaults to `$TRDL_ENV_FILE` (process env only) else `<project_root>/.env`;
    a missing file is fine. `environ` defaults to `os.environ` (tests pass a dict). `.env`
    values are read, never exported to `os.environ`.
    """
    root = (project_root or find_project_root()).resolve()
    env = os.environ if environ is None else environ
    if env_file is not None:
        path = env_file
    elif env.get("TRDL_ENV_FILE"):
        path = Path(env["TRDL_ENV_FILE"]).expanduser()
    else:
        path = root / ".env"
    file_values: dict[str, str | None] = dict(dotenv_values(path)) if path.is_file() else {}
    merged: dict[str, str | None] = {**file_values, **dict(env)}

    raw = merged.get("TRDL_RAW_ROOT")
    if not raw:
        raise ConfigError("TRDL_RAW_ROOT is not set (env or .env)")
    raw_root = Path(raw).expanduser().resolve()
    if not raw_root.is_dir():
        raise ConfigError("TRDL_RAW_ROOT does not point to an existing directory")

    data_override = merged.get("TRDL_DATA_DIR")
    data_dir = Path(data_override).expanduser().resolve() if data_override else root / "data"
    try:
        ensure_writable(data_dir, raw_root)
    except RawRootWriteError:
        raise ConfigError("TRDL_DATA_DIR must not be inside TRDL_RAW_ROOT") from None

    src_override = merged.get("TRDL_API_SOURCES")
    if src_override:
        api_sources = tuple(
            Path(p).expanduser().resolve() for p in src_override.split(os.pathsep) if p
        )
    else:
        # D-036: data/raw_api only; the legacy cache is an opt-in cross-check, never merged.
        api_sources = (data_dir / "raw_api",)

    return Settings(
        raw_root=raw_root,
        project_root=root,
        data_dir=data_dir,
        api_sources=api_sources,
        massive_api_key=_secret(merged, "MASSIVE_API_KEY"),
        massive_s3_access_key=_secret(merged, "MASSIVE_S3_ACCESS_KEY"),
        massive_s3_secret_key=_secret(merged, "MASSIVE_S3_SECRET_KEY"),
        sec_user_agent=merged.get("SEC_USER_AGENT") or DEFAULT_SEC_USER_AGENT,
        sec_user_agent_set=bool(merged.get("SEC_USER_AGENT")),
        sec_max_rps=_float(merged, "TRDL_SEC_MAX_RPS", SEC_MAX_RPS_DEFAULT),
        min_free_gib=_float(merged, "TRDL_MIN_FREE_GIB", MIN_FREE_GIB_DEFAULT),
        minute_cache_gib=_float(merged, "TRDL_MINUTE_CACHE_GIB", MINUTE_CACHE_GIB_DEFAULT),
    )


def _float(values: Mapping[str, str | None], key: str, default: float) -> float:
    v = values.get(key)
    if not v:
        return default
    try:
        return float(v)
    except ValueError:
        raise ConfigError(f"{key} must be a number") from None


def sec_user_agent(settings: Settings) -> str:
    """The SEC `User-Agent`, validated (M4 spec §1 rule 1, D-015).

    Raises `ConfigError` (without echoing the value) if `SEC_USER_AGENT` was not set in env/.env,
    or lacks a name part and an e-mail address.
    """
    if not settings.sec_user_agent_set:
        raise ConfigError(
            "SEC_USER_AGENT is not set (env or .env); the SEC client refuses to start"
        )
    ua = settings.sec_user_agent.strip()
    if not _UA_SHAPE.match(ua):
        raise ConfigError("SEC_USER_AGENT is malformed (need '<name> <email>')")
    return ua


# ---------------------------------------------------------------------------------------------
# Engine configuration (spec §6–§10, D-008..D-012, D-019). Serialized into the strategy hash and
# the run log via `EngineConfig.to_dict()` + `hashing.canonical_json`.
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CostTier:
    """Liquidity tier: applies when `mdv20_usd >= min_mdv20_usd` (highest matching tier wins)."""

    name: str
    min_mdv20_usd: float
    half_spread_bps: float
    slippage_bps: float


DEFAULT_COST_TIERS: tuple[CostTier, ...] = (
    CostTier("T1", 100e6, 3.0, 2.0),
    CostTier("T2", 25e6, 6.0, 4.0),
    CostTier("T3", 10e6, 12.0, 8.0),
    CostTier("T4", 2e6, 25.0, 15.0),
    CostTier("T5", 0.5e6, 50.0, 30.0),
    CostTier("T6", 0.0, 100.0, 50.0),  # also used when mdv20_usd is null
)


@dataclass(frozen=True)
class EngineConfig:
    """All engine knobs with spec defaults. Cost tiers are assumptions (no quotes; D-016)."""

    # Portfolio (§9, D-019g)
    initial_cash: float = 100_000.0
    # Features / adjustment (§6)
    warmup_sessions: int = 40
    feature_window_bars: int = 20
    feature_max_span_sessions: int = 30
    dividend_min_factor: float = 0.5  # f_X <= this -> dividend not applied, flagged
    # Costs (§7, D-008)
    costs_enabled: bool = True
    cost_tiers: tuple[CostTier, ...] = DEFAULT_COST_TIERS
    half_tick_usd: float = 0.005
    impact_coeff_bps: float = 100.0
    commission_per_share: float = 0.005
    commission_min: float = 1.0
    commission_max_frac: float = 0.01
    sell_fee_bps: float = 0.3
    # Fills (§8, D-010)
    max_participation: float = 0.01
    # Delisting (§10, D-011, D-019d)
    stale_exit_sessions: int = 10
    haircut_cash_buyout: float = 0.0
    haircut_stock_merger: float = 0.0
    haircut_unknown: float = 0.30
    haircut_failure: float = 1.0
    haircut_unknown_sensitivity: float = 1.0  # reported sensitivity line: unknown = -100 %
    # Shorts (M2 §9.4, P-4). All assumptions (no borrow/locate data), labelled in every report.
    # Annual borrow rate by cost tier at the signal session; a tier not listed is not shortable.
    borrow_rates: tuple[tuple[str, float], ...] = (
        ("T1", 0.005),
        ("T2", 0.01),
        ("T3", 0.03),
        ("T4", 0.08),
    )
    short_min_price: float = 5.0  # raw close at signal below this -> not shortable
    short_cover_mult_unknown: float = 1.30  # unknown short delisting: cover at last close x 1.30
    short_cover_mult_unknown_sensitivity: float = 2.0  # reported sensitivity line for shorts
    short_margin_max_ratio: float = 2.0  # short value > this x equity at a close -> margin call
    # Next-close execution (M7 §7, P-M7-6): close-fill entries <= this x ADV20 (assumption).
    close_participation: float = 0.005

    def delist_haircut(self, delist_class: str) -> float:
        """Haircut for a delisting class (`cash_buyout|stock_merger|failure|unknown`)."""
        table = {
            "cash_buyout": self.haircut_cash_buyout,
            "stock_merger": self.haircut_stock_merger,
            "failure": self.haircut_failure,
            "unknown": self.haircut_unknown,
        }
        if delist_class not in table:
            raise ValueError(f"unknown delisting class: {delist_class!r}")
        return table[delist_class]

    def borrow_rate(self, tier: str) -> float | None:
        """Annual borrow rate of a cost tier; `None` = not shortable (M2 §9.4)."""
        return dict(self.borrow_rates).get(tier)

    def short_cover_mult(self, delist_class: str) -> float:
        """Multiple of the last close at which a short is covered on a delisting/stale exit
        (D-011/D-019d mirrored, M2 §9.4): buyout/merger 1.0, failure 0.0 (cover at 0),
        unknown `short_cover_mult_unknown` (pessimistic for shorts)."""
        if delist_class == "unknown":
            return self.short_cover_mult_unknown
        return 1.0 - self.delist_haircut(delist_class)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------------------------
# Engine-config hash stability (spec M7 §1.2, P-M7-1). `strategies.base.engine_cfg_for_hash`
# drops every field listed in `HASH_OMIT_IF_DEFAULT` whose value equals its dataclass default,
# so adding a field never moves an existing `strategy_hash`.
# ---------------------------------------------------------------------------------------------

#: The `EngineConfig` fields as of the pre-M7 golden capture. Never listed below.
PRE_M7_FIELDS: frozenset[str] = frozenset(
    {
        "initial_cash", "warmup_sessions", "feature_window_bars", "feature_max_span_sessions",
        "dividend_min_factor", "costs_enabled", "cost_tiers", "half_tick_usd",
        "impact_coeff_bps", "commission_per_share", "commission_min", "commission_max_frac",
        "sell_fee_bps", "max_participation", "stale_exit_sessions", "haircut_cash_buyout",
        "haircut_stock_merger", "haircut_unknown", "haircut_failure",
        "haircut_unknown_sensitivity", "borrow_rates", "short_min_price",
        "short_cover_mult_unknown", "short_cover_mult_unknown_sensitivity",
        "short_margin_max_ratio",
    }
)  # fmt: skip
#: Every field M7 adds to `EngineConfig` (register here when adding one).
M7_FIELDS: frozenset[str] = frozenset({"close_participation"})
#: Fields omitted from the strategy hash while they equal their default. Must cover M7_FIELDS.
HASH_OMIT_IF_DEFAULT: frozenset[str] = frozenset({"close_participation"})


def check_hash_omit(
    field_names: frozenset[str] | set[str],
    m7_fields: frozenset[str],
    omit: frozenset[str],
    pre_m7: frozenset[str] = PRE_M7_FIELDS,
) -> None:
    """Raise `RuntimeError` unless the hash-omission registry is consistent:

    * every field not in `pre_m7` is registered in `m7_fields` (and vice versa);
    * every M7 field is listed in `omit` (else its default would move every hash);
    * no pre-M7 field is listed in `omit` (that would silently change what old hashes mean).
    """
    fields_ = frozenset(field_names)
    new = fields_ - pre_m7
    if new != m7_fields:
        raise RuntimeError(
            f"EngineConfig fields not registered in M7_FIELDS: {sorted(new - m7_fields)}; "
            f"M7_FIELDS not on EngineConfig: {sorted(m7_fields - new)}"
        )
    if missing := sorted(m7_fields - omit):
        raise RuntimeError(f"M7 EngineConfig fields missing from HASH_OMIT_IF_DEFAULT: {missing}")
    if bad := sorted(omit & pre_m7):
        raise RuntimeError(f"pre-M7 EngineConfig fields may not be hash-omitted: {bad}")
    if unknown := sorted(omit - fields_):
        raise RuntimeError(f"HASH_OMIT_IF_DEFAULT names unknown fields: {unknown}")


check_hash_omit({f.name for f in fields(EngineConfig)}, M7_FIELDS, HASH_OMIT_IF_DEFAULT)
