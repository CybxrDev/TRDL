"""EdgarEventProvider: the M2 EventProvider over the EDGAR event tables (M4 spec §7).

Reads `edgar/filing_events/year=*/data.parquet` and `edgar/insider_events/year=*/
data.parquet` **lazily**: per call only the year files overlapping
`[cal[sidx(min key) − lookback + 1], max key session]` are scanned, with predicates on
`available_session` and on the keys' sids (no full-table load). The rows are normalised to the
`InMemoryEventProvider` schema and evaluated by the same `EventCalendar` core, so both
providers give identical results on the same events (T-PROV-1).

Invariants
- The value at (sid, t) depends only on events with `available_session ≤ t` (core contract);
  the scan window only removes events that cannot affect any key.
- `insider_value`/`insider_count` are null for a (sid, t) whose sid has no point-in-time CIK
  mapping at t (`cik_sid.parquet`, event types), 0 when mapped and no events (§7).
- `available_session` before the first data session (warm-up filings) lies before every
  window.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings
from trdl.data.paths import DataPaths
from trdl.dsl.indicators.events import (
    KINDS,
    VALUE_KINDS,
    EventCalendar,
    EventDataUnavailable,
    event_kind,
    lookback,
)
from trdl.edgar.cikmap import DEFAULT_EVENT_TYPES

_FILING_COLS = ("sid", "available_session", "form", "form_base", "amended", "items")
_INSIDER_COLS = (
    "sid", "side", "available_session", "value", "owner_ciks", "any_officer", "any_director",
    "ceo_cfo", "planned",
)  # fmt: skip


def _year_files(root: Path) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for p in sorted(root.glob("year=*/data.parquet")):
        try:
            out[int(p.parent.name.removeprefix("year="))] = p
        except ValueError:
            continue
    return out


class EdgarEventProvider:
    """`flags(kind, args, keys)` / `values(kind, args, keys)` over the EDGAR event tables."""

    def __init__(
        self,
        edgar_dir: Path,
        sessions: Sequence[dt.date] | pl.Series,
        *,
        event_types: Iterable[str] = DEFAULT_EVENT_TYPES,
    ) -> None:
        self.edgar_dir = Path(edgar_dir)
        self._core = EventCalendar(sessions)
        self._filing = _year_files(self.edgar_dir / "filing_events")
        self._insider = _year_files(self.edgar_dir / "insider_events")
        self._types = sorted(set(event_types))
        self._cik_sid_path = self.edgar_dir / "cik_sid.parquet"

    @classmethod
    def from_settings(cls, settings: Settings, **kw: Any) -> EdgarEventProvider:
        paths = DataPaths.from_settings(settings)
        sessions = pl.read_parquet(paths.calendar, columns=["session"])["session"]
        return cls(paths.edgar, sessions, **kw)

    @property
    def available(self) -> bool:
        return bool(self._filing) and bool(self._insider)

    # ---- loading
    def _scan(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.DataFrame:
        stored = event_kind(kind, args)
        files = self._filing if stored == "filed" else self._insider
        if not files:
            table = "filing_events" if stored == "filed" else "insider_events"
            raise EventDataUnavailable(f"{kind}() needs edgar/{table} (run `trdl edgar ingest`)")
        cal = self._core.cal
        kidx = self._core.key_sidx(keys)
        if kidx.len() == 0:
            return self._empty(stored)
        lo_i = max(0, int(kidx.min()) - lookback(kind, args) + 1)  # type: ignore[operator]
        lo, hi = cal[lo_i], cal[int(kidx.max())]  # type: ignore[arg-type]
        paths = [p for y, p in files.items() if lo.year <= y <= hi.year]
        if not paths:
            return self._empty(stored)
        sids = keys.get_column("sid").cast(pl.String).unique().implode()
        lf = pl.scan_parquet(paths).filter(
            pl.col("available_session").is_between(lo, hi), pl.col("sid").is_in(sids)
        )
        if stored == "filed":
            df = lf.select(_FILING_COLS).collect()
            return df.with_columns(pl.lit("filed").alias("kind"))
        side = stored.removeprefix("insider_")
        df = lf.filter(pl.col("side") == side).select(_INSIDER_COLS).collect()
        return (
            df.rename({"owner_ciks": "owners"})
            .with_columns(pl.lit(stored).alias("kind"))
            .drop("side")
        )

    @staticmethod
    def _empty(stored: str) -> pl.DataFrame:
        return pl.DataFrame(
            schema={"sid": pl.String, "kind": pl.String, "available_session": pl.Date}
            | ({"form": pl.String, "form_base": pl.String, "amended": pl.Boolean,
                "items": pl.List(pl.String)} if stored == "filed" else
               {"value": pl.Float64, "owners": pl.List(pl.String), "any_officer": pl.Boolean,
                "any_director": pl.Boolean, "ceo_cfo": pl.Boolean, "planned": pl.Boolean})
        )  # fmt: skip

    def _mapped(self, keys: pl.DataFrame) -> pl.DataFrame:
        sids = keys.get_column("sid").cast(pl.String).unique().implode()
        if not self._cik_sid_path.is_file():
            raise EventDataUnavailable("edgar/cik_sid.parquet missing (run `trdl edgar ingest`)")
        return (
            pl.scan_parquet(self._cik_sid_path)
            .filter(pl.col("type").is_in(self._types), pl.col("sid").is_in(sids))
            .select("sid", "start", "end")
            .collect()
        )

    # ---- protocol
    def flags(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        if kind not in KINDS:
            raise ValueError(f"unknown event kind {kind!r}; expected one of {KINDS}")
        ev = self._core.place(self._scan(kind, args, keys))
        return self._core.flags(kind, args, ev, keys)

    def values(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        if kind in FUNDAMENTAL_KINDS:
            return self._fundamental(kind, args, keys)
        if kind not in VALUE_KINDS:
            raise ValueError(f"unknown event value kind {kind!r}; expected one of {VALUE_KINDS}")
        ev = self._core.place(self._scan(kind, args, keys))
        mapped = self._mapped(keys) if kind in ("insider_value", "insider_count") else None
        return self._core.values(kind, args, ev, keys, mapped)

    # ---- XBRL fundamentals
    def _fundamental(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        """As-of-t XBRL value per key (`trdl.edgar.xbrl.lookup_values`); null when the sid has
        no point-in-time CIK at t, nothing is known yet, or the value is stale."""
        from trdl.edgar import xbrl

        key, basis = fundamental_spec(kind, args)
        years_ago = int(args.get("years_ago", 0))
        if years_ago not in xbrl.YEARS_AGO:
            raise ValueError(f"{kind}(): years_ago must be one of {xbrl.YEARS_AGO}")
        path = self.edgar_dir / "xbrl_values.parquet"
        if not path.is_file():
            raise EventDataUnavailable(
                f"{kind}() needs edgar/xbrl_values.parquet (run `trdl edgar ingest --what xbrl`)"
            )
        if keys.height == 0:
            return pl.Series(kind, [], dtype=pl.Float64)
        cik_of = self._cik_at(keys)
        hi = keys.get_column("session").max()
        values = (
            pl.scan_parquet(path)
            .filter(
                pl.col("key") == key, pl.col("basis") == basis,
                pl.col("years_ago") == years_ago, pl.col("available_session") <= hi,
                pl.col("cik").is_in(cik_of.get_column("cik").unique().implode()),
            )
            .collect()
        )  # fmt: skip
        return xbrl.lookup_values(values, keys, cik_of, key, basis, years_ago)

    def _cik_at(self, keys: pl.DataFrame) -> pl.DataFrame:
        """`_row, cik`: the sid's point-in-time CIK at the key session (event types only;
        several ⇒ the smallest, deterministic)."""
        if not self._cik_sid_path.is_file():
            raise EventDataUnavailable("edgar/cik_sid.parquet missing (run `trdl edgar ingest`)")
        sids = keys.get_column("sid").cast(pl.String).unique().implode()
        iv = (
            pl.scan_parquet(self._cik_sid_path)
            .filter(pl.col("type").is_in(self._types), pl.col("sid").is_in(sids))
            .select("sid", "cik", "start", "end")
            .collect()
        )
        k = keys.select(pl.col("sid").cast(pl.String), "session").with_row_index("_row")
        return (
            k.join(iv, on="sid", how="inner")
            .filter(
                (pl.col("start") <= pl.col("session"))
                & (pl.col("end").is_null() | (pl.col("session") <= pl.col("end")))
            )
            .group_by("_row")
            .agg(pl.col("cik").min())
        )


FUNDAMENTAL_KINDS = ("fundamental", "balance", "shares_outstanding")


def fundamental_spec(kind: str, args: Mapping[str, Any]) -> tuple[str, str]:
    """(stored key, basis) of a fundamental call; validates the concept for the kind."""
    from trdl.edgar import xbrl

    if kind == "shares_outstanding":
        return "shares_outstanding", "instant"
    concept = str(args.get("concept"))
    if kind == "balance":
        if concept not in xbrl.BALANCE_CONCEPTS:
            raise ValueError(f"balance(): unknown concept {concept!r}")
        return concept, "instant"
    basis = str(args.get("basis", "ttm"))
    if concept not in xbrl.FUNDAMENTAL_CONCEPTS or basis not in xbrl.FLOW_BASES:
        raise ValueError(f"fundamental(): unknown concept/basis {concept!r}/{basis!r}")
    return concept, basis


def edgar_events_available(settings: Settings) -> bool:
    """True when the EDGAR event tables exist (W104 is then not emitted)."""
    paths = DataPaths.from_settings(settings)
    e = paths.edgar
    return (
        any((e / "filing_events").glob("year=*/data.parquet"))
        and any((e / "insider_events").glob("year=*/data.parquet"))
        and (e / "cik_sid.parquet").is_file()
    )


def attach_provider(strategy: Any, settings: Settings) -> bool:
    """Bind an `EdgarEventProvider` to a compiled DSL strategy (`strategy.plan.event_provider`)
    when the EDGAR tables exist; returns whether it did. The plan uses it whenever the engine's
    `PanelContext` carries no provider."""
    plan = getattr(strategy, "plan", None)
    if plan is None or not edgar_events_available(settings):
        return False
    plan.event_provider = EdgarEventProvider.from_settings(settings)
    return True


__all__ = [
    "FUNDAMENTAL_KINDS",
    "EdgarEventProvider",
    "attach_provider",
    "edgar_events_available",
    "fundamental_spec",
]
