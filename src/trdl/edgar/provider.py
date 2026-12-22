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
- Coverage (D-069 M-3, `edgar.coverage`): for a key session after its table's `data_end`
  every flag and value is null (unknown), never 0 / false. The DSL compiler keeps a null flag
  null (Kleene logic, so `not insider_buy(...)` is unknown, not true); only a section
  boundary maps it to false.
- `values_dated` (M7 §8.2): `shares_outstanding` / `eps` as `value, ref_date, ref_sid,
  ref_tol_days` — the raw as-reported value, the date its units refer to and the sid that
  held the CIK then (the key's own sid first, D-079); the compiler restates it into t's units
  (`trdl.data.restate`) through the provider's `successors` (D-032) links. Per-share values
  also carry `parts` (each summed fact with its own filing date and sid, D-079 / M-5).
- `sic` / `sic_basis`: the §2.1 as-of rule (`edgar.sic.sic_asof`) over
  `sic_history.parquet` and today's `companies.sic`, keyed by the sid's point-in-time CIK at t.
  `hindsight` SIC values are null unless `hindsight_ok` (D-069 M-6).
"""

from __future__ import annotations

import datetime as dt
import functools
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl

from trdl.config import Settings
from trdl.data import short_interest
from trdl.data.paths import DataPaths
from trdl.dsl.indicators.events import (
    KINDS,
    SIC_KINDS,
    VALUE_KINDS,
    EventCalendar,
    EventDataUnavailable,
    event_kind,
    lookback,
    sic_output,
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
        successors: Mapping[str, str] | None = None,
    ) -> None:
        self.edgar_dir = Path(edgar_dir)
        #: D-032 successor links (`engine.successor_map`), handed to split restatement so a
        #: value filed while a predecessor sid held the CIK restates through the chain (D-079)
        self.successors: dict[str, str] = dict(successors or {})
        self._parts: pl.DataFrame | None = None
        self._core = EventCalendar(sessions)
        self._filing = _year_files(self.edgar_dir / "filing_events")
        self._insider = _year_files(self.edgar_dir / "insider_events")
        self._types = sorted(set(event_types))
        self._cik_sid_path = self.edgar_dir / "cik_sid.parquet"
        self._data_end: dict[str, Any] = {}
        self._sic_tables: tuple[pl.DataFrame, pl.DataFrame] | None = None

    @classmethod
    def from_settings(cls, settings: Settings, **kw: Any) -> EdgarEventProvider:
        paths = DataPaths.from_settings(settings)
        sessions = pl.read_parquet(paths.calendar, columns=["session"])["session"]
        sp = paths.identity("successors")
        if "successors" not in kw and sp.is_file():
            from trdl.engine.engine import successor_map

            kw["successors"] = successor_map(pl.read_parquet(sp))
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
        return self._covered(self._core.flags(kind, args, ev, keys), kind, args, keys)

    def values_dated(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.DataFrame:
        """`value, ref_date, ref_sid, ref_tol_days` per key row (see `xbrl_dated`); every
        column null when the value is (no CIK at t, nothing known, stale, after `data_end`)."""
        if kind == "short_interest":
            out = short_interest.dated(self._short_rows(keys), keys)
            return out.with_columns(pl.lit(None, DATED_SCHEMA["parts"]).alias("parts"))
        if kind not in DATED_KINDS:
            raise ValueError(f"unknown dated kind {kind!r}; expected one of {DATED_KINDS}")
        key, basis = fundamental_spec(kind, args)
        years_ago = _years_ago(kind, args)
        self._xbrl_path(kind)
        if keys.height == 0:
            return pl.DataFrame(schema=DATED_SCHEMA)
        cik_of = self._cik_at(keys)
        values = self._xbrl_rows(kind, keys, cik_of, key, basis, years_ago)
        parts = self._xbrl_parts(kind) if _per_share(key) else None
        out = xbrl_dated(values, keys, cik_of, key, basis, years_ago, parts=parts)
        out = out.with_columns(self._ref_sid(keys, cik_of, out.get_column("ref_date")))
        if parts is not None:
            out = out.with_columns(self._parts_ref_sid(keys, cik_of, out.get_column("parts")))
        ok = self._covered(out.get_column("value"), kind, args, keys).is_not_null()
        return out.with_columns(ok.alias("_ok")).select(
            pl.when(pl.col("_ok")).then(pl.col(c)).alias(c) for c in DATED_SCHEMA
        )

    def _xbrl_parts(self, kind: str) -> pl.DataFrame:
        """`xbrl.pit_parts` of `xbrl_facts.parquet` (per-share keys), computed once per file
        version and process (`_parts_cached`)."""
        if self._parts is None:
            path = self.edgar_dir / "xbrl_facts.parquet"
            if not path.is_file():
                raise EventDataUnavailable(
                    f"{kind}() needs edgar/xbrl_facts.parquet (run `trdl edgar ingest --what xbrl`)"
                )
            st = path.stat()
            self._parts = _parts_cached(str(path.resolve()), st.st_mtime_ns, st.st_size)
        return self._parts

    def _parts_ref_sid(
        self, keys: pl.DataFrame, cik_of: pl.DataFrame, parts: pl.Series
    ) -> pl.Series:
        """`parts` with each part's `ref_sid` resolved at its own `ref_date` (`_ref_sid`)."""
        p = (
            pl.DataFrame({"parts": parts})
            .with_row_index("_row")
            .join(keys.select(pl.col("sid").cast(pl.String)).with_row_index("_row"), on="_row")
            .filter(pl.col("parts").is_not_null())
            .explode("parts")
            .unnest("parts")
            .drop("ref_sid")
        )
        if p.height == 0:
            return parts
        rk = p.select("sid").with_row_index("_r2")
        rc = p.select("_row").with_row_index("_r2").join(cik_of, on="_row", how="left")
        rs = self._ref_sid(
            rk.select("sid"), rc.select(pl.col("_r2").alias("_row"), "cik"), p["ref_date"]
        )
        packed = (
            p.with_columns(rs)
            .group_by("_row", maintain_order=True)
            .agg(pl.struct("value", "ref_date", "ref_sid").alias("parts"))
        )
        out = pl.DataFrame({"_row": pl.int_range(0, parts.len(), eager=True, dtype=pl.UInt32)})
        return (
            out.join(packed, on="_row", how="left", maintain_order="left")
            .get_column("parts")
            .cast(parts.dtype)
        )

    def _ref_sid(self, keys: pl.DataFrame, cik_of: pl.DataFrame, ref: pl.Series) -> pl.Series:
        """The sid holding the row's CIK at `ref` (event types): the key's own sid when it
        held the CIK then (share classes and overlapping vendor sids, D-079),
        else the smallest such sid; the key's own sid when the CIK had no mapping then
        (before the data start)."""
        k = (
            keys.select(pl.col("sid").cast(pl.String))
            .with_row_index("_row")
            .join(cik_of, on="_row", how="left")
            .with_columns(ref.alias("_ref"))
        )
        cikv = k.get_column("cik").drop_nulls().unique().implode()
        iv = (
            pl.scan_parquet(self._cik_sid_path)
            .filter(pl.col("type").is_in(self._types), pl.col("cik").is_in(cikv))
            .select(pl.col("sid").alias("_rsid"), "cik", "start", "end")
            .collect()
        )
        hit = (
            k.filter(pl.col("_ref").is_not_null())
            .join(iv, on="cik", how="inner")
            .filter(
                (pl.col("start") <= pl.col("_ref"))
                & (pl.col("end").is_null() | (pl.col("_ref") <= pl.col("end")))
            )
            .group_by("_row")
            .agg(
                pl.when((pl.col("_rsid") == pl.col("sid")).any())
                .then(pl.col("sid").first())
                .otherwise(pl.col("_rsid").min())
                .alias("_rsid")
            )
        )
        j = k.join(hit, on="_row", how="left").sort("_row")
        return j.select(pl.coalesce("_rsid", "sid").alias("ref_sid")).to_series()

    def _xbrl_path(self, kind: str) -> Path:
        path = self.edgar_dir / "xbrl_values.parquet"
        if not path.is_file():
            raise EventDataUnavailable(
                f"{kind}() needs edgar/xbrl_values.parquet (run `trdl edgar ingest --what xbrl`)"
            )
        return path

    def _xbrl_rows(
        self, kind: str, keys: pl.DataFrame, cik_of: pl.DataFrame, key: str, basis: str,
        years_ago: int,
    ) -> pl.DataFrame:  # fmt: skip
        hi = keys.get_column("session").max()
        return (
            pl.scan_parquet(self._xbrl_path(kind))
            .filter(
                pl.col("key") == key, pl.col("basis") == basis,
                pl.col("years_ago") == years_ago, pl.col("available_session") <= hi,
                pl.col("cik").is_in(cik_of.get_column("cik").unique().implode()),
            )
            .collect()
        )  # fmt: skip

    def values(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        if kind in SIC_KINDS:
            return self._sic(kind, args, keys)
        if kind in short_interest.KINDS:
            return short_interest.lookup(self._short_rows(keys), keys).get_column(kind)
        if kind in FUNDAMENTAL_KINDS:
            return self._fundamental(kind, args, keys)
        if kind not in VALUE_KINDS:
            raise ValueError(f"unknown event value kind {kind!r}; expected one of {VALUE_KINDS}")
        ev = self._core.place(self._scan(kind, args, keys))
        mapped = self._mapped(keys) if kind in ("insider_value", "insider_count") else None
        return self._covered(self._core.values(kind, args, ev, keys, mapped), kind, args, keys)

    def _short_rows(self, keys: pl.DataFrame) -> pl.DataFrame:
        path = self.edgar_dir.parent / short_interest.TABLE
        if not path.is_file():
            raise EventDataUnavailable(
                "short interest is missing (run scripts/acquire/free_sync.py, then "
                "`trdl ingest short-interest`)"
            )
        return short_interest.load(path, keys)

    # ---- coverage (D-069 M-3)
    def data_end(self, table: str) -> dt.date | None:
        """`edgar.coverage.data_end` of `table`, computed once per provider."""
        from trdl.edgar.coverage import data_end

        if table not in self._data_end:
            self._data_end[table] = data_end(self.edgar_dir, table)
        return self._data_end[table]  # type: ignore[no-any-return]

    def _covered(
        self, out: pl.Series, kind: str, args: Mapping[str, Any], keys: pl.DataFrame
    ) -> pl.Series:
        from trdl.edgar.coverage import null_after

        if kind in FUNDAMENTAL_KINDS:
            table = "xbrl_values"
        else:
            table = "filing_events" if event_kind(kind, args) == "filed" else "insider_events"
        return null_after(out, keys, self.data_end(table))

    # ---- XBRL fundamentals
    def _fundamental(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        """As-of-t XBRL value per key (`trdl.edgar.xbrl.lookup_values`); null when the sid has
        no point-in-time CIK at t, nothing is known yet, or the value is stale."""
        from trdl.edgar import xbrl

        key, basis = fundamental_spec(kind, args)
        years_ago = _years_ago(kind, args)
        self._xbrl_path(kind)
        if keys.height == 0:
            return pl.Series(kind, [], dtype=pl.Float64)
        cik_of = self._cik_at(keys)
        values = self._xbrl_rows(kind, keys, cik_of, key, basis, years_ago)
        out = xbrl.lookup_values(values, keys, cik_of, key, basis, years_ago)
        return self._covered(out, kind, args, keys)

    # ---- SIC
    def _load_sic(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        """(`sic_history` rows, `companies` `cik, sic`), read once; a missing table is empty
        (no FSDS ⇒ every known SIC is `hindsight`). Neither present ⇒ `EventDataUnavailable`."""
        if self._sic_tables is None:
            hp, cp = self.edgar_dir / "sic_history.parquet", self.edgar_dir / "companies.parquet"
            if not hp.is_file() and not cp.is_file():
                raise EventDataUnavailable(
                    "sic needs edgar/sic_history.parquet or edgar/companies.parquet "
                    "(run `trdl edgar ingest --what sic`)"
                )
            hist = (
                pl.read_parquet(
                    hp, columns=["cik", "sic", "adsh", "available_session", "acceptance_et"]
                )  # fmt: skip
                if hp.is_file()
                else pl.DataFrame(
                    schema={"cik": pl.String, "sic": pl.Int32, "available_session": pl.Date}
                )
            )
            comp = (
                pl.read_parquet(cp, columns=["cik", "sic"])
                if cp.is_file()
                else pl.DataFrame(schema={"cik": pl.String, "sic": pl.String})
            )
            self._sic_tables = (hist, comp)
        return self._sic_tables

    def _sic(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        from trdl.edgar.sic import sic_asof

        hist, comp = self._load_sic()
        k = keys.select(pl.col("sid").cast(pl.String), pl.col("session").cast(pl.Date))
        if k.height == 0:
            resolved = pl.DataFrame(schema={"sic": pl.Int32, "basis": pl.String})
            return sic_output(kind, args, resolved)
        cik_of = self._cik_at(k)
        kc = (
            k.with_row_index("_row")
            .join(cik_of, on="_row", how="left")
            .sort("_row")
            .select("session", "cik")
        )
        return sic_output(kind, args, sic_asof(hist, comp, kc))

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


FUNDAMENTAL_KINDS = ("fundamental", "balance", "shares_outstanding", "eps")
DATED_KINDS = ("shares_outstanding", "eps")
"""Kinds served by `values_dated` (split restatement, M7 §8): a share count (restated ×) and
diluted EPS (restated ÷)."""
PART = pl.Struct({"value": pl.Float64(), "ref_date": pl.Date(), "ref_sid": pl.String()})
"""One summed fact of a per-share value: its raw value, filing session and the sid then."""
DATED_SCHEMA: dict[str, pl.DataType] = {
    "value": pl.Float64(), "ref_date": pl.Date(), "ref_sid": pl.String(),
    "ref_tol_days": pl.Int32(), "parts": pl.List(PART),
}  # fmt: skip


@functools.lru_cache(maxsize=2)
def _parts_cached(path: str, mtime_ns: int, size: int) -> pl.DataFrame:
    """`xbrl.pit_parts` of one `xbrl_facts.parquet` version (the replay takes ~30 s on the
    full table, so providers of one process share it; keyed by path, mtime and size)."""
    from trdl.edgar import xbrl

    keys = sorted(k for k, c in xbrl.BY_KEY.items() if c.kind == "per_share")
    facts = (
        pl.scan_parquet(path)
        .filter(pl.col("key").is_in(keys))
        .select("cik", "available_session", "key", "start", "end", "value")
        .collect()
    )
    return xbrl.pit_parts(facts)


def _per_share(key: str) -> bool:
    from trdl.edgar import xbrl

    concept = xbrl.BY_KEY.get(key)
    return concept is not None and concept.kind == "per_share"


def _years_ago(kind: str, args: Mapping[str, Any]) -> int:
    from trdl.edgar import xbrl

    years_ago = int(args.get("years_ago", 0))
    if years_ago not in xbrl.YEARS_AGO:
        raise ValueError(f"{kind}(): years_ago must be one of {xbrl.YEARS_AGO}")
    return years_ago


def xbrl_dated(
    values: pl.DataFrame,
    keys: pl.DataFrame,
    cik_of: pl.DataFrame,
    key: str,
    basis: str,
    years_ago: int,
    *,
    parts: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """`value, ref_date, ref_sid (null here), ref_tol_days, parts` per key row (`sid, session`),
    aligned to `keys`: the same as-of value as `xbrl.lookup_values` (filings available ≤ t,
    stale period ends nulled) plus the date the value's units refer to (M7 §8.1).

    `ref_date` is the stored `period_end` (the instant of a share count, the period end of a
    per-share flow) for `years_ago = 0`. For `years_ago = k` the stored `period_end` is the
    latest period's end and the value's own fact lies `k` years earlier within
    ±`xbrl.AGO_TOL_DAYS` (the exact date is not stored): `ref_date` = period_end − k years and
    `ref_tol_days` = `AGO_TOL_DAYS`, so the caller can refuse a value whose restatement
    depends on where in that window the fact lies.

    Per-share keys (`xbrl.BY_KEY[key].kind == "per_share"`, e.g. diluted EPS) are anchored at
    the supplying filing instead (D-073): `ref_date` = the `available_session` of the
    `xbrl_values` row, `ref_tol_days` = 0, for every `years_ago`. Filed EPS (and its
    prior-period comparatives) is already retroactively split-adjusted as of filing
    (ASC 260), so a split between period end and filing must not be applied again.
    `available_session` is the first session the filing is usable (D-056), ≥ its acceptance
    date; a split with ex-date in (acceptance date, available_session] is therefore treated
    as already reflected (`xbrl_values` stores no acceptance time).

    `parts` (per-share keys; D-079): a value summed from facts of several
    filings (a quarter-sum TTM) is restated fact by fact, each from its own filing. With
    `parts` (`xbrl.pit_parts` rows) the `parts` column lists, per row, every summed fact as
    (`value`, `ref_date` = its filing's `available_session`, `ref_sid` null here), and
    `ref_date` = the newest of them; their sum is the row's `value` (checked). Without
    `parts` a per-share value is one part dated at the `xbrl_values` row (hand-built rows).
    `parts` is null for other keys."""
    from trdl.edgar import xbrl

    per_share = _per_share(key)

    value = xbrl.lookup_values(values, keys, cik_of, key, basis, years_ago)
    k = keys.select("session").with_row_index("_row").join(cik_of, on="_row", how="left")
    v = values.filter(
        (pl.col("key") == key) & (pl.col("basis") == basis) & (pl.col("years_ago") == years_ago)
    ).select(
        "cik",
        "available_session",
        (pl.col("available_session") if per_share else pl.col("period_end")).alias("_ref"),
    )
    j = (
        k.filter(pl.col("cik").is_not_null())
        .sort("session")
        .join_asof(
            v.sort("available_session"),
            left_on="session",
            right_on="available_session",
            by="cik",
            strategy="backward",
            check_sortedness=False,
        )  # fmt: skip
        .select("_row", "_ref")
    )
    pe = k.select("_row").join(j, on="_row", how="left").sort("_row").get_column("_ref")
    shift = years_ago and not per_share
    ref = pe.dt.offset_by(f"-{years_ago}y") if shift else pe
    tol = xbrl.AGO_TOL_DAYS if shift else 0
    out = pl.DataFrame({"value": value, "ref_date": ref}).select(
        pl.col("value").cast(pl.Float64),
        pl.when(pl.col("value").is_not_null()).then(pl.col("ref_date")).cast(pl.Date)
        .alias("ref_date"),
        pl.lit(None, pl.String).alias("ref_sid"),
        pl.when(pl.col("value").is_not_null()).then(pl.lit(tol, pl.Int32)).alias("ref_tol_days"),
    )  # fmt: skip
    if not per_share:
        return out.with_columns(pl.lit(None, pl.List(PART)).alias("parts"))
    if parts is None:
        one = pl.struct(
            "value", "ref_date", pl.lit(None, pl.String).alias("ref_sid")
        ).cast(PART)  # fmt: skip
        return out.with_columns(
            pl.when(pl.col("value").is_not_null()).then(pl.concat_list(one)).alias("parts")
        )
    return _with_parts(out, k, parts, key, basis, years_ago)


def _with_parts(
    out: pl.DataFrame, k: pl.DataFrame, parts: pl.DataFrame, key: str, basis: str,
    years_ago: int,
) -> pl.DataFrame:  # fmt: skip
    """`out` with the as-of `pit_parts` row per key (`k`: `_row, session, cik`)."""
    pp = parts.filter(
        (pl.col("key") == key) & (pl.col("basis") == basis) & (pl.col("years_ago") == years_ago)
    ).select("cik", "available_session", "part_values", "part_sessions")
    j = (
        k.filter(pl.col("cik").is_not_null())
        .sort("session")
        .join_asof(
            pp.sort("available_session"),
            left_on="session",
            right_on="available_session",
            by="cik",
            strategy="backward",
            check_sortedness=False,
        )  # fmt: skip
        .select("_row", "part_values", "part_sessions")
    )
    m = (
        k.select("_row")
        .join(j, on="_row", how="left")
        .sort("_row")
        .with_columns(out.get_column("value"))
    )
    has = pl.col("value").is_not_null()
    bad = m.filter(
        has & (pl.col("part_values").is_null()
               | ((pl.col("part_values").list.sum() - pl.col("value")).abs()
                  > 1e-9 * pl.col("value").abs().clip(lower_bound=1.0)))
    )  # fmt: skip
    if bad.height:
        raise ValueError(f"xbrl parts disagree with xbrl_values for {bad.height} rows (rebuild)")
    lst = (
        m.with_row_index("_i")
        .filter(has)
        .explode("part_values", "part_sessions")
        .group_by("_i", maintain_order=True)
        .agg(
            pl.struct(
                pl.col("part_values").alias("value"),
                pl.col("part_sessions").alias("ref_date"),
                pl.lit(None, pl.String).alias("ref_sid"),
            ).alias("parts"),
            pl.col("part_sessions").max().alias("_newest"),
        )
    )
    full = m.with_row_index("_i").select("_i").join(lst, on="_i", how="left", maintain_order="left")
    return out.with_columns(
        full.get_column("parts").cast(pl.List(PART)),
        pl.when(has).then(full.get_column("_newest")).alias("ref_date"),
    )


def fundamental_spec(kind: str, args: Mapping[str, Any]) -> tuple[str, str]:
    """(stored key, basis) of a fundamental call; validates the concept for the kind."""
    from trdl.edgar import xbrl

    if kind == "shares_outstanding":
        return "shares_outstanding", "instant"
    if kind == "eps":
        basis = str(args.get("basis", "ttm"))
        if basis not in xbrl.FLOW_BASES:
            raise ValueError(f"eps(): unknown basis {basis!r}")
        return xbrl.PER_SHARE_CONCEPTS[0], basis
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
    "DATED_KINDS",
    "PART",
    "DATED_SCHEMA",
    "FUNDAMENTAL_KINDS",
    "EdgarEventProvider",
    "attach_provider",
    "edgar_events_available",
    "fundamental_spec",
    "xbrl_dated",
]
