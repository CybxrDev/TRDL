"""Point-in-time CIK -> sid intervals (M4 spec §5, D-031).

`build_cik_sid(securities, security_attrs)` -> `cik_sid` rows
`cik, sid, start, end, type, basis, share_class_count` (dates inclusive; null start = open).

Invariants
- `basis = "security_attrs"`: the interval comes from monthly PIT snapshots only. A snapshot row
  dated `as_of` showing CIK C is valid from `as_of` until the day before the sid's next
  attrs row (which shows a different CIK, a different type, or no CIK). Nothing dated after t
  decides the mapping on t.
- `basis = "static_cik"` (flagged, counted): the gap before the sid's first snapshot showing a
  CIK (a sid listed mid-month has bars before its first monthly snapshot). The gap uses the
  first CIK the snapshots later show for this sid (fallback `securities.cik` when snapshots
  never show one). A CIK identifies a registrant; it carries no price information (same
  argument as D-038b). The gap starts `STATIC_LOOKBACK_DAYS` before `first_bar` so events in
  the warm-up of the longest event window still attach.
- The last interval of a sid ends at its `last_bar`. This cannot change any signal: a sid is
  never evaluated after its last bar, and windows only look back.
- `share_class_count` = number of distinct sids of a type in `event_types` that carry the same
  CIK on every day of the row (rows are split at every boundary of a same-CIK interval so the
  count is constant within a row); null for rows whose type is not in `event_types`.
- `companies.tickers_current` (hindsight) is never an input.
- CIKs are the validated ones (D-076): `build_identity` / `refresh_identity_ciks` replace a
  wrong vendor CIK in `securities` / `security_attrs` (or null it when ambiguous; a null row
  ends the interval, so the sid gets no events from it). Vendor values: `identity/cik_check`.

`map_events(events, cik_sid, event_types)` attaches each event `(cik, available_session)` to
every sid whose interval contains `available_session` and whose type is in `event_types`;
unmapped events are counted per form.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

import polars as pl

from trdl.config import Settings
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, update_manifest
from trdl.hashing import sha256_bytes

log = logging.getLogger(__name__)

DEFAULT_EVENT_TYPES: tuple[str, ...] = ("CS", "ADRC", "OS")
STATIC_LOOKBACK_DAYS = 400  # > 252 sessions (longest event window, spec §7 E303)

CIK_SID_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.String(),
    "sid": pl.String(),
    "start": pl.Date(),
    "end": pl.Date(),
    "type": pl.String(),
    "basis": pl.String(),  # security_attrs | static_cik
    "share_class_count": pl.Int32(),
}
_DAY = dt.timedelta(days=1)


def _attr_intervals(securities: pl.DataFrame, attrs: pl.DataFrame) -> pl.DataFrame:
    """Raw PIT intervals from `security_attrs` (rows without a CIK are kept: they end the
    previous CIK's interval). Last row of each sid ends at `last_bar`."""
    a = (
        attrs.select("sid", "as_of", "cik", "type")
        .sort("sid", "as_of")
        .with_columns(pl.col("as_of").shift(-1).over("sid").alias("_next"))
        .join(securities.select("sid", "last_bar"), on="sid", how="left")
        .with_columns(
            pl.when(pl.col("_next").is_not_null())
            .then(pl.col("_next") - pl.duration(days=1))
            .otherwise(pl.col("last_bar"))
            .alias("end")
        )
        .filter(pl.col("cik").is_not_null() & pl.col("end").is_not_null())
        .filter(pl.col("end") >= pl.col("as_of"))
    )
    # merge consecutive rows of the same (sid, cik, type) that touch
    a = a.with_columns(
        (
            (pl.col("cik") != pl.col("cik").shift(1).over("sid"))
            | (pl.col("type").ne_missing(pl.col("type").shift(1).over("sid")))
            | (pl.col("as_of") != (pl.col("end").shift(1).over("sid") + pl.duration(days=1)))
        )
        .fill_null(True)
        .cum_sum()
        .over("sid")
        .alias("_grp")
    )
    return (
        a.group_by("sid", "_grp", maintain_order=True)
        .agg(
            pl.col("cik").first(),
            pl.col("as_of").min().alias("start"),
            pl.col("end").max(),
            pl.col("type").first(),
        )
        .select("cik", "sid", "start", "end", "type", pl.lit("security_attrs").alias("basis"))
    )


def _static_gaps(securities: pl.DataFrame, attrs: pl.DataFrame) -> pl.DataFrame:
    """`static_cik` intervals for the gap before a sid's first snapshot showing a CIK."""
    first = (
        attrs.filter(pl.col("cik").is_not_null())
        .sort("sid", "as_of")
        .group_by("sid", maintain_order=True)
        .agg(
            pl.col("as_of").first().alias("_first_asof"),
            pl.col("cik").first().alias("_pit_cik"),
            pl.col("type").first().alias("_pit_type"),
        )
    )
    s = (
        securities.select("sid", "cik", "type", "first_bar", "last_bar")
        .join(first, on="sid", how="left")
        .with_columns(
            pl.coalesce("_pit_cik", "cik").alias("_cik"),
            pl.when(pl.col("_pit_cik").is_not_null())
            .then(pl.col("_pit_type"))
            .otherwise(pl.col("type"))
            .alias("_type"),
            (pl.col("first_bar") - pl.duration(days=STATIC_LOOKBACK_DAYS)).alias("start"),
            pl.when(pl.col("_first_asof").is_not_null())
            .then(pl.min_horizontal(pl.col("_first_asof") - pl.duration(days=1), "last_bar"))
            .otherwise(pl.col("last_bar"))
            .alias("end"),
        )
        .filter(
            pl.col("_cik").is_not_null()
            & pl.col("first_bar").is_not_null()
            & (pl.col("first_bar") <= pl.col("end"))
        )
    )
    return s.select(
        pl.col("_cik").alias("cik"),
        "sid",
        "start",
        "end",
        pl.col("_type").alias("type"),
        pl.lit("static_cik").alias("basis"),
    )


def _split_and_count(iv: pl.DataFrame, event_types: Iterable[str]) -> pl.DataFrame:
    """Split rows at every boundary of same-CIK event-type intervals; add share_class_count."""
    types = set(event_types)
    by_cik: dict[str, list[tuple[dt.date, dt.date, str]]] = defaultdict(list)
    for cik, sid, start, end, typ in iv.select("cik", "sid", "start", "end", "type").iter_rows():
        if typ in types:
            by_cik[cik].append((start, end, sid))
    out: list[tuple[object, ...]] = []
    for cik, sid, start, end, typ, basis in iv.iter_rows():
        if typ not in types:
            out.append((cik, sid, start, end, typ, basis, None))
            continue
        peers = by_cik[cik]
        cuts = sorted(
            {p[0] for p in peers if start < p[0] <= end}
            | {p[1] + _DAY for p in peers if start < p[1] + _DAY <= end}
        )
        bounds = [start, *cuts]
        for i, b in enumerate(bounds):
            e = bounds[i + 1] - _DAY if i + 1 < len(bounds) else end
            n = len({p[2] for p in peers if p[0] <= b and p[1] >= e})
            out.append((cik, sid, b, e, typ, basis, n))
    df = pl.DataFrame(out, schema=CIK_SID_SCHEMA, orient="row")
    return df


def build_cik_sid(
    securities: pl.DataFrame,
    security_attrs: pl.DataFrame,
    event_types: Iterable[str] = DEFAULT_EVENT_TYPES,
) -> pl.DataFrame:
    """PIT `cik_sid` intervals (module docstring). Deterministic: sorted output."""
    sec = securities.select("sid", "cik", "type", "first_bar", "last_bar")
    attrs = security_attrs.select("sid", "as_of", "cik", "type")
    iv = pl.concat([_attr_intervals(sec, attrs), _static_gaps(sec, attrs)]).sort(
        "cik", "sid", "start"
    )
    return (
        _split_and_count(iv, event_types)
        .select([pl.col(c).cast(t) for c, t in CIK_SID_SCHEMA.items()])
        .sort("cik", "sid", "start", nulls_last=False)
    )


@dataclass
class MapResult:
    """`events` = mapped rows (one per event x sid) with `sid, map_basis, share_class_count`;
    counters are per `form` (or `"<all>"` when events have no form column)."""

    events: pl.DataFrame
    n_events: dict[str, int] = field(default_factory=dict)
    unmapped: dict[str, int] = field(default_factory=dict)
    static_mapped: dict[str, int] = field(default_factory=dict)
    multi_class: dict[str, int] = field(default_factory=dict)

    def summary(self) -> dict[str, dict[str, int]]:
        return {
            "n_events": self.n_events,
            "unmapped": self.unmapped,
            "static_cik": self.static_mapped,
            "multi_class": self.multi_class,
        }


def _per_form(df: pl.DataFrame, key: str) -> dict[str, int]:
    if df.height == 0:
        return {}
    return {str(k): int(v) for k, v in sorted(df.group_by(key).len().rows(), key=str)}


def map_events(
    events: pl.DataFrame,
    cik_sid: pl.DataFrame,
    event_types: Iterable[str] = DEFAULT_EVENT_TYPES,
) -> MapResult:
    """Attach `events[cik, available_session, ...]` to every sid whose PIT CIK is `cik` on
    `available_session` and whose PIT type is in `event_types` (spec §5).

    Adds `sid`, `map_basis` (`security_attrs` | `static_cik`) and `share_class_count` (number of
    sids the event attached to). Events with null `available_session` or no match are dropped
    and counted per form. Output order: input order, then sid.
    """
    types = sorted(set(event_types))
    ev = events.with_row_index("_ev")
    has_form = "form" in ev.columns
    if not has_form:
        ev = ev.with_columns(pl.lit("<all>").alias("form"))
    iv = cik_sid.filter(pl.col("type").is_in(types)).select(
        "cik",
        "sid",
        pl.col("start").alias("_start"),
        pl.col("end").alias("_end"),
        pl.col("basis").alias("map_basis"),
    )
    keys = ev.select("_ev", "cik", "available_session").filter(
        pl.col("available_session").is_not_null()
    )
    hits = (
        keys.join(iv, on="cik", how="inner")
        .filter(
            (pl.col("_start").is_null() | (pl.col("_start") <= pl.col("available_session")))
            & (pl.col("_end").is_null() | (pl.col("available_session") <= pl.col("_end")))
        )
        .select("_ev", "sid", "map_basis")
        # a sid has at most one interval per day; unique is a safety net
        .unique(["_ev", "sid"], keep="first", maintain_order=True)
        .with_columns(pl.len().over("_ev").cast(pl.Int32).alias("share_class_count"))
    )
    out = ev.join(hits, on="_ev", how="inner").sort("_ev", "sid")
    first = out.unique("_ev", keep="first", maintain_order=True)
    res = MapResult(
        events=(out.drop("_ev") if has_form else out.drop("_ev", "form")),
        n_events=_per_form(ev, "form"),
        unmapped=_per_form(ev.join(hits.select("_ev").unique(), on="_ev", how="anti"), "form"),
        static_mapped=_per_form(
            out.filter(pl.col("map_basis") == "static_cik").unique("_ev"), "form"
        ),
        multi_class=_per_form(first.filter(pl.col("share_class_count") > 1), "form"),
    )
    log.info(
        "map_events: %d events, %d mapped rows, unmapped=%d",
        ev.height,
        out.height,
        sum(res.unmapped.values()),
    )
    return res


def write_cik_sid(
    settings: Settings, event_types: Iterable[str] = DEFAULT_EVENT_TYPES
) -> dict[str, object]:
    """Build `edgar/cik_sid.parquet` from the identity tables (idempotent, byte-identical for
    the same inputs) and register it in `_manifest.json`. Returns a small report."""
    paths = DataPaths.from_settings(settings)
    sec = pl.read_parquet(paths.identity("securities"))
    attrs = pl.read_parquet(paths.identity("security_attrs"))
    df = build_cik_sid(sec, attrs, event_types)
    data = parquet_bytes(df)
    target = paths.edgar / "cik_sid.parquet"
    if not (target.is_file() and target.read_bytes() == data):
        atomic_write_bytes(target, data, settings)
    ev = df.filter(pl.col("share_class_count").is_not_null())
    report: dict[str, object] = {
        "rows": df.height,
        "rows_by_basis": dict(sorted(df.group_by("basis").len().rows())),
        "event_types": sorted(set(event_types)),
        "ciks": df["cik"].n_unique(),
        "sids": df["sid"].n_unique(),
        "event_type_sids": ev["sid"].n_unique(),
        "static_cik_sids": df.filter(pl.col("basis") == "static_cik")["sid"].n_unique(),
        "multi_class_rows": ev.filter(pl.col("share_class_count") > 1).height,
    }
    update_manifest(
        paths,
        settings,
        {target.relative_to(paths.parquet).as_posix(): sha256_bytes(data)},
        builder="edgar_cik_sid",
        build_info=report,
    )
    return report
