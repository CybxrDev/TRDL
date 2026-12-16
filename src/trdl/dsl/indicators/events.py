"""Event predicates: provider interface and test provider (spec M2 §10, P-9).

Kinds and arguments (`args` mapping, as resolved by the compiler):

* `filed`: `form` (str, required), `within` (int sessions ≥ 1, required), `items` (sequence of
  str, optional — true if the filing lists **any** of them).
* `insider_buy` / `insider_sell`: `within` (required), `min_value` (dollars, optional — the
  event's `value` must be ≥ it).

`within = N` ⇒ the flag at (sid, t) is true iff an event matching the predicate has
`available_session` among the last N sessions of the data calendar incl. t, i.e.
`sidx(t) − N < sidx(available) ≤ sidx(t)`.

**No lookahead contract.** The flag at (sid, t) depends only on events with
`available_session ≤ t`. The provider assigns `available_session` from the EDGAR acceptance
timestamp (data rule 4; proposed cutoff for M4: accepted ≤ 16:00 ET of t ⇒ t, else next session).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import polars as pl

KINDS = ("filed", "insider_buy", "insider_sell")
_ALLOWED_ARGS = {
    "filed": {"form", "within", "items"},
    "insider_buy": {"within", "min_value"},
    "insider_sell": {"within", "min_value"},
}
_NEEDS = {
    "filed": "filed() needs SEC EDGAR data (milestone M4)",
    "insider_buy": "insider_buy() needs SEC Form 4 data (milestone M4)",
    "insider_sell": "insider_sell() needs SEC Form 4 data (milestone M4)",
}


class EventDataUnavailable(Exception):
    """No event data is loaded for this kind (CLI exit code 2 until M4)."""


@runtime_checkable
class EventProvider(Protocol):
    def flags(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        """Boolean flags aligned to `keys` (columns `sid`, `session`; one per row, never null).

        Contract: the flag at (sid, t) depends only on events whose `available_session` ≤ t.
        """
        ...


def _check(kind: str, args: Mapping[str, Any]) -> int:
    if kind not in _ALLOWED_ARGS:
        raise ValueError(f"unknown event kind {kind!r}; expected one of {KINDS}")
    extra = set(args) - _ALLOWED_ARGS[kind]
    if extra:
        raise ValueError(f"{kind}(): unknown argument(s) {sorted(extra)}")
    within = args.get("within")
    if isinstance(within, bool) or not isinstance(within, int) or within < 1:
        raise ValueError(f"{kind}(): `within` must be an integer number of sessions ≥ 1")
    if kind == "filed" and not isinstance(args.get("form"), str):
        raise ValueError("filed(): `form` (string) is required")
    return within


class NullEventProvider:
    """Default provider: no event data. Raises `EventDataUnavailable` when a rule needs events
    (the compiler calls `flags` while preparing the strategy, so the rule fails at prepare)."""

    def flags(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        raise EventDataUnavailable(_NEEDS.get(kind, f"{kind}() needs event data (milestone M4)"))


class InMemoryEventProvider:
    """Events held in a DataFrame; used by tests and to pin down the semantics.

    `events` columns: `sid`, `kind`, `available_session` (Date), plus attributes `form` (str),
    `items` (list[str]), `value` (float) as needed by the predicates. `sessions` is the data
    calendar. An `available_session` that is not a calendar session (weekend, missing day) is
    moved to the **next** calendar session (never earlier); after the last session it is dropped.
    """

    def __init__(self, events: pl.DataFrame, sessions: Sequence[dt.date] | pl.Series) -> None:
        cal = pl.Series("session", list(sessions), dtype=pl.Date).unique().sort()
        if cal.len() == 0:
            raise ValueError("empty session calendar")
        self._cal = cal
        avail = events.get_column("available_session").cast(pl.Date)
        sidx = cal.search_sorted(avail, side="left").cast(pl.Int64)
        self._events = events.with_columns(sidx.alias("_avail_sidx")).filter(
            pl.col("_avail_sidx") < cal.len()
        )

    def _key_sidx(self, keys: pl.DataFrame) -> pl.Series:
        s = keys.get_column("session").cast(pl.Date)
        idx = self._cal.search_sorted(s, side="left").cast(pl.Int64)
        hit = self._cal.gather(idx.clip(0, self._cal.len() - 1))
        if not (idx < self._cal.len()).all() or not (hit == s).all():
            raise ValueError("key session missing from the session calendar")
        return idx

    def flags(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        within = _check(kind, args)
        ev = self._events.filter(pl.col("kind") == kind)
        if kind == "filed":
            ev = ev.filter(pl.col("form") == args["form"])
            items = args.get("items")
            if items:
                wanted = [str(i) for i in items]
                hit = pl.col("items").list.eval(pl.element().is_in(wanted)).list.any()
                ev = ev.filter(hit.fill_null(False))
        elif args.get("min_value") is not None:
            ev = ev.filter(pl.col("value") >= float(args["min_value"]))
        ev = ev.select(pl.col("sid").cast(pl.String), "_avail_sidx").unique().sort("_avail_sidx")

        k = keys.select(pl.col("sid").cast(pl.String)).with_columns(
            self._key_sidx(keys).alias("_sidx")
        )
        k = k.with_row_index("_row")
        # Latest event available at or before t (backward asof): only events ≤ t are read.
        hit = (
            k.sort("_sidx")
            .join_asof(
                ev,
                left_on="_sidx",
                right_on="_avail_sidx",
                by="sid",
                strategy="backward",
                check_sortedness=False,
            )
            .with_columns(
                ((pl.col("_sidx") - pl.col("_avail_sidx")) < within).fill_null(False).alias("f")
            )
            .sort("_row")
        )
        return hit.get_column("f").alias(kind)


__all__ = [
    "KINDS",
    "EventDataUnavailable",
    "EventProvider",
    "InMemoryEventProvider",
    "NullEventProvider",
]
