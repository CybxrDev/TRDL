"""D-064: a sid's delisting class applies only to forced exits near the classified event.

`DelistClasses.class_at(sid, session)` returns the sid's class (`cash_buyout`, `stock_merger`,
`failure`) only when the forced exit `session` is within `DELIST_WINDOW_SESSIONS` calendar
sessions of one of the sid's event anchors (its last bar, and its reference delisting date when
set); otherwise `unknown`. A stale exit years before a classified buyout (a data gap) therefore
stays `unknown`.

Invariants:
- Valuation only: the class (and its anchors, which may lie after the exit session) only set
  the forced-exit price of a position already held; they never feed a signal (D-064).
- Distances count sessions of the store calendar; an anchor that is not a session (a weekend
  delisting date) counts from the next session.
- `anchors=None` (plain `{sid: class}` mapping, unit tests) disables the window: the class
  applies to every forced exit of the sid (pre-D-064 behaviour). The store path always builds
  anchors.
"""

from __future__ import annotations

import bisect
import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass, field

DELIST_WINDOW_SESSIONS = 20
"""D-064: max |sessions| between a forced exit and the classified event."""


@dataclass(frozen=True)
class DelistClasses:
    """`{sid: class}` plus per-sid event anchors and the session calendar (D-064)."""

    classes: Mapping[str, str] = field(default_factory=dict)
    anchors: Mapping[str, tuple[dt.date, ...]] | None = None
    calendar: tuple[dt.date, ...] = ()
    window: int = DELIST_WINDOW_SESSIONS

    @classmethod
    def of(cls, value: DelistClasses | Mapping[str, str] | None) -> DelistClasses:
        """Wrap a plain mapping (no window) or pass a `DelistClasses` through."""
        if isinstance(value, DelistClasses):
            return value
        return cls(dict(value or {}))

    def _ix(self, d: dt.date) -> int:
        return bisect.bisect_left(self.calendar, d)

    def class_at(self, sid: str, session: dt.date) -> str:
        """The class for a forced exit of `sid` booked on `session` (`unknown` if unclassified
        or, with anchors, if no anchor lies within `window` sessions)."""
        cls = self.classes.get(sid)
        if cls is None:
            return "unknown"
        if self.anchors is None:
            return cls
        i = self._ix(session)
        for a in self.anchors.get(sid, ()):
            if abs(i - self._ix(a)) <= self.window:
                return cls
        return "unknown"


__all__ = ["DELIST_WINDOW_SESSIONS", "DelistClasses"]
