"""Regular-session times (P-M4-1 shared helper; M4 and M5 import this).

Invariants:
- `exchange_calendars` XNYS is used only for *close times* (early closes), never to decide
  which sessions exist (the day-file calendar does that, D-019e / P-M4-1).
- A date XNYS does not know (outside its range or not an XNYS session) gets the normal 16:00
  close; callers decide separately whether the session exists.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
RTH_OPEN = dt.time(9, 30)
NORMAL_CLOSE = dt.time(16, 0)
_CAL_START = "2000-01-03"


@lru_cache(maxsize=1)
def _early_closes() -> dict[dt.date, dt.time]:
    """Map XNYS session -> ET close time for sessions closing before 16:00."""
    import exchange_calendars as xcals

    end = (dt.date.today() + dt.timedelta(days=366)).isoformat()
    cal = xcals.get_calendar("XNYS", start=_CAL_START, end=end)
    closes = cal.schedule["close"].dt.tz_convert("America/New_York")
    out: dict[dt.date, dt.time] = {}
    for session, ts in closes.items():
        t = ts.time()
        if t < NORMAL_CLOSE:
            out[session.date()] = t
    return out


def close_et(session: dt.date) -> dt.time:
    """Regular-session close (ET wall time) for `session`: 16:00, or 13:00 on early closes."""
    return _early_closes().get(session, NORMAL_CLOSE)


def is_early_close(session: dt.date) -> bool:
    return close_et(session) < NORMAL_CLOSE


def n_regular_minutes(session: dt.date) -> int:
    """Number of regular minutes (390 normally, 210 on a 13:00 early close)."""
    c = close_et(session)
    return (c.hour * 60 + c.minute) - (RTH_OPEN.hour * 60 + RTH_OPEN.minute)
