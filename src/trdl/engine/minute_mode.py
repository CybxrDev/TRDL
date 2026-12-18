"""Engine minute mode (M5 spec §6, §6.3): candidate-day minute access for `simulate`.

`MinuteMode` bundles the minute source (normally `trdl.minute.cache.MinuteSource`), the
point-in-time `ticker_map` and the `MinuteFillConfig`. It is NOT part of `EngineConfig`, so the
strategy hash is the same in daily and minute mode (`fill_model` is an execution model,
recorded in the run log next to the engine config).

Invariants:
- Candidate-day loading: `frames(d, sids)` is called by the engine at most once per session,
  only while processing d, only for sids with an opening fill on d or an active
  stop/target/trailing level on d (and a day bar on d). Minute data of d is never visible to
  signals of d (signals use the close of d and fill at d+1).
- Determinism: the read log `(session, src_sha256)` is hashed into `source_hash()`; same
  inputs and same cache contents ⇒ byte-identical results (D-047).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import polars as pl

from trdl.engine.minute_fills import MinuteFillConfig
from trdl.hashing import sha256_json

FILL_MODELS = ("daily", "minute")


class MinuteSourceLike(Protocol):
    read_log: list[tuple[dt.date, str]]

    def for_session(
        self, session: dt.date, sids: Iterable[str], ticker_map: pl.DataFrame
    ) -> dict[str, pl.DataFrame]: ...


@dataclass
class MinuteMode:
    """`fill_model="minute"` inputs. `calls` lists the sessions for which minutes were asked."""

    source: MinuteSourceLike
    ticker_map: pl.DataFrame
    cfg: MinuteFillConfig = field(default_factory=MinuteFillConfig)
    calls: list[tuple[dt.date, tuple[str, ...]]] = field(default_factory=list)

    def frames(self, session: dt.date, sids: Iterable[str]) -> dict[str, pl.DataFrame]:
        want = tuple(sorted(set(sids)))
        if not want:
            return {}
        self.calls.append((session, want))
        return self.source.for_session(session, want, self.ticker_map)

    def source_hash(self) -> str:
        """sha256 over the sorted distinct (session, src_sha256) pairs actually read."""
        pairs = sorted({(d.isoformat(), sha) for d, sha in self.source.read_log})
        return sha256_json([list(p) for p in pairs])

    def describe(self) -> dict[str, Any]:
        """Run-log / report record of the fill model (spec §6.3)."""
        return {
            "fill_model": "minute",
            **asdict(self.cfg),
            "minute_source_hash": self.source_hash(),
        }
