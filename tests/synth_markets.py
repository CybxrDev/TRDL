"""Synthetic markets for the M3 sanity suite (T-SANITY-1..3, T-E2E-M3).

All prices are generated here from seeded RNGs (never real data) as `test_engine.Mkt` specs
(`build(settings, m)` writes them). Every market has a `SPY` series used as the benchmark.

* `planted_edge_mkt`: random-walk stocks with occasional deep opening gaps down (`gap`) that
  are followed by `drift_days` sessions of positive open→close drift (`drift_bps` per day).
  A rule entering after `gap < g` (for any g between the noise gaps and `gap`) captures the
  drift; random entries do not. Overnight noise gaps are tiny (σ = 0.3 %), so g in
  −7 %..−3 % selects exactly the planted events.
* `random_walk_mkt`: the same stocks with no edge at all (i.i.d. log returns, mean 0);
  overnight gaps σ = 1 % so gap rules trade often.
* `market_proxy_mkt`: only `SPY`, a drifting random walk (positive Sharpe, pure beta).
"""

from __future__ import annotations

import datetime as dt
import math
import random

from synth import business_days
from test_engine import Mkt

VOLUME = 3e6  # shares/day: at ~$30–80 → mdv20 ≥ $90 M (cost tier T1/T2)


def research_override(dev: tuple[str, str], val: tuple[str, str]) -> dict[str, object]:
    """`TRDL_PERIODS_OVERRIDE` payload putting dev/val on the synthetic sessions."""
    return {"dev": list(dev), "val": list(val), "reason": "synthetic M3 sanity market"}


def _bar(o: float, c: float, rng: random.Random) -> tuple[float, float, float, float, float]:
    h = max(o, c) * (1 + rng.uniform(0, 0.004))
    lo = min(o, c) * (1 - rng.uniform(0, 0.004))
    return (o, h, lo, c, VOLUME * rng.uniform(0.8, 1.2))


def _spy(m: Mkt, rng: random.Random, mu: float = 0.0003, vol: float = 0.01) -> None:
    px = 300.0
    for d in m.sessions:
        o = px * math.exp(rng.gauss(0, 0.002))
        c = o * math.exp(rng.gauss(mu, vol))
        m.bars.setdefault("SPY", {})[d] = (o, max(o, c), min(o, c), c, 5e7)
        px = c


def sessions(start: dt.date, end: dt.date) -> list[dt.date]:
    return business_days(start, end)


def planted_edge_mkt(
    sess: list[dt.date],
    n: int = 20,
    seed: int = 1,
    *,
    event_p: float = 0.02,
    gap: float = -0.09,
    drift_bps: float = 60.0,
    drift_days: int = 3,
    vol: float = 0.015,
) -> Mkt:
    """Stocks with planted post-gap drift (module doc)."""
    rng = random.Random(seed)
    m = Mkt(list(sess))
    for k in range(n):
        t = f"E{k:02d}"
        px = rng.uniform(30, 80)
        left = 0  # remaining drift sessions after an event
        for i, d in enumerate(sess):
            event = left == 0 and i > 40 and rng.random() < event_p
            o = px * (1 + gap) if event else px * math.exp(rng.gauss(0, 0.003))
            mu = drift_bps / 1e4 if left > 0 and not event else 0.0
            c = o * math.exp(rng.gauss(mu, vol))
            m.bars.setdefault(t, {})[d] = _bar(o, c, rng)
            left = drift_days if event else max(left - 1, 0)
            px = c
    _spy(m, rng)
    return m


def random_walk_mkt(sess: list[dt.date], n: int = 12, seed: int = 2, vol: float = 0.02) -> Mkt:
    """No edge anywhere: i.i.d. zero-mean log returns, overnight gaps σ = 1 %."""
    rng = random.Random(seed)
    m = Mkt(list(sess))
    for k in range(n):
        t = f"N{k:02d}"
        px = rng.uniform(30, 80)
        for d in sess:
            o = px * math.exp(rng.gauss(0, 0.01))
            c = o * math.exp(rng.gauss(0, vol))
            m.bars.setdefault(t, {})[d] = _bar(o, c, rng)
            px = c
    _spy(m, rng, mu=0.0)
    return m


def market_proxy_mkt(sess: list[dt.date], seed: int = 3) -> Mkt:
    """Only `SPY`: a drifting random walk (annualised Sharpe ≈ 1.2)."""
    m = Mkt(list(sess))
    _spy(m, random.Random(seed), mu=0.0008, vol=0.01)
    return m


__all__ = [
    "market_proxy_mkt",
    "planted_edge_mkt",
    "random_walk_mkt",
    "research_override",
    "sessions",
]
