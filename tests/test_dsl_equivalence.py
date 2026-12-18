"""T-EQ-1 (M2 §15): `rules/examples/sma_dip.trdl` reproduces M1 `SmaDip` trades.

Two levels:
* a random synthetic panel (≥ 200 sids, ≥ 300 sessions, splits, dividends, delistings) run
  through `simulate_store` with both strategies: identical `trades.csv` / `equity.csv` rows
  (decisions exact, floats within D-026 tolerance; differing rows are listed in the failure);
* the M1 E2E fixture through the CLI (`tests/test_dsl_cli.py`).

All data is synthetic, built in code.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import math
import random
from pathlib import Path

import pytest
from synth import business_days
from test_engine import Mkt, build, clean

from trdl.config import EngineConfig, Settings
from trdl.data.store import Store
from trdl.dsl import load_rule
from trdl.engine.engine import equity_csv_bytes, simulate_store
from trdl.report.trades import trades_csv_bytes
from trdl.strategies.sma_dip import SmaDip

ROOT = Path(__file__).resolve().parents[1]
SMA_DIP_RULE = ROOT / "rules" / "examples" / "sma_dip.trdl"
SESS = business_days(dt.date(2022, 6, 1), dt.date(2023, 9, 29))
REL = 1e-9  # D-026


def wide_mkt(n: int = 200, seed: int = 3) -> Mkt:
    """Random walks with splits, dividends and delistings (bars stop, `delisted` set)."""
    rng = random.Random(seed)
    m = Mkt(list(SESS))
    s = m.sessions
    for k in range(n):
        t = f"W{k:03d}"
        px = rng.uniform(4, 80)
        vol_scale = rng.choice((0.05e6, 0.3e6, 1e6, 3e6))
        sigma = rng.choice((0.015, 0.03, 0.05))
        last = len(s) if k % 10 != 9 else rng.randrange(len(s) // 3, len(s) - 5)
        first = 0 if k % 7 != 6 else rng.randrange(1, len(s) // 2)
        for d in s[first:last]:
            o = px * math.exp(rng.gauss(0, sigma / 3))
            c = o * math.exp(rng.gauss(0, sigma))
            h = max(o, c) * (1 + rng.uniform(0, sigma))
            lo = min(o, c) * (1 - rng.uniform(0, sigma))
            m.bars.setdefault(t, {})[d] = (o, h, lo, c, vol_scale * rng.uniform(0.5, 1.5))
            px = c
        if last < len(s):
            m.delisted[t] = s[last - 1] + dt.timedelta(days=1)
        days = sorted(m.bars[t])
        if k % 5 == 0 and len(days) > 60:
            sd = days[rng.randrange(30, len(days) - 10)]
            ratio = rng.choice((2.0, 3.0, 0.5))
            m.splits.append((t, sd, 1.0, ratio))
            for d in days[days.index(sd) :]:
                o, h, lo, c, v = m.bars[t][d]
                m.bars[t][d] = (o / ratio, h / ratio, lo / ratio, c / ratio, v * ratio)
        if k % 3 == 1 and len(days) > 40:
            for _ in range(2):
                d = days[rng.randrange(20, len(days))]
                m.divs.append((t, d, round(m.bars[t][d][3] * rng.uniform(0.003, 0.02), 2), "USD"))
    return m


def _rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode())))


def _same(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return math.isclose(x, y, rel_tol=REL, abs_tol=1e-9)


def csv_diffs(a: bytes, b: bytes, key: str) -> list[str]:
    """Rows that differ beyond D-026 tolerance, as readable lines (empty = equivalent)."""
    ra, rb = _rows(a), _rows(b)
    out: list[str] = []
    if ra and rb and list(ra[0]) != list(rb[0]):
        out.append(f"columns differ: {list(ra[0])} vs {list(rb[0])}")
    if len(ra) != len(rb):
        out.append(f"row count {len(ra)} vs {len(rb)}")
    for x, y in zip(ra, rb, strict=False):
        bad = {f: (x[f], y.get(f)) for f in x if not _same(x[f], y.get(f, ""))}
        if bad:
            ident = (x.get(key), x.get("sid"), x.get("signal_session"))
            out.append(f"{ident}: {dict(list(bad.items())[:4])}")
    return out


def run_both(settings: Settings, m: Mkt, cfg: EngineConfig, lo: int = 40):
    build(settings, m)
    st = Store(settings, code_version=clean)
    start, end = m.sessions[lo], m.sessions[-1]
    m1, _ = simulate_store(st, SmaDip(), cfg, start, end)
    dsl, _ = simulate_store(st, load_rule(SMA_DIP_RULE), cfg, start, end)
    return m1, dsl


@pytest.mark.parametrize("costs", [True, False])
def test_t_eq_1_trades_and_equity_identical_on_random_panel(
    settings: Settings, costs: bool
) -> None:
    m = wide_mkt()
    assert len(m.bars) >= 200 and len(m.sessions) >= 300 and m.splits and m.divs and m.delisted
    m1, dsl = run_both(settings, m, EngineConfig(costs_enabled=costs))
    assert len(m1.trades) >= 100, "test needs many trades to be meaningful"
    reasons = {t.exit_reason for t in m1.trades}
    assert {"target", "stop", "time"} <= reasons, reasons
    assert any(t.exit_reason.startswith("delist") for t in m1.trades), reasons
    assert any(t.split_ratio_during_hold != 1.0 for t in m1.trades)
    tdiff = csv_diffs(trades_csv_bytes(m1.trades), trades_csv_bytes(dsl.trades), "trade_id")
    ediff = csv_diffs(equity_csv_bytes(m1.equity), equity_csv_bytes(dsl.equity), "session")
    assert not tdiff, "trade flips (D-026):\n" + "\n".join(tdiff[:20])
    assert not ediff, "equity flips (D-026):\n" + "\n".join(ediff[:20])
    assert dsl.counters.get("gross_limited", 0) == 0


def test_spec_default_max_gross_would_drop_m1_entries(settings: Settings) -> None:
    """Why `sma_dip.trdl` sets `max_gross: 200%`: with the DSL
    default of 100 %, entries M1 takes are dropped (`gross_limited`) once held positions have
    gained, and the trade lists diverge."""
    m = wide_mkt()
    build(settings, m)
    st = Store(settings, code_version=clean)
    text = SMA_DIP_RULE.read_text()
    assert "max_gross: 200%" in text
    spec_text = text.replace("  max_gross: 200%\n", "")
    start, end = m.sessions[40], m.sessions[-1]
    m1, _ = simulate_store(st, SmaDip(), EngineConfig(), start, end)
    dflt, _ = simulate_store(st, load_rule(spec_text), EngineConfig(), start, end)
    assert dflt.counters["gross_limited"] > 0
    assert csv_diffs(trades_csv_bytes(m1.trades), trades_csv_bytes(dflt.trades), "trade_id")
