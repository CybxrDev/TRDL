"""DSL `prepare` benchmark (spec M2 §14).

Builds a synthetic full-market year chunk (default 10 000 sids × 400 sessions incl. warm-up:
random-walk OHLCV with halts, late listings and a few splits/dividends) through the engine's
own frame builder (`bars.adjust` → `SimInputs.from_chunk`), writes it to a temp Parquet file,
then times `CompiledStrategy.prepare_with_state` for each rule in a FRESH child process and
reports wall time and the child's peak RSS (frame + prepare; the engine holds the frame too).

Targets (§14): `prepare` < 20 s and peak RSS < 3 GB for a rule with ≤ 30 DAG nodes.

    uv run python scripts/bench_dsl.py                       # examples + 30-node + M7 rule
    uv run python scripts/bench_dsl.py --sids 500 --sessions 120 rules/examples/sma_dip.trdl

No real data is read; nothing is written outside a temporary directory.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "rules" / "examples").glob("*.trdl"))

# ≈30 DAG nodes: time series, smoothing, cross-section, `of`, stateful exit, ranking
HEAVY = """name: bench_heavy
universe: price > 5 and avg_dollar_volume(20) > 5M
entry:
  when: of("SPY", close > sma(50)) and rsi(2) < 30 and close > sma(100)
    and zscore(close, 20) < -0.5 and percentile(return(20)) > 0.3
    and volatility(20) < 0.8
  rank: xs_zscore(return(5)) asc top 20
exit:
  stop: 2 * atr(14)
  max_hold: 10d
  when: close > sma(5) or gain > 5%
size: 5% of equity
"""


# Long_short legs + grouped cross-section (`by=`, `winsorize`) + SPY beta hedge (no event
# provider needed: the group key is a volatility bucket, not SIC)
HEAVY_M7 = """name: bench_m7_ls_hedge
direction: long_short
universe: price > 5 and avg_dollar_volume(20) > 5M
entry:
  when: return(126) > 0
  rank: xs_zscore(winsorize(return(126) - return(21), 0.05, by=volatility(63) * 4), by=volatility(63) * 4) desc top 20
entry_short:
  when: return(126) < 0
  rank: xs_zscore(winsorize(return(126) - return(21), 0.05, by=volatility(63) * 4), by=volatility(63) * 4) asc top 20
exit:
  stop: 20%
size: weight by 1 / volatility(63)
portfolio:
  max_positions: 20
  rebalance: monthly
  reweight: yes
  hedge: SPY
"""


def _uses_events(text: str) -> bool:
    """The rule reads EDGAR data (filings, insiders, SIC, XBRL): no provider in the bench."""
    from trdl.dsl.check import check_source

    return bool(check_source(text).uses_events)


def _peak_rss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)  # macOS: bytes; Linux: KiB


def _sessions(n: int) -> list[dt.date]:
    out, d = [], dt.date(2021, 1, 4)
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def build_frame(n_sids: int, n_sessions: int, seed: int) -> tuple[pl.DataFrame, list[dt.date]]:
    """Synthetic chunk → engine strategy frame (vectorised; no per-row Python)."""
    from trdl.config import EngineConfig
    from trdl.data.store import ACTIONS_SCHEMA, Chunk, ChunkStats
    from trdl.engine.bars import adjust
    from trdl.engine.engine import SimInputs

    rng = np.random.default_rng(seed)
    cal = _sessions(n_sessions)
    lr = rng.normal(0.0003, 0.02, (n_sids, n_sessions))
    close = rng.uniform(3.0, 150.0, (n_sids, 1)) * np.exp(np.cumsum(lr, axis=1))
    opn = close * np.exp(rng.normal(0, 0.01, close.shape))
    high = np.maximum(opn, close) * (1 + rng.uniform(0, 0.02, close.shape))
    low = np.minimum(opn, close) * (1 - rng.uniform(0, 0.02, close.shape))
    vol = rng.uniform(5e4, 5e6, (n_sids, 1)) * np.exp(rng.normal(0, 0.3, close.shape))
    keep = rng.random(close.shape) > 0.02  # halts / missing bars
    start = np.where(rng.random(n_sids) < 0.05, rng.integers(0, n_sessions, n_sids), 0)
    keep &= np.arange(n_sessions)[None, :] >= start[:, None]
    sid_idx, ses_idx = np.nonzero(keep)
    sids = np.array([f"S{i:05d}" for i in range(n_sids)])
    sids[0] = "S_SPY"
    tickers = np.array([f"T{i:05d}" for i in range(n_sids)])
    tickers[0] = "SPY"
    bars = pl.DataFrame(
        {
            "sid": sids[sid_idx],
            "session": pl.Series(np.array(cal, dtype="datetime64[D]")[ses_idx]).cast(pl.Date),
            "ticker": tickers[sid_idx],
            "src": np.full(sid_idx.size, "day"),
            "open": opn[keep],
            "high": high[keep],
            "low": low[keep],
            "close": close[keep],
            "volume": vol[keep],
        }
    ).sort(["sid", "session"])
    del lr, close, opn, high, low, vol, keep
    k = max(1, n_sids // 200)
    sp = pl.DataFrame(
        {
            "sid": sids[rng.choice(n_sids, k, replace=False)],
            "execution_date": [cal[int(j)] for j in rng.integers(1, n_sessions, k)],
            "ratio": rng.choice([2.0, 3.0, 0.5], k),
        }
    )
    dv = pl.DataFrame(
        {
            "sid": sids[rng.choice(n_sids, 4 * k, replace=False)],
            "ex_date": [cal[int(j)] for j in rng.integers(1, n_sessions, 4 * k)],
            "cash_amount": rng.uniform(0.05, 0.5, 4 * k),
        }
    )
    cfg = EngineConfig()
    adj = adjust(bars, sp, dv, min_factor=cfg.dividend_min_factor)
    del bars
    attrs = pl.DataFrame(
        {
            "sid": sids,
            "as_of": [cal[0]] * n_sids,
            "type": np.where(rng.random(n_sids) < 0.97, "CS", "ETF"),
            "identity_uncertain": rng.random(n_sids) < 0.01,
        }
    )
    first = max(0, n_sessions - 252)
    chunk = Chunk(
        year=cal[-1].year, start=cal[first], end=cal[-1], sessions=tuple(cal[first:]),
        warmup=tuple(cal[:first]), bars=adj.bars, actions=pl.DataFrame(schema=ACTIONS_SCHEMA),
        flags=adj.flags, stats=ChunkStats(adj.bars.height, 0, 0, 0), attrs=attrs,
    )  # fmt: skip
    frame = SimInputs.from_chunk(chunk, cfg).frame
    assert frame is not None
    return frame, cal


def child(frame_path: str, rule: str, first: str) -> None:
    """Load the frame, run `prepare_with_state` once, print one JSON line."""
    from trdl.dsl.strategy import load_rule
    from trdl.strategies.panel import PanelContext

    frame = pl.read_parquet(frame_path)
    sessions = tuple(frame.get_column("session").unique().sort().to_list())
    strat = load_rule(Path(rule) if rule.endswith(".trdl") else rule)
    ctx = PanelContext(sessions, dt.date.fromisoformat(first))
    rss0 = _peak_rss_bytes()
    t0 = time.perf_counter()
    panel = strat.prepare_with_state(frame, ctx)
    secs = time.perf_counter() - t0
    out = {
        "rule": strat.display_name,
        "nodes": len(strat.plan.nodes),
        "rows": frame.height,
        "seconds": round(secs, 2),
        "peak_rss_gb": round(_peak_rss_bytes() / 2**30, 2),
        "frame_rss_gb": round(rss0 / 2**30, 2),
        "entries": int(panel.get_column("e").sum()),
    }
    print(json.dumps(out))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rules", nargs="*", help="rule files (default: examples + a 30-node rule)")
    ap.add_argument("--sids", type=int, default=10_000)
    ap.add_argument("--sessions", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--child", nargs=3, metavar=("FRAME", "RULE", "FIRST"), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.child:
        child(*args.child)
        return 0
    t0 = time.perf_counter()
    frame, cal = build_frame(args.sids, args.sessions, args.seed)
    build_s = time.perf_counter() - t0
    first = cal[max(0, args.sessions - 252)].isoformat()
    print(f"frame: {args.sids} sids x {args.sessions} sessions = {frame.height} rows, "
          f"{frame.width} cols, {frame.estimated_size() / 2**30:.2f} GiB, built in {build_s:.1f} s")  # fmt: skip
    rules = [str(p) for p in (args.rules or EXAMPLES)]
    results = []
    with tempfile.TemporaryDirectory(prefix="trdl-bench-") as tmp:
        path = str(Path(tmp) / "frame.parquet")
        frame.write_parquet(path)
        del frame
        for r in rules if args.rules else [*rules, HEAVY, HEAVY_M7]:
            if r.endswith(".trdl") and _uses_events(Path(r).read_text()):
                print(f"skip {Path(r).name}: needs an event provider")
                continue
            proc = subprocess.run(
                [sys.executable, __file__, "--child", path, r, first],
                capture_output=True, text=True, check=False,
            )  # fmt: skip
            if proc.returncode != 0:
                print(f"FAILED {r[:40]!r}:\n{proc.stderr[-2000:]}")
                return 1
            res = json.loads(proc.stdout.strip().splitlines()[-1])
            results.append(res)
            ok = res["seconds"] < 20 and res["peak_rss_gb"] < 3
            print(f"{res['rule']:<20} nodes={res['nodes']:>3} prepare={res['seconds']:>6.2f} s "
                  f"peak_rss={res['peak_rss_gb']:.2f} GB (frame {res['frame_rss_gb']:.2f}) "
                  f"entries={res['entries']} {'OK' if ok else 'OVER TARGET'}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
