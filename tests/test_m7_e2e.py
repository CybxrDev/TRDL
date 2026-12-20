"""End to end (M7 spec §11, §12): every `rules/examples/m7` example through the CLI on a
synthetic store with SIC + XBRL tables — `rule check`, `rule explain`, `rule backtest` with its
extra artifacts (`resizes.csv`, `hedge_trades.csv`, leg metrics, `data_notes`, assumption
lines) — the ensemble file (`ensemble check/register/run`), the golden hashes of the new
examples, and T-EQ-M7 (every pre-M7 example gives the `results_hash` it gave before M7, daily
and minute fill models; `tests/golden/results_pre_m7.json` was produced by
`equivalence_hashes()` on the pre-M7 tree `3e8ab730`).

Synthetic data only; every run writes into the test's own data dir."""

from __future__ import annotations

import datetime as dt
import json
import math
import random
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from test_engine import CFG, Mkt, build, clean, sid
from test_m7_lookahead import (
    ENG_LO,
    ENG_SESS,
    IDS,
    M7_DIR,
    M7_EXAMPLES,
    m7_market,
    sic_tables,
    stocks,
    xbrl_facts,
)

from trdl import cli
from trdl.config import Settings
from trdl.data.paths import DataPaths
from trdl.dsl.strategy import load_rule
from trdl.strategies import strategy_hash

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
START, END = ENG_SESS[ENG_LO], ENG_SESS[-1]
PERIODS = json.dumps({"dev": [str(START), str(END)], "val": ["2024-07-01", "2024-12-31"],
                      "reason": "synthetic example-rule e2e"})  # fmt: skip


# =========================================================================== synthetic store


def write_edgar(settings: Settings, m: Mkt) -> None:
    """SIC history, today's SIC, the CIK map (cik = sid), XBRL values and (empty) event tables
    into the store's `edgar/` dir, as `trdl edgar ingest` lays them out."""
    from trdl.edgar.xbrl import pit_values

    e = DataPaths.from_settings(settings).edgar
    e.mkdir(parents=True, exist_ok=True)
    hist, now = sic_tables(ENG_SESS, None)
    hist.with_columns(
        pl.format("adsh-{}", pl.int_range(pl.len())).alias("adsh"),
        pl.lit(None, pl.Datetime("us", "America/New_York")).alias("acceptance_et"),
    ).write_parquet(e / "sic_history.parquet")
    now.write_parquet(e / "companies.parquet")
    pl.DataFrame(
        {"cik": [sid(t) for t in stocks()], "sid": [sid(t) for t in stocks()]}
    ).with_columns(
        pl.lit(m.sessions[0]).alias("start"), pl.lit(None, pl.Date).alias("end"),
        pl.lit("CS").alias("type"), pl.lit("test").alias("basis"),
        pl.lit(1, pl.Int32).alias("share_class_count"),
    ).write_parquet(e / "cik_sid.parquet")  # fmt: skip
    facts = xbrl_facts()
    pit_values(facts).write_parquet(e / "xbrl_values.parquet")
    facts.write_parquet(e / "xbrl_facts.parquet")  # eps() restates from facts (D-079 M-5)
    empty = pl.DataFrame(schema={"cik": pl.String, "available_session": pl.Date})
    for table in ("filing_events", "insider_events"):
        (e / table / "year=2024").mkdir(parents=True, exist_ok=True)
        empty.write_parquet(e / table / "year=2024" / "data.parquet")


@pytest.fixture
def store(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Settings:
    m = m7_market()
    build(settings, m)
    write_edgar(settings, m)
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    monkeypatch.setenv("TRDL_PERIODS_OVERRIDE", PERIODS)
    monkeypatch.setattr("trdl.engine.engine.code_git_sha", lambda _root: clean())
    monkeypatch.setattr("trdl.safeguards.runlog.code_git_sha", lambda _root: clean())
    monkeypatch.setattr("trdl.eval.ensemble.code_git_sha", lambda _root: clean())
    return settings


def _last_run(settings: Settings) -> Any:
    from trdl.safeguards.runlog import RunLog

    return RunLog.from_settings(settings).list_runs()[-1]


# =========================================================================== rule check/explain


@pytest.mark.parametrize("path", M7_EXAMPLES, ids=IDS)
def test_rule_check_and_explain(path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["rule", "check", str(path)]) == cli.EXIT_OK
    out = capsys.readouterr().out
    cs = load_rule(path)
    assert f"rule_body_hash: {cs.rule_body_hash}" in out
    assert cli.main(["rule", "explain", str(path)]) == cli.EXIT_OK
    assert cs.display_name in capsys.readouterr().out


# =========================================================================== rule backtest


def _artifacts_ok(name: str, run_dir: Path, metrics: dict[str, Any], summary: str) -> None:
    """The extra outputs each M7 feature promises (spec §2.3, §3.2, §4.2, §5.3, §6.2, §7.2)."""
    files = {p.name for p in run_dir.iterdir()}
    eq = pl.read_csv(run_dir / "equity.csv")
    if name == "momentum_ls":
        legs = metrics["long_short"]
        assert legs["long_leg"]["n_trades"] > 0 and legs["short_leg"]["n_trades"] > 0
        assert "ASSUMPTION long_short" in summary
    if name == "lowvol_hedged":
        assert "hedge_trades.csv" in files and {"hedge_value", "hedge_pnl_cum"} <= set(eq.columns)
        assert (
            metrics["hedge"]["unhedged_attribution"]["label"] == "attribution, not a separate run"
        )
    if name == "momentum_voltarget":
        assert "resizes.csv" in files and {"vol_scale", "realised_vol"} <= set(eq.columns)
        assert "vol_scale" in pl.read_csv(run_dir / "resizes.csv")["reason"].to_list()
    if name in ("industry_reversal", "momentum_ls", "gp_full_value"):  # read SIC (strict)
        notes = metrics["data_notes"]
        assert notes.get("sic_rows_pit", 0) > 0
        if name != "industry_reversal":  # its universe needs a known sic2 (coalesce → false)
            # R03 has only today's SIC: strict mode reads it as null and says so (§2.3, M-6)
            assert notes.get("sic_rows_hindsight", 0) > 0
            assert "SIC" in summary.split("## Assumptions")[1]
    if name in NEXT_CLOSE_RULES:
        assert "## Assumptions" in summary and "close" in summary.split("## Assumptions")[1]
    if name not in ("lowvol_hedged",):
        assert "hedge_trades.csv" not in files
    if name not in ("momentum_voltarget", "value_capweight"):
        assert "resizes.csv" not in files


NEXT_CLOSE_RULES = ("tom_next_close", "overnight_hold")


@pytest.mark.slow
@pytest.mark.parametrize("path", M7_EXAMPLES, ids=IDS)
def test_rule_backtest_on_synthetic_store(
    path: Path, store: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["rule", "backtest", str(path), "--period", "dev"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    run_dir = Path(next(x for x in out.splitlines() if x.startswith("run_dir:")).split()[1])
    run = _last_run(store)
    assert run.status == "ok" and run.strategy_hash == strategy_hash(load_rule(path), CFG)  # type: ignore[arg-type]
    metrics = json.loads(run.metrics_json)
    assert metrics["n_trades"] > 0, f"{path.stem}: no trades on the synthetic store"
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    _artifacts_ok(path.stem, run_dir, metrics, summary)


def test_rule_backtest_long_short_hedge_fast(
    store: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    """The default (non-slow) suite runs the two heaviest-featured examples via the CLI."""
    for name in ("momentum_ls", "lowvol_hedged"):
        path = M7_DIR / f"{name}.trdl"
        assert cli.main(["rule", "backtest", str(path), "--period", "dev"]) == cli.EXIT_OK
        out = capsys.readouterr().out
        run_dir = Path(next(x for x in out.splitlines() if x.startswith("run_dir:")).split()[1])
        metrics = json.loads(_last_run(store).metrics_json)
        _artifacts_ok(name, run_dir, metrics, (run_dir / "summary.md").read_text())


# =========================================================================== ensemble (G7)

ENS = M7_DIR / "passers_demo.trdl-ens"


def test_ensemble_members_are_m7_examples_with_current_hashes() -> None:
    from trdl.dsl.ensemble import parse_ensemble

    for mem in parse_ensemble(ENS.read_text(encoding="utf-8")).members:
        assert mem.path.startswith("rules/examples/m7/")
        assert load_rule(ROOT / mem.path).rule_body_hash == mem.hash


def test_ensemble_register_and_run(store: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    from trdl.safeguards.runlog import RunLog

    assert cli.main(["ensemble", "check", str(ENS)]) == cli.EXIT_OK
    assert cli.main(["ensemble", "run", str(ENS)]) == cli.EXIT_USAGE  # unregistered
    assert cli.main(["ensemble", "register", str(ENS)]) == cli.EXIT_OK
    assert cli.main(["ensemble", "register", str(ENS)]) == cli.EXIT_USAGE  # once only
    capsys.readouterr()
    assert cli.main(["ensemble", "run", str(ENS), "--period", "dev"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "counted trial" in out
    runs = RunLog.from_settings(store).list_runs()
    ens = [r for r in runs if r.run_kind == "backtest"]
    comps = [r for r in runs if r.run_kind == "component"]
    assert len(ens) == 1 and len(comps) == 2
    assert {c.parent_run_id for c in comps} == {ens[0].run_id}
    assert all(not c.counts_as_trial for c in comps) and ens[0].counts_as_trial


# =========================================================================== golden hashes


def test_m7_example_golden_hashes() -> None:
    """T-HASH-M7 for the new examples: `rule_hashes.json["m7_examples"]` (captured by
    `scripts/capture_golden_hashes.py --capture-m7-examples`); an edit to an example or a
    hash drift in the language/engine config fails here."""
    from trdl.dsl.ensemble import (
        ensemble_hash,
        ensemble_strategy_hash,
        load_ensemble,
        parse_ensemble,
    )

    golden = json.loads((GOLDEN / "rule_hashes.json").read_text(encoding="utf-8"))["m7_examples"]
    files = sorted(p.relative_to(ROOT).as_posix() for p in M7_DIR.iterdir()
                   if p.suffix in (".trdl", ".trdl-ens"))  # fmt: skip
    assert sorted(golden) == files
    for rel, want in sorted(golden.items()):
        if rel.endswith(".trdl"):
            cs = load_rule(ROOT / rel)
            got = {"rule_body_hash": cs.rule_body_hash,
                   "strategy_hash": strategy_hash(cs, CFG)}  # type: ignore[arg-type]  # fmt: skip
        else:
            text = (ROOT / rel).read_text(encoding="utf-8")
            loaded = load_ensemble(text, root=ROOT)
            got = {"ensemble_hash": ensemble_hash(parse_ensemble(text)),
                   "strategy_hash": ensemble_strategy_hash(loaded, CFG)}  # fmt: skip
        assert got == want, rel


# =========================================================================== T-EQ-M7

PRE_M7 = ROOT / "rules" / "examples"
EQ_GOLDEN = GOLDEN / "results_pre_m7.json"


def _gap_days(m: Mkt) -> list[tuple[str, int, bool]]:
    """(ticker, session index, gap up?) for the injected gap sessions of `eq_market`."""
    split_days = {(t, d) for t, d, _f, _to in m.splits}
    out = []
    for k, t in enumerate(stocks()):
        for j in range(ENG_LO - 30 + k % 9, len(m.sessions) - 1, 9):
            if (t, m.sessions[j]) not in split_days:
                out.append((t, j, (j // 9 + k) % 2 == 0))
    return out


def eq_market() -> Mkt:
    """`m7_market` plus opening gaps (+5 % / −6 %, closing above the open) every 9 sessions per
    stock, so the gap and 8-K examples trade."""
    m = m7_market()
    for t, j, up in _gap_days(m):
        bs = m.bars[t]
        pc = bs[m.sessions[j - 1]][3]
        o = pc * (1.05 if up else 0.94)
        c = o * 1.01
        bs[m.sessions[j]] = (o, c * 1.005, o * 0.995, c, bs[m.sessions[j]][4])
    return m


def _eq_events(m: Mkt) -> pl.DataFrame:
    """8-K item 2.02 filings on the gap-up sessions, other 8-Ks, and insider-buy clusters (two
    directors on consecutive sessions) for the event examples (sid = `S_Rxx`)."""
    rows = []
    for t, j, up in _gap_days(m):
        rows.append((sid(t), "filed", m.sessions[j], "8-K", ["2.02"] if up else ["7.01"], None))
    for k, t in enumerate(stocks()):
        for j in range(ENG_LO - 20 + k, len(m.sessions) - 1, 30):
            for i in (j, j + 1):
                rows.append((sid(t), "insider_buy", m.sessions[i], None, None, 60_000.0 + i % 2))
        for j in range(ENG_LO + 3 + k, len(m.sessions), 23):
            rows.append((sid(t), "insider_sell", m.sessions[j], None, None, 15_000.0))
    return pl.DataFrame(
        rows, orient="row",
        schema={"sid": pl.Utf8, "kind": pl.Utf8, "available_session": pl.Date, "form": pl.Utf8,
                "items": pl.List(pl.Utf8), "value": pl.Float64},
    ).with_columns(any_officer=pl.col("value") == 60_001.0, any_director=pl.col("value") >= 60_000,
                   ceo_cfo=pl.lit(False))  # fmt: skip


class _MinuteBars:
    """Deterministic minute source: 390 one-minute bars per requested (session, sid) walking
    from the day bar's open to its close inside [low, high] (seeded by sid and session)."""

    def __init__(self, m: Mkt) -> None:
        self.day = {(sid(t), d): b for t, bs in m.bars.items() for d, b in bs.items()}

    def for_session(self, session: dt.date, sids: Any, ticker_map: pl.DataFrame) -> dict:
        out = {}
        for s in tuple(sids):
            if (s, session) not in self.day:
                continue
            o, h, lo, c, v = self.day[(s, session)]
            rng = random.Random(f"{s}{session}")
            px, rows = o, []
            for i in range(390):
                nxt = o + (c - o) * (i + 1) / 390 + (h - lo) * 0.2 * math.sin(i / 17 + rng.random())
                nxt = min(max(nxt, lo), h) if i < 389 else c
                rows.append((i, px, max(px, nxt), min(px, nxt), nxt, v / 390))
                px = nxt
            out[s] = pl.DataFrame(
                rows, orient="row",
                schema={"minute_idx": pl.Int16, "open": pl.Float64, "high": pl.Float64,
                        "low": pl.Float64, "close": pl.Float64, "volume": pl.Float64},
            ).with_columns(pl.lit(s).alias("ticker")).select(
                "ticker", "minute_idx", "open", "high", "low", "close", "volume"
            )  # fmt: skip
        return out


def equivalence_hashes(settings: Settings) -> dict[str, str]:
    """`{"<example>/<daily|minute>": results_hash}` of every pre-M7 example on one synthetic
    store (also run on the pre-M7 tree to produce the golden file; uses only APIs that exist
    there)."""
    from trdl.data.store import Store
    from trdl.dsl.indicators.events import InMemoryEventProvider
    from trdl.engine.engine import results_hash, simulate_store
    from trdl.engine.minute_fills import MinuteFillConfig
    from trdl.engine.minute_mode import MinuteMode

    m = eq_market()
    build(settings, m)
    st = Store(settings, code_version=clean)
    ev = _eq_events(m)
    out = {}
    for path in sorted(PRE_M7.glob("*.trdl")):
        for mode in ("daily", "minute"):
            strat = load_rule(path)
            strat.plan.event_provider = InMemoryEventProvider(ev, m.sessions)
            mm = None
            if mode == "minute":
                mm = MinuteMode(_MinuteBars(m), st.ticker_map(), MinuteFillConfig())
            state, _ = simulate_store(st, strat, CFG, START, END, minute=mm)
            out[f"{path.stem}/{mode}"] = results_hash(state)
    return out


@pytest.mark.slow
def test_t_eq_m7_pre_m7_examples_identical_results(settings: Settings) -> None:
    want = json.loads(EQ_GOLDEN.read_text(encoding="utf-8"))
    got = equivalence_hashes(settings)
    assert sorted(got) == sorted(want["results"])
    assert {k: got[k] for k in sorted(got)} == want["results"]


def test_t_eq_m7_golden_covers_every_pre_m7_example() -> None:
    want = json.loads(EQ_GOLDEN.read_text(encoding="utf-8"))
    assert want["captured_at_sha"].startswith("3e8ab730")
    names = {k.split("/")[0] for k in want["results"]}
    assert names == {p.stem for p in PRE_M7.glob("*.trdl")}
    assert len(set(want["results"].values())) >= len(names)  # not all-empty runs
