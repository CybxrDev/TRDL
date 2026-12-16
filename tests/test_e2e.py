"""T-E2E-1 (spec §15): `trdl build all && trdl quality report && trdl backtest sma-dip` on a
synthetic raw root, checked against a trade list computed by hand below.

Market: 4 tickers, each flat at 50 (volume 1M → adv20 $50M, T2 but costs are disabled with
`--no-costs` so every fill equals its raw reference price). Each ticker dips once to close 47
(47 / sma20 = 47 / 49.85 = 0.943 < 0.95 → signal); dips are staggered so at most one position is
open and every signal-day equity is plain cash. entry_ref 47 → stop 45.59, target 49.82.

Trades (sN = session index N; every entry fills at open 47):
1. TGT: signal s50, entry s51. 2:1 split on s52 → 2× shares, target 49.82/2 = 24.91; s52 bar
   O24 H25.25 L23.95 → `target` s52 @ 24.91.
2. STP: signal s56, entry s57. Entry-session low 45.0 ≤ 45.59 → `stop` s57 @ 45.59 (close 48,
   no re-signal).
3. TIM: signal s62, entry s63. $0.50 dividend ex s65; held 5 sessions at close s68 → `time`
   at the open of s69 = 48.5.
4. DLS: signal s74, entry s75. Last bar s76 (close 47), delisted the next calendar day, no
   class → 30 % haircut → `delist_unknown` s77 @ 32.9.

Sizing (§9): shares = floor(0.10 · cash / 47).
1. floor(10_000 / 47) = 212 → 424 after the split; pnl = 424·24.91 − 212·47 = 597.84
2. cash 100_597.84 → floor(10_059.784 / 47) = 214; pnl = 214·(45.59 − 47) = −301.74
3. cash 100_296.10 → floor(10_029.61 / 47) = 213; pnl = 213·(48.5 − 47) + 213·0.5 = 426.00
4. cash 100_722.10 → floor(10_072.21 / 47) = 214; pnl = 214·(47·0.7 − 47) = −3_017.40
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
from pathlib import Path

import pytest
from synth import Bar, Dividend, Split, SynthMarket, TickerRef

from trdl.cli import main
from trdl.config import Settings
from trdl.safeguards.runlog import RunLog

D = dt.date
N_SESSIONS = 86
FLAT = 50.0


def _market() -> SynthMarket:
    m = SynthMarket(D(2020, 1, 2), D(2020, 6, 30))
    s = m.sessions
    assert len(s) > N_SESSIONS

    def ticker(t: str, n: int, k: int, dip: int) -> None:
        m.add_ticker(t, [FLAT] * n)
        m.set_bar(t, s[dip], Bar(FLAT, FLAT * 1.01, 46.53, 47.0))  # the dip: close 47
        m.ref(s[0], TickerRef(t, f"BBGE2E{k:06d}", f"{k:010d}"))

    # 1 TGT: target hit on the 2:1 split day
    ticker("TGT", N_SESSIONS, 1, 50)
    m.set_bar("TGT", s[51], Bar(47.0, 48.5, 46.8, 48.0))
    for i in range(52, N_SESSIONS):
        m.set_bar("TGT", s[i], Bar(25.0, 25.25, 24.75, 25.0, volume=2_000_000.0))
    m.set_bar("TGT", s[52], Bar(24.0, 25.25, 23.95, 25.0, volume=2_000_000.0))
    m.splits.append(Split("TGT", s[52], 1, 2))

    # 2 STP: stop on the entry session, close recovers (no re-signal)
    ticker("STP", N_SESSIONS, 2, 56)
    m.set_bar("STP", s[57], Bar(47.0, 48.0, 45.0, 48.0))

    # 3 TIM: dividend while held, time exit at the open of entry + 6
    ticker("TIM", N_SESSIONS, 3, 62)
    m.set_bar("TIM", s[63], Bar(47.0, 48.5, 46.8, 48.0))
    for i in range(64, 69):
        m.set_bar("TIM", s[i], Bar(48.0, 48.5, 47.5, 48.0))
    m.set_bar("TIM", s[69], Bar(48.5, 49.0, 48.0, 48.5))
    m.dividends.append(Dividend("TIM", s[65], 0.5, pay_date=s[65] + dt.timedelta(days=14)))

    # 4 DLS: last bar s76, delisted the next calendar day
    ticker("DLS", 77, 4, 74)
    m.set_bar("DLS", s[75], Bar(47.0, 48.0, 46.0, 47.5))
    m.set_bar("DLS", s[76], Bar(47.5, 48.0, 46.5, 47.0))
    gone = s[76] + dt.timedelta(days=1)
    m.ref(
        None,
        TickerRef(
            "DLS",
            "BBGE2E000004",
            f"{4:010d}",
            active=False,
            delisted_utc=f"{gone.isoformat()}T00:00:00Z",
        ),
    )
    return m


def _expected(s: list[dt.date]) -> list[dict[str, object]]:
    row = dict  # readability
    return [
        row(
            ticker_entry="TGT",
            signal_session=s[50],
            entry_session=s[51],
            exit_session=s[52],
            exit_reason="target",
            entry_fill=47.0,
            exit_fill=24.91,
            shares_entry=212,
            shares_exit=424,
            split_ratio_during_hold=2.0,
            dividends_cash=0.0,
            net_pnl=597.84,
        ),
        row(
            ticker_entry="STP",
            signal_session=s[56],
            entry_session=s[57],
            exit_session=s[57],
            exit_reason="stop",
            entry_fill=47.0,
            exit_fill=45.59,
            shares_entry=214,
            shares_exit=214,
            split_ratio_during_hold=1.0,
            dividends_cash=0.0,
            net_pnl=-301.74,
        ),
        row(
            ticker_entry="TIM",
            signal_session=s[62],
            entry_session=s[63],
            exit_session=s[69],
            exit_reason="time",
            entry_fill=47.0,
            exit_fill=48.5,
            shares_entry=213,
            shares_exit=213,
            split_ratio_during_hold=1.0,
            dividends_cash=106.5,
            net_pnl=426.0,
        ),
        row(
            ticker_entry="DLS",
            signal_session=s[74],
            entry_session=s[75],
            exit_session=s[77],
            exit_reason="delist_unknown",
            entry_fill=47.0,
            exit_fill=32.9,
            shares_entry=214,
            shares_exit=214,
            split_ratio_during_hold=1.0,
            dividends_cash=0.0,
            net_pnl=-3017.4,
        ),
    ]


@pytest.fixture
def e2e(settings: Settings, raw_root: Path, monkeypatch: pytest.MonkeyPatch) -> SynthMarket:
    m = _market()
    m.write_raw_root(raw_root)
    m.write_api_source(settings.data_dir / "raw_api")
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    return m


def _parse(v: str, like: object) -> object:
    if isinstance(like, dt.date):
        return D.fromisoformat(v)
    if isinstance(like, bool):
        return v == "true"
    if isinstance(like, int):
        return float(v)  # shares_exit is a float after a split (424.0)
    if isinstance(like, float):
        return float(v)
    return v


def test_t_e2e_1_build_quality_backtest_matches_hand_computed_trades(
    e2e: SynthMarket, settings: Settings, raw_root: Path, capsys: pytest.CaptureFixture
) -> None:
    s = e2e.sessions
    before = {q: q.stat().st_mtime_ns for q in raw_root.rglob("*")}
    assert main(["build", "all"]) == 0
    assert main(["quality", "report", "--no-vintage"]) == 0
    capsys.readouterr()
    span = ["--start", s[45].isoformat(), "--end", s[N_SESSIONS - 1].isoformat()]
    rc = main(["backtest", "sma-dip", *span, "--family", "e2e", "--no-costs"])
    out, err = capsys.readouterr()
    assert rc == 0, err
    assert before == {q: q.stat().st_mtime_ns for q in raw_root.rglob("*")}  # raw root untouched

    fields = dict(line.split(": ", 1) for line in out.splitlines() if ": " in line)
    run_dir = Path(fields["run_dir"])
    assert run_dir.is_dir() and run_dir.name == fields["run_id"]
    assert fields["trades"].startswith("4 ")
    for f in ("trades.csv", "trades.md", "equity.csv", "events.csv", "summary.md"):
        assert (run_dir / f).is_file(), f

    rows = list(csv.DictReader(io.StringIO((run_dir / "trades.csv").read_text())))
    expected = _expected(s)
    assert len(rows) == len(expected)
    for got, exp in zip(rows, expected, strict=True):
        for k, v in exp.items():
            g = _parse(got[k], v)
            if isinstance(v, float):
                assert g == pytest.approx(v, rel=1e-12, abs=1e-9), (exp["ticker_entry"], k, g)
            else:
                assert g == v, (exp["ticker_entry"], k, g)
        assert float(got["entry_commission"]) == 0.0
        assert float(got["exit_commission_and_fees"]) == 0.0
    tgt, stp, tim, dls = rows
    assert float(tgt["stop_level_raw"]) == pytest.approx(47 * 0.97 / 2)  # exit-session basis
    assert float(tgt["target_level_raw"]) == pytest.approx(47 * 1.06 / 2)
    assert dls["delist_class"] == "unknown" and float(dls["haircut"]) == pytest.approx(0.3)
    assert float(dls["last_raw_close"]) == 47.0 and dls["last_raw_close_date"] == str(s[76])
    assert tim["exit_signal_session"] == str(s[68])

    # run log row + headline metrics
    (run,) = RunLog.from_settings(settings).list_runs()
    assert run.run_id == fields["run_id"] and run.status == "ok" and run.n_trades == 4
    assert run.run_kind == "backtest" and run.research_family == "e2e"
    assert run.results_hash == fields["results_hash"]
    metrics = json.loads(run.metrics_json or "{}")
    final = 100_000 + 597.84 - 301.74 + 426.0 - 3017.4
    assert metrics["final_cash"] == pytest.approx(final, abs=1e-6)
    assert metrics["exits_by_reason"] == {
        k: {"count": 1, "net_pnl": pytest.approx(v, abs=1e-6)}
        for k, v in (
            ("delist_unknown", -3017.4),
            ("stop", -301.74),
            ("target", 597.84),
            ("time", 426.0),
        )
    }
    assert metrics["delist_stale"]["count"] == 1
    assert main(["runs", "verify", "--deep"]) == 0

    # determinism: a second run gives the same results_hash, trial_number 2
    assert (
        main(
            [
                "backtest",
                "sma-dip",
                "--start",
                s[45].isoformat(),
                "--end",
                s[N_SESSIONS - 1].isoformat(),
                "--family",
                "e2e",
                "--no-costs",
            ]
        )
        == 0
    )
    again = dict(
        line.split(": ", 1) for line in capsys.readouterr().out.splitlines() if ": " in line
    )
    assert again["results_hash"] == fields["results_hash"]
    assert again["family"].endswith("trial: 2")


def test_backtest_holdout_without_unlock_exits_3_and_logs_refusal(
    e2e: SynthMarket,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    """T-HO-1 CLI part: `--period holdout` with no unlock → exit 3, `refused_holdout` row.
    The synthetic data ends in 2020, so the periods are overridden (with a reason) to put the
    holdout inside it."""
    monkeypatch.setenv(
        "TRDL_PERIODS_OVERRIDE",
        json.dumps(
            {
                "dev": ["2016-12-08", "2019-12-31"],
                "val": ["2020-01-01", "2020-03-31"],
                "holdout": ["2020-04-01", None],
                "reason": "e2e: holdout inside synthetic data",
            }
        ),
    )
    assert main(["build", "all"]) == 0
    capsys.readouterr()
    assert main(["backtest", "sma-dip", "--period", "holdout"]) == 3
    assert "holdout" in capsys.readouterr().err
    (run,) = RunLog.from_settings(settings).list_runs()
    assert run.status == "refused_holdout" and run.period_name == "holdout"


def test_backtest_custom_range_reaching_holdout_exits_3(
    e2e: SynthMarket, settings: Settings, capsys: pytest.CaptureFixture
) -> None:
    assert main(["build", "all"]) == 0
    assert main(["backtest", "sma-dip", "--start", "2020-01-02", "--end", "2025-06-02"]) == 3
    (run,) = RunLog.from_settings(settings).list_runs()
    assert run.status == "refused_holdout"


@pytest.mark.parametrize(
    "argv",
    [
        ["backtest", "sma-dip"],
        ["backtest", "sma-dip", "--period", "dev", "--start", "2020-01-02"],
        ["backtest", "sma-dip", "--period", "dev", "--end", "2020-01-02"],
        ["backtest", "sma-dip", "--start", "2020-03-01", "--end", "2020-01-02"],
        ["backtest", "sma-dip", "--period", "nope"],
    ],
)
def test_backtest_usage_errors_exit_2(
    e2e: SynthMarket, argv: list[str], capsys: pytest.CaptureFixture
) -> None:
    assert main(["build", "all"]) == 0
    assert main(argv) == 2


def test_backtest_without_built_data_exits_1(
    e2e: SynthMarket, capsys: pytest.CaptureFixture
) -> None:
    assert main(["backtest", "sma-dip", "--start", "2020-03-02", "--end", "2020-04-01"]) == 1
    assert "build all" in capsys.readouterr().err


def test_backtest_output_never_contains_secrets(
    e2e: SynthMarket,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    sentinel = "SENTINEL-SECRET-e2e-0123456789"
    env = tmp_path / "secret.env"
    env.write_text(f"MASSIVE_API_KEY={sentinel}\nMASSIVE_S3_SECRET_KEY={sentinel}\n")
    monkeypatch.setenv("TRDL_ENV_FILE", str(env))
    s = e2e.sessions
    assert main(["build", "all"]) == 0
    assert (
        main(
            [
                "backtest",
                "sma-dip",
                "--start",
                s[45].isoformat(),
                "--end",
                s[N_SESSIONS - 1].isoformat(),
            ]
        )
        == 0
    )
    out, err = capsys.readouterr()
    assert sentinel not in out + err
    run_dir = Path(next(x for x in out.splitlines() if x.startswith("run_dir: ")).split(": ", 1)[1])
    for f in run_dir.iterdir():
        assert sentinel not in f.read_text(errors="replace")
