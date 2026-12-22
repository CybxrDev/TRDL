import datetime as dt
import json

import polars as pl
import pytest

from trdl.cli import main
from trdl.eval.trials import counted_trials
from trdl.intraday import screen
from trdl.intraday.signals import Rule
from trdl.safeguards.runlog import RunLog


def setup(monkeypatch):
    days = [dt.date(2022, 1, 3) + dt.timedelta(days=i) for i in range(80)]
    frame = pl.DataFrame(
        [
            dict(
                session=d,
                sid=t,
                ticker=t,
                price=20.0,
                intraday=1.0 if t == "A" else 0.0,
                adv=1e6,
                mdv=50e6,
                entry_open=20.0,
                entry_minute=31,
                entry_typical=20.0,
                entry_volume=50000.0,
                exit_open=19.5 + (d.day % 3) / 4,
                exit_typical=20.0,
                exit_minute=380,
                exit_volume=20000.0,
            )
            for d in days
            for t in ("A", "B")
        ]
    )
    monkeypatch.setattr(
        screen, "load_panel", lambda *_: (days, frame, {"daily": "test", "minutes": []})
    )
    monkeypatch.setattr(
        screen,
        "benchmark",
        lambda *_: pl.DataFrame(
            dict(session=days, ret=[(-1.0) ** i * 0.01 for i in range(len(days))])
        ),
    )


def test_screen_records_trial_and_variants(monkeypatch, settings):
    setup(monkeypatch)
    rule = Rule("synthetic", "10:00", "15:50", "intraday", positions=1)
    r = screen.run(settings, rule, seeds=50)
    assert r["verdict"] == "FAIL" and r["metrics"]["n_trades"] == 80
    assert r["evidence"]["random_select_k"] == 50
    assert r["evidence"]["sharpe_2x"] < r["metrics"]["sharpe"]
    log = RunLog.from_settings(settings)
    assert len(counted_trials(log.list_runs())) == 1
    assert log.get_run(r["cost2_run_id"]).run_kind == "variant"
    assert log.verify(deep=True).ok and not log.verify(deep=True).deep_warnings
    path = settings.data_dir / "evals" / r["screen_id"] / "screen.json"
    assert json.loads(path.read_text())["results"][0]["id"] == "S1"
    second = screen.run(settings, rule, seeds=50)
    assert second["main_results_hash"] == r["main_results_hash"]
    assert second["evidence"] == r["evidence"] and len(counted_trials(log.list_runs())) == 1


def test_no_trial_for_check_and_holdout_block(tmp_path, monkeypatch, settings):
    f = tmp_path / "a.toml"
    f.write_text('name="test"\nsignal="10:00"\nexit="15:50"\nrank="gap"\n')
    monkeypatch.setattr("trdl.intraday.cli.load_settings", lambda: settings)
    assert main(["intraday", "check", str(f)]) == 0
    assert main(["intraday", "features", "2025-01-02", "--at", "10:00"]) == 3
    assert not RunLog.from_settings(settings).list_runs()


def test_error_is_logged(monkeypatch, settings):
    def missing(*_):
        raise ValueError("no minute data")

    monkeypatch.setattr(screen, "load_panel", missing)
    with pytest.raises(ValueError, match="no minute data"):
        screen.run(settings, Rule("bad", "10:00", "15:50", "gap"))
    assert RunLog.from_settings(settings).list_runs()[0].status == "error"


def test_dashboard_intraday_evidence(monkeypatch, settings):
    from dash_fixture import client_for

    setup(monkeypatch)
    rule = Rule("screen_view", "10:00", "15:50", "intraday", positions=1)
    r = screen.run(settings, rule)
    client, app = client_for(settings)
    try:
        page = client.get("/screens/" + r["screen_id"])
        assert page.status_code == 200 and "10:01 ET" in page.text and "50 random" in page.text
        trades = client.get("/runs/" + r["main_run_id"] + "/trades")
        assert trades.status_code == 200 and "10:01 ET" in trades.text
        card = client.get("/runs/" + r["main_run_id"] + "/trades/1")
        assert card.status_code == 200 and "15:50 ET" in card.text
        assert "next open after the signal" not in card.text
    finally:
        app.state.jobs.shutdown()


def test_random_exit_failure_never_passes_s5(monkeypatch, settings):
    from trdl.intraday.engine import UnresolvedExit

    setup(monkeypatch)
    original = screen.simulate
    first = True

    def halt(*args, **kwargs):
        nonlocal first
        if "seed" in kwargs and first:
            first = False
            raise UnresolvedExit("halt in synthetic control")
        return original(*args, **kwargs)

    monkeypatch.setattr(screen, "simulate", halt)
    r = screen.run(settings, Rule("halt", "10:00", "15:50", "intraday"), seeds=51)
    assert len(r["random_errors"]) == 1
    assert r["evidence"]["random_select_pct"] is None
    assert r["results"][4]["status"] == "insufficient"
