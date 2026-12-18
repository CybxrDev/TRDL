"""Trade list + check cards (T-DASH-HYG) on a real synthetic dev run."""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import io
from pathlib import Path

import pytest
from dash_fixture import LOCK, World, holdout_dates_in

from trdl.dashboard.views import trades as TV
from trdl.data.paths import DataPaths
from trdl.safeguards.runlog import RunLog

pytest_plugins = ["dash_fixture"]  # shared synthetic world fixtures


def _trades(w: World) -> list[dict[str, str]]:
    path = DataPaths.from_settings(w.settings).run_dir(w.run_id) / "trades.csv"
    return list(csv.DictReader(io.StringIO(path.read_text())))


def test_list_page_paged_filtered_sorted(world: World) -> None:
    rows = _trades(world)
    assert rows, "fixture run must have trades"
    r = world.client.get(f"/runs/{world.run_id}/trades")
    assert r.status_code == 200, r.text
    assert "Trades · dip_dash" in r.text and "Traceback" not in r.text
    assert f'href="/runs/{world.run_id}/trades/1"' in r.text
    # exit reason filter
    reason = rows[0]["exit_reason"]
    r = world.client.get(f"/runs/{world.run_id}/trades", params={"exit_reason": reason})
    n = sum(1 for x in rows if x["exit_reason"] == reason)
    assert f">{n:,}<" in r.text
    # sort by net P&L descending: the best trade comes first
    best = max(rows, key=lambda x: float(x["net_pnl"]))
    r = world.client.get(f"/runs/{world.run_id}/trades", params={"sort": "pnl", "order": "desc"})
    first = r.text.index("<tbody>")
    assert r.text.index(f'/trades/{best["trade_id"]}"', first) < r.text.index("</tr>", first)
    # suspect filter: none are suspect in the synthetic data
    r = world.client.get(f"/runs/{world.run_id}/trades", params={"suspect": "yes"})
    assert "No trades match these filters." in r.text
    # year filter and bad page
    r = world.client.get(f"/runs/{world.run_id}/trades", params={"year": "2023"})
    assert r.status_code == 200
    assert world.client.get(f"/runs/{world.run_id}/trades", params={"page": "x"}).status_code == 422


def test_filter_rows_paging_and_conditional_columns() -> None:
    header = "trade_id,sid,ticker_entry,entry_session,exit_session,exit_reason,net_pnl,side\n"
    body = "".join(
        f"{i},S{i},T{i},2023-0{1 + i % 3}-02,2023-0{1 + i % 3}-05,"
        f"{'stop' if i % 2 else 'target'},{i - 100.0},{'short' if i % 5 == 0 else 'long'}\n"
        for i in range(1, 251)
    )
    tf = TV.parse_trades(header + body)
    assert "delist_class" not in tf.columns and tf.rows[0]["side"] == "long"
    q = TV.Query.from_params({"exit_reason": "stop", "side": "short"})
    got = TV.filter_rows(tf.rows, q)
    assert {r["trade_id"] % 10 for r in got} == {5}
    q = TV.Query.from_params({"sort": "pnl", "order": "desc", "delist": "any"})
    assert TV.filter_rows(tf.rows, q) == []  # no delist column -> nothing is delisted
    q = TV.Query.from_params({"sort": "nonsense", "order": "sideways"})
    assert (q.sort, q.order) == ("trade", "asc")
    assert TV.Query.from_params({"sid": "t7"}).sid == "t7"
    assert [r["trade_id"] for r in TV.filter_rows(tf.rows, TV.Query(sid="t7"))] == [7]
    with pytest.raises(ValueError):
        TV.parse_trades("a,b\n1,2\n")


def test_card_shows_d033_costs_bars_and_commands(world: World) -> None:
    rows = _trades(world)
    t = rows[0]
    r = world.client.get(f"/runs/{world.run_id}/trades/{t['trade_id']}")
    assert r.status_code == 200, r.text
    text = r.text
    for heading in ("Signal", "Entry", "Exit", "Costs", "During hold", "Raw bars", "Re-verify"):
        assert f">{heading}" in text
    assert "Delisting class" in text and "Suspect CA" in text and "Last raw close" not in text
    assert t["signal_session"] in text and t["entry_session"] in text
    # costs total equals the M1 check-card formula
    c = TV.costs({k: float(v) for k, v in t.items() if k in (
        "shares_entry", "entry_fill", "entry_open_raw", "shares_exit", "exit_ref_raw",
        "exit_fill", "entry_commission", "exit_commission_and_fees")})  # fmt: skip
    assert f"${c['total']:,.4f}" in text
    assert "zcat &lt; " in text and "uv run trdl runs show " + world.run_id in text
    # raw bars: signal-3 sessions first, the signal bar is marked
    assert '<span class="role">signal</span>' in text and '<span class="role">entry' in text
    # no absolute machine paths
    assert str(world.settings.project_root) not in text
    assert str(world.settings.raw_root) not in text


def test_card_404s(world: World) -> None:
    assert world.client.get(f"/runs/{world.run_id}/trades/999999").status_code == 404
    assert world.client.get("/runs/..%2F..%2Fetc/trades").status_code == 404
    assert world.client.get("/runs/20990101T000000Z-deadbeef/trades").status_code == 404
    assert world.client.get(f"/runs/{world.run_id}/trades/abc").status_code == 422


def test_dash_hyg_bars_capped_at_run_end(world: World) -> None:
    """T-DASH-HYG: a dev-run card never includes bars after the run end, and no page shows a
    holdout-dated number even though bars_raw has data well past the lock."""
    run = RunLog.from_settings(world.settings).get_run(world.run_id)
    assert run is not None and run.end_date == dt.date(2023, 12, 29)
    rows = _trades(world)
    last = max(rows, key=lambda x: x["exit_session"])
    assert last["exit_session"] == run.end_date.isoformat()  # end-of-period exit
    r = world.client.get(f"/runs/{world.run_id}/trades/{last['trade_id']}")
    assert r.status_code == 200
    assert "capped at the run end" in r.text
    # the only later date is the "exit + 1 would be" label (plus the header's lock label)
    later = {d for d in _dates(r.text.replace(f"from {LOCK}", "")) if d > run.end_date}
    assert later == {_next_session(world, run.end_date)}
    assert _bar_dates(r.text) and max(_bar_dates(r.text)) <= run.end_date
    for url in ("/", "/trials", "/run", f"/runs/{world.run_id}/trades",
                f"/runs/{world.run_id}/trades/{last['trade_id']}"):  # fmt: skip
        page = world.client.get(url)
        assert page.status_code == 200, url
        assert holdout_dates_in(page.text) == [], url


def test_guarded_bars_refuse_holdout_and_cap(world: World) -> None:
    run = RunLog.from_settings(world.settings).get_run(world.run_id)
    assert run is not None
    import polars as pl

    from trdl.dashboard.views.trials import n_sessions  # noqa: F401

    cal = tuple(pl.read_parquet(DataPaths.from_settings(world.settings).calendar)["session"].sort())
    t = TV.parse_trades(
        (DataPaths.from_settings(world.settings).run_dir(world.run_id) / "trades.csv").read_text()
    ).rows[0]
    # A run whose logged end reached into the holdout: the store guard refuses the read.
    late_run = dataclasses.replace(run, end_date=dt.date(2024, 6, 28))
    late_trade = {**t, "signal_session": dt.date(2024, 3, 25), "exit_session": dt.date(2024, 4, 3)}
    b = TV.guarded_bars(world.settings, late_run, late_trade, cal)
    assert b.rows == () and b.note == "refused by the holdout guard"
    # Same trade on a run that ended before the lock: capped at the run end, nothing after.
    capped = dataclasses.replace(run, end_date=dt.date(2024, 3, 27))
    b = TV.guarded_bars(world.settings, capped, late_trade, cal)
    assert b.capped_by == "run end" and b.end == dt.date(2024, 3, 27)
    assert b.rows and max(x["session"] for x in b.rows) <= dt.date(2024, 3, 27)
    # No logged end date: nothing is read.
    assert TV.guarded_bars(world.settings, dataclasses.replace(run, end_date=None), t, cal).note


def test_holdout_dated_trades_hidden_for_non_holdout_runs(world: World) -> None:
    run = RunLog.from_settings(world.settings).get_run(world.run_id)
    assert run is not None
    rows = [
        {"trade_id": 1, "entry_session": dt.date(2024, 3, 1), "exit_session": dt.date(2024, 3, 5)},
        {"trade_id": 2, "entry_session": dt.date(2024, 4, 2), "exit_session": dt.date(2024, 4, 5)},
    ]
    assert [r["trade_id"] for r in TV._visible(rows, run, LOCK)] == [1]
    ho = dataclasses.replace(run, run_kind="holdout")
    assert [r["trade_id"] for r in TV._visible(rows, ho, LOCK)] == [1, 2]


def test_display_src_never_absolute(world: World) -> None:
    s = world.settings
    rel = "us_stocks_sip/day_aggs_v1/2023/07/2023-07-03.csv.gz"
    assert TV.display_src(rel, s) == f'"$TRDL_RAW_ROOT"/{rel}'
    assert TV.display_src(str(s.raw_root / rel), s) == f'"$TRDL_RAW_ROOT"/{rel}'
    inside = s.project_root / "data" / "flatfiles" / rel
    assert TV.display_src(str(inside), s) == f"data/flatfiles/{rel}"
    assert TV.display_src("/elsewhere/x/y.csv.gz", s) == "y.csv.gz"
    assert TV.grep_cmd(rel, "AB C", s) == f"zcat < \"$TRDL_RAW_ROOT\"/{rel} | grep '^AB C,'"


def _dates(text: str) -> set[dt.date]:
    import re

    return {dt.date.fromisoformat(d) for d in re.findall(r"\b20\d\d-\d\d-\d\d\b", text)}


def _bar_dates(text: str) -> list[dt.date]:
    import re

    part = text.split('class="data bars"', 1)[1].split("</table>", 1)[0]
    return [dt.date.fromisoformat(d) for d in re.findall(r"\b20\d\d-\d\d-\d\d\b", part)]


def _next_session(w: World, d: dt.date) -> dt.date:
    import polars as pl

    cal = pl.read_parquet(DataPaths.from_settings(w.settings).calendar)["session"].sort()
    return next(x for x in cal if x > d)


def test_fixture_paths_exist(world: World) -> None:
    assert Path(DataPaths.from_settings(world.settings).run_dir(world.run_id)).is_dir()
