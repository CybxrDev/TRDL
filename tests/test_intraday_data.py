import datetime as dt
import gzip

import polars as pl
import pytest

from trdl.intraday.data import minute_slice, prior_universe
from trdl.minute.read import minute_relpath
from trdl.minute.sessions import ET
from trdl.safeguards.holdout import HoldoutError

DAY = dt.date(2022, 11, 25)


def test_source_hours_and_holdout_before_file_lookup(settings):
    with pytest.raises(HoldoutError):
        minute_slice(settings, dt.date(2025, 1, 2), ["A"])
    path = settings.raw_root / minute_relpath(DAY)
    path.parent.mkdir(parents=True)
    with gzip.open(path, "wt") as f:
        print("ticker,volume,open,close,high,low,window_start,transactions", file=f)
        for h, m in [(3, 59), (4, 0), (9, 29), (9, 30), (12, 59), (13, 0)]:
            ns = int(dt.datetime.combine(DAY, dt.time(h, m), ET).timestamp()) * 10**9
            for ticker in ("A", "B"):
                print(f"{ticker},100,10,11,12,9,{ns},5", file=f)
    data = minute_slice(settings, DAY, ["A"])
    assert data["ticker"].to_list() == ["A"] * 4
    assert data["minute"].to_list() == [-330, -1, 0, 209]


def test_prior_universe_uses_previous_close_only():
    d = dt.date(2022, 11, 23)
    rows = pl.DataFrame(
        dict(
            sid=["a", "b", "c", "d", "s"],
            ticker=["A", "B", "C", "D", "SPY"],
            session=[d] * 5,
            type=["CS", "CS", "CS", "CS", "ETF"],
            identity_uncertain=[False, True, False, False, False],
            close=[20.0, 30.0, 5.0, 40.0, 10.0],
            mdv20_usd=[1e8, 4e8, 5e8, 2e8, 1e9],
            adv20_sh_sa=[1e6] * 5,
            S=[0.5] * 5,
            suspect_ca=[False] * 5,
        )
    )
    result = prior_universe(rows, {d: DAY}, limit=1)
    assert set(result["ticker"]) == {"D", "SPY"}
    assert set(result["session"]) == {DAY}
    assert set(result["adv"]) == {500000.0}


def test_cache_rejects_corruption_and_modified_source(settings):
    from dataclasses import replace

    from trdl.intraday.data import build_day, inspect_day
    from trdl.intraday.panel import load_day

    settings = replace(settings, min_free_gib=0)

    path = settings.raw_root / minute_relpath(DAY)
    path.parent.mkdir(parents=True)
    ns = int(dt.datetime.combine(DAY, dt.time(9, 30), ET).timestamp()) * 10**9
    with gzip.open(path, "wt") as f:
        print("ticker,volume,open,close,high,low,window_start,transactions", file=f)
        print(f"A,100,10,11,12,9,{ns},5", file=f)
    prior = pl.DataFrame([dict(session=DAY, sid="a", ticker="A", previous=10.0, adv=1e6, mdv=50e6)])
    build_day(settings, DAY, prior, "v1")
    assert load_day(settings, DAY, "v1")[0]["open"][0] == 10
    with pytest.raises(ValueError, match="stale"):
        inspect_day(settings, DAY, "v2")
    parquet = next(settings.data_dir.rglob("*.parquet"))
    parquet.write_bytes(b"bad")
    with pytest.raises(ValueError, match="stale"):
        inspect_day(settings, DAY, "v1")
    build_day(settings, DAY, prior, "v1")
    assert inspect_day(settings, DAY, "v1")["rows"] == 1
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="stale"):
        inspect_day(settings, DAY, "v1")


def test_override_cannot_extend_dev(monkeypatch):
    from trdl.intraday.data import guard

    monkeypatch.setenv(
        "TRDL_PERIODS_OVERRIDE",
        '{"holdout":["2022-11-25",null],"val":["2022-01-01","2022-11-24"],"dev":["2017-01-01","2021-12-31"],"reason":"test"}',
    )
    with pytest.raises(HoldoutError):
        guard(DAY)
