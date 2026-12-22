"""FINRA short interest: publication lag, identity, splits, staleness, provider parity (D-097)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl
import pytest
from test_dsl_fundamentals_m7 import CAL, EMPTY_EVENTS, SPLIT, approx, ctx, scores

from trdl.config import Settings
from trdl.data import short_interest as si
from trdl.data.calendar import IngestIntegrityError
from trdl.data.paths import DataPaths, read_manifest
from trdl.data.store import snapshot_hash
from trdl.dsl.indicators.events import EventDataUnavailable, InMemoryEventProvider
from trdl.edgar.provider import EdgarEventProvider
from trdl.hashing import sha256_bytes

D = dt.date


def table(*rows: tuple[str, dt.date, dt.date, float, float]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=si.SCHEMA, orient="row")


TABLE = table(
    ("A", CAL[0], CAL[10], 1000.0, 2.0),
    ("A", SPLIT, CAL[30], 3000.0, 4.0),  # settles on the ex-date: already in new units
    ("B", CAL[0], CAL[10], 500.0, 1.0),
)


def raw(*rows: tuple[dt.date, str, float]) -> pl.DataFrame:
    return pl.DataFrame(
        [(d, t, v, 1.5) for d, t, v in rows], orient="row",
        schema={"settlement_date": pl.Date, "ticker": pl.String, "short_interest": pl.Float64,
                "days_to_cover": pl.Float64},
    )  # fmt: skip


TM = pl.DataFrame(
    [("X", "s1", CAL[0], CAL[9]), ("X", "s2", CAL[10], CAL[39])],
    schema={"ticker": pl.String, "sid": pl.String, "start": pl.Date, "end": pl.Date},
    orient="row",
)


def test_lag_and_point_in_time_ticker() -> None:
    cal = pl.Series([d for d in CAL if d != CAL[5]])  # CAL[5] is not a session
    got = si.derive(
        raw((CAL[3], "X", 1.0), (CAL[5], "X", 2.0), (CAL[12], "X", 3.0),
            (CAL[35], "X", 4.0), (CAL[3], "NOPE", 9.0)), TM, cal,
    )  # fmt: skip
    # the 10th session strictly after settlement; the last report is not usable yet
    assert got.select("sid", "available_session", "short_interest").rows() == [
        ("s1", CAL[14], 1.0), ("s1", CAL[15], 2.0), ("s2", CAL[22], 3.0),
    ]  # fmt: skip


def test_two_reports_for_one_sid_and_date_are_both_dropped() -> None:
    tm = pl.concat([TM, TM.with_columns(pl.lit("Y").alias("ticker"))])
    rows = raw((CAL[3], "X", 1.0), (CAL[3], "Y", 1.0), (CAL[4], "X", 2.0))
    assert si.derive(rows, tm, pl.Series(CAL))["short_interest"].to_list() == [2.0]


def test_lookup_never_early_and_null_when_stale() -> None:
    late = CAL[0] + dt.timedelta(days=si.STALE_DAYS)
    keys = pl.DataFrame(
        {"sid": ["B", "B", "B", "B", "C"],
         "session": [late, CAL[9], CAL[10], late + dt.timedelta(days=1), CAL[10]]}
    )  # fmt: skip
    assert si.lookup(TABLE, keys)["short_interest"].to_list() == [500.0, None, 500.0, None, None]


def test_rule_values_restate_across_a_split() -> None:
    c = ctx(provider=InMemoryEventProvider(EMPTY_EVENTS, CAL, short_interest=TABLE))
    got = scores("close * short_interest()", c)  # close 10 → 5 at the split
    assert approx(got["A", CAL[19]], 10 * 1000.0)
    assert approx(got["A", SPLIT], 5 * 2000.0)  # 2-for-1: old report in new shares
    assert approx(got["A", CAL[30]], 5 * 3000.0)  # settled on the ex-date: not applied twice
    assert got.get(("A", CAL[9])) is None
    cover = scores("days_to_cover()", c)
    assert (cover["A", CAL[19]], cover["A", SPLIT], cover["A", CAL[30]]) == (2.0, 2.0, 4.0)


def test_ingest_provider_and_snapshot(settings: Settings) -> None:
    paths = DataPaths.from_settings(settings)
    folder = paths.raw_api / "short_interest"
    folder.mkdir(parents=True)
    body = json.dumps({"results": [
        {"settlement_date": str(CAL[3]), "ticker": "X", "short_interest": 7, "days_to_cover": 1.2,
         "avg_daily_volume": 5}]}).encode()  # fmt: skip
    f = folder / f"settlement_date={CAL[3]}.json"
    f.write_bytes(body)
    side = Path(str(f) + ".sha256")
    side.write_text(f"{sha256_bytes(body)}  {f.name}\n")
    paths.identity("ticker_map").parent.mkdir(parents=True, exist_ok=True)
    TM.write_parquet(paths.identity("ticker_map"))
    pl.DataFrame({"session": CAL}).write_parquet(paths.calendar)
    provider = EdgarEventProvider(paths.edgar, CAL)
    keys = pl.DataFrame({"sid": ["s1", "s1"], "session": [CAL[12], CAL[13]]})
    with pytest.raises(EventDataUnavailable, match="ingest short-interest"):
        provider.values("days_to_cover", {}, keys)

    assert si.ingest_short_interest(settings)["rows"] == 1
    assert provider.values("days_to_cover", {}, keys).to_list() == [None, 1.2]
    got = provider.values_dated("short_interest", {}, keys)
    assert got["value"].to_list() == [None, 7.0] and got["ref_date"][1] == CAL[3]
    memory = InMemoryEventProvider(EMPTY_EVENTS, CAL, short_interest=pl.read_parquet(
        paths.parquet / si.TABLE))  # fmt: skip
    assert memory.values_dated("short_interest", {}, keys).equals(got.drop("parts"))

    # daily runs see the new table in their data hash; a reader that cannot see it does not
    assert si.TABLE in read_manifest(paths)["files"]
    assert snapshot_hash(paths) != snapshot_hash(paths, (si.TABLE,))
    side.write_text("0" * 64)
    with pytest.raises(IngestIntegrityError, match="sha256"):
        si.ingest_short_interest(settings)
