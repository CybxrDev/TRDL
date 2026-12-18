"""T-MAP-1: point-in-time CIK -> sid (M4 spec §5). Synthetic data only."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, read_manifest
from trdl.edgar.cikmap import (
    STATIC_LOOKBACK_DAYS,
    build_cik_sid,
    map_events,
    write_cik_sid,
)

D = dt.date


def sec(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "sid": pl.String,
            "cik": pl.String,
            "type": pl.String,
            "first_bar": pl.Date,
            "last_bar": pl.Date,
        },
        orient="row",
    )


def attrs(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"sid": pl.String, "as_of": pl.Date, "cik": pl.String, "type": pl.String},
        orient="row",
    )


def events(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"accession": pl.String, "cik": pl.String, "form": pl.String,
                "available_session": pl.Date},
        orient="row",
    )  # fmt: skip


def sids_for(res, acc: str) -> list[str]:
    return res.events.filter(pl.col("accession") == acc)["sid"].to_list()


def test_cik_appears_later_uses_static_gap_flagged() -> None:
    # listed mid-month: first bar 2020-03-10, first snapshot showing a CIK 2020-05-01
    s = sec([("A", "0000000001", "CS", D(2020, 3, 10), D(2021, 6, 30))])
    a = attrs([("A", D(2020, 4, 1), None, "CS"), ("A", D(2020, 5, 1), "0000000001", "CS")])
    cs = build_cik_sid(s, a)
    assert cs.select("basis", "start", "end").rows() == [
        ("static_cik", D(2020, 3, 10) - dt.timedelta(days=STATIC_LOOKBACK_DAYS), D(2020, 4, 30)),
        ("security_attrs", D(2020, 5, 1), D(2021, 6, 30)),
    ]
    ev = events([
        ("e1", "0000000001", "8-K", D(2020, 3, 20)),   # gap -> static
        ("e2", "0000000001", "8-K", D(2020, 6, 1)),    # PIT
        ("e3", "0000000001", "8-K", D(2021, 7, 1)),    # after last bar -> unmapped
    ])  # fmt: skip
    res = map_events(ev, cs)
    assert res.events.select("accession", "map_basis").rows() == [
        ("e1", "static_cik"),
        ("e2", "security_attrs"),
    ]
    assert res.static_mapped == {"8-K": 1}
    assert res.unmapped == {"8-K": 1}


def test_static_gap_prefers_first_pit_cik_and_falls_back_to_securities() -> None:
    s = sec([
        ("A", "0000000009", "CS", D(2020, 1, 15), D(2022, 1, 1)),  # hindsight cik differs
        ("B", "0000000002", "CS", D(2020, 1, 15), D(2022, 1, 1)),  # never in snapshots
    ])  # fmt: skip
    a = attrs([("A", D(2020, 2, 1), "0000000001", "CS")])
    cs = build_cik_sid(s, a)
    gap = cs.filter(pl.col("basis") == "static_cik").sort("sid")
    assert gap.select("sid", "cik", "end").rows() == [
        ("A", "0000000001", D(2020, 1, 31)),
        ("B", "0000000002", D(2022, 1, 1)),
    ]


def test_two_share_classes_both_attached_with_count() -> None:
    s = sec([
        ("GOOGL", "0001652044", "CS", D(2016, 12, 1), D(2026, 12, 1)),
        ("GOOG", "0001652044", "CS", D(2016, 12, 1), D(2026, 12, 1)),
        ("GOOGW", "0001652044", "WARRANT", D(2016, 12, 1), D(2026, 12, 1)),
    ])  # fmt: skip
    a = attrs([
        ("GOOGL", D(2016, 12, 1), "0001652044", "CS"),
        ("GOOG", D(2016, 12, 1), "0001652044", "CS"),
        ("GOOGW", D(2016, 12, 1), "0001652044", "WARRANT"),
    ])  # fmt: skip
    cs = build_cik_sid(s, a)
    assert cs.filter(pl.col("type") == "CS")["share_class_count"].to_list() == [2, 2]
    assert cs.filter(pl.col("type") == "WARRANT")["share_class_count"].to_list() == [None]
    res = map_events(events([("e1", "0001652044", "8-K", D(2020, 1, 2))]), cs)
    assert sorted(sids_for(res, "e1")) == ["GOOG", "GOOGL"]
    assert res.events["share_class_count"].to_list() == [2, 2]
    assert res.multi_class == {"8-K": 1}
    # custom event_types include warrants
    res2 = map_events(events([("e1", "0001652044", "8-K", D(2020, 1, 2))]), cs, ("CS", "WARRANT"))
    assert len(sids_for(res2, "e1")) == 3


def test_share_class_count_splits_when_second_class_appears() -> None:
    s = sec([
        ("A", "0000000005", "CS", D(2017, 1, 3), D(2020, 12, 31)),
        ("B", "0000000005", "CS", D(2018, 6, 1), D(2020, 12, 31)),
    ])  # fmt: skip
    a = attrs([("A", D(2017, 1, 1), "0000000005", "CS"), ("B", D(2018, 6, 1), "0000000005", "CS")])
    cs = build_cik_sid(s, a).filter(pl.col("sid") == "A")
    assert cs.select("start", "end", "share_class_count").rows() == [
        (D(2017, 1, 1), D(2018, 5, 31), 1),
        (D(2018, 6, 1), D(2020, 12, 31), 2),
    ]


def test_sid_changes_cik_point_in_time() -> None:
    s = sec([("X", "0000000002", "CS", D(2017, 1, 3), D(2022, 12, 30))])
    a = attrs([
        ("X", D(2017, 1, 1), "0000000001", "CS"),
        ("X", D(2019, 7, 1), "0000000002", "CS"),
    ])  # fmt: skip
    cs = build_cik_sid(s, a)
    ev = events([
        ("old_before", "0000000001", "8-K", D(2019, 6, 28)),
        ("old_after", "0000000001", "8-K", D(2019, 7, 1)),
        ("new_before", "0000000002", "8-K", D(2019, 6, 28)),
        ("new_after", "0000000002", "8-K", D(2019, 7, 1)),
    ])  # fmt: skip
    res = map_events(ev, cs)
    assert res.events["accession"].to_list() == ["old_before", "new_after"]
    assert res.unmapped == {"8-K": 2}


def test_snapshot_without_cik_ends_interval_and_type_is_pit() -> None:
    s = sec([("X", "0000000001", "CS", D(2017, 1, 3), D(2019, 12, 31))])
    a = attrs([
        ("X", D(2017, 1, 1), "0000000001", "CS"),
        ("X", D(2017, 6, 1), None, "CS"),
        ("X", D(2017, 9, 1), "0000000001", "CS"),
        ("X", D(2018, 3, 1), "0000000001", "ETF"),  # type no longer an event type
    ])  # fmt: skip
    cs = build_cik_sid(s, a).filter(pl.col("basis") == "security_attrs")
    assert cs.select("start", "end", "type").rows() == [
        (D(2017, 1, 1), D(2017, 5, 31), "CS"),
        (D(2017, 9, 1), D(2018, 2, 28), "CS"),
        (D(2018, 3, 1), D(2019, 12, 31), "ETF"),
    ]
    ev = events([
        ("a", "0000000001", "4", D(2017, 7, 3)),
        ("b", "0000000001", "4", D(2017, 10, 2)),
        ("c", "0000000001", "4", D(2018, 4, 2)),
    ])  # fmt: skip
    res = map_events(ev, cs)
    assert res.events["accession"].to_list() == ["b"]
    assert res.unmapped == {"4": 2}
    assert res.n_events == {"4": 3}


def test_unmapped_counted_per_form_incl_null_session() -> None:
    s = sec([("A", "0000000001", "CS", D(2017, 1, 3), D(2020, 1, 1))])
    a = attrs([("A", D(2017, 1, 1), "0000000001", "CS")])
    cs = build_cik_sid(s, a)
    ev = events([
        ("p", "0000099999", "SC 13G", D(2018, 1, 2)),   # private / fund CIK
        ("q", "0000000001", "8-K", None),               # no available session
        ("r", "0000000001", "8-K", D(2018, 1, 2)),
    ])  # fmt: skip
    res = map_events(ev, cs)
    assert res.unmapped == {"8-K": 1, "SC 13G": 1}
    assert res.events["accession"].to_list() == ["r"]
    assert set(res.events.columns) == {
        "accession", "cik", "form", "available_session", "sid", "map_basis", "share_class_count"
    }  # fmt: skip


def test_map_signature_has_no_ticker_input() -> None:
    # mapping never goes through tickers: an event table with a hindsight ticker column is
    # mapped by CIK only (the ticker is carried through untouched)
    s = sec([("A", "0000000001", "CS", D(2017, 1, 3), D(2020, 1, 1))])
    a = attrs([("A", D(2017, 1, 1), "0000000001", "CS")])
    ev = events([("r", "0000000002", "8-K", D(2018, 1, 2))]).with_columns(
        pl.lit("A").alias("tickers_current")
    )
    assert map_events(ev, build_cik_sid(s, a)).events.height == 0


def test_write_cik_sid_idempotent_and_manifest(settings) -> None:
    paths = DataPaths.from_settings(settings)
    s = sec([("A", "0000000001", "CS", D(2017, 1, 3), D(2020, 1, 1))]).with_columns(
        pl.lit(None, pl.String).alias("name")
    )
    a = attrs([("A", D(2017, 1, 1), "0000000001", "CS")])
    paths.identity("securities").parent.mkdir(parents=True)
    paths.identity("securities").write_bytes(parquet_bytes(s))
    paths.identity("security_attrs").write_bytes(parquet_bytes(a))
    rep = write_cik_sid(settings)
    out = paths.edgar / "cik_sid.parquet"
    b1 = out.read_bytes()
    write_cik_sid(settings)
    assert out.read_bytes() == b1
    assert rep["rows"] == 1
    assert "edgar/cik_sid.parquet" in read_manifest(paths)["files"]


@pytest.mark.parametrize("n", [0])
def test_empty_events(n: int) -> None:
    s = sec([("A", "0000000001", "CS", D(2017, 1, 3), D(2020, 1, 1))])
    a = attrs([("A", D(2017, 1, 1), "0000000001", "CS")])
    res = map_events(events([]), build_cik_sid(s, a))
    assert res.events.height == n and res.unmapped == {}
