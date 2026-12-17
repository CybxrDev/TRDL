"""T-AVAIL-1: acceptance timestamp → available_session (M4 spec §3.2)."""

from __future__ import annotations

import datetime as dt

import exchange_calendars as xcals
import polars as pl
import pytest

from trdl.edgar.timing import (
    ET,
    TimingConfig,
    available_sessions,
    parse_header_ts,
    parse_submissions_ts,
    to_et,
    xnys_close_times,
)

D = dt.date


@pytest.fixture(scope="module")
def cal() -> tuple[pl.Series, pl.Series]:
    xs = xcals.get_calendar("XNYS", start="2024-01-02", end="2024-12-31").sessions
    sessions = pl.Series("session", [d.date() for d in xs], dtype=pl.Date)
    return sessions, xnys_close_times(sessions)


def avail_utc(cal, utc_strings: list[str], buffer_min: int = 15) -> list[dt.date | None]:
    sessions, closes = cal
    acc = to_et(parse_submissions_ts(pl.Series(utc_strings)))
    n = len(utc_strings)
    return available_sessions(
        acc,
        pl.Series(["submissions"] * n),
        pl.Series([None] * n, dtype=pl.Date),
        sessions,
        closes,
        buffer_min,
    ).to_list()


def avail_hdr(cal, et_strings: list[str], buffer_min: int = 15) -> list[dt.date | None]:
    sessions, closes = cal
    n = len(et_strings)
    return available_sessions(
        parse_header_ts(pl.Series(et_strings)),
        pl.Series(["header"] * n),
        pl.Series([None] * n, dtype=pl.Date),
        sessions,
        closes,
        buffer_min,
    ).to_list()


def test_close_times_regular_and_early(cal) -> None:
    sessions, closes = cal
    m = dict(zip(sessions.to_list(), closes.to_list(), strict=True))
    assert m[D(2024, 1, 9)].strftime("%H:%M %Z") == "16:00 EST"
    assert m[D(2024, 7, 9)].strftime("%H:%M %Z") == "16:00 EDT"
    assert m[D(2024, 11, 29)].strftime("%H:%M") == "13:00"  # day after Thanksgiving
    assert m[D(2024, 7, 3)].strftime("%H:%M") == "13:00"


def test_spec_table_et(cal) -> None:
    # Tue 2024-01-09 (EST)
    got = avail_hdr(
        cal,
        [
            "20240109080500",  # 08:05 -> Tue
            "20240109154459",  # 15:44:59 -> Tue
            "20240109154500",  # 15:45:00 -> Wed (strict <)
            "20240109160500",  # 16:05 -> Wed
            "20240109215900",  # 21:59 -> Wed
            "20240112173000",  # Fri 17:30 -> Tue (Mon 01-15 is MLK holiday)
            "20240113100000",  # Saturday -> Tue
            "20240115100000",  # holiday Monday -> Tue
        ],
    )
    tue, wed, nxt = D(2024, 1, 9), D(2024, 1, 10), D(2024, 1, 16)
    assert got == [tue, tue, wed, wed, wed, nxt, nxt, nxt]


def test_friday_evening_to_monday(cal) -> None:
    assert avail_hdr(cal, ["20240126173000"]) == [D(2024, 1, 29)]


def test_early_close(cal) -> None:
    got = avail_hdr(cal, ["20241129124459", "20241129124500", "20241129124400"])
    assert got == [D(2024, 11, 29), D(2024, 12, 2), D(2024, 11, 29)]


def test_dst_spring_forward_utc_inputs(cal) -> None:
    # 2024-03-10 (Sun) EST -> EDT. Fri 03-08 is EST (UTC-5), Mon 03-11 is EDT (UTC-4).
    got = avail_utc(
        cal,
        [
            "2024-03-08T20:44:59.000Z",  # 15:44:59 EST -> Fri
            "2024-03-08T20:45:00.000Z",  # 15:45:00 EST -> Mon
            "2024-03-11T19:44:59.000Z",  # 15:44:59 EDT -> Mon
            "2024-03-11T19:45:00.000Z",  # 15:45:00 EDT -> Tue
            "2024-03-11T20:30:00.000Z",  # 16:30 EDT (15:30 if a fixed EST offset) -> Tue
        ],
    )
    assert got == [D(2024, 3, 8), D(2024, 3, 11), D(2024, 3, 11), D(2024, 3, 12), D(2024, 3, 12)]


def test_dst_fall_back_utc_inputs(cal) -> None:
    # 2024-11-03 (Sun) EDT -> EST. Fri 11-01 EDT (UTC-4), Mon 11-04 EST (UTC-5).
    got = avail_utc(
        cal,
        [
            "2024-11-01T19:44:59.000Z",  # 15:44:59 EDT -> Fri
            "2024-11-01T19:45:00.000Z",  # 15:45:00 EDT -> Mon
            "2024-11-04T20:44:59.000Z",  # 15:44:59 EST -> Mon
            "2024-11-04T20:45:00.000Z",  # 15:45:00 EST -> Tue
            "2024-11-04T20:00:00.000Z",  # 15:00 EST (16:00 if a fixed EDT offset) -> Mon
        ],
    )
    assert got == [D(2024, 11, 1), D(2024, 11, 4), D(2024, 11, 4), D(2024, 11, 5), D(2024, 11, 4)]


def test_submissions_and_header_agree(cal) -> None:
    # the same instants expressed as UTC (submissions) and ET wall time (header)
    assert avail_utc(cal, ["2024-01-09T20:44:59.000Z", "2024-07-09T19:45:00.000Z"]) == avail_hdr(
        cal, ["20240109154459", "20240709154500"]
    )
    u = to_et(parse_submissions_ts(pl.Series(["2011-08-11T20:24:32.000Z"])))
    h = parse_header_ts(pl.Series(["20110811162432"]))
    assert u.dt.epoch("us").to_list() == h.dt.epoch("us").to_list()  # spec §3.1 check
    assert u.dtype == pl.Datetime("us", ET)


def test_buffer_zero_and_config(cal) -> None:
    assert avail_hdr(cal, ["20240109155959", "20240109160000"], buffer_min=0) == [
        D(2024, 1, 9),
        D(2024, 1, 10),
    ]
    assert avail_hdr(cal, ["20240109152959", "20240109153000"], buffer_min=30) == [
        D(2024, 1, 9),
        D(2024, 1, 10),
    ]
    assert TimingConfig().buffer_min == 15
    assert TimingConfig(15).digest() != TimingConfig(16).digest()
    assert TimingConfig().to_dict()["buffer_min"] == 15
    with pytest.raises(ValueError):
        TimingConfig(-1)


def test_filing_date_only_and_after_last_session(cal) -> None:
    sessions, closes = cal
    got = available_sessions(
        to_et(
            parse_submissions_ts(
                pl.Series(
                    [None, None, None, None, "2024-12-31T21:00:00.000Z", "2024-12-31T20:44:59.000Z"]
                )
            )
        ),
        pl.Series(["filing_date_only"] * 4 + ["submissions"] * 2),
        pl.Series(
            [D(2024, 1, 9), D(2024, 1, 12), D(2024, 1, 13), D(2024, 12, 31), None, None],
            dtype=pl.Date,
        ),
        sessions,
        closes,
        15,
    )
    assert got.name == "available_session" and got.dtype == pl.Date
    assert got.to_list() == [
        D(2024, 1, 10),  # strictly after filing date
        D(2024, 1, 16),  # Fri -> skip weekend + MLK
        D(2024, 1, 16),  # Saturday filing date
        None,  # after last session
        None,  # accepted after last cutoff
        D(2024, 12, 31),
    ]
    assert got.null_count() == 2


def test_mixed_rows_and_nulls_are_independent(cal) -> None:
    """Vectorised result equals row-by-row result (no cross-row leakage)."""
    sessions, closes = cal
    acc = parse_header_ts(pl.Series(["20240109154500", None, "20240112173000"]))
    basis = pl.Series(["header", "filing_date_only", "header"])
    fd = pl.Series([D(2024, 1, 9), D(2024, 1, 9), D(2024, 1, 12)], dtype=pl.Date)
    whole = available_sessions(acc, basis, fd, sessions, closes, 15).to_list()
    rows = [
        available_sessions(acc[i : i + 1], basis[i : i + 1], fd[i : i + 1], sessions, closes, 15)[0]
        for i in range(3)
    ]
    assert whole == rows == [D(2024, 1, 10), D(2024, 1, 10), D(2024, 1, 16)]


def test_input_validation(cal) -> None:
    sessions, closes = cal
    acc = parse_header_ts(pl.Series(["20240109120000"]))
    fd = pl.Series([D(2024, 1, 9)], dtype=pl.Date)
    with pytest.raises(ValueError, match="ts_basis"):
        available_sessions(acc, pl.Series(["report_date"]), fd, sessions, closes, 15)
    with pytest.raises(ValueError, match="need acceptance_et"):
        available_sessions(acc.clear(1), pl.Series(["header"]), fd, sessions, closes, 15)
    with pytest.raises(ValueError, match="timezone-aware"):
        available_sessions(
            acc.dt.replace_time_zone(None), pl.Series(["header"]), fd, sessions, closes, 15
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        available_sessions(acc, pl.Series(["header"]), fd, sessions.reverse(), closes, 15)
    with pytest.raises(ValueError, match="buffer_min"):
        available_sessions(acc, pl.Series(["header"]), fd, sessions, closes, -5)


def test_header_dst_edge_parsing() -> None:
    s = parse_header_ts(pl.Series(["20241103013000", "20240310023000"]))
    # ambiguous fall-back hour -> later (EST) instant; non-existent spring-forward -> null
    assert s[0].utcoffset() == dt.timedelta(hours=-5)
    assert s[1] is None
