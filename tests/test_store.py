"""Store: year chunks, holdout guard (T-HO-2, D-022), data end (D-055), PIT attributes
(D-031), applied corporate actions (D-034), snapshot hash, `trdl build all`."""

from __future__ import annotations

import datetime as dt
import inspect
import json
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from synth import SynthMarket, business_days

from trdl.cli import main
from trdl.config import Settings
from trdl.data.calendar import CALENDAR_SCHEMA
from trdl.data.identity import (
    ATTRS_SCHEMA,
    SECURITIES_SCHEMA,
    SUCCESSORS_SCHEMA,
    TICKER_MAP_SCHEMA,
)
from trdl.data.ingest import BARS_SCHEMA, parquet_bytes
from trdl.data.paths import DataPaths, atomic_write_bytes, read_manifest, update_manifest
from trdl.data.reference import SCHEMAS
from trdl.data.store import DAILY_DATA_END, Store, StoreError, snapshot_hash, verify_manifest
from trdl.engine.bars import features
from trdl.hashing import sha256_bytes, sha256_json
from trdl.safeguards.holdout import HoldoutError, HoldoutUnlock
from trdl.safeguards.runlog import CodeVersion

D = dt.date
SESS = business_days(D(2024, 11, 1), D(2025, 2, 28))  # spans 2024 -> holdout 2025
H = "a" * 64
OTHER = "b" * 64
SHA = "c0ffee"


def _px(i: int, base: float = 10.0) -> tuple[float, float, float, float]:
    c = base + 0.1 * i
    return (c, c + 0.5, c - 0.5, c)


def _bar_rows() -> list[tuple]:
    rows = []
    for i, d in enumerate(SESS):
        src = f"us_stocks_sip/day_aggs_v1/{d:%Y/%m/%Y-%m-%d}.csv.gz"
        o, h, lo, c = _px(i)
        rows.append((d, "AAA", o, h, lo, c, 1e6, 10, 0, src))
        # BBB: 2:1 split executed on Sat 2024-12-14 -> effective Mon 2024-12-16
        b = 50.0 if d < D(2024, 12, 16) else 25.0
        rows.append((d, "BBB", b, b + 1, b - 1, b, 2e6, 10, 0, src))
        # WWW: warrant mapped to BBB's sid on two days (duplicate sid, session)
        if d in (D(2024, 12, 2), D(2024, 12, 3)):
            rows.append((d, "WWW", 0.5, 0.6, 0.4, 0.5, 1e3, 1, 0, src))
        # UNM: never in the ticker map
        if i < 3:
            rows.append((d, "UNM", 1.0, 1.0, 1.0, 1.0, 1e3, 1, 0, src))
    # bad rows: non-positive price and high < low
    rows.append((SESS[5], "BAD1", 0.0, 1.0, 0.0, 1.0, 1.0, 1, 0, "x"))
    rows.append((SESS[6], "BAD2", 1.0, 0.5, 0.9, 0.7, 1.0, 1, 0, "x"))
    return rows


def _write(settings: Settings, path: Path, df: pl.DataFrame, rel: str) -> None:
    data = parquet_bytes(df)
    atomic_write_bytes(path, data, settings)
    update_manifest(DataPaths.from_settings(settings), settings, {rel: sha256_bytes(data)})


@pytest.fixture
def store_data(settings: Settings) -> Settings:
    p = DataPaths.from_settings(settings)
    cal = pl.DataFrame([(d, "f", 1, "h", 3) for d in SESS], schema=CALENDAR_SCHEMA, orient="row")
    _write(settings, p.calendar, cal, "calendar.parquet")
    bars = pl.DataFrame(_bar_rows(), schema=BARS_SCHEMA, orient="row").sort("session", "ticker")
    for y in (2024, 2025):
        rel = f"bars_raw/year={y}/data.parquet"
        _write(settings, p.bars_raw_year(y), bars.filter(pl.col("session").dt.year() == y), rel)
    far = D(2030, 1, 1)
    tm = [
        ("AAA", "S_A", SESS[0], far, "reference", False),
        ("BBB", "S_B", SESS[0], far, "reference", False),
        ("WWW", "S_B", D(2024, 12, 2), D(2024, 12, 3), "bars_only", True),
        ("BAD1", "S_X", SESS[0], far, "bars_only", False),
        ("BAD2", "S_X", SESS[0], far, "bars_only", False),
    ]
    _write(settings, p.identity("ticker_map"),
           pl.DataFrame(tm, schema=TICKER_MAP_SCHEMA, orient="row"),
           "identity/ticker_map.parquet")  # fmt: skip
    sp = [
        ("s1", "BBB", D(2024, 12, 14), 1.0, 2.0, 2.0, "forward_split", "f", "h", "S_B", "direct"),
        ("s2", "AAA", D(2025, 6, 2), 1.0, 4.0, 4.0, "forward_split", "f", "h", "S_A", "direct"),
        ("s3", "ZZZ", D(2024, 12, 2), 1.0, 2.0, 2.0, "forward_split", "f", "h", None, "unmapped"),
    ]
    sp_schema = {**SCHEMAS["splits"], "sid": pl.String(), "map_note": pl.String()}
    _write(settings, p.identity("splits_sid"), pl.DataFrame(sp, schema=sp_schema, orient="row"),
           "identity/splits_sid.parquet")  # fmt: skip
    dv = [
        ("d1", "AAA", D(2025, 1, 15), None, None, None, 0.2, "USD", "CD", 4, "f", "h", "S_A", "x"),
        ("d0", "AAA", SESS[0], None, None, None, 0.2, "USD", "CD", 4, "f", "h", "S_A", "x"),
    ]
    dv_schema = {**SCHEMAS["dividends"], "sid": pl.String(), "map_note": pl.String()}
    _write(settings, p.identity("dividends_sid"),
           pl.DataFrame(dv, schema=dv_schema, orient="row"),
           "identity/dividends_sid.parquet")  # fmt: skip
    at = [
        ("S_A", D(2024, 11, 1), "AAA", "A Inc", "CS", "XNAS", None, "S_A", False),
        ("S_B", D(2024, 11, 1), "BBB", "B Inc", None, "XNAS", None, "S_B", True),
        ("S_B", D(2025, 2, 1), "BBB", "B Inc", "CS", "XNAS", None, "S_B", False),
    ]
    _write(settings, p.identity("security_attrs"),
           pl.DataFrame(at, schema=ATTRS_SCHEMA, orient="row"),
           "identity/security_attrs.parquet")  # fmt: skip
    secs = [  # hindsight values (S_B known as CS / certain): must NOT leak into securities_asof
        ("S_A", "figi", "S_A", None, "AAA", "AAA", "A", "CS", SESS[0], SESS[-1], None, False, []),
        ("S_B", "figi", "S_B", None, "BBB", "BBB", "B", "CS", SESS[0], SESS[-1],
         D(2025, 3, 10), False, []),
    ]  # fmt: skip
    _write(settings, p.identity("securities"),
           pl.DataFrame(secs, schema=SECURITIES_SCHEMA, orient="row"),
           "identity/securities.parquet")  # fmt: skip
    _write(settings, p.identity("successors"),
           pl.DataFrame([], schema=SUCCESSORS_SCHEMA, orient="row"),
           "identity/successors.parquet")  # fmt: skip
    return settings


def clean() -> CodeVersion:
    return CodeVersion(SHA, False)


def unlock(h: str = H, sha: str = SHA) -> HoldoutUnlock:
    return HoldoutUnlock("HU-1", h, "t", "test", dt.datetime(2026, 1, 1, tzinfo=dt.UTC), sha)


@pytest.fixture
def store(store_data: Settings) -> Store:
    return Store(store_data, code_version=clean)


DEC31 = D(2024, 12, 31)


# --------------------------------------------------------------------------- chunks


def test_chunks_warmup_before_start_and_nothing_after_end(store: Store) -> None:
    start, end = D(2024, 12, 2), DEC31
    chunks = list(store.iter_chunks(start, end, 5, None, None))
    assert [c.year for c in chunks] == [2024]
    c = chunks[0]
    assert c.sessions[0] == start and c.sessions[-1] == end
    assert len(c.warmup) == 5 and c.warmup[-1] < start
    assert c.bars["session"].min() == c.warmup[0]
    assert c.bars["session"].max() <= end
    assert c.bars.columns[:9] == [
        "sid", "session", "ticker", "open", "high", "low", "close", "volume", "src",
    ]  # fmt: skip
    assert set(c.bars["sid"].unique()) == {"S_A", "S_B"}
    # raw prices unchanged
    raw = c.bars.filter((pl.col("sid") == "S_B") & (pl.col("session") == D(2024, 12, 13)))
    assert raw["close"].item() == 50.0 and raw["close_sa"].item() == 25.0


def test_chunks_split_per_year_with_warmup_from_previous_year(store: Store) -> None:
    u = unlock()
    chunks = list(store.iter_chunks(D(2024, 12, 20), D(2025, 1, 10), 3, u, H))
    assert [c.year for c in chunks] == [2024, 2025]
    a, b = chunks
    assert a.sessions[-1] == DEC31 and b.sessions[0] == D(2025, 1, 1)
    assert b.warmup == a.sessions[-3:]
    assert b.bars["session"].min() == a.sessions[-3]
    assert b.bars["session"].max() == D(2025, 1, 10)


def test_chunk_features_match_single_load(store: Store) -> None:
    """Own-session features of year chunks equal those of one load (left-truncation)."""
    u = unlock()
    chunks = list(store.iter_chunks(D(2024, 11, 1), D(2025, 2, 28), 40, u, H))
    kw = {"window_bars": 5, "max_span_sessions": 8}
    parts = [c.features(**kw).filter(pl.col("session").is_in(list(c.sessions))) for c in chunks]
    got = pl.concat(parts).sort("sid", "session")
    # single load: re-read everything as one window and compute features once
    one = list(store.iter_chunks(D(2025, 1, 1), D(2025, 2, 28), 400, u, H))[0]
    ref = features(one.bars, one.calendar, **kw).sort("sid", "session")
    cols = ["sid", "session", "close", "adv20_usd", "mdv20_usd"]
    assert_frame_equal(got.select(cols), ref.select(cols))


def test_bad_unmapped_and_duplicate_rows_dropped_and_counted(store: Store) -> None:
    (c,) = store.iter_chunks(SESS[0], DEC31, 0, None, None)
    assert c.stats.bad_dropped == 2
    assert c.stats.unmapped_dropped == 3
    # WWW duplicates S_B on 2 days; attrs ticker BBB wins -> 2 WWW rows dropped
    assert c.stats.duplicate_dropped == 2
    assert c.bars.select(pl.struct("sid", "session").is_duplicated().any()).item() is False
    assert "WWW" not in c.bars["ticker"].to_list()
    assert c.stats.rows_read == sum(1 for r in _bar_rows() if r[0] <= DEC31)


def test_duplicates_without_pit_ticker_match_are_all_dropped(
    store_data: Settings, store: Store
) -> None:
    p = DataPaths.from_settings(store_data)
    at = pl.read_parquet(p.identity("security_attrs")).with_columns(
        pl.when(pl.col("sid") == "S_B").then(pl.lit("QQQ")).otherwise("ticker").alias("ticker")
    )
    atomic_write_bytes(p.identity("security_attrs"), parquet_bytes(at), store_data)
    (c,) = Store(store_data, code_version=clean).iter_chunks(SESS[0], DEC31, 0, None, None)
    assert c.stats.duplicate_dropped == 4
    b = c.bars.filter(pl.col("sid") == "S_B")
    assert D(2024, 12, 2) not in b["session"].to_list()


# --------------------------------------------------------------------------- holdout (T-HO-2)


def test_ho2_refuses_holdout_without_unlock(store: Store) -> None:
    with pytest.raises(HoldoutError):
        list(store.iter_chunks(D(2024, 12, 1), D(2025, 1, 2), 0, None, H))
    with pytest.raises(HoldoutError):
        store.corp_actions(D(2024, 12, 1), D(2025, 1, 2))


def test_ho2_refuses_unlock_for_other_hash(store: Store) -> None:
    with pytest.raises(HoldoutError, match="different strategy hash"):
        list(store.iter_chunks(D(2025, 1, 2), D(2025, 1, 9), 0, unlock(OTHER), H))


def test_ho2_allows_matching_unlock_and_warmup_before_start(store: Store) -> None:
    (c,) = store.iter_chunks(D(2025, 1, 2), D(2025, 1, 9), 10, unlock(), H)
    assert c.bars["session"].min() < D(2025, 1, 2)  # warm-up rows from 2024
    assert c.bars["session"].max() == D(2025, 1, 9)


def test_ho2_dev_read_needs_no_unlock_and_never_returns_holdout_rows(store: Store) -> None:
    (c,) = store.iter_chunks(D(2024, 11, 15), DEC31, 3, None, None)
    assert c.bars["session"].max() == DEC31


def test_d022_dirty_tree_or_sha_mismatch_refused(store_data: Settings) -> None:
    dirty = Store(store_data, code_version=lambda: CodeVersion(SHA, True))
    with pytest.raises(HoldoutError, match="dirty"):
        list(dirty.iter_chunks(D(2025, 1, 2), D(2025, 1, 9), 0, unlock(), H))
    other = Store(store_data, code_version=lambda: CodeVersion("deadbeef", False))
    with pytest.raises(HoldoutError, match="differs"):
        list(other.iter_chunks(D(2025, 1, 2), D(2025, 1, 9), 0, unlock(), H))
    # pre-holdout reads never consult git
    called = []
    Store(store_data, code_version=lambda: called.append(1) or clean()).corp_actions(SESS[0], DEC31)
    assert called == []


def test_d022_lock_boundary_not_caller_controlled(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    for fn in (Store.iter_chunks, Store.corp_actions):
        params = inspect.signature(fn).parameters
        assert set(params) & {"lock_start", "boundary", "holdout_start"} == set()
    # an override moving the holdout earlier is picked up by the store itself
    ov = {"val": ["2023-01-01", "2024-11-30"], "holdout": ["2024-12-01", None], "reason": "t"}
    monkeypatch.setenv("TRDL_PERIODS_OVERRIDE", json.dumps(ov))
    assert store.lock_start == D(2024, 12, 1)
    with pytest.raises(HoldoutError):
        list(store.iter_chunks(D(2024, 11, 4), D(2024, 12, 5), 0, None, None))
    # an override moving it later cannot open 2025 data
    ov = {"val": ["2023-01-01", "2025-12-31"], "holdout": ["2026-01-01", None], "reason": "t"}
    monkeypatch.setenv("TRDL_PERIODS_OVERRIDE", json.dumps(ov))
    with pytest.raises(HoldoutError):
        list(store.iter_chunks(D(2025, 1, 2), D(2025, 1, 9), 0, None, None))


def test_invalid_requests(store: Store) -> None:
    with pytest.raises(StoreError):
        list(store.iter_chunks(DEC31, D(2024, 12, 2), 0, None, None))
    with pytest.raises(StoreError):
        list(store.iter_chunks(dt.datetime(2024, 12, 2), DEC31, 0, None, None))  # type: ignore[arg-type]
    with pytest.raises(StoreError):
        list(store.iter_chunks(D(2024, 12, 2), DEC31, -1, None, None))


# --------------------------------------------------------------------------- D-055


def test_d055_data_end_is_latest_session(store_data: Settings, store: Store) -> None:
    """D-055 supersedes D-028: no 2026-12-04 cap; the data end is the latest calendar session
    and day files are served for every session (incl. >= 2026-12-07)."""
    assert D(2026, 12, 4) == DAILY_DATA_END  # informational constant only
    assert store.latest_session() == SESS[-1]
    p = DataPaths.from_settings(store_data)
    later = [*SESS, D(2026, 12, 4), D(2026, 12, 7), D(2026, 12, 8)]
    cal = pl.DataFrame([(d, "f", 1, "h", 3) for d in later], schema=CALENDAR_SCHEMA, orient="row")
    atomic_write_bytes(p.calendar, parquet_bytes(cal), store_data)
    rows = [(d, "AAA", 20.0 + k, 21.0 + k, 19.0 + k, 20.5 + k, 1e6, 10, 0, f"day/{d}")
            for k, d in enumerate(later[-3:])]  # fmt: skip
    bars = pl.DataFrame(rows, schema=BARS_SCHEMA, orient="row")
    _write(store_data, p.bars_raw_year(2026), bars, "bars_raw/year=2026/data.parquet")
    s = Store(store_data, code_version=clean)
    assert s.latest_session() == D(2026, 12, 8) == s.data_end
    assert s.sessions()[-3:] == (D(2026, 12, 4), D(2026, 12, 7), D(2026, 12, 8))
    (ch,) = s.iter_chunks(D(2026, 12, 1), D(2026, 12, 8), 0, unlock(), H)
    got = ch.bars.filter(pl.col("sid") == "S_A").sort("session")
    assert got["session"].to_list() == [D(2026, 12, 4), D(2026, 12, 7), D(2026, 12, 8)]
    assert got["close"].to_list() == [20.5, 21.5, 22.5]  # day-file values, not rebuilt
    assert got["src"].to_list()[-1] == "day/2026-12-08"
    with pytest.raises(StoreError, match="D-055"):
        list(s.iter_chunks(D(2026, 12, 1), D(2026, 12, 9), 0, unlock(), H))


# --------------------------------------------------------------------------- corp actions


def test_d034_actions_are_applied_events_once_on_effective_session(store: Store) -> None:
    u = unlock()
    chunks = list(store.iter_chunks(SESS[0], D(2025, 2, 28), 40, u, H))
    acts = pl.concat([c.actions for c in chunks])
    rows = acts.select("kind", "sid", "date", "session", "value").rows()
    # split on Sat 12-14 acted on Mon 12-16, once; div d1 applied; d0 (no prev bar) not;
    # the 2025-06 AAA split (after end) is in the factor table but never an action
    assert rows == [
        ("split", "S_B", D(2024, 12, 14), D(2024, 12, 16), 2.0),
        ("dividend", "S_A", D(2025, 1, 15), D(2025, 1, 15), 0.2),
    ]
    assert chunks[0].flags.filter(pl.col("reason") == "no_prev_bar").height == 1
    # full split table (D-034): AAA's 2025-06 split back-adjusts every loaded bar by 1/4
    assert chunks[-1].bars.filter(pl.col("sid") == "S_A")["S"].unique().to_list() == [0.25]


def test_corp_actions_inputs_in_range(store: Store) -> None:
    sp, dv = store.corp_actions(SESS[0], DEC31)
    assert sp["split_id"].to_list() == ["s1"]  # unmapped s3 excluded
    assert dv["dividend_id"].to_list() == ["d0"]
    sp, dv = store.corp_actions(SESS[0], D(2025, 2, 28), unlock=unlock(), strategy_hash=H)
    assert dv["dividend_id"].to_list() == ["d0", "d1"]


def test_delist_info(store: Store) -> None:
    di = store.delist_info()
    assert di.rows() == [("S_B", D(2025, 3, 10))]
    assert store.successors().height == 0
    assert store.delisting_classes() == {}


# --------------------------------------------------------------------------- D-031


def test_d031_securities_asof_is_point_in_time(store: Store) -> None:
    u = unlock()
    a, b = store.iter_chunks(D(2024, 12, 2), D(2025, 2, 28), 0, u, H)
    s = a.securities_asof(D(2024, 12, 2)).sort("sid")
    assert s.rows() == [("S_A", "CS", False), ("S_B", None, True)]  # not hindsight "CS"
    s = b.securities_asof(D(2025, 2, 3)).sort("sid")
    assert s.rows() == [("S_A", "CS", False), ("S_B", "CS", False)]
    with pytest.raises(StoreError):
        a.securities_asof(D(2025, 2, 3))


# --------------------------------------------------------------------------- snapshot hash


def test_snapshot_hash_and_verify(store_data: Settings, store: Store) -> None:
    p = DataPaths.from_settings(store_data)
    files = read_manifest(p)["files"]
    assert store.snapshot_hash() == sha256_json(files) == snapshot_hash(p)
    assert verify_manifest(p) == []
    before = store.snapshot_hash()
    update_manifest(p, store_data, {"calendar.parquet": "0" * 64})
    assert store.snapshot_hash() != before
    assert verify_manifest(p) == ["sha256 mismatch: calendar.parquet"]


def test_missing_data_raises_store_error(settings: Settings) -> None:
    s = Store(settings, code_version=clean)
    with pytest.raises(StoreError):
        s.sessions()
    with pytest.raises(StoreError):
        s.snapshot_hash()


# --------------------------------------------------------------------------- build all


def test_cli_build_all_end_to_end(
    settings: Settings, raw_root: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    m = SynthMarket(D(2020, 1, 2), D(2020, 2, 28))
    n = len(m.sessions)
    m.add_ticker("AAA", [10.0] * n)
    m.write_raw_root(raw_root)
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    api = settings.data_dir / "raw_api"
    api.mkdir(parents=True)  # empty API source: reference tables are empty
    before = {q: q.stat().st_mtime_ns for q in raw_root.rglob("*")}
    assert main(["build", "all"]) == 0
    out = capsys.readouterr().out
    p = DataPaths.from_settings(settings)
    assert "snapshot_hash: " + snapshot_hash(p) in out
    assert verify_manifest(p) == []
    files = read_manifest(p)["files"]
    assert {"calendar.parquet", "identity/ticker_map.parquet"} <= set(files)
    assert before == {q: q.stat().st_mtime_ns for q in raw_root.rglob("*")}
    (c,) = Store(settings, code_version=clean).iter_chunks(m.sessions[0], m.sessions[-1], 0,
                                                           None, None)  # fmt: skip
    assert c.bars.height == n and c.stats.unmapped_dropped == 0


# --------------------------------------------------------------------------- D-043 / D-044


def test_d044_chunk_suspect_ca_once_across_chunks_and_in_features(store_data: Settings) -> None:
    """MSS halves (open and close, volume ×2) on 2024-12-20 with no split recorded: listed by
    the 2024 chunk only, flagged in `features`, windows across it null; chunked == single."""
    p = DataPaths.from_settings(store_data)
    jump = D(2024, 12, 20)
    rows = []
    for d in SESS:
        px, vol = (40.0, 1e6) if d < jump else (20.0, 2e6)
        src = f"us_stocks_sip/day_aggs_v1/{d:%Y/%m/%Y-%m-%d}.csv.gz"
        rows.append((d, "MSS", px, px * 1.01, px * 0.99, px, vol, 10, 0, src))
    extra = pl.DataFrame(rows, schema=BARS_SCHEMA, orient="row")
    for y in (2024, 2025):
        path = p.bars_raw_year(y)
        df = pl.concat([pl.read_parquet(path), extra.filter(pl.col("session").dt.year() == y)])
        _write(store_data, path, df.sort("session", "ticker"), f"bars_raw/year={y}/data.parquet")
    tm = pl.read_parquet(p.identity("ticker_map"))
    tm = pl.concat(
        [
            tm,
            pl.DataFrame(
                [("MSS", "S_M", SESS[0], D(2030, 1, 1), "reference", False)],
                schema=TICKER_MAP_SCHEMA,
                orient="row",
            ),
        ]  # fmt: skip
    )
    _write(store_data, p.identity("ticker_map"), tm, "identity/ticker_map.parquet")
    store = Store(store_data, code_version=clean)
    u = unlock()
    chunks = list(store.iter_chunks(D(2024, 11, 1), D(2025, 2, 28), 40, u, H))
    sus = [c.suspect_ca() for c in chunks]
    assert sus[0].select("sid", "session", "k", "direction").rows() == [
        ("S_M", jump, 2.0, "forward")
    ]
    assert sus[1].height == 0  # in the 2025 chunk's warm-up only: listed once
    kw = {"window_bars": 5, "max_span_sessions": 8}
    parts = [c.features(**kw).filter(pl.col("session").is_in(list(c.sessions))) for c in chunks]
    got = pl.concat(parts).sort("sid", "session")
    m = got.filter(pl.col("sid") == "S_M")
    assert m.filter("suspect_ca")["session"].to_list() == [jump]
    i = SESS.index(jump)
    after = m.filter(pl.col("session").is_in(SESS[i : i + 4]))
    assert after["sma20_tr"].null_count() == 4  # windows spanning the break
    assert m.filter(pl.col("session") == SESS[i + 4])["sma20_tr"].item() == 20.0
    one = list(store.iter_chunks(D(2025, 1, 1), D(2025, 2, 28), 400, u, H))[0]
    ref = features(one.bars, one.calendar, **kw).sort("sid", "session")
    cols = ["sid", "session", "close", "adv20_usd", "mdv20_usd", "suspect_ca"]
    ref = ref.filter(pl.col("session") >= SESS[0])
    assert_frame_equal(got.select(cols), ref.select(cols), rel_tol=1e-9)
