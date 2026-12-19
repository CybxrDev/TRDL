"""SIC history (spec M7 §2.1): FSDS sync (in-zip read, verbatim gzip, manifest + sha,
zip deleted, 22 GiB floor), acceptance → session mapping (index + D-056, `sub.txt accepted`
+5 h fallback), the as-of rule, and truncation invariance of `pit` rows. Synthetic data only."""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from test_edgar_client import FakeClock, FakeTransport

from trdl.config import DEFAULT_SEC_USER_AGENT, Settings, load_settings
from trdl.data.calendar import CALENDAR_SCHEMA
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths, read_manifest
from trdl.edgar.client import GIB, SecClient
from trdl.edgar.sic import (
    HISTORY_SCHEMA,
    SUB_SCHEMA,
    FsdsDiskAbort,
    build_sic_history,
    done_quarters,
    ended_quarters,
    fsds_url,
    history_path,
    read_sub,
    sic_asof,
    sic_history_frame,
    source_path,
    sub_path,
    sync_fsds,
)
from trdl.edgar.submissions import FILINGS_SCHEMA
from trdl.edgar.timing import ET, TimingConfig
from trdl.edgar.xbrl import accession_availability

D = dt.date
UTC = dt.UTC
NY = ZoneInfo(ET)
SESS = [d for d in (D(2015, 1, 5) + dt.timedelta(days=i) for i in range(400)) if d.weekday() < 5]
SESSIONS = pl.Series("session", SESS, dtype=pl.Date)
HDR = "adsh\tcik\tname\tsic\tform\tfiled\taccepted\tprevrpt"


def sub_txt(rows: list[tuple[str, int, str, str]]) -> bytes:
    """rows: (adsh, cik, sic, accepted 'YYYY-MM-DD HH:MM:SS.0')."""
    lines = [HDR] + [f"{a}\t{c}\tCO {c}\t{s}\t10-Q\t20150105\t{acc}\t0" for a, c, s, acc in rows]
    return ("\n".join(lines) + "\n").encode()


def fsds_zip(sub: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("num.txt", b"adsh\ttag\n" + b"x\ty\n" * 1000)
        z.writestr("sub.txt", sub)
        z.writestr("readme.htm", b"<html/>")
    return buf.getvalue()


@pytest.fixture
def sec_settings(tmp_path: Path, raw_root: Path) -> Settings:
    env = tmp_path / "sec.env"
    env.write_text(f"TRDL_RAW_ROOT={raw_root}\nTRDL_DATA_DIR={tmp_path / 'data'}\n")
    return load_settings(env_file=env, environ={"SEC_USER_AGENT": DEFAULT_SEC_USER_AGENT})


def make_client(settings: Settings, free: int = 100 * GIB) -> tuple[SecClient, FakeTransport]:
    clock = FakeClock()
    tr = FakeTransport(clock)
    c = SecClient(settings, transport=tr, clock=clock, free_bytes=lambda p: free)
    return c, tr


SUB_A = sub_txt([("0000000001-15-000001", 1, "2834", "2015-01-05 16:31:00.0")])


# --------------------------------------------------------------------------- sync


def test_sync_reads_sub_in_zip_gzips_verbatim_records_and_deletes_zip(
    sec_settings: Settings,
) -> None:
    client, tr = make_client(sec_settings)
    body = fsds_zip(SUB_A)
    tr.add(fsds_url("2015q1"), 200, body)
    tr.add(fsds_url("2015q2"), 404, b"not found")
    paths = DataPaths.from_settings(sec_settings)
    res = sync_fsds(sec_settings, ["2015q2", "2015q1"], client=client,
                    free_bytes=lambda p: 100 * GIB)  # fmt: skip
    assert res["done"] == ["2015q1"] and res["missing"] == ["2015q2"]
    assert res["requests"] == 2 and res["zip_bytes"] == len(body)
    gz = sub_path(paths, "2015q1")
    assert gzip.decompress(gz.read_bytes()) == SUB_A  # verbatim
    src = json.loads(source_path(paths, "2015q1").read_text())
    assert src["url"] == fsds_url("2015q1")
    assert src["zip_sha256"] == hashlib.sha256(body).hexdigest()
    assert src["zip_bytes"] == len(body)
    assert src["sub_sha256"] == hashlib.sha256(SUB_A).hexdigest()
    zp = client.local_path(fsds_url("2015q1"))
    assert not zp.exists() and not zp.with_name(zp.name + ".sha256").exists()
    assert not client.local_path(fsds_url("2015q2")).exists()  # 404 not cached
    man = [json.loads(x) for x in client.manifest_path.read_text().splitlines()]
    assert any(m["url"] == fsds_url("2015q1") and m["sha256"] == src["zip_sha256"] for m in man)
    assert done_quarters(paths) == ["2015q1"]
    # re-run: done quarter skipped (no request); gzip is byte-identical (mtime 0)
    first = gz.read_bytes()
    res2 = sync_fsds(sec_settings, ["2015q1"], client=client, free_bytes=lambda p: 100 * GIB)
    assert res2["skipped"] == ["2015q1"] and res2["requests"] == 0
    assert gz.read_bytes() == first


def test_sync_aborts_below_22_gib(sec_settings: Settings) -> None:
    client, tr = make_client(sec_settings)
    tr.add(fsds_url("2015q1"), 200, fsds_zip(SUB_A))
    with pytest.raises(FsdsDiskAbort, match="22"):
        sync_fsds(sec_settings, ["2015q1"], client=client, free_bytes=lambda p: 21 * GIB)
    assert tr.calls == []


def test_ended_quarters() -> None:
    qs = ended_quarters(D(2026, 12, 19))
    assert qs[0] == "2015q1" and qs[-1] == "2026q3" and len(qs) == 47
    assert ended_quarters(D(2016, 2, 1))[-1] == "2015q4"


def test_read_sub_types(tmp_path: Path) -> None:
    p = tmp_path / "sub.txt.gz"
    p.write_bytes(gzip.compress(sub_txt([
        ("A", 42, "2834", "2015-01-05 16:31:00.0"),
        ("B", 43, "", "2015-01-06 09:00:00.0"),
    ])))  # fmt: skip
    df = read_sub(p, "2015q1")
    assert df.schema == pl.Schema(SUB_SCHEMA)
    assert df["cik"].to_list() == ["0000000042", "0000000043"]
    assert df["sic"].to_list() == [2834, None]
    assert df["accepted_et"][0] == dt.datetime(2015, 1, 5, 16, 31, tzinfo=NY)


# --------------------------------------------------------------------------- availability


def subs_df(rows: list[tuple[str, str, int | None, dt.datetime, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        [(a, c, s, acc.replace(tzinfo=None), q) for a, c, s, acc, q in rows],
        schema={**SUB_SCHEMA, "accepted_et": pl.Datetime("us")}, orient="row",
    ).with_columns(pl.col("accepted_et").dt.replace_time_zone(ET))  # fmt: skip


def filings(rows: list[tuple[str, str, dt.datetime]]) -> pl.DataFrame:
    recs = [{"accession": a, "cik": c, "form": "10-Q", "filing_date": ts.date(),
             "report_date": None, "acceptance_utc": ts, "acceptance_et": None,
             "ts_basis": "submissions", "items": None, "file_number": "001-1",
             "primary_doc": None, "is_xbrl": True, "available_session": None,
             "src_file": "zip", "src_sha256": "ab"} for a, c, ts in rows]  # fmt: skip
    return pl.DataFrame(recs, schema=FILINGS_SCHEMA).drop(
        "report_date", "acceptance_et", "primary_doc", "is_xbrl", "available_session"
    )


C1, C2 = "0000000001", "0000000002"


def test_acceptance_to_session_index_and_plus_5h_fallback() -> None:
    subs = subs_df([
        ("V", C1, 2834, dt.datetime(2015, 3, 2, 12, 0), "2015q1"),  # in index, verified
        ("U", C1, 2834, dt.datetime(2015, 3, 3, 12, 0), "2015q1"),  # in index, unverified
        ("F1", C2, 1311, dt.datetime(2015, 3, 2, 10, 0), "2015q1"),  # not in index, +5h=15:00
        ("F2", C2, 1311, dt.datetime(2015, 3, 2, 10, 50), "2015q1"),  # +5h=15:50 > 15:45
        ("Z", C2, 0, dt.datetime(2015, 3, 2, 10, 0), "2015q1"),  # SIC 0000 dropped
        ("N", C2, None, dt.datetime(2015, 3, 2, 10, 0), "2015q1"),  # null SIC dropped
    ])  # fmt: skip
    f = filings([
        ("V", C1, dt.datetime(2015, 3, 2, 17, 0, tzinfo=UTC)),  # 12:00 ET
        ("U", C1, dt.datetime(2015, 3, 3, 17, 0, tzinfo=UTC)),  # 12:00 ET +5h = 17:00 → next
    ])  # fmt: skip
    verified = pl.DataFrame(
        {"accession": ["V"], "source": ["header"],
         "acceptance_utc": [dt.datetime(2015, 3, 2, 17, 0, tzinfo=UTC)]},
        schema={"accession": pl.String, "source": pl.String,
                "acceptance_utc": pl.Datetime("us", "UTC")},
    )  # fmt: skip
    acc = accession_availability(subs["adsh"], f, verified, SESSIONS, TimingConfig())
    hist, counts = sic_history_frame(subs, acc, SESSIONS, TimingConfig())
    assert hist.schema == pl.Schema(HISTORY_SCHEMA)
    got = {a: (s, b) for a, s, b in hist.select("adsh", "available_session", "avail_basis").rows()}
    assert got["V"] == (D(2015, 3, 2), "index")
    assert got["U"] == (D(2015, 3, 4), "index")
    assert got["F1"] == (D(2015, 3, 2), "sub_accepted_5h")
    assert got["F2"] == (D(2015, 3, 3), "sub_accepted_5h")
    assert counts["dropped_sic_null_or_0000"] == 2 and "Z" not in got and "N" not in got
    assert counts["avail_index"] == 2 and counts["avail_sub_accepted_5h"] == 2


# --------------------------------------------------------------------------- as-of


def hist_df(rows: list[tuple[str, int, D, int, str]]) -> pl.DataFrame:
    """rows: (cik, sic, available_session, acceptance hour ET, adsh)."""
    return pl.DataFrame(
        [{"cik": c, "sic": s, "adsh": a, "available_session": d, "src_q": "q",
          "acceptance_et": dt.datetime(d.year, d.month, d.day, h, tzinfo=NY),
          "avail_basis": "index"} for c, s, d, h, a in rows],
        schema=HISTORY_SCHEMA,
    )  # fmt: skip


HIST = hist_df([
    (C1, 2834, D(2015, 3, 2), 10, "a1"),
    (C1, 3841, D(2015, 6, 1), 10, "a2"),  # SIC change mid-history
    (C1, 3842, D(2015, 6, 1), 9, "a3"),  # same session, earlier acceptance → loses
    (C2, 1311, D(2015, 9, 1), 10, "b1"),
])  # fmt: skip
COMP = pl.DataFrame({"cik": [C1, C2, "0000000003", "0000000004"],
                     "sic": ["9999", "1000", "6022", "0000"]})  # fmt: skip


def keys(rows: list[tuple[D, str | None]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"session": pl.Date, "cik": pl.String}, orient="row")


def test_sic_asof_rules() -> None:
    k = keys([
        (D(2015, 3, 2), C1),  # pit 2834
        (D(2015, 5, 29), C1),  # pit 2834
        (D(2015, 6, 1), C1),  # change → 3841 (later acceptance wins the tie)
        (D(2015, 2, 2), C1),  # before first row → earliest later row (2834), hindsight
        (D(2015, 3, 2), C2),  # before C2's first row → 1311 hindsight (not companies' 1000)
        (D(2015, 9, 1), C2),  # pit 1311
        (D(2015, 3, 2), "0000000003"),  # no history → companies.sic hindsight
        (D(2015, 3, 2), "0000000004"),  # companies 0000 → null
        (D(2015, 3, 2), None),  # no CIK → null
    ])  # fmt: skip
    out = sic_asof(HIST, COMP, k)
    assert out["sic"].to_list() == [2834, 2834, 3841, 2834, 1311, 1311, 6022, None, None]
    assert out["basis"].to_list() == [
        "pit", "pit", "pit", "hindsight", "hindsight", "pit", "hindsight", None, None,
    ]  # fmt: skip


def test_sic_asof_without_fsds_is_all_hindsight() -> None:
    empty = pl.DataFrame(schema=HISTORY_SCHEMA)
    out = sic_asof(empty, COMP, keys([(D(2015, 3, 2), C1), (D(2016, 1, 4), "0000000003")]))
    assert out["sic"].to_list() == [9999, 6022]
    assert out["basis"].to_list() == ["hindsight", "hindsight"]


def test_truncation_invariance_on_pit_rows() -> None:
    k = keys([(d, c) for d in SESS[::7] for c in (C1, C2)])
    full = sic_asof(HIST, COMP, k)
    for t in SESS[::11]:
        trunc = sic_asof(HIST.filter(pl.col("available_session") <= t), COMP, k)
        upto = k["session"] <= t
        pit = full["basis"] == "pit"
        sel = upto & pit
        assert trunc.filter(sel).equals(full.filter(sel))
        # every row not pit in the full run is flagged hindsight or null, never pit
        assert set(full.filter(upto & ~pit)["basis"].to_list()) <= {"hindsight", None}


# --------------------------------------------------------------------------- driver


def test_build_sic_history_driver_idempotent(sec_settings: Settings) -> None:
    paths = DataPaths.from_settings(sec_settings)
    cal = pl.DataFrame([(d, "f", 1, "h", 1) for d in SESS], schema=CALENDAR_SCHEMA, orient="row")
    paths.calendar.parent.mkdir(parents=True, exist_ok=True)
    paths.calendar.write_bytes(parquet_bytes(cal))
    client, tr = make_client(sec_settings)
    tr.add(fsds_url("2015q1"), 200, fsds_zip(sub_txt([
        ("0000000001-15-000001", 1, "2834", "2015-03-02 10:00:00.0"),
        ("0000000002-15-000001", 2, "0000", "2015-03-02 10:00:00.0"),
    ])))  # fmt: skip
    tr.add(fsds_url("2015q2"), 200, fsds_zip(sub_txt([
        ("0000000001-15-000002", 1, "3841", "2015-05-04 10:00:00.0"),
    ])))  # fmt: skip
    sync_fsds(sec_settings, ["2015q1", "2015q2"], client=client, free_bytes=lambda p: 99 * GIB)
    rep = build_sic_history(sec_settings)
    assert rep["n_quarters"] == 2 and rep["rows"] == 2
    assert rep["dropped_sic_null_or_0000"] == 1 and rep["ciks_with_sic_change"] == 1
    h = pl.read_parquet(history_path(paths))
    assert h["available_session"].to_list() == [D(2015, 3, 2), D(2015, 5, 4)]
    assert "edgar/sic_history.parquet" in read_manifest(paths)["files"]
    before = history_path(paths).read_bytes()
    build_sic_history(sec_settings)
    assert history_path(paths).read_bytes() == before
