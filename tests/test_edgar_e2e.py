"""T-E2E-M4 and T-LA-EVT end to end (M4 spec §8–§11). Synthetic data only, no
network: a SynthMarket raw root -> `trdl build all`; a synthetic `submissions.zip`, insider data
set zip and verified-acceptance table -> `trdl edgar ingest` -> `trdl rule check` (no W104) ->
`trdl rule backtest` with `filed(...)` and `insider_buy(...)`; trades hand-checked below and via
`trdl edgar show`.

Market: three CS tickers flat at 50 (volume 1M), CIKs 1 (EVT), 2 (INS), 3 (DLS). Rule: enter
on an earnings 8-K (item 2.02) available today, or on >= 2 officers/directors buying >= $100k in
total within 3 sessions; exit after 3 sessions held. Costs off.

Hand-derived trades (sN = session index N, signal at sN's close, fill at sN+1's open):
1. EVT 8-K accepted s50 15:44 ET (verified) < 15:45 cutoff -> available s50 -> entry s51.
   At 15:46 ET -> available s51 -> entry s52 (T-LA-EVT: exactly one session later).
2. INS two Form 4 purchases (60k each, two officers) accepted s60 10:00 ET -> entry s61.
3. DLS 8-K 2.02 s66 10:00 -> entry s67; last bar s68, delisted the next calendar day. Its CIK
   filed DEFM14A (s20) and an 8-K item 2.01 (s68): R2 `stock_merger` -> exit reason
   `delist_stock_merger`, haircut 0 (D-019d).
4. EVT 8-K 2.02 accepted after the backtest end (s88) -> never traded.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from synth import SynthMarket, TickerRef
from test_edgar_insider import make_zip, nd, owner, sub
from test_edgar_submissions import main_doc, row

from trdl.cli import main
from trdl.config import Settings
from trdl.data.ingest import parquet_bytes
from trdl.data.paths import DataPaths
from trdl.edgar.cli import PlanItem, plan_sync, print_plan
from trdl.edgar.quality import edgar_section, render_edgar
from trdl.edgar.submissions import ZIP_RELPATH

D = dt.date
NY = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "rules" / "examples"
CIK = {"EVT": "0000000001", "INS": "0000000002", "DLS": "0000000003"}
RULE = (
    "name: e2e_events\nuniverse: price > 5\n"
    'entry: filed("8-K", within=1d, items=["2.02"]) or insider_buy(within=3d, '
    'min_value=100000, role="officer_or_director", min_insiders=2)\n'
    "exit: held >= 3d\nsize: 10% of equity\n"
)


def _market() -> SynthMarket:
    m = SynthMarket(D(2020, 1, 2), D(2020, 6, 30))
    s = m.sessions
    for k, t in enumerate(("EVT", "INS"), start=1):
        m.add_ticker(t, [50.0] * len(s))  # trade to the data end: not delisted
        m.ref(s[0], TickerRef(t, f"BBGM4E{k:06d}", CIK[t]))
    m.add_ticker("DLS", [50.0] * 69)
    m.ref(s[0], TickerRef("DLS", "BBGM4E000003", CIK["DLS"]))
    gone = s[68] + dt.timedelta(days=1)
    m.ref(
        None,
        TickerRef(
            "DLS",
            "BBGM4E000003",
            CIK["DLS"],
            active=False,
            delisted_utc=f"{gone.isoformat()}T00:00:00Z",
        ),
    )
    return m


def _utc(day: dt.date, hh: int, mm: int) -> str:
    t = dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=NY).astimezone(dt.UTC)
    return t.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _filings(s: list[dt.date], evt_mm: int) -> dict[str, list[dict]]:
    return {
        "EVT": [
            row(
                "0000000001-20-000001",
                "8-K",
                s[50].isoformat(),
                _utc(s[50], 15, evt_mm),
                "2.02,9.01",
            ),
            row("0000000001-20-000002", "8-K", s[88].isoformat(), _utc(s[88], 10, 0), "2.02"),
        ],
        "INS": [
            row("0000000011-20-000001", "4", s[60].isoformat(), _utc(s[60], 10, 0)),
            row("0000000012-20-000001", "4", s[60].isoformat(), _utc(s[60], 10, 0)),
        ],
        "DLS": [
            row("0000000003-20-000001", "DEFM14A", s[20].isoformat(), _utc(s[20], 9, 0)),
            row("0000000003-20-000002", "8-K", s[66].isoformat(), _utc(s[66], 10, 0), "2.02"),
            row("0000000003-20-000003", "8-K", s[68].isoformat(), _utc(s[68], 17, 0), "2.01,3.01"),
        ],
    }


def _write_edgar_sources(settings: Settings, s: list[dt.date], evt_mm: int) -> None:
    paths = DataPaths.from_settings(settings)
    docs = _filings(s, evt_mm)
    zp = paths.sec_raw / ZIP_RELPATH
    zp.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp, "w") as zf:
        for t, rows in docs.items():
            # SEC registrant name = the vendor's security name (the delisting classifier follow-up
            # CIK check
            # drops a CIK whose SEC names do not match the sid's name)
            doc = main_doc(CIK[t], rows, name=f"{t} Synthetic Inc")
            zf.writestr(f"CIK{CIK[t]}.json", json.dumps(doc))
    # Output stand-in: every accession verified (no +5 h delay, D-056)
    ver = [
        {
            "accession": r["accessionNumber"],
            "source": "mirror",
            "acceptance_utc": dt.datetime.fromisoformat(r["acceptanceDateTime"]),
        }
        for rows in docs.values()
        for r in rows
    ]
    vp = paths.edgar / "acceptance_verified.parquet"
    vp.parent.mkdir(parents=True, exist_ok=True)
    vp.write_bytes(
        parquet_bytes(pl.DataFrame(ver).cast({"acceptance_utc": pl.Datetime("us", "UTC")}))
    )
    q = f"{s[60].year}q{(s[60].month - 1) // 3 + 1}"
    fd = s[60].strftime("%d-%b-%Y").upper()
    a1, a2 = "0000000011-20-000001", "0000000012-20-000001"
    make_zip(
        settings.raw_root / "mirror/edgar/insider-data-sets" / f"{q}_form345.zip",
        [sub(a1, fd, issuer=CIK["INS"]), sub(a2, fd, issuer=CIK["INS"])],
        [owner(a1, "0000000011", "Officer", "CFO"), owner(a2, "0000000012", "Director,Officer")],
        [
            nd(a1, "1", "P", "A", "1200", "50", date=fd),
            nd(a2, "2", "P", "A", "1200", "50", date=fd),
        ],
    )


def _run(capsys: pytest.CaptureFixture, *argv: str) -> tuple[int, str, str]:
    capsys.readouterr()
    rc = main(list(argv))
    out, err = capsys.readouterr()
    return rc, out, err


def _trades(out: str) -> list[dict[str, str]]:
    run_dir = next(
        line.split(":", 1)[1].strip() for line in out.splitlines() if line.startswith("run_dir:")
    )
    return list(csv.DictReader(io.StringIO((Path(run_dir) / "trades.csv").read_text())))


INGEST = ["edgar", "ingest", "--what", "filings,cik-sid,filing-events,insider,delist"]


@pytest.fixture
def e2e(settings: Settings, raw_root: Path, monkeypatch: pytest.MonkeyPatch) -> SynthMarket:
    m = _market()
    m.write_raw_root(raw_root)
    m.write_api_source(settings.data_dir / "raw_api")
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    assert main(["build", "all"]) == 0
    _write_edgar_sources(settings, m.sessions, evt_mm=44)
    assert main(INGEST) == 0
    return m


def test_t_e2e_m4_ingest_check_backtest_show(
    e2e: SynthMarket, settings: Settings, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    s = e2e.sessions
    # ingest is idempotent: same files, same manifest
    paths = DataPaths.from_settings(settings)
    before = paths.manifest.read_bytes()
    assert main(INGEST) == 0
    assert paths.manifest.read_bytes() == before

    for name in ("pead_8k.trdl", "insider_cluster.trdl", "event_8k_stub.trdl"):
        rc, _, err = _run(capsys, "rule", "check", str(EXAMPLES / name))
        assert rc == 0 and "W104" not in err, err

    rule = tmp_path / "e2e_events.trdl"
    rule.write_text(RULE)
    span = ["--start", s[45].isoformat(), "--end", s[85].isoformat(), "--no-costs"]
    rc, out, err = _run(capsys, "rule", "backtest", str(rule), *span)
    assert rc == 0, err
    got = [
        (
            t["ticker_entry"],
            t["signal_session"],
            t["entry_session"],
            t["exit_reason"],
            t["delist_class"],
        )
        for t in _trades(out)
    ]
    first = {}
    for g in got:
        first.setdefault(g[0], g)
    assert first["EVT"][1:3] == (s[50].isoformat(), s[51].isoformat())
    assert first["INS"][1:3] == (s[60].isoformat(), s[61].isoformat())
    assert first["DLS"][1:] == (
        s[66].isoformat(),
        s[67].isoformat(),
        "delist_stock_merger",
        "stock_merger",
    )
    # the event accepted after the backtest end never trades
    assert all(g[1] <= s[85].isoformat() for g in got)
    assert {g[0] for g in got} == {"EVT", "INS", "DLS"}

    # hand-check via `edgar show`: acceptance, available session and source file
    rc, out, _ = _run(capsys, "edgar", "show", "EVT", "--date", s[85].isoformat())
    assert rc == 0
    assert "0000000001-20-000001" in out and s[50].isoformat() in out and "15:44:00" in out
    assert "submissions.zip!CIK0000000001.json" in out
    rc, out, _ = _run(capsys, "edgar", "show", CIK["INS"], "--date", s[85].isoformat())
    assert rc == 0 and "buy" in out and "insider_tx/" in out
    rc, out, _ = _run(capsys, "edgar", "status")
    assert rc == 0 and "delist_classes" in out and "events available to rules: yes" in out

    # quality section
    c, frames = edgar_section(paths)
    assert c is not None and c["delist"]["by_class"] == {"stock_merger": 1}
    assert c["delist"]["trades"]["delist_stale_exits"] >= 1
    md = render_edgar(c)
    assert "## 10. EDGAR" in md and "Delisted event-type sids: 1" in md
    assert frames["edgar_ts_basis_by_year"].height == 1


def test_t_la_evt_end_to_end_cutoff_moves_signal_and_fill_one_session(
    e2e: SynthMarket, settings: Settings, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    s = e2e.sessions
    rule = tmp_path / "e2e_events.trdl"
    rule.write_text(RULE)
    span = ["--start", s[45].isoformat(), "--end", s[85].isoformat(), "--no-costs"]

    def evt_first() -> tuple[str, str]:
        rc, out, err = _run(capsys, "rule", "backtest", str(rule), *span)
        assert rc == 0, err
        t = next(t for t in _trades(out) if t["ticker_entry"] == "EVT")
        return t["signal_session"], t["entry_session"]

    assert evt_first() == (s[50].isoformat(), s[51].isoformat())
    _write_edgar_sources(settings, s, evt_mm=46)  # 15:46 ET: after the 15:45 cutoff
    assert main(["edgar", "ingest", "--what", "filings,filing-events"]) == 0
    assert evt_first() == (s[51].isoformat(), s[52].isoformat())


def test_ingest_xbrl_without_source_and_bad_what(capsys: pytest.CaptureFixture) -> None:
    assert main(["edgar", "ingest", "--what", "xbrl"]) == 3  # no companyfacts.zip / tables
    assert main(["edgar", "ingest", "--what", "nope"]) == 2


class _FakeClient:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.heads: list[str] = []
        self.gets: list[str] = []
        self.requests_sent = 0

    def head(self, url: str) -> tuple[int, dict[str, str]]:
        self.heads.append(url)
        return 200, {"Content-Length": "1586522646"}

    def get(self, url: str, *, refresh: bool = False):  # noqa: ANN201
        self.gets.append(url)
        raise AssertionError("dry run must not GET")

    def local_path(self, url: str) -> Path:
        return self.root / url.split("://", 1)[1]

    def slice_path(self, url: str, as_of: dt.date) -> Path:
        p = self.local_path(url)
        return p.parent / f"as_of_{as_of}" / p.name


def test_sync_dry_run_prints_plan_sizes_and_free_disk_without_fetching(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    fake = _FakeClient(tmp_path / "sec")
    # one cached master.gz (with sidecar) out of the 2015Q1.. list
    p = fake.local_path("https://www.sec.gov/Archives/edgar/full-index/2015/QTR1/master.gz")
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    p.with_name("master.gz.sha256").write_text("h  master.gz\n")
    today = D(2016, 2, 1)
    plan = plan_sync(settings, fake, ("submissions", "full-index", "headers"), False, today)
    assert fake.heads == ["https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"]
    fi = [x for x in plan if x.what == "full-index"]
    assert len(fi) == 5 and sum(x.cached for x in fi) == 1
    assert isinstance(plan[0], PlanItem) and plan[0].size == 1_586_522_646
    total = print_plan(plan, free=100 * 1024**3, min_free_gib=20)
    out = capsys.readouterr().out
    assert "free disk: 100.0 GiB" in out and "planned download" in out
    assert total == 1_586_522_646 + 4 * 3_400_000

    monkeypatch.setenv("TRDL_DATA_DIR", str(settings.data_dir))
    monkeypatch.setenv("TRDL_RAW_ROOT", str(settings.raw_root))
    monkeypatch.setattr("trdl.edgar.client.SecClient", lambda _s: fake)
    rc = main(["edgar", "sync", "--what", "submissions,companyfacts", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0 and "dry run: nothing fetched" in out and "companyfacts.zip" in out
    assert fake.gets == [] and fake.heads[-1].endswith("/xbrl/companyfacts.zip")
