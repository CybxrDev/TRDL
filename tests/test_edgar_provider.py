"""EdgarEventProvider (T-PROV-1): equality with InMemoryEventProvider, args, numeric
values, truncation and key-order invariance, null vs 0, lazy reads. Synthetic data only."""

from __future__ import annotations

import datetime as dt
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import polars as pl
import pytest

from trdl.dsl.indicators import events as E
from trdl.edgar import filing_events as FE
from trdl.edgar import insider_events as IE
from trdl.edgar.provider import EdgarEventProvider

D = dt.date
CAL = [D(2023, 12, 1) + dt.timedelta(days=i) for i in range(120)]
CAL = [d for d in CAL if d.weekday() < 5]  # spans 2023 -> 2024 (two year files)
SIDS = ["A", "B", "C", "U"]  # U: no CIK mapping


def _filing_events(rng: random.Random, n: int) -> pl.DataFrame:
    rows = []
    for i in range(n):
        form = rng.choice(["8-K", "8-K/A", "10-Q", "SCHEDULE 13G/A", "SC 13G"])
        base = FE.form_base_expr  # noqa: F841 (documentation: same mapping as filing-events)
        rows.append({
            "accession": f"f{i}", "sid": rng.choice(SIDS[:3]), "cik": "0000000001",
            "form": form, "form_base": E.form_base(form), "amended": form.endswith("/A"),
            "items": rng.choice([["2.02"], ["2.02", "9.01"], ["5.02"], []]),
            "filing_date": None, "acceptance_et": None, "ts_basis": "submissions",
            "ts_verified": True,
            # some before the first calendar session (warm-up) and some on weekends
            "available_session": CAL[0] + dt.timedelta(days=rng.randint(-10, 170)),
            "map_basis": "security_attrs", "share_class_count": 1, "src_file": "x",
            "src_sha256": "y",
        })  # fmt: skip
    df = pl.DataFrame(rows)
    return df.select([pl.col(c).cast(t) for c, t in FE.EVENTS_SCHEMA.items()])


def _insider_events(rng: random.Random, n: int) -> pl.DataFrame:
    rows = []
    for i in range(n):
        off = rng.choice([[], ["officer"], ["director"], ["officer", "director"]])
        rows.append({
            "accession": f"i{i}", "sid": rng.choice(SIDS), "side": rng.choice(["buy", "sell"]),
            "issuer_cik": "0000000001", "document_type": "4",
            "value": rng.choice([None, 5_000.0, 50_000.25, 120_000.0, 1e6 / 3]),
            "shares": 1.0, "n_lines": 1, "n_value_null": 0,
            "n_owners": 1, "owner_ciks": rng.sample(["o1", "o2", "o3", "o4"], rng.randint(1, 2)),
            "roles": off, "any_officer": "officer" in off, "any_director": "director" in off,
            "is_ten_pct": False, "ceo_cfo": rng.random() < 0.3,
            "planned": rng.choice([None, True, False]), "filing_date": None,
            "acceptance_et": None, "ts_basis": "submissions", "ts_verified": True,
            "available_session": CAL[0] + dt.timedelta(days=rng.randint(-5, 170)),
            "map_basis": "security_attrs", "share_class_count": 1, "src_file": "x",
        })  # fmt: skip
    df = pl.DataFrame(rows)
    return df.select([pl.col(c).cast(t) for c, t in IE.EVENTS_SCHEMA.items()])


def _cik_sid() -> pl.DataFrame:
    return pl.DataFrame(
        [("0000000001", "A", None, None, "CS"), ("0000000001", "B", CAL[0], CAL[40], "CS"),
         ("0000000001", "C", CAL[10], None, "ADRC"), ("0000000009", "U", None, None, "ETF")],
        schema={"cik": pl.String, "sid": pl.String, "start": pl.Date, "end": pl.Date,
                "type": pl.String},
        orient="row",
    ).with_columns(pl.lit("security_attrs").alias("basis"),
                   pl.lit(1, pl.Int32).alias("share_class_count"))  # fmt: skip


def _write(root: Path, fe: pl.DataFrame, ie: pl.DataFrame) -> None:
    for name, df in (("filing_events", fe), ("insider_events", ie)):
        for (y,), part in df.group_by(pl.col("available_session").dt.year()):
            p = root / name / f"year={y}" / "data.parquet"
            p.parent.mkdir(parents=True, exist_ok=True)
            part.sort("available_session").write_parquet(p)
    _cik_sid().write_parquet(root / "cik_sid.parquet")


def _inmemory(fe: pl.DataFrame, ie: pl.DataFrame, cal=CAL) -> E.InMemoryEventProvider:
    f = fe.select(_c("sid"), pl.lit("filed").alias("kind"), "available_session", "form",
                  "form_base", "amended", "items")  # fmt: skip
    i = ie.select(
        "sid", ("insider_" + pl.col("side")).alias("kind"), "available_session", "value",
        pl.col("owner_ciks").alias("owners"), "any_officer", "any_director", "ceo_cfo", "planned",
    )  # fmt: skip
    ev = pl.concat([f, i], how="diagonal")
    mapped = (
        _cik_sid().filter(pl.col("type").is_in(["CS", "ADRC", "OS"])).select("sid", "start", "end")
    )
    return E.InMemoryEventProvider(ev, cal, mapped=mapped)


def _c(name: str) -> pl.Expr:
    return pl.col(name)


def _keys(pairs) -> pl.DataFrame:
    return pl.DataFrame({"sid": [s for s, _ in pairs], "session": [CAL[i] for _, i in pairs]},
                        schema={"sid": pl.String, "session": pl.Date})  # fmt: skip


QUERIES = [
    ("filed", {"form": "8-K", "within": 1}),
    ("filed", {"form": "8-K", "within": 5, "items": ["2.02"]}),
    ("filed", {"form": "8-K", "within": 5, "amended": True}),
    ("filed", {"form": "SC 13G", "within": 20}),
    ("filed", {"form": "10-Q", "within": 63}),
    ("insider_buy", {"within": 10}),
    ("insider_buy", {"within": 10, "min_value": 100_000}),
    ("insider_buy", {"within": 15, "role": "officer_or_director", "min_insiders": 2}),
    ("insider_buy", {"within": 15, "min_insiders": 2, "min_value": 150_000}),
    ("insider_sell", {"within": 5, "exclude_planned": True, "role": "ceo_cfo"}),
    ("insider_sell", {"within": 30, "role": "director", "min_insiders": 3}),
]
VQUERIES = [
    ("insider_value", {"side": "buy", "within": 10}),
    ("insider_value", {"side": "sell", "within": 40, "role": "officer"}),
    ("insider_count", {"side": "buy", "within": 20}),
    ("insider_count", {"side": "sell", "within": 3, "role": "officer_or_director"}),
    ("days_since_filed", {"form": "8-K"}),
    ("days_since_filed", {"form": "8-K", "items": ["2.02"], "max": 10}),
]


@pytest.fixture()
def data(tmp_path: Path):
    rng = random.Random(7)
    fe, ie = _filing_events(rng, 300), _insider_events(rng, 400)
    _write(tmp_path, fe, ie)
    return tmp_path, fe, ie


def test_t_prov_1_equal_to_inmemory_and_key_order(data) -> None:
    root, fe, ie = data
    edgar = EdgarEventProvider(root, CAL)
    mem = _inmemory(fe, ie)
    pairs = [(s, i) for s in SIDS + ["Z"] for i in range(len(CAL))]
    keys = _keys(pairs)
    shuffled = keys.sample(fraction=1.0, shuffle=True, seed=3)
    for kind, args in QUERIES:
        a = edgar.flags(kind, args, keys)
        assert a.equals(mem.flags(kind, args, keys)), (kind, args)
        assert a.dtype == pl.Boolean and a.null_count() == 0
        assert 0 < a.sum() < a.len() or kind == "insider_sell", (kind, args, a.sum())
        # key-order invariance
        back = shuffled.with_columns(edgar.flags(kind, args, shuffled).alias("f"))
        assert keys.join(back, on=["sid", "session"], how="left")["f"].equals(a.alias("f"))
    for kind, args in VQUERIES:
        v = edgar.values(kind, args, keys)
        assert v.dtype == pl.Float64
        assert v.equals(mem.values(kind, args, keys), check_names=False), (kind, args)
        back = shuffled.with_columns(edgar.values(kind, args, shuffled).alias("v"))
        assert keys.join(back, on=["sid", "session"], how="left")["v"].equals(v.alias("v"))


def test_truncation_invariance(data) -> None:
    """Values at t never change when events available after t are removed (data and calendar)."""
    root, fe, ie = data
    full = EdgarEventProvider(root, CAL)
    keys = _keys([(s, i) for s in SIDS for i in range(len(CAL))])
    for c in (0, 7, 20, 41, len(CAL) - 2):
        t = CAL[c]
        sub = root.parent / f"trunc{c}"
        _write(sub, fe.filter(pl.col("available_session") <= t),
               ie.filter(pl.col("available_session") <= t))  # fmt: skip
        trunc = EdgarEventProvider(sub, CAL[: c + 1])
        k = keys.filter(pl.col("session") <= t)
        for kind, args in QUERIES:
            assert full.flags(kind, args, k).equals(trunc.flags(kind, args, k)), (c, kind, args)
        for kind, args in VQUERIES:
            assert full.values(kind, args, k).equals(trunc.values(kind, args, k)), (c, kind)


def test_window_semantics_and_null_vs_zero(tmp_path: Path) -> None:
    base = {"issuer_cik": "0000000001", "document_type": "4", "shares": 1.0, "n_lines": 1,
            "n_value_null": 0, "n_owners": 1, "roles": ["officer"], "any_officer": True,
            "any_director": False, "is_ten_pct": False, "ceo_cfo": False, "planned": None,
            "ts_basis": "submissions", "ts_verified": True, "map_basis": "security_attrs",
            "share_class_count": 1, "src_file": "x"}  # fmt: skip
    rows = [
        {**base, "accession": "1", "sid": "A", "side": "buy", "value": 60_000.0,
         "owner_ciks": ["o1"], "available_session": CAL[5]},
        {**base, "accession": "2", "sid": "A", "side": "buy", "value": 50_000.0,
         "owner_ciks": ["o2"], "available_session": CAL[7]},
        {**base, "accession": "3", "sid": "A", "side": "buy", "value": None,
         "owner_ciks": ["o1"], "available_session": CAL[8]},
        # before the first calendar session: before every window
        {**base, "accession": "0", "sid": "A", "side": "buy", "value": 1e9,
         "owner_ciks": ["o9"], "available_session": CAL[0] - dt.timedelta(days=3)},
        # a later event (another sid) so the table's coverage (data_end, D-069 M-3) spans
        # every key below
        {**base, "accession": "9", "sid": "C", "side": "sell", "value": 1.0,
         "owner_ciks": ["o7"], "available_session": CAL[60]},
    ]  # fmt: skip
    ie = pl.DataFrame(rows)
    ie = ie.select([pl.col(c).cast(t) if c in ie.columns else pl.lit(None, t).alias(c)
                    for c, t in IE.EVENTS_SCHEMA.items()])  # fmt: skip
    fe = _filing_events(random.Random(1), 1)
    _write(tmp_path, fe, ie)
    p = EdgarEventProvider(tmp_path, CAL)
    k = _keys([("A", i) for i in range(12)] + [("U", 6), ("B", 45)])
    val = p.values("insider_value", {"side": "buy", "within": 3}, k).to_list()
    assert val[:12] == [0, 0, 0, 0, 0, 60_000, 60_000, 110_000, 50_000, 50_000, 0, 0]
    # unmapped sid (U, ETF type) and B after its mapping ended -> null, not 0
    assert val[12:] == [None, None]
    cnt = p.values("insider_count", {"side": "buy", "within": 3}, k).to_list()
    assert cnt[:12] == [0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 1, 0]
    two = p.flags("insider_buy", {"within": 3, "min_insiders": 2, "min_value": 100_000}, k)
    assert [i for i, f in enumerate(two.to_list()) if f] == [7]
    one = p.flags("insider_buy", {"within": 1, "min_value": 55_000}, k)
    assert [i for i, f in enumerate(one.to_list()) if f] == [5]
    # null-value event still counts at min_value 0 (it is a buy), not when min_value > 0
    assert p.flags("insider_buy", {"within": 1}, k).to_list()[8] is True
    assert p.flags("insider_buy", {"within": 1, "min_value": 1}, k).to_list()[8] is False
    ds = p.values("days_since_filed", {"form": "8-K", "max": 5}, _keys([("Z", 3)]))
    assert ds.to_list() == [None]


def test_missing_tables_raise_unavailable(tmp_path: Path) -> None:
    p = EdgarEventProvider(tmp_path, CAL)
    assert not p.available
    with pytest.raises(E.EventDataUnavailable, match="edgar ingest"):
        p.flags("filed", {"form": "8-K", "within": 2}, _keys([("A", 3)]))


def test_bad_args(data) -> None:
    root, _, _ = data
    p = EdgarEventProvider(root, CAL)
    k = _keys([("A", 3)])
    with pytest.raises(ValueError, match="side"):
        p.values("insider_value", {"side": "both", "within": 2}, k)
    with pytest.raises(ValueError, match="role"):
        p.flags("insider_buy", {"within": 2, "role": "ceo"}, k)
    with pytest.raises(ValueError, match="unknown argument"):
        p.flags("filed", {"form": "8-K", "within": 2, "role": "any"}, k)
    with pytest.raises(ValueError, match="unknown event value kind"):
        p.values("filed", {"form": "8-K", "within": 2}, k)


def test_lazy_scan_memory_1m_events(tmp_path: Path) -> None:
    """1M-event insider table written here; a fresh process answering one year of keys for
    200 sids must stay < 500 MB peak RSS (the provider never loads the whole table)."""
    import numpy as np

    cal = pl.date_range(D(2017, 1, 2), D(2026, 12, 31), "1d", eager=True)
    cal = cal.filter(cal.dt.weekday() <= 5)
    rng = np.random.default_rng(0)
    n = 1_000_000
    sids = np.array([f"S{i:05d}" for i in range(5000)])
    df = pl.DataFrame({
        "accession": [f"a{i}" for i in range(n)],
        "sid": sids[rng.integers(0, 5000, n)],
        "side": np.where(rng.random(n) < 0.3, "buy", "sell"),
        "value": rng.random(n) * 1e6,
        "available_session": cal.gather(rng.integers(0, cal.len(), n)),
    }).with_columns(
        pl.concat_list(pl.col("sid")).alias("owner_ciks"), pl.lit(True).alias("any_officer"),
        pl.lit(False).alias("any_director"), pl.lit(False).alias("ceo_cfo"),
    )  # fmt: skip
    df = df.select([pl.col(c).cast(t) if c in df.columns else pl.lit(None, t).alias(c)
                    for c, t in IE.EVENTS_SCHEMA.items()])  # fmt: skip
    for (y,), part in df.group_by(pl.col("available_session").dt.year()):
        p = tmp_path / "insider_events" / f"year={y}" / "data.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        part.sort("available_session").write_parquet(p, row_group_size=50_000)
    (tmp_path / "filing_events" / "year=2020").mkdir(parents=True)
    pl.DataFrame({"session": cal}).write_parquet(tmp_path / "cal.parquet")
    del df
    script = textwrap.dedent(
        f"""
        import resource, sys
        import polars as pl
        from trdl.edgar.provider import EdgarEventProvider
        root = __import__("pathlib").Path({str(tmp_path)!r})
        cal = pl.read_parquet(root / "cal.parquet")["session"]
        prov = EdgarEventProvider(root, cal)
        days = cal.filter(cal.dt.year() == 2021)
        sids = [f"S{{i:05d}}" for i in range(200)]
        keys = pl.DataFrame({{"sid": [s for s in sids for _ in range(days.len())],
                              "session": pl.concat([days] * 200)}})
        f = prov.flags("insider_buy", {{"within": 20, "min_insiders": 2}}, keys)
        v = prov.flags("insider_sell", {{"within": 20}}, keys)
        assert f.len() == keys.height and v.sum() > 0
        if sys.platform == "linux":  # ru_maxrss would include the parent process there
            status = open("/proc/self/status").read()
            peak = int(status.split("VmHWM:")[1].split()[0]) * 1024
        else:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(peak / 1e6)
        """
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert float(out.stdout.strip()) < 500, out.stdout
