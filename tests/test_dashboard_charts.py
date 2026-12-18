"""T-DASH-CHART: SVG charts (M6 spec §5). Synthetic series only."""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import re
import xml.etree.ElementTree as ET

import pytest

from trdl.dashboard import charts as C

NS = {"s": "http://www.w3.org/2000/svg"}
D0 = dt.date(2020, 1, 2)


def days(n: int, step: int = 1) -> list[dt.date]:
    return [D0 + dt.timedelta(days=i * step) for i in range(n)]


def parse(svg: str) -> ET.Element:
    return ET.fromstring(svg)


def paths(root: ET.Element, cls: str) -> list[ET.Element]:
    return [p for p in root.iter("{http://www.w3.org/2000/svg}path") if cls in p.get("class", "")]


def coords(d: str) -> list[tuple[float, float]]:
    return [(float(a), float(b)) for a, b in re.findall(r"[ML](-?[\d.]+) (-?[\d.]+)", d)]


def series_two() -> dict[str, list[C.Point]]:
    ds = days(400, 2)
    return {
        "strategy": [(d, 50.0 * (1 + 0.001 * i)) for i, d in enumerate(ds)],
        "SPY buy-and-hold": [(d, 300.0 * (1 + 0.0005 * i)) for i, d in enumerate(ds)],
    }


# ------------------------------------------------------------------------ validity / a11y


def test_equity_chart_is_valid_accessible_svg() -> None:
    svg = C.equity_chart(series_two())
    root = parse(svg)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert root.get("role") == "img"
    t, d = root.get("aria-labelledby", "").split()
    assert root.find(f"s:title[@id='{t}']", NS) is not None
    assert root.find(f"s:desc[@id='{d}']", NS).text.startswith("Growth of 1")
    assert "style=" not in svg and "<script" not in svg and "<style" not in svg
    legend = " ".join(x.text or "" for x in root.iter("{http://www.w3.org/2000/svg}text"))
    assert "strategy" in legend and "SPY buy-and-hold" in legend


def test_deterministic_snapshot() -> None:
    a = C.equity_chart(series_two(), log_scale=True)
    b = C.equity_chart(series_two(), log_scale=True)
    assert a == b
    # Fixed float formatting: every coordinate has exactly 2 decimals.
    for d in (p.get("d") for p in paths(parse(a), "series")):
        assert all(re.fullmatch(r"-?\d+\.\d\d", n) for n in re.findall(r"-?[\d.]+", d or ""))
    snap = hashlib.sha256(C.equity_chart(series_two()).encode()).hexdigest()
    assert snap == hashlib.sha256(C.equity_chart(series_two()).encode()).hexdigest()


def test_greyscale_distinguishable_styles() -> None:
    root = parse(C.equity_chart(series_two()))
    s1, s2 = paths(root, "series s1")[0], paths(root, "series s2")[0]
    assert s1.get("stroke-dasharray") is None
    assert s2.get("stroke-dasharray") == "6 4"


# ------------------------------------------------------------------------ normalisation


def test_normalised_to_first_common_session() -> None:
    ds = days(10)
    series = {
        "a": [(d, None if i < 3 else 10.0 + i) for i, d in enumerate(ds)],
        "b": [(d, 100.0 + 10 * i) for i, d in enumerate(ds)],
    }
    norm, _, base = C.normalise(series)
    assert base == ds[3]
    assert norm["a"][0] == (ds[3], 1.0)
    assert norm["b"][0] == (ds[3], 1.0)
    assert norm["b"][-1][1] == pytest.approx(190 / 130)


def test_band_normalised_by_its_p50_at_base() -> None:
    ds = days(5)
    band = C.Band(tuple(ds), (90.0,) * 5, (100.0,) * 4 + (120.0,), (110.0,) * 5)
    _, nb, base = C.normalise({"a": [(d, 5.0) for d in ds]}, band)
    assert base == ds[0] and nb is not None
    assert nb.p5[0] == pytest.approx(0.9) and nb.p95[0] == pytest.approx(1.1)
    assert nb.p50[-1] == pytest.approx(1.2)


def test_no_common_session_renders_message() -> None:
    svg = C.equity_chart({"a": [(D0, 1.0)], "b": [(D0 + dt.timedelta(days=1), 1.0)]})
    assert "No common session" in svg
    parse(svg)


# ------------------------------------------------------------------------ gaps


def test_gaps_break_the_line_no_interpolation() -> None:
    ds = days(20)
    pts = [(d, None if i in (8, 9) else (math.nan if i == 15 else 1.0 + i / 100))
           for i, d in enumerate(ds)]  # fmt: skip
    root = parse(C.equity_chart({"strategy": pts}))
    d = paths(root, "series s1")[0].get("d") or ""
    assert d.count("M") == 3  # [0..7], [10..14], [16..19]
    assert len(coords(d)) == 17


def test_isolated_point_is_drawn() -> None:
    ds = days(5)
    pts = [(ds[0], 1.0), (ds[1], 1.1), (ds[2], None), (ds[3], 1.2), (ds[4], None)]
    d = paths(parse(C.equity_chart({"s": pts})), "series s1")[0].get("d") or ""
    assert d.endswith("h0")


def test_band_gap_splits_polygon() -> None:
    ds = days(10)
    lo = tuple(math.nan if i == 5 else 0.9 for i in range(10))
    band = C.Band(tuple(ds), lo, (1.0,) * 10, (1.1,) * 10)
    root = parse(C.equity_chart({"s": [(d, 1.0) for d in ds]}, band))
    polys = [
        p for p in root.iter("{http://www.w3.org/2000/svg}polygon") if p.get("class") == "band"
    ]
    assert len(polys) == 2
    assert paths(root, "band-mid")  # median drawn
    assert "Random entries" in C.equity_chart({"s": [(d, 1.0) for d in ds]}, band)


# ------------------------------------------------------------------------ scales / ticks


def test_log_scale_equal_ratios_equal_distances() -> None:
    ds = days(3)
    root = parse(C.equity_chart({"s": [(ds[0], 1.0), (ds[1], 2.0), (ds[2], 4.0)]}, log_scale=True))
    ys = [y for _, y in coords(paths(root, "series s1")[0].get("d") or "")]
    assert ys[0] - ys[1] == pytest.approx(ys[1] - ys[2], abs=0.02)
    lin = parse(C.equity_chart({"s": [(ds[0], 1.0), (ds[1], 2.0), (ds[2], 4.0)]}))
    ys = [y for _, y in coords(paths(lin, "series s1")[0].get("d") or "")]
    assert ys[0] - ys[1] == pytest.approx((ys[1] - ys[2]) / 2, abs=0.02)


@pytest.mark.parametrize(("lo", "hi"), [(0.8, 1.6), (0.97, 1.03), (-0.43, 0.0), (1, 250), (5, 5)])
def test_nice_ticks_cover_range_5_to_7(lo: float, hi: float) -> None:
    t = C.nice_ticks(lo, hi)
    assert 5 <= len(t) <= 7
    assert t[0] <= lo and t[-1] >= hi
    steps = {round(b - a, 9) for a, b in zip(t, t[1:], strict=False)}
    assert len(steps) == 1


def test_date_ticks_years_and_months() -> None:
    yt = C.date_ticks(dt.date(2010, 3, 1), dt.date(2024, 6, 1))
    assert all(lbl.isdigit() for _, lbl in yt) and len(yt) <= 8
    mt = C.date_ticks(dt.date(2020, 1, 15), dt.date(2020, 9, 1))
    assert mt[0] == (dt.date(2020, 2, 1), "Feb 2020") and len(mt) <= 8


# ------------------------------------------------------------------------ drawdown / years


def test_drawdowns_and_chart() -> None:
    ds = days(5)
    pts = [(ds[0], 100.0), (ds[1], 120.0), (ds[2], None), (ds[3], 90.0), (ds[4], 130.0)]
    dd = C.drawdowns(pts)
    assert dd[2] == (ds[2], None)
    assert dd[3][1] == pytest.approx(-0.25) and dd[4][1] == 0.0
    svg = C.drawdown_chart({"strategy": pts})
    root = parse(svg)
    assert "-25.0%" in root.find("s:desc", NS).text
    assert (paths(root, "series s1")[0].get("d") or "").count("M") == 2


def test_annual_returns_and_year_bars() -> None:
    pts = [(dt.date(2019, 6, 1), 100.0), (dt.date(2019, 12, 31), 110.0),
           (dt.date(2020, 12, 31), 99.0)]  # fmt: skip
    r = C.annual_returns(pts)
    assert r[2019] == pytest.approx(0.10) and r[2020] == pytest.approx(-0.10)
    svg = C.year_bars_chart({2019: {"strategy": r[2019], "SPY": None}, 2020: {"strategy": r[2020]}})
    root = parse(svg)
    bars = [
        x for x in root.iter("{http://www.w3.org/2000/svg}rect") if "bar s" in x.get("class", "")
    ]
    titles = [b.find("s:title", NS).text for b in bars if b.find("s:title", NS) is not None]
    assert titles == ["2019 strategy: 10.0%", "2020 strategy: -10.0%"]  # no fake zero bar for SPY


def test_too_many_series_rejected() -> None:
    with pytest.raises(ValueError):
        C.equity_chart({k: [(D0, 1.0)] for k in "abcd"})


def test_escaping_of_names() -> None:
    svg = C.equity_chart({"<b>&x": [(D0, 1.0), (D0 + dt.timedelta(days=1), 2.0)]})
    assert "<b>" not in svg
    parse(svg)


# ------------------------------------------------------------------------ band data


def test_band_from_curves_and_csv_roundtrip(tmp_path) -> None:  # noqa: ANN001
    ds = days(3)
    curves = [[100.0 + k, 100.0 + 2 * k, math.nan] for k in range(101)]
    band = C.band_from_curves(ds, curves)
    assert band.p50[0] == pytest.approx(150.0)
    assert band.p5[1] == pytest.approx(110.0) and band.p95[1] == pytest.approx(290.0)
    assert math.isnan(band.p50[2])
    path = C.write_band_csv(tmp_path / C.BAND_FILE, band)
    back = C.read_band_csv(path)
    assert back is not None and back.dates == band.dates and back.p95[:2] == band.p95[:2]
    assert math.isnan(back.p5[2])
    assert C.read_band_csv(tmp_path / "missing.csv") is None


def test_band_validation() -> None:
    with pytest.raises(ValueError):
        C.Band((D0, D0), (1.0, 1.0), (1.0, 1.0), (1.0, 1.0))
    with pytest.raises(ValueError):
        C.band_from_curves(days(2), [[1.0]])
