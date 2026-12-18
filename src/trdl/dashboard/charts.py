"""Server-side SVG charts (M6 spec §5). Pure functions -> SVG strings.

Invariants:
- Deterministic: same inputs ⇒ byte-identical SVG (fixed float formatting, no ids from
  randomness, no timestamps), so tests can snapshot.
- No interpolation: a missing value (``None`` or NaN) breaks the line; a band gap breaks the
  band polygon. Values are plotted as given (the charts never invent data).
- Equity lines and the random-entry band are normalised to 1.0 at the **first common session**
  (the first date on which every series has a finite positive value). The band is divided by
  its own p50 on that session (all random seeds start from the same initial cash).
- Colour is never the only cue: series 1 solid, series 2 dashed, series 3 dotted, band = shaded
  area + dotted median; legend + ``<title>`` hover text name every series. Colours come from CSS
  classes (``app.css``, light/dark aware) with presentation-attribute fallbacks; no inline
  ``style`` (the CSP forbids it) and no scripts.
- Accessible: ``role="img"``, ``<title>`` + ``<desc>`` referenced by ``aria-labelledby``.
"""

from __future__ import annotations

import csv
import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np

Point = tuple[dt.date, float | None]
Series = Mapping[str, Sequence[Point]]

WIDTH = 720
HEIGHT = 320
MARGIN_L, MARGIN_R, MARGIN_T, MARGIN_B = 56, 16, 34, 28
MAX_SERIES = 3
HOVER_BUCKETS = 120
BAND_FILE = "baseline_band.csv"

# Light-mode fallbacks (the CSS classes override these; dark values live in app.css).
_STYLES = (  # (css class, stroke colour, dasharray)
    ("s1", "#257de0", None),
    ("s2", "#f47230", "6 4"),
    ("s3", "#00a888", "1.5 3"),
)
_BAR_OPACITY = {"s1": "1", "s2": "0.6", "s3": "0.35"}  # greyscale-distinguishable bars
_BAND_FILL = "#666666"
_TEXT = "#5d6673"
_GRID = "#d9dde3"


# --------------------------------------------------------------------------------- band data


@dataclass(frozen=True, slots=True)
class Band:
    """Per-session quantiles of the random-entry (``random_select``) seed equity curves."""

    dates: tuple[dt.date, ...]
    p5: tuple[float, ...]
    p50: tuple[float, ...]
    p95: tuple[float, ...]

    def __post_init__(self) -> None:
        n = len(self.dates)
        if not (len(self.p5) == len(self.p50) == len(self.p95) == n):
            raise ValueError("band columns must have equal length")
        if any(b <= a for a, b in zip(self.dates, self.dates[1:], strict=False)):
            raise ValueError("band dates must be strictly increasing")


def band_from_curves(dates: Sequence[dt.date], curves: Sequence[Sequence[float]]) -> Band:
    """p5/p50/p95 per session across seed equity curves (each aligned to ``dates``).

    Linear-interpolated percentiles (numpy default). NaN entries are ignored per session; a
    session where every seed is NaN gets NaN (a gap). No change to any verdict criterion."""
    if not curves:
        raise ValueError("need at least one seed curve")
    arr = np.asarray(curves, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != len(dates):
        raise ValueError("every curve must have one value per date")
    out = np.full((3, len(dates)), np.nan)
    ok = ~np.all(np.isnan(arr), axis=0)
    if ok.any():
        out[:, ok] = np.nanpercentile(arr[:, ok], [5, 50, 95], axis=0)
    return Band(tuple(dates), *(tuple(float(v) for v in row) for row in out))


def write_band_csv(path: Path, band: Band) -> Path:
    """Write ``session,p5,p50,p95`` (ISO dates, repr floats; NaN as empty)."""

    def cell(v: float) -> str:
        return "" if math.isnan(v) else repr(v)

    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["session", "p5", "p50", "p95"])
        for row in zip(band.dates, band.p5, band.p50, band.p95, strict=True):
            w.writerow([row[0].isoformat(), *(cell(v) for v in row[1:])])
    tmp.replace(path)
    return path


def read_band_csv(path: Path) -> Band | None:
    """The band in ``path`` (``baseline_band.csv``), or None if the file is absent."""
    if not path.is_file():
        return None
    dates, cols = [], ([], [], [])
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            dates.append(dt.date.fromisoformat(row["session"]))
            for col, key in zip(cols, ("p5", "p50", "p95"), strict=True):
                col.append(float(row[key]) if row[key] else math.nan)
    return Band(tuple(dates), tuple(cols[0]), tuple(cols[1]), tuple(cols[2]))


# --------------------------------------------------------------------------------- helpers


def _f(x: float) -> str:
    """Fixed coordinate format: 2 decimals, no negative zero."""
    s = f"{x:.2f}"
    return "0.00" if s == "-0.00" else s


def _ok(v: float | None) -> bool:
    return v is not None and math.isfinite(v)


def _ord(d: dt.date) -> int:
    return d.toordinal()


def nice_ticks(lo: float, hi: float, lo_count: int = 5, hi_count: int = 7) -> list[float]:
    """Ticks on a 1/2/2.5/5×10^k step covering [lo, hi], 5–7 ticks when possible."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("non-finite axis range")
    if hi <= lo:
        pad = abs(lo) * 0.05 or 1.0
        lo, hi = lo - pad, hi + pad
    best: tuple[float, list[float]] | None = None
    k0 = math.floor(math.log10(hi - lo)) - 2
    for k in range(k0, k0 + 4):
        for m in (1.0, 2.0, 2.5, 5.0):
            step = m * 10.0**k
            a, b = math.floor(lo / step + 1e-9), math.ceil(hi / step - 1e-9)
            ticks = [round(i * step, 12) for i in range(a, b + 1)]
            n = len(ticks)
            score = 0 if lo_count <= n <= hi_count else min(abs(n - lo_count), abs(n - hi_count))
            if best is None or score < best[0]:
                best = (score, ticks)
    assert best is not None
    return best[1]


def log_ticks(lo: float, hi: float) -> list[float]:
    """Ticks for a log axis: 1/2/5 decades when the range spans ≥ ~1 decade, else linear."""
    if hi / lo < 8:
        return nice_ticks(lo, hi)
    out: list[float] = []
    for e in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1):
        for m in (1, 2, 5):
            v = m * 10.0**e
            if lo / 1.0001 <= v <= hi * 1.0001:
                out.append(round(v, 12))
    if len(out) > 7:
        out = [v for v in out if f"{v:g}".lstrip("0.").startswith("1")] or out
    return out


def date_ticks(start: dt.date, end: dt.date) -> list[tuple[dt.date, str]]:
    """Year ticks (1 Jan) for spans ≥ ~2 years, else month ticks; ≤ 8 labels."""
    span_days = (end - start).days
    if span_days >= 700:
        years = list(range(start.year + (start > dt.date(start.year, 1, 1)), end.year + 1))
        step = max(1, math.ceil(len(years) / 8))
        return [(dt.date(y, 1, 1), str(y)) for y in years[::step]]
    months: list[dt.date] = []
    y, m = start.year, start.month
    if start.day > 1:
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    while dt.date(y, m, 1) <= end:
        months.append(dt.date(y, m, 1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    step = max(1, math.ceil(len(months) / 8))
    return [(d, d.strftime("%b %Y")) for d in months[::step]]


def _fmt_tick(v: float, pct: bool) -> str:
    if pct:
        return f"{v * 100:.0f}%" if abs(v * 100 - round(v * 100)) < 1e-9 else f"{v * 100:.1f}%"
    return f"{v:g}"


class _Frame:
    """Plot area + scales."""

    def __init__(
        self,
        x0: dt.date,
        x1: dt.date,
        ylo: float,
        yhi: float,
        log: bool,
        width: int,
        height: int,
    ) -> None:
        self.x0, self.x1 = _ord(x0), max(_ord(x1), _ord(x0) + 1)
        self.log = log
        self.ylo, self.yhi = (math.log(ylo), math.log(yhi)) if log else (ylo, yhi)
        if self.yhi <= self.ylo:
            self.yhi = self.ylo + 1.0
        self.left, self.right = MARGIN_L, width - MARGIN_R
        self.top, self.bottom = MARGIN_T, height - MARGIN_B

    def x(self, d: dt.date) -> float:
        return self.left + (_ord(d) - self.x0) / (self.x1 - self.x0) * (self.right - self.left)

    def y(self, v: float) -> float:
        t = math.log(v) if self.log else v
        return self.bottom - (t - self.ylo) / (self.yhi - self.ylo) * (self.bottom - self.top)


def _segments(points: Sequence[Point]) -> list[list[tuple[dt.date, float]]]:
    segs: list[list[tuple[dt.date, float]]] = []
    cur: list[tuple[dt.date, float]] = []
    for d, v in points:
        if _ok(v):
            cur.append((d, float(v)))  # type: ignore[arg-type]
        elif cur:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    return segs


def _path(fr: _Frame, points: Sequence[Point]) -> str:
    parts = []
    for seg in _segments(points):
        cmds = [f"M{_f(fr.x(seg[0][0]))} {_f(fr.y(seg[0][1]))}"]
        cmds += [f"L{_f(fr.x(d))} {_f(fr.y(v))}" for d, v in seg[1:]]
        if len(seg) == 1:
            cmds.append("h0")  # an isolated point shows as a round cap
        parts.append("".join(cmds))
    return " ".join(parts)


def _open(title: str, desc: str, chart_id: str, width: int, height: int) -> list[str]:
    t, d = f"{chart_id}-title", f"{chart_id}-desc"
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" class="trdl-chart" id="{escape(chart_id)}" '
        f'viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-labelledby="{escape(t)} {escape(d)}" font-family="system-ui, sans-serif" '
        f'font-size="11">',
        f'<title id="{escape(t)}">{escape(title)}</title>',
        f'<desc id="{escape(d)}">{escape(desc)}</desc>',
    ]


def _axes(
    fr: _Frame,
    yticks: Sequence[float],
    xticks: Sequence[tuple[dt.date, str]],
    pct: bool,
    baseline: float | None = None,
) -> list[str]:
    out = ['<g class="axis" aria-hidden="true">']
    for v in yticks:
        y = _f(fr.y(v))
        cls = "grid zero" if baseline is not None and v == baseline else "grid"
        out.append(
            f'<line class="{cls}" x1="{fr.left}" x2="{fr.right}" y1="{y}" y2="{y}" '
            f'stroke="{_GRID}" stroke-width="1"/>'
        )
        out.append(
            f'<text class="tick" x="{fr.left - 6}" y="{y}" text-anchor="end" '
            f'dominant-baseline="middle" fill="{_TEXT}">{escape(_fmt_tick(v, pct))}</text>'
        )
    for d, label in xticks:
        x = _f(fr.x(d))
        out.append(
            f'<line class="tickmark" x1="{x}" x2="{x}" y1="{fr.bottom}" y2="{fr.bottom + 4}" '
            f'stroke="{_GRID}" stroke-width="1"/>'
        )
        out.append(
            f'<text class="tick" x="{x}" y="{fr.bottom + 16}" text-anchor="middle" '
            f'fill="{_TEXT}">{escape(label)}</text>'
        )
    out.append(
        f'<line class="axisline" x1="{fr.left}" x2="{fr.right}" y1="{fr.bottom}" '
        f'y2="{fr.bottom}" stroke="{_TEXT}" stroke-width="1"/>'
    )
    out.append("</g>")
    return out


def _legend(items: Sequence[tuple[str, str]], x: float, y: float) -> list[str]:
    """``items``: (kind, label); kind ∈ s1/s2/s3/band. Drawn as sample mark + text."""
    out = ['<g class="legend">']
    for kind, label in items:
        if kind == "band":
            out.append(
                f'<rect class="band" x="{_f(x)}" y="{_f(y - 5)}" width="18" height="10" '
                f'fill="{_BAND_FILL}" fill-opacity="0.2"/>'
            )
            out.append(
                f'<line class="band-mid" x1="{_f(x)}" x2="{_f(x + 18)}" y1="{_f(y)}" '
                f'y2="{_f(y)}" stroke="{_BAND_FILL}" stroke-width="1.5" '
                f'stroke-dasharray="1.5 3"/>'
            )
        else:
            out.append(
                _styled_line(kind, f'x1="{_f(x)}" x2="{_f(x + 18)}" y1="{_f(y)}" y2="{_f(y)}"')
            )
        out.append(
            f'<text class="legend-text" x="{_f(x + 24)}" y="{_f(y)}" '
            f'dominant-baseline="middle" fill="{_TEXT}">{escape(label)}</text>'
        )
        x += 24 + 6.5 * len(label) + 18
    out.append("</g>")
    return out


def _style(kind: str) -> tuple[str, str | None]:
    for cls, colour, dash in _STYLES:
        if cls == kind:
            return colour, dash
    raise KeyError(kind)


def _styled_line(kind: str, coords: str) -> str:
    colour, dash = _style(kind)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line class="series {kind}" {coords} stroke="{colour}" stroke-width="2"{da} '
        f'stroke-linecap="round"/>'
    )


def _series_path(kind: str, d: str, label: str) -> str:
    colour, dash = _style(kind)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<path class="series {kind}" d="{d}" fill="none" stroke="{colour}" stroke-width="2"'
        f'{da} stroke-linejoin="round" stroke-linecap="round"><title>{escape(label)}</title>'
        "</path>"
    )


def _hover(
    fr: _Frame,
    dates: Sequence[dt.date],
    rows: Mapping[dt.date, list[str]],
    buckets: int = HOVER_BUCKETS,
) -> list[str]:
    """Transparent full-height strips with a native ``<title>`` tooltip (date + values)."""
    if not dates:
        return []
    step = max(1, math.ceil(len(dates) / buckets))
    out = ['<g class="hover" fill="transparent">']
    picked = list(dates[::step])
    for i, d in enumerate(picked):
        x_a = fr.left if i == 0 else (fr.x(picked[i - 1]) + fr.x(d)) / 2
        x_b = fr.right if i == len(picked) - 1 else (fr.x(d) + fr.x(picked[i + 1])) / 2
        text = "; ".join([d.isoformat(), *rows.get(d, [])])
        out.append(
            f'<rect x="{_f(x_a)}" y="{fr.top}" width="{_f(max(x_b - x_a, 0.5))}" '
            f'height="{fr.bottom - fr.top}"><title>{escape(text)}</title></rect>'
        )
    out.append("</g>")
    return out


def _check_series(series: Series) -> list[str]:
    names = list(series)
    if not names:
        raise ValueError("need at least one series")
    if len(names) > MAX_SERIES:
        raise ValueError(f"at most {MAX_SERIES} series (fold the rest or use another chart)")
    return names


def _empty(title: str, chart_id: str, width: int, height: int, why: str) -> str:
    out = _open(title, why, chart_id, width, height)
    out.append(
        f'<text class="empty" x="{width / 2:.2f}" y="{height / 2:.2f}" text-anchor="middle" '
        f'fill="{_TEXT}">{escape(why)}</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


# --------------------------------------------------------------------------------- equity


def normalise(
    series: Series, band: Band | None = None
) -> tuple[dict[str, list[Point]], Band | None, dt.date | None]:
    """Divide every series by its value at the first common session (and the band by its p50
    there). Returns (series, band, base date); base None when there is no common session."""
    valid = [{d for d, v in pts if _ok(v) and v > 0} for pts in series.values()]  # type: ignore[operator]
    if band is not None:
        valid.append({d for d, v in zip(band.dates, band.p50, strict=True) if _ok(v) and v > 0})
    common = set.intersection(*valid) if valid else set()
    if not common:
        return {k: list(v) for k, v in series.items()}, band, None
    base = min(common)
    out: dict[str, list[Point]] = {}
    for name, pts in series.items():
        b = next(float(v) for d, v in pts if d == base)  # type: ignore[arg-type]
        out[name] = [(d, float(v) / b if _ok(v) else None) for d, v in pts if d >= base]  # type: ignore[arg-type]
    nb = None
    if band is not None:
        i0 = band.dates.index(base)
        b = band.p50[i0]
        nb = Band(
            band.dates[i0:],
            tuple(v / b for v in band.p5[i0:]),
            tuple(v / b for v in band.p50[i0:]),
            tuple(v / b for v in band.p95[i0:]),
        )
    return out, nb, base


def _band_polys(fr: _Frame, band: Band) -> list[str]:
    out = ['<g class="band-group">']
    pts: list[Point] = list(zip(band.dates, band.p50, strict=True))
    run: list[int] = []
    groups: list[list[int]] = []
    for i, (lo, hi) in enumerate(zip(band.p5, band.p95, strict=True)):
        if _ok(lo) and _ok(hi) and (not fr.log or lo > 0):
            run.append(i)
        elif run:
            groups.append(run)
            run = []
    if run:
        groups.append(run)
    for g in groups:
        upper = [f"{_f(fr.x(band.dates[i]))},{_f(fr.y(band.p95[i]))}" for i in g]
        lower = [f"{_f(fr.x(band.dates[i]))},{_f(fr.y(band.p5[i]))}" for i in reversed(g)]
        out.append(
            f'<polygon class="band" points="{" ".join(upper + lower)}" fill="{_BAND_FILL}" '
            'fill-opacity="0.2"><title>Random entries: 5th–95th percentile</title></polygon>'
        )
    mid = _path(fr, pts)
    if mid:
        out.append(
            f'<path class="band-mid" d="{mid}" fill="none" stroke="{_BAND_FILL}" '
            'stroke-width="1.5" stroke-dasharray="1.5 3"><title>Random entries: median</title>'
            "</path>"
        )
    out.append("</g>")
    return out


def equity_chart(
    series: Series,
    band: Band | None = None,
    log_scale: bool = False,
    *,
    title: str = "Equity (normalised to 1.0 at the first common session)",
    chart_id: str = "equity-chart",
    width: int = WIDTH,
    height: int = HEIGHT,
) -> str:
    """Equity lines (first = strategy, second = e.g. SPY buy-and-hold) + optional random-entry
    band, normalised to 1.0. At most three series. ``log_scale`` uses a log y axis."""
    names = _check_series(series)
    norm, nband, base = normalise(series, band)
    if base is None:
        return _empty(title, chart_id, width, height, "No common session with data to plot.")
    vals = [v for pts in norm.values() for _, v in pts if _ok(v)]
    dates = sorted({d for pts in norm.values() for d, _ in pts})
    if nband is not None:
        vals += [v for v in nband.p5 + nband.p95 if _ok(v)]
        dates = sorted(set(dates) | set(nband.dates))
    if log_scale:
        vals = [v for v in vals if v > 0]
        lo, hi = min(vals), max(vals)
        yt = log_ticks(lo, hi)
    else:
        yt = nice_ticks(min(vals), max(vals))
    ylo, yhi = min([*yt, min(vals)]), max([*yt, max(vals)])
    fr = _Frame(dates[0], dates[-1], ylo, yhi, log_scale, width, height)

    finals = []
    for n in names:
        last = next((v for _, v in reversed(norm[n]) if _ok(v)), None)
        finals.append(f"{n} {last:.2f}" if last is not None else f"{n} n/a")
    desc = (
        f"Growth of 1 from {base.isoformat()} to {dates[-1].isoformat()}"
        f"{' (log scale)' if log_scale else ''}. Final values: {', '.join(finals)}."
    )
    if nband is not None:
        f5, f95 = nband.p5[-1], nband.p95[-1]
        if _ok(f5) and _ok(f95):
            desc += f" Random-entry band at the end: {f5:.2f} to {f95:.2f}."
    out = _open(title, desc, chart_id, width, height)
    out += _axes(fr, [v for v in yt if ylo <= v <= yhi], date_ticks(dates[0], dates[-1]), False)
    if nband is not None:
        out += _band_polys(fr, nband)
    kinds = [s[0] for s in _STYLES]
    for kind, n in zip(kinds, names, strict=False):
        d = _path(fr, norm[n])
        if d:
            out.append(_series_path(kind, d, n))
    legend = [(k, n) for k, n in zip(kinds, names, strict=False)]
    if nband is not None:
        legend.append(("band", "Random entries p5–p95 (median dotted)"))
    out += _legend(legend, fr.left, MARGIN_T / 2)
    rows: dict[dt.date, list[str]] = {}
    lookup = {n: dict(norm[n]) for n in names}
    bl = (
        {d: (a, b) for d, a, b in zip(nband.dates, nband.p5, nband.p95, strict=True)}
        if nband
        else {}
    )
    for d in dates:
        r = []
        for n in names:
            v = lookup[n].get(d)
            r.append(f"{n} {v:.3f}" if _ok(v) else f"{n} n/a")
        if d in bl and _ok(bl[d][0]) and _ok(bl[d][1]):
            r.append(f"band {bl[d][0]:.3f}–{bl[d][1]:.3f}")
        rows[d] = r
    out += _hover(fr, dates, rows)
    out.append("</svg>")
    return "\n".join(out)


# --------------------------------------------------------------------------------- drawdown


def drawdowns(points: Sequence[Point]) -> list[Point]:
    """``equity / running max − 1`` (≤ 0). Gaps stay gaps; the running max spans gaps."""
    peak = -math.inf
    out: list[Point] = []
    for d, v in points:
        if _ok(v) and v > 0:  # type: ignore[operator]
            peak = max(peak, float(v))  # type: ignore[arg-type]
            out.append((d, float(v) / peak - 1.0))  # type: ignore[arg-type]
        else:
            out.append((d, None))
    return out


def drawdown_chart(
    series: Series,
    *,
    title: str = "Drawdown from the running peak",
    chart_id: str = "drawdown-chart",
    width: int = WIDTH,
    height: int = 220,
) -> str:
    """Drawdown lines (percent below the running peak); the first series is also shaded."""
    names = _check_series(series)
    dd = {n: drawdowns(series[n]) for n in names}
    vals = [v for pts in dd.values() for _, v in pts if _ok(v)]
    if not vals:
        return _empty(title, chart_id, width, height, "No equity data to plot.")
    dates = sorted({d for pts in dd.values() for d, v in pts if _ok(v)})
    yt = nice_ticks(min(min(vals), -0.01), 0.0)
    fr = _Frame(dates[0], dates[-1], min([*yt, *vals]), 0.0, False, width, height)
    worst = [f"{n} {min(v for _, v in dd[n] if _ok(v)) * 100:.1f}%" for n in names
             if any(_ok(v) for _, v in dd[n])]  # fmt: skip
    desc = (
        f"Drawdown from {dates[0].isoformat()} to {dates[-1].isoformat()}. "
        f"Maximum drawdown: {', '.join(worst)}."
    )
    out = _open(title, desc, chart_id, width, height)
    out += _axes(fr, [v for v in yt if v <= 0], date_ticks(dates[0], dates[-1]), True, 0.0)
    kinds = [s[0] for s in _STYLES]
    first = _segments(dd[names[0]])
    colour, _ = _style("s1")
    for seg in first:
        pts = [f"{_f(fr.x(d))},{_f(fr.y(v))}" for d, v in seg]
        pts += [f"{_f(fr.x(seg[-1][0]))},{_f(fr.y(0.0))}", f"{_f(fr.x(seg[0][0]))},{_f(fr.y(0.0))}"]
        out.append(
            f'<polygon class="area s1" points="{" ".join(pts)}" fill="{colour}" '
            'fill-opacity="0.15"/>'
        )
    for kind, n in zip(kinds, names, strict=False):
        d = _path(fr, dd[n])
        if d:
            out.append(_series_path(kind, d, n))
    if len(names) > 1:
        out += _legend(list(zip(kinds, names, strict=False)), fr.left, MARGIN_T / 2)
    lookup = {n: dict(dd[n]) for n in names}
    rows = {
        d: [f"{n} {lookup[n][d] * 100:.1f}%" if _ok(lookup[n].get(d)) else f"{n} n/a"  # type: ignore[operator]
            for n in names]
        for d in dates
    }  # fmt: skip
    out += _hover(fr, dates, rows)
    out.append("</svg>")
    return "\n".join(out)


# --------------------------------------------------------------------------------- per-year


def annual_returns(points: Sequence[Point]) -> dict[int, float]:
    """Calendar-year simple returns from an equity line: last value of the year over the last
    value of the previous year (the first year: over its first value). Gaps are skipped."""
    last: dict[int, float] = {}
    first: dict[int, float] = {}
    for d, v in points:
        if _ok(v):
            first.setdefault(d.year, float(v))  # type: ignore[arg-type]
            last[d.year] = float(v)  # type: ignore[arg-type]
    out: dict[int, float] = {}
    prev: float | None = None
    for y in sorted(last):
        base = prev if prev is not None else first[y]
        out[y] = last[y] / base - 1.0
        prev = last[y]
    return out


def year_bars_chart(
    rows: Mapping[int, Mapping[str, float | None]],
    *,
    title: str = "Return by calendar year",
    chart_id: str = "year-chart",
    width: int = WIDTH,
    height: int = 240,
) -> str:
    """Grouped bars per year (``rows[year][series] = return``, e.g. strategy vs SPY).
    Missing values leave an empty slot (never a zero bar)."""
    years = sorted(rows)
    names: list[str] = []
    for y in years:
        for n in rows[y]:
            if n not in names:
                names.append(n)
    if not years or not names:
        return _empty(title, chart_id, width, height, "No yearly data to plot.")
    if len(names) > MAX_SERIES:
        raise ValueError(f"at most {MAX_SERIES} series")
    vals = [v for y in years for v in rows[y].values() if _ok(v)]
    if not vals:
        return _empty(title, chart_id, width, height, "No yearly data to plot.")
    yt = nice_ticks(min([*vals, 0.0]), max([*vals, 0.0]))
    ylo, yhi = min([*yt, *vals]), max([*yt, *vals])
    left, right, top, bottom = MARGIN_L, width - MARGIN_R, MARGIN_T, height - MARGIN_B

    def y_of(v: float) -> float:
        return bottom - (v - ylo) / (yhi - ylo) * (bottom - top)

    desc = f"Calendar-year returns {years[0]}–{years[-1]} for {', '.join(names)}."
    out = _open(title, desc, chart_id, width, height)
    out.append('<g class="axis" aria-hidden="true">')
    for v in yt:
        yy = _f(y_of(v))
        cls = "grid zero" if v == 0 else "grid"
        out.append(
            f'<line class="{cls}" x1="{left}" x2="{right}" y1="{yy}" y2="{yy}" '
            f'stroke="{_GRID}" stroke-width="1"/>'
        )
        out.append(
            f'<text class="tick" x="{left - 6}" y="{yy}" text-anchor="end" '
            f'dominant-baseline="middle" fill="{_TEXT}">{escape(_fmt_tick(v, True))}</text>'
        )
    out.append("</g>")
    slot = (right - left) / len(years)
    gap = 2.0
    bar_w = max(1.0, min(28.0, (slot * 0.7 - gap * (len(names) - 1)) / len(names)))
    group_w = bar_w * len(names) + gap * (len(names) - 1)
    kinds = [s[0] for s in _STYLES]
    y0 = y_of(0.0)
    for i, y in enumerate(years):
        cx = left + slot * (i + 0.5)
        x = cx - group_w / 2
        for kind, n in zip(kinds, names, strict=False):
            v = rows[y].get(n)
            if _ok(v):
                colour, _ = _style(kind)
                top_y, bot_y = sorted((y_of(v), y0))  # type: ignore[arg-type]
                op = _BAR_OPACITY[kind]
                out.append(
                    f'<rect class="bar {kind}" x="{_f(x)}" y="{_f(top_y)}" width="{_f(bar_w)}" '
                    f'height="{_f(max(bot_y - top_y, 0.5))}" fill="{colour}" fill-opacity="{op}">'
                    f"<title>{y} {escape(n)}: {v * 100:.1f}%</title></rect>"  # type: ignore[operator]
                )
            x += bar_w + gap
        out.append(
            f'<text class="tick" x="{_f(cx)}" y="{bottom + 16}" text-anchor="middle" '
            f'fill="{_TEXT}">{y}</text>'
        )
    out.append(
        f'<line class="axisline" x1="{left}" x2="{right}" y1="{_f(y0)}" y2="{_f(y0)}" '
        f'stroke="{_TEXT}" stroke-width="1"/>'
    )
    if len(names) > 1:
        out += _bar_legend(list(zip(kinds, names, strict=False)), left, MARGIN_T / 2)
    out.append("</svg>")
    return "\n".join(out)


def _bar_legend(items: Sequence[tuple[str, str]], x: float, y: float) -> list[str]:
    out = ['<g class="legend">']
    for kind, label in items:
        colour, _ = _style(kind)
        out.append(
            f'<rect class="bar {kind}" x="{_f(x)}" y="{_f(y - 5)}" width="10" height="10" '
            f'rx="2" fill="{colour}" fill-opacity="{_BAR_OPACITY[kind]}"/>'
        )
        out.append(
            f'<text class="legend-text" x="{_f(x + 16)}" y="{_f(y)}" '
            f'dominant-baseline="middle" fill="{_TEXT}">{escape(label)}</text>'
        )
        x += 16 + 6.5 * len(label) + 18
    out.append("</g>")
    return out


__all__ = [
    "BAND_FILE",
    "Band",
    "annual_returns",
    "band_from_curves",
    "date_ticks",
    "drawdown_chart",
    "drawdowns",
    "equity_chart",
    "log_ticks",
    "nice_ticks",
    "normalise",
    "read_band_csv",
    "write_band_csv",
    "year_bars_chart",
]
