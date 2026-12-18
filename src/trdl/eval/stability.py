"""Parameter-neighbourhood stability on R (M3 spec §8.3).

Invariants.

* **Neighbours** (`neighbours`): around the centre (the resolved params: defaults or given
  overrides, which must lie on the declared grid), for each declared ranged param the points
  ±1 and ±2 grid steps away one-at-a-time ("oat"), indices clipped to the grid; plus, when
  there are ≤ 3 ranged params, the full ±1 grid ("grid", 3^k − 1 points). Points equal to
  the centre or to an earlier point are dropped (OAT first, then the grid in product order).
  A ±1-step neighbour is one at Chebyshev distance 1 from the centre in grid steps.
* **Trials** (D-023 / D-037 strict): every sweep point is logged as `run_kind="sweep"` (a
  counted trial; the run log dedupes by strategy hash). The centre is the caller's existing
  run when given, else run here as `sweep` too.
* **Cache.** Points are ordered so that points sharing the panel params (`cache.
  panel_param_names`) are adjacent; the evaluator's panel cache then reuses one prepared
  panel for every exit / sizing-only variation (no `prepare` call, T-CACHE-1).
* **Score** (`assess`): a null neighbour Sharpe (no returns / zero variance) counts as 0.
  `stability_score` = fraction of neighbours with Sharpe ≥ max(0, 0.5·SR_c);
  `median_ratio` = median(neighbour Sharpe)/SR_c, undefined (None) when SR_c ≤ 0 or null.
  **Fragile** iff score < 0.7, or a ±1-step neighbour has Sharpe ≤ 0, or median_ratio < 0.5,
  or median_ratio is undefined. **Isolated peak** iff SR_c > every neighbour and SR_c −
  median > σ(SR_c) annualised (Mertens SE of the centre's daily Sharpe × √252).
* **Holdout.** Periods go through `Evaluator.resolve` (default `research` = dev ∪ val), which
  refuses any period touching the holdout before anything is read or logged.
* Deterministic: same rule, params, data ⇒ same points, order and results.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import itertools
import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from trdl.eval import stats as st
from trdl.eval.cache import panel_param_names
from trdl.eval.runner import RESEARCH, Evaluator, PeriodArg, RunJob, RunOutcome

Value = int | float
SWEEP = "sweep"
MAX_FULL_GRID_PARAMS = 3
OAT_STEPS = (-2, -1, 1, 2)
MIN_SCORE = 0.7
MIN_MEDIAN_RATIO = 0.5
NEIGHBOUR_FRACTION = 0.5


@dataclasses.dataclass(frozen=True)
class Axis:
    """A declared ranged param: its grid (ascending) and the centre's index on it."""

    name: str
    values: tuple[Value, ...]
    centre: int


@dataclasses.dataclass(frozen=True)
class Neighbour:
    params: Mapping[str, Value]  # ranged params only
    steps: Mapping[str, int]  # signed grid-step offsets from the centre (non-zero entries)
    kind: str  # oat | grid

    @property
    def distance(self) -> int:
        """Chebyshev distance from the centre in grid steps."""
        return max((abs(s) for s in self.steps.values()), default=0)


def _index(values: Sequence[Value], v: Value) -> int | None:
    for i, x in enumerate(values):
        if x == v or math.isclose(float(x), float(v), rel_tol=1e-9, abs_tol=1e-12):
            return i
    return None


def axes_of(strategy: Any) -> tuple[Axis, ...]:
    """Ranged params (name order) of a compiled DSL rule, centred on its resolved values."""
    out: list[Axis] = []
    for name in sorted(strategy.report.params):
        p = strategy.report.params[name]
        if not p.ranged or len(p.grid) < 2:
            continue
        grid = tuple(sorted(p.grid))
        i = _index(grid, p.value)
        if i is None:
            raise ValueError(f"param {name}={p.value!r} is off its grid; stability needs a grid "
                             "centre")  # fmt: skip
        out.append(Axis(name, grid, i))
    return tuple(out)


def neighbours(axes: Sequence[Axis]) -> list[Neighbour]:
    """Neighbour points per the module doc (deterministic order)."""
    centre = tuple(a.centre for a in axes)
    seen = {centre}
    out: list[Neighbour] = []

    def add(idx: tuple[int, ...], kind: str) -> None:
        if idx in seen:
            return
        seen.add(idx)
        out.append(
            Neighbour(
                params={a.name: a.values[i] for a, i in zip(axes, idx, strict=True)},
                steps={
                    a.name: i - a.centre for a, i in zip(axes, idx, strict=True) if i != a.centre
                },  # fmt: skip
                kind=kind,
            )
        )

    def clip(a: Axis, i: int) -> int:
        return min(max(i, 0), len(a.values) - 1)

    for k, a in enumerate(axes):
        for d in OAT_STEPS:
            idx = list(centre)
            idx[k] = clip(a, a.centre + d)
            add(tuple(idx), "oat")
    if 0 < len(axes) <= MAX_FULL_GRID_PARAMS:
        for ds in itertools.product((-1, 0, 1), repeat=len(axes)):
            add(tuple(clip(a, a.centre + d) for a, d in zip(axes, ds, strict=True)), "grid")
    return out


# --------------------------------------------------------------------------- assessment


@dataclasses.dataclass(frozen=True)
class SurfacePoint:
    params: Mapping[str, Value]
    steps: Mapping[str, int]
    kind: str  # centre | oat | grid
    sharpe: float | None
    cagr: float | None
    max_dd: float | None
    n_trades: int
    exposure: float | None
    run_id: str | None = None

    @property
    def distance(self) -> int:
        return max((abs(s) for s in self.steps.values()), default=0)

    @classmethod
    def of(cls, outcome: RunOutcome, params: Mapping[str, Value], steps: Mapping[str, int],
           kind: str) -> SurfacePoint:  # fmt: skip
        m = outcome.metrics
        return cls(dict(params), dict(steps), kind, m.sharpe, m.cagr, m.max_dd,
                   len(outcome.trades), m.exposure_gross, outcome.run_id)  # fmt: skip


@dataclasses.dataclass(frozen=True)
class Assessment:
    stability_score: float | None
    median_ratio: float | None
    fragile: bool
    reasons: tuple[str, ...]
    isolated_peak: bool
    sigma_sr_ann: float | None


def _sr(x: float | None) -> float:
    return 0.0 if x is None or not math.isfinite(x) else float(x)


def sigma_sr_ann(outcome: RunOutcome) -> float | None:
    """Annualised standard error of the centre's Sharpe (spec §6 `sharpe_se` × √252)."""
    m = outcome.metrics
    if m.sharpe_daily is None or m.skew is None or m.kurt is None or m.T < 2:
        return None
    try:
        return st.sharpe_se(m.sharpe_daily, m.T, m.skew, m.kurt) * math.sqrt(st.ANNUALISATION)
    except ValueError:
        return None


def assess(
    centre_sharpe: float | None,
    points: Sequence[SurfacePoint],
    sigma_ann: float | None,
) -> Assessment:
    """Score / fragile / isolated-peak of a surface (module doc)."""
    if not points:
        return Assessment(None, None, True, ("no neighbours (no declared param range)",),
                          False, sigma_ann)  # fmt: skip
    c = _sr(centre_sharpe)
    nb = [_sr(p.sharpe) for p in points]
    bar = max(0.0, NEIGHBOUR_FRACTION * c)
    score = sum(1 for s in nb if s >= bar) / len(nb)
    med = statistics.median(nb)
    ratio = med / c if c > 0 else None
    reasons: list[str] = []
    if score < MIN_SCORE:
        reasons.append(f"stability_score {score:.2f} < {MIN_SCORE}")
    bad = [p for p in points if p.distance == 1 and _sr(p.sharpe) <= 0]
    if bad:
        reasons.append(f"{len(bad)} ±1-step neighbour(s) with Sharpe ≤ 0")
    if ratio is None:
        reasons.append("centre Sharpe ≤ 0: median_ratio undefined")
    elif ratio < MIN_MEDIAN_RATIO:
        reasons.append(f"median_ratio {ratio:.2f} < {MIN_MEDIAN_RATIO}")
    isolated = sigma_ann is not None and all(c > s for s in nb) and c - med > sigma_ann
    return Assessment(score, ratio, bool(reasons), tuple(reasons), isolated, sigma_ann)


# --------------------------------------------------------------------------- result


@dataclasses.dataclass(frozen=True)
class StabilityResult:
    axes: tuple[Axis, ...]
    centre: SurfacePoint | None
    points: tuple[SurfacePoint, ...]  # neighbours, in run order
    assessment: Assessment

    @property
    def applicable(self) -> bool:
        """C8 needs ≥ 1 declared param range."""
        return bool(self.axes)

    @property
    def fragile(self) -> bool:
        return self.assessment.fragile

    def summary(self) -> dict[str, Any]:
        a = self.assessment
        return {
            "applicable": self.applicable,
            "params": [ax.name for ax in self.axes],
            "n_neighbours": len(self.points),
            "centre_sharpe": self.centre.sharpe if self.centre else None,
            "stability_score": a.stability_score,
            "median_ratio": a.median_ratio,
            "fragile": a.fragile,
            "reasons": list(a.reasons),
            "isolated_peak": a.isolated_peak,
            "sigma_sr_ann": a.sigma_sr_ann,
        }

    def csv_bytes(self) -> bytes:
        """`surface.csv`: centre first, then neighbours in run order."""
        names = [a.name for a in self.axes]
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["kind", "steps", *names, "sharpe", "cagr", "max_dd", "n_trades", "exposure",
                    "run_id"])  # fmt: skip
        rows = ([self.centre] if self.centre else []) + list(self.points)
        for p in rows:
            steps = ";".join(f"{k}:{v:+d}" for k, v in sorted(p.steps.items()))
            w.writerow([p.kind, steps, *(_cell(p.params.get(n)) for n in names),
                        _cell(p.sharpe), _cell(p.cagr), _cell(p.max_dd), p.n_trades,
                        _cell(p.exposure), p.run_id or ""])  # fmt: skip
        return buf.getvalue().encode()

    def markdown(self) -> str:
        a = self.assessment
        out = ["## Parameter stability (R)", ""]
        if not self.applicable:
            return "\n".join([*out, "No declared param range: stability not assessable "
                              "(C8 fails).", ""])  # fmt: skip
        verdict = "**FRAGILE**" if a.fragile else "stable"
        out.append(
            f"{verdict} — score {_f(a.stability_score)}, median_ratio {_f(a.median_ratio)}, "
            f"centre Sharpe {_f(self.centre.sharpe if self.centre else None)}, "
            f"{len(self.points)} neighbours"
        )
        out += [f"- {r}" for r in a.reasons]
        if a.isolated_peak:
            out.append(f"- **warning: isolated peak** (centre exceeds every neighbour and the "
                       f"median by > σ(SR) = {_f(a.sigma_sr_ann)})")  # fmt: skip
        pts = ([self.centre] if self.centre else []) + list(self.points)
        for ax in self.axes:
            curve = sorted(
                (p for p in pts if set(p.steps) <= {ax.name}),
                key=lambda p: float(p.params[ax.name]),
            )
            out += ["", f"### {ax.name} (others at centre)", "",
                    f"| {ax.name} | Sharpe | CAGR | max DD | trades |",
                    "|---:|---:|---:|---:|---:|"]  # fmt: skip
            for p in curve:
                mark = " ←" if p.kind == "centre" else ""
                out.append(f"| {_cell(p.params[ax.name])}{mark} | {_f(p.sharpe)} | "
                           f"{_f(p.cagr)} | {_f(p.max_dd)} | {p.n_trades} |")  # fmt: skip
        if len(self.axes) >= 2:
            x, y = self.axes[0], self.axes[1]
            cells = {(p.params[x.name], p.params[y.name]): p.sharpe for p in pts
                     if set(p.steps) <= {x.name, y.name}}  # fmt: skip
            xs = sorted({k[0] for k in cells}, key=float)
            ys = sorted({k[1] for k in cells}, key=float)
            out += ["", f"### Sharpe: {x.name} (rows) × {y.name} (columns), others at centre", "",
                    "| | " + " | ".join(_cell(v) for v in ys) + " |",
                    "|---:|" + "---:|" * len(ys)]  # fmt: skip
            for xv in xs:
                row = [_f(cells[(xv, yv)]) if (xv, yv) in cells else "·" for yv in ys]
                out.append(f"| {_cell(xv)} | " + " | ".join(row) + " |")
        return "\n".join(out) + "\n"


def _cell(v: Any) -> str:
    if v is None:
        return ""
    return repr(v) if isinstance(v, float) else str(v)


def _f(x: float | None) -> str:
    return "–" if x is None else f"{x:.3f}"


# --------------------------------------------------------------------------- driver


def stability(
    ev: Evaluator,
    params: Mapping[str, Any] | None = None,
    *,
    period: PeriodArg = RESEARCH,
    centre: RunOutcome | None = None,
    workers: int = 1,
) -> StabilityResult:
    """Sweep the neighbourhood of `params` on `period` (default R) and assess it."""
    spec = ev.resolve(period)  # HoldoutError before anything is read or logged
    if period == RESEARCH:  # the store refuses reads past its data end (as walk-forward)
        period = (spec.start, min(spec.end, ev._store(ev.cfg).latest_session()))
    base = dict(params or {})
    strategy = ev.load(base)
    axes = axes_of(strategy)
    if not axes:
        return StabilityResult((), None, (), assess(None, (), None))
    centre_params = {a.name: a.values[a.centre] for a in axes}
    nbs = neighbours(axes)
    panel = panel_param_names(strategy)
    order = sorted(
        range(len(nbs)),
        key=lambda i: tuple(float(nbs[i].params[a.name]) for a in axes if a.name in panel),
    )  # stable sort: panel-sharing points adjacent, original order within a panel
    jobs = [RunJob({**base, **nbs[i].params}, period, SWEEP) for i in order]
    if centre is None:
        jobs.insert(0, RunJob({**base, **centre_params}, period, SWEEP))
    outs = ev.run_many(jobs, workers=workers)
    if centre is None:
        centre, outs = outs[0], outs[1:]
    c = SurfacePoint.of(centre, centre_params, {}, "centre")
    pts = tuple(
        SurfacePoint.of(o, nbs[i].params, nbs[i].steps, nbs[i].kind)
        for i, o in zip(order, outs, strict=True)
    )
    return StabilityResult(axes, c, pts, assess(c.sharpe, pts, sigma_sr_ann(centre)))


__all__ = [
    "Assessment",
    "Axis",
    "Neighbour",
    "StabilityResult",
    "SurfacePoint",
    "assess",
    "axes_of",
    "neighbours",
    "sigma_sr_ann",
    "stability",
]
