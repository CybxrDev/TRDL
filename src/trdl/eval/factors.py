"""Known-factor attribution for reports (D-098): informational, never a pass criterion.

Regresses a run's daily return minus the T-bill rate on Fama-French market, size, value,
profitability and investment plus momentum (Newey-West, same lags as the SPY alpha). It answers
"is this just a known effect?": a real SPY alpha that disappears here is a repackaged factor.
The files are today's revision of the factors, which is why nothing is judged on them.
"""

from __future__ import annotations

import dataclasses
import functools
import io
import math
import re
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import polars as pl

from trdl.config import Settings
from trdl.eval import stats as st

FACTORS = {"Mkt-RF": "market", "SMB": "size", "HML": "value", "RMW": "profitability",
           "CMA": "investment", "Mom": "momentum"}  # fmt: skip
MIN_SESSIONS = 60
MISSING = -99.0  # the files write -99.99 or -999


@dataclasses.dataclass(frozen=True)
class FactorResult:
    alpha_ann: float
    t_alpha: float
    loadings: Mapping[str, tuple[float, float]]  # factor -> (beta, t)
    r2: float
    n: int
    n_sessions: int  # sessions of the run (n < n_sessions: factor data missing)
    lags: int

    def line(self) -> str:
        big = [f"{k} {b:+.2f} (t {t:.1f})" for k, (b, t) in self.loadings.items() if abs(t) >= 2]
        return (
            f"vs known factors (FF5 + momentum, returns over T-bills, n={self.n} of "
            f"{self.n_sessions}): α {self.alpha_ann * 100:.1f}%/yr, t(α) {self.t_alpha:.2f}, "
            f"R² {self.r2:.2f}; loadings with |t| ≥ 2: {', '.join(big) or 'none'} "
            "(informational, D-098)"
        )


def parse(zipped: bytes) -> pl.DataFrame:
    """The daily table of a French-library zip: `session` + its columns, as decimals."""
    with zipfile.ZipFile(io.BytesIO(zipped)) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    head = next(i for i, x in enumerate(lines) if x.startswith(","))
    names = [x.strip() for x in lines[head].split(",")[1:]]
    rows = []
    for x in lines[head + 1 :]:
        if not re.match(r"\s*\d{8}\s*,", x):
            break
        rows.append([p.strip() for p in x.split(",")])
    df = pl.DataFrame(rows, schema=["session", *names], orient="row")
    num = [pl.col(c).cast(pl.Float64) for c in names]
    return df.select(
        pl.col("session").str.to_date("%Y%m%d"),
        *(pl.when(c > MISSING).then(c / 100).alias(n) for c, n in zip(num, names, strict=True)),
    )


@functools.lru_cache(maxsize=2)
def _load(ff5: Path, mom: Path, _stamp: tuple[int, int]) -> pl.DataFrame:
    return parse(ff5.read_bytes()).join(parse(mom.read_bytes()), on="session").drop_nulls()


def load_factors(settings: Settings) -> pl.DataFrame | None:
    """Daily factors, or None when `scripts/acquire/free_sync.py` has not fetched them."""
    d = settings.data_dir / "raw_api" / "french"
    ff5, mom = d / "ff5_daily.zip", d / "mom_daily.zip"
    if not (ff5.is_file() and mom.is_file()):
        return None
    return _load(ff5, mom, (ff5.stat().st_mtime_ns, mom.stat().st_mtime_ns))


def attribute(daily: pl.DataFrame, factors: pl.DataFrame | None) -> FactorResult | None:
    """`daily`: `session, ret`. None without factors, under `MIN_SESSIONS` or for a flat run."""
    if factors is None:
        return None
    own = daily.select("session", "ret").drop_nulls()
    j = own.join(factors, on="session", how="inner").sort("session")
    if j.height < MIN_SESSIONS or not own["ret"].std():
        return None
    y = (j["ret"] - j["RF"]).to_numpy()
    x = np.column_stack([np.ones(j.height), j.select(list(FACTORS)).to_numpy()])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    se = np.sqrt(np.maximum(np.diag(st.newey_west_cov(x, resid, st.NW_LAGS)), 0.0))
    t = [float(c / s) if s > 0 else math.nan for c, s in zip(coef, se, strict=True)]
    return FactorResult(
        alpha_ann=float(coef[0]) * st.ANNUALISATION,
        t_alpha=t[0],
        loadings=dict(zip(FACTORS.values(), zip(map(float, coef[1:]), t[1:], strict=True),
                          strict=True)),
        r2=float(1 - resid.var() / y.var()),
        n=j.height,
        n_sessions=own.height,
        lags=st.NW_LAGS,
    )  # fmt: skip


def attribution(settings: Settings, daily: pl.DataFrame) -> FactorResult | None:
    return attribute(daily, load_factors(settings))
