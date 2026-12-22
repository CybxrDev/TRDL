"""Known-factor attribution (D-098)."""

from __future__ import annotations

import datetime as dt
import io
import zipfile

import numpy as np
import polars as pl
import pytest

from trdl.config import Settings
from trdl.eval.factors import FACTORS, attribute, load_factors, parse
from trdl.eval.stats import alpha_newey_west

DAYS = [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(1500)]


def world() -> pl.DataFrame:
    rng = np.random.default_rng(3)
    cols = {n: rng.normal(0, 0.01, len(DAYS)) for n in FACTORS}
    return pl.DataFrame({"session": DAYS, **cols, "RF": np.full(len(DAYS), 0.0001)})


def run(f: pl.DataFrame, alpha: float, noise: float = 0.002) -> pl.DataFrame:
    e = np.random.default_rng(4).normal(0, noise, f.height)
    r = alpha + 0.5 * f["Mkt-RF"] + 0.8 * f["Mom"] + f["RF"] + pl.Series(e)
    return pl.DataFrame({"session": f["session"], "ret": r})


def test_repackaged_momentum_has_no_alpha_and_a_real_edge_does() -> None:
    f = world()
    fake, real = attribute(run(f, 0.0), f), attribute(run(f, 0.0005), f)
    assert fake is not None and real is not None
    assert fake.loadings["momentum"][0] == pytest.approx(0.8, abs=0.02)
    assert fake.loadings["market"][0] == pytest.approx(0.5, abs=0.02)
    assert abs(fake.t_alpha) < 2.5 and "momentum +0.79" in fake.line()
    assert real.alpha_ann == pytest.approx(0.126, abs=0.03) and real.t_alpha > 5


def test_same_estimator_as_the_spy_alpha() -> None:
    f = world().with_columns(pl.lit(0.0).alias("RF"))
    zero = f.with_columns(pl.lit(0.0).alias(n) for n in list(FACTORS)[1:])
    d = run(f, 0.0003)
    # duplicate-free check: only the market varies, so drop the empty columns by hand
    ref = alpha_newey_west(d["ret"].to_numpy(), f["Mkt-RF"].to_numpy())
    rng = np.random.default_rng(9)
    tiny = zero.with_columns(pl.Series(n, rng.normal(0, 1e-2, f.height)) for n in list(FACTORS)[1:])
    got = attribute(d, tiny)
    assert got is not None
    assert got.alpha_ann == pytest.approx(ref.alpha_ann, abs=0.02)
    assert got.loadings["market"][0] == pytest.approx(ref.beta, abs=0.03)


def test_unavailable_short_or_flat(settings: Settings) -> None:
    f = world()
    assert load_factors(settings) is None
    assert attribute(run(f, 0.0), None) is None
    assert attribute(run(f, 0.0).head(59), f) is None
    assert attribute(run(f, 0.0).with_columns(pl.lit(0.0).alias("ret")), f) is None
    part = attribute(run(f, 0.0), f.head(1000))
    assert part is not None and (part.n, part.n_sessions) == (1000, 1500)


def test_parse_french_zip() -> None:
    table = ",Mkt-RF,RF\n20200102,   0.50,  0.01\n20200103, -99.99, 0.01\n"
    text = f"Intro, with a comma\n\n{table}\nCopyright\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", text)
    got = parse(buf.getvalue())
    assert got.rows()[0] == (dt.date(2020, 1, 2), pytest.approx(0.005), pytest.approx(0.0001))
    assert got["Mkt-RF"][1] is None
