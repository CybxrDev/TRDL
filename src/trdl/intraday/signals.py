"""Time-bounded signal inputs. Execution prices live in a separate table."""

from __future__ import annotations

import math
import re
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import polars as pl

from trdl.hashing import sha256_json

WINDOWS = (5, 15, 30)
FEATURES = {
    "price",
    "pre_volume",
    "pre_fraction",
    "pre_return",
    "gap",
    "intraday",
    "relative",
    "volume_fraction",
    "burst",
    "vwap",
    "vwap_deviation",
    "last_30",
    "range_position",
    "spy_return",
    "range_pct",
    *(
        f"{key}_{n}"
        for n in WINDOWS
        for key in ("opening_high", "opening_low", "first", "breakout", "breakdown")
    ),
}
MODEL_INPUTS = (
    "gap",
    "intraday",
    "relative",
    "volume_fraction",
    "pre_fraction",
    "burst",
    "vwap_deviation",
    "range_position",
    "range_pct",
)


def offset(text: str) -> int:
    if not isinstance(text, str) or not re.fullmatch(r"[0-2]\d:[0-5]\d", text):
        raise ValueError("expected HH:MM in New York time")
    return int(text[:2]) * 60 + int(text[3:]) - 570


def clock(minute: int) -> str:
    h, m = divmod(minute + 570, 60)
    return f"{h:02d}:{m:02d}"


@dataclass(frozen=True)
class Rule:
    name: str
    signal: str
    exit: str
    rank: str
    direction: str = "long"
    order: str = "desc"
    positions: int = 5
    fraction: float = 0.1
    minimum: dict[str, float] = field(default_factory=dict)
    maximum: dict[str, float] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Rule:
        try:
            return cls(**tomllib.loads(path.read_text(encoding="utf-8")))
        except TypeError as error:
            raise ValueError(f"invalid intraday rule: {error}") from error

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not re.fullmatch(
            "[A-Za-z][A-Za-z0-9_]{0,62}", self.name
        ):
            raise ValueError("name must be an identifier")
        if not 5 <= self.cutoff < self.enter < self.leave < 390:
            raise ValueError(
                "need 09:35 or later signal, one minute latency, then exit before 16:00"
            )
        if self.direction not in ("long", "short") or self.order not in ("asc", "desc"):
            raise ValueError("expected long/short and asc/desc")
        if type(self.positions) is not int or not 1 <= self.positions <= 100:
            raise ValueError("positions must be an integer from 1 to 100")
        if type(self.fraction) not in (float, int) or not 0 < self.fraction * self.positions <= 1:
            raise ValueError("fraction must be positive with gross allocation at most one")
        if not isinstance(self.rank, str) or self.rank not in FEATURES | {"ridge"}:
            raise ValueError("unknown rank feature")
        for limits in (self.minimum, self.maximum):
            if not isinstance(limits, dict):
                raise ValueError("minimum/maximum must be tables")
            for key, value in limits.items():
                if (
                    key not in FEATURES
                    or type(value) not in (float, int)
                    or not math.isfinite(value)
                ):
                    raise ValueError(f"invalid threshold for {key}")
        for key in {*self.minimum, *self.maximum, self.rank}:
            if self.minimum.get(key, -math.inf) > self.maximum.get(key, math.inf):
                raise ValueError(f"inverted thresholds for {key}")
            if key.endswith(("_30", "_15", "_5")) and int(key.rsplit("_", 1)[1]) > self.cutoff:
                raise ValueError(f"{key} unavailable at {self.signal}")
            if key in ("burst", "ridge") and self.cutoff <= 5:
                raise ValueError(f"{key} requires more than 5 completed minutes")

    @property
    def cutoff(self) -> int:
        return offset(self.signal)

    @property
    def enter(self) -> int:
        return self.cutoff + 1

    @property
    def leave(self) -> int:
        return offset(self.exit)

    @property
    def body(self) -> dict:
        values = asdict(self)
        del values["name"]
        return values

    @property
    def digest(self) -> str:
        return sha256_json(self.body)


def _clean(data: pl.DataFrame) -> pl.DataFrame:
    o, h, low, c, v = map(pl.col, ("open", "high", "low", "close", "volume"))
    return (
        data.filter(
            pl.all_horizontal([x.is_finite() & (x > 0) for x in (o, h, low, c, v)])
            & (h >= pl.max_horizontal(o, c))
            & (low <= pl.min_horizontal(o, c))
        )
        .sort("ticker", "minute")
        .with_columns(typical=(h + low + c) / 3)
    )


def snapshot(minutes: pl.DataFrame, universe: list[dict], cutoff: int) -> pl.DataFrame:
    """Features as of 09:30+cutoff, exclusive. No later bar or execution data used."""
    if not 5 <= cutoff <= 390:
        raise ValueError("snapshot outside regular hours")
    i = pl.col("minute")
    prefix = _clean(minutes.filter((i >= -330) & (i < cutoff)))
    o, h, low, c, v = map(pl.col, ("open", "high", "low", "close", "volume"))
    pre = (
        prefix.filter(i < 0)
        .group_by("ticker")
        .agg(pre_volume=v.sum(), pre_return=c.last() / o.first() - 1)
    )
    fields = {}
    for n in WINDOWS:
        complete = (i < n).sum() == n
        fields[f"opening_high_{n}"] = pl.when(complete).then(h.filter(i < n).max())
        fields[f"opening_low_{n}"] = pl.when(complete).then(low.filter(i < n).min())
        fields[f"first_{n}"] = pl.when(complete).then(c.filter(i == n - 1).first() / o.first() - 1)
    rth = (
        prefix.filter(i >= 0)
        .group_by("ticker")
        .agg(
            **fields,
            begin=i.first(),
            end=i.last(),
            observed=i.len(),
            price=c.last(),
            start_price=o.first(),
            hi=h.max(),
            lo=low.min(),
            last_30=c.last() / o.filter(i == cutoff - 30).first() - 1,
            vol=v.sum(),
            vwap=(v * pl.col("typical")).sum() / v.sum(),
            burst=pl.when(v.filter(i < cutoff - 5).sum() > 0).then(
                v.filter(i >= cutoff - 5).sum()
                * (cutoff - 5)
                / (5 * v.filter(i < cutoff - 5).sum())
            ),
            intraday=c.last() / o.first() - 1,
        )
        .filter(
            (pl.col("begin") == 0)
            & (pl.col("end") == cutoff - 1)
            & (pl.col("observed") >= 0.9 * cutoff)
        )
    )
    spy = rth.filter(pl.col("ticker") == "SPY")["intraday"]
    price = pl.col("price")
    hi, lo = pl.col("hi"), pl.col("lo")
    prior = pl.DataFrame(
        universe,
        schema={
            "ticker": pl.String,
            "sid": pl.String,
            "previous": pl.Float64,
            "mdv": pl.Float64,
            "adv": pl.Float64,
        },
    )
    return (
        rth.join(prior.filter(pl.col("ticker") != "SPY"), on="ticker")
        .join(pre, on="ticker", how="left")
        .with_columns(
            pre_volume=pl.col("pre_volume").fill_null(0.0),
            spy_return=pl.lit(spy[0] if len(spy) == 1 else None, dtype=pl.Float64),
        )
        .with_columns(
            gap=pl.col("start_price") / pl.col("previous") - 1,
            relative=pl.col("intraday") - pl.col("spy_return"),
            volume_fraction=pl.col("vol") / pl.col("adv"),
            pre_fraction=pl.col("pre_volume") / pl.col("adv"),
            range_position=pl.when(hi > lo).then((price - lo) / (hi - lo)),
            range_pct=(hi - lo) / price,
            vwap_deviation=price / pl.col("vwap") - 1,
            **{f"breakout_{n}": price / pl.col(f"opening_high_{n}") - 1 for n in WINDOWS},
            **{f"breakdown_{n}": price / pl.col(f"opening_low_{n}") - 1 for n in WINDOWS},
        )
        .select("sid", "ticker", "previous", "mdv", "adv", *sorted(FEATURES))
        .sort("sid")
    )


def execution(minutes: pl.DataFrame, enter: int, leave: int) -> pl.DataFrame:
    """An unfilled entry expires. An exit waits for the first liquid minute."""
    valid = _clean(minutes.filter(pl.col("minute") >= enter))
    cols = ("open", "typical", "volume", "minute")
    start = valid.filter(pl.col("minute") == enter).select(
        "ticker", *(pl.col(c).alias("entry_" + c) for c in cols)
    )
    end = (
        valid.filter(pl.col("minute") >= leave)
        .group_by("ticker")
        .agg(*(pl.col(c).first().alias("exit_" + c) for c in cols))
    )
    return start.join(end, on="ticker", how="left")
