"""Event predicates and values: provider interface, shared semantics, test provider
(spec M2 §10, P-9; M4 spec §7).

Kinds and arguments (`args` mapping, as resolved by the compiler; omitted optional arguments
take the defaults below):

* `filed` (flag): `form` (str, required), `within` (int sessions ≥ 1, required), `items`
  (sequence of str — true if the filing lists **any** of them), `amended` (bool, default
  false). `form` matches the event's `form_base` (`8-K/A` → `8-K`); amended filings count only
  with `amended=true`.
* `insider_buy` / `insider_sell` (flag): `within` (required), `min_value` (dollars, default 0),
  `role` (`any|officer|director|ceo_cfo|officer_or_director`, default `any`), `min_insiders`
  (int ≥ 1, default 1), `exclude_planned` (bool, default false: drop events whose 10b5-1 flag
  is true; a null flag is kept). With `min_insiders = 1`: some event in the window has
  `value ≥ min_value` (when `min_value > 0` an event with null value does not qualify). With
  `min_insiders > 1`: at least that many distinct owners over the window's events and the
  window's summed value ≥ `min_value`.
* `insider_value` (value, dollars): `side` (`buy|sell`), `within`, `role` — Σ event value in
  the window (null values count 0); `insider_count` (value, number): distinct owners in the
  window. Both are **0** when no event is in the window and the sid is mapped to a CIK at t,
  **null** when the sid has no CIK mapping at t (provider's `mapped` intervals).
* `days_since_filed` (value, sessions): `form`, `items`, `amended`, `max` (default 252) —
  `sidx(t) − sidx(available)` of the latest matching event, null if none in the last `max`
  sessions (values 0 … max−1).

`within = N` ⇒ the window at (sid, t) holds the events with `available_session` among the last
N sessions of the data calendar incl. t, i.e. `sidx(t) − N < sidx(available) ≤ sidx(t)`.

Calendar placement: an `available_session` that is not a calendar session (weekend, missing
day) moves to the **next** calendar session (never earlier); after the last session the event
is dropped; **before the first calendar session** the event lies before every window (
warm-up filings must not pile up on the first data session).

Exactness: window sums use integer cents and integer owner counts (cumulative sums + backward
as-of joins), so results do not depend on float summation order.

* `sic` (value, number; M7 §2.1): `level` (4 | 3 | 2, default 4: `sic`,
  `floor(sic/10)`, `floor(sic/100)`), `hindsight_ok` (bool, default **false**, D-069 M-6). The
  4-digit SIC at t by the §2.1 as-of rule (`trdl.edgar.sic.sic_asof`): basis `pit` when a
  filing with `available_session ≤ t` gives it, else `hindsight` (a later filing's or today's
  SIC). `hindsight` values are null unless `hindsight_ok`; no CIK at t / nothing known → null.
  `sic_basis` (value, string): the basis per row (`pit` | `hindsight` | null), used by the
  compiler for the `sic_rows_*` data notes only.

**No lookahead contract.** The value at (sid, t) depends only on events with
`available_session ≤ t` (every join is a backward as-of on the session index). The provider
assigns `available_session` from the EDGAR acceptance timestamp (data rule 4, M4 §3.2).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import polars as pl

KINDS = ("filed", "insider_buy", "insider_sell")
VALUE_KINDS = ("insider_value", "insider_count", "days_since_filed")
SIC_KINDS = ("sic", "sic_basis")
SIC_DIVISOR = {4: 1, 3: 10, 2: 100}  # level → divisor (`sic`, `sic3`, `sic2`)
ROLES = ("any", "officer", "director", "ceo_cfo", "officer_or_director")
SIDES = ("buy", "sell")
MAX_WINDOW = 252  # spec M4 §7 (E303)
_INSIDER = {"within", "min_value", "role", "min_insiders", "exclude_planned"}
_ALLOWED_ARGS = {
    "filed": {"form", "within", "items", "amended"},
    "insider_buy": _INSIDER,
    "insider_sell": _INSIDER,
    "insider_value": {"side", "within", "role"},
    "insider_count": {"side", "within", "role"},
    "days_since_filed": {"form", "items", "amended", "max"},
}
_DEFAULTS: dict[str, Any] = {
    "items": (),
    "amended": False,
    "min_value": 0.0,
    "role": "any",
    "min_insiders": 1,
    "exclude_planned": False,
    "max": MAX_WINDOW,
}
_NEEDS = {
    "filed": "filed() needs SEC EDGAR data (milestone M4)",
    "insider_buy": "insider_buy() needs SEC Form 4 data (milestone M4)",
    "insider_sell": "insider_sell() needs SEC Form 4 data (milestone M4)",
}
_ROLE_COLS = {
    "officer": ["any_officer"],
    "director": ["any_director"],
    "ceo_cfo": ["ceo_cfo"],
    "officer_or_director": ["any_officer", "any_director"],
}
_BEFORE = -(10**9)  # session index of events before the first calendar session
_FORM_ALIASES = {"SCHEDULE 13D": "SC 13D", "SCHEDULE 13G": "SC 13G"}


class EventDataUnavailable(Exception):
    """No event data is loaded for this kind (CLI exit code 2 when EDGAR tables are absent)."""


@runtime_checkable
class EventProvider(Protocol):
    def flags(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        """Boolean flags aligned to `keys` (columns `sid`, `session`; one per row). Null means
        unknown (D-069 M-3: a session after the table's `data_end`), never "no event"; the
        DSL compiler propagates it.

        Contract: the flag at (sid, t) depends only on events whose `available_session` ≤ t.
        """
        ...


# ---- arguments -------------------------------------------------------------------------------


def _int_arg(kind: str, name: str, v: Any, lo: int, hi: int | None) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
        rng = f"{lo}..{hi}" if hi is not None else f"≥ {lo}"
        raise ValueError(f"{kind}(): `{name}` must be an integer number of sessions {rng}")
    return v


def resolve_args(kind: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """Validate `args` for `kind` and fill defaults."""
    if kind not in _ALLOWED_ARGS:
        raise ValueError(f"unknown event kind {kind!r}; expected one of {KINDS + VALUE_KINDS}")
    extra = set(args) - _ALLOWED_ARGS[kind]
    if extra:
        raise ValueError(f"{kind}(): unknown argument(s) {sorted(extra)}")
    out = {k: args.get(k, _DEFAULTS.get(k)) for k in _ALLOWED_ARGS[kind]}
    if "within" in out:
        if out["within"] is None:
            raise ValueError(f"{kind}(): `within` must be an integer number of sessions ≥ 1")
        out["within"] = _int_arg(kind, "within", out["within"], 1, None)
    if "max" in out:
        out["max"] = _int_arg(kind, "max", out["max"], 1, None)
    if "form" in out and not isinstance(out["form"], str):
        raise ValueError(f"{kind}(): `form` (string) is required")
    if "side" in out and out["side"] not in SIDES:
        raise ValueError(f"{kind}(): `side` must be one of {SIDES}")
    if "role" in out and out["role"] not in ROLES:
        raise ValueError(f"{kind}(): `role` must be one of {ROLES}")
    if "min_insiders" in out:
        out["min_insiders"] = _int_arg(kind, "min_insiders", out["min_insiders"], 1, None)
    if "min_value" in out:
        out["min_value"] = float(out["min_value"] if out["min_value"] is not None else 0.0)
    if "items" in out:
        out["items"] = tuple(str(i) for i in (out["items"] or ()))
    for b in ("amended", "exclude_planned"):
        if b in out:
            out[b] = bool(out[b])
    return out


def lookback(kind: str, args: Mapping[str, Any]) -> int:
    """Sessions of events (incl. t) that can affect the value at t."""
    a = resolve_args(kind, args)
    return int(a["max"] if kind == "days_since_filed" else a["within"])


def event_kind(kind: str, args: Mapping[str, Any]) -> str:
    """The stored event kind a query reads (`insider_value(side="buy")` → `insider_buy`)."""
    if kind in ("insider_value", "insider_count"):
        return f"insider_{args['side']}"
    if kind == "days_since_filed":
        return "filed"
    return kind


def sic_output(kind: str, args: Mapping[str, Any], resolved: pl.DataFrame) -> pl.Series:
    """`sic` / `sic_basis` from `resolved` (`sic`, `basis` per key row, `sic_asof` output).

    Strict by default (D-069 M-6): a `hindsight` SIC is null unless `hindsight_ok` is true."""
    if kind == "sic_basis":
        return resolved.get_column("basis").cast(pl.String).alias(kind)
    if kind != "sic":
        raise ValueError(f"unknown SIC kind {kind!r}; expected one of {SIC_KINDS}")
    extra = set(args) - {"level", "hindsight_ok"}
    if extra:
        raise ValueError(f"sic: unknown argument(s) {sorted(extra)}")
    level = args.get("level", 4)
    if isinstance(level, bool) or level not in SIC_DIVISOR:
        raise ValueError(f"sic: `level` must be one of {sorted(SIC_DIVISOR)}")
    ok = pl.col("basis") == "pit"
    if bool(args.get("hindsight_ok", False)):
        ok = ok | (pl.col("basis") == "hindsight")
    v = pl.col("sic").cast(pl.Int64) // SIC_DIVISOR[int(level)]
    return resolved.select(pl.when(ok).then(v).cast(pl.Float64).alias(kind)).to_series()


def form_base(form: str) -> str:
    base = form.strip().removesuffix("/A")
    return _FORM_ALIASES.get(base, base)


# ---- shared semantics ------------------------------------------------------------------------


class EventCalendar:
    """Session indexing on the data calendar + the semantic core shared by every provider."""

    def __init__(self, sessions: Sequence[dt.date] | pl.Series) -> None:
        cal = pl.Series("session", list(sessions), dtype=pl.Date).unique().sort()
        if cal.len() == 0:
            raise ValueError("empty session calendar")
        self.cal = cal

    def event_sidx(self, avail: pl.Series) -> pl.Series:
        """Calendar index of each `available_session` (next session if not one; `_BEFORE`
        before the first session; ≥ len after the last — callers drop those)."""
        avail = avail.cast(pl.Date)
        idx = self.cal.search_sorted(avail, side="left").cast(pl.Int64)
        first = self.cal[0]
        return (
            pl.DataFrame({"a": avail, "i": idx})
            .select(pl.when(pl.col("a") < first).then(pl.lit(_BEFORE)).otherwise(pl.col("i")))
            .to_series()
            .alias("_avail_sidx")
        )

    def key_sidx(self, keys: pl.DataFrame) -> pl.Series:
        s = keys.get_column("session").cast(pl.Date)
        idx = self.cal.search_sorted(s, side="left").cast(pl.Int64)
        hit = self.cal.gather(idx.clip(0, self.cal.len() - 1))
        if not (idx < self.cal.len()).all() or not (hit == s).all():
            raise ValueError("key session missing from the session calendar")
        return idx

    def place(self, events: pl.DataFrame) -> pl.DataFrame:
        """Add `_avail_sidx`, drop events after the last session."""
        sidx = self.event_sidx(events.get_column("available_session"))
        return events.with_columns(sidx).filter(pl.col("_avail_sidx") < self.cal.len())

    # -- selection
    @staticmethod
    def select(kind: str, a: Mapping[str, Any], ev: pl.DataFrame) -> pl.DataFrame:
        """Events of the stored kind matching the query's filters (not min_value)."""
        ev = ev.filter(pl.col("kind") == event_kind(kind, a))
        cols = set(ev.columns)
        if "form" in a:
            base = (
                pl.col("form_base")
                if "form_base" in cols
                else pl.col("form").str.strip_chars().str.replace(r"/A$", "").replace(_FORM_ALIASES)
            )
            ev = ev.filter(base == form_base(a["form"]))
            if not a.get("amended", False):
                amended = (
                    pl.col("amended") if "amended" in cols else pl.col("form").str.ends_with("/A")
                )
                ev = ev.filter(~amended.fill_null(False))
            if a.get("items"):
                hit = pl.col("items").list.eval(pl.element().is_in(list(a["items"]))).list.any()
                ev = ev.filter(hit.fill_null(False))
        role = a.get("role", "any")
        if role != "any":
            need = _ROLE_COLS[role]
            missing = [c for c in need if c not in cols]
            if missing and ev.height:
                raise ValueError(f"{kind}(role={role!r}): events lack columns {missing}")
            if missing:  # no events of this kind: nothing to filter
                return ev
            ev = ev.filter(pl.any_horizontal([pl.col(c).fill_null(False) for c in need]))
        if a.get("exclude_planned") and "planned" in cols:
            ev = ev.filter(~pl.col("planned").fill_null(False))
        return ev

    # -- primitives (keys frame has `_row`, `sid`, `_sidx`)
    def _keys(self, keys: pl.DataFrame) -> pl.DataFrame:
        return (
            keys.select(pl.col("sid").cast(pl.String))
            .with_columns(self.key_sidx(keys).alias("_sidx"))
            .with_row_index("_row")
        )

    @staticmethod
    def _asof(k: pl.DataFrame, right: pl.DataFrame, at: pl.Expr, cols: list[str]) -> pl.DataFrame:
        """For each key row, the right row with the largest `_avail_sidx ≤ at` (same sid)."""
        right = right.sort("_avail_sidx")
        out = (
            k.with_columns(at.alias("_at"))
            .sort("_at")
            .join_asof(
                right.select("sid", "_avail_sidx", *cols),
                left_on="_at",
                right_on="_avail_sidx",
                by="sid",
                strategy="backward",
                check_sortedness=False,
            )
            .sort("_row")
        )
        return out

    def _latest(self, k: pl.DataFrame, ev: pl.DataFrame) -> pl.Series:
        """`sidx(t) − sidx(latest event ≤ t)` per key (null if none)."""
        e = ev.select(pl.col("sid").cast(pl.String), "_avail_sidx").unique()
        j = self._asof(k, e, pl.col("_sidx"), [])
        return (j["_sidx"] - j["_avail_sidx"]).alias("_lag")

    def _window_sum(self, k: pl.DataFrame, ev: pl.DataFrame, col: str, n: int) -> pl.Series:
        """Σ `col` (Int64) over events with `sidx(t) − n < sidx(avail) ≤ sidx(t)`; 0 if none."""
        e = (
            ev.group_by(pl.col("sid").cast(pl.String), "_avail_sidx")
            .agg(pl.col(col).sum())
            .sort("sid", "_avail_sidx")
            .with_columns(pl.col(col).cum_sum().over("sid").alias("_cum"))
        )
        hi = self._asof(k, e, pl.col("_sidx"), ["_cum"])["_cum"].fill_null(0)
        lo = self._asof(k, e, pl.col("_sidx") - n, ["_cum"])["_cum"].fill_null(0)
        return hi - lo

    def _owners(self, k: pl.DataFrame, ev: pl.DataFrame, n: int) -> pl.Series:
        """Distinct owners over the window (exact: merged activity intervals per owner)."""
        if "owners" in ev.columns:
            ow = ev.select(pl.col("sid").cast(pl.String), "_avail_sidx", pl.col("owners"))
        else:  # no owner identity: every event row is its own owner
            ow = ev.with_row_index("_i").select(
                pl.col("sid").cast(pl.String), "_avail_sidx",
                pl.concat_list(pl.format("_ev{}", pl.col("_i"))).alias("owners"),
            )  # fmt: skip
        ow = (
            ow.explode("owners")
            .drop_nulls("owners")
            .unique(["sid", "owners", "_avail_sidx"])
            .sort("sid", "owners", "_avail_sidx")
        )
        gap = pl.col("_avail_sidx").diff().over("sid", "owners")
        nxt = pl.col("_avail_sidx").shift(-1).over("sid", "owners")
        ow = ow.with_columns(
            (gap.is_null() | (gap >= n)).alias("_start"),
            (nxt.is_null() | ((nxt - pl.col("_avail_sidx")) >= n)).alias("_last"),
        )
        deltas = pl.concat(
            [
                ow.filter("_start").select("sid", "_avail_sidx", pl.lit(1, pl.Int64).alias("_d")),
                ow.filter("_last").select(
                    "sid",
                    (pl.col("_avail_sidx") + n).alias("_avail_sidx"),
                    pl.lit(-1, pl.Int64).alias("_d"),
                ),  # fmt: skip
            ]
        )
        e = (
            deltas.group_by("sid", "_avail_sidx")
            .agg(pl.col("_d").sum())
            .sort("sid", "_avail_sidx")
            .with_columns(pl.col("_d").cum_sum().over("sid").alias("_cum"))
        )
        return self._asof(k, e, pl.col("_sidx"), ["_cum"])["_cum"].fill_null(0)

    @staticmethod
    def _cents(ev: pl.DataFrame) -> pl.DataFrame:
        v = pl.col("value") if "value" in ev.columns else pl.lit(None, pl.Float64)
        return ev.with_columns((v * 100).round(0).fill_null(0).cast(pl.Int64).alias("_cents"))

    def _mapped(
        self, k: pl.DataFrame, keys: pl.DataFrame, mapped: pl.DataFrame | None
    ) -> pl.Series:
        if mapped is None:
            return pl.Series([True] * k.height, dtype=pl.Boolean)
        kk = k.with_columns(keys.get_column("session").cast(pl.Date).alias("_s"))
        m = mapped.select(pl.col("sid").cast(pl.String), "start", "end")
        hit = (
            kk.select("_row", "sid", "_s")
            .join(m, on="sid", how="inner")
            .filter(
                (pl.col("start").is_null() | (pl.col("start") <= pl.col("_s")))
                & (pl.col("end").is_null() | (pl.col("_s") <= pl.col("end")))
            )
            .select("_row")
            .unique()
            .with_columns(pl.lit(True).alias("_m"))
        )
        return kk.join(hit, on="_row", how="left").sort("_row")["_m"].fill_null(False)

    # -- public core
    def flags(self, kind: str, args: Mapping[str, Any], events: pl.DataFrame,
              keys: pl.DataFrame) -> pl.Series:  # fmt: skip
        """`events` already placed (`place`)."""
        if kind not in KINDS:
            raise ValueError(f"unknown event kind {kind!r}; expected one of {KINDS}")
        a = resolve_args(kind, args)
        n = a["within"]
        k = self._keys(keys)
        ev = self.select(kind, a, events)
        if kind != "filed" and a["min_insiders"] > 1:
            ev = self._cents(ev)
            total = self._window_sum(k, ev, "_cents", n)
            owners = self._owners(k, ev, n)
            need = int(round(a["min_value"] * 100))
            f = (owners >= a["min_insiders"]) & (total >= need)
        else:
            if kind != "filed" and a["min_value"] > 0:
                ev = ev.filter(pl.col("value") >= a["min_value"])
            lag = self._latest(k, ev)
            f = (lag < n).fill_null(False)
        return f.alias(kind)

    def values(self, kind: str, args: Mapping[str, Any], events: pl.DataFrame,
               keys: pl.DataFrame, mapped: pl.DataFrame | None = None) -> pl.Series:  # fmt: skip
        if kind not in VALUE_KINDS:
            raise ValueError(f"unknown event value kind {kind!r}; expected one of {VALUE_KINDS}")
        a = resolve_args(kind, args)
        k = self._keys(keys)
        ev = self.select(kind, a, events)
        if kind == "days_since_filed":
            lag = self._latest(k, ev)
            out = pl.DataFrame({"l": lag}).select(
                pl.when(pl.col("l") < a["max"]).then(pl.col("l")).cast(pl.Float64)
            )
            return out.to_series().alias(kind)
        n = a["within"]
        if kind == "insider_value":
            raw = self._window_sum(k, self._cents(ev), "_cents", n).cast(pl.Float64) / 100.0
        else:
            raw = self._owners(k, ev, n).cast(pl.Float64)
        ok = self._mapped(k, keys, mapped)
        return (
            pl.DataFrame({"v": raw, "m": ok})
            .select(pl.when(pl.col("m")).then(pl.col("v")))
            .to_series()
            .cast(pl.Float64)
            .alias(kind)
        )


def _check(kind: str, args: Mapping[str, Any]) -> int:
    """Backward-compatible validator: returns `within` of a flag kind."""
    return int(resolve_args(kind, args)["within"])


class NullEventProvider:
    """Default provider: no event data. Raises `EventDataUnavailable` when a rule needs events
    (the compiler calls `flags`/`values` while preparing the strategy, so the rule fails at
    prepare)."""

    def flags(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        raise EventDataUnavailable(_NEEDS.get(kind, f"{kind}() needs event data (milestone M4)"))

    def values(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        raise EventDataUnavailable(f"{kind}() needs SEC EDGAR data (milestone M4)")


def _own_parts(parts: pl.Series, own: pl.Series) -> pl.Series:
    """`parts` (list of `value, ref_date, ref_sid` structs) with `ref_sid` = the row's sid."""
    df = pl.DataFrame({"parts": parts, "_own": own}).with_row_index("_i")
    x = df.filter(pl.col("parts").is_not_null()).explode("parts").unnest("parts")
    packed = x.group_by("_i", maintain_order=True).agg(
        pl.struct("value", "ref_date", pl.col("_own").alias("ref_sid")).alias("parts")
    )
    return (
        df.select("_i").join(packed, on="_i", how="left", maintain_order="left")
        .get_column("parts").cast(parts.dtype)
    )  # fmt: skip


class InMemoryEventProvider:
    """Events held in a DataFrame; used by tests and to pin down the semantics.

    `events` columns: `sid`, `kind` (`filed`, `insider_buy`, `insider_sell`),
    `available_session` (Date), plus attributes as needed: `form` (str), `form_base`,
    `amended` (bool), `items` (list[str]), `value` (float), `owners` (list[str]),
    `any_officer`, `any_director`, `ceo_cfo`, `planned` (bool). Missing `form_base`/`amended`
    are derived from `form`; missing `owners` ⇒ each event row is its own owner. `sessions` is
    the data calendar. `mapped` (`sid, start, end`, inclusive, null = open) gives the sid→CIK
    mapping intervals for the null-vs-0 rule of `insider_value`/`insider_count`; None ⇒
    every sid counts as mapped.

    SIC: `sic_history` (`cik, sic, available_session`, `sic_history.parquet` rows) and
    `sic_now` (`cik, sic`: today's SIC, the hindsight fallback) enable the `sic` kinds;
    `ciks` (`sid, cik, start, end`, inclusive, null = open) maps sids to CIKs, None ⇒ cik = sid.
    Without `sic_history` and `sic_now`, `sic` raises `EventDataUnavailable`.

    XBRL: `xbrl` holds `xbrl_values.parquet`-shaped rows (`cik, key, basis, years_ago,
    available_session, value, period_end`), mapped through `ciks` like SIC (None ⇒ cik =
    sid). It serves the fundamental `values` kinds and `values_dated` (`shares_outstanding`,
    `eps`) with the same reader as `EdgarEventProvider` (`edgar.provider.xbrl_dated`);
    `ref_sid` is the key's own sid. `xbrl_facts` (`xbrl_facts.parquet`-shaped rows) gives
    per-share values their summed facts with each fact's filing session (`xbrl.pit_parts`,
    D-079); without it a per-share value is one fact dated at its `xbrl` row.
    """

    def __init__(
        self,
        events: pl.DataFrame,
        sessions: Sequence[dt.date] | pl.Series,
        mapped: pl.DataFrame | None = None,
        *,
        sic_history: pl.DataFrame | None = None,
        sic_now: pl.DataFrame | None = None,
        ciks: pl.DataFrame | None = None,
        xbrl: pl.DataFrame | None = None,
        xbrl_facts: pl.DataFrame | None = None,
        short_interest: pl.DataFrame | None = None,
    ) -> None:
        self._short = short_interest  # `trdl.data.short_interest.SCHEMA` rows (D-097)
        self._xbrl = xbrl
        self._facts = xbrl_facts
        self._core = EventCalendar(sessions)
        self._events = self._core.place(events.with_columns(pl.col("sid").cast(pl.String)))
        self._mapped = mapped
        self._sic = (sic_history, sic_now)
        self._ciks = ciks

    def flags(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        return self._core.flags(kind, args, self._events, keys)

    def values(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        if kind in SIC_KINDS:
            return self._sic_values(kind, args, keys)
        if kind in ("short_interest", "days_to_cover"):
            from trdl.data.short_interest import lookup

            return lookup(self._short_rows(), keys).get_column(kind)
        if kind in ("fundamental", "balance", "shares_outstanding", "eps"):
            return self.values_dated(kind, args, keys, _kinds=None).get_column("value")
        return self._core.values(kind, args, self._events, keys, self._mapped)

    def values_dated(
        self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame, *,
        _kinds: tuple[str, ...] | None = ("shares_outstanding", "eps"),
    ) -> pl.DataFrame:  # fmt: skip
        """`value, ref_date, ref_sid, ref_tol_days` per key (see `edgar.provider.xbrl_dated`)."""
        from trdl.edgar.provider import _per_share, _years_ago, fundamental_spec, xbrl_dated
        from trdl.edgar.xbrl import pit_parts

        if kind == "short_interest":
            from trdl.data.short_interest import dated

            return dated(self._short_rows(), keys)
        if _kinds is not None and kind not in _kinds:
            raise ValueError(f"unknown dated kind {kind!r}; expected one of {_kinds}")
        if self._xbrl is None:
            raise EventDataUnavailable(f"{kind}() needs XBRL values")
        key, basis = fundamental_spec(kind, args)
        cik_of = self._cik_rows(keys).filter(pl.col("cik").is_not_null())
        parts = pit_parts(self._facts) if self._facts is not None and _per_share(key) else None
        out = xbrl_dated(self._xbrl, keys, cik_of, key, basis, _years_ago(kind, args), parts=parts)
        own = keys.get_column("sid").cast(pl.String)
        return out.with_columns(
            pl.when(pl.col("value").is_not_null()).then(own).alias("ref_sid"),
            _own_parts(out.get_column("parts"), own),
        )

    def _short_rows(self) -> pl.DataFrame:
        if self._short is None:
            raise EventDataUnavailable("no short interest given")
        return self._short

    def _cik_rows(self, keys: pl.DataFrame) -> pl.DataFrame:
        """`_row, cik` per key row (null when unmapped): `ciks` intervals, else cik = sid."""
        k = keys.select(pl.col("sid").cast(pl.String), pl.col("session").cast(pl.Date))
        k = k.with_row_index("_row")
        if self._ciks is None:
            return k.select("_row", pl.col("sid").alias("cik"))
        iv = self._ciks.select(pl.col("sid").cast(pl.String), pl.col("cik").cast(pl.String),
                               "start", "end")  # fmt: skip
        hit = (
            k.join(iv, on="sid", how="inner")
            .filter(
                (pl.col("start").is_null() | (pl.col("start") <= pl.col("session")))
                & (pl.col("end").is_null() | (pl.col("session") <= pl.col("end")))
            )
            .group_by("_row")
            .agg(pl.col("cik").min())
        )
        return k.select("_row").join(hit, on="_row", how="left").sort("_row")

    def _sic_values(self, kind: str, args: Mapping[str, Any], keys: pl.DataFrame) -> pl.Series:
        from trdl.edgar.sic import sic_asof  # lazy: dsl does not depend on edgar at import

        hist, now = self._sic
        if hist is None and now is None:
            raise EventDataUnavailable("sic needs edgar/sic_history.parquet or companies SIC")
        empty_h = pl.DataFrame(
            schema={"cik": pl.String, "sic": pl.Int32, "available_session": pl.Date}
        )
        empty_c = pl.DataFrame(schema={"cik": pl.String, "sic": pl.String})
        kc = pl.DataFrame(
            {"session": keys.get_column("session").cast(pl.Date),
             "cik": self._cik_rows(keys).get_column("cik")}
        )  # fmt: skip
        resolved = sic_asof(
            hist if hist is not None else empty_h, now if now is not None else empty_c, kc
        )
        return sic_output(kind, args, resolved)


__all__ = [
    "KINDS",
    "MAX_WINDOW",
    "ROLES",
    "SIC_DIVISOR",
    "SIC_KINDS",
    "SIDES",
    "VALUE_KINDS",
    "EventCalendar",
    "EventDataUnavailable",
    "EventProvider",
    "InMemoryEventProvider",
    "NullEventProvider",
    "event_kind",
    "lookback",
    "resolve_args",
    "sic_output",
]
