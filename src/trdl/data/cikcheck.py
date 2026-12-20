"""Shared CIK identity checks (D-076; moved from `edgar.delist`, delisting classifier follow-up).

The vendor's CIK for a security is sometimes another registrant's (a dead ticker mapped to a
live company: SNI -> Energy Focus, ALXN -> Vanda, YHOO -> FieldPoint). These helpers compare a
security's name with the SEC registrant names of a CIK (current + dated former names,
`edgar/companies.parquet`) and use the CIK's filing activity:

- `normalize_name` / `names_match`: comparable company names (legal suffixes and share-class
  descriptors dropped; strict = equal, loose = also prefixes / abbreviations / fuzzy, used only
  to *validate* a given CIK);
- `sec_names`, `name_index`, `resolve_by_name`: find the unique active CIK whose exact
  (normalised) name was in use at a date;
- `validate_sid_ciks`: one verdict per `(sid, vendor CIK)` over the sid's lifetime (used by
  `data.identity` to fix `securities.cik` / `security_attrs.cik`, hence `cik_sid` and every
  EDGAR consumer).

Names and filing activity are identity data (who the security is), not outcome data, so using
SEC's name history is not lookahead (D-076). Ambiguous => null CIK (no events), never guessed.
Deterministic: pure functions, sorted iteration.
"""

from __future__ import annotations

import bisect
import datetime as dt
import difflib
import re
from collections.abc import Callable, Iterable, Mapping, Sequence

import polars as pl

NAME_SLACK_DAYS = 30  # an SEC name interval counts if it covers the date +- this


_LEGAL = frozenset({
    "inc", "incorporated", "corp", "corporation", "co", "company", "cos", "companies", "ltd",
    "limited", "plc", "lp", "llc", "lc", "sa", "nv", "ag", "se", "the", "new", "de", "md",
    "del", "and", "of", "sab", "cv",
})  # fmt: skip
_DESCRIPTOR = frozenset({
    "common", "class", "ordinary", "depositary", "depository", "shares", "share", "stock",
    "units", "unit", "ads", "adr", "sponsored", "series", "cl", "com", "sub", "voting",
    "pred", "ex", "when", "issued",
})  # fmt: skip
_CANON = {
    "hldgs": "holdings", "hldg": "holdings", "hld": "holdings", "holding": "holdings",
    "intl": "international", "internatl": "international", "int": "international",
    "mgmt": "management", "mgt": "management", "natl": "national", "bncp": "bancorp",
    "ptr": "partners", "ptrs": "partners", "partrs": "partners", "ptnrs": "partners",
    "parters": "partners", "engy": "energy", "ins": "insurance", "grp": "group",
    "tr": "trust", "trst": "trust", "fd": "fund", "fnd": "fund", "svcs": "services",
    "bros": "brothers", "tech": "technologies", "technology": "technologies",
    "acquisiton": "acquisition", "acquistion": "acquisition", "aquisition": "acquisition",
    "fin": "financial", "finl": "financial", "pharma": "pharmaceuticals",
}  # fmt: skip
_GENERIC = frozenset({
    "american", "first", "china", "global", "united", "national", "international", "general",
    "new", "great", "north", "south", "east", "west", "western", "eastern", "southern",
    "northern", "pacific", "atlantic", "us", "usa", "community", "capital", "bank", "energy",
    "acquisition", "health", "royal", "financial", "investment", "trust", "fund", "group",
})  # fmt: skip
_STATE_TAG = re.compile(r"[/\\][a-z.]{1,6}(?:/|$)")  # SEC "/DE/", "INC/DE", "\\NEW"
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
MIN_PREFIX_CHARS = 6
MIN_FUZZY_RATIO = 0.8
MIN_FUZZY_FIRST = 0.7
MIN_TOKEN_JACCARD = 0.6


def normalize_name(name: str | None) -> str:
    """Comparable form of a company name (space-separated tokens): lower case, SEC `/DE/`
    tags removed, share-class descriptors (from the first descriptor word on) cut, common
    abbreviations expanded (`_CANON`), legal-form words (`_LEGAL`) dropped after the first
    token. `""` if nothing is left."""
    if not name:
        return ""
    s = _STATE_TAG.sub(" ", name.lower().replace("&", " and ").replace("'", ""))
    s = s.replace("l.p.", "lp").replace("n.v.", "nv").replace("s.a.", "sa")
    toks = [t for t in _NON_ALNUM.split(s) if t]
    for i, t in enumerate(toks):
        if i > 0 and (t in _DESCRIPTOR or (t == "american" and i + 1 < len(toks)
                                           and toks[i + 1] in _DESCRIPTOR)):  # fmt: skip
            toks = toks[:i]
            break
    while toks and toks[0] == "the":
        toks.pop(0)
    toks = [_CANON.get(t, t) for t in toks]
    return " ".join(t for i, t in enumerate(toks) if i == 0 or t not in _LEGAL)


def compact(n: str) -> str:
    return n.replace(" ", "")


def _concat_of(s: str, toks: Sequence[str]) -> bool:
    """`s` == all of `toks` concatenated in some order (≥ 2 tokens)."""
    if len(toks) < 2 or len(s) != sum(map(len, toks)):
        return False

    def go(rest: str, left: tuple[str, ...]) -> bool:
        if not left:
            return not rest
        for i, t in enumerate(left):
            if (
                t not in left[:i]
                and rest.startswith(t)
                and go(rest[len(t) :], left[:i] + left[i + 1 :])
            ):
                return True
        return False

    return go(s, tuple(toks))


def names_match(a: str, b: str, *, loose: bool) -> bool:
    """Same company name? Strict: equal compact normalised names or the same words in another
    order (used to *find* a CIK by name). `loose` (used to *validate* a vendor CIK, where a
    wrong pairing is an unrelated company), on the distinctive words only (`_GENERIC`
    dropped; none left => no match): also one compact name a prefix of the other
    (shorter ≥ `MIN_PREFIX_CHARS`), each word of the shorter list a prefix of the other's
    word at the same place (first word ≥ 3 letters), word-set Jaccard ≥ `MIN_TOKEN_JACCARD`,
    a `difflib` ratio ≥ `MIN_FUZZY_RATIO` with similar first words (≥ `MIN_FUZZY_FIRST`;
    typos, abbreviations; "Alexion Pharmaceuticals" ≠ "Vanda Pharmaceuticals"), or the same
    first word (≥ 4 letters: renames such as "Michaels Stores" → "Michaels
    Companies"). D-076 additions (loose): one compact name is the other's words concatenated
    in some order ("CR Bard" ~ "Bard C R", "JB Hunt …" ~ "Hunt J B …"), or the shorter
    distinctive word list (≥ 2 words, ≥ `MIN_PREFIX_CHARS` letters) appears as a contiguous
    run in the longer ("PT Telekomunikasi Indonesia" ~ "Perusahaan Perseroan … PT
    Telekomunikasi Indonesia Tbk")."""
    if not a or not b:
        return False
    ca, cb = compact(a), compact(b)
    ta, tb = a.split(), b.split()
    if ca == cb or sorted(ta) == sorted(tb):  # word order: "L S Starrett" / "Starrett L S"
        return True
    if not loose:
        return False
    if _concat_of(ca, tb) or _concat_of(cb, ta):
        return True
    # the loose rules compare only distinctive (non-generic) words: "First National Bank
    # Alaska" vs "… Omaha" or "American Capital" vs "American Capital Agency" must not match
    ta = [t for t in ta if t not in _GENERIC]
    tb = [t for t in tb if t not in _GENERIC]
    if not ta or not tb:
        return False
    ca, cb = "".join(ta), "".join(tb)
    short, long_ = sorted((ca, cb), key=len)
    if len(short) >= MIN_PREFIX_CHARS and long_.startswith(short):
        return True
    st, lt = sorted((ta, tb), key=len)
    if len(st[0]) >= 3 and all(y.startswith(x) for x, y in zip(st, lt, strict=False)):
        return True  # word-wise prefix / abbreviation: "PHI" ~ "PHI Group", "Alum" ~ "Aluminum"
    if (
        len(st) >= 2
        and len("".join(st)) >= MIN_PREFIX_CHARS
        and any(lt[i : i + len(st)] == st for i in range(len(lt) - len(st) + 1))
    ):
        return True
    sa, sb = set(ta), set(tb)
    if min(len(sa), len(sb)) >= 2 and len(sa & sb) / len(sa | sb) >= MIN_TOKEN_JACCARD:
        return True
    fa, fb = ta[0], tb[0]
    if difflib.SequenceMatcher(None, ca, cb).ratio() >= MIN_FUZZY_RATIO and (
        difflib.SequenceMatcher(None, fa, fb).ratio() >= MIN_FUZZY_FIRST
        or (min(len(fa), len(fb)) >= 3 and (fa.startswith(fb) or fb.startswith(fa)))
    ):  # a shared tail ("… pharmaceuticals") alone is not enough
        return True
    return fa == fb and len(fa) >= 4


NameSpan = tuple[str, dt.date | None, dt.date | None]
"""(normalised name, valid from, valid to); `None` = open / unknown."""


def _day(x: str | None) -> dt.date | None:
    return dt.date.fromisoformat(x[:10]) if x else None


def sec_names(companies: pl.DataFrame) -> dict[str, list[NameSpan]]:
    """`{cik: [(name, from, to), …]}`: former names with their SEC dates; the current name
    from the last former name's end (open if none). Empty names dropped."""
    out: dict[str, list[NameSpan]] = {}
    for cik, name, former in companies.select("cik", "name", "former_names").iter_rows():
        spans: list[NameSpan] = []
        ends = []
        for f in former or ():
            n, lo, hi = normalize_name(f["name"]), _day(f["from"]), _day(f["to"])
            if hi is not None:
                ends.append(hi)
            if n:
                spans.append((n, lo, hi))
        n = normalize_name(name)
        if n:
            spans.append((n, max(ends) if ends else None, None))
        if spans:
            out[cik] = sorted(set(spans), key=lambda t: (t[0], t[1] or dt.date.min))
    return out


def name_index(
    names: Mapping[str, Iterable[NameSpan]], wanted: Iterable[str]
) -> dict[str, list[tuple[str, dt.date | None, dt.date | None]]]:
    """`{compact normalised name: [(cik, from, to), …]}` restricted to `wanted` (compact)
    names."""
    want = set(wanted)
    idx: dict[str, set[tuple[str, dt.date | None, dt.date | None]]] = {}
    for cik, spans in names.items():
        for n, lo, hi in spans:
            if compact(n) in want:
                idx.setdefault(compact(n), set()).add((cik, lo, hi))
    return {k: sorted(v, key=lambda t: (t[0], t[1] or dt.date.min)) for k, v in idx.items()}


def resolve_by_name(
    hits: Iterable[tuple[str, dt.date | None, dt.date | None]],
    last: dt.date,
    active: Callable[[str], bool],
) -> str | None:
    """The unique active CIK whose exactly-matching name was in use at `last`: first among
    names with a dated SEC interval covering `last` (± `NAME_SLACK_DAYS`), then among names in use
    since a date ≤ `last` (an open current name). `None` if neither tier has exactly one."""
    slack = dt.timedelta(days=NAME_SLACK_DAYS)
    dated: set[str] = set()
    open_: set[str] = set()
    for cik, lo, hi in hits:
        if not active(cik):
            continue
        if hi is not None and (lo is None or lo - slack <= last) and last <= hi + slack:
            dated.add(cik)
        elif hi is None and (lo is None or lo - slack <= last):
            open_.add(cik)
    for tier in (dated, open_ | dated):
        if len(tier) == 1:
            return next(iter(tier))
        if tier:
            return None
    return None


def filed_in(dates: list[dt.date] | None, lo: dt.date, hi: dt.date) -> bool:
    if not dates:
        return False
    i = bisect.bisect_left(dates, lo)
    return i < len(dates) and dates[i] <= hi


# ---- per-sid validation (D-076) ---------------------------------------------------------------

LIFE_BEFORE_DAYS = 180  # filing activity counts from this many days before the first bar ...
LIFE_AFTER_DAYS = 30  # ... to this many days after the last bar

CHECKS = ("ok", "ok_ticker", "resolved", "sibling", "inactive", "unchecked", "mismatch")
CIK_CHECK_SCHEMA: dict[str, pl.DataType] = {
    "sid": pl.String(),
    "cik_vendor": pl.String(),
    "cik": pl.String(),  # validated CIK; null = no CIK (no events)
    "check": pl.String(),  # one of CHECKS
    "basis": pl.String(),  # vendor | name | sibling | none
}


def validate_sid_ciks(
    pairs: pl.DataFrame,
    sid_names: Mapping[str, Sequence[tuple[str | None, dt.date]]],
    names: Mapping[str, Sequence[NameSpan]],
    activity: Mapping[str, list[dt.date]],
    tickers: Mapping[str, Iterable[str]] | None = None,
) -> pl.DataFrame:
    """One verdict per `pairs` row `(sid, cik_vendor, first_bar, last_bar, live_ticker)` (D-076).

    `sid_names[sid]` = the sid's names with the date each was seen (vendor snapshots, latest
    name at `last_bar`); `names` = `sec_names(companies)`; `activity[cik]` = sorted filing
    dates; `tickers[cik]` = SEC's current tickers (`companies.tickers_current`);
    `live_ticker` = the sid's ticker when it still trades at the end of the data, else null.
    Lifetime = `[first_bar - LIFE_BEFORE_DAYS, last_bar + LIFE_AFTER_DAYS]`.

    - `ok`: a SEC name (current or former, any date: vendor names are often stale) of the
      vendor CIK matches a sid name (`names_match(loose=True)`) and the CIK filed in the
      lifetime: kept.
    - `ok_ticker`: no name match (e.g. SEC lists a foreign issuer under an English
      translation: "Banco de Chile" / "Bank of Chile"), but the sid still trades under a
      ticker that SEC lists as the vendor CIK's current ticker, and the CIK filed in the
      lifetime: kept. Only for live sids: a dead ticker re-used by a live company is exactly
      the vendor error this check targets.
    - `resolved`: otherwise exactly one active CIK had a sid name exactly (normalised) at the
      date the sid used it (SEC name date ranges, `resolve_by_name`): it replaces the vendor
      CIK (`basis = name`).
    - `inactive`: the name matches but no filing in the lifetime and no replacement: kept.
    - `sibling`: no match and no replacement, but another vendor CIK of the same sid is
      `ok`/`ok_ticker` (snapshots flipping between two CIKs): that CIK is used.
    - `unchecked`: no sid name or no SEC name for the vendor CIK: kept (unverifiable).
    - `mismatch`: SEC names exist, none matches, no unique replacement (none or several
      candidates = ambiguous): CIK null (no EDGAR events from it; never guessed).
    """
    want: set[str] = set()
    norm: dict[str, list[tuple[str, dt.date]]] = {}
    for sid in sorted(set(pairs["sid"].to_list())):
        seen: dict[str, dt.date] = {}
        for raw, d in sid_names.get(sid, ()):
            n = normalize_name(raw)
            if n and (n not in seen or d > seen[n]):
                seen[n] = d
        norm[sid] = sorted(seen.items())
        want.update(compact(n) for n in seen)
    index = name_index(names, want)
    tick = {k: set(v) for k, v in (tickers or {}).items()}
    if "live_ticker" not in pairs.columns:
        pairs = pairs.with_columns(live_ticker=pl.lit(None, dtype=pl.String()))

    rows: list[tuple[str, str, str | None, str, str]] = []
    alt_cache: dict[str, list[str]] = {}
    for sid, vendor, first, last, live in pairs.select(
        "sid", "cik_vendor", "first_bar", "last_bar", "live_ticker"
    ).iter_rows():
        lo = first - dt.timedelta(days=LIFE_BEFORE_DAYS)
        hi = last + dt.timedelta(days=LIFE_AFTER_DAYS)

        def active(k: str, lo: dt.date = lo, hi: dt.date = hi) -> bool:
            return filed_in(activity.get(k), lo, hi)

        ns = norm.get(sid, [])
        if sid not in alt_cache:
            alts = {
                r
                for n, d in ns
                if (r := resolve_by_name(index.get(compact(n), ()), d, active)) is not None
            }
            alt_cache[sid] = sorted(alts)
        alts = alt_cache[sid]
        spans = names.get(vendor, ())
        if not ns or not spans:
            verdict: bool | None = None
        else:
            verdict = any(names_match(n, x, loose=True) for n, _d in ns for x, _a, _b in spans)
        if verdict and active(vendor):
            out = (vendor, "ok", "vendor")
        elif live is not None and live in tick.get(vendor, ()) and active(vendor):
            out = (vendor, "ok_ticker", "vendor")
        elif verdict is None:
            out = (vendor, "unchecked", "vendor")
        elif len(alts) == 1:
            out = (alts[0], "resolved", "name")
        elif verdict:
            out = (vendor, "inactive", "vendor")
        else:
            out = (None, "mismatch", "none")
        rows.append((sid, vendor, *out))
    df = pl.DataFrame(rows, schema=CIK_CHECK_SCHEMA, orient="row")
    # snapshots flipping between a right and a wrong CIK: the wrong rows take the right one
    good = (
        df.filter(pl.col("check").is_in(["ok", "ok_ticker"]))
        .group_by("sid")
        .agg(pl.col("cik").unique().alias("_good"))
        .filter(pl.col("_good").list.len() == 1)
        .select("sid", pl.col("_good").list.first().alias("_g"))
    )
    df = (
        df.join(good, on="sid", how="left")
        .with_columns(
            sib=(pl.col("check") == "mismatch") & pl.col("_g").is_not_null(),
        )
        .with_columns(
            cik=pl.when("sib").then(pl.col("_g")).otherwise(pl.col("cik")),
            check=pl.when("sib").then(pl.lit("sibling")).otherwise(pl.col("check")),
            basis=pl.when("sib").then(pl.lit("sibling")).otherwise(pl.col("basis")),
        )
        .select(list(CIK_CHECK_SCHEMA))
    )
    return df.sort("sid", "cik_vendor")
