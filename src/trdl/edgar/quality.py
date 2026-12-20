"""EDGAR section of the data quality report (M4 spec §9).

`edgar_section(paths)` -> (counts, frames) from the built tables and the builders' JSON reports
under `data/reports/edgar/` (no network, lazy scans, a few columns at a time); `render_edgar`
-> markdown. Returns `(None, {})` when no EDGAR table is built.

Contents: rows per table; timestamp basis per filing year; full-index completeness per year
(per (year, form) in a CSV); D-056 timing audit (residual error rate of unverified submissions
timestamps, Wilson 95 %); CIK -> sid mapping per form; insider join rate, null prices,
value_suspect, amendments excluded, AFF10B5ONE coverage per quarter; acceptance time of day
(after 16:00 ET, inside the 15-minute buffer); delisting classes by rule, `unknown` left, manual
conflicts, and delisting/stale exits in logged runs whose class the generated table changes.
Coverage of the M7 XBRL concepts per year (`xbrl_coverage`).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import polars as pl

from trdl.data.paths import DataPaths, read_manifest

MAIN_FORMS = ("8-K", "10-Q", "10-K", "6-K", "SC 13D", "SC 13G", "425", "DEFM14A", "25-NSE", "4")


def _json(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text()) if p.is_file() else None


def _files(paths: DataPaths, table: str) -> list[Path]:
    return sorted((paths.edgar / table).glob("year=*/data.parquet"))


def _table_rows(paths: DataPaths) -> dict[str, dict[str, int]]:
    files = [k for k in read_manifest(paths)["files"] if k.startswith("edgar/")]
    groups: dict[str, list[Path]] = {}
    for rel in sorted(files):
        parts = rel.split("/")
        name = parts[1] if len(parts) > 2 else parts[1].removesuffix(".parquet")
        groups.setdefault(name, []).append(paths.parquet / rel)
    out = {}
    for name, ps in groups.items():
        ok = [p for p in ps if p.is_file()]
        rows = pl.scan_parquet(ok).select(pl.len()).collect().item() if ok else 0
        out[name] = {"files": len(ps), "rows": int(rows)}
    return out


def _ts_basis_by_year(paths: DataPaths) -> pl.DataFrame:
    fs = sorted((paths.edgar / "filings").glob("year=*/data.parquet"))
    extra = paths.edgar / "filings_extra.parquet"
    if extra.is_file():
        fs.append(extra)
    if not fs:
        return pl.DataFrame()
    return (
        pl.concat([pl.scan_parquet(f).select("filing_date", "ts_basis") for f in fs])
        .group_by(pl.col("filing_date").dt.year().alias("year"), "ts_basis")
        .len()
        .collect()
        .pivot(on="ts_basis", index="year", values="len")
        .fill_null(0)
        .sort("year")
    )


def _verified_by_year(paths: DataPaths) -> pl.DataFrame:
    fs = _files(paths, "filing_events")
    if not fs:
        return pl.DataFrame()
    return (
        pl.scan_parquet(fs)
        .unique("accession")
        .group_by(pl.col("available_session").dt.year().alias("year"))
        .agg(pl.len().alias("accessions"), pl.col("ts_verified").sum().alias("verified"))
        .collect()
        .with_columns((pl.col("verified") / pl.col("accessions") * 100).round(1).alias("pct"))
        .sort("year")
    )


def _time_of_day(paths: DataPaths, buffer_min: int) -> dict[str, Any]:
    """Per accession (filing + insider events): share accepted at/after 16:00 ET and inside
    `[16:00 - buffer, 16:00)` ET (early closes ignored here: approximate)."""
    frames = []
    for t in ("filing_events", "insider_events"):
        fs = _files(paths, t)
        if fs:
            frames.append(pl.scan_parquet(fs).select("accession", "acceptance_et"))
    if not frames:
        return {}
    m = (
        pl.concat(frames)
        .unique("accession")
        .filter(pl.col("acceptance_et").is_not_null())
        .select(
            (
                pl.col("acceptance_et").dt.hour().cast(pl.Int32) * 60
                + pl.col("acceptance_et").dt.minute().cast(pl.Int32)
            ).alias("m")
        )
        .collect()["m"]
    )
    n = m.len()
    if not n:
        return {"accessions": 0}
    close = 16 * 60
    return {
        "accessions": n,
        "after_16_00_pct": round(float((m >= close).sum()) / n * 100, 2),
        "in_buffer_pct": round(float(((m >= close - buffer_min) & (m < close)).sum()) / n * 100, 3),
        "before_09_30_pct": round(float((m < 9 * 60 + 30).sum()) / n * 100, 2),
        "buffer_min": buffer_min,
    }


def _aff_by_quarter(paths: DataPaths) -> pl.DataFrame:
    rows = []
    for f in sorted((paths.edgar / "insider_tx").glob("*.parquet")):
        df = pl.read_parquet(f, columns=["aff10b5one"])
        rows.append(
            {
                "quarter": f.stem,
                "lines": df.height,
                "aff10b5one_set": df.height - df.null_count().item(),
            }
        )
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def _trades_affected(paths: DataPaths, classes: dict[str, str]) -> dict[str, Any]:
    """Delisting/stale exits in logged runs (`data/runs/*/trades.csv`) and how many of them the
    generated classes re-price (sid now classified while the run used `unknown`)."""
    runs = exits = affected = 0
    by_class: dict[str, int] = {}
    for f in sorted(paths.runs.glob("*/trades.csv")):
        runs += 1
        with f.open(newline="") as fh:
            for r in csv.DictReader(fh):
                reason = r.get("exit_reason") or ""
                if not reason.startswith(("delist_", "stale_")):
                    continue
                exits += 1
                c = classes.get(r.get("sid") or "")
                if c is not None and r.get("delist_class") == "unknown":
                    affected += 1
                    by_class[c] = by_class.get(c, 0) + 1
    return {"runs": runs, "delist_stale_exits": exits, "affected": affected, "by_class": by_class}


XBRL_M7_COVERAGE = (
    ("cost_of_revenue", "ttm"), ("gross_profit_full", "ttm"), ("buybacks", "ttm"),
    ("rnd", "ttm"), ("eps_diluted", "ttm"),
)  # fmt: skip


def xbrl_coverage(paths: DataPaths) -> pl.DataFrame:
    """Share of universe dollar volume with a non-null as-of value, per M7 concept and year.

    Universe = bar rows (`bars_raw`, close × volume) on each month's last session whose ticker
    maps to a sid (`identity/ticker_map`) with a point-in-time event-type CIK (`cik_sid`).
    The value is the `ttm`, `years_ago = 0` reader value (`xbrl.lookup_values`: available on
    or before the session, period end at most `MAX_AGE_DAYS` old). Empty frame if any input
    is missing. One year of month-end rows in memory at a time."""
    from trdl.edgar.cikmap import DEFAULT_EVENT_TYPES
    from trdl.edgar.xbrl import lookup_values

    vp, cs = paths.edgar / "xbrl_values.parquet", paths.edgar / "cik_sid.parquet"
    tp = paths.identity("ticker_map")
    years = sorted(paths.bars_raw.glob("year=*/data.parquet"))
    if not (vp.is_file() and cs.is_file() and tp.is_file() and years):
        return pl.DataFrame()
    keys = [k for k, _ in XBRL_M7_COVERAGE]
    values = (
        pl.scan_parquet(vp)
        .filter(pl.col("key").is_in(keys), pl.col("years_ago") == 0)
        .select("cik", "key", "basis", "years_ago", "available_session", "value", "period_end")
        .collect()
    )
    tm = pl.read_parquet(tp, columns=["ticker", "sid", "start", "end"])
    cik_sid = (
        pl.read_parquet(cs, columns=["cik", "sid", "start", "end", "type"])
        .filter(pl.col("type").is_in(DEFAULT_EVENT_TYPES))
        .drop("type")
    )
    rows: list[dict[str, Any]] = []
    for yp in years:
        b = pl.scan_parquet(yp).select(
            "session", "ticker", (pl.col("close") * pl.col("volume")).alias("dv")
        )
        me = (
            b.select("session").unique()
            .group_by(pl.col("session").dt.strftime("%Y-%m").alias("_m"))
            .agg(pl.col("session").max())
            .select("session")
        )  # fmt: skip
        bars = b.join(me, on="session", how="semi").filter(pl.col("dv") > 0).collect()
        if bars.height == 0:
            continue
        m = (
            bars.join(tm, on="ticker", how="inner")
            .filter(
                (pl.col("start") <= pl.col("session"))
                & (pl.col("end").is_null() | (pl.col("session") <= pl.col("end")))
            )
            .drop("start", "end")
            .join(cik_sid, on="sid", how="inner")
            .filter(
                (pl.col("start").is_null() | (pl.col("start") <= pl.col("session")))
                & (pl.col("end").is_null() | (pl.col("session") <= pl.col("end")))
            )
            .group_by("ticker", "session")
            .agg(pl.col("sid").min(), pl.col("cik").min(), pl.col("dv").first())
            .sort("session", "ticker")
        )
        if m.height == 0:
            continue
        k = m.select("sid", "session")
        cik_of = m.with_row_index("_row").select("_row", "cik")
        total = float(m["dv"].sum())
        y = int(yp.parent.name.removeprefix("year="))
        for key, basis in XBRL_M7_COVERAGE:
            v = lookup_values(values, k, cik_of, key, basis, 0)
            cov = float(m["dv"].filter(v.is_not_null()).sum())
            pct = round(100 * cov / total, 2) if total else None
            rows.append({"year": y, "concept": key, "basis": basis, "dv_share_pct": pct})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def edgar_section(paths: DataPaths) -> tuple[dict[str, Any] | None, dict[str, pl.DataFrame]]:
    if not (paths.edgar / "cik_sid.parquet").is_file() and not _files(paths, "filing_events"):
        return None, {}
    from trdl.edgar.delist import classes_path, read_classes

    rep = paths.data_dir / "reports" / "edgar"
    fe, fi = _json(rep / "filing_events.json") or {}, _json(rep / "fullindex.json") or {}
    ie, dl = _json(rep / "insider_events.json") or {}, _json(rep / "delist.json")
    frames: dict[str, pl.DataFrame] = {}
    c: dict[str, Any] = {"tables": _table_rows(paths)}

    ts = _ts_basis_by_year(paths)
    frames["edgar_ts_basis_by_year"] = ts
    c["ts_basis_by_year"] = ts.to_dicts()
    ver = _verified_by_year(paths)
    frames["edgar_ts_verified_by_year"] = ver
    c["ts_verified_by_year"] = ver.to_dicts()

    comp = fi.get("completeness_by_year_form") or {}
    rows = [{"year": int(y), "form": f, **v} for y, forms in comp.items() for f, v in forms.items()]
    cf = pl.DataFrame(rows) if rows else pl.DataFrame()
    frames["edgar_completeness_by_year_form"] = cf
    c["completeness_by_year"] = (
        cf.group_by("year")
        .agg(pl.col("index", "filings", "missing", "not_in_index").sum())
        .sort("year")
        .to_dicts()
        if cf.height
        else []
    )
    c["fullindex"] = {
        "missing_accessions_total": fi.get("missing_accessions_total"),
        "gaps": fi.get("gaps"),
        "verified": fi.get("verified"),
    }
    audit = fi.get("audit") or {}
    c["timing_audit"] = {
        k: audit.get(k)
        for k in (
            "requested",
            "header_ok",
            "unverified",
            "mirror_verified",
            "items_8k",
            "subject_rule",
            "errors",
        )
    }
    c["timing"] = fe.get("timing")
    c["unverified_delay_h"] = fe.get("unverified_delay_h")

    idr = _json(paths.parquet / "identity" / "identity_report.json") or {}
    c["cik_check"] = idr.get("cik_check")
    ap = paths.identity("cik_check")
    if ap.is_file():
        aud = pl.read_parquet(ap)
        ch = aud.filter(pl.col("cik").ne_missing(pl.col("cik_vendor"))).unique(
            ["sid", "cik_vendor"]
        )
        frames["edgar_cik_check_changed"] = ch.drop("table", "as_of").sort("sid", "cik_vendor")

    mp = fe.get("map") or {}
    listings, mapped = fe.get("listings") or {}, fe.get("accessions_mapped") or {}
    forms = sorted(set(listings) | set(mapped))
    mrows = [
        {
            "form": f,
            "listings": listings.get(f, 0),
            "accessions_mapped": mapped.get(f, 0),
            "events": (fe.get("events_by_form") or {}).get(f, 0),
            "unmapped": (mp.get("unmapped") or {}).get(f, 0),
            "multi_class": (mp.get("multi_class") or {}).get(f, 0),
            "static_cik": (mp.get("static_cik") or {}).get(f, 0),
        }
        for f in forms
    ]
    imp = ie.get("map") or {}
    for f in ("4", "5"):
        if f in (imp.get("n_events") or {}):
            mrows.append(
                {
                    "form": f,
                    "listings": None,
                    "accessions_mapped": None,
                    "events": None,
                    "unmapped": imp["unmapped"].get(f, 0),
                    "multi_class": imp["multi_class"].get(f, 0),
                    "static_cik": imp["static_cik"].get(f, 0),
                }
            )
    frames["edgar_mapping_by_form"] = pl.DataFrame(mrows) if mrows else pl.DataFrame()
    c["mapping_main_forms"] = [r for r in mrows if r["form"] in MAIN_FORMS]
    c["subject_rule_dropped"] = fe.get("subject_rule_dropped")

    aff = _aff_by_quarter(paths)
    frames["edgar_aff10b5one_by_quarter"] = aff
    c["insider"] = {
        k: ie.get(k)
        for k in (
            "events",
            "events_by_side",
            "lines_by_side",
            "accessions_mapped",
            "amendments_excluded",
            "value_null_lines",
            "value_suspect_lines",
            "value_suspect_accessions",
            "adv_missing_lines",
        )
    }
    join = ie.get("acceptance_join_by_filing_year") or {}
    c["insider"]["join_rate_by_year"] = {y: v.get("rate") for y, v in sorted(join.items())}
    c["insider"]["aff10b5one_first_quarter"] = (
        aff.filter(pl.col("aff10b5one_set") > 0)["quarter"].min() if aff.height else None
    )
    buf = int((c["timing"] or {}).get("buffer_min") or 15)
    c["time_of_day"] = _time_of_day(paths, buf)

    classes = read_classes(classes_path(paths))
    if dl is not None:
        unknown = sum(v for k, v in (dl.get("by_rule") or {}).items() if not k.startswith("R"))
        c["delist"] = {
            **{
                k: dl.get(k)
                for k in (
                    "candidates",
                    "classified",
                    "by_class",
                    "by_rule",
                    "by_confidence",
                    "manual_rows",
                    "manual_conflicts",
                )
            },
            "unknown": unknown,
            "trades": _trades_affected(paths, classes),
        }
    else:
        c["delist"] = None

    cov = xbrl_coverage(paths)
    frames["edgar_xbrl_coverage_m7"] = cov
    c["xbrl_coverage_m7"] = cov.to_dicts()
    return c, frames


# ---- markdown --------------------------------------------------------------------------------


def _pct(a: int | None, b: int | None) -> str:
    return "–" if not a or not b else f"{a / b * 100:.1f} %"


def render_edgar(c: dict[str, Any] | None) -> str:
    out: list[str] = ["\n## 10. EDGAR filings and insider events (M4)\n"]
    w = out.append
    if c is None:
        w("_not built — run `trdl edgar sync` and `trdl edgar ingest`._\n")
        return "\n".join(out)
    w(
        "Structured SEC data only (form, 8-K items, acceptance time, Form 4 fields; no text). "
        "Detail CSVs: `edgar_*.csv`.\n"
    )
    lines = ["| table | files | rows |", "|---|---|---|"]
    for k, v in c["tables"].items():
        lines.append(f"| {k} | {v['files']} | {v['rows']:,} |")
    w("\n".join(lines) + "\n")

    w("\n### Timestamps (data rule 4, D-056)\n")
    t = c.get("timing") or {}
    w(
        f"Availability: first session with acceptance (ET) < close − {t.get('buffer_min')} min "
        f"(`{t.get('rule')}`); unverified acceptances get +{c.get('unverified_delay_h')} h first. "
        "Basis per filing year (all listings):\n"
    )
    ts = c.get("ts_basis_by_year") or []
    if ts:
        keys = [k for k in ts[0] if k != "year"]
        lines = ["| year | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
        for r in ts:
            lines.append(f"| {r['year']} | " + " | ".join(f"{r[k]:,}" for k in keys) + " |")
        w("\n".join(lines) + "\n")
    ver = c.get("ts_verified_by_year") or []
    if ver:
        w(
            "Mapped event accessions verified against a header or the per-CIK mirror (others "
            "carry the +5 h delay): " + ", ".join(f"{r['year']} {r['pct']} %" for r in ver) + "\n"
        )
    a = c.get("timing_audit") or {}
    u, mv = a.get("unverified") or {}, a.get("mirror_verified") or {}
    if u:
        lo, hi = u.get("error_rate_wilson95") or (0, 0)
        w(
            f"\n**Timing audit** ({a.get('header_ok')}/{a.get('requested')} `.hdr.sgml` headers, "
            "deterministic sample): unverified submissions timestamps earlier than the header: "
            f"**{u.get('submissions_too_early')}/{u.get('n')} = {u.get('error_rate', 0):.3%}** "
            f"(Wilson 95 % {lo:.3%}–{hi:.3%}), max {u.get('max_early_hours')} h early, "
            f"covered by the +5 h delay: {u.get('covered_by_5h_delay')}. Mirror-verified: "
            f"{mv.get('submissions_too_early')}/{mv.get('n')}. 8-K items equal: "
            f"{(a.get('items_8k') or {}).get('equal')}/{(a.get('items_8k') or {}).get('n')}; "
            "subject listing = header SUBJECT-COMPANY: "
            f"{(a.get('subject_rule') or {}).get('file_number_listing_is_subject')}/"
            f"{(a.get('subject_rule') or {}).get('n')}.\n"
        )
    tod = c.get("time_of_day") or {}
    if tod.get("accessions"):
        w(
            f"Acceptance time of day ({tod['accessions']:,} event accessions): at/after 16:00 ET "
            f"{tod['after_16_00_pct']} %, inside the {tod['buffer_min']}-minute buffer before the "
            f"close {tod['in_buffer_pct']} %, before 09:30 {tod['before_09_30_pct']} % "
            "(regular 16:00 close assumed here; the builder uses early closes).\n"
        )

    w("\n### Full-index completeness\n")
    fi = c.get("fullindex") or {}
    w(
        f"Index accessions missing from submissions: **{fi.get('missing_accessions_total')}**; "
        f"gap fill: {_inline(fi.get('gaps'))}. Verified acceptances: "
        f"{_inline((fi.get('verified') or {}).get('by_source'))}.\n"
    )
    cy = c.get("completeness_by_year") or []
    if cy:
        lines = ["| year | index | filings | missing | not in index |", "|---|---|---|---|---|"]
        for r in cy:
            lines.append(
                f"| {r['year']} | {r['index']:,} | {r['filings']:,} | {r['missing']:,} "
                f"| {r['not_in_index']:,} |"
            )
        w("\n".join(lines) + "\n")
        w("`not in index` is mostly SEC test/demo filers (2024–26), none of them mapped.\n")

    w("\n### CIK → sid mapping (point in time)\n")
    lines = [
        "| form | listings | mapped accessions | events | unmapped | multi-class | static CIK |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in c.get("mapping_main_forms") or []:
        keys = ("listings", "accessions_mapped", "events", "unmapped", "multi_class", "static_cik")
        lines.append("| " + " | ".join([r["form"], *(_n(r[k]) for k in keys)]) + " |")
    w("\n".join(lines) + "\n")
    w(
        f"Subject-company rule drops (non-subject listings): "
        f"{_inline((c.get('subject_rule_dropped') or {}).get('non_subject_listing'))}.\n"
    )
    ck = c.get("cik_check")
    if ck:
        w(
            f"\n**Vendor CIK check (D-076).** Every vendor CIK of an event-type sid is checked "
            f"against SEC registrant names (current + dated former names) and the CIK's filing "
            f"activity over the sid's lifetime; a wrong CIK is replaced by the unique active "
            f"CIK with the sid's exact name, else set to null (no events; never guessed). "
            f"(sid, vendor CIK) pairs {_n(ck.get('pairs'))} by check "
            f"{_inline(ck.get('by_check'))}; sids whose CIK changed "
            f"**{_n(ck.get('sids_cik_changed'))}** (of {_n(ck.get('sids_checked'))}; nulled "
            f"{_n(ck.get('sids_cik_nulled'))}). Rename links (D-032) on validated CIKs: "
            f"{_n(ck.get('rename_links'))} ({_n(ck.get('rename_links_unambiguous'))} "
            f"unambiguous). Sids keep their names (a `CIK:` sid may carry the vendor CIK). "
            f"Detail: `edgar_cik_check_changed.csv`; audit `identity/cik_check.parquet`.\n"
        )

    w("\n### Insider transactions\n")
    ins = c.get("insider") or {}
    jr = ins.get("join_rate_by_year") or {}
    w(
        f"Events {_n(ins.get('events'))} by side {_inline(ins.get('events_by_side'))}; "
        f"acceptance join rate by filing year: "
        f"{', '.join(f'{y} {r:.4f}' for y, r in jr.items() if r is not None)}. "
        f"Null-value lines kept {_n(ins.get('value_null_lines'))}; `value_suspect` lines "
        f"excluded {_n(ins.get('value_suspect_lines'))} ({_n(ins.get('value_suspect_accessions'))} "
        f"accessions); amendments excluded {_inline(ins.get('amendments_excluded'))}. "
        f"AFF10B5ONE (10b5-1 flag) present from {ins.get('aff10b5one_first_quarter')} "
        "(per quarter: `edgar_aff10b5one_by_quarter.csv`; null before, never assumed false).\n"
    )

    w("\n### Delisting classes (D-046)\n")
    d = c.get("delist")
    if d is None:
        w("_not built — run `trdl edgar ingest --what delist`._\n")
    else:
        tr = d["trades"]
        w(
            f"Delisted event-type sids: {d['candidates']:,}; classified **{d['classified']:,}** "
            f"({_pct(d['classified'], d['candidates'])}) {_inline(d['by_class'])}; still "
            f"`unknown` {d['unknown']:,}. By rule / unknown reason: {_inline(d['by_rule'])}. "
            f"Manual CSV rows {d['manual_rows']}, conflicts with the generated table (manual "
            f"wins): {d['manual_conflicts'] or 'none'}. `stock_merger` means merger "
            "(consideration type unknown); both merger classes have haircut 0.\n"
        )
        w(
            f"Logged runs: {tr['runs']}; delisting/stale exits {tr['delist_stale_exits']}, of "
            f"which **{tr['affected']}** would now be re-priced {_inline(tr['by_class'])} "
            "(runs keep their recorded result; a re-run picks up the classes). Every report keeps "
            "the D-019d sensitivity line (unknown = −100 %).\n"
        )
    cov = c.get("xbrl_coverage_m7") or []
    if cov:
        w("\n### XBRL concepts added in M7\n")
        w(
            "Share of universe dollar volume (month-end sessions, event-type CIK mapped) with a "
            "non-null as-of `ttm` value. `gross_profit_full` = GrossProfit tag, else revenue − "
            "cost of revenue of the same filing and period; `eps_diluted` is raw (unrestated).\n"
        )
        concepts = list(dict.fromkeys(r["concept"] for r in cov))
        by = {(r["year"], r["concept"]): r["dv_share_pct"] for r in cov}
        lines = ["| year | " + " | ".join(concepts) + " |", "|---" * (len(concepts) + 1) + "|"]
        for yr in sorted({r["year"] for r in cov}):
            cells = [_n(by.get((yr, k))) + " %" for k in concepts]
            lines.append(f"| {yr} | " + " | ".join(cells) + " |")
        w("\n".join(lines) + "\n")
    return "\n".join(out)


def _n(v: Any) -> str:
    return "–" if v is None else f"{v:,}" if isinstance(v, int) else str(v)


def _inline(d: Any) -> str:
    if not d:
        return "none"
    if isinstance(d, dict):
        return ", ".join(f"{k} {_n(v)}" for k, v in d.items())
    return str(d)


__all__ = ["edgar_section", "render_edgar", "xbrl_coverage"]
