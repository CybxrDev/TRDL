"""Markdown rendering of the data quality report (spec §13). Pure: dict + frames -> str.

The output must be committable: it contains only counts, tickers/sids, dates, raw prices and
relabelled paths (`data/…`, `$TRDL_RAW_ROOT/…`) — never absolute home paths or secrets.
"""

from __future__ import annotations

from typing import Any

import polars as pl


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else ""
    if isinstance(v, float):
        if abs(v) >= 1e6:
            return f"{v / 1e6:,.1f}M"
        if abs(v) >= 100:
            return f"{v:,.0f}"
        return f"{v:.4g}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v).replace("|", "\\|")


def table(df: pl.DataFrame | None, cols: list[str], n: int = 25) -> str:
    if df is None or df.height == 0:
        return "_none_\n"
    cols = [c for c in cols if c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.head(n).select(cols).iter_rows():
        cells = (str(v) if c == "year" else _fmt(v) for c, v in zip(cols, r, strict=True))
        lines.append("| " + " | ".join(cells) + " |")
    more = f"\n_{df.height - n:,} more rows in the CSV._" if df.height > n else ""
    return "\n".join(lines) + more + "\n"


def kv(d: dict[str, Any], keys: list[str] | None = None) -> str:
    keys = keys or list(d)
    lines = ["| item | value |", "|---|---|"]
    for k in keys:
        if k in d and not isinstance(d[k], dict | list):
            lines.append(f"| {k} | {_fmt(d[k])} |")
    return "\n".join(lines) + "\n"


def _dict_inline(d: dict[str, Any] | None) -> str:
    if not d:
        return "none"
    return ", ".join(f"{k}: {_fmt(v)}" for k, v in d.items())


def _brief(df: pl.DataFrame | None, cond: pl.Expr | None, fmt: str, n: int = 8) -> list[str]:
    if df is None or df.height == 0:
        return []
    d = df.filter(cond) if cond is not None else df
    d = d.sort("mdv20_prev", descending=True, nulls_last=True).head(n)
    return [fmt.format(**{k: _fmt(v) for k, v in r.items()}) for r in d.iter_rows(named=True)]


def review_first(frames: dict[str, pl.DataFrame]) -> str:
    """Short, data-driven list of the items most likely to distort a liquid-universe backtest."""
    out = ["\n### Review first (liquid names, ranked by pre-event median dollar volume)\n"]
    sc = frames.get("split_checks")
    bad = None
    if sc is not None and sc.height:
        bad = (pl.col("status") == "split_without_jump") & (
            (pl.col("q_times_r") > 1.5) | (pl.col("q_times_r") < 0.5)
        )
    items = _brief(
        sc,
        bad,
        "- split record vs prices mismatch: {ticker} {execution_date} {adjustment_type} "
        "r={ratio}, raw q={q} → adjusted day move q·r={q_times_r} (mdv {mdv20_prev})",
    )
    pm = frames.get("jumps_probable_missed_split")
    items += _brief(
        pm,
        pl.col("high_confidence") if pm is not None and pm.height else None,
        "- probable missed split: {ticker} ({sid}) {prev_session}→{session} close "
        "{prev_close}→{close}, k={matched_k} {direction} (mdv {mdv20_prev})",
    )
    lu = frames.get("jumps_large_unexplained_move")
    items += _brief(
        lu,
        None,
        "- large unexplained move: {ticker} ({sid}) {prev_session}→{session} close "
        "{prev_close}→{close} (q={q}; spin-off/distribution/reorg?) (mdv {mdv20_prev})",
        6,
    )
    return "\n".join(out + (items or ["_nothing flagged_"])) + "\n"


def render_markdown(doc: dict[str, Any], frames: dict[str, pl.DataFrame]) -> str:
    c, h, d = doc["counts"], doc["headline"], doc["csv_dir"]
    s, bs, j, ca, idn = (
        c["sessions"],
        c["bar_sanity"],
        c["jumps"],
        c["corporate_actions"],
        c["identity"],
    )
    v, lg, d28 = c.get("vintage"), c.get("legacy_cross_check"), c["d028"]
    jump_cols = [
        "sid",
        "ticker",
        "prev_session",
        "session",
        "prev_close",
        "close",
        "q",
        "matched_k",
        "direction",
        "open",
        "q_next",
        "reverts",
        "vol_ratio",
        "gap_sessions",
        "mdv20_prev",
    ]
    out: list[str] = []
    w = out.append
    w("# TRDL data quality report\n")
    w(
        f"Generated {doc['generated_at_utc']} by `trdl quality report` (spec §13). "
        f"Detail CSVs: `{d}/` (gitignored; regenerate with the command). All prices are RAW "
        "(as traded, not split-adjusted).\n"
    )
    w("## Headline\n")
    w(kv(h))
    w(review_first(frames))
    w("\n## 1. Sessions\n")
    w(
        f"Flat-file sessions {s['first_session']} .. {s['last_session']}: **{s['n_sessions']:,}**; "
        f"`exchange_calendars` XNYS sessions in the same range: {s['xnys_sessions']:,}.\n"
    )
    w(f"- Missing vs XNYS: **{s['missing_sessions']}** {s['missing_list'][:30]}")
    w(f"- Extra vs XNYS: **{s['extra_sessions']}** {s['extra_list'][:30]}")
    w(
        f"- Row-count outliers (< 50 % or > 150 % of the trailing 20-session median): "
        f"**{s['rowcount_outliers']}** (`sessions_rowcount_outliers.csv`)"
    )
    w(
        f"- `window_start` date (America/New_York) ≠ filename date: "
        f"**{s['window_start_date_mismatch_sessions']}** sessions, "
        f"{s['window_start_date_mismatch_rows']:,} rows (`sessions_window_start_mismatch.csv`)\n"
    )
    w(
        table(
            frames.get("sessions_rowcount_outliers"),
            ["session", "n_rows", "trailing_median_20", "ratio"],
            15,
        )
    )
    w("\n### D-028 overnight-session cutoff\n")
    w(
        f"From 2026-12-07 Massive day files include an overnight session starting 21:00 ET the "
        f"prior evening, so `open` is no longer the regular-session open. Daily backtests end at "
        f"**{d28['last_regular_session']}**. Sessions after the cutoff present in the data: "
        f"{d28['sessions_after_cutoff']} {d28['sessions_after_cutoff_list']}; of these, "
        f"{d28['mismatch_sessions_after_cutoff']} show `window_start` on the previous NY date "
        "(confirms the format change from the data itself).\n"
    )
    w(
        table(
            frames.get("sessions_window_start_mismatch"),
            ["session", "rows_mismatch", "typical_window_start_ny"],
            20,
        )
    )

    w("\n## 2. Bar sanity\n")
    w(
        kv(
            bs,
            [
                "rows",
                "non_positive_price",
                "high_lt_low",
                "open_outside_range",
                "close_outside_range",
                "zero_volume",
                "duplicate",
                "fractional_volume_first_session",
            ],
        )
    )
    w(
        "\nRows are kept verbatim in `bars_raw`; the engine drops non-positive / `high<low` rows. "
        "Per year: `bar_sanity_by_year.csv`; offending rows: `bar_sanity_bad_rows.csv`, "
        "`bar_duplicates.csv`.\n"
    )
    w(
        table(
            frames.get("bar_sanity_by_year"),
            [
                "year",
                "rows",
                "non_positive_price",
                "high_lt_low",
                "open_outside_range",
                "close_outside_range",
                "zero_volume",
                "duplicate",
            ],
            20,
        )
    )

    w("\n## 3. Suspicious jumps (possible missed splits)\n")
    w(
        "Raw close ratio `q = close / prev_close` between consecutive bars of one sid (gaps "
        "allowed; `gap_sessions` shows the distance). Moves with q ≥ 1.4 or ≤ 1/1.4 are "
        "classified:\n"
        "- `explained_by_split`: a split mapped to the sid within ±3 sessions.\n"
        "- `unmapped_split_nearby`: a split exists for the ticker within ±3 sessions but is NOT "
        "mapped to the sid → the engine will not apply it (real problem).\n"
        "- `probable_missed_split`: no split recorded and q within 3 % of 1/k or k for "
        "k ∈ {1.5, 2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 40, 50, 100}.\n"
        "- `large_unexplained_move`: q > 3 or q < 1/3, no split, ratio not a common split ratio.\n"
        "`reverts` = the next bar undoes the move (q·q_next ∈ [0.8, 1.25]) → more likely a bad "
        "print than a split. Tables are ranked by `mdv20_prev` (median raw dollar volume of the "
        "20 bars before the jump) so the ones that matter for a liquid universe come first.\n"
    )
    w(
        kv(
            j,
            [
                "explained_by_split",
                "unmapped_split_nearby",
                "probable_missed_split",
                "probable_missed_split_persistent",
                "probable_missed_split_mdv_ge_1m",
                "probable_missed_split_high_confidence",
                "probable_missed_split_high_confidence_mdv_ge_1m",
                "large_unexplained_move",
                "large_unexplained_move_mdv_ge_1m",
                "moderate_move",
                "recorded_splits_checked",
                "recorded_splits_ok",
                "recorded_splits_split_without_jump",
                "recorded_splits_no_bar_near_split",
            ],
        )
    )
    w(
        "\n`split_without_jump` by split type: "
        f"{_dict_inline(j.get('split_without_jump_by_type'))}\n"
    )
    pm = frames.get("jumps_probable_missed_split")
    w("\n### Probable missed splits — HIGH confidence (top by dollar volume)\n")
    w(
        "k ≥ 2, the open already gapped by the same ratio (±3 %), no reversion next bar, and "
        "post/pre median share volume (`vol_ratio`, next 10 vs previous 20 bars) within ×3 of "
        "what the split implies (forward ×k, reverse ×1/k). Review these first.\n"
    )
    w(
        table(
            pm.filter(pl.col("high_confidence")) if pm is not None and pm.height else pm,
            jump_cols,
            40,
        )
    )
    w(
        "\n### Probable missed splits — all (spec rule, top by dollar volume) — "
        "`jumps_probable_missed_split.csv`\n"
    )
    w(table(pm, jump_cols))
    w("\n### Large unexplained moves (top by dollar volume) — `jumps_large_unexplained_move.csv`\n")
    w(table(frames.get("jumps_large_unexplained_move"), jump_cols))
    w("\n### Jumps next to an UNMAPPED split — `jumps_unmapped_split_nearby.csv`\n")
    w(table(frames.get("jumps_unmapped_split_nearby"), jump_cols, 15))
    w("\n### Recorded splits whose jump is missing (`q·r ∉ [0.67, 1.5]`) — `split_checks.csv`\n")
    w(
        "q = raw close on the first bar on/after the split date ÷ previous raw close; for a "
        "correct split record q·r ≈ 1, and q·r is exactly the split-adjusted move the engine "
        "will see that day. q·r far from 1 on a liquid name = wrong ratio/date (the engine "
        "would invent a move) or a genuine crash/spike on the split day. Reverse "
        "splits of penny stocks often show q·r ≈ 0.3–0.67 because the stock keeps falling after "
        "the split. Ranked by dollar volume.\n"
    )
    sc = frames.get("split_checks")
    if sc is not None and sc.height:
        sc = sc.filter(pl.col("status") == "split_without_jump").sort(
            "mdv20_prev", descending=True, nulls_last=True
        )
    w(
        table(
            sc,
            [
                "sid",
                "ticker",
                "execution_date",
                "adjustment_type",
                "ratio",
                "session",
                "prev_close",
                "close",
                "q",
                "q_times_r",
                "mdv20_prev",
            ],
            20,
        )
    )

    w("\n### Engine view: D-043 split sanity and D-044 suspects\n")
    w(
        f"What `bars.adjust` / `bars.features` do with the same data (point-in-time, bars ≤ the "
        f"event day only). Splits NOT applied because the ex-date prices contradict the ratio "
        f"(D-043, `split_price_mismatch`): **{j.get('d043_split_price_mismatch', 0):,}** "
        f"(`d043_split_price_mismatch.csv`). Missed-split candidates (D-044: close and open "
        f"within 3 % of a split ratio k ≥ 2 vs the previous bar, volume shifted ×/÷ 4 of k; "
        f"never applied; series break + `suspect_ca`): "
        f"**{j.get('d044_suspect_ca', 0):,}** "
        f"({j.get('d044_suspect_ca_mdv_ge_1m', 0):,} with mdv20 ≥ $1M; "
        f"`d044_suspect_ca.csv`).\n"
    )
    w(
        table(
            frames.get("d044_suspect_ca"),
            [
                "sid",
                "ticker",
                "prev_session",
                "session",
                "prev_close",
                "close",
                "k",
                "direction",
                "vol_ratio",
                "mdv20_prev",
            ],
            15,
        )  # fmt: skip
    )

    w("\n## 4. Splits and dividends\n")
    w(
        "D-029: splits of type forward_split, reverse_split AND stock_dividend are all applied as "
        "share-ratio adjustments; non-USD cash dividends are stored but NOT applied. "
        "Future-dated actions take effect only from their ex-date.\n"
    )
    w(f"- Splits by type: {_dict_inline(ca['splits_by_type'])}")
    w(
        f"- Splits applied (mapped to a sid, ex-date ≤ data end) by type: "
        f"{_dict_inline(ca['splits_applied_by_type'])}"
    )
    w(
        f"- Non-USD dividends (not applied): **{ca['dividends_non_usd']:,}** (mapped to a sid: "
        f"{ca['dividends_non_usd_mapped_not_applied']:,}); top currencies: "
        f"{_dict_inline(ca['dividends_non_usd_by_currency_top'])}\n"
    )
    w(
        kv(
            ca,
            [
                "splits_rows",
                "splits_unmapped",
                "splits_unmapped_in_range",
                "splits_unmapped_in_range_ticker_has_bars",
                "splits_before_data",
                "splits_future_dated",
                "splits_dup_ticker_date",
                "dividends_rows",
                "dividends_unmapped",
                "dividends_unmapped_in_range",
                "dividends_unmapped_in_range_ticker_has_bars",
                "dividends_future_dated",
                "dividends_dup_ticker_date",
                "dividends_usd_mapped_in_bars",
                "dividends_no_prev_bar",
                "dividends_yield_gt_25pct",
                "dividends_factor_le_0_5_not_applied",
                "same_day_split_dividend",
                "suspect_pre_split_adjusted",
            ],
        )
    )
    w(
        "\n`unmapped` = the (ticker, date) is not covered by any ticker_map interval (mostly "
        "tickers that never print in the SIP day files, or events outside the bar range). "
        "Unmapped events for tickers that DO have bars are listed in "
        "`splits_unmapped_ticker_has_bars.csv`.\n"
    )
    w(
        table(
            frames.get("splits_unmapped_ticker_has_bars"),
            ["ticker", "execution_date", "split_from", "split_to", "adjustment_type", "map_note"],
            10,
        )
    )
    w("\nHighest dividend yields vs the previous close (`dividends_high_yield.csv`):\n")
    w(
        table(
            frames.get("dividends_high_yield"),
            ["sid", "ex_date", "cash_amount", "p", "cp", "r_between", "yield_prev_close"],
            10,
        )
    )

    w("\n## 5. Ticker reuse\n")
    w(
        f"Tickers in ticker_map: {idn['tickers']:,}; mapping to ≥ 2 sids: "
        f"**{idn['tickers_reused']:,}** (`ticker_reuse.csv`, with intervals); intervals with "
        f"`boundary_uncertain`: **{idn['ticker_map_intervals_boundary_uncertain']:,}**.\n"
    )

    w("\n## 6. Delisted coverage / survivorship\n")
    w(
        f'Data end {idn["data_end"]}; a sid "stopped printing" if its last bar is before '
        f"{idn['delisted_cutoff_last_bar_before']} (data end − 5 sessions).\n"
    )
    w(
        kv(
            idn,
            [
                "sids_stopped_printing",
                "sids_stopped_with_delisted_date",
                "sids_stopped_without_delisted_date",
                "sids_stopped_type_cs",
                "sids_stopped_with_rename_successor",
                "sids_stopped_bar_rows_pct",
                "reference_delisted_tickers_in_range",
                "reference_delisted_tickers_no_bars",
                "delisting_classifications_rows",
                "incomplete_snapshot_chains",
            ],
        )
    )
    w(f"\nStopped sids by year of last bar: {_dict_inline(idn['sids_stopped_by_last_bar_year'])}")
    w(
        f"\nReference-delisted tickers without bars, by type: "
        f"{_dict_inline(idn['reference_delisted_no_bars_by_type'])}"
    )
    w(f"\nMonths without a dated ticker snapshot: {idn['months_without_snapshot'] or 'none'}\n")
    w(
        "\nSurvivorship: delisted securities ARE in the bar data (above). Delisting "
        "classification (cash buyout / stock merger / failure) is available only via the "
        f"hand-curated `data/reference_manual/delisting_classifications.csv` "
        f"({idn['delisting_classifications_rows']} rows); everything else is `unknown` and gets "
        "the pessimistic −30 % haircut (D-011/D-019d) until M4 adds 8-K evidence.\n"
    )

    w("\n## 7. Identity\n")
    w(
        f"Sids: {idn['sids']:,} by kind {_dict_inline(idn['sids_by_kind'])}; "
        f"`identity_uncertain`: **{idn['identity_uncertain']:,}** "
        f"({idn['uncertain_bar_rows_pct']} % of bar rows, {idn['uncertain_dollar_volume_pct']} % "
        "of raw dollar volume).\n"
    )
    w(f"Reason codes: {_dict_inline(idn['uncertainty_reasons'])}\n")
    lines = ["| kind | sids | bar rows % | dollar volume % |", "|---|---|---|---|"]
    for k, r in idn["bar_share_by_kind"].items():
        lines.append(f"| {k} | {r['sids']:,} | {r['bar_rows_pct']} | {r['dollar_volume_pct']} |")
    w("\n".join(lines) + "\n")
    w("\nTop uncertain sids by dollar volume (`identity_uncertain_by_dollar_volume.csv`):\n")
    w(
        table(
            frames.get("identity_uncertain_by_dollar_volume"),
            [
                "sid",
                "last_ticker",
                "type",
                "first_bar",
                "last_bar",
                "rows",
                "dollar_volume",
                "uncertainty",
            ],
            50,
        )
    )
    if idn.get("rename_links") is not None:
        w("\n### CIK-only renames (D-019f) and rename links (D-032)\n")
        w(
            f"Rename/continuation links: {idn['rename_links']:,} "
            f"(by basis {_dict_inline(idn['rename_links_by_basis'])}; ambiguous "
            f"{idn['rename_links_ambiguous']:,}). CIK-only renames (both sids `CIK:` kind, i.e. no "
            f"FIGI to join them): **{idn['cik_only_renames']:,}** "
            f"({idn['cik_only_renames_unambiguous']:,} unambiguous). They remain separate sids for "
            "indicator history (D-019f); positions continue across them per D-032. "
            "`rename_links.csv`.\n"
        )
    if idn.get("sid_merges") is not None:
        w("\n### Sid merges (D-038)\n")
        w(
            f"Same-ticker FIGI re-assignments with contiguous trading merged into the earlier sid: "
            f"**{idn['sid_merges']:,}** ({idn['sid_merges_boundary_uncertain']:,} with an "
            "uncertain "
            "boundary). `sid_merges.csv`.\n"
        )
        w(
            table(
                frames.get("sid_merges"),
                [
                    "merged_sid",
                    "into_sid",
                    "ticker",
                    "into_last_bar",
                    "merged_first_bar",
                    "boundary_uncertain",
                ],
                10,
            )
        )

    w("\n## 8. Day-bar vintage diff (D-027/D-030/D-035)\n")
    if v:
        w(
            "Engine uses the current Massive vintage (`data/flatfiles`) for every date it has; the "
            "backup raw archive (`$TRDL_RAW_ROOT`) only for the dates missing from it. For every "
            "date where both exist with different bytes, rows were compared by ticker. "
            "`changed_ohlcv` = present in both with any of O/H/L/C/V different; `material` = close "
            "changed > 1 % or volume > 50 %.\n"
        )
        w(
            kv(
                v,
                [
                    "dates_compared",
                    "first_date",
                    "last_date",
                    "dates_with_row_count_change",
                    "rows_current",
                    "rows_backup",
                    "only_current",
                    "only_backup",
                    "only_backup_zero_volume",
                    "both",
                    "changed_ohlcv",
                    "changed_price",
                    "changed_volume_only",
                    "volume_changed_gt_1pct",
                    "material_changes",
                    "archive_only_sessions",
                ],
            )
        )
        if v.get("changed_ohlcv") is not None:
            w(
                f"\nIn short: of {v['both']:,} rows present in both vintages, "
                f"{v['changed_price']:,} changed a price and {v['changed_volume_only']:,} changed "
                f"only volume ({v['volume_changed_gt_1pct']:,} by more than 1 %); "
                f"{v['only_backup']:,} rows exist only in the backup "
                f"({v['only_backup_zero_volume']:,} of them zero-volume) and "
                f"{v['only_current']:,} only in the current vintage.\n"
            )
        w(
            f"\nArchive-only sessions (older vintage, no longer downloadable; D-030): "
            f"{v['archive_only_list']}\n"
        )
        w(table(frames.get("vintage_archive_only_sessions"), ["session", "n_rows", "src"], 10))
        w("\nPer-date counts (first rows; all in `vintage_diff_by_date.csv`):\n")
        w(
            table(
                frames.get("vintage_diff_by_date"),
                [
                    "session",
                    "rows_current",
                    "rows_backup",
                    "only_current",
                    "only_backup",
                    "only_backup_zero_volume",
                    "changed_ohlcv",
                    "changed_price",
                    "material_changes",
                ],
                10,
            )
        )
        w("\nLargest material changes by old dollar volume (`vintage_material_changes.csv`):\n")
        w(
            table(
                frames.get("vintage_material_changes"),
                [
                    "session",
                    "ticker",
                    "close_old",
                    "close",
                    "volume_old",
                    "volume",
                    "close_rel_change",
                    "dollar_volume_old",
                ],
                15,
            )
        )
    else:
        w("_skipped (run without `--no-vintage`)._\n")

    w("\n## 9. Legacy reference cross-check (D-036)\n")
    if lg:
        sp, dv = lg.get("splits", {}), lg.get("dividends", {})
        w(
            "The legacy API cache is never merged into engine tables (it could resurrect events "
            "Massive deleted/corrected); it is only compared.\n"
        )
        w(
            f"- Splits: legacy rows {_fmt(sp.get('legacy_rows'))}, legacy-only "
            f"{_fmt(sp.get('legacy_only'))}, legacy-only non-fund "
            f"**{_fmt(sp.get('legacy_only_non_fund'))}**"
        )
        w(
            f"- Dividends: legacy rows {_fmt(dv.get('legacy_rows'))}, legacy-only "
            f"{_fmt(dv.get('legacy_only'))}, legacy-only non-fund "
            f"**{_fmt(dv.get('legacy_only_non_fund'))}**\n"
        )
    else:
        w("_not available — run `trdl ingest reference --legacy-cross-check`._\n")

    from trdl.edgar.quality import render_edgar  # EDGAR CLI EDGAR section

    w(render_edgar(c.get("edgar")))

    w("\n## Method notes / caveats\n")
    w(
        "- Bars are mapped to sids through `ticker_map`; rows with non-positive prices or "
        "`high<low` are excluded from jump statistics; one row per (sid, session) (first kept).\n"
        "- `q_next`/`vol_ratio` look forward (next bar / next 10 bars, across year boundaries); "
        "they are null at the end of the data, where `reverts` is false.\n"
        "- A jump on a `CIK:`/`TKR:` sid, or with `gap_sessions` > 1, can also be an identity "
        "boundary error (two securities under one sid) rather than a missed split.\n"
        "- Moderate moves (1.4 ≤ q ≤ 3 or 1/3 ≤ q ≤ 1/1.4, not near a common split ratio) are "
        "counted but not listed: mostly real news moves.\n"
        "- A `probable_missed_split` on an illiquid name is often a genuine ±50 % move that "
        "happens to be near 2:1; check volume and `reverts` before acting.\n"
    )
    return "\n".join(out) + "\n"
