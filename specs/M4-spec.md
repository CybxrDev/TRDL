# M4 spec — SEC EDGAR filings and insider transactions (point-in-time events)

Authoritative inputs: `docs/DECISIONS.md` (D-002, D-004, D-011, D-014, D-015, D-019d, D-031, D-038b, D-046), `specs/M2-spec.md` §5 (Events) and §10 (EventProvider), `src/trdl/dsl/indicators/events.py`.

Goal: turn SEC EDGAR data into **structured, point-in-time events** keyed by the permanent security id (`sid`) and the first session at which a trader could have acted on them, so that `filed(...)`, `insider_buy(...)` etc. compile and run, and so that delistings can be classified buyout vs failure (D-046). Every value comes from an SEC file that is stored verbatim with its sha256 (data rule 5). No text scoring of any kind (data rule 6, D-014): only form type, 8-K item numbers, acceptance time, filer/issuer CIKs, Form 4 table fields, XBRL numeric facts.

Out of scope: full-text parsing of filing bodies, NLP/LLM features, analyst estimates (not available ⇒ no classic earnings surprise), 13F holdings, real-time feeds.

---

## 1. SEC access rules (verified)

Source: SEC, "Accessing EDGAR Data", https://www.sec.gov/os/accessing-edgar-data (page "Last Reviewed or Updated: Nov. 20, 2026"):

- "Current max request rate: 10 requests/second."
- "Please declare your user agent in request headers" — sample: `Sample Company Name AdminContact@<sample company domain>.com`.
- "SEC reserves the right to limit request rates to preserve fair access for all users." "Download only what you need and please moderate requests to minimize server load."
- EDGAR accepts filings "Monday through Friday, from 6:00 a.m. to 10:00 p.m., ET"; indexes including the current day are updated nightly from ~10:00 p.m. ET; full and quarterly indexes "are rebuilt weekly, early on Saturday mornings".

Source: SEC, "EDGAR Application Programming Interfaces", https://www.sec.gov/search-filings/edgar-application-programming-interfaces (last updated Apr. 8, 2025):

- Bulk `https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip` (all filers' Submissions API data) and `https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip` (Company Facts), "updated and republished nightly at approximately 3:00 a.m. ET". No API key. Submissions JSON main file covers ≥ 1 year or the 1,000 most recent filings; older filings are in `CIK##########-submissions-NNN.json` files listed under `filings.files`.

Observed by HEAD requests (declared UA): `submissions.zip` 1,586,522,646 B; `companyfacts.zip` 1,432,389,202 B; `full-index/2024/QTR1/master.idx` 33.2 MB; DERA Financial Statement data set `2024q1.zip` 124 MB.

**Client rules (normative):**
1. `User-Agent` = `SEC_USER_AGENT` from `.env` (loaded via `trdl.config`), a name and a contact e-mail as the SEC asks (D-015). The client refuses to start if the variable is missing or does not contain an `@` and a non-empty name part; it never prints or logs the value (logs say `UA=<configured>`). Also sends `Accept-Encoding: gzip, deflate`.
2. Global token bucket: **≤ 8 requests/s** (20 % below the published limit, config `sec_max_rps`, hard ceiling 10 enforced in code), one connection pool, at most 2 concurrent requests.
3. Backoff: 429/5xx ⇒ exponential (1, 2, 4 … 64 s, max 6 tries). A 403 whose body mentions "Request Rate Threshold Exceeded" (SEC's throttle page) ⇒ stop all requests for 10 minutes, then resume at half rate; three such events in one run ⇒ abort with exit 3.
4. Every response stored **verbatim** (body bytes as served, after transport decoding) at `data/raw_api/sec/<host>/<url path>` (query string, if any, encoded into the file name) with a `.sha256` sidecar, and a line in `data/raw_api/sec/manifest.jsonl`: `url, fetched_at_utc, status, bytes, sha256, last_modified, etag, path`. Non-200 bodies are stored too (like the ticker-events 404s). Writes are atomic (tmp + rename).
5. Idempotent: a URL whose file exists with a matching sidecar is skipped. Mutable bulk files (submissions.zip, companyfacts.zip, current-quarter indexes) are re-fetched only with `--refresh` and then stored under a dated slice `…/as_of_YYYY-MM-DD/` (never overwrite an older vintage, same as D-036 practice).
6. **Disk guard:** before every download with a known `Content-Length`, require `free_after ≥ 20 GiB` (config `min_free_gib`, default 20); otherwise abort with exit 3 and a message naming the file and the shortfall.
7. **Local read-only mirror first:** before any network fetch the client looks up `$TRDL_RAW_ROOT/mirror/edgar/<host>/<path>` (and its `.sha256`, verified). A hit is used in place (never copied, never written to) and recorded in the manifest with `source=local_mirror`. `$TRDL_RAW_ROOT` stays read-only.

## 2. Data sources, sizes and plan

Existing local data (read-only, `$TRDL_RAW_ROOT/mirror/edgar/`):

| dataset | content | size | use |
|---|---|---|---|
| `insider-data-sets/YYYYqN_form345.zip` | SEC "Insider Transactions Data Sets" 2006q1..2026q3 (83 zips + sidecars): `SUBMISSION, REPORTINGOWNER, NONDERIV_TRANS, NONDERIV_HOLDING, DERIV_TRANS, DERIV_HOLDING, FOOTNOTES, OWNER_SIGNATURE` TSVs. `SUBMISSION` has `FILING_DATE` (date only, no time) and, from 2023q1 (verify the first quarter in insider ingest), `AFF10B5ONE`. | 888 MB | **primary Form 3/4/5 source** (2015q1+ ingested) |
| `data.sec.gov/submissions/` | per-CIK submissions JSON for 8,250 CIKs (+ `-submissions-NNN` continuation files), 22,912 files | 1.3 GB | cross-check + fallback; superseded by `submissions.zip` |
| `data.sec.gov/api/xbrl/companyconcept/` | 8,250 CIKs, only share-count concepts (`dei/EntityCommonStockSharesOutstanding`, `us-gaap/CommonStockSharesOutstanding`) | 185 MB | cross-check for shares outstanding |
| `www.sec.gov/Archives/.../*.hdr.sgml` | 2 filing headers | 16 KB | timestamp verification (below) |

New downloads (to `data/raw_api/sec/`):

| dataset | URL | est. size | purpose |
|---|---|---|---|
| submissions.zip | `/Archives/edgar/daily-index/bulkdata/submissions.zip` | 1.6 GB (read members in-zip, never extracted) | filing index: form, accession, **acceptanceDateTime**, filingDate, reportDate, 8-K `items`, for every CIK |
| quarterly full-index `form.gz`/`master.gz` 2015Q1..current | `/Archives/edgar/full-index/YYYY/QTRn/master.gz` | ~45 files × ~6 MB gz ≈ 0.3 GB | completeness cross-check of the submissions index |
| filing headers for gaps only | `/Archives/edgar/data/<cik>/<acc-no-dashes>/<acc>.hdr.sgml` | ≤ 5,000 requests (cap) | acceptance time for filings missing from submissions |
| insider data set quarters missing locally (2026q4 when published) | `/files/structureddata/data/insider-transactions-data-sets/YYYYqN_form345.zip` (verify current path on the SEC "Insider Transactions Data Sets" page before fetching) | ~10 MB each | keep Form 4 current |
| companyfacts.zip (optional) | `/Archives/edgar/daily-index/xbrl/companyfacts.zip` | 1.4 GB | XBRL fundamentals with accession numbers |

Rejected: per-filing fetches of Form 4 XML (~3M filings ⇒ ~4 days at 8 req/s; the quarterly data sets contain the same fields); EDGAR `Feed/` daily tars (hundreds of GB); DERA Financial Statement data sets (~5 GB for 40 quarters; companyfacts covers the same facts at 1.4 GB, its `sub.txt accepted` field is an alternative timestamp source, noted only).

**Disk budget:** ≈ 1.6 + 0.3 + 1.4 (optional) + derived Parquet ≈ 1.5 GB ⇒ ≤ 5 GB total. The 20 GiB free-disk floor (§1 rule 6) applies, shared with M5's minute cache — M5's cap must be set with this in mind (see M5 spec §4).

**Memory:** `submissions.zip` has ~1M members; read member by member (`zipfile`, streaming JSON per member — each member ≤ a few MB), buffer rows and flush a Parquet part every 500k rows. Insider TSVs: one quarter at a time with `pl.read_csv(separator="\t", quote_char=None, infer_schema=False)` then explicit casts.

## 3. Acceptance time and availability (normative) — data rule 4

### 3.1 Timestamp source and verification
- `acceptance_utc` = `acceptanceDateTime` from the submissions JSON (`"2011-08-11T20:24:32.000Z"`). It is **genuine UTC**: verified on the two locally stored headers — accession 0001144204-11-045676: header `ACCEPTANCE-DATETIME 20110811162432` (ET) vs submissions `2011-08-11T20:24:32.000Z` (EDT = UTC−4 ✓); 0000713095-08-000011: header `20080429082425` vs `2008-04-29T12:24:25.000Z` ✓. acceptance-time must add one **EST-season** check (a header fetched for a January filing: UTC−5) to its verification note before the ingest is trusted.
- `acceptance_et = acceptance_utc` converted with tz database `America/New_York` (never a fixed offset).
- Header fallback (`.hdr.sgml` `<ACCEPTANCE-DATETIME>YYYYMMDDHHMMSS`): interpreted as America/New_York local time.
- **No timestamp available** (filing known only from an index or the insider data set `FILING_DATE`): `acceptance_et` = null, `ts_basis = "filing_date_only"`, and availability uses the conservative rule in §3.2(4).

### 3.2 available_session (conservative definition)
Let the data calendar be the session list (`calendar.parquet`), and for session t let `close_et(t)` be 16:00 ET, or 13:00 ET on an early-close session. Let `cutoff(t) = close_et(t) − 15 min` (config `event_cutoff_buffer_min`, default 15, minimum 0).

1. The decision for session t is made **at t's close** (signals use t's close; fills are at t+1's open — D-008). An event is usable at t iff its acceptance is strictly **before `cutoff(t)` on t's calendar date, or on any earlier calendar date**.
2. Formally: `available_session = min{ t ∈ sessions : acceptance_et < cutoff(t) as an ET datetime on date(t) }`. Consequences: accepted Tue 08:05 ET ⇒ Tue; Tue 15:44:59 ⇒ Tue; Tue 15:45:00 ⇒ Wed; Tue 16:05 ⇒ Wed; Fri 17:30 ⇒ next Mon (or first session after); Sat/holiday ⇒ next session; after the last session ⇒ event dropped (counted).
3. The 15-minute buffer covers EDGAR dissemination lag and the fact that a close-based signal must be computed in the closing minutes. It is deliberately conservative and is a config value recorded in the run log (it changes results, so it is part of the data snapshot hash for event-using runs).
4. `ts_basis = "filing_date_only"` ⇒ `available_session` = first session **strictly after** `filing_date` (EDGAR assigns filing date ≤ the acceptance day's calendar date and accepts until 22:00 ET, so the filing may have arrived after the close of `filing_date`).
5. Early closes: `close_et(t)` comes from `exchange_calendars` XNYS session close times. **Proposed decision P-M4-1** (extends D-019e): `exchange_calendars` may be used for session *close times* (here and in M5), never to define which sessions exist.
6. The time of day of an event is kept (`acceptance_et`) so M5 can later define intraday availability; daily rules only see `available_session`.

**Never** use `reportDate`/`periodOfReport`/`TRANS_DATE` for availability. (Form 4 transaction dates precede filing by up to 2 business days; using them would be lookahead.)

## 4. Derived tables (Parquet, `data/parquet/edgar/`)

All tables carry `src_file` (path relative to its root, `local_mirror:` prefix when read from `$TRDL_RAW_ROOT`) and `src_sha256`. Year-partitioned where large. Written atomically, registered in `data/parquet/_manifest.json` with a content hash (enters `Store.snapshot_hash` for runs that use events).

| table | key | columns |
|---|---|---|
| `filings` | `accession` | `cik` (10-digit str, the filer whose submissions file listed it; a filing may appear under several CIKs → one row per (accession, cik)), `form` (as filed, e.g. `8-K`, `8-K/A`, `4`, `25-NSE`), `filing_date`, `report_date`, `acceptance_utc`, `acceptance_et`, `ts_basis` (`submissions`/`header`/`filing_date_only`), `items` (list[str], 8-K/8-K/A only, normalised `"2.02"`), `file_number`, `primary_doc`, `is_xbrl`, `available_session` |
| `companies` | `cik` | `name, entity_type, sic, former_names (list of {name, from, to}), tickers_current, exchanges_current, src_*` — `tickers_current` is **today's** ticker list (hindsight) and is never used for mapping (§5) |
| `cik_sid` | (`cik`, `sid`, `start`, `end`) | point-in-time CIK→sid intervals + `basis` + `share_class_count` |
| `filing_events` | (`accession`, `sid`) | `cik, form, form_base` (`8-K/A` → `8-K`, `amended=true`), `items, acceptance_et, ts_basis, available_session, map_basis` |
| `insider_tx` | (`accession`, `line_sk`) | `issuer_cik, owner_ciks (list), is_director, is_officer, officer_title, is_ten_pct, is_other, document_type` (`4`, `4/A`, `5`, …), `trans_code, acq_disp, shares, price, value = shares·price` (null if price null/0), `trans_date, aff10b5one` (bool or null if the column does not exist that quarter), `equity_swap, has_footnotes, acceptance_et, ts_basis, available_session` |
| `insider_events` | (`accession`, `sid`) | per filing & side: `side` (`buy`/`sell`), `value` (Σ open-market P or S value, dollars), `shares, n_lines, n_owners, roles` (set), `any_officer, any_director, ceo_cfo` (officer_title regex `\b(CEO|chief executive|CFO|chief financial)\b`, case-insensitive), `planned` (any line with `aff10b5one=true`), `available_session` |
| `delist_classes` | `sid` | `class` ∈ {`cash_buyout`, `stock_merger`, `failure`} (D-011/D-019d), `evidence` (list of accession + form + items), `rule_id`, `confidence` |
| `xbrl_facts` (optional) | (`cik`, `concept`, `unit`, `accn`, `fy`, `fp`, `frame`?) | `value, period_start, period_end, form, filed (date), acceptance_et (joined by accn), available_session, first_reported (bool)` |

## 5. CIK → sid (point-in-time)

- Basis: `security_attrs` (monthly PIT snapshots with `cik`, D-031) restricted to `as_of ≤ t`; for each sid, CIK intervals `[first as_of showing C, next as_of showing a different/no CIK)`. A sid whose first bar precedes its first snapshot showing a CIK may use `securities.cik` (static identity) for that gap with `basis = static_cik` (counted; a CIK identifies a registrant and is not future information about prices — same argument as D-038b, but it is flagged).
- An event of CIK C available at session t maps to **every sid whose PIT CIK is C at t and whose PIT type ∈ `event_types`** (default `CS, ADRC, OS`; config). Several common share classes (GOOG/GOOGL) ⇒ the event is attached to each (company-level fact); `share_class_count` recorded.
- Insider events map via `ISSUERCIK` (never the reporting owner's CIK). Filing events map via the CIK under which the filing appears in submissions **only if that CIK is the filer or subject company of the filing**: for forms filed *about* another company (e.g. `SC 13D`, `SC TO-T`, `4` listed under the owner's CIK) the issuer/subject CIK is used; rows listed under a reporting-owner CIK are not mapped to that owner's own stock (avoid attaching Form 4s for company X to company Y where the insider is itself a listed company). Rule: for Form 3/4/5 use insider data set `ISSUERCIK`; for other forms use the CIK whose submissions file lists the filing, except the subject-company forms listed in `SUBJECT_FORMS = {SC 13D, SC 13D/A, SC 13G, SC 13G/A, SC TO-T, SC TO-T/A, SC 14D9, SC 14D9/A, 425}` which are mapped only via the subject company's own submissions listing (a filing appears in both filer's and subject's lists; keep the subject).
- Unmapped events (CIK with no sid at t, e.g. private companies, funds, delisted before 2016-12) are dropped and counted per form in the quality report.

## 6. Datasets in detail

### 6.1 Filing index
- From `submissions.zip`: for each `CIK##########.json` take `filings.recent` arrays; for each `CIK…-submissions-NNN.json` member take its arrays (columnar, same keys). Keep rows with `filing_date ≥ 2015-01-01` (warm-up for 2016-12 starts). Forms: keep all (index is cheap) but the event tables keep only `EVENT_FORMS` (config): `8-K, 8-K/A, 6-K, 10-K, 10-K/A, 10-Q, 10-Q/A, 20-F, 40-F, S-1, S-3, S-4, 424B*, SC 13D(/A), SC 13G(/A), SC TO-T(/A), SC TO-I(/A), SC 14D9(/A), DEFM14A, PREM14A, DEF 14A, 425, 25, 25-NSE, 15-12B, 15-12G, 15-15D, NT 10-K, NT 10-Q, 3, 4, 5, 144`.
- 8-K `items`: comma-separated string → list; normalise `"2.2"`→`"2.02"`-style only if a real occurrence is found (log counts); empty string → empty list. Items are as listed by EDGAR (filer-declared), which is structured metadata, not text.
- **Completeness:** compare per (quarter, form) counts with the quarterly full-index `master.gz`; list accessions present in the index but not in submissions (e.g. filers whose submissions are incomplete). For those in `EVENT_FORMS` with a mappable CIK, fetch the `.hdr.sgml` header (cap 5,000 requests/run, config) to get `ACCEPTANCE-DATETIME` and `ITEM INFORMATION`; beyond the cap use `ts_basis=filing_date_only`. Report counts. Cross-check: the local 8,250-CIK submissions mirror must agree with the bulk zip on (accession, form, acceptanceDateTime) for every shared accession; mismatches are listed (could indicate a re-issued vintage).

### 6.2 8-K items of interest (documentation for rule writers; all available via `filed("8-K", items=[...])`)
`1.01` material agreement, `1.02` termination, `1.03` bankruptcy, `2.01` completion of acquisition/disposition, `2.02` results of operations (earnings release), `2.03` new financial obligation, `2.05` exit costs, `2.06` impairments, `3.01` delisting notice / listing-rule failure, `3.02` unregistered equity sales, `3.03` modification of holder rights, `4.01` auditor change, `4.02` non-reliance on prior financials, `5.01` change in control, `5.02` officer/director departure/appointment, `5.03` charter/bylaw amendments, `7.01` Reg FD, `8.01` other events, `9.01` exhibits.

### 6.3 Insider transactions
- Quarters 2015q1..latest; tables `SUBMISSION`, `REPORTINGOWNER`, `NONDERIV_TRANS` (derivative tables ingested to `insider_tx` with `table='deriv'` but excluded from buy/sell events). Date format `DD-MON-YYYY`.
- **Buy** line: `TRANS_CODE = 'P'` and `TRANS_ACQUIRED_DISP_CD = 'A'` (open-market or private purchase). **Sell** line: `TRANS_CODE = 'S'` and `'D'`. Other codes (A grants, M exercises, F tax withholding, G gifts, …) are stored, never counted as buy/sell.
- `value = TRANS_SHARES × TRANS_PRICEPERSHARE`; price null or ≤ 0 ⇒ value null and the line is excluded from `min_value` filters (counted). Price outliers: `value > 50 × (issuer's 20d avg dollar volume at available_session)` flagged `value_suspect` and excluded from events (reported) — guards against unit errors in filer data. (Uses only data ≤ available_session.)
- Roles from `REPORTINGOWNER.RPTOWNER_RELATIONSHIP` (comma-separated: `Director`, `Officer`, `TenPercentOwner`, `Other`) and `RPTOWNER_TITLE`. Multiple owners per accession (joint filings) ⇒ one filing event; `n_owners` counts distinct owner CIKs.
- `AFF10B5ONE` (10b5-1 plan checkbox; exists in later quarters only) → `planned`; null where the column does not exist (do not assume false).
- Amendments (`DOCUMENT_TYPE` ending `/A`): **excluded from events by default** (they mostly restate an original; counting them would double-count). Stored in `insider_tx`. Late Form 5s are kept (their acceptance governs availability).
- Acceptance time: join `ACCESSION_NUMBER` to `filings` (any CIK row; acceptance is per accession). Missing ⇒ `ts_basis=filing_date_only` using `FILING_DATE`. Expected: Form 4s appear in the issuer's submissions list (verified example: CIK 0000001750 lists Form `4` rows); insider ingest reports the join rate per year and must reach ≥ 98 % for 2017+ or explain.
- Duplicates across quarterly files (same accession in two quarters) ⇒ keep one (latest file), count.

### 6.4 Delisting classification — D-046
For each sid with a delisting in the identity tables (`securities.delisted_date` or the engine's stale rule), look at the issuer CIK's filings in the window `[last_bar − 180 calendar days, last_bar + 30 calendar days]`:

| rule_id | evidence | class |
|---|---|---|
| R1 | `SC TO-T`/`SC 14D9` (tender offer) AND (8-K item `2.01` or `5.01` or `3.03`, or `25-NSE`) | `cash_buyout` |
| R2 | `DEFM14A` or `PREM14A` or `425` (merger proxy / communications) AND (8-K item `2.01`/`5.01`/`3.03`, or `25-NSE`, or `15-12B` within 30 days after last bar) | `stock_merger` (cash vs stock is not determinable without reading the agreement; both have haircut 0 under D-019d, so the label does not change P&L; the report says "merger (consideration type unknown)") |
| R3 | 8-K item `1.03` (bankruptcy) in the window, no R1/R2 evidence | `failure` |
| R4 | 8-K item `3.01` AND (`25-NSE` or `15-12B`) without R1/R2 evidence, and last raw close < $1 | `failure` |
| — | anything else (incl. a successor link per D-032, uplistings, conflicting evidence R1/R2 + R3) | not written ⇒ `unknown` |

Notes: the classification is used only for **exit pricing of a position already held**, never for signals; using filings up to 30 days after the last bar is justified like D-038b (a holder learns the merger consideration / bankruptcy outcome at the time). It is written to `data/parquet/edgar/delist_classes.parquet`; `Store.delisting_classes()` merges it **under** the hand-curated `reference_manual/delisting_classifications.csv` (manual wins; conflicts listed in the quality report). Every report keeps the D-019d sensitivity line (unknown = −100 %).

### 6.5 XBRL fundamentals (optional)
- From `companyfacts.zip`: concepts (config list) `us-gaap:Revenues|RevenueFromContractWithCustomerExcludingAssessedTax|SalesRevenueNet` (first present), `NetIncomeLoss`, `EarningsPerShareDiluted`, `Assets`, `Liabilities`, `StockholdersEquity`, `NetCashProvidedByUsedInOperatingActivities`, `dei:EntityCommonStockSharesOutstanding`.
- Each fact carries `accn` and `filed` (date only) ⇒ `acceptance_et` via `filings` by accession, fallback `filing_date_only`. A fact is known from its own filing's `available_session`. **As-of value** at t = the value from the latest filing with `available_session ≤ t` for that (concept, period); restatements therefore appear only when the restating filing becomes available (`first_reported` kept for analysis).
- TTM = sum of last 4 quarterly values where each quarter's value is as-of t (Q4 = FY − Q1..Q3 when only FY is filed); null if any missing or periods not contiguous.
- No earnings surprise (no estimates). PEAD research is done with the earnings-release 8-K (`filed("8-K", within=1d, items=["2.02"])`) and the price reaction (`gap`, `return(1)`), which the DSL already expresses — see example rule in §8.

## 7. EventProvider and DSL functions

`trdl.edgar.provider.EdgarEventProvider(paths, sessions, cfg)` implements the M2 `EventProvider` protocol (`flags(kind, args, keys)`) and a new optional method `values(kind, args, keys) -> pl.Series` (Float64, null allowed) for numeric event functions. Contract (unchanged from M2 §10): the value at (sid, t) depends only on events with `available_session ≤ t`. It reads `filing_events`/`insider_events` lazily with a predicate on `available_session ∈ [min(keys.session) − max_window, max(keys.session)]` and the keys' sids (no full-table loads), reuses `InMemoryEventProvider` window semantics (`within=N` ⇒ `sidx(t) − N < sidx(avail) ≤ sidx(t)`, data calendar). `NullEventProvider` remains the default when no EDGAR tables exist (exit 2, message names `trdl edgar ingest`).

DSL library (registry `dsl/functions.py`; all `category="event"`; existing signatures unchanged so existing canonical hashes do not change — new keyword args get defaults and canonicalisation omits defaults):

| function | result | semantics |
|---|---|---|
| `filed(form, within=Nd, items=[...], amended=false)` | bool | M2; `form` matches `form_base` (so `"8-K"` also matches `8-K/A` only if `amended=true`); `items` any-of |
| `insider_buy(within=Nd, min_value=$0, role="any", min_insiders=1, exclude_planned=false)` | bool | ≥ `min_insiders` distinct owners with buy events (each with value ≥ `min_value`; if `min_insiders>1`, `min_value` applies to the window sum) available in the window. `role` ∈ `any | officer | director | ceo_cfo | officer_or_director` (10 %-owners only match `any`) |
| `insider_sell(...)` | bool | mirror with sells; `exclude_planned=true` drops 10b5-1 sells (only where the flag exists) |
| `insider_value(side, within=Nd, role="any")` | dollars | Σ event value in window (0 if none — absence of filings is a known zero, not null, once the sid is mapped; null if the sid has no CIK mapping at t) |
| `insider_count(side, within=Nd, role="any")` | number | distinct owners in window (same null rule) |
| `days_since_filed(form, items=[...], max=252)` | sessions | sessions since the latest matching event's `available_session` (0 if available today); null if none within `max` (D-039 analogue) |

| `fundamental(concept, basis="ttm")` (optional) | number/dollars | as-of-t XBRL value (§6.5); `basis ∈ ttm | q | fy | instant`; concept must be in the configured list (E301 otherwise); null if unknown. Ratios with price use `close × shares` explicitly in the rule |

`side` is a string literal `"buy"`/`"sell"` (E302 otherwise). Warmup = `within − 1` (or `max`). The static checker drops W104 when an EDGAR provider is configured and data exists; it still checks argument types/dims. Window lengths are capped at 252 sessions (E303).

## 8. Example rules 

```
# pead_8k.trdl — post-earnings drift proxy (structured facts only)
name: pead_8k
universe: price > 5 and avg_dollar_volume(20) > 5M
entry: filed("8-K", within=1d, items=["2.02"]) and gap > 0.03 and close > open
exit: held >= 20d or loss > 8%
# insider_cluster.trdl — ≥2 officers/directors buying, ≥ $100k total, in 10 sessions
name: insider_cluster
universe: price > 3 and avg_dollar_volume(20) > 1M
entry: insider_buy(within=10d, min_value=100000, role="officer_or_director", min_insiders=2)
exit: held >= 60d or loss > 15%
```
(Exact syntax follows the M2 grammar.)

## 9. Quality report additions
EDGAR section in the quality report: rows per table; timestamp basis shares per year (submissions/header/filing_date_only); full-index completeness per (year, form); CIK→sid mapping rates per form (mapped / unmapped / multi-class); insider: join rate to acceptance, price-null lines, value_suspect lines, amendments excluded, AFF10B5ONE coverage by quarter; distribution of acceptance time of day (share after 16:00 ET, share within the 15-minute buffer); delisting classes by rule and the count still `unknown`, and how many backtest trades the new classes affect.

## 10. CLI
```
trdl edgar sync [--what submissions,full-index,insider,headers,companyfacts] [--refresh] [--dry-run]   # downloads (§1), prints sizes + free disk first
trdl edgar ingest [--what filings,cik-sid,filing-events,insider,delist,xbrl]                         # builds §4 tables; idempotent
trdl edgar status                                                                                       # tables, row counts, vintages, hashes
trdl edgar show CIK|TICKER [--date D]                                                                   # hand-check: events with acceptance, available_session, source file
```
Exit codes per M1 §14 (3 = data/disk/throttle problem).

## 11. Tests (synthetic data only, built in code; no network in tests — the HTTP layer is faked)

| id | test |
|---|---|
| T-SEC-1 | client: UA required & never logged (caplog/capsys scan for the configured value); token bucket keeps ≤ configured rps under a fake clock; 429 backoff; throttle-403 cooldown; verbatim + sha256 + manifest; idempotent skip; local-mirror hit never writes under the mirror (chmod'd tmp dir); disk guard aborts |
| T-AVAIL-1 | §3.2 table: 08:05, 15:44:59, 15:45:00, 16:05, 21:59 ET; Friday evening; weekend; holiday; early close 12:44/12:45; DST spring-forward and fall-back days (UTC inputs on both sides of the switch); filing_date_only; after last session |
| T-FIL-1 | submissions member parsing (recent + continuation files, columnar arrays of unequal optional keys), items parsing, multi-CIK accession, dedupe; full-index diff |
| T-MAP-1 | CIK→sid PIT: CIK appears later; two share classes; sid changes CIK; subject-company forms; owner-listed Form 4 not mapped to owner; unmapped counted |
| T-INS-1 | buy/sell classification by code+A/D; value null on missing price; amendments excluded; joint filing owners; AFF10B5ONE missing column ⇒ null; role/ceo_cfo; value_suspect; cross-quarter duplicate |
| T-PROV-1 | provider == InMemoryEventProvider on the same events; `within`/`min_value`/`role`/`min_insiders`/`exclude_planned`; numeric functions; **truncation invariance** (events after t never change values ≤ t); key order invariance |
| T-LA-EVT | end-to-end lookahead: shifting one event's acceptance from 15:44 to 15:46 moves the first signal by exactly one session and the fill by one session; an event with acceptance after the run end never affects any trade |
| T-DEL-1 | R1–R4 classification and conflicts; manual CSV overrides; store merge |
| T-XBRL-1 (opt.) | as-of value with a restatement; TTM with Q4 derivation; missing quarter ⇒ null |
| T-E2E-M4 | fixture filings + insider files → `edgar ingest` → `rule check` (no W104) → backtest with `filed(...)` and `insider_buy(...)`; trades hand-verifiable via `edgar show` |

## 12. Proposed decisions
- **P-M4-1** `exchange_calendars` allowed for session close times (early closes) in M4/M5 (§3.2.5).
- **P-M4-2** Availability cutoff = session close − 15 min; filing_date_only ⇒ next session after filing_date (§3.2). Supersedes the M2 §10 proposal ("≤ 16:00").
- **P-M4-3** Company-level events attach to every common share class of the CIK (§5).
- **P-M4-4** Form 4 amendments excluded from events by default; derivative-table transactions never count as buys/sells (§6.3).
- **P-M4-5** Delisting rules R1–R4 (§6.4); the generated table ranks below the hand-curated CSV.
- **P-M4-6** XBRL fundamentals are optional; strategy search may start without them.
