# acceptance-time — acceptance timestamp verification 

Question: is the submissions-JSON `acceptanceDateTime` genuine UTC? Header `ACCEPTANCE-DATETIME` is in America/New_York wall time. If the submissions field is genuine UTC, the gap between the two is UTC−4 in EDT and UTC−5 in EST. If the field is really an ET wall time labelled `Z`, or uses a fixed offset, the gap would be 0, or it would be the same offset all year.

Method: the files were fetched through `trdl.edgar.client.SecClient`, which allows at most 8 req/s. The submissions JSON and the two local headers were read in place from the read-only mirror (`source=local_mirror`). The two EST-season headers were downloaded from sec.gov: 2 requests, 2,160 bytes, stored under `data/raw_api/sec/` with sha256 sidecars and manifest lines. Parsing used `trdl.edgar.timing.parse_submissions_ts` → `to_et` and `parse_header_ts`.

| accession | form | season | header ACCEPTANCE-DATETIME (ET) | submissions acceptanceDateTime | header → aware | submissions → ET | equal | header source | header sha256 |
|---|---|---|---|---|---|---|---|---|---|
| 0001144204-11-045676 (CIK 109177) | 8-K | EDT | 20110811162432 | 2011-08-11T20:24:32.000Z | 16:24:32−04:00 | 16:24:32−04:00 | ✓ | local mirror | 50ff0f45…f9135e40 |
| 0000713095-08-000011 (CIK 713095) | 8-K | EDT | 20080429082425 | 2008-04-29T12:24:25.000Z | 08:24:25−04:00 | 08:24:25−04:00 | ✓ | local mirror | 894443f0…4805d06c |
| **0000109177-15-000002** (CIK 109177) | 8-K | **EST** (Jan 13) | 20150113100443 | 2015-01-13T15:04:43.000Z | 10:04:43−05:00 | 10:04:43−05:00 | ✓ | sec.gov (new) | 61d65b6a…985db6271c |
| **0000000000-16-062445** (CIK 109177) | UPLOAD | **EST** (Jan 26) | 20160126133534 | 2016-01-26T18:35:34.000Z | 13:35:34−05:00 | 13:35:34−05:00 | ✓ | sec.gov (new) | 48f729c1…4e4040bd7 |

Full sha256 values are in `data/raw_api/sec/manifest.jsonl`. The submissions files came from the mirror: `CIK0000109177.json` sha256 659bcfa2… and `CIK0000713095.json` sha256 a4184f44…, plus their `-submissions-001` continuation files.

**Result:** The header-to-submissions offset is −4 h on the EDT dates and −5 h on the January dates. `acceptanceDateTime` is genuine UTC, and converting it with the tz database (`America/New_York`) reproduces the header ET wall time in both seasons. The submissions ingest ingest may trust `acceptance_utc` (spec §3.1).

Limits: the check covers 4 filings from 2 filers. All four agree, and a fixed-offset or wall-time-as-UTC bug would have broken at least one of the two seasons.
