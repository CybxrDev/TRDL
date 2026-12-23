"""Download Massive flat files (us_stocks_sip day/minute aggs) newer than the raw archive.

Usage: uv run python scripts/acquire/flatfiles_sync.py [--after YYYY-MM-DD] [--datasets day_aggs_v1,minute_aggs_v1] [--mode new|changed|all]

--mode new (default): files dated after --after (default = latest date in $TRDL_RAW_ROOT/us_stocks_sip/<dataset>).
--mode changed: additionally every remote file whose size differs from the raw-archive copy
               (Massive re-issued day_aggs_v1 files on 2026-12-14; see docs/DATA.md).
--mode all: every file currently downloadable (the rolling window), i.e. a complete current vintage.
Files outside the rolling 10-year window are listed by S3 but GET returns 403; they are skipped.
Files land in data/flatfiles/us_stocks_sip/<dataset>/YYYY/MM/ (same layout as raw).
Idempotent: a file whose .sha256 sidecar matches and whose size matches S3 is skipped.
Manifest: data/flatfiles/manifest.jsonl
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boto3  # noqa: E402
from _common import (
    FLATFILES,
    ROOT,
    append_manifest,
    assert_not_raw,
    env,
    now_utc,
    raw_root,
    sha256_file,
    verified,
)  # noqa: E402
from botocore.config import Config  # noqa: E402
from botocore.exceptions import ClientError  # noqa: E402

BUCKET = "flatfiles"
ENDPOINT = "https://files.massive.com"
MIN_FREE_GB = 20


def s3_client():
    return boto3.session.Session(
        aws_access_key_id=env("MASSIVE_S3_ACCESS_KEY"),
        aws_secret_access_key=env("MASSIVE_S3_SECRET_KEY"),
    ).client(
        "s3",
        endpoint_url=ENDPOINT,
        config=Config(signature_version="s3v4", retries={"max_attempts": 8, "mode": "adaptive"}),
    )


def latest_raw(dataset: str) -> str:
    base = raw_root() / "us_stocks_sip" / dataset
    names = sorted(p.name[:10] for p in base.glob("*/*/*.csv.gz"))
    return names[-1] if names else "0000-00-00"


def list_keys(s3, prefix: str):
    pag = s3.get_paginator("list_objects_v2")
    for page in pag.paginate(Bucket=BUCKET, Prefix=prefix):
        yield from page.get("Contents", [])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--after", help="download files with date > this (default: latest in raw root)")
    ap.add_argument("--datasets", default="day_aggs_v1,minute_aggs_v1")
    ap.add_argument(
        "--from",
        dest="from_",
        help="for changed/all: ignore dates before this (default: earliest raw date)",
    )
    ap.add_argument("--mode", choices=["new", "changed", "all"], default="new")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    s3 = s3_client()
    manifest = FLATFILES / "manifest.jsonl"
    for ds in a.datasets.split(","):
        after = a.after or latest_raw(ds)
        start_year = int(after[:4]) if a.mode == "new" else 2003
        rawbase = raw_root() / "us_stocks_sip" / ds
        from_ = a.from_ or min(p.name[:10] for p in rawbase.glob("*/*/*.csv.gz"))
        todo = []
        for y in range(start_year, 2100):
            objs = list(list_keys(s3, f"us_stocks_sip/{ds}/{y}/"))
            if not objs and y > int(after[:4]):
                break
            for o in objs:
                d = o["Key"].rsplit("/", 1)[-1][:10]
                rawf = rawbase / d[:4] / d[5:7] / f"{d}.csv.gz"
                if d > after:
                    todo.append(o)
                elif d < from_:
                    continue
                elif (
                    a.mode == "changed"
                    and (not rawf.exists() or rawf.stat().st_size != o["Size"])
                    or a.mode == "all"
                ):
                    todo.append(o)
        total = sum(o["Size"] for o in todo)
        free = shutil.disk_usage(ROOT).free
        print(
            f"{ds}: {len(todo)} files after {after}, {total / 1e9:.2f} GB; free {free / 1e9:.1f} GB"
        )
        if free - total < MIN_FREE_GB * 1e9:
            raise SystemExit("not enough free disk (keep >= 20 GB)")
        if a.dry_run:
            continue
        n_forbidden = 0
        for o in todo:
            dest = FLATFILES / o["Key"]
            assert_not_raw(dest)
            if verified(dest) and dest.stat().st_size == o["Size"]:
                print(f"  skip {o['Key']}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".gz.part")
            try:
                s3.download_file(BUCKET, o["Key"], str(tmp))
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code")
                if code in ("403", "AccessDenied", "Forbidden"):
                    n_forbidden += 1
                    continue
                raise
            if tmp.stat().st_size != o["Size"]:
                raise RuntimeError(f"size mismatch {o['Key']}")
            tmp.replace(dest)
            digest = sha256_file(dest)
            dest.with_suffix(".gz.sha256").write_text(f"{digest}  {dest.name}\n")
            append_manifest(
                manifest,
                {
                    "endpoint": f"s3://{BUCKET}/{o['Key']}",
                    "params": {"endpoint_url": ENDPOINT},
                    "fetched_at": now_utc(),
                    "path": str(dest.relative_to(ROOT)),
                    "sha256": digest,
                    "bytes": o["Size"],
                    "s3_last_modified": o["LastModified"].isoformat(),
                    "etag": o["ETag"].strip('"'),
                    "http_status": 200,
                },
            )
            print(f"  got  {o['Key']} {o['Size'] / 1e6:.1f} MB")
        print(f"{ds}: {n_forbidden} files listed but 403 (outside plan window)")


if __name__ == "__main__":
    main()
