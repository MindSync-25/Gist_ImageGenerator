"""
view_comics.py — Download today's comic images from S3 and open them locally.

Usage:
    python view_comics.py              # download + open today's comics
    python view_comics.py --date 2026-03-09
    python view_comics.py --limit 5    # open first 5 only
"""

import argparse
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env", override=True)

from config import cfg

OUT_DIR = PROJECT_ROOT / "downloaded_comics"


def download_and_view(run_date: str = None, limit: int = 20):
    import boto3

    run_date = run_date or date.today().isoformat()
    prefix   = f"comics/{run_date}/"
    bucket   = cfg.s3_bucket_name

    print(f"\n[GIST] Downloading comics from s3://{bucket}/{prefix}")

    s3 = boto3.Session(**cfg.boto3_session_kwargs).client("s3", region_name=cfg.aws_region)

    # List all images for the day
    paginator = s3.get_paginator("list_objects_v2")
    pages     = paginator.paginate(Bucket=bucket, Prefix=prefix)

    keys = []
    for page in pages:
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".png"):
                keys.append(obj["Key"])

    if not keys:
        print(f"\n  No images found in s3://{bucket}/{prefix}")
        print("  Make sure the pipeline ran with image generation enabled.")
        return

    keys = keys[:limit]
    print(f"  Found {len(keys)} images — downloading {len(keys)}...\n")

    OUT_DIR.mkdir(exist_ok=True)

    downloaded = []
    for key in keys:
        filename = key.replace("/", "_").replace("comics_", "")
        local_path = OUT_DIR / filename
        print(f"  ↓ {key.split('/')[-1]}")
        s3.download_file(bucket, key, str(local_path))
        downloaded.append(local_path)

    print(f"\n  Saved to: {OUT_DIR}\n")

    # Open all images with default Windows viewer
    print(f"  Opening {len(downloaded)} images...\n")
    for path in downloaded:
        os.startfile(str(path))

    print(f"[GIST] Done! {len(downloaded)} comic images opened.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date",  default=None,  help="Run date YYYY-MM-DD (default: today)")
    parser.add_argument("--limit", type=int, default=20, help="Max images to download (default: 20)")
    args = parser.parse_args()
    download_and_view(run_date=args.date, limit=args.limit)
