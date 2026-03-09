"""
s3_uploader.py — Upload comic images to S3 and return signed URLs.

S3 key pattern:
    comics/{YYYY-MM-DD}/{category}/{slug}.png

Usage:
    from src.storage.s3_uploader import upload_comic_image
    result = upload_comic_image(image_bytes, article)
    # result = {"s3_key": "...", "s3_url": "..."}
"""

import hashlib
import logging
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import cfg  # noqa: E402

log = logging.getLogger("gist.s3_uploader")

# ─────────────────────────────────────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────────────────────────────────────

BUCKET          = cfg.s3_bucket_name      # read from S3_BUCKET_NAME in .env
SIGNED_URL_TTL  = 3600 * 24 * 7    # 7-day presigned URL
UPLOAD_WORKERS  = 20                # parallel S3 uploads


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _s3_client():
    import boto3
    return boto3.Session(**cfg.boto3_session_kwargs).client("s3", region_name=cfg.aws_region)


def _make_slug(headline: str, url: str) -> str:
    """
    URL-safe slug from headline + URL hash suffix to avoid collisions.
    e.g. 'sensex-crosses-90000-a3f1b2'
    """
    clean = re.sub(r"[^a-z0-9\s-]", "", headline.lower())
    clean = re.sub(r"\s+", "-", clean.strip())[:50]
    suffix = hashlib.md5(url.encode()).hexdigest()[:6]
    return f"{clean}-{suffix}" if clean else suffix


def _make_s3_key(article: dict, run_date: date = None) -> str:
    """Build S3 key: comics/YYYY-MM-DD/CATEGORY/slug.png"""
    run_date = run_date or date.today()
    category = re.sub(r"[^a-z0-9_]", "", article.get("category", "general").lower())
    slug     = _make_slug(article.get("headline", "article"), article.get("url", ""))
    return f"comics/{run_date.isoformat()}/{category}/{slug}.png"


# ─────────────────────────────────────────────────────────────────────────────
#  Single image upload
# ─────────────────────────────────────────────────────────────────────────────

def upload_comic_image(
    image_bytes: bytes,
    article: dict,
    run_date: date = None,
) -> Optional[dict]:
    """
    Upload one comic image to S3.

    Args:
        image_bytes: Raw PNG bytes from FLUX
        article:     Article dict (needs 'headline', 'url', 'category')
        run_date:    Override date (defaults to today)

    Returns:
        {"s3_key": "comics/...", "s3_url": "https://...presigned..."}
        or None on failure.
    """
    s3_key   = _make_s3_key(article, run_date)
    s3       = _s3_client()

    try:
        s3.put_object(
            Bucket      = BUCKET,
            Key         = s3_key,
            Body        = image_bytes,
            ContentType = "image/png",
        )

        s3_url = s3.generate_presigned_url(
            "get_object",
            Params  = {"Bucket": BUCKET, "Key": s3_key},
            ExpiresIn = SIGNED_URL_TTL,
        )

        log.debug("Uploaded: s3://%s/%s", BUCKET, s3_key)
        return {"s3_key": s3_key, "s3_url": s3_url}

    except Exception as exc:
        log.error("S3 upload failed for [%s]: %s", article.get("headline", "?")[:60], exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  Batch upload — parallel for all comics
# ─────────────────────────────────────────────────────────────────────────────

def upload_all_comics(
    image_map: dict[str, bytes],
    articles_by_url: dict[str, dict],
    run_date: date = None,
) -> list[dict]:
    """
    Upload all comic images in parallel and return enriched article dicts.

    Args:
        image_map:       {article_url: png_bytes}
        articles_by_url: {article_url: article_dict}  (with Claude fields)
        run_date:        Override date (defaults to today)

    Returns:
        List of article dicts enriched with s3_key and s3_url.
        Articles where upload failed are excluded.
    """
    if not image_map:
        log.warning("upload_all_comics: no images to upload")
        return []

    log.info("Uploading %d comic images to S3 (%d concurrent)…",
             len(image_map), UPLOAD_WORKERS)

    results = []

    def _upload_one(url: str, img_bytes: bytes) -> Optional[dict]:
        article = articles_by_url.get(url, {"url": url, "headline": "", "category": ""})
        upload  = upload_comic_image(img_bytes, article, run_date)
        if upload:
            return {**article, **upload}
        return None

    with ThreadPoolExecutor(max_workers=UPLOAD_WORKERS) as pool:
        futures = {
            pool.submit(_upload_one, url, img): url
            for url, img in image_map.items()
        }
        for fut in as_completed(futures):
            result = fut.result()
            if result:
                results.append(result)

    log.info("S3 upload complete: %d/%d succeeded", len(results), len(image_map))
    return results


# ─────────────────────────────────────────────────────────────────────────────
#  Quick smoke-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Create a tiny 1x1 red PNG as test payload
    import struct, zlib

    def _make_test_png() -> bytes:
        def chunk(name, data):
            c = struct.pack(">I", len(data)) + name + data
            return c + struct.pack(">I", zlib.crc32(name + data) & 0xFFFFFFFF)
        ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
        raw  = b"\x00\xff\x00\x00"  # 1 red pixel, no filter
        idat = zlib.compress(raw)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")

    test_article = {
        "url":      "https://example.com/sensex-test",
        "headline": "Sensex Crosses 90000 Mark For First Time",
        "category": "BUSINESS",
    }

    print("Uploading 1x1 test PNG to S3…")
    result = upload_comic_image(_make_test_png(), test_article)
    if result:
        print(f"✅ Uploaded: {result['s3_key']}")
        print(f"   URL: {result['s3_url'][:80]}...")
    else:
        print("❌ Upload failed — check logs")
