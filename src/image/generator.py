"""
generator.py (image) — Batch FLUX.1-schnell image generation via fal.ai API.

Why fal.ai instead of SageMaker:
    - No GPU management, no OOM, no cold starts to manage
    - ~2s per image on H100 clusters (vs 90s with SageMaker CPU offload)
    - $0.003/image (vs $1.52/hr endpoint whether it works or not)
    - 1000 images = ~$3, done in minutes with async batching

Usage:
    from src.image.generator import generate_all_images
    image_map = generate_all_images(comic_articles)
    # image_map = {article_url: png_bytes}
"""

import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import requests
from tenacity import retry, stop_after_attempt, wait_exponential

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import cfg  # noqa: E402

log = logging.getLogger("gist.image.generator")

# ─────────────────────────────────────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────────────────────────────────────

# FLUX.1-schnell — fast, cheap, great for editorial illustration style
FAL_MODEL      = "fal-ai/flux/schnell"
INVOKE_WORKERS = 10

NEGATIVE_PROMPT = (
    "text, letters, words, speech bubble, thought bubble, caption, banner, watermark, "
    "blurry, low quality, deformed faces, extra limbs, bad anatomy, "
    "flat vector, clip art, 3d render, realistic photo, plastic look, smooth shading, "
    "grayscale, dull colors, stiff pose, symmetrical composition, generic stock art"
)


def _get_fal_key() -> str:
    key = cfg.fal_key
    if not key or key == "PASTE_YOUR_FAL_KEY_HERE":
        raise RuntimeError(
            "FAL_KEY not set in .env — get one at https://fal.ai/dashboard/keys"
        )
    return key


# ─────────────────────────────────────────────────────────────────────────────
#  Single image generation
# ─────────────────────────────────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=4, max=20),
    reraise=True,
)
def _invoke_fal(image_prompt: str, fal_key: str) -> Optional[bytes]:
    """
    Call fal.ai FLUX.1-schnell synchronously. Returns raw PNG bytes or None.
    Uses SyncClient(key=...) to avoid env-var timing issues with the default client.
    """
    from fal_client import SyncClient
    client = SyncClient(key=fal_key)

    result = client.subscribe(
        FAL_MODEL,
        arguments={
            "prompt":                image_prompt,
            "negative_prompt":       NEGATIVE_PROMPT,
            "image_size":            "square_hd",    # 1024×1024
            "num_inference_steps":   4,              # schnell is 4-step
            "num_images":            1,
            "enable_safety_checker": False,
        },
    )

    # result = {"images": [{"url": "https://...", "content_type": "image/jpeg"}], ...}
    images = result.get("images", [])
    if not images:
        log.error("fal.ai returned no images. Full response: %s", result)
        return None

    img_url = images[0]["url"]
    resp = requests.get(img_url, timeout=30)
    resp.raise_for_status()
    return resp.content


# ─────────────────────────────────────────────────────────────────────────────
#  Parallel batch generation
# ─────────────────────────────────────────────────────────────────────────────

def _generate_batch(articles: list[dict], fal_key: str) -> dict[str, bytes]:
    log.info(
        "Generating %d images via fal.ai (%d concurrent workers)…",
        len(articles), INVOKE_WORKERS,
    )

    image_map: dict[str, bytes] = {}
    failed = 0

    def _gen_one(article: dict) -> tuple[str, Optional[bytes]]:
        url    = article.get("url", "")
        prompt = article.get("image_prompt", "")
        if not prompt:
            log.warning("No image_prompt for: %s", article.get("headline", "?")[:60])
            return url, None
        try:
            img = _invoke_fal(prompt, fal_key)
            return url, img
        except Exception as exc:
            log.error("fal.ai failed for [%s]: %s", article.get("headline", "?")[:60], exc)
            return url, None

    with ThreadPoolExecutor(max_workers=INVOKE_WORKERS) as pool:
        futures = {pool.submit(_gen_one, a): a for a in articles}
        done = 0
        total = len(articles)
        for fut in as_completed(futures):
            url, img = fut.result()
            done += 1
            if img:
                image_map[url] = img
                log.info("[%d/%d] ✅ %s", done, total, url[:70])
            else:
                failed += 1
                log.warning("[%d/%d] ❌ failed", done, total)

    log.info(
        "Batch done: %d/%d succeeded, %d failed",
        len(image_map), total, failed,
    )
    return image_map


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_images(articles: list[dict]) -> dict[str, bytes]:
    """
    Generate comic images for all articles via fal.ai FLUX.1-schnell.

    Args:
        articles: List of dicts with 'image_prompt' and 'url' fields.

    Returns:
        {article_url: png_bytes} — only successful images included.
    """
    if not articles:
        log.warning("generate_all_images: no articles to process")
        return {}

    fal_key = _get_fal_key()

    log.info("Starting fal.ai batch for %d articles…", len(articles))
    start = time.time()

    image_map = _generate_batch(articles, fal_key)

    elapsed = time.time() - start
    log.info(
        "fal.ai batch done in %.1fs (%.1fs/image avg). %d images generated.",
        elapsed,
        elapsed / max(len(image_map), 1),
        len(image_map),
    )
    return image_map


log = logging.getLogger("gist.image.generator")


