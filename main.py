"""
main.py — GIST daily comic pipeline orchestrator.

Pipeline (runs once daily, ~30 min):
    1. RSS Fetch      — all pillars, parallel, ~1000 articles
    2. Keyword Filter — hard-block only (violence/explicit content)
    3. RDS Dedupe     — O(N) set-diff against yesterday's run
    4. Claude Haiku   — 20 concurrent calls → tone + summary + comic script + image prompt
    5. FLUX Batch     — 3-instance SageMaker endpoint, 10 concurrent invocations
    6. S3 Upload      — parallel PNG upload to gist-comics-storage
    7. RDS Save       — bulk insert comics metadata
    8. RDS Cleanup    — delete yesterday's processed_articles (rolling 1-day window)

Run:
    python main.py
    python main.py --dry-run        # fetch + filter + dedupe only, no Claude/FLUX/S3
    python main.py --no-images      # run Claude but skip FLUX (prompts only)
"""

import argparse
import logging
import sys
import time
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import cfg, setup_logging  # noqa: E402

setup_logging()
log = logging.getLogger("gist.main")

# ─────────────────────────────────────────────────────────────────────────────
#  Imports (after path setup)
# ─────────────────────────────────────────────────────────────────────────────

from src.news.fetcher       import fetch_all_articles          # noqa: E402
from src.news.filter        import apply_keyword_filter        # noqa: E402
from src.ai.generator       import generate_comic_scripts      # noqa: E402
from src.image.generator     import generate_all_images         # noqa: E402
from src.image.html_renderer import render_comic               # noqa: E402
from src.storage.s3_uploader import upload_all_comics          # noqa: E402
from src.storage.db_writer  import (                           # noqa: E402
    ensure_tables,
    get_new_articles_only,
    save_processed_articles,
    save_comics,
    delete_old_articles,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(dry_run: bool = False, no_images: bool = False, limit: int = 0) -> dict:
    """
    Execute the full daily comic generation pipeline.

    Args:
        dry_run:   If True, stop after dedupe — no Claude, no FLUX, no S3, no DB writes.
        no_images: If True, run Claude but skip FLUX image generation.
        limit:     If > 0, cap articles at this number after dedupe (for testing).

    Returns:
        Stats dict summarising what happened.
    """
    pipeline_start = time.time()
    run_date       = date.today()
    stats          = {
        "run_date":        run_date.isoformat(),
        "fetched":         0,
        "after_filter":    0,
        "new_articles":    0,
        "claude_success":  0,
        "images_generated":0,
        "s3_uploaded":     0,
        "comics_saved":    0,
        "duration_s":      0,
    }

    log.info("=" * 60)
    log.info("GIST daily pipeline starting  |  run_date=%s", run_date)
    log.info("=" * 60)

    # ── Step 0: ensure DB tables exist ──────────────────────────────────────
    log.info("Step 0 │ Bootstrapping database tables…")
    ensure_tables()

    # ── Step 1: RSS Fetch ────────────────────────────────────────────────────
    log.info("Step 1 │ Fetching RSS feeds + deep scraping…")
    t = time.time()
    articles = fetch_all_articles(max_total=limit)
    stats["fetched"] = len(articles)
    log.info("Step 1 done │ %d articles in %.1fs", len(articles), time.time() - t)

    if not articles:
        log.warning("No articles fetched — aborting pipeline")
        return _finish(stats, pipeline_start)

    # ── Step 2: Keyword Filter ───────────────────────────────────────────────
    log.info("Step 2 │ Applying keyword filter…")
    articles = apply_keyword_filter(articles)
    stats["after_filter"] = len(articles)
    log.info("Step 2 done │ %d articles after filter", len(articles))

    # ── Step 3: Deduplication ────────────────────────────────────────────────
    log.info("Step 3 │ RDS deduplication (rolling 1-day window)…")
    t = time.time()
    articles = get_new_articles_only(articles)
    stats["new_articles"] = len(articles)
    log.info("Step 3 done │ %d new articles in %.1fs", len(articles), time.time() - t)

    if not articles:
        log.info("All articles already processed — nothing to do today")
        return _finish(stats, pipeline_start)

    if dry_run:
        log.info("DRY RUN — stopping here (no Claude, FLUX, or DB writes)")
        return _finish(stats, pipeline_start)

    # ── Step 4: Claude Haiku — comic script generation ───────────────────────
    log.info("Step 4 | Generating comic scripts via Nova Micro (%d articles)...", len(articles))
    t = time.time()
    comic_articles = generate_comic_scripts(articles)
    stats["claude_success"] = len(comic_articles)
    log.info("Step 4 done │ %d/%d scripts in %.1fs",
             len(comic_articles), len(articles), time.time() - t)

    if not comic_articles:
        log.error("Claude returned 0 scripts — aborting")
        return _finish(stats, pipeline_start)

    # ── Step 5: FLUX image generation ───────────────────────────────────────
    if no_images:
        log.info("Step 5 │ Skipping image generation (--no-images flag)")
        image_map = {}
    else:
        log.info("Step 5 │ Generating images via SageMaker FLUX (%d articles)…",
                 len(comic_articles))
        t = time.time()
        image_map = generate_all_images(comic_articles)
        stats["images_generated"] = len(image_map)
        log.info("Step 5 done │ %d images in %.1fs", len(image_map), time.time() - t)

    # ── Step 5.5: HTML overlay — banner + dialogue cards ─────────────────────
    if image_map:
        log.info("Step 5.5 │ Rendering comic overlays (banner + dialogue)…")
        t = time.time()
        articles_by_url = {a["url"]: a for a in comic_articles}
        rendered_map: dict[str, bytes] = {}
        for url, img_bytes in image_map.items():
            article = articles_by_url.get(url, {})
            banner  = article.get("banner_title", "GIST")
            chars   = article.get("characters", [])
            rendered_map[url] = render_comic(img_bytes, banner, chars)
        image_map = rendered_map
        log.info("Step 5.5 done │ %d images rendered in %.1fs",
                 len(image_map), time.time() - t)

    # ── Step 6: S3 Upload ────────────────────────────────────────────────────
    if image_map:
        log.info("Step 6 │ Uploading %d images to S3…", len(image_map))
        t = time.time()
        articles_by_url = {a["url"]: a for a in comic_articles}
        uploaded_comics  = upload_all_comics(image_map, articles_by_url, run_date)
        stats["s3_uploaded"] = len(uploaded_comics)
        log.info("Step 6 done │ %d uploaded in %.1fs", len(uploaded_comics), time.time() - t)
    else:
        uploaded_comics = []
        log.info("Step 6 │ No images to upload — skipping")

    # ── Step 7: RDS save ─────────────────────────────────────────────────────
    log.info("Step 7 │ Saving to database…")
    t = time.time()

    # Save all processed articles (for dedupe tomorrow)
    save_processed_articles(articles, run_date)

    # Save comic metadata (only for articles that have an image)
    if uploaded_comics:
        saved = save_comics(uploaded_comics, run_date)
        stats["comics_saved"] = saved
    elif no_images:
        # Save comic metadata without S3 URL (prompts-only mode)
        saved = save_comics(
            [{**a, "s3_key": "", "s3_url": ""} for a in comic_articles],
            run_date,
        )
        stats["comics_saved"] = saved

    log.info("Step 7 done │ DB writes in %.1fs", time.time() - t)

    # ── Step 8: Cleanup old dedupe data ─────────────────────────────────────
    log.info("Step 8 │ Cleaning up old dedupe data…")
    deleted = delete_old_articles(keep_days=1)
    log.info("Step 8 done │ Deleted %d old rows", deleted)

    return _finish(stats, pipeline_start)


def _finish(stats: dict, start: float) -> dict:
    stats["duration_s"] = round(time.time() - start, 1)
    log.info("=" * 60)
    log.info("PIPELINE COMPLETE")
    log.info("  Run date        : %s", stats["run_date"])
    log.info("  Fetched         : %d articles", stats["fetched"])
    log.info("  After filter    : %d articles", stats["after_filter"])
    log.info("  New (deduped)   : %d articles", stats["new_articles"])
    log.info("  Claude success  : %d scripts",  stats["claude_success"])
    log.info("  Images generated: %d",           stats["images_generated"])
    log.info("  S3 uploaded     : %d",           stats["s3_uploaded"])
    log.info("  Comics saved    : %d",           stats["comics_saved"])
    log.info("  Total time      : %.1fs (%.1fm)",
             stats["duration_s"], stats["duration_s"] / 60)
    log.info("=" * 60)
    return stats


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(
        description="GIST daily comic pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                   # full run
  python main.py --dry-run         # fetch + filter + dedupe only
  python main.py --no-images       # Claude scripts only, skip FLUX
        """,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch + filter + dedupe only. No Claude, FLUX, S3, or DB writes.",
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Run Claude but skip FLUX image generation.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        metavar="N",
        help="Cap articles at N after dedupe (for testing). 0 = no limit.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args  = _parse_args()
    stats = run_pipeline(dry_run=args.dry_run, no_images=args.no_images, limit=args.limit)
    sys.exit(0 if stats["fetched"] > 0 else 1)
