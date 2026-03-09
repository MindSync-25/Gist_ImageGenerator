"""
fetcher.py — RSS feed fetcher with deep article scraping.

Fetches from all news pillars in parallel, then deep-scrapes each
article URL via trafilatura to extract full article text.

Usage:
    from src.news.fetcher import fetch_all_articles
    articles = fetch_all_articles()
"""

import hashlib
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import feedparser
import trafilatura
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

log = logging.getLogger("gist.fetcher")

# ─────────────────────────────────────────────────────────────────────────────
#  News Pillars — all RSS feeds grouped by category
# ─────────────────────────────────────────────────────────────────────────────

PILLARS: dict[str, list[str]] = {

    # ── 1. Politics: Geopolitics + Indian national + KA / AP / Telangana ────
    "POLITICS": [
        "https://www.thehindu.com/news/national/feeder/default.rss",          # The Hindu national
        "https://feeds.feedburner.com/ndtvnews-india-news",                    # NDTV India
        "https://indianexpress.com/feed/",                                     # Indian Express
        "https://timesofindia.indiatimes.com/rssfeeds/296589292.cms",          # TOI national
        "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml",     # HT India
        "https://www.thehindu.com/news/states/telangana/feeder/default.rss",   # Telangana
        "https://www.thehindu.com/news/states/andhra-pradesh/feeder/default.rss", # Andhra Pradesh
        "https://www.thehindu.com/news/states/karnataka/feeder/default.rss",   # Karnataka
        "https://theprint.in/feed/",                                           # The Print (geopolitics)
    ],

    # ── 2. Entertainment: Tollywood + Sandalwood + Bollywood (actor-focused) ─
    "ENTERTAINMENT": [
        "https://www.123telugu.com/feed",                                      # Tollywood
        "https://www.greatandhra.com/rss/movies.xml",                          # Tollywood
        "https://idlebrain.com/news/rss.xml",                                  # Tollywood
        "https://www.cinejosh.com/rss/telugu-movie-news.xml",                  # Tollywood
        "https://www.filmibeat.com/rss/kannada.xml",                           # Sandalwood
        "https://www.filmibeat.com/rss/hindi.xml",                             # Bollywood
        "https://timesofindia.indiatimes.com/rssfeeds/1081479906.cms",         # TOI entertainment
        "https://www.bollywoodhungama.com/rss/news.xml",                       # Bollywood
    ],

    # ── 3. Cricket ───────────────────────────────────────────────────────────
    "CRICKET": [
        "https://www.thehindu.com/sport/cricket/feeder/default.rss",           # The Hindu cricket
        "https://sports.ndtv.com/rss/feeds/cricket-news",                      # NDTV Sports cricket
        "https://timesofindia.indiatimes.com/rssfeeds/4719161.cms",            # TOI sports
        "https://www.espncricinfo.com/rss/content/story/feeds/0.xml",          # ESPNCricinfo
    ],

    # ── 4. Business: Stock market + companies + gold/silver ─────────────────
    "BUSINESS": [
        "https://economictimes.indiatimes.com/rssfeedsdefault.cms",            # ET home
        "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",# ET markets
        "https://www.business-standard.com/rss/home_page_top_stories.rss",    # BS
        "https://www.livemint.com/rss/news",                                   # LiveMint
        "https://www.moneycontrol.com/rss/latestnews.xml",                     # Moneycontrol
        "https://feeds.feedburner.com/ndtvprofit-latest",                      # NDTV Profit
    ],

    # ── 5. Trending: Viral / buzzing / pop-culture news ─────────────────────
    "TRENDING": [
        "https://scroll.in/feed",                                              # Scroll
        "https://www.thequint.com/feed",                                       # The Quint
        "https://www.news18.com/rss/india.xml",                                # News18
        "https://feeds.feedburner.com/zeenews/india",                          # Zee News
        "https://timesofindia.indiatimes.com/rssfeeds/664.cms",                # TOI trending
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────────────────────────────────────

MAX_ARTICLES_PER_FEED  = 50      # pull up to 50 per feed → ~1000 total across all pillars
FETCH_TIMEOUT_S        = 12      # HTTP timeout for RSS + scraping
SCRAPE_MAX_CHARS       = 1500    # max chars of article body to send Claude
FETCH_WORKERS          = 30      # parallel RSS fetch threads
SCRAPE_WORKERS         = 50      # parallel deep-scrape threads

# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_title(title: str) -> str:
    """Lowercase + strip punctuation for deduplication hashing."""
    import re
    return re.sub(r"[^a-z0-9\s]", "", title.lower()).strip()


def _headline_hash(title: str) -> str:
    """MD5 of normalized headline — used for cross-day deduplication."""
    return hashlib.md5(_normalize_title(title).encode()).hexdigest()


def _parse_published(entry) -> str:
    """Extract publish datetime from feedparser entry, fallback to now."""
    try:
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            import time as _time
            return datetime.fromtimestamp(
                _time.mktime(entry.published_parsed), tz=timezone.utc
            ).isoformat()
    except Exception:
        pass
    return datetime.now(timezone.utc).isoformat()


# ─────────────────────────────────────────────────────────────────────────────
#  Step 1 — RSS fetch (parallel across all feeds)
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_one_feed(feed_url: str, category: str) -> list[dict]:
    """Fetch a single RSS feed and return raw article stubs."""
    try:
        parsed = feedparser.parse(
            feed_url,
            agent="Mozilla/5.0 (compatible; GISTBot/1.0)",
            request_headers={"Accept": "application/rss+xml,application/xml,*/*"},
        )
        articles = []
        for entry in parsed.entries[:MAX_ARTICLES_PER_FEED]:
            title = getattr(entry, "title", "").strip()
            url   = getattr(entry, "link",  "").strip()
            if not title or not url:
                continue
            summary = getattr(entry, "summary", "") or getattr(entry, "description", "") or ""
            articles.append({
                "headline":      title,
                "headline_hash": _headline_hash(title),
                "url":           url,
                "summary_rss":   summary[:500],  # raw RSS summary, kept for fallback
                "category":      category,
                "published":     _parse_published(entry),
                "fetched_at":    datetime.now(timezone.utc).isoformat(),
            })
        log.debug("Feed %s → %d articles", feed_url, len(articles))
        return articles
    except Exception as exc:
        log.warning("Feed failed [%s]: %s", feed_url, exc)
        return []


def fetch_rss_all() -> list[dict]:
    """
    Fetch all RSS feeds in parallel.
    Returns raw article stubs (no full text yet).
    """
    tasks: list[tuple[str, str]] = []
    for category, urls in PILLARS.items():
        for url in urls:
            tasks.append((url, category))

    raw: list[dict] = []
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        futures = {pool.submit(_fetch_one_feed, url, cat): url for url, cat in tasks}
        for fut in as_completed(futures):
            raw.extend(fut.result())

    # In-session deduplication by URL and headline hash
    seen_urls   = set()
    seen_hashes = set()
    unique = []
    for a in raw:
        if a["url"] in seen_urls or a["headline_hash"] in seen_hashes:
            continue
        seen_urls.add(a["url"])
        seen_hashes.add(a["headline_hash"])
        unique.append(a)

    log.info("RSS fetch complete: %d feeds → %d unique articles", len(tasks), len(unique))
    return unique


# ─────────────────────────────────────────────────────────────────────────────
#  Step 2 — Deep scrape (parallel via trafilatura)
# ─────────────────────────────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=4))
def _scrape_one(url: str) -> Optional[str]:
    """Download and extract article text. Returns first SCRAPE_MAX_CHARS chars."""
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return None
        text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=False,
            no_fallback=False,
        )
        if text:
            return text[:SCRAPE_MAX_CHARS].strip()
    except Exception:
        pass
    return None


def deep_scrape(articles: list[dict]) -> list[dict]:
    """
    Parallel deep-scrape for all articles.
    Adds 'full_context' field. Falls back to RSS summary if scrape fails.
    """
    def _scrape_article(article: dict) -> dict:
        text = None
        try:
            text = _scrape_one(article["url"])
        except Exception as exc:
            log.debug("Scrape failed [%s]: %s", article["url"], exc)
        article["full_context"] = text or article.get("summary_rss", "")
        return article

    log.info("Deep-scraping %d articles with %d workers…", len(articles), SCRAPE_WORKERS)
    results = []
    with ThreadPoolExecutor(max_workers=SCRAPE_WORKERS) as pool:
        futures = {pool.submit(_scrape_article, a): a["url"] for a in articles}
        for fut in as_completed(futures):
            results.append(fut.result())

    scraped_count = sum(1 for a in results if len(a.get("full_context", "")) > 100)
    log.info("Deep-scrape complete: %d/%d articles have full text", scraped_count, len(results))
    return results


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_all_articles(max_total: int = 0) -> list[dict]:
    """
    Full fetch pipeline:
      1. Parallel RSS fetch across all pillars
      2. Optional cap to max_total articles (before scraping, saves time in tests)
      3. Parallel deep-scrape for full article text

    Args:
        max_total: If > 0, cap total articles before deep-scraping.
                   e.g. max_total=50 → fetch RSS stubs (~3s), slice to 50,
                   then scrape only those 50 (~10s) instead of all 600 (~2min).

    Returns list of article dicts ready for filtering + deduplication.
    Each article has:
        headline, headline_hash, url, full_context, summary_rss,
        category, published, fetched_at
    """
    articles = fetch_rss_all()
    if max_total > 0 and len(articles) > max_total:
        log.info("Capping fetch at %d articles (max_total limit)", max_total)
        articles = articles[:max_total]
    articles = deep_scrape(articles)
    return articles


# ─────────────────────────────────────────────────────────────────────────────
#  Quick smoke-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO)
    articles = fetch_all_articles()
    print(f"\nTotal articles fetched: {len(articles)}")
    for a in articles[:3]:
        print(json.dumps({
            "headline":     a["headline"],
            "category":     a["category"],
            "url":          a["url"],
            "context_len":  len(a.get("full_context", "")),
        }, indent=2))
