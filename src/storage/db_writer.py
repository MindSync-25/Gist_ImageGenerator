"""
db_writer.py — PostgreSQL read/write for deduplication and comic metadata.

Tables managed:
    processed_articles  — rolling 1-day dedupe window
    comics              — generated comic metadata + S3 URLs

Deduplication strategy (O(N)):
    1. One query fetches yesterday's {urls} + {hashes} into Python sets
    2. Python set-lookup filters today's articles in O(N)
    3. After generation: INSERT today → DELETE yesterday

Usage:
    from src.storage.db_writer import (
        ensure_tables,
        get_new_articles_only,
        save_processed_articles,
        save_comics,
        delete_old_articles,
    )
"""

import logging
import sys
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Generator

import psycopg2
import psycopg2.extras

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import cfg  # noqa: E402

log = logging.getLogger("gist.db_writer")


# ─────────────────────────────────────────────────────────────────────────────
#  Connection
# ─────────────────────────────────────────────────────────────────────────────

def _get_conn() -> psycopg2.extensions.connection:
    """Return a new psycopg2 connection using credentials from Secrets Manager."""
    return psycopg2.connect(
        host=cfg.db_host,
        port=cfg.db_port,
        dbname=cfg.db_name,
        user=cfg.db_user,
        password=cfg.db_password,
        connect_timeout=10,
        sslmode=cfg.db_sslmode,
    )


@contextmanager
def _db() -> Generator:
    """Context manager: auto-commit on success, rollback on error, always close."""
    conn = _get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
#  Schema bootstrap
# ─────────────────────────────────────────────────────────────────────────────

def ensure_tables() -> None:
    """
    Create tables if they don't exist. Safe to call on every run.
    Also ensures indexes for fast run_date lookups.
    """
    with _db() as conn:
        with conn.cursor() as cur:
            # ── Dedupe table ────────────────────────────────────────────────
            cur.execute("""
                CREATE TABLE IF NOT EXISTS processed_articles (
                    id             SERIAL PRIMARY KEY,
                    url            TEXT        NOT NULL,
                    headline_hash  TEXT        NOT NULL,
                    headline       TEXT,
                    category       TEXT,
                    run_date       DATE        NOT NULL,
                    processed_at   TIMESTAMP   DEFAULT NOW()
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_pa_run_date
                    ON processed_articles(run_date);
            """)
            cur.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_pa_url_date
                    ON processed_articles(url, run_date);
            """)

            # ── Comics metadata table ────────────────────────────────────────
            cur.execute("""
                CREATE TABLE IF NOT EXISTS comics (
                    id              SERIAL PRIMARY KEY,
                    article_url     TEXT        NOT NULL,
                    headline        TEXT,
                    category        TEXT,
                    run_date        DATE        NOT NULL,
                    tone            TEXT,
                    summary         TEXT,
                    banner_title    TEXT,
                    scene           TEXT,
                    hero_character  TEXT,
                    background      TEXT,
                    dialogue        JSONB,
                    image_prompt    TEXT,
                    s3_key          TEXT,
                    s3_url          TEXT,
                    generated_at    TIMESTAMP   DEFAULT NOW()
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_comics_run_date
                    ON comics(run_date);
            """)

    log.info("Database tables verified/created")


# ─────────────────────────────────────────────────────────────────────────────
#  Deduplication — O(N) via Python set lookup
# ─────────────────────────────────────────────────────────────────────────────

def get_new_articles_only(articles: list[dict]) -> list[dict]:
    """
    O(N) deduplication against yesterday's processed articles.

    Strategy:
        1. ONE DB query → load yesterday's urls + hashes into Python sets
        2. Filter today's articles using O(1) set lookups

    Args:
        articles: Today's fetched + filtered articles

    Returns:
        Only articles not seen in yesterday's run.
    """
    yesterday = date.today() - timedelta(days=1)

    with _db() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute(
                """
                SELECT url, headline_hash
                FROM processed_articles
                WHERE run_date = %s
                """,
                (yesterday,),
            )
            rows = cur.fetchall()

    seen_urls   = {r["url"]           for r in rows}
    seen_hashes = {r["headline_hash"] for r in rows}

    new_articles = [
        a for a in articles
        if a["url"]           not in seen_urls
        and a["headline_hash"] not in seen_hashes
    ]

    log.info(
        "Dedupe: %d today → %d already seen yesterday → %d new",
        len(articles),
        len(articles) - len(new_articles),
        len(new_articles),
    )
    return new_articles


# ─────────────────────────────────────────────────────────────────────────────
#  Write today's articles into processed_articles
# ─────────────────────────────────────────────────────────────────────────────

def save_processed_articles(articles: list[dict], run_date: date = None) -> int:
    """
    Bulk-insert today's processed articles into processed_articles table.
    Uses ON CONFLICT DO NOTHING to safely handle reruns.

    Args:
        articles: Articles that were processed today (post-filter, post-dedupe)
        run_date: Override date (defaults to today)

    Returns:
        Number of rows inserted.
    """
    if not articles:
        return 0

    run_date = run_date or date.today()

    rows = [
        (
            a["url"],
            a["headline_hash"],
            a.get("headline", "")[:500],
            a.get("category", ""),
            run_date,
        )
        for a in articles
    ]

    with _db() as conn:
        with conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO processed_articles
                    (url, headline_hash, headline, category, run_date)
                VALUES %s
                ON CONFLICT (url, run_date) DO NOTHING
                """,
                rows,
                page_size=500,
            )
            inserted = cur.rowcount

    log.info("Saved %d/%d articles to processed_articles (run_date=%s)",
             inserted, len(articles), run_date)
    return inserted


# ─────────────────────────────────────────────────────────────────────────────
#  Write generated comics
# ─────────────────────────────────────────────────────────────────────────────

def save_comics(comics: list[dict], run_date: date = None) -> int:
    """
    Insert generated comic metadata into comics table.

    Args:
        comics: List of dicts containing article fields + Claude fields + S3 fields.
                Expected keys: url, headline, category, tone, summary, banner_title,
                               scene, hero_character, background, dialogue,
                               image_prompt, s3_key, s3_url
        run_date: Override date (defaults to today)

    Returns:
        Number of rows inserted.
    """
    if not comics:
        return 0

    run_date = run_date or date.today()

    rows = [
        (
            c.get("url", ""),
            c.get("headline", "")[:500],
            c.get("category", ""),
            run_date,
            c.get("tone", ""),
            c.get("summary", "")[:500],
            c.get("banner_title", "")[:200],
            c.get("scene", ""),
            c.get("hero_character", "")[:200],
            c.get("background", "")[:500],
            json_safe(c.get("dialogue", [])),
            c.get("image_prompt", ""),
            c.get("s3_key", ""),
            c.get("s3_url", ""),
        )
        for c in comics
    ]

    with _db() as conn:
        with conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO comics
                    (article_url, headline, category, run_date,
                     tone, summary, banner_title, scene,
                     hero_character, background, dialogue,
                     image_prompt, s3_key, s3_url)
                VALUES %s
                """,
                rows,
                page_size=200,
            )
            inserted = cur.rowcount

    log.info("Saved %d comics to database (run_date=%s)", inserted, run_date)
    return inserted


# ─────────────────────────────────────────────────────────────────────────────
#  Rolling cleanup — delete yesterday's data after today's insert
# ─────────────────────────────────────────────────────────────────────────────

def delete_old_articles(keep_days: int = 1) -> int:
    """
    Delete processed_articles older than `keep_days` ago.
    Call AFTER save_processed_articles to maintain rolling window.

    Default: keep only today's data (delete yesterday and older).

    Args:
        keep_days: How many days to keep. Default 1 = only today survives.

    Returns:
        Number of rows deleted.
    """
    cutoff = date.today() - timedelta(days=keep_days)

    with _db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM processed_articles WHERE run_date < %s",
                (cutoff,),
            )
            deleted = cur.rowcount

    log.info("Deleted %d old rows from processed_articles (cutoff=%s)", deleted, cutoff)
    return deleted


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def json_safe(obj) -> str:
    """Convert Python object to JSON string for JSONB columns."""
    import json
    return json.dumps(obj, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
#  Quick smoke-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO)

    print("Ensuring tables exist…")
    ensure_tables()

    print("Testing dedupe with 2 fake articles…")
    fake_articles = [
        {
            "url":           "https://example.com/test-1",
            "headline_hash": "aaa111",
            "headline":      "Test Article One",
            "category":      "BUSINESS",
        },
        {
            "url":           "https://example.com/test-2",
            "headline_hash": "bbb222",
            "headline":      "Test Article Two",
            "category":      "SPORTS",
        },
    ]

    new_articles = get_new_articles_only(fake_articles)
    print(f"New (not seen yesterday): {len(new_articles)}")

    inserted = save_processed_articles(new_articles)
    print(f"Inserted: {inserted} rows")

    print("All DB tests passed ✅")
