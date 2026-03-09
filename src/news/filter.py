"""
filter.py — Hard-blocked keyword filter for news articles.

Only removes articles containing explicit harmful/graphic content.
Claude decides everything else about quality and relevance.

Usage:
    from src.news.filter import apply_keyword_filter
    clean_articles = apply_keyword_filter(articles)
"""

import logging
import re
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

log = logging.getLogger("gist.filter")

# ─────────────────────────────────────────────────────────────────────────────
#  Blocked keywords — graphic/harmful content only
#  These are NOT quality filters — Claude handles quality.
#  These protect against generating comics for genuinely harmful topics.
# ─────────────────────────────────────────────────────────────────────────────

BLOCKED_KEYWORDS: list[str] = [
    # Sexual violence
    "rape", "gangrape", "sexual assault", "molestation", "molested",
    # Self-harm
    "suicide", "suicidal", "self-harm", "self harm", "hanged himself",
    "hanged herself", "killed himself", "killed herself",
    # Graphic violence
    "lynching", "lynched", "beheaded", "beheading", "massacre",
    "mass murder", "serial killer", "child abuse", "child sexual",
    "gore", "mutilated", "mutilation", "corpse found", "body parts",
    # Terror (specific graphic acts, not geopolitical discussion)
    "suicide bomber", "suicide bombing", "bomb blast casualties",
]

# Compile once for performance — word-boundary aware, case-insensitive
_BLOCKED_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
    for kw in BLOCKED_KEYWORDS
]


# ─────────────────────────────────────────────────────────────────────────────
#  Filter logic
# ─────────────────────────────────────────────────────────────────────────────

def _is_blocked(article: dict) -> Optional[str]:
    """
    Return the matched blocked keyword if article should be filtered, else None.
    Checks headline + first 500 chars of full_context.
    """
    text_to_check = " ".join([
        article.get("headline", ""),
        article.get("full_context", "")[:500],
    ])

    for pattern in _BLOCKED_PATTERNS:
        match = pattern.search(text_to_check)
        if match:
            return match.group(0)

    return None


def apply_keyword_filter(articles: list[dict]) -> list[dict]:
    """
    Remove articles with hard-blocked content.
    Returns filtered list. Logs every blocked article with reason.

    Args:
        articles: List of article dicts from fetcher.py

    Returns:
        Filtered list of article dicts safe for Claude processing.
    """
    clean    = []
    blocked  = []

    for article in articles:
        matched_kw = _is_blocked(article)
        if matched_kw:
            blocked.append(article)
            log.info(
                "BLOCKED [%s] keyword='%s' — %s",
                article.get("category", "?"),
                matched_kw,
                article.get("headline", "")[:80],
            )
        else:
            clean.append(article)

    log.info(
        "Keyword filter: %d total → %d clean, %d blocked",
        len(articles), len(clean), len(blocked),
    )
    return clean


# ─────────────────────────────────────────────────────────────────────────────
#  Quick smoke-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    test_articles = [
        {"headline": "PM Modi launches new infra scheme worth ₹2L crore", "full_context": "", "category": "GEOPOLITICS_GOVT"},
        {"headline": "Man lynched in Hyderabad over land dispute",          "full_context": "", "category": "STATE_POLITICS"},
        {"headline": "Kohli smashes century in Wankhede test",             "full_context": "", "category": "SPORTS"},
        {"headline": "Suicide bomber attacks convoy in Manipur",           "full_context": "", "category": "GEOPOLITICS_GOVT"},
        {"headline": "Sensex crosses 90,000 for first time",               "full_context": "", "category": "BUSINESS"},
    ]

    result = apply_keyword_filter(test_articles)
    print(f"\nClean articles: {len(result)}")
    for a in result:
        print(f"  ✅  {a['headline']}")
