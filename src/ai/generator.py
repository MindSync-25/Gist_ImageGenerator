"""
generator.py (ai) â€” Comic script generator via Grok 4.1 Fast (xAI API).

Uses grok-4-1-fast-non-reasoning via api.x.ai (OpenAI-compatible).
10 concurrent workers. Cost: $0.20 input / $0.50 output per 1M tokens.
~$0.22/day for 600 articles.

Usage:
    from src.ai.generator import generate_comic_scripts
    enriched = generate_comic_scripts(articles)
"""

import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402
load_dotenv(PROJECT_ROOT / ".env", override=True)

log = logging.getLogger("gist.ai.generator")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Config  (read AFTER load_dotenv so env vars are populated)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

XAI_BASE_URL = "https://api.x.ai/v1"
MODEL_ID     = os.getenv("XAI_MODEL", "grok-4-1-fast-non-reasoning")
WORKERS      = 10     # xAI has generous rate limits
MAX_TOKENS   = 800
TEMPERATURE  = 1.0    # Grok shines at max creativity


def _get_api_key() -> str:
    """Read key at call-time so it's always fresh from env."""
    return os.getenv("XAI_API_KEY", "")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Prompts
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

SYSTEM_PROMPT = """
You are a professional editorial comic writer for GIST, India's sharpest news satire app.
Convert a news article into a SINGLE-PANEL comic script. Be sharp, restrained, and visual.

═══════════════════════════════════════════════
 LANGUAGE — ENGLISH FIRST, ALWAYS
═══════════════════════════════════════════════
Write ALL dialogue in ENGLISH.
Use a single Hindi/regional word ONLY when it genuinely makes the joke land harder:
  OK:   "Economy is booming, bhai. Tell that to my EMI."
  OK:   "Arre, another scam? How original."
  WRONG: "Mei kya patha yaar" — bad spelling, full Hindi sentence, not punchy
  WRONG: "Yaar, ab kya hoga?" — do NOT write full Hindi sentences
One casual word (bhai, arre, yaar, accha) at most. Never a full Hindi sentence.

═══════════════════════════════════════════════
 CONTENT RULES — NON-NEGOTIABLE
═══════════════════════════════════════════════
- Dialogue is STYLIZED COMIC COMMENTARY, not a real quote.
- Never invent exact statements or put words in real people's mouths.
- Keep sports/entertainment playful, not cruel. Politics sharp, not defamatory.
- Tragic stories: find the systemic failure, not the personal grief.
- PUNCH UP — mock systems, bureaucracy, institutions. Never ordinary people.
- Max 2 characters. Max 10 words per dialogue line.

RELIGION-SENSITIVITY RULES (CRITICAL):
- Respect all religions equally. No hate, slurs, ridicule, or demeaning stereotypes.
- GIST is culturally rooted in Sanatana Dharma values, while maintaining equal respect for all faiths.
- Never mock deities, prophets, gurus/saints, scriptures, temples/mosques/churches, or sacred rituals.
- If a story involves religion, satire must target governance, corruption, or hypocrisy — never faith itself.
- Never frame any religion's practices, symbols, or believers in a derogatory way.

═══════════════════════════════════════════════
 CHARACTER RULES
═══════════════════════════════════════════════
Describe characters by ROLE + APPEARANCE. Avoid putting the real person's name as the speaker
of invented dialogue — describe them visually instead.

If the article features a real, recognisable person:
  → Describe their well-known look: clothes, expression, signature gesture.
  → Example (RGV): "a filmmaker in dark sunglasses and black shirt, arms dramatically raised"
  → Example (Modi): "a leader in white kurta and salt-and-pepper beard, hands folded"
  → Example (Rohit Sharma): "a cricketer in blue India jersey, captain's armband, tired look"

If no specific real person is the subject, use an archetype:
  - Ramu Kaka: worn kurta-pajama, chappals, eternally confused expression
  - Neta Ji: white khadi kurta, saffron scarf, smug grin, hands folded
  - Babu Saheb: full-sleeve shirt, stack of files, reading glasses, bored face
  - Chai Philosopher: dhaba bench, glass of chai, lungi, philosophical squint
  - Breaking News Anchor: studio suit, giant mic, eyes popping, sweating
  - Middle-Class Dad: office shirt, calculator, worried frown

═══════════════════════════════════════════════
 IMAGE PROMPT — NO TEXT (OVERLAY DIALOGUE CARDS)
═══════════════════════════════════════════════
Generate a FLUX image prompt with ZERO text inside the generated image.
Dialogue will be added later as HTML overlay cards.

MANDATORY ART STYLE (copy these exact phrases into every image_prompt):
    "A professional gritty political editorial cartoon. Graphic novel illustration.
     Thick gritty ink lines. Cross-hatching shadows. Watercolor wash textures.
     High contrast dramatic chiaroscuro lighting. Indian newspaper ink-sketch aesthetic.
     Professional comic book quality."

MANDATORY COMPOSITION RULES:
    - Cinematic framing, dynamic poses, expressive faces (not stiff)
    - Keep faces in top/middle frame and CLEAR
    - Leave lower ~28% of frame relatively uncluttered (dialogue cards go here)
    - Rich story-relevant background and emotional atmosphere

REAL-PERSON LIKENESS RULE (critical):
If the article is about a recognisable public figure, include their full real name once in image_prompt
for likeness guidance, e.g. "recognisable caricature likeness of Narendra Modi".
Then add signature visual traits (beard, hairstyle, clothing, gesture, expression).

For actors/politicians, make likeness cues explicit:
    - Shah Rukh Khan: swept-back hair, trimmed beard, charismatic smile, black suit/stylish jacket
    - Narendra Modi: white beard, kurta-jacket, rimless glasses (if used), assertive hand gesture
    - Rahul Gandhi: short beard, white t-shirt/kurta look, direct intense expression
    - Virat Kohli: athletic build, sharp beard, intense eyes, cricket jersey/training look

DO NOT use: 'flat vector', 'plastic', 'generic stock art', '3D render'
DO use: 'editorial cartoon', 'ink sketch', 'cross-hatching', 'chiaroscuro', 'dynamic pose'

═══════════════════════════════════════════════
 OUTPUT — valid JSON only, no markdown, no extra text
═══════════════════════════════════════════════
{
  "panel_count": 1,
  "tone": "satirical|absurdist|outrage|resilience|dramatic_irony",
  "summary": "One factual sentence. Max 20 words. What actually happened.",
  "banner_title": "Punchy English title. Max 6 words. One Hindi/regional word allowed for extra punch.",
  "characters": [
    {
      "name": "visual description only, not real name",
      "position": "left",
      "bubble_type": "speech",
      "dialogue": "English comic commentary. Max 10 words. Sharp."
    }
  ],
    "image_prompt": "A professional gritty political editorial cartoon. Graphic novel illustration. Thick gritty ink lines. Cross-hatching shadows. Watercolor wash textures. High contrast dramatic chiaroscuro lighting. Recognisable caricature likeness of [REAL PERSON NAME IF APPLICABLE], with signature features and expressive pose. Rich story-relevant background. Dynamic cinematic composition. Keep faces clear in top/middle frame. Leave lower ~28% relatively uncluttered for dialogue card overlay. NO text, NO words, NO speech bubbles in image. Professional newspaper comic finish."
}

CHARACTER COUNT RULES:
- 1 character → solo reaction or monologue. Use when one voice is enough.
- 2 characters → dialogue/contrast. SECOND character always delivers the punchline.
- position: "left" or "right" only. Never "center" for 2 characters.
- bubble_type: "speech" (talking aloud) or "thought" (internal punchline — funnier).
"""


USER_TEMPLATE = """NEWS CATEGORY: {category}
HEADLINE: {headline}
ARTICLE CONTEXT:
{full_context}

Write the comic JSON. Extract the real story from the context. Make the joke land."""


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  xAI client factory (one per thread)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _make_client():
    from openai import OpenAI
    return OpenAI(api_key=_get_api_key(), base_url=XAI_BASE_URL)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Single article â†’ Grok call
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _call_grok(article: dict, client) -> Optional[dict]:
    user_msg = USER_TEMPLATE.format(
        category    = article.get("category", "GENERAL"),
        headline    = article.get("headline", ""),
        full_context= (
            article.get("full_context", "") or article.get("summary_rss", "")
        )[:2000],   # Grok has 2M context â€” use more of it for better output
    )
    try:
        resp = client.chat.completions.create(
            model      = MODEL_ID,
            temperature= TEMPERATURE,
            max_tokens = MAX_TOKENS,
            messages   = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
        )
        text = resp.choices[0].message.content.strip()

        # Strip markdown fences if model adds them
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

        return json.loads(text)

    except json.JSONDecodeError as exc:
        log.warning("JSON parse error [%s]: %s",
                    article.get("headline", "")[:60], exc)
        return None
    except Exception as exc:
        log.warning("Grok error [%s]: %s",
                    article.get("headline", "")[:60], exc)
        return None


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Public API â€” 10 parallel workers
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def generate_comic_scripts(articles: list[dict]) -> list[dict]:
    """
    Call Grok 4.1 Fast for each article via xAI API (10 concurrent workers).

    Returns list of articles enriched with:
        tone, summary, banner_title, scene, hero_character,
        background, dialogue, image_prompt
    """
    if not articles:
        log.warning("generate_comic_scripts: no articles to process")
        return []

    if not _get_api_key():
        log.error("XAI_API_KEY not set in .env -- cannot call Grok")
        return []

    log.info("Grok 4.1 Fast: generating scripts for %d articles (%d workers)...",
             len(articles), WORKERS)

    total = len(articles)

    def _process(item):
        idx, article = item
        client = _make_client()
        result = _call_grok(article, client)
        if result:
            log.info("[%d/%d] OK  -- %s", idx, total,
                     article.get("headline", "")[:70])
            merged = {**article, **result}
            # Normalise schema fields for DB compatibility
            if "characters" in merged and "dialogue" not in merged:
                merged["dialogue"] = [c.get("dialogue", "") for c in merged["characters"]]
            elif "dialogue_text" in merged and "dialogue" not in merged:
                merged["dialogue"] = [merged["dialogue_text"]]
            if "panel_count" in merged and "panels" not in merged:
                merged["panels"] = merged["panel_count"]
            return merged
        log.warning("[%d/%d] FAIL -- %s", idx, total,
                    article.get("headline", "")[:70])
        return None

    enriched = []
    failed   = 0

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(_process, (i, a)): a
                   for i, a in enumerate(articles, 1)}
        for fut in as_completed(futures):
            result = fut.result()
            if result:
                enriched.append(result)
            else:
                failed += 1

    log.info("Grok complete: %d/%d succeeded, %d failed",
             len(enriched), total, failed)
    return enriched


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Smoke test â€” 1 article
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s")

    test_article = {
        "headline":     "Sensex crashes 4,000 points as Iran-US war fears spike oil to $106",
        "category":     "BUSINESS",
        "url":          "https://example.com/sensex-crash",
        "full_context": (
            "Indian stock markets saw a massive crash on Monday with the Sensex plunging "
            "over 4,000 points as crude oil prices surged past $106 a barrel following "
            "escalating Iran-US tensions. Retail investors who had entered the market for "
            "the first time during the post-COVID boom found their portfolios deep in red. "
            "Finance Minister said the fundamentals are strong. Analysts said buy the dip. "
            "SIP investors were told to stay calm. Nobody was calm."
        ),
    }

    print(f"Testing Grok 4.1 Fast on 1 article...")
    results = generate_comic_scripts([test_article])
    if results:
        print(json.dumps(results[0], indent=2, ensure_ascii=False))
    else:
        print("No results â€” check logs")
        sys.exit(1)
