"""
_test_person.py — Quick test: generate a comic for a REAL Indian public figure.
Pick from TEST_ARTICLES below, or add your own.

Run:
    .venv\\Scripts\\python.exe _test_person.py
    .venv\\Scripts\\python.exe _test_person.py modi
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env", override=True)

# ── Pick a test article about a real person ──────────────────────────────────

TEST_ARTICLES = {

    "virat": {
        "url": "https://test.gist/virat-kohli-retirement-2026",
        "headline": "Virat Kohli announces shock retirement from Test cricket",
        "category": "SPORTS",
        "full_context": (
            "Indian cricket superstar Virat Kohli, 37, announced on Sunday that he is retiring "
            "from Test cricket with immediate effect, ending one of the most celebrated Test careers "
            "in Indian history. Kohli finishes with 9,230 Test runs at an average of 48.9, including "
            "29 centuries. He cited 'the need for physical and mental recovery' as his reason. "
            "Captain Rohit Sharma expressed shock, saying the dressing room would never be the same. "
            "BCCI President Roger Binny confirmed the board respected his decision. "
            "Fans flooded social media with tributes, calling him the 'greatest Test batsman of his era'. "
            "Kohli made no mention of quitting T20 or ODI cricket and is expected to continue in IPL."
        ),
        "summary_rss": "",
    },

    "rahul": {
        "url": "https://test.gist/rahul-gandhi-parliament-walkout-2026",
        "headline": "Rahul Gandhi leads opposition walkout during PM's budget speech",
        "category": "POLITICS",
        "full_context": (
            "Congress leader Rahul Gandhi on Monday led a dramatic walkout from the Lok Sabha "
            "during Prime Minister Narendra Modi's budget address, accusing the government of "
            "'statistical jugglery' on unemployment numbers. Rahul, wearing his signature white "
            "T-shirt and carrying a red folder of data, called the budget 'a document of lies'. "
            "The PM did not pause his speech and continued for another 47 minutes. "
            "Finance Minister Nirmala Sitharaman dismissed the walkout as 'political theatre'. "
            "The opposition cited 8.4% youth unemployment as evidence the budget missed the mark. "
            "BJP countered that 14 lakh new jobs were created in Q3. The floor of the house "
            "erupted in slogans from both sides as Speaker called for order repeatedly."
        ),
        "summary_rss": "",
    },

    "srk": {
        "url": "https://test.gist/shah-rukh-khan-new-film-2026",
        "headline": "Shah Rukh Khan's new film budget crosses ₹500 crore — biggest in Bollywood history",
        "category": "ENTERTAINMENT",
        "full_context": (
            "Bollywood megastar Shah Rukh Khan's upcoming action film has reportedly crossed a "
            "production budget of ₹500 crore, making it the most expensive Indian film ever made. "
            "The film, directed by Atlee, features SRK in a dual role. "
            "Sources close to the production say over ₹120 crore was spent on VFX alone. "
            "SRK said at a press event: 'I don't count money, I count magic.' "
            "Trade analysts are divided — some predict a ₹1,000 crore opening weekend, "
            "others warn the breakeven point is dangerously high. "
            "Netflix has reportedly paid ₹200 crore for OTT rights before release. "
            "SRK fans, known as KKR, have already booked out FDFS shows in 14 countries."
        ),
        "summary_rss": "",
    },

    "modi": {
        "url": "https://test.gist/modi-ai-summit-2026",
        "headline": "PM Modi launches India AI Mission, promises 10,000 GPU cluster by year end",
        "category": "POLITICS",
        "full_context": (
            "Prime Minister Narendra Modi launched the India AI Mission at a grand ceremony in "
            "New Delhi on Tuesday, pledging that India would become an 'AI Vishwaguru' by 2030. "
            "The mission includes a ₹10,000 crore fund and a national compute cluster of 10,000 GPUs "
            "to be operational by December 2026. "
            "Modi said: 'AI is not artificial — India's AI will be authentic intelligence.' "
            "Critics from the opposition noted that the original AI mission announced in 2024 "
            "had delivered only 1,200 GPUs so far. "
            "Tech industry leaders applauded the announcement. "
            "Several startups were given letters of intent for grants on the spot. "
            "The PM also launched an 'AI for Agriculture' scheme targeting 10 million farmers."
        ),
        "summary_rss": "",
    },
}

# ── Choose target via CLI: virat | rahul | srk | modi ──────────────────────
TARGET = (sys.argv[1].strip().lower() if len(sys.argv) > 1 else "modi")
if TARGET not in TEST_ARTICLES:
    print(f"❌ Unknown target '{TARGET}'. Use one of: {', '.join(TEST_ARTICLES.keys())}")
    sys.exit(1)

article = TEST_ARTICLES[TARGET]
print(f"\n🎯 Generating comic for: {article['headline']}\n")

# Step 1: Grok script
from src.ai.generator import generate_comic_scripts
results = generate_comic_scripts([article])
if not results:
    print("❌ Grok returned nothing. Check XAI_API_KEY in .env")
    sys.exit(1)

comic = results[0]
print(f"✅ Grok script OK")
print(f"   Banner  : {comic.get('banner_title')}")
print(f"   Tone    : {comic.get('tone')}")
print(f"   Summary : {comic.get('summary')}")
for i, c in enumerate(comic.get("characters", [])):
    print(f"   Char {i+1}  : [{c.get('bubble_type')} / {c.get('position')}]  \"{c.get('dialogue')}\"")
print(f"\n   Prompt preview (first 300 chars):")
print(f"   {comic.get('image_prompt','')[:300]}...\n")

# Step 2: FLUX image
from src.image.generator import generate_all_images
image_map = generate_all_images([comic])
if not image_map:
    print("❌ FLUX returned no image. Check FAL_KEY in .env")
    sys.exit(1)

raw_bytes = list(image_map.values())[0]
print(f"✅ FLUX image OK — {len(raw_bytes)//1024}KB")

# Step 3: HTML overlay (banner + dialogue cards)
from src.image.html_renderer import render_comic
final_bytes = render_comic(
    raw_bytes,
    comic.get("banner_title", "GIST"),
    comic.get("characters", []),
)
print(f"✅ HTML render OK — {len(final_bytes)//1024}KB")

# Step 4: Save locally
out_dir = PROJECT_ROOT / "_test_output"
out_dir.mkdir(exist_ok=True)
out_path = out_dir / f"test_{TARGET}_comic.png"
out_path.write_bytes(final_bytes)
print(f"\n💾 Saved → {out_path}")

# Open it
import subprocess
subprocess.Popen(["explorer", str(out_path)])
print("🖼️  Opening image...\n")
