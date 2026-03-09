"""
One-off test: India winning the Cricket World Cup comic image.
Generates raw FLUX image + final rendered comic (banner + dialogue cards).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env", override=True)

from src.image.generator import generate_all_images
from src.image.html_renderer import render_comic

article = {
    "url": "https://test.gist/india-world-cup-win",
    "headline": "India wins the Cricket World Cup in a last-over thriller",
    "category": "CRICKET",
    "banner_title": "WORLD CUP AA GAYA!",
    "characters": [
        {
            "position": "left",
            "bubble_type": "speech",
            "dialogue": "India did it! 140 crore hearts exploding!",
        },
        {
            "position": "right",
            "bubble_type": "thought",
            "dialogue": "Petrol mehenga, but tonight chai is on me.",
        },
    ],
    "image_prompt": (
        "A professional gritty sports editorial comic illustration. "
        "Graphic novel style. Thick ink lines, cross-hatching shadows, vibrant saturated colours. "
        "Night cricket stadium packed with Indian fans waving tricolour flags. "
        "Indian players in blue jerseys lifting the World Cup trophy, confetti explosion, fireworks in sky. "
        "Recognisable emotional faces: joy, tears, disbelief, celebration. "
        "Cinematic dynamic composition, dramatic floodlights, high contrast atmosphere. "
        "Keep faces clear in top and middle frame. Leave lower 28 percent uncluttered for dialogue card overlay. "
        "No text, no letters, no speech bubbles in generated image."
    ),
}

print("Generating test image: India World Cup win...")
img_map = generate_all_images([article])
if not img_map:
    raise RuntimeError("Image generation failed")

raw = img_map[article["url"]]
out_dir = PROJECT_ROOT / "_test_output"
out_dir.mkdir(exist_ok=True)
raw_path = out_dir / "test_worldcup_raw.png"
raw_path.write_bytes(raw)
print(f"Saved raw image: {raw_path}")

final = render_comic(raw, article["banner_title"], article["characters"])
final_path = out_dir / "test_worldcup_comic.png"
final_path.write_bytes(final)
print(f"Saved final comic: {final_path}")

# Open final image
import os
os.startfile(str(final_path))
print("Opened final comic.")
