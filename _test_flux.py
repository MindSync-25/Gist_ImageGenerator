"""Quick smoke test — send one prompt to fal.ai FLUX.1-schnell and open the image."""
import os, sys, requests, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import cfg   # loads .env

from fal_client import SyncClient

client = SyncClient(key=cfg.fal_key)

prompt = (
    "masterpiece, high quality illustration, "
    "Indian comic book art, Amar Chitra Katha style, bold black ink outlines, "
    "flat cel-shaded colors, vibrant saturated palette, exaggerated cartoon proportions, "
    "expressive caricature faces, "
    "sweating middle-class man in white kurta staring at his phone showing rising petrol prices, "
    "chai tapri background, dusty road, autorickshaw parked outside, "
    "warm golden light, chaotic absurd energy. "
    "No text, no letters, no watermarks, no speech bubbles."
)

negative_prompt = (
    "blurry, low quality, deformed faces, extra limbs, bad anatomy, watermark, "
    "text, letters, speech bubbles, logos, realistic photo, 3d render, "
    "western comic style, manga, anime, grayscale"
)

print("Sending test prompt to fal.ai FLUX.1-schnell ...")
t0 = time.time()

result = client.subscribe(
    "fal-ai/flux/schnell",
    arguments={
        "prompt":                prompt,
        "negative_prompt":       negative_prompt,
        "image_size":            {"width": 1024, "height": 768},
        "num_inference_steps":   4,
        "num_images":            1,
        "enable_safety_checker": False,
    },
)

elapsed = time.time() - t0
img_url = result["images"][0]["url"]
print(f"✅ Got image URL in {elapsed:.1f}s → {img_url}")

# Download and save
img_bytes = requests.get(img_url, timeout=30).content
out = PROJECT_ROOT / "test_comic.png"
out.write_bytes(img_bytes)
print(f"✅ Saved → {out}  ({len(img_bytes)//1024} KB)")
os.startfile(str(out))
