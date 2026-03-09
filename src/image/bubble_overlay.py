"""
bubble_overlay.py — Append a caption bar BELOW the comic image.

Never overlays on the artwork. Extends the canvas downward with a black
strip containing the dialogue text in white — exactly like newspaper comics.
"""

from __future__ import annotations

import io
import textwrap

from PIL import Image, ImageDraw, ImageFont

# ─────────────────────────────────────────────────────────────────────────────
#  Style constants
# ─────────────────────────────────────────────────────────────────────────────

BAR_BG          = (15,  15,  15)    # near-black bar background
BAR_TEXT        = (255, 255, 255)   # white text
BAR_ACCENT      = (255, 200,  0)    # yellow accent line at top of bar
BAR_ACCENT_H    = 4                 # accent line height px
BAR_PAD_X       = 32
BAR_PAD_Y       = 18
FONT_SIZE       = 34
WRAP_CHARS      = 42                # chars per line before wrapping
LINE_SPACING    = 8


# ─────────────────────────────────────────────────────────────────────────────
#  Font loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_font(size: int):
    candidates = [
        "arialbd.ttf", "Arial Bold.ttf", "verdanab.ttf", "calibrib.ttf",
        "DejaVuSans-Bold.ttf", "FreeSansBold.ttf", "LiberationSans-Bold.ttf",
    ]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except (IOError, OSError):
            continue
    return ImageFont.load_default()


def _text_size(font, text: str) -> tuple[int, int]:
    if hasattr(font, "getbbox"):
        bb = font.getbbox(text)
        return bb[2] - bb[0], bb[3] - bb[1]
    return font.getsize(text)


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

def add_speech_bubbles(image_bytes: bytes, dialogue: list[str]) -> bytes:
    """
    Append a caption bar BELOW the comic image with the dialogue text.
    Never draws on top of the artwork.

    Args:
        image_bytes: Raw PNG/JPEG bytes from fal.ai.
        dialogue:    List of dialogue strings from Grok (one per panel).

    Returns:
        PNG bytes with a caption bar appended below.
        If dialogue is empty, returns original image bytes unchanged.
    """
    lines = [str(d).strip() for d in (dialogue or []) if d and str(d).strip()]
    if not lines or not image_bytes:
        return image_bytes

    # Join multi-panel dialogue with " / " separator
    full_text = "  /  ".join(lines)

    img  = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size

    font        = _load_font(FONT_SIZE)
    wrap_lines  = textwrap.wrap(full_text, width=WRAP_CHARS) or [full_text]
    line_sizes  = [_text_size(font, l) for l in wrap_lines]
    line_h      = max((s[1] for s in line_sizes), default=FONT_SIZE)
    text_block_h = line_h * len(wrap_lines) + LINE_SPACING * (len(wrap_lines) - 1)
    bar_h       = text_block_h + BAR_PAD_Y * 2 + BAR_ACCENT_H

    # New canvas = original image + caption bar below
    canvas = Image.new("RGB", (w, h + bar_h), BAR_BG)
    canvas.paste(img, (0, 0))

    draw = ImageDraw.Draw(canvas)

    # Yellow accent line at top of bar
    draw.rectangle([(0, h), (w, h + BAR_ACCENT_H)], fill=BAR_ACCENT)

    # Centred text inside bar
    ty = h + BAR_ACCENT_H + BAR_PAD_Y
    for line, (lw, lh) in zip(wrap_lines, line_sizes):
        tx = (w - lw) // 2
        draw.text((tx, ty), line, font=font, fill=BAR_TEXT)
        ty += lh + LINE_SPACING

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()
