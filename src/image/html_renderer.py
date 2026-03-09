"""
html_renderer.py -- Render final comic as HTML -> PNG via Playwright/Chromium.

Layout (matches reference images):
  +----------------------------------------------+
  |  GRADIENT BANNER TITLE  (Bangers, coloured)  |
  +----------------------------------------------+
  | Speech bubble (left)    Thought bubble (right)|
  |                                              |
  |             FLUX scene image                 |
  +----------------------------------------------+
"""

from __future__ import annotations

import base64
import logging
import re

log = logging.getLogger("gist.image.html_renderer")

COMIC_W = 1024
COMIC_H = 1024


def _esc(s: str) -> str:
    return (s.replace("&", "&amp;")
              .replace("<", "&lt;")
              .replace(">", "&gt;")
              .replace('"', "&quot;"))


def _colour_banner(text: str) -> str:
    colours = ["#FFE135", "#FFFFFF", "#FFE135", "#FF6B6B", "#FFFFFF"]
    parts = []
    for i, w in enumerate(text.upper().split()):
        c = colours[i % len(colours)]
        parts.append(f'<span style="color:{c}">{w}</span>')
    return " ".join(parts)


def _emphasize(text: str) -> str:
    # Wrap 'quoted words' in red italic bold span
    return re.sub(r"'([^']+)'", "<span class='em'>'\\1'</span>", text)


# ── Layout presets ──────────────────────────────────────────────────────────
# Each preset is a list of slot-dicts:
#   top      : px from top of canvas
#   horiz    : CSS for horizontal position + max-width
#   anchor   : "left" | "right"  (which side the tail points toward)
#   rotate   : degrees to tilt the bubble (negative = left lean)

_LAYOUTS = {
    # ── 1-character layouts (picked by hash) ──
    # lower-frame dialogue cards to avoid face overlap
    1: [
        [{"top": 760, "horiz": "left:24px; max-width:700px;",  "anchor": "left",  "rotate": 0}],
        [{"top": 760, "horiz": "right:24px; max-width:700px;", "anchor": "right", "rotate": 0}],
    ],
    # ── 2-character layouts ──
    2: [
        [{"top": 730, "horiz": "left:18px; max-width:470px;",  "anchor": "left",  "rotate": 0},
         {"top": 730, "horiz": "right:18px; max-width:470px;", "anchor": "right", "rotate": 0}],
        [{"top": 705, "horiz": "left:18px; max-width:460px;",  "anchor": "left",  "rotate": 0},
         {"top": 785, "horiz": "right:18px; max-width:460px;", "anchor": "right", "rotate": 0}],
    ],
    # ── 3-character layouts ──
    3: [
        # A: three across — left, center, right
        [{"top": 165, "horiz": "left:10px; max-width:290px;",   "anchor": "left",  "rotate": -5},
         {"top": 165, "horiz": "left:50%; transform:translateX(-50%); max-width:280px;", "anchor": "left", "rotate": 0},
         {"top": 165, "horiz": "right:10px; max-width:290px;",  "anchor": "right", "rotate":  5}],
        # B: left top, right top, center bottom
        [{"top": 165, "horiz": "left:10px; max-width:300px;",   "anchor": "left",  "rotate": -4},
         {"top": 165, "horiz": "right:10px; max-width:300px;",  "anchor": "right", "rotate":  4},
         {"top": 510, "horiz": "left:110px; max-width:440px;",  "anchor": "left",  "rotate": -2}],
    ],
}


def _speech_html(dialogue: str, slot: dict) -> str:
    text    = _emphasize(_esc(dialogue))
    anchor  = slot["anchor"]
    cls     = "speech-left" if anchor == "left" else "speech-right"
    rot     = slot.get("rotate", 0)
    tilt    = f" transform:rotate({rot}deg);" if rot else ""
    return (f'  <div class="bubble-wrap" style="top:{slot["top"]}px; {slot["horiz"]}">\n'
            f'    <div class="bubble {cls}" style="{tilt}"><p>{text}</p></div>\n'
            f'  </div>')


def _thought_html(dialogue: str, slot: dict) -> str:
    text   = _emphasize(_esc(dialogue))
    anchor = slot["anchor"]
    rot    = slot.get("rotate", 0)
    tilt   = f" transform:rotate({rot}deg);" if rot else ""
    if anchor == "left":
        d1 = "bottom:-28px; left:50px;"
        d2 = "bottom:-46px; left:38px;"
        d3 = "bottom:-60px; left:28px;"
    else:
        d1 = "bottom:-28px; right:50px;"
        d2 = "bottom:-46px; right:38px;"
        d3 = "bottom:-60px; right:28px;"
    return (f'  <div class="bubble-wrap" style="top:{slot["top"]}px; {slot["horiz"]}">\n'
            f'    <div class="bubble thought" style="position:relative;{tilt}">\n'
            f'      <p>{text}</p>\n'
            f'      <span class="td" style="width:20px;height:20px;{d1}"></span>\n'
            f'      <span class="td" style="width:14px;height:14px;{d2}"></span>\n'
            f'      <span class="td" style="width:9px;height:9px;{d3}"></span>\n'
            f'    </div>\n'
            f'  </div>')


def _pick_layout(n: int, banner_title: str) -> list:
    """Pick a layout preset deterministically based on banner text hash."""
    import hashlib
    h      = int(hashlib.md5(banner_title.encode()).hexdigest(), 16)
    presets = _LAYOUTS.get(n, _LAYOUTS[1])
    return presets[h % len(presets)]


def _build_bubble_html(characters: list, banner_title: str) -> str:
    """Lay out 1-3 character bubbles with varied positions per article."""
    valid = [c for c in characters if c.get("dialogue", "").strip()]
    if not valid:
        return ""

    n      = min(len(valid), 3)
    layout = _pick_layout(n, banner_title)
    parts  = []

    for i, char in enumerate(valid[:n]):
        slot  = dict(layout[i])           # copy so we can mutate
        btype = char.get("bubble_type", "speech")
        text  = char.get("dialogue", "").strip()
        # Let Grok's explicit left/right override the preset anchor
        grok_pos = char.get("position", "")
        if grok_pos in ("left", "right"):
            slot["anchor"] = grok_pos
        if btype == "thought":
            parts.append(_thought_html(text, slot))
        else:
            parts.append(_speech_html(text, slot))
    return "\n".join(parts)


def _build_html(img_data_uri: str, banner_title: str, characters: list) -> str:
    banner_html  = _colour_banner(_esc(banner_title))
    bubbles_html = _build_bubble_html(characters, banner_title)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
@import url('https://fonts.googleapis.com/css2?family=Bangers&family=Comic+Neue:wght@700&display=swap');
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ width:{COMIC_W}px; height:{COMIC_H}px; overflow:hidden; background:#0d0d0d; }}
.comic-container {{ position:relative; width:{COMIC_W}px; height:{COMIC_H}px; }}
.scene-img {{ position:absolute; top:0; left:0; width:100%; height:100%; object-fit:cover; }}
.vignette {{
  position:absolute; top:0; left:0; width:100%; height:100%;
  background:radial-gradient(ellipse at center, transparent 35%, rgba(0,0,0,0.55) 100%);
  z-index:1;
}}
.banner {{
  position:absolute; top:0; left:0; right:0; z-index:10;
  background:linear-gradient(180deg,#1a0000 0%,#8B0000 35%,#CC1111 65%,#8B0000 100%);
  border-bottom:5px solid #FFE135;
  box-shadow:0 6px 22px rgba(0,0,0,0.85);
  text-align:center; padding:10px 24px 8px;
  font-family:'Bangers','Impact',sans-serif;
  font-size:52px; letter-spacing:4px; line-height:1.05;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
  text-shadow:3px 3px 0 #000,-2px -2px 0 #000,2px -2px 0 #000,-2px 2px 0 #000,0 6px 12px rgba(0,0,0,0.75);
}}
.bubble-wrap {{ position:absolute; z-index:20; filter:drop-shadow(3px 5px 8px rgba(0,0,0,0.75)); }}
.bubble {{ background:rgba(255,255,255,0.97); border:4px solid #111; padding:14px 18px; position:relative; }}
.bubble p {{
  font-family:'Comic Neue','Comic Sans MS',cursive;
  font-size:26px; font-weight:700; color:#111; line-height:1.35; margin:0;
  max-width:100%; word-wrap:break-word;
}}
.em {{ color:#CC1111; font-style:italic; font-weight:900; }}
.speech-left  {{ border-radius:36px 36px 36px 10px; }}
.speech-left::after  {{ display:none; }}
.speech-left::before {{ display:none; }}
.speech-right {{ border-radius:36px 36px 10px 36px; }}
.speech-right::after  {{ display:none; }}
.speech-right::before {{ display:none; }}
.thought {{ border-radius:50px; }}
.td {{ display:block; position:absolute; background:white; border:4px solid #111; border-radius:50%; }}
</style>
</head>
<body>
<div class="comic-container">
  <img class="scene-img" src="{img_data_uri}">
  <div class="vignette"></div>
    <div style="position:absolute;left:0;right:0;bottom:0;height:320px;z-index:15;background:linear-gradient(180deg,rgba(0,0,0,0) 0%,rgba(0,0,0,0.62) 55%,rgba(0,0,0,0.82) 100%);"></div>
  <div class="banner">{banner_html}</div>
{bubbles_html}
</div>
</body>
</html>"""


def render_comic(image_bytes: bytes, banner_title: str, characters: list) -> bytes:
    """
    Render a complete comic frame as PNG using Playwright/Chromium.

    Args:
        image_bytes:  Raw image bytes from fal.ai (JPEG or PNG).
        banner_title: Short sarcastic title from Grok.
        characters:   List of dicts:
                        position    -> "left" | "right"
                        bubble_type -> "speech" | "thought"
                        dialogue    -> text string

    Returns:
        PNG bytes. Falls back to original image_bytes if Playwright fails.
    """
    if not image_bytes:
        return image_bytes

    mime = "image/jpeg"
    if image_bytes[:8] == b'\x89PNG\r\n\x1a\n':
        mime = "image/png"
    img_b64      = base64.b64encode(image_bytes).decode()
    img_data_uri = f"data:{mime};base64,{img_b64}"

    banner = (banner_title or "GIST").strip()
    chars  = characters if characters else []

    html = _build_html(img_data_uri, banner, chars)

    try:
        from playwright.sync_api import sync_playwright
        png_bytes = None
        pw = sync_playwright().start()
        try:
            browser = pw.chromium.launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": COMIC_W, "height": COMIC_H})
                page.set_content(html, wait_until="networkidle")
                page.wait_for_timeout(800)
                png_bytes = page.screenshot(
                    clip={"x": 0, "y": 0, "width": COMIC_W, "height": COMIC_H},
                    type="png",
                )
            finally:
                try:
                    browser.close()
                except Exception:
                    pass  # Python 3.13/Windows asyncio quirk
        finally:
            try:
                pw.stop()
            except Exception:
                pass

        if png_bytes:
            log.debug("HTML render OK -- %d KB", len(png_bytes) // 1024)
            return png_bytes
        return image_bytes

    except Exception as exc:
        log.error("HTML render failed (%s) -- returning raw image", exc)
        return image_bytes
