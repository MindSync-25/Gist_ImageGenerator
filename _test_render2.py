import urllib.request, pathlib, sys
sys.path.insert(0, ".")

# Use a cricket-stadium-like image from a stable test source
url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png"
# Just use the existing test_html_render.png as the "FLUX scene" so we don't need internet
img = pathlib.Path("test_html_render.png").read_bytes()
print(f"Using existing test image: {len(img)//1024}KB")

from src.image.html_renderer import render_comic

characters = [
    {"position": "left",  "bubble_type": "speech",  "dialogue": "I'm not worried! He's just having a 'Bat-titude' issue!"},
    {"position": "right", "bubble_type": "thought",  "dialogue": "A 'Bat-titude' issue? I'm having a 'Career-Ending' issue..."},
]

result = render_comic(img, "Suryakumar's Spin on Struggles", characters)
print(f"Result: {len(result)//1024}KB")
pathlib.Path("test_html_render2.png").write_bytes(result)
print("Saved test_html_render2.png")
