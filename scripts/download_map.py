"""Download the world map outlines once, so the map works without internet.

Run from the project folder:  python scripts/download_map.py
Then commit assets/topojson/ to git.
"""
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET_DIR = os.path.join(ROOT, "assets", "topojson")
FILES = ["world_110m.json", "world_50m.json"]
SOURCES = [
    "https://cdn.plot.ly/un/{}",  # what the bundled plotly.js uses by default
    "https://raw.githubusercontent.com/plotly/plotly.js/v2.35.2/dist/topojson/{}",  # fallback
]

os.makedirs(TARGET_DIR, exist_ok=True)
for name in FILES:
    for src in SOURCES:
        url = src.format(name)
        try:
            urllib.request.urlretrieve(url, os.path.join(TARGET_DIR, name))
            print(f"OK   {name}  <- {url}")
            break
        except Exception as e:
            print(f"FAIL {url}: {e}")
