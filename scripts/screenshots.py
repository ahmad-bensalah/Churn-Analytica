"""Take the README screenshots of the running app.

Start the app first: streamlit run app.py --server.port 8517
Then: uv run --with playwright python scripts/screenshots.py
"""

import os
import sys

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8517"
SHOTS = [
    ("", "Main reasons", "assets/screenshots/customer.png"),
    ("threshold", "Net value by threshold", "assets/screenshots/threshold.png"),
]

with sync_playwright() as p:
    # CHROMIUM=/path/to/chromium uses a local browser instead of a Playwright download.
    browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
    page = browser.new_page(viewport={"width": 1400, "height": 1000}, device_scale_factor=1)
    for path, marker, out in SHOTS:
        page.goto(f"{BASE}/{path}")
        page.get_by_text(marker).first.wait_for(timeout=60_000)
        page.wait_for_timeout(2500)
        page.screenshot(path=out, full_page=True)
        print("wrote", out)
    browser.close()
