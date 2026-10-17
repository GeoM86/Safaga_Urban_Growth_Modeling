"""Figure 1 (methodology flowchart), v3: replaces two text lines of the existing flowchart image so that it
matches the terrain rule (Step 38). Only these two lines change; the rest of the image is untouched.

  "قاعدة ثبات العمران • قاعدة الطرق"   ->  "ثبات العمران • الطرق • التضاريس"
  "طلب خطي: 6,687 خلية خلال 10 سنوات"  ->  "طلب خطي: 6,480 خلية خلال 10 سنوات"

The new text is rendered with Chromium (DejaVu Sans, 25 px, #333333, right-to-left) and blended into the
erased boxes. Pixel boxes refer to the original 2424 x 2094 px flowchart.

Run:  python thesis_figures/patch_fig1_flowchart.py <original_flowchart.png> <output.png>
Requires Playwright + Chromium (pip install playwright; python -m playwright install chromium).
"""
import sys
import tempfile
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

JOBS = [  # old text, new text, bbox of the old text (x0, y0, x1, y1), box to erase
    ("قاعدة ثبات العمران • قاعدة الطرق", "ثبات العمران • الطرق • التضاريس", (1580, 1037, 1949, 1061),
     (1572, 1031, 1958, 1068)),
    ("طلب خطي: 6,687 خلية خلال 10 سنوات", "طلب خطي: 6,480 خلية خلال 10 سنوات", (892, 1837, 1324, 1861),
     (884, 1832, 1332, 1866)),
]


def render_text(texts, size=25, color="#333333"):
    out = []
    tmp = Path(tempfile.mkdtemp()) / "t.png"
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 900, "height": 120}, device_scale_factor=1)
        for t in texts:
            svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="120"><rect width="100%" height="100%" '
                   f'fill="#fff"/><text x="450" y="80" font-size="{size}" fill="{color}" text-anchor="middle" '
                   f'direction="rtl" unicode-bidi="embed" style="font-family:\'DejaVu Sans\'">{escape(t)}</text></svg>')
            pg.set_content(f'<html><body style="margin:0">{svg}</body></html>')
            pg.wait_for_timeout(100)
            pg.screenshot(path=str(tmp), clip={"x": 0, "y": 0, "width": 900, "height": 120})
            out.append(np.asarray(Image.open(tmp).convert("RGB")).astype(int))
        b.close()
    return out


def bbox(a, thr=150):
    m = a.sum(2) < thr * 3
    ys, xs = np.nonzero(m)
    return xs.min(), ys.min(), xs.max(), ys.max()


def main(src, dst):
    im = np.asarray(Image.open(src).convert("RGB")).copy()
    assert im.shape[:2] == (2094, 2424), f"unexpected flowchart size {im.shape}"
    for old, new, ob, erase in JOBS:
        ro, rn = render_text([old, new])
        bo = bbox(ro)
        dx = int(round((ob[0] + ob[2]) / 2 - (bo[0] + bo[2]) / 2))     # centre the new line on the old one
        dy = int(round(ob[1] - bo[1]))
        x0, y0, x1, y1 = erase
        im[y0:y1, x0:x1] = 255
        alpha = (255 - rn.mean(2)) / 255.0
        ys, xs = np.nonzero(alpha > 0.02)
        for yy, xx in zip(ys, xs):
            a = alpha[yy, xx]
            im[yy + dy, xx + dx] = (im[yy + dy, xx + dx] * (1 - a) + np.array([51, 51, 51]) * a).astype(np.uint8)
        print(f"{old} -> {new} (offset {dx}, {dy})")
    Image.fromarray(im).save(dst)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
