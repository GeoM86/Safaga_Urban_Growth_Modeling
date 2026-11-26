"""
Step 46 - Figure 2 (composites 2003 / 2014 / 2025): English panel letters and north label, nothing else changed.

Reads Thesis/Fig02_Composites_2003_2014_2025.png (never modified) and writes Revision_Cleanup/figures/Fig02_Composites_EN_labels.png:
the Arabic panel letters in the three titles become (a) / (b) / (c) -> "(a) 2003", "(b) 2014", "(c) 2025" (as in Figure 4), and the
Arabic north label under the arrow becomes the bold "N" of Figure 4 (same arrow, same N-to-arrow proportions). The arrow, maps,
axes, subtitles and the Arabic footnote are untouched. The three panel blocks (title, subtitle, y-axis labels, map, x-axis labels) are then swapped left <-> right so the order reads
left to right: (a) 2003, (b) 2014, (c) 2025 (the original was right to left).

Run:  C:/Users/DELL/anaconda3/python.exe scripts/46_fig2_english_labels.py
"""
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Thesis" / "Fig02_Composites_2003_2014_2025.png"
DST = ROOT / "Revision_Cleanup" / "figures" / "Fig02_Composites_EN_labels.png"
BOLD = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")
# title boxes (x0, x1, y0, y1) measured on the 2444 x 1704 original, panel letter and year
TITLES = {"2025": ((440, 612, 22, 68), "(c)"), "2014": ((1171, 1352, 22, 68), "(b)"), "2003": ((1918, 2078, 22, 68), "(a)")}
ARROW_BOTTOM, ARROW_H, ARROW_CX = 274, 78, 58.5
LABEL_BOX = (25, 185, 95, 350)          # (x0, y0, x1, y1) old arrow + Arabic north label (both redrawn)
ARROW_BOX = (30, 190, 90, 282)          # arrow pixels of the original (rows 196-274, cols 34-83), moved up
RAISE_PX = 110                          # how far the arrow + N are raised


def digit_metrics(a, x0, x1):
    """Top and bottom row of the dark year digits (the digits are the left-most glyphs of the old title)."""
    d = (a[20:70, x0:x0 + 70].mean(2) < 140)
    rows = np.where(d.any(1))[0] + 20
    return rows.min(), rows.max()


def main():
    im = Image.open(SRC).convert("RGB")
    a = np.array(im).astype(int)
    bg = tuple(int(v) for v in a[5, 5])
    dr = ImageDraw.Draw(im)
    # reference digit height from the 2014 title ("2014" is the left-most glyph group)
    top, bot = digit_metrics(a, 1179, 1250)
    cap = bot - top + 1
    size = round(cap / 0.729)
    font = ImageFont.truetype(BOLD, size)
    for year, ((x0, x1, y0, y1), letter) in TITLES.items():
        dr.rectangle([x0, y0, x1, y1], fill=bg)
        text = f"{letter} {year}"
        w = dr.textlength(text, font=font)
        cx = (x0 + x1) / 2
        dr.text((cx - w / 2, bot), text, font=font, fill=(34, 34, 34), anchor="ls")     # same baseline as the old digits
    arrow = im.crop(ARROW_BOX)
    dr.rectangle(list(LABEL_BOX), fill=bg)
    im.paste(arrow, (ARROW_BOX[0], ARROW_BOX[1] - RAISE_PX))
    nsize = round(0.40 * ARROW_H / 0.729)                 # N cap height = 0.40 x arrow height, as in Figure 4
    nfont = ImageFont.truetype(BOLD, nsize)
    dr.text((ARROW_CX, ARROW_BOTTOM - RAISE_PX + 0.37 * ARROW_H), "N", font=nfont, fill=(0, 0, 0), anchor="mm")
    # left-to-right order: swap the 2025 block (left) and the 2003 block (right); equal widths (panel pitch 735 px)
    left, mid, right = (157, 892), (892, 1627), (1627, 2362)
    Y1 = 1630                                           # above the Arabic footnote
    bl, br = im.crop((left[0], 0, left[1], Y1)), im.crop((right[0], 0, right[1], Y1))
    im.paste(br, (left[0], 0))
    im.paste(bl, (right[0], 0))
    DST.parent.mkdir(parents=True, exist_ok=True)
    im.save(DST, dpi=(300, 300))
    print("digit height", cap, "px -> font", size, "| written", DST)


main()
