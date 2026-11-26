"""
Step 58 - Figure 5-1 (methodology flowchart) with the chained 2045 step in section 5 (author, 2026-11-15).

The flowchart has no drawing source: it is the image embedded in the chapter (Thesis/Chapter_Urban_Growth_Modeling_Full_v5.docx,
word/media/image1.png, 1449 x 1713 px; read only). As in thesis_figures/patch_fig1_flowchart.py (Step 38 version), the image is
edited, not redrawn:
  * section 5 is made taller by repeating one empty row of it (frame, background and side column unchanged);
  * a new box "التنبؤ المتسلسل بعام 2045" is placed under the 2035 prediction box, with the outline of the 2035 box and the height
    and line spacing of the three-line box of section 3; it is joined to the bracket of the scenario boxes by a mirrored copy of
    one of the existing arrows;
  * the side label "الرؤية المستقبلية حتى 2035" becomes "... حتى 2035 و2045" and is re-centred in the taller side column.
New text is rendered with Microsoft Edge (headless) in DejaVu Sans and scaled so that the same strings, rendered the same way,
match the existing text of the image (title, sub-line and side-label styles calibrated separately); colours are sampled from it.
Output: Thesis_Figures_Final/Fig_5-1.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/58_fig_5_1_flowchart_2045.py
"""
import base64
import io
import subprocess
import tempfile
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "Thesis" / "Chapter_Urban_Growth_Modeling_Full_v5.docx"
OUT = ROOT / "Thesis_Figures_Final" / "Fig_5-1.png"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
RENDER_PX, BAND = 40, 100
# layout of the source image (pixel rows / columns, measured on the v5 image)
SEC5_SPLIT_Y = 1620            # empty row of section 5 (below the scenario boxes, above the frame bottom)
BOX35 = (518, 807, 1445, 1542)  # x0, x1, y0, y1 of the 2035 prediction box (outline rows / columns included)
BOX3 = (921, 1188)              # x range of the three-line box of section 3 ("استخراج النمو العمراني")
BRACKET_X, ARROW_SRC = 497, (477, 495, 1482, 1504)   # bracket line; arrow into the Compact box (x0, x1, y0, y1), bracket excluded
SIDE_X = (1238, 1426)           # inside of the side column
GAP = 19                        # gap between the 2035 box and the new box
NEW_TITLE = "التنبؤ المتسلسل بعام 2045"
NEW_SUBS = ("من خريطة 2035 المحاكاة لكل سيناريو", "6,480 خلية • نفس المعاملات")
TPL_LINES = ("استخراج النمو العمراني", "ثبات العمران • الطرق • التضاريس", "استبعاد المنطقة ذات الاستخدام الخاص")
REF35 = ("التنبؤ بعام 2035", "طلب خطي: 6,480 خلية خلال 10 سنوات")
SIDE_OLD, SIDE_NEW = "2035", "2035 و2045"


def render(strings):
    """Each string in its own band (black on white, right-to-left); returns grey-level bands (float)."""
    b64 = base64.b64encode(FONT.read_bytes()).decode()
    divs = "".join(f'<div style="top:{i * BAND + 20}px">{s}</div>' for i, s in enumerate(strings))
    html = (f'<html><head><meta charset="utf-8"><style>@font-face {{font-family: DV; src: url(data:font/ttf;base64,{b64});}}'
            f"body {{margin:0; background:#fff}} div {{font-family: DV; font-size: {RENDER_PX}px; direction: rtl; position: absolute;"
            f" left: 40px; white-space: nowrap; color: #000}}</style></head><body>{divs}</body></html>")
    with tempfile.TemporaryDirectory() as d:
        page, png = Path(d) / "t.html", Path(d) / "t.png"
        page.write_text(html, encoding="utf-8")
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                        f"--window-size=1600,{BAND * len(strings) + 40}", f"--screenshot={png}", page.as_uri()],
                       check=True, capture_output=True, timeout=120)
        lum = np.asarray(Image.open(png).convert("L"), dtype="float64")
    return [lum[i * BAND:(i + 1) * BAND] for i in range(len(strings))]


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max(), ys.max()


def lines(mask, min_gap=4):
    """Row groups of a text mask: list of (y0, y1)."""
    rows = np.flatnonzero(mask.any(1))
    out, s = [], rows[0]
    for p, q in zip(rows[:-1], rows[1:]):
        if q - p > min_gap:
            out.append((s, p))
            s = q
    out.append((s, rows[-1]))
    return out


def box_rows(img_lum, x, y_from, y_to):
    """Outline rows of a box crossed by column x (first and last dark run)."""
    dark = np.flatnonzero(img_lum[y_from:y_to, x] < 120) + y_from
    return dark[0], dark[-1]


class Text:
    """Maps rendered bands onto the image with the scale of a calibration string."""

    def __init__(self, band_ref, img_bbox):
        self.r = bbox(band_ref < 200)
        ix0, iy0, ix1, iy1 = img_bbox
        self.sx = (ix1 - ix0 + 1) / (self.r[2] - self.r[0] + 1)
        self.sy = (iy1 - iy0 + 1) / (self.r[3] - self.r[1] + 1)

    def alpha(self, band):
        """Scaled alpha of the ink of a band and the image-row offset of its ink top relative to the reference ink top."""
        x0, y0, x1, y1 = bbox(band < 200)
        crop = Image.fromarray((255 - band[y0:y1 + 1, x0:x1 + 1]).astype("uint8"))
        w, h = max(1, round((x1 - x0 + 1) * self.sx)), max(1, round((y1 - y0 + 1) * self.sy))
        a = np.asarray(crop.resize((w, h), Image.LANCZOS), dtype="float64") / 255.0
        return np.clip(a, 0, 1), (y0 - self.r[1]) * self.sy


def paste(img, alpha, x_centre, y_top, colour):
    h, w = alpha.shape
    x0, y0 = int(round(x_centre - w / 2)), int(round(y_top))
    reg = img[y0:y0 + h, x0:x0 + w].astype("float64")
    a = alpha[..., None]
    img[y0:y0 + h, x0:x0 + w] = np.clip(reg * (1 - a) + np.asarray(colour, "float64") * a, 0, 255).astype("uint8")


def ink_colour(img, mask):
    lum = img.mean(2)
    sel = mask & (lum <= np.percentile(lum[mask], 10))
    return np.median(img[sel], axis=0)


def main():
    src = np.asarray(Image.open(io.BytesIO(zipfile.ZipFile(DOCX).read("word/media/image1.png"))).convert("RGB")).copy()
    if src.shape[:2] != (1713, 1449):
        raise SystemExit(f"unexpected flowchart size {src.shape}")
    lum = src.mean(2)

    # --- measurements on the source image
    x0, x1, y0, y1 = BOX35
    ref_mask = (lum < 160)
    ref_mask[:, :x0 + 6] = False
    ref_mask[:, x1 - 5:] = False
    ref_mask[:y0 + 4] = False
    ref_mask[y1 - 3:] = False
    l35 = lines(ref_mask)
    if len(l35) != 2:
        raise SystemExit(f"2035 box: expected 2 text lines, found {l35}")
    b3_top, b3_bot = box_rows(lum, (BOX3[0] + BOX3[1]) // 2, 770, 940)
    m3 = lum < 160
    m3[:, :BOX3[0] + 6] = False
    m3[:, BOX3[1] - 5:] = False
    m3[:b3_top + 4] = False
    m3[b3_bot - 3:] = False
    l3 = lines(m3)
    if len(l3) != 3:
        raise SystemExit(f"section-3 box: expected 3 text lines, found {l3}")
    side = src[:, :, 1].astype(int) > 120                       # white text on the red column (green channel)
    side[:, :SIDE_X[0]] = False
    side[:, SIDE_X[1]:] = False
    side[:1358] = False                                        # skip the anti-aliased frame rows of the column
    side[1630:] = False
    ls = lines(side)
    if len(ls) != 3:
        raise SystemExit(f"side label: expected 3 lines, found {ls}")
    red = src[1600, (SIDE_X[0] + SIDE_X[1]) // 2].copy()

    def line_bbox(mask, rows):
        m = np.zeros_like(mask)
        m[rows[0]:rows[1] + 1] = mask[rows[0]:rows[1] + 1]
        return bbox(m), m

    (t35_bb, t35_m), (s35_bb, s35_m) = line_bbox(ref_mask, l35[0]), line_bbox(ref_mask, l35[1])
    tpl = [line_bbox(m3, r) for r in l3]
    sd = [line_bbox(side, r) for r in ls]
    col_title, col_sub = ink_colour(src, t35_m), ink_colour(src, s35_m)

    # --- rendering and calibration (each style against the same string in the image)
    bands = render([REF35[0], REF35[1], *TPL_LINES, SIDE_OLD, NEW_TITLE, *NEW_SUBS, SIDE_NEW])
    title_t = Text(bands[0], t35_bb)
    sub_t = Text(bands[1], s35_bb)
    side_t = Text(bands[5], sd[2][0])
    print(f"scales  title {title_t.sx:.3f} x {title_t.sy:.3f} | sub {sub_t.sx:.3f} x {sub_t.sy:.3f} | side {side_t.sx:.3f} x {side_t.sy:.3f}")
    chk = [Text(bands[2 + k], tpl[k][0]) for k in range(3)]       # same styles in the section-3 box (check only)
    print("section-3 box scales " + ", ".join(f"{t.sx:.3f} x {t.sy:.3f}" for t in chk))
    off = [tpl[k][0][1] - b3_top for k in range(3)]                # ink tops of the template lines (relative to the box top)
    styles = (title_t, sub_t, sub_t)
    h3 = b3_bot - b3_top + 1

    # --- 1) taller section 5
    new_top = y1 + 1 + GAP
    new_bot = new_top + h3 - 1
    delta = (new_bot + (1636 - 1609)) - 1636        # keep the bottom margin of the scenario column (Planned box -> frame)
    img = np.concatenate([src[:SEC5_SPLIT_Y], np.repeat(src[SEC5_SPLIT_Y:SEC5_SPLIT_Y + 1], delta, axis=0),
                          src[SEC5_SPLIT_Y:]], axis=0)
    print(f"section 5 +{delta} rows; new box rows {new_top}-{new_bot}; canvas {img.shape[1]} x {img.shape[0]}")

    # --- 2) the new box: outline of the 2035 box stretched to the section-3 box height
    box = src[y0 - 2:y1 + 3, x0 - 2:x1 + 3].copy()
    top, bottom = box[:20], box[-20:]
    mid_row = box[16:17]       # straight part of the outline, above the incoming arrow (interior blanked below)
    body = np.concatenate([top, np.repeat(mid_row, h3 + 4 - 40, axis=0), bottom], axis=0)
    inner = body[6:-6, 6:-6]
    inner[:] = 255                                      # empty interior (the 2035 text is not copied)
    img[new_top - 2:new_top - 2 + body.shape[0], x0 - 2:x1 + 3] = body
    xc = (x0 + x1) / 2
    for k, (band, colour) in enumerate(zip(bands[6:9], (col_title, col_sub, col_sub))):
        a, dy = styles[k].alpha(band)
        dy_tpl = styles[k].alpha(bands[2 + k])[1]      # same baseline as the template line k (ink tops differ by glyphs)
        paste(img, a, xc, new_top + off[k] + dy - dy_tpl, colour)
    # --- 3) bracket extended down to the new box and a mirrored arrow into it
    y_mid = (new_top + new_bot) // 2
    strip = src[1500, BRACKET_X - 3:BRACKET_X + 4]
    img[1577:y_mid + 2, BRACKET_X - 3:BRACKET_X + 4] = strip
    ax0, ax1, ay0, ay1 = ARROW_SRC
    arrow = src[ay0:ay1 + 1, ax0:ax1 + 1][:, ::-1]
    yc_src = 1493
    r0 = y_mid - (yc_src - ay0)
    img[r0:r0 + arrow.shape[0], BRACKET_X + 2:BRACKET_X + 2 + arrow.shape[1]] = arrow
    img[r0:r0 + arrow.shape[0], BRACKET_X + 1] = arrow[:, 0]        # shaft column next to the bracket (shaft only)

    # --- 4) side label re-centred in the taller column, third line = "2035 و2045"
    lab_x0 = min(b[0][0] for b in sd) - 3
    lab_x1 = max(b[0][2] for b in sd) + 3
    old_y0, old_y1 = sd[0][0][1], sd[2][0][3]
    img[old_y0 - 3:old_y1 + 4, lab_x0:lab_x1 + 1] = red
    a_new, dy_new = side_t.alpha(bands[9])
    block_bot = max(old_y1, sd[2][0][1] + dy_new + a_new.shape[0] - 1)
    col_top, col_bot = 1351, 1636 + delta
    shift = int(round((col_top + col_bot) / 2 - (old_y0 + block_bot) / 2))
    for (bb, _), rows in zip(sd[:2], ls[:2]):
        crop = src[rows[0] - 2:rows[1] + 3, lab_x0:lab_x1 + 1]
        img[rows[0] - 2 + shift:rows[1] + 3 + shift, lab_x0:lab_x1 + 1] = crop
    side_xc = (sd[1][0][0] + sd[1][0][2]) / 2
    paste(img, a_new, side_xc, sd[2][0][1] + dy_new + shift, (255, 255, 255))

    OUT.parent.mkdir(exist_ok=True)
    Image.fromarray(img).save(OUT, dpi=(220, 220))
    print(f"saved {OUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
