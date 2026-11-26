"""
Step 48 - Figure 6 (urban growth 2003-2014 and 2014-2025) redrawn from the cleaned, consistent layers (Steps 43 + 45).

Same canvas (1239 x 1450 px, 300 dpi), panel positions, colours, fonts, legend and scale bar as Figure 6 of the chapter
(Revision_RingRoad/figure_code/maps.py::fig6); north arrow = kite arrow + N of Figure 4. POST-HOC display figure (author, 2026-10-19):
  start of period = urban of the first year, growth = urban of the second year that is not urban in the first year and not a road pixel of
  the second year (Drivers/Safaga_roads_<year>.tif, the approved Step 24 road rule), all from Fig04_Urban_<year>_final_edge.tif
  (Step 43 clean-up + mountain-edge rule of Step 45; temporally consistent, so almost no urban is lost between the years).
Outputs: Revision_Cleanup/figures/Fig06_Growth_Maps_EN_final.png, Revision_Cleanup/48_growth_counts.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/48_fig6_final.py
"""
import csv
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch, Polygon, Rectangle

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAY = ROOT / "Revision_Cleanup" / "ArcGIS_Layers"
OUT = ROOT / "Revision_Cleanup"
DPI, URBAN_LIGHT, NEW, FRAME, NOTE, BG_ALPHA = 300, "#86b6ef", "#eb6834", "#888888", "#52514e", 0.55
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.1, "axes.linewidth": 0.8, "xtick.major.width": 0.8,
                     "ytick.major.width": 0.8, "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def rd(rel):
    with rasterio.open(ROOT / rel) as s:
        return s.read(1), s.bounds


def truecolor(aoi):
    ch = []
    with rasterio.open(ROOT / "2025" / "Safaga_feat2025.tif") as s:
        names = list(s.descriptions)
        for nm in ("SR_B3", "SR_B2", "SR_B1"):
            x = s.read(names.index(nm) + 1).astype("float64")
            lo, hi = np.percentile(x[aoi], 2), np.percentile(x[aoi], 98)
            ch.append(np.clip((x - lo) / (hi - lo), 0, 1))
    ch.append(np.where(aoi, BG_ALPHA, 0.0))
    return np.dstack(ch)


def north_arrow(fig, W, H, cx=65, y_tip=28, height=60, width=37):
    xl, xr, xc = cx - width / 2, cx + width / 2, cx
    yb, yn = y_tip + height, y_tip + 0.81 * height
    pt = lambda x, y: (x / W, 1 - y / H)
    kw = dict(transform=fig.transFigure, closed=True, lw=0.9, joinstyle="miter", zorder=10)
    fig.add_artist(Polygon([pt(xc, y_tip), pt(xl, yb), pt(xc, yn)], facecolor="white", edgecolor="black", **kw))
    fig.add_artist(Polygon([pt(xc, y_tip), pt(xr, yb - 0.02 * height), pt(xc, yn)], facecolor="#222222", edgecolor="#222222", **kw))
    fig.text(cx / W, 1 - (yb + 22) / H, "N", ha="center", va="center", fontsize=7.8, fontweight="bold")


def main():
    frozen, b = rd("2025/Safaga_Urban_2025_Observed.tif")
    aoi = frozen != 255
    ext = (b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3)
    U = {t: rd(f"Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_{t}_final_edge.tif")[0] == 1 for t in ("2003", "2014", "2025")}
    road = {t: rd(f"Drivers/Safaga_roads_{t}.tif")[0] == 1 for t in ("2014", "2025")}
    g1 = U["2014"] & ~U["2003"] & ~road["2014"]
    g2 = U["2025"] & ~U["2014"] & ~road["2025"]
    rows = [["2003-2014", int(U["2003"].sum()), int(g1.sum()), round(g1.sum() * 900 / 1e6, 2)],
            ["2014-2025", int(U["2014"].sum()), int(g2.sum()), round(g2.sum() * 900 / 1e6, 2)]]
    for r in rows:
        print(f"{r[0]}: start {r[1]:,} px, growth {r[2]:,} px ({r[3]:.2f} km2)")
    with open(OUT / "48_growth_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["period", "urban_start_px", "growth_px", "growth_km2"])
        w.writerows(rows)

    bg = truecolor(aoi)
    W, H = 1239, 1450
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    panels = (("(a) 2003–2014", U["2003"], g1), ("(b) 2014–2025", U["2014"], g2))
    for i, ((title, start, growth), (x0, x1)) in enumerate(zip(panels, ((140, 627), (724, 1210)))):
        ax = fig.add_axes([x0 / W, 1 - 1252 / H, (x1 - x0) / W, (1252 - 69) / H])
        ax.imshow(bg, extent=ext, interpolation="nearest")
        ov = np.zeros(aoi.shape + (4,))
        ov[start] = to_rgba(URBAN_LIGHT, 1.0)
        ov[growth] = to_rgba(NEW, 1.0)
        ax.imshow(ov, extent=ext, interpolation="nearest")
        ax.set_xlim(ext[0], ext[1]), ax.set_ylim(ext[2], ext[3])
        for sp in ax.spines.values():
            sp.set_color(FRAME)
        ax.set_xticks([588, 590, 592, 594])
        ax.set_yticks([2952.5, 2955.0, 2957.5, 2960.0, 2962.5, 2965.0, 2967.5])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        ax.tick_params(labelsize=6.1)
        if i:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=4)
        if i == 0:
            x0s, ys, h = 587.85, 2951.62, 0.11
            ax.add_patch(Rectangle((x0s, ys), 1.0, h, facecolor="black", edgecolor="black", lw=0.5, zorder=5))
            ax.add_patch(Rectangle((x0s + 1.0, ys), 1.0, h, facecolor="white", edgecolor="black", lw=0.5, zorder=5))
            ax.text(x0s, ys + h + 0.12, "0", ha="center", va="bottom", fontsize=6.3, zorder=5)
            ax.text(x0s + 2.0, ys + h + 0.12, "2 km", ha="center", va="bottom", fontsize=6.3, zorder=5)
    north_arrow(fig, W, H)
    fig.legend(handles=[Patch(color=URBAN_LIGHT, label="Urban at start of period"), Patch(color=NEW, label="Urban growth")],
               loc="center", bbox_to_anchor=(0.5, 1 - 1340 / H), ncol=2, frameon=False, fontsize=7,
               handlelength=2.0, handleheight=0.9, columnspacing=2.2)
    fig.text(0.5, 1 - 1405 / H, "Civilian domain; cleaned layers (roads, mask, fragments excluded). UTM 36N (km).",
             ha="center", va="center", fontsize=6.0, color=NOTE)
    fig.savefig(OUT / "figures" / "Fig06_Growth_Maps_EN_final.png", dpi=DPI, facecolor="white")


main()
