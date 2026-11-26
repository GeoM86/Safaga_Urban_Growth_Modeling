"""
Step 45 - Figure 4 (urban maps 2003 / 2014 / 2025) redrawn from the cleaned, consistent layers of Step 43.

Same canvas, panel positions, colours, fonts, mask outline, legend and note as the chapter's Figure 4 (terrain-rule version,
Revision_RingRoad/figure_code/maps.py::fig4); only the urban pixels change. POST-HOC display figure (author, 2026-10-19):
  * urban = Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_<year>_final.tif (Step 43: ring-road / west-of-road area, southern thinning,
    sparse fill, specks, desert roads, temporal consistency);
  * extra rule here (same for the three years): urban pixels within EDGE_M of the mountain / hill mask are removed
    (slivers along the mountain edges). The edge-trimmed layers are saved as Fig04_Urban_<year>_final_edge.tif (same blue, 255 = NoData).
Outputs: Revision_Cleanup/figures/Fig04_Urban_Maps_EN_final.png, Revision_Cleanup/45_edge_counts.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/45_fig4_final.py
"""
import csv
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from matplotlib.patches import Patch, Polygon, Rectangle
from scipy.ndimage import distance_transform_edt

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAY = ROOT / "Revision_Cleanup" / "ArcGIS_Layers"
OUT = ROOT / "Revision_Cleanup"
YEARS = ("2003", "2014", "2025")
EDGE_M = 90.0                 # 3 pixels; 0 = off
DPI, URBAN, FRAME, NOTE, BG_ALPHA = 300, "#2a78d6", "#888888", "#52514e", 0.55
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.1, "axes.linewidth": 0.8, "xtick.major.width": 0.8,
                     "ytick.major.width": 0.8, "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def rd(rel):
    with rasterio.open(ROOT / rel) as s:
        return s.read(1), s.profile, s.bounds


def truecolor(aoi):
    """Display stretch of the project quicklooks: per band 2-98 % over the AOI, bands SR_B3, SR_B2, SR_B1."""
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
    """Kite-shaped north arrow (left half outlined, right half black) outside the first panel, as in Figure 2 of the chapter.
    Geometry measured on Fig02 (arrow 48 x 78 px on a 2444 x 1704 canvas, notch at 81% of the height), scaled to this canvas."""
    xl, xr, xc = cx - width / 2, cx + width / 2, cx
    yb, yn = y_tip + height, y_tip + 0.81 * height
    pt = lambda x, y: (x / W, 1 - y / H)
    kw = dict(transform=fig.transFigure, closed=True, lw=0.9, joinstyle="miter", zorder=10)
    fig.add_artist(Polygon([pt(xc, y_tip), pt(xl, yb), pt(xc, yn)], facecolor="white", edgecolor="black", **kw))
    fig.add_artist(Polygon([pt(xc, y_tip), pt(xr, yb - 0.02 * height), pt(xc, yn)], facecolor="#222222", edgecolor="#222222", **kw))
    fig.text(cx / W, 1 - (yb + 22) / H, "N", ha="center", va="center", fontsize=7.8, fontweight="bold")


def main():
    frozen, prof, b = rd("2025/Safaga_Urban_2025_Observed.tif")
    aoi = frozen != 255
    ext = (b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3)
    tm, _, _ = rd("Revision_TerrainRule/Safaga_TerrainMask.tif")
    M = (tm > 0) & (tm != 255)
    dist = distance_transform_edt(~M) * 30
    with rasterio.open(LAY / "Fig04_Urban_2025_final.tif") as s:
        cmap = s.colormap(1)
    U, rows = {}, []
    for t in YEARS:
        u = rd(f"Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_{t}_final.tif")[0] == 1
        edge = u & (dist <= EDGE_M) if EDGE_M else np.zeros_like(u)
        U[t] = u & ~edge
        rows.append([t, int(u.sum()), int(edge.sum()), int(U[t].sum()), round(U[t].sum() * 900 / 1e6, 2)])
        p = prof.copy()
        p.update(dtype="uint8", nodata=255, compress="deflate")
        with rasterio.open(LAY / f"Fig04_Urban_{t}_final_edge.tif", "w", **p) as dst:
            dst.write(np.where(U[t], 1, 255).astype("uint8"), 1)
            dst.write_colormap(1, cmap)
        print(f"{t}: {u.sum():,} px -> {U[t].sum():,} px ({U[t].sum() * 900 / 1e6:.2f} km2); mountain-edge pixels removed {edge.sum():,}")
    with open(OUT / "45_edge_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["year", "urban_px_final", "edge_removed_px", "urban_px_out", "km2_out"])
        w.writerows(rows)

    bg = truecolor(aoi)
    W, H = 1635, 1315
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    xs = ((140, 571), (657, 1088), (1174, 1605))
    for i, (t, title, (x0, x1)) in enumerate(zip(YEARS, ("(a) 2003", "(b) 2014", "(c) 2025"), xs)):
        ax = fig.add_axes([x0 / W, 1 - 1117 / H, (x1 - x0) / W, (1117 - 69) / H])
        ax.imshow(bg, extent=ext, interpolation="nearest")
        ov = np.zeros(aoi.shape + (4,))
        ov[U[t]] = matplotlib.colors.to_rgba(URBAN, 1.0)
        ax.imshow(ov, extent=ext, interpolation="nearest")
        ax.contour(M.astype(float), levels=[0.5], colors=["#3b3a37"], linewidths=0.6, linestyles=[(0, (2.2, 1.6))],
                   extent=ext, origin="upper")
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
    handles = [Patch(color=URBAN, label="Urban (civilian)"),
               Patch(facecolor="none", edgecolor="#3b3a37", linestyle=(0, (2.2, 1.6)), lw=0.8,
                     label="Mountain / hill mask (terrain rule)")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 1 - 1205 / H), ncol=2, frameon=False, fontsize=7,
               handlelength=2.0, handleheight=0.9, columnspacing=2.2)
    fig.text(0.5, 1 - 1270 / H, "UTM zone 36N (km). Background: 2025 Landsat composite (true colour). "
             "Urban pixels inside the mask are excluded.", ha="center", va="center", fontsize=6.0, color=NOTE)
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / "figures" / "Fig04_Urban_Maps_EN_final.png", dpi=DPI, facecolor="white")


main()
