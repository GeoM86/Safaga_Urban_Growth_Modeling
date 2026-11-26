"""
Step 49 - Figure 8 (growth probability 2003-2014 and predicted urban 2025) with the cleaned urban layers and the Figure 4 north arrow.

Same canvas (1278 x 1548 px, 300 dpi), panels, colours, colour bar and legend as Figure 8 of the chapter
(Revision_RingRoad/figure_code/maps.py::fig8). POST-HOC display figure (author, 2026-10-19). What changes:
  * urban 2003 (a) and urban 2014 (b) = Fig04_Urban_<year>_final_edge.tif (Steps 43 + 45);
  * predicted growth 2014-2025 (b) = the Step 39 RF-CA prediction (R["new_pred"]), minus pixels that are urban in the cleaned 2014
    layer and minus the geometric deletions of Steps 43 / 45 (ring-road box, west of the main road, within 90 m of the mountain mask).
  What does NOT change: the RF probability map (a) and the CA prediction itself - the model was not re-run on the cleaned layers
  (that would be a new calibration); the figure is a display revision.
Needs Revision_Cleanup/figures/chain_cache.pkl (made by scripts/47_figs_north_arrow.py).
Outputs: Revision_Cleanup/figures/Fig08_Probability_Prediction_EN_final.png, Revision_Cleanup/49_prediction_counts.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/49_fig8_final.py
"""
import csv
import pickle
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba
from matplotlib.patches import Patch, Polygon, Rectangle
from scipy.ndimage import distance_transform_edt

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Revision_Cleanup"
DPI, FRAME, NOTE, BG_ALPHA, PROB_ALPHA = 300, "#888888", "#52514e", 0.55, 0.85
AMBER, URBAN_LIGHT, NEW = "#eda100", "#86b6ef", "#eb6834"
PROB_COLS = ["#cde2fb", "#9ec5f4", "#5598e7", "#256abf", "#0d366b"]
# geometric deletions (same numbers as scripts/43_arcgis_pro_all_in_one.py)
BOXES_KM = [(587.6, 590.7, 2958.8, 2961.8)]
ROAD_AXIS = [(591.45, 2961.50), (591.25, 2963.30), (591.08, 2964.90), (591.10, 2966.00), (591.18, 2967.00),
             (591.50, 2968.00), (591.85, 2968.60), (592.10, 2970.00)]
Y_SOUTH_KM, ROAD_BUFFER_M, EDGE_M = 2961.5, 45.0, 90.0
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("local_config", Path(__file__).resolve().parents[1] / "scripts" / "local_config.py")
_lc = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_lc)
PROTECT_BOXES_KM = _lc.protect_boxes_km()          # read from local/restricted_area.json (not published)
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


def geometric_delete(shape, b, terrain):
    rows, cols = np.indices(shape)
    x = (b.left + (cols + 0.5) * 30) / 1000.0
    y = (b.top - (rows + 0.5) * 30) / 1000.0
    kill = np.zeros(shape, bool)
    for x0, x1, y0, y1 in BOXES_KM:
        kill |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    x_axis = np.interp(y, [p[1] for p in ROAD_AXIS], [p[0] for p in ROAD_AXIS])
    west = (y >= Y_SOUTH_KM) & (x <= x_axis + ROAD_BUFFER_M / 1000.0)
    for x0, x1, y0, y1 in PROTECT_BOXES_KM:
        west &= ~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
    kill |= west | (distance_transform_edt(~terrain) * 30 <= EDGE_M)
    return kill


def main():
    R = pickle.load(open(OUT / "figures" / "chain_cache.pkl", "rb"))
    frozen, b = rd("2025/Safaga_Urban_2025_Observed.tif")
    aoi = frozen != 255
    ext = (b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3)
    tm, _ = rd("Revision_TerrainRule/Safaga_TerrainMask.tif")
    terrain = (tm > 0) & (tm != 255)
    U03 = rd("Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_2003_final_edge.tif")[0] == 1
    U14 = rd("Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_2014_final_edge.tif")[0] == 1
    new0 = R["new_pred"].astype(bool)
    new = new0 & ~U14 & ~geometric_delete(new0.shape, b, terrain)
    print(f"predicted growth 2014-2025: {new0.sum():,} px ({new0.sum() * 900 / 1e6:.2f} km2) -> {new.sum():,} px ({new.sum() * 900 / 1e6:.2f} km2)")
    with open(OUT / "49_prediction_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["predicted_growth_px_step39", "predicted_growth_px_final", "km2_final"])
        w.writerow([int(new0.sum()), int(new.sum()), round(new.sum() * 900 / 1e6, 2)])

    bg = truecolor(aoi)
    W, H = 1278, 1548
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    prob = np.ma.masked_where(~aoi, R["rf1"]["prob"].astype(float))
    cmap = ListedColormap(PROB_COLS)
    norm = BoundaryNorm([0, 0.2, 0.4, 0.6, 0.8, 1.0], cmap.N)

    def px_ax(x0, x1, y0, y1):
        return fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H])

    def style(ax, ylabels=True):
        ax.set_xlim(ext[0], ext[1]), ax.set_ylim(ext[2], ext[3])
        for sp in ax.spines.values():
            sp.set_color(FRAME)
        ax.set_xticks([588, 590, 592, 594])
        ax.set_yticks([2952.5, 2955.0, 2957.5, 2960.0, 2962.5, 2965.0, 2967.5])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        ax.tick_params(labelsize=6.1)
        if not ylabels:
            ax.set_yticklabels([])

    def ov(layers):
        o = np.zeros(aoi.shape + (4,))
        for m, c in layers:
            o[m] = to_rgba(c, 1.0)
        return o

    ax = px_ax(140, 627, 115, 1298)
    ax.imshow(bg, extent=ext, interpolation="nearest")
    ax.imshow(prob, extent=ext, cmap=cmap, norm=norm, interpolation="nearest", alpha=PROB_ALPHA)
    ax.imshow(ov([(U03, AMBER)]), extent=ext, interpolation="nearest")
    style(ax)
    ax.set_title("(a) Growth probability\n2003–2014", fontsize=8.5, fontweight="bold", pad=4, linespacing=1.15)
    x0s, ys, h = 587.85, 2951.62, 0.11
    ax.add_patch(Rectangle((x0s, ys), 1.0, h, facecolor="black", edgecolor="black", lw=0.5, zorder=5))
    ax.add_patch(Rectangle((x0s + 1.0, ys), 1.0, h, facecolor="white", edgecolor="black", lw=0.5, zorder=5))
    ax.text(x0s, ys + h + 0.12, "0", ha="center", va="bottom", fontsize=6.3, zorder=5)
    ax.text(x0s + 2.0, ys + h + 0.12, "2 km", ha="center", va="bottom", fontsize=6.3, zorder=5)
    ax2 = px_ax(724, 1210, 115, 1298)
    ax2.imshow(bg, extent=ext, interpolation="nearest")
    ax2.imshow(ov([(U14, URBAN_LIGHT), (new, NEW)]), extent=ext, interpolation="nearest")
    style(ax2, ylabels=False)
    ax2.set_title("(b) Predicted urban\n2025 (RF–CA)", fontsize=8.5, fontweight="bold", pad=4, linespacing=1.15)
    north_arrow(fig, W, H)
    cax = px_ax(134, 604, 1398, 1424)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                      ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.ax.tick_params(labelsize=5.6, length=2.5)
    cb.outline.set_linewidth(0.9)
    cb.ax.set_xticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    fig.text(367 / W, 1 - 1503 / H, "RF growth probability (rank use only)", ha="center", va="center", fontsize=6.2)
    fig.legend(handles=[Patch(color=AMBER, label="Urban 2003 (a)"), Patch(color=URBAN_LIGHT, label="Urban 2014 (b)"),
                        Patch(color=NEW, label="Predicted growth 2014–2025 (b)")],
               loc="upper left", bbox_to_anchor=(740 / W, 1 - 1352 / H), ncol=1, frameon=False, fontsize=6.3,
               handlelength=2.0, handleheight=0.9, labelspacing=0.55)
    fig.savefig(OUT / "figures" / "Fig08_Probability_Prediction_EN_final.png", dpi=DPI, facecolor="white")


main()
