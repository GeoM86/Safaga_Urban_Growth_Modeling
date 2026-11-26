"""
Step 51 - Figure 11 (2035 scenarios: BAU, Compact, Planned) with the cleaned urban layer 2025 and the Figure 4 north arrow.

Same canvas (1635 x 1315 px, 300 dpi), panels, colours, legend and constraint layer as Figure 11 of the chapter
(Revision_RingRoad/figure_code/maps.py::fig11). POST-HOC display figure (author, 2026-10-19). What changes:
  * urban 2025 = Fig04_Urban_2025_final_edge.tif (Steps 43 + 45);
  * new urban 2025-2035 = the Step 39 scenario maps (R["maps35"]) minus the frozen urban 2025, minus the cleaned urban 2025 and minus the
    geometric deletions of Steps 43 / 45 (ring-road box, west of the main road, within 90 m of the mountain mask).
  The scenario simulations themselves are the Step 39 ones (not re-run on the cleaned layers).
Needs Revision_Cleanup/figures/chain_cache.pkl (made by scripts/47_figs_north_arrow.py).
Outputs: Revision_Cleanup/figures/Fig11_Scenarios_2035_EN_final.png, Revision_Cleanup/51_scenario_counts.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/51_fig11_final.py
"""
import csv
import pickle
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch, Polygon, Rectangle
from scipy.ndimage import distance_transform_edt

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Revision_Cleanup"
DPI, FRAME, NOTE, BG_ALPHA = 300, "#888888", "#52514e", 0.55
URBAN_LIGHT, NEW, CON_FILL, CON_EDGE = "#86b6ef", "#eb6834", "#afe3d0", "#7bd0b2"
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
    U25 = rd("Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_2025_final_edge.tif")[0] == 1
    kill = geometric_delete(aoi.shape, b, terrain)
    zone = (R["c_flood"] | R["c_coast"]) & aoi
    demand = int(R["demand35"])
    rows = []
    new = {}
    for name in ("BAU", "Compact", "Planned"):
        m0 = R["maps35"][name].astype(bool) & ~R["U25"].astype(bool) & aoi
        new[name] = m0 & ~U25 & ~kill
        rows.append([name, int(m0.sum()), int(new[name].sum()), round(new[name].sum() * 900 / 1e6, 2)])
        print(f"{name}: new urban 2025-2035 {m0.sum():,} px -> {new[name].sum():,} px ({new[name].sum() * 900 / 1e6:.2f} km2)")
    with open(OUT / "51_scenario_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["scenario", "new_urban_px_step39", "new_urban_px_final", "new_urban_km2_final"])
        w.writerows(rows)

    bg = truecolor(aoi)
    W, H = 1635, 1315
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)

    def ov(layers):
        o = np.zeros(aoi.shape + (4,))
        for m, c, a in layers:
            o[m] = to_rgba(c, a)
        return o

    titles = ("(a) Business as usual", "(b) Compact", "(c) Planned")
    for i, (name, title, (x0, x1)) in enumerate(zip(("BAU", "Compact", "Planned"), titles, ((140, 571), (657, 1088), (1174, 1605)))):
        ax = fig.add_axes([x0 / W, 1 - 1117 / H, (x1 - x0) / W, (1117 - 69) / H])
        ax.imshow(bg, extent=ext, interpolation="nearest")
        ax.imshow(ov([(zone, CON_FILL, 0.85)]), extent=ext, interpolation="nearest")
        ax.imshow(ov([(U25, URBAN_LIGHT, 1.0), (new[name], NEW, 1.0)]), extent=ext, interpolation="nearest")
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
    fig.legend(handles=[Patch(color=URBAN_LIGHT, label="Urban 2025"), Patch(color=NEW, label="New urban 2025–2035"),
                        Patch(facecolor=CON_FILL, edgecolor=CON_EDGE, label="Wadi/flood zone + 200 m coastal setback")],
               loc="center", bbox_to_anchor=(0.5, 1 - 1205 / H), ncol=3, frameon=False, fontsize=7,
               handlelength=2.0, handleheight=0.9, columnspacing=1.8)
    fig.text(0.5, 1 - 1270 / H, f"Same model and demand ({demand:,} cells) in all scenarios; cleaned layers. UTM 36N (km).",
             ha="center", va="center", fontsize=6.0, color=NOTE)
    fig.savefig(OUT / "figures" / "Fig11_Scenarios_2035_EN_final.png", dpi=DPI, facecolor="white")


main()
