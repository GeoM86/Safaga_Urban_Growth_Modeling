"""
Step 50 - Figure 9 (validation map 2025: hits / misses / false alarms) with the cleaned observed layers and the Figure 4 north arrow.

Same canvas (1635 x 1538 px, 300 dpi), panels, colours and legend layout as Figure 9 of the chapter
(Revision_RingRoad/figure_code/maps.py::fig9). POST-HOC display figure (author, 2026-10-19). What changes:
  * observed growth 2014-2025 = urban 2025 not urban 2014 and not a road pixel of 2025, from Fig04_Urban_<year>_final_edge.tif
    (Steps 43 + 45), inside the evaluation domain;
  * evaluation domain = the Step 32 / 39 domain (civilian, not water, not urban in the FROZEN 2014 map, not road 2025 - the start state
    the CA was run from) minus the geometric deletions of Steps 43 / 45 (ring-road box, west of the main road, within 90 m of the mountain mask);
  * predicted growth = the Step 39 RF-CA prediction inside that domain (the model was NOT re-run);
  * grey background = urban 2014 of the cleaned layer.
  The hit / miss / false-alarm counts of this figure are therefore NOT the validation of the chapter (Step 32 / 39): they compare the
  unchanged prediction with a cleaned observation. They must not be read as an improvement of the model (see CLAUDE.md, FoM note).
Needs Revision_Cleanup/figures/chain_cache.pkl (made by scripts/47_figs_north_arrow.py).
Outputs: Revision_Cleanup/figures/Fig09_Validation_Map_EN_final.png, Revision_Cleanup/50_validation_counts.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/50_fig9_final.py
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
GREY14, HIT, MISS, FA = "#c9c8c3", "#2a78d6", "#eb6834", "#1baf7a"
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
    U14 = rd("Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_2014_final_edge.tif")[0] == 1
    U25 = rd("Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_2025_final_edge.tif")[0] == 1
    road25 = rd("Drivers/Safaga_roads_2025.tif")[0] == 1
    dom = R["dom2"].astype(bool) & ~geometric_delete(aoi.shape, b, terrain)
    obs = U25 & ~U14 & ~road25 & dom
    sim = R["new_pred"].astype(bool) & dom
    hits, misses, fas = sim & obs, obs & ~sim, sim & ~obs
    fom = hits.sum() / (hits.sum() + misses.sum() + fas.sum())
    o_obs, o_sim = R["obs2"].astype(bool) & R["dom2"].astype(bool), R["new_pred"].astype(bool) & R["dom2"].astype(bool)
    o_h, o_m, o_f = (o_sim & o_obs).sum(), (o_obs & ~o_sim).sum(), (o_sim & ~o_obs).sum()
    print(f"cleaned observation: hits {hits.sum():,} misses {misses.sum():,} false alarms {fas.sum():,} FoM {fom:.4f}")
    print(f"Step 39 validation (reference): hits {o_h:,} misses {o_m:,} false alarms {o_f:,} FoM {o_h / (o_h + o_m + o_f):.4f}")
    with open(OUT / "50_validation_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["version", "hits", "misses", "false_alarms", "FoM"])
        w.writerow(["Step 39 (chapter)", int(o_h), int(o_m), int(o_f), round(float(o_h / (o_h + o_m + o_f)), 4)])
        w.writerow(["cleaned observation (display only)", int(hits.sum()), int(misses.sum()), int(fas.sum()), round(float(fom), 4)])

    bg = truecolor(aoi)
    W, H = 1635, 1538
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)

    def px_ax(x0, x1, y0, y1):
        return fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H])

    lay = np.zeros(aoi.shape + (4,))
    for m, c in ((U14, GREY14), (hits, HIT), (misses, MISS), (fas, FA)):
        lay[m] = to_rgba(c, 1.0)
    ax = px_ax(140, 663, 69, 1340)
    ax.imshow(bg, extent=ext, interpolation="nearest")
    ax.imshow(lay, extent=ext, interpolation="nearest")
    ax.set_xlim(ext[0], ext[1]), ax.set_ylim(ext[2], ext[3])
    for sp in ax.spines.values():
        sp.set_color(FRAME)
    ax.set_xticks([588, 590, 592, 594])
    ax.set_yticks([2952.5, 2955.0, 2957.5, 2960.0, 2962.5, 2965.0, 2967.5])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.tick_params(labelsize=6.1)
    ax.set_title("(a) Whole study area", fontsize=8.5, fontweight="bold", pad=4)
    x0s, ys, h = 587.85, 2951.62, 0.11
    ax.add_patch(Rectangle((x0s, ys), 1.0, h, facecolor="black", edgecolor="black", lw=0.5, zorder=5))
    ax.add_patch(Rectangle((x0s + 1.0, ys), 1.0, h, facecolor="white", edgecolor="black", lw=0.5, zorder=5))
    ax.text(x0s, ys + h + 0.12, "0", ha="center", va="bottom", fontsize=6.3, zorder=5)
    ax.text(x0s + 2.0, ys + h + 0.12, "2 km", ha="center", va="bottom", fontsize=6.3, zorder=5)
    ax2 = px_ax(796, 1605, 350, 1059)
    ax2.imshow(bg, extent=ext, interpolation="nearest")
    ax2.imshow(lay, extent=ext, interpolation="nearest")
    ax2.set_xlim(588.0, 595.3), ax2.set_ylim(2956.0, 2962.4)
    for sp in ax2.spines.values():
        sp.set_color(FRAME)
    ax2.set_xticks([588, 589, 590, 591, 592, 593, 594, 595])
    ax2.set_yticks([2956, 2957, 2958, 2959, 2960, 2961, 2962])
    ax2.tick_params(labelsize=6.1)
    ax2.set_title("(b) City zone (enlarged)", fontsize=8.5, fontweight="bold", pad=4)
    north_arrow(fig, W, H)
    n = lambda m: f"{int(m.sum()):,}"  # noqa: E731
    fig.legend(handles=[Patch(color=GREY14, label="Urban 2014"), Patch(color=HIT, label=f"Hits ({n(hits)})"),
                        Patch(color=MISS, label=f"Misses ({n(misses)})"), Patch(color=FA, label=f"False alarms ({n(fas)})")],
               loc="center", bbox_to_anchor=(0.5, 1 - 1428 / H), ncol=4, frameon=False, fontsize=7,
               handlelength=2.0, handleheight=0.9, columnspacing=1.8)
    fig.text(0.5, 1 - 1493 / H, "2025 prediction vs observed 2025 growth, cleaned layers (civilian evaluation domain). UTM 36N (km).",
             ha="center", va="center", fontsize=6.0, color=NOTE)
    fig.savefig(OUT / "figures" / "Fig09_Validation_Map_EN_final.png", dpi=DPI, facecolor="white")


main()
