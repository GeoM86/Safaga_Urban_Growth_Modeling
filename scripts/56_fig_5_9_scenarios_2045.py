"""
Step 56 - Figure 5-9 (2045 scenarios: BAU, Compact, Planned), a copy of the Figure 5-8 design (scripts/51_fig11_final.py, unchanged).

Same canvas (1635 x 1315 px, 300 dpi), background, panels, ticks, scale bar, north arrow, fonts, colours and constraint layer
(wadi / flood zone + 200 m coastal setback: bit 4 of Model/Safaga_Constraints_Planned_2035.tif OR dist_coast <= 200 m, the
Step 38 definitions; chain-independent) as Figure 5-8. Layers per panel, from that panel's scenario:
  * urban 2025 = Fig04_Urban_2025_final_edge.tif (the cleaned layer of Figure 5-8);
  * new urban 2025-2035 = the Step 38 (terrain-rule) 2035 scenario map minus the terrain-rule urban 2025 - the start of
    the Step 55 chained step;
  * new urban 2035-2045 = the Step 55 2045 map minus that 2035 map.
  Growth layers are drawn in full, on top of the urban 2025 layer (author, 2026-11-15: no display deletions); only cells inside
  the Step 38 terrain mask are not drawn (non-urban in Step 38) - their number is reported and the note says so. The script
  stops unless the drawn cells equal the demand (6,480 per step) or differ from it only by terrain-mask cells.
Outputs: Thesis_Figures_Final/Fig_5-9.png, 2045/56_fig_5_9_counts.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/56_fig_5_9_scenarios_2045.py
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
OUT = ROOT / "2045"
FIG = ROOT / "Thesis_Figures_Final" / "Fig_5-9.png"
DPI, FRAME, NOTE, BG_ALPHA = 300, "#888888", "#52514e", 0.55
URBAN_LIGHT, NEW, NEW45, CON_FILL, CON_EDGE = "#86b6ef", "#eb6834", "#8b1a1a", "#afe3d0", "#7bd0b2"
DEMAND_STEP = 6480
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


def constraint_zone(aoi):
    """Wadi / flood zone + 200 m coastal setback (Step 38 definitions)."""
    con = rd("Model/Safaga_Constraints_Planned_2035.tif")[0]
    coast = rd("Drivers/drv2003_dist_coast.tif")[0].astype("float64")
    return aoi & (((con != 255) & ((con & 4) > 0)) | (coast <= 200.0))


def visible(layer, terrain, thesis, name):
    """Cells drawn = the Step 38 layer outside the terrain mask; stop unless their number equals the thesis number or
    differs from it only by terrain-mask cells. Returns the drawn layer and the number of terrain-mask cells."""
    shown, masked = layer & ~terrain, int((layer & terrain).sum())
    if int(shown.sum()) != thesis and int(shown.sum()) + masked != thesis:
        raise SystemExit(f"{name}: {int(shown.sum())} cells drawn + {masked} in the terrain mask, thesis {thesis}")
    return shown, masked


def check_inside(fig, artist, W):
    """Stop if a text line is wider than the canvas (it would be clipped)."""
    fig.canvas.draw()
    bb = artist.get_window_extent(fig.canvas.get_renderer())
    if bb.x0 < 0 or bb.x1 > W:
        raise SystemExit(f"note is wider than the canvas ({bb.x0:.0f}-{bb.x1:.0f} px of {W})")


def main():
    frozen, b = rd("2025/Safaga_Urban_2025_Observed.tif")
    aoi = frozen != 255
    ext = (b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3)
    tm, _ = rd("Revision_TerrainRule/Safaga_TerrainMask.tif")
    terrain = (tm > 0) & (tm != 255)
    U25 = rd("Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_2025_final_edge.tif")[0] == 1
    u25_terrain = (frozen == 1) & ~terrain                     # urban 2025 of the Step 38 chain (start of 2035)
    zone = constraint_zone(aoi)                                # same constraint layer as Figure 5-8
    rows = []
    new35, new45 = {}, {}
    n_masked = 0
    for name in ("BAU", "Compact", "Planned"):
        m35 = (rd(f"Revision_TerrainRule/Safaga_Urban_2035_{name}_terrain.tif")[0] == 1) & aoi
        m45 = (rd(f"2045/Safaga_Urban_2045_{name}.tif")[0] == 1) & aoi
        new35[name], k35 = visible(m35 & ~u25_terrain, terrain, DEMAND_STEP, f"{name} 2025-2035")
        new45[name], k45 = visible(m45 & ~m35, terrain, DEMAND_STEP, f"{name} 2035-2045")
        n_masked += k35 + k45
        rows.append([name, DEMAND_STEP, k35, int(new35[name].sum()), DEMAND_STEP, k45, int(new45[name].sum())])
        print(f"{name}: 2025-2035 drawn {new35[name].sum():,} (terrain mask {k35}); 2035-2045 drawn {new45[name].sum():,} "
              f"(terrain mask {k45}); thesis {DEMAND_STEP:,} each")
    with open(OUT / "56_fig_5_9_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["scenario", "new_2025_2035_px_thesis", "new_2025_2035_px_in_terrain_mask", "new_2025_2035_px_drawn",
                    "new_2035_2045_px_thesis", "new_2035_2045_px_in_terrain_mask", "new_2035_2045_px_drawn"])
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
        ax.imshow(ov([(U25, URBAN_LIGHT, 1.0), (new35[name], NEW, 1.0), (new45[name], NEW45, 1.0)]), extent=ext,
                  interpolation="nearest")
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
                        Patch(color=NEW45, label="New urban 2035–2045"),
                        Patch(facecolor=CON_FILL, edgecolor=CON_EDGE, label="Wadi/flood zone + 200 m coastal setback")],
               loc="center", bbox_to_anchor=(0.5, 1 - 1212 / H), ncol=2, frameon=False, fontsize=7,
               handlelength=2.0, handleheight=0.9, columnspacing=1.8, labelspacing=0.25)
    # four legend entries need two rows and the note two lines (one line at 6.0 pt is wider than the 1635 px canvas)
    line2 = ("A few simulated cells on terrain-mask land are not drawn. " if n_masked else "") + "UTM 36N (km)."
    note = fig.text(0.5, 1 - 1280 / H, f"Same model and demand ({DEMAND_STEP:,} cells per 10-year step) in all scenarios; "
                    f"2035–2045 is a sequential, indicative step.\n{line2}", ha="center", va="center", fontsize=6.0,
                    color=NOTE, linespacing=1.3)
    check_inside(fig, note, W)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=DPI, facecolor="white")


main()
