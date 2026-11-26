"""
Step 57 - Figure 5-8 (2035 scenarios: BAU, Compact, Planned) from the Step 38 (terrain-rule) chain - the thesis version
(CLAUDE.md, THESIS VERSION DECISION 2026-11-15). scripts/51_fig11_final.py (Step 39 chain) is not modified.

Same design as Figure 5-9 (scripts/56_fig_5_9_scenarios_2045.py): canvas 1635 x 1315 px, 300 dpi, background, panels, ticks,
scale bar, north arrow, fonts, colours, constraint layer, two-row legend (the 2035-2045 slot left empty so that the other
entries sit where they sit in Figure 5-9) and a two-line note. Layers per panel, from that panel's scenario:
  * urban 2025 = Fig04_Urban_2025_final_edge.tif (the cleaned layer of Figures 5-8 / 5-9);
  * new urban 2025-2035 = the Step 38 2035 scenario map minus the terrain-rule urban 2025 (the same layer as in Figure 5-9),
    drawn in full on top of urban 2025 (author, 2026-11-15: no display deletions); only cells inside the Step 38 terrain mask
    are not drawn (non-urban in Step 38) - their number is reported and the note says so. The script stops unless the drawn
    cells equal the demand (6,480) or differ from it only by terrain-mask cells.
Constraint layer: bit 4 of Model/Safaga_Constraints_Planned_2035.tif OR dist_coast <= 200 m (Step 38 definitions).
Outputs: Thesis_Figures_Final/Fig_5-8.png, Revision_TerrainRule/figures/57_fig_5_8_counts.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/57_fig_5_8_scenarios_2035_step38.py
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
OUT = ROOT / "Revision_TerrainRule" / "figures"
FIG = ROOT / "Thesis_Figures_Final" / "Fig_5-8.png"
DPI, FRAME, NOTE, BG_ALPHA = 300, "#888888", "#52514e", 0.55
URBAN_LIGHT, NEW, CON_FILL, CON_EDGE = "#86b6ef", "#eb6834", "#afe3d0", "#7bd0b2"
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
    u25_terrain = (frozen == 1) & ~terrain                     # urban 2025 of the Step 38 chain
    zone = constraint_zone(aoi)                                # same constraint layer as Figure 5-9 (chain-independent)
    rows = []
    new35 = {}
    n_masked = 0
    for name in ("BAU", "Compact", "Planned"):
        m35 = (rd(f"Revision_TerrainRule/Safaga_Urban_2035_{name}_terrain.tif")[0] == 1) & aoi
        new35[name], k = visible(m35 & ~u25_terrain, terrain, DEMAND_STEP, f"{name} 2025-2035")
        n_masked += k
        rows.append([name, DEMAND_STEP, k, int(new35[name].sum())])
        print(f"{name}: new urban 2025-2035 drawn {new35[name].sum():,} (terrain mask {k}); thesis {DEMAND_STEP:,}")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "57_fig_5_8_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["scenario", "new_urban_px_thesis", "new_urban_px_in_terrain_mask", "new_urban_px_drawn"])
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
        ax.imshow(ov([(U25, URBAN_LIGHT, 1.0), (new35[name], NEW, 1.0)]), extent=ext, interpolation="nearest")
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
    # empty slot where Figure 5-9 has "New urban 2035-2045": the other three entries keep their Figure 5-9 positions
    fig.legend(handles=[Patch(color=URBAN_LIGHT, label="Urban 2025"), Patch(color=NEW, label="New urban 2025–2035"),
                        Patch(facecolor="none", edgecolor="none", label=" "),
                        Patch(facecolor=CON_FILL, edgecolor=CON_EDGE, label="Wadi/flood zone + 200 m coastal setback")],
               loc="center", bbox_to_anchor=(0.5, 1 - 1212 / H), ncol=2, frameon=False, fontsize=7,
               handlelength=2.0, handleheight=0.9, columnspacing=1.8, labelspacing=0.25)
    line2 = ("A few simulated cells on terrain-mask land are not drawn. " if n_masked else "") + "UTM 36N (km)."
    note = fig.text(0.5, 1 - 1280 / H, f"Same model and demand ({DEMAND_STEP:,} cells) in all scenarios.\n{line2}",
                    ha="center", va="center", fontsize=6.0, color=NOTE, linespacing=1.3)
    check_inside(fig, note, W)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=DPI, facecolor="white")


main()
