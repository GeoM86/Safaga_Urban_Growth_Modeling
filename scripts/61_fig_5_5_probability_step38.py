"""
Step 61 - Figure 5-5 (growth probability 2003-2014 and predicted urban 2025) from the Step 38 (terrain-rule) chain, the thesis
version (CLAUDE.md, THESIS VERSION DECISION 2026-11-15). Copy of the design of scripts/49_fig8_final.py (not modified).

Same canvas (1278 x 1548 px, 300 dpi), panels, colours, colour bar, legend and kite north arrow as Figure 8 "_final". What changes:
  * (a) the RF growth probability 2003-2014 of the Step 38 chain (scripts/59_chain38_cache.py);
  * (b) predicted growth 2014-2025 = the Step 38 RF-CA prediction (5,265 cells; Revision_TerrainRule/Safaga_Predicted_2025_terrain.tif),
    drawn in full on top of urban 2014 (author, 2026-11-15: no display deletions); only cells inside the Step 38 terrain mask
    are not drawn (reported; Figure 8 "_final" has no note line);
  * urban 2003 (a) and urban 2014 (b) = the cleaned layers Fig04_Urban_<year>_final_edge.tif (as in Figure 8 "_final").
  The script stops unless the drawn cells equal the thesis number or differ from it only by terrain-mask cells.
Outputs: Thesis_Figures_Final/Fig_5-5.png, Revision_TerrainRule/figures/61_fig_5_5_counts.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/61_fig_5_5_probability_step38.py
"""
import csv
import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba
from matplotlib.patches import Patch, Polygon, Rectangle

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Revision_TerrainRule" / "figures"
FIG = ROOT / "Thesis_Figures_Final" / "Fig_5-5.png"
DPI, FRAME, NOTE, BG_ALPHA, PROB_ALPHA = 300, "#888888", "#52514e", 0.55, 0.85
AMBER, URBAN_LIGHT, NEW = "#eda100", "#86b6ef", "#eb6834"
PROB_COLS = ["#cde2fb", "#9ec5f4", "#5598e7", "#256abf", "#0d366b"]
THESIS_PRED = 5265                                          # predicted growth 2014-2025 (Step 38 / chapter)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.1, "axes.linewidth": 0.8, "xtick.major.width": 0.8,
                     "ytick.major.width": 0.8, "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def visible(layer, terrain, thesis, name):
    """Cells drawn = the Step 38 layer outside the terrain mask; stop unless their number equals the thesis number or
    differs from it only by terrain-mask cells. Returns the drawn layer and the number of terrain-mask cells."""
    shown, masked = layer & ~terrain, int((layer & terrain).sum())
    if int(shown.sum()) != thesis and int(shown.sum()) + masked != thesis:
        raise SystemExit(f"{name}: {int(shown.sum())} cells drawn + {masked} in the terrain mask, thesis {thesis}")
    return shown, masked


def main():
    C = load("s59", ROOT / "scripts" / "59_chain38_cache.py").load_chain38()
    frozen, b = rd("2025/Safaga_Urban_2025_Observed.tif")
    aoi = frozen != 255
    ext = (b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3)
    tm, _ = rd("Revision_TerrainRule/Safaga_TerrainMask.tif")
    terrain = (tm > 0) & (tm != 255)
    U03 = rd("Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_2003_final_edge.tif")[0] == 1
    U14 = rd("Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_2014_final_edge.tif")[0] == 1
    new, masked = visible(C["new_pred"] & aoi, terrain, THESIS_PRED, "predicted growth 2014-2025")
    print(f"predicted growth 2014-2025: drawn {new.sum():,} (terrain mask {masked}); thesis {THESIS_PRED:,}")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "61_fig_5_5_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["predicted_growth_px_thesis", "predicted_growth_px_in_terrain_mask", "predicted_growth_px_drawn"])
        w.writerow([THESIS_PRED, masked, int(new.sum())])

    bg = truecolor(aoi)
    W, H = 1278, 1548
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    prob = np.ma.masked_where(~aoi, C["prob1"].astype(float))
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
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=DPI, facecolor="white")


main()
