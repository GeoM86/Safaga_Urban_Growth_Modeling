"""
Step 62 - Figure 5-6 (validation map 2025: hits / misses / false alarms) from the Step 38 (terrain-rule) chain, the thesis version
(CLAUDE.md, THESIS VERSION DECISION 2026-11-15). Copy of the design of scripts/50_fig9_final.py (not modified).

Same canvas (1635 x 1538 px, 300 dpi), panels, colours, legend layout and kite north arrow as Figure 9 "_final". What changes:
  * hits / misses / false alarms = the Step 38 validation itself (observed growth 2014-2025 and RF-CA prediction in the Step 38
    evaluation domain; scripts/59_chain38_cache.py), NOT a comparison with cleaned layers; the legend counts are those of the
    full-domain validation table of the chapter (hits 2,255, misses 4,873, false alarms 2,966);
  * drawn in full on top of urban 2014 (author, 2026-11-15: no display deletions); only cells inside the Step 38 terrain mask are
    not drawn (reported, and the note says so); the script stops unless the drawn cells equal the table counts or differ from
    them only by terrain-mask cells;
  * grey background = the cleaned urban 2014 layer (as in Figure 9 "_final").
Outputs: Thesis_Figures_Final/Fig_5-6.png, Revision_TerrainRule/figures/62_fig_5_6_counts.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/62_fig_5_6_validation_step38.py
"""
import csv
import importlib.util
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
FIG = ROOT / "Thesis_Figures_Final" / "Fig_5-6.png"
DPI, FRAME, NOTE, BG_ALPHA = 300, "#888888", "#52514e", 0.55
GREY14, HIT, MISS, FA = "#c9c8c3", "#2a78d6", "#eb6834", "#1baf7a"
THESIS = {"hits": 2255, "misses": 4873, "false_alarms": 2966}      # validation table of the chapter (Step 38, full domain)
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


def check_inside(fig, artist, W):
    """Stop if a text line is wider than the canvas (it would be clipped)."""
    fig.canvas.draw()
    bb = artist.get_window_extent(fig.canvas.get_renderer())
    if bb.x0 < 0 or bb.x1 > W:
        raise SystemExit(f"note is wider than the canvas ({bb.x0:.0f}-{bb.x1:.0f} px of {W})")


def main():
    C = load("s59", ROOT / "scripts" / "59_chain38_cache.py").load_chain38()
    frozen, b = rd("2025/Safaga_Urban_2025_Observed.tif")
    aoi = frozen != 255
    ext = (b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3)
    tm, _ = rd("Revision_TerrainRule/Safaga_TerrainMask.tif")
    terrain = (tm > 0) & (tm != 255)
    U14 = rd("Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_2014_final_edge.tif")[0] == 1
    dom = C["dom2"] & aoi
    obs, sim = C["obs2"] & dom, C["new_pred"] & dom
    full = {"hits": sim & obs, "misses": obs & ~sim, "false_alarms": sim & ~obs}
    shown, n_masked = {}, 0
    OUT.mkdir(exist_ok=True)
    with open(OUT / "62_fig_5_6_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["class", "cells_thesis", "cells_in_terrain_mask", "cells_drawn"])
        for k, thesis in THESIS.items():
            shown[k], masked = visible(full[k], terrain, thesis, k)
            n_masked += masked
            w.writerow([k, thesis, masked, int(shown[k].sum())])
            print(f"{k}: drawn {int(shown[k].sum()):,} (terrain mask {masked}); thesis {thesis:,}")

    bg = truecolor(aoi)
    W, H = 1635, 1538
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)

    def px_ax(x0, x1, y0, y1):
        return fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H])

    lay = np.zeros(aoi.shape + (4,))
    for m, c in ((U14, GREY14), (shown["hits"], HIT), (shown["misses"], MISS), (shown["false_alarms"], FA)):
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
    n = lambda k: f"{THESIS[k]:,}"  # noqa: E731
    fig.legend(handles=[Patch(color=GREY14, label="Urban 2014"), Patch(color=HIT, label=f"Hits ({n('hits')})"),
                        Patch(color=MISS, label=f"Misses ({n('misses')})"),
                        Patch(color=FA, label=f"False alarms ({n('false_alarms')})")],
               loc="center", bbox_to_anchor=(0.5, 1 - 1428 / H), ncol=4, frameon=False, fontsize=7,
               handlelength=2.0, handleheight=0.9, columnspacing=1.8)
    line2 = ("A few simulated cells on terrain-mask land are not drawn. " if n_masked else "") + "UTM 36N (km)."
    note = fig.text(0.5, 1 - 1493 / H, "2025 prediction vs observed 2025 growth (civilian evaluation domain); counts of the "
                    f"full-domain validation.\n{line2}", ha="center", va="center", fontsize=6.0, color=NOTE, linespacing=1.3)
    check_inside(fig, note, W)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=DPI, facecolor="white")


main()
