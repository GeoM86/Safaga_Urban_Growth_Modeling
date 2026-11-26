"""
Step 60 - Figure 5-4 (urban growth 2003-2014 and 2014-2025) from the Step 38 (terrain-rule) chain, the thesis version
(CLAUDE.md, THESIS VERSION DECISION 2026-11-15). Copy of the design of scripts/48_fig6_final.py (not modified).

Same canvas (1239 x 1450 px, 300 dpi), panel positions, colours, fonts, legend, scale bar and kite north arrow as Figure 6 "_final".
What changes:
  * growth = the Step 38 growth layers (growth 2003-2014 = 5,265 cells; observed growth 2014-2025 in the evaluation domain =
    7,128 cells; scripts/59_chain38_cache.py, checked against Revision_TerrainRule/*_terrain.tif) instead of the difference of
    the cleaned display layers, drawn in full on top of the start-of-period layer (author, 2026-11-15: no display deletions);
    only cells inside the Step 38 terrain mask are not drawn (non-urban in Step 38; reported, and the note says so);
  * start of period = the cleaned layers Fig04_Urban_<year>_final_edge.tif (as in Figure 6 "_final").
  The script stops unless the drawn cells equal the thesis numbers or differ from them only by terrain-mask cells.
Outputs: Thesis_Figures_Final/Fig_5-4.png, Revision_TerrainRule/figures/60_fig_5_4_counts.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/60_fig_5_4_growth_step38.py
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
FIG = ROOT / "Thesis_Figures_Final" / "Fig_5-4.png"
DPI, URBAN_LIGHT, NEW, FRAME, NOTE, BG_ALPHA = 300, "#86b6ef", "#eb6834", "#888888", "#52514e", 0.55
THESIS_GROWTH = {"2003-2014": 5265, "2014-2025": 7128}       # Step 38 / chapter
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
    U = {t: rd(f"Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_{t}_final_edge.tif")[0] == 1 for t in ("2003", "2014")}
    full = {"2003-2014": C["growth1"] & aoi, "2014-2025": C["obs2"] & aoi}
    shown, rows, n_masked = {}, [], 0
    for k, thesis in THESIS_GROWTH.items():
        shown[k], masked = visible(full[k], terrain, thesis, f"growth {k}")
        n_masked += masked
        rows.append([k, thesis, masked, int(shown[k].sum())])
        print(f"{k}: drawn {shown[k].sum():,} (terrain mask {masked}); thesis {thesis:,}")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "60_fig_5_4_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["period", "growth_px_thesis", "growth_px_in_terrain_mask", "growth_px_drawn"])
        w.writerows(rows)

    bg = truecolor(aoi)
    W, H = 1239, 1450
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    panels = (("(a) 2003–2014", U["2003"], shown["2003-2014"]), ("(b) 2014–2025", U["2014"], shown["2014-2025"]))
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
    g1, g2 = THESIS_GROWTH["2003-2014"], THESIS_GROWTH["2014-2025"]
    line2 = ("Cells inside the terrain mask are treated as non-urban. " if n_masked else "") + "UTM 36N (km)."
    note = fig.text(0.5, 1 - 1405 / H, f"Civilian growth {g1:,} cells (2003–2014) and {g2:,} cells (2014–2025).\n{line2}",
                    ha="center", va="center", fontsize=6.0, color=NOTE, linespacing=1.3)
    check_inside(fig, note, W)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=DPI, facecolor="white")


main()
