"""
Step 40 - Desert-road rule (review stage): urban pixels on desert roads outside the built-up mass.

Safaga Urban Growth Modeling (MSc thesis).

  Why (author, 2026-10-19): desert roads outside the built-up mass are classified urban in the 2003, 2014 and 2025
  maps (blue lines in the figures), inflating urban area and growth. Under the 30 m majority rule narrow roads
  crossing the desert are non-urban (CLAUDE.md).
  Rule (author, 2026-10-19; POST-HOC, on top of the terrain + ring-road rules of Steps 38-39):
    base U_t   = civilian urban of year t after the terrain + ring-road mask (Revision_RingRoad/*_civilian_ring.tif)
    roads R_t  = the approved road-rule layer of the frozen map (Drivers/Safaga_roads_<t>.tif; the layer behind the
                 distance-to-roads driver), minus the terrain + ring-road mask
    mass_t     = U_t eroded by 2 pixels, then dilated by 5 pixels (3x3 square structuring element, iterated)
    removed_t  = U_t AND (distance to R_t <= 45 m) AND NOT mass_t
  City streets inside the mass are kept. Same rule for the three years. Frozen maps and earlier outputs untouched.
  This stage only writes the removed pixels, counts and a review map; nothing downstream is re-run.

Outputs: Revision_DesertRoads/Safaga_DesertRoadRemoved.tif (bit 1 = 2003, 2 = 2014, 4 = 2025; 255 outside AOI),
         Revision_DesertRoads/40_desert_road_counts.csv, Revision_DesertRoads/40_desert_road_review_2025.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/40_desert_roads_rule.py
"""

import csv
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Revision_DesertRoads"
YEARS = ("2003", "2014", "2025")
ROAD_DIST_M, SHRINK_PX, EXPAND_PX, PIXEL = 45.0, 2, 5, 30
S3 = np.ones((3, 3), bool)


def rd(rel):
    with rasterio.open(ROOT / rel) as src:
        return src.read(1), src.profile


def main():
    OUT.mkdir(exist_ok=True)
    mask_code, prof = rd("Revision_RingRoad/Safaga_TerrainRingMask.tif")
    aoi = mask_code != 255
    M = aoi & (mask_code > 0)
    code = np.zeros(aoi.shape, np.uint8)
    rows, res = [], {}
    for k, t in enumerate(YEARS):
        civ, _ = rd(f"Revision_RingRoad/Safaga_Urban_{t}_civilian_ring.tif")
        U = civ == 1
        R = (rd(f"Drivers/Safaga_roads_{t}.tif")[0] == 1) & aoi & ~M
        mass = binary_dilation(binary_erosion(U, S3, iterations=SHRINK_PX), S3, iterations=EXPAND_PX)
        near = distance_transform_edt(~R) * PIXEL <= ROAD_DIST_M + 1e-9
        rem = U & near & ~mass
        code[rem] |= 1 << k
        res[t] = (U, R, rem)
        rows.append([t, int(U.sum()), int(R.sum()), int((U & R).sum()), int(rem.sum()), int((rem & R).sum()),
                     int((rem & ~R).sum()), round(rem.sum() * 900 / 1e6, 4), round(100 * rem.sum() / U.sum(), 1),
                     int((U & ~rem).sum()), round((U & ~rem).sum() * 900 / 1e6, 4)])
        print(f"{t}: civilian urban {U.sum():,} px | roads {R.sum():,} px | removed {rem.sum():,} px "
              f"({rem.sum() * 900 / 1e6:.2f} km2, {100 * rem.sum() / U.sum():.1f}%; on road pixels {int((rem & R).sum())}, "
              f"within 45 m {int((rem & ~R).sum())}) -> {(U & ~rem).sum() * 900 / 1e6:.2f} km2")
    code[~aoi] = 255
    p = prof.copy()
    p.update(dtype="uint8", nodata=255, compress="deflate")
    with rasterio.open(OUT / "Safaga_DesertRoadRemoved.tif", "w", **p) as dst:
        dst.write(code, 1)
        dst.update_tags(NOTE="desert-road rule removed pixels: bit 1 = 2003, 2 = 2014, 4 = 2025 (Step 40)")
    with open(OUT / "40_desert_road_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["year", "civilian_urban_px_terrain_ring", "road_layer_px", "urban_on_road_px", "removed_px",
                    "removed_on_road_px", "removed_within_45m_px", "removed_km2", "removed_pct", "urban_after_px",
                    "urban_after_km2"])
        w.writerows(rows)

    # review map over the 2025 composite
    with rasterio.open(ROOT / "2025/Safaga_feat2025.tif") as src:
        f3 = src.read([3, 2, 1]).astype("float64")
        b = src.bounds
    rgb = np.dstack([np.clip((x - np.percentile(x[aoi], 2)) / (np.percentile(x[aoi], 98) - np.percentile(x[aoi], 2)), 0, 1)
                     for x in f3] + [aoi.astype(float)])
    ext = (b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3)
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(1, 4, figsize=(20, 9.5), dpi=140, facecolor="#fcfcfb",
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    panels = [(t, ext) for t in YEARS] + [("2025", (590.3, 594.6, 2961.5, 2969.9))]
    for ax, (t, (x0, x1, y0, y1)) in zip(axes, panels):
        U, R, rem = res[t]
        ov = np.zeros(aoi.shape + (4,))
        ov[U & ~rem] = matplotlib.colors.to_rgba("#2a78d6", 0.75)
        ov[R & ~U] = matplotlib.colors.to_rgba("#52514e", 0.9)
        ov[rem] = matplotlib.colors.to_rgba("#e34948", 1.0)
        ax.imshow(rgb, extent=ext, interpolation="nearest")
        ax.imshow(ov, extent=ext, interpolation="nearest")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.tick_params(labelsize=7, colors="#898781")
        zoom = (x1 - x0) < 6
        ax.set_title(f"{t}{' - north zoom' if zoom else ''}: removed {int(rem.sum()):,} px ({rem.sum() * 900 / 1e6:.2f} km2)",
                     loc="left", fontsize=9, fontweight="bold", color="#0b0b0b")
    fig.legend(handles=[Patch(color="#2a78d6", alpha=0.75, label="urban kept (civilian, after terrain + ring-road rules)"),
                        Patch(color="#e34948", label="removed: within 45 m of a road-rule pixel and outside the built-up mass"),
                        Patch(color="#52514e", alpha=0.9, label="road-rule pixel not urban after the masks (rarely visible)")],
               loc="lower left", bbox_to_anchor=(0.01, -0.01), frameon=False, ncol=3)
    fig.suptitle("Safaga desert-road rule - REVIEW (not applied downstream). Background: 2025 Landsat composite. "
                 "Mass = urban shrunk 2 px then expanded 5 px", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(OUT / "40_desert_road_review_2025.png", facecolor="#fcfcfb", bbox_inches="tight")
    print("saved: Revision_DesertRoads/ (removed raster, counts, review map)")


if __name__ == "__main__":
    main()
