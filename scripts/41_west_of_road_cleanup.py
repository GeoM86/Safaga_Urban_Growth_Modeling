"""
Step 41 - Clean-up rule (review stage): urban pixels west of the main N-S road and isolated small fragments.

Safaga Urban Growth Modeling (MSc thesis). Review stage - nothing downstream is re-run, no original file is touched.

  Why (author, 2026-10-19): the maps still show urban pixels in the open desert west of the main north-south road
  (road lines, fragments) where the imagery and local knowledge show no built-up land, plus isolated specks.
  Rule (author, 2026-10-19; POST-HOC, on top of the terrain + ring-road rules of Steps 38-39; fixed by visual match,
  not tuned on an accuracy metric; same rule for 2003, 2014 and 2025):
    base U_t  = civilian urban of year t after the terrain + ring-road mask (Revision_RingRoad/*_civilian_ring.tif)
    (1) west of the road: U_t pixels with centre y >= Y_SOUTH (the junction, 2961.5 km) and centre x <= x_axis(y) + ROAD_BUFFER_M,
        where x_axis(y) is the polyline ROAD_AXIS (main road, read from the 2025 composite) and ROAD_BUFFER_M = 45 m so
        the road line itself goes too. Everything south of the junction and east of the road is untouched here.
    (2) isolated fragments: after (1), 8-connected components of U_t smaller than MIN_COMPONENT_PX pixels AND farther than
        ISOLATION_M (150 m) from any larger component (specks inside or next to the built-up mass are kept).
  Frozen maps and earlier outputs untouched. The pixel counts removed by each rule are written per year.

Outputs (Revision_Cleanup/): Safaga_Urban_<year>_civilian_clean.tif (0 / 1, 255 outside the AOI),
  Safaga_CleanupRemoved.tif (bit 1 = 2003, 2 = 2014, 4 = 2025 for rule 1; +8 / 16 / 32 for rule 2),
  ArcGIS_Layers/Fig04_Urban_<year>_clean.tif (1 = urban, 255 NoData; same colour table as Fig04) + .vat.dbf-free README note,
  41_cleanup_counts.csv, 41_cleanup_review.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/41_west_of_road_cleanup.py [--min-px 15]
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt, label

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Revision_Cleanup"
YEARS = ("2003", "2014", "2025")
# main N-S road axis, (x, y) in km UTM 36N, ordered south -> north (read from the 2025 true-colour composite)
ROAD_AXIS = [(591.45, 2961.50), (591.25, 2963.30), (591.08, 2964.90), (591.10, 2966.00), (591.18, 2967.00),
             (591.50, 2968.00), (591.85, 2968.60), (592.10, 2970.00)]
Y_SOUTH_KM = 2961.5
ROAD_BUFFER_M = 45.0
MIN_COMPONENT_PX = 15
ISOLATION_M = 150.0
S8 = np.ones((3, 3), bool)


def rd(rel):
    with rasterio.open(ROOT / rel) as src:
        return src.read(1), src.profile


def west_of_road(shape, transform):
    """Boolean raster: pixel centres north of the junction and west of the road axis (plus buffer)."""
    rows, cols = np.indices(shape)
    x = (transform.c + (cols + 0.5) * transform.a) / 1000.0
    y = (transform.f + (rows + 0.5) * transform.e) / 1000.0
    ay = np.array([p[1] for p in ROAD_AXIS])
    ax = np.array([p[0] for p in ROAD_AXIS])
    x_axis = np.interp(y, ay, ax)
    return (y >= Y_SOUTH_KM) & (x <= x_axis + ROAD_BUFFER_M / 1000.0)


def check_grid(path):
    cfg = json.load(open(ROOT / "Model/grid_config.json"))
    with rasterio.open(path) as s:
        ok = (s.crs.to_epsg() == 32636 and s.width == cfg["ncols"] and s.height == cfg["nrows"]
              and tuple(s.transform)[:6] == tuple(cfg["crsTransform"]) and s.res == (30.0, 30.0))
        vals = set(np.unique(s.read(1)).tolist())
    assert ok and vals <= {0, 1, 255}, f"grid / value check FAILED for {path}"


def main(min_px):
    (OUT / "ArcGIS_Layers").mkdir(parents=True, exist_ok=True)
    with rasterio.open(ROOT / "Revision_TerrainRule/ArcGIS_Layers/Fig04_Urban_2025.tif") as s:
        cmap = s.colormap(1)
    code = None
    rows, res = [], {}
    for k, t in enumerate(YEARS):
        civ, prof = rd(f"Revision_RingRoad/Safaga_Urban_{t}_civilian_ring.tif")
        if code is None:
            code = np.zeros(civ.shape, np.uint8)
            W = west_of_road(civ.shape, prof["transform"])
        aoi = civ != 255
        U = civ == 1
        r1 = U & W
        U1 = U & ~r1
        lab, n = label(U1, structure=S8)
        size = np.bincount(lab.ravel(), minlength=n + 1)
        small = U1 & (size[lab] < min_px)
        big = U1 & ~small
        far = distance_transform_edt(~big) * 30 > ISOLATION_M if big.any() else np.ones_like(U1)
        r2 = small & far
        keep = U1 & ~r2
        code[r1] |= 1 << k
        code[r2] |= 1 << (k + 3)
        res[t] = (U, r1, r2, keep)
        rows.append([t, int(U.sum()), int(r1.sum()), int(r2.sum()), int(keep.sum()),
                     round(U.sum() * 900 / 1e6, 3), round(keep.sum() * 900 / 1e6, 3), min_px])
        print(f"{t}: urban {U.sum():,} px ({U.sum() * 900 / 1e6:.2f} km2) | west of road {r1.sum():,} | fragments "
              f"< {min_px} px & isolated {r2.sum():,} | after {keep.sum():,} px "
              f"({keep.sum() * 900 / 1e6:.2f} km2)")
        out = np.where(aoi, keep.astype(np.uint8), 255).astype(np.uint8)
        p = prof.copy()
        p.update(dtype="uint8", nodata=255, compress="deflate", blockysize=None, blockxsize=None, tiled=False)
        p.pop("blockysize", None), p.pop("blockxsize", None)
        f = OUT / f"Safaga_Urban_{t}_civilian_clean.tif"
        with rasterio.open(f, "w", **p) as dst:
            dst.write(out, 1)
            dst.update_tags(NOTE=f"Step 41 clean-up of civilian urban {t} (terrain + ring + west-of-road + fragments < {min_px} px)")
        check_grid(f)
        disp = np.where(keep, 1, 255).astype(np.uint8)
        fd = OUT / "ArcGIS_Layers" / f"Fig04_Urban_{t}_clean.tif"
        with rasterio.open(fd, "w", **p) as dst:
            dst.write(disp, 1)
            dst.write_colormap(1, cmap)
            dst.update_tags(NOTE=f"Step 41 display layer: civilian urban {t} after clean-up. 1 = urban; NoData = other")
    code[~aoi] = 255
    p.update(nodata=255)
    with rasterio.open(OUT / "Safaga_CleanupRemoved.tif", "w", **p) as dst:
        dst.write(code, 1)
        dst.update_tags(NOTE="Step 41 removed: bits 1/2/4 = west of road 2003/2014/2025; 8/16/32 = fragments 2003/2014/2025")
    with open(OUT / "41_cleanup_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["year", "urban_px_before", "removed_west_of_road_px", "removed_fragments_px", "urban_px_after",
                    "urban_km2_before", "urban_km2_after", "min_component_px"])
        w.writerows(rows)

    # review figure: 2025 and 2003, removed pixels in red over the composite
    with rasterio.open(ROOT / "Revision_TerrainRule/ArcGIS_Layers/Background_2025_TrueColour.tif") as s:
        bg, b = np.moveaxis(s.read([1, 2, 3]), 0, -1), s.bounds
    ext = (b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3)
    fig, axes = plt.subplots(1, 3, figsize=(15, 13))
    for ax, t in zip(axes, YEARS):
        U, r1, r2, keep = res[t]
        ax.imshow(np.clip(bg, 0, 255).astype(np.uint8), extent=ext)
        for m, c in ((keep, "#2a78d6"), (r1, "#e8172c"), (r2, "#ffcc00")):
            ax.imshow(np.ma.masked_where(~m, m), extent=ext, cmap=matplotlib.colors.ListedColormap([c]),
                      interpolation="nearest")
        ax.plot([p[0] for p in ROAD_AXIS], [p[1] for p in ROAD_AXIS], "w--", lw=.6)
        ax.set_xlim(587.5, 594.5), ax.set_ylim(2957.5, 2968.8)
        ax.set_title(t)
        ax.tick_params(labelsize=6)
    axes[0].legend(handles=[Patch(color="#2a78d6", label="kept"), Patch(color="#e8172c", label="removed: west of road"),
                            Patch(color="#ffcc00", label=f"removed: isolated fragments < {min_px} px")], loc="lower left", fontsize=7)
    fig.savefig(OUT / "41_cleanup_review.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-px", type=int, default=MIN_COMPONENT_PX)
    main(ap.parse_args().min_px)
