"""
Step 43 (ArcGIS Pro version) - ALL IN ONE: clean the three urban layers and make them consistent with each other.

Run INSIDE ArcGIS Pro (Python window: paste the whole file; takes about a minute) or with
  "C:/Program Files/ArcGIS/Pro/bin/Python/Scripts/propy.bat" scripts/43_arcgis_pro_all_in_one.py
Input : Revision_TerrainRule/ArcGIS_Layers/Fig04_Urban_<year>.tif (2003, 2014, 2025; terrain rule applied)
Output: Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_<year><SUFFIX>.tif (same blue, 255 = NoData; added to the open map),
        Revision_Cleanup/43_all_in_one_counts.csv, Revision_Cleanup/43_all_in_one_review.png.
Nothing is overwritten. Display / review layers only (POST-HOC, author 2026-10-19): the frozen maps and the model chain
are untouched; use these layers in a calculation only after re-running the chain on them.

Same rules for the three years, in this order (all numbers in the settings below):
  1 ring-road box deleted; 2 everything west of the main road north of the junction deleted (compact blobs inside
  PROTECT_BOXES_KM kept); 3 southern thinning (bright salt / sabkha surfaces, sparse fill, optional boxes);
  4 sparse fill over the whole area (urban share in the 9 x 9 window < GLOBAL_MIN_SHARE); 5 isolated specks;
  6 desert roads (Step 40b layer); 7 temporal consistency of the (2003, 2014, 2025) sequence (monotone, nearest sequence,
  see scripts/42_arcgis_pro_consistency.py for the table). Real growth stays: only the contradictions between the maps go.
"""

import csv
import os

import arcpy
import numpy as np
from scipy.ndimage import binary_opening, distance_transform_edt, label, uniform_filter

# ----------------------------------------------------------------------------- SETTINGS
ROOT = r"D:\Research\Safaga_Urban_Modeling"
SRC = os.path.join(ROOT, "Revision_TerrainRule", "ArcGIS_Layers")
OUT = os.path.join(ROOT, "Revision_Cleanup", "ArcGIS_Layers")
YEARS = ("2003", "2014", "2025")
SUFFIX = "_final"                 # change (e.g. _final_v2) each time you rerun with other settings (ArcGIS Pro locks loaded files)

BOXES_KM = [(587.6, 590.7, 2958.8, 2961.8)]                     # 1. delete completely (x_min, x_max, y_min, y_max) km
ROAD_AXIS = [(591.45, 2961.50), (591.25, 2963.30), (591.08, 2964.90), (591.10, 2966.00), (591.18, 2967.00),
             (591.50, 2968.00), (591.85, 2968.60), (592.10, 2970.00)]   # 2. main N-S road axis (x, y) km, south -> north
Y_SOUTH_KM = 2961.5               # 2. only north of the junction
ROAD_BUFFER_M = 45.0
# read from local/restricted_area.json -> "protect_boxes_km" (not published; empty list if the file is missing)
_lf = os.path.join(ROOT, "local", "restricted_area.json")
PROTECT_BOXES_KM = ([tuple(b) for b in __import__("json").load(open(_lf, encoding="utf-8")).get("protect_boxes_km", [])]
                    if os.path.exists(_lf) else [])

SOUTH_Y_KM = 2958.0               # 3. southern zone
SOUTH_MIN_SHARE = 0.25            # 0 = off; 0.4 / 0.5 thin much more
BRIGHT_PERCENTILE = 99            # 0 = off
SOUTH_BOXES_KM = []               # e.g. [(591.9, 593.0, 2952.6, 2954.4)] = delete completely

GLOBAL_MIN_SHARE = 0.15           # 4. whole area; 0 = off, 0.25 = stronger
MIN_COMPONENT_PX = 15             # 5. specks smaller than this ...
ISOLATION_M = 150.0               #    ... and farther than this from any larger component
DROP_DESERT_ROADS = True          # 6.
REMOVE_ONE_YEAR_ONLY = True       # 7. 100 -> 000 and 010 -> 000
FILL_GAPS = True                  # 7. 101 -> 111 and 110 -> 111
# -----------------------------------------------------------------------------

S3 = np.ones((3, 3))


def xy_km(shape, x0, y_top, cell):
    rows, cols = np.indices(shape)
    return (x0 + (cols + 0.5) * cell) / 1000.0, (y_top - (rows + 0.5) * cell) / 1000.0


def in_boxes(x, y, boxes):
    m = np.zeros(x.shape, bool)
    for bx0, bx1, by0, by1 in boxes:
        m |= (x >= bx0) & (x <= bx1) & (y >= by0) & (y <= by1)
    return m


def clean_year(urban, brightness, x0, y_top, cell):
    """Rules 1-5 for one year. Returns the kept pixels and the counts removed by each rule."""
    x, y = xy_km(urban.shape, x0, y_top, cell)
    south = y < SOUTH_Y_KM
    kill = in_boxes(x, y, BOXES_KM)
    x_axis = np.interp(y, [p[1] for p in ROAD_AXIS], [p[0] for p in ROAD_AXIS])
    kill |= (y >= Y_SOUTH_KM) & (x <= x_axis + ROAD_BUFFER_M / 1000.0)
    kill &= ~(in_boxes(x, y, PROTECT_BOXES_KM) & binary_opening(urban, S3))
    u = urban & ~kill
    n_area = int(urban.sum() - u.sum())

    sk = in_boxes(x, y, SOUTH_BOXES_KM)
    if BRIGHT_PERCENTILE:
        sk |= south & (brightness > np.nanpercentile(brightness[u & ~south], BRIGHT_PERCENTILE))
    if SOUTH_MIN_SHARE:
        sk |= south & (uniform_filter(u.astype(float), 9, mode="constant") < SOUTH_MIN_SHARE)
    sk &= u
    u = u & ~sk

    share = uniform_filter(u.astype(float), 9, mode="constant")
    gl = u & (share < GLOBAL_MIN_SHARE) if GLOBAL_MIN_SHARE else np.zeros_like(u)
    u = u & ~gl

    lab, n = label(u, structure=S3)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    small = u & (size[lab] < MIN_COMPONENT_PX)
    big = u & ~small
    far = distance_transform_edt(~big) * cell > ISOLATION_M if big.any() else np.ones_like(u)
    sp = small & far
    return u & ~sp, [n_area, int(sk.sum()), int(gl.sum()), int(sp.sum())]


def main():
    os.makedirs(OUT, exist_ok=True)
    try:
        amap = arcpy.mp.ArcGISProject("CURRENT").activeMap
    except Exception:
        amap = None
    arcpy.env.overwriteOutput = True
    U, rem, ras0 = {}, {}, None
    for t in YEARS:
        ras = arcpy.Raster(os.path.join(SRC, f"Fig04_Urban_{t}.tif"))
        ras0 = ras if ras0 is None else ras0
        cell = ras.meanCellWidth
        urban = arcpy.RasterToNumPyArray(ras, nodata_to_value=0) == 1
        feat = os.path.join(ROOT, t, f"Safaga_feat{t}.tif")
        bands = [arcpy.RasterToNumPyArray(arcpy.Raster(os.path.join(feat, i)), nodata_to_value=np.nan)
                 for i in ("SR_B1", "SR_B2", "SR_B3")]
        brightness = np.mean(np.stack(bands).astype(float), axis=0)
        U[t], rem[t] = clean_year(urban, brightness, ras.extent.XMin, ras.extent.YMax, cell)
        rem[t] = [int(urban.sum())] + rem[t]

    # 6. desert roads
    road = np.zeros(U["2003"].shape, bool)
    n_road = {t: 0 for t in YEARS}
    if DROP_DESERT_ROADS:
        code = arcpy.RasterToNumPyArray(arcpy.Raster(os.path.join(ROOT, "Revision_DesertRoads",
                                                                  "Safaga_DesertRoadRemoved_V5.tif")), nodata_to_value=0)
        for k, t in enumerate(YEARS):
            flag = (code & (1 << k)) > 0
            road |= flag
            n_road[t] = int((U[t] & flag).sum())
            U[t] = U[t] & ~flag

    # 7. temporal consistency
    a, b, c = U["2003"], U["2014"], U["2025"]
    ch = {"100->000": a & ~b & ~c, "010->000": ~a & b & ~c, "101->111": a & ~b & c & ~road, "110->111": a & b & ~c & ~road}
    if REMOVE_ONE_YEAR_ONLY:
        U["2003"], U["2014"] = a & ~ch["100->000"], b & ~ch["010->000"]
    if FILL_GAPS:
        U["2014"], U["2025"] = U["2014"] | ch["101->111"], c | ch["110->111"]

    rows = []
    for t in YEARS:
        out_path = os.path.join(OUT, f"Fig04_Urban_{t}{SUFFIX}.tif")
        out_ras = arcpy.NumPyArrayToRaster(np.where(U[t], 1, 255).astype(np.uint8),
                                           arcpy.Point(ras0.extent.XMin, ras0.extent.YMin),
                                           ras0.meanCellWidth, ras0.meanCellHeight, 255)
        out_ras.save(out_path)
        arcpy.management.DefineProjection(out_path, ras0.spatialReference)
        arcpy.management.AddColormap(out_path, os.path.join(SRC, f"Fig04_Urban_{t}.tif"))
        n = int(U[t].sum())
        r = rem[t]
        rows.append([t, r[0], r[1], r[2], r[3], r[4], n_road[t], n, round(r[0] * 900 / 1e6, 2), round(n * 900 / 1e6, 2)])
        print(f"{t}: {r[0]:,} px ({r[0] * 900 / 1e6:.2f} km2) -> {n:,} px ({n * 900 / 1e6:.2f} km2) | area-delete {r[1]:,}, south {r[2]:,}, "
              f"sparse {r[3]:,}, specks {r[4]:,}, desert roads {n_road[t]:,} | {out_path}")
        if amap is not None:
            amap.addDataFromPath(out_path)
    for k, v in ch.items():
        print(f"temporal rule {k}: {int(v.sum()):,} px")
    a, b, c = U["2003"], U["2014"], U["2025"]
    print(f"growth 2003-2014 {int((b & ~a).sum()):,} px ({(b & ~a).sum() * 900 / 1e6:.2f} km2), 2014-2025 {int((c & ~b).sum()):,} px "
          f"({(c & ~b).sum() * 900 / 1e6:.2f} km2); urban lost 2003->2014 {int((a & ~b).sum())}, 2014->2025 {int((b & ~c).sum())}")
    with open(os.path.join(ROOT, "Revision_Cleanup", "43_all_in_one_counts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["year", "urban_px_in", "area_delete_px", "south_px", "sparse_px", "specks_px", "desert_road_px",
                    "urban_px_out", "km2_in", "km2_out"])
        w.writerows(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bg = arcpy.RasterToNumPyArray(arcpy.Raster(os.path.join(SRC, "Background_2025_TrueColour.tif")))
        bg = np.moveaxis(bg, 0, -1)
        ext = (ras0.extent.XMin / 1e3, ras0.extent.XMax / 1e3, ras0.extent.YMin / 1e3, ras0.extent.YMax / 1e3)
        fig, axs = plt.subplots(1, 3, figsize=(15, 13))
        for ax, t in zip(axs, YEARS):
            ax.imshow(bg, extent=ext)
            ax.imshow(np.ma.masked_where(~U[t], U[t]), extent=ext, cmap=matplotlib.colors.ListedColormap(["#2a78d6"]),
                      interpolation="nearest")
            ax.set_xlim(587.5, 594.8), ax.set_ylim(2951, 2968.8), ax.set_title(t), ax.tick_params(labelsize=6)
        fig.savefig(os.path.join(ROOT, "Revision_Cleanup", "43_all_in_one_review.png"), dpi=110, bbox_inches="tight")
    except Exception as e:  # the picture is optional
        print("review picture skipped:", e)


main()
