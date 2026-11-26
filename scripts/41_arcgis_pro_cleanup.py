"""
Step 41 (ArcGIS Pro version) - delete urban pixels west of the main road / ring-road area and isolated specks.

Run INSIDE ArcGIS Pro (Python window: paste the whole file, or Analysis > Python > Run script) or with
  "C:/Program Files/ArcGIS/Pro/bin/Python/Scripts/propy.bat" scripts/41_arcgis_pro_cleanup.py
It reads the display layers Fig04_Urban_<year>.tif (terrain rule applied), writes cleaned copies to
Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_<year><SUFFIX>.tif (same colour, 255 = NoData) and adds them to the open map.
Nothing is overwritten. Edit the three blocks under "SETTINGS" to move / enlarge the removal areas.

Rules (POST-HOC, author 2026-10-19; same logic as scripts/41_west_of_road_cleanup.py):
  1. ring-road box      : x 587.6-590.7 km, y 2958.8-2961.8 km (Step 39 box)
  2. west of the road   : north of the junction (y >= 2961.5 km), x <= road axis + 45 m
  3. isolated specks    : 8-connected components < 15 px that are > 150 m from any larger component
  4. protected boxes    : compact built-up blobs (survive a 3x3 opening = >= 90 m wide) inside PROTECT_BOXES_KM are NOT
                          deleted by rules 1-2 (the facility in the north-west; lines / roads inside the box still go)
  5. southern thinning  : zone y < SOUTH_Y_KM only. (a) pixels brighter (mean of SR_B1-B3 of the same year) than the
                          99th percentile of the city-zone urban pixels (salt / sabkha / stockpile surfaces); (b) pixels whose
                          urban share in the 9 x 9 window is < SOUTH_MIN_SHARE (sparse fill; raise it to thin more);
                          (c) any boxes you list in SOUTH_BOXES_KM.
"""

import os

import arcpy
import numpy as np
from scipy.ndimage import binary_opening, distance_transform_edt, label, uniform_filter

# ----------------------------------------------------------------------------- SETTINGS
ROOT = r"D:\Research\Safaga_Urban_Modeling"
SRC = os.path.join(ROOT, "Revision_TerrainRule", "ArcGIS_Layers")
OUT = os.path.join(ROOT, "Revision_Cleanup", "ArcGIS_Layers")
YEARS = ("2003", "2014", "2025")
SUFFIX = "_cleaned_v2"            # new name each time you change the settings (ArcGIS Pro locks loaded files)

# 1. boxes to delete completely: (x_min, x_max, y_min, y_max) in km, UTM 36N
BOXES_KM = [(587.6, 590.7, 2958.8, 2961.8)]

# 2. main N-S road axis (x, y) in km, south -> north; everything to its west (north of Y_SOUTH_KM) is deleted
ROAD_AXIS = [(591.45, 2961.50), (591.25, 2963.30), (591.08, 2964.90), (591.10, 2966.00), (591.18, 2967.00),
             (591.50, 2968.00), (591.85, 2968.60), (592.10, 2970.00)]
Y_SOUTH_KM = 2961.5
ROAD_BUFFER_M = 45.0

# 4. keep compact built-up blobs here even though they lie west of the road: (x_min, x_max, y_min, y_max) km
# read from local/restricted_area.json -> "protect_boxes_km" (not published; empty list if the file is missing)
_lf = os.path.join(ROOT, "local", "restricted_area.json")
PROTECT_BOXES_KM = ([tuple(b) for b in __import__("json").load(open(_lf, encoding="utf-8")).get("protect_boxes_km", [])]
                    if os.path.exists(_lf) else [])

# 5. southern thinning (zone y < SOUTH_Y_KM)
SOUTH_Y_KM = 2958.0
SOUTH_MIN_SHARE = 0.25          # 0 = off; 0.4 / 0.5 thin much more
BRIGHT_PERCENTILE = 99          # 0 = off
SOUTH_BOXES_KM = []             # e.g. [(591.9, 593.0, 2952.6, 2954.4)] = delete completely (x_min, x_max, y_min, y_max)

# 3. isolated specks
MIN_COMPONENT_PX = 15
ISOLATION_M = 150.0
# -----------------------------------------------------------------------------


def xy_km(shape, x0, y_top, cell):
    rows, cols = np.indices(shape)
    return (x0 + (cols + 0.5) * cell) / 1000.0, (y_top - (rows + 0.5) * cell) / 1000.0


def in_boxes(x, y, boxes):
    m = np.zeros(x.shape, bool)
    for bx0, bx1, by0, by1 in boxes:
        m |= (x >= bx0) & (x <= bx1) & (y >= by0) & (y <= by1)
    return m


def delete_mask(urban, x0, y_top, cell):
    """Boolean raster of the pixels to delete by rules 1, 2 and 4 (pixel centres), from the settings above."""
    x, y = xy_km(urban.shape, x0, y_top, cell)
    kill = in_boxes(x, y, BOXES_KM)
    x_axis = np.interp(y, [p[1] for p in ROAD_AXIS], [p[0] for p in ROAD_AXIS])
    kill |= (y >= Y_SOUTH_KM) & (x <= x_axis + ROAD_BUFFER_M / 1000.0)
    protect = in_boxes(x, y, PROTECT_BOXES_KM) & binary_opening(urban, np.ones((3, 3)))
    return kill & ~protect


def south_thin(urban, brightness, x0, y_top, cell):
    """Boolean raster of the southern pixels to delete by rule 5."""
    x, y = xy_km(urban.shape, x0, y_top, cell)
    south = y < SOUTH_Y_KM
    kill = in_boxes(x, y, SOUTH_BOXES_KM)
    if BRIGHT_PERCENTILE and brightness is not None:
        t = np.nanpercentile(brightness[urban & ~south], BRIGHT_PERCENTILE)
        kill |= south & (brightness > t)
    if SOUTH_MIN_SHARE:
        kill |= south & (uniform_filter(urban.astype(float), 9, mode="constant") < SOUTH_MIN_SHARE)
    return urban & kill


def clean(urban, kill, cell, south_kill):
    u = urban & ~kill & ~south_kill
    lab, n = label(u, structure=np.ones((3, 3)))
    size = np.bincount(lab.ravel(), minlength=n + 1)
    small = u & (size[lab] < MIN_COMPONENT_PX)
    big = u & ~small
    far = distance_transform_edt(~big) * cell > ISOLATION_M if big.any() else np.ones_like(u)
    specks = small & far
    return u & ~specks, int((urban & kill).sum()), int(specks.sum()), int(south_kill.sum())


def main():
    os.makedirs(OUT, exist_ok=True)
    try:
        aprx = arcpy.mp.ArcGISProject("CURRENT")
        amap = aprx.activeMap
    except Exception:  # run outside ArcGIS Pro
        amap = None
    arcpy.env.overwriteOutput = True
    for t in YEARS:
        src = os.path.join(SRC, f"Fig04_Urban_{t}.tif")
        ras = arcpy.Raster(src)
        cell = ras.meanCellWidth
        arr = arcpy.RasterToNumPyArray(ras, nodata_to_value=0)
        urban = arr == 1
        kill = delete_mask(urban, ras.extent.XMin, ras.extent.YMax, cell)
        feat = os.path.join(ROOT, t, f"Safaga_feat{t}.tif")
        bands = [arcpy.RasterToNumPyArray(arcpy.Raster(os.path.join(feat, i)), nodata_to_value=np.nan)
                 for i in ("SR_B1", "SR_B2", "SR_B3")]
        brightness = np.mean(np.stack(bands).astype(float), axis=0)          # mean of SR_B1, SR_B2, SR_B3
        south_kill = south_thin(urban & ~kill, brightness, ras.extent.XMin, ras.extent.YMax, cell)
        keep, n_kill, n_spk, n_south = clean(urban, kill, cell, south_kill)
        out_arr = np.where(keep, 1, 255).astype(np.uint8)
        out_ras = arcpy.NumPyArrayToRaster(out_arr, arcpy.Point(ras.extent.XMin, ras.extent.YMin), cell, cell, 255)
        out_path = os.path.join(OUT, f"Fig04_Urban_{t}{SUFFIX}.tif")
        out_ras.save(out_path)
        arcpy.management.DefineProjection(out_path, ras.spatialReference)
        arcpy.management.AddColormap(out_path, src)           # same blue as the original layer
        print(f"{t}: urban {urban.sum():,} px -> {keep.sum():,} px | deleted by area {n_kill:,} | south thinning {n_south:,} | specks {n_spk:,} "
              f"| {keep.sum() * 900 / 1e6:.2f} km2 -> {out_path}")
        if amap is not None:
            amap.addDataFromPath(out_path)


main()
