"""
Step 42 (ArcGIS Pro version) - make the 2003 / 2014 / 2025 urban layers consistent with each other.

Run INSIDE ArcGIS Pro (Python window: paste the whole file) or with
  "C:/Program Files/ArcGIS/Pro/bin/Python/Scripts/propy.bat" scripts/42_arcgis_pro_consistency.py
Input : the cleaned display layers of Step 41 (Fig04_Urban_<year>_cleaned_v2.tif).
Output: Revision_Cleanup/ArcGIS_Layers/Fig04_Urban_<year>_consistent.tif (same blue, 255 = NoData), added to the open map,
        plus Revision_Cleanup/42_consistency_counts.csv. Nothing is overwritten. Display / review layers only: the frozen maps
        and the model chain are untouched (POST-HOC, author 2026-10-19).

Steps (same rules for the three years):
  A. desert roads : remove the pixels flagged by the Step 40b desert-road rule (Revision_DesertRoads/Safaga_DesertRoadRemoved_V5.tif,
                    bit 1 = 2003, 2 = 2014, 4 = 2025): narrow roads crossing the desert are non-urban (30 m majority rule).
  B. temporal consistency : built-up land does not revert to desert and re-appear, so each pixel's sequence (2003, 2014, 2025) must be
                    monotone (000, 001, 011, 111). A non-monotone sequence is replaced by the nearest monotone one (1 change):
                      100 (2003 only)  -> 000   remove from 2003   (commission of one classification)
                      010 (2014 only)  -> 000   remove from 2014   (tie with 011; the conservative choice is taken)
                      101 (gap 2014)   -> 111   add to 2014        (omission)
                      110 (gap 2025)   -> 111   add to 2025        (omission, as the persistence rule of the growth model)
                    Additions never put back a pixel flagged in step A in any year.
  Switches below turn each part off. Counts of every change are printed and saved.
"""

import csv
import os

import arcpy
import numpy as np

# ----------------------------------------------------------------------------- SETTINGS
ROOT = r"D:\Research\Safaga_Urban_Modeling"
LAY = os.path.join(ROOT, "Revision_Cleanup", "ArcGIS_Layers")
IN_SUFFIX = "_cleaned_v2"
OUT_SUFFIX = "_consistent"            # change it (e.g. _consistent_v2) each time you rerun with other settings
YEARS = ("2003", "2014", "2025")
DROP_DESERT_ROADS = True              # step A
REMOVE_ONE_YEAR_ONLY = True           # step B: 100 -> 000 and 010 -> 000
FILL_GAPS = True                      # step B: 101 -> 111 and 110 -> 111
# -----------------------------------------------------------------------------


def read_layer(path):
    ras = arcpy.Raster(path)
    return ras, arcpy.RasterToNumPyArray(ras, nodata_to_value=0)


def main():
    try:
        amap = arcpy.mp.ArcGISProject("CURRENT").activeMap
    except Exception:
        amap = None
    arcpy.env.overwriteOutput = True
    ras0 = None
    U = {}
    for t in YEARS:
        ras, a = read_layer(os.path.join(LAY, f"Fig04_Urban_{t}{IN_SUFFIX}.tif"))
        ras0 = ras if ras0 is None else ras0
        U[t] = a == 1
    before = {t: int(U[t].sum()) for t in YEARS}

    road = np.zeros(U["2003"].shape, bool)
    if DROP_DESERT_ROADS:
        code = arcpy.RasterToNumPyArray(arcpy.Raster(os.path.join(ROOT, "Revision_DesertRoads",
                                                                  "Safaga_DesertRoadRemoved_V5.tif")), nodata_to_value=0)
        for k, t in enumerate(YEARS):
            flag = (code & (1 << k)) > 0
            road |= flag
            U[t] = U[t] & ~flag
    n_road = {t: before[t] - int(U[t].sum()) for t in YEARS}

    a, b, c = U["2003"], U["2014"], U["2025"]
    ch = {"100->000 (2003)": a & ~b & ~c, "010->000 (2014)": ~a & b & ~c,
          "101->111 (add 2014)": a & ~b & c & ~road, "110->111 (add 2025)": a & b & ~c & ~road}
    if REMOVE_ONE_YEAR_ONLY:
        U["2003"] = a & ~ch["100->000 (2003)"]
        U["2014"] = b & ~ch["010->000 (2014)"]
    if FILL_GAPS:
        U["2014"] = U["2014"] | ch["101->111 (add 2014)"]
        U["2025"] = c | ch["110->111 (add 2025)"]
    for k, v in ch.items():
        print(f"temporal rule {k}: {int(v.sum()):,} px ({v.sum() * 900 / 1e6:.2f} km2)")

    rows = []
    for t in YEARS:
        out_arr = np.where(U[t], 1, 255).astype(np.uint8)
        out_ras = arcpy.NumPyArrayToRaster(out_arr, arcpy.Point(ras0.extent.XMin, ras0.extent.YMin),
                                           ras0.meanCellWidth, ras0.meanCellHeight, 255)
        out_path = os.path.join(LAY, f"Fig04_Urban_{t}{OUT_SUFFIX}.tif")
        out_ras.save(out_path)
        arcpy.management.DefineProjection(out_path, ras0.spatialReference)
        arcpy.management.AddColormap(out_path, os.path.join(LAY, f"Fig04_Urban_{t}{IN_SUFFIX}.tif"))
        n = int(U[t].sum())
        rows.append([t, before[t], n_road[t], n, round(before[t] * 900 / 1e6, 3), round(n * 900 / 1e6, 3)])
        print(f"{t}: {before[t]:,} px -> {n:,} px ({n * 900 / 1e6:.2f} km2); desert roads removed {n_road[t]:,} -> {out_path}")
        if amap is not None:
            amap.addDataFromPath(out_path)
    a, b, c = U["2003"], U["2014"], U["2025"]
    print("monotone check: urban 2003 not urban 2014:", int((a & ~b).sum()), "| urban 2014 not urban 2025:", int((b & ~c).sum()))
    with open(os.path.join(ROOT, "Revision_Cleanup", "42_consistency_counts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["year", "urban_px_in", "desert_road_px_removed", "urban_px_out", "km2_in", "km2_out"])
        w.writerows(rows)


main()
