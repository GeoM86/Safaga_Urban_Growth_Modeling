"""
Step 29a - Inventory of the Landsat 8 OLI and Landsat 9 OLI-2 scenes for 2025 (no composite).

Safaga Urban Growth Modeling (MSc thesis).

Same procedure as Steps 2 and 17: the Step 2 functions are reused unchanged through the Step 17 module (OLI
band set and QA_RADSAT bits); only the period and the collections differ (CLAUDE.md 2025 plan):
LANDSAT/LC08/C02/T1_L2 + LANDSAT/LC09/C02/T1_L2 (OLI-2: same bands and QA layout), 2025-06-01 to 2025-11-01
(end exclusive), scenes intersecting the AOI; clear & valid pixel = data in OLI B2-B7, QA_PIXEL bits 1, 3, 4
not set, QA_RADSAT == 0 (no cirrus masking). The collection is built from the scene IDs of both collections,
so every scene keeps its own name. The native grid of every scene is re-checked against the master grid.

Outputs:
  Tables/29a_landsat2025_inventory.csv, Tables/29a_landsat2025_inventory_dates.csv,
  Tables/29a_landsat2025_inventory_summary.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/29a_landsat2025_inventory.py [--overwrite]
"""

import argparse
import calendar
import importlib.util
import json
from collections import Counter
from pathlib import Path

import ee
import geopandas as gpd
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s17 = load("inv2014", ROOT / "scripts" / "17_landsat2014_inventory.py")
inv, grid1 = s17.inv, s17.grid1

# ----------------------------------------------------------------------------- 2025 constants
COLLECTIONS = ("LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2")
inv.COLLECTION = " + ".join(COLLECTIONS)                  # printed only; the scenes come from oli_collection()
inv.START, inv.END = "2025-06-01", "2025-11-01"           # end exclusive (CLAUDE.md)
inv.SCENES_CSV = ROOT / "Tables" / "29a_landsat2025_inventory.csv"
inv.DATES_CSV = ROOT / "Tables" / "29a_landsat2025_inventory_dates.csv"
inv.SUMMARY_CSV = ROOT / "Tables" / "29a_landsat2025_inventory_summary.csv"


def oli_collection(aoi_ee):
    """Landsat 8 + 9 scenes of the window. Built from the scene IDs (not merge(), which prefixes system:index
    with 1_ / 2_), so every scene keeps its own name as system:index."""
    ids = []
    for c in COLLECTIONS:
        ids += (ee.ImageCollection(c).filterBounds(aoi_ee).filterDate(inv.START, inv.END)
                .aggregate_array("system:id").getInfo())
    return ee.ImageCollection([ee.Image(i) for i in ids])


def native_grid_check(col):
    """Every scene of the window natively on the master grid (EPSG:32636, 30 m, edges at 15 m)."""
    print("\n[0/5] Native grid of the 2025 scenes (master-grid lattice)")
    grids = col.map(grid1.scene_grids(s17.OLI_GRID_BANDS)).aggregate_array("grids").getInfo()
    crs_set, pixel_set, offsets = set(), set(), set()
    for scene in grids:
        for crs, wkt in scene:
            xs, xsh, x0, ysh, ys, y0 = grid1.parse_affine(wkt)
            crs_set.add(crs)
            pixel_set.add((xs, xsh, ysh, ys))
            offsets.add((round(x0 % 30, 6), round(y0 % 30, 6)))
    ok = (len(grids) > 0 and crs_set == {"EPSG:32636"} and pixel_set == {(30, 0, 0, -30)}
          and offsets == {(15, 15)})
    print(f"  {'PASS' if ok else 'FAIL'}  {len(grids)} scenes x {len(s17.OLI_GRID_BANDS)} bands: crs {sorted(crs_set)}, "
          f"30 m, edge offsets {sorted(offsets)}")
    if not ok:
        inv.stop("Some 2025 scenes are not natively on the master grid.")
    return [("native_grid_check", "PASS", f"{len(grids)} scenes x {len(s17.OLI_GRID_BANDS)} bands")]


def calendar_summary(scenes, dates):
    print("\n[4/5] Scenes and acquisition dates per month and sensor (window June-October 2025)")
    scenes_m, dates_m = Counter(r[2] for r in scenes), Counter(r[1] for r in dates)
    months = range(6, 11)
    print("  month   " + " ".join(f"{calendar.month_abbr[m]:>4}" for m in months))
    print("  scenes  " + " ".join(f"{scenes_m[m]:>4}" for m in months))
    print("  dates   " + " ".join(f"{dates_m[m]:>4}" for m in months))
    sensors = Counter(r[0][:4] for r in scenes)
    print("  scenes per sensor: " + " | ".join(f"{k}: {v}" for k, v in sorted(sensors.items())))
    rows = []
    for m in months:
        rows += [(f"scenes_{calendar.month_abbr[m]}", scenes_m[m], "scenes"),
                 (f"dates_{calendar.month_abbr[m]}", dates_m[m], "dates")]
    rows += [(f"scenes_{k}", v, "scenes") for k, v in sorted(sensors.items())]
    return rows


def main():
    parser = argparse.ArgumentParser(description="Step 29a: Landsat 8/9 OLI 2025 inventory.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(inv.GRID_JSON.read_text(encoding="utf-8"))
    aoi = gpd.read_file(inv.AOI_GPKG).geometry.iloc[0]
    try:
        ee.Initialize(project=inv.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        inv.stop(f"Earth Engine initialization failed: {exc}")
    aoi_ee = ee.Geometry(json.loads(json.dumps(mapping(aoi))), grid["crs"], False)

    col = oli_collection(aoi_ee)
    grid_rows = native_grid_check(col)
    n_aoi, region_ee = inv.check_aoi_pixels(aoi, grid)
    layers = col.map(inv.qa_layers)
    per_date = ee.ImageCollection.fromImages(
        col.aggregate_array("DATE_ACQUIRED").distinct().sort().map(
            lambda d: layers.filter(ee.Filter.eq("DATE_ACQUIRED", d)).max().set("date", d)))
    scenes, radsat_values = inv.scene_rows(col, region_ee, grid, n_aoi, args.overwrite)
    dates = inv.date_rows(per_date, region_ee, grid, n_aoi, scenes, args.overwrite)
    summary = [("collection", inv.COLLECTION, ""),
               ("date_window", f"{inv.START} to {inv.END} (end exclusive)", ""),
               ("aoi_pixels", n_aoi, "pixels (centre inside AOI)"),
               ("n_scenes", len(scenes), "scenes"), ("n_dates", len(dates), "dates")] + grid_rows
    summary += calendar_summary(scenes, dates)
    summary += inv.clear_observation_summary(layers, per_date, region_ee, grid, n_aoi)
    summary += [(f"radsat_value_{v}_{inv.radsat_bands(v)}", n, "pixel-scenes") for v, n in sorted(radsat_values.items())]
    print("\nSaving summary")
    inv.write_text_guarded(inv.SUMMARY_CSV, inv.csv_text(["metric", "value", "unit"], summary), args.overwrite)
    print("\nSTEP 29a COMPLETE (inventory only, no composite).")


if __name__ == "__main__":
    main()
