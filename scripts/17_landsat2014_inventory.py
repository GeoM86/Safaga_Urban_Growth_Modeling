"""
Step 17 - Inventory of the Landsat 8 OLI scenes for 2014 (no composite).

Safaga Urban Growth Modeling (MSc thesis).

Same procedure as Step 2 (2003): the Step 2 functions are reused unchanged; only the sensor and period
constants are set here (CLAUDE.md 2014 plan): LANDSAT/LC08/C02/T1_L2, 2014-06-01 to 2014-11-01 (end
exclusive), scenes intersecting the AOI; clear & valid pixel = data in the six reflective bands used
as features (OLI B2-B7), QA_PIXEL bits 1, 3, 4 not set, QA_RADSAT == 0 (no cirrus masking). The
native grid of every scene of the window is re-checked against the master grid (Step 1 functions).

Outputs:
  Tables/17_landsat2014_inventory.csv, Tables/17_landsat2014_inventory_dates.csv,
  Tables/17_landsat2014_inventory_summary.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/17_landsat2014_inventory.py [--overwrite]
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


inv = load("inv2003", ROOT / "scripts" / "02_landsat2003_inventory.py")
grid1 = load("grid2003", ROOT / "scripts" / "01_setup_grid.py")

# ----------------------------------------------------------------------------- 2014 constants
inv.COLLECTION = "LANDSAT/LC08/C02/T1_L2"
inv.START, inv.END = "2014-06-01", "2014-11-01"           # end exclusive (CLAUDE.md)
inv.SR_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]   # OLI = TM 1, 2, 3, 4, 5, 7
# OLI QA_RADSAT: bits 0-6 = bands 1-7, bit 8 = band 9, bit 11 = terrain occlusion; features = B2-B7.
inv.RADSAT_REFLECTIVE = 0b1111110
inv.RADSAT_BITS = {0: "B1", 1: "B2", 2: "B3", 3: "B4", 4: "B5", 5: "B6", 6: "B7", 8: "B9",
                   11: "terrain_occlusion"}
inv.SCENES_CSV = ROOT / "Tables" / "17_landsat2014_inventory.csv"
inv.DATES_CSV = ROOT / "Tables" / "17_landsat2014_inventory_dates.csv"
inv.SUMMARY_CSV = ROOT / "Tables" / "17_landsat2014_inventory_summary.csv"
OLI_GRID_BANDS = inv.SR_BANDS + ["QA_PIXEL", "QA_RADSAT"]


def native_grid_check(aoi_ee):
    """Every scene of the window natively on the master grid (EPSG:32636, 30 m, edges at 15 m)."""
    print("\n[0/5] Native grid of the 2014 scenes (master-grid lattice)")
    fc = (ee.ImageCollection(inv.COLLECTION).filterBounds(aoi_ee).filterDate(inv.START, inv.END)
          .map(grid1.scene_grids(OLI_GRID_BANDS)))
    grids = fc.aggregate_array("grids").getInfo()
    crs_set, pixel_set, offsets = set(), set(), set()
    for scene in grids:
        for crs, wkt in scene:
            xs, xsh, x0, ysh, ys, y0 = grid1.parse_affine(wkt)
            crs_set.add(crs)
            pixel_set.add((xs, xsh, ysh, ys))
            offsets.add((round(x0 % 30, 6), round(y0 % 30, 6)))
    ok = (len(grids) > 0 and crs_set == {"EPSG:32636"} and pixel_set == {(30, 0, 0, -30)}
          and offsets == {(15, 15)})
    print(f"  {'PASS' if ok else 'FAIL'}  {len(grids)} scenes x {len(OLI_GRID_BANDS)} bands: crs {sorted(crs_set)}, "
          f"30 m, edge offsets {sorted(offsets)}")
    if not ok:
        inv.stop("Some 2014 scenes are not natively on the master grid.")
    return [("native_grid_check", "PASS", f"{len(grids)} scenes x {len(OLI_GRID_BANDS)} bands")]


def calendar_summary(scenes, dates):
    print("\n[4/5] Scenes and acquisition dates per month (window June-October 2014)")
    scenes_m, dates_m = Counter(r[2] for r in scenes), Counter(r[1] for r in dates)
    months = range(6, 11)
    print("  month   " + " ".join(f"{calendar.month_abbr[m]:>4}" for m in months))
    print("  scenes  " + " ".join(f"{scenes_m[m]:>4}" for m in months))
    print("  dates   " + " ".join(f"{dates_m[m]:>4}" for m in months))
    rows = []
    for m in months:
        rows += [(f"scenes_{calendar.month_abbr[m]}", scenes_m[m], "scenes"),
                 (f"dates_{calendar.month_abbr[m]}", dates_m[m], "dates")]
    return rows


def main():
    parser = argparse.ArgumentParser(description="Step 17: Landsat 8 OLI 2014 inventory.")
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

    grid_rows = native_grid_check(aoi_ee)
    n_aoi, region_ee = inv.check_aoi_pixels(aoi, grid)
    col = ee.ImageCollection(inv.COLLECTION).filterBounds(aoi_ee).filterDate(inv.START, inv.END)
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
    print("\nSTEP 17 COMPLETE (inventory only, no composite).")


if __name__ == "__main__":
    main()
