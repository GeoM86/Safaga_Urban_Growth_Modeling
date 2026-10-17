"""
Step 16 - Freeze the 2003 urban map (model A3b) and its area table.

Safaga Urban Growth Modeling (MSc thesis).

The frozen map is the Step 14 candidate (A3b, CLAUDE.md decision sequence) with unchanged pixels and a
FROZEN status; the independent accuracy assessment comes later (2003/2014/2025 together) and is never
used to modify it. Area: pixel count x 900 m2 (primary, planar EPSG:32636) and ee.Image.pixelArea()
(cross-check); total urban and civilian urban, i.e. excluding the restricted special-use area.
The restricted special-use area mask is INTERNAL ONLY (never displayed, labelled or exported as a
layer). PROVISIONAL mask: an approximate rectangle around the location given by the author; to be
replaced by the author's polygon (only the civilian-urban figures would change, never the map).

Outputs:
  2003/Safaga_Urban_2003_Final.tif         uint8, 1 = urban, 0 = non-urban, 255 = NoData outside the AOI
  Tables/16_urban_area_2003_Final.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/16_freeze_2003.py [--overwrite]
"""

import argparse
import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "Model" / "grid_config.json"
AOI_GPKG = ROOT / "AOI" / "Safaga_AOI_dissolved_32636.gpkg"
SOURCE_TIF = ROOT / "2003" / "Safaga_Urban_2003_A3b_provisional.tif"
FINAL_TIF = ROOT / "2003" / "Safaga_Urban_2003_Final.tif"
AREA_CSV = ROOT / "Tables" / "16_urban_area_2003_Final.csv"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"
PIXEL_AREA = 900.0
URBAN_NODATA = 255


def stop(message):
    sys.exit(f"\n[STOP] {message}")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step3 = load("step3", ROOT / "scripts" / "03_composite2003_features.py")
step4 = load("step4", ROOT / "scripts" / "04_urban_seeds_2003.py")
local_config = load("local_config", ROOT / "scripts" / "local_config.py")   # internal mask, not published


def __getattr__(name):
    # RESTRICTED_BOX (provisional rectangle of the internal mask) is read from local/restricted_area.json only when
    # a script actually uses it, so that importing this module never needs the unpublished file.
    if name == "RESTRICTED_BOX":
        return local_config.restricted_boxes()[0]
    raise AttributeError(name)


def main():
    parser = argparse.ArgumentParser(description="Step 16: freeze the 2003 map.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    aoi = gpd.read_file(AOI_GPKG).geometry.iloc[0]
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        stop(f"Earth Engine initialization failed: {exc}")
    with contextlib.redirect_stdout(io.StringIO()):
        aoi_mask, _ = step3.aoi_pixels(aoi, grid)

    print("[1/3] Source: Step 14 candidate (A3b)")
    with rasterio.open(SOURCE_TIF) as src:
        tags = src.tags()
    if not tags.get("MODEL", "").startswith("A3b"):
        stop(f"{step3.rel(SOURCE_TIF)} is not the A3b candidate (MODEL tag: {tags.get('MODEL')}).")
    arr = step3.check_export(SOURCE_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)

    print("\n[2/3] Frozen map")
    tags.update({"STATUS": "FROZEN - 2003 urban map (model A3b); independent accuracy assessment later "
                           "(2003/2014/2025 together), never used to modify it",
                 "SOURCE": "Safaga_Urban_2003_A3b_provisional.tif (scripts/14_final_2003.py), pixels unchanged",
                 "SCRIPT": "scripts/16_freeze_2003.py"})
    step3.write_raster_guarded(FINAL_TIF, arr, ["urban"], "uint8", URBAN_NODATA, grid, tags, args.overwrite)
    final = step3.check_export(FINAL_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
    vals = sorted(set(np.unique(final[aoi_mask]).tolist()))
    print(f"    {'PASS' if vals in ([0, 1], [0], [1]) else 'FAIL'}  values inside the AOI: {vals}")
    if not set(vals) <= {0, 1} or not np.array_equal(final, arr[0]):
        stop("Final map values differ from the candidate or are not 0/1.")

    print("\n[3/3] Urban area (pixel count x 900 m2 = primary; pixelArea = cross-check)")
    parea = step3.fetch_on_grid(ee.Image.pixelArea().toFloat(), grid)[0]
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    x, y = b["xmin"] + (cc + 0.5) * 30, b["ymax"] - (rr + 0.5) * 30
    rb = local_config.restricted_boxes()[0]                  # internal, provisional (see docstring)
    restricted = (aoi_mask & (x >= rb[0]) & (x <= rb[1]) & (y >= rb[2]) & (y <= rb[3]))
    urban = (final == 1) & aoi_mask
    civil = urban & ~restricted
    rows = []

    def add(item, mask, ref):
        n = int(mask.sum())
        rows.append([item, n, round(n * PIXEL_AREA / 1e6, 4), round(float(parea[mask].sum()) / 1e6, 4),
                     round(100 * n / int(ref.sum()), 3)])

    add("urban (total)", urban, aoi_mask)
    add("urban (civilian, excluding the restricted special-use area)", civil, aoi_mask)
    for z, lo, hi in step4.ZONES:
        zm = aoi_mask & (y >= lo) & (y < hi)
        add(f"urban {z} (total)", urban & zm, zm)
        add(f"urban {z} (civilian)", civil & zm, zm)
    add("AOI", aoi_mask, aoi_mask)
    print(f"  {'item':<62}{'pixels':>8}{'km2':>10}{'pixelArea km2':>15}{'% of ref':>10}")
    for r in rows:
        print(f"  {r[0]:<62}{r[1]:>8,}{r[2]:>10.4f}{r[3]:>15.4f}{r[4]:>10.3f}")
    step3.write_bytes_guarded(AREA_CSV, step3.csv_bytes(
        ["item", "pixels", "count_x900_km2", "pixelArea_km2", "pct_of_AOI_or_zone"], rows), args.overwrite)
    print(f"\nSTEP 16 COMPLETE: {step3.rel(FINAL_TIF)} frozen.")


if __name__ == "__main__":
    main()
