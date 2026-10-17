"""
Step 31 - Freeze the Observed 2025 urban map (author's decision (a), 2026-10-14: as it is, no manual edits).

Safaga Urban Growth Modeling (MSc thesis).

  2025/Safaga_Urban_2025_Observed.tif = the Step 30 map with unchanged pixels and a FROZEN status. Known
  partial-commission zone recorded in the tags (west junction area; a joint-assessment stratum). Automatic
  checks: grid, NoData exactly outside the AOI of the frozen 2014 map, values {0, 1}, pixels identical to the
  source; SHA-256 recorded. Areas: Tables/30_urban_area_2003_2014_2025.csv (Step 30).

Outputs:
  2025/Safaga_Urban_2025_Observed.tif, Tables/31_freeze_2025.csv

Run:  C:/Users/DELL/anaconda3/python.exe scripts/31_freeze_2025.py [--overwrite]
"""

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c3 = load("comp2003", ROOT / "scripts" / "03_composite2003_features.py")
SOURCE_TIF = ROOT / "2025" / "Safaga_Urban_2025_provisional.tif"
FINAL_TIF = ROOT / "2025" / "Safaga_Urban_2025_Observed.tif"
MAP_2014 = ROOT / "2014" / "Safaga_Urban_2014_Final.tif"
FREEZE_CSV = ROOT / "Tables" / "31_freeze_2025.csv"
URBAN_NODATA = 255
JUNCTION = (588500.0, 590400.0, 2958800.0, 2960800.0)     # west junction area, pixel centres (x0, x1, y0, y1)


def main():
    parser = argparse.ArgumentParser(description="Step 31: freeze the Observed 2025 map.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    with rasterio.open(MAP_2014) as src:
        aoi_mask = src.read(1) != URBAN_NODATA
    with rasterio.open(SOURCE_TIF) as src:
        tags = src.tags()
    if tags.get("SCRIPT") != "scripts/30_model_2025.py":
        c3.stop("The source is not the Step 30 map.")
    with contextlib.redirect_stdout(io.StringIO()):
        arr = c3.check_export(SOURCE_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)
    tags.update({"STATUS": "FROZEN - Observed 2025 urban map (A3b pipeline); independent accuracy assessment later "
                           "(2003/2014/2025 together), never used to modify it",
                 "SOURCE": "Safaga_Urban_2025_provisional.tif (scripts/30_model_2025.py), pixels unchanged",
                 "KNOWN_LIMITATION": "partial commission in the west junction area (pixel centres x 588.5-590.4 km, "
                                     "y 2958.8-2960.8 km; built only next to the road); phosphate quay stockpiles; "
                                     "desert roads mapped urban",
                 "SCRIPT": "scripts/31_freeze_2025.py"})
    c3.write_raster_guarded(FINAL_TIF, arr, ["urban"], "uint8", URBAN_NODATA, grid, tags, args.overwrite)
    m25 = c3.check_export(FINAL_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
    ok = np.array_equal(m25, arr[0]) and set(np.unique(m25[aoi_mask]).tolist()) <= {0, 1}
    print(f"    {'PASS' if ok else 'FAIL'}  values {{0, 1}} inside the AOI; pixels identical to the Step 30 map")
    if not ok:
        c3.stop("The frozen 2025 map differs from the source or is not 0/1.")
    sha = hashlib.sha256(FINAL_TIF.read_bytes()).hexdigest()
    n = int((m25 == 1).sum())
    print(f"  urban 2025 {n:,} px = {n * 900 / 1e6:.4f} km2 | SHA-256 {sha}")
    c3.write_bytes_guarded(FREEZE_CSV, c3.csv_bytes(["item", "value"], [
        ["frozen map", c3.rel(FINAL_TIF)], ["source", c3.rel(SOURCE_TIF)], ["urban pixels", n],
        ["urban area (km2, pixel count x 900 m2)", round(n * 900 / 1e6, 4)], ["SHA-256", sha],
        ["known partial-commission zone", "west junction area: pixel centres x 588.5-590.4 km, y 2958.8-2960.8 km"]]),
        args.overwrite)
    print("\nSTEP 31 COMPLETE: Observed 2025 frozen (author's decision (a)).")


if __name__ == "__main__":
    main()
