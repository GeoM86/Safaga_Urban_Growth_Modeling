"""
Step 29b - Landsat 8/9 OLI 2025 median composite and the 12-band feature stack feat2025.
No training samples and no classification.

Safaga Urban Growth Modeling (MSc thesis).

Same procedure as Steps 3 and 18; the Step 3 functions and the Step 18 OLI preparation are reused unchanged
(CLAUDE.md 2025 plan): LANDSAT/LC08/C02/T1_L2 + LANDSAT/LC09/C02/T1_L2, 2025-06-01 to 2025-11-01; OLI B2-B7
renamed to the TM feature names; QA_PIXEL bits 1, 3, 4 and QA_RADSAT != 0 masked (no cirrus mask); scaling
DN * 0.0000275 - 0.2; one observation per date (same-date scenes mosaicked, larger AOI coverage on top);
per-pixel median; SRTM slope and elevation as in 2003; no cross-sensor coefficients.
The Step 3 build_stack loads each scene as f"{COLLECTION}/{scene_id}"; with two collections the scene_id keeps
its collection path below "LANDSAT/" (e.g. LC09/C02/T1_L2/LC09_174042_20250604).

Outputs:
  2025/Safaga_feat2025.tif       12 bands (same names as feat2003), float32, NoData -9999 outside the AOI
  2025/Safaga_clearobs2025.tif   clear observations per pixel, uint8, NoData 255 outside the AOI
  Tables/29b_composite2025_scenes.csv, Tables/29b_feat2025_stats.csv
  2025/quicklooks/2025_*.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/29b_composite2025_features.py [--overwrite]
"""

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s18 = load("comp2014", ROOT / "scripts" / "18_composite2014_features.py")   # c3 + the OLI prepare()
c3 = s18.c3

# ----------------------------------------------------------------------------- 2025 constants
YEAR = "2025"
COLLECTIONS = ("LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2")
c3.COLLECTION = "LANDSAT"                                 # scene_id = asset path below LANDSAT/ (see above)
c3.START, c3.END = "2025-06-01", "2025-11-01"            # end exclusive (CLAUDE.md)
c3.FEAT_TIF = ROOT / YEAR / "Safaga_feat2025.tif"
c3.CLEAR_TIF = ROOT / YEAR / "Safaga_clearobs2025.tif"
c3.QL_DIR = ROOT / YEAR / "quicklooks"
c3.SCENES_CSV = ROOT / "Tables" / "29b_composite2025_scenes.csv"
c3.STATS_CSV = ROOT / "Tables" / "29b_feat2025_stats.csv"
s18.YEAR = YEAR                                           # quicklook titles and file names


def scenes_by_date(aoi_ee, region_ee, grid, n_aoi, overwrite):
    """Step 18 logic over both collections; scene_id = asset path below LANDSAT/."""
    print(f"\n[2/7] Scenes grouped by acquisition date ({' + '.join(COLLECTIONS)}, {c3.START} to {c3.END} exclusive)")

    def coverage(img):
        data = (img.select(s18.OLI_SR).mask().reduce(ee.Reducer.min()).gt(0)
                .And(img.select("QA_PIXEL").bitwiseAnd(c3.QA_FILL).eq(0)).rename("data").unmask(0, False))
        return ee.Feature(None, {"scene_id": ee.String(img.get("system:id")).replace("^LANDSAT/", ""),
                                 "date": img.get("DATE_ACQUIRED"), "path": img.get("WRS_PATH"), "row": img.get("WRS_ROW"),
                                 "n": c3.reduce_aoi(data, ee.Reducer.sum(), region_ee, grid).get("data")})

    scenes = []
    for c in COLLECTIONS:
        col = ee.ImageCollection(c).filterBounds(aoi_ee).filterDate(c3.START, c3.END)
        scenes += [f["properties"] for f in ee.FeatureCollection(col.map(coverage)).getInfo()["features"]]
    if not scenes:
        c3.stop("No scenes found.")
    groups, rows, dates = {}, [], []
    for s in scenes:
        groups.setdefault(s["date"], []).append(s)
    for date in sorted(groups):
        ranked = sorted(groups[date], key=lambda s: (-s["n"], s["row"]))   # priority 1 = top
        for priority, s in enumerate(ranked, 1):
            rows.append([date, s["scene_id"], s["path"], s["row"], round(100 * s["n"] / n_aoi, 2), priority])
        dates.append((date, [s["scene_id"] for s in reversed(ranked)]))   # mosaic(): last on top
    per_sensor = Counter(r[1][:4] for r in rows)
    print(f"  {len(scenes)} scenes ({', '.join(f'{k}: {v}' for k, v in sorted(per_sensor.items()))}) -> {len(dates)} "
          "acquisition dates (one observation per date)")
    c3.write_bytes_guarded(c3.SCENES_CSV, c3.csv_bytes(
        ["date", "scene_id", "wrs_path", "wrs_row", "aoi_covered_pct", "mosaic_priority"], rows), overwrite)
    return dates


def clear_quicklook(count, aoi_mask, grid, aoi, n_dates):
    """Step 18 quicklook with the 2025 sensor text."""
    low = n_dates - (len(c3.ORDINAL) - 1)
    classes = np.clip(count, low, n_dates) - low
    fig, ax, extent = c3.new_map(grid, aoi, f"Safaga {YEAR} - clear observations per pixel",
                                 f"Landsat 8/9 OLI, {n_dates} acquisition dates, after QA masking")
    ax.imshow(np.ma.masked_where(~aoi_mask, classes), extent=extent, interpolation="nearest",
              cmap=ListedColormap(c3.ORDINAL).with_extremes(bad=(0, 0, 0, 0)),
              norm=BoundaryNorm(np.arange(-0.5, len(c3.ORDINAL)), len(c3.ORDINAL)))
    values = count[aoi_mask]
    below = bool((values < low).any())
    handles = []
    for k in range(len(c3.ORDINAL)):
        n = int((np.clip(values, low, n_dates) == low + k).sum())
        if n:
            label = f"{'<= ' if k == 0 and below else ''}{low + k} observations"
            handles.append(Patch(facecolor=c3.ORDINAL[k], edgecolor="none",
                                 label=f"{label}: {n:,} px ({100 * n / values.size:.1f}%)"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.06), frameon=False,
              labelcolor=c3.INK2, fontsize=7.5)
    return c3.png_bytes(fig)


s18.clear_quicklook = clear_quicklook                    # used by s18.quicklooks


def main():
    parser = argparse.ArgumentParser(description="Step 29b: 2025 composite and feature stack.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    try:
        ee.Initialize(project=c3.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        c3.stop(f"Earth Engine initialization failed: {exc}")
    aoi_ee = ee.Geometry(json.loads(json.dumps(mapping(aoi))), grid["crs"], False)

    aoi_mask, region_ee = c3.aoi_pixels(aoi, grid)
    n_aoi = int(aoi_mask.sum())
    dates = scenes_by_date(aoi_ee, region_ee, grid, n_aoi, args.overwrite)
    feat_img, clear_img = c3.build_stack(dates, region_ee)

    print("\n[4/7] Export on the master grid (computePixels: crs + crsTransform + dimensions)")
    scene_ids = sorted(i for _, ids in dates for i in ids)
    tags = {"SOURCE": f"{', '.join('LANDSAT/' + i for i in scene_ids)}; {c3.DEM_ID}",
            "METHOD": "per-pixel median over per-date mosaics of QA-masked, scaled SR (CLAUDE.md); OLI / OLI-2 "
                      "B2-B7 renamed to the TM feature names; indices from the composite; slope in native SRTM grid; "
                      "terrain resampled bilinearly",
            "PERIOD": f"{dates[0][0]} to {dates[-1][0]}",
            "SCRIPT": "scripts/29b_composite2025_features.py"}
    c3.write_raster_guarded(c3.FEAT_TIF, c3.fetch_on_grid(feat_img, grid), c3.FEATURES, "float32",
                            c3.FEAT_NODATA, grid, tags, args.overwrite)
    c3.write_raster_guarded(c3.CLEAR_TIF, c3.fetch_on_grid(clear_img, grid), ["clear_obs"], "uint8",
                            c3.CLEAR_NODATA, grid, tags, args.overwrite)

    print("\n[5/7] Automatic grid check (files on disk vs Model/grid_config.json)")
    feat = c3.check_export(c3.FEAT_TIF, c3.FEATURES, "float32", c3.FEAT_NODATA, grid, aoi_mask)
    count = c3.check_export(c3.CLEAR_TIF, ["clear_obs"], "uint8", c3.CLEAR_NODATA, grid, aoi_mask)[0]
    values = count[aoi_mask]
    print(f"  clear observations per AOI pixel: min {values.min()} | mean {values.mean():.2f} | "
          f"max {values.max()} | < 3: {100 * (values < 3).mean():.2f}%")

    c3.qa_table(feat, aoi_mask, args.overwrite)
    s18.quicklooks(feat, count, aoi_mask, grid, aoi, len(dates), args.overwrite)
    print("\nSTEP 29b COMPLETE (composite + features; no samples, no classification).")


if __name__ == "__main__":
    main()
