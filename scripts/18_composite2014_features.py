"""
Step 18 - Landsat 8 OLI 2014 median composite and the 12-band feature stack feat2014.
No training samples and no classification.

Safaga Urban Growth Modeling (MSc thesis).

Same procedure as Step 3 (2003); the Step 3 functions are reused, only the sensor and period differ
(CLAUDE.md 2014 plan): LANDSAT/LC08/C02/T1_L2, 2014-06-01 to 2014-11-01; OLI B2-B7 renamed to the TM
feature names (B2->SR_B1, B3->SR_B2, B4->SR_B3, B5->SR_B4, B6->SR_B5, B7->SR_B7) so that the features
and the index formulas are identical; QA_PIXEL bits 1, 3, 4 and QA_RADSAT != 0 masked (no cirrus mask);
scaling DN * 0.0000275 - 0.2; one observation per date (same-date scenes mosaicked, larger AOI coverage
on top); per-pixel median; SRTM slope and elevation as in 2003; no cross-sensor coefficients.

Outputs:
  2014/Safaga_feat2014.tif       12 bands (same names as feat2003), float32, NoData -9999 outside the AOI
  2014/Safaga_clearobs2014.tif   clear observations per pixel, uint8, NoData 255 outside the AOI
  Tables/18_composite2014_scenes.csv, Tables/18_feat2014_stats.csv
  2014/quicklooks/2014_*.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/18_composite2014_features.py [--overwrite]
"""

import argparse
import importlib.util
import json
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import Patch
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c3 = load("comp2003", ROOT / "scripts" / "03_composite2003_features.py")

# ----------------------------------------------------------------------------- 2014 constants
YEAR = "2014"
c3.COLLECTION = "LANDSAT/LC08/C02/T1_L2"
c3.START, c3.END = "2014-06-01", "2014-11-01"            # end exclusive (CLAUDE.md)
OLI_SR = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
TM_NAMES = c3.SR_BANDS                                    # SR_B1, SR_B2, SR_B3, SR_B4, SR_B5, SR_B7
c3.FEAT_TIF = ROOT / YEAR / "Safaga_feat2014.tif"
c3.CLEAR_TIF = ROOT / YEAR / "Safaga_clearobs2014.tif"
c3.QL_DIR = ROOT / YEAR / "quicklooks"
c3.SCENES_CSV = ROOT / "Tables" / "18_composite2014_scenes.csv"
c3.STATS_CSV = ROOT / "Tables" / "18_feat2014_stats.csv"


def prepare_oli(img):
    """Scaled OLI surface reflectance renamed to the TM feature names; same mask as 2003."""
    qa = img.select("QA_PIXEL")
    sr = img.select(OLI_SR, TM_NAMES).multiply(c3.SR_SCALE).add(c3.SR_OFFSET)
    valid = (sr.mask().reduce(ee.Reducer.min()).gt(0)
             .And(qa.bitwiseAnd(c3.QA_FILL).eq(0))
             .And(qa.bitwiseAnd(c3.QA_MASK).eq(0))
             .And(img.select("QA_RADSAT").eq(0)))
    return sr.updateMask(valid)


c3.prepare = prepare_oli          # used by c3.build_stack for every scene


def scenes_by_date(aoi_ee, region_ee, grid, n_aoi, overwrite):
    """Step 3 logic with the OLI band names for the coverage test."""
    print(f"\n[2/7] Scenes grouped by acquisition date ({c3.COLLECTION}, {c3.START} to {c3.END} exclusive)")

    def coverage(img):
        data = (img.select(OLI_SR).mask().reduce(ee.Reducer.min()).gt(0)
                .And(img.select("QA_PIXEL").bitwiseAnd(c3.QA_FILL).eq(0)).rename("data").unmask(0, False))
        return ee.Feature(None, {"scene_id": img.get("system:index"), "date": img.get("DATE_ACQUIRED"),
                                 "path": img.get("WRS_PATH"), "row": img.get("WRS_ROW"),
                                 "n": c3.reduce_aoi(data, ee.Reducer.sum(), region_ee, grid).get("data")})

    col = ee.ImageCollection(c3.COLLECTION).filterBounds(aoi_ee).filterDate(c3.START, c3.END)
    scenes = [f["properties"] for f in ee.FeatureCollection(col.map(coverage)).getInfo()["features"]]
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
    print(f"  {len(scenes)} scenes -> {len(dates)} acquisition dates (one observation per date)")
    c3.write_bytes_guarded(c3.SCENES_CSV, c3.csv_bytes(
        ["date", "scene_id", "wrs_path", "wrs_row", "aoi_covered_pct", "mosaic_priority"], rows), overwrite)
    return dates


def index_quicklook(band, aoi_mask, grid, aoi, name, meaning):
    lo, hi = np.percentile(band[aoi_mask], c3.STRETCH)
    lim = max(abs(lo), abs(hi))
    fig, ax, extent = c3.new_map(grid, aoi, f"Safaga {YEAR} - {name}",
                                 f"Diverging scale centred on 0, limits +/-{lim:.3f} "
                                 f"(= max |p{c3.STRETCH[0]}|, |p{c3.STRETCH[1]}| inside the AOI)")
    im = ax.imshow(np.ma.masked_where(~aoi_mask, band), extent=extent, interpolation="nearest",
                   cmap=c3.DIVERGING.with_extremes(bad=(0, 0, 0, 0)), norm=Normalize(-lim, lim))
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.035, pad=0.08, extend="both")
    cb.outline.set_edgecolor(c3.AXIS)
    cb.set_label(f"{name}  ({meaning})", color=c3.INK2)
    return c3.png_bytes(fig)


def clear_quicklook(count, aoi_mask, grid, aoi, n_dates):
    low = n_dates - (len(c3.ORDINAL) - 1)
    classes = np.clip(count, low, n_dates) - low
    fig, ax, extent = c3.new_map(grid, aoi, f"Safaga {YEAR} - clear observations per pixel",
                                 f"Landsat 8 OLI, {n_dates} acquisition dates, after QA masking")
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


def quicklooks(feat, count, aoi_mask, grid, aoi, n_dates, overwrite):
    print("\n[7/7] Quicklooks (display only)")
    c3.QL_DIR.mkdir(parents=True, exist_ok=True)
    i = {name: k for k, name in enumerate(c3.FEATURES)}
    outputs = {
        f"{YEAR}_truecolor_B3B2B1.png": c3.rgb_quicklook(
            feat, [i["SR_B3"], i["SR_B2"], i["SR_B1"]], aoi_mask, grid, aoi,
            f"Safaga {YEAR} - true colour (OLI B4-B3-B2 = TM B3-B2-B1), median composite"),
        f"{YEAR}_falsecolor_B7B4B2.png": c3.rgb_quicklook(
            feat, [i["SR_B7"], i["SR_B4"], i["SR_B2"]], aoi_mask, grid, aoi,
            f"Safaga {YEAR} - false colour (OLI B7-B5-B3 = TM B7-B4-B2), median composite"),
        f"{YEAR}_NDBI.png": index_quicklook(feat[i["NDBI"]], aoi_mask, grid, aoi, "NDBI",
                                            "blue: vegetation/water, red: built-up/bare"),
        f"{YEAR}_BSI.png": index_quicklook(feat[i["BSI"]], aoi_mask, grid, aoi, "BSI",
                                           "blue: vegetation/water, red: bare soil"),
        f"{YEAR}_clear_observations.png": clear_quicklook(count, aoi_mask, grid, aoi, n_dates),
    }
    for name, data in outputs.items():
        c3.write_bytes_guarded(c3.QL_DIR / name, data, overwrite)


def main():
    parser = argparse.ArgumentParser(description="Step 18: 2014 composite and feature stack.")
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
    tags = {"SOURCE": f"{c3.COLLECTION}: {', '.join(scene_ids)}; {c3.DEM_ID}",
            "METHOD": "per-pixel median over per-date mosaics of QA-masked, scaled SR (CLAUDE.md); OLI B2-B7 "
                      "renamed to the TM feature names; indices from the composite; slope in native SRTM grid; "
                      "terrain resampled bilinearly",
            "PERIOD": f"{dates[0][0]} to {dates[-1][0]}",
            "SCRIPT": "scripts/18_composite2014_features.py"}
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
    quicklooks(feat, count, aoi_mask, grid, aoi, len(dates), args.overwrite)
    print("\nSTEP 18 COMPLETE (composite + features; no samples, no classification).")


if __name__ == "__main__":
    main()
