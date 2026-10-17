"""
Step 2 - Inventory of the Landsat 5 TM scenes for 2003 (no composite).

Safaga Urban Growth Modeling (MSc thesis).

Collection LANDSAT/LT05/C02/T1_L2, 2003-01-01 to 2004-01-01 (end exclusive), scenes intersecting the
AOI. Statistics are computed on the master grid (Model/grid_config.json), which coincides with the
native Landsat grid, so no pixel is resampled. AOI pixels = master-grid pixels whose centre lies
inside the dissolved AOI (exact pixel-centre rule, rasterized locally and passed to Earth Engine as a
pixel-aligned polygon, because Earth Engine's own polygon rasterization is approximate).

Clear & valid pixel (CLAUDE.md mask): data in all six reflective bands, QA_PIXEL bits 1 (dilated
cloud), 3 (cloud) and 4 (cloud shadow) not set, and QA_RADSAT == 0.

Outputs:
  Tables/02_landsat2003_inventory.csv          one row per scene
  Tables/02_landsat2003_inventory_dates.csv    one row per acquisition date (rows 041 + 042 merged)
  Tables/02_landsat2003_inventory_summary.csv  months, seasons, clear observations per AOI pixel

Run:  C:/Users/DELL/anaconda3/python.exe scripts/02_landsat2003_inventory.py [--overwrite]
"""

import argparse
import calendar
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path

import ee
import geopandas as gpd
import rasterio.features
import shapely
from rasterio.transform import Affine
from shapely.geometry import mapping, shape

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "Model" / "grid_config.json"
AOI_GPKG = ROOT / "AOI" / "Safaga_AOI_dissolved_32636.gpkg"
SCENES_CSV = ROOT / "Tables" / "02_landsat2003_inventory.csv"
DATES_CSV = ROOT / "Tables" / "02_landsat2003_inventory_dates.csv"
SUMMARY_CSV = ROOT / "Tables" / "02_landsat2003_inventory_summary.csv"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"

COLLECTION = "LANDSAT/LT05/C02/T1_L2"
START, END = "2003-01-01", "2004-01-01"   # end exclusive (CLAUDE.md)
SR_BANDS = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]

# CLAUDE.md mask: QA_PIXEL bit 1 dilated cloud, bit 3 cloud, bit 4 cloud shadow; QA_RADSAT != 0.
# Bit 0 (fill) only marks pixels outside the scene, i.e. it defines where the scene has data.
QA_FILL, QA_DILATED, QA_CLOUD, QA_SHADOW = 1 << 0, 1 << 1, 1 << 3, 1 << 4
# QA_RADSAT bits 0-6 = saturation in TM bands 1-7 (bit 5 = thermal band 6, not a feature),
# bit 9 = dropped pixel. Saturation in the reflective feature bands (1-5, 7) is reported separately
# so that the share removed because of other bits is visible; the mask itself is not changed.
RADSAT_REFLECTIVE = 0b1011111
RADSAT_BITS = {0: "B1", 1: "B2", 2: "B3", 3: "B4", 4: "B5", 5: "B6thermal", 6: "B7", 9: "dropped"}

# Reporting threshold: a per-pixel median can reject one contaminated value (undetected cloud or
# shadow) only with >= 3 observations; with 1-2 it equals that value or the mean of the two.
MIN_CLEAR_OBS = 3

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def stop(message):
    sys.exit(f"\n[STOP] {message}")


def rel(path):
    return path.relative_to(ROOT).as_posix()


def write_text_guarded(path, text, overwrite):
    """Write a text output; an existing, different file is replaced only with --overwrite."""
    action = "saved"
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            print(f"  unchanged (identical file exists): {rel(path)}")
            return
        if not overwrite:
            stop(f"{rel(path)} exists and differs from the new result; NOT overwritten. "
                 "Re-run with --overwrite only if replacing it is intended.")
        action = "replaced (--overwrite)"
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"  {action}: {rel(path)}")


def csv_text(header, rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue()


def radsat_bands(value):
    names = [name for bit, name in RADSAT_BITS.items() if value >> bit & 1]
    unknown = value & ~sum(1 << bit for bit in RADSAT_BITS)
    if unknown:
        names.append(f"other bits {unknown:b}")
    return "+".join(names)


# ----------------------------------------------------------------------------- Earth Engine helpers
def reduce_aoi(image, reducer, region_ee, grid):
    """Unweighted reduction over the AOI pixels of the master grid."""
    return image.reduceRegion(reducer=reducer.unweighted(), geometry=region_ee, crs=grid["crs"],
                              crsTransform=grid["crsTransform"], maxPixels=1e8)


def qa_layers(img):
    """0/1 layers (0 outside the scene): data, clear, and each mask component within the data."""
    qa, radsat = img.select("QA_PIXEL"), img.select("QA_RADSAT")
    data = (img.select(SR_BANDS).mask().reduce(ee.Reducer.min()).gt(0)
            .And(qa.bitwiseAnd(QA_FILL).eq(0)))
    dilated = qa.bitwiseAnd(QA_DILATED).neq(0)
    cloud = qa.bitwiseAnd(QA_CLOUD).neq(0)
    shadow = qa.bitwiseAnd(QA_SHADOW).neq(0)
    saturated = radsat.neq(0)
    clear = data.And(dilated.Or(cloud).Or(shadow).Or(saturated).Not())
    layers = ee.Image.cat([data, clear, data.And(dilated), data.And(cloud), data.And(shadow),
                           data.And(saturated),
                           data.And(radsat.bitwiseAnd(RADSAT_REFLECTIVE).neq(0))])
    # sameFootprint=False: pixels outside the scene become 0 instead of staying masked, so every
    # AOI pixel enters the per-pixel counts.
    return (layers.rename(["data", "clear", "dilated", "cloud", "shadow", "radsat", "radsat_refl"])
            .unmask(0, False)
            .set("DATE_ACQUIRED", img.get("DATE_ACQUIRED")))


# ----------------------------------------------------------------------------- 1. AOI pixels
def check_aoi_pixels(aoi, grid):
    print("[1/5] AOI pixels on the master grid (exact pixel-centre rule)")
    transform = Affine(*grid["crsTransform"])
    mask = rasterio.features.rasterize([(aoi, 1)], out_shape=(grid["nrows"], grid["ncols"]),
                                       transform=transform, fill=0, all_touched=False,
                                       dtype="uint8")
    n_aoi = int(mask.sum())
    # Earth Engine rasterizes polygons approximately (diagnosed: it also selects pixels whose centres
    # lie up to ~2 m outside the AOI). A region whose edges follow pixel edges leaves every pixel
    # centre 15 m from the boundary, so Earth Engine then selects exactly the same pixels.
    region = shapely.union_all([shape(geom) for geom, value in rasterio.features.shapes(
        mask, mask=mask == 1, transform=transform) if value == 1])
    region_ee = ee.Geometry(json.loads(json.dumps(mapping(region))), grid["crs"], False)
    n_ee = int(reduce_aoi(ee.Image.constant(1), ee.Reducer.count(), region_ee, grid)
               .getInfo()["constant"])
    checks = [
        (abs(region.area - n_aoi * 900) < 1e-3,
         f"pixel-aligned region ({region.geom_type}, {shapely.get_num_coordinates(region):,} "
         f"vertices) = {n_aoi:,} whole pixels"),
        (n_ee == n_aoi, f"Earth Engine selects {n_ee:,} pixels = local exact centre rule {n_aoi:,}"),
    ]
    for ok, text in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    print(f"  AOI raster area: {n_aoi * 900 / 1e6:.4f} km2 vs polygon {aoi.area / 1e6:.4f} km2 "
          f"({(n_aoi * 900 - aoi.area) / aoi.area * 100:+.3f}%)")
    if not all(ok for ok, _ in checks):
        stop("AOI pixel sets differ between Earth Engine and the local rasterization.")
    return n_aoi, region_ee


# ----------------------------------------------------------------------------- 2. scenes
def scene_rows(col, region_ee, grid, n_aoi, overwrite):
    print(f"\n[2/5] Scenes: {COLLECTION}, {START} to {END} (exclusive), intersecting the AOI")

    def per_scene(img):
        layers = qa_layers(img)
        radsat = img.select("QA_RADSAT")
        hist = ee.Dictionary(reduce_aoi(radsat.updateMask(radsat.neq(0).And(layers.select("data"))),
                                        ee.Reducer.frequencyHistogram(), region_ee, grid)
                             ).get("QA_RADSAT", ee.Dictionary())
        return ee.Feature(None, reduce_aoi(layers, ee.Reducer.sum(), region_ee, grid)).set({
            "scene_id": img.get("system:index"), "date": img.get("DATE_ACQUIRED"),
            "path": img.get("WRS_PATH"), "row": img.get("WRS_ROW"),
            "cloud_cover": img.get("CLOUD_COVER"), "cloud_cover_land": img.get("CLOUD_COVER_LAND"),
            "sun_elevation": img.get("SUN_ELEVATION"), "radsat_hist": hist})

    props = [f["properties"] for f in ee.FeatureCollection(col.map(per_scene)).getInfo()["features"]]
    if not props:
        stop("No scenes found.")
    rows, radsat_values = [], Counter()
    for p in sorted(props, key=lambda p: (p["date"], p["row"])):
        month = int(p["date"][5:7])
        pct = {k: 100.0 * p[k] / n_aoi
               for k in ("data", "clear", "dilated", "cloud", "shadow", "radsat", "radsat_refl")}
        rows.append([p["scene_id"], p["date"], month, SEASONS[month], p["path"], p["row"],
                     round(p["cloud_cover"], 2), round(p["cloud_cover_land"], 2),
                     round(p["sun_elevation"], 2), round(pct["data"], 2), round(pct["clear"], 2),
                     round(pct["dilated"], 2), round(pct["cloud"], 2), round(pct["shadow"], 2),
                     round(pct["radsat"], 2), round(pct["radsat_refl"], 2)])
        # The unweighted frequencyHistogram reports masked (= non-saturated) pixels under 'null'.
        for value, count in (p.get("radsat_hist") or {}).items():
            if value != "null":
                radsat_values[int(float(value))] += int(round(count))

    print("  (all % = share of the AOI pixels)")
    print(f"  {'date':<10}  {'path/row':<8}  {'CLOUD_COVER':>11}  {'CLOUD_COVER_LAND':>16}  "
          f"{'sun_el':>6}  {'covered%':>8}  {'clear%':>6}  {'dilated%':>8}  {'cloud%':>6}  "
          f"{'shadow%':>7}  {'radsat%':>7}  {'radsat_refl%':>12}")
    for r in rows:
        print(f"  {r[1]:<10}  {r[4]:03d}/{r[5]:03d}   {r[6]:>11.2f}  {r[7]:>16.2f}  {r[8]:>6.1f}  "
              f"{r[9]:>8.1f}  {r[10]:>6.1f}  {r[11]:>8.1f}  {r[12]:>6.1f}  {r[13]:>7.1f}  "
              f"{r[14]:>7.1f}  {r[15]:>12.1f}")
    by_row = Counter(f"{r[4]:03d}/{r[5]:03d}" for r in rows)
    print(f"  scenes: {len(rows)} ({', '.join(f'{k}: {v}' for k, v in sorted(by_row.items()))})")
    if radsat_values:
        print("  QA_RADSAT values inside the AOI (pixel-scenes): " + " | ".join(
            f"{v} = {radsat_bands(v)}: {n:,}" for v, n in radsat_values.most_common()))
    else:
        print("  QA_RADSAT: no saturated pixels inside the AOI in any scene")

    header = ["scene_id", "date", "month", "season", "wrs_path", "wrs_row", "cloud_cover",
              "cloud_cover_land", "sun_elevation", "aoi_covered_pct", "aoi_clear_pct",
              "aoi_dilated_cloud_pct", "aoi_cloud_pct", "aoi_cloud_shadow_pct", "aoi_radsat_pct",
              "aoi_radsat_reflective_pct"]
    write_text_guarded(SCENES_CSV, csv_text(header, rows), overwrite)
    return rows, radsat_values


# ----------------------------------------------------------------------------- 3. dates
def date_rows(per_date, region_ee, grid, n_aoi, scenes, overwrite):
    print("\n[3/5] Acquisition dates (scenes of the same date merged: one overpass = one observation)")
    fc = ee.FeatureCollection(per_date.map(lambda im: ee.Feature(
        None, reduce_aoi(im.select(["data", "clear"]), ee.Reducer.sum(), region_ee, grid))
        .set("date", im.get("date"))))
    sums = {f["properties"]["date"]: f["properties"] for f in fc.getInfo()["features"]}
    rows = []
    for date in sorted(sums):
        path_rows = "+".join(f"{r[4]:03d}/{r[5]:03d}" for r in scenes if r[1] == date)
        month = int(date[5:7])
        rows.append([date, month, SEASONS[month], path_rows,
                     round(100.0 * sums[date]["data"] / n_aoi, 2),
                     round(100.0 * sums[date]["clear"] / n_aoi, 2)])
    print(f"  {'date':<10}  {'scenes (path/row)':<17}  {'covered%':>8}  {'clear%':>6}")
    for r in rows:
        print(f"  {r[0]:<10}  {r[3]:<17}  {r[4]:>8.1f}  {r[5]:>6.1f}")
    header = ["date", "month", "season", "path_rows", "aoi_covered_pct", "aoi_clear_pct"]
    write_text_guarded(DATES_CSV, csv_text(header, rows), overwrite)
    return rows


# ----------------------------------------------------------------------------- 4. months, seasons
def calendar_summary(scenes, dates):
    print("\n[4/5] Scenes and acquisition dates per month and season (2003)")
    scenes_m, dates_m = Counter(r[2] for r in scenes), Counter(r[1] for r in dates)
    print("  month   " + " ".join(f"{calendar.month_abbr[m]:>4}" for m in range(1, 13)))
    print("  scenes  " + " ".join(f"{scenes_m[m]:>4}" for m in range(1, 13)))
    print("  dates   " + " ".join(f"{dates_m[m]:>4}" for m in range(1, 13)))
    scenes_s, dates_s = Counter(r[3] for r in scenes), Counter(r[2] for r in dates)
    print("  season (DJF = Jan, Feb and Dec of 2003): " + " | ".join(
        f"{s}: {scenes_s[s]} scenes / {dates_s[s]} dates" for s in ("DJF", "MAM", "JJA", "SON")))
    rows = []
    for m in range(1, 13):
        rows += [(f"scenes_{calendar.month_abbr[m]}", scenes_m[m], "scenes"),
                 (f"dates_{calendar.month_abbr[m]}", dates_m[m], "dates")]
    for s in ("DJF", "MAM", "JJA", "SON"):
        rows += [(f"scenes_{s}", scenes_s[s], "scenes"), (f"dates_{s}", dates_s[s], "dates")]
    return rows


# ----------------------------------------------------------------------------- 5. per-pixel counts
def clear_observation_summary(layers, per_date, region_ee, grid, n_aoi):
    print("\n[5/5] Clear observations per AOI pixel")
    counts = ee.Image.cat([per_date.select("clear").sum().rename("dates"),
                           layers.select("clear").sum().rename("scenes")]).unmask(0, False)
    reducer = (ee.Reducer.min().combine(ee.Reducer.max(), sharedInputs=True)
               .combine(ee.Reducer.mean(), sharedInputs=True)
               .combine(ee.Reducer.frequencyHistogram(), sharedInputs=True))
    s = reduce_aoi(counts, reducer, region_ee, grid).getInfo()

    rows = []
    for band, label in (("dates", "per acquisition date (primary)"),
                        ("scenes", "per scene (double-counts the row 041/042 overlap; reference)")):
        hist = {int(float(k)): int(round(v)) for k, v in s[f"{band}_histogram"].items()}
        total = sum(hist.values())
        if total != n_aoi:
            stop(f"Histogram covers {total} pixels, expected {n_aoi} AOI pixels.")
        sparse = sum(v for k, v in hist.items() if k < MIN_CLEAR_OBS)
        print(f"  {label}:")
        print(f"    min {s[f'{band}_min']:.0f} | mean {s[f'{band}_mean']:.2f} | "
              f"max {s[f'{band}_max']:.0f} | AOI pixels with < {MIN_CLEAR_OBS}: "
              f"{100.0 * sparse / n_aoi:.2f}% ({sparse:,} of {n_aoi:,})")
        print("    histogram (clear observations: pixels): "
              + " | ".join(f"{k}: {v:,}" for k, v in sorted(hist.items())))
        rows += [(f"clear_obs_{band}_min", f"{s[f'{band}_min']:.0f}", "observations"),
                 (f"clear_obs_{band}_mean", f"{s[f'{band}_mean']:.3f}", "observations"),
                 (f"clear_obs_{band}_max", f"{s[f'{band}_max']:.0f}", "observations"),
                 (f"clear_obs_{band}_lt{MIN_CLEAR_OBS}_pixels", sparse, "pixels"),
                 (f"clear_obs_{band}_lt{MIN_CLEAR_OBS}_pct", f"{100.0 * sparse / n_aoi:.3f}", "%")]
        rows += [(f"clear_obs_{band}_hist_{k}", v, "pixels") for k, v in sorted(hist.items())]
    return rows


def main():
    parser = argparse.ArgumentParser(description="Step 2: Landsat 5 TM 2003 inventory.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()

    grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
    aoi_gdf = gpd.read_file(AOI_GPKG)
    if grid["crs"] != "EPSG:32636" or aoi_gdf.crs is None or aoi_gdf.crs.to_epsg() != 32636:
        stop("Grid or AOI is not in EPSG:32636.")
    aoi = aoi_gdf.geometry.iloc[0]
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        stop(f"Earth Engine initialization failed: {exc}")
    # Scene search uses the AOI polygon itself (same upload as Step 1: native CRS, planar edges);
    # all statistics use the pixel-aligned AOI region.
    aoi_ee = ee.Geometry(json.loads(json.dumps(mapping(aoi))), grid["crs"], False)

    n_aoi, region_ee = check_aoi_pixels(aoi, grid)
    col = ee.ImageCollection(COLLECTION).filterBounds(aoi_ee).filterDate(START, END)
    layers = col.map(qa_layers)
    per_date = ee.ImageCollection.fromImages(
        col.aggregate_array("DATE_ACQUIRED").distinct().sort().map(
            lambda d: layers.filter(ee.Filter.eq("DATE_ACQUIRED", d)).max().set("date", d)))

    scenes, radsat_values = scene_rows(col, region_ee, grid, n_aoi, args.overwrite)
    dates = date_rows(per_date, region_ee, grid, n_aoi, scenes, args.overwrite)
    summary = [("collection", COLLECTION, ""),
               ("date_window", f"{START} to {END} (end exclusive)", ""),
               ("aoi_pixels", n_aoi, "pixels (centre inside AOI)"),
               ("aoi_raster_area", f"{n_aoi * 900 / 1e6:.4f}", "km2"),
               ("n_scenes", len(scenes), "scenes"),
               ("n_dates", len(dates), "dates")]
    summary += calendar_summary(scenes, dates)
    summary += clear_observation_summary(layers, per_date, region_ee, grid, n_aoi)
    summary += [(f"radsat_value_{v}_{radsat_bands(v)}", n, "pixel-scenes")
                for v, n in sorted(radsat_values.items())]
    print("\nSaving summary")
    write_text_guarded(SUMMARY_CSV, csv_text(["metric", "value", "unit"], summary), args.overwrite)
    print("\nSTEP 2 COMPLETE (inventory only, no composite).")


if __name__ == "__main__":
    main()
