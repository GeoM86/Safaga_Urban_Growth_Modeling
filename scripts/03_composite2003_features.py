"""
Step 3 - Landsat 5 TM 2003 median composite and the 12-band feature stack feat2003.
No training samples and no classification.

Safaga Urban Growth Modeling (MSc thesis).

  1. AOI pixels: exact pixel-centre rule on the master grid, passed to Earth Engine as a
     pixel-aligned region (same definition as Step 2).
  2. Scenes: LANDSAT/LT05/C02/T1_L2, 2003-01-01 to 2004-01-01, intersecting the AOI. One observation
     per acquisition date (CLAUDE.md): rows 041 and 042 of path 174 are the same overpass, so the
     QA-masked scenes of a date are mosaicked (none dropped). The scene with the larger AOI coverage
     is on top (ties: lower row); the others fill only pixels it lacks or masks
     -> Tables/03_composite2003_scenes.csv.
  3. Composite: CLAUDE.md mask (QA_PIXEL bits 1, 3, 4; QA_RADSAT != 0; data in all six bands),
     scaling DN * 0.0000275 - 0.2, per-pixel median (Earth Engine: mean of the two central values
     for an even count). The master grid coincides with the native Landsat grid, so Landsat pixels
     are never resampled.
     Indices from the composite by band arithmetic (no masking of negative reflectance):
       NDVI  = (B4 - B3) / (B4 + B3)                         Rouse et al. 1974
       NDBI  = (B5 - B4) / (B5 + B4)                         Zha et al. 2003
       MNDWI = (B2 - B5) / (B2 + B5)                         Xu 2006
       BSI   = ((B5 + B3) - (B4 + B1)) / ((B5 + B3) + (B4 + B1))   Rikimaru et al. 2002
     Terrain: SRTM (USGS/SRTMGL1_003) slope computed in the native SRTM projection, then elevation
     and slope resampled bilinearly to the master grid.
  4. Export on the exact master grid (ee.data.computePixels with crs + crsTransform + dimensions):
       2003/Safaga_feat2003.tif      12 bands, float32, NoData -9999 outside the AOI
       2003/Safaga_clearobs2003.tif  clear observations per pixel, uint8, NoData 255 outside the AOI
  5. Automatic grid check of both files (CRS, pixel size, size, origin, bands, NoData = outside AOI).
  6. QA table -> Tables/03_feat2003_stats.csv.
  7. Quicklooks (display only) -> 2003/quicklooks/*.png.

Run:  C:/Users/DELL/anaconda3/python.exe scripts/03_composite2003_features.py [--overwrite]
"""

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import ee
import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
import rasterio.features
import shapely
from rasterio.crs import CRS
from rasterio.transform import Affine
from shapely.geometry import mapping, shape

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "Model" / "grid_config.json"
AOI_GPKG = ROOT / "AOI" / "Safaga_AOI_dissolved_32636.gpkg"
FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
CLEAR_TIF = ROOT / "2003" / "Safaga_clearobs2003.tif"
QL_DIR = ROOT / "2003" / "quicklooks"
SCENES_CSV = ROOT / "Tables" / "03_composite2003_scenes.csv"
STATS_CSV = ROOT / "Tables" / "03_feat2003_stats.csv"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"

COLLECTION = "LANDSAT/LT05/C02/T1_L2"
START, END = "2003-01-01", "2004-01-01"   # end exclusive (CLAUDE.md)
SR_BANDS = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]
SR_SCALE, SR_OFFSET = 0.0000275, -0.2     # Collection 2 Level-2 surface reflectance scaling
QA_FILL = 1 << 0
QA_MASK = (1 << 1) | (1 << 3) | (1 << 4)  # dilated cloud, cloud, cloud shadow
DEM_ID = "USGS/SRTMGL1_003"
FEATURES = SR_BANDS + ["NDVI", "NDBI", "MNDWI", "BSI", "Slope", "Elevation"]
FEAT_NODATA = -9999.0
CLEAR_NODATA = 255

# Display palette (dataviz reference palette): neutral inks, blue<->red diverging pair with a gray
# midpoint for signed indices, blue ordinal ramp 250/400/550/700 for observation counts
# (validated: monotone lightness, adjacent dL >= 0.06, light end >= 2:1 on the surface).
SURFACE, INK, INK2, MUTED, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"])
ORDINAL = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
STRETCH = (2, 98)   # display-only percentile stretch inside the AOI


def stop(message):
    sys.exit(f"\n[STOP] {message}")


def rel(path):
    return path.relative_to(ROOT).as_posix()


def write_bytes_guarded(path, data, overwrite):
    """Write an output; an existing, different file is replaced only with --overwrite."""
    action = "saved"
    if path.exists():
        if path.read_bytes() == data:
            print(f"  unchanged (identical file exists): {rel(path)}")
            return
        if not overwrite:
            stop(f"{rel(path)} exists and differs from the new result; NOT overwritten. "
                 "Re-run with --overwrite only if replacing it is intended.")
        action = "replaced (--overwrite)"
    path.write_bytes(data)
    print(f"  {action}: {rel(path)}")


def csv_bytes(header, rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def reduce_aoi(image, reducer, region_ee, grid):
    """Unweighted reduction over the AOI pixels of the master grid."""
    return image.reduceRegion(reducer=reducer.unweighted(), geometry=region_ee, crs=grid["crs"],
                              crsTransform=grid["crsTransform"], maxPixels=1e8)


# ----------------------------------------------------------------------------- 1. AOI pixels
def aoi_pixels(aoi, grid):
    print("[1/7] AOI pixels on the master grid (exact pixel-centre rule)")
    transform = Affine(*grid["crsTransform"])
    mask = rasterio.features.rasterize([(aoi, 1)], out_shape=(grid["nrows"], grid["ncols"]),
                                       transform=transform, fill=0, all_touched=False,
                                       dtype="uint8")
    # Earth Engine rasterizes polygons approximately (Step 2 diagnosis); a region whose edges follow
    # pixel edges makes it select exactly the same pixels.
    region = shapely.union_all([shape(geom) for geom, value in rasterio.features.shapes(
        mask, mask=mask == 1, transform=transform) if value == 1])
    region_ee = ee.Geometry(json.loads(json.dumps(mapping(region))), grid["crs"], False)
    n_ee = int(reduce_aoi(ee.Image.constant(1), ee.Reducer.count(), region_ee, grid)
               .getInfo()["constant"])
    ok = n_ee == int(mask.sum())
    print(f"  {'PASS' if ok else 'FAIL'}  Earth Engine selects {n_ee:,} pixels = local "
          f"{int(mask.sum()):,}")
    if not ok:
        stop("AOI pixel sets differ between Earth Engine and the local rasterization.")
    return mask.astype(bool), region_ee


# ----------------------------------------------------------------------------- 2. scenes
def scenes_by_date(aoi_ee, region_ee, grid, n_aoi, overwrite):
    print(f"\n[2/7] Scenes grouped by acquisition date ({COLLECTION}, {START} to {END} exclusive)")

    def coverage(img):
        data = (img.select(SR_BANDS).mask().reduce(ee.Reducer.min()).gt(0)
                .And(img.select("QA_PIXEL").bitwiseAnd(QA_FILL).eq(0))
                .rename("data").unmask(0, False))
        return ee.Feature(None, {
            "scene_id": img.get("system:index"), "date": img.get("DATE_ACQUIRED"),
            "path": img.get("WRS_PATH"), "row": img.get("WRS_ROW"),
            "n": reduce_aoi(data, ee.Reducer.sum(), region_ee, grid).get("data")})

    col = ee.ImageCollection(COLLECTION).filterBounds(aoi_ee).filterDate(START, END)
    scenes = [f["properties"] for f in ee.FeatureCollection(col.map(coverage)).getInfo()["features"]]
    if not scenes:
        stop("No scenes found.")
    groups = {}
    for s in scenes:
        groups.setdefault(s["date"], []).append(s)
    rows, dates = [], []
    print(f"  {'date':<10}  mosaic order, top first: scene (AOI cov%)")
    for date in sorted(groups):
        ranked = sorted(groups[date], key=lambda s: (-s["n"], s["row"]))   # priority 1 = top
        print(f"  {date:<10}  " + "  >  ".join(
            f"{s['scene_id']} ({100 * s['n'] / n_aoi:.1f})" for s in ranked))
        for priority, s in enumerate(ranked, 1):
            rows.append([date, s["scene_id"], s["path"], s["row"],
                         round(100 * s["n"] / n_aoi, 2), priority])
        dates.append((date, [s["scene_id"] for s in reversed(ranked)]))   # mosaic(): last on top
    print(f"  {len(scenes)} scenes -> {len(dates)} acquisition dates (one observation per date)")
    write_bytes_guarded(SCENES_CSV, csv_bytes(
        ["date", "scene_id", "wrs_path", "wrs_row", "aoi_covered_pct", "mosaic_priority"], rows),
        overwrite)
    return dates


# ----------------------------------------------------------------------------- 3. composite
def prepare(img):
    """Scaled surface reflectance, masked to clear, valid, unsaturated observations."""
    qa = img.select("QA_PIXEL")
    sr = img.select(SR_BANDS).multiply(SR_SCALE).add(SR_OFFSET)
    valid = (sr.mask().reduce(ee.Reducer.min()).gt(0)
             .And(qa.bitwiseAnd(QA_FILL).eq(0))
             .And(qa.bitwiseAnd(QA_MASK).eq(0))
             .And(img.select("QA_RADSAT").eq(0)))
    return sr.updateMask(valid)


def norm_diff(img, a, b):
    """(a - b) / (a + b) by band arithmetic; unlike normalizedDifference() it does not mask pixels
    with a negative reflectance."""
    x, y = img.select(a), img.select(b)
    return x.subtract(y).divide(x.add(y))


def build_stack(dates, region_ee):
    print("\n[3/7] Per-date mosaics, median composite and feature stack")
    # One observation per date: mosaic() of the QA-masked scenes of that date (last image on top).
    per_date = ee.ImageCollection([
        ee.ImageCollection([prepare(ee.Image(f"{COLLECTION}/{i}")) for i in ids]).mosaic()
        for _, ids in dates])
    comp = per_date.median()
    b1, b3, b4, b5 = (comp.select(b) for b in ("SR_B1", "SR_B3", "SR_B4", "SR_B5"))
    bsi = b5.add(b3).subtract(b4.add(b1)).divide(b5.add(b3).add(b4).add(b1))
    dem = ee.Image(DEM_ID).select("elevation")
    # Slope from the DEM's own grid (reproject forces the native projection), then both terrain
    # layers are resampled bilinearly to the master grid when the export requests it. The DEM is
    # int16: without toFloat() the interpolated elevations would be rounded to whole metres.
    slope = ee.Terrain.slope(dem).reproject(dem.projection()).resample("bilinear")
    elevation = dem.toFloat().resample("bilinear")
    feat = (ee.Image.cat([comp.select(SR_BANDS),
                          norm_diff(comp, "SR_B4", "SR_B3").rename("NDVI"),
                          norm_diff(comp, "SR_B5", "SR_B4").rename("NDBI"),
                          norm_diff(comp, "SR_B2", "SR_B5").rename("MNDWI"),
                          bsi.rename("BSI"), slope.rename("Slope"), elevation.rename("Elevation")])
            .select(FEATURES).toFloat()
            .clip(region_ee).unmask(FEAT_NODATA, False))
    clear = (per_date.select("SR_B1").count().unmask(0, False).rename("clear_obs").toUint8()
             .clip(region_ee).unmask(CLEAR_NODATA, False))
    print(f"  {len(dates)} per-date mosaics -> median of {', '.join(SR_BANDS)}; "
          "NDVI, NDBI, MNDWI, BSI from the composite; Slope, Elevation from SRTM")
    return feat, clear


# ----------------------------------------------------------------------------- 4. export
def fetch_on_grid(image, grid):
    """Compute the image on the exact master grid; Earth Engine's own georeferencing is checked."""
    t = grid["crsTransform"]
    data = ee.data.computePixels({
        "expression": image,
        "fileFormat": "GEO_TIFF",
        "grid": {"dimensions": {"width": grid["ncols"], "height": grid["nrows"]},
                 "affineTransform": {"scaleX": t[0], "shearX": t[1], "translateX": t[2],
                                     "shearY": t[3], "scaleY": t[4], "translateY": t[5]},
                 "crsCode": grid["crs"]}})
    with rasterio.MemoryFile(data) as mem, mem.open() as src:
        ok = (src.crs == CRS.from_string(grid["crs"])
              and tuple(src.transform)[:6] == tuple(t)
              and (src.width, src.height) == (grid["ncols"], grid["nrows"]))
        print(f"  {'PASS' if ok else 'FAIL'}  Earth Engine output grid: {src.crs}, "
              f"{src.width} x {src.height}, origin ({src.transform.c:.0f}, {src.transform.f:.0f})")
        if not ok:
            stop("Earth Engine did not return the master grid.")
        return src.read()


def write_raster_guarded(path, arr, names, dtype, nodata, grid, tags, overwrite):
    transform = Affine(*grid["crsTransform"])
    action = "saved"
    if path.exists():
        with rasterio.open(path) as src:
            same = (src.count == len(names) and list(src.descriptions) == names
                    and src.nodata == nodata and src.transform == transform
                    and np.array_equal(src.read(), arr.astype(dtype)))
        if same:
            print(f"  unchanged (identical raster exists): {rel(path)}")
            return
        if not overwrite:
            stop(f"{rel(path)} exists and differs from the new result; NOT overwritten. "
                 "Re-run with --overwrite only if replacing it is intended.")
        action = "replaced (--overwrite)"
    profile = dict(driver="GTiff", width=grid["ncols"], height=grid["nrows"], count=len(names),
                   dtype=dtype, crs=grid["crs"], transform=transform, nodata=nodata,
                   compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(dtype))
        for i, name in enumerate(names, 1):
            dst.set_band_description(i, name)
        dst.update_tags(**tags)
    print(f"  {action}: {rel(path)}")


# ----------------------------------------------------------------------------- 5. grid check
def check_export(path, names, dtype, nodata, grid, aoi_mask):
    """CLAUDE.md automatic check: CRS, pixel size, size, origin; NoData exactly outside the AOI."""
    t = grid["crsTransform"]
    with rasterio.open(path) as src:
        arr = src.read()
        checks = [
            (src.crs == CRS.from_string(grid["crs"]), f"CRS {src.crs}"),
            (src.res == (t[0], -t[4]), f"pixel size {src.res[0]:g} x {src.res[1]:g} m"),
            ((src.width, src.height) == (grid["ncols"], grid["nrows"]),
             f"size {src.width} x {src.height}"),
            ((src.transform.c, src.transform.f) == (t[2], t[5]),
             f"origin ({src.transform.c:.0f}, {src.transform.f:.0f})"),
            (tuple(src.transform)[:6] == tuple(t), "transform = grid_config crsTransform"),
            (src.count == len(names) and list(src.descriptions) == names,
             f"{src.count} band(s): {', '.join(src.descriptions)}"),
            (src.dtypes[0] == dtype and src.nodata == nodata,
             f"dtype {src.dtypes[0]}, NoData {src.nodata:g}"),
            (bool(np.isfinite(arr).all()), "no NaN / Inf"),
            (all(np.array_equal(band != nodata, aoi_mask) for band in arr),
             "NoData exactly outside the AOI in every band (no gaps inside)"),
        ]
    print(f"  {rel(path)}")
    for ok, text in checks:
        print(f"    {'PASS' if ok else 'FAIL'}  {text}")
    if not all(ok for ok, _ in checks):
        stop(f"Automatic grid check failed for {rel(path)}.")
    return arr


# ----------------------------------------------------------------------------- 6. QA table
def qa_table(feat, aoi_mask, overwrite):
    print("\n[6/7] QA statistics inside the AOI")
    rows = []
    print(f"  {'band':<10}  {'n':>7}  {'min':>9}  {'p2':>9}  {'median':>9}  {'p98':>9}  "
          f"{'max':>9}  {'n<0':>6}  {'n>1':>6}")
    for name, band in zip(FEATURES, feat):
        v = band[aoi_mask].astype("float64")
        p2, med, p98 = np.percentile(v, [2, 50, 98])
        refl = name in SR_BANDS
        n_lt0, n_gt1 = (int((v < 0).sum()), int((v > 1).sum())) if refl else ("", "")
        rows.append([name, v.size, round(v.min(), 6), round(p2, 6), round(med, 6), round(p98, 6),
                     round(v.max(), 6), n_lt0, n_gt1])
        print(f"  {name:<10}  {v.size:>7,}  {v.min():>9.4f}  {p2:>9.4f}  {med:>9.4f}  {p98:>9.4f}  "
              f"{v.max():>9.4f}  {n_lt0:>6}  {n_gt1:>6}")
    print("  (percentiles: numpy linear interpolation; n<0 / n>1 only for reflectance bands)")
    write_bytes_guarded(STATS_CSV, csv_bytes(
        ["band", "n_valid", "min", "p2", "median", "p98", "max", "n_reflectance_lt0",
         "n_reflectance_gt1"], rows), overwrite)


# ----------------------------------------------------------------------------- 7. quicklooks
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8,
                     "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK2})


def new_map(grid, aoi, title, subtitle):
    b = grid["bounds"]
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    fig, ax = plt.subplots(figsize=(5.2, 10.4), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlabel("Easting (km, UTM 36N)")
    ax.set_ylabel("Northing (km)")
    ax.set_title(title, loc="left", color=INK, fontsize=10, fontweight="bold",
                 pad=8 + 10 * (subtitle.count("\n") + 1))
    ax.text(0, 1.006, subtitle, transform=ax.transAxes, color=INK2, fontsize=7.5, va="bottom")
    for poly in getattr(aoi, "geoms", [aoi]):
        x, y = poly.exterior.xy
        ax.plot(np.asarray(x) / 1e3, np.asarray(y) / 1e3, color=INK2, lw=0.6, zorder=3)
    return fig, ax, extent


def png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()


def stretch(band, aoi_mask):
    lo, hi = np.percentile(band[aoi_mask], STRETCH)
    return np.clip((band - lo) / (hi - lo), 0, 1), lo, hi


def rgb_quicklook(feat, idx, aoi_mask, grid, aoi, title):
    channels, ranges = [], []
    for channel, i in zip("RGB", idx):
        s, lo, hi = stretch(feat[i], aoi_mask)
        channels.append(s)
        ranges.append(f"{channel}: {FEATURES[i]} {lo:.3f}-{hi:.3f}")
    rgba = np.dstack(channels + [aoi_mask.astype(float)])
    fig, ax, extent = new_map(grid, aoi, title, f"Linear {STRETCH[0]}-{STRETCH[1]}% stretch inside "
                              f"the AOI (surface reflectance)\n{' | '.join(ranges)}")
    ax.imshow(rgba, extent=extent, interpolation="nearest")
    return png_bytes(fig)


def index_quicklook(band, aoi_mask, grid, aoi, name, meaning):
    lo, hi = np.percentile(band[aoi_mask], STRETCH)
    lim = max(abs(lo), abs(hi))   # symmetric about 0: the sign of the index carries the meaning
    fig, ax, extent = new_map(grid, aoi, f"Safaga 2003 - {name}",
                              f"Diverging scale centred on 0, limits +/-{lim:.3f} "
                              f"(= max |p{STRETCH[0]}|, |p{STRETCH[1]}| inside the AOI)")
    im = ax.imshow(np.ma.masked_where(~aoi_mask, band), extent=extent, interpolation="nearest",
                   cmap=DIVERGING.with_extremes(bad=(0, 0, 0, 0)), norm=Normalize(-lim, lim))
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.035, pad=0.08, extend="both")
    cb.outline.set_edgecolor(AXIS)
    cb.set_label(f"{name}  ({meaning})", color=INK2)
    return png_bytes(fig)


def clear_quicklook(count, aoi_mask, grid, aoi, n_scenes):
    low = n_scenes - (len(ORDINAL) - 1)          # values <= low share the lightest step
    classes = np.clip(count, low, n_scenes) - low
    fig, ax, extent = new_map(grid, aoi, "Safaga 2003 - clear observations per pixel",
                              f"Landsat 5 TM, {n_scenes} acquisition dates, after QA masking")
    ax.imshow(np.ma.masked_where(~aoi_mask, classes), extent=extent, interpolation="nearest",
              cmap=ListedColormap(ORDINAL).with_extremes(bad=(0, 0, 0, 0)),
              norm=BoundaryNorm(np.arange(-0.5, len(ORDINAL)), len(ORDINAL)))
    values = count[aoi_mask]
    below = bool((values < low).any())
    handles = []
    for k in range(len(ORDINAL)):
        n = int((np.clip(values, low, n_scenes) == low + k).sum())
        if n:
            label = f"{'<= ' if k == 0 and below else ''}{low + k} observations"
            handles.append(Patch(facecolor=ORDINAL[k], edgecolor="none",
                                 label=f"{label}: {n:,} px ({100 * n / values.size:.1f}%)"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.06), frameon=False,
              labelcolor=INK2, fontsize=7.5)
    return png_bytes(fig)


def quicklooks(feat, count, aoi_mask, grid, aoi, n_scenes, overwrite):
    print("\n[7/7] Quicklooks (display only)")
    QL_DIR.mkdir(exist_ok=True)
    i = {name: k for k, name in enumerate(FEATURES)}
    outputs = {
        "2003_truecolor_B3B2B1.png": rgb_quicklook(
            feat, [i["SR_B3"], i["SR_B2"], i["SR_B1"]], aoi_mask, grid, aoi,
            "Safaga 2003 - true colour (TM B3-B2-B1), median composite"),
        "2003_falsecolor_B7B4B2.png": rgb_quicklook(
            feat, [i["SR_B7"], i["SR_B4"], i["SR_B2"]], aoi_mask, grid, aoi,
            "Safaga 2003 - false colour (TM B7-B4-B2), median composite"),
        "2003_NDBI.png": index_quicklook(feat[i["NDBI"]], aoi_mask, grid, aoi, "NDBI",
                                         "blue: vegetation/water, red: built-up/bare"),
        "2003_BSI.png": index_quicklook(feat[i["BSI"]], aoi_mask, grid, aoi, "BSI",
                                        "blue: vegetation/water, red: bare soil"),
        "2003_clear_observations.png": clear_quicklook(count, aoi_mask, grid, aoi, n_scenes),
    }
    for name, data in outputs.items():
        write_bytes_guarded(QL_DIR / name, data, overwrite)


def main():
    parser = argparse.ArgumentParser(description="Step 3: 2003 composite and feature stack.")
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
    aoi_ee = ee.Geometry(json.loads(json.dumps(mapping(aoi))), grid["crs"], False)

    aoi_mask, region_ee = aoi_pixels(aoi, grid)
    n_aoi = int(aoi_mask.sum())
    dates = scenes_by_date(aoi_ee, region_ee, grid, n_aoi, args.overwrite)
    feat_img, clear_img = build_stack(dates, region_ee)

    print("\n[4/7] Export on the master grid (computePixels: crs + crsTransform + dimensions)")
    scene_ids = sorted(i for _, ids in dates for i in ids)
    tags = {"SOURCE": f"{COLLECTION}: {', '.join(scene_ids)}; {DEM_ID}",
            "METHOD": "per-pixel median over per-date mosaics of QA-masked, scaled SR (CLAUDE.md); "
                      "indices from the composite; slope in native SRTM grid; terrain resampled "
                      "bilinearly",
            "PERIOD": f"{dates[0][0]} to {dates[-1][0]}",
            "SCRIPT": "scripts/03_composite2003_features.py"}
    write_raster_guarded(FEAT_TIF, fetch_on_grid(feat_img, grid), FEATURES, "float32",
                         FEAT_NODATA, grid, tags, args.overwrite)
    write_raster_guarded(CLEAR_TIF, fetch_on_grid(clear_img, grid), ["clear_obs"], "uint8",
                         CLEAR_NODATA, grid, tags, args.overwrite)

    print("\n[5/7] Automatic grid check (files on disk vs Model/grid_config.json)")
    feat = check_export(FEAT_TIF, FEATURES, "float32", FEAT_NODATA, grid, aoi_mask)
    count = check_export(CLEAR_TIF, ["clear_obs"], "uint8", CLEAR_NODATA, grid, aoi_mask)[0]
    values = count[aoi_mask]
    print(f"  clear observations per AOI pixel: min {values.min()} | mean {values.mean():.2f} | "
          f"max {values.max()} | < 3: {100 * (values < 3).mean():.2f}%")

    qa_table(feat, aoi_mask, args.overwrite)
    quicklooks(feat, count, aoi_mask, grid, aoi, len(dates), args.overwrite)
    print("\nSTEP 3 COMPLETE (composite + features; no samples, no classification).")


if __name__ == "__main__":
    main()
