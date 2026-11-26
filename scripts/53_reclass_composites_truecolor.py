"""
Step R2 (reclassification) - Composites, feature stacks (F11 + texture candidates) and true-colour images.

Safaga Urban Growth Modeling (MSc thesis). Protocol: Revision_Reclassification/00_protocol.md, section 3
(committed 2761e74); sources fixed by R1 (d3a717f): 2003 Landsat 5 TM Jun-Oct, 2014 Landsat 8, 2025 Landsat 8 + 9.
No samples and no classification.

  1. Composite: the Step 3 / 18 / 29b method (QA_PIXEL bits 1, 3, 4 and QA_RADSAT != 0 masked, no cirrus mask,
     DN * 0.0000275 - 0.2, one observation per date with the larger AOI coverage on top, per-pixel median; OLI B2-B7
     renamed to the TM names, TM unchanged; no cross-sensor coefficients). Scene lists from scripts/52.
  2. Features F11 = SR_B1, SR_B2, SR_B3, SR_B4, SR_B5, SR_B7, NDVI, NDBI, MNDWI, BSI, Slope (SRTM; Step 3 terrain
     method) + texture candidates SR_B4_sd3, SR_B5_sd3, SR_B7_sd3 = focal standard deviation (population SD,
     ee.Reducer.stdDev) in a 3 x 3 window computed on the master grid (as Step 9 experiment B).
     Exported over the FULL master grid (not clipped to the AOI): water strata may use the sea outside the AOI.
  3. Reproduction check: F11 inside the AOI vs the old feat stacks (same sources) -> max |difference|.
  4. True colour (R/G/B = SR_B3 / SR_B2 / SR_B1): ONE common linear stretch for all years, per-channel lo / hi = the
     2nd / 98th percentile (numpy linear) of the pooled AOI pixels of the three composites; 8-bit value =
     round(1 + 254 * clip((v - lo) / (hi - lo), 0, 1)), 0 = NoData outside the AOI. GeoTIFF on the master grid +
     a KMZ ground overlay (EPSG:4326 display copy, nearest neighbour, 3 x 3 display pixels per 30 m pixel) for
     the Landsat fallback in Google Earth Pro.

Outputs (Revision_Reclassification/):
  <t>/Safaga_feat<t>_R2.tif         14 bands float32 (F11 + 3 texture), full master grid, NoData -9999
  <t>/Safaga_clearobs<t>_R2.tif     clear observations per pixel, uint8, full master grid
  <t>/Safaga_TrueColor_<t>.tif      3-band uint8 RGB, master grid, 0 = NoData outside the AOI
  <t>/Safaga_TrueColor_<t>.kmz      Google Earth Pro overlay (display only)
  Tables/R2_truecolor_stretch.csv, Tables/R2_feature_stats.csv, Tables/R2_reproduction_check.csv
  Figures/R2_truecolor_2003_2014_2025.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/53_reclass_composites_truecolor.py [--overwrite]
"""

import argparse
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s52 = load("r1_inventory", ROOT / "scripts" / "52_reclass_inventory.py")   # candidates, prepare(), scene table
c3 = s52.c3
plt = c3.plt

OUT = ROOT / "Revision_Reclassification"
YEARS = {"2003": "L5_2003", "2014": "L8_2014", "2025": "L89_2025"}         # R1 decision
SENSOR_TEXT = {"2003": "Landsat 5 TM", "2014": "Landsat 8 OLI", "2025": "Landsat 8/9 OLI"}
F11 = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7", "NDVI", "NDBI", "MNDWI", "BSI", "Slope"]
TEX_SOURCE = ["SR_B4", "SR_B5", "SR_B7"]
TEXTURE = [f"{b}_sd3" for b in TEX_SOURCE]
BANDS = F11 + TEXTURE
RGB = ["SR_B3", "SR_B2", "SR_B1"]
NODATA_F, CLEAR_NODATA = -9999.0, 255
DISPLAY_SUPERSAMPLE = 3


# ----------------------------------------------------------------------------- composite
def build(cand, scenes, grid):
    sensor = cand[4]
    groups = {}
    for s in scenes:
        groups.setdefault(s["date"], []).append(s)
    per_date = ee.ImageCollection([
        ee.ImageCollection([s52.prepare(ee.Image(s["asset"]), sensor)
                            for s in reversed(sorted(groups[d], key=lambda s: (-s["data"], s["row"])))]).mosaic()
        for d in sorted(groups)])
    comp = per_date.median()
    b1, b3, b4, b5 = (comp.select(b) for b in ("SR_B1", "SR_B3", "SR_B4", "SR_B5"))
    bsi = b5.add(b3).subtract(b4.add(b1)).divide(b5.add(b3).add(b4).add(b1))
    dem = ee.Image(c3.DEM_ID).select("elevation")
    slope = ee.Terrain.slope(dem).reproject(dem.projection()).resample("bilinear")    # Step 3 terrain method
    tex = (comp.select(TEX_SOURCE)
           .reduceNeighborhood(reducer=ee.Reducer.stdDev(), kernel=ee.Kernel.square(1, "pixels"))
           .reproject(crs=grid["crs"], crsTransform=grid["crsTransform"]))             # 3 x 3 on the master grid
    feat = (ee.Image.cat([comp.select(c3.SR_BANDS),
                          c3.norm_diff(comp, "SR_B4", "SR_B3").rename("NDVI"),
                          c3.norm_diff(comp, "SR_B5", "SR_B4").rename("NDBI"),
                          c3.norm_diff(comp, "SR_B2", "SR_B5").rename("MNDWI"),
                          bsi.rename("BSI"), slope.rename("Slope"), tex.rename(TEXTURE)])
            .select(BANDS).toFloat().unmask(NODATA_F, False))
    clear = per_date.select("SR_B1").count().unmask(0, False).rename("clear_obs").toUint8()
    return feat, clear, sorted(groups)


# ----------------------------------------------------------------------------- write / check
def write_guarded(path, arr, names, dtype, nodata, grid, tags, overwrite, photometric=None):
    transform = Affine(*grid["crsTransform"])
    action = "saved"
    if path.exists():
        with rasterio.open(path) as src:
            same = (src.count == len(names) and list(src.descriptions) == names and src.nodata == nodata
                    and src.transform == transform and np.array_equal(src.read(), arr.astype(dtype)))
        if same:
            print(f"  unchanged (identical raster exists): {c3.rel(path)}")
            return
        if not overwrite:
            c3.stop(f"{c3.rel(path)} exists and differs from the new result; NOT overwritten. "
                    "Re-run with --overwrite only if replacing it is intended.")
        action = "replaced (--overwrite)"
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(driver="GTiff", width=grid["ncols"], height=grid["nrows"], count=len(names), dtype=dtype,
                   crs=grid["crs"], transform=transform, nodata=nodata, compress="deflate")
    if photometric:
        profile["photometric"] = photometric
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(dtype))
        for i, name in enumerate(names, 1):
            dst.set_band_description(i, name)
        dst.update_tags(**tags)
    print(f"  {action}: {c3.rel(path)}")


def check_full(path, names, dtype, nodata, grid, aoi_mask):
    """Grid check for a full-grid stack: CRS, pixel size, size, origin, bands; no NoData inside the AOI."""
    t = grid["crsTransform"]
    with rasterio.open(path) as src:
        arr = src.read()
        n_nodata_grid = int((arr == nodata).any(axis=0).sum())
        checks = [
            (src.crs == CRS.from_string(grid["crs"]), f"CRS {src.crs}"),
            (src.res == (t[0], -t[4]), f"pixel size {src.res[0]:g} x {src.res[1]:g} m"),
            ((src.width, src.height) == (grid["ncols"], grid["nrows"]), f"size {src.width} x {src.height}"),
            (tuple(src.transform)[:6] == tuple(t), f"origin ({src.transform.c:.0f}, {src.transform.f:.0f}), "
                                                  "transform = grid_config"),
            (list(src.descriptions) == names and src.dtypes[0] == dtype and src.nodata == nodata,
             f"{src.count} bands, {src.dtypes[0]}, NoData {src.nodata:g}"),
            (bool(np.isfinite(arr).all()), "no NaN / Inf"),
            (not bool((arr[:, aoi_mask] == nodata).any()), "no NoData inside the AOI"),
        ]
    print(f"  {c3.rel(path)}")
    for ok, text in checks:
        print(f"    {'PASS' if ok else 'FAIL'}  {text}")
    print(f"    (pixels with NoData in any band over the full grid: {n_nodata_grid:,})")
    if not all(ok for ok, _ in checks):
        c3.stop(f"Automatic grid check failed for {c3.rel(path)}.")
    return arr


# ----------------------------------------------------------------------------- true colour
def kmz_bytes(rgb8, grid, year):
    """EPSG:4326 display copy (nearest neighbour, supersampled) as a Google Earth ground overlay."""
    src_t = Affine(*grid["crsTransform"])
    b = grid["bounds"]
    dst_t, w, h = calculate_default_transform(grid["crs"], "EPSG:4326", grid["ncols"], grid["nrows"],
                                              b["xmin"], b["ymin"], b["xmax"], b["ymax"])
    dst_t = dst_t * Affine.scale(1 / DISPLAY_SUPERSAMPLE)
    w, h = w * DISPLAY_SUPERSAMPLE, h * DISPLAY_SUPERSAMPLE
    out = np.zeros((3, h, w), "uint8")
    for i in range(3):
        reproject(rgb8[i], out[i], src_transform=src_t, src_crs=grid["crs"], src_nodata=0, dst_transform=dst_t,
                  dst_crs="EPSG:4326", dst_nodata=0, resampling=Resampling.nearest)
    rgba = np.dstack([out[0], out[1], out[2], np.where(out.max(axis=0) > 0, 255, 0).astype("uint8")])
    png = io.BytesIO()
    plt.imsave(png, rgba, format="png", metadata={"Software": None})
    west, north = dst_t * (0, 0)
    east, south = dst_t * (w, h)
    kml = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <GroundOverlay>
    <name>Safaga Landsat true colour {year} (median composite; display only)</name>
    <Icon><href>files/truecolor_{year}.png</href></Icon>
    <LatLonBox><north>{north:.8f}</north><south>{south:.8f}</south><east>{east:.8f}</east><west>{west:.8f}</west></LatLonBox>
  </GroundOverlay>
</kml>
"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in (("doc.kml", kml.encode("utf-8")), (f"files/truecolor_{year}.png", png.getvalue())):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))      # fixed time: reproducible bytes
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    return buf.getvalue()


def preview_png(rgb8s, aoi_mask, grid, aoi, stretch_rows):
    b = grid["bounds"]
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 7.9), dpi=170, facecolor=c3.SURFACE)
    for ax, (year, rgb8) in zip(axes, rgb8s.items()):
        img = np.dstack(list(rgb8)).astype(float) / 255
        img = np.dstack([img, aoi_mask.astype(float)])
        ax.imshow(img, extent=extent, interpolation="nearest")
        for poly in getattr(aoi, "geoms", [aoi]):
            x, y = poly.exterior.xy
            ax.plot(np.asarray(x) / 1e3, np.asarray(y) / 1e3, color=c3.INK2, lw=0.5)
        ax.set_title(f"{year} - {SENSOR_TEXT[year]}", loc="left", fontsize=9, color=c3.INK, fontweight="bold")
        ax.set_xlabel("Easting (km, UTM 36N)")
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel("Northing (km)")
    text = " | ".join(f"{r[0]} = {r[1]}: {r[2]:.4f}-{r[3]:.4f}" for r in stretch_rows)
    fig.text(0.01, 0.01, f"Median composites, true colour, ONE common linear stretch for all years (pooled AOI "
             f"2-98%: {text}; surface reflectance).", fontsize=6.5, color=c3.INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=c3.SURFACE, metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Step R2: composites, features and true colour.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    for sub in ("Tables", "Figures", *YEARS):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    try:
        ee.Initialize(project=c3.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        c3.stop(f"Earth Engine initialization failed: {exc}")
    aoi_ee = ee.Geometry(json.loads(json.dumps(mapping(aoi))), grid["crs"], False)
    aoi_mask, region_ee = c3.aoi_pixels(aoi, grid)
    n_aoi = int(aoi_mask.sum())
    cands = {c[0]: c for c in s52.CANDIDATES}

    feats, stats_rows, repro_rows = {}, [], []
    for year, cname in YEARS.items():
        cand = cands[cname]
        print(f"\n=== {year}: {cname} ({' + '.join(cand[1])}, {cand[2]} to {cand[3]} exclusive)")
        scenes = s52.scene_table(cand, aoi_ee, region_ee, grid, n_aoi)
        feat_img, clear_img, dates = build(cand, scenes, grid)
        print(f"  {len(scenes)} scenes -> {len(dates)} dates ({dates[0]} to {dates[-1]})")
        scene_ids = sorted(s["scene_id"] for s in scenes)
        tags = {"SOURCE": f"{' + '.join(cand[1])}: {', '.join(scene_ids)}; {c3.DEM_ID}",
                "METHOD": "per-pixel median over per-date mosaics of QA-masked, scaled SR (protocol section 3); "
                          "OLI B2-B7 renamed to the TM names; indices from the composite; slope in the native SRTM "
                          "grid, bilinear; texture = 3x3 population SD on the master grid",
                "PERIOD": f"{dates[0]} to {dates[-1]}", "SCRIPT": "scripts/53_reclass_composites_truecolor.py",
                "PROTOCOL": "Revision_Reclassification/00_protocol.md (2761e74)"}
        fpath = OUT / year / f"Safaga_feat{year}_R2.tif"
        cpath = OUT / year / f"Safaga_clearobs{year}_R2.tif"
        write_guarded(fpath, c3.fetch_on_grid(feat_img, grid), BANDS, "float32", NODATA_F, grid, tags,
                      args.overwrite)
        write_guarded(cpath, c3.fetch_on_grid(clear_img, grid), ["clear_obs"], "uint8", CLEAR_NODATA, grid, tags,
                      args.overwrite)
        feat = check_full(fpath, BANDS, "float32", NODATA_F, grid, aoi_mask)
        clear = check_full(cpath, ["clear_obs"], "uint8", CLEAR_NODATA, grid, aoi_mask)[0]
        feats[year] = feat
        print(f"  clear observations per AOI pixel: min {clear[aoi_mask].min()} | "
              f"mean {clear[aoi_mask].mean():.2f} | max {clear[aoi_mask].max()}")

        # reproduction check vs the old feat stack of the same sources (first 11 bands = F11)
        with rasterio.open(ROOT / year / f"Safaga_feat{year}.tif") as src:
            old = src.read()[:11]
            old_names = list(src.descriptions)[:11]
        if old_names != F11:
            c3.stop(f"Old stack band order differs: {old_names}")
        print("  reproduction check vs the old feat stack (F11, AOI pixels):")
        for i, name in enumerate(F11):
            d = np.abs(feat[i][aoi_mask].astype("float64") - old[i][aoi_mask])
            repro_rows.append([year, name, n_aoi, int((d > 0).sum()), f"{d.max():.3g}"])
        n_diff = sum(r[3] for r in repro_rows if r[0] == year)
        max_d = max(float(r[4]) for r in repro_rows if r[0] == year)
        print(f"    {'PASS' if n_diff == 0 else 'DIFF'}  pixel-band values differing: {n_diff:,}; "
              f"max |difference| {max_d:.3g}")
        for i, name in enumerate(BANDS):
            v = feat[i][aoi_mask].astype("float64")
            p2, med, p98 = np.percentile(v, [2, 50, 98])
            stats_rows.append([year, name, v.size, round(v.min(), 6), round(p2, 6), round(med, 6), round(p98, 6),
                               round(v.max(), 6)])

    # ------------------------------------------------------------------ true colour, one common stretch
    print("\n=== True colour (one common linear stretch for all years)")
    idx = [BANDS.index(b) for b in RGB]
    stretch_rows = []
    for ch, (name, i) in zip("RGB", zip(RGB, idx)):
        pooled = np.concatenate([feats[y][i][aoi_mask] for y in YEARS]).astype("float64")
        lo, hi = np.percentile(pooled, [2, 98])
        stretch_rows.append([ch, name, float(lo), float(hi), pooled.size])
        print(f"  {ch} = {name}: lo (p2) {lo:.5f} | hi (p98) {hi:.5f} | pooled AOI pixels {pooled.size:,}")
    c3.write_bytes_guarded(OUT / "Tables" / "R2_truecolor_stretch.csv", c3.csv_bytes(
        ["channel", "band", "lo_p2", "hi_p98", "n_pooled_pixels"],
        [[r[0], r[1], f"{r[2]:.6f}", f"{r[3]:.6f}", r[4]] for r in stretch_rows]
        + [["method", "8-bit = round(1 + 254 * clip((v - lo) / (hi - lo), 0, 1)); 0 = NoData outside the AOI; "
                      "percentiles: numpy linear, AOI pixels of the 2003, 2014 and 2025 composites pooled", "", "",
            ""]]), args.overwrite)
    rgb8s = {}
    for year in YEARS:
        rgb8 = np.zeros((3, grid["nrows"], grid["ncols"]), "uint8")
        for k, (i, row) in enumerate(zip(idx, stretch_rows)):
            lo, hi = row[2], row[3]
            v = np.round(1 + 254 * np.clip((feats[year][i].astype("float64") - lo) / (hi - lo), 0, 1))
            rgb8[k] = np.where(aoi_mask, v, 0).astype("uint8")
        rgb8s[year] = rgb8
        tpath = OUT / year / f"Safaga_TrueColor_{year}.tif"
        tags = {"SOURCE": f"Revision_Reclassification/{year}/Safaga_feat{year}_R2.tif (SR_B3, SR_B2, SR_B1)",
                "METHOD": "common linear stretch, Tables/R2_truecolor_stretch.csv; 0 = NoData outside the AOI",
                "SCRIPT": "scripts/53_reclass_composites_truecolor.py"}
        write_guarded(tpath, rgb8, ["red", "green", "blue"], "uint8", 0, grid, tags, args.overwrite, "RGB")
        c3.check_export(tpath, ["red", "green", "blue"], "uint8", 0, grid, aoi_mask)
        c3.write_bytes_guarded(OUT / year / f"Safaga_TrueColor_{year}.kmz", kmz_bytes(rgb8, grid, year),
                               args.overwrite)

    print("\nSaving tables and figure")
    c3.write_bytes_guarded(OUT / "Tables" / "R2_feature_stats.csv", c3.csv_bytes(
        ["year", "band", "n_aoi", "min", "p2", "median", "p98", "max"], stats_rows), args.overwrite)
    c3.write_bytes_guarded(OUT / "Tables" / "R2_reproduction_check.csv", c3.csv_bytes(
        ["year", "band", "n_aoi_pixels", "n_pixels_differing", "max_abs_difference"], repro_rows), args.overwrite)
    c3.write_bytes_guarded(OUT / "Figures" / "R2_truecolor_2003_2014_2025.png",
                           preview_png(rgb8s, aoi_mask, grid, aoi, stretch_rows), args.overwrite)
    print("\nSTEP R2 COMPLETE (composites, features, true colour; no samples, no classification).")


if __name__ == "__main__":
    main()
