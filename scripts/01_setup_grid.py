"""
Step 1 - Project folders, study area (AOI) and master 30 m grid.

Safaga Urban Growth Modeling (MSc thesis).

  1. Create the project output folders.
  2. Read AOI/Safaga_AOI.shp, check that its CRS is EPSG:32636, dissolve it, report its area.
  3. Build the master 30 m grid aligned with the native Landsat C2 grid (pixel edges at 15 m
     offsets, pixel centres on multiples of 30 m), snapped outward to cover the whole AOI.
  4. Save the dissolved AOI -> AOI/Safaga_AOI_dissolved_32636.gpkg.
  5. Initialize Earth Engine and verify that the AOI is reproduced exactly on the server.
  6. Verify that every Landsat scene covering the AOI (LT05 2003, LC08 2014, LC08 + LC09 2025)
     is natively on this grid -> Tables/01_landsat_native_grid_check.csv.
  Only if every check passes: Model/grid_config.json and Tables/01_study_area_grid_summary.csv.

Outputs are never silently replaced: on a re-run an existing output must be identical to the newly
computed one, otherwise the script stops (use --overwrite only to replace it deliberately).

Run:  C:/Users/DELL/anaconda3/python.exe scripts/01_setup_grid.py [--overwrite]
"""

import argparse
import csv
import io
import json
import math
import re
import sys
from pathlib import Path

import ee
import geopandas as gpd
import pyproj
import rasterio.transform
from shapely.geometry import box, mapping

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
AOI_SHP = ROOT / "AOI" / "Safaga_AOI.shp"
AOI_GPKG = ROOT / "AOI" / "Safaga_AOI_dissolved_32636.gpkg"
GRID_JSON = ROOT / "Model" / "grid_config.json"
SUMMARY_CSV = ROOT / "Tables" / "01_study_area_grid_summary.csv"
LANDSAT_CSV = ROOT / "Tables" / "01_landsat_native_grid_check.csv"
FOLDERS = ["2003", "2014", "2025", "2035", "Validation", "Tables", "Drivers", "Model"]

EPSG = 32636         # WGS 84 / UTM zone 36N; zone 36 spans 30-36 E and Safaga lies at ~33.9 E
CRS = f"EPSG:{EPSG}"
PIXEL = 30           # m; native resolution of the Landsat TM / OLI reflective bands
GRID_OFFSET = 15     # m; native Landsat C2 lattice: pixel edges at 30k + 15, centres at 30k
EE_PROJECT = "project-a14348e5-614d-4ca5-904"

# Every scene covering the AOI must lie natively on the master grid, so that the classification
# inputs are never resampled. Checked bands = reflective SR bands + QA bands used for masking.
# Periods are calendar years, as defined for 2003.
TM_BANDS = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7", "QA_PIXEL", "QA_RADSAT"]
OLI_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "QA_PIXEL", "QA_RADSAT"]
LANDSAT_SETS = [  # (period, collection, start, end [exclusive], bands)
    ("2003", "LANDSAT/LT05/C02/T1_L2", "2003-01-01", "2004-01-01", TM_BANDS),
    ("2014", "LANDSAT/LC08/C02/T1_L2", "2014-01-01", "2015-01-01", OLI_BANDS),
    ("2025", "LANDSAT/LC08/C02/T1_L2", "2025-01-01", "2026-01-01", OLI_BANDS),
    ("2025", "LANDSAT/LC09/C02/T1_L2", "2025-01-01", "2026-01-01", OLI_BANDS),
]

# Local-vs-Earth Engine tolerances. The same polygon in the same CRS with planar edges can differ
# only by floating-point round-off (~1e-12 relative), so a relative difference above 1e-6
# (~100 m2 of the AOI) or a coordinate shift above 1 cm means the geometry was altered.
REL_TOL = 1e-6
ABS_TOL_M = 0.01
EE_MAX_ERROR = 0.01  # m; error margin passed to server-side geometry operations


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


# ----------------------------------------------------------------------------- 1. folders
def create_folders():
    print("[1/6] Project folders")
    for name in FOLDERS:
        folder = ROOT / name
        existed = folder.is_dir()
        folder.mkdir(exist_ok=True)
        print(f"  {'exists ' if existed else 'created'}  {name}/")


# ----------------------------------------------------------------------------- 2. AOI
def load_aoi():
    print("\n[2/6] Study area (AOI)")
    gdf = gpd.read_file(AOI_SHP)
    if gdf.crs is None or gdf.crs.to_epsg() != EPSG:
        stop(f"AOI CRS is {gdf.crs}, expected {CRS}. Any reprojection must be a deliberate step.")
    print(f"  source: {rel(AOI_SHP)} | features: {len(gdf)} | CRS: {CRS} ({gdf.crs.name})")

    aoi = gdf.dissolve().geometry.iloc[0]
    if aoi.is_empty or not aoi.is_valid:
        stop("Dissolved AOI is empty or invalid; it is not repaired automatically.")
    polygons = list(getattr(aoi, "geoms", [aoi]))
    print(f"  dissolved: {aoi.geom_type} | parts: {len(polygons)} | "
          f"holes: {sum(len(p.interiors) for p in polygons)} | valid: True")
    print(f"  area (planar, UTM 36N): {aoi.area:,.2f} m2 = {aoi.area / 1e6:.4f} km2")
    print(f"  perimeter: {aoi.length / 1e3:.3f} km")
    return aoi


# ----------------------------------------------------------------------------- 3. master grid
def snap(value, rounding):
    """Snap a coordinate onto the Landsat lattice (edges at 30k + 15 m) with math.floor/ceil."""
    return rounding((value - GRID_OFFSET) / PIXEL) * PIXEL + GRID_OFFSET


def build_grid(aoi):
    print("\n[3/6] Master grid (aligned with the native Landsat C2 grid)")
    xmin, ymin, xmax, ymax = aoi.bounds
    # Snap outward onto the Landsat lattice: the grid covers the whole AOI and every grid pixel
    # coincides with a native Landsat pixel (no resampling of the classification inputs).
    gx0, gy0 = snap(xmin, math.floor), snap(ymin, math.floor)
    gx1, gy1 = snap(xmax, math.ceil), snap(ymax, math.ceil)
    # Coverage guard: should round-off leave an AOI bound outside the grid, extend that side
    # by one pixel.
    extended = []
    if gx0 > xmin:
        gx0 -= PIXEL
        extended.append("W")
    if gy0 > ymin:
        gy0 -= PIXEL
        extended.append("S")
    if gx1 < xmax:
        gx1 += PIXEL
        extended.append("E")
    if gy1 < ymax:
        gy1 += PIXEL
        extended.append("N")
    ncols, nrows = (gx1 - gx0) // PIXEL, (gy1 - gy0) // PIXEL
    crs_transform = [PIXEL, 0, gx0, 0, -PIXEL, gy1]

    margins = {"W": xmin - gx0, "S": ymin - gy0, "E": gx1 - xmax, "N": gy1 - ymax}
    print("  side      AOI bound (m)   grid edge (m)   margin (m)")
    for side, name, aoi_v, grid_v in [("W", "xmin", xmin, gx0), ("S", "ymin", ymin, gy0),
                                      ("E", "xmax", xmax, gx1), ("N", "ymax", ymax, gy1)]:
        print(f"  {side} {name}  {aoi_v:14.3f}  {grid_v:14d}  {margins[side]:11.3f}")
    print(f"  one-pixel extension: {', '.join(extended) or 'not needed'}")

    affine = rasterio.transform.from_origin(gx0, gy1, PIXEL, PIXEL)
    checks = {
        "pixel edges at 15 m offsets (centres on multiples of 30 m)":
            all((v - GRID_OFFSET) % PIXEL == 0 for v in (gx0, gy0, gx1, gy1)),
        "extent is a whole number of pixels":
            gx1 - gx0 == ncols * PIXEL and gy1 - gy0 == nrows * PIXEL,
        "grid covers the AOI bounds (all margins >= 0)": all(m >= 0 for m in margins.values()),
        "grid contains the whole AOI polygon": box(gx0, gy0, gx1, gy1).contains(aoi),
        "extent is minimal (margin < 1 pixel; < 2 if extended)":
            all(m < PIXEL * (2 if s in extended else 1) for s, m in margins.items()),
        "crsTransform equals rasterio Affine": tuple(affine)[:6] == tuple(crs_transform),
    }
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not all(checks.values()):
        stop("Master grid checks failed.")
    print(f"  size: {ncols} cols x {nrows} rows = {ncols * nrows:,} pixels "
          f"({(gx1 - gx0) * (gy1 - gy0) / 1e6:.4f} km2)")
    print(f"  crsTransform: {crs_transform}  (written only after all checks pass)")

    return {
        "crs": CRS,
        "crsTransform": crs_transform,
        "crsTransform_order": "[xScale, xShear, xmin, yShear, yScale(-30), ymax] "
                              "(Earth Engine crsTransform = rasterio Affine a..f)",
        "bounds": {"xmin": gx0, "ymin": gy0, "xmax": gx1, "ymax": gy1},
        "ncols": ncols,
        "nrows": nrows,
        "dimensions": f"{ncols}x{nrows}",
        "pixel_size_m": PIXEL,
        "alignment": "native Landsat C2 grid: pixel edges at 15 m offsets (30k + 15), "
                     "pixel centres on multiples of 30 m",
        "snapping": "AOI bounds snapped outward onto the Landsat lattice "
                    "(floor of minima, ceil of maxima)",
        "extended_sides": extended,
        "landsat_check": rel(LANDSAT_CSV),
        "aoi": {
            "source": rel(AOI_SHP),
            "dissolved": rel(AOI_GPKG),
            "bounds": dict(zip(("xmin", "ymin", "xmax", "ymax"),
                               (round(v, 3) for v in aoi.bounds))),
            "area_m2_planar": round(aoi.area, 2),
            "area_km2_planar": round(aoi.area / 1e6, 6),
        },
        "created_by": "scripts/01_setup_grid.py",
    }


# ----------------------------------------------------------------------------- 4. dissolved AOI
def aoi_file_matches(aoi):
    saved = gpd.read_file(AOI_GPKG)
    return (len(saved) == 1 and saved.crs is not None and saved.crs.to_epsg() == EPSG
            and saved.geometry.iloc[0].symmetric_difference(aoi).area < 1e-6)


def save_aoi(aoi, overwrite):
    print("\n[4/6] Dissolved AOI")
    action = "saved"
    if AOI_GPKG.exists():
        if aoi_file_matches(aoi):
            print(f"  unchanged (identical geometry exists): {rel(AOI_GPKG)}")
            return
        if not overwrite:
            stop(f"{rel(AOI_GPKG)} exists with a different geometry; NOT overwritten. "
                 "Re-run with --overwrite only if replacing it is intended.")
        AOI_GPKG.unlink()
        action = "replaced (--overwrite)"
    gdf = gpd.GeoDataFrame({"name": ["Safaga_AOI"], "area_km2": [round(aoi.area / 1e6, 6)]},
                           geometry=[aoi], crs=CRS)
    gdf.to_file(AOI_GPKG, layer="Safaga_AOI_dissolved", driver="GPKG")
    if not aoi_file_matches(aoi):
        stop(f"Read-back check failed for {rel(AOI_GPKG)}.")
    print(f"  {action}: {rel(AOI_GPKG)} (layer 'Safaga_AOI_dissolved', {CRS}); "
          "read-back identical")


# ----------------------------------------------------------------------------- 5. Earth Engine AOI
def verify_aoi_in_earth_engine(aoi):
    print("\n[5/6] Earth Engine: AOI upload")
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        stop(f"Earth Engine initialization failed: {exc}\n"
             "       If not authenticated yet, run once in a terminal:  earthengine authenticate")
    print(f"  initialized | project: {EE_PROJECT} | earthengine-api {ee.__version__}")

    # Upload in the native CRS with planar (non-geodesic) edges: the server-side polygon is then
    # the shapefile polygon itself, with no reprojection and no curving of edges into geodesics.
    utm = ee.Projection(CRS)
    aoi_ee = ee.Geometry(json.loads(json.dumps(mapping(aoi))), CRS, False)
    r = ee.Dictionary({
        "type": aoi_ee.type(),
        "area": aoi_ee.area(maxError=EE_MAX_ERROR, proj=utm),
        "perimeter": aoi_ee.perimeter(maxError=EE_MAX_ERROR, proj=utm),
        "bounds": aoi_ee.bounds(maxError=EE_MAX_ERROR, proj=utm)
                        .transform(utm, EE_MAX_ERROR).coordinates(),
        "centroid": aoi_ee.centroid(maxError=EE_MAX_ERROR, proj=utm)
                          .transform(utm, EE_MAX_ERROR).coordinates(),
        "area_geodesic": aoi_ee.area(maxError=EE_MAX_ERROR),
    }).getInfo()

    ring = r["bounds"][0]
    ee_bounds = (min(p[0] for p in ring), min(p[1] for p in ring),
                 max(p[0] for p in ring), max(p[1] for p in ring))
    c = aoi.centroid
    area_diff = abs(r["area"] - aoi.area) / aoi.area
    perim_diff = abs(r["perimeter"] - aoi.length) / aoi.length
    bounds_diff = max(abs(a - b) for a, b in zip(ee_bounds, aoi.bounds))
    centroid_diff = max(abs(r["centroid"][0] - c.x), abs(r["centroid"][1] - c.y))
    checks = [
        (r["type"] == aoi.geom_type,
         f"geometry type: local {aoi.geom_type} | EE {r['type']}"),
        (area_diff < REL_TOL,
         f"area (planar UTM): local {aoi.area:,.2f} m2 | EE {r['area']:,.2f} m2 "
         f"| rel. diff {area_diff:.1e}"),
        (perim_diff < REL_TOL,
         f"perimeter: local {aoi.length:,.3f} m | EE {r['perimeter']:,.3f} m "
         f"| rel. diff {perim_diff:.1e}"),
        (bounds_diff < ABS_TOL_M, f"bounds: max |diff| {bounds_diff:.4f} m"),
        (centroid_diff < ABS_TOL_M,
         f"centroid: local ({c.x:.2f}, {c.y:.2f}) | max |diff| {centroid_diff:.4f} m"),
    ]
    for ok, text in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    if not all(ok for ok, _ in checks):
        stop("The AOI in Earth Engine does not match the local AOI.")

    # Informational: area of the same polygon on curved-surface models. UTM is conformal and scales
    # lengths by k (< 1 near the central meridian), so planar areas are smaller by the factor k^2.
    aoi_ll = gpd.GeoSeries([aoi], crs=CRS).to_crs(4326).iloc[0]
    ellipsoid_area = abs(pyproj.Geod(ellps="WGS84").geometry_area_perimeter(aoi_ll)[0])
    lon, lat = pyproj.Transformer.from_crs(EPSG, 4326, always_xy=True).transform(c.x, c.y)
    areal_scale = pyproj.Proj(CRS).get_factors(lon, lat).areal_scale
    print(f"  info  centroid: {lat:.5f} N, {lon:.5f} E")
    print(f"  info  area on WGS84 ellipsoid (pyproj): {ellipsoid_area / 1e6:.4f} km2 | "
          f"planar/ellipsoid = {aoi.area / ellipsoid_area:.5f} "
          f"(UTM areal scale factor at centroid = {areal_scale:.5f})")
    print(f"  info  area on Earth Engine geodesic model: {r['area_geodesic'] / 1e6:.4f} km2")
    return aoi_ee, {"ellipsoid_area": ellipsoid_area, "ee_geodesic_area": r["area_geodesic"],
                    "lon": lon, "lat": lat}


# ----------------------------------------------------------------------------- 6. Landsat grids
AFFINE_IDENTITY = {"elt_0_0": 1.0, "elt_0_1": 0.0, "elt_0_2": 0.0,
                   "elt_1_0": 0.0, "elt_1_1": 1.0, "elt_1_2": 0.0}


def parse_affine(wkt):
    """Parse an Earth Engine transform WKT (PARAM_MT["Affine", ...]); omitted elements keep their
    identity values. Returns (xScale, xShear, xTranslation, yShear, yScale, yTranslation)."""
    if not wkt.startswith('PARAM_MT["Affine"'):
        stop(f"Unexpected (non-affine) native transform: {wkt[:80]}")
    p = dict(AFFINE_IDENTITY)
    p.update((k, float(v)) for k, v in re.findall(r'"(elt_[01]_[012])",\s*([-+0-9.Ee]+)', wkt))
    return p["elt_0_0"], p["elt_0_1"], p["elt_0_2"], p["elt_1_0"], p["elt_1_1"], p["elt_1_2"]


def scene_grids(bands):
    """Server-side mapper: WRS path/row plus the native (crs, transform) of every checked band."""
    def describe(img):
        grids = [ee.List([img.select(b).projection().crs(), img.select(b).projection().transform()])
                 for b in bands]
        return ee.Feature(None, {"path": img.get("WRS_PATH"), "row": img.get("WRS_ROW"),
                                 "grids": ee.List(grids)})
    return describe


def join_values(values):
    return "|".join(sorted(f"{v:g}" if isinstance(v, float) else str(v) for v in values)) or "-"


def verify_landsat_alignment(aoi_ee, overwrite):
    print("\n[6/6] Earth Engine: native grid of every Landsat scene covering the AOI")
    table = []
    for period, cid, start, end, bands in LANDSAT_SETS:
        fc = ee.ImageCollection(cid).filterBounds(aoi_ee).filterDate(start, end) \
               .map(scene_grids(bands))
        r = ee.Dictionary({"path": fc.aggregate_array("path"), "row": fc.aggregate_array("row"),
                           "grids": fc.aggregate_array("grids")}).getInfo()
        crs_set, pixel_set, x_off, y_off = set(), set(), set(), set()
        for scene in r["grids"]:
            for crs, wkt in scene:
                x_scale, x_shear, x0, y_shear, y_scale, y0 = parse_affine(wkt)
                crs_set.add(crs)
                pixel_set.add((x_scale, x_shear, y_shear, y_scale))
                x_off.add(round(x0 % PIXEL, 6))
                y_off.add(round(y0 % PIXEL, 6))
        n = len(r["grids"])
        native_30m = pixel_set == {(PIXEL, 0, 0, -PIXEL)}
        ok = (n > 0 and crs_set == {CRS} and native_30m
              and x_off == {GRID_OFFSET} and y_off == {GRID_OFFSET})
        path_rows = " ".join(sorted({f"{p:03d}/{w:03d}" for p, w in zip(r["path"], r["row"])}))
        table.append([period, cid, n, path_rows or "-", n * len(bands), join_values(crs_set),
                      "30" if native_30m else join_values({str(p) for p in pixel_set}),
                      join_values(x_off), join_values(y_off), "PASS" if ok else "FAIL"])

    print(f"  {'period':<6}  {'collection':<22}  {'n_scenes':>8}  {'path/row':<15}  "
          f"{'band grids':>10}  {'crs':<10}  {'pixel_m':>7}  {'x0 mod 30':>9}  "
          f"{'y0 mod 30':>9}  result")
    for row in table:
        print(f"  {row[0]:<6}  {row[1]:<22}  {row[2]:>8}  {row[3]:<15}  {row[4]:>10}  "
              f"{row[5]:<10}  {row[6]:>7}  {row[7]:>9}  {row[8]:>9}  {row[9]}")
    header = ["period", "collection", "n_scenes", "path_rows", "band_grids_checked", "crs",
              "pixel_m", "x_offset_mod30", "y_offset_mod30", "result"]
    write_text_guarded(LANDSAT_CSV, csv_text(header, table), overwrite)
    if any(row[-1] != "PASS" for row in table):
        stop("Some Landsat scenes are not natively on the master grid; grid_config.json NOT written.")
    print(f"  all {sum(row[2] for row in table)} scenes / {sum(row[4] for row in table)} band grids "
          f"are {CRS}, 30 m, edges at 15 m offsets -> identical to the master grid lattice")


# ----------------------------------------------------------------------------- outputs
def save_grid_and_summary(grid, aoi, info, overwrite):
    print("\nSaving grid definition and summary (all checks passed)")
    write_text_guarded(GRID_JSON, json.dumps(grid, indent=2) + "\n", overwrite)
    b = grid["bounds"]
    rows = [
        ("crs", grid["crs"], ""),
        ("pixel_size", PIXEL, "m"),
        ("grid_alignment", "native Landsat C2 grid (edges at 30k+15 m; centres at 30k m)", ""),
        ("grid_ncols", grid["ncols"], "pixels"),
        ("grid_nrows", grid["nrows"], "pixels"),
        ("grid_cells", grid["ncols"] * grid["nrows"], "pixels"),
        ("grid_xmin", b["xmin"], "m"),
        ("grid_ymin", b["ymin"], "m"),
        ("grid_xmax", b["xmax"], "m"),
        ("grid_ymax", b["ymax"], "m"),
        ("grid_area", f"{(b['xmax'] - b['xmin']) * (b['ymax'] - b['ymin']) / 1e6:.4f}", "km2"),
        ("aoi_area_planar_utm", f"{aoi.area / 1e6:.4f}", "km2"),
        ("aoi_perimeter_planar_utm", f"{aoi.length / 1e3:.3f}", "km"),
        ("aoi_area_wgs84_ellipsoid", f"{info['ellipsoid_area'] / 1e6:.4f}", "km2"),
        ("aoi_area_ee_geodesic", f"{info['ee_geodesic_area'] / 1e6:.4f}", "km2"),
        ("aoi_centroid_lat", f"{info['lat']:.5f}", "deg N"),
        ("aoi_centroid_lon", f"{info['lon']:.5f}", "deg E"),
        ("ee_aoi_roundtrip_check", "PASS", ""),
        ("landsat_native_grid_check", "PASS", ""),
    ]
    write_text_guarded(SUMMARY_CSV, csv_text(["parameter", "value", "unit"], rows), overwrite)


def main():
    parser = argparse.ArgumentParser(description="Step 1: project folders, AOI, master 30 m grid.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()

    create_folders()
    aoi = load_aoi()
    grid = build_grid(aoi)
    save_aoi(aoi, args.overwrite)
    aoi_ee, info = verify_aoi_in_earth_engine(aoi)
    verify_landsat_alignment(aoi_ee, args.overwrite)
    save_grid_and_summary(grid, aoi, info, args.overwrite)

    print("\nFINAL MASTER GRID")
    print(f"  AOI area (planar, {CRS}): {aoi.area / 1e6:.4f} km2")
    print(f"  crsTransform: {grid['crsTransform']}")
    print(f"  NCOLS: {grid['ncols']}")
    print(f"  NROWS: {grid['nrows']}")
    print("\nSTEP 1 COMPLETE - all checks passed.")


if __name__ == "__main__":
    main()
