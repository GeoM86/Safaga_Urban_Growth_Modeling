"""
Step 4 - Candidate training seeds for 2003. Candidates only: no thinning, no final samples, no
classification.

Safaga Urban Growth Modeling (MSc thesis).

Urban candidates (class 1) come from GHSL (JRC/GHSL/P2023A/GHS_BUILT_S, epochs 2000 and 2005 only,
CLAUDE.md rule 5); non-urban candidates (class 0) from strata of the 2003 composite. Every threshold
is computed from the data in this script:

  T_ghsl  Otsu (1979) threshold of the persistent built-surface fraction min(f2000, f2005) over AOI
          cells with built surface > 0. The stricter alternative T_ALT is adopted only if it keeps
          >= 90% of the 1-km UTM blocks that contain urban seeds at the Otsu threshold.
  T_s     99th percentile of slope of the pixels in persistent built cells (f >= T_ghsl).
  T_v     maximum NDVI of bare steep terrain (slope > T_s, >= FAR_M from any GHSL built cell).
  T_w     maximum MNDWI of the same bare-rock reference.
  E_sea   maximum SRTM elevation of AOI water pixels (MNDWI > T_w, slope <= T_s).
  D_ns    maximum distance to land of AOI water pixels: the near-shore band of the sea.
  T_vis   Otsu threshold of blue-green reflectance (B1 + B2) / 2 of pure sea pixels beyond D_ns:
          optically shallow (bright bottom) vs optically deep (dark) water.

Strata
  urban              pixel square + MARGIN_M inside the union of persistent built cells;
                     slope <= T_s, NDVI <= T_v, MNDWI <= T_w
  desert_bare        flat (slope <= T_s), above E_sea, not water/vegetation  } >= FAR_M from any
  rock_mountain      slope > T_s, NDVI <= T_v, MNDWI <= T_w                   } GHSL cell built in
  sabkha             flat coastal land at or below E_sea, not water/vegetation } 2000 or 2005
  vegetation_garden  3x3 spectral purity: pixel and its 8 neighbours flat with NDVI > T_v
                     (replaces the distance rule: all gardens lie inside resorts)
  water_aoi          3x3 MNDWI purity inside the AOI
  sea_nearshore / sea_shallow / sea_deep
                     3x3-pure sea-level water inside the master grid but outside the AOI, split by
                     D_ns and T_vis. Training only: classification and all statistics stay AOI-only.
Sea pixels take their features from the same 2003 composite, computed over the whole master grid with
the Step 3 functions; inside the AOI it is checked to be identical to 2003/Safaga_feat2003.tif.

Outputs:
  2003/candidates_2003.gpkg                      candidate pixel centres with all 12 features
                                                 (regenerable, not versioned)
  Tables/04_ghsl_built_fraction_distribution.csv
  Tables/04_seed_thresholds.csv
  Tables/04_threshold_comparison.csv             T_ghsl Otsu vs T_ALT: counts and spatial spread
  Tables/04_candidate_counts.csv                 counts, urban funnel, sensitivity
  2003/quicklooks/04_*.png                       distributions with thresholds; candidates
                                                 (regenerable, not versioned)

Run:  C:/Users/DELL/anaconda3/python.exe scripts/04_urban_seeds_2003.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
import sys
from pathlib import Path

import ee
import geopandas as gpd
import matplotlib
import numpy as np
import pyproj
import rasterio
import shapely
from scipy.ndimage import binary_erosion, distance_transform_edt, label

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402  (backend must be set first)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "Model" / "grid_config.json"
FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
AOI_GPKG = ROOT / "AOI" / "Safaga_AOI_dissolved_32636.gpkg"
STEP3 = ROOT / "scripts" / "03_composite2003_features.py"
SCENES_CSV = ROOT / "Tables" / "03_composite2003_scenes.csv"
CAND_GPKG = ROOT / "2003" / "candidates_2003.gpkg"
QL_DIR = ROOT / "2003" / "quicklooks"
GHSL_CSV = ROOT / "Tables" / "04_ghsl_built_fraction_distribution.csv"
THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
COMPARE_CSV = ROOT / "Tables" / "04_threshold_comparison.csv"
COUNTS_CSV = ROOT / "Tables" / "04_candidate_counts.csv"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"

GHSL_ID = "JRC/GHSL/P2023A/GHS_BUILT_S"
EPOCHS = ("2000", "2005")   # the GHSL epochs bracketing 2003; no later epochs (CLAUDE.md rule 5)
CELL = 100                  # m; GHSL native cell (World Mollweide, equal-area: 10,000 m2)
PIXEL = 30
# Margin around each urban pixel: >= the Landsat C2 Tier-1 geolocation requirement (RMSE <= 12 m)
# and = half a pixel, so a GHSL-Landsat misregistration cannot move the pixel out of the built area.
MARGIN_M = 15
# Distance-based non-urban strata: >= one full GHSL cell (100 m) from any built cell; this exceeds
# the TM adjacency/PSF reach (1-2 pixels) plus geolocation error, so no built surface can leak in.
FAR_M = 100
WINDOW_BUFFER_M = 500       # GHSL window around the AOI: > largest distance tested + one cell
# Threshold selection rule (user decision): the stricter T_ALT replaces the Otsu threshold only if it
# keeps >= 90% of the 1-km UTM blocks (the spatial CV block size) that contain urban seeds at Otsu.
T_ALT = 0.3
MIN_BLOCK_RETENTION = 0.90
BLOCK_M = 1000
# Built-up zones along the coast (UTM northing, m), used to describe the spread of urban seeds and,
# in Step 5, to stratify the final urban samples.
ZONES = (("South", -math.inf, 2956000.0), ("City", 2956000.0, 2962000.0),
         ("North-resorts", 2962000.0, math.inf))
SENS_T = (0.1, 0.3, 0.4, 0.5)
SENS_D = (200, 300)
BINS = [0, 1e-9, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0001]
BIN_LABELS = ["0", "(0,0.05]", "(0.05,0.1]", "(0.1,0.2]", "(0.2,0.3]", "(0.3,0.4]", "(0.4,0.5]",
              "(0.5,0.6]", "(0.6,0.75]", "(0.75,1]"]
STRATA = [("urban", 1, "Urban seeds"), ("desert_bare", 0, "Desert / bare soil"),
          ("rock_mountain", 0, "Rock / mountains"), ("sabkha", 0, "Sabkha (coastal flat)"),
          ("vegetation_garden", 0, "Gardens (3x3 pure)"), ("water_aoi", 0, "Water in AOI (3x3)"),
          ("sea_nearshore", 0, "Sea near-shore*"), ("sea_shallow", 0, "Sea shallow*"),
          ("sea_deep", 0, "Sea deep*")]
DISTANCE_STRATA = ("desert_bare", "rock_mountain", "sabkha")
SEA_STRATA = ("sea_nearshore", "sea_shallow", "sea_deep")
FEATURES = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7", "NDVI", "NDBI", "MNDWI", "BSI",
            "Slope", "Elevation"]
PURE = np.ones((3, 3), bool)   # 3x3 neighbourhood for spectral purity

# Display (dataviz reference palette): one series per panel -> slot-1 blue bars, neutral inks.
SURFACE, INK, INK2, MUTED, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
BAR, HIGHLIGHT = "#2a78d6", "#e34948"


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


def otsu(values, bins=512):
    """Otsu (1979): threshold maximising the between-class variance of the histogram."""
    hist, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    s = np.cumsum(hist * centres)
    between = w0 * w1 * (s / np.maximum(w0, 1) - (s[-1] - s) / np.maximum(w1, 1)) ** 2
    return float(edges[np.argmax(between[:-1]) + 1])


# ----------------------------------------------------------------------------- 1. GHSL
def fetch_ghsl(aoi):
    print("[1/8] GHSL built surface 2000 / 2005 on its native grid (no resampling)")
    first = ee.Image(f"{GHSL_ID}/{EPOCHS[0]}").select("built_surface")
    proj = first.projection().getInfo()
    wkt, t = proj["wkt"], proj["transform"]
    if (t[0], t[4]) != (CELL, -CELL):
        stop(f"Unexpected GHSL cell size: {t}")
    moll = pyproj.CRS.from_wkt(wkt)
    to_moll = pyproj.Transformer.from_crs(32636, moll, always_xy=True)
    xs, ys = aoi.buffer(WINDOW_BUFFER_M).exterior.coords.xy
    wx, wy = to_moll.transform(np.asarray(xs), np.asarray(ys))
    x0 = math.floor((min(wx) - t[2]) / CELL) * CELL + t[2]
    x1 = math.ceil((max(wx) - t[2]) / CELL) * CELL + t[2]
    y1 = t[5] - math.floor((t[5] - max(wy)) / CELL) * CELL
    y0 = t[5] - math.ceil((t[5] - min(wy)) / CELL) * CELL
    ncol, nrow = round((x1 - x0) / CELL), round((y1 - y0) / CELL)
    stack = ee.Image.cat([ee.Image(f"{GHSL_ID}/{e}").select("built_surface").rename(f"b{e}")
                          for e in EPOCHS]).unmask(0)
    # Earth Engine cannot write GeoTIFF in this Mollweide WKT, so the same grid is fetched as NPY.
    data = ee.data.computePixels({
        "expression": stack, "fileFormat": "NPY",
        "grid": {"dimensions": {"width": ncol, "height": nrow},
                 "affineTransform": {"scaleX": CELL, "shearX": 0, "translateX": x0,
                                     "shearY": 0, "scaleY": -CELL, "translateY": y1},
                 "crsWkt": wkt}})
    arr = np.load(io.BytesIO(data))
    built = {e: arr[f"b{e}"].astype("float64") for e in EPOCHS}
    # Alignment check: one cell of the array against Earth Engine's own value at its centre.
    r, c = np.unravel_index(np.argmax(built[EPOCHS[0]]), built[EPOCHS[0]].shape)
    centre = ee.Geometry.Point([x0 + (c + 0.5) * CELL, y1 - (r + 0.5) * CELL], ee.Projection(wkt))
    sample = first.reduceRegion(ee.Reducer.first(), centre, crs=ee.Projection(wkt),
                                crsTransform=t).getInfo()["built_surface"]
    ok = sample == built[EPOCHS[0]][r, c]
    print(f"  World Mollweide, {CELL} m cells; window {ncol} x {nrow} cells (AOI + {WINDOW_BUFFER_M} m)")
    print(f"  {'PASS' if ok else 'FAIL'}  alignment: array cell = {built[EPOCHS[0]][r, c]:.0f} m2, "
          f"Earth Engine at its centre = {sample} m2")
    if not ok:
        stop("GHSL array is not aligned with the native grid.")
    return built, (x0, y1, ncol, nrow), moll


def cell_polygons(window, moll):
    """GHSL cells as polygons in EPSG:32636 (corners transformed exactly from Mollweide)."""
    x0, y1, ncol, nrow = window
    to_utm = pyproj.Transformer.from_crs(moll, 32636, always_xy=True)
    gx, gy = np.meshgrid(x0 + np.arange(ncol + 1) * CELL, y1 - np.arange(nrow + 1) * CELL)
    ux, uy = to_utm.transform(gx, gy)
    corners = [(slice(None, -1), slice(None, -1)), (slice(None, -1), slice(1, None)),
               (slice(1, None), slice(1, None)), (slice(1, None), slice(None, -1)),
               (slice(None, -1), slice(None, -1))]
    ring = np.stack([np.stack([ux[a, b] for a, b in corners], -1),
                     np.stack([uy[a, b] for a, b in corners], -1)], -1)
    return shapely.polygons(ring.reshape(-1, 5, 2)).reshape(nrow, ncol), to_utm


def ghsl_distribution(built, in_aoi, overwrite):
    print("\n[2/8] Built-surface fraction of GHSL cells inside the AOI (cell centre in AOI)")
    f = {e: built[e] / CELL ** 2 for e in EPOCHS}
    persistent = np.minimum(f[EPOCHS[0]], f[EPOCHS[1]])
    rows = []
    for name, v in [(e, f[e][in_aoi]) for e in EPOCHS] + [("persistent", persistent[in_aoi])]:
        counts, _ = np.histogram(v, bins=BINS)
        rows.append([name, int(v.size)] + counts.tolist())
    print(f"  {'epoch':<11}{'cells':>7}  " + "".join(f"{b:>11}" for b in BIN_LABELS))
    for r in rows:
        print(f"  {r[0]:<11}{r[1]:>7}  " + "".join(f"{n:>11}" for n in r[2:]))
    nz = persistent[in_aoi][persistent[in_aoi] > 0]
    decreasing = int((f[EPOCHS[1]] < f[EPOCHS[0]])[in_aoi].sum())
    print(f"  persistent fraction of the {nz.size} cells > 0: "
          + " | ".join(f"p{q} {np.percentile(nz, q):.3f}" for q in (25, 50, 75, 90, 99))
          + f" | max {nz.max():.3f}")
    print(f"  cells with f2005 < f2000: {decreasing} (GHSL is non-decreasing here, so persistence "
          "= built in 2000)")
    write_bytes_guarded(GHSL_CSV, csv_bytes(["epoch", "cells"] + BIN_LABELS, rows), overwrite)
    return f, persistent, nz


# ----------------------------------------------------------------------------- 3. full-grid composite
def full_grid_composite(grid, feat_aoi, aoi_mask):
    """The 2003 composite over the whole master grid (for sea samples outside the AOI), built with the
    Step 3 functions and the approved Step 3 scene table; identical to Safaga_feat2003.tif in the AOI."""
    print("\n[3/8] 2003 composite over the whole master grid (Step 3 functions, same scenes)")
    spec = importlib.util.spec_from_file_location("step3", STEP3)
    step3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step3)
    groups = {}
    with open(SCENES_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            groups.setdefault(r["date"], []).append((int(r["mosaic_priority"]), r["scene_id"]))
    dates = [(d, [s for _, s in sorted(v, reverse=True)]) for d, v in sorted(groups.items())]
    b = grid["bounds"]
    rect = ee.Geometry.Rectangle([b["xmin"], b["ymin"], b["xmax"], b["ymax"]], grid["crs"], False)
    with contextlib.redirect_stdout(io.StringIO()):   # Step 3's own progress lines
        feat_img, _ = step3.build_stack(dates, rect)
    full = step3.fetch_on_grid(feat_img, grid)
    same = all(np.array_equal(full[i][aoi_mask], feat_aoi[i][aoi_mask]) for i in range(len(full)))
    gaps = int((full == step3.FEAT_NODATA).any(axis=0).sum())
    print(f"  {'PASS' if same else 'FAIL'}  identical to 2003/Safaga_feat2003.tif inside the AOI "
          f"(all 12 bands); pixels without data in the grid: {gaps}")
    if not same:
        stop("The full-grid composite differs from the approved composite inside the AOI.")
    return {n: full[i].astype("float64") for i, n in enumerate(FEATURES)}


# ----------------------------------------------------------------------------- 4. thresholds
def threshold_chain(t_ghsl, pix):
    """T_s, T_v, T_w and E_sea for a given T_ghsl (all from reference populations)."""
    built_px = pix["f_persistent"] >= t_ghsl
    t_s = float(np.percentile(pix["Slope"][built_px], 99))
    ref = (pix["Slope"] > t_s) & (pix["dist"] >= FAR_M)
    t_v, t_w = float(pix["NDVI"][ref].max()), float(pix["MNDWI"][ref].max())
    water = (pix["MNDWI"] > t_w) & (pix["Slope"] <= t_s)
    if not water.any():
        stop("No water pixels in the AOI: the sea-level band cannot be derived.")
    return {"T_ghsl": t_ghsl, "T_s": t_s, "T_v": t_v, "T_w": t_w,
            "E_sea": float(pix["Elevation"][water].max()), "ref": ref, "built_px": built_px,
            "water_aoi_all": water}


def urban_seeds(polys, f, pix, th):
    """Pixels whose square, enlarged by MARGIN_M, lies inside the union of persistent built cells,
    then the terrain / vegetation / water constraints."""
    qualifying = (f[EPOCHS[0]] >= th["T_ghsl"]) & (f[EPOCHS[1]] >= th["T_ghsl"])
    region = shapely.union_all(polys[qualifying]).buffer(-MARGIN_M)
    shapely.prepare(region)
    inside = shapely.contains(region, pix["boxes"])
    steps = [("pixel centre in a persistent built cell", pix["f_persistent"] >= th["T_ghsl"]),
             (f"square + {MARGIN_M} m inside persistent built cells", inside)]
    keep = inside
    for lab, cond in ((f"slope <= T_s ({th['T_s']:.2f} deg)", pix["Slope"] <= th["T_s"]),
                      (f"NDVI <= T_v ({th['T_v']:.3f})", pix["NDVI"] <= th["T_v"]),
                      (f"MNDWI <= T_w ({th['T_w']:.3f})", pix["MNDWI"] <= th["T_w"])):
        keep = keep & cond
        steps.append((lab, keep))
    return keep, steps


def spread(urban, pix, shape):
    """Spatial spread of urban seeds: GHSL cells, 8-connected clusters, 1-km blocks, zones."""
    grid_seeds = np.zeros(shape, bool)
    grid_seeds[pix["row"][urban], pix["col"][urban]] = True
    labels, n_clusters = label(grid_seeds, structure=PURE)
    sizes = np.bincount(labels.ravel())[1:]
    blocks = set(zip((pix["x"][urban] // BLOCK_M).astype(int), (pix["y"][urban] // BLOCK_M).astype(int)))
    zones = {name: int((urban & (pix["y"] >= lo) & (pix["y"] < hi)).sum()) for name, lo, hi in ZONES}
    return {"cells": len(set(zip(pix["ri"][urban], pix["ci"][urban]))), "clusters": int(n_clusters),
            "clusters10": int((sizes >= 10).sum()), "largest": int(sizes.max()) if sizes.size else 0,
            "blocks": len(blocks), "zones": zones}


def thresholds(nz, polys, f, pix, shape, overwrite):
    print("\n[4/8] Thresholds derived from the data")
    t_otsu = otsu(nz)
    chains = {t: threshold_chain(t, pix) for t in (t_otsu, T_ALT)}
    results = {t: urban_seeds(polys, f, pix, chains[t])[0] for t in chains}
    sp = {t: spread(results[t], pix, shape) for t in chains}
    built_area = (pix["f2000"] > 0) | (pix["f2005"] > 0)
    built_blocks = len(set(zip((pix["x"][built_area] // BLOCK_M).astype(int),
                               (pix["y"][built_area] // BLOCK_M).astype(int))))
    retention = sp[T_ALT]["blocks"] / sp[t_otsu]["blocks"]
    t_sel = T_ALT if retention >= MIN_BLOCK_RETENTION else t_otsu
    q_cells = {t: int((pix["in_aoi_cells"] & (f[EPOCHS[0]] >= t) & (f[EPOCHS[1]] >= t)).sum())
               for t in chains}
    rows = [["T_ghsl", round(t_otsu, 4), T_ALT], ["T_s (deg)", *(round(chains[t]["T_s"], 3) for t in chains)],
            ["qualifying GHSL cells (centre in AOI)", *(q_cells[t] for t in chains)],
            ["urban seeds", *(int(results[t].sum()) for t in chains)],
            ["GHSL cells contributing seeds", *(sp[t]["cells"] for t in chains)],
            ["clusters (8-connected)", *(sp[t]["clusters"] for t in chains)],
            ["clusters >= 10 px", *(sp[t]["clusters10"] for t in chains)],
            ["largest cluster (% of seeds)", *(round(100 * sp[t]["largest"] / results[t].sum(), 1)
                                               for t in chains)],
            [f"{BLOCK_M // 1000}-km blocks with seeds", *(sp[t]["blocks"] for t in chains)],
            [f"{BLOCK_M // 1000}-km blocks with GHSL built-up", built_blocks, built_blocks],
            ["block retention vs Otsu (%)", 100.0, round(100 * retention, 1)]]
    for name, lo, hi in ZONES:
        zone = (pix["y"] >= lo) & (pix["y"] < hi)
        rows += [[f"{name}: share of GHSL built-up pixels (%)",
                  *(round(100 * (built_area & zone).sum() / built_area.sum(), 1) for _ in chains)],
                 [f"{name}: urban seeds", *(sp[t]["zones"][name] for t in chains)],
                 [f"{name}: share of urban seeds (%)",
                  *(round(100 * sp[t]["zones"][name] / results[t].sum(), 1) for t in chains)]]
    rows.append(["selected", *("yes" if t == t_sel else "no" for t in chains)])
    print(f"  T_ghsl comparison (Otsu vs stricter alternative; whole threshold chain recomputed):")
    print(f"    {'metric':<44}{'Otsu':>10}{'alt':>10}")
    for r in rows:
        print(f"    {r[0]:<44}{r[1]!s:>10}{r[2]!s:>10}")
    print(f"  rule: the alternative is adopted only if it keeps >= {100 * MIN_BLOCK_RETENTION:.0f}% "
          f"of the urban {BLOCK_M // 1000}-km blocks -> {sp[T_ALT]['blocks']}/{sp[t_otsu]['blocks']} "
          f"= {100 * retention:.0f}% -> T_ghsl = {t_sel:.4f} selected")
    write_bytes_guarded(COMPARE_CSV, csv_bytes(["metric", f"T_otsu={t_otsu:.4f}", f"T_alt={T_ALT}"],
                                               rows), overwrite)
    return chains[t_sel], built_area


def sea_and_purity(th, full, aoi_mask):
    """3x3-pure gardens and water; the sea outside the AOI split into near-shore / shallow / deep."""
    flat = full["Slope"] <= th["T_s"]
    # Water at sea level; inside the AOI also flat (as before), outside the SRTM slope over the sea is
    # noise and is not used.
    water = (full["MNDWI"] > th["T_w"]) & (full["Elevation"] <= th["E_sea"]) & (~aoi_mask | flat)
    pure_water = binary_erosion(water, structure=PURE, border_value=0)
    d_land = distance_transform_edt(water) * PIXEL
    d_ns = float(d_land[water & aoi_mask].max())
    sea = pure_water & ~aoi_mask
    vis = (full["SR_B1"] + full["SR_B2"]) / 2
    beyond = sea & (d_land > d_ns)
    t_vis = otsu(vis[beyond])
    gardens = binary_erosion((full["NDVI"] > th["T_v"]) & flat & ~water & aoi_mask, structure=PURE,
                             border_value=0)
    masks = {"vegetation_garden": gardens, "water_aoi": pure_water & aoi_mask,
             "sea_nearshore": sea & (d_land <= d_ns), "sea_shallow": beyond & (vis >= t_vis),
             "sea_deep": beyond & (vis < t_vis)}
    return masks, {"D_ns": d_ns, "T_vis": t_vis, "d_land": d_land, "vis": vis, "water": water,
                   "beyond": beyond}


def save_thresholds(th, sea, n_nz, overwrite):
    ref, water = th["ref"], th["water_aoi_all"]
    rows = [
        ["T_ghsl", round(th["T_ghsl"], 4), "fraction", "Otsu threshold (kept by the 90% block rule)",
         "persistent built fraction of AOI cells > 0", n_nz],
        ["T_s", round(th["T_s"], 3), "degrees", "99th percentile",
         "slope of pixels in persistent built cells (f >= T_ghsl)", int(th["built_px"].sum())],
        ["T_v", round(th["T_v"], 4), "NDVI", "maximum",
         f"bare steep terrain (slope > T_s, >= {FAR_M} m from built cells)", int(ref.sum())],
        ["T_w", round(th["T_w"], 4), "MNDWI", "maximum",
         f"bare steep terrain (slope > T_s, >= {FAR_M} m from built cells)", int(ref.sum())],
        ["E_sea", round(th["E_sea"], 2), "m (SRTM)", "maximum",
         "elevation of AOI water pixels (MNDWI > T_w, slope <= T_s)", int(water.sum())],
        ["D_ns", round(sea["D_ns"], 1), "m", "maximum",
         "distance to land of AOI water pixels (near-shore band)", int((sea["water"] & sea["aoi"]).sum())],
        ["T_vis", round(sea["T_vis"], 4), "(B1+B2)/2", "Otsu threshold",
         "blue-green reflectance of 3x3-pure sea pixels beyond D_ns", int(sea["beyond"].sum())],
        ["MARGIN_M", MARGIN_M, "m", "fixed: >= Landsat T1 RMSE (12 m), half a pixel", "geometry", ""],
        ["FAR_M", FAR_M, "m", "fixed: one GHSL cell; > TM adjacency + geolocation", "geometry", ""],
        ["PURITY", "3x3", "pixels", "fixed: pixel and its 8 neighbours in the same stratum",
         "gardens, water", ""],
    ]
    for r in rows:
        print(f"  {r[0]:<9}{r[1]!s:>9} {r[2]:<10} {r[3]:<20} {r[4]}" + (f" (n = {r[5]})" if r[5] != "" else ""))
    write_bytes_guarded(THRESH_CSV, csv_bytes(
        ["parameter", "value", "unit", "method", "reference_population", "n_reference"], rows),
        overwrite)


# ----------------------------------------------------------------------------- 5. candidates
def distance_strata(pix, th, far_m):
    far = pix["dist"] >= far_m
    flat = pix["Slope"] <= th["T_s"]
    water = (pix["MNDWI"] > th["T_w"]) & flat
    veg = (pix["NDVI"] > th["T_v"]) & flat & ~water
    low = pix["Elevation"] <= th["E_sea"]
    return {"desert_bare": ~low & flat & ~water & ~veg & far,
            "rock_mountain": ~flat & (pix["NDVI"] <= th["T_v"]) & (pix["MNDWI"] <= th["T_w"]) & far,
            "sabkha": low & flat & ~water & ~veg & far}


def candidates(polys, f, pix, th, masks, aoi_mask, overwrite):
    print("\n[5/8] Candidates")
    urban, steps = urban_seeds(polys, f, pix, th)
    aoi_strata = {"urban": urban, **distance_strata(pix, th, FAR_M),
                  "vegetation_garden": masks["vegetation_garden"][pix["row"], pix["col"]],
                  "water_aoi": masks["water_aoi"][pix["row"], pix["col"]]}
    labels = np.full(pix["n"], "", dtype=object)
    for name, sel in aoi_strata.items():
        if (labels[sel] != "").any():
            stop(f"Stratum {name} overlaps another stratum.")
        labels[sel] = name
    print(f"  urban seeds (class 1), T_ghsl = {th['T_ghsl']:.3f}:")
    rows = []
    for lab, sel in steps:
        print(f"    {lab:<48} {int(sel.sum()):>7,}")
        rows.append(["urban_funnel", lab, "urban", 1, 1, int(sel.sum())])
    counts = {k: int(v.sum()) for k, v in aoi_strata.items()}
    counts.update({k: int(masks[k].sum()) for k in SEA_STRATA})
    sens = {d: distance_strata(pix, th, d) for d in SENS_D}
    print(f"  {'stratum':<26}{'class':>6}{'in AOI':>8}{'n':>10}   rule"
          + "".join(f"{f'>= {d} m':>11}" for d in SENS_D))
    rules = {"urban": "GHSL + margin + constraints", "vegetation_garden": "3x3 purity",
             "water_aoi": "3x3 purity", "sea_nearshore": "3x3 purity, sea", "sea_shallow":
             "3x3 purity, sea", "sea_deep": "3x3 purity, sea"}
    for key, cls, name in STRATA:
        in_aoi = key not in SEA_STRATA
        extra = [int(sens[d][key].sum()) if key in DISTANCE_STRATA else "-" for d in SENS_D]
        rule = rules.get(key, f">= {FAR_M} m from built")
        print(f"  {name:<26}{cls:>6}{'yes' if in_aoi else 'no':>8}{counts[key]:>10,}   {rule:<28}"
              + "".join(f"{e!s:>11}" for e in extra))
        rows.append(["main", f"T_ghsl={th['T_ghsl']:.4f}, FAR_M={FAR_M}", key, cls, int(in_aoi),
                     counts[key]])
        if key in DISTANCE_STRATA:
            rows += [["sensitivity_FAR_M", f"FAR_M={d}", key, cls, 1, int(sens[d][key].sum())]
                     for d in SENS_D]
    n_cls = {c: sum(counts[k] for k, cc, _ in STRATA if cc == c) for c in (0, 1)}
    print(f"  total: class 1 = {n_cls[1]:,} | class 0 = {n_cls[0]:,} "
          f"(of which outside the AOI, sea: {sum(counts[k] for k in SEA_STRATA):,})")
    print("  sensitivity of urban seeds to T_ghsl (threshold chain recomputed):")
    for t in SENS_T:
        n_u = int(urban_seeds(polys, f, pix, threshold_chain(t, pix))[0].sum())
        print(f"    T_ghsl = {t:.1f}: {n_u:>6,} urban seeds")
        rows.append(["sensitivity_T_ghsl", f"T_ghsl={t}", "urban", 1, 1, n_u])
    write_bytes_guarded(COUNTS_CSV, csv_bytes(["analysis", "setting", "stratum", "class", "in_aoi",
                                                "n"], rows), overwrite)
    return labels, counts


# ----------------------------------------------------------------------------- 6. GeoPackage
def save_candidates(labels, pix, masks, sea, full, grid, overwrite):
    print("\n[6/8] Candidate GeoPackage")
    cls = {key: c for key, c, _ in STRATA}
    sel = labels != ""
    parts = [{"stratum": labels[sel], "in_aoi": np.ones(sel.sum(), int), "row": pix["row"][sel],
              "col": pix["col"][sel], "ghsl_f2000": pix["f2000"][sel], "ghsl_f2005": pix["f2005"][sel],
              "dist_built_m": pix["dist"][sel]}]
    for key in SEA_STRATA:
        r, c = np.nonzero(masks[key])
        parts.append({"stratum": np.full(r.size, key, dtype=object), "in_aoi": np.zeros(r.size, int),
                      "row": r, "col": c, "ghsl_f2000": np.full(r.size, np.nan),
                      "ghsl_f2005": np.full(r.size, np.nan), "dist_built_m": np.full(r.size, np.nan)})
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    rows, cols = data["row"], data["col"]
    water_like = np.isin(data["stratum"], ("water_aoi",) + SEA_STRATA)
    table = {"class": [cls[s] for s in data["stratum"]], "stratum": data["stratum"],
             "in_aoi": data["in_aoi"], "row": rows, "col": cols,
             "ghsl_f2000": np.round(data["ghsl_f2000"], 4), "ghsl_f2005": np.round(data["ghsl_f2005"], 4),
             "dist_built_m": np.round(data["dist_built_m"], 1),
             "dist_land_m": np.where(water_like, np.round(sea["d_land"][rows, cols], 1), np.nan)}
    table.update({n: np.round(full[n][rows, cols], 6) for n in FEATURES})
    x = grid["bounds"]["xmin"] + (cols + 0.5) * PIXEL
    y = grid["bounds"]["ymax"] - (rows + 0.5) * PIXEL
    gdf = gpd.GeoDataFrame(table, geometry=gpd.points_from_xy(x, y), crs="EPSG:32636")
    action = "saved"
    if CAND_GPKG.exists():
        old = gpd.read_file(CAND_GPKG)
        if (len(old) == len(gdf) and list(old.columns) == list(gdf.columns)
                and all(np.array_equal(old[c].to_numpy(), gdf[c].to_numpy(), equal_nan=old[c].dtype.kind == "f")
                        for c in gdf.columns if c != "geometry")
                and np.array_equal(old.geometry.x, gdf.geometry.x)
                and np.array_equal(old.geometry.y, gdf.geometry.y)):
            print(f"  unchanged (identical candidates exist): {rel(CAND_GPKG)}")
            return
        if not overwrite:
            stop(f"{rel(CAND_GPKG)} exists and differs from the new result; NOT overwritten. "
                 "Re-run with --overwrite only if replacing it is intended.")
        CAND_GPKG.unlink()
        action = "replaced (--overwrite)"
    gdf.to_file(CAND_GPKG, layer="candidates_2003", driver="GPKG")
    print(f"  {action}: {rel(CAND_GPKG)} (layer 'candidates_2003', {len(gdf):,} points at pixel "
          "centres, EPSG:32636, all 12 features)")


# ----------------------------------------------------------------------------- 7-8. figures
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8,
                     "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK2})


def png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()


def hist_panel(ax, values, bins, threshold, label_text, xlabel, title, ylabel="pixels"):
    ax.set_facecolor(SURFACE)
    ax.hist(values, bins=bins, color=BAR, edgecolor=SURFACE, linewidth=0.4)
    ax.axvline(threshold, color=INK, lw=1)
    ax.annotate(label_text, (threshold, 1), xycoords=("data", "axes fraction"), xytext=(4, -4),
                textcoords="offset points", va="top", color=INK, fontsize=7.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK, fontsize=8.5, fontweight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figures_distributions(nz, pix, th, sea, aoi_mask, overwrite):
    print("\n[7/8] Distribution figures (threshold justification)")
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150, facecolor=SURFACE)
    hist_panel(ax, nz, np.arange(0, 0.875, 0.025), th["T_ghsl"], f"Otsu T = {th['T_ghsl']:.3f}",
               "persistent built-surface fraction min(f2000, f2005)",
               f"GHSL cells inside the AOI with built surface > 0 (n = {nz.size:,}; "
               f"cells = 0 not shown)", ylabel="cells")
    ax.axvline(0.5, color=MUTED, lw=1, ls="--")
    ax.annotate("0.5 = dense-cell built share (Degree of Urbanisation)", (0.5, 0.82),
                xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points",
                color=INK2, fontsize=7)
    write_bytes_guarded(QL_DIR / "04_ghsl_built_fraction.png", png_bytes(fig), overwrite)

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.6), dpi=150, facecolor=SURFACE)
    ref, water = th["ref"], th["water_aoi_all"]
    aoi_water = sea["water"] & aoi_mask
    hist_panel(axes[0, 0], pix["Slope"][th["built_px"]], 60, th["T_s"],
               f"p99 = {th['T_s']:.2f} deg", "slope (deg)",
               f"Slope in persistent built cells (n = {th['built_px'].sum():,})")
    hist_panel(axes[0, 1], pix["NDVI"][ref], 60, th["T_v"], f"max = {th['T_v']:.3f}", "NDVI",
               f"NDVI of bare steep terrain (n = {ref.sum():,})")
    hist_panel(axes[0, 2], pix["MNDWI"][ref], 60, th["T_w"], f"max = {th['T_w']:.3f}", "MNDWI",
               f"MNDWI of bare steep terrain (n = {ref.sum():,})")
    hist_panel(axes[1, 0], pix["Elevation"][water], 12, th["E_sea"], f"max = {th['E_sea']:.2f} m",
               "SRTM elevation (m)", f"Elevation of AOI water pixels (n = {water.sum()})")
    hist_panel(axes[1, 1], sea["d_land"][aoi_water], np.arange(0, 100, 15), sea["D_ns"],
               f"max = {sea['D_ns']:.0f} m", "distance to land (m)",
               f"Distance to land of AOI water pixels (n = {aoi_water.sum()})")
    hist_panel(axes[1, 2], sea["vis"][sea["beyond"]], 60, sea["T_vis"], f"Otsu = {sea['T_vis']:.3f}",
               "(B1 + B2) / 2 reflectance", f"Pure sea pixels beyond {sea['D_ns']:.0f} m "
               f"(n = {sea['beyond'].sum():,})")
    fig.tight_layout()
    write_bytes_guarded(QL_DIR / "04_threshold_distributions.png", png_bytes(fig), overwrite)


def figure_candidates(labels, pix, masks, full, aoi_mask, aoi, grid, overwrite):
    print("\n[8/8] Candidate quicklook over the 2003 true-colour composite (whole master grid)")
    b = grid["bounds"]
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    rgb = []
    for band in ("SR_B3", "SR_B2", "SR_B1"):
        lo, hi = np.percentile(full[band][aoi_mask], (2, 98))   # same stretch as the AOI quicklooks
        rgb.append(np.clip((full[band] - lo) / (hi - lo), 0, 1))
    rgb = np.dstack(rgb)
    fig, axes = plt.subplots(1, len(STRATA), figsize=(19, 7.6), dpi=150, facecolor=SURFACE)
    halo = [pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()]
    for ax, (key, cls, name) in zip(axes, STRATA):
        if key in SEA_STRATA:
            layer = masks[key]
        else:
            layer = np.zeros(aoi_mask.shape, bool)
            sel = labels == key
            layer[pix["row"][sel], pix["col"][sel]] = True
        ax.imshow(rgb, extent=extent, interpolation="nearest")
        ax.imshow(np.ma.masked_where(~layer, np.ones(layer.shape)), extent=extent,
                  cmap=ListedColormap([HIGHLIGHT]), interpolation="nearest")
        n = int(layer.sum())
        if 0 < n < 300:   # make rare candidates findable at this scale
            rr, cc = np.nonzero(layer)
            ax.scatter((b["xmin"] + (cc + 0.5) * PIXEL) / 1e3, (b["ymax"] - (rr + 0.5) * PIXEL) / 1e3,
                       s=28, facecolors="none", edgecolors=HIGHLIGHT, linewidths=0.9)
        for poly in getattr(aoi, "geoms", [aoi]):
            ex, ey = poly.exterior.xy
            ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=INK, lw=0.6, path_effects=halo)
        ax.set_title(f"{name}\nclass {cls}, n = {n:,}", loc="left", color=INK, fontsize=8,
                     fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Safaga 2003 - candidate seeds (not final samples) over the true-colour composite "
                 "(TM B3-B2-B1, 2-98% stretch of the AOI). Line = AOI; * = outside the AOI, "
                 "training only", x=0.01, y=1.0, ha="left", color=INK, fontsize=10)
    fig.subplots_adjust(top=0.88, wspace=0.06)
    write_bytes_guarded(QL_DIR / "04_candidates_2003.png", png_bytes(fig), overwrite)


def main():
    parser = argparse.ArgumentParser(description="Step 4: candidate seeds for 2003.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()

    grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
    aoi = gpd.read_file(AOI_GPKG).geometry.iloc[0]
    with rasterio.open(FEAT_TIF) as src:
        feat_aoi, nodata = src.read(), src.nodata
        if list(src.descriptions) != FEATURES:
            stop("Unexpected band order in Safaga_feat2003.tif.")
    aoi_mask = feat_aoi[0] != nodata
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        stop(f"Earth Engine initialization failed: {exc}")

    built, window, moll = fetch_ghsl(aoi)
    polys, to_utm = cell_polygons(window, moll)
    x0, y1, ncol, nrow = window
    cx, cy = np.meshgrid(x0 + (np.arange(ncol) + 0.5) * CELL, y1 - (np.arange(nrow) + 0.5) * CELL)
    in_aoi_cells = shapely.contains_xy(aoi, *to_utm.transform(cx, cy))
    f, persistent, nz = ghsl_distribution(built, in_aoi_cells, args.overwrite)
    full = full_grid_composite(grid, feat_aoi, aoi_mask)

    # AOI pixels: centre, square, GHSL cell of the centre, distance to the nearest built cell
    rows, cols = np.nonzero(aoi_mask)
    x = grid["bounds"]["xmin"] + (cols + 0.5) * PIXEL
    y = grid["bounds"]["ymax"] - (rows + 0.5) * PIXEL
    mx, my = pyproj.Transformer.from_crs(32636, moll, always_xy=True).transform(x, y)
    ci, ri = np.floor((mx - x0) / CELL).astype(int), np.floor((y1 - my) / CELL).astype(int)
    boxes = shapely.box(x - PIXEL / 2, y - PIXEL / 2, x + PIXEL / 2, y + PIXEL / 2)
    built_any = (f[EPOCHS[0]] > 0) | (f[EPOCHS[1]] > 0)
    pairs, d = shapely.STRtree(polys[built_any]).query_nearest(boxes, return_distance=True,
                                                               all_matches=False)
    dist = np.full(rows.size, np.nan)
    dist[pairs[0]] = d
    if np.isnan(dist).any():
        stop("Distance to the nearest built cell is missing for some pixels.")
    pix = {"n": rows.size, "row": rows, "col": cols, "x": x, "y": y, "ri": ri, "ci": ci,
           "boxes": boxes, "dist": dist, "f2000": f[EPOCHS[0]][ri, ci], "f2005": f[EPOCHS[1]][ri, ci],
           "f_persistent": persistent[ri, ci], "in_aoi_cells": in_aoi_cells}
    pix.update({n: full[n][aoi_mask] for n in FEATURES})

    th, _ = thresholds(nz, polys, f, pix, aoi_mask.shape, args.overwrite)
    masks, sea = sea_and_purity(th, full, aoi_mask)
    sea["aoi"] = aoi_mask
    save_thresholds(th, sea, int(nz.size), args.overwrite)
    labels, _ = candidates(polys, f, pix, th, masks, aoi_mask, args.overwrite)
    save_candidates(labels, pix, masks, sea, full, grid, args.overwrite)
    QL_DIR.mkdir(exist_ok=True)
    figures_distributions(nz, pix, th, sea, aoi_mask, args.overwrite)
    figure_candidates(labels, pix, masks, full, aoi_mask, aoi, grid, args.overwrite)
    print("\nSTEP 4 COMPLETE (candidate seeds only; no thinning, no final samples).")


if __name__ == "__main__":
    main()
