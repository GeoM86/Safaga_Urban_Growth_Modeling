"""
Step 19 - Candidate training seeds for 2014 (same procedure as Step 4; consistency rule, CLAUDE.md).

Safaga Urban Growth Modeling (MSc thesis).

The Step 4 functions are reused unchanged for the logic (Otsu T_ghsl with the 90% block rule, T_s,
T_v, T_w, E_sea, D_ns, T_vis, urban seeds with the 15 m margin, distance / purity strata, sea strata);
only the inputs differ: GHSL epochs 2010 and 2015 with persistence (built in both), the 2014 composite
(Step 18) and 2014 output paths. Functions with hard-coded 2003 labels are re-implemented here with the
same computation.

Outputs:
  2014/candidates_2014.gpkg                         (regenerable, not versioned)
  Tables/19_ghsl_built_fraction_distribution_2014.csv, Tables/19_seed_thresholds_2014.csv,
  Tables/19_threshold_comparison_2014.csv, Tables/19_candidate_counts_2014.csv
  2014/quicklooks/19_threshold_distributions_2014.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/19_seeds_2014.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import pyproj
import rasterio
import shapely

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s4 = load("seeds2003", ROOT / "scripts" / "04_urban_seeds_2003.py")
s18 = load("comp2014", ROOT / "scripts" / "18_composite2014_features.py")   # OLI prepare for build_stack

# ----------------------------------------------------------------------------- 2014 inputs
YEAR = "2014"
s4.EPOCHS = ("2010", "2015")          # GHSL epochs bracketing 2014, persistence required (CLAUDE.md)
E0, E1 = s4.EPOCHS
s4.FEAT_TIF = ROOT / YEAR / "Safaga_feat2014.tif"
s4.CAND_GPKG = ROOT / YEAR / "candidates_2014.gpkg"
s4.QL_DIR = ROOT / YEAR / "quicklooks"
s4.GHSL_CSV = ROOT / "Tables" / "19_ghsl_built_fraction_distribution_2014.csv"
s4.THRESH_CSV = ROOT / "Tables" / "19_seed_thresholds_2014.csv"
s4.COMPARE_CSV = ROOT / "Tables" / "19_threshold_comparison_2014.csv"
s4.COUNTS_CSV = ROOT / "Tables" / "19_candidate_counts_2014.csv"
SCENES_CSV = ROOT / "Tables" / "18_composite2014_scenes.csv"


def fetch_ghsl(aoi):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = s4.fetch_ghsl(aoi)
    print(buf.getvalue().replace("2000 / 2005", f"{E0} / {E1}").rstrip())
    return out


def ghsl_distribution(built, in_aoi, overwrite):
    print(f"\n[2/8] Built-surface fraction of GHSL cells inside the AOI (cell centre in AOI), {E0} / {E1}")
    f = {e: built[e] / s4.CELL ** 2 for e in s4.EPOCHS}
    persistent = np.minimum(f[E0], f[E1])
    rows = []
    for name, v in [(e, f[e][in_aoi]) for e in s4.EPOCHS] + [("persistent", persistent[in_aoi])]:
        counts, _ = np.histogram(v, bins=s4.BINS)
        rows.append([name, int(v.size)] + counts.tolist())
    print(f"  {'epoch':<11}{'cells':>7}  " + "".join(f"{b:>11}" for b in s4.BIN_LABELS))
    for r in rows:
        print(f"  {r[0]:<11}{r[1]:>7}  " + "".join(f"{n:>11}" for n in r[2:]))
    nz = persistent[in_aoi][persistent[in_aoi] > 0]
    print(f"  persistent fraction of the {nz.size} cells > 0: "
          + " | ".join(f"p{q} {np.percentile(nz, q):.3f}" for q in (25, 50, 75, 90, 99)) + f" | max {nz.max():.3f}")
    print(f"  cells with f{E1} < f{E0}: {int((f[E1] < f[E0])[in_aoi].sum())}")
    s4.write_bytes_guarded(s4.GHSL_CSV, s4.csv_bytes(["epoch", "cells"] + s4.BIN_LABELS, rows), overwrite)
    return f, persistent, nz


def full_grid_composite(grid, feat_aoi, aoi_mask):
    """The 2014 composite over the whole master grid (Step 18 functions, same scenes); identical to
    Safaga_feat2014.tif inside the AOI."""
    print(f"\n[3/8] {YEAR} composite over the whole master grid (Step 18 functions, same scenes)")
    groups = {}
    with open(SCENES_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            groups.setdefault(r["date"], []).append((int(r["mosaic_priority"]), r["scene_id"]))
    dates = [(d, [s for _, s in sorted(v, reverse=True)]) for d, v in sorted(groups.items())]
    b = grid["bounds"]
    rect = ee.Geometry.Rectangle([b["xmin"], b["ymin"], b["xmax"], b["ymax"]], grid["crs"], False)
    with contextlib.redirect_stdout(io.StringIO()):
        feat_img, _ = s18.c3.build_stack(dates, rect)
        full = s18.c3.fetch_on_grid(feat_img, grid)
    same = all(np.array_equal(full[i][aoi_mask], feat_aoi[i][aoi_mask]) for i in range(len(full)))
    print(f"  {'PASS' if same else 'FAIL'}  identical to {YEAR}/Safaga_feat{YEAR}.tif inside the AOI (all 12 bands); "
          f"pixels without data in the grid: {int((full == s18.c3.FEAT_NODATA).any(axis=0).sum())}")
    if not same:
        s4.stop("The full-grid composite differs from the approved composite inside the AOI.")
    return {n: full[i].astype("float64") for i, n in enumerate(s4.FEATURES)}


def thresholds(nz, polys, f, pix, shape, overwrite):
    """Step 4 threshold selection (Otsu vs T_ALT with the 90% block rule), epoch-generic keys."""
    print("\n[4/8] Thresholds derived from the data")
    t_otsu = s4.otsu(nz)
    chains = {t: s4.threshold_chain(t, pix) for t in (t_otsu, s4.T_ALT)}
    results = {t: s4.urban_seeds(polys, f, pix, chains[t])[0] for t in chains}
    sp = {t: s4.spread(results[t], pix, shape) for t in chains}
    built_area = (pix[f"f{E0}"] > 0) | (pix[f"f{E1}"] > 0)
    built_blocks = len(set(zip((pix["x"][built_area] // s4.BLOCK_M).astype(int),
                               (pix["y"][built_area] // s4.BLOCK_M).astype(int))))
    retention = sp[s4.T_ALT]["blocks"] / sp[t_otsu]["blocks"]
    t_sel = s4.T_ALT if retention >= s4.MIN_BLOCK_RETENTION else t_otsu
    q_cells = {t: int((pix["in_aoi_cells"] & (f[E0] >= t) & (f[E1] >= t)).sum()) for t in chains}
    rows = [["T_ghsl", round(t_otsu, 4), s4.T_ALT], ["T_s (deg)", *(round(chains[t]["T_s"], 3) for t in chains)],
            ["qualifying GHSL cells (centre in AOI)", *(q_cells[t] for t in chains)],
            ["urban seeds", *(int(results[t].sum()) for t in chains)],
            ["GHSL cells contributing seeds", *(sp[t]["cells"] for t in chains)],
            ["clusters (8-connected)", *(sp[t]["clusters"] for t in chains)],
            ["clusters >= 10 px", *(sp[t]["clusters10"] for t in chains)],
            ["largest cluster (% of seeds)", *(round(100 * sp[t]["largest"] / results[t].sum(), 1) for t in chains)],
            [f"{s4.BLOCK_M // 1000}-km blocks with seeds", *(sp[t]["blocks"] for t in chains)],
            [f"{s4.BLOCK_M // 1000}-km blocks with GHSL built-up", built_blocks, built_blocks],
            ["block retention vs Otsu (%)", 100.0, round(100 * retention, 1)]]
    for name, lo, hi in s4.ZONES:
        zone = (pix["y"] >= lo) & (pix["y"] < hi)
        rows += [[f"{name}: share of GHSL built-up pixels (%)",
                  *(round(100 * (built_area & zone).sum() / built_area.sum(), 1) for _ in chains)],
                 [f"{name}: urban seeds", *(sp[t]["zones"][name] for t in chains)],
                 [f"{name}: share of urban seeds (%)", *(round(100 * sp[t]["zones"][name] / results[t].sum(), 1)
                                                        for t in chains)]]
    rows.append(["selected", *("yes" if t == t_sel else "no" for t in chains)])
    print(f"    {'metric':<44}{'Otsu':>10}{'alt':>10}")
    for r in rows:
        print(f"    {r[0]:<44}{r[1]!s:>10}{r[2]!s:>10}")
    print(f"  rule: the alternative is adopted only if it keeps >= {100 * s4.MIN_BLOCK_RETENTION:.0f}% of the urban "
          f"blocks -> {sp[s4.T_ALT]['blocks']}/{sp[t_otsu]['blocks']} = {100 * retention:.0f}% -> T_ghsl = {t_sel:.4f}")
    s4.write_bytes_guarded(s4.COMPARE_CSV, s4.csv_bytes(["metric", f"T_otsu={t_otsu:.4f}", f"T_alt={s4.T_ALT}"], rows),
                           overwrite)
    return chains[t_sel], built_area


def save_candidates(labels, pix, masks, sea, full, grid, overwrite):
    print("\n[6/8] Candidate GeoPackage")
    cls = {key: c for key, c, _ in s4.STRATA}
    sel = labels != ""
    parts = [{"stratum": labels[sel], "in_aoi": np.ones(sel.sum(), int), "row": pix["row"][sel],
              "col": pix["col"][sel], "fa": pix[f"f{E0}"][sel], "fb": pix[f"f{E1}"][sel], "dist": pix["dist"][sel]}]
    for key in s4.SEA_STRATA:
        r, c = np.nonzero(masks[key])
        parts.append({"stratum": np.full(r.size, key, dtype=object), "in_aoi": np.zeros(r.size, int), "row": r,
                      "col": c, "fa": np.full(r.size, np.nan), "fb": np.full(r.size, np.nan),
                      "dist": np.full(r.size, np.nan)})
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    rows, cols = data["row"], data["col"]
    water_like = np.isin(data["stratum"], ("water_aoi",) + s4.SEA_STRATA)
    table = {"class": [cls[s] for s in data["stratum"]], "stratum": data["stratum"], "in_aoi": data["in_aoi"],
             "row": rows, "col": cols, f"ghsl_f{E0}": np.round(data["fa"], 4), f"ghsl_f{E1}": np.round(data["fb"], 4),
             "dist_built_m": np.round(data["dist"], 1),
             "dist_land_m": np.where(water_like, np.round(sea["d_land"][rows, cols], 1), np.nan)}
    table.update({n: np.round(full[n][rows, cols], 6) for n in s4.FEATURES})
    x = grid["bounds"]["xmin"] + (cols + 0.5) * s4.PIXEL
    y = grid["bounds"]["ymax"] - (rows + 0.5) * s4.PIXEL
    gdf = gpd.GeoDataFrame(table, geometry=gpd.points_from_xy(x, y), crs="EPSG:32636")
    if s4.CAND_GPKG.exists():
        old = gpd.read_file(s4.CAND_GPKG)
        if (len(old) == len(gdf) and list(old.columns) == list(gdf.columns)
                and all(np.array_equal(old[c].to_numpy(), gdf[c].to_numpy(), equal_nan=old[c].dtype.kind == "f")
                        for c in gdf.columns if c != "geometry")):
            print(f"  unchanged (identical candidates exist): {s4.rel(s4.CAND_GPKG)}")
            return
        if not overwrite:
            s4.stop(f"{s4.rel(s4.CAND_GPKG)} exists and differs; NOT overwritten (use --overwrite).")
        s4.CAND_GPKG.unlink()
    gdf.to_file(s4.CAND_GPKG, layer=f"candidates_{YEAR}", driver="GPKG")
    print(f"  saved: {s4.rel(s4.CAND_GPKG)} ({len(gdf):,} points)")


def figure_distributions(nz, pix, th, sea, aoi_mask, overwrite):
    import matplotlib.pyplot as plt
    print("\n[7/8] Distribution figure (threshold justification)")
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.6), dpi=150, facecolor=s4.SURFACE)
    ref, water = th["ref"], th["water_aoi_all"]
    aoi_water = sea["water"] & aoi_mask
    s4.hist_panel(axes[0, 0], nz, np.arange(0, 0.875, 0.025), th["T_ghsl"], f"T = {th['T_ghsl']:.3f}",
                  f"persistent built-surface fraction min(f{E0}, f{E1})", f"GHSL cells > 0 in the AOI (n = {nz.size:,})",
                  ylabel="cells")
    s4.hist_panel(axes[0, 1], pix["Slope"][th["built_px"]], 60, th["T_s"], f"p99 = {th['T_s']:.2f} deg",
                  "slope (deg)", f"Slope in persistent built cells (n = {th['built_px'].sum():,})")
    s4.hist_panel(axes[0, 2], pix["NDVI"][ref], 60, th["T_v"], f"max = {th['T_v']:.3f}", "NDVI",
                  f"NDVI of bare steep terrain (n = {ref.sum():,})")
    s4.hist_panel(axes[1, 0], pix["MNDWI"][ref], 60, th["T_w"], f"max = {th['T_w']:.3f}", "MNDWI",
                  f"MNDWI of bare steep terrain (n = {ref.sum():,})")
    s4.hist_panel(axes[1, 1], pix["Elevation"][water], 12, th["E_sea"], f"max = {th['E_sea']:.2f} m",
                  "SRTM elevation (m)", f"Elevation of AOI water pixels (n = {water.sum()})")
    s4.hist_panel(axes[1, 2], sea["vis"][sea["beyond"]], 60, sea["T_vis"], f"Otsu = {sea['T_vis']:.3f}",
                  "(B1 + B2) / 2 reflectance", f"Pure sea pixels beyond {sea['D_ns']:.0f} m (n = {sea['beyond'].sum():,})")
    fig.suptitle(f"Safaga {YEAR} - threshold distributions (GHSL {E0} / {E1}, {YEAR} composite)", x=0.01, ha="left",
                 color=s4.INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    s4.write_bytes_guarded(s4.QL_DIR / f"19_threshold_distributions_{YEAR}.png", s4.png_bytes(fig), overwrite)


def main():
    parser = argparse.ArgumentParser(description="Step 19: candidate seeds for 2014.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(s4.GRID_JSON.read_text(encoding="utf-8"))
    aoi = gpd.read_file(s4.AOI_GPKG).geometry.iloc[0]
    with rasterio.open(s4.FEAT_TIF) as src:
        feat_aoi, nodata = src.read(), src.nodata
        if list(src.descriptions) != s4.FEATURES:
            s4.stop("Unexpected band order in Safaga_feat2014.tif.")
    aoi_mask = feat_aoi[0] != nodata
    try:
        ee.Initialize(project=s4.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        s4.stop(f"Earth Engine initialization failed: {exc}")

    built, window, moll = fetch_ghsl(aoi)
    polys, to_utm = s4.cell_polygons(window, moll)
    x0, y1, ncol, nrow = window
    cx, cy = np.meshgrid(x0 + (np.arange(ncol) + 0.5) * s4.CELL, y1 - (np.arange(nrow) + 0.5) * s4.CELL)
    in_aoi_cells = shapely.contains_xy(aoi, *to_utm.transform(cx, cy))
    f, persistent, nz = ghsl_distribution(built, in_aoi_cells, args.overwrite)
    full = full_grid_composite(grid, feat_aoi, aoi_mask)

    rows, cols = np.nonzero(aoi_mask)
    x = grid["bounds"]["xmin"] + (cols + 0.5) * s4.PIXEL
    y = grid["bounds"]["ymax"] - (rows + 0.5) * s4.PIXEL
    mx, my = pyproj.Transformer.from_crs(32636, moll, always_xy=True).transform(x, y)
    ci, ri = np.floor((mx - x0) / s4.CELL).astype(int), np.floor((y1 - my) / s4.CELL).astype(int)
    boxes = shapely.box(x - s4.PIXEL / 2, y - s4.PIXEL / 2, x + s4.PIXEL / 2, y + s4.PIXEL / 2)
    built_any = (f[E0] > 0) | (f[E1] > 0)
    pairs, d = shapely.STRtree(polys[built_any]).query_nearest(boxes, return_distance=True, all_matches=False)
    dist = np.full(rows.size, np.nan)
    dist[pairs[0]] = d
    if np.isnan(dist).any():
        s4.stop("Distance to the nearest built cell is missing for some pixels.")
    pix = {"n": rows.size, "row": rows, "col": cols, "x": x, "y": y, "ri": ri, "ci": ci, "boxes": boxes,
           "dist": dist, f"f{E0}": f[E0][ri, ci], f"f{E1}": f[E1][ri, ci], "f_persistent": persistent[ri, ci],
           "in_aoi_cells": in_aoi_cells}
    pix.update({n: full[n][aoi_mask] for n in s4.FEATURES})

    th, _ = thresholds(nz, polys, f, pix, aoi_mask.shape, args.overwrite)
    masks, sea = s4.sea_and_purity(th, full, aoi_mask)
    sea["aoi"] = aoi_mask
    print("\n  thresholds:")
    s4.save_thresholds(th, sea, int(nz.size), args.overwrite)
    labels, _ = s4.candidates(polys, f, pix, th, masks, aoi_mask, args.overwrite)
    save_candidates(labels, pix, masks, sea, full, grid, args.overwrite)
    s4.QL_DIR.mkdir(exist_ok=True)
    figure_distributions(nz, pix, th, sea, aoi_mask, args.overwrite)
    print("\nSTEP 19 COMPLETE (candidate seeds 2014; no thinning, no final samples).")


if __name__ == "__main__":
    main()
