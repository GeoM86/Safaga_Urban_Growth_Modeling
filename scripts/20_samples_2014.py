"""
Step 20 - Training samples for 2014 (same procedure as Steps 5 and 8; consistency rule, CLAUDE.md).

Safaga Urban Growth Modeling (MSc thesis).

  1. Step 5 logic, functions reused unchanged: desert split by albedo Otsu, urban spectral envelope,
     thinning >= 90 m (seed 42), urban 250 by zone in proportion to the GHSL 2010/2015 built-up share
     (shortfall not filled), non-urban total = urban total (water 25, all gardens, land hard negatives
     in proportion to their share inside the urban envelope), global spacing >= 90 m, 1-km blocks in 5
     folds (StratifiedGroupKFold, seed 42).
  2. Step 8 logic: gravel-plain stratum (City zone, flat, not water/vegetation, above E_sea, > 300 m from
     any GHSL 2010/2015 built cell, on the flat plain connected to the City-zone urban seeds); quota =
     its share by the Step 5 envelope rule within the land budget; thinning >= 90 m also from the
     baseline samples; folds: blocks with samples keep their fold, new blocks go to the fold with the
     fewest gravel-plain samples.
No model output is used. The grey-plain points and the review come in Step 21.

Outputs:
  Tables/20_samples_2014.csv, 2014/samples_2014.gpkg, Tables/20_sample_allocation_2014.csv,
  Tables/20_folds_2014.csv, Tables/20_separability_2014.csv,
  Tables/20_gravel_samples_2014.csv, 2014/samples_2014_gravel.gpkg

Run:  C:/Users/DELL/anaconda3/python.exe scripts/20_samples_2014.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from scipy.ndimage import label
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s5 = load("samples2003", ROOT / "scripts" / "05_samples_2003.py")
s19 = load("seeds2014", ROOT / "scripts" / "19_seeds_2014.py")
s4 = s19.s4                                   # Step 4 module with the 2014 inputs set

YEAR = "2014"
s5.CAND_GPKG = s4.CAND_GPKG
s5.FEAT_TIF = s4.FEAT_TIF
s5.SAMPLES_CSV = ROOT / "Tables" / "20_samples_2014.csv"
s5.SAMPLES_GPKG = ROOT / YEAR / "samples_2014.gpkg"
s5.ALLOC_CSV = ROOT / "Tables" / "20_sample_allocation_2014.csv"
s5.FOLDS_CSV = ROOT / "Tables" / "20_folds_2014.csv"
s5.SEP_CSV = ROOT / "Tables" / "20_separability_2014.csv"
GRAVEL_CSV = ROOT / "Tables" / "20_gravel_samples_2014.csv"
GRAVEL_GPKG = ROOT / YEAR / "samples_2014_gravel.gpkg"
FAR_FROM_BUILT_M = 300                        # as in Step 8
CITY = ("City", 2956000.0, 2962000.0)
COLUMNS = ["sample_id", "x", "y", "row", "col", "in_aoi", "class", "stratum", "zone", "block", "fold"]


def load_candidates():
    print(f"[1/7] Candidates ({s4.rel(s4.CAND_GPKG)})")
    cand = gpd.read_file(s4.CAND_GPKG)
    for (cls, stratum), n in cand.groupby(["class", "stratum"]).size().items():
        print(f"  class {cls}  {stratum:<20}{n:>8,}")
    cand["albedo"] = cand[s5.SR].mean(axis=1)
    desert = cand["stratum"] == "desert_bare"
    t_alb = s4.otsu(cand.loc[desert, "albedo"].to_numpy())
    cand.loc[desert, "stratum"] = np.where(cand.loc[desert, "albedo"] >= t_alb, "desert_bright", "desert_dark")
    print(f"  desert split by albedo Otsu = {t_alb:.4f}: bright {int((cand['stratum'] == 'desert_bright').sum()):,} "
          f"| dark {int((cand['stratum'] == 'desert_dark').sum()):,}")
    u = cand.loc[cand["stratum"] == "urban", s5.SPECTRAL].to_numpy()
    mu, inv = u.mean(0), np.linalg.inv(np.cov(u, rowvar=False))
    overlap = {}
    for s, d in cand.groupby("stratum"):
        x = d[s5.SPECTRAL].to_numpy() - mu
        overlap[s] = float(np.mean(np.einsum("ij,jk,ik->i", x, inv, x) <= s5.ENVELOPE_CHI2))
    print("  share inside the urban spectral envelope: "
          + " | ".join(f"{s} {100 * overlap[s]:.1f}%" for s in s5.ORDER if s in overlap))
    return cand, overlap, (mu, inv)


def extract_features(sel, grid):
    print(f"\n[4/7] Features from the {YEAR} composite")
    with rasterio.open(s4.FEAT_TIF) as src:
        feat_aoi, nodata = src.read(), src.nodata
    aoi_mask = feat_aoi[0] != nodata
    with contextlib.redirect_stdout(io.StringIO()):
        full = s19.full_grid_composite(grid, feat_aoi, aoi_mask)
    rows, cols = sel["row"].to_numpy(), sel["col"].to_numpy()
    inside = aoi_mask[rows, cols]
    if not np.array_equal(inside, sel["in_aoi"].to_numpy() == 1):
        s4.stop("in_aoi flag disagrees with the AOI mask.")
    for i, n in enumerate(s4.FEATURES):
        sel[n] = np.where(inside, feat_aoi[i][rows, cols].astype("float64"), full[n][rows, cols])
    gap = max(float(np.max(np.abs(sel[n] - sel[f"{n}_cand"]))) for n in s4.FEATURES)
    print(f"  {int(inside.sum())} samples in the AOI, {int((~inside).sum())} sea samples outside it; "
          f"max |difference| to the candidate values {gap:.1e}")
    if gap > 1e-6:
        s4.stop("Extracted features disagree with the candidate file.")
    return feat_aoi, aoi_mask


def save_gpkg(path, layer, gdf, cols, overwrite):
    if path.exists():
        old = gpd.read_file(path)
        if len(old) == len(gdf) and all(np.array_equal(old[c].to_numpy(), gdf[c].to_numpy()) for c in cols):
            print(f"  unchanged (identical samples exist): {s4.rel(path)}")
            return
        if not overwrite:
            s4.stop(f"{s4.rel(path)} exists and differs; NOT overwritten (use --overwrite).")
        path.unlink()
    gdf.to_file(path, layer=layer, driver="GPKG")
    print(f"  saved: {s4.rel(path)} ({len(gdf)} points)")


def main():
    parser = argparse.ArgumentParser(description="Step 20: training samples for 2014.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(s4.GRID_JSON.read_text(encoding="utf-8"))
    shape = (grid["nrows"], grid["ncols"])
    b = grid["bounds"]
    aoi = gpd.read_file(s4.AOI_GPKG).geometry.iloc[0]
    try:
        ee.Initialize(project=s4.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        s4.stop(f"Earth Engine initialization failed: {exc}")
    comp = {r["metric"]: r for r in csv.DictReader(open(s4.COMPARE_CSV, encoding="utf-8"))}
    otsu_col = next(c for c in next(iter(comp.values())) if c.startswith("T_otsu"))
    zones_share = {n: float(comp[f"{n}: share of GHSL built-up pixels (%)"][otsu_col]) for n, _, _ in s4.ZONES}

    # ------------------------------------------------------------------ Step 5 logic
    cand, overlap, (mu, inv) = load_candidates()
    for n in s4.FEATURES:
        cand[f"{n}_cand"] = cand[n]
    print()
    pools = s5.thin(cand, shape)
    print()
    sel, report, _ = s5.select(cand, pools, zones_share, s4.ZONES, shape, overlap)
    tree = cKDTree(np.c_[sel.geometry.x, sel.geometry.y])
    dmin = float(tree.query(np.c_[sel.geometry.x, sel.geometry.y], k=2)[0][:, 1].min())
    print(f"  {'PASS' if dmin >= s5.MIN_DIST_M else 'FAIL'}  minimum distance between any two samples: {dmin:.1f} m")
    if dmin < s5.MIN_DIST_M:
        s4.stop("Spacing rule violated.")
    s5.write_bytes_guarded(s5.ALLOC_CSV, s5.csv_bytes(
        ["group", "stratum", "pct_inside_urban_envelope", "thinned_pool", "target", "selected", "spacing_conflicts"],
        report), args.overwrite)
    print()
    fold_rows = s5.assign_folds(sel)
    s5.write_bytes_guarded(s5.FOLDS_CSV, s5.csv_bytes(["fold", "blocks", "urban", "non_urban", "total"], fold_rows),
                           args.overwrite)
    feat_aoi, aoi_mask = extract_features(sel, grid)
    print("\n[5/7] Samples table and GeoPackage")
    sel = sel.sort_values(["class", "stratum", "row", "col"], ascending=[False, True, True, True])
    sel.insert(0, "sample_id", np.arange(1, len(sel) + 1))
    sel["x"], sel["y"] = sel.geometry.x, sel.geometry.y
    out = sel[COLUMNS + s4.FEATURES].copy()
    for n in s4.FEATURES:
        out[n] = out[n].round(6)
    s5.write_bytes_guarded(s5.SAMPLES_CSV, s5.csv_bytes(out.columns.tolist(), out.itertuples(index=False)), args.overwrite)
    save_gpkg(s5.SAMPLES_GPKG, f"samples_{YEAR}",
              gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out["x"], out["y"]), crs=grid["crs"]),
              COLUMNS + s4.FEATURES, args.overwrite)
    print()
    s5.separability(out, args.overwrite)

    # ------------------------------------------------------------------ Step 8 logic: gravel plain
    print(f"\n[7/7] Gravel-plain stratum (Step 8 rule; GHSL {s19.E0} / {s19.E1})")
    th = {r["parameter"]: float(r["value"]) for r in csv.DictReader(open(s4.THRESH_CSV, encoding="utf-8"))
          if r["parameter"] in ("T_s", "T_v", "T_w", "E_sea")}
    with contextlib.redirect_stdout(io.StringIO()):
        built, window, moll = s19.fetch_ghsl(aoi)
    polys, _ = s4.cell_polygons(window, moll)
    f = {e: built[e] / s4.CELL ** 2 for e in s4.EPOCHS}
    F = {n: feat_aoi[i].astype("float64") for i, n in enumerate(s4.FEATURES)}
    rows, cols = np.nonzero(aoi_mask)
    x = b["xmin"] + (cols + 0.5) * s4.PIXEL
    y = b["ymax"] - (rows + 0.5) * s4.PIXEL
    boxes = shapely.box(x - s4.PIXEL / 2, y - s4.PIXEL / 2, x + s4.PIXEL / 2, y + s4.PIXEL / 2)
    pairs, d = shapely.STRtree(polys[(f[s19.E0] > 0) | (f[s19.E1] > 0)]).query_nearest(
        boxes, return_distance=True, all_matches=False)
    dist = np.full(rows.size, np.nan)
    dist[pairs[0]] = d
    v = {n: F[n][aoi_mask] for n in s4.FEATURES}
    urban_c = cand[cand["stratum"] == "urban"]
    seeds = urban_c[(urban_c.geometry.y >= CITY[1]) & (urban_c.geometry.y < CITY[2])]
    lab, _ = label((F["Slope"] <= th["T_s"]) & aoi_mask, structure=np.ones((3, 3), bool))
    plain = np.isin(lab, sorted(set(lab[seeds["row"].to_numpy(), seeds["col"].to_numpy()].tolist()) - {0}))
    keep = np.ones(rows.size, bool)
    for text, cond in (("City zone", (y >= CITY[1]) & (y < CITY[2])), ("flat", v["Slope"] <= th["T_s"]),
                       ("not water", v["MNDWI"] <= th["T_w"]), ("not vegetation", v["NDVI"] <= th["T_v"]),
                       ("above E_sea", v["Elevation"] > th["E_sea"]),
                       (f"> {FAR_FROM_BUILT_M} m from GHSL built", dist > FAR_FROM_BUILT_M),
                       ("on the plain connected to the City seeds", plain[rows, cols])):
        keep &= cond
        print(f"  {text:<44}{int(keep.sum()):>8,}")
    xs = np.column_stack([v[n][keep] for n in s5.SPECTRAL]) - mu
    w_g = float(np.mean(np.einsum("ij,jk,ik->i", xs, inv, xs) <= s5.ENVELOPE_CHI2)) if keep.any() else 0.0
    land = {r[1]: (r[2] / 100, r[4]) for r in report if r[0] == "land hard negative"}
    budget, w_land = sum(t for _, t in land.values()), sum(w for w, _ in land.values())
    quota = round(budget * w_g / (w_land + w_g)) if keep.any() else 0
    print(f"  share inside the urban envelope {100 * w_g:.1f}% -> quota = round({budget} x {w_g:.3f} / "
          f"({w_land:.3f} + {w_g:.3f})) = {quota}")
    r = int(math.ceil(s5.MIN_DIST_M / s4.PIXEL)) - 1
    blocked = np.zeros(aoi_mask.shape, bool)
    for br, bc in zip(out["row"], out["col"]):
        blocked[max(br - r, 0):br + r + 1, max(bc - r, 0):bc + r + 1] = True
    idx, pool = np.flatnonzero(keep), []
    for i in idx[np.random.default_rng(s5.SEED).permutation(idx.size)]:
        if not blocked[rows[i], cols[i]]:
            pool.append(i)
            blocked[max(rows[i] - r, 0):rows[i] + r + 1, max(cols[i] - r, 0):cols[i] + r + 1] = True
    chosen = np.array(pool[:quota], dtype=int)
    print(f"  domain {idx.size:,} -> thinned pool {len(pool)} -> selected {len(chosen)} (quota {quota})")
    gx, gy = x[chosen], y[chosen]
    blocks = [f"E{int(a // 1000)}_N{int(c // 1000)}" for a, c in zip(gx, gy)]
    fold_of = dict(zip(out["block"], out["fold"]))
    count0 = {k: int(((out["fold"] == k) & (out["class"] == 0)).sum()) for k in range(1, 6)}
    gravel = {k: sum(fold_of.get(bl) == k for bl in blocks) for k in range(1, 6)}
    for blk, n in sorted(((bl, blocks.count(bl)) for bl in set(blocks) - set(fold_of)), key=lambda t: (-t[1], t[0])):
        k = min(gravel, key=lambda k: (gravel[k], count0[k], k))
        fold_of[blk] = k
        gravel[k] += n
    gtab = gpd.GeoDataFrame({
        "sample_id": np.arange(int(out["sample_id"].max()) + 1, int(out["sample_id"].max()) + 1 + len(chosen)),
        "x": gx, "y": gy, "row": rows[chosen], "col": cols[chosen], "in_aoi": 1, "class": 0,
        "stratum": "gravel_plain", "zone": CITY[0], "block": blocks, "fold": [fold_of[bl] for bl in blocks],
        **{n: np.round(v[n][chosen], 6) for n in s4.FEATURES}}, geometry=gpd.points_from_xy(gx, gy), crs=grid["crs"])
    print("  gravel-plain samples per fold: " + " | ".join(f"{k}: {int((gtab['fold'] == k).sum())}" for k in range(1, 6)))
    s5.write_bytes_guarded(GRAVEL_CSV, s5.csv_bytes(COLUMNS + s4.FEATURES, gtab[COLUMNS + s4.FEATURES]
                                                   .itertuples(index=False)), args.overwrite)
    save_gpkg(GRAVEL_GPKG, f"samples_{YEAR}_gravel", gtab, COLUMNS + s4.FEATURES, args.overwrite)
    n_u, n_n = int((out["class"] == 1).sum()), int((out["class"] == 0).sum()) + len(gtab)
    print(f"\n  2014 samples: urban {n_u} | non-urban {n_n} (incl. {len(gtab)} gravel plain)")
    print("\nSTEP 20 COMPLETE (samples 2014; the grey plain and the review follow in Step 21).")


if __name__ == "__main__":
    main()
