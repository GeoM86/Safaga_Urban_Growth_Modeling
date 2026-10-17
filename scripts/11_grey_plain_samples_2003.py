"""
Step 11 - Grey-plain expert labels as training samples: model A2 = model A + grey-plain samples (2003).
Nothing is finalised.

Safaga Urban Growth Modeling (MSc thesis).

  A   model adopted in Step 9: baseline samples (398) + gravel-plain samples (47), 11 features
  A2  A + the author's grey-plain labels (Step 10; CLAUDE.md protocol): N -> class 0, stratum
      "grey_plain"; U -> class 1, stratum "grey_plain_urban"; X -> discarded. Training only: these
      points are never used for the independent accuracy assessment.
Samples: the labelled pixel (pixel centre); the 12 features are read from Safaga_feat2003.tif as for
  every other sample; zone by northing (Step 4 zones); block = 1-km UTM cell.
Folds (the gravel-plain rule of Step 8): blocks that already hold samples keep their fold; new blocks,
  largest first, go to the fold with the fewest grey-plain samples (ties: fewest class-0 samples, then
  lowest fold number).
Comparison with A (same RF and the same spatial 5-fold CV; no decision rule - A2 follows the protocol):
  - CV of each model on its own samples; A must reproduce Step 9 exactly (determinism check);
  - fair comparison on the SAME samples (A2's): the grey-plain samples of fold k are predicted by A's
    fold-k model (trained without fold k, never trained on any grey-plain point); everything else is
    out-of-fold. Per-fold metrics (mean +/- SD), pooled metrics, commission per non-urban stratum and
    urban recall per zone;
  - maps (each model trained on all of its samples; hard majority vote): urban area (pixel count x
    900 m2), candidate false-alarm area (mapped urban > 300 m from any GHSL 2000/2005 built cell) and
    the urban area inside the grey-plain labelling window (x 590.4-593.0 km, y 2956.0-2959.4 km);
  - sanity references (GHSL, not accuracy): urban inside the GHSL cells built >= T_ghsl in both 2000
    and 2005 (the cells the urban seeds come from) and the existing urban samples inside the window.

Outputs:
  2003/samples_2003_greyplain.gpkg, Tables/11_greyplain_samples_2003.csv
  Tables/11_greyplain_comparison_2003.csv     A vs A2
  Tables/11_cv_greyplain_2003.csv             per-fold CV (A own, A same samples, A2)
  2003/Safaga_Urban_2003_expA2_provisional.tif
  2003/quicklooks/11_greyplain_zoom_2003.png  city + plains, and the grey plain close up

Run:  C:/Users/DELL/anaconda3/python.exe scripts/11_grey_plain_samples_2003.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import sys
from collections import Counter
from pathlib import Path

import ee
import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
import shapely

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "Model" / "grid_config.json"
FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
AOI_GPKG = ROOT / "AOI" / "Safaga_AOI_dissolved_32636.gpkg"
SAMPLES_GPKG = ROOT / "2003" / "samples_2003.gpkg"
GRAVEL_GPKG = ROOT / "2003" / "samples_2003_gravel.gpkg"
LABELS_CSV = ROOT / "2003" / "labelling" / "grey_plain_labels_2003.csv"
SCENES_CSV = ROOT / "Tables" / "03_composite2003_scenes.csv"
THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
CV9_CSV = ROOT / "Tables" / "09_cv_experiments_2003.csv"
MAP_A_TIF = ROOT / "2003" / "Safaga_Urban_2003_expA_provisional.tif"
MAP_A2_TIF = ROOT / "2003" / "Safaga_Urban_2003_expA2_provisional.tif"
OUT_GPKG = ROOT / "2003" / "samples_2003_greyplain.gpkg"
OUT_CSV = ROOT / "Tables" / "11_greyplain_samples_2003.csv"
CMP_CSV = ROOT / "Tables" / "11_greyplain_comparison_2003.csv"
CV_CSV = ROOT / "Tables" / "11_cv_greyplain_2003.csv"
QL_PNG = ROOT / "2003" / "quicklooks" / "11_greyplain_zoom_2003.png"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"

PIXEL, PIXEL_AREA = 30, 900.0
URBAN_NODATA = 255
N_FOLDS = 5
FA_DIST_M = 300
GREY_WINDOW = (590400.0, 593000.0, 2956000.0, 2959400.0)    # labelling extent (Step 10 protocol)
LABEL_MAP = {"N": (0, "grey_plain"), "U": (1, "grey_plain_urban")}   # X -> discarded
COLUMNS = ["sample_id", "x", "y", "row", "col", "in_aoi", "class", "stratum", "zone", "block", "fold",
           "point_id", "label"]
ZOOMS = (("City and the gravel / grey plains", (587.6, 595.3, 2955.6, 2962.4)),
         ("Grey plain (labelling window dashed)", (590.0, 593.4, 2955.6, 2959.8)))

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
URBAN_C, FA_C, GREY_C, GRAVEL_C, ADDED_C = "#2a78d6", "#eb6834", "#ffffff", "#898781", "#f5c400"


def stop(message):
    sys.exit(f"\n[STOP] {message}")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step3 = load("step3", ROOT / "scripts" / "03_composite2003_features.py")
step4 = load("step4", ROOT / "scripts" / "04_urban_seeds_2003.py")
step6 = load("step6", ROOT / "scripts" / "06_spatialcv_2003.py")
F11 = step6.FEATURE_SETS["noElevation"]
rel, csv_bytes, write_bytes_guarded = step3.rel, step3.csv_bytes, step3.write_bytes_guarded


def to_fc(df, features):
    return ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([float(r.x), float(r.y)], "EPSG:32636"),
                   {"sample_id": int(r.sample_id), "class": int(r["class"]), "fold": int(r.fold),
                    **{f: float(r[f]) for f in features}})
        for _, r in df.iterrows()])


def rf():
    return ee.Classifier.smileRandomForest(**step6.RF_PARAMS)


def grey_samples(grid, aoi_mask, names, feat, existing):
    """Labelled grey-plain points -> sample table (X discarded); folds by the Step 8 block rule."""
    rows_in = list(csv.DictReader(open(LABELS_CSV, encoding="utf-8-sig")))
    if [int(r["id"]) for r in rows_in] != list(range(1, len(rows_in) + 1)):
        stop(f"{rel(LABELS_CSV)}: point IDs are not 1..{len(rows_in)}.")
    bad = [r["id"] for r in rows_in if r["label"] not in ("U", "N", "X")]
    if bad:
        stop(f"{rel(LABELS_CSV)}: labels other than U / N / X at points {bad}.")
    counts = Counter(r["label"] for r in rows_in)
    print(f"  labels: U {counts['U']} | N {counts['N']} | X {counts['X']} (X discarded); basis: "
          + "; ".join(sorted({r.get('basis', '') for r in rows_in})))
    b = grid["bounds"]
    used = [r for r in rows_in if r["label"] in LABEL_MAP]
    x = np.array([float(r["x"]) for r in used])
    y = np.array([float(r["y"]) for r in used])
    col = ((x - b["xmin"]) / PIXEL - 0.5).round().astype(int)
    row = ((b["ymax"] - y) / PIXEL - 0.5).round().astype(int)
    if not (np.allclose(b["xmin"] + (col + 0.5) * PIXEL, x) and np.allclose(b["ymax"] - (row + 0.5) * PIXEL, y)):
        stop("Some labelled points are not master-grid pixel centres.")
    if not aoi_mask[row, col].all():
        stop("Some labelled points are outside the AOI.")
    dmin = np.min(np.maximum(np.abs(row[:, None] - existing["row"].to_numpy()[None, :]),
                             np.abs(col[:, None] - existing["col"].to_numpy()[None, :])), axis=1)
    if dmin.min() < 3:
        stop("A labelled point is closer than 90 m to an existing sample.")
    zone = [next(n for n, lo, hi in step4.ZONES if lo <= v < hi) for v in y]
    blocks = [f"E{int(a // 1000)}_N{int(c // 1000)}" for a, c in zip(x, y)]
    fold_of = dict(zip(existing["block"], existing["fold"]))
    old_blocks = set(fold_of)
    count0 = {k: int(((existing["fold"] == k) & (existing["class"] == 0)).sum()) for k in range(1, N_FOLDS + 1)}
    grey = {k: sum(fold_of.get(bl) == k for bl in blocks) for k in range(1, N_FOLDS + 1)}
    for blk, n in sorted(((bl, blocks.count(bl)) for bl in set(blocks) - old_blocks),
                         key=lambda t: (-t[1], t[0])):
        k = min(grey, key=lambda k: (grey[k], count0[k], k))
        fold_of[blk] = k
        grey[k] += n
    folds = [fold_of[bl] for bl in blocks]
    print(f"  {len(used)} samples in {len(set(blocks))} blocks ({len(set(blocks) & old_blocks)} already hold "
          f"samples and keep their fold; {len(set(blocks) - old_blocks)} new); nearest existing sample "
          f">= {int(dmin.min()) * PIXEL} m (Chebyshev)")
    print("  grey-plain samples per fold: " + " | ".join(f"{k}: {folds.count(k)}" for k in range(1, N_FOLDS + 1)))
    table = gpd.GeoDataFrame({
        "sample_id": np.arange(int(existing["sample_id"].max()) + 1,
                               int(existing["sample_id"].max()) + 1 + len(used)),
        "x": x, "y": y, "row": row, "col": col, "in_aoi": 1,
        "class": [LABEL_MAP[r["label"]][0] for r in used],
        "stratum": [LABEL_MAP[r["label"]][1] for r in used], "zone": zone, "block": blocks, "fold": folds,
        "point_id": [int(r["id"]) for r in used], "label": [r["label"] for r in used],
        **{n: np.round(feat[i][row, col].astype("float64"), 6) for i, n in enumerate(names)}},
        geometry=gpd.points_from_xy(x, y), crs=grid["crs"])
    return table, counts


def save_samples(table, names, overwrite):
    write_bytes_guarded(OUT_CSV, csv_bytes(COLUMNS + names, table[COLUMNS + names].itertuples(index=False)),
                        overwrite)
    same = False
    if OUT_GPKG.exists():
        old = gpd.read_file(OUT_GPKG)
        same = len(old) == len(table) and all(np.array_equal(old[c].to_numpy(), table[c].to_numpy())
                                              for c in COLUMNS + names)
        if same:
            print(f"  unchanged (identical samples exist): {rel(OUT_GPKG)}")
        elif not overwrite:
            stop(f"{rel(OUT_GPKG)} exists and differs; NOT overwritten (use --overwrite).")
        else:
            OUT_GPKG.unlink()
    if not same:
        table.to_file(OUT_GPKG, layer="samples_2003_greyplain", driver="GPKG")
        print(f"  saved: {rel(OUT_GPKG)} ({len(table)} points)")


def fold_predictions(train_fc, test_fc, n_test):
    """Predict each test fold with the model trained on the training samples outside that fold."""
    parts = [test_fc.filter(ee.Filter.eq("fold", k)).classify(
        rf().train(features=train_fc.filter(ee.Filter.neq("fold", k)), classProperty="class",
                   inputProperties=F11), "predicted") for k in range(1, N_FOLDS + 1)]
    rows = (ee.FeatureCollection(parts).flatten()
            .reduceColumns(ee.Reducer.toList(2), ["sample_id", "predicted"]).get("list").getInfo())
    pred = dict((int(a), int(b)) for a, b in rows)
    if len(pred) != n_test:
        stop(f"{len(pred)} fold predictions for {n_test} samples.")
    return pred


def main():
    parser = argparse.ArgumentParser(description="Step 11: grey-plain samples and model A2 (2003).")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    aoi = gpd.read_file(AOI_GPKG).geometry.iloc[0]
    with rasterio.open(FEAT_TIF) as src:
        feat, names = src.read(), list(src.descriptions)
        aoi_mask = feat[0] != src.nodata
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        stop(f"Earth Engine initialization failed: {exc}")
    with contextlib.redirect_stdout(io.StringIO()):
        mask_ee, region_ee = step3.aoi_pixels(aoi, grid)
    if not np.array_equal(mask_ee, aoi_mask):
        stop("AOI pixel mask differs from Safaga_feat2003.tif.")

    # ------------------------------------------------------------------ 1. samples
    print("[1/6] Grey-plain labels -> training samples (training only)")
    base, gravel = gpd.read_file(SAMPLES_GPKG), gpd.read_file(GRAVEL_GPKG)
    a_df = pd.concat([base, gravel], ignore_index=True)
    grey, counts = grey_samples(grid, aoi_mask, names, feat, a_df)
    save_samples(grey, names, args.overwrite)
    a2_df = pd.concat([a_df, grey], ignore_index=True)
    samples = {"A": a_df, "A2": a2_df}
    in_win = ((a_df["x"] >= GREY_WINDOW[0]) & (a_df["x"] <= GREY_WINDOW[1]) & (a_df["y"] >= GREY_WINDOW[2])
              & (a_df["y"] <= GREY_WINDOW[3]))
    n_urban_win = int((in_win & (a_df["class"] == 1)).sum())
    print(f"  existing urban samples (GHSL-derived seeds, Step 5) inside the grey-plain window: {n_urban_win}")
    for c, df in samples.items():
        nu, nn = int((df["class"] == 1).sum()), int((df["class"] == 0).sum())
        flag = "" if 100 <= nu <= 250 and 100 <= nn <= 250 else "  <- outside the 100-250 per-class target"
        print(f"  {c:<3} {len(df)} samples: urban {nu} / non-urban {nn} (ratio {nn / nu:.2f}){flag}")

    # ------------------------------------------------------------------ 2. spatial CV
    print("\n[2/6] Same spatial 5-fold CV, same RF " + str(step6.RF_PARAMS))
    fc = {c: to_fc(df, F11) for c, df in samples.items()}
    pred_own = {c: step6.cross_validate(df, fc[c], F11) for c, df in samples.items()}
    res = {}
    for c in ("A", "A2"):
        per, mean, sd, pooled = step6.evaluate(samples[c], pred_own[c])
        res[c] = {"own": (per, mean, sd, pooled)}
    cv9 = [r for r in csv.DictReader(open(CV9_CSV, encoding="utf-8")) if r["config"] == "A"]
    same9 = all(int(r[k]) == res["A"]["own"][0][int(r["fold"])][k] for r in cv9 for k in ("TP", "FP", "FN", "TN"))
    print(f"  {'PASS' if same9 else 'FAIL'}  model A reproduces the Step 9 per-fold confusion counts")
    # A's fold models predict the grey-plain samples (never seen by A) -> A on the same samples as A2
    gp = fold_predictions(fc["A"], to_fc(grey, F11), len(grey))
    pred_same = {"A": np.concatenate([pred_own["A"], grey["sample_id"].map(gp).to_numpy()]),
                 "A2": pred_own["A2"]}
    for c in ("A", "A2"):
        res[c]["same"] = step6.evaluate(a2_df, pred_same[c])
        res[c]["commission"], res[c]["recall"] = step6.diagnose(a2_df, pred_same[c])
    print(f"  {'metric':<10}{'A own (445)':>22}{'A same (' + str(len(a2_df)) + ')':>22}{'A2 (' + str(len(a2_df)) + ')':>22}")
    for m in step6.METRICS:
        cells = [res["A"]["own"], res["A"]["same"], res["A2"]["same"]]
        print(f"  {m:<10}" + "".join(f"{r[1][m]:>14.3f} +/- {r[2][m]:.3f}" for r in cells))
    print("  commission on the same samples (% predicted urban):")
    for st in res["A2"]["commission"]:
        a, a2 = res["A"]["commission"][st], res["A2"]["commission"][st]
        print(f"    {st:<20} A {100 * a[1] / a[0]:5.1f}% ({a[1]}/{a[0]})   A2 {100 * a2[1] / a2[0]:5.1f}% ({a2[1]}/{a2[0]})")

    # ------------------------------------------------------------------ 3. map A2
    print("\n[3/6] Map A2 (trained on all its samples) and automatic grid check")
    groups = {}
    with open(SCENES_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            groups.setdefault(r["date"], []).append((int(r["mosaic_priority"]), r["scene_id"]))
    dates = [(d, [s for _, s in sorted(v, reverse=True)]) for d, v in sorted(groups.items())]
    rect = ee.Geometry.Rectangle([b["xmin"] - 2 * PIXEL, b["ymin"] - 2 * PIXEL, b["xmax"] + 2 * PIXEL,
                                  b["ymax"] + 2 * PIXEL], grid["crs"], False)   # as for map A (Step 9)
    with contextlib.redirect_stdout(io.StringIO()):
        feat_img, _ = step3.build_stack(dates, rect)
    clf = rf().train(features=fc["A2"], classProperty="class", inputProperties=F11)
    urban = feat_img.select(F11).classify(clf).clip(region_ee)
    tags = {"STATUS": "PROVISIONAL - model A2 (A + grey-plain samples), not final",
            "MODEL": f"smileRandomForest {step6.RF_PARAMS}; features: {', '.join(F11)}",
            "SAMPLES": f"{len(a2_df)} (baseline + gravel plain + grey plain)",
            "VALUES": "1 = urban, 0 = non-urban, 255 = NoData outside the AOI",
            "SCRIPT": "scripts/11_grey_plain_samples_2003.py"}
    step3.write_raster_guarded(MAP_A2_TIF, step3.fetch_on_grid(urban.unmask(URBAN_NODATA, False).toUint8(), grid),
                               ["urban"], "uint8", URBAN_NODATA, grid, tags, args.overwrite)
    maps = {"A2": step3.check_export(MAP_A2_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]}
    print("  map A (Step 9):")
    maps["A"] = step3.check_export(MAP_A_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
    for c in ("A", "A2"):
        if not set(np.unique(maps[c][aoi_mask]).tolist()) <= {0, 1}:
            stop(f"Map {c} has values other than 0/1 inside the AOI.")

    # ------------------------------------------------------------------ 4. areas, false alarms
    print(f"\n[4/6] Urban area and candidate false alarms (> {FA_DIST_M} m from any GHSL 2000/2005 built cell)")
    with contextlib.redirect_stdout(io.StringIO()):
        built, window, moll = step4.fetch_ghsl(aoi)
    polys, to_utm = step4.cell_polygons(window, moll)
    f = {e: built[e] / step4.CELL ** 2 for e in step4.EPOCHS}
    rows, cols = np.nonzero(aoi_mask)
    x = b["xmin"] + (cols + 0.5) * PIXEL
    y = b["ymax"] - (rows + 0.5) * PIXEL
    boxes = shapely.box(x - PIXEL / 2, y - PIXEL / 2, x + PIXEL / 2, y + PIXEL / 2)
    pairs, d = shapely.STRtree(polys[(f[step4.EPOCHS[0]] > 0) | (f[step4.EPOCHS[1]] > 0)]).query_nearest(
        boxes, return_distance=True, all_matches=False)
    dist = np.full(rows.size, np.nan)
    dist[pairs[0]] = d
    far = np.zeros(aoi_mask.shape, bool)
    far[rows[dist > FA_DIST_M], cols[dist > FA_DIST_M]] = True
    gwin = np.zeros(aoi_mask.shape, bool)
    inw = (x >= GREY_WINDOW[0]) & (x <= GREY_WINDOW[1]) & (y >= GREY_WINDOW[2]) & (y <= GREY_WINDOW[3])
    gwin[rows[inw], cols[inw]] = True
    x0, y1, ncol, nrow = window
    cx, cy = np.meshgrid(x0 + (np.arange(ncol) + 0.5) * step4.CELL, y1 - (np.arange(nrow) + 0.5) * step4.CELL)
    in_aoi_cells = shapely.contains_xy(aoi, *to_utm.transform(cx, cy))
    t_ghsl = next(float(r["value"]) for r in csv.DictReader(open(THRESH_CSV, encoding="utf-8"))
                  if r["parameter"] == "T_ghsl")
    # Sanity reference only (as the false-alarm check): pixels whose centre lies in a GHSL cell with
    # built fraction >= T_ghsl in both 2000 and 2005 (the cells the urban seeds come from).
    core_cells = polys[np.minimum(f[step4.EPOCHS[0]], f[step4.EPOCHS[1]]) >= t_ghsl]
    idx = shapely.STRtree(core_cells).query(shapely.points(x, y), predicate="within")[0]
    core = np.zeros(aoi_mask.shape, bool)
    core[rows[idx], cols[idx]] = True
    core_outline = shapely.union_all(core_cells).boundary
    ghsl = {}
    for e in step4.EPOCHS:
        fe = f[e][in_aoi_cells]
        ghsl[f"GHSL {e} building surface (km2)"] = fe.sum() * 1e4 / 1e6
        ghsl[f"GHSL {e} extent of cells with any building (km2)"] = (fe > 0).sum() * 1e4 / 1e6
    persistent = np.minimum(f[step4.EPOCHS[0]], f[step4.EPOCHS[1]])[in_aoi_cells]
    ghsl[f"GHSL extent of persistent cells >= {t_ghsl} (km2)"] = (persistent >= t_ghsl).sum() * 1e4 / 1e6
    n_aoi = int(aoi_mask.sum())
    km2 = lambda m: m.sum() * PIXEL_AREA / 1e6  # noqa: E731
    row_y = b["ymax"] - (np.arange(aoi_mask.shape[0]) + 0.5) * PIXEL
    zone_mask = {z: np.broadcast_to(((row_y >= lo) & (row_y < hi))[:, None], aoi_mask.shape)
                 for z, lo, hi in step4.ZONES}
    for c in ("A", "A2"):
        u = (maps[c] == 1) & aoi_mask
        res[c].update({"u": u, "fa": u & far, "urban_km2": km2(u), "urban_pct": 100 * u.sum() / n_aoi,
                       "fa_km2": km2(u & far), "fa_pct": 100 * (u & far).sum() / max(u.sum(), 1),
                       "grey_km2": km2(u & gwin), "grey_pct": 100 * (u & gwin).sum() / gwin.sum(),
                       "core_km2": km2(u & core), "core_pct": 100 * (u & core).sum() / core.sum(),
                       "fa_zone": {z: km2(u & far & zm) for z, zm in zone_mask.items()}})
        print(f"  {c:<3} urban {res[c]['urban_km2']:7.3f} km2 ({res[c]['urban_pct']:4.1f}% of AOI) | candidate "
              f"false alarms {res[c]['fa_km2']:6.3f} km2 ({res[c]['fa_pct']:4.1f}% of urban) | grey-plain window "
              f"{res[c]['grey_km2']:5.3f} km2 urban ({res[c]['grey_pct']:4.1f}% of {km2(gwin):.2f} km2) | GHSL "
              f"persistent cells {res[c]['core_km2']:5.3f} km2 urban ({res[c]['core_pct']:4.1f}% of {km2(core):.2f} km2)")
    removed = res["A"]["u"] & ~res["A2"]["u"]
    added = res["A2"]["u"] & ~res["A"]["u"]
    print(f"  A -> A2: {km2(removed):.3f} km2 no longer urban, {km2(added):.3f} km2 newly urban "
          f"(inside the grey-plain window: -{km2(removed & gwin):.3f} / +{km2(added & gwin):.3f} km2)")

    # ------------------------------------------------------------------ 5. tables
    print("\n[5/6] Tables")
    out = [["samples urban / non-urban"] + [
        f"{int((samples[c]['class'] == 1).sum())} / {int((samples[c]['class'] == 0).sum())}" for c in ("A", "A2")],
        ["grey-plain labels U / N / X (X discarded)", "-", f"{counts['U']} / {counts['N']} / {counts['X']}"]]
    for m in step6.METRICS:
        out.append([f"{m} mean, CV on own samples"] + [round(res[c]["own"][1][m], 4) for c in ("A", "A2")])
        out.append([f"{m} SD, CV on own samples"] + [round(res[c]["own"][2][m], 4) for c in ("A", "A2")])
    for m in step6.METRICS:
        out.append([f"{m} mean, same {len(a2_df)} samples"] + [round(res[c]["same"][1][m], 4) for c in ("A", "A2")])
        out.append([f"{m} SD, same {len(a2_df)} samples"] + [round(res[c]["same"][2][m], 4) for c in ("A", "A2")])
    for k in step6.COUNTS[2:] + step6.METRICS:
        vals = [res[c]["same"][3][k] for c in ("A", "A2")]
        out.append([f"pooled {k}, same {len(a2_df)} samples"]
                   + [v if isinstance(v, int) else round(v, 4) for v in vals])
    for st in res["A2"]["commission"]:
        out.append([f"commission {st} (% predicted urban)"] + [
            f"{100 * res[c]['commission'][st][1] / res[c]['commission'][st][0]:.1f} "
            f"({res[c]['commission'][st][1]}/{res[c]['commission'][st][0]})" for c in ("A", "A2")])
    for z in step6.ZONES:
        out.append([f"urban recall {z}"] + [
            f"{res[c]['recall'][z][1] / res[c]['recall'][z][0]:.3f} ({res[c]['recall'][z][1]}/{res[c]['recall'][z][0]})"
            for c in ("A", "A2")])
    out += [["urban area (km2)"] + [round(res[c]["urban_km2"], 3) for c in ("A", "A2")],
            ["urban % of AOI"] + [round(res[c]["urban_pct"], 2) for c in ("A", "A2")],
            [f"candidate false-alarm area > {FA_DIST_M} m (km2)"] + [round(res[c]["fa_km2"], 3) for c in ("A", "A2")],
            ["candidate false alarms % of urban"] + [round(res[c]["fa_pct"], 2) for c in ("A", "A2")]]
    out += [[f"candidate false-alarm area {z} (km2)"] + [round(res[c]["fa_zone"][z], 3) for c in ("A", "A2")]
            for z, _, _ in step4.ZONES]
    out += [["urban area in the grey-plain window (km2)"] + [round(res[c]["grey_km2"], 3) for c in ("A", "A2")],
            ["urban % of the grey-plain window"] + [round(res[c]["grey_pct"], 2) for c in ("A", "A2")],
            ["existing urban samples inside the grey-plain window", n_urban_win, n_urban_win],
            [f"urban inside GHSL persistent cells >= {t_ghsl} (km2; sanity reference)"]
            + [round(res[c]["core_km2"], 3) for c in ("A", "A2")],
            ["urban % of GHSL persistent-cell pixels"] + [round(res[c]["core_pct"], 2) for c in ("A", "A2")],
            ["A -> A2 no longer urban / newly urban (km2)", "-", f"{km2(removed):.3f} / {km2(added):.3f}"],
            ["model A reproduces Step 9 per-fold counts", "PASS" if same9 else "FAIL", "-"]]
    out += [[k, round(v, 3), round(v, 3)] for k, v in ghsl.items()]
    for r in out:
        print(f"    {r[0]:<52}" + "".join(f"{str(v):>18}" for v in r[1:]))
    write_bytes_guarded(CMP_CSV, csv_bytes(["metric", "A", "A2"], out), args.overwrite)
    cv_rows = []
    for name, (c, key) in {"A own": ("A", "own"), "A same": ("A", "same"), "A2": ("A2", "same")}.items():
        for k, p in res[c][key][0].items():
            cv_rows.append([name, k] + [p[col] for col in step6.COUNTS] + [round(p[m], 4) for m in step6.METRICS])
    write_bytes_guarded(CV_CSV, csv_bytes(["config", "fold"] + step6.COUNTS + step6.METRICS, cv_rows), args.overwrite)

    # ------------------------------------------------------------------ 6. quicklook
    print("\n[6/6] Zoomed quicklook: city and plains; grey plain close up")
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    rgb = []
    for i in (2, 1, 0):
        lo, hi = np.percentile(feat[i][aoi_mask], (2, 98))
        rgb.append(np.clip((feat[i] - lo) / (hi - lo), 0, 1))
    rgba = np.dstack(rgb + [aoi_mask.astype(float)])
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(2, 4, figsize=(18, 10.4), dpi=140, facecolor=SURFACE)
    labels_all = list(csv.DictReader(open(LABELS_CSV, encoding="utf-8-sig")))
    xs = [r for r in labels_all if r["label"] == "X"]
    titles = ["True colour 2003 + samples",
              f"A: urban {res['A']['urban_km2']:.2f} km2, false alarms {res['A']['fa_km2']:.2f} km2",
              f"A2: urban {res['A2']['urban_km2']:.2f} km2, false alarms {res['A2']['fa_km2']:.2f} km2",
              f"A -> A2: -{km2(removed):.2f} km2 / +{km2(added):.2f} km2"]
    for (zname, (zx0, zx1, zy0, zy1)), row_axes in zip(ZOOMS, axes):
        for k, ax in enumerate(row_axes):
            ax.imshow(rgba, extent=extent, interpolation="nearest")
            if k == 0:
                for part in shapely.get_parts(core_outline):
                    lx, ly = part.xy
                    ax.plot(np.asarray(lx) / 1e3, np.asarray(ly) / 1e3, color=INK2, lw=0.6)
                bu = a_df[a_df["class"] == 1]
                ax.scatter(bu["x"] / 1e3, bu["y"] / 1e3, s=10, color=URBAN_C, edgecolors="white", linewidths=0.4)
                ax.scatter(gravel.geometry.x / 1e3, gravel.geometry.y / 1e3, s=12, color=GRAVEL_C,
                           edgecolors="white", linewidths=0.4)
                ax.scatter(grey.geometry.x / 1e3, grey.geometry.y / 1e3, s=14, color=GREY_C,
                           edgecolors=INK, linewidths=0.4)
                ax.scatter([float(r["x"]) / 1e3 for r in xs], [float(r["y"]) / 1e3 for r in xs], s=26,
                           marker="x", color=INK, linewidths=1.2)
            elif k in (1, 2):
                c = ("A", "A2")[k - 1]
                ov = np.zeros(aoi_mask.shape + (4,))
                ov[res[c]["u"] & ~res[c]["fa"]] = matplotlib.colors.to_rgba(URBAN_C, 0.6)
                ov[res[c]["fa"]] = matplotlib.colors.to_rgba(FA_C, 0.9)
                ax.imshow(ov, extent=extent, interpolation="nearest")
            else:
                ov = np.zeros(aoi_mask.shape + (4,))
                ov[res["A"]["u"] & res["A2"]["u"]] = matplotlib.colors.to_rgba(URBAN_C, 0.45)
                ov[removed] = matplotlib.colors.to_rgba(INK, 0.85)
                ov[added] = matplotlib.colors.to_rgba(ADDED_C, 0.95)
                ax.imshow(ov, extent=extent, interpolation="nearest")
            ax.add_patch(Rectangle(
                (GREY_WINDOW[0] / 1e3, GREY_WINDOW[2] / 1e3), (GREY_WINDOW[1] - GREY_WINDOW[0]) / 1e3,
                (GREY_WINDOW[3] - GREY_WINDOW[2]) / 1e3, fill=False, edgecolor=INK, lw=0.8, ls="--"))
            ax.set_xlim(zx0, zx1)
            ax.set_ylim(zy0, zy1)
            ax.set_title(f"{zname}\n{titles[k]}" if k == 0 else titles[k], loc="left", color=INK,
                         fontsize=8.5, fontweight="bold")
            ax.tick_params(labelsize=7, colors=MUTED)
    handles = [Line2D([], [], ls="", marker="o", ms=5, color=GREY_C, mec=INK, mew=0.4,
                      label=f"grey-plain samples N ({counts['N']})"),
               Line2D([], [], ls="", marker="x", ms=6, color=INK, mew=1.2, label=f"grey-plain X, discarded ({counts['X']})"),
               Line2D([], [], ls="", marker="o", ms=4.5, color=GRAVEL_C, mec="white", mew=0.4,
                      label=f"gravel-plain samples ({len(gravel)})"),
               Line2D([], [], ls="", marker="o", ms=4.5, color=URBAN_C, mec="white", mew=0.4,
                      label=f"urban samples, GHSL-derived ({int((a_df['class'] == 1).sum())}; "
                            f"{n_urban_win} in the window)"),
               Line2D([], [], color=INK2, lw=0.8, label=f"GHSL cells built >= {t_ghsl} in 2000 and 2005"),
               Patch(color=URBAN_C, alpha=0.6, label=f"urban within {FA_DIST_M} m of GHSL built"),
               Patch(color=FA_C, alpha=0.9, label=f"urban > {FA_DIST_M} m from GHSL built (candidate false alarm)"),
               Patch(color=URBAN_C, alpha=0.45, label="A -> A2: urban in both"),
               Patch(color=INK, alpha=0.85, label="A -> A2: no longer urban"),
               Patch(color=ADDED_C, alpha=0.95, label="A -> A2: newly urban")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, -0.035), frameon=False, ncol=5,
               labelcolor=INK2)
    fig.suptitle("Safaga 2003 - model A vs A2 (A + grey-plain expert samples). PROVISIONAL; dashed = "
                 "grey-plain labelling window", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 11 COMPLETE (model A2 provisional; nothing finalised).")


if __name__ == "__main__":
    main()
