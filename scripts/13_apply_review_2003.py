"""
Step 13 - Apply the blind-review labels (Step 12) and re-run the spatial CV and the map: model A3 (2003).
Nothing is finalised.

Safaga Urban Growth Modeling (MSc thesis).

Rule (CLAUDE.md; fixed, and its points (a) and (b) confirmed, before any review label; key closed):
  grey-plain points take the blind label (U -> class 1, stratum "grey_plain_urban"; N -> class 0,
  stratum "grey_plain"); X -> removed from training; Step 5 samples (class-specific designs) are kept
  when the review confirms their class and removed otherwise (opposite label or X), never converted.
  Every change is logged.
Model A3 = model A samples (Step 5 + Step 8 gravel plain) minus the removed Step 5 samples, plus every
  grey-plain point with its current label (reviewed points: blind label; the other grey-plain points:
  their Step 10 label N; X excluded). Same 11 features and RF; samples keep their fold; a grey-plain
  point that had no fold (Step 10 X) gets one by the Step 8 block rule.
Comparison A / A2 / A3, all evaluated on the SAME samples with the reviewed labels (the A3 set): for
  every model and fold k, the model trained on its own samples outside fold k predicts the A3 samples
  of fold k (out-of-fold for the samples the model was trained on, out-of-sample otherwise). Maps (each
  model trained on all of its samples, hard majority vote): urban area (pixel count x 900 m2), candidate
  false alarms (mapped urban > 300 m from any GHSL 2000/2005 built cell), urban in the grey-plain window
  and inside the GHSL persistent built cells (sanity references, not accuracy).

Outputs:
  Tables/13_review_changes_2003.csv       change log (code, source, id, x, y, previous, review, action,
                                          new class)
  Tables/13_samples_A3_2003.csv, 2003/samples_2003_A3.gpkg
  Tables/13_comparison_2003.csv           A vs A2 vs A3
  Tables/13_cv_2003.csv                   per-fold metrics on the same samples
  2003/Safaga_Urban_2003_expA3_provisional.tif
  2003/quicklooks/13_review_zoom_2003.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/13_apply_review_2003.py [--overwrite]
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
GREY11_GPKG = ROOT / "2003" / "samples_2003_greyplain.gpkg"
GREY_LABELS_CSV = ROOT / "2003" / "labelling" / "grey_plain_labels_2003.csv"
REVIEW_LABELS_CSV = ROOT / "2003" / "labelling" / "east_strip_review_labels_2003.csv"
REVIEW_KEY_CSV = ROOT / "2003" / "labelling" / "east_strip_review_KEY_2003.csv"
SCENES_CSV = ROOT / "Tables" / "03_composite2003_scenes.csv"
THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
MAP_TIF = {"A": ROOT / "2003" / "Safaga_Urban_2003_expA_provisional.tif",
           "A2": ROOT / "2003" / "Safaga_Urban_2003_expA2_provisional.tif",
           "A3": ROOT / "2003" / "Safaga_Urban_2003_expA3_provisional.tif"}
CHANGES_CSV = ROOT / "Tables" / "13_review_changes_2003.csv"
A3_CSV = ROOT / "Tables" / "13_samples_A3_2003.csv"
A3_GPKG = ROOT / "2003" / "samples_2003_A3.gpkg"
CMP_CSV = ROOT / "Tables" / "13_comparison_2003.csv"
CV_CSV = ROOT / "Tables" / "13_cv_2003.csv"
QL_PNG = ROOT / "2003" / "quicklooks" / "13_review_zoom_2003.png"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"

PIXEL, PIXEL_AREA = 30, 900.0
URBAN_NODATA = 255
N_FOLDS = 5
FA_DIST_M = 300
GREY_WINDOW = (590400.0, 593000.0, 2956000.0, 2959400.0)
MODELS = ("A", "A2", "A3")
COLUMNS = ["sample_id", "x", "y", "row", "col", "in_aoi", "class", "stratum", "zone", "block", "fold"]
GREY_CLASS = {"U": (1, "grey_plain_urban"), "N": (0, "grey_plain")}

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
URBAN_C, FA_C, GRAVEL_C = "#2a78d6", "#eb6834", "#898781"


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


def fold_predictions(train_fc, test_df):
    """For every fold k: the model trained on train_fc outside fold k predicts test_df's fold-k samples."""
    test_fc = to_fc(test_df, F11)
    parts = [test_fc.filter(ee.Filter.eq("fold", k)).classify(
        rf().train(features=train_fc.filter(ee.Filter.neq("fold", k)), classProperty="class",
                   inputProperties=F11), "predicted") for k in range(1, N_FOLDS + 1)]
    rows = (ee.FeatureCollection(parts).flatten()
            .reduceColumns(ee.Reducer.toList(2), ["sample_id", "predicted"]).get("list").getInfo())
    pred = dict((int(a), int(b)) for a, b in rows)
    if len(pred) != len(test_df):
        stop(f"{len(pred)} fold predictions for {len(test_df)} samples.")
    return test_df["sample_id"].map(pred).to_numpy()


def review_changes():
    """Merge the blind labels with the key and apply the rule; returns the change log."""
    labels = {r["code"]: r["label"] for r in csv.DictReader(open(REVIEW_LABELS_CSV, encoding="utf-8-sig"))}
    key = list(csv.DictReader(open(REVIEW_KEY_CSV, encoding="utf-8-sig")))
    if set(labels) != {r["code"] for r in key}:
        stop("Review labels and key do not hold the same codes.")
    if any(v not in ("U", "N", "X") for v in labels.values()):
        stop("Review labels other than U / N / X.")
    log = []
    for r in key:
        prev, rev, src = r["previous"], labels[r["code"]], r["source"]
        if src == "grey_plain":
            if rev == "X":
                action, new = "removed (X)", ""
            elif rev == prev:
                action, new = "unchanged", GREY_CLASS[rev][0]
            else:
                action, new = f"relabelled {prev} -> {rev}", GREY_CLASS[rev][0]
        elif rev == prev:
            action, new = "kept (confirmed)", 1 if prev == "U" else 0
        elif rev == "X":
            action, new = "removed (X)", ""
        else:
            action, new = "removed (contradicted)", ""
        log.append({"code": r["code"], "source": src, "id": int(r["id"]), "x": float(r["x"]), "y": float(r["y"]),
                    "previous": prev, "review": rev, "action": action, "new_class": new,
                    "selection": r["selection"]})
    return pd.DataFrame(log)


def build_a3(base, gravel, log, feat, names, aoi_mask, grid):
    removed = log[log["action"].str.startswith("removed") & ~(log["source"] == "grey_plain")]
    rm5 = set(removed.loc[removed["source"].str.startswith("step5_"), "id"])
    rm8 = set(removed.loc[removed["source"].str.startswith("step8_"), "id"])
    base3, gravel3 = base[~base["sample_id"].isin(rm5)], gravel[~gravel["sample_id"].isin(rm8)]
    step10 = {int(r["id"]): (float(r["x"]), float(r["y"]), r["label"])
              for r in csv.DictReader(open(GREY_LABELS_CSV, encoding="utf-8-sig"))}
    reviewed = {int(r.id): r.review for r in log[log["source"] == "grey_plain"].itertuples()}
    current = {pid: reviewed.get(pid, lab) for pid, (_, _, lab) in step10.items()}
    grey11 = gpd.read_file(GREY11_GPKG).set_index("point_id", drop=False)
    a = pd.concat([base, gravel], ignore_index=True)
    fold_of = dict(zip(a["block"], a["fold"]))
    b = grid["bounds"]
    next_id = int(max(a["sample_id"].max(), grey11["sample_id"].max())) + 1
    rows = []
    for pid, lab in sorted(current.items()):
        if lab not in GREY_CLASS:
            continue
        if pid in grey11.index:
            r = grey11.loc[pid].copy()
        else:   # Step 10 X point now labelled U/N: new sample, fold by the block rule
            x, y = step10[pid][:2]
            col = int(round((x - b["xmin"]) / PIXEL - 0.5))
            row = int(round((b["ymax"] - y) / PIXEL - 0.5))
            blk = f"E{int(x // 1000)}_N{int(y // 1000)}"
            if blk not in fold_of:
                stop(f"Grey-plain point {pid} lies in a block without samples; fold rule needs extending.")
            r = pd.Series({"sample_id": next_id, "x": x, "y": y, "row": row, "col": col, "in_aoi": 1,
                           "zone": next(n for n, lo, hi in step4.ZONES if lo <= y < hi), "block": blk,
                           "fold": fold_of[blk], "point_id": pid,
                           **{n: round(float(feat[i][row, col]), 6) for i, n in enumerate(names)},
                           "geometry": shapely.Point(x, y)})
            next_id += 1
        r["class"], r["stratum"] = GREY_CLASS[lab]
        r["label"] = lab
        rows.append(r)
    grey3 = gpd.GeoDataFrame(pd.DataFrame(rows), geometry="geometry", crs=grid["crs"])
    a3 = pd.concat([base3, gravel3, grey3], ignore_index=True)
    if a3["sample_id"].duplicated().any():
        stop("Duplicate sample IDs in A3.")
    return gpd.GeoDataFrame(a3, geometry="geometry", crs=grid["crs"]), grey3, rm5 | rm8


def main():
    parser = argparse.ArgumentParser(description="Step 13: apply the blind review; model A3 (2003).")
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

    # ------------------------------------------------------------------ 1. apply the rule
    print("[1/6] Blind-review labels -> rule (CLAUDE.md) -> change log")
    log = review_changes()
    print(f"  review labels: " + " | ".join(f"{k} {v}" for k, v in sorted(Counter(log["review"]).items())))
    tab = pd.crosstab([log["source"], log["previous"]], log["review"], margins=True, margins_name="total")
    print("  source / previous label x review label:")
    print("    " + tab.to_string().replace("\n", "\n    "))
    changed = log["review"] != log["previous"]
    print(f"  labels changed (review != previous): {int(changed.sum())} of {len(log)}")
    for (src_name, action), n in log.groupby(["source", "action"]).size().items():
        print(f"    {src_name:<20} {action:<24} {n}")
    log_out = log[["code", "source", "id", "x", "y", "previous", "review", "action", "new_class", "selection"]]
    write_bytes_guarded(CHANGES_CSV, csv_bytes(list(log_out.columns), log_out.itertuples(index=False)), args.overwrite)

    # ------------------------------------------------------------------ 2. samples
    print("\n[2/6] Training samples")
    base, gravel, grey11 = (gpd.read_file(p) for p in (SAMPLES_GPKG, GRAVEL_GPKG, GREY11_GPKG))
    a_df = pd.concat([base, gravel], ignore_index=True)
    a2_df = pd.concat([a_df, grey11], ignore_index=True)
    a3_df, grey3, removed_ids = build_a3(base, gravel, log, feat, names, aoi_mask, grid)
    samples = {"A": a_df, "A2": a2_df, "A3": a3_df}
    for m, df in samples.items():
        nu, nn = int((df["class"] == 1).sum()), int((df["class"] == 0).sum())
        flag = "" if 100 <= nu <= 250 and 100 <= nn <= 250 else "  <- outside the 100-250 per-class target"
        print(f"  {m:<3} {len(df)} samples: urban {nu} / non-urban {nn} (ratio {nn / nu:.2f}){flag}")
    print(f"  A3: {len(removed_ids)} Step 5 samples removed; grey-plain samples {len(grey3)} "
          f"(U {int((grey3['class'] == 1).sum())}, N {int((grey3['class'] == 0).sum())})")
    print("  A3 samples per fold: " + " | ".join(
        f"{k}: {int((a3_df['fold'] == k).sum())} (U {int(((a3_df['fold'] == k) & (a3_df['class'] == 1)).sum())})"
        for k in range(1, N_FOLDS + 1)))
    cols = COLUMNS + ["point_id", "label"] + names
    a3_out = a3_df.copy()
    a3_out["point_id"] = a3_out["point_id"].astype("Int64") if "point_id" in a3_out else pd.NA
    a3_out["label"] = a3_out["label"].fillna("") if "label" in a3_out else ""
    write_bytes_guarded(A3_CSV, csv_bytes(cols, a3_out[cols].astype(object).where(a3_out[cols].notna(), "")
                                          .itertuples(index=False)), args.overwrite)
    if A3_GPKG.exists():
        old = gpd.read_file(A3_GPKG)
        same = len(old) == len(a3_df) and all(np.array_equal(old[c].to_numpy(), a3_df[c].to_numpy())
                                              for c in COLUMNS + names)
        if same:
            print(f"  unchanged (identical samples exist): {rel(A3_GPKG)}")
        elif not args.overwrite:
            stop(f"{rel(A3_GPKG)} exists and differs; NOT overwritten (use --overwrite).")
        else:
            A3_GPKG.unlink()
    if not A3_GPKG.exists():
        gpkg = a3_df[cols + ["geometry"]].copy()
        gpkg["label"] = gpkg["label"].fillna("")
        gpkg.to_file(A3_GPKG, layer="samples_2003_A3", driver="GPKG")
        print(f"  saved: {rel(A3_GPKG)} ({len(a3_df)} samples)")

    # ------------------------------------------------------------------ 3. CV on the same samples
    print("\n[3/6] Spatial 5-fold CV, every model evaluated on the A3 samples (reviewed labels)")
    res = {}
    for m in MODELS:
        pred = fold_predictions(to_fc(samples[m], F11), a3_df)
        per, mean, sd, pooled = step6.evaluate(a3_df, pred)
        commission, recall = step6.diagnose(a3_df, pred)
        gu = (a3_df["stratum"] == "grey_plain_urban").to_numpy()
        res[m] = {"pred": pred, "per": per, "mean": mean, "sd": sd, "pooled": pooled, "commission": commission,
                  "recall": recall, "grey_u": (int(gu.sum()), int((pred[gu] == 1).sum()))}
    print(f"  {'metric':<10}" + "".join(f"{m:>22}" for m in MODELS))
    for k in step6.METRICS:
        print(f"  {k:<10}" + "".join(f"{res[m]['mean'][k]:>14.3f} +/- {res[m]['sd'][k]:.3f}" for m in MODELS))

    # ------------------------------------------------------------------ 4. map A3
    print("\n[4/6] Map A3 (trained on all its samples) and automatic grid check")
    groups = {}
    with open(SCENES_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            groups.setdefault(r["date"], []).append((int(r["mosaic_priority"]), r["scene_id"]))
    dates = [(d, [s for _, s in sorted(v, reverse=True)]) for d, v in sorted(groups.items())]
    rect = ee.Geometry.Rectangle([b["xmin"] - 2 * PIXEL, b["ymin"] - 2 * PIXEL, b["xmax"] + 2 * PIXEL,
                                  b["ymax"] + 2 * PIXEL], grid["crs"], False)   # as for maps A and A2
    with contextlib.redirect_stdout(io.StringIO()):
        feat_img, _ = step3.build_stack(dates, rect)
    clf = rf().train(features=to_fc(a3_df, F11), classProperty="class", inputProperties=F11)
    urban = feat_img.select(F11).classify(clf).clip(region_ee)
    tags = {"STATUS": "PROVISIONAL - model A3 (A + reviewed grey-plain labels - removed Step 5 samples), not final",
            "MODEL": f"smileRandomForest {step6.RF_PARAMS}; features: {', '.join(F11)}",
            "SAMPLES": f"{len(a3_df)} (Step 5 kept + gravel plain + grey plain, after the blind review)",
            "VALUES": "1 = urban, 0 = non-urban, 255 = NoData outside the AOI",
            "SCRIPT": "scripts/13_apply_review_2003.py"}
    step3.write_raster_guarded(MAP_TIF["A3"], step3.fetch_on_grid(urban.unmask(URBAN_NODATA, False).toUint8(), grid),
                               ["urban"], "uint8", URBAN_NODATA, grid, tags, args.overwrite)
    maps = {}
    for m in MODELS:
        if m != "A3":
            print(f"  map {m} (earlier step):")
        maps[m] = step3.check_export(MAP_TIF[m], ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
        if not set(np.unique(maps[m][aoi_mask]).tolist()) <= {0, 1}:
            stop(f"Map {m} has values other than 0/1 inside the AOI.")

    # ------------------------------------------------------------------ 5. areas
    print(f"\n[5/6] Urban area, candidate false alarms (> {FA_DIST_M} m from GHSL built), sanity references")
    with contextlib.redirect_stdout(io.StringIO()):
        built, window, moll = step4.fetch_ghsl(aoi)
    polys, _ = step4.cell_polygons(window, moll)
    f = {e: built[e] / step4.CELL ** 2 for e in step4.EPOCHS}
    rows, cols_ = np.nonzero(aoi_mask)
    x = b["xmin"] + (cols_ + 0.5) * PIXEL
    y = b["ymax"] - (rows + 0.5) * PIXEL
    boxes = shapely.box(x - PIXEL / 2, y - PIXEL / 2, x + PIXEL / 2, y + PIXEL / 2)
    pairs, d = shapely.STRtree(polys[(f[step4.EPOCHS[0]] > 0) | (f[step4.EPOCHS[1]] > 0)]).query_nearest(
        boxes, return_distance=True, all_matches=False)
    dist = np.full(rows.size, np.nan)
    dist[pairs[0]] = d
    far = np.zeros(aoi_mask.shape, bool)
    far[rows[dist > FA_DIST_M], cols_[dist > FA_DIST_M]] = True
    t_ghsl = next(float(r["value"]) for r in csv.DictReader(open(THRESH_CSV, encoding="utf-8"))
                  if r["parameter"] == "T_ghsl")
    idx = shapely.STRtree(polys[np.minimum(f[step4.EPOCHS[0]], f[step4.EPOCHS[1]]) >= t_ghsl]).query(
        shapely.points(x, y), predicate="within")[0]
    core = np.zeros(aoi_mask.shape, bool)
    core[rows[idx], cols_[idx]] = True
    gwin = np.zeros(aoi_mask.shape, bool)
    inw = (x >= GREY_WINDOW[0]) & (x <= GREY_WINDOW[1]) & (y >= GREY_WINDOW[2]) & (y <= GREY_WINDOW[3])
    gwin[rows[inw], cols_[inw]] = True
    row_y = b["ymax"] - (np.arange(aoi_mask.shape[0]) + 0.5) * PIXEL
    zone_mask = {z: np.broadcast_to(((row_y >= lo) & (row_y < hi))[:, None], aoi_mask.shape)
                 for z, lo, hi in step4.ZONES}
    n_aoi = int(aoi_mask.sum())
    km2 = lambda mk: mk.sum() * PIXEL_AREA / 1e6  # noqa: E731
    for m in MODELS:
        u = (maps[m] == 1) & aoi_mask
        res[m].update({"u": u, "fa": u & far, "urban_km2": km2(u), "urban_pct": 100 * u.sum() / n_aoi,
                       "fa_km2": km2(u & far), "fa_pct": 100 * (u & far).sum() / max(u.sum(), 1),
                       "zone_km2": {z: km2(u & zm) for z, zm in zone_mask.items()},
                       "fa_zone": {z: km2(u & far & zm) for z, zm in zone_mask.items()},
                       "grey_km2": km2(u & gwin), "core_pct": 100 * (u & core).sum() / core.sum()})
        print(f"  {m:<3} urban {res[m]['urban_km2']:7.3f} km2 ({res[m]['urban_pct']:4.1f}% of AOI) | candidate false "
              f"alarms {res[m]['fa_km2']:6.3f} km2 | grey-plain window {res[m]['grey_km2']:5.3f} km2 | GHSL persistent "
              f"cells mapped urban {res[m]['core_pct']:4.1f}%")
    diffs = {}
    for ref_m in ("A", "A2"):
        lost, gained = res[ref_m]["u"] & ~res["A3"]["u"], res["A3"]["u"] & ~res[ref_m]["u"]
        diffs[ref_m] = (km2(lost), km2(gained))
        print(f"  {ref_m} -> A3: {km2(lost):.3f} km2 no longer urban, {km2(gained):.3f} km2 newly urban")

    # ------------------------------------------------------------------ 6. tables and quicklook
    print("\n[6/6] Tables and quicklook")
    out = [["samples urban / non-urban"] + [f"{int((samples[m]['class'] == 1).sum())} / "
                                            f"{int((samples[m]['class'] == 0).sum())}" for m in MODELS],
           [f"evaluation set (same for all models)", f"A3 samples, n = {len(a3_df)}", "", ""]]
    for k in step6.METRICS:
        out.append([f"{k} mean"] + [round(res[m]["mean"][k], 4) for m in MODELS])
        out.append([f"{k} SD"] + [round(res[m]["sd"][k], 4) for m in MODELS])
    for k in step6.COUNTS[2:] + step6.METRICS:
        vals = [res[m]["pooled"][k] for m in MODELS]
        out.append([f"pooled {k}"] + [v if isinstance(v, int) else round(v, 4) for v in vals])
    for st in res["A3"]["commission"]:
        out.append([f"commission {st} (% predicted urban)"] + [
            f"{100 * res[m]['commission'][st][1] / res[m]['commission'][st][0]:.1f} "
            f"({res[m]['commission'][st][1]}/{res[m]['commission'][st][0]})" for m in MODELS])
    for z in step6.ZONES:
        out.append([f"urban recall {z}"] + [
            f"{res[m]['recall'][z][1] / res[m]['recall'][z][0]:.3f} ({res[m]['recall'][z][1]}/{res[m]['recall'][z][0]})"
            for m in MODELS])
    if res["A3"]["grey_u"][0]:
        out.append(["recall grey_plain_urban"] + [f"{res[m]['grey_u'][1]}/{res[m]['grey_u'][0]}" for m in MODELS])
    out += [["urban area (km2)"] + [round(res[m]["urban_km2"], 3) for m in MODELS],
            ["urban % of AOI"] + [round(res[m]["urban_pct"], 2) for m in MODELS]]
    out += [[f"urban area {z} (km2)"] + [round(res[m]["zone_km2"][z], 3) for m in MODELS] for z, _, _ in step4.ZONES]
    out += [[f"candidate false-alarm area > {FA_DIST_M} m (km2)"] + [round(res[m]["fa_km2"], 3) for m in MODELS],
            ["candidate false alarms % of urban"] + [round(res[m]["fa_pct"], 2) for m in MODELS]]
    out += [[f"candidate false-alarm area {z} (km2)"] + [round(res[m]["fa_zone"][z], 3) for m in MODELS]
            for z, _, _ in step4.ZONES]
    out += [["urban area in the grey-plain window (km2)"] + [round(res[m]["grey_km2"], 3) for m in MODELS],
            [f"urban % of GHSL persistent-cell pixels (>= {t_ghsl}; sanity reference)"]
            + [round(res[m]["core_pct"], 2) for m in MODELS],
            ["A -> A3 / A2 -> A3: no longer urban (km2)", f"{diffs['A'][0]:.3f}", f"{diffs['A2'][0]:.3f}", "-"],
            ["A -> A3 / A2 -> A3: newly urban (km2)", f"{diffs['A'][1]:.3f}", f"{diffs['A2'][1]:.3f}", "-"]]
    for r in out:
        print(f"    {r[0]:<58}" + "".join(f"{str(v):>18}" for v in r[1:]))
    write_bytes_guarded(CMP_CSV, csv_bytes(["metric"] + list(MODELS), out), args.overwrite)
    cv_rows = [[m, k] + [p[c] for c in step6.COUNTS] + [round(p[c], 4) for c in step6.METRICS]
               for m in MODELS for k, p in res[m]["per"].items()]
    write_bytes_guarded(CV_CSV, csv_bytes(["model", "fold"] + step6.COUNTS + step6.METRICS, cv_rows), args.overwrite)

    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    rgb = []
    for i in (2, 1, 0):
        lo, hi = np.percentile(feat[i][aoi_mask], (2, 98))
        rgb.append(np.clip((feat[i] - lo) / (hi - lo), 0, 1))
    rgba = np.dstack(rgb + [aoi_mask.astype(float)])
    north = aoi_mask & np.broadcast_to((row_y >= 2962000.0)[:, None], aoi_mask.shape)
    nr, nc = np.nonzero(north)
    zooms = (("City and the gravel / grey plains", (587.6, 595.3, 2955.6, 2962.4)),
             ("Grey plain and east strip (window dashed)", (590.0, 593.6, 2955.6, 2959.8)),
             ("North-resorts zone", ((b["xmin"] + nc.min() * PIXEL) / 1e3 - 0.2, (b["xmin"] + (nc.max() + 1) * PIXEL) / 1e3 + 0.2,
                                     2962.0, (b["ymax"] - nr.min() * PIXEL) / 1e3 + 0.1)))
    removed = log[log["action"].str.startswith("removed") & (log["source"] != "grey_plain")]
    urban3 = a3_df[a3_df["class"] == 1]
    greyn = a3_df[a3_df["stratum"] == "grey_plain"]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(3, 4, figsize=(18, 16.5), dpi=130, facecolor=SURFACE)
    titles = ["True colour 2003 + A3 samples"] + [
        f"{m}: urban {res[m]['urban_km2']:.2f} km2, false alarms {res[m]['fa_km2']:.2f} km2" for m in MODELS]
    for (zname, (zx0, zx1, zy0, zy1)), row_axes in zip(zooms, axes):
        for k, ax in enumerate(row_axes):
            ax.imshow(rgba, extent=extent, interpolation="nearest")
            if k == 0:
                ax.scatter(gravel["x"] / 1e3, gravel["y"] / 1e3, s=10, color=GRAVEL_C, edgecolors="white", linewidths=0.3)
                ax.scatter(greyn["x"] / 1e3, greyn["y"] / 1e3, s=12, color="white", edgecolors=INK, linewidths=0.4)
                ax.scatter(urban3["x"] / 1e3, urban3["y"] / 1e3, s=12, color=URBAN_C, edgecolors="white", linewidths=0.4)
                ax.scatter(removed["x"] / 1e3, removed["y"] / 1e3, s=22, marker="x", color=FA_C, linewidths=1.1)
            else:
                m = MODELS[k - 1]
                ov = np.zeros(aoi_mask.shape + (4,))
                ov[res[m]["u"] & ~res[m]["fa"]] = matplotlib.colors.to_rgba(URBAN_C, 0.6)
                ov[res[m]["fa"]] = matplotlib.colors.to_rgba(FA_C, 0.9)
                ax.imshow(ov, extent=extent, interpolation="nearest")
            ax.add_patch(Rectangle((GREY_WINDOW[0] / 1e3, GREY_WINDOW[2] / 1e3), (GREY_WINDOW[1] - GREY_WINDOW[0]) / 1e3,
                                   (GREY_WINDOW[3] - GREY_WINDOW[2]) / 1e3, fill=False, edgecolor=INK, lw=0.8, ls="--"))
            ax.set_xlim(zx0, zx1)
            ax.set_ylim(zy0, zy1)
            ax.set_title(f"{zname}\n{titles[k]}" if k == 0 else titles[k], loc="left", color=INK, fontsize=8.5,
                         fontweight="bold")
            ax.tick_params(labelsize=7, colors=MUTED)
    handles = [Line2D([], [], ls="", marker="o", ms=4.5, color=URBAN_C, mec="white", mew=0.4,
                      label=f"A3 urban samples ({len(urban3)})"),
               Line2D([], [], ls="", marker="o", ms=4.5, color="white", mec=INK, mew=0.4,
                      label=f"A3 grey-plain N samples ({len(greyn)})"),
               Line2D([], [], ls="", marker="o", ms=4, color=GRAVEL_C, mec="white", mew=0.3,
                      label=f"gravel-plain samples ({len(gravel)})"),
               Line2D([], [], ls="", marker="x", ms=6, color=FA_C, mew=1.1,
                      label=f"Step 5 samples removed by the review ({len(removed)})"),
               Patch(color=URBAN_C, alpha=0.6, label=f"urban within {FA_DIST_M} m of GHSL built"),
               Patch(color=FA_C, alpha=0.9, label=f"urban > {FA_DIST_M} m from GHSL built (candidate false alarm)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, -0.02), frameon=False, ncol=3,
               labelcolor=INK2)
    fig.suptitle("Safaga 2003 - models A, A2 and A3 (after the blind review). PROVISIONAL; dashed = grey-plain "
                 "labelling window", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 13 COMPLETE (model A3 provisional; nothing finalised).")


if __name__ == "__main__":
    main()
