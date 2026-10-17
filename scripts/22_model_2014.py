"""
Step 22 - 2014 model: blind-review rule (Step 21 labels), A3b balancing, spatial CV, provisional map, and
comparison with the frozen 2003 map. Same pipeline as the frozen 2003 model (CLAUDE.md consistency rule).

Safaga Urban Growth Modeling (MSc thesis).

  1. Rule (as 2003): grey-plain points take their 2014 blind label (U -> class 1 'grey_plain_urban',
     N -> class 0 'grey_plain', X excluded); Step 20 samples are kept if the review confirms their class and
     removed otherwise (opposite label or X), never converted; every change logged. A grey-plain point
     closer than 90 m to a kept 2014 sample is dropped; grey-plain folds by the Step 11 block rule.
  2. A3b balancing: non-urban randomly subsampled to the urban count, stratified by stratum
     (proportional, largest remainder, >= 1 per stratum, seed 42) - Step 14 function.
  3. Spatial 5-fold CV of the balanced model on all reviewed samples (fold k predicted by the model trained
     outside fold k); the 11 features; smileRandomForest 700 trees, minLeafPopulation 2, bagFraction 0.7,
     seed 42.
  4. Map 2014/Safaga_Urban_2014_provisional.tif (model trained on all balanced samples; grid check);
     frozen only after the author's approval.
  5. Urban area 2003 vs 2014 (pixel count x 900 m2; pixelArea cross-check), total and civilian (excluding
     the restricted special-use area, internal provisional mask of Step 16), change matrix by zone, and
     sanity references (GHSL 2010/2015, not accuracy).

Outputs:
  Tables/22_review_changes_2014.csv, Tables/22_samples_reviewed_2014.csv, 2014/samples_2014_reviewed.gpkg,
  Tables/22_samples_balanced_2014.csv, Tables/22_cv_2014.csv, Tables/22_model_2014.csv,
  Tables/22_urban_area_2003_2014.csv, 2014/Safaga_Urban_2014_provisional.tif,
  2014/quicklooks/22_map_2014.png, 2014/quicklooks/22_change_2003_2014.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/22_model_2014.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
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
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s6 = load("cv2003", ROOT / "scripts" / "06_spatialcv_2003.py")
s13 = load("review2003", ROOT / "scripts" / "13_apply_review_2003.py")
s14 = load("balance2003", ROOT / "scripts" / "14_final_2003.py")
s16 = load("freeze2003", ROOT / "scripts" / "16_freeze_2003.py")
s18 = load("comp2014", ROOT / "scripts" / "18_composite2014_features.py")
s19 = load("seeds2014", ROOT / "scripts" / "19_seeds_2014.py")
c3, s4 = s18.c3, s19.s4
F11 = s6.FEATURE_SETS["noElevation"]

YEAR = "2014"
FEAT_TIF = ROOT / YEAR / "Safaga_feat2014.tif"
SAMPLES = ROOT / YEAR / "samples_2014.gpkg"
GRAVEL = ROOT / YEAR / "samples_2014_gravel.gpkg"
LABELS_CSV = ROOT / YEAR / "labelling" / "review_2014_labels.csv"
KEY_CSV = ROOT / YEAR / "labelling" / "review_2014_KEY.csv"
SCENES_CSV = ROOT / "Tables" / "18_composite2014_scenes.csv"
CAND_GPKG = ROOT / YEAR / "candidates_2014.gpkg"
MAP_2003 = ROOT / "2003" / "Safaga_Urban_2003_Final.tif"
MAP_TIF = ROOT / YEAR / "Safaga_Urban_2014_provisional.tif"
CHANGES_CSV = ROOT / "Tables" / "22_review_changes_2014.csv"
REVIEWED_CSV = ROOT / "Tables" / "22_samples_reviewed_2014.csv"
REVIEWED_GPKG = ROOT / YEAR / "samples_2014_reviewed.gpkg"
BALANCED_CSV = ROOT / "Tables" / "22_samples_balanced_2014.csv"
CV_CSV = ROOT / "Tables" / "22_cv_2014.csv"
CARD_CSV = ROOT / "Tables" / "22_model_2014.csv"
AREA_CSV = ROOT / "Tables" / "22_urban_area_2003_2014.csv"
QL_DIR = ROOT / YEAR / "quicklooks"
PIXEL, PIXEL_AREA, URBAN_NODATA, N_FOLDS = 30, 900.0, 255, 5
COLUMNS = ["sample_id", "x", "y", "row", "col", "in_aoi", "class", "stratum", "zone", "block", "fold", "point_id", "label"]
GREY_CLASS = {"U": (1, "grey_plain_urban"), "N": (0, "grey_plain")}
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
URBAN_C, NEW_C = "#2a78d6", "#eb6834"
write_bytes_guarded, csv_bytes, rel, stop = c3.write_bytes_guarded, c3.csv_bytes, c3.rel, c3.stop


def review_changes():
    labels = {r["code"]: r["label"] for r in csv.DictReader(open(LABELS_CSV, encoding="utf-8-sig"))}
    key = list(csv.DictReader(open(KEY_CSV, encoding="utf-8-sig")))
    if set(labels) != {r["code"] for r in key} or any(v not in ("U", "N", "X") for v in labels.values()):
        stop("Review labels and key do not match, or labels other than U / N / X.")
    log = []
    for r in key:
        prev, rev, src = r["previous"], labels[r["code"]], r["source"]
        if src == "grey_plain":
            action, new = ("removed (X)", "") if rev == "X" else (f"labelled {rev}", GREY_CLASS[rev][0])
        elif rev == prev:
            action, new = "kept (confirmed)", 1 if prev == "U" else 0
        else:
            action, new = ("removed (X)" if rev == "X" else "removed (contradicted)"), ""
        log.append({"code": r["code"], "source": src, "id": int(r["id"]), "x": float(r["x"]), "y": float(r["y"]),
                    "previous": prev, "review": rev, "action": action, "new_class": new, "selection": r["selection"]})
    return pd.DataFrame(log)


def build_reviewed(log, grid, feat, names, aoi_mask):
    b = grid["bounds"]
    base, gravel = gpd.read_file(SAMPLES), gpd.read_file(GRAVEL)
    rem = log[log["action"].str.startswith("removed") & (log["source"] != "grey_plain")]
    rm_gravel = set(rem.loc[rem["source"].str.startswith("step20gravel_"), "id"])
    rm_base = set(rem.loc[rem["source"].str.startswith("step20_"), "id"])
    kept = pd.concat([base[~base["sample_id"].isin(rm_base)], gravel[~gravel["sample_id"].isin(rm_gravel)]],
                     ignore_index=True)
    fold_of = dict(zip(pd.concat([base, gravel])["block"], pd.concat([base, gravel])["fold"]))
    count0 = {k: int(((kept["fold"] == k) & (kept["class"] == 0)).sum()) for k in range(1, N_FOLDS + 1)}
    grey = log[(log["source"] == "grey_plain") & (log["review"] != "X")].sort_values("id")
    rows, dropped = [], 0
    next_id = int(max(base["sample_id"].max(), gravel["sample_id"].max())) + 1
    kr, kc = kept["row"].to_numpy(), kept["col"].to_numpy()
    for _, p in grey.iterrows():
        col = int(round((p["x"] - b["xmin"]) / PIXEL - 0.5))
        row = int(round((b["ymax"] - p["y"]) / PIXEL - 0.5))
        if np.min(np.maximum(np.abs(kr - row), np.abs(kc - col))) < 3:
            dropped += 1
            continue
        rows.append({"sample_id": next_id, "x": p["x"], "y": p["y"], "row": row, "col": col, "in_aoi": int(aoi_mask[row, col]),
                     "class": GREY_CLASS[p["review"]][0], "stratum": GREY_CLASS[p["review"]][1],
                     "zone": next(n for n, lo, hi in s4.ZONES if lo <= p["y"] < hi),
                     "block": f"E{int(p['x'] // 1000)}_N{int(p['y'] // 1000)}", "point_id": int(p["id"]),
                     "label": p["review"], **{n: round(float(feat[i][row, col]), 6) for i, n in enumerate(names)}})
        next_id += 1
    grey_df = pd.DataFrame(rows)
    blocks = grey_df["block"].tolist()
    gcount = {k: sum(fold_of.get(bl) == k for bl in blocks) for k in range(1, N_FOLDS + 1)}
    for blk, n in sorted(((bl, blocks.count(bl)) for bl in set(blocks) - set(fold_of)), key=lambda t: (-t[1], t[0])):
        k = min(gcount, key=lambda k: (gcount[k], count0[k], k))
        fold_of[blk] = k
        gcount[k] += n
    grey_df["fold"] = [fold_of[bl] for bl in blocks]
    grey_gdf = gpd.GeoDataFrame(grey_df, geometry=gpd.points_from_xy(grey_df["x"], grey_df["y"]), crs=grid["crs"])
    reviewed = gpd.GeoDataFrame(pd.concat([kept, grey_gdf], ignore_index=True), geometry="geometry", crs=grid["crs"])
    if reviewed["sample_id"].duplicated().any():
        stop("Duplicate sample IDs.")
    return reviewed, len(rm_base) + len(rm_gravel), dropped


def main():
    parser = argparse.ArgumentParser(description="Step 22: 2014 model, CV and provisional map.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    with rasterio.open(FEAT_TIF) as src:
        feat, names = src.read(), list(src.descriptions)
    try:
        ee.Initialize(project=c3.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        stop(f"Earth Engine initialization failed: {exc}")
    with contextlib.redirect_stdout(io.StringIO()):
        aoi_mask, region_ee = c3.aoi_pixels(aoi, grid)

    print("[1/5] Blind-review rule (as 2003)")
    log = review_changes()
    print("  " + pd.crosstab([log["source"], log["previous"]], log["review"], margins=True,
                             margins_name="total").to_string().replace("\n", "\n  "))
    print(f"  labels changed (Step 20 samples, review != previous): "
          f"{int(((log['source'] != 'grey_plain') & (log['review'] != log['previous'])).sum())} of "
          f"{int((log['source'] != 'grey_plain').sum())}")
    write_bytes_guarded(CHANGES_CSV, csv_bytes(list(log.columns), log.itertuples(index=False)), args.overwrite)
    reviewed, n_removed, n_dropped = build_reviewed(log, grid, feat, names, aoi_mask)
    nu, nn = int((reviewed["class"] == 1).sum()), int((reviewed["class"] == 0).sum())
    print(f"  reviewed samples: {len(reviewed)} (urban {nu} / non-urban {nn}); Step 20 samples removed {n_removed}; "
          f"grey-plain points < 90 m from a kept sample dropped: {n_dropped}")
    out_cols = COLUMNS + names
    rv = reviewed.copy()
    rv["point_id"] = rv.get("point_id", pd.Series(dtype="float")).astype("Int64")
    rv["label"] = rv.get("label", pd.Series(dtype=object)).fillna("")
    write_bytes_guarded(REVIEWED_CSV, csv_bytes(out_cols, rv[out_cols].astype(object).where(rv[out_cols].notna(), "")
                                                .itertuples(index=False)), args.overwrite)
    if not REVIEWED_GPKG.exists() or args.overwrite:
        if REVIEWED_GPKG.exists():
            REVIEWED_GPKG.unlink()
        g = reviewed[out_cols + ["geometry"]].copy()
        g["label"] = g["label"].fillna("")
        g.to_file(REVIEWED_GPKG, layer="samples_2014_reviewed", driver="GPKG")
        print(f"  saved: {rel(REVIEWED_GPKG)}")

    print("\n[2/5] A3b balancing (stratified undersampling of non-urban, seed 42)")
    if nu > nn:
        stop("More urban than non-urban samples: the A3b balancing rule does not apply.")
    bal, counts, alloc = s14.balanced_subset(reviewed)
    print("  non-urban per stratum: " + " | ".join(f"{st} {counts[st]} -> {alloc[st]}" for st in counts.index))
    print(f"  balanced: {len(bal)} (urban {int((bal['class'] == 1).sum())} / non-urban {int((bal['class'] == 0).sum())})")
    write_bytes_guarded(BALANCED_CSV, csv_bytes(["sample_id", "class", "stratum", "zone", "fold"],
                                                bal[["sample_id", "class", "stratum", "zone", "fold"]].itertuples(index=False)),
                        args.overwrite)

    print("\n[3/5] Spatial 5-fold CV on all reviewed samples")
    pred = s13.fold_predictions(s13.to_fc(bal, F11), reviewed)
    per, mean, sd, pooled = s6.evaluate(reviewed, pred)
    commission, recall = s6.diagnose(reviewed, pred)
    for k in s6.METRICS:
        print(f"  {k:<10}{mean[k]:.3f} +/- {sd[k]:.3f}   (2003 A3b: see Tables/15_sensitivity_2003.csv)")
    print("  commission: " + " | ".join(f"{st} {100 * v[1] / v[0]:.0f}% ({v[1]}/{v[0]})" for st, v in commission.items()))
    print("  urban recall: " + " | ".join(f"{z} {v[1]}/{v[0]}" for z, v in recall.items()))
    write_bytes_guarded(CV_CSV, csv_bytes(["fold"] + s6.COUNTS + s6.METRICS,
                                          [[k] + [p[c] for c in s6.COUNTS] + [round(p[c], 4) for c in s6.METRICS]
                                           for k, p in per.items()]), args.overwrite)

    print("\n[4/5] Map 2014 (balanced model trained on all its samples) and grid check")
    groups = {}
    with open(SCENES_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            groups.setdefault(r["date"], []).append((int(r["mosaic_priority"]), r["scene_id"]))
    dates = [(d, [s for _, s in sorted(v, reverse=True)]) for d, v in sorted(groups.items())]
    rect = ee.Geometry.Rectangle([b["xmin"] - 2 * PIXEL, b["ymin"] - 2 * PIXEL, b["xmax"] + 2 * PIXEL,
                                  b["ymax"] + 2 * PIXEL], grid["crs"], False)
    with contextlib.redirect_stdout(io.StringIO()):
        feat_img, _ = c3.build_stack(dates, rect)
    clf = s13.rf().train(features=s13.to_fc(bal, F11), classProperty="class", inputProperties=F11)
    urban_img = feat_img.select(F11).classify(clf).clip(region_ee)
    tags = {"STATUS": "PROVISIONAL - 2014 map (A3b pipeline), pending the author's approval",
            "MODEL": f"smileRandomForest {s6.RF_PARAMS}; features: {', '.join(F11)}",
            "SAMPLES": f"{len(bal)} balanced ({int((bal['class'] == 1).sum())} urban / {int((bal['class'] == 0).sum())} non-urban)",
            "COMPOSITE": "Landsat 8 OLI C2 L2, June-October 2014 median of per-date mosaics (Tables/18_composite2014_scenes.csv)",
            "VALUES": "1 = urban, 0 = non-urban, 255 = NoData outside the AOI", "SCRIPT": "scripts/22_model_2014.py"}
    c3.write_raster_guarded(MAP_TIF, c3.fetch_on_grid(urban_img.unmask(URBAN_NODATA, False).toUint8(), grid),
                            ["urban"], "uint8", URBAN_NODATA, grid, tags, args.overwrite)
    m14 = c3.check_export(MAP_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
    with contextlib.redirect_stdout(io.StringIO()):
        m03 = c3.check_export(MAP_2003, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
    if not set(np.unique(m14[aoi_mask]).tolist()) <= {0, 1}:
        stop("The 2014 map has values other than 0/1 inside the AOI.")

    print("\n[5/5] Urban area 2003 vs 2014 and change")
    with contextlib.redirect_stdout(io.StringIO()):
        parea = c3.fetch_on_grid(ee.Image.pixelArea().toFloat(), grid)[0]
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    rb = s16.RESTRICTED_BOX
    restricted = aoi_mask & (px >= rb[0]) & (px <= rb[1]) & (py >= rb[2]) & (py <= rb[3])
    u03, u14 = (m03 == 1) & aoi_mask, (m14 == 1) & aoi_mask
    km2 = lambda m: m.sum() * PIXEL_AREA / 1e6  # noqa: E731
    zones = [("AOI", aoi_mask)] + [(z, aoi_mask & (py >= lo) & (py < hi)) for z, lo, hi in s4.ZONES]
    area_rows = []
    for scope, civil in (("total", aoi_mask), ("civilian", aoi_mask & ~restricted)):
        for zname, zm in zones:
            m = zm & civil
            a03, a14 = km2(u03 & m), km2(u14 & m)
            area_rows.append([scope, zname, round(a03, 4), round(a14, 4), round(a14 - a03, 4),
                              round(100 * (a14 - a03) / a03, 1) if a03 else "", round(km2(u03 & u14 & m), 4),
                              round(km2(~u03 & u14 & m), 4), round(km2(u03 & ~u14 & m), 4)])
    area_rows.append(["total", "AOI (pixelArea cross-check)", round(float(parea[u03].sum()) / 1e6, 4),
                      round(float(parea[u14].sum()) / 1e6, 4), "", "", "", "", ""])
    hdr = ["scope", "zone", "urban_2003_km2", "urban_2014_km2", "change_km2", "change_pct", "persistent_km2",
           "new_2014_km2", "lost_km2"]
    print(f"  {'scope':<9}{'zone':<30}{'2003':>8}{'2014':>8}{'change':>9}{'%':>8}{'persist':>9}{'new':>8}{'lost':>8}")
    for r in area_rows:
        print(f"  {r[0]:<9}{r[1]:<30}" + "".join(f"{str(v):>8} " for v in r[2:]))
    write_bytes_guarded(AREA_CSV, csv_bytes(hdr, area_rows), args.overwrite)
    with contextlib.redirect_stdout(io.StringIO()):
        built, window, moll = s19.fetch_ghsl(aoi)
    polys, _ = s4.cell_polygons(window, moll)
    f = {e: built[e] / s4.CELL ** 2 for e in s4.EPOCHS}
    rows, cols = np.nonzero(aoi_mask)
    x, y = b["xmin"] + (cols + 0.5) * PIXEL, b["ymax"] - (rows + 0.5) * PIXEL
    boxes = shapely.box(x - PIXEL / 2, y - PIXEL / 2, x + PIXEL / 2, y + PIXEL / 2)
    pairs, d = shapely.STRtree(polys[(f[s19.E0] > 0) | (f[s19.E1] > 0)]).query_nearest(boxes, return_distance=True,
                                                                                      all_matches=False)
    dist = np.full(rows.size, np.nan)
    dist[pairs[0]] = d
    far = np.zeros(aoi_mask.shape, bool)
    far[rows[dist > 300], cols[dist > 300]] = True
    gard = gpd.read_file(CAND_GPKG)
    gard = gard[gard["stratum"] == "vegetation_garden"]
    rv_r = ((b["ymax"] - log["y"]) / PIXEL - 0.5).round().astype(int).to_numpy()
    rv_c = ((log["x"] - b["xmin"]) / PIXEL - 0.5).round().astype(int).to_numpy()
    rvm = m14[rv_r, rv_c] == 1
    review_hit = {lab: f"{int((rvm & (log['review'] == lab).to_numpy()).sum())}/{int((log['review'] == lab).sum())}"
                  for lab in ("U", "N", "X")}
    print(f"  sanity (not accuracy): candidate false alarms {km2(u14 & far):.3f} km2 | garden candidates mapped urban "
          f"{int((m14[gard['row'], gard['col']] == 1).sum())}/{len(gard)} | review points mapped urban: "
          + ", ".join(f"{k} {v}" for k, v in review_hit.items()))
    card = [["model", "2014, A3b pipeline (CLAUDE.md consistency rule)"], ["features", ", ".join(F11)],
            ["classifier", f"smileRandomForest {s6.RF_PARAMS}"],
            ["review labels U / N / X", " / ".join(str(int((log["review"] == k).sum())) for k in ("U", "N", "X"))],
            ["Step 20 samples removed by the review", n_removed], ["grey-plain points dropped (< 90 m)", n_dropped],
            ["reviewed samples urban / non-urban", f"{nu} / {nn}"],
            ["balanced training samples urban / non-urban", f"{int((bal['class'] == 1).sum())} / {int((bal['class'] == 0).sum())}"]]
    card += [[f"CV {k} mean +/- SD (reviewed samples, n = {len(reviewed)})", f"{mean[k]:.4f} +/- {sd[k]:.4f}"]
             for k in s6.METRICS]
    card += [[f"commission {st} (%)", round(100 * v[1] / v[0], 1)] for st, v in commission.items()]
    card += [[f"urban recall {z}", f"{v[1]}/{v[0]}"] for z, v in recall.items()]
    card += [["urban 2014 (km2)", round(km2(u14), 4)], ["candidate false alarms (km2; sanity)", round(km2(u14 & far), 4)],
             ["garden candidates mapped urban", f"{int((m14[gard['row'], gard['col']] == 1).sum())}/{len(gard)}"],
             ["status", "provisional; frozen only after the author's approval"]]
    write_bytes_guarded(CARD_CSV, csv_bytes(["item", "value"], card), args.overwrite)

    with rasterio.open(FEAT_TIF) as src:
        f3 = src.read([3, 2, 1]).astype("float64")
    rgb = np.dstack([np.clip((band - np.percentile(band[aoi_mask], 2)) /
                             (np.percentile(band[aoi_mask], 98) - np.percentile(band[aoi_mask], 2)), 0, 1) for band in f3]
                    + [aoi_mask.astype(float)])
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    north = aoi_mask & (py >= 2962000.0)
    nr, nc = np.nonzero(north)
    zooms = (("Whole AOI", extent), ("City and the plains", (587.6, 595.3, 2955.6, 2962.4)),
             ("South", (591.4, 594.4, 2952.0, 2957.0)),
             ("North-resorts zone", ((b["xmin"] + nc.min() * PIXEL) / 1e3 - 0.2, (b["xmin"] + (nc.max() + 1) * PIXEL) / 1e3 + 0.2,
                                     2962.0, (b["ymax"] - nr.min() * PIXEL) / 1e3 + 0.1)))
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    layers = {"22_map_2014.png": ([(u14, URBAN_C, 0.65, f"urban 2014 ({km2(u14):.2f} km2)")],
                                  "Safaga 2014 - urban map (PROVISIONAL, A3b pipeline). Background: 2014 Landsat composite"),
              "22_change_2003_2014.png": ([(u03 & u14, URBAN_C, 0.6, f"urban in 2003 and 2014 ({km2(u03 & u14):.2f} km2)"),
                                           (~u03 & u14, NEW_C, 0.9, f"new urban 2003-2014 ({km2(~u03 & u14):.2f} km2)"),
                                           (u03 & ~u14, INK, 0.85, f"urban 2003 only ({km2(u03 & ~u14):.2f} km2)")],
                                          "Safaga 2003 -> 2014 urban change (2014 map PROVISIONAL). Background: 2014 Landsat composite")}
    for fname, (lays, title) in layers.items():
        fig, axes = plt.subplots(1, 4, figsize=(19, 8.2), dpi=140, facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [0.62, 1, 0.9, 1]})
        ov = np.zeros(aoi_mask.shape + (4,))
        for mask, color, alpha, _ in lays:
            ov[mask] = matplotlib.colors.to_rgba(color, alpha)
        for ax, (zname, (zx0, zx1, zy0, zy1)) in zip(axes, zooms):
            ax.imshow(rgb, extent=extent, interpolation="nearest")
            ax.imshow(ov, extent=extent, interpolation="nearest")
            ex, ey = aoi.exterior.xy
            ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=INK, lw=0.6)
            ax.set_xlim(zx0, zx1)
            ax.set_ylim(zy0, zy1)
            ax.set_title(zname, loc="left", color=INK, fontsize=9, fontweight="bold")
            ax.tick_params(labelsize=7, colors=MUTED)
        fig.legend(handles=[Patch(color=c, alpha=a, label=lab) for _, c, a, lab in lays], loc="lower left",
                   bbox_to_anchor=(0.01, -0.02), frameon=False, ncol=3, labelcolor=INK2)
        fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=10)
        fig.tight_layout(rect=(0, 0.02, 1, 0.95))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)
        write_bytes_guarded(QL_DIR / fname, buf.getvalue(), args.overwrite)
    print("\nSTEP 22 COMPLETE (2014 map provisional; awaiting the author's visual review).")


if __name__ == "__main__":
    main()
