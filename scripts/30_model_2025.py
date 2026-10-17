"""
Step 30 - 2025 model: blind-review rule (Step 29e labels), A3b balancing, spatial CV, provisional map, and
comparison with the frozen 2003 and 2014 maps. Same pipeline as Step 22 (CLAUDE.md consistency rule).
No validation against Predicted 2025 here (the frozen prediction is not loaded).

Safaga Urban Growth Modeling (MSc thesis).

  1. Rule (as 2003 / 2014): grey-plain points take their 2025 blind label (U -> class 1 'grey_plain_urban',
     N -> class 0 'grey_plain', X excluded); Step 29d samples are kept if the review confirms their class and
     removed otherwise (opposite label or X), never converted; every change logged. A grey-plain point closer
     than 90 m to a kept 2025 sample is dropped; grey-plain folds by the Step 11 block rule (Step 22 code).
  2. A3b balancing (Step 14 function). 3. Spatial 5-fold CV on all reviewed samples (Step 13 / Step 6 code).
  4. Map 2025/Safaga_Urban_2025_provisional.tif (smileRandomForest 700 trees, minLeafPopulation 2,
     bagFraction 0.7, seed 42; the 11 features); frozen only after the author's approval.
  5. Urban area 2003 / 2014 / 2025 (pixel count x 900 m2; pixelArea cross-check), total and civilian (extended
     restricted-area mask of Step 24, the same for all years), change 2014 -> 2025 by zone, and sanity
     references (GHSL 2015/2020, not accuracy).

Outputs:
  Tables/30_review_changes_2025.csv, Tables/30_samples_reviewed_2025.csv, 2025/samples_2025_reviewed.gpkg,
  Tables/30_samples_balanced_2025.csv, Tables/30_cv_2025.csv, Tables/30_model_2025.csv,
  Tables/30_urban_area_2003_2014_2025.csv, 2025/Safaga_Urban_2025_provisional.tif,
  2025/quicklooks/30_map_2025.png, 2025/quicklooks/30_change_2014_2025.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/30_model_2025.py [--overwrite]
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


s22 = load("model2014", ROOT / "scripts" / "22_model_2014.py")          # rule, balancing, CV, RF (Step 22 code)
s24 = load("growth2003_2014", ROOT / "scripts" / "24_roads_growth_2003_2014.py")
s29c = load("seeds2025", ROOT / "scripts" / "29c_seeds_2025.py")          # 2025 composite, GHSL 2015 / 2020
s6, s13, s14 = s22.s6, s22.s13, s22.s14
c3, s4, s19 = s29c.s29b.c3, s29c.s4, s29c.s19
F11 = s6.FEATURE_SETS["noElevation"]

YEAR = "2025"
FEAT_TIF = ROOT / YEAR / "Safaga_feat2025.tif"
SAMPLES = ROOT / YEAR / "samples_2025.gpkg"
GRAVEL = ROOT / YEAR / "samples_2025_gravel.gpkg"
s22.LABELS_CSV = ROOT / YEAR / "labelling" / "review_2025_labels.csv"     # used by s22.review_changes()
s22.KEY_CSV = ROOT / YEAR / "labelling" / "review_2025_KEY.csv"
SCENES_CSV = ROOT / "Tables" / "29b_composite2025_scenes.csv"
CAND_GPKG = ROOT / YEAR / "candidates_2025.gpkg"
MAP_2003 = ROOT / "2003" / "Safaga_Urban_2003_Final.tif"
MAP_2014 = ROOT / "2014" / "Safaga_Urban_2014_Final.tif"
MAP_TIF = ROOT / YEAR / "Safaga_Urban_2025_provisional.tif"
CHANGES_CSV = ROOT / "Tables" / "30_review_changes_2025.csv"
REVIEWED_CSV = ROOT / "Tables" / "30_samples_reviewed_2025.csv"
REVIEWED_GPKG = ROOT / YEAR / "samples_2025_reviewed.gpkg"
BALANCED_CSV = ROOT / "Tables" / "30_samples_balanced_2025.csv"
CV_CSV = ROOT / "Tables" / "30_cv_2025.csv"
CARD_CSV = ROOT / "Tables" / "30_model_2025.csv"
CARD_2014 = ROOT / "Tables" / "22_model_2014.csv"
AREA_CSV = ROOT / "Tables" / "30_urban_area_2003_2014_2025.csv"
QL_DIR = ROOT / YEAR / "quicklooks"
PIXEL, PIXEL_AREA, URBAN_NODATA, N_FOLDS = 30, 900.0, 255, 5
COLUMNS, GREY_CLASS = s22.COLUMNS, s22.GREY_CLASS
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
URBAN_C, NEW_C = "#2a78d6", "#eb6834"
write_bytes_guarded, csv_bytes, rel, stop = c3.write_bytes_guarded, c3.csv_bytes, c3.rel, c3.stop


def build_reviewed(log, grid, feat, names, aoi_mask):
    """Step 22 build_reviewed with the Step 29d sample sources."""
    b = grid["bounds"]
    base, gravel = gpd.read_file(SAMPLES), gpd.read_file(GRAVEL)
    rem = log[log["action"].str.startswith("removed") & (log["source"] != "grey_plain")]
    rm_gravel = set(rem.loc[rem["source"].str.startswith("step29dgravel_"), "id"])
    rm_base = set(rem.loc[rem["source"].str.startswith("step29d_"), "id"])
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
    parser = argparse.ArgumentParser(description="Step 30: 2025 model, CV and provisional map.")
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

    print("[1/5] Blind-review rule (as 2003 / 2014)")
    log = s22.review_changes()
    print("  " + pd.crosstab([log["source"], log["previous"]], log["review"], margins=True,
                             margins_name="total").to_string().replace("\n", "\n  "))
    print(f"  labels changed (Step 29d samples, review != previous): "
          f"{int(((log['source'] != 'grey_plain') & (log['review'] != log['previous'])).sum())} of "
          f"{int((log['source'] != 'grey_plain').sum())}")
    write_bytes_guarded(CHANGES_CSV, csv_bytes(list(log.columns), log.itertuples(index=False)), args.overwrite)
    reviewed, n_removed, n_dropped = build_reviewed(log, grid, feat, names, aoi_mask)
    nu, nn = int((reviewed["class"] == 1).sum()), int((reviewed["class"] == 0).sum())
    print(f"  reviewed samples: {len(reviewed)} (urban {nu} / non-urban {nn}); Step 29d samples removed {n_removed}; "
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
        g.to_file(REVIEWED_GPKG, layer="samples_2025_reviewed", driver="GPKG")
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
    ref14 = {r["item"]: r["value"] for r in csv.DictReader(open(CARD_2014, encoding="utf-8"))}
    for k in s6.METRICS:
        v14 = next((v for it, v in ref14.items() if it.startswith(f"CV {k} mean")), "n/a")
        print(f"  {k:<10}{mean[k]:.3f} +/- {sd[k]:.3f}   (2014: {v14})")
    print("  commission: " + " | ".join(f"{st} {100 * v[1] / v[0]:.0f}% ({v[1]}/{v[0]})" for st, v in commission.items()))
    print("  urban recall: " + " | ".join(f"{z} {v[1]}/{v[0]}" for z, v in recall.items()))
    write_bytes_guarded(CV_CSV, csv_bytes(["fold"] + s6.COUNTS + s6.METRICS,
                                          [[k] + [p[c] for c in s6.COUNTS] + [round(p[c], 4) for c in s6.METRICS]
                                           for k, p in per.items()]), args.overwrite)

    print("\n[4/5] Map 2025 (balanced model trained on all its samples) and grid check")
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
    tags = {"STATUS": "PROVISIONAL - 2025 map (A3b pipeline), pending the author's approval",
            "MODEL": f"smileRandomForest {s6.RF_PARAMS}; features: {', '.join(F11)}",
            "SAMPLES": f"{len(bal)} balanced ({int((bal['class'] == 1).sum())} urban / {int((bal['class'] == 0).sum())} non-urban)",
            "COMPOSITE": "Landsat 8/9 OLI C2 L2, June-October 2025 median of per-date mosaics "
                         "(Tables/29b_composite2025_scenes.csv)",
            "VALUES": "1 = urban, 0 = non-urban, 255 = NoData outside the AOI", "SCRIPT": "scripts/30_model_2025.py"}
    c3.write_raster_guarded(MAP_TIF, c3.fetch_on_grid(urban_img.unmask(URBAN_NODATA, False).toUint8(), grid),
                            ["urban"], "uint8", URBAN_NODATA, grid, tags, args.overwrite)
    m25 = c3.check_export(MAP_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
    with contextlib.redirect_stdout(io.StringIO()):
        m03 = c3.check_export(MAP_2003, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
        m14 = c3.check_export(MAP_2014, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
    if not set(np.unique(m25[aoi_mask]).tolist()) <= {0, 1}:
        stop("The 2025 map has values other than 0/1 inside the AOI.")
    print("    PASS  values {0, 1} inside the AOI")

    print("\n[5/5] Urban area 2003 / 2014 / 2025 and change 2014 -> 2025")
    with contextlib.redirect_stdout(io.StringIO()):
        parea = c3.fetch_on_grid(ee.Image.pixelArea().toFloat(), grid)[0]
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    restricted = np.zeros(aoi_mask.shape, bool)
    for box in s24.RESTRICTED_BOXES:                     # extended mask (Step 24), the same for every year
        restricted |= (px >= box[0]) & (px <= box[1]) & (py >= box[2]) & (py <= box[3])
    restricted &= aoi_mask
    u03, u14, u25 = ((m == 1) & aoi_mask for m in (m03, m14, m25))
    km2 = lambda m: m.sum() * PIXEL_AREA / 1e6  # noqa: E731
    zones = [("AOI", aoi_mask)] + [(z, aoi_mask & (py >= lo) & (py < hi)) for z, lo, hi in s4.ZONES]
    area_rows = []
    for scope, keep in (("total", aoi_mask), ("civilian", aoi_mask & ~restricted)):
        for zname, zm in zones:
            m = zm & keep
            a03, a14, a25 = km2(u03 & m), km2(u14 & m), km2(u25 & m)
            area_rows.append([scope, zname, round(a03, 4), round(a14, 4), round(a25, 4), round(a25 - a14, 4),
                              round(100 * (a25 - a14) / a14, 1) if a14 else "", round(km2(u14 & u25 & m), 4),
                              round(km2(~u14 & u25 & m), 4), round(km2(u14 & ~u25 & m), 4), round(a25 - a03, 4)])
    area_rows.append(["total", "AOI (pixelArea cross-check)", *(round(float(parea[u].sum()) / 1e6, 4) for u in (u03, u14, u25)),
                      "", "", "", "", "", ""])
    hdr = ["scope", "zone", "urban_2003_km2", "urban_2014_km2", "urban_2025_km2", "change_2014_2025_km2",
           "change_2014_2025_pct", "persistent_2014_2025_km2", "new_2025_km2", "lost_2014_2025_km2", "change_2003_2025_km2"]
    print(f"  {'scope':<9}{'zone':<28}{'2003':>8}{'2014':>8}{'2025':>8}{'14->25':>8}{'%':>7}{'persist':>8}{'new':>8}"
          f"{'lost':>8}{'03->25':>8}")
    for r in area_rows:
        print(f"  {r[0]:<9}{r[1]:<28}" + "".join(f"{str(v):>8}" for v in r[2:]))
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
    rvm = m25[rv_r, rv_c] == 1
    review_hit = {lab: f"{int((rvm & (log['review'] == lab).to_numpy()).sum())}/{int((log['review'] == lab).sum())}"
                  for lab in ("U", "N", "X")}
    print(f"  sanity (not accuracy): urban > 300 m from GHSL {s19.E0}/{s19.E1} built {km2(u25 & far):.3f} km2 (includes "
          f"real post-2020 growth) | garden candidates mapped urban {int((m25[gard['row'], gard['col']] == 1).sum())}/"
          f"{len(gard)} | review points mapped urban: " + ", ".join(f"{k} {v}" for k, v in review_hit.items()))
    card = [["model", "2025, A3b pipeline (CLAUDE.md consistency rule)"], ["features", ", ".join(F11)],
            ["classifier", f"smileRandomForest {s6.RF_PARAMS}"],
            ["review labels U / N / X", " / ".join(str(int((log["review"] == k).sum())) for k in ("U", "N", "X"))],
            ["Step 29d samples removed by the review", n_removed], ["grey-plain points dropped (< 90 m)", n_dropped],
            ["reviewed samples urban / non-urban", f"{nu} / {nn}"],
            ["balanced training samples urban / non-urban", f"{int((bal['class'] == 1).sum())} / {int((bal['class'] == 0).sum())}"]]
    card += [[f"CV {k} mean +/- SD (reviewed samples, n = {len(reviewed)})", f"{mean[k]:.4f} +/- {sd[k]:.4f}"]
             for k in s6.METRICS]
    card += [[f"commission {st} (%)", round(100 * v[1] / v[0], 1)] for st, v in commission.items()]
    card += [[f"urban recall {z}", f"{v[1]}/{v[0]}"] for z, v in recall.items()]
    card += [["urban 2025 (km2)", round(km2(u25), 4)],
             [f"urban > 300 m from GHSL {s19.E0}/{s19.E1} built (km2; sanity, includes post-2020 growth)", round(km2(u25 & far), 4)],
             ["garden candidates mapped urban", f"{int((m25[gard['row'], gard['col']] == 1).sum())}/{len(gard)}"],
             ["review points mapped urban (U / N / X)", ", ".join(f"{k} {v}" for k, v in review_hit.items())],
             ["status", "provisional; frozen only after the author's approval"]]
    write_bytes_guarded(CARD_CSV, csv_bytes(["item", "value"], card), args.overwrite)

    with rasterio.open(FEAT_TIF) as src:
        f3 = src.read([3, 2, 1]).astype("float64")
    rgb = np.dstack([np.clip((band - np.percentile(band[aoi_mask], 2)) /
                             (np.percentile(band[aoi_mask], 98) - np.percentile(band[aoi_mask], 2)), 0, 1) for band in f3]
                    + [aoi_mask.astype(float)])
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    nr, nc = np.nonzero(aoi_mask & (py >= 2962000.0))
    zooms = (("Whole AOI", extent), ("City and the plains", (587.6, 595.3, 2955.6, 2962.4)),
             ("South", (591.4, 594.4, 2952.0, 2957.0)),
             ("North-resorts zone", ((b["xmin"] + nc.min() * PIXEL) / 1e3 - 0.2, (b["xmin"] + (nc.max() + 1) * PIXEL) / 1e3 + 0.2,
                                     2962.0, (b["ymax"] - nr.min() * PIXEL) / 1e3 + 0.1)))
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    layers = {"30_map_2025.png": ([(u25, URBAN_C, 0.65, f"urban 2025 ({km2(u25):.2f} km2)")],
                                  "Safaga 2025 - urban map (PROVISIONAL, A3b pipeline). Background: 2025 Landsat composite"),
              "30_change_2014_2025.png": ([(u14 & u25, URBAN_C, 0.6, f"urban in 2014 and 2025 ({km2(u14 & u25):.2f} km2)"),
                                           (~u14 & u25, NEW_C, 0.9, f"new urban 2014-2025 ({km2(~u14 & u25):.2f} km2)"),
                                           (u14 & ~u25, INK, 0.85, f"urban 2014 only ({km2(u14 & ~u25):.2f} km2)")],
                                          "Safaga 2014 -> 2025 urban change (2025 map PROVISIONAL). Background: 2025 Landsat composite")}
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
    print("\nSTEP 30 COMPLETE (2025 map provisional; awaiting the author's visual review; no validation yet).")


if __name__ == "__main__":
    main()
