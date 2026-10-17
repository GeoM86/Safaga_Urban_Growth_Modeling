"""
Step 14 - Class-balance test (A3 vs A3b) and the candidate map A3b (provisional, not approved: the
author's decision (b) in CLAUDE.md led to the A3c test of Step 15, which decides the final 2003 map).

Safaga Urban Growth Modeling (MSc thesis).

Rule (CLAUDE.md, fixed before A3b was run): A3b = the A3 samples (Step 13) with the non-urban class
randomly subsampled (seed 42) to the number of urban samples, stratified by non-urban stratum
(proportional, largest-remainder rounding, at least 1 sample per stratum); folds unchanged. A3 and A3b
are evaluated on the same A3 samples (fold k predicted by the model trained on its own samples outside
fold k). A3b is the final model unless its mean urban F1 is lower than A3's by more than 0.03;
otherwise A3. The chosen model (11 features, smileRandomForest 700 trees, minLeafPopulation 2,
bagFraction 0.7, seed 42) is trained on all of its samples and classifies the 2003 composite.

Outputs:
  2003/Safaga_Urban_2003_A3b_provisional.tif uint8, 1 = urban, 0 = non-urban, 255 = NoData outside the AOI
  Tables/14_balance_test_2003.csv            A3 vs A3b and the decision
  Tables/14_cv_balance_2003.csv              per-fold metrics on the same samples
  Tables/14_samples_A3b_2003.csv, 2003/samples_2003_A3b.gpkg   training samples of the chosen model
  Tables/14_urban_area_2003_A3b.csv          urban area (pixel count x 900 m2; pixelArea cross-check)
  Tables/14_model_A3b_2003.csv               model card
  2003/quicklooks/14_A3b_2003.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/14_final_2003.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import sys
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

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "Model" / "grid_config.json"
FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
AOI_GPKG = ROOT / "AOI" / "Safaga_AOI_dissolved_32636.gpkg"
A3_GPKG = ROOT / "2003" / "samples_2003_A3.gpkg"
CV13_CSV = ROOT / "Tables" / "13_cv_2003.csv"
SCENES_CSV = ROOT / "Tables" / "03_composite2003_scenes.csv"
THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
FINAL_TIF = ROOT / "2003" / "Safaga_Urban_2003_A3b_provisional.tif"   # candidate, not approved
TEST_CSV = ROOT / "Tables" / "14_balance_test_2003.csv"
CV_CSV = ROOT / "Tables" / "14_cv_balance_2003.csv"
SAMPLES_CSV = ROOT / "Tables" / "14_samples_A3b_2003.csv"
SAMPLES_GPKG = ROOT / "2003" / "samples_2003_A3b.gpkg"
AREA_CSV = ROOT / "Tables" / "14_urban_area_2003_A3b.csv"
CARD_CSV = ROOT / "Tables" / "14_model_A3b_2003.csv"
QL_PNG = ROOT / "2003" / "quicklooks" / "14_A3b_2003.png"
STATUS = "PROVISIONAL - final candidate A3b (Step 14), pending the author's approval"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"

PIXEL, PIXEL_AREA = 30, 900.0
URBAN_NODATA = 255
SEED = 42
MAX_F1_DROP = 0.03          # pre-registered rule
FA_DIST_M = 300
COLUMNS = ["sample_id", "x", "y", "row", "col", "in_aoi", "class", "stratum", "zone", "block", "fold",
           "point_id", "label"]

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
URBAN_C = "#2a78d6"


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
step13 = load("step13", ROOT / "scripts" / "13_apply_review_2003.py")
F11 = step6.FEATURE_SETS["noElevation"]
rel, csv_bytes, write_bytes_guarded = step3.rel, step3.csv_bytes, step3.write_bytes_guarded


def balanced_subset(a3):
    """Non-urban subsampled to the urban count: proportional by stratum, largest remainder, >= 1 each."""
    urban, non = a3[a3["class"] == 1], a3[a3["class"] == 0]
    n_target = len(urban)
    counts = non["stratum"].value_counts().sort_index()
    quota = counts * n_target / len(non)
    alloc = np.floor(quota).astype(int)
    order = (quota - alloc).sort_values(ascending=False, kind="stable").index
    for st in order[:n_target - int(alloc.sum())]:
        alloc[st] += 1
    for st in alloc.index[alloc == 0]:
        alloc[st] = 1
        alloc[alloc.idxmax()] -= 1
    rng = np.random.default_rng(SEED)
    keep = []
    for st in alloc.index:
        ids = np.sort(non.loc[non["stratum"] == st, "sample_id"].to_numpy())
        keep.extend(rng.choice(ids, size=int(alloc[st]), replace=False).tolist())
    sub = pd.concat([urban, non[non["sample_id"].isin(keep)]]).sort_values("sample_id", ignore_index=True)
    return sub, counts, alloc


def main():
    parser = argparse.ArgumentParser(description="Step 14: balance test and final 2003 map.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    aoi = gpd.read_file(AOI_GPKG).geometry.iloc[0]
    with rasterio.open(FEAT_TIF) as src:
        feat = src.read()
        aoi_mask = feat[0] != src.nodata
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        stop(f"Earth Engine initialization failed: {exc}")
    with contextlib.redirect_stdout(io.StringIO()):
        mask_ee, region_ee = step3.aoi_pixels(aoi, grid)
    if not np.array_equal(mask_ee, aoi_mask):
        stop("AOI pixel mask differs from Safaga_feat2003.tif.")

    # ------------------------------------------------------------------ 1. A3b
    print("[1/5] A3b: non-urban subsampled to the urban count (stratified, seed 42)")
    a3 = gpd.read_file(A3_GPKG)
    a3b, counts, alloc = balanced_subset(a3)
    print(f"  A3  {len(a3)}: urban {int((a3['class'] == 1).sum())} / non-urban {int((a3['class'] == 0).sum())}")
    print(f"  A3b {len(a3b)}: urban {int((a3b['class'] == 1).sum())} / non-urban {int((a3b['class'] == 0).sum())}")
    print("  non-urban per stratum (A3 -> A3b): " + " | ".join(f"{st} {counts[st]} -> {alloc[st]}" for st in counts.index))
    samples = {"A3": a3, "A3b": a3b}

    # ------------------------------------------------------------------ 2. CV on the same samples
    print("\n[2/5] Spatial 5-fold CV, both models evaluated on the A3 samples")
    res = {}
    for m, df in samples.items():
        pred = step13.fold_predictions(step13.to_fc(df, F11), a3)
        per, mean, sd, pooled = step6.evaluate(a3, pred)
        commission, recall = step6.diagnose(a3, pred)
        res[m] = {"per": per, "mean": mean, "sd": sd, "pooled": pooled, "commission": commission, "recall": recall}
    cv13 = [r for r in csv.DictReader(open(CV13_CSV, encoding="utf-8")) if r["model"] == "A3"]
    same13 = all(int(r[k]) == res["A3"]["per"][int(r["fold"])][k] for r in cv13 for k in ("TP", "FP", "FN", "TN"))
    print(f"  {'PASS' if same13 else 'FAIL'}  A3 reproduces the Step 13 per-fold confusion counts")
    print(f"  {'metric':<10}{'A3':>22}{'A3b':>22}")
    for k in step6.METRICS:
        print(f"  {k:<10}" + "".join(f"{res[m]['mean'][k]:>14.3f} +/- {res[m]['sd'][k]:.3f}" for m in samples))
    drop = res["A3"]["mean"]["F1"] - res["A3b"]["mean"]["F1"]
    final = "A3b" if drop <= MAX_F1_DROP else "A3"
    rule = (f"mean urban F1 A3 - A3b = {drop:+.4f} ({'<=' if drop <= MAX_F1_DROP else '>'} {MAX_F1_DROP}) "
            f"-> final model {final}")
    print(f"\n  DECISION RULE (pre-registered): {rule}")

    # ------------------------------------------------------------------ 3. final map
    print(f"\n[3/5] Chosen model {final} trained on all its samples; candidate map {rel(FINAL_TIF)}")
    fs = samples[final]
    groups = {}
    with open(SCENES_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            groups.setdefault(r["date"], []).append((int(r["mosaic_priority"]), r["scene_id"]))
    dates = [(d, [s for _, s in sorted(v, reverse=True)]) for d, v in sorted(groups.items())]
    rect = ee.Geometry.Rectangle([b["xmin"] - 2 * PIXEL, b["ymin"] - 2 * PIXEL, b["xmax"] + 2 * PIXEL,
                                  b["ymax"] + 2 * PIXEL], grid["crs"], False)   # as for the experiment maps
    with contextlib.redirect_stdout(io.StringIO()):
        feat_img, _ = step3.build_stack(dates, rect)
    clf = step13.rf().train(features=step13.to_fc(fs, F11), classProperty="class", inputProperties=F11)
    urban = feat_img.select(F11).classify(clf).clip(region_ee)
    tags = {"STATUS": STATUS,
            "MODEL": f"{final}: smileRandomForest {step6.RF_PARAMS}; features: {', '.join(F11)}",
            "SAMPLES": f"{len(fs)} ({int((fs['class'] == 1).sum())} urban / {int((fs['class'] == 0).sum())} non-urban)",
            "COMPOSITE": "Landsat 5 TM C2 L2, 2003 median of per-date mosaics (Tables/03_composite2003_scenes.csv)",
            "VALUES": "1 = urban, 0 = non-urban, 255 = NoData outside the AOI",
            "CRS_GRID": "EPSG:32636, 30 m, Model/grid_config.json",
            "SCRIPT": "scripts/14_final_2003.py"}
    step3.write_raster_guarded(FINAL_TIF, step3.fetch_on_grid(urban.unmask(URBAN_NODATA, False).toUint8(), grid),
                               ["urban"], "uint8", URBAN_NODATA, grid, tags, args.overwrite)
    u_map = step3.check_export(FINAL_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
    vals = set(np.unique(u_map[aoi_mask]).tolist())
    print(f"    {'PASS' if vals <= {0, 1} else 'FAIL'}  values inside the AOI: {sorted(vals)}")
    if not vals <= {0, 1}:
        stop("The final map has values other than 0/1 inside the AOI.")

    # ------------------------------------------------------------------ 4. area and sanity references
    print("\n[4/5] Urban area (pixel count x 900 m2 = primary; ee.Image.pixelArea() = cross-check)")
    sums = ee.Image.pixelArea().addBands(ee.Image.pixelArea().updateMask(urban.eq(1)).rename("urban")) \
        .reduceRegion(reducer=ee.Reducer.sum().unweighted(), geometry=region_ee, crs=grid["crs"],
                      crsTransform=grid["crsTransform"], maxPixels=1e8).getInfo()
    u = (u_map == 1) & aoi_mask
    n_u, n_aoi = int(u.sum()), int(aoi_mask.sum())
    row_y = b["ymax"] - (np.arange(aoi_mask.shape[0]) + 0.5) * PIXEL
    area_rows = [["urban", n_u, n_u * PIXEL_AREA, round(n_u * PIXEL_AREA / 1e6, 4), round(sums["urban"], 1),
                  round(sums["urban"] / 1e6, 4), round(100 * n_u / n_aoi, 3)],
                 ["AOI", n_aoi, n_aoi * PIXEL_AREA, round(n_aoi * PIXEL_AREA / 1e6, 4), round(sums["area"], 1),
                  round(sums["area"] / 1e6, 4), 100.0]]
    for z, lo, hi in step4.ZONES:
        zm = np.broadcast_to(((row_y >= lo) & (row_y < hi))[:, None], aoi_mask.shape)
        nz, nza = int((u & zm).sum()), int((aoi_mask & zm).sum())
        area_rows.append([f"urban {z}", nz, nz * PIXEL_AREA, round(nz * PIXEL_AREA / 1e6, 4), "", "",
                          round(100 * nz / nza, 3)])
    for r in area_rows:
        print(f"  {r[0]:<20}{r[1]:>9,} px {r[3]:>9.4f} km2" + (f" | pixelArea {r[5]:.4f} km2 "
              f"({100 * (r[4] - r[2]) / r[2]:+.2f}%)" if r[4] != "" else "") + f" | {r[6]}% of {'AOI' if r[0] in ('urban', 'AOI') else 'zone'}")
    write_bytes_guarded(AREA_CSV, csv_bytes(["item", "pixels", "count_x900_m2", "count_x900_km2", "pixelArea_m2",
                                             "pixelArea_km2", "pct_of_AOI_or_zone"], area_rows), args.overwrite)
    with contextlib.redirect_stdout(io.StringIO()):
        built, window, moll = step4.fetch_ghsl(aoi)
    polys, _ = step4.cell_polygons(window, moll)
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
    t_ghsl = next(float(r["value"]) for r in csv.DictReader(open(THRESH_CSV, encoding="utf-8"))
                  if r["parameter"] == "T_ghsl")
    idx = shapely.STRtree(polys[np.minimum(f[step4.EPOCHS[0]], f[step4.EPOCHS[1]]) >= t_ghsl]).query(
        shapely.points(x, y), predicate="within")[0]
    core = np.zeros(aoi_mask.shape, bool)
    core[rows[idx], cols[idx]] = True
    fa_km2 = (u & far).sum() * PIXEL_AREA / 1e6
    core_pct = 100 * (u & core).sum() / core.sum()
    print(f"  sanity references (not accuracy): candidate false alarms {fa_km2:.3f} km2 | GHSL persistent cells "
          f"mapped urban {core_pct:.1f}%")

    # ------------------------------------------------------------------ 5. tables and quicklook
    print("\n[5/5] Tables and quicklook")
    out = [["samples urban / non-urban"] + [f"{int((samples[m]['class'] == 1).sum())} / "
                                            f"{int((samples[m]['class'] == 0).sum())}" for m in samples],
           ["evaluation set (same for both)", f"A3 samples, n = {len(a3)}", ""]]
    for k in step6.METRICS:
        out.append([f"{k} mean"] + [round(res[m]["mean"][k], 4) for m in samples])
        out.append([f"{k} SD"] + [round(res[m]["sd"][k], 4) for m in samples])
    for k in step6.COUNTS[2:] + step6.METRICS:
        vals_ = [res[m]["pooled"][k] for m in samples]
        out.append([f"pooled {k}"] + [v if isinstance(v, int) else round(v, 4) for v in vals_])
    for st in res["A3"]["commission"]:
        out.append([f"commission {st} (% predicted urban)"] + [
            f"{100 * res[m]['commission'][st][1] / res[m]['commission'][st][0]:.1f} "
            f"({res[m]['commission'][st][1]}/{res[m]['commission'][st][0]})" for m in samples])
    for z in step6.ZONES:
        out.append([f"urban recall {z}"] + [
            f"{res[m]['recall'][z][1] / res[m]['recall'][z][0]:.3f} ({res[m]['recall'][z][1]}/{res[m]['recall'][z][0]})"
            for m in samples])
    out += [["A3 reproduces Step 13", "PASS" if same13 else "FAIL", "-"], ["decision rule", rule, ""],
            ["final model", final, ""]]
    for r in out:
        print(f"    {r[0]:<44}" + "".join(f"{str(v):>20}" for v in r[1:]))
    write_bytes_guarded(TEST_CSV, csv_bytes(["metric", "A3", "A3b"], out), args.overwrite)
    write_bytes_guarded(CV_CSV, csv_bytes(["model", "fold"] + step6.COUNTS + step6.METRICS,
                                          [[m, k] + [p[c] for c in step6.COUNTS] + [round(p[c], 4) for c in step6.METRICS]
                                           for m in samples for k, p in res[m]["per"].items()]), args.overwrite)
    names = [n for n in a3.columns if n in step6.FEATURES]
    cols_out = COLUMNS + names
    fs_out = fs[cols_out].copy()
    fs_out["point_id"] = fs_out["point_id"].astype("Int64")
    write_bytes_guarded(SAMPLES_CSV, csv_bytes(cols_out, fs_out.astype(object).where(fs_out.notna(), "")
                                               .itertuples(index=False)), args.overwrite)
    if SAMPLES_GPKG.exists():
        old = gpd.read_file(SAMPLES_GPKG)
        same = len(old) == len(fs) and all(np.array_equal(old[c].to_numpy(), fs[c].to_numpy())
                                           for c in COLUMNS[:11] + names)
        if same:
            print(f"  unchanged (identical samples exist): {rel(SAMPLES_GPKG)}")
        elif not args.overwrite:
            stop(f"{rel(SAMPLES_GPKG)} exists and differs; NOT overwritten (use --overwrite).")
        else:
            SAMPLES_GPKG.unlink()
    if not SAMPLES_GPKG.exists():
        fs[cols_out + ["geometry"]].to_file(SAMPLES_GPKG, layer="samples_2003_A3b", driver="GPKG")
        print(f"  saved: {rel(SAMPLES_GPKG)} ({len(fs)} samples)")
    card = [["model", final], ["features", ", ".join(F11)], ["classifier", f"smileRandomForest {step6.RF_PARAMS}"],
            ["training samples urban / non-urban", f"{int((fs['class'] == 1).sum())} / {int((fs['class'] == 0).sum())}"]]
    card += [[f"samples {st}", int(n)] for st, n in fs.groupby("stratum").size().items()]
    card += [[f"CV {k} mean +/- SD (A3 reviewed samples, n = {len(a3)})",
              f"{res[final]['mean'][k]:.4f} +/- {res[final]['sd'][k]:.4f}"] for k in step6.METRICS]
    card += [["urban area (pixel count x 900 m2, km2)", round(n_u * PIXEL_AREA / 1e6, 4)],
             ["urban area (pixelArea cross-check, km2)", round(sums["urban"] / 1e6, 4)],
             ["urban % of AOI", round(100 * n_u / n_aoi, 3)],
             [f"candidate false alarms > {FA_DIST_M} m from GHSL built (km2; sanity)", round(fa_km2, 4)],
             ["GHSL persistent built cells mapped urban (%; sanity)", round(core_pct, 2)],
             ["status", "candidate, not approved (CLAUDE.md: decision (b) -> A3c test, Step 15)"]]
    write_bytes_guarded(CARD_CSV, csv_bytes(["item", "value"], card), args.overwrite)

    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    rgb = []
    for i in (2, 1, 0):
        lo, hi = np.percentile(feat[i][aoi_mask], (2, 98))
        rgb.append(np.clip((feat[i] - lo) / (hi - lo), 0, 1))
    rgba = np.dstack(rgb + [aoi_mask.astype(float)])
    ov = np.zeros(aoi_mask.shape + (4,))
    ov[u] = matplotlib.colors.to_rgba(URBAN_C, 0.65)
    north = aoi_mask & np.broadcast_to((row_y >= 2962000.0)[:, None], aoi_mask.shape)
    nr, nc = np.nonzero(north)
    zooms = (("Whole AOI", extent),
             ("City and the gravel / grey plains", (587.6, 595.3, 2955.6, 2962.4)),
             ("South: east strip, Safaga El-Balad", (591.4, 594.4, 2954.4, 2959.0)),
             ("North-resorts zone", ((b["xmin"] + nc.min() * PIXEL) / 1e3 - 0.2, (b["xmin"] + (nc.max() + 1) * PIXEL) / 1e3 + 0.2,
                                     2962.0, (b["ymax"] - nr.min() * PIXEL) / 1e3 + 0.1)))
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(1, 4, figsize=(19, 8.2), dpi=140, facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [0.62, 1, 0.9, 1]})
    for ax, (zname, (zx0, zx1, zy0, zy1)) in zip(axes, zooms):
        ax.imshow(rgba, extent=extent, interpolation="nearest")
        ax.imshow(ov, extent=extent, interpolation="nearest")
        ex, ey = aoi.exterior.xy
        ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=INK, lw=0.6)
        ax.set_xlim(zx0, zx1)
        ax.set_ylim(zy0, zy1)
        ax.set_title(zname, loc="left", color=INK, fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7, colors=MUTED)
    fig.legend(handles=[Patch(color=URBAN_C, alpha=0.65, label=f"urban 2003 ({n_u * PIXEL_AREA / 1e6:.2f} km2, "
                                                                 f"{100 * n_u / n_aoi:.1f}% of the AOI)")],
               loc="lower left", bbox_to_anchor=(0.01, -0.02), frameon=False, labelcolor=INK2)
    fig.suptitle(f"Safaga 2003 - candidate urban map (model {final}; PROVISIONAL, not approved). "
                 "Background: 2003 Landsat composite, true colour", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print(f"\nSTEP 14 COMPLETE: candidate model {final}; {rel(FINAL_TIF)} written and checked (not approved).")


if __name__ == "__main__":
    main()
