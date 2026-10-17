"""
Step 15 - A3c (random oversampling of the urban samples) and the sensitivity analysis A / A2 / A3 /
A3b / A3c (2003). Nothing is finalised here: the final 2003 map follows the rule below after the
author's visual review.

Safaga Urban Growth Modeling (MSc thesis).

Rule (CLAUDE.md; fixed and committed in 29a4ced before this script was run):
  A3c = the A3 samples (Step 13) balanced by random oversampling of the urban samples (random draws
  with replacement until urban = non-urban, seed 42; duplicates keep their fold), keeping ALL non-urban
  samples. Adopt A3c if (1) its mean urban F1 on the same A3 samples is not lower than A3b's by more
  than 0.03, AND (2) it passes the author's visual review; otherwise keep A3b and record the grey-plain
  commission as a known limitation. Gardens: if A3c maps more than 5 of the 21 Step 4 garden candidates
  as urban, apply Option A (garden polygons).
Evaluation: every model on the same 437 A3 samples with the reviewed labels; fold k is predicted by the
  model trained on its own samples outside fold k. A, A2, A3 and A3b must reproduce Steps 13 and 14.
Map diagnostics (sanity references, not accuracy): urban area, candidate false alarms (> 300 m from any
  GHSL 2000/2005 built cell), urban in the grey-plain window and in the east strip, garden candidates
  mapped urban, GHSL persistent built cells mapped urban, and the author's review points mapped urban.

Outputs:
  Tables/15_samples_A3c_2003.csv              A3c training table (column copy: 0 original, 1 duplicate)
  Tables/15_sensitivity_2003.csv              A, A2, A3, A3b, A3c (appendix table)
  Tables/15_cv_sensitivity_2003.csv           per-fold metrics on the same samples
  2003/Safaga_Urban_2003_A3c_provisional.tif
  2003/quicklooks/15_visual_review_2003.png   A3b vs A3c for the author's visual review

Run:  C:/Users/DELL/anaconda3/python.exe scripts/15_oversampling_2003.py [--overwrite]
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "Model" / "grid_config.json"
FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
AOI_GPKG = ROOT / "AOI" / "Safaga_AOI_dissolved_32636.gpkg"
GPKG = {"base": ROOT / "2003" / "samples_2003.gpkg", "gravel": ROOT / "2003" / "samples_2003_gravel.gpkg",
        "grey11": ROOT / "2003" / "samples_2003_greyplain.gpkg", "A3": ROOT / "2003" / "samples_2003_A3.gpkg",
        "A3b": ROOT / "2003" / "samples_2003_A3b.gpkg"}
CANDIDATES = ROOT / "2003" / "candidates_2003.gpkg"
REVIEW_CSV = ROOT / "Tables" / "13_review_changes_2003.csv"
CV13_CSV = ROOT / "Tables" / "13_cv_2003.csv"
CV14_CSV = ROOT / "Tables" / "14_cv_balance_2003.csv"
SCENES_CSV = ROOT / "Tables" / "03_composite2003_scenes.csv"
THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
MAP_TIF = {"A": ROOT / "2003" / "Safaga_Urban_2003_expA_provisional.tif",
           "A2": ROOT / "2003" / "Safaga_Urban_2003_expA2_provisional.tif",
           "A3": ROOT / "2003" / "Safaga_Urban_2003_expA3_provisional.tif",
           "A3b": ROOT / "2003" / "Safaga_Urban_2003_A3b_provisional.tif",
           "A3c": ROOT / "2003" / "Safaga_Urban_2003_A3c_provisional.tif"}
A3C_CSV = ROOT / "Tables" / "15_samples_A3c_2003.csv"
SENS_CSV = ROOT / "Tables" / "15_sensitivity_2003.csv"
CV_CSV = ROOT / "Tables" / "15_cv_sensitivity_2003.csv"
QL_PNG = ROOT / "2003" / "quicklooks" / "15_visual_review_2003.png"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"

PIXEL, PIXEL_AREA = 30, 900.0
URBAN_NODATA = 255
SEED = 42
MAX_F1_DROP = 0.03          # rule (1)
GARDEN_MAX = 5              # garden rule
FA_DIST_M = 300
MODELS = ("A", "A2", "A3", "A3b", "A3c")
GREY_WINDOW = (590400.0, 593000.0, 2956000.0, 2959400.0)
STRIP = (592200.0, 593000.0, 2956000.0, 2959400.0)
STRIP_NORTH_Y = 2957500.0

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
URBAN_C, FA_C, ADDED_C = "#2a78d6", "#eb6834", "#f5c400"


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


def oversample(a3):
    """Random draws with replacement of urban samples until urban = non-urban (seed 42)."""
    urban = a3[a3["class"] == 1].sort_values("sample_id")
    n_extra = int((a3["class"] == 0).sum()) - len(urban)
    ids = np.random.default_rng(SEED).choice(urban["sample_id"].to_numpy(), size=n_extra, replace=True)
    extra = urban.set_index("sample_id").loc[ids].reset_index()
    return pd.concat([a3.assign(copy=0), extra.assign(copy=1)], ignore_index=True), ids


def main():
    parser = argparse.ArgumentParser(description="Step 15: A3c and the sensitivity analysis (2003).")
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

    # ------------------------------------------------------------------ 1. training sets
    print("[1/5] Training sets")
    g = {k: gpd.read_file(p) for k, p in GPKG.items()}
    a_df = pd.concat([g["base"], g["gravel"]], ignore_index=True)
    a3 = g["A3"]
    a3c, extra_ids = oversample(a3)
    samples = {"A": a_df, "A2": pd.concat([a_df, g["grey11"]], ignore_index=True), "A3": a3, "A3b": g["A3b"],
               "A3c": a3c}
    for m, df in samples.items():
        print(f"  {m:<4} {len(df):>4} rows: urban {int((df['class'] == 1).sum())} / non-urban {int((df['class'] == 0).sum())}")
    copies = pd.Series(extra_ids).value_counts().value_counts().sort_index()
    never = int((a3["class"] == 1).sum()) - len(set(extra_ids.tolist()))
    print(f"  A3c duplicates: {len(extra_ids)} draws; urban samples drawn 0 x: {never}, "
          + ", ".join(f"{k} x: {v}" for k, v in copies.items()) + " (each also kept once)")
    cols = ["sample_id", "copy", "x", "y", "class", "stratum", "zone", "block", "fold"] + F11
    write_bytes_guarded(A3C_CSV, csv_bytes(cols, a3c[cols].itertuples(index=False)), args.overwrite)

    # ------------------------------------------------------------------ 2. CV on the same samples
    print("\n[2/5] Spatial 5-fold CV: every model evaluated on the 437 A3 samples (reviewed labels)")
    res = {}
    for m in MODELS:
        pred = step13.fold_predictions(step13.to_fc(samples[m], F11), a3)
        per, mean, sd, pooled = step6.evaluate(a3, pred)
        commission, recall = step6.diagnose(a3, pred)
        res[m] = {"per": per, "mean": mean, "sd": sd, "pooled": pooled, "commission": commission, "recall": recall}
    ref = {**{(r["model"], int(r["fold"])): r for r in csv.DictReader(open(CV13_CSV, encoding="utf-8"))},
           **{(r["model"], int(r["fold"])): r for r in csv.DictReader(open(CV14_CSV, encoding="utf-8"))}}
    for m in ("A", "A2", "A3", "A3b"):
        same = all(int(ref[(m, k)][c]) == res[m]["per"][k][c] for k in range(1, 6) for c in ("TP", "FP", "FN", "TN"))
        print(f"  {'PASS' if same else 'FAIL'}  {m} reproduces its earlier per-fold confusion counts")
    print(f"  {'metric':<10}" + "".join(f"{m:>20}" for m in MODELS))
    for k in step6.METRICS:
        print(f"  {k:<10}" + "".join(f"{res[m]['mean'][k]:>12.3f} +/- {res[m]['sd'][k]:.3f}" for m in MODELS))
    drop = res["A3b"]["mean"]["F1"] - res["A3c"]["mean"]["F1"]
    cond1 = drop <= MAX_F1_DROP
    print(f"\n  RULE (1): mean urban F1 A3b - A3c = {drop:+.4f} ({'<=' if cond1 else '>'} {MAX_F1_DROP}) -> "
          f"{'satisfied' if cond1 else 'NOT satisfied'}")

    # ------------------------------------------------------------------ 3. map A3c
    print("\n[3/5] Map A3c (trained on all its rows) and automatic grid check")
    groups = {}
    with open(SCENES_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            groups.setdefault(r["date"], []).append((int(r["mosaic_priority"]), r["scene_id"]))
    dates = [(d, [s for _, s in sorted(v, reverse=True)]) for d, v in sorted(groups.items())]
    rect = ee.Geometry.Rectangle([b["xmin"] - 2 * PIXEL, b["ymin"] - 2 * PIXEL, b["xmax"] + 2 * PIXEL,
                                  b["ymax"] + 2 * PIXEL], grid["crs"], False)   # as for the other maps
    with contextlib.redirect_stdout(io.StringIO()):
        feat_img, _ = step3.build_stack(dates, rect)
    clf = step13.rf().train(features=step13.to_fc(a3c, F11), classProperty="class", inputProperties=F11)
    urban_img = feat_img.select(F11).classify(clf).clip(region_ee)
    tags = {"STATUS": "PROVISIONAL - candidate A3c (Step 15), pending the author's visual review",
            "MODEL": f"A3c: smileRandomForest {step6.RF_PARAMS}; features: {', '.join(F11)}",
            "SAMPLES": f"{len(a3)} unique ({int((a3['class'] == 1).sum())} urban oversampled to "
                       f"{int((a3c['class'] == 1).sum())} rows / {int((a3c['class'] == 0).sum())} non-urban)",
            "VALUES": "1 = urban, 0 = non-urban, 255 = NoData outside the AOI",
            "SCRIPT": "scripts/15_oversampling_2003.py"}
    step3.write_raster_guarded(MAP_TIF["A3c"], step3.fetch_on_grid(urban_img.unmask(URBAN_NODATA, False).toUint8(), grid),
                               ["urban"], "uint8", URBAN_NODATA, grid, tags, args.overwrite)
    maps = {}
    for m in MODELS:
        with contextlib.redirect_stdout(io.StringIO()) if m != "A3c" else contextlib.nullcontext():
            maps[m] = step3.check_export(MAP_TIF[m], ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
        if not set(np.unique(maps[m][aoi_mask]).tolist()) <= {0, 1}:
            stop(f"Map {m} has values other than 0/1 inside the AOI.")
    print("  maps A, A2, A3, A3b re-checked against the grid: PASS")

    # ------------------------------------------------------------------ 4. map diagnostics
    print("\n[4/5] Map diagnostics (sanity references and author's labels; not accuracy)")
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
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    box = lambda w: aoi_mask & (px >= w[0]) & (px <= w[1]) & (py >= w[2]) & (py <= w[3])  # noqa: E731
    gwin, strip = box(GREY_WINDOW), box(STRIP)
    strip_n = strip & (py >= STRIP_NORTH_Y)
    zone_mask = {z: aoi_mask & (py >= lo) & (py < hi) for z, lo, hi in step4.ZONES}
    cand = gpd.read_file(CANDIDATES)
    gard = cand[cand["stratum"] == "vegetation_garden"]
    review = pd.read_csv(REVIEW_CSV)
    rv_r = ((b["ymax"] - review["y"]) / PIXEL - 0.5).round().astype(int).to_numpy()
    rv_c = ((review["x"] - b["xmin"]) / PIXEL - 0.5).round().astype(int).to_numpy()
    n_aoi = int(aoi_mask.sum())
    km2 = lambda mk: mk.sum() * PIXEL_AREA / 1e6  # noqa: E731
    for m in MODELS:
        u = (maps[m] == 1) & aoi_mask
        rv = maps[m][rv_r, rv_c] == 1
        res[m].update({
            "u": u, "fa": u & far, "urban_km2": km2(u), "urban_pct": 100 * u.sum() / n_aoi,
            "zone_km2": {z: km2(u & zm) for z, zm in zone_mask.items()}, "fa_km2": km2(u & far),
            "grey_km2": km2(u & gwin), "strip_km2": km2(u & strip), "strip_n_km2": km2(u & strip_n),
            "garden": int((maps[m][gard["row"], gard["col"]] == 1).sum()), "core_pct": 100 * (u & core).sum() / core.sum(),
            "review": {lab: (int((review["review"] == lab).sum()), int((rv & (review["review"] == lab).to_numpy()).sum()))
                       for lab in ("U", "N", "X")}})
        print(f"  {m:<4} urban {res[m]['urban_km2']:6.2f} km2 | FA {res[m]['fa_km2']:.3f} | grey window "
              f"{res[m]['grey_km2']:.2f} | strip {res[m]['strip_km2']:.2f} (north {res[m]['strip_n_km2']:.2f}) | gardens "
              f"{res[m]['garden']}/{len(gard)} | review U {res[m]['review']['U'][1]}/{res[m]['review']['U'][0]}, "
              f"N {res[m]['review']['N'][1]}/{res[m]['review']['N'][0]}")
    garden_trig = res["A3c"]["garden"] > GARDEN_MAX
    print(f"\n  GARDEN RULE: A3c maps {res['A3c']['garden']} of {len(gard)} garden candidates as urban "
          f"({'>' if garden_trig else '<='} {GARDEN_MAX}) -> {'apply Option A' if garden_trig else 'Option A not needed'}")
    print("  RULE (2): visual review by the author - pending")

    # ------------------------------------------------------------------ 5. tables and quicklook
    print("\n[5/5] Sensitivity table and visual-review quicklook")
    out = [["training rows urban / non-urban"] + [f"{int((samples[m]['class'] == 1).sum())} / "
                                                  f"{int((samples[m]['class'] == 0).sum())}" for m in MODELS],
           ["evaluation set (same for all)", f"A3 samples, n = {len(a3)}", "", "", "", ""]]
    for k in step6.METRICS:
        out.append([f"{k} mean"] + [round(res[m]["mean"][k], 4) for m in MODELS])
        out.append([f"{k} SD"] + [round(res[m]["sd"][k], 4) for m in MODELS])
    for k in step6.COUNTS[2:] + step6.METRICS:
        vals = [res[m]["pooled"][k] for m in MODELS]
        out.append([f"pooled {k}"] + [v if isinstance(v, int) else round(v, 4) for v in vals])
    for st in res["A3"]["commission"]:
        out.append([f"commission {st} (% predicted urban)"] + [
            f"{100 * res[m]['commission'][st][1] / res[m]['commission'][st][0]:.1f}" for m in MODELS])
    for z in step6.ZONES:
        out.append([f"urban recall {z}"] + [f"{res[m]['recall'][z][1]}/{res[m]['recall'][z][0]}" for m in MODELS])
    out += [["urban area (km2)"] + [round(res[m]["urban_km2"], 3) for m in MODELS],
            ["urban % of AOI"] + [round(res[m]["urban_pct"], 2) for m in MODELS]]
    out += [[f"urban area {z} (km2)"] + [round(res[m]["zone_km2"][z], 3) for m in MODELS] for z, _, _ in step4.ZONES]
    out += [[f"candidate false-alarm area > {FA_DIST_M} m (km2)"] + [round(res[m]["fa_km2"], 3) for m in MODELS],
            ["urban in the grey-plain window (km2)"] + [round(res[m]["grey_km2"], 3) for m in MODELS],
            ["urban in the east strip (km2)"] + [round(res[m]["strip_km2"], 3) for m in MODELS],
            [f"urban in the east strip north of {STRIP_NORTH_Y / 1e3:.1f} km (km2)"]
            + [round(res[m]["strip_n_km2"], 3) for m in MODELS],
            [f"garden candidates mapped urban (of {len(gard)})"] + [res[m]["garden"] for m in MODELS],
            ["GHSL persistent built cells mapped urban (%)"] + [round(res[m]["core_pct"], 2) for m in MODELS]]
    out += [[f"review points labelled {lab} mapped urban"] + [f"{res[m]['review'][lab][1]}/{res[m]['review'][lab][0]}"
                                                            for m in MODELS] for lab in ("U", "N", "X")]
    out += [["rule (1) F1 A3b - A3c", f"{drop:+.4f}", "", "", "", "satisfied" if cond1 else "NOT satisfied"],
            ["garden rule (A3c)", "", "", "", "", "apply Option A" if garden_trig else "not needed"],
            ["rule (2) visual review", "", "", "", "", "pending (author)"]]
    for r in out:
        print(f"    {r[0]:<50}" + "".join(f"{str(v):>13}" for v in r[1:]))
    write_bytes_guarded(SENS_CSV, csv_bytes(["metric"] + list(MODELS), out), args.overwrite)
    write_bytes_guarded(CV_CSV, csv_bytes(["model", "fold"] + step6.COUNTS + step6.METRICS,
                                          [[m, k] + [p[c] for c in step6.COUNTS] + [round(p[c], 4) for c in step6.METRICS]
                                           for m in MODELS for k, p in res[m]["per"].items()]), args.overwrite)

    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    rgb = []
    for i in (2, 1, 0):
        lo, hi = np.percentile(feat[i][aoi_mask], (2, 98))
        rgb.append(np.clip((feat[i] - lo) / (hi - lo), 0, 1))
    rgba = np.dstack(rgb + [aoi_mask.astype(float)])
    north = zone_mask["North-resorts"]
    nr, nc = np.nonzero(north)
    zooms = (("City and the gravel / grey plains", (587.6, 595.3, 2955.6, 2962.4)),
             ("Grey plain and east strip (window dashed)", (590.0, 593.6, 2955.6, 2959.8)),
             ("South: Safaga El-Balad", (591.4, 594.4, 2952.0, 2957.0)),
             ("North-resorts zone", ((b["xmin"] + nc.min() * PIXEL) / 1e3 - 0.2,
                                     (b["xmin"] + (nc.max() + 1) * PIXEL) / 1e3 + 0.2,
                                     2962.0, (b["ymax"] - nr.min() * PIXEL) / 1e3 + 0.1)))
    lost, gained = res["A3b"]["u"] & ~res["A3c"]["u"], res["A3c"]["u"] & ~res["A3b"]["u"]
    rv_u = review[review["review"] == "U"]
    rv_n = review[review["review"] == "N"]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(4, 4, figsize=(18, 21), dpi=120, facecolor=SURFACE)
    titles = ["True colour 2003 + author's review labels",
              f"A3b: urban {res['A3b']['urban_km2']:.2f} km2",
              f"A3c: urban {res['A3c']['urban_km2']:.2f} km2",
              f"A3b -> A3c: -{km2(lost):.2f} / +{km2(gained):.2f} km2"]
    for (zname, (zx0, zx1, zy0, zy1)), row_axes in zip(zooms, axes):
        for k, ax in enumerate(row_axes):
            ax.imshow(rgba, extent=extent, interpolation="nearest")
            if k == 0:
                ax.scatter(rv_u["x"] / 1e3, rv_u["y"] / 1e3, s=16, color=URBAN_C, edgecolors="white", linewidths=0.4)
                ax.scatter(rv_n["x"] / 1e3, rv_n["y"] / 1e3, s=16, color="white", edgecolors=INK, linewidths=0.5)
            elif k in (1, 2):
                ov = np.zeros(aoi_mask.shape + (4,))
                ov[res[("A3b", "A3c")[k - 1]]["u"]] = matplotlib.colors.to_rgba(URBAN_C, 0.6)
                ax.imshow(ov, extent=extent, interpolation="nearest")
            else:
                ov = np.zeros(aoi_mask.shape + (4,))
                ov[res["A3b"]["u"] & res["A3c"]["u"]] = matplotlib.colors.to_rgba(URBAN_C, 0.45)
                ov[lost] = matplotlib.colors.to_rgba(INK, 0.85)
                ov[gained] = matplotlib.colors.to_rgba(ADDED_C, 0.95)
                ax.imshow(ov, extent=extent, interpolation="nearest")
            ax.add_patch(Rectangle((GREY_WINDOW[0] / 1e3, GREY_WINDOW[2] / 1e3), (GREY_WINDOW[1] - GREY_WINDOW[0]) / 1e3,
                                   (GREY_WINDOW[3] - GREY_WINDOW[2]) / 1e3, fill=False, edgecolor=INK, lw=0.8, ls="--"))
            ax.set_xlim(zx0, zx1)
            ax.set_ylim(zy0, zy1)
            ax.set_title(f"{zname}\n{titles[k]}" if k == 0 else titles[k], loc="left", color=INK, fontsize=8.5,
                         fontweight="bold")
            ax.tick_params(labelsize=7, colors=MUTED)
    handles = [Line2D([], [], ls="", marker="o", ms=5, color=URBAN_C, mec="white", mew=0.4, label="author's review: U"),
               Line2D([], [], ls="", marker="o", ms=5, color="white", mec=INK, mew=0.5, label="author's review: N"),
               Patch(color=URBAN_C, alpha=0.6, label="urban"),
               Patch(color=URBAN_C, alpha=0.45, label="A3b -> A3c: urban in both"),
               Patch(color=INK, alpha=0.85, label="A3b -> A3c: urban only in A3b"),
               Patch(color=ADDED_C, alpha=0.95, label="A3b -> A3c: urban only in A3c")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, -0.015), frameon=False, ncol=6, labelcolor=INK2)
    fig.suptitle("Safaga 2003 - visual review: A3b (undersampling) vs A3c (oversampling). PROVISIONAL; dashed = "
                 "grey-plain labelling window", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.01, 1, 0.98))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 15 COMPLETE (A3c provisional; rule (2) - the author's visual review - pending).")


if __name__ == "__main__":
    main()
