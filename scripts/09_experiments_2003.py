"""
Step 9 - Pre-registered experiments A and B for 2003, compared with the baseline. Nothing is finalised.

Safaga Urban Growth Modeling (MSc thesis).

  baseline  Step 5 samples (398), 11 features (Step 6 baseline model)
  A         baseline samples + Step 8 gravel-plain samples, 11 features
  B         A + texture: 3x3 (90 m) focal standard deviation of SR_B4, SR_B5, SR_B7 of the 2003
            composite, computed on the native (= master) grid
All three: the same spatial 5-fold CV (folds from Steps 5/8) and the same RF (CLAUDE.md). Maps: each
model trained on all of its samples classifies the AOI (hard majority vote; the baseline map is the
Step 7 provisional map). Per configuration: CV metrics (mean +/- SD), commission per non-urban stratum
(pooled out-of-fold predictions; for the baseline, the gravel-plain samples are predicted out of sample
by the baseline model), urban area, candidate false-alarm area (mapped urban > 300 m from any GHSL
2000/2005 built cell) and the GHSL reference areas.

Decision rule (pre-registered in CLAUDE.md before this script was run): choose B only if its candidate
false-alarm area is >= 30% smaller than A's and its mean urban F1 is not more than 0.03 lower;
otherwise choose A.

Outputs:
  Tables/09_experiments_2003.csv            baseline vs A vs B comparison and the decision
  Tables/09_cv_experiments_2003.csv         per-fold CV of the three configurations
  2003/Safaga_Urban_2003_expA_provisional.tif, 2003/Safaga_Urban_2003_expB_provisional.tif
  2003/quicklooks/09_experiments_zoom_2003.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/09_experiments_2003.py [--overwrite]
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
SAMPLES_GPKG = ROOT / "2003" / "samples_2003.gpkg"
GRAVEL_GPKG = ROOT / "2003" / "samples_2003_gravel.gpkg"
SCENES_CSV = ROOT / "Tables" / "03_composite2003_scenes.csv"
THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
PROVISIONAL_TIF = ROOT / "2003" / "Safaga_Urban_2003_provisional.tif"
MAP_TIF = {"A": ROOT / "2003" / "Safaga_Urban_2003_expA_provisional.tif",
           "B": ROOT / "2003" / "Safaga_Urban_2003_expB_provisional.tif"}
CMP_CSV = ROOT / "Tables" / "09_experiments_2003.csv"
CV_CSV = ROOT / "Tables" / "09_cv_experiments_2003.csv"
QL_PNG = ROOT / "2003" / "quicklooks" / "09_experiments_zoom_2003.png"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"

PIXEL, PIXEL_AREA = 30, 900.0
URBAN_NODATA = 255
TEX_SOURCE = ["SR_B4", "SR_B5", "SR_B7"]
TEXTURE = ["SD_B4", "SD_B5", "SD_B7"]
FA_DIST_M = 300
FA_REDUCTION_MIN = 0.30    # pre-registered rule
MAX_F1_DROP = 0.03         # pre-registered rule
ZOOM = (587.6, 595.3, 2955.6, 2962.4)   # city and the gravel plain (display only)
CONFIGS = ("baseline", "A", "B")

SURFACE, INK, INK2, MUTED, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
URBAN_C, FA_C = "#2a78d6", "#eb6834"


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
FEATURES = {"baseline": F11, "A": F11, "B": F11 + TEXTURE}
rel, csv_bytes, write_bytes_guarded = step3.rel, step3.csv_bytes, step3.write_bytes_guarded


def to_fc(df, features):
    return ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([float(r.x), float(r.y)], "EPSG:32636"),
                   {"sample_id": int(r.sample_id), "class": int(r["class"]), "fold": int(r.fold),
                    **{f: float(r[f]) for f in features}})
        for _, r in df.iterrows()])


def rf():
    return ee.Classifier.smileRandomForest(**step6.RF_PARAMS)


def main():
    parser = argparse.ArgumentParser(description="Step 9: experiments A and B for 2003.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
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

    # ------------------------------------------------------------------ 1. composite and texture
    print("[1/6] 2003 composite and texture (3x3 focal SD of SR_B4, SR_B5, SR_B7 on the native grid)")
    groups = {}
    with open(SCENES_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            groups.setdefault(r["date"], []).append((int(r["mosaic_priority"]), r["scene_id"]))
    dates = [(d, [s for _, s in sorted(v, reverse=True)]) for d, v in sorted(groups.items())]
    b = grid["bounds"]
    # Two extra pixels around the grid so that the 3x3 window of every grid pixel holds real data.
    rect = ee.Geometry.Rectangle([b["xmin"] - 2 * PIXEL, b["ymin"] - 2 * PIXEL, b["xmax"] + 2 * PIXEL,
                                  b["ymax"] + 2 * PIXEL], grid["crs"], False)
    with contextlib.redirect_stdout(io.StringIO()):
        feat_img, _ = step3.build_stack(dates, rect)
    tex_img = (feat_img.select(TEX_SOURCE)
               .reduceNeighborhood(reducer=ee.Reducer.stdDev(), kernel=ee.Kernel.square(1, "pixels"))
               .reproject(crs=grid["crs"], crsTransform=grid["crsTransform"])
               .rename(TEXTURE).toFloat())
    tex = step3.fetch_on_grid(tex_img, grid)
    if not np.isfinite(tex).all():
        stop("Texture has non-finite values on the grid.")
    print("  texture inside the AOI (median): " + " | ".join(
        f"{n} {np.median(tex[i][aoi_mask]):.4f}" for i, n in enumerate(TEXTURE)))

    # ------------------------------------------------------------------ 2. samples
    base = gpd.read_file(SAMPLES_GPKG)
    gravel = gpd.read_file(GRAVEL_GPKG)
    for df in (base, gravel):
        for i, n in enumerate(TEXTURE):
            df[n] = tex[i][df["row"].to_numpy(), df["col"].to_numpy()].astype("float64")
    both = pd.concat([base, gravel], ignore_index=True)
    samples = {"baseline": base, "A": both, "B": both}
    print(f"\n[2/6] Samples: baseline {len(base)} (urban {int((base['class'] == 1).sum())}); A and B "
          f"{len(both)} (+{len(gravel)} gravel plain; non-urban {int((both['class'] == 0).sum())})")

    # ------------------------------------------------------------------ 3. spatial CV
    print("\n[3/6] Same spatial 5-fold CV, same RF " + str(step6.RF_PARAMS))
    res = {}
    for c in CONFIGS:
        df, feats = samples[c], FEATURES[c]
        pred = step6.cross_validate(df, to_fc(df, feats), feats)
        per, mean, sd, pooled = step6.evaluate(df, pred)
        commission, recall = step6.diagnose(df, pred)
        res[c] = {"per": per, "mean": mean, "sd": sd, "pooled": pooled, "commission": commission,
                  "recall": recall}
    # baseline model applied to the gravel-plain samples it never saw (out of sample)
    out = (to_fc(gravel, F11).classify(rf().train(features=to_fc(base, F11), classProperty="class",
                                                  inputProperties=F11), "p")
           .aggregate_array("p").getInfo())
    res["baseline"]["commission"]["gravel_plain"] = (len(out), int(sum(out)))
    print(f"  {'metric':<10}" + "".join(f"{c:>22}" for c in CONFIGS))
    for m in step6.METRICS:
        print(f"  {m:<10}" + "".join(f"{res[c]['mean'][m]:>14.3f} +/- {res[c]['sd'][m]:.3f}" for c in CONFIGS))

    # ------------------------------------------------------------------ 4. maps
    print("\n[4/6] Maps (models trained on all samples) and automatic grid check")
    maps = {}
    with rasterio.open(PROVISIONAL_TIF) as src:
        maps["baseline"] = src.read(1)
    for c in ("A", "B"):
        image = feat_img.select(F11)
        if c == "B":
            image = image.addBands(tex_img)
        clf = rf().train(features=to_fc(samples[c], FEATURES[c]), classProperty="class",
                         inputProperties=FEATURES[c])
        urban = image.select(FEATURES[c]).classify(clf).clip(region_ee)
        tags = {"STATUS": f"PROVISIONAL - experiment {c}, not final",
                "MODEL": f"smileRandomForest {step6.RF_PARAMS}; features: {', '.join(FEATURES[c])}",
                "SAMPLES": f"{len(samples[c])} (baseline + gravel plain)",
                "VALUES": "1 = urban, 0 = non-urban, 255 = NoData outside the AOI",
                "SCRIPT": "scripts/09_experiments_2003.py"}
        step3.write_raster_guarded(MAP_TIF[c], step3.fetch_on_grid(
            urban.unmask(URBAN_NODATA, False).toUint8(), grid), ["urban"], "uint8", URBAN_NODATA, grid,
            tags, args.overwrite)
        maps[c] = step3.check_export(MAP_TIF[c], ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
        if not set(np.unique(maps[c][aoi_mask]).tolist()) <= {0, 1}:
            stop(f"Map {c} has values other than 0/1 inside the AOI.")

    # ------------------------------------------------------------------ 5. areas, false alarms
    print(f"\n[5/6] Urban area and candidate false alarms (> {FA_DIST_M} m from any GHSL 2000/2005 built cell)")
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
    x0, y1, ncol, nrow = window
    cx, cy = np.meshgrid(x0 + (np.arange(ncol) + 0.5) * step4.CELL, y1 - (np.arange(nrow) + 0.5) * step4.CELL)
    in_aoi_cells = shapely.contains_xy(aoi, *to_utm.transform(cx, cy))
    t_ghsl = next(float(r["value"]) for r in csv.DictReader(open(THRESH_CSV, encoding="utf-8"))
                  if r["parameter"] == "T_ghsl")
    ghsl = {}
    for e in step4.EPOCHS:
        fe = f[e][in_aoi_cells]
        ghsl[f"GHSL {e} building surface (km2)"] = fe.sum() * 1e4 / 1e6
        ghsl[f"GHSL {e} extent of cells with any building (km2)"] = (fe > 0).sum() * 1e4 / 1e6
    persistent = np.minimum(f[step4.EPOCHS[0]], f[step4.EPOCHS[1]])[in_aoi_cells]
    ghsl[f"GHSL extent of persistent cells >= {t_ghsl} (km2)"] = (persistent >= t_ghsl).sum() * 1e4 / 1e6
    n_aoi = int(aoi_mask.sum())
    for c in CONFIGS:
        u = (maps[c] == 1) & aoi_mask
        fa = u & far
        res[c].update({"urban_km2": u.sum() * PIXEL_AREA / 1e6, "urban_pct": 100 * u.sum() / n_aoi,
                       "fa_km2": fa.sum() * PIXEL_AREA / 1e6, "fa_pct": 100 * fa.sum() / max(u.sum(), 1),
                       "u": u, "fa": fa})
        print(f"  {c:<9} urban {res[c]['urban_km2']:7.3f} km2 ({res[c]['urban_pct']:4.1f}% of AOI) | "
              f"candidate false alarms {res[c]['fa_km2']:6.3f} km2 ({res[c]['fa_pct']:4.1f}% of urban)")

    # ------------------------------------------------------------------ 6. decision and outputs
    fa_red = (res["A"]["fa_km2"] - res["B"]["fa_km2"]) / res["A"]["fa_km2"] if res["A"]["fa_km2"] else 0.0
    f1_drop = res["A"]["mean"]["F1"] - res["B"]["mean"]["F1"]
    choose_b = fa_red >= FA_REDUCTION_MIN and f1_drop <= MAX_F1_DROP
    decision = "B (A + texture)" if choose_b else "A (simpler)"
    rule = (f"false-alarm reduction B vs A = {100 * fa_red:.1f}% ({'>=' if fa_red >= FA_REDUCTION_MIN else '<'} "
            f"{100 * FA_REDUCTION_MIN:.0f}%) and mean urban F1 drop A - B = {f1_drop:+.4f} "
            f"({'<=' if f1_drop <= MAX_F1_DROP else '>'} {MAX_F1_DROP})")
    print(f"\n  DECISION RULE (pre-registered): {rule} -> choose {decision}")

    rows_out = [["samples urban / non-urban"] + [
        f"{int((samples[c]['class'] == 1).sum())} / {int((samples[c]['class'] == 0).sum())}" for c in CONFIGS],
        ["features"] + [len(FEATURES[c]) for c in CONFIGS]]
    for m in step6.METRICS:
        rows_out.append([f"{m} mean"] + [round(res[c]["mean"][m], 4) for c in CONFIGS])
        rows_out.append([f"{m} SD"] + [round(res[c]["sd"][m], 4) for c in CONFIGS])
    strata = sorted(set().union(*(res[c]["commission"] for c in CONFIGS)))
    for st in strata:
        rows_out.append([f"commission {st} (% predicted urban)"] + [
            (f"{100 * res[c]['commission'][st][1] / res[c]['commission'][st][0]:.1f} "
             f"({res[c]['commission'][st][1]}/{res[c]['commission'][st][0]})"
             if st in res[c]["commission"] else "-") for c in CONFIGS])
    for z in step6.ZONES:
        rows_out.append([f"urban recall {z}"] + [
            f"{res[c]['recall'][z][1] / res[c]['recall'][z][0]:.3f}" for c in CONFIGS])
    rows_out += [["urban area (km2)"] + [round(res[c]["urban_km2"], 3) for c in CONFIGS],
                 ["urban % of AOI"] + [round(res[c]["urban_pct"], 2) for c in CONFIGS],
                 [f"candidate false-alarm area > {FA_DIST_M} m (km2)"] + [round(res[c]["fa_km2"], 3) for c in CONFIGS],
                 ["candidate false alarms % of urban"] + [round(res[c]["fa_pct"], 2) for c in CONFIGS]]
    rows_out += [[k] + [round(v, 3)] * 3 for k, v in ghsl.items()]
    rows_out += [["decision rule", rule, "", ""], ["decision", f"choose {decision}", "", ""]]
    print("\n  Comparison")
    for r in rows_out[:-2]:
        print(f"    {r[0]:<52}" + "".join(f"{str(v):>16}" for v in r[1:]))
    write_bytes_guarded(CMP_CSV, csv_bytes(["metric", "baseline", "A", "B"], rows_out), args.overwrite)
    cv_rows = []
    for c in CONFIGS:
        for k, p in res[c]["per"].items():
            cv_rows.append([c, k] + [p[col] for col in step6.COUNTS] + [round(p[m], 4) for m in step6.METRICS])
    write_bytes_guarded(CV_CSV, csv_bytes(["config", "fold"] + step6.COUNTS + step6.METRICS, cv_rows),
                        args.overwrite)

    print("\n[6/6] Zoomed quicklook: city and gravel plain")
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    rgb = []
    for i in (2, 1, 0):
        lo, hi = np.percentile(feat[i][aoi_mask], (2, 98))
        rgb.append(np.clip((feat[i] - lo) / (hi - lo), 0, 1))
    rgba = np.dstack(rgb + [aoi_mask.astype(float)])
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.6), dpi=140, facecolor=SURFACE)
    titles = ["True colour 2003 (+ gravel-plain samples)"] + [
        f"{c}: urban {res[c]['urban_km2']:.2f} km2, false alarms {res[c]['fa_km2']:.2f} km2" for c in CONFIGS]
    for k, ax in enumerate(axes):
        ax.imshow(rgba, extent=extent, interpolation="nearest")
        if k == 0:
            ax.scatter(gravel.geometry.x / 1e3, gravel.geometry.y / 1e3, s=14, color=FA_C,
                       edgecolors=INK, linewidths=0.4)
        else:
            c = CONFIGS[k - 1]
            ov = np.zeros(aoi_mask.shape + (4,))
            ov[res[c]["u"] & ~res[c]["fa"]] = matplotlib.colors.to_rgba(URBAN_C, 0.6)
            ov[res[c]["fa"]] = matplotlib.colors.to_rgba(FA_C, 0.9)
            ax.imshow(ov, extent=extent, interpolation="nearest")
        ax.set_xlim(ZOOM[:2])
        ax.set_ylim(ZOOM[2:])
        ax.set_title(titles[k], loc="left", color=INK, fontsize=8.5, fontweight="bold")
        ax.tick_params(labelsize=7, colors=MUTED)
    fig.legend(handles=[Patch(color=URBAN_C, alpha=0.6, label=f"urban within {FA_DIST_M} m of GHSL built"),
                        Patch(color=FA_C, alpha=0.9, label=f"urban > {FA_DIST_M} m from GHSL built "
                                                           "(candidate false alarm)")],
               loc="lower left", bbox_to_anchor=(0.01, -0.04), frameon=False, ncol=2, labelcolor=INK2)
    fig.suptitle(f"Safaga 2003 - experiments (PROVISIONAL). Pre-registered rule -> {decision}",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 9 COMPLETE (experiments; nothing finalised).")


if __name__ == "__main__":
    main()
