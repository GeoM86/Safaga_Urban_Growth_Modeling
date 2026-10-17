"""
Step 26 - RF growth-probability model 2003 -> 2014 (approved design, CLAUDE.md; drivers from the 2003 state).

Safaga Urban Growth Modeling (MSc thesis).

  Eligible pixels: non-urban 2003 in the civilian domain, not R14, excluding water (2003 MNDWI > T_w and SRTM
  elevation <= E_sea, Step 4 thresholds). Response: Growth_2003_2014 (1) vs no growth (0).
  Drivers: dist_urban_2003, dist_roads_2003, dist_coast, slope, dist_port.
  Samples: thinning >= 90 m within each class (random order, seed 42; non-overlapping 3x3 neighbourhoods),
  all thinned growth pixels + an equal random number of thinned no-growth pixels (seed 42).
  RF: 700 trees, min_samples_leaf 2, max_samples 0.7 (bootstrap), max_features sqrt, seed 42.
  Spatial 5-fold CV on 1-km blocks (StratifiedGroupKFold, seed 42): AUC (primary), F1 / precision / recall at
  0.5 (no tuning); permutation importance (AUC decrease) on each held-out fold (10 repeats, seed 42).
  The final RF (all samples) gives P_RF for every AOI pixel. Balanced sampling inflates P_RF; irrelevant
  because the CA allocates by rank.

Outputs:
  Model/Safaga_Eligible_2003_2014.tif (1 = eligible), Model/Safaga_PRF_2003_2014.tif (float32 probability)
  Tables/26_rf_samples_2003_2014.csv, Tables/26_rf_cv_2003_2014.csv, Tables/26_rf_importance_2003_2014.csv
  2003/quicklooks/26_prf_2003_2014.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/26_rf_growth_2003_2014.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s24 = load("growth2003_2014", ROOT / "scripts" / "24_roads_growth_2003_2014.py")
c3 = s24.c3
GROWTH_TIF = ROOT / "Model" / "Safaga_Growth_2003_2014.tif"
DOMAIN_TIF = ROOT / "Model" / "Safaga_CalibDomain_2003_2014.tif"
FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
DRIVERS = ["dist_urban_2003", "dist_roads_2003", "dist_coast", "slope", "dist_port"]
DRV_TIF = {d: ROOT / "Drivers" / f"drv2003_{d}.tif" for d in DRIVERS}
ELIG_TIF = ROOT / "Model" / "Safaga_Eligible_2003_2014.tif"
PRF_TIF = ROOT / "Model" / "Safaga_PRF_2003_2014.tif"
SAMPLES_CSV = ROOT / "Tables" / "26_rf_samples_2003_2014.csv"
CV_CSV = ROOT / "Tables" / "26_rf_cv_2003_2014.csv"
IMP_CSV = ROOT / "Tables" / "26_rf_importance_2003_2014.csv"
QL_PNG = ROOT / "2003" / "quicklooks" / "26_prf_2003_2014.png"
PIXEL, SEED, MIN_DIST_M, N_FOLDS = 30, 42, 90, 5
RF_PARAMS = {"n_estimators": 700, "min_samples_leaf": 2, "max_samples": 0.7, "bootstrap": True,
             "max_features": "sqrt", "random_state": SEED, "n_jobs": -1}
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"


def thin(rows, cols, shape, rng):
    """Random-order thinning: keep a pixel only if >= 90 m (non-overlapping 3x3) from every kept pixel."""
    r = int(math.ceil(MIN_DIST_M / PIXEL)) - 1
    blocked = np.zeros(shape, bool)
    kept = []
    for i in rng.permutation(rows.size):
        a, c = rows[i], cols[i]
        if not blocked[a, c]:
            kept.append(i)
            blocked[max(a - r, 0):a + r + 1, max(c - r, 0):c + r + 1] = True
    return np.sort(np.array(kept, dtype=int))


def main():
    parser = argparse.ArgumentParser(description="Step 26: RF growth probability 2003-2014.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    with rasterio.open(GROWTH_TIF) as src:
        g = src.read(1)
    aoi_mask = g != 255
    growth = g == 1
    with rasterio.open(DOMAIN_TIF) as src:
        domain = src.read(1) == 1
    with rasterio.open(FEAT_TIF) as src:
        feat, names = src.read(), list(src.descriptions)
    th = {r["parameter"]: float(r["value"]) for r in csv.DictReader(open(THRESH_CSV, encoding="utf-8"))
          if r["parameter"] in ("T_w", "E_sea")}
    water = aoi_mask & (feat[names.index("MNDWI")] > th["T_w"]) & (feat[names.index("Elevation")] <= th["E_sea"])
    eligible = domain & ~water
    X_all = np.stack([rasterio.open(DRV_TIF[d]).read(1).astype("float64") for d in DRIVERS], axis=-1)

    print(f"[1/5] Eligible pixels and samples (sklearn {sklearn.__version__})")
    print(f"  calibration domain {int(domain.sum()):,} px; water removed {int((domain & water).sum()):,}; eligible "
          f"{int(eligible.sum()):,} px | growth {int((eligible & growth).sum()):,} | no growth {int((eligible & ~growth).sum()):,}")
    rng = np.random.default_rng(SEED)
    gr, gc = np.nonzero(eligible & growth)
    nr, nc = np.nonzero(eligible & ~growth)
    kg = thin(gr, gc, aoi_mask.shape, rng)
    kn = thin(nr, nc, aoi_mask.shape, rng)
    kn_sel = np.sort(rng.choice(kn, size=kg.size, replace=False))
    rows = np.r_[gr[kg], nr[kn_sel]]
    cols = np.r_[gc[kg], nc[kn_sel]]
    y = np.r_[np.ones(kg.size, int), np.zeros(kn_sel.size, int)]
    X = X_all[rows, cols]
    xs, ys = b["xmin"] + (cols + 0.5) * PIXEL, b["ymax"] - (rows + 0.5) * PIXEL
    blocks = np.array([f"E{int(a // 1000)}_N{int(c // 1000)}" for a, c in zip(xs, ys)])
    fold = np.zeros(y.size, int)
    for k, (_, test) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
                                  .split(X, y, blocks), 1):
        fold[test] = k
    print(f"  thinned (>= {MIN_DIST_M} m): growth {gr.size:,} -> {kg.size:,} | no growth {nr.size:,} -> {kn.size:,} "
          f"-> {kn_sel.size:,} (balanced); {np.unique(blocks).size} blocks; per fold: "
          + " | ".join(f"{k}: {int((fold == k).sum())} ({int(((fold == k) & (y == 1)).sum())} growth)" for k in range(1, 6)))
    c3.write_bytes_guarded(SAMPLES_CSV, c3.csv_bytes(
        ["row", "col", "x", "y", "growth", "block", "fold"] + DRIVERS,
        [[int(a), int(c), float(xx), float(yy), int(cl), bl, int(f)] + [round(float(v), 4) for v in xv]
         for a, c, xx, yy, cl, bl, f, xv in zip(rows, cols, xs, ys, y, blocks, fold, X)]), args.overwrite)

    print("\n[2/5] Spatial 5-fold CV (1-km blocks)")
    cv_rows, imps = [], []
    for k in range(1, N_FOLDS + 1):
        tr, te = fold != k, fold == k
        rf = RandomForestClassifier(**RF_PARAMS).fit(X[tr], y[tr])
        p = rf.predict_proba(X[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        cv_rows.append([k, int(te.sum()), int(y[te].sum()), roc_auc_score(y[te], p), f1_score(y[te], pred),
                        precision_score(y[te], pred), recall_score(y[te], pred)])
        pi = permutation_importance(rf, X[te], y[te], scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
        imps.append(pi.importances_mean)
    cv = np.array([r[3:] for r in cv_rows])
    mean, sd = cv.mean(0), cv.std(0, ddof=1)
    for r in cv_rows:
        print(f"  fold {r[0]}: n {r[1]} (growth {r[2]}) | AUC {r[3]:.3f} | F1 {r[4]:.3f} | P {r[5]:.3f} | R {r[6]:.3f}")
    print(f"  mean +/- SD: AUC {mean[0]:.3f} +/- {sd[0]:.3f} | F1 {mean[1]:.3f} +/- {sd[1]:.3f} | "
          f"precision {mean[2]:.3f} +/- {sd[2]:.3f} | recall {mean[3]:.3f} +/- {sd[3]:.3f}")
    c3.write_bytes_guarded(CV_CSV, c3.csv_bytes(
        ["fold", "n", "n_growth", "AUC", "F1_at_0.5", "precision_at_0.5", "recall_at_0.5"],
        [[r[0], r[1], r[2]] + [round(v, 4) for v in r[3:]] for r in cv_rows]
        + [["mean", "", ""] + [round(v, 4) for v in mean], ["SD", "", ""] + [round(v, 4) for v in sd]]), args.overwrite)

    print("\n[3/5] Final RF (all samples) and driver importance")
    rf = RandomForestClassifier(**RF_PARAMS).fit(X, y)
    imp = np.array(imps)
    order = np.argsort(-imp.mean(0))
    print(f"  {'driver':<18}{'perm. AUC decrease':>20}{'impurity (final)':>18}")
    for i in order:
        print(f"  {DRIVERS[i]:<18}{imp[:, i].mean():>12.4f} +/- {imp[:, i].std(ddof=1):.4f}{rf.feature_importances_[i]:>18.4f}")
    c3.write_bytes_guarded(IMP_CSV, c3.csv_bytes(
        ["driver", "perm_auc_decrease_mean", "perm_auc_decrease_sd", "impurity_importance_final"],
        [[DRIVERS[i], round(float(imp[:, i].mean()), 4), round(float(imp[:, i].std(ddof=1)), 4),
          round(float(rf.feature_importances_[i]), 4)] for i in order]), args.overwrite)

    print("\n[4/5] Probability map P_RF (all AOI pixels) and eligible mask")
    prob = np.full(aoi_mask.shape, -9999.0, "float32")
    prob[aoi_mask] = rf.predict_proba(X_all[aoi_mask])[:, 1].astype("float32")
    tags = {"MODEL": f"sklearn RandomForestClassifier {RF_PARAMS}", "DRIVERS": ", ".join(DRIVERS),
            "NOTE": "balanced sampling inflates the probabilities; the CA allocates by rank",
            "SCRIPT": "scripts/26_rf_growth_2003_2014.py"}
    c3.write_raster_guarded(PRF_TIF, prob[None], ["P_RF"], "float32", -9999.0, grid, tags, args.overwrite)
    c3.write_raster_guarded(ELIG_TIF, np.where(aoi_mask, eligible.astype("uint8"), 255)[None], ["eligible"], "uint8",
                            255, grid, {"DEFINITION": "civilian AND NOT U03 AND NOT R14 AND NOT water",
                                        "SCRIPT": "scripts/26_rf_growth_2003_2014.py"}, args.overwrite)
    for path, nm, dt, nd in ((PRF_TIF, "P_RF", "float32", -9999.0), (ELIG_TIF, "eligible", "uint8", 255)):
        with contextlib.redirect_stdout(io.StringIO()):
            c3.check_export(path, [nm], dt, nd, grid, aoi_mask)
        print(f"    PASS  grid check: {c3.rel(path)}")
    print(f"  P_RF on eligible pixels: growth median {np.median(prob[eligible & growth]):.3f} | "
          f"no growth median {np.median(prob[eligible & ~growth]):.3f}")

    print("\n[5/5] Quicklook")
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(1, 2, figsize=(10, 10.5), dpi=130, facecolor=SURFACE)
    for ax, show_growth in zip(axes, (False, True)):
        ax.set_facecolor("#e6e5e0")
        im = ax.imshow(np.ma.masked_where(~eligible, prob), extent=extent, cmap="viridis", vmin=0, vmax=1,
                       interpolation="nearest")
        if show_growth:
            ov = np.zeros(aoi_mask.shape + (4,))
            ov[eligible & growth] = matplotlib.colors.to_rgba("#eb6834", 0.9)
            ax.imshow(ov, extent=extent, interpolation="nearest")
        ex, ey = aoi.exterior.xy
        ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=INK, lw=0.5)
        ax.set_title("P_RF on eligible pixels" + (" + observed growth 2003-2014 (orange)" if show_growth else ""),
                     loc="left", color=INK, fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7, colors=MUTED)
    fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.03, pad=0.04, label="P_RF (inflated by balanced sampling)")
    fig.suptitle(f"Safaga RF growth probability 2003 -> 2014 (spatial CV AUC {mean[0]:.3f} +/- {sd[0]:.3f}); grey = not eligible",
                 x=0.01, ha="left", color=INK, fontsize=10)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    c3.write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 26 COMPLETE (RF growth probability; no CA yet).")


if __name__ == "__main__":
    main()
