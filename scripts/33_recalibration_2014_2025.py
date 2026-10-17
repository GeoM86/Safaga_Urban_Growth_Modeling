"""
Step 33 - Recalibration of the RF-CA on 2014 -> 2025 (PRE-REGISTERED design, CLAUDE.md; same design as
Steps 26-27; 2025 data used only after the validation was finalised, rule 3).

Safaga Urban Growth Modeling (MSc thesis).

  RF: drivers from the 2014 state (dist_urban_2014, dist_roads_2014, dist_coast, slope, dist_port; Step 28
  files); response = observed growth 2014 -> 2025 (U25 AND NOT U14 AND NOT R25; Step 32 layer); eligible = the
  Step 32 domain (civilian, not water 2014, not urban 2014, not R25); samples, RF settings, spatial 5-fold CV
  and permutation importance as in Step 26 (s26.thin, s26.RF_PARAMS, seed 42).
  CA: start = frozen 2014 map; simulation-eligible = civilian, not urban 2014, not water 2014 (R25 only excluded
  from scoring); demand = the observed growth in the domain over 11 annual iterations (AOI-wide, Step 27b);
  the Step 27 grid, replicates, selection rule, leapfrog shares and P_RF-only baseline (Step 27 functions).

Outputs:
  Model/Safaga_PRF_2014_2025_recal.tif, Model/Safaga_Simulated_2025_recal.tif
  Tables/33_rf_samples_2014_2025.csv, Tables/33_rf_cv_2014_2025.csv, Tables/33_rf_importance_2014_2025.csv,
  Tables/33_leapfrog_2014_2025.csv, Tables/33_ca_calibration_grid_2014_2025.csv, Tables/33_ca_selected_2014_2025.csv
  2025/quicklooks/33_recalibration_2014_2025.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/33_recalibration_2014_2025.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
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
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s27b = load("regional2003_2014", ROOT / "scripts" / "27b_regional_demand_2003_2014.py")
s27 = s27b.s27
s26, s24, c3 = s27.s26, s27.s24, s27.c3
MAP14 = ROOT / "2014" / "Safaga_Urban_2014_Final.tif"
MAP25 = ROOT / "2025" / "Safaga_Urban_2025_Observed.tif"
R25_TIF = ROOT / "Drivers" / "Safaga_roads_2025.tif"
GROWTH_TIF = ROOT / "Model" / "Safaga_Growth_2014_2025.tif"
DOMAIN_TIF = ROOT / "Model" / "Safaga_ValidDomain_2014_2025.tif"
FEAT14 = ROOT / "2014" / "Safaga_feat2014.tif"
THRESH14_CSV = ROOT / "Tables" / "19_seed_thresholds_2014.csv"
FEAT25 = ROOT / "2025" / "Safaga_feat2025.tif"
DRIVERS = {"dist_urban_2014": ROOT / "Drivers" / "drv2014_dist_urban_2014.tif",
           "dist_roads_2014": ROOT / "Drivers" / "drv2014_dist_roads_2014.tif",
           "dist_coast": s26.DRV_TIF["dist_coast"], "slope": s26.DRV_TIF["slope"],
           "dist_port": s26.DRV_TIF["dist_port"]}          # same column order as the Step 26 RF
PRF_TIF = ROOT / "Model" / "Safaga_PRF_2014_2025_recal.tif"
SIM_TIF = ROOT / "Model" / "Safaga_Simulated_2025_recal.tif"
SAMPLES_CSV = ROOT / "Tables" / "33_rf_samples_2014_2025.csv"
CV_CSV = ROOT / "Tables" / "33_rf_cv_2014_2025.csv"
IMP_CSV = ROOT / "Tables" / "33_rf_importance_2014_2025.csv"
LEAP_CSV = ROOT / "Tables" / "33_leapfrog_2014_2025.csv"
GRID_CSV = ROOT / "Tables" / "33_ca_calibration_grid_2014_2025.csv"
SEL_CSV = ROOT / "Tables" / "33_ca_selected_2014_2025.csv"
QL_PNG = ROOT / "2025" / "quicklooks" / "33_recalibration_2014_2025.png"
PIXEL, SEED, N_FOLDS, YEARS, NODATA = 30, 42, 5, 11, -9999.0


def rd(path):
    with rasterio.open(path) as src:
        return src.read(1)


def allocate(u0, prob, elig, n, alpha, eps, seed, demand, years):
    """Step 27 simulate() with this period's demand and annual iterations; also returns the cells allocated with
    TP <= 0 (Step 27b allocate(), one zone - checked identical to simulate())."""
    s27.DEMAND, s27.YEARS = demand, years
    u, tie = s27b.allocate(u0, prob, elig, np.zeros(u0.shape, np.int8), [demand], n, alpha, eps, seed)
    if not np.array_equal(u, s27.simulate(u0, prob, elig, n, alpha, eps, seed)):
        c3.stop("allocate() differs from the Step 27 simulate().")
    return u, tie


def main():
    parser = argparse.ArgumentParser(description="Step 33: recalibration 2014-2025.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    m14, m25 = rd(MAP14), rd(MAP25)
    aoi_mask = m14 != 255
    u14, u25 = (m14 == 1) & aoi_mask, (m25 == 1) & aoi_mask
    r25 = rd(R25_TIF) == 1
    growth = rd(GROWTH_TIF) == 1
    eligible = rd(DOMAIN_TIF) == 1
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    restricted = np.zeros(aoi_mask.shape, bool)
    for box in s24.RESTRICTED_BOXES:
        restricted |= (px >= box[0]) & (px <= box[1]) & (py >= box[2]) & (py <= box[3])
    civil = aoi_mask & ~restricted
    with rasterio.open(FEAT14) as src:
        feat14, names14 = src.read(), list(src.descriptions)
    th = {r["parameter"]: float(r["value"]) for r in csv.DictReader(open(THRESH14_CSV, encoding="utf-8"))
          if r["parameter"] in ("T_w", "E_sea")}
    water14 = aoi_mask & (feat14[names14.index("MNDWI")] > th["T_w"]) & (feat14[names14.index("Elevation")] <= th["E_sea"])
    if not (np.array_equal(eligible, civil & ~water14 & ~u14 & ~r25)
            and np.array_equal(growth, u25 & ~u14 & ~r25)):
        c3.stop("The Step 32 layers disagree with their definitions.")
    X_all = np.stack([rd(p).astype("float64") for p in DRIVERS.values()], axis=-1)

    print(f"[1/6] RF samples (Step 26 procedure; drivers in the 2014 state; sklearn {sklearn.__version__})")
    rng = np.random.default_rng(SEED)
    gr, gc = np.nonzero(eligible & growth)
    nr, nc = np.nonzero(eligible & ~growth)
    kg = s26.thin(gr, gc, aoi_mask.shape, rng)
    kn = s26.thin(nr, nc, aoi_mask.shape, rng)
    kn_sel = np.sort(rng.choice(kn, size=kg.size, replace=False))
    rows, cols = np.r_[gr[kg], nr[kn_sel]], np.r_[gc[kg], nc[kn_sel]]
    y = np.r_[np.ones(kg.size, int), np.zeros(kn_sel.size, int)]
    X = X_all[rows, cols]
    xs, ys = b["xmin"] + (cols + 0.5) * PIXEL, b["ymax"] - (rows + 0.5) * PIXEL
    blocks = np.array([f"E{int(a // 1000)}_N{int(c // 1000)}" for a, c in zip(xs, ys)])
    fold = np.zeros(y.size, int)
    for k, (_, test) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y, blocks), 1):
        fold[test] = k
    print(f"  eligible {int(eligible.sum()):,} px | growth {gr.size:,} -> thinned {kg.size:,} | no growth {nr.size:,} -> "
          f"{kn.size:,} -> {kn_sel.size:,} (balanced); {np.unique(blocks).size} blocks; per fold: "
          + " | ".join(f"{k}: {int((fold == k).sum())}" for k in range(1, N_FOLDS + 1)))
    names = list(DRIVERS)
    c3.write_bytes_guarded(SAMPLES_CSV, c3.csv_bytes(
        ["row", "col", "x", "y", "growth", "block", "fold"] + names,
        [[int(a), int(c), float(xx), float(yy), int(cl), bl, int(f)] + [round(float(v), 4) for v in xv]
         for a, c, xx, yy, cl, bl, f, xv in zip(rows, cols, xs, ys, y, blocks, fold, X)]), args.overwrite)

    print("\n[2/6] Spatial 5-fold CV (1-km blocks)")
    cv_rows, imps = [], []
    for k in range(1, N_FOLDS + 1):
        tr, te = fold != k, fold == k
        rf = RandomForestClassifier(**s26.RF_PARAMS).fit(X[tr], y[tr])
        p = rf.predict_proba(X[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        cv_rows.append([k, int(te.sum()), int(y[te].sum()), roc_auc_score(y[te], p), f1_score(y[te], pred),
                        precision_score(y[te], pred), recall_score(y[te], pred)])
        pi = permutation_importance(rf, X[te], y[te], scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
        imps.append(pi.importances_mean)
    cv = np.array([r[3:] for r in cv_rows])
    mean, sd = cv.mean(0), cv.std(0, ddof=1)
    print(f"  mean +/- SD: AUC {mean[0]:.3f} +/- {sd[0]:.3f} | F1 {mean[1]:.3f} +/- {sd[1]:.3f} | precision "
          f"{mean[2]:.3f} +/- {sd[2]:.3f} | recall {mean[3]:.3f} +/- {sd[3]:.3f}   (2003-2014: AUC 0.790 +/- 0.022)")
    c3.write_bytes_guarded(CV_CSV, c3.csv_bytes(
        ["fold", "n", "n_growth", "AUC", "F1_at_0.5", "precision_at_0.5", "recall_at_0.5"],
        [[r[0], r[1], r[2]] + [round(v, 4) for v in r[3:]] for r in cv_rows]
        + [["mean", "", ""] + [round(v, 4) for v in mean], ["SD", "", ""] + [round(v, 4) for v in sd]]), args.overwrite)

    print("\n[3/6] Final RF (all samples), driver importance and P_RF (2014 state)")
    rf = RandomForestClassifier(**s26.RF_PARAMS).fit(X, y)
    imp = np.array(imps)
    order = np.argsort(-imp.mean(0))
    for i in order:
        print(f"  {names[i]:<16} perm. AUC decrease {imp[:, i].mean():.4f} +/- {imp[:, i].std(ddof=1):.4f} | impurity "
              f"{rf.feature_importances_[i]:.4f}")
    c3.write_bytes_guarded(IMP_CSV, c3.csv_bytes(
        ["driver", "perm_auc_decrease_mean", "perm_auc_decrease_sd", "impurity_importance_final"],
        [[names[i], round(float(imp[:, i].mean()), 4), round(float(imp[:, i].std(ddof=1)), 4),
          round(float(rf.feature_importances_[i]), 4)] for i in order]), args.overwrite)
    prob_out = np.full(aoi_mask.shape, NODATA, "float32")
    prob_out[aoi_mask] = rf.predict_proba(X_all[aoi_mask])[:, 1].astype("float32")
    c3.write_raster_guarded(PRF_TIF, prob_out[None], ["P_RF"], "float32", NODATA, grid,
                            {"MODEL": f"sklearn RandomForestClassifier {s26.RF_PARAMS}", "DRIVERS": ", ".join(names),
                             "NOTE": "recalibrated on 2014 -> 2025; balanced sampling inflates the probabilities; "
                                     "the CA allocates by rank", "SCRIPT": "scripts/33_recalibration_2014_2025.py"},
                            args.overwrite)
    with contextlib.redirect_stdout(io.StringIO()):
        c3.check_export(PRF_TIF, ["P_RF"], "float32", NODATA, grid, aoi_mask)
    print(f"    PASS  grid check: {c3.rel(PRF_TIF)}")

    print("\n[4/6] CA inputs and leapfrog shares")
    prob = np.where(aoi_mask, rd(PRF_TIF), 0.0).astype("float64")    # read back, as in Step 27
    elig = civil & ~u14 & ~water14                                     # R25 not a constraint
    score_mask = eligible                                              # Step 32 domain
    obs_c = growth & score_mask
    demand = int(obs_c.sum())
    print(f"  simulation-eligible {int(elig.sum()):,} px; observed growth in the domain {demand:,} px = demand over "
          f"{YEARS} annual iterations ({demand / YEARS:.1f} px/yr)")
    leap = []
    for n in s27.NS:
        none = obs_c & (s27.neighbour_share(u14, n) == 0)
        leap.append([f"{n}x{n}", int(none.sum()), demand, round(100 * none.sum() / demand, 1)])
        print(f"  leapfrog {n}x{n} ({n * PIXEL} m): {leap[-1][1]:,} of {demand:,} growth px = {leap[-1][3]}% "
              f"(2003-2014: {(19.2, 11.9, 10.0)[s27.NS.index(n)]}%)")
    c3.write_bytes_guarded(LEAP_CSV, c3.csv_bytes(["window", "growth_px_without_urban_neighbour", "growth_px", "pct"],
                                                  leap), args.overwrite)

    print("\n[5/6] CA calibration grid (18 combinations; alpha > 0: 5 replicates)")
    rows_g, sims = [], {}
    for n in s27.NS:
        for alpha in s27.ALPHAS:
            for eps in s27.EPSILONS:
                seeds = s27.SEEDS if alpha > 0 else s27.SEEDS[:1]
                res = []
                for sd_ in seeds:
                    u_sim, tie = allocate(u14, prob, elig, n, alpha, eps, sd_, demand, YEARS)
                    res.append(s27.score(u_sim, u14, obs_c, score_mask))
                    if sd_ == s27.SEEDS[0]:
                        sims[(n, alpha, eps)] = (u_sim, tie)
                fom = np.array([r["FoM"] for r in res])
                rows_g.append([n, alpha, eps, len(seeds), round(float(fom.mean()), 4),
                               round(float(fom.std(ddof=1)), 4) if len(seeds) > 1 else 0.0,
                               *(round(float(np.mean([r[k] for r in res])), 1) for k in ("hits", "misses", "false_alarms"))])
                print(f"  N {n} | alpha {alpha:.1f} | eps {eps:.1f} | runs {len(seeds)} | FoM {rows_g[-1][4]:.4f} "
                      f"+/- {rows_g[-1][5]:.4f} | hits {rows_g[-1][6]:.0f} | misses {rows_g[-1][7]:.0f} | FA {rows_g[-1][8]:.0f}")
    hdr = ["N", "alpha", "epsilon", "runs", "FoM_mean", "FoM_sd", "hits_mean", "misses_mean", "false_alarms_mean"]
    c3.write_bytes_guarded(GRID_CSV, c3.csv_bytes(hdr, rows_g), args.overwrite)
    best = sorted(rows_g, key=lambda r: (-r[4], r[0], r[1], r[2]))[0]
    base_tp = np.where(elig, prob, -np.inf).ravel()
    base = np.zeros(aoi_mask.size, bool)
    base[np.lexsort((np.arange(base_tp.size), -base_tp))[:demand]] = True
    base_score = s27.score(u14 | base.reshape(aoi_mask.shape), u14, obs_c, score_mask)
    u_sel, tie_sel = sims[(best[0], best[1], best[2])]
    print(f"\n  SELECTED (highest mean FoM; ties: smaller N, alpha 0, eps 0): N {best[0]}, alpha {best[1]}, eps {best[2]} "
          f"-> calibration fit FoM {best[4]:.4f} (hits {best[6]:.0f}, misses {best[7]:.0f}, FA {best[8]:.0f}); cells "
          f"allocated with TP = 0: {int(tie_sel.sum())}")
    print(f"  baseline P_RF only: FoM {base_score['FoM']:.4f} (hits {base_score['hits']}, misses {base_score['misses']}, "
          f"FA {base_score['false_alarms']})   (2003-2014: RF-CA 0.272, P_RF only 0.274)")
    c3.write_bytes_guarded(SEL_CSV, c3.csv_bytes(
        ["model", "N", "alpha", "epsilon", "FoM", "hits", "misses", "false_alarms", "demand_px", "years", "note"],
        [["RF-CA selected", best[0], best[1], best[2], best[4], best[6], best[7], best[8], demand, YEARS,
          "recalibration fit 2014->2025 (mean over replicates)"],
         ["baseline P_RF only", "", "", "", round(base_score["FoM"], 4), base_score["hits"], base_score["misses"],
          base_score["false_alarms"], demand, YEARS, f"top {demand} eligible cells by P_RF"]]), args.overwrite)

    print("\n[6/6] Selected simulated 2025 (seed 42) and quicklook")
    c3.write_raster_guarded(SIM_TIF, np.where(aoi_mask, u_sel.astype("uint8"), 255)[None], ["urban_simulated_2025"],
                            "uint8", 255, grid, {"MODEL": f"RF-CA N {best[0]}, alpha {best[1]}, epsilon {best[2]}, seed 42",
                                                 "NOTE": "recalibration fit 2014->2025; not a prediction",
                                                 "SCRIPT": "scripts/33_recalibration_2014_2025.py"}, args.overwrite)
    with contextlib.redirect_stdout(io.StringIO()):
        c3.check_export(SIM_TIF, ["urban_simulated_2025"], "uint8", 255, grid, aoi_mask)
    print(f"    PASS  grid check: {c3.rel(SIM_TIF)}")
    sim_g = u_sel & ~u14 & score_mask
    with rasterio.open(FEAT25) as src:
        f3 = src.read([3, 2, 1]).astype("float64")
    rgb = np.dstack([np.clip((x - np.percentile(x[aoi_mask], 2)) / (np.percentile(x[aoi_mask], 98) - np.percentile(x[aoi_mask], 2)),
                             0, 1) for x in f3] + [aoi_mask.astype(float)])
    lays = [(u14 & civil, s27.OLD_C, 0.7, "urban 2014 (start)"), (sim_g & obs_c, s27.HIT_C, 0.95, f"hits ({int((sim_g & obs_c).sum()):,})"),
            (obs_c & ~sim_g, s27.MISS_C, 0.95, f"misses ({int((obs_c & ~sim_g).sum()):,})"),
            (sim_g & ~obs_c, s27.FA_C, 0.95, f"false alarms ({int((sim_g & ~obs_c).sum()):,})")]
    ov = np.zeros(aoi_mask.shape + (4,))
    for m, col, a, _ in lays:
        ov[m] = matplotlib.colors.to_rgba(col, a)
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    nr_, nc_ = np.nonzero(aoi_mask & (py >= 2962000.0))
    zooms = (("Whole AOI", extent), ("City and the plains", (587.6, 595.3, 2955.6, 2962.4)),
             ("South", (591.4, 594.4, 2952.0, 2957.0)),
             ("North-resorts zone", ((b["xmin"] + nc_.min() * PIXEL) / 1e3 - 0.2, (b["xmin"] + (nc_.max() + 1) * PIXEL) / 1e3 + 0.2,
                                     2962.0, (b["ymax"] - nr_.min() * PIXEL) / 1e3 + 0.1)))
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(1, 4, figsize=(19, 8.2), dpi=140, facecolor=s27.SURFACE,
                             gridspec_kw={"width_ratios": [0.62, 1, 0.9, 1]})
    for ax, (zname, (zx0, zx1, zy0, zy1)) in zip(axes, zooms):
        ax.imshow(rgb, extent=extent, interpolation="nearest")
        ax.imshow(ov, extent=extent, interpolation="nearest")
        ex, ey = aoi.exterior.xy
        ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=s27.INK, lw=0.6)
        ax.set_xlim(zx0, zx1)
        ax.set_ylim(zy0, zy1)
        ax.set_title(zname, loc="left", color=s27.INK, fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7, colors=s27.MUTED)
    fig.legend(handles=[Patch(color=c, alpha=a, label=lab) for _, c, a, lab in lays], loc="lower left",
               bbox_to_anchor=(0.01, -0.02), frameon=False, ncol=4, labelcolor=s27.INK2)
    fig.suptitle(f"Safaga RF-CA recalibration fit 2014 -> 2025 (N {best[0]}, alpha {best[1]}, epsilon {best[2]}; "
                 f"FoM {best[4]:.4f}; civilian domain). Background: 2025 Landsat composite",
                 x=0.01, ha="left", color=s27.INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    QL_PNG.parent.mkdir(exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=s27.SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    c3.write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 33 COMPLETE (RF-CA recalibrated on 2014 -> 2025; no 2035 prediction yet).")


if __name__ == "__main__":
    main()
