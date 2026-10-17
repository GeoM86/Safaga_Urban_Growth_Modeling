"""
Step 6 - Spatial 5-fold cross-validation of the 2003 urban classifier, with the pre-registered
Elevation sensitivity test. No map yet.

Safaga Urban Growth Modeling (MSc thesis).

Classifier: ee.Classifier.smileRandomForest(numberOfTrees=700, minLeafPopulation=2, bagFraction=0.7,
seed=42) - the same Earth Engine implementation and settings that will produce the final map
(CLAUDE.md). Samples: 2003/samples_2003.gpkg (Step 5), features as stored, class property 'class'.
For each fold k (groups of 1-km blocks, Step 5): train on the other four folds and predict fold k
(majority vote of the trees; no probability threshold).

Per fold: OA, Cohen's Kappa, urban Precision / Recall / F1 / IoU and n per class; mean and sample SD
(ddof = 1) across folds; pooled confusion matrix of all out-of-fold predictions.
Diagnostics: % of each non-urban stratum predicted as urban; urban recall per zone.
Feature importance (Earth Engine 'explain') of a model trained on all samples - interpretation only.

Elevation sensitivity (rule pre-registered in CLAUDE.md before the test was run): the same CV is
re-run without Elevation (Slope kept). If the mean urban F1 drops by <= 0.03, the final model drops
Elevation (transferability preferred over a marginal gain); if the drop is > 0.03, Elevation is kept
and reported as a limitation. Hyperparameters and samples are fixed; nothing else is tuned.

Outputs:
  Tables/SpatialCV_2003.csv                  per fold, mean, SD, pooled - both feature sets
  Tables/06_cv_diagnostics_2003.csv          confusion matrix, stratum commission, zone recall,
                                             feature importance, out-of-bag error - both feature sets
  Tables/06_cv_predictions_2003.csv          out-of-fold prediction of every sample, both feature sets
  Tables/06_elevation_sensitivity_2003.csv   side-by-side summary, urban F1 drop, rule and decision

Run:  C:/Users/DELL/anaconda3/python.exe scripts/06_spatialcv_2003.py [--overwrite]
"""

import argparse
import csv
import io
import sys
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
SAMPLES_GPKG = ROOT / "2003" / "samples_2003.gpkg"
CV_CSV = ROOT / "Tables" / "SpatialCV_2003.csv"
DIAG_CSV = ROOT / "Tables" / "06_cv_diagnostics_2003.csv"
PRED_CSV = ROOT / "Tables" / "06_cv_predictions_2003.csv"
ELEV_CSV = ROOT / "Tables" / "06_elevation_sensitivity_2003.csv"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"
CRS = "EPSG:32636"

FEATURES = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7", "NDVI", "NDBI", "MNDWI", "BSI",
            "Slope", "Elevation"]
FEATURE_SETS = {"all12": FEATURES, "noElevation": [f for f in FEATURES if f != "Elevation"]}
RF_PARAMS = {"numberOfTrees": 700, "minLeafPopulation": 2, "bagFraction": 0.7, "seed": 42}  # CLAUDE.md
N_FOLDS = 5
MAX_F1_DROP = 0.03   # pre-registered Elevation rule (CLAUDE.md)
TARGETS = {"OA": 0.85, "Kappa": 0.80, "F1": 0.80, "IoU": 0.65}   # practical targets (CLAUDE.md)
METRICS = ["OA", "Kappa", "Precision", "Recall", "F1", "IoU"]
COUNTS = ["n_urban", "n_nonurban", "TP", "FP", "FN", "TN"]
ZONES = ["South", "City", "North-resorts"]


def stop(message):
    sys.exit(f"\n[STOP] {message}")


def rel(path):
    return path.relative_to(ROOT).as_posix()


def write_bytes_guarded(path, data, overwrite):
    """Write an output; an existing, different file is replaced only with --overwrite."""
    action = "saved"
    if path.exists():
        if path.read_bytes() == data:
            print(f"  unchanged (identical file exists): {rel(path)}")
            return
        if not overwrite:
            stop(f"{rel(path)} exists and differs from the new result; NOT overwritten. "
                 "Re-run with --overwrite only if replacing it is intended.")
        action = "replaced (--overwrite)"
    path.write_bytes(data)
    print(f"  {action}: {rel(path)}")


def csv_bytes(header, rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def scores(y, p):
    """Binary scores with urban (1) as the positive class."""
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())
    n = tp + fp + fn + tn
    oa = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return {"n_urban": tp + fn, "n_nonurban": fp + tn, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "OA": oa, "Kappa": (oa - pe) / (1 - pe), "Precision": precision, "Recall": recall,
            "F1": 2 * precision * recall / (precision + recall) if precision + recall else float("nan"),
            "IoU": tp / (tp + fp + fn) if tp + fp + fn else float("nan")}


# ----------------------------------------------------------------------------- samples
def load_samples():
    print("[1/5] Samples (2003/samples_2003.gpkg)")
    s = gpd.read_file(SAMPLES_GPKG)
    missing = [c for c in ["sample_id", "class", "stratum", "zone", "block", "fold"] + FEATURES
               if c not in s.columns]
    if missing:
        stop(f"Missing columns in the samples: {missing}")
    if s[FEATURES].isna().any().any():
        stop("Some samples have missing feature values.")
    s["group"] = np.where(s["class"] == 1, "urban " + s["zone"], s["stratum"])
    table = pd.crosstab(s["group"], s["fold"], margins=True, margins_name="total")
    order = [f"urban {z}" for z in ZONES] + sorted(g for g in s["group"].unique()
                                                    if not g.startswith("urban")) + ["total"]
    table = table.reindex([g for g in order if g in table.index])
    print("  samples per fold (urban by zone, non-urban by stratum):")
    print("  " + table.to_string().replace("\n", "\n  "))
    return s


def to_fc(s):
    """Samples as an Earth Engine FeatureCollection; features are the stored properties."""
    feats = [ee.Feature(ee.Geometry.Point([float(r.x), float(r.y)], CRS),
                        {"sample_id": int(r.sample_id), "class": int(r["class"]), "fold": int(r.fold),
                         **{f: float(r[f]) for f in FEATURES}})
             for _, r in s.iterrows()]
    return ee.FeatureCollection(feats)


# ----------------------------------------------------------------------------- CV and diagnostics
def cross_validate(s, fc, features):
    rf = ee.Classifier.smileRandomForest(**RF_PARAMS)
    parts = [fc.filter(ee.Filter.eq("fold", k)).classify(
        rf.train(features=fc.filter(ee.Filter.neq("fold", k)), classProperty="class",
                 inputProperties=features), "predicted") for k in range(1, N_FOLDS + 1)]
    rows = (ee.FeatureCollection(parts).flatten()
            .reduceColumns(ee.Reducer.toList(2), ["sample_id", "predicted"]).get("list").getInfo())
    pred = dict((int(a), int(b)) for a, b in rows)
    if len(pred) != len(s):
        stop(f"{len(pred)} predictions for {len(s)} samples.")
    return s["sample_id"].map(pred).to_numpy()


def evaluate(s, pred):
    y, folds = s["class"].to_numpy(), s["fold"].to_numpy()
    per = {k: scores(y[folds == k], pred[folds == k]) for k in range(1, N_FOLDS + 1)}
    mean = {c: float(np.mean([per[k][c] for k in per])) for c in METRICS}
    sd = {c: float(np.std([per[k][c] for k in per], ddof=1)) for c in METRICS}
    return per, mean, sd, scores(y, pred)


def diagnose(s, pred):
    commission = {st: (int((s["stratum"] == st).sum()), int(((s["stratum"] == st) & (pred == 1)).sum()))
                  for st in sorted(s.loc[s["class"] == 0, "stratum"].unique())}
    recall = {z: (int(((s["class"] == 1) & (s["zone"] == z)).sum()),
                  int(((s["class"] == 1) & (s["zone"] == z) & (pred == 1)).sum())) for z in ZONES}
    return commission, recall


def importance(fc, features):
    explain = ee.Dictionary(ee.Classifier.smileRandomForest(**RF_PARAMS).train(
        features=fc, classProperty="class", inputProperties=features).explain())
    info = ee.Dictionary({"importance": explain.get("importance"),
                          "oob": explain.get("outOfBagErrorEstimate")}).getInfo()
    return info["importance"], info["oob"]


def main():
    parser = argparse.ArgumentParser(description="Step 6: spatial CV of the 2003 classifier.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        stop(f"Earth Engine initialization failed: {exc}")

    s = load_samples()
    fc = to_fc(s)
    res = {}
    for name, feats in FEATURE_SETS.items():
        pred = cross_validate(s, fc, feats)
        per, mean, sd, pooled = evaluate(s, pred)
        commission, recall = diagnose(s, pred)
        imp, oob = importance(fc, feats)
        res[name] = {"pred": pred, "per": per, "mean": mean, "sd": sd, "pooled": pooled,
                     "commission": commission, "recall": recall, "imp": imp, "oob": oob}

    print(f"\n[2/5] Spatial {N_FOLDS}-fold CV per fold (smileRandomForest {RF_PARAMS})")
    print(f"  {'fold':<6}{'n urban':>9}{'n non-urban':>13}   " + "".join(
        f"{n + ': ' + m:>17}" for n in FEATURE_SETS for m in ("Kappa", "F1")))
    for k in range(1, N_FOLDS + 1):
        p = res["all12"]["per"][k]
        print(f"  {k:<6}{p['n_urban']:>9}{p['n_nonurban']:>13}   " + "".join(
            f"{res[n]['per'][k][m]:>17.3f}" for n in FEATURE_SETS for m in ("Kappa", "F1")))

    print("\n[3/5] Summary: mean +/- SD over the 5 folds (pooled in brackets)")
    print(f"  {'metric':<11}" + "".join(f"{n:>28}" for n in FEATURE_SETS) + f"{'difference':>13}")
    elev_rows = []
    for m in METRICS:
        a, b = res["all12"], res["noElevation"]
        cells = [f"{r['mean'][m]:.3f} +/- {r['sd'][m]:.3f} ({r['pooled'][m]:.3f})" for r in (a, b)]
        diff = b["mean"][m] - a["mean"][m]
        print(f"  {m:<11}" + "".join(f"{c:>28}" for c in cells) + f"{diff:>+13.3f}")
        elev_rows.append([m, round(a["mean"][m], 4), round(a["sd"][m], 4), round(a["pooled"][m], 4),
                          round(b["mean"][m], 4), round(b["sd"][m], 4), round(b["pooled"][m], 4),
                          round(diff, 4)])
    for name, r in res.items():
        print(f"  targets, {name}: " + " | ".join(
            f"{c} {r['mean'][c]:.3f} ({'met' if r['mean'][c] >= t else 'NOT met'})"
            for c, t in TARGETS.items()))

    drop = res["all12"]["mean"]["F1"] - res["noElevation"]["mean"]["F1"]
    keep = drop > MAX_F1_DROP
    decision = ("keep Elevation (report as a limitation)" if keep
                else "the final model drops Elevation (11 features)")
    rule = (f"mean urban F1 drop = {res['all12']['mean']['F1']:.4f} - "
            f"{res['noElevation']['mean']['F1']:.4f} = {drop:+.4f} "
            f"{'>' if keep else '<='} {MAX_F1_DROP}")
    print(f"\n  ELEVATION RULE (pre-registered): {rule} -> {decision}")
    elev_rows += [["urban_F1_drop", round(drop, 4), "", "", "", "", "", ""],
                  ["rule", f"drop <= {MAX_F1_DROP}: drop Elevation; drop > {MAX_F1_DROP}: keep "
                   "Elevation and report as limitation", "", "", "", "", "", ""],
                  ["decision", decision, "", "", "", "", "", ""]]

    print("\n[4/5] Diagnostics (pooled out-of-fold predictions)")
    print(f"  {'non-urban stratum -> predicted urban':<38}" + "".join(f"{n:>16}" for n in FEATURE_SETS))
    for st, (n, _) in res["all12"]["commission"].items():
        cells = [f"{res[nm]['commission'][st][1]}/{n} "
                 f"({100 * res[nm]['commission'][st][1] / n:.1f}%)" for nm in FEATURE_SETS]
        print(f"  {st:<38}" + "".join(f"{c:>16}" for c in cells))
    print(f"  {'urban recall per zone':<38}" + "".join(f"{n:>16}" for n in FEATURE_SETS))
    for z, (n, _) in res["all12"]["recall"].items():
        cells = [f"{res[nm]['recall'][z][1]}/{n} ({res[nm]['recall'][z][1] / n:.3f})"
                 for nm in FEATURE_SETS]
        print(f"  {z:<38}" + "".join(f"{c:>16}" for c in cells))

    print("\n[5/5] Feature importance of a model trained on all samples (interpretation only)")
    ranked = {n: sorted(res[n]["imp"], key=res[n]["imp"].get, reverse=True) for n in FEATURE_SETS}
    print(f"  {'rank':<6}" + "".join(f"{n:>24}" for n in FEATURE_SETS))
    for i in range(len(FEATURES)):
        cells = []
        for n in FEATURE_SETS:
            if i < len(ranked[n]):
                f = ranked[n][i]
                cells.append(f"{f} {100 * res[n]['imp'][f] / sum(res[n]['imp'].values()):5.2f}%")
            else:
                cells.append("")
        print(f"  {i + 1:<6}" + "".join(f"{c:>24}" for c in cells))
    print("  out-of-bag error (random, not spatial): " + " | ".join(
        f"{n} {res[n]['oob']:.4f}" for n in FEATURE_SETS))

    print("\nSaving")
    cv_rows, diag_rows = [], []
    for name, r in res.items():
        for k, p in r["per"].items():
            cv_rows.append([name, k] + [p[c] for c in COUNTS] + [round(p[m], 4) for m in METRICS])
        cv_rows += [[name, "mean"] + [""] * 6 + [round(r["mean"][m], 4) for m in METRICS],
                    [name, "sd"] + [""] * 6 + [round(r["sd"][m], 4) for m in METRICS],
                    [name, "pooled"] + [r["pooled"][c] for c in COUNTS]
                    + [round(r["pooled"][m], 4) for m in METRICS]]
        pc = r["pooled"]
        diag_rows += [[name, "pooled_confusion", "reference urban -> predicted urban", "", pc["TP"], ""],
                      [name, "pooled_confusion", "reference urban -> predicted non-urban", "", pc["FN"], ""],
                      [name, "pooled_confusion", "reference non-urban -> predicted urban", "", pc["FP"], ""],
                      [name, "pooled_confusion", "reference non-urban -> predicted non-urban", "", pc["TN"], ""]]
        diag_rows += [[name, "stratum_predicted_urban", st, n, k, round(100 * k / n, 1)]
                      for st, (n, k) in r["commission"].items()]
        diag_rows += [[name, "zone_urban_recall", z, n, k, round(100 * k / n, 1)]
                      for z, (n, k) in r["recall"].items()]
        total = sum(r["imp"].values())
        diag_rows += [[name, "feature_importance", f, "", round(r["imp"][f], 4),
                       round(100 * r["imp"][f] / total, 2)] for f in ranked[name]]
        diag_rows.append([name, "out_of_bag_error", "all samples (not spatial)", len(s),
                          round(r["oob"], 4), ""])
    write_bytes_guarded(CV_CSV, csv_bytes(["feature_set", "fold"] + COUNTS + METRICS, cv_rows),
                        args.overwrite)
    write_bytes_guarded(DIAG_CSV, csv_bytes(["feature_set", "section", "item", "n", "value", "percent"],
                                            diag_rows), args.overwrite)
    pred_df = s[["sample_id", "fold", "block", "zone", "stratum", "class", "x", "y"]].copy()
    for name in FEATURE_SETS:
        pred_df[f"predicted_{name}"] = res[name]["pred"]
    write_bytes_guarded(PRED_CSV, csv_bytes(pred_df.columns.tolist(), pred_df.itertuples(index=False)),
                        args.overwrite)
    write_bytes_guarded(ELEV_CSV, csv_bytes(
        ["metric", "all12_mean", "all12_sd", "all12_pooled", "noElevation_mean", "noElevation_sd",
         "noElevation_pooled", "difference_noElevation_minus_all12"], elev_rows), args.overwrite)
    print("\nSTEP 6 COMPLETE (spatial CV + pre-registered Elevation test; nothing tuned).")


if __name__ == "__main__":
    main()
