"""
Step 37 - Intra-rater check of the 2003 grey-plain labels (approved 2026-10-13; postponed to the end of the project).

Safaga Urban Growth Modeling (MSc thesis).

  Subset: the 11 points (20% of 57, seed 42) stored by Step 10b with shuffled codes R01-R11. Sheet (default mode):
  the Step 29e blind layout with the 2003 composite (630 x 630 m true- and false-colour chips, 3.8 x 3.8 km
  locator); codes only - no coordinates, previous label, source or model output. The author fills
  grey_plain_intrarater_relabel_2003.csv (U / N / X).
  Score (--score): percent agreement with the original labels of 2026-10-13 (primary; X counted as a label),
  Cohen's kappa only where defined. 6 of the 11 points were also seen in the Step 12 blind review (exposure).

Outputs: 2003/labelling/grey_plain_intrarater_chips_2003.pdf, grey_plain_intrarater_relabel_2003.csv,
         Tables/37_intrarater_2003.csv (--score)

Run:  C:/Users/DELL/anaconda3/python.exe scripts/37_intrarater_2003.py [--score]
"""

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("review2025", ROOT / "scripts" / "29e_review_sheet_2025.py")
s29e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s29e)
LAB_DIR = ROOT / "2003" / "labelling"
SUBSET = LAB_DIR / "grey_plain_intrarater_subset_2003.csv"
ORIGINAL = LAB_DIR / "grey_plain_labels_2003.csv"
RELABEL = LAB_DIR / "grey_plain_intrarater_relabel_2003.csv"
SCORE_CSV = ROOT / "Tables" / "37_intrarater_2003.csv"


def subset_set(grid):
    b = grid["bounds"]
    rs = pd.DataFrame(list(csv.DictReader(open(SUBSET, encoding="utf-8-sig")))).sort_values("code", ignore_index=True)
    rs["x"], rs["y"] = rs["x"].astype(float), rs["y"].astype(float)
    rs["col"] = ((rs["x"] - b["xmin"]) / 30 - 0.5).round().astype(int)
    rs["row"] = ((b["ymax"] - rs["y"]) / 30 - 0.5).round().astype(int)
    for k, v in (("source", "grey_plain"), ("previous", ""), ("selection", "intrarater"), ("ghsl_fraction", np.nan)):
        rs[k] = v
    return rs[["code", "source", "id", "x", "y", "previous", "selection", "ghsl_fraction", "row", "col"]]


def score():
    new = {r["code"]: r["label"].strip().upper() for r in csv.DictReader(open(RELABEL, encoding="utf-8-sig"))}
    sub = {r["code"]: r["id"] for r in csv.DictReader(open(SUBSET, encoding="utf-8-sig"))}
    orig = {r["id"]: r["label"].strip().upper() for r in csv.DictReader(open(ORIGINAL, encoding="utf-8-sig"))}
    if any(v not in ("U", "N", "X") for v in new.values()) or set(new) != set(sub):
        sys.exit("[STOP] Relabel sheet incomplete or labels other than U / N / X.")
    pairs = [(c, sub[c], orig[sub[c]], new[c]) for c in sorted(new)]
    agree = sum(o == n for _, _, o, n in pairs)
    cats = sorted({o for *_, o, _ in pairs} | {n for *_, n in pairs})
    po = agree / len(pairs)
    pe = sum((sum(o == k for *_, o, _ in pairs) / len(pairs)) * (sum(n == k for *_, n in pairs) / len(pairs)) for k in cats)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    rows = [[c, i, o, n, int(o == n)] for c, i, o, n in pairs]
    rows += [["agreement", "", "", "", f"{agree}/{len(pairs)} = {100 * po:.1f}%"],
             ["Cohen kappa", "", "", "", "not defined (one category in both sets)" if np.isnan(kappa) else round(kappa, 3)]]
    pd.DataFrame(rows, columns=["code", "id", "label_2026-10-13", "relabel", "agree"]).to_csv(SCORE_CSV, index=False,
                                                                                             lineterminator="\n")
    print(f"agreement {agree}/{len(pairs)} = {100 * po:.1f}% | kappa {'n/a' if np.isnan(kappa) else f'{kappa:.3f}'} "
          f"-> {SCORE_CSV.relative_to(ROOT).as_posix()}")


def main():
    parser = argparse.ArgumentParser(description="Step 37: intra-rater check 2003.")
    parser.add_argument("--score", action="store_true", help="score the filled relabel sheet")
    if parser.parse_args().score:
        return score()
    s29e.YEAR = "2003"
    s29e.FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
    s29e.s12.CAND_GPKG = ROOT / "2003" / "candidates_2003.gpkg"
    s29e.s12.THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
    s29e.OUT_DIR = LAB_DIR
    s29e.PDF_PATH = LAB_DIR / "grey_plain_intrarater_chips_2003.pdf"
    s29e.LABELS_PATH = RELABEL
    s29e.KEY_PATH = LAB_DIR / "grey_plain_intrarater_codes_2003.csv"     # codes and coordinates only, no labels
    s29e.review_set = subset_set
    sys.argv = sys.argv[:1]
    s29e.main()


if __name__ == "__main__":
    main()
