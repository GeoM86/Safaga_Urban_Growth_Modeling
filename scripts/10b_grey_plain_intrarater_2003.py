"""
Step 10b - Intra-rater check of the grey-plain labels (2003): random subset selection.

Safaga Urban Growth Modeling (MSc thesis).

A random 20% of the 57 grey-plain points (nearest integer: 11) is drawn with a fixed seed (42) and
stored with a shuffled presentation order and neutral codes (R01, R02, ...). After a few days the
author re-labels these points blind: from a sheet that shows only the codes (no point IDs, no first
labels). Agreement between the two labellings measures the consistency of the expert labels.
The selection uses only the point IDs (never the labels or any model output). The selected IDs are
not printed, to keep the re-labelling blind.

Output:
  2003/labelling/grey_plain_intrarater_subset_2003.csv   code, id, x, y (presentation order)

Run:  C:/Users/DELL/anaconda3/python.exe scripts/10b_grey_plain_intrarater_2003.py [--overwrite]
"""

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POINTS_CSV = ROOT / "2003" / "labelling" / "grey_plain_labels_2003.csv"
SUBSET_CSV = ROOT / "2003" / "labelling" / "grey_plain_intrarater_subset_2003.csv"
FRACTION = 0.20
SEED = 42


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step3 = load("step3", ROOT / "scripts" / "03_composite2003_features.py")


def main():
    parser = argparse.ArgumentParser(description="Step 10b: intra-rater subset of the grey-plain points.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace an existing subset list that differs")
    args = parser.parse_args()
    pts = list(csv.DictReader(open(POINTS_CSV, encoding="utf-8-sig")))
    ids = np.array([int(p["id"]) for p in pts])
    if sorted(ids.tolist()) != list(range(1, len(ids) + 1)):
        step3.stop(f"{step3.rel(POINTS_CSV)}: point IDs are not 1..{len(ids)}.")
    xy = {int(p["id"]): (float(p["x"]), float(p["y"])) for p in pts}
    n = int(round(FRACTION * len(ids)))
    chosen = np.random.default_rng(SEED).choice(ids, size=n, replace=False)   # order = presentation order
    rows = [[f"R{k + 1:02d}", int(i), xy[int(i)][0], xy[int(i)][1]] for k, i in enumerate(chosen)]
    step3.write_bytes_guarded(SUBSET_CSV, step3.csv_bytes(["code", "id", "x", "y"], rows), args.overwrite)
    print(f"  {n} of {len(ids)} points ({100 * n / len(ids):.1f}%; {FRACTION:.0%} rounded to the nearest "
          f"integer), seed {SEED}; IDs not printed (blind re-labelling)")


if __name__ == "__main__":
    main()
