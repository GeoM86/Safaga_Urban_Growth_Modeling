"""
Step 29c - Candidate training seeds for 2025 (the Step 19 procedure re-run with the 2025 inputs; CLAUDE.md
consistency rule and 2025 plan).

Safaga Urban Growth Modeling (MSc thesis).

scripts/19_seeds_2014.py (Step 4 logic: Otsu T_ghsl with the 90% block rule, T_s, T_v, T_w, E_sea, D_ns,
T_vis, urban seeds with the 15 m margin, distance / purity strata, sea strata) is run unchanged; only its
inputs are set here: GHSL epochs 2015 and 2020 with persistence (built in both; the 2025 and 2030 epochs are
projections and are not used - author), the 2025 composite (Step 29b, full grid rebuilt from the same scenes)
and the 2025 output paths. The fixed log texts of the reused code ("Step 19", "2014") refer to that code.

Outputs:
  2025/candidates_2025.gpkg                         (regenerable, not versioned)
  Tables/29c_ghsl_built_fraction_distribution_2025.csv, Tables/29c_seed_thresholds_2025.csv,
  Tables/29c_threshold_comparison_2025.csv, Tables/29c_candidate_counts_2025.csv
  2025/quicklooks/19_threshold_distributions_2025.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/29c_seeds_2025.py [--overwrite]
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s19 = load("seeds2014", ROOT / "scripts" / "19_seeds_2014.py")
s29b = load("comp2025", ROOT / "scripts" / "29b_composite2025_features.py")
s4 = s19.s4

# ----------------------------------------------------------------------------- 2025 inputs
YEAR = "2025"
s19.YEAR = YEAR
s4.EPOCHS = ("2015", "2020")          # latest GHSL epochs that are not projections; persistence (CLAUDE.md)
s19.E0, s19.E1 = s4.EPOCHS
s19.s18 = s29b.s18                    # build_stack / fetch_on_grid with the 2025 collections
s19.SCENES_CSV = s29b.c3.SCENES_CSV
s4.FEAT_TIF = ROOT / YEAR / "Safaga_feat2025.tif"
s4.CAND_GPKG = ROOT / YEAR / "candidates_2025.gpkg"
s4.QL_DIR = ROOT / YEAR / "quicklooks"
s4.GHSL_CSV = ROOT / "Tables" / "29c_ghsl_built_fraction_distribution_2025.csv"
s4.THRESH_CSV = ROOT / "Tables" / "29c_seed_thresholds_2025.csv"
s4.COMPARE_CSV = ROOT / "Tables" / "29c_threshold_comparison_2025.csv"
s4.COUNTS_CSV = ROOT / "Tables" / "29c_candidate_counts_2025.csv"


def main():
    print(f"Step 29c = Step 19 procedure with the 2025 inputs (GHSL {s19.E0} / {s19.E1}, {s4.rel(s4.FEAT_TIF)})\n")
    s19.main()
    print("\nSTEP 29c COMPLETE (candidate seeds 2025; no thinning, no final samples).")


if __name__ == "__main__":
    main()
