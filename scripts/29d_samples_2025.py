"""
Step 29d - Training samples for 2025 (the Step 20 procedure re-run with the 2025 inputs; CLAUDE.md consistency
rule and 2025 plan).

Safaga Urban Growth Modeling (MSc thesis).

scripts/20_samples_2014.py (Step 5 logic: desert split by albedo Otsu, urban spectral envelope, thinning >= 90 m,
urban 250 by zone in proportion to the GHSL built-up share, non-urban total = urban total, 1-km blocks in 5
folds; Step 8 logic: gravel-plain stratum) is run unchanged; only its inputs are set here: the Step 29c
candidates, thresholds and GHSL epochs 2015 / 2020, the 2025 composite and the 2025 output paths. No model
output is used. The fixed log texts of the reused code ("Step 20", "2014") refer to that code.

Outputs:
  Tables/29d_samples_2025.csv, 2025/samples_2025.gpkg, Tables/29d_sample_allocation_2025.csv,
  Tables/29d_folds_2025.csv, Tables/29d_separability_2025.csv,
  Tables/29d_gravel_samples_2025.csv, 2025/samples_2025_gravel.gpkg

Run:  C:/Users/DELL/anaconda3/python.exe scripts/29d_samples_2025.py [--overwrite]
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s20 = load("samples2014", ROOT / "scripts" / "20_samples_2014.py")
s29c = load("seeds2025", ROOT / "scripts" / "29c_seeds_2025.py")
s5 = s20.s5

# ----------------------------------------------------------------------------- 2025 inputs
YEAR = "2025"
s20.YEAR = YEAR
s20.s19, s20.s4 = s29c.s19, s29c.s4    # 2025 candidates, thresholds, GHSL 2015 / 2020, full-grid composite
s5.CAND_GPKG = s29c.s4.CAND_GPKG
s5.FEAT_TIF = s29c.s4.FEAT_TIF
s5.SAMPLES_CSV = ROOT / "Tables" / "29d_samples_2025.csv"
s5.SAMPLES_GPKG = ROOT / YEAR / "samples_2025.gpkg"
s5.ALLOC_CSV = ROOT / "Tables" / "29d_sample_allocation_2025.csv"
s5.FOLDS_CSV = ROOT / "Tables" / "29d_folds_2025.csv"
s5.SEP_CSV = ROOT / "Tables" / "29d_separability_2025.csv"
s20.GRAVEL_CSV = ROOT / "Tables" / "29d_gravel_samples_2025.csv"
s20.GRAVEL_GPKG = ROOT / YEAR / "samples_2025_gravel.gpkg"


def main():
    print(f"Step 29d = Step 20 procedure with the 2025 inputs ({s29c.s4.rel(s5.CAND_GPKG)}, GHSL "
          f"{s29c.s19.E0} / {s29c.s19.E1})\n")
    s20.main()
    print("\nSTEP 29d COMPLETE (samples 2025; the grey plain and the review follow in Step 29e).")


if __name__ == "__main__":
    main()
