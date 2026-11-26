"""
Step 59 - Step 38 (terrain-rule) chain arrays for the thesis figures (THESIS VERSION DECISION, CLAUDE.md 2026-11-15).

Re-runs the Step 38 chain once (scripts/38_terrain_rule_revision.py, unchanged), checks that it reproduces the Step 38 rasters
(growth 2003-2014, observed growth 2014-2025, predicted 2025 RF-CA) pixel-identically and saves the arrays the figures need to
Revision_TerrainRule/figures/chain38_cache.pkl (derived file; delete it to recompute). Figures 5-4, 5-5 and 5-6 (scripts 60-62)
load it with load_chain38().

Run:  C:/Users/DELL/anaconda3/python.exe scripts/59_chain38_cache.py
"""
import importlib.util
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "Revision_TerrainRule" / "figures" / "chain38_cache.pkl"
KEYS = ("growth1", "obs2", "dom2", "new_pred", "u_pred", "U03", "U14", "U25")


def load_s38():
    spec = importlib.util.spec_from_file_location("s38", ROOT / "scripts" / "38_terrain_rule_revision.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build():
    s38 = load_s38()
    massif, hills = s38.terrain_mask()
    R = s38.run(massif | hills)
    for key, fn in (("growth1", "Safaga_Growth_2003_2014_terrain.tif"), ("obs2", "Safaga_Growth_2014_2025_terrain.tif"),
                    ("u_pred", "Safaga_Predicted_2025_terrain.tif")):
        nd = int(((R[key] & s38.AOI) != (s38.rd(f"Revision_TerrainRule/{fn}") == 1)).sum())
        print(f"  {'PASS' if nd == 0 else 'FAIL'}  {key} vs {fn} ({nd} px differ)")
        if nd:
            raise SystemExit("the Step 38 chain is not reproduced; no cache written")
    C = {k: np.asarray(R[k], bool) for k in KEYS}
    C["prob1"] = np.asarray(R["rf1"]["prob"], "float32")                 # RF growth probability 2003-2014 (2003 state)
    C["validation_full_RF-CA"] = {k: R["val"][i][2][k] for i in range(len(R["val"]))
                                  if R["val"][i][0] == "full domain" and R["val"][i][1] == "RF-CA"
                                  for k in ("hits", "misses", "false_alarms", "FoM")}
    CACHE.parent.mkdir(exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(C, f)
    print(f"  saved {CACHE.relative_to(ROOT).as_posix()}")
    return C


def load_chain38():
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    return build()


if __name__ == "__main__":
    C = build()
    print({k: int(C[k].sum()) for k in ("growth1", "obs2", "new_pred")}, C["validation_full_RF-CA"])
