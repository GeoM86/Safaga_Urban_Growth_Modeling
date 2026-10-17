"""Shared helpers for the thesis figures and the ArcGIS Pro layers (Step 38 results).

The analysis chain is NOT re-implemented here: scripts/38_terrain_rule_revision.py is loaded as a module and its
run() is executed once with the terrain mask; the result is cached in thesis_figures/output/chain_cache.pkl
(delete the file to recompute).
"""
import importlib.util
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "thesis_figures" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s38 = _load("s38", ROOT / "scripts" / "38_terrain_rule_revision.py")
AOI, CIVIL, PX, PY, B, TH = s38.AOI, s38.CIVIL, s38.PX, s38.PY, s38.B, s38.TH
ZONES, PIXEL = s38.ZONES, s38.PIXEL
EXTENT = (B["xmin"] / 1e3, B["xmax"] / 1e3, B["ymin"] / 1e3, B["ymax"] / 1e3)


def truecolor(year, aoi=None, alpha_out=True):
    """Display stretch of the project quicklooks: per band 2-98 % over the AOI, bands SR_B3, SR_B2, SR_B1."""
    aoi = AOI if aoi is None else aoi
    chans = []
    for nm in ("SR_B3", "SR_B2", "SR_B1"):
        x = s38.band(year, nm)
        lo, hi = np.percentile(x[aoi], 2), np.percentile(x[aoi], 98)
        chans.append(np.clip((x - lo) / (hi - lo), 0, 1))
    if alpha_out:
        chans.append(aoi.astype(float))
    return np.dstack(chans)


def chain_results(log=print):
    """Results of the Step 38 chain with the terrain rule (cached), plus the masks used by the figures."""
    cache = OUT_DIR / "chain_cache.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    massif, hills = s38.terrain_mask()
    R = s38.run(massif | hills, log=log)
    R["rf1"].pop("rf", None)
    R["rf2"].pop("rf", None)
    R["massif"], R["hills"] = massif, hills
    # planned-scenario constraint zones (Step 35 definitions, as in s38.run)
    slope = s38.rd("Drivers/drv2003_slope.tif").astype("float64")
    dist_coast = s38.rd("Drivers/drv2003_dist_coast.tif").astype("float64")
    con = s38.rd("Model/Safaga_Constraints_Planned_2035.tif")
    R["c_slope"] = AOI & (slope > TH["2025"]["T_s"])
    R["c_coast"] = AOI & (dist_coast <= s38.UPA_SETBACK_M)
    R["c_flood"] = AOI & (con != 255) & ((con & 4) > 0)
    pickle.dump(R, open(cache, "wb"))
    return R
