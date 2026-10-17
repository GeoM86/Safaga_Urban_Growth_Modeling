"""Spearman correlations between the 2003 growth drivers after the terrain rule (chapter v3, text of Table 17):
the highest correlation among the five drivers used is 0.77 (distance to urban vs distance to roads), and the
distance to the city centre is not used because of its correlation with the distance to the port (0.971).

Same computation as Step 25 (Pearson correlation of the ranks over the 2003-2014 calibration domain), with the
Step 38 inputs: civilian urban 2003 and roads 2003 outside the terrain mask, and the Step 38 calibration domain.
City centre = centroid of the largest 8-connected civilian urban 2003 component (Step 25 definition).

Run from the project root:  python thesis_figures/driver_correlations.py
Output: thesis_figures/output/driver_correlations_2003_terrain.csv
"""
import csv

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from _chain import OUT_DIR, PIXEL, PX, PY, chain_results, s38

R = chain_results()
u03c = R["U03"] & R["D"]                                    # civilian urban 2003, terrain rule
lab, _ = label(u03c, structure=np.ones((3, 3), bool))
main = int(np.argmax(np.bincount(lab.ravel())[1:])) + 1
cx, cy = PX[lab == main].mean(), PY[lab == main].mean()
drivers = {
    "dist_urban_2003": distance_transform_edt(~u03c) * PIXEL,
    "dist_roads_2003": distance_transform_edt(~R["r03"]) * PIXEL,
    "dist_coast": s38.rd("Drivers/drv2003_dist_coast.tif").astype("float64"),
    "slope": s38.rd("Drivers/drv2003_slope.tif").astype("float64"),
    "dist_centre_2003": np.hypot(PX - cx, PY - cy),
    "dist_port": s38.rd("Drivers/drv2003_dist_port.tif").astype("float64"),
}
dom = R["domain1"]
keys = list(drivers)
ranks = np.array([np.argsort(np.argsort(drivers[k][dom])) for k in keys], dtype="float64")
rho = np.corrcoef(ranks)

out = OUT_DIR / "driver_correlations_2003_terrain.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["driver"] + keys)
    for k, row in zip(keys, rho):
        w.writerow([k] + [round(float(v), 3) for v in row])
print(f"calibration domain {int(dom.sum())} px; city centre x {cx:.0f}, y {cy:.0f}")
for k, row in zip(keys, rho):
    print(f"  {k:<18}" + "".join(f"{v:>8.3f}" for v in row))
used = [k for k in keys if k != "dist_centre_2003"]
pairs = [(abs(rho[keys.index(a), keys.index(b)]), a, b) for i, a in enumerate(used) for b in used[i + 1:]]
top = max(pairs)
print(f"highest |rho| among the drivers used: {top[0]:.3f} ({top[1]} / {top[2]}); "
      f"centre vs port: {rho[keys.index('dist_centre_2003'), keys.index('dist_port')]:.3f}")
print("written:", out)
