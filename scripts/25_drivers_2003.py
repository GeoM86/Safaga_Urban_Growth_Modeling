"""
Step 25 - Growth drivers from the 2003 state only (approved set, CLAUDE.md; leakage rule 2).

Safaga Urban Growth Modeling (MSc thesis).

  dist_urban_2003   Euclidean distance (m) to the nearest civilian urban pixel of the frozen 2003 map
  dist_roads_2003   Euclidean distance (m) to the nearest R03 road pixel (Step 24, approved rule)
  dist_coast        Euclidean distance (m) to the sea: the 8-connected water bodies of the 2003 composite over
                    the master grid (MNDWI > T_w and SRTM elevation <= E_sea, Step 4 thresholds) that touch the
                    grid edge (open sea; a peninsula reaching the grid edge splits the sea into parts)
  slope             SRTM slope (degrees), the Slope band of feat2003
  dist_centre_2003  Euclidean distance (m) to the centroid of the largest 8-connected civilian urban 2003
                    component (the main city)
  dist_port         Euclidean distance (m) to the main Safaga port (enclosed basin north-east of the city,
                    x 593800, y 2958550; researcher's local knowledge; existed before 2003). The southern
                    mining/phosphate quay is not used (one port driver).
Inputs are the 2003 state only (frozen 2003 map, R03, 2003 composite, SRTM); no 2014/2025 data. Distances
are computed on the whole master grid; values outside the AOI are NoData (-9999). The restricted
special-use area is an internal mask only (civilian urban source; never displayed).

Outputs:
  Drivers/drv2003_<name>.tif (float32, master grid, NoData -9999 outside the AOI)
  Tables/25_drivers_2003_stats.csv, Tables/25_driver_correlations_2003.csv
  2003/quicklooks/25_drivers_2003.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/25_drivers_2003.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path

import ee
import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt, label

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s4 = load("seeds2003", ROOT / "scripts" / "04_urban_seeds_2003.py")
s24 = load("growth2003_2014", ROOT / "scripts" / "24_roads_growth_2003_2014.py")
c3 = s24.c3
MAP_2003 = ROOT / "2003" / "Safaga_Urban_2003_Final.tif"
R03_TIF = ROOT / "Drivers" / "Safaga_roads_2003.tif"
DOMAIN_TIF = ROOT / "Model" / "Safaga_CalibDomain_2003_2014.tif"
FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
OUT = {n: ROOT / "Drivers" / f"drv2003_{n}.tif" for n in
       ("dist_urban_2003", "dist_roads_2003", "dist_coast", "slope", "dist_centre_2003", "dist_port")}
PORT = (593800.0, 2958550.0)          # main Safaga port (researcher's local knowledge)
STATS_CSV = ROOT / "Tables" / "25_drivers_2003_stats.csv"
CORR_CSV = ROOT / "Tables" / "25_driver_correlations_2003.csv"
QL_PNG = ROOT / "2003" / "quicklooks" / "25_drivers_2003.png"
PIXEL, NODATA = 30, -9999.0
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"


def main():
    parser = argparse.ArgumentParser(description="Step 25: drivers from the 2003 state.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    with rasterio.open(MAP_2003) as src:
        m03 = src.read(1)
    aoi_mask = m03 != 255
    with rasterio.open(R03_TIF) as src:
        r03 = src.read(1) == 1
    with rasterio.open(DOMAIN_TIF) as src:
        domain = src.read(1) == 1
    with rasterio.open(FEAT_TIF) as src:
        feat = src.read()
        names = list(src.descriptions)
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    restricted = np.zeros(aoi_mask.shape, bool)
    for rb in s24.RESTRICTED_BOXES:
        restricted |= (px >= rb[0]) & (px <= rb[1]) & (py >= rb[2]) & (py <= rb[3])
    u03c = (m03 == 1) & aoi_mask & ~restricted
    print("[1/4] Inputs: frozen 2003 map (civilian urban), R03, 2003 composite, SRTM - 2003 state only")

    print("\n[2/4] Sea mask from the 2003 composite over the master grid (Step 4 thresholds)")
    th = {r["parameter"]: float(r["value"]) for r in csv.DictReader(open(THRESH_CSV, encoding="utf-8"))
          if r["parameter"] in ("T_w", "E_sea")}
    try:
        ee.Initialize(project=c3.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        c3.stop(f"Earth Engine initialization failed: {exc}")
    with contextlib.redirect_stdout(io.StringIO()):
        full = s4.full_grid_composite(grid, feat, aoi_mask)
    water = (full["MNDWI"] > th["T_w"]) & (full["Elevation"] <= th["E_sea"])
    lab, n = label(water, structure=np.ones((3, 3), bool))
    edge = set(np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])).tolist()) - {0}
    sea = np.isin(lab, sorted(edge))
    print(f"  water components: {n}; sea = the {len(edge)} touching the grid edge ({sea.sum():,} px, "
          f"{sea.sum() * 900 / 1e6:.1f} km2); inland water left out: {int((water & ~sea).sum())} px")

    print("\n[3/4] Drivers")
    lab_u, _ = label(u03c, structure=np.ones((3, 3), bool))
    main_id = int(np.argmax(np.bincount(lab_u.ravel())[1:])) + 1
    cx, cy = px[lab_u == main_id].mean(), py[lab_u == main_id].mean()
    print(f"  urban centre 2003 = centroid of the largest civilian urban component "
          f"({int((lab_u == main_id).sum()):,} px): x {cx:.0f}, y {cy:.0f}")
    drivers = {"dist_urban_2003": distance_transform_edt(~u03c) * PIXEL,
               "dist_roads_2003": distance_transform_edt(~r03) * PIXEL,
               "dist_coast": distance_transform_edt(~sea) * PIXEL,
               "slope": feat[names.index("Slope")].astype("float64"),
               "dist_centre_2003": np.hypot(px - cx, py - cy),
               "dist_port": np.hypot(px - PORT[0], py - PORT[1])}
    tags = {"SOURCE": "2003 state only (frozen 2003 map, R03, 2003 composite, SRTM); CLAUDE.md driver set",
            "SCRIPT": "scripts/25_drivers_2003.py"}
    stats = []
    for name, arr in drivers.items():
        out = np.where(aoi_mask, arr, NODATA).astype("float32")[None]
        c3.write_raster_guarded(OUT[name], out, [name], "float32", NODATA, grid,
                                {**tags, "DRIVER": name, "UNIT": "degrees" if name == "slope" else "m"}, args.overwrite)
        with contextlib.redirect_stdout(io.StringIO()):
            back = c3.check_export(OUT[name], [name], "float32", NODATA, grid, aoi_mask)[0]
        ok = np.allclose(back[aoi_mask], arr[aoi_mask], atol=1e-3)
        print(f"    {'PASS' if ok else 'FAIL'}  grid check: {c3.rel(OUT[name])}")
        if not ok:
            c3.stop(f"Check failed for {c3.rel(OUT[name])}.")
        v = arr[domain]
        stats.append([name, "degrees" if name == "slope" else "m", round(float(v.min()), 2),
                      *(round(float(np.percentile(v, q)), 2) for q in (2, 50, 98)), round(float(v.max()), 2)])
    print(f"  {'driver':<18}{'unit':>8}{'min':>10}{'p2':>10}{'median':>10}{'p98':>10}{'max':>10}  (calibration domain)")
    for r in stats:
        print(f"  {r[0]:<18}{r[1]:>8}" + "".join(f"{v:>10}" for v in r[2:]))
    c3.write_bytes_guarded(STATS_CSV, c3.csv_bytes(["driver", "unit", "min", "p2", "median", "p98", "max"], stats),
                           args.overwrite)
    keys = list(drivers)
    ranks = np.array([np.argsort(np.argsort(drivers[k][domain])) for k in keys], dtype="float64")
    rho = np.corrcoef(ranks)
    print("  Spearman correlations (calibration domain):")
    for k, row in zip(keys, rho):
        print(f"    {k:<18}" + "".join(f"{v:>8.2f}" for v in row))
    c3.write_bytes_guarded(CORR_CSV, c3.csv_bytes(["driver"] + keys, [[k] + [round(float(v), 3) for v in row]
                                                                     for k, row in zip(keys, rho)]), args.overwrite)

    print("\n[4/4] Quicklook")
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(1, len(keys), figsize=(17, 8.6), dpi=130, facecolor=SURFACE)
    for ax, k in zip(axes, keys):
        v = np.ma.masked_where(~aoi_mask, drivers[k] / (1 if k == "slope" else 1000))
        im = ax.imshow(v, extent=extent, cmap="Blues_r" if k != "slope" else "Greys", interpolation="nearest")
        ex, ey = aoi.exterior.xy
        ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=INK, lw=0.5)
        ax.set_title(f"{k}\n({'degrees' if k == 'slope' else 'km'})", loc="left", color=INK, fontsize=8.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.03)
        cb.ax.tick_params(labelsize=7, colors=MUTED)
    fig.suptitle("Safaga - growth drivers from the 2003 state", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    c3.write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 25 COMPLETE (6 drivers, 2003 state; no modelling).")


if __name__ == "__main__":
    main()
