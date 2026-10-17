"""
Step 28 - Predicted 2025 with the frozen RF-CA model (2014 state only; NO 2025 data; approved design, CLAUDE.md).

Safaga Urban Growth Modeling (MSc thesis).

  Frozen model (Steps 26, 27, 27b): the Step 26 RF, refitted from the Step 26 samples in their stored order, must
  reproduce Model/Safaga_PRF_2003_2014.tif exactly before it is used (no retraining); CA N 3, alpha 0,
  epsilon 0, AOI-wide demand, 11 annual iterations, ties broken by pixel index (Step 27 allocation).
  Start: the frozen 2014 map (direct observation, 15.94 km2). Drivers in the 2014 state with the Step 25
  definitions: dist_urban_2014 (civilian urban 2014) and dist_roads_2014 (R14, Step 24 rule) are recomputed;
  dist_coast, slope and dist_port are static (Step 25 files unchanged).
  Eligible: civilian, not urban 2014 (R14 pixels are urban in the 2014 map), not water (2014 composite:
  MNDWI > T_w and SRTM elevation <= E_sea, Step 19 thresholds).
  Demand (BAU, linear): the 2003-2014 civilian growth rate, 6,125 px / 11 years = 556.8 px/yr, x 11 years
  (2014 -> 2025) = 6,125 px (5.51 km2).
  Predicted 2025 = urban 2014 (persistence) OR the simulated civilian growth.
  Validation reference: P_RF only = urban 2014 OR the top 6,125 eligible cells by P_RF (ties by pixel index).
  Both maps are frozen (STATUS tag; SHA-256 in the table) and committed before any 2025 imagery is accessed.

Outputs:
  Drivers/drv2014_dist_urban_2014.tif, Drivers/drv2014_dist_roads_2014.tif
  Model/Safaga_PRF_2014_2025.tif, Model/Safaga_Eligible_2014_2025.tif
  2025/Safaga_Urban_2025_Predicted.tif (FROZEN), Model/Safaga_Predicted_2025_PRFonly.tif (FROZEN reference)
  Tables/28_predicted_2025_summary.csv
  2025/quicklooks/28_predicted_2025.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/28_predicted_2025.py [--overwrite]
"""

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import ee
import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt
from sklearn.ensemble import RandomForestClassifier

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
s24, s26, c3 = s27.s24, s27.s26, s27.c3
THRESH14_CSV = ROOT / "Tables" / "19_seed_thresholds_2014.csv"
DRV14_TIF = {"dist_urban_2014": ROOT / "Drivers" / "drv2014_dist_urban_2014.tif",
             "dist_roads_2014": ROOT / "Drivers" / "drv2014_dist_roads_2014.tif",
             "dist_coast": s26.DRV_TIF["dist_coast"], "slope": s26.DRV_TIF["slope"],
             "dist_port": s26.DRV_TIF["dist_port"]}          # same column order as the Step 26 RF
PRF14_TIF = ROOT / "Model" / "Safaga_PRF_2014_2025.tif"
ELIG14_TIF = ROOT / "Model" / "Safaga_Eligible_2014_2025.tif"
PRED_TIF = ROOT / "2025" / "Safaga_Urban_2025_Predicted.tif"
REF_TIF = ROOT / "Model" / "Safaga_Predicted_2025_PRFonly.tif"
SUM_CSV = ROOT / "Tables" / "28_predicted_2025_summary.csv"
QL_PNG = ROOT / "2025" / "quicklooks" / "28_predicted_2025.png"
PIXEL, NODATA, URBAN_NODATA, YEARS_AHEAD = 30, -9999.0, 255, 11
N, ALPHA, EPSILON, SEED = s27b.N, s27b.ALPHA, s27b.EPSILON, s27b.SEED
RATE = s27.DEMAND / s27.YEARS                       # 2003-2014 civilian growth rate (px/yr)
DEMAND = round(RATE * YEARS_AHEAD)                  # BAU, linear: 2014 -> 2025
BOTH_C, CA_C, REF_C = "#2a78d6", "#eb6834", "#7a1fa2"


def rd(path):
    with rasterio.open(path) as src:
        return src.read(1)


def km2(m):
    return round(float(m.sum()) * 900 / 1e6, 4)


def main():
    parser = argparse.ArgumentParser(description="Step 28: Predicted 2025 (frozen RF-CA, 2014 state).")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    if DEMAND != s27.DEMAND or YEARS_AHEAD != s27.YEARS:
        c3.stop("The BAU demand must equal the Step 27 allocation constants (6,125 px over 11 iterations).")
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    m14 = rd(s27.MAP14)
    aoi_mask = m14 != URBAN_NODATA
    if not np.array_equal(aoi_mask, rd(s27.MAP03) != URBAN_NODATA):
        c3.stop("The AOI masks of the frozen 2003 and 2014 maps differ.")
    u14 = (m14 == 1) & aoi_mask
    r14 = rd(s27.R14_TIF) == 1
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    restricted = np.zeros(aoi_mask.shape, bool)
    for box in s24.RESTRICTED_BOXES:
        restricted |= (px >= box[0]) & (px <= box[1]) & (py >= box[2]) & (py <= box[3])
    civil = aoi_mask & ~restricted

    print("[1/6] Frozen Step 26 RF: refit from the stored samples, then reproduce Safaga_PRF_2003_2014.tif")
    with open(s26.SAMPLES_CSV, encoding="utf-8") as f:
        smp = list(csv.DictReader(f))
    rows = np.array([int(r["row"]) for r in smp])
    cols = np.array([int(r["col"]) for r in smp])
    y = np.array([int(r["growth"]) for r in smp])
    x03 = np.stack([rd(s26.DRV_TIF[d]).astype("float64") for d in s26.DRIVERS], axis=-1)
    rf = RandomForestClassifier(**s26.RF_PARAMS).fit(x03[rows, cols], y)
    p03 = np.full(aoi_mask.shape, NODATA, "float32")
    p03[aoi_mask] = rf.predict_proba(x03[aoi_mask])[:, 1].astype("float32")
    ref03 = rd(s26.PRF_TIF)
    same = bool(np.array_equal(p03, ref03))
    diff = float(np.abs(p03[aoi_mask].astype("float64") - ref03[aoi_mask]).max())
    print(f"  samples {y.size:,} ({int(y.sum()):,} growth / {int((y == 0).sum()):,} no growth); identical to "
          f"{c3.rel(s26.PRF_TIF)}: {same} (max abs difference {diff:.1e})")
    if not same:
        c3.stop("The refitted RF does not reproduce Safaga_PRF_2003_2014.tif; nothing written.")

    print("\n[2/6] Drivers in the 2014 state (Step 25 definitions; dynamic recomputed, static unchanged)")
    dyn = {"dist_urban_2014": distance_transform_edt(~(u14 & civil)) * PIXEL,
           "dist_roads_2014": distance_transform_edt(~r14) * PIXEL}
    tags = {"SOURCE": "2014 state: frozen 2014 map (civilian urban) / R14 (Step 24 rule); Step 25 definitions",
            "SCRIPT": "scripts/28_predicted_2025.py"}
    for name, arr in dyn.items():
        c3.write_raster_guarded(DRV14_TIF[name], np.where(aoi_mask, arr, NODATA).astype("float32")[None], [name],
                                "float32", NODATA, grid, {**tags, "DRIVER": name, "UNIT": "m"}, args.overwrite)
        with contextlib.redirect_stdout(io.StringIO()):
            back = c3.check_export(DRV14_TIF[name], [name], "float32", NODATA, grid, aoi_mask)[0]
        if not np.allclose(back[aoi_mask], arr[aoi_mask], atol=1e-3):
            c3.stop(f"Check failed for {c3.rel(DRV14_TIF[name])}.")
        print(f"    PASS  grid check: {c3.rel(DRV14_TIF[name])}")
    for name in ("dist_coast", "slope", "dist_port"):
        print(f"  static (unchanged): {c3.rel(DRV14_TIF[name])}")

    print("\n[3/6] P_RF in the 2014 state (frozen RF) and eligible cells 2014 -> 2025")
    x14 = np.stack([rd(DRV14_TIF[d]).astype("float64") for d in DRV14_TIF], axis=-1)   # values as stored
    p14 = np.full(aoi_mask.shape, NODATA, "float32")
    p14[aoi_mask] = rf.predict_proba(x14[aoi_mask])[:, 1].astype("float32")
    with rasterio.open(s27.FEAT14) as src:
        feat14, names14 = src.read(), list(src.descriptions)
    th14 = {r["parameter"]: float(r["value"]) for r in csv.DictReader(open(THRESH14_CSV, encoding="utf-8"))
            if r["parameter"] in ("T_w", "E_sea")}
    water14 = aoi_mask & (feat14[names14.index("MNDWI")] > th14["T_w"]) & (feat14[names14.index("Elevation")] <= th14["E_sea"])
    elig14 = civil & ~u14 & ~water14
    c3.write_raster_guarded(PRF14_TIF, p14[None], ["P_RF"], "float32", NODATA, grid,
                            {"MODEL": f"Step 26 RF (frozen) {s26.RF_PARAMS}", "DRIVERS": ", ".join(DRV14_TIF),
                             "NOTE": "2014 state; balanced sampling inflates the probabilities; the CA allocates by rank",
                             "SCRIPT": "scripts/28_predicted_2025.py"}, args.overwrite)
    c3.write_raster_guarded(ELIG14_TIF, np.where(aoi_mask, elig14.astype("uint8"), URBAN_NODATA)[None], ["eligible"],
                            "uint8", URBAN_NODATA, grid,
                            {"DEFINITION": "civilian AND NOT U14 AND NOT water (2014 composite, Step 19 thresholds)",
                             "SCRIPT": "scripts/28_predicted_2025.py"}, args.overwrite)
    for path, nm, dt, nd in ((PRF14_TIF, "P_RF", "float32", NODATA), (ELIG14_TIF, "eligible", "uint8", URBAN_NODATA)):
        with contextlib.redirect_stdout(io.StringIO()):
            c3.check_export(path, [nm], dt, nd, grid, aoi_mask)
        print(f"    PASS  grid check: {c3.rel(path)}")
    print(f"  eligible {int(elig14.sum()):,} px (water excluded: {int((civil & ~u14 & water14).sum())} px; "
          f"T_w {th14['T_w']}, E_sea {th14['E_sea']} m)")
    xt = x03[rows, cols]
    for j, d in enumerate(DRV14_TIF):
        v = x14[elig14][:, j]
        out = float(((v < xt[:, j].min()) | (v > xt[:, j].max())).mean() * 100)
        print(f"  {d:<16} eligible median {np.median(v):>9.1f} (2003 state: {np.median(x03[s27b.rd(s26.ELIG_TIF) == 1][:, j]):>9.1f}); "
              f"outside the training range {out:.2f}%")

    print(f"\n[4/6] RF-CA 2014 -> 2025 (N {N}, alpha {ALPHA}, epsilon {EPSILON}; demand {DEMAND:,} px = {RATE:.1f} px/yr "
          f"x {YEARS_AHEAD}) and the P_RF-only reference")
    prob = np.where(aoi_mask, rd(PRF14_TIF), 0.0).astype("float64")       # read back from the file, as in Step 27
    u_pred, tie = s27b.allocate(u14, prob, elig14, np.zeros(aoi_mask.shape, np.int8), [DEMAND], N, ALPHA, EPSILON, SEED)
    if not np.array_equal(u_pred, s27.simulate(u14, prob, elig14, N, ALPHA, EPSILON, SEED)):
        c3.stop("Allocation differs from the Step 27 simulate().")
    tp = np.where(elig14, prob, -np.inf).ravel()
    top = np.zeros(tp.size, bool)
    top[np.lexsort((np.arange(tp.size), -tp))[:DEMAND]] = True
    u_ref = u14 | top.reshape(aoi_mask.shape)
    new, new_ref = u_pred & ~u14, u_ref & ~u14
    for nm, g in (("RF-CA", new), ("P_RF only", new_ref)):
        ok = int(g.sum()) == DEMAND and not (g & ~elig14).any()
        print(f"    {'PASS' if ok else 'FAIL'}  {nm}: {int(g.sum()):,} new urban cells, all eligible")
        if not ok:
            c3.stop(f"{nm}: demand not met or non-eligible cells allocated.")
    print(f"  RF-CA cells allocated with TP = 0 (pixel-index tie-break): {int(tie.sum())}; growth cells common to both: "
          f"{int((new & new_ref).sum()):,} ({100 * (new & new_ref).sum() / DEMAND:.1f}%)")

    print("\n[5/6] Freeze the predicted maps (automatic checks)")
    PRED_TIF.parent.mkdir(exist_ok=True)
    common = {"START": "2014/Safaga_Urban_2014_Final.tif (frozen)",
              "DEMAND": f"{DEMAND} px civilian growth 2014-2025 = {RATE:.1f} px/yr (2003-2014 civilian rate) x "
                        f"{YEARS_AHEAD} years (BAU, linear)",
              "DRIVERS": "dist_urban_2014, dist_roads_2014 (2014 state); dist_coast, slope, dist_port (static)",
              "LEAKAGE": "no 2025 data used; frozen and committed before any 2025 imagery was accessed",
              "SCRIPT": "scripts/28_predicted_2025.py"}
    maps = ((PRED_TIF, u_pred, {"STATUS": "FROZEN - Predicted 2025 (RF-CA)",
                                "MODEL": f"Step 26 RF + CA N {N}, alpha {ALPHA}, epsilon {EPSILON}, AOI-wide demand"}),
            (REF_TIF, u_ref, {"STATUS": "FROZEN - validation reference (P_RF only)",
                              "MODEL": f"Step 26 RF only: top {DEMAND} eligible cells by P_RF (ties by pixel index)"}))
    sha = {}
    for path, u, t in maps:
        c3.write_raster_guarded(path, np.where(aoi_mask, u.astype("uint8"), URBAN_NODATA)[None], ["urban"], "uint8",
                                URBAN_NODATA, grid, {**common, **t}, args.overwrite)
        arr = c3.check_export(path, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
        ok = np.array_equal(arr == 1, u) and set(np.unique(arr[aoi_mask]).tolist()) <= {0, 1}
        print(f"    {'PASS' if ok else 'FAIL'}  values {{0, 1}} inside the AOI; identical to the simulation")
        if not ok:
            c3.stop(f"{c3.rel(path)}: values or pixels differ from the simulation.")
        sha[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"    SHA-256 {sha[path]}")

    print("\n[6/6] Areas (pixel count x 900 m2; ee.Image.pixelArea() cross-check), table and quicklook")
    try:
        ee.Initialize(project=c3.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        c3.stop(f"Earth Engine initialization failed: {exc}")
    with contextlib.redirect_stdout(io.StringIO()):
        parea = c3.fetch_on_grid(ee.Image.pixelArea().toFloat(), grid)[0]
    zones = [(z, (py >= lo) & (py < hi)) for z, lo, hi in s24.ZONES]
    out = [["Step 26 RF refit identical to Model/Safaga_PRF_2003_2014.tif", "", same, same],
           ["eligible cells 2014 -> 2025 (civilian, not urban 2014, not water 2014)", "px", int(elig14.sum()),
            int(elig14.sum())],
           ["urban 2014 (start), total", "km2", km2(u14), km2(u14)],
           ["urban 2014 (start), civilian", "km2", km2(u14 & civil), km2(u14 & civil)],
           ["demand: civilian growth 2014 -> 2025 (BAU, linear)", "px", DEMAND, DEMAND],
           ["demand rate (2003-2014 civilian rate)", "px/yr", round(RATE, 1), round(RATE, 1)]]
    out += [[f"predicted growth {z}", "px", int((new & zm).sum()), int((new_ref & zm).sum())] for z, zm in zones]
    out += [["growth cells allocated with TP = 0 (pixel-index tie-break)", "px", int(tie.sum()), ""],
            ["growth cells common to both predictions", "px", int((new & new_ref).sum()), int((new & new_ref).sum())],
            ["urban 2025 predicted, total (pixel count x 900 m2)", "km2", km2(u_pred), km2(u_ref)],
            ["urban 2025 predicted, total (ee.Image.pixelArea)", "km2", round(float(parea[u_pred].sum()) / 1e6, 4),
             round(float(parea[u_ref].sum()) / 1e6, 4)],
            ["urban 2025 predicted, civilian", "km2", km2(u_pred & civil), km2(u_ref & civil)],
            ["change 2014 -> 2025, total", "%", round(100 * (km2(u_pred) - km2(u14)) / km2(u14), 1),
             round(100 * (km2(u_ref) - km2(u14)) / km2(u14), 1)],
            ["frozen map", "", c3.rel(PRED_TIF), c3.rel(REF_TIF)],
            ["SHA-256 of the frozen map", "", sha[PRED_TIF], sha[REF_TIF]]]
    print(f"  {'item':<72}{'RF-CA':>14}{'P_RF only':>14}")
    for r in out[:-2]:
        print(f"  {r[0] + (' (' + r[1] + ')' if r[1] else ''):<72}{str(r[2]):>14}{str(r[3]):>14}")
    c3.write_bytes_guarded(SUM_CSV, c3.csv_bytes(["item", "unit", "RF_CA_predicted_2025", "PRF_only_reference_2025"],
                                                 out), args.overwrite)

    with rasterio.open(s27.FEAT14) as src:
        f3 = src.read([3, 2, 1]).astype("float64")
    rgb = np.dstack([np.clip((x - np.percentile(x[aoi_mask], 2)) / (np.percentile(x[aoi_mask], 98) - np.percentile(x[aoi_mask], 2)),
                             0, 1) for x in f3] + [aoi_mask.astype(float)])
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    nr, nc = np.nonzero(aoi_mask & (py >= 2962000.0))
    zooms = (("Whole AOI", extent), ("City and the plains", (587.6, 595.3, 2955.6, 2962.4)),
             ("South", (591.4, 594.4, 2952.0, 2957.0)),
             ("North-resorts zone", ((b["xmin"] + nc.min() * PIXEL) / 1e3 - 0.2, (b["xmin"] + (nc.max() + 1) * PIXEL) / 1e3 + 0.2,
                                     2962.0, (b["ymax"] - nr.min() * PIXEL) / 1e3 + 0.1)))
    lays = [(u14 & civil, s27.OLD_C, 0.7, f"urban 2014 (start, civilian; {km2(u14 & civil):.2f} km2)"),
            (new & new_ref, BOTH_C, 0.95, f"growth in both predictions ({int((new & new_ref).sum()):,} px)"),
            (new & ~new_ref, CA_C, 0.95, f"growth RF-CA only ({int((new & ~new_ref).sum()):,} px)"),
            (new_ref & ~new, REF_C, 0.95, f"growth P_RF only ({int((new_ref & ~new).sum()):,} px)")]
    ov = np.zeros(aoi_mask.shape + (4,))
    for m, col, a, _ in lays:
        ov[m] = matplotlib.colors.to_rgba(col, a)
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    ex, ey = aoi.exterior.xy
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(1, 5, figsize=(22, 8.6), dpi=140, facecolor=s27.SURFACE,
                             gridspec_kw={"width_ratios": [0.62, 0.62, 1, 0.9, 1]})
    axes[0].set_facecolor("#e6e5e0")
    im = axes[0].imshow(np.ma.masked_where(~elig14, p14), extent=extent, cmap="viridis", vmin=0, vmax=1,
                        interpolation="nearest")
    axes[0].set_title("P_RF, 2014 state\n(eligible cells; grey = not eligible)", loc="left", color=s27.INK, fontsize=9,
                      fontweight="bold")
    fig.colorbar(im, ax=axes[0], orientation="horizontal", fraction=0.04, pad=0.05).ax.tick_params(labelsize=7)
    for ax, (zname, (zx0, zx1, zy0, zy1)) in zip(axes[1:], zooms):
        ax.imshow(rgb, extent=extent, interpolation="nearest")
        ax.imshow(ov, extent=extent, interpolation="nearest")
        ax.set_xlim(zx0, zx1)
        ax.set_ylim(zy0, zy1)
        ax.set_title(zname, loc="left", color=s27.INK, fontsize=9, fontweight="bold")
    for ax in axes:
        ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=s27.INK, lw=0.6)
        ax.tick_params(labelsize=7, colors=s27.MUTED)
    axes[0].set_xlim(extent[0], extent[1])
    axes[0].set_ylim(extent[2], extent[3])
    fig.legend(handles=[Patch(color=c, alpha=a, label=lab) for _, c, a, lab in lays], loc="lower left",
               bbox_to_anchor=(0.01, -0.02), frameon=False, ncol=4, labelcolor=s27.INK2)
    fig.suptitle(f"Safaga Predicted 2025 (frozen RF-CA, N {N}, alpha {ALPHA}, epsilon {EPSILON}; BAU demand {DEMAND:,} px) "
                 f"vs the P_RF-only reference. Background: 2014 Landsat composite (no 2025 data)",
                 x=0.01, ha="left", color=s27.INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    QL_PNG.parent.mkdir(exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=s27.SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    c3.write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 28 COMPLETE: Predicted 2025 written and frozen (commit before any 2025 imagery).")


if __name__ == "__main__":
    main()
