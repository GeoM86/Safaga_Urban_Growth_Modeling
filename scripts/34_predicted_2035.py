"""
Step 34 - Predicted 2035 (BAU) with the recalibrated RF-CA (PRE-REGISTERED design, CLAUDE.md; same design as
Step 28).

Safaga Urban Growth Modeling (MSc thesis).

  The Step 33 RF, refitted from its stored samples, must reproduce Model/Safaga_PRF_2014_2025_recal.tif before it
  is used (no retraining). Start: the frozen 2025 map. Drivers in the 2025 state with the Step 25 definitions:
  dist_urban_2025 (civilian urban 2025) and dist_roads_2025 (R25, Step 32) recomputed; dist_coast, slope and
  dist_port static (Step 25 files). Eligible: civilian, not urban 2025, not water (2025 composite, Step 29c
  thresholds). Demand (BAU, linear): the observed 2014-2025 rate (observed growth in the Step 32 domain / 11 years)
  x 10 years, over 10 annual iterations; the Step 33 selected CA parameters (alpha > 0: replicate seed 42).
  Predicted 2035 = urban 2025 (persistence) OR the simulated civilian growth.

Outputs:
  Drivers/drv2025_dist_urban_2025.tif, Drivers/drv2025_dist_roads_2025.tif, Model/Safaga_Eligible_2025_2035.tif
  2035/Safaga_GrowthProbability_2025_2035.tif, 2035/Safaga_Urban_2035_Predicted.tif
  Tables/34_predicted_2035_summary.csv, 2035/quicklooks/34_predicted_2035.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/34_predicted_2035.py [--overwrite]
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


s33 = load("recal2014_2025", ROOT / "scripts" / "33_recalibration_2014_2025.py")
s27, s26, s24, c3 = s33.s27, s33.s26, s33.s24, s33.c3
FEAT25 = ROOT / "2025" / "Safaga_feat2025.tif"
THRESH25_CSV = ROOT / "Tables" / "29c_seed_thresholds_2025.csv"
DRV25_TIF = {"dist_urban_2025": ROOT / "Drivers" / "drv2025_dist_urban_2025.tif",
             "dist_roads_2025": ROOT / "Drivers" / "drv2025_dist_roads_2025.tif",
             "dist_coast": s26.DRV_TIF["dist_coast"], "slope": s26.DRV_TIF["slope"],
             "dist_port": s26.DRV_TIF["dist_port"]}       # same column order as the Step 33 RF
ELIG_TIF = ROOT / "Model" / "Safaga_Eligible_2025_2035.tif"
PROB_TIF = ROOT / "2035" / "Safaga_GrowthProbability_2025_2035.tif"
PRED_TIF = ROOT / "2035" / "Safaga_Urban_2035_Predicted.tif"
SUM_CSV = ROOT / "Tables" / "34_predicted_2035_summary.csv"
QL_PNG = ROOT / "2035" / "quicklooks" / "34_predicted_2035.png"
PIXEL, NODATA, URBAN_NODATA, YEARS_PAST, YEARS_AHEAD, SEED = 30, -9999.0, 255, 11, 10, 42
NEW_C = "#eb6834"


def rd(path):
    with rasterio.open(path) as src:
        return src.read(1)


def km2(m):
    return round(float(m.sum()) * 900 / 1e6, 4)


def main():
    parser = argparse.ArgumentParser(description="Step 34: Predicted 2035 (BAU).")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    m25 = rd(s33.MAP25)
    aoi_mask = m25 != URBAN_NODATA
    u25 = (m25 == 1) & aoi_mask
    r25 = rd(s33.R25_TIF) == 1
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    restricted = np.zeros(aoi_mask.shape, bool)
    for box in s24.RESTRICTED_BOXES:
        restricted |= (px >= box[0]) & (px <= box[1]) & (py >= box[2]) & (py <= box[3])
    civil = aoi_mask & ~restricted

    print("[1/6] Recalibrated RF (Step 33): refit from the stored samples, reproduce its P_RF map")
    with open(s33.SAMPLES_CSV, encoding="utf-8") as f:
        smp = list(csv.DictReader(f))
    rows, cols = np.array([int(r["row"]) for r in smp]), np.array([int(r["col"]) for r in smp])
    y = np.array([int(r["growth"]) for r in smp])
    x14 = np.stack([rd(p).astype("float64") for p in s33.DRIVERS.values()], axis=-1)
    rf = RandomForestClassifier(**s26.RF_PARAMS).fit(x14[rows, cols], y)
    p14 = np.full(aoi_mask.shape, NODATA, "float32")
    p14[aoi_mask] = rf.predict_proba(x14[aoi_mask])[:, 1].astype("float32")
    same = bool(np.array_equal(p14, rd(s33.PRF_TIF)))
    print(f"  samples {y.size:,} ({int(y.sum()):,} growth); identical to {c3.rel(s33.PRF_TIF)}: {same}")
    if not same:
        c3.stop("The refitted RF does not reproduce the Step 33 P_RF map; nothing written.")
    sel = {r["model"]: r for r in csv.DictReader(open(s33.SEL_CSV, encoding="utf-8"))}["RF-CA selected"]
    n_sel, a_sel, e_sel = int(sel["N"]), float(sel["alpha"]), float(sel["epsilon"])
    past = int(sel["demand_px"])
    demand = round(past * YEARS_AHEAD / YEARS_PAST)
    print(f"  selected CA (Step 33): N {n_sel}, alpha {a_sel}, epsilon {e_sel}; demand = {past:,} / {YEARS_PAST} = "
          f"{past / YEARS_PAST:.1f} px/yr x {YEARS_AHEAD} = {demand:,} px")

    print("\n[2/6] Drivers in the 2025 state (Step 25 definitions; dynamic recomputed, static unchanged)")
    dyn = {"dist_urban_2025": distance_transform_edt(~(u25 & civil)) * PIXEL,
           "dist_roads_2025": distance_transform_edt(~r25) * PIXEL}
    for name, arr in dyn.items():
        c3.write_raster_guarded(DRV25_TIF[name], np.where(aoi_mask, arr, NODATA).astype("float32")[None], [name],
                                "float32", NODATA, grid,
                                {"SOURCE": "2025 state: frozen 2025 map (civilian urban) / R25 (Step 32); Step 25 "
                                           "definitions", "DRIVER": name, "UNIT": "m",
                                 "SCRIPT": "scripts/34_predicted_2035.py"}, args.overwrite)
        with contextlib.redirect_stdout(io.StringIO()):
            back = c3.check_export(DRV25_TIF[name], [name], "float32", NODATA, grid, aoi_mask)[0]
        if not np.allclose(back[aoi_mask], arr[aoi_mask], atol=1e-3):
            c3.stop(f"Check failed for {c3.rel(DRV25_TIF[name])}.")
        print(f"    PASS  grid check: {c3.rel(DRV25_TIF[name])}")

    print("\n[3/6] Growth probability (2025 state, recalibrated RF) and eligible cells 2025 -> 2035")
    x25 = np.stack([rd(p).astype("float64") for p in DRV25_TIF.values()], axis=-1)
    p25 = np.full(aoi_mask.shape, NODATA, "float32")
    p25[aoi_mask] = rf.predict_proba(x25[aoi_mask])[:, 1].astype("float32")
    with rasterio.open(FEAT25) as src:
        feat25, names25 = src.read(), list(src.descriptions)
    th = {r["parameter"]: float(r["value"]) for r in csv.DictReader(open(THRESH25_CSV, encoding="utf-8"))
          if r["parameter"] in ("T_w", "E_sea")}
    water25 = aoi_mask & (feat25[names25.index("MNDWI")] > th["T_w"]) & (feat25[names25.index("Elevation")] <= th["E_sea"])
    elig = civil & ~u25 & ~water25
    PROB_TIF.parent.mkdir(exist_ok=True)
    c3.write_raster_guarded(PROB_TIF, p25[None], ["P_RF"], "float32", NODATA, grid,
                            {"MODEL": f"Step 33 RF (recalibrated 2014 -> 2025) {s26.RF_PARAMS}",
                             "DRIVERS": ", ".join(DRV25_TIF), "NOTE": "growth probability, 2025 state; balanced sampling "
                             "inflates the probabilities; the CA allocates by rank", "SCRIPT": "scripts/34_predicted_2035.py"},
                            args.overwrite)
    c3.write_raster_guarded(ELIG_TIF, np.where(aoi_mask, elig.astype("uint8"), URBAN_NODATA)[None], ["eligible"], "uint8",
                            URBAN_NODATA, grid, {"DEFINITION": "civilian AND NOT U25 AND NOT water (2025 composite, "
                                                               "Step 29c thresholds)", "SCRIPT": "scripts/34_predicted_2035.py"},
                            args.overwrite)
    for path, nm, dt, nd in ((PROB_TIF, "P_RF", "float32", NODATA), (ELIG_TIF, "eligible", "uint8", URBAN_NODATA)):
        with contextlib.redirect_stdout(io.StringIO()):
            c3.check_export(path, [nm], dt, nd, grid, aoi_mask)
        print(f"    PASS  grid check: {c3.rel(path)}")
    xt = x14[rows, cols]
    out_rng = [float(((x25[elig][:, j] < xt[:, j].min()) | (x25[elig][:, j] > xt[:, j].max())).mean() * 100)
               for j in range(xt.shape[1])]
    print(f"  eligible {int(elig.sum()):,} px (water excluded {int((civil & ~u25 & water25).sum())} px); outside the training "
          f"range: " + " | ".join(f"{d} {v:.2f}%" for d, v in zip(DRV25_TIF, out_rng)))

    print(f"\n[4/6] RF-CA 2025 -> 2035 (N {n_sel}, alpha {a_sel}, epsilon {e_sel}; {demand:,} px over {YEARS_AHEAD} "
          f"iterations; seed {SEED})")
    prob = np.where(aoi_mask, rd(PROB_TIF), 0.0).astype("float64")       # read back, as in Step 27
    u35, tie = s33.allocate(u25, prob, elig, n_sel, a_sel, e_sel, SEED, demand, YEARS_AHEAD)
    new = u35 & ~u25
    ok = int(new.sum()) == demand and not (new & ~elig).any()
    print(f"    {'PASS' if ok else 'FAIL'}  {int(new.sum()):,} new urban cells, all eligible; allocated with TP = 0: "
          f"{int(tie.sum())}")
    if not ok:
        c3.stop("Demand not met or non-eligible cells allocated.")

    print("\n[5/6] Predicted 2035 map (automatic checks)")
    c3.write_raster_guarded(PRED_TIF, np.where(aoi_mask, u35.astype("uint8"), URBAN_NODATA)[None], ["urban"], "uint8",
                            URBAN_NODATA, grid,
                            {"STATUS": "Predicted 2035, BAU scenario (recalibrated RF-CA)",
                             "MODEL": f"Step 33 RF + CA N {n_sel}, alpha {a_sel}, epsilon {e_sel}, AOI-wide demand, seed {SEED}",
                             "START": "2025/Safaga_Urban_2025_Observed.tif (frozen)",
                             "DEMAND": f"{demand} px = {past / YEARS_PAST:.1f} px/yr (observed 2014-2025 rate) x {YEARS_AHEAD} "
                                       "years (BAU, linear)",
                             "VALUES": "1 = urban, 0 = non-urban, 255 = NoData outside the AOI",
                             "SCRIPT": "scripts/34_predicted_2035.py"}, args.overwrite)
    arr = c3.check_export(PRED_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
    ok = np.array_equal(arr == 1, u35) and set(np.unique(arr[aoi_mask]).tolist()) <= {0, 1}
    print(f"    {'PASS' if ok else 'FAIL'}  values {{0, 1}} inside the AOI; identical to the simulation")
    if not ok:
        c3.stop("The 2035 map differs from the simulation or is not 0/1.")
    sha = hashlib.sha256(PRED_TIF.read_bytes()).hexdigest()

    print("\n[6/6] Areas (pixel count x 900 m2; ee.Image.pixelArea() cross-check), table and quicklook")
    try:
        ee.Initialize(project=c3.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        c3.stop(f"Earth Engine initialization failed: {exc}")
    with contextlib.redirect_stdout(io.StringIO()):
        parea = c3.fetch_on_grid(ee.Image.pixelArea().toFloat(), grid)[0]
    zones = [("AOI", aoi_mask)] + [(z, aoi_mask & (py >= lo) & (py < hi)) for z, lo, hi in s24.ZONES]
    out = [["recalibrated RF reproduced (Step 33 P_RF map)", "", same],
           ["CA parameters (Step 33 selection)", "", f"N {n_sel}, alpha {a_sel}, epsilon {e_sel}"],
           ["demand 2025 -> 2035 (BAU)", "px", demand], ["demand rate (observed 2014-2025)", "px/yr", round(past / YEARS_PAST, 1)],
           ["eligible cells 2025 -> 2035", "px", int(elig.sum())], ["growth allocated with TP = 0", "px", int(tie.sum())]]
    for scope, keep in (("total", aoi_mask), ("civilian", civil)):
        for zname, zm in zones:
            m = zm & keep
            out.append([f"{scope} {zname}: urban 2025 / 2035 / change", "km2",
                        f"{km2(u25 & m)} / {km2(u35 & m)} / {round(km2(u35 & m) - km2(u25 & m), 4)}"])
    out += [["urban 2035 total (ee.Image.pixelArea)", "km2", round(float(parea[u35].sum()) / 1e6, 4)],
            ["change 2025 -> 2035, civilian", "%", round(100 * (km2(u35 & civil) - km2(u25 & civil)) / km2(u25 & civil), 1)],
            ["map", "", c3.rel(PRED_TIF)], ["SHA-256", "", sha]]
    for r in out[:-2]:
        print(f"  {r[0] + (' (' + r[1] + ')' if r[1] else ''):<62}{r[2]}")
    c3.write_bytes_guarded(SUM_CSV, c3.csv_bytes(["item", "unit", "value"], out), args.overwrite)

    with rasterio.open(FEAT25) as src:
        f3 = src.read([3, 2, 1]).astype("float64")
    rgb = np.dstack([np.clip((x - np.percentile(x[aoi_mask], 2)) / (np.percentile(x[aoi_mask], 98) - np.percentile(x[aoi_mask], 2)),
                             0, 1) for x in f3] + [aoi_mask.astype(float)])
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    nr, nc = np.nonzero(aoi_mask & (py >= 2962000.0))
    zooms = (("Whole AOI", extent), ("City and the plains", (587.6, 595.3, 2955.6, 2962.4)),
             ("South", (591.4, 594.4, 2952.0, 2957.0)),
             ("North-resorts zone", ((b["xmin"] + nc.min() * PIXEL) / 1e3 - 0.2, (b["xmin"] + (nc.max() + 1) * PIXEL) / 1e3 + 0.2,
                                     2962.0, (b["ymax"] - nr.min() * PIXEL) / 1e3 + 0.1)))
    lays = [(u25 & civil, s27.OLD_C, 0.7, f"urban 2025 (start, civilian; {km2(u25 & civil):.2f} km2)"),
            (new, NEW_C, 0.95, f"predicted growth 2025-2035, BAU ({km2(new):.2f} km2)")]
    ov = np.zeros(aoi_mask.shape + (4,))
    for m, col, a, _ in lays:
        ov[m] = matplotlib.colors.to_rgba(col, a)
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    ex, ey = aoi.exterior.xy
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(1, 5, figsize=(22, 8.6), dpi=140, facecolor=s27.SURFACE,
                             gridspec_kw={"width_ratios": [0.62, 0.62, 1, 0.9, 1]})
    axes[0].set_facecolor("#e6e5e0")
    im = axes[0].imshow(np.ma.masked_where(~elig, p25), extent=extent, cmap="viridis", vmin=0, vmax=1,
                        interpolation="nearest")
    axes[0].set_title("Growth probability, 2025 state\n(eligible cells)", loc="left", color=s27.INK, fontsize=9,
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
               bbox_to_anchor=(0.01, -0.02), frameon=False, ncol=2, labelcolor=s27.INK2)
    fig.suptitle(f"Safaga Predicted 2035, BAU (recalibrated RF-CA, N {n_sel}, alpha {a_sel}, epsilon {e_sel}; demand "
                 f"{demand:,} px). Background: 2025 Landsat composite", x=0.01, ha="left", color=s27.INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    QL_PNG.parent.mkdir(exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=s27.SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    c3.write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 34 COMPLETE: Predicted 2035 (BAU) written.")


if __name__ == "__main__":
    main()
