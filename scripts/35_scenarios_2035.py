"""
Step 35 - 2035 scenarios: Compact and Planned / Sustainable vs BAU (author's decisions 2026-10-14, CLAUDE.md).

Safaga Urban Growth Modeling (MSc thesis).

  Common to all scenarios (= BAU, Step 34): recalibrated RF-CA (Step 33 selection, alpha 0), start = frozen
  2025 map, growth probability of the 2025 state (2035/Safaga_GrowthProbability_2025_2035.tif), base eligibility
  (civilian, not urban 2025, not water 2025), demand 6,687 px over 10 annual iterations, ties by pixel index.
  Compact: (a) infill priority - each year, eligible cells with neighbourhood urban share >= 0.5 (majority of
  the N x N window) are allocated first by TP, the rest of the demand by TP as in BAU; (b) road pixels (R25)
  are excluded from the neighbourhood source (no ribbon growth along desert roads).
  Planned / Sustainable: BAU with cells removed from eligibility: slope > T_s 2025 (8.08 deg); within 200 m of
  the sea (Egyptian Environment Law 4/1994, Art. 73); wadi / flood screening zone from MERIT Hydro v1.0.1
  (upstream area >= 1 km2 = wadi channels, OR HAND <= 5 m; ~90 m resolution, nearest neighbour to the master
  grid) - a screening-level constraint, not an official hazard map.
  The generic allocation reproduces the Step 34 BAU map exactly (checked).

Outputs:
  2035/Safaga_Urban_2035_Compact.tif, 2035/Safaga_Urban_2035_Planned.tif, Model/Safaga_Constraints_Planned_2035.tif
  Tables/35_scenarios_2035.csv, 2035/quicklooks/35_scenarios_2035.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/35_scenarios_2035.py [--overwrite]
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
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s34 = load("pred2035", ROOT / "scripts" / "34_predicted_2035.py")
s33, s27, s26, s24, c3 = s34.s33, s34.s27, s34.s26, s34.s24, s34.c3
OUT = {"Compact": ROOT / "2035" / "Safaga_Urban_2035_Compact.tif", "Planned": ROOT / "2035" / "Safaga_Urban_2035_Planned.tif"}
CONSTR_TIF = ROOT / "Model" / "Safaga_Constraints_Planned_2035.tif"
TABLE_CSV = ROOT / "Tables" / "35_scenarios_2035.csv"
QL_PNG = ROOT / "2035" / "quicklooks" / "35_scenarios_2035.png"
MERIT = "MERIT/Hydro/v1_0_1"
UPA_MIN_KM2, HAND_MAX_M, SETBACK_M, INFILL_SHARE = 1.0, 5.0, 200.0, 0.5
PIXEL, URBAN_NODATA, YEARS, SEED = 30, 255, 10, 42
NEW_C, CON_C = "#eb6834", "#52514e"


def rd(path):
    with rasterio.open(path) as src:
        return src.read(1)


def allocate(u0, prob, elig, n, eps, demand, years, nb_exclude=None, infill=False):
    """Step 27 allocation (alpha 0) with optional infill priority and cells excluded from the neighbourhood source.
    Without the options it equals s27.simulate(). Returns the map and the cells allocated with TP <= 0."""
    u, tie = u0.copy(), 0
    idx = np.flatnonzero(elig)
    for t in range(1, years + 1):
        k = round(demand * t / years) - round(demand * (t - 1) / years)
        src = u if nb_exclude is None else (u & ~nb_exclude)
        omega = s27.neighbour_share(src, n).ravel()[idx]
        tp = prob.ravel()[idx] * np.maximum(omega, eps) * 2.0
        tp[u.ravel()[idx]] = -np.inf
        first = (omega >= INFILL_SHARE - 1e-9) & np.isfinite(tp) if infill else np.zeros(idx.size, bool)
        pick = np.lexsort((idx, -tp, ~first))[:k]          # infill first (if set), then highest TP, ties by index
        tie += int((tp[pick] <= 0).sum())
        u.ravel()[idx[pick]] = True
    return u, tie


def main():
    parser = argparse.ArgumentParser(description="Step 35: 2035 scenarios.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    m25 = rd(s33.MAP25)
    aoi_mask = m25 != URBAN_NODATA
    u25 = (m25 == 1) & aoi_mask
    r25 = rd(s33.R25_TIF) == 1
    bau = (rd(s34.PRED_TIF) == 1) & aoi_mask
    prob = np.where(aoi_mask, rd(s34.PROB_TIF), 0.0).astype("float64")
    elig = rd(s34.ELIG_TIF) == 1
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    restricted = np.zeros(aoi_mask.shape, bool)
    for box in s24.RESTRICTED_BOXES:
        restricted |= (px >= box[0]) & (px <= box[1]) & (py >= box[2]) & (py <= box[3])
    civil = aoi_mask & ~restricted
    sel = {r["model"]: r for r in csv.DictReader(open(s33.SEL_CSV, encoding="utf-8"))}["RF-CA selected"]
    n_sel, a_sel, e_sel = int(sel["N"]), float(sel["alpha"]), float(sel["epsilon"])
    demand = int(bau.sum() - u25.sum())
    if a_sel != 0:
        c3.stop("This allocation assumes alpha = 0 (Step 33 selection).")

    print("[1/4] BAU reproduced by the generic allocation")
    u_bau, _ = allocate(u25, prob, elig, n_sel, e_sel, demand, YEARS)
    ok = np.array_equal(u_bau, bau)
    print(f"    {'PASS' if ok else 'FAIL'}  identical to {c3.rel(s34.PRED_TIF)} (N {n_sel}, epsilon {e_sel}; demand {demand:,} px)")
    if not ok:
        c3.stop("The generic allocation does not reproduce the BAU map.")

    print("\n[2/4] Planned constraints (slope, 200 m coastal setback, MERIT Hydro wadi / flood screening)")
    try:
        ee.Initialize(project=c3.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        c3.stop(f"Earth Engine initialization failed: {exc}")
    with contextlib.redirect_stdout(io.StringIO()):
        upa, hnd = c3.fetch_on_grid(ee.Image(MERIT).select(["upa", "hnd"]).unmask(-1).toFloat(), grid)
    t_s = next(float(r["value"]) for r in csv.DictReader(open(s34.THRESH25_CSV, encoding="utf-8")) if r["parameter"] == "T_s")
    slope, coast = rd(s26.DRV_TIF["slope"]), rd(s26.DRV_TIF["dist_coast"])
    c_slope = aoi_mask & (slope > t_s)
    c_coast = aoi_mask & (coast <= SETBACK_M)
    c_flood = aoi_mask & ((upa >= UPA_MIN_KM2) | ((hnd >= 0) & (hnd <= HAND_MAX_M)))
    constr = c_slope | c_coast | c_flood
    elig_p = elig & ~constr
    code = np.where(aoi_mask, c_slope * 1 + c_coast * 2 + c_flood * 4, URBAN_NODATA).astype("uint8")
    c3.write_raster_guarded(CONSTR_TIF, code[None], ["constraints"], "uint8", URBAN_NODATA, grid,
                            {"CODES": "bit 1 = slope > T_s 2025; bit 2 = within 200 m of the sea; bit 4 = MERIT Hydro "
                                      "upa >= 1 km2 OR HAND <= 5 m (screening only)", "SCRIPT": "scripts/35_scenarios_2035.py"},
                            args.overwrite)
    with contextlib.redirect_stdout(io.StringIO()):
        c3.check_export(CONSTR_TIF, ["constraints"], "uint8", URBAN_NODATA, grid, aoi_mask)
    print(f"    PASS  grid check: {c3.rel(CONSTR_TIF)}")
    for nm, m in (("slope > %.2f deg" % t_s, c_slope), ("200 m setback", c_coast), ("wadi / flood (MERIT)", c_flood)):
        print(f"  {nm:<22} eligible cells removed {int((elig & m).sum()):,} | BAU growth inside {int((bau & ~u25 & m).sum()):,}")
    print(f"  Planned eligible {int(elig_p.sum()):,} px (BAU {int(elig.sum()):,}); demand {demand:,}")
    if elig_p.sum() < demand:
        c3.stop("The Planned constraints leave fewer eligible cells than the demand.")

    print("\n[3/4] Scenarios")
    maps = {"BAU": bau}
    maps["Compact"], tie_c = allocate(u25, prob, elig, n_sel, e_sel, demand, YEARS, nb_exclude=r25, infill=True)
    maps["Planned"], tie_p = allocate(u25, prob, elig_p, n_sel, e_sel, demand, YEARS)
    for name in ("Compact", "Planned"):
        u = maps[name]
        new = u & ~u25
        if int(new.sum()) != demand or (new & ~(elig_p if name == "Planned" else elig)).any():
            c3.stop(f"{name}: demand not met or non-eligible cells allocated.")
        c3.write_raster_guarded(OUT[name], np.where(aoi_mask, u.astype("uint8"), URBAN_NODATA)[None], ["urban"], "uint8",
                                URBAN_NODATA, grid, {"STATUS": f"Predicted 2035, {name} scenario (recalibrated RF-CA)",
                                                     "START": "2025/Safaga_Urban_2025_Observed.tif (frozen)",
                                                     "DEMAND": f"{demand} px over {YEARS} years (as BAU)",
                                                     "VALUES": "1 = urban, 0 = non-urban, 255 = NoData outside the AOI",
                                                     "SCRIPT": "scripts/35_scenarios_2035.py"}, args.overwrite)
        arr = c3.check_export(OUT[name], ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
        if not (np.array_equal(arr == 1, u) and set(np.unique(arr[aoi_mask]).tolist()) <= {0, 1}):
            c3.stop(f"{name}: written map differs or is not 0/1.")
    print(f"  cells allocated with TP = 0: Compact {tie_c}, Planned {tie_p}")

    print("\n[4/4] Comparison table and figure")
    km2 = lambda m: round(float(m.sum()) * 900 / 1e6, 4)  # noqa: E731
    d25 = distance_transform_edt(~(u25 & civil)) * PIXEL
    zones = [(z, (py >= lo) & (py < hi)) for z, lo, hi in s24.ZONES]
    new_bau = bau & ~u25
    rows = []
    for name, u in maps.items():
        new = u & ~u25
        lab, npatch = label(new, structure=np.ones((3, 3), bool))
        omega25 = s27.neighbour_share(u25 & ~r25, n_sel)
        rows.append([name, km2(u), km2(u & civil)] + [km2(u & civil & zm) for _, zm in zones]
                    + [int(new.sum()), round(100 * (new & new_bau).sum() / new.sum(), 1),
                       int((new & c_slope).sum()), int((new & c_coast).sum()), int((new & c_flood).sum()),
                       round(float(np.median(d25[new])), 1), round(float(np.percentile(d25[new], 90)), 1),
                       round(float(d25[new].max()), 1), npatch, round(new.sum() / npatch, 1),
                       round(100 * float((new & (omega25 >= INFILL_SHARE - 1e-9)).sum()) / new.sum(), 1)])
    hdr = (["scenario", "urban_2035_total_km2", "urban_2035_civilian_km2"] + [f"civilian_{z}_km2" for z, _ in zones]
           + ["new_px", "overlap_with_BAU_growth_pct", "growth_on_slope_gt_Ts_px", "growth_within_200m_sea_px",
              "growth_in_wadi_flood_zone_px", "dist_to_urban2025_p50_m", "dist_to_urban2025_p90_m", "dist_to_urban2025_max_m",
              "new_patches", "mean_patch_px", "growth_in_2025_infill_cells_pct"])
    c3.write_bytes_guarded(TABLE_CSV, c3.csv_bytes(hdr, rows), args.overwrite)
    for r in rows:
        print("  " + " | ".join(f"{h}: {v}" for h, v in zip(hdr, r)))

    with rasterio.open(s34.FEAT25) as src:
        f3 = src.read([3, 2, 1]).astype("float64")
    rgb = np.dstack([np.clip((x - np.percentile(x[aoi_mask], 2)) / (np.percentile(x[aoi_mask], 98) - np.percentile(x[aoi_mask], 2)),
                             0, 1) for x in f3] + [aoi_mask.astype(float)])
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    ex, ey = aoi.exterior.xy
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(2, 3, figsize=(15, 17), dpi=140, facecolor=s27.SURFACE,
                             gridspec_kw={"height_ratios": [1.55, 1]})
    for j, (name, u) in enumerate(maps.items()):
        ov = np.zeros(aoi_mask.shape + (4,))
        if name == "Planned":
            ov[constr & ~u25] = matplotlib.colors.to_rgba(CON_C, 0.35)
        ov[u25 & civil] = matplotlib.colors.to_rgba(s27.OLD_C, 0.75)
        ov[u & ~u25] = matplotlib.colors.to_rgba(NEW_C, 0.95)
        r = rows[j]
        for i, (zx0, zx1, zy0, zy1) in enumerate((extent, (587.6, 595.3, 2955.6, 2962.4))):
            ax = axes[i, j]
            ax.imshow(rgb, extent=extent, interpolation="nearest")
            ax.imshow(ov, extent=extent, interpolation="nearest")
            ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=s27.INK, lw=0.6)
            ax.set_xlim(zx0, zx1)
            ax.set_ylim(zy0, zy1)
            ax.tick_params(labelsize=7, colors=s27.MUTED)
            ax.set_title(f"{name} 2035" + (f" - civilian urban {r[2]:.2f} km2" if i == 0 else " - City and the plains"),
                         loc="left", color=s27.INK, fontsize=9, fontweight="bold")
    fig.legend(handles=[Patch(color=s27.OLD_C, alpha=0.75, label="urban 2025 (start, civilian)"),
                        Patch(color=NEW_C, alpha=0.95, label=f"new urban 2025-2035 ({demand:,} px, same demand)"),
                        Patch(color=CON_C, alpha=0.35, label="Planned constraints (slope, 200 m setback, MERIT wadi/flood "
                                                              "screening)")],
               loc="lower left", bbox_to_anchor=(0.01, -0.01), frameon=False, ncol=3, labelcolor=s27.INK2)
    fig.suptitle("Safaga 2035 scenarios (recalibrated RF-CA): BAU, Compact, Planned / Sustainable. Background: 2025 "
                 "Landsat composite", x=0.01, ha="left", color=s27.INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    QL_PNG.parent.mkdir(exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=s27.SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    c3.write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 35 COMPLETE (three 2035 scenarios).")


if __name__ == "__main__":
    main()
