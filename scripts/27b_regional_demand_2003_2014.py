"""
Step 27b - The ONLY improvement round (pre-registered, CLAUDE.md): regional demand, calibration 2003 -> 2014 only.

Safaga Urban Growth Modeling (MSc thesis).

  Current model (Step 27): one AOI-wide yearly demand (6,125 px over 11 years) allocated to the highest-TP
  eligible cells anywhere in the civilian AOI.
  Regional demand (test): the yearly demand is split by zone (South / City / North-resorts = pixel-centre
  northing < 2956 km / 2956-2962 km / >= 2962 km) from each zone's observed 2003-2014 civilian growth D_z;
  in year t zone z receives round(D_z t / 11) - round(D_z (t - 1) / 11) cells, its highest-TP eligible cells.
  Everything else frozen: same P_RF (Step 26), same eligible cells, N 3, alpha 0, epsilon 0, TP computed once per
  year from the same urban state, ties broken by pixel index, same scoring (civilian domain, R14 and
  persistence pixels excluded). With one zone the allocation is Step 27 exactly (checked pixel by pixel).
  Decision rule (fixed before running): adopt regional demand if the calibration FoM increases by >= 0.03 over
  the current model (0.272); otherwise keep the current model.
  Diagnostic: cells allocated with TP = 0 (no urban cell in the 3x3 window), i.e. by the pixel-index tie-break.

Outputs:
  Tables/27b_regional_demand_sensitivity.csv, Tables/27b_regional_demand_decision.csv
  Model/Safaga_Simulated_2014_regional.tif (sensitivity run; calibration fit, not a prediction)
  2014/quicklooks/27b_current_vs_regional_2014.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/27b_regional_demand_2003_2014.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s27 = load("ca2003_2014", ROOT / "scripts" / "27_ca_calibration_2003_2014.py")
s24, s26, c3 = s27.s24, s27.s26, s27.c3
SENS_CSV = ROOT / "Tables" / "27b_regional_demand_sensitivity.csv"
DEC_CSV = ROOT / "Tables" / "27b_regional_demand_decision.csv"
REG_TIF = ROOT / "Model" / "Safaga_Simulated_2014_regional.tif"
QL_PNG = ROOT / "2014" / "quicklooks" / "27b_current_vs_regional_2014.png"
N, ALPHA, EPSILON, SEED = 3, 0.0, 0.0, 42          # frozen Step 27 selection
MIN_GAIN = 0.03                                     # pre-registered decision threshold (FoM)


def rd(path):
    with rasterio.open(path) as src:
        return src.read(1)


def allocate(u0, prob, elig, zone_id, demands, n, alpha, eps, seed):
    """Step 27 transition rule with the yearly demand split over zones (a single zone = Step 27 exactly).
    Returns the simulated urban map and the cells allocated with TP <= 0 (pixel-index tie-break)."""
    u, tie = u0.copy(), np.zeros(u0.shape, bool)
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(elig)
    zid = zone_id.ravel()[idx]
    members = [np.flatnonzero(zid == z) for z in range(len(demands))]
    for t in range(1, s27.YEARS + 1):
        omega = np.maximum(s27.neighbour_share(u, n).ravel()[idx], eps)
        v = 1.0 + (-np.log(1.0 - rng.random(idx.size))) ** alpha if alpha > 0 else np.full(idx.size, 2.0)
        tp = prob.ravel()[idx] * omega * v                     # once per year: same urban state for every zone
        tp[u.ravel()[idx]] = -np.inf                           # already urban (never reverts)
        for d, m in zip(demands, members):
            k = round(d * t / s27.YEARS) - round(d * (t - 1) / s27.YEARS)
            pick = m[np.lexsort((idx[m], -tp[m]))[:k]]          # highest TP in the zone; ties by pixel index
            u.ravel()[idx[pick]] = True
            tie.ravel()[idx[pick[tp[pick] <= 0]]] = True
    return u, tie


def main():
    parser = argparse.ArgumentParser(description="Step 27b: regional-demand sensitivity 2003-2014.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    m03 = rd(s27.MAP03)
    aoi_mask = m03 != 255
    u03 = (m03 == 1) & aoi_mask
    r14 = rd(s27.R14_TIF) == 1
    obs = rd(s27.GROWTH_TIF) == 1
    prob = np.where(aoi_mask, rd(s27.PRF_TIF), 0.0).astype("float64")
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * s27.PIXEL, b["ymax"] - (rr + 0.5) * s27.PIXEL
    restricted = np.zeros(aoi_mask.shape, bool)
    for box in s24.RESTRICTED_BOXES:
        restricted |= (px >= box[0]) & (px <= box[1]) & (py >= box[2]) & (py <= box[3])
    civil = aoi_mask & ~restricted
    with rasterio.open(s26.FEAT_TIF) as src:
        feat, names = src.read(), list(src.descriptions)
    th = {r["parameter"]: float(r["value"]) for r in csv.DictReader(open(s26.THRESH_CSV, encoding="utf-8"))
          if r["parameter"] in ("T_w", "E_sea")}
    water = aoi_mask & (feat[names.index("MNDWI")] > th["T_w"]) & (feat[names.index("Elevation")] <= th["E_sea"])
    elig = civil & ~u03 & ~water                               # identical to Step 27
    score_mask = civil & ~u03 & ~r14
    obs_c = obs & score_mask
    zones = [(z, (py >= lo) & (py < hi)) for z, lo, hi in s24.ZONES]
    zone_id = np.zeros(aoi_mask.shape, np.int8)
    for i, (_, zm) in enumerate(zones):
        zone_id[zm] = i
    demands = [int((obs_c & zm).sum()) for _, zm in zones]
    assert sum(demands) == s27.DEMAND, (demands, s27.DEMAND)
    print(f"[1/4] Inputs (identical to Step 27): eligible {int(elig.sum()):,} px; observed civilian growth "
          f"{int(obs_c.sum()):,} px")
    for (z, zm), d in zip(zones, demands):
        print(f"  zone demand {z:<14}{d:>6,} px = {d * 900 / 1e6:.4f} km2 ({d / s27.YEARS:.1f} px/yr); "
              f"eligible {int((elig & zm).sum()):,} px")

    print("\n[2/4] Reproduce the current model (Step 27: N 3, alpha 0, epsilon 0, AOI-wide demand)")
    u_cur, tie_cur = allocate(u03, prob, elig, np.zeros(aoi_mask.shape, np.int8), [s27.DEMAND],
                              N, ALPHA, EPSILON, SEED)
    same_fn = np.array_equal(u_cur, s27.simulate(u03, prob, elig, N, ALPHA, EPSILON, SEED))
    same_tif = np.array_equal(u_cur, rd(s27.SIM_TIF) == 1)
    sel = {r["model"]: r for r in csv.DictReader(open(s27.SEL_CSV, encoding="utf-8"))}
    fom_27 = float(sel["RF-CA selected"]["FoM"])
    print(f"  identical to s27.simulate: {same_fn}; identical to {c3.rel(s27.SIM_TIF)}: {same_tif}")
    if not (same_fn and same_tif):
        raise SystemExit("STOP: the current model is not reproduced; nothing written.")

    print("\n[3/4] Regional demand and sensitivity table")
    u_reg, tie_reg = allocate(u03, prob, elig, zone_id, demands, N, ALPHA, EPSILON, SEED)
    hdr = ["model", "zone", "observed_growth_px", "allocated_px", "allocated_TP0_px", "hits", "misses",
           "false_alarms", "FoM"]
    rows, res = [], {}
    for model, u_sim, tie in (("current (AOI-wide demand)", u_cur, tie_cur), ("regional demand", u_reg, tie_reg)):
        for z, zm in [("All zones", aoi_mask)] + zones:
            s = s27.score(u_sim & zm, u03, obs_c & zm, score_mask & zm)
            res[(model, z)] = s
            rows.append([model, z, int((obs_c & zm).sum()), int((u_sim & ~u03 & zm).sum()), int((tie & zm).sum()),
                         s["hits"], s["misses"], s["false_alarms"], round(s["FoM"], 4)])
    print(f"  {'model':<27}{'zone':<15}{'observed':>9}{'allocated':>10}{'TP=0':>6}{'hits':>7}{'misses':>8}"
          f"{'FA':>7}{'FoM':>8}")
    for r in rows:
        print(f"  {r[0]:<27}{r[1]:<15}{r[2]:>9,}{r[3]:>10,}{r[4]:>6,}{r[5]:>7,}{r[6]:>8,}{r[7]:>7,}{r[8]:>8.4f}")
    print("  (allocated - hits - FA = allocated cells on R14 road pixels, excluded from scoring as in Step 27)")
    c3.write_bytes_guarded(SENS_CSV, c3.csv_bytes(hdr, rows), args.overwrite)
    f_cur = round(res[("current (AOI-wide demand)", "All zones")]["FoM"], 4)
    f_reg = round(res[("regional demand", "All zones")]["FoM"], 4)
    if abs(f_cur - fom_27) > 5e-5:
        raise SystemExit(f"STOP: current FoM {f_cur} differs from Step 27 ({fom_27}).")
    gain = round(f_reg - f_cur, 4)
    adopt = gain >= MIN_GAIN - 1e-9
    decision = "ADOPT regional demand" if adopt else "KEEP the current model (AOI-wide demand)"
    print(f"\n  DECISION (pre-registered): FoM current {f_cur:.4f} -> regional {f_reg:.4f}; gain {gain:+.4f} "
          f"{'>=' if adopt else '<'} {MIN_GAIN} -> {decision}")
    c3.write_bytes_guarded(DEC_CSV, c3.csv_bytes(
        ["FoM_current", "FoM_regional", "gain", "threshold", "decision", "note"],
        [[f_cur, f_reg, gain, MIN_GAIN, decision,
          "only improvement round; calibration 2003->2014 only; N 3, alpha 0, epsilon 0 frozen"]]), args.overwrite)

    print("\n[4/4] Regional simulated 2014 (sensitivity run) and quicklook")
    c3.write_raster_guarded(REG_TIF, np.where(aoi_mask, u_reg.astype("uint8"), 255)[None], ["urban_simulated_2014"],
                            "uint8", 255, grid,
                            {"MODEL": f"RF-CA N {N}, alpha {ALPHA}, epsilon {EPSILON}, seed {SEED}; regional demand "
                                      f"South/City/North-resorts {'/'.join(str(d) for d in demands)} px",
                             "NOTE": "sensitivity run (Step 27b); calibration fit 2003->2014; not a prediction",
                             "SCRIPT": "scripts/27b_regional_demand_2003_2014.py"}, args.overwrite)
    with contextlib.redirect_stdout(io.StringIO()):
        c3.check_export(REG_TIF, ["urban_simulated_2014"], "uint8", 255, grid, aoi_mask)
    print(f"    PASS  grid check: {c3.rel(REG_TIF)}")
    with rasterio.open(s27.FEAT14) as src:
        f3 = src.read([3, 2, 1]).astype("float64")
    rgb = np.dstack([np.clip((x - np.percentile(x[aoi_mask], 2)) / (np.percentile(x[aoi_mask], 98) - np.percentile(x[aoi_mask], 2)),
                             0, 1) for x in f3] + [aoi_mask.astype(float)])
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    nr, nc = np.nonzero(aoi_mask & (py >= 2962000.0))
    zooms = (("All zones", "Whole AOI", extent), ("City", "City and the plains", (587.6, 595.3, 2955.6, 2962.4)),
             ("South", "South", (591.4, 594.4, 2952.0, 2957.0)),
             ("North-resorts", "North-resorts zone",
              ((b["xmin"] + nc.min() * s27.PIXEL) / 1e3 - 0.2, (b["xmin"] + (nc.max() + 1) * s27.PIXEL) / 1e3 + 0.2,
               2962.0, (b["ymax"] - nr.min() * s27.PIXEL) / 1e3 + 0.1)))
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    ex, ey = aoi.exterior.xy
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(2, 4, figsize=(19, 16), dpi=140, facecolor=s27.SURFACE,
                             gridspec_kw={"width_ratios": [0.62, 1, 0.9, 1]})
    for row, (model, u_sim) in enumerate((("current (AOI-wide demand)", u_cur), ("regional demand", u_reg))):
        sim_g = u_sim & ~u03 & score_mask
        ov = np.zeros(aoi_mask.shape + (4,))
        for m, col, a in ((u03 & civil, s27.OLD_C, 0.7), (sim_g & obs_c, s27.HIT_C, 0.95),
                          (obs_c & ~sim_g, s27.MISS_C, 0.95), (sim_g & ~obs_c, s27.FA_C, 0.95)):
            ov[m] = matplotlib.colors.to_rgba(col, a)
        for ax, (zkey, zname, (zx0, zx1, zy0, zy1)) in zip(axes[row], zooms):
            ax.imshow(rgb, extent=extent, interpolation="nearest")
            ax.imshow(ov, extent=extent, interpolation="nearest")
            ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=s27.INK, lw=0.6)
            for yb in (2956.0, 2962.0):
                ax.axhline(yb, color=s27.INK2, lw=0.7, ls="--")
            ax.set_xlim(zx0, zx1)
            ax.set_ylim(zy0, zy1)
            s = res[(model, zkey)]
            ax.set_title(f"{model if zkey == 'All zones' else zname}\n{zkey}: FoM {s['FoM']:.4f} | hits {s['hits']:,} | "
                         f"misses {s['misses']:,} | FA {s['false_alarms']:,}", loc="left", color=s27.INK, fontsize=8.5)
            ax.tick_params(labelsize=7, colors=s27.MUTED)
    fig.legend(handles=[Patch(color=s27.OLD_C, alpha=0.7, label="urban 2003 (start)"),
                        Patch(color=s27.HIT_C, alpha=0.95, label="hits"),
                        Patch(color=s27.MISS_C, alpha=0.95, label="misses"),
                        Patch(color=s27.FA_C, alpha=0.95, label="false alarms")],
               loc="lower left", bbox_to_anchor=(0.01, -0.01), frameon=False, ncol=4, labelcolor=s27.INK2)
    fig.suptitle(f"Safaga RF-CA calibration fit 2003 -> 2014 (N {N}, alpha {ALPHA}, epsilon {EPSILON}): current vs regional "
                 f"demand; FoM {f_cur:.4f} vs {f_reg:.4f}. Dashed: zone limits (2956 / 2962 km N). "
                 f"Background: 2014 Landsat composite", x=0.01, ha="left", color=s27.INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=s27.SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    c3.write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 27b COMPLETE (only improvement round; no 2025 data used).")


if __name__ == "__main__":
    main()
