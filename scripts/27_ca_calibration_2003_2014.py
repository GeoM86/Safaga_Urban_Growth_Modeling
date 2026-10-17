"""
Step 27 - CA calibration 2003 -> 2014 (approved design, CLAUDE.md; 2003 -> 2014 data only, never 2025).

Safaga Urban Growth Modeling (MSc thesis).

  Start: frozen 2003 map. Simulation-eligible cells: civilian, not urban, not water (2014 roads are NOT a
  constraint - leakage; they are only excluded from scoring). Urban never reverts (persistence).
  Transition potential TP = P_RF x Omega' x V; Omega = urban share of the N x N window (centre excluded, equal
  weights), Omega' = max(Omega, epsilon); V = 1 + (-ln gamma)^alpha, gamma ~ U(0, 1].
  Demand: the observed civilian growth (6,125 px) over 11 annual iterations, top-N per year (ties broken by
  pixel index).
  Leapfrog shares: observed growth with no urban 2003 cell in its 3x3 / 5x5 / 7x7 window (centre excluded).
  Grid: N {3, 5, 7} x alpha {0, 0.5, 1} x epsilon {0, 0.1}; alpha > 0 -> 5 replicates (seeds 42-46).
  Scoring (calibration fit) on the civilian domain, R14 and persistence pixels excluded:
  FoM = hits / (hits + misses + false alarms). Selection: highest mean FoM (4 decimals); ties -> smaller N,
  then alpha = 0, then epsilon = 0. Baseline: P_RF only (top 6,125 eligible cells).

Outputs:
  Tables/27_leapfrog_2003_2014.csv, Tables/27_ca_calibration_grid.csv, Tables/27_ca_selected.csv
  Model/Safaga_Simulated_2014.tif (selected parameters; replicate seed 42)
  2014/quicklooks/27_simulated_vs_observed_2014.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/27_ca_calibration_2003_2014.py [--overwrite]
"""

import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from scipy.ndimage import uniform_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s24 = load("growth2003_2014", ROOT / "scripts" / "24_roads_growth_2003_2014.py")
s26 = load("rf2003_2014", ROOT / "scripts" / "26_rf_growth_2003_2014.py")
c3 = s24.c3
MAP03, MAP14 = ROOT / "2003" / "Safaga_Urban_2003_Final.tif", ROOT / "2014" / "Safaga_Urban_2014_Final.tif"
R14_TIF = ROOT / "Drivers" / "Safaga_roads_2014.tif"
GROWTH_TIF = ROOT / "Model" / "Safaga_Growth_2003_2014.tif"
PRF_TIF = ROOT / "Model" / "Safaga_PRF_2003_2014.tif"
FEAT14 = ROOT / "2014" / "Safaga_feat2014.tif"
LEAP_CSV = ROOT / "Tables" / "27_leapfrog_2003_2014.csv"
GRID_CSV = ROOT / "Tables" / "27_ca_calibration_grid.csv"
SEL_CSV = ROOT / "Tables" / "27_ca_selected.csv"
SIM_TIF = ROOT / "Model" / "Safaga_Simulated_2014.tif"
QL_PNG = ROOT / "2014" / "quicklooks" / "27_simulated_vs_observed_2014.png"
PIXEL, YEARS, DEMAND = 30, 11, 6125
NS, ALPHAS, EPSILONS, SEEDS = (3, 5, 7), (0.0, 0.5, 1.0), (0.0, 0.1), (42, 43, 44, 45, 46)
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
HIT_C, MISS_C, FA_C, OLD_C = "#2a78d6", "#eb6834", "#7a1fa2", "#9db8d6"


def neighbour_share(u, n):
    """Urban share of the n x n window, centre excluded (cells outside the grid count as non-urban)."""
    return (uniform_filter(u.astype("float64"), size=n, mode="constant", cval=0.0) * n * n - u) / (n * n - 1)


def simulate(u0, prob, elig, n, alpha, eps, seed):
    u = u0.copy()
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(elig)
    targets = [round(DEMAND * t / YEARS) - round(DEMAND * (t - 1) / YEARS) for t in range(1, YEARS + 1)]
    for k in targets:
        omega = np.maximum(neighbour_share(u, n).ravel()[idx], eps)
        v = 1.0 + (-np.log(1.0 - rng.random(idx.size))) ** alpha if alpha > 0 else np.full(idx.size, 2.0)
        tp = prob.ravel()[idx] * omega * v
        tp[u.ravel()[idx]] = -np.inf                          # already urban (never reverts)
        order = np.lexsort((idx, -tp))                         # highest TP first; ties by pixel index
        u.ravel()[idx[order[:k]]] = True
    return u


def score(u_sim, u03, obs, score_mask):
    sim = u_sim & ~u03 & score_mask
    hits, misses, fa = int((sim & obs).sum()), int((obs & ~sim).sum()), int((sim & ~obs).sum())
    return {"FoM": hits / (hits + misses + fa), "hits": hits, "misses": misses, "false_alarms": fa}


def main():
    parser = argparse.ArgumentParser(description="Step 27: CA calibration 2003-2014.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    rd = lambda p: rasterio.open(p).read(1)  # noqa: E731
    m03, m14 = rd(MAP03), rd(MAP14)
    aoi_mask = m03 != 255
    u03, u14 = (m03 == 1) & aoi_mask, (m14 == 1) & aoi_mask
    r14 = rd(R14_TIF) == 1
    obs = rd(GROWTH_TIF) == 1
    prob = np.where(aoi_mask, rd(PRF_TIF), 0.0).astype("float64")
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    restricted = np.zeros(aoi_mask.shape, bool)
    for box in s24.RESTRICTED_BOXES:
        restricted |= (px >= box[0]) & (px <= box[1]) & (py >= box[2]) & (py <= box[3])
    civil = aoi_mask & ~restricted
    with rasterio.open(s26.FEAT_TIF) as src:
        feat, names = src.read(), list(src.descriptions)
    import csv
    th = {r["parameter"]: float(r["value"]) for r in csv.DictReader(open(s26.THRESH_CSV, encoding="utf-8"))
          if r["parameter"] in ("T_w", "E_sea")}
    water = aoi_mask & (feat[names.index("MNDWI")] > th["T_w"]) & (feat[names.index("Elevation")] <= th["E_sea"])
    elig = civil & ~u03 & ~water                               # 2014 roads not a constraint (leakage)
    score_mask = civil & ~u03 & ~r14                           # R14 and persistence excluded from scoring
    obs_c = obs & score_mask
    print(f"[1/4] Inputs: eligible {int(elig.sum()):,} px; observed civilian growth {int(obs_c.sum()):,} px; "
          f"demand {DEMAND} px over {YEARS} years")

    print("\n[2/4] Leapfrog shares of the observed growth (no urban 2003 cell in the window, centre excluded)")
    leap = []
    for n in NS:
        share = neighbour_share(u03, n)
        none = obs_c & (share == 0)
        leap.append([f"{n}x{n}", int(none.sum()), int(obs_c.sum()), round(100 * none.sum() / obs_c.sum(), 1)])
        print(f"  {n}x{n} ({n * PIXEL} m): {leap[-1][1]:,} of {leap[-1][2]:,} growth px = {leap[-1][3]}%")
    c3.write_bytes_guarded(LEAP_CSV, c3.csv_bytes(["window", "growth_px_without_urban_neighbour", "growth_px", "pct"],
                                                  leap), args.overwrite)

    print("\n[3/4] Calibration grid (18 combinations; alpha > 0: 5 replicates)")
    rows, sims = [], {}
    for n in NS:
        for alpha in ALPHAS:
            for eps in EPSILONS:
                seeds = SEEDS if alpha > 0 else SEEDS[:1]
                res = []
                for sd in seeds:
                    u_sim = simulate(u03, prob, elig, n, alpha, eps, sd)
                    res.append(score(u_sim, u03, obs_c, score_mask))
                    if sd == SEEDS[0]:
                        sims[(n, alpha, eps)] = u_sim
                fom = np.array([r["FoM"] for r in res])
                rows.append([n, alpha, eps, len(seeds), round(float(fom.mean()), 4),
                             round(float(fom.std(ddof=1)), 4) if len(seeds) > 1 else 0.0,
                             *(round(float(np.mean([r[k] for r in res])), 1) for k in ("hits", "misses", "false_alarms"))])
                print(f"  N {n} | alpha {alpha:.1f} | eps {eps:.1f} | runs {len(seeds)} | FoM {rows[-1][4]:.4f} "
                      f"+/- {rows[-1][5]:.4f} | hits {rows[-1][6]:.0f} | misses {rows[-1][7]:.0f} | FA {rows[-1][8]:.0f}")
    hdr = ["N", "alpha", "epsilon", "runs", "FoM_mean", "FoM_sd", "hits_mean", "misses_mean", "false_alarms_mean"]
    c3.write_bytes_guarded(GRID_CSV, c3.csv_bytes(hdr, rows), args.overwrite)
    best = sorted(rows, key=lambda r: (-r[4], r[0], r[1], r[2]))[0]
    base_tp = np.where(elig, prob, -np.inf).ravel()
    base = np.zeros(aoi_mask.size, bool)
    base[np.lexsort((np.arange(base_tp.size), -base_tp))[:DEMAND]] = True
    base_score = score(u03 | base.reshape(aoi_mask.shape), u03, obs_c, score_mask)
    print(f"\n  SELECTED (highest mean FoM; ties: smaller N, alpha 0, eps 0): N {best[0]}, alpha {best[1]}, "
          f"eps {best[2]} -> FoM {best[4]:.4f} (hits {best[6]:.0f}, misses {best[7]:.0f}, FA {best[8]:.0f})")
    print(f"  baseline P_RF only: FoM {base_score['FoM']:.4f} (hits {base_score['hits']}, misses {base_score['misses']}, "
          f"FA {base_score['false_alarms']})")
    c3.write_bytes_guarded(SEL_CSV, c3.csv_bytes(
        ["model", "N", "alpha", "epsilon", "FoM", "hits", "misses", "false_alarms", "note"],
        [["RF-CA selected", best[0], best[1], best[2], best[4], best[6], best[7], best[8],
          "calibration fit 2003->2014 (mean over replicates)"],
         ["baseline P_RF only", "", "", "", round(base_score["FoM"], 4), base_score["hits"], base_score["misses"],
          base_score["false_alarms"], "top 6,125 eligible cells by P_RF"]]), args.overwrite)

    print("\n[4/4] Simulated 2014 (selected parameters, seed 42) and quicklook")
    u_sel = sims[(best[0], best[1], best[2])]
    c3.write_raster_guarded(SIM_TIF, np.where(aoi_mask, u_sel.astype("uint8"), 255)[None], ["urban_simulated_2014"],
                            "uint8", 255, grid, {"MODEL": f"RF-CA N {best[0]}, alpha {best[1]}, epsilon {best[2]}, seed 42",
                                                 "NOTE": "calibration fit 2003->2014; not a prediction",
                                                 "SCRIPT": "scripts/27_ca_calibration_2003_2014.py"}, args.overwrite)
    with contextlib.redirect_stdout(io.StringIO()):
        c3.check_export(SIM_TIF, ["urban_simulated_2014"], "uint8", 255, grid, aoi_mask)
    print(f"    PASS  grid check: {c3.rel(SIM_TIF)}")
    sim_g = u_sel & ~u03 & score_mask
    with rasterio.open(FEAT14) as src:
        f3 = src.read([3, 2, 1]).astype("float64")
    rgb = np.dstack([np.clip((x - np.percentile(x[aoi_mask], 2)) / (np.percentile(x[aoi_mask], 98) - np.percentile(x[aoi_mask], 2)),
                             0, 1) for x in f3] + [aoi_mask.astype(float)])
    lays = [(u03 & civil, OLD_C, 0.7, "urban 2003 (start)"), (sim_g & obs_c, HIT_C, 0.95, f"hits ({int((sim_g & obs_c).sum()):,})"),
            (obs_c & ~sim_g, MISS_C, 0.95, f"misses ({int((obs_c & ~sim_g).sum()):,})"),
            (sim_g & ~obs_c, FA_C, 0.95, f"false alarms ({int((sim_g & ~obs_c).sum()):,})")]
    ov = np.zeros(aoi_mask.shape + (4,))
    for m, col, a, _ in lays:
        ov[m] = matplotlib.colors.to_rgba(col, a)
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    nr, nc = np.nonzero(aoi_mask & (py >= 2962000.0))
    zooms = (("Whole AOI", extent), ("City and the plains", (587.6, 595.3, 2955.6, 2962.4)),
             ("South", (591.4, 594.4, 2952.0, 2957.0)),
             ("North-resorts zone", ((b["xmin"] + nc.min() * PIXEL) / 1e3 - 0.2, (b["xmin"] + (nc.max() + 1) * PIXEL) / 1e3 + 0.2,
                                     2962.0, (b["ymax"] - nr.min() * PIXEL) / 1e3 + 0.1)))
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(1, 4, figsize=(19, 8.2), dpi=140, facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [0.62, 1, 0.9, 1]})
    for ax, (zname, (zx0, zx1, zy0, zy1)) in zip(axes, zooms):
        ax.imshow(rgb, extent=extent, interpolation="nearest")
        ax.imshow(ov, extent=extent, interpolation="nearest")
        ex, ey = aoi.exterior.xy
        ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=INK, lw=0.6)
        ax.set_xlim(zx0, zx1)
        ax.set_ylim(zy0, zy1)
        ax.set_title(zname, loc="left", color=INK, fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7, colors=MUTED)
    fig.legend(handles=[Patch(color=c, alpha=a, label=lab) for _, c, a, lab in lays], loc="lower left",
               bbox_to_anchor=(0.01, -0.02), frameon=False, ncol=4, labelcolor=INK2)
    fig.suptitle(f"Safaga RF-CA calibration fit 2003 -> 2014 (N {best[0]}, alpha {best[1]}, epsilon {best[2]}; "
                 f"FoM {best[4]:.3f}; civilian domain). Background: 2014 Landsat composite",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    c3.write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 27 COMPLETE (CA calibrated on 2003->2014; no 2025 prediction).")


if __name__ == "__main__":
    main()
