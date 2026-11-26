"""
Step 63 - Terrain (and geology) drivers in the RF-CA chain; validation 2025, scenarios 2035 and chained 2045.

Safaga Urban Growth Modeling (MSc thesis) - Chapter 5 revision for Google Colab.

  PRE-REGISTERED before running: Revision_TerrainDrivers/preregistration_terrain_drivers.md (2026-11-25).
  M0 = Step 38 (5 drivers). M1 = M0 + elevation + tpi + dist_wadi. M2 = M1 + geology (one-hot; only if the
  digitised Chapter 1 geology raster exists: Drivers/geology_units.tif, uint8 unit codes, 0 / 255 = no data).
  Everything else is the Step 38 chain (terrain mask, road rule, samples, RF, CA grid, validation, Step 35
  scenarios) and the Step 55 chained 2045 rules. Adoption: highest 2025 FoM above M0's (post-validation rule).

Outputs: Revision_TerrainDrivers/
  63_numbers_<model>.json      every number of each model run
  63_model_comparison.csv      M0 / M1 / (M2) side by side
  63_driver_correlations.csv   Spearman rho on the 2003-2014 RF samples
  Safaga_<layer>_<model>.tif   growth probability, predicted 2025, 2035 and 2045 scenario maps
  drv_elevation.tif, drv_tpi.tif, drv_dist_wadi.tif

Run (Colab or local):  python scripts/63_terrain_drivers_chain.py [--models M0 M1 M2] [--overwrite]
"""

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label, uniform_filter
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s38", ROOT / "scripts" / "38_terrain_rule_revision.py")
s38 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s38)

AOI, D, PIXEL, NODATA = s38.AOI, s38.CIVIL, s38.PIXEL, s38.NODATA
OUT = ROOT / "Revision_TerrainDrivers"
BASE_FOM_M0 = 0.2234            # Step 38 validation FoM (pre-registered reference)
TPI_WIN, RHO_MAX = 11, 0.90
GEOLOGY_TIF = "Drivers/geology_units.tif"


def km2(px):
    return round(int(px) * 0.0009, 2)


# ------------------------------------------------------------------ static drivers
def terrain_drivers():
    elev = s38.band("2003", "Elevation")
    valid = AOI & (elev > -1000)
    e0 = np.where(valid, elev, 0.0)
    mean = uniform_filter(e0, TPI_WIN, mode="constant") / np.maximum(
        uniform_filter(valid.astype("float64"), TPI_WIN, mode="constant"), 1e-9)
    tpi = np.where(valid, elev - mean, 0.0)
    con = s38.rd("Model/Safaga_Constraints_Planned_2035.tif")
    wadi = AOI & (con != 255) & ((con & 4) > 0)
    dist_wadi = distance_transform_edt(~wadi) * PIXEL
    f = s38.f32
    return {"elevation": f(np.where(valid, elev, 0.0)), "tpi": f(tpi), "dist_wadi": f(dist_wadi)}, wadi


def geology_driver():
    p = ROOT / GEOLOGY_TIF
    if not p.exists():
        return None
    g = s38.rd(GEOLOGY_TIF).astype(int)
    known = AOI & (g >= 1) & (g <= 11)
    _, (ri, ci) = distance_transform_edt(~known, return_indices=True)     # Amendment A (2): nearest mapped unit
    g = np.where(known, g, g[ri, ci])
    groups = {"geo_G1_coastal": [1], "geo_G2_wadi": [2], "geo_G3_sedimentary": [3, 4, 5],
              "geo_G4_basement": [6, 7, 8, 9, 10, 11]}                  # Amendment A (1)
    return {k: (np.isin(g, v) & AOI).astype("float64") for k, v in groups.items()}


# ------------------------------------------------------------------ chain (Step 38 run + extra static columns)
def run(M, extra, log=print, demand_override=None):
    """s38.run with the static driver columns `extra` (dict name -> array) appended to every state."""
    ex_names = list(extra)
    EX = [extra[k] for k in ex_names]

    def stack(u, r):
        return np.stack([s38.f32(s38.edt_m(u & D)), s38.f32(s38.edt_m(r)), dist_coast, slope, dist_port] + EX, -1)

    M = M & AOI
    F03 = (s38.rd("Final_Products/Safaga_Urban_2003_Final.tif") == 1) & AOI
    F14 = (s38.rd("Final_Products/Safaga_Urban_2014_Final.tif") == 1) & AOI
    F25 = (s38.rd("Final_Products/Safaga_Urban_2025_Observed.tif") == 1) & AOI
    r03, r14, r25 = s38.roads(F03) & ~M, s38.roads(F14) & ~M, s38.roads(F25) & AOI & ~M
    U03, U14, U25 = F03 & ~M, F14 & ~M, F25 & ~M
    slope = s38.rd("Drivers/drv2003_slope.tif").astype("float64")
    dist_coast = s38.rd("Drivers/drv2003_dist_coast.tif").astype("float64")
    dist_port = s38.rd("Drivers/drv2003_dist_port.tif").astype("float64")
    w03, w14, w25 = s38.water("2003"), s38.water("2014"), s38.water("2025")
    zones = s38.zone_masks()
    names = ["dist_urban", "dist_roads", "dist_coast", "slope", "dist_port"] + ex_names
    R = {"names": names, "U03": U03, "U14": U14, "U25": U25, "r25": r25}

    # calibration 2003-2014
    growth1 = U14 & ~U03 & ~r14 & D
    domain1 = D & ~U03 & ~r14
    demand1 = int(growth1.sum())
    X03 = stack(U03, r03)
    rf1 = s38.rf_block(domain1 & ~w03, growth1, X03, log, "RF 2003-2014")
    prob1 = np.where(AOI, rf1["prob"], 0.0).astype("float64")
    elig1 = D & ~U03 & ~w03
    score1 = D & ~U03 & ~r14
    obs1 = growth1 & score1
    grid1, best1, base1, _ = s38.ca_grid(U03, prob1, elig1, obs1, score1, demand1, 11, log, "CA 2003-2014")
    n1, a1, e1 = best1[0], best1[1], best1[2]
    xs = X03[rf1["rows"], rf1["cols"]]
    rho = spearmanr(xs).correlation
    R.update(rf1=rf1, grid1=grid1, best1=best1, base1=base1, rho=np.atleast_2d(rho), growth1=growth1)

    # predicted 2025 and validation
    X14 = stack(U14, r14)
    p14 = np.full(AOI.shape, NODATA, "float32")
    p14[AOI] = rf1["rf"].predict_proba(X14[AOI])[:, 1].astype("float32")
    prob14 = np.where(AOI, p14, 0.0).astype("float64")
    elig14 = D & ~U14 & ~w14
    zero = np.zeros(AOI.shape, np.int8)
    u_pred, _ = s38.allocate(U14, prob14, elig14, zero, [demand1], n1, a1, e1, s38.SEED, 11)
    tp = np.where(elig14, prob14, -np.inf).ravel()
    top = np.zeros(tp.size, bool)
    top[np.lexsort((np.arange(tp.size), -tp))[:demand1]] = True
    u_ref = U14 | top.reshape(AOI.shape)
    growth2 = U25 & ~U14 & ~r25 & D
    dom2 = D & ~w14 & ~U14 & ~r25
    obs2 = growth2 & dom2
    junction = AOI & (s38.PX >= s38.JUNCTION[0]) & (s38.PX <= s38.JUNCTION[1]) & \
        (s38.PY >= s38.JUNCTION[2]) & (s38.PY <= s38.JUNCTION[3])
    preds = {"RF-CA": u_pred, "P_RF only": u_ref, "no change": U14.copy()}
    val, multi, vzone = {}, {}, {}
    for vn, d in (("full", dom2), ("no_junction", dom2 & ~junction)):
        o = growth2 & d
        for m, u in preds.items():
            sim = u & ~U14
            val[f"{vn}|{m}"] = s38.metrics(o, sim, d)
            for k in (1, 3, 5):
                multi[f"{vn}|{m}|{k * PIXEL}"] = s38.multires(o, sim, d, k)["agreement"]
            for z, zm in zones:
                vzone[f"{vn}|{m}|{z}"] = s38.metrics(o & zm, sim & zm, d & zm)
    log(f"  validation 2025 FoM RF-CA {val['full|RF-CA']['FoM']:.4f}; P_RF only {val['full|P_RF only']['FoM']:.4f}; "
        f"without junction {val['no_junction|RF-CA']['FoM']:.4f}")
    R.update(prob14=p14, u_pred=u_pred, u_ref=u_ref, val=val, multi=multi, vzone=vzone, obs2=obs2,
             pred_zone=[int((u_pred & ~U14 & zm).sum()) for _, zm in zones])

    # recalibration 2014-2025
    rf2 = s38.rf_block(dom2, growth2, X14, log, "RF 2014-2025")
    prob2 = np.where(AOI, rf2["prob"], 0.0).astype("float64")
    elig2 = D & ~U14 & ~w14
    demand2 = int(obs2.sum())
    grid2, best2, base2, _ = s38.ca_grid(U14, prob2, elig2, obs2, dom2, demand2, 11, log, "CA 2014-2025")
    n2, a2, e2 = best2[0], best2[1], best2[2]
    if a2 != 0:
        raise SystemExit("alpha != 0 selected: Step 35 allocation assumes alpha 0 - decision for the author")
    R.update(rf2=rf2, grid2=grid2, best2=best2, base2=base2, demand2=demand2)

    # 2035 scenarios (Step 35) and chained 2045 (Step 55)
    con = s38.rd("Model/Safaga_Constraints_Planned_2035.tif")
    c_slope = AOI & (slope > s38.TH["2025"]["T_s"])
    c_coast = AOI & (dist_coast <= s38.UPA_SETBACK_M)
    c_flood = AOI & (con != 255) & ((con & 4) > 0)
    demand = round(demand2 * 10 / 11) if demand_override is None else int(demand_override)
    xt2 = X14[rf2["rows"], rf2["cols"]]

    def project(u0, state_u, sc):
        X = stack(state_u, r25)
        p = np.full(AOI.shape, NODATA, "float32")
        p[AOI] = rf2["rf"].predict_proba(X[AOI])[:, 1].astype("float32")
        prob = np.where(AOI, p, 0.0).astype("float64")
        elig = D & ~u0 & ~w25
        if sc == "Planned":
            elig = elig & ~(c_slope | c_coast | c_flood)
        if int(elig.sum()) < demand:
            raise SystemExit(f"{sc}: eligible {int(elig.sum())} < demand {demand} - stop (pre-registered)")
        kw = {"nb_exclude": r25, "infill": True} if sc == "Compact" else {}
        u, tie = s38.allocate35(u0, prob, elig, n2, e2, demand, 10, **kw)
        out_rng = [round(float(((X[elig][:, j] < xt2[:, j].min()) | (X[elig][:, j] > xt2[:, j].max())).mean() * 100), 2)
                   for j in range(X.shape[-1])]
        return u, p, int(elig.sum()), tie, out_rng

    def indicators(u, u0, new_ref, omega_src):
        new = u & ~u0
        lab, npatch = label(new, structure=np.ones((3, 3), bool))
        d0 = distance_transform_edt(~(u0 & D)) * PIXEL
        omega = s38.neighbour_share(omega_src, n2)
        return {"total_px": int(u.sum()), "civil_px": int((u & D).sum()),
                **{z: int((u & D & zm).sum()) for z, zm in zones}, "new_px": int(new.sum()),
                "overlap_bau": round(100 * float((new & new_ref).sum()) / new.sum(), 1),
                "flood_px": int((new & c_flood).sum()), "coast_px": int((new & c_coast).sum()),
                "slope_px": int((new & c_slope).sum()), "patches": int(npatch),
                "mean_patch": round(new.sum() / npatch, 1),
                "infill_pct": round(100 * float((new & (omega >= s38.INFILL_SHARE - 1e-9)).sum()) / new.sum(), 1),
                "d_p90": round(float(np.percentile(d0[new], 90)), 1), "d_max": round(float(d0[new].max()), 1)}

    maps35, maps45, info = {}, {}, {}
    for sc in ("BAU", "Compact", "Planned"):
        u35, p25, el35, tie35, rng35 = project(U25, U25, sc)
        maps35[sc] = u35
        info[sc] = {"prob2035": p25, "elig35": el35, "tie35": tie35, "outrng35": rng35}
    for sc in ("BAU", "Compact", "Planned"):
        u45, p35, el45, tie45, rng45 = project(maps35[sc], maps35[sc], sc)
        maps45[sc] = u45
        info[sc].update(prob2045=p35, elig45=el45, tie45=tie45, outrng45=rng45,
                        elig_after45=el45 - int((u45 & ~maps35[sc]).sum()))
    ind35, ind45 = {}, {}
    for sc in ("BAU", "Compact", "Planned"):
        ind35[sc] = indicators(maps35[sc], U25, maps35["BAU"] & ~U25, U25 & ~r25)
        ind45[sc] = indicators(maps45[sc], maps35[sc], maps45["BAU"] & ~maps35["BAU"], maps35[sc] & ~r25)
        cum = maps45[sc] & ~U25
        cum_b = maps45["BAU"] & ~U25
        ind45[sc]["overlap_bau_cum"] = round(100 * float((cum & cum_b).sum()) / cum.sum(), 1)
    log("  2035 civilian km2: " + ", ".join(f"{s} {km2(ind35[s]['civil_px'])}" for s in ind35) +
        " | 2045: " + ", ".join(f"{s} {km2(ind45[s]['civil_px'])}" for s in ind45))
    R.update(maps35=maps35, maps45=maps45, info=info, ind35=ind35, ind45=ind45, demand=demand,
             civil25=int((U25 & D).sum()))
    return R


def numbers(R):
    N = {"drivers": R["names"]}
    for k in ("rf1", "rf2"):
        rf = R[k]
        N[k] = {"auc": [float(rf["cv_mean"][0]), float(rf["cv_sd"][0])], "f1": [float(rf["cv_mean"][1]),
                float(rf["cv_sd"][1])], "growth_samples": int(rf["y"].sum()), "blocks": rf["n_blocks"],
                "importance": {n: [float(a), float(b)] for n, a, b in zip(R["names"], rf["imp_mean"], rf["imp_sd"])}}
    N.update(ca1=R["best1"], prf1=R["base1"], grid1=R["grid1"], ca2=R["best2"], prf2=R["base2"], grid2=R["grid2"],
             validation=R["val"], multires=R["multi"], validation_zone=R["vzone"], pred_zone=R["pred_zone"],
             demand2=R["demand2"], demand=R["demand"], civil25=R["civil25"], ind35=R["ind35"], ind45=R["ind45"],
             projection={s: {k: v for k, v in d.items() if not k.startswith("prob")} for s, d in R["info"].items()},
             rho=R["rho"].tolist())
    return N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["M0", "M1", "M2"])
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    logf = open(OUT / "63_run_log.txt", "a", encoding="utf-8")

    def log(s=""):
        print(s)
        logf.write(s + "\n")
        logf.flush()

    massif, hills = s38.terrain_mask()
    M = massif | hills
    terr, wadi = terrain_drivers()
    geo = geology_driver()
    for nm, arr in terr.items():
        np.save(OUT / f"drv_{nm}.npy", arr.astype("float32"))
    specs = {"M0": {}, "M1": dict(terr)}
    if geo:
        specs["M2"] = {**terr, **geo}
    results = {}
    for m in a.models:
        if m not in specs:
            log(f"{m}: skipped (geology raster {GEOLOGY_TIF} not found)")
            continue
        log(f"\n=== {m}: drivers 5 + {list(specs[m])}")
        R = run(M, specs[m], log)
        # collinearity rule (pre-registered): report; drop and re-run if violated
        names, rho = R["names"], R["rho"]
        drop = [names[j] for j in range(5, len(names))
                if any(abs(rho[j, i]) >= RHO_MAX for i in range(j))]
        if drop:
            log(f"  collinearity rule: dropping {drop} and re-running")
            R = run(M, {k: v for k, v in specs[m].items() if k not in drop}, log)
        N = numbers(R)
        N["dropped_collinear"] = drop
        (OUT / f"63_numbers_{m}.json").write_text(json.dumps(N, indent=1, default=lambda o: o.tolist()
                                                             if hasattr(o, "tolist") else str(o)), encoding="utf-8")
        with open(OUT / f"63_driver_correlations_{m}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["driver"] + R["names"])
            for n_, row in zip(R["names"], R["rho"]):
                w.writerow([n_] + [round(float(x), 3) for x in row])
        np.savez_compressed(OUT / f"63_maps_{m}.npz", u_pred=R["u_pred"], u_ref=R["u_ref"], prob14=R["prob14"],
                            obs2=R["obs2"], U14=R["U14"], U25=R["U25"],
                            **{f"u35_{s}": R["maps35"][s] for s in R["maps35"]},
                            **{f"u45_{s}": R["maps45"][s] for s in R["maps45"]},
                            **{f"p35_{s}": R["info"][s]["prob2035"] for s in R["info"]},
                            **{f"p45_{s}": R["info"][s]["prob2045"] for s in R["info"]})
        results[m] = N
    # adoption rule
    cand = {m: results[m]["validation"]["full|RF-CA"]["FoM"] for m in results if m != "M0"}
    passing = {m: f for m, f in cand.items() if round(f, 4) > BASE_FOM_M0}
    adopted = max(passing, key=passing.get) if passing else "M0"
    log(f"\nADOPTION (pre-registered, post-validation): candidates {cand}; adopted {adopted}")
    (OUT / "63_adopted.txt").write_text(adopted, encoding="utf-8")


if __name__ == "__main__":
    main()
