"""
Step 55 - Chained 2045 scenarios (BAU, Compact, Planned) with the recalibrated RF-CA of the terrain-rule chain.

Safaga Urban Growth Modeling (MSc thesis).

  PRE-REGISTERED before running: 2045/preregistration_2045.md (2026-11-14). Reporting only.
  One 10-year step 2035 -> 2045 from the simulated 2035 map of each scenario (Step 38 terrain-rule chain).
  No new calibration: the Step 38 recalibrated RF (2014 -> 2025) and its CA selection N 5, alpha 0, epsilon 0;
  demand 6,480 px = 648 px/yr x 10 in every scenario. dist_urban is recomputed from each scenario's 2035 map
  (civilian urban) and the neighbourhood every year from the simulated map; dist_roads stays R25 (no road layer
  after 2025); dist_coast, slope, dist_port static. Eligibility and constraints per scenario as in 2035
  (civilian, not urban 2035, not water 2025; Compact: infill priority, R25 excluded from the neighbourhood
  source; Planned: minus slope > T_s 2025, 200 m coastal setback, MERIT wadi / flood screening zone).
  First the Step 38 chain is re-run and must reproduce its 7 rasters pixel-identically (else nothing is written).

Outputs (new folder 2045/; nothing existing is modified):
  2045/Safaga_Urban_2045_{BAU,Compact,Planned}.tif                    1 urban, 0 non-urban, 255 outside the AOI
  2045/Safaga_GrowthProbability_2035_2045_{BAU,Compact,Planned}.tif   P_RF in the 2035 state, -9999 outside
  2045/55_scenarios_2045.csv (UTF-8 with BOM), 2045/55_run_log.txt

Run:  C:/Users/DELL/anaconda3/python.exe scripts/55_predicted_2045.py [--overwrite]
"""

import argparse
import contextlib
import hashlib
import importlib.util
import io
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s38 = load("s38", ROOT / "scripts" / "38_terrain_rule_revision.py")
c3 = load("comp2003", ROOT / "scripts" / "03_composite2003_features.py")     # grid-checked writers
AOI, PIXEL = s38.AOI, s38.PIXEL
OUT = ROOT / "2045"
SCEN = ("BAU", "Compact", "Planned")
START = {nm: ROOT / "Revision_TerrainRule" / f"Safaga_Urban_2035_{nm}_terrain.tif" for nm in SCEN}
START_SHA = {"BAU": "5b55ccf0bb6427b13418a5163185d23309267fe8cb652bf7812e47dd5cbc2ef9",       # preregistration_2045.md
             "Compact": "2bea47ffb92688ffc2ee5077b1323ff343c8bc17ebe30e236d99e794771c6a5d",
             "Planned": "a3bbb97ed2de167fbcae50771025a3a0f2539fc3095d6788c77773fddaecc26d"}
MAP_TIF = {nm: OUT / f"Safaga_Urban_2045_{nm}.tif" for nm in SCEN}
PROB_TIF = {nm: OUT / f"Safaga_GrowthProbability_2035_2045_{nm}.tif" for nm in SCEN}
TABLE_CSV, LOG_TXT = OUT / "55_scenarios_2045.csv", OUT / "55_run_log.txt"
N_CA, ALPHA, EPS, RATE, YEARS = 5, 0.0, 0.0, 648, 10          # pre-registered; no new calibration
DEMAND = RATE * YEARS
DEMAND_2035 = 6480
DRIVERS = ("dist_urban", "dist_roads", "dist_coast", "slope", "dist_port")   # Step 38 RF column order
URBAN_NODATA = 255


def km2(px):
    return float(Decimal(int(px)) * Decimal("0.0009"))


def reproduce_step38(R):
    """The chain with the terrain mask must reproduce the Step 38 rasters (as scripts/39 --check38)."""
    pairs = [("Growth 2003-2014", R["growth1"], "Safaga_Growth_2003_2014_terrain.tif"),
             ("Growth 2014-2025", R["obs2"], "Safaga_Growth_2014_2025_terrain.tif"),
             ("Predicted 2025 RF-CA", R["u_pred"], "Safaga_Predicted_2025_terrain.tif"),
             ("Predicted 2025 P_RF only", R["u_ref"], "Safaga_Predicted_2025_PRFonly_terrain.tif")]
    pairs += [(f"2035 {nm}", R["maps35"][nm], START[nm].name) for nm in SCEN]
    out = []
    for nm, a, fn in pairs:
        b = s38.rd(f"Revision_TerrainRule/{fn}") == 1
        out.append((nm, int(((a & AOI) != b).sum())))
    return out


def main():
    parser = argparse.ArgumentParser(description="Step 55: chained 2045 scenarios.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    log("[1/5] Start maps (SHA-256 fixed in 2045/preregistration_2045.md)")
    for nm in SCEN:
        sha = hashlib.sha256(START[nm].read_bytes()).hexdigest()
        log(f"    {'PASS' if sha == START_SHA[nm] else 'FAIL'}  {c3.rel(START[nm])}")
        if sha != START_SHA[nm]:
            c3.stop(f"{c3.rel(START[nm])} differs from the pre-registered start map.")

    log("\n[2/5] Step 38 chain re-run with the terrain mask (must reproduce its rasters)")
    massif, hills = s38.terrain_mask()
    R = s38.run(massif | hills, log=log)
    rep = reproduce_step38(R)
    for nm, nd in rep:
        log(f"    {'PASS' if nd == 0 else 'FAIL'}  {nm:28s} ({nd} px differ)")
    sel = tuple(R["best2"][:3])
    log(f"  recalibration selection (N, alpha, eps) = {sel}; demand 2025-2035 = {R['demand35']}")
    if any(nd for _, nd in rep) or sel != (N_CA, ALPHA, EPS) or R["demand35"] != DEMAND_2035:
        c3.stop("The Step 38 chain is not reproduced (or its selection / demand differs); nothing written.")

    D, r25, U25 = R["D"], R["r25"], R["U25"]
    rf = R["rf2"]["rf"]
    slope = s38.rd("Drivers/drv2003_slope.tif").astype("float64")
    dist_coast = s38.rd("Drivers/drv2003_dist_coast.tif").astype("float64")
    dist_port = s38.rd("Drivers/drv2003_dist_port.tif").astype("float64")
    X14 = np.stack([s38.f32(s38.edt_m(R["U14"] & D)), s38.f32(s38.edt_m(R["r14"])), dist_coast, slope, dist_port],
                   axis=-1)
    xt = X14[R["rf2"]["rows"], R["rf2"]["cols"]]            # RF training samples (Step 38 recalibration)
    w25 = s38.water("2025")
    con = s38.rd("Model/Safaga_Constraints_Planned_2035.tif")
    c_slope = AOI & (slope > s38.TH["2025"]["T_s"])
    c_coast = AOI & (dist_coast <= s38.UPA_SETBACK_M)
    c_flood = AOI & (con != URBAN_NODATA) & ((con & 4) > 0)
    constr = c_slope | c_coast | c_flood
    d_roads = s38.f32(s38.edt_m(r25))

    log(f"\n[3/5] RF-CA 2035 -> 2045 (N {N_CA}, alpha {ALPHA}, epsilon {EPS}; demand {DEMAND:,} px = {RATE} px/yr x "
        f"{YEARS})")
    res = {}
    for nm in SCEN:
        u35 = (s38.rd(f"Revision_TerrainRule/{START[nm].name}") == 1) & AOI
        X35 = np.stack([s38.f32(s38.edt_m(u35 & D)), d_roads, dist_coast, slope, dist_port], axis=-1)
        p35 = np.full(AOI.shape, s38.NODATA, "float32")
        p35[AOI] = rf.predict_proba(X35[AOI])[:, 1].astype("float32")
        prob = np.where(AOI, p35, 0.0).astype("float64")
        elig = D & ~u35 & ~w25 & (~constr if nm == "Planned" else True)
        log(f"  {nm}: eligible {int(elig.sum()):,} px")
        if elig.sum() < DEMAND:
            c3.stop(f"{nm}: eligible land ({int(elig.sum()):,} px) is smaller than the demand ({DEMAND:,} px); "
                    "demand and constraints are not changed (pre-registered rule 6).")
        compact = nm == "Compact"
        u45, tie = s38.allocate35(u35, prob, elig, N_CA, EPS, DEMAND, YEARS,
                                  nb_exclude=r25 if compact else None, infill=compact)
        new = u45 & ~u35
        ok = int(new.sum()) == DEMAND and not (new & ~elig).any()
        log(f"    {'PASS' if ok else 'FAIL'}  {int(new.sum()):,} new cells, all eligible; allocated with TP <= 0: {tie}")
        if not ok:
            c3.stop(f"{nm}: demand not met or non-eligible cells allocated.")
        out_rng = [float(((X35[elig][:, j] < xt[:, j].min()) | (X35[elig][:, j] > xt[:, j].max())).mean() * 100)
                   for j in range(len(DRIVERS))]
        res[nm] = dict(u35=u35, u45=u45, new=new, p35=p35, elig=elig, tie=tie, out_rng=out_rng)

    log("\n[4/5] 2045 maps and growth probability (master grid, automatic checks)")
    OUT.mkdir(exist_ok=True)
    grid = s38.GRID
    for nm in SCEN:
        r = res[nm]
        c3.write_raster_guarded(MAP_TIF[nm], np.where(AOI, r["u45"].astype("uint8"), URBAN_NODATA)[None], ["urban"],
                                "uint8", URBAN_NODATA, grid,
                                {"STATUS": f"Predicted 2045, {nm} scenario (chained from 2035; terrain-rule chain)",
                                 "START": f"{c3.rel(START[nm])} (SHA-256 {START_SHA[nm]})",
                                 "MODEL": f"Step 38 recalibrated RF 2014-2025 + CA N {N_CA}, alpha {ALPHA}, epsilon {EPS}",
                                 "DEMAND": f"{DEMAND} px = {RATE} px/yr x {YEARS} years",
                                 "VALUES": "1 = urban, 0 = non-urban, 255 = NoData outside the AOI",
                                 "PREREGISTRATION": "2045/preregistration_2045.md",
                                 "SCRIPT": "scripts/55_predicted_2045.py"}, args.overwrite)
        c3.write_raster_guarded(PROB_TIF[nm], r["p35"][None], ["P_RF"], "float32", s38.NODATA, grid,
                                {"MODEL": "Step 38 recalibrated RF (2014 -> 2025)", "DRIVERS": ", ".join(DRIVERS),
                                 "STATE": f"2035 {nm} (dist_urban from the 2035 map; dist_roads R25; static drivers)",
                                 "NOTE": "balanced sampling inflates the probabilities; the CA allocates by rank",
                                 "SCRIPT": "scripts/55_predicted_2045.py"}, args.overwrite)
        with contextlib.redirect_stdout(io.StringIO()):
            arr = c3.check_export(MAP_TIF[nm], ["urban"], "uint8", URBAN_NODATA, grid, AOI)[0]
            parr = c3.check_export(PROB_TIF[nm], ["P_RF"], "float32", s38.NODATA, grid, AOI)[0]
        ok = (np.array_equal(arr == 1, r["u45"]) and set(np.unique(arr[AOI]).tolist()) <= {0, 1}
              and np.array_equal(parr, r["p35"]))
        log(f"    {'PASS' if ok else 'FAIL'}  grid check, values {{0, 1}}, identical to the simulation: "
            f"{c3.rel(MAP_TIF[nm])}, {c3.rel(PROB_TIF[nm])}")
        if not ok:
            c3.stop(f"{nm}: written rasters differ from the simulation.")

    log("\n[5/5] Indicators (pre-registered list)")
    zones = s38.zone_masks()
    new_bau, cum_bau = res["BAU"]["new"], res["BAU"]["u45"] & ~U25
    ind = {nm: {} for nm in SCEN}
    for nm in SCEN:
        r, v = res[nm], ind[nm]
        u35, u45, new = r["u35"], r["u45"], r["new"]
        cum = u45 & ~U25
        lab, npatch = label(new, structure=np.ones((3, 3), bool))
        d35 = distance_transform_edt(~(u35 & D)) * PIXEL
        omega35 = s38.neighbour_share(u35 & ~r25, N_CA)
        v["start_civil"] = km2((u35 & D).sum())
        v["total"], v["civil"] = km2(u45.sum()), km2((u45 & D).sum())
        for z, zm in zones:
            v[z] = km2((u45 & D & zm).sum())
        v["change_pct"] = round(100 * (v["civil"] - v["start_civil"]) / v["start_civil"], 1)
        v["new_px"] = int(new.sum())
        v["overlap"] = round(100 * float((new & new_bau).sum()) / new.sum(), 1)
        v["overlap_cum"] = round(100 * float((cum & cum_bau).sum()) / cum.sum(), 1)
        for key, m in (("flood", c_flood), ("coast", c_coast), ("slope", c_slope)):
            v[key] = int((new & m).sum())
        v["patches"], v["mean_patch"] = int(npatch), round(float(new.sum()) / npatch, 1)
        v["infill"] = round(100 * float((new & (omega35 >= s38.INFILL_SHARE - 1e-9)).sum()) / new.sum(), 1)
        v["d_p90"], v["d_max"] = round(float(np.percentile(d35[new], 90)), 1), round(float(d35[new].max()), 1)
        for d, pct in zip(DRIVERS, r["out_rng"]):
            v["out_" + d] = round(pct, 2)
        v["elig_before"], v["elig_after"] = int(r["elig"].sum()), int((r["elig"] & ~u45).sum())
        v["tie"] = int(r["tie"])

    spec = ([("start_civil", "civilian urban 2035 (start)", "العمران المدني 2035 (البداية)", "km2"),
             ("total", "urban 2045 total", "العمران الإجمالي 2045", "km2"),
             ("civil", "urban 2045 civilian", "العمران المدني 2045", "km2")]
            + [(z, f"civilian 2045 {z}", f"منه في {a}", "km2")
               for z, a in zip([z for z, _ in zones], ("الجنوب", "المدينة", "الشمال والمنتجعات"))]
            + [("change_pct", "civilian change 2035-2045", "التغير في العمران المدني 2035-2045", "%"),
               ("new_px", "new urban 2035-2045", "النمو الجديد 2035-2045", "px"),
               ("overlap", "overlap with BAU growth 2035-2045", "التطابق مع نمو BAU (2035-2045)", "%"),
               ("overlap_cum", "overlap with BAU growth 2025-2045 (cumulative)", "التطابق مع نمو BAU التراكمي (2025-2045)", "%")])
    for key, en, ar in (("flood", "growth in wadi / flood zone", "النمو داخل نطاق الأودية والسيول"),
                        ("coast", "growth within 200 m coastal setback", "النمو داخل حرم الشاطئ 200 م"),
                        ("slope", "growth on slope > 8.08 deg", "النمو على انحدار > 8.08°")):
        spec += [(key, en, ar, "px"), (key + "#km2", en, ar, "km2")]
    spec += [("patches", "new patches", "عدد البقع الجديدة", "count"),
             ("mean_patch", "mean new patch size", "متوسط حجم البقعة", "px"),
             ("infill", "growth in infill cells (5x5 share >= 0.5 in 2035)", "نسبة الملء الداخلي", "%"),
             ("d_p90", "distance to civilian urban 2035, p90", "البعد عن عمران 2035 - المئين 90", "m"),
             ("d_max", "distance to civilian urban 2035, max", "البعد عن عمران 2035 - الأقصى", "m")]
    spec += [("out_" + d, f"eligible cells outside the training range: {d}", f"الاستقراء خارج مدى التدريب: {d}", "%")
             for d in DRIVERS]
    spec += [("elig_before", "eligible land before the 2045 step (2035 state)", "الأرض المؤهلة قبل خطوة 2045", "px"),
             ("elig_before#km2", "eligible land before the 2045 step (2035 state)", "الأرض المؤهلة قبل خطوة 2045", "km2"),
             ("elig_after", "eligible land after the 2045 step", "الأرض المؤهلة بعد خطوة 2045", "px"),
             ("elig_after#km2", "eligible land after the 2045 step", "الأرض المؤهلة بعد خطوة 2045", "km2"),
             ("tie", "growth allocated with TP <= 0", "خلايا خُصصت بإمكانية تحول = 0", "px")]

    def val(nm, key):
        if key.endswith("#km2"):
            return km2(ind[nm][key[:-4]])
        return ind[nm][key]

    rows = [[en, ar, unit] + [val(nm, key) for nm in SCEN] for key, en, ar, unit in spec]
    for r in rows:
        log(f"  {r[0] + ' (' + r[2] + ')':<66}" + "".join(f"{x!s:>12}" for x in r[3:]))
    c3.write_bytes_guarded(TABLE_CSV, b"\xef\xbb\xbf" + c3.csv_bytes(["indicator", "indicator_ar", "unit", *SCEN], rows),
                           args.overwrite)
    log("\nSTEP 55 COMPLETE: chained 2045 scenarios written to 2045/.")
    c3.write_bytes_guarded(LOG_TXT, ("\n".join(lines) + "\n").encode("utf-8"), args.overwrite)


if __name__ == "__main__":
    main()
