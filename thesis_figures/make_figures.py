"""Thesis chapter figures 3-12 (version v3, terrain rule, Step 38).

Run from the project root:
    python thesis_figures/make_figures.py
Outputs: thesis_figures/output/Fig03_*.png ... Fig12_*.png (same pixel sizes as the chapter images).
Requires: the project data (frozen maps, drivers, feature stacks), scikit-learn etc. as for Step 38, and
Playwright + Chromium for the Arabic charts (pip install playwright; python -m playwright install chromium).
"""
from _chain import OUT_DIR, PY, ZONES, chain_results
import maps
from charts import render
from make_charts import fig3, fig5, fig7, fig10, fig12

R = chain_results()
D = R["D"]
zones = [(z, (PY >= lo) & (PY < hi)) for z, lo, hi in ZONES]


def km(m):
    return float(m.sum()) * 900 / 1e6


def out(name):
    return str(OUT_DIR / name)


# ---- maps (matplotlib)
maps.fig4(R, out("Fig04_Urban_Maps_EN.png"))
maps.fig6(R, out("Fig06_Growth_Maps_EN.png"))
maps.fig8(R, out("Fig08_Probability_Prediction_EN.png"))
h, m, f = maps.fig9(R, out("Fig09_Validation_Map_EN.png"))
maps.fig11(R, out("Fig11_Scenarios_2035_EN.png"), R["demand35"])
print(f"maps written; validation hits / misses / false alarms = {h} / {m} / {f}")

# ---- charts (SVG -> Chromium)
v3 = {y: [round(km(U & D & zm), 2) for _, zm in zones] for y, U in (("2003", R["U03"]), ("2014", R["U14"]), ("2025", R["U25"]))}
v5 = {"p1": [round(km(R["growth1"] & zm), 2) for _, zm in zones], "p2": [round(km(R["obs2"] & zm), 2) for _, zm in zones]}
names = ["dist_urban", "dist_roads", "dist_coast", "slope", "dist_port"]


def imp(k):
    return (dict(zip(names, [round(float(x), 3) for x in R[k]["imp_mean"]])),
            dict(zip(names, [round(float(x), 3) for x in R[k]["imp_sd"]])))


p1, p1sd = imp("rf1")
p2, p2sd = imp("rf2")
order = ["dist_urban", "slope", "dist_port", "dist_coast", "dist_roads"]
val = {(vn, mm): r for vn, mm, r in R["val"]}
fom = {"calib": (R["best1"][4], R["base1"]["FoM"]),
       "valid": (val[("full domain", "RF-CA")]["FoM"], val[("full domain", "P_RF only")]["FoM"]),
       "valid_nj": (val[("without west junction area", "RF-CA")]["FoM"],
                    val[("without west junction area", "P_RF only")]["FoM"])}
mr = {}
for vn, mm, res, mres, nl in R["val_multi"]:
    if vn == "full domain":
        mr.setdefault(mm, []).append(mres["agreement"] * 100)
multi = {"RF-CA": mr["RF-CA"], "P_RF only": mr["P_RF only"], "no change": mr["no change"], "_range": (90.5, 93.0),
         "_step": 0.5, "_labels": {"RF-CA": [(0, "above"), (2, "above")], "P_RF only": [(0, "below")],
                                   "no change": [(2, "below")]}}
sc = {r["scenario"]: r for r in R["sc_rows"]}
con = {"flood": tuple(round(sc[n]["flood_px"] * 900 / 1e6, 2) for n in ("BAU", "Compact", "Planned")),
       "coast": tuple(round(sc[n]["coast_px"] * 900 / 1e6, 2) for n in ("BAU", "Compact", "Planned"))}
infill = tuple(sc[n]["infill_pct"] for n in ("BAU", "Compact", "Planned"))
patches = tuple(sc[n]["patches"] for n in ("BAU", "Compact", "Planned"))
render([fig3(v3, out("Fig03_Urban_Area_by_Zone.png")), fig5(v5, out("Fig05_Growth_by_Zone.png")),
        fig7(order, p1, p1sd, p2, p2sd, out("Fig07_Driver_Importance.png")),
        fig10(fom, multi, out("Fig10_Model_Performance.png"), fom_max=0.35),
        fig12(con, infill, patches, out("Fig12_Scenarios_Comparison.png"))])
print("charts written to", OUT_DIR)
