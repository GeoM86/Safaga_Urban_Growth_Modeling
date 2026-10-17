"""
Step 32 - Validation of Predicted 2025 against the frozen Observed 2025 (PRE-REGISTERED rules, CLAUDE.md,
committed with this script before it was first run). Reporting only: nothing is tuned or changed.

Safaga Urban Growth Modeling (MSc thesis).

  (1) Observed growth 2014 -> 2025 = U25 AND NOT U14 AND NOT R25 (R25 = the approved road rule, Step 24
      function, on the frozen 2025 map).
  (2) Domain = civilian (restricted special-use area excluded, Step 24 mask) AND not water (2014 composite,
      Step 19 thresholds = the Step 28 eligibility water) AND not urban 2014 (urban-2014-only pixels excluded,
      as in calibration) AND not R25.
  (3) Models: RF-CA (frozen), P_RF only (frozen reference), no change (= frozen 2014 map); SHA-256 checked.
  (4) Metrics: hits, misses, false alarms, correct rejections; FoM (primary); quantity / allocation
      disagreement (Pontius & Millones 2011); OA, Kappa, precision, recall, F1, IoU of the growth class
      (IoU = FoM); multi-resolution agreement (Pontius et al. 2004) at 30 / 90 / 150 m: non-overlapping
      1x1 / 3x3 / 5x5 blocks from the grid origin, agreement = 1 - sum |observed - predicted growth pixels
      per block| / domain pixels, quantity part constant, allocation part = the rest; by zone (descriptive).
  (5) The only sensitivity: with and without the west junction area.

Outputs:
  Drivers/Safaga_roads_2025.tif, Model/Safaga_Growth_2014_2025.tif, Model/Safaga_ValidDomain_2014_2025.tif
  Tables/32_validation_2025.csv, Tables/32_validation_multires_2025.csv, Tables/32_validation_by_zone_2025.csv
  2025/quicklooks/32_validation_2025.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/32_validation_2025.py [--overwrite]
"""

import argparse
import csv
import hashlib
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
from matplotlib.patches import Patch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s24 = load("growth2003_2014", ROOT / "scripts" / "24_roads_growth_2003_2014.py")
c3 = s24.c3
MAP14 = ROOT / "2014" / "Safaga_Urban_2014_Final.tif"
MAP25 = ROOT / "2025" / "Safaga_Urban_2025_Observed.tif"
PREDICTIONS = {"RF-CA": (ROOT / "2025" / "Safaga_Urban_2025_Predicted.tif",
                         "d843c520fd192698ba026f06faefe95239a43cfd8f5901c96e975b23f23e2284"),
               "P_RF only": (ROOT / "Model" / "Safaga_Predicted_2025_PRFonly.tif",
                             "5a300ec205aaafaea7c3baf0327c77167aa2613fd1ce09333e9b071fe94a968e")}
MAP25_SHA = "c0aa9523020330f97540022ed97f6e681ddca36f7736d406db3bf2ea3f521e6c"
CALIB_FIT = {"RF-CA": 0.272, "P_RF only": 0.274, "no change": ""}
FEAT14 = ROOT / "2014" / "Safaga_feat2014.tif"
THRESH14_CSV = ROOT / "Tables" / "19_seed_thresholds_2014.csv"
FEAT25 = ROOT / "2025" / "Safaga_feat2025.tif"
R25_TIF = ROOT / "Drivers" / "Safaga_roads_2025.tif"
GROWTH_TIF = ROOT / "Model" / "Safaga_Growth_2014_2025.tif"
DOMAIN_TIF = ROOT / "Model" / "Safaga_ValidDomain_2014_2025.tif"
MAIN_CSV = ROOT / "Tables" / "32_validation_2025.csv"
MULTI_CSV = ROOT / "Tables" / "32_validation_multires_2025.csv"
ZONE_CSV = ROOT / "Tables" / "32_validation_by_zone_2025.csv"
QL_PNG = ROOT / "2025" / "quicklooks" / "32_validation_2025.png"
JUNCTION = (588500.0, 590400.0, 2958800.0, 2960800.0)     # west junction area, pixel centres (x0, x1, y0, y1)
BLOCKS = (1, 3, 5)                                       # 30, 90, 150 m
PIXEL, URBAN_NODATA = 30, 255
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
HIT_C, MISS_C, FA_C, OLD_C = "#2a78d6", "#eb6834", "#7a1fa2", "#9db8d6"


def rd(path):
    with rasterio.open(path) as src:
        return src.read(1)


def metrics(obs, sim, dom):
    """Two-class (growth / no growth) comparison inside the domain."""
    n = int(dom.sum())
    h, m, fa = int((obs & sim & dom).sum()), int((obs & ~sim & dom).sum()), int((sim & ~obs & dom).sum())
    cr = n - h - m - fa
    oa = (h + cr) / n
    pe = ((h + m) * (h + fa) + (fa + cr) * (m + cr)) / n ** 2
    return {"N_domain": n, "observed_growth": h + m, "predicted_growth": h + fa, "hits": h, "misses": m,
            "false_alarms": fa, "correct_rejections": cr,
            "FoM": h / (h + m + fa) if h + m + fa else float("nan"),
            "precision": h / (h + fa) if h + fa else float("nan"), "recall": h / (h + m) if h + m else float("nan"),
            "F1": 2 * h / (2 * h + m + fa) if h + m + fa else float("nan"), "OA": oa,
            "Kappa": (oa - pe) / (1 - pe) if pe < 1 else float("nan"),
            "quantity_dis": abs(fa - m) / n, "allocation_dis": 2 * min(fa, m) / n, "total_dis": (fa + m) / n}


def multires(obs, sim, dom, k):
    """Pontius et al. (2004) agreement on non-overlapping k x k blocks (from the grid origin)."""
    pad = ((0, (-dom.shape[0]) % k), (0, (-dom.shape[1]) % k))

    def blocksum(a):
        a = np.pad(a.astype(np.int64), pad)
        return a.reshape(a.shape[0] // k, k, a.shape[1] // k, k).sum(axis=(1, 3))

    d, o, s = blocksum(dom), blocksum(obs & dom), blocksum(sim & dom)
    n = d.sum()
    dis = np.abs(o - s).sum() / n
    q = abs(int(o.sum()) - int(s.sum())) / n
    return {"agreement": 1 - dis, "total_dis": dis, "quantity_dis": q, "allocation_dis": dis - q}


def fmt(v):
    return "n/a" if isinstance(v, float) and np.isnan(v) else (round(v, 6) if isinstance(v, float) else v)


def main():
    parser = argparse.ArgumentParser(description="Step 32: validation of Predicted 2025 (pre-registered).")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]

    print("[1/5] Frozen inputs (SHA-256 against the values recorded at the freeze)")
    for name, path, sha in [(m, p, h) for m, (p, h) in PREDICTIONS.items()] + [("Observed 2025", MAP25, MAP25_SHA)]:
        ok = hashlib.sha256(path.read_bytes()).hexdigest() == sha
        print(f"    {'PASS' if ok else 'FAIL'}  {name}: {c3.rel(path)}")
        if not ok:
            c3.stop(f"{c3.rel(path)} differs from the frozen file.")
    m14, m25 = rd(MAP14), rd(MAP25)
    aoi_mask = m14 != URBAN_NODATA
    if not np.array_equal(aoi_mask, m25 != URBAN_NODATA):
        c3.stop("The AOI masks of the frozen 2014 and 2025 maps differ.")
    u14, u25 = (m14 == 1) & aoi_mask, (m25 == 1) & aoi_mask
    pred = {m: (rd(p) == 1) & aoi_mask for m, (p, _) in PREDICTIONS.items()}
    for m, u in pred.items():
        if (u14 & ~u).any():
            c3.stop(f"{m}: the prediction does not contain the 2014 urban map.")
    pred["no change"] = u14.copy()

    print("\n[2/5] Observed growth (rule 1) and evaluation domain (rule 2)")
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    restricted = np.zeros(aoi_mask.shape, bool)
    for box in s24.RESTRICTED_BOXES:
        restricted |= (px >= box[0]) & (px <= box[1]) & (py >= box[2]) & (py <= box[3])
    civil = aoi_mask & ~restricted
    with rasterio.open(FEAT14) as src:
        feat14, names14 = src.read(), list(src.descriptions)
    th = {r["parameter"]: float(r["value"]) for r in csv.DictReader(open(THRESH14_CSV, encoding="utf-8"))
          if r["parameter"] in ("T_w", "E_sea")}
    water14 = aoi_mask & (feat14[names14.index("MNDWI")] > th["T_w"]) & (feat14[names14.index("Elevation")] <= th["E_sea"])
    r25 = s24.roads(u25)[0] & aoi_mask
    growth = u25 & ~u14 & ~r25
    dom = civil & ~water14 & ~u14 & ~r25
    obs = growth & dom
    junction = aoi_mask & (px >= JUNCTION[0]) & (px <= JUNCTION[1]) & (py >= JUNCTION[2]) & (py <= JUNCTION[3])
    tags = {"SCRIPT": "scripts/32_validation_2025.py"}
    s24.write(R25_TIF, r25, aoi_mask, grid, {**tags, "RULE": "approved Step 24 road rule on the frozen 2025 map",
                                             "SOURCE": MAP25.name}, args.overwrite)
    s24.write(GROWTH_TIF, growth, aoi_mask, grid, {**tags, "DEFINITION": "U25 AND NOT U14 AND NOT R25"}, args.overwrite)
    s24.write(DOMAIN_TIF, dom, aoi_mask, grid, {**tags, "DEFINITION": "civilian AND NOT water 2014 AND NOT U14 AND NOT R25"},
              args.overwrite)
    km2 = lambda m: m.sum() * 900 / 1e6  # noqa: E731
    print(f"  R25 {km2(r25):.2f} km2 | raw growth U25 AND NOT U14 {km2(u25 & ~u14):.2f} km2 (civilian "
          f"{km2(u25 & ~u14 & civil):.2f}) | growth without R25 {km2(growth):.2f} km2")
    print(f"  domain {int(dom.sum()):,} px ({km2(dom):.2f} km2); observed growth in the domain {int(obs.sum()):,} px "
          f"({km2(obs):.2f} km2) | excluded: urban 2014 only {km2(u14 & ~u25 & civil):.2f} km2 (civilian, inside "
          f"not-U14) | water 2014 {int((civil & ~u14 & water14).sum())} px | west junction area in the domain "
          f"{int((dom & junction).sum()):,} px (observed growth {int((obs & junction).sum()):,})")

    print("\n[3/5] Metrics (rule 4) - full domain and without the west junction area (rule 5)")
    variants = (("full domain", dom), ("without west junction area", dom & ~junction))
    rows, multi_rows, zone_rows = [], [], []
    keys = ["N_domain", "observed_growth", "predicted_growth", "hits", "misses", "false_alarms", "correct_rejections",
            "FoM", "precision", "recall", "F1", "OA", "Kappa", "quantity_dis", "allocation_dis", "total_dis"]
    zones = [(z, (py >= lo) & (py < hi)) for z, lo, hi in s24.ZONES]
    for vname, d in variants:
        o = growth & d
        null = {k_: multires(o, pred["no change"], d, k_)["agreement"] for k_ in BLOCKS}
        for model, u in pred.items():
            sim = u & ~u14
            r = metrics(o, sim, d)
            rows.append([vname, model, CALIB_FIT[model]] + [fmt(r[k]) for k in keys])
            for k_ in BLOCKS:
                mr = multires(o, sim, d, k_)
                multi_rows.append([vname, model, k_ * PIXEL] + [fmt(mr[k]) for k in ("agreement", "total_dis",
                                                                                      "quantity_dis", "allocation_dis")]
                                  + [fmt(null[k_]), "yes" if mr["agreement"] > null[k_] + 1e-12 else "no"])
            for z, zm in zones:
                rz = metrics(o & zm, sim & zm, d & zm)
                zone_rows.append([vname, model, z] + [fmt(rz[k]) for k in ("observed_growth", "predicted_growth", "hits",
                                                                         "misses", "false_alarms", "FoM")])
    hdr = ["domain", "model", "calibration_fit_FoM"] + keys
    c3.write_bytes_guarded(MAIN_CSV, c3.csv_bytes(hdr, rows), args.overwrite)
    c3.write_bytes_guarded(MULTI_CSV, c3.csv_bytes(["domain", "model", "resolution_m", "agreement", "total_dis",
                                                    "quantity_dis", "allocation_dis", "agreement_no_change",
                                                    "better_than_no_change"], multi_rows), args.overwrite)
    c3.write_bytes_guarded(ZONE_CSV, c3.csv_bytes(["domain", "model", "zone", "observed_growth", "predicted_growth",
                                                   "hits", "misses", "false_alarms", "FoM"], zone_rows), args.overwrite)

    print("\n[4/5] Results")
    for vname, _ in variants:
        print(f"  --- {vname}")
        print(f"  {'model':<11}{'calib':>7}{'FoM':>8}{'hits':>7}{'misses':>8}{'FA':>7}{'obs':>7}{'pred':>7}{'Q%':>7}"
              f"{'A%':>7}{'OA':>7}{'Kappa':>7}{'P':>7}{'R':>7}{'F1':>7}")
        for r in rows:
            if r[0] != vname:
                continue
            v = dict(zip(hdr, r))
            f = lambda k: "n/a" if v[k] == "n/a" else f"{v[k]:.3f}"  # noqa: E731
            print(f"  {v['model']:<11}{str(v['calibration_fit_FoM']):>7}{f('FoM'):>8}{v['hits']:>7,}{v['misses']:>8,}"
                  f"{v['false_alarms']:>7,}{v['observed_growth']:>7,}{v['predicted_growth']:>7,}"
                  f"{100 * v['quantity_dis']:>7.2f}{100 * v['allocation_dis']:>7.2f}{f('OA'):>7}{f('Kappa'):>7}"
                  f"{f('precision'):>7}{f('recall'):>7}{f('F1'):>7}")
        print(f"  multi-resolution agreement (%; no change = null reference):")
        for model in pred:
            vals = [r for r in multi_rows if r[0] == vname and r[1] == model]
            print(f"    {model:<11}" + " | ".join(f"{r[2]} m {100 * r[3]:.2f} (Q {100 * r[5]:.2f} + A {100 * r[6]:.2f})"
                                                for r in vals))
        print("  by zone (FoM; hits / misses / FA):")
        for model in ("RF-CA", "P_RF only"):
            vals = [r for r in zone_rows if r[0] == vname and r[1] == model]
            print(f"    {model:<11}" + " | ".join(f"{r[2]} {r[8] if r[8] == 'n/a' else f'{r[8]:.3f}'} "
                                                f"({r[5]:,} / {r[6]:,} / {r[7]:,})" for r in vals))

    print("\n[5/5] Quicklook")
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
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    ex, ey = aoi.exterior.xy
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(2, 4, figsize=(19, 16), dpi=140, facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [0.62, 1, 0.9, 1]})
    full = {r[1]: dict(zip(hdr, r)) for r in rows if r[0] == "full domain"}
    for row, model in enumerate(("RF-CA", "P_RF only")):
        sim = pred[model] & ~u14 & dom
        ov = np.zeros(aoi_mask.shape + (4,))
        for m, col, a in ((u14 & civil, OLD_C, 0.7), (sim & obs, HIT_C, 0.95), (obs & ~sim, MISS_C, 0.95),
                          (sim & ~obs, FA_C, 0.95)):
            ov[m] = matplotlib.colors.to_rgba(col, a)
        for ax, (zname, (zx0, zx1, zy0, zy1)) in zip(axes[row], zooms):
            ax.imshow(rgb, extent=extent, interpolation="nearest")
            ax.imshow(ov, extent=extent, interpolation="nearest")
            ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=INK, lw=0.6)
            ax.add_patch(Rectangle((JUNCTION[0] / 1e3, JUNCTION[2] / 1e3), (JUNCTION[1] - JUNCTION[0]) / 1e3,
                                   (JUNCTION[3] - JUNCTION[2]) / 1e3, fill=False, edgecolor=INK, lw=0.9, ls="--"))
            ax.set_xlim(zx0, zx1)
            ax.set_ylim(zy0, zy1)
            v = full[model]
            ax.set_title(f"{model} - {zname}" + (f"\nFoM {v['FoM']:.4f} | hits {v['hits']:,} | misses {v['misses']:,} | "
                                                 f"FA {v['false_alarms']:,}" if zname == "Whole AOI" else ""),
                         loc="left", color=INK, fontsize=8.5)
            ax.tick_params(labelsize=7, colors=MUTED)
    fig.legend(handles=[Patch(color=OLD_C, alpha=0.7, label="urban 2014 (start, civilian)"),
                        Patch(color=HIT_C, alpha=0.95, label="hits"), Patch(color=MISS_C, alpha=0.95, label="misses"),
                        Patch(color=FA_C, alpha=0.95, label="false alarms"),
                        Patch(facecolor="none", edgecolor=INK, ls="--", label="west junction area (sensitivity)")],
               loc="lower left", bbox_to_anchor=(0.01, -0.01), frameon=False, ncol=5, labelcolor=INK2)
    fig.suptitle("Safaga validation 2014 -> 2025: frozen predictions vs the frozen Observed 2025 (civilian domain, "
                 "R25, water and urban 2014 excluded). Background: 2025 Landsat composite",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    c3.write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 32 COMPLETE (validation reported; nothing tuned).")


if __name__ == "__main__":
    main()
