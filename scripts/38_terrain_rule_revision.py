"""
Step 38 - Terrain rule (mountain massifs + low northern hills) and re-run of the analysis chain (Steps 24-35).

Safaga Urban Growth Modeling (MSc thesis).

  Why: the visual review of the chapter figures (author, 2026-10-16) found scattered urban pixels of the frozen
  maps on the dark rocky slopes of the mountain massifs west / south-west of the city and on the low hills of the
  north-west desert, in 2003, 2014 and 2025, with no buildings on the ground. The spatial CV did not detect them
  (its samples are high-confidence cells). The author confirmed that the south intermontane basin
  (~591 E / 2953 N km) holds mountains and wadis only.
  Rule (approved by the author 2026-10-16; POST-HOC - added after the 2025 validation, disclosed in the thesis):
  urban pixels of the frozen maps inside the terrain mask, and road-rule pixels inside it, are treated as
  non-urban commission in every analysis step. The frozen maps, the road layers and the civilian domain are
  NOT modified.
  Terrain mask = massif | hills
    massif: slope (Drivers/drv2003_slope.tif) > T_s 2025 (Tables/29c_seed_thresholds_2025.csv, 8.075 deg),
            binary closing 5 x 5 (150 m; padded), fill holes, keep 8-connected components >= 0.5 km2;
    hills:  two author-defined boxes (pixel centres) x 588.70-590.85 / y 2961.55-2963.25 km and
            x 590.85-591.32 / y 2961.65-2962.40 km (low dark hills that SRTM slope does not resolve).
  Parameters fixed once by visual match with the imagery; never tuned on an accuracy metric.

  The chain is a numpy / scipy / scikit-learn port of scripts 24-35 (same rules, seeds and tie-breaks). With an
  empty mask it reproduces the frozen outputs of Steps 24-35 pixel-identically (run with --check).

Outputs (new folder; nothing existing is modified):
  Revision_TerrainRule/Safaga_TerrainMask.tif                      1 massif, 2 hills, 0 other, 255 outside AOI
  Revision_TerrainRule/Safaga_Growth_2003_2014_terrain.tif         civilian growth (1), 0, 255 outside AOI
  Revision_TerrainRule/Safaga_Growth_2014_2025_terrain.tif         observed growth in the validation domain
  Revision_TerrainRule/Safaga_Predicted_2025_terrain.tif           RF-CA prediction (urban 2025 = 1)
  Revision_TerrainRule/Safaga_Predicted_2025_PRFonly_terrain.tif   P_RF-only reference
  Revision_TerrainRule/Safaga_Urban_2035_{BAU,Compact,Planned}_terrain.tif
  Revision_TerrainRule/38_terrain_rule_numbers.json                every number used in the revised chapter
  Revision_TerrainRule/38_terrain_rule_summary.csv                 key results (with --check: original vs rule)

Run:  C:/Users/DELL/anaconda3/python.exe scripts/38_terrain_rule_revision.py [--overwrite] [--check]
"""

import argparse
import csv
import importlib.util
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from scipy.ndimage import (binary_closing, binary_fill_holes, binary_opening, distance_transform_edt, find_objects,
                           label, uniform_filter)
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

try:
    import rasterio
except ImportError:                       # fallback used only where rasterio is not installed
    rasterio = None
    import tifffile

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR_NAME = "Revision_TerrainRule"

PIXEL, PIXEL_AREA, SEED, MIN_DIST_M, N_FOLDS = 30, 900.0, 42, 90, 5
RF_PARAMS = {"n_estimators": 700, "min_samples_leaf": 2, "max_samples": 0.7, "bootstrap": True,
             "max_features": "sqrt", "random_state": SEED, "n_jobs": -1}
NS, ALPHAS, EPSILONS, SEEDS = (3, 5, 7), (0.0, 0.5, 1.0), (0.0, 0.1), (42, 43, 44, 45, 46)
NODATA = -9999.0
_lc_spec = importlib.util.spec_from_file_location("local_config", ROOT / "scripts" / "local_config.py")
_local_config = importlib.util.module_from_spec(_lc_spec)
_lc_spec.loader.exec_module(_local_config)
RESTRICTED_BOXES = _local_config.restricted_boxes()   # internal mask, read from local/restricted_area.json (not published)
JUNCTION = (588500.0, 590400.0, 2958800.0, 2960800.0)
ZONES = (("South", -np.inf, 2956000.0), ("City", 2956000.0, 2962000.0), ("North-resorts", 2962000.0, np.inf))
UPA_SETBACK_M, INFILL_SHARE, MIN_GAIN = 200.0, 0.5, 0.03
BANDS = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7", "NDVI", "NDBI", "MNDWI", "BSI", "Slope", "Elevation"]
# terrain rule (fixed 2026-10-16)
MASSIF_CLOSING, MASSIF_MIN_KM2 = 5, 0.5
HILL_BOXES = ((588700.0, 590850.0, 2961550.0, 2963250.0), (590850.0, 591320.0, 2961650.0, 2962400.0))
REF_MAP = "Final_Products/Safaga_Urban_2003_Final.tif"


# ------------------------------------------------------------------ raster I/O
def rd(rel):
    if rasterio is not None:
        with rasterio.open(ROOT / rel) as src:
            return src.read(1)
    return tifffile.imread(str(ROOT / rel))


_FEAT = {}


def band(year, name):
    i = BANDS.index(name)
    if (year, name) not in _FEAT:
        path = ROOT / year / f"Safaga_feat{year}.tif"
        if rasterio is not None:
            with rasterio.open(path) as src:
                _FEAT[(year, name)] = src.read(i + 1)
        else:
            _FEAT[(year, name)] = tifffile.imread(str(path))[..., i]
    return _FEAT[(year, name)].astype("float64")


def write_u8(path, arr, note, overwrite):
    """uint8 GeoTIFF on the master grid (georeferencing copied from the frozen 2003 map), nodata 255."""
    if path.exists() and not overwrite:
        raise SystemExit(f"{path} exists - use --overwrite")
    arr = arr.astype("uint8")
    if rasterio is not None:
        with rasterio.open(ROOT / REF_MAP) as ref:
            prof = ref.profile.copy()
        prof.update(dtype="uint8", count=1, nodata=255, compress="deflate")
        with rasterio.open(path, "w", **prof) as dst:
            dst.write(arr, 1)
            dst.update_tags(NOTE=note, STEP="38_terrain_rule_revision")
    else:
        with tifffile.TiffFile(str(ROOT / REF_MAP)) as tf:
            tags = tf.pages[0].tags
            extra = []
            for code in (33550, 33922, 34735, 34736, 34737):
                if code in tags:
                    t = tags[code]
                    extra.append((code, t.dtype, t.count, t.value, True))
        extra.append((42113, "s", 0, "255", True))
        tifffile.imwrite(str(path), arr, compression="zlib", extratags=extra, description=note)


# ------------------------------------------------------------------ grid
GRID = json.loads((ROOT / "Model" / "grid_config.json").read_text())
B = GRID["bounds"]
NR, NC = GRID["nrows"], GRID["ncols"]
_rr, _cc = np.mgrid[0:NR, 0:NC]
PX = B["xmin"] + (_cc + 0.5) * PIXEL
PY = B["ymax"] - (_rr + 0.5) * PIXEL
AOI = rd(REF_MAP) != 255
_restricted = np.zeros(AOI.shape, bool)
for _b in RESTRICTED_BOXES:
    _restricted |= (PX >= _b[0]) & (PX <= _b[1]) & (PY >= _b[2]) & (PY <= _b[3])
CIVIL = AOI & ~_restricted          # internal mask only - never displayed or labelled


def thresholds(name):
    out = {}
    for r in csv.DictReader(open(ROOT / "Tables" / name, encoding="utf-8")):
        try:
            out[r["parameter"]] = float(r["value"])
        except ValueError:
            pass
    return out


TH = {"2003": thresholds("04_seed_thresholds.csv"), "2014": thresholds("19_seed_thresholds_2014.csv"),
      "2025": thresholds("29c_seed_thresholds_2025.csv")}


# ------------------------------------------------------------------ terrain mask
def terrain_mask():
    slope = rd("Drivers/drv2003_slope.tif").astype("float64")
    steep = (slope > TH["2025"]["T_s"]) & AOI
    r = MASSIF_CLOSING // 2
    cl = binary_closing(np.pad(steep, r + 1), structure=np.ones((MASSIF_CLOSING, MASSIF_CLOSING), bool))
    cl = cl[r + 1:-r - 1, r + 1:-r - 1]
    filled = binary_fill_holes(cl) & AOI
    lab, n = label(filled, structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel()) * PIXEL_AREA / 1e6
    massif = np.isin(lab, [i for i in range(1, n + 1) if sizes[i] >= MASSIF_MIN_KM2])
    hills = np.zeros(AOI.shape, bool)
    for x0, x1, y0, y1 in HILL_BOXES:
        hills |= (PX >= x0) & (PX <= x1) & (PY >= y0) & (PY <= y1)
    hills &= AOI & ~massif
    return massif, hills


# ------------------------------------------------------------------ rules of Steps 24-35 (ported)
def roads(u):
    narrow = u & ~binary_opening(u, structure=np.ones((3, 3), bool))
    lab, _ = label(narrow, structure=np.ones((3, 3), bool))
    r = np.zeros(u.shape, bool)
    for i, sl in enumerate(find_objects(lab), 1):
        if math.hypot((sl[0].stop - sl[0].start) * PIXEL, (sl[1].stop - sl[1].start) * PIXEL) >= 300.0:
            r[sl] |= lab[sl] == i
    share = uniform_filter(u.astype("float64"), size=7, mode="constant", cval=0.0)
    return r & (share <= 0.30 + 1e-9)


def thin(rows, cols, shape, rng):
    r = int(math.ceil(MIN_DIST_M / PIXEL)) - 1
    blocked = np.zeros(shape, bool)
    kept = []
    for i in rng.permutation(rows.size):
        a, c = rows[i], cols[i]
        if not blocked[a, c]:
            kept.append(i)
            blocked[max(a - r, 0):a + r + 1, max(c - r, 0):c + r + 1] = True
    return np.sort(np.array(kept, dtype=int))


def water(year):
    th = TH[year]
    return AOI & (band(year, "MNDWI") > th["T_w"]) & (band(year, "Elevation") <= th["E_sea"])


def neighbour_share(u, n):
    return (uniform_filter(u.astype("float64"), size=n, mode="constant", cval=0.0) * n * n - u) / (n * n - 1)


def f32(a):
    """Round-trip through the stored float32 GeoTIFF value (drivers are read back as float64)."""
    return a.astype("float32").astype("float64")


def edt_m(target):
    return distance_transform_edt(~target) * PIXEL


def allocate(u0, prob, elig, zone_id, demands, n, alpha, eps, seed, years):
    """Step 27b allocate() (one zone = Step 27 simulate())."""
    u, tie = u0.copy(), np.zeros(u0.shape, bool)
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(elig)
    zid = zone_id.ravel()[idx]
    members = [np.flatnonzero(zid == z) for z in range(len(demands))]
    for t in range(1, years + 1):
        omega = np.maximum(neighbour_share(u, n).ravel()[idx], eps)
        v = 1.0 + (-np.log(1.0 - rng.random(idx.size))) ** alpha if alpha > 0 else np.full(idx.size, 2.0)
        tp = prob.ravel()[idx] * omega * v
        tp[u.ravel()[idx]] = -np.inf
        for d, m in zip(demands, members):
            k = round(d * t / years) - round(d * (t - 1) / years)
            pick = m[np.lexsort((idx[m], -tp[m]))[:k]]
            u.ravel()[idx[pick]] = True
            tie.ravel()[idx[pick[tp[pick] <= 0]]] = True
    return u, tie


def allocate35(u0, prob, elig, n, eps, demand, years, nb_exclude=None, infill=False):
    """Step 35 allocate() (alpha 0)."""
    u, tie = u0.copy(), 0
    idx = np.flatnonzero(elig)
    for t in range(1, years + 1):
        k = round(demand * t / years) - round(demand * (t - 1) / years)
        src = u if nb_exclude is None else (u & ~nb_exclude)
        omega = neighbour_share(src, n).ravel()[idx]
        tp = prob.ravel()[idx] * np.maximum(omega, eps) * 2.0
        tp[u.ravel()[idx]] = -np.inf
        first = (omega >= INFILL_SHARE - 1e-9) & np.isfinite(tp) if infill else np.zeros(idx.size, bool)
        pick = np.lexsort((idx, -tp, ~first))[:k]
        tie += int((tp[pick] <= 0).sum())
        u.ravel()[idx[pick]] = True
    return u, tie


def score(u_sim, u0, obs, score_mask):
    sim = u_sim & ~u0 & score_mask
    hits, misses, fa = int((sim & obs).sum()), int((obs & ~sim).sum()), int((sim & ~obs).sum())
    return {"FoM": hits / (hits + misses + fa), "hits": hits, "misses": misses, "false_alarms": fa}


def metrics(obs, sim, dom):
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
    pad = ((0, (-dom.shape[0]) % k), (0, (-dom.shape[1]) % k))

    def blocksum(a):
        a = np.pad(a.astype(np.int64), pad)
        return a.reshape(a.shape[0] // k, k, a.shape[1] // k, k).sum(axis=(1, 3))

    d, o, s = blocksum(dom), blocksum(obs & dom), blocksum(sim & dom)
    n = d.sum()
    dis = np.abs(o - s).sum() / n
    q = abs(int(o.sum()) - int(s.sum())) / n
    return {"agreement": 1 - dis, "total_dis": dis, "quantity_dis": q, "allocation_dis": dis - q}


def rf_block(eligible, growth, X_all, log, tag):
    """Steps 26 / 33: thinned balanced samples, spatial CV, permutation importance, final RF, P_RF."""
    rng = np.random.default_rng(SEED)
    gr, gc = np.nonzero(eligible & growth)
    nr, nc = np.nonzero(eligible & ~growth)
    kg = thin(gr, gc, AOI.shape, rng)
    kn = thin(nr, nc, AOI.shape, rng)
    kn_sel = np.sort(rng.choice(kn, size=kg.size, replace=False))
    rows, cols = np.r_[gr[kg], nr[kn_sel]], np.r_[gc[kg], nc[kn_sel]]
    y = np.r_[np.ones(kg.size, int), np.zeros(kn_sel.size, int)]
    X = X_all[rows, cols]
    xs, ys = B["xmin"] + (cols + 0.5) * PIXEL, B["ymax"] - (rows + 0.5) * PIXEL
    blocks = np.array([f"E{int(a // 1000)}_N{int(c // 1000)}" for a, c in zip(xs, ys)])
    fold = np.zeros(y.size, int)
    for k, (_, test) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
                                  .split(X, y, blocks), 1):
        fold[test] = k
    cv_rows, imps = [], []
    for k in range(1, N_FOLDS + 1):
        tr, te = fold != k, fold == k
        rf = RandomForestClassifier(**RF_PARAMS).fit(X[tr], y[tr])
        p = rf.predict_proba(X[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        cv_rows.append([k, int(te.sum()), int(y[te].sum()), roc_auc_score(y[te], p), f1_score(y[te], pred),
                        precision_score(y[te], pred), recall_score(y[te], pred)])
        pi = permutation_importance(rf, X[te], y[te], scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
        imps.append(pi.importances_mean)
    cv = np.array([r[3:] for r in cv_rows])
    mean, sd = cv.mean(0), cv.std(0, ddof=1)
    rf = RandomForestClassifier(**RF_PARAMS).fit(X, y)
    prob = np.full(AOI.shape, NODATA, "float32")
    prob[AOI] = rf.predict_proba(X_all[AOI])[:, 1].astype("float32")
    imp = np.array(imps)
    log(f"  [{tag}] samples: growth {gr.size} -> {kg.size} | no growth {nr.size} -> {kn.size} -> {kn_sel.size}; "
        f"{np.unique(blocks).size} blocks; AUC {mean[0]:.3f} +/- {sd[0]:.3f}; F1 {mean[1]:.3f} +/- {sd[1]:.3f}")
    return {"rows": rows, "cols": cols, "y": y, "cv_mean": mean, "cv_sd": sd, "imp_mean": imp.mean(0),
            "imp_sd": imp.std(0, ddof=1), "rf": rf, "prob": prob, "n_blocks": int(np.unique(blocks).size)}


def ca_grid(u0, prob, elig, obs_c, score_mask, demand, years, log, tag):
    rows, sims = [], {}
    zero = np.zeros(AOI.shape, np.int8)
    for n in NS:
        for alpha in ALPHAS:
            for eps in EPSILONS:
                seeds = SEEDS if alpha > 0 else SEEDS[:1]
                res = []
                for sd in seeds:
                    u_sim, tie = allocate(u0, prob, elig, zero, [demand], n, alpha, eps, sd, years)
                    res.append(score(u_sim, u0, obs_c, score_mask))
                    if sd == SEEDS[0]:
                        sims[(n, alpha, eps)] = (u_sim, tie)
                fom = np.array([r["FoM"] for r in res])
                rows.append([n, alpha, eps, len(seeds), round(float(fom.mean()), 4),
                             round(float(fom.std(ddof=1)), 4) if len(seeds) > 1 else 0.0,
                             *(round(float(np.mean([r[k] for r in res])), 1) for k in ("hits", "misses", "false_alarms"))])
    best = sorted(rows, key=lambda r: (-r[4], r[0], r[1], r[2]))[0]     # 4-decimal FoM; ties: smaller N, alpha, eps
    base_tp = np.where(elig, prob, -np.inf).ravel()
    base = np.zeros(AOI.size, bool)
    base[np.lexsort((np.arange(base_tp.size), -base_tp))[:demand]] = True
    base_score = score(u0 | base.reshape(AOI.shape), u0, obs_c, score_mask)
    log(f"  [{tag}] CA selected N {best[0]} alpha {best[1]} eps {best[2]} FoM {best[4]:.4f} "
        f"(H {best[6]:.0f} M {best[7]:.0f} FA {best[8]:.0f}); P_RF only {base_score['FoM']:.4f}")
    return rows, best, base_score, sims


def zone_masks():
    return [(z, (PY >= lo) & (PY < hi)) for z, lo, hi in ZONES]


# ------------------------------------------------------------------ the chain (Steps 24-35)
def run(M, log=print):
    """M: terrain mask (bool) or None. Urban / road pixels inside M are non-urban; domain = civilian."""
    M = np.zeros(AOI.shape, bool) if M is None else M & AOI
    R = {"M": M}
    F03 = (rd("Final_Products/Safaga_Urban_2003_Final.tif") == 1) & AOI        # frozen maps (unchanged)
    F14 = (rd("Final_Products/Safaga_Urban_2014_Final.tif") == 1) & AOI
    F25 = (rd("Final_Products/Safaga_Urban_2025_Observed.tif") == 1) & AOI
    r03, r14, r25 = roads(F03) & ~M, roads(F14) & ~M, roads(F25) & AOI & ~M     # approved road rule, then mask
    D = CIVIL.copy()
    U03, U14, U25 = F03 & ~M, F14 & ~M, F25 & ~M
    u03, u14, u25 = U03, U14, U25
    R.update(F03=F03, F14=F14, F25=F25, U03=U03, U14=U14, U25=U25, D=D, r03=r03, r14=r14, r25=r25)
    slope = rd("Drivers/drv2003_slope.tif").astype("float64")
    dist_coast = rd("Drivers/drv2003_dist_coast.tif").astype("float64")
    dist_port = rd("Drivers/drv2003_dist_port.tif").astype("float64")
    w03, w14, w25 = water("2003"), water("2014"), water("2025")
    zones = zone_masks()

    # Step 24 - growth 2003-2014
    growth1 = U14 & ~U03 & ~r14 & D
    domain1 = D & ~U03 & ~r14
    demand1 = int(growth1.sum())
    R.update(growth1=growth1, domain1=domain1)
    log(f"Step 24: growth 2003-2014 {demand1} px; calibration domain {int(domain1.sum())} px")

    # Steps 25-26 - drivers (2003 state) and RF 2003-2014
    X03 = np.stack([f32(edt_m(U03 & D)), f32(edt_m(r03)), dist_coast, slope, dist_port], axis=-1)
    R["dist_urban_2003"] = X03[..., 0]
    rf1 = rf_block(domain1 & ~w03, growth1, X03, log, "RF 2003-2014")
    prob1 = np.where(AOI, rf1["prob"], 0.0).astype("float64")

    # Step 27 - CA calibration 2003-2014
    elig1 = D & ~u03 & ~w03
    score1 = D & ~U03 & ~r14
    obs1 = growth1 & score1
    leap1 = [[f"{n}x{n}", int((obs1 & (neighbour_share(u03, n) == 0)).sum()), int(obs1.sum())] for n in NS]
    grid1, best1, base1, _ = ca_grid(u03, prob1, elig1, obs1, score1, demand1, 11, log, "CA 2003-2014")
    n1, a1, e1 = best1[0], best1[1], best1[2]

    # Step 27b - regional demand test
    zone_id = np.zeros(AOI.shape, np.int8)
    for i, (_, zm) in enumerate(zones):
        zone_id[zm] = i
    demands = [int((obs1 & zm).sum()) for _, zm in zones]
    u_cur, _ = allocate(u03, prob1, elig1, np.zeros(AOI.shape, np.int8), [demand1], n1, a1, e1, SEED, 11)
    u_reg, _ = allocate(u03, prob1, elig1, zone_id, demands, n1, a1, e1, SEED, 11)
    reg_rows = []
    for model, us in (("current (AOI-wide demand)", u_cur), ("regional demand", u_reg)):
        for z, zm in [("All zones", AOI)] + zones:
            s = score(us & zm, u03, obs1 & zm, score1 & zm)
            reg_rows.append([model, z, int((obs1 & zm).sum()), int((us & ~u03 & zm).sum()), s["hits"], s["misses"],
                             s["false_alarms"], round(s["FoM"], 4)])
    f_cur = [r for r in reg_rows if r[0].startswith("current") and r[1] == "All zones"][0][-1]
    f_reg = [r for r in reg_rows if r[0].startswith("regional") and r[1] == "All zones"][0][-1]
    reg_gain = round(f_reg - f_cur, 4)
    log(f"Step 27b: FoM current {f_cur} regional {f_reg} gain {reg_gain} -> adopt {reg_gain >= MIN_GAIN - 1e-9}")
    R.update(rf1=rf1, leap1=leap1, grid1=grid1, best1=best1, base1=base1, reg_rows=reg_rows, reg_gain=reg_gain)

    # Step 28 - predicted 2025 (2014 state, same RF, same demand)
    X14 = np.stack([f32(edt_m(U14 & D)), f32(edt_m(r14)), dist_coast, slope, dist_port], axis=-1)
    p14 = np.full(AOI.shape, NODATA, "float32")
    p14[AOI] = rf1["rf"].predict_proba(X14[AOI])[:, 1].astype("float32")
    prob14 = np.where(AOI, p14, 0.0).astype("float64")
    elig14 = D & ~u14 & ~w14
    u_pred, _ = allocate(u14, prob14, elig14, np.zeros(AOI.shape, np.int8), [demand1], n1, a1, e1, SEED, 11)
    tp = np.where(elig14, prob14, -np.inf).ravel()
    top = np.zeros(tp.size, bool)
    top[np.lexsort((np.arange(tp.size), -tp))[:demand1]] = True
    u_ref = u14 | top.reshape(AOI.shape)
    new_pred, new_ref = u_pred & ~u14, u_ref & ~u14
    xt = X03[rf1["rows"], rf1["cols"]]
    out_rng14 = [float(((X14[elig14][:, j] < xt[:, j].min()) | (X14[elig14][:, j] > xt[:, j].max())).mean() * 100)
                 for j in range(5)]
    R.update(elig14=elig14, u_pred=u_pred, u_ref=u_ref, new_pred=new_pred, out_rng14=out_rng14,
             common_pred=int((new_pred & new_ref).sum()))
    log(f"Step 28: eligible {int(elig14.sum())}; predicted growth {int(new_pred.sum())}")

    # Step 32 - validation
    growth2 = U25 & ~U14 & ~r25 & D
    dom2 = D & ~w14 & ~U14 & ~r25
    obs2 = growth2 & dom2
    junction = AOI & (PX >= JUNCTION[0]) & (PX <= JUNCTION[1]) & (PY >= JUNCTION[2]) & (PY <= JUNCTION[3])
    preds = {"RF-CA": u_pred, "P_RF only": u_ref, "no change": u14.copy()}
    val, val_multi, val_zone = [], [], []
    for vname, d in (("full domain", dom2), ("without west junction area", dom2 & ~junction)):
        o = growth2 & d
        null = {k: multires(o, preds["no change"] & ~u14, d, k)["agreement"] for k in (1, 3, 5)}
        for model, u in preds.items():
            sim = u & ~u14
            val.append((vname, model, metrics(o, sim, d)))
            for k in (1, 3, 5):
                val_multi.append((vname, model, k * PIXEL, multires(o, sim, d, k), null[k]))
            for z, zm in zones:
                val_zone.append((vname, model, z, metrics(o & zm, sim & zm, d & zm)))
    R.update(growth2=growth2, dom2=dom2, obs2=obs2, junction=junction, val=val, val_multi=val_multi, val_zone=val_zone)
    v = [r for vn, m, r in val if vn == "full domain" and m == "RF-CA"][0]
    log(f"Step 32: domain {v['N_domain']}; observed growth {v['observed_growth']}; RF-CA FoM {v['FoM']:.4f}")

    # Step 33 - recalibration 2014-2025
    rf2 = rf_block(dom2, growth2, X14, log, "RF 2014-2025")
    prob2 = np.where(AOI, rf2["prob"], 0.0).astype("float64")
    elig2 = D & ~u14 & ~w14
    demand2 = int(obs2.sum())
    leap2 = [[f"{n}x{n}", int((obs2 & (neighbour_share(u14, n) == 0)).sum()), demand2] for n in NS]
    grid2, best2, base2, _ = ca_grid(u14, prob2, elig2, obs2, dom2, demand2, 11, log, "CA 2014-2025")
    R.update(rf2=rf2, leap2=leap2, grid2=grid2, best2=best2, base2=base2, demand2=demand2)

    # Step 34 - 2035 BAU
    n2, a2, e2 = best2[0], best2[1], best2[2]
    X25 = np.stack([f32(edt_m(U25 & D)), f32(edt_m(r25)), dist_coast, slope, dist_port], axis=-1)
    p25 = np.full(AOI.shape, NODATA, "float32")
    p25[AOI] = rf2["rf"].predict_proba(X25[AOI])[:, 1].astype("float32")
    prob25 = np.where(AOI, p25, 0.0).astype("float64")
    elig25 = D & ~u25 & ~w25
    demand35 = round(demand2 * 10 / 11)
    u35, _ = allocate(u25, prob25, elig25, np.zeros(AOI.shape, np.int8), [demand35], n2, a2, e2, SEED, 10)
    xt2 = X14[rf2["rows"], rf2["cols"]]
    out_rng25 = [float(((X25[elig25][:, j] < xt2[:, j].min()) | (X25[elig25][:, j] > xt2[:, j].max())).mean() * 100)
                 for j in range(5)]
    log(f"Step 34: demand {demand35}; eligible {int(elig25.sum())}")

    # Step 35 - scenarios
    if a2 != 0:
        raise SystemExit("alpha != 0: Step 35 allocation assumes alpha 0")
    u_bau, _ = allocate35(u25, prob25, elig25, n2, e2, demand35, 10)
    assert np.array_equal(u_bau, u35), "generic allocation does not reproduce BAU"
    con = rd("Model/Safaga_Constraints_Planned_2035.tif")
    c_slope = AOI & (slope > TH["2025"]["T_s"])
    c_coast = AOI & (dist_coast <= UPA_SETBACK_M)
    c_flood = AOI & (con != 255) & ((con & 4) > 0)
    elig_p = elig25 & ~(c_slope | c_coast | c_flood)
    maps = {"BAU": u35}
    maps["Compact"], _ = allocate35(u25, prob25, elig25, n2, e2, demand35, 10, nb_exclude=r25, infill=True)
    maps["Planned"], _ = allocate35(u25, prob25, elig_p, n2, e2, demand35, 10)
    d25 = distance_transform_edt(~(U25 & D)) * PIXEL
    new_bau = u35 & ~u25
    omega25 = neighbour_share(u25 & ~r25, n2)
    sc_rows = []
    for name, u in maps.items():
        new = u & ~u25
        lab, npatch = label(new, structure=np.ones((3, 3), bool))
        sc_rows.append({"scenario": name, "total": int(u.sum()), "civilian": int((u & D).sum()),
                        **{z: int((u & D & zm).sum()) for z, zm in zones},
                        "new_px": int(new.sum()), "overlap_bau": round(100 * (new & new_bau).sum() / new.sum(), 1),
                        "slope_px": int((new & c_slope).sum()), "coast_px": int((new & c_coast).sum()),
                        "flood_px": int((new & c_flood).sum()), "d_p90": round(float(np.percentile(d25[new], 90)), 1),
                        "d_max": round(float(d25[new].max()), 1), "patches": int(npatch),
                        "mean_patch": round(new.sum() / npatch, 1),
                        "infill_pct": round(100 * float((new & (omega25 >= INFILL_SHARE - 1e-9)).sum()) / new.sum(), 1)})
    R.update(elig25=elig25, demand35=demand35, out_rng25=out_rng25, maps35=maps, sc_rows=sc_rows, elig_p=elig_p,
             obs2_p90=float(np.percentile((distance_transform_edt(~(U14 & D)) * PIXEL)[obs2], 90)))
    log("Step 35: " + " | ".join(f"{r['scenario']} civilian {r['civilian'] * 900 / 1e6:.2f} km2, "
                                f"overlap {r['overlap_bau']}%" for r in sc_rows))
    return R


# ------------------------------------------------------------------ reporting
def numbers(R):
    """Every number used in the revised chapter (pixel counts; km2 = px x 0.0009)."""
    px = lambda m: int(np.sum(m))                     # noqa: E731
    zones = zone_masks()
    D, M = R["D"], R["M"]
    N = {"mask_px": px(M)}
    for y in ("03", "14", "25"):
        F, U = R["F" + y], R["U" + y]
        N[f"frozen_total_20{y}"] = px(F)
        N[f"frozen_civil_20{y}"] = px(F & D)
        N[f"terrain_commission_civil_20{y}"] = px(F & M & D)
        N[f"civil_20{y}"] = px(U & D)
        for z, zm in zones:
            N[f"civil_20{y}_{z}"] = px(U & D & zm)
    U03, U14, U25 = R["U03"], R["U14"], R["U25"]
    N.update(new1=px(U14 & ~U03 & D), road1=px(U14 & ~U03 & D & R["r14"]), growth1=px(R["growth1"]),
             incons1=px(U03 & ~U14 & D), calib_domain=px(R["domain1"]), new2=px(U25 & ~U14 & D),
             growth2=px(R["obs2"]), incons2=px(U14 & ~U25 & D), junction_growth2=px(R["obs2"] & R["junction"]))
    for z, zm in zones:
        N.update({f"growth1_{z}": px(R["growth1"] & zm), f"growth2_{z}": px(R["obs2"] & zm),
                  f"new2_{z}": px(U25 & ~U14 & D & zm), f"incons2_{z}": px(U14 & ~U25 & D & zm)})
    N["leapfrog1"], N["leapfrog2"] = R["leap1"], R["leap2"]
    names = ["dist_urban", "dist_roads", "dist_coast", "slope", "dist_port"]
    for k in ("rf1", "rf2"):
        rf = R[k]
        N[k] = {"growth_samples": int(rf["y"].sum()), "blocks": rf["n_blocks"],
                "cv_mean_AUC_F1_P_R": [float(x) for x in rf["cv_mean"]],
                "cv_sd_AUC_F1_P_R": [float(x) for x in rf["cv_sd"]],
                "importance_mean_sd": {nm: [float(a), float(b)] for nm, a, b in zip(names, rf["imp_mean"], rf["imp_sd"])}}
    N.update(ca_grid_2003_2014=R["grid1"], ca_selected_2003_2014=R["best1"], prf_only_2003_2014=R["base1"],
             regional_demand=R["reg_rows"], regional_gain=R["reg_gain"], ca_grid_2014_2025=R["grid2"],
             ca_selected_2014_2025=R["best2"], prf_only_2014_2025=R["base2"],
             predicted_2025={"eligible": px(R["elig14"]), "outside_training_range_pct": R["out_rng14"],
                             "total_px": px(R["u_pred"]), "civil_px": px(R["u_pred"] & D),
                             "common_with_PRF_only_px": R["common_pred"],
                             "new_by_zone_px": [px(R["new_pred"] & zm) for _, zm in zones]},
             validation={f"{vn}|{m}": r for vn, m, r in R["val"]},
             validation_multires={f"{vn}|{m}|{res}": {"agreement": mr["agreement"], "null_agreement": nl}
                                  for vn, m, res, mr, nl in R["val_multi"]},
             validation_by_zone={f"{vn}|{m}|{z}": r for vn, m, z, r in R["val_zone"]},
             demand_2025_2035=R["demand35"], eligible_2025=px(R["elig25"]), eligible_planned=px(R["elig_p"]),
             outside_training_range_2035_pct=R["out_rng25"], scenarios_2035=R["sc_rows"],
             observed_growth2_p90_distance_m=R["obs2_p90"])
    return N


def summary_rows(N):
    k2 = lambda p: str((Decimal(int(p)) * Decimal("0.0009")).quantize(Decimal("0.01"), ROUND_HALF_UP))  # noqa: E731
    v = N["validation"]["full domain|RF-CA"]
    vp = N["validation"]["full domain|P_RF only"]
    vj = N["validation"]["without west junction area|RF-CA"]
    bau = N["scenarios_2035"][0]
    return [
        ("civilian urban 2003 / 2014 / 2025 (km2)",
         f"{k2(N['civil_2003'])} / {k2(N['civil_2014'])} / {k2(N['civil_2025'])}"),
        ("terrain-mask commission 2003 / 2014 / 2025 (km2)",
         f"{k2(N['terrain_commission_civil_2003'])} / {k2(N['terrain_commission_civil_2014'])} / "
         f"{k2(N['terrain_commission_civil_2025'])}"),
        ("growth 2003-2014 (px / km2)", f"{N['growth1']} / {k2(N['growth1'])}"),
        ("growth 2014-2025 (px / km2)", f"{N['growth2']} / {k2(N['growth2'])}"),
        ("RF AUC 2003-2014 / 2014-2025", f"{N['rf1']['cv_mean_AUC_F1_P_R'][0]:.3f} / "
                                         f"{N['rf2']['cv_mean_AUC_F1_P_R'][0]:.3f}"),
        ("CA calibration: selected (N, alpha, eps) FoM; P_RF only",
         f"{tuple(N['ca_selected_2003_2014'][:3])} {N['ca_selected_2003_2014'][4]:.4f}; "
         f"{N['prf_only_2003_2014']['FoM']:.4f}"),
        ("validation 2025 FoM RF-CA / P_RF only", f"{v['FoM']:.3f} / {vp['FoM']:.3f}"),
        ("validation 2025 FoM without west junction", f"{vj['FoM']:.3f}"),
        ("quantity / allocation disagreement (%)", f"{100 * v['quantity_dis']:.2f} / {100 * v['allocation_dis']:.2f}"),
        ("recalibration: selected (N, alpha, eps) FoM; P_RF only",
         f"{tuple(N['ca_selected_2014_2025'][:3])} {N['ca_selected_2014_2025'][4]:.4f}; "
         f"{N['prf_only_2014_2025']['FoM']:.4f}"),
        ("demand 2025-2035 (px)", str(N["demand_2025_2035"])),
        ("2035 civilian urban, all scenarios (km2)", str(k2(bau["civilian"]))),
        ("BAU growth in wadi / flood zone (px, % of demand)",
         f"{bau['flood_px']} ({100 * bau['flood_px'] / N['demand_2025_2035']:.1f}%)"),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--check", action="store_true", help="also run with an empty mask and compare with Steps 24-35")
    args = ap.parse_args()
    out = ROOT / OUT_DIR_NAME
    out.mkdir(exist_ok=True)
    massif, hills = terrain_mask()
    M = massif | hills
    print(f"Terrain mask: massif {massif.sum() * 900 / 1e6:.2f} km2 + hills {hills.sum() * 900 / 1e6:.2f} km2 = "
          f"{M.sum() * 900 / 1e6:.2f} km2 ({int(M.sum())} px); T_s 2025 = {TH['2025']['T_s']}")
    if (M & ~CIVIL).any():
        raise SystemExit("terrain mask overlaps the restricted area - check the rule")
    rows_orig = None
    if args.check:
        print("\n--check: chain with an empty mask (must reproduce Steps 24-35)")
        R0 = run(None)
        checks = [("Growth 2003-2014", R0["growth1"], (rd("Model/Safaga_Growth_2003_2014.tif") == 1) & CIVIL),
                  ("Predicted 2025 RF-CA", R0["u_pred"] & AOI, rd("Final_Products/Safaga_Urban_2025_Predicted.tif") == 1),
                  ("Predicted 2025 P_RF only", R0["u_ref"] & AOI, rd("Model/Safaga_Predicted_2025_PRFonly.tif") == 1),
                  ("Growth 2014-2025", R0["growth2"], (rd("Model/Safaga_Growth_2014_2025.tif") == 1) & CIVIL)]
        for nm, f in (("BAU", "Predicted"), ("Compact", "Compact"), ("Planned", "Planned")):
            checks.append((f"2035 {nm}", R0["maps35"][nm] & AOI, rd(f"Final_Products/Safaga_Urban_2035_{f}.tif") == 1))
        bad = 0
        for nm, a, b in checks:
            ok = np.array_equal(a, b)
            bad += not ok
            print(f"  {nm:28s} {'PASS' if ok else 'FAIL'} ({int((a != b).sum())} px differ)")
        if bad:
            raise SystemExit("reproduction check failed - the port does not match Steps 24-35 on this machine")
        rows_orig = summary_rows(numbers(R0))
    print("\nChain with the terrain rule")
    R = run(M)
    N = numbers(R)
    N["terrain_mask"] = {"T_s_2025": TH["2025"]["T_s"], "closing": MASSIF_CLOSING, "min_km2": MASSIF_MIN_KM2,
                         "hill_boxes_m": HILL_BOXES, "massif_px": int(massif.sum()), "hills_px": int(hills.sum())}
    code = np.where(AOI, 0, 255).astype("uint8")
    code[massif] = 1
    code[hills] = 2
    write_u8(out / "Safaga_TerrainMask.tif", code, "Terrain rule mask: 1 massif, 2 hills (Step 38)", args.overwrite)

    def bin_map(m):
        return np.where(AOI, m.astype("uint8"), 255)
    write_u8(out / "Safaga_Growth_2003_2014_terrain.tif", bin_map(R["growth1"]), "Civilian growth 2003-2014, terrain rule",
             args.overwrite)
    write_u8(out / "Safaga_Growth_2014_2025_terrain.tif", bin_map(R["obs2"]),
             "Observed growth 2014-2025 in the validation domain, terrain rule", args.overwrite)
    write_u8(out / "Safaga_Predicted_2025_terrain.tif", bin_map(R["u_pred"]), "RF-CA predicted 2025, terrain rule",
             args.overwrite)
    write_u8(out / "Safaga_Predicted_2025_PRFonly_terrain.tif", bin_map(R["u_ref"]), "P_RF only 2025, terrain rule",
             args.overwrite)
    for nm in ("BAU", "Compact", "Planned"):
        write_u8(out / f"Safaga_Urban_2035_{nm}_terrain.tif", bin_map(R["maps35"][nm]),
                 f"Urban 2035 {nm} scenario, terrain rule", args.overwrite)
    jpath = out / "38_terrain_rule_numbers.json"
    if jpath.exists() and not args.overwrite:
        raise SystemExit(f"{jpath} exists - use --overwrite")
    jpath.write_text(json.dumps(N, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                     encoding="utf-8")
    rows = summary_rows(N)
    with open(out / "38_terrain_rule_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "terrain rule"] + (["original (no rule)"] if rows_orig else []))
        for i, (k, val) in enumerate(rows):
            w.writerow([k, val] + ([rows_orig[i][1]] if rows_orig else []))
    for k, val in rows:
        print(f"  {k:58s} {val}")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
