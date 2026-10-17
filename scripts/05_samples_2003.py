"""
Step 5 - Final balanced training samples for 2003. No classification.

Safaga Urban Growth Modeling (MSc thesis).

From the Step 4 candidates (2003/candidates_2003.gpkg):
  1. Spatial thinning (seed 42): within each stratum the candidates are visited in random order and
     kept only if >= 90 m from every kept candidate. On the 30 m grid this is exactly "non-overlapping
     3x3 neighbourhoods": two 3x3 windows overlap only if |drow| <= 2 and |dcol| <= 2 (<= 84.9 m).
  2. Urban (class 1): target 250, split by zone in proportion to the GHSL built-up share
     (Tables/04_threshold_comparison.csv). A zone with fewer thinned seeds contributes all of them;
     the shortfall is reported and not filled with lower-confidence pixels.
  3. Non-urban (class 0): the same total as urban. Water: 25 (all thinned AOI water, the rest split
     equally among near-shore, shallow and deep sea); gardens: all thinned; the remaining land samples
     are allocated in proportion to each land stratum's share of candidates inside the urban spectral
     envelope (95% Mahalanobis, 10 spectral features) - data-driven hard-negative weighting: dark
     desert and rock are the main spectral confusers with urban. Fixed before any accuracy result;
     not tuned on CV results. Desert is split into bright / dark by the Otsu threshold of its albedo
     (mean of the six SR bands).
  4. Global spacing: samples are drawn stratum by stratum (scarce strata first) and every final
     sample is >= 90 m from every other one, across classes and strata.
  5. Each sample gets its 1-km UTM block; blocks go to 5 folds with StratifiedGroupKFold (seed 42),
     grouped by block and stratified by class.
  6. The 12 feat2003 values come from the 2003 composite: Safaga_feat2003.tif inside the AOI, the
     identical full-grid composite (Step 4) for sea samples outside the AOI.

Outputs:
  Tables/05_samples_2003.csv, 2003/samples_2003.gpkg     final samples with features (key dataset)
  Tables/05_sample_allocation_2003.csv                     candidates, thinned pool, target, selected
  Tables/05_folds_2003.csv                                  blocks and class counts per fold
  Tables/05_separability_2003.csv                           Jeffries-Matusita distance urban vs strata
  2003/quicklooks/05_feature_boxplots.png, 05_samples_2003.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/05_samples_2003.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedGroupKFold

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402  (backend must be set first)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "Model" / "grid_config.json"
FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
AOI_GPKG = ROOT / "AOI" / "Safaga_AOI_dissolved_32636.gpkg"
CAND_GPKG = ROOT / "2003" / "candidates_2003.gpkg"
STEP4 = ROOT / "scripts" / "04_urban_seeds_2003.py"
COMPARE_CSV = ROOT / "Tables" / "04_threshold_comparison.csv"
SAMPLES_CSV = ROOT / "Tables" / "05_samples_2003.csv"
SAMPLES_GPKG = ROOT / "2003" / "samples_2003.gpkg"
ALLOC_CSV = ROOT / "Tables" / "05_sample_allocation_2003.csv"
FOLDS_CSV = ROOT / "Tables" / "05_folds_2003.csv"
SEP_CSV = ROOT / "Tables" / "05_separability_2003.csv"
QL_DIR = ROOT / "2003" / "quicklooks"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"

SEED = 42
MIN_DIST_M = 90          # non-overlapping 3x3 neighbourhoods
PIXEL = 30
URBAN_TARGET = 250
WATER_TARGET = 25
N_FOLDS = 5
# Land hard-negative strata; their share of the remaining non-urban budget is proportional to the
# share of their candidates inside the urban spectral envelope (computed in load_candidates).
LAND = ("sabkha", "desert_bright", "desert_dark", "rock_mountain")
ENVELOPE_CHI2 = 18.307   # chi2(0.95, df = 10 spectral features): 95% urban Mahalanobis envelope
SEA = ("sea_nearshore", "sea_shallow", "sea_deep")
SR = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]
SPECTRAL = SR + ["NDVI", "NDBI", "MNDWI", "BSI"]
KEY_FEATURES = ["NDBI", "BSI", "MNDWI", "NDVI", "SR_B5", "SR_B7"]
# Display order of the strata (urban first, then land hard negatives, gardens, water)
ORDER = ["urban", "sabkha", "desert_bright", "desert_dark", "rock_mountain", "vegetation_garden",
         "water_aoi", "sea_nearshore", "sea_shallow", "sea_deep"]

# Display (dataviz reference palette): two classes -> categorical slots 1 (blue) and 2 (orange).
SURFACE, INK, INK2, MUTED, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
URBAN_C, NONURBAN_C = "#2a78d6", "#eb6834"


def stop(message):
    sys.exit(f"\n[STOP] {message}")


def rel(path):
    return path.relative_to(ROOT).as_posix()


def write_bytes_guarded(path, data, overwrite):
    """Write an output; an existing, different file is replaced only with --overwrite."""
    action = "saved"
    if path.exists():
        if path.read_bytes() == data:
            print(f"  unchanged (identical file exists): {rel(path)}")
            return
        if not overwrite:
            stop(f"{rel(path)} exists and differs from the new result; NOT overwritten. "
                 "Re-run with --overwrite only if replacing it is intended.")
        action = "replaced (--overwrite)"
    path.write_bytes(data)
    print(f"  {action}: {rel(path)}")


def csv_bytes(header, rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def largest_remainder(total, shares):
    """Integer allocation of `total` proportional to `shares` (Hamilton / largest remainder)."""
    raw = {k: total * v / sum(shares.values()) for k, v in shares.items()}
    out = {k: math.floor(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[:total - sum(out.values())]:
        out[k] += 1
    return out


def load_step4():
    spec = importlib.util.spec_from_file_location("step4", STEP4)
    step4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step4)
    return step4


# ----------------------------------------------------------------------------- 1. candidates
def load_candidates(step4):
    print("[1/8] Current candidates (2003/candidates_2003.gpkg)")
    if not CAND_GPKG.exists():
        stop("2003/candidates_2003.gpkg not found (it is not versioned): run scripts/04_urban_seeds_2003.py first.")
    cand = gpd.read_file(CAND_GPKG)
    counts = cand.groupby(["class", "stratum"]).size()
    for (cls, stratum), n in counts.items():
        print(f"  class {cls}  {stratum:<20}{n:>8,}")
    print(f"  total: class 1 = {int((cand['class'] == 1).sum()):,} | class 0 = "
          f"{int((cand['class'] == 0).sum()):,}")
    # Desert split into bright / dark by the Otsu threshold of its albedo (bimodal distribution).
    cand["albedo"] = cand[SR].mean(axis=1)
    desert = cand["stratum"] == "desert_bare"
    t_alb = step4.otsu(cand.loc[desert, "albedo"].to_numpy())
    cand.loc[desert, "stratum"] = np.where(cand.loc[desert, "albedo"] >= t_alb, "desert_bright",
                                           "desert_dark")
    print(f"  desert/bare split by albedo Otsu = {t_alb:.4f}: bright "
          f"{int((cand['stratum'] == 'desert_bright').sum()):,} | dark "
          f"{int((cand['stratum'] == 'desert_dark').sum()):,}")
    # Spectral overlap with urban: share inside the 95% Mahalanobis envelope of urban seeds
    u = cand.loc[cand["stratum"] == "urban", SPECTRAL].to_numpy()
    mu, inv = u.mean(0), np.linalg.inv(np.cov(u, rowvar=False))
    overlap = {}
    for s, d in cand.groupby("stratum"):
        x = d[SPECTRAL].to_numpy() - mu
        overlap[s] = float(np.mean(np.einsum("ij,jk,ik->i", x, inv, x) <= ENVELOPE_CHI2))
    print("  share inside the urban spectral envelope (95% Mahalanobis, 10 spectral features): "
          + " | ".join(f"{s} {100 * overlap[s]:.1f}%" for s in ORDER if s in overlap))
    return cand, t_alb, overlap


# ----------------------------------------------------------------------------- 2. thinning
def thin(cand, shape):
    """Within-stratum random-order thinning: keep a candidate only if >= 90 m from kept ones."""
    print(f"\n[2/8] Spatial thinning: >= {MIN_DIST_M} m within each stratum (random order, seed {SEED})")
    rng = np.random.default_rng(SEED)
    r = int(math.ceil(MIN_DIST_M / PIXEL)) - 1        # 2: block |drow|, |dcol| <= 2
    rows, cols, strata = cand["row"].to_numpy(), cand["col"].to_numpy(), cand["stratum"].to_numpy()
    pools = {}
    for s in ORDER:
        idx = np.flatnonzero(strata == s)
        blocked = np.zeros(shape, bool)
        kept = []
        for i in idx[rng.permutation(idx.size)]:
            row, col = rows[i], cols[i]
            if not blocked[row, col]:
                kept.append(i)
                blocked[max(row - r, 0):row + r + 1, max(col - r, 0):col + r + 1] = True
        pools[s] = kept
        print(f"  {s:<20}{idx.size:>8,} -> {len(kept):>6,}")
    return pools


# ----------------------------------------------------------------------------- 3-4. selection
def select(cand, pools, zones_share, zones, shape, overlap):
    print(f"\n[3/8] Final selection (global spacing >= {MIN_DIST_M} m across all strata)")
    r = int(math.ceil(MIN_DIST_M / PIXEL)) - 1
    rows, cols = cand["row"].to_numpy(), cand["col"].to_numpy()
    blocked = np.zeros(shape, bool)
    chosen, report = [], []

    def take(stratum, pool, target, label):
        got, conflicts = [], 0
        for i in pool:
            if len(got) >= target:
                break
            row, col = rows[i], cols[i]
            if blocked[row, col]:
                conflicts += 1
                continue
            got.append(i)
            blocked[max(row - r, 0):row + r + 1, max(col - r, 0):col + r + 1] = True
        chosen.extend(got)
        report.append([label, stratum, round(100 * overlap[stratum], 1), len(pool), target, len(got),
                       conflicts])
        return len(got)

    # Urban by zone, proportional to the GHSL built-up share; scarce zones first.
    y = cand["geometry"].y.to_numpy()
    zone_of = {i: next(name for name, lo, hi in zones if lo <= y[i] < hi) for i in pools["urban"]}
    targets = largest_remainder(URBAN_TARGET, zones_share)
    zone_pool = {z: [i for i in pools["urban"] if zone_of[i] == z] for z in targets}
    n_urban = 0
    for z in sorted(targets, key=lambda z: len(zone_pool[z]) - targets[z]):
        n_urban += take("urban", zone_pool[z], targets[z], f"urban {z}")

    # Non-urban: same total; water 25, all gardens, the rest to the land hard negatives.
    n_total = n_urban
    n_aoi_water = take("water_aoi", pools["water_aoi"], len(pools["water_aoi"]), "water (AOI)")
    for s, n in largest_remainder(WATER_TARGET - n_aoi_water, {s: 1 for s in SEA}).items():
        take(s, pools[s], n, "water (sea)")
    take("vegetation_garden", pools["vegetation_garden"], len(pools["vegetation_garden"]), "gardens")
    remaining = n_total - sum(row[5] for row in report if not row[0].startswith("urban"))
    weights = {s: overlap[s] for s in LAND}
    land = largest_remainder(remaining, weights)
    print(f"  land hard negatives: {remaining} samples in proportion to the share inside the urban "
          "spectral envelope: " + " | ".join(f"{s} {100 * w:.1f}% -> {land[s]}" for s, w in weights.items()))
    for s in LAND:
        take(s, pools[s], land[s], "land hard negative")
    n_non = sum(row[5] for row in report if not row[0].startswith("urban"))
    if n_non < n_total:   # a land pool ran short: top up from the largest remaining land pools
        for s in sorted(LAND, key=lambda s: len(pools[s]), reverse=True):
            used = set(chosen)
            n_non += take(s, [i for i in pools[s] if i not in used], n_total - n_non, "land top-up")
            if n_non >= n_total:
                break

    print(f"  {'group':<20}{'stratum':<20}{'envelope%':>10}{'thinned':>8}{'target':>8}{'selected':>9}"
          f"{'conflicts':>10}")
    for row in report:
        if row[4] or row[5]:
            print(f"  {row[0]:<20}{row[1]:<20}{row[2]:>10}{row[3]:>8,}{row[4]:>8}{row[5]:>9}{row[6]:>10}")
    for z in targets:
        short = targets[z] - sum(row[5] for row in report if row[0] == f"urban {z}")
        if short > 0:
            print(f"  shortfall: urban {z} {short} of {targets[z]} (all valid thinned seeds taken; "
                  "not filled with lower-confidence pixels)")
    sel = cand.loc[chosen].copy()
    sel["zone"] = [next(name for name, lo, hi in zones if lo <= yy < hi) for yy in sel.geometry.y]
    print(f"  final: class 1 = {int((sel['class'] == 1).sum())} | class 0 = {int((sel['class'] == 0).sum())}")
    return sel, report, targets


# ----------------------------------------------------------------------------- 5. folds
def assign_folds(sel):
    print(f"\n[4/8] 1-km blocks and {N_FOLDS} spatial folds (StratifiedGroupKFold, seed {SEED})")
    x, y = sel.geometry.x.to_numpy(), sel.geometry.y.to_numpy()
    sel["block"] = [f"E{int(a // 1000)}_N{int(b // 1000)}" for a, b in zip(x, y)]
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold = np.zeros(len(sel), int)
    for k, (_, test) in enumerate(sgkf.split(np.zeros(len(sel)), sel["class"], sel["block"]), 1):
        fold[test] = k
    sel["fold"] = fold
    rows = []
    print(f"  {'fold':<6}{'blocks':>8}{'urban':>8}{'non-urban':>11}{'total':>8}")
    for k in range(1, N_FOLDS + 1):
        f = sel[sel["fold"] == k]
        rows.append([k, f["block"].nunique(), int((f["class"] == 1).sum()), int((f["class"] == 0).sum()),
                     len(f)])
        print(f"  {k:<6}{rows[-1][1]:>8}{rows[-1][2]:>8}{rows[-1][3]:>11}{rows[-1][4]:>8}")
    if any(r[2] == 0 or r[3] == 0 for r in rows):
        stop("A fold lacks one class.")
    if sel.groupby("block")["fold"].nunique().max() != 1:
        stop("A block is split across folds.")
    print(f"  {sel['block'].nunique()} blocks; every block in exactly one fold; every fold has both classes")
    return rows


# ----------------------------------------------------------------------------- 6. features
def extract_features(sel, step4, grid, overwrite):
    print("\n[5/8] Features from the 2003 composite")
    with rasterio.open(FEAT_TIF) as src:
        feat_aoi, nodata = src.read(), src.nodata
    aoi_mask = feat_aoi[0] != nodata
    with contextlib.redirect_stdout(io.StringIO()):     # Step 4's own progress lines
        full = step4.full_grid_composite(grid, feat_aoi, aoi_mask)
    same = all(np.array_equal(full[n][aoi_mask], feat_aoi[i][aoi_mask].astype("float64"))
               for i, n in enumerate(step4.FEATURES))
    print(f"  {'PASS' if same else 'FAIL'}  full-grid composite identical to 2003/Safaga_feat2003.tif "
          "inside the AOI (all 12 bands)")
    if not same:
        stop("Full-grid composite differs from the approved composite.")
    rows, cols = sel["row"].to_numpy(), sel["col"].to_numpy()
    inside = aoi_mask[rows, cols]
    if not np.array_equal(inside, sel["in_aoi"].to_numpy() == 1):
        stop("in_aoi flag disagrees with the AOI mask.")
    for i, n in enumerate(step4.FEATURES):
        # AOI samples straight from the approved raster; sea samples from the identical full grid
        sel[n] = np.where(inside, feat_aoi[i][rows, cols].astype("float64"), full[n][rows, cols])
    gap = max(float(np.max(np.abs(sel[n] - sel[f"{n}_cand"]))) for n in step4.FEATURES)
    print(f"  {int(inside.sum())} samples inside the AOI (from Safaga_feat2003.tif), "
          f"{int((~inside).sum())} sea samples outside it (full-grid composite)")
    print(f"  max |difference| to the candidate file values (stored rounded to 6 decimals): {gap:.1e}")
    if gap > 1e-6:
        stop("Extracted features disagree with the candidate file.")
    return full, aoi_mask


def save_samples(sel, step4, grid, overwrite):
    print("\n[6/8] Samples table and GeoPackage")
    sel = sel.sort_values(["class", "stratum", "row", "col"], ascending=[False, True, True, True])
    sel.insert(0, "sample_id", np.arange(1, len(sel) + 1))
    cols = ["sample_id", "x", "y", "row", "col", "in_aoi", "class", "stratum", "zone", "block", "fold"]
    sel["x"], sel["y"] = sel.geometry.x, sel.geometry.y
    out = sel[cols + step4.FEATURES].copy()
    for n in step4.FEATURES:
        out[n] = out[n].round(6)
    write_bytes_guarded(SAMPLES_CSV, csv_bytes(out.columns.tolist(), out.itertuples(index=False)),
                        overwrite)
    gdf = gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out["x"], out["y"]), crs=grid["crs"])
    action = "saved"
    if SAMPLES_GPKG.exists():
        old = gpd.read_file(SAMPLES_GPKG)
        if (len(old) == len(gdf) and list(old.columns) == list(gdf.columns)
                and all(np.array_equal(old[c].to_numpy(), gdf[c].to_numpy())
                        for c in gdf.columns if c != "geometry")):
            print(f"  unchanged (identical samples exist): {rel(SAMPLES_GPKG)}")
            return out
        if not overwrite:
            stop(f"{rel(SAMPLES_GPKG)} exists and differs from the new result; NOT overwritten. "
                 "Re-run with --overwrite only if replacing it is intended.")
        SAMPLES_GPKG.unlink()
        action = "replaced (--overwrite)"
    gdf.to_file(SAMPLES_GPKG, layer="samples_2003", driver="GPKG")
    print(f"  {action}: {rel(SAMPLES_GPKG)} (layer 'samples_2003', {len(gdf)} points)")
    return out


# ----------------------------------------------------------------------------- 7. separability
def jm(a, b):
    """Jeffries-Matusita distance (0-2) between two Gaussian samples (rows = observations)."""
    m = a.mean(0) - b.mean(0)
    s1, s2 = np.atleast_2d(np.cov(a, rowvar=False)), np.atleast_2d(np.cov(b, rowvar=False))
    s = (s1 + s2) / 2
    bh = (m @ np.linalg.solve(s, m)) / 8 + 0.5 * np.log(
        np.linalg.det(s) / math.sqrt(np.linalg.det(s1) * np.linalg.det(s2)))
    return 2 * (1 - math.exp(-bh))


def separability(out, overwrite):
    print("\n[7/8] Separability of urban from each non-urban stratum (Jeffries-Matusita, 0-2)")
    u = out[out["stratum"] == "urban"]
    rows = []
    print(f"  {'stratum':<20}{'n':>5}{'JM 6 key':>10}  " + "".join(f"{f:>8}" for f in KEY_FEATURES))
    for s in ORDER[1:]:
        d = out[out["stratum"] == s]
        if len(d) <= 2 * len(KEY_FEATURES):
            rows.append([s, len(d), "n/a"] + ["n/a"] * len(KEY_FEATURES))
            print(f"  {s:<20}{len(d):>5}{'n/a':>10}  (too few samples for covariance)")
            continue
        uni = [jm(u[[f]].to_numpy(), d[[f]].to_numpy()) for f in KEY_FEATURES]
        multi = jm(u[KEY_FEATURES].to_numpy(), d[KEY_FEATURES].to_numpy())
        rows.append([s, len(d), round(multi, 3)] + [round(v, 3) for v in uni])
        print(f"  {s:<20}{len(d):>5}{multi:>10.3f}  " + "".join(f"{v:>8.3f}" for v in uni))
    print("  (JM >= 1.9 good separability; univariate columns show which single feature separates)")
    write_bytes_guarded(SEP_CSV, csv_bytes(["stratum", "n", "jm_6_key_features"]
                                           + [f"jm_{f}" for f in KEY_FEATURES], rows), overwrite)


# ----------------------------------------------------------------------------- 8. figures
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8,
                     "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK2})


def png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()


def figure_boxplots(out, overwrite):
    strata = [s for s in ORDER if (out["stratum"] == s).any()]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), dpi=150, facecolor=SURFACE)
    for ax, f in zip(axes.ravel(), KEY_FEATURES):
        data = [out.loc[out["stratum"] == s, f].to_numpy() for s in strata]
        u = data[0]
        ax.axhspan(np.percentile(u, 25), np.percentile(u, 75), color=URBAN_C, alpha=0.12, lw=0)
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                        flierprops={"marker": "o", "markersize": 2, "markeredgecolor": MUTED,
                                    "alpha": 0.6},
                        medianprops={"color": INK, "lw": 1}, whiskerprops={"color": INK2},
                        capprops={"color": INK2})
        for patch, s in zip(bp["boxes"], strata):
            patch.set_facecolor(URBAN_C if s == "urban" else NONURBAN_C)
            patch.set_edgecolor(SURFACE)
            patch.set_alpha(0.9)
        ax.set_xticks(range(1, len(strata) + 1),
                      [f"{s}\n(n={len(d)})" for s, d in zip(strata, data)], rotation=60, ha="right",
                      fontsize=6.5)
        ax.set_title(f, loc="left", color=INK, fontsize=9, fontweight="bold")
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=URBAN_C, label="urban (class 1)"),
               plt.Rectangle((0, 0), 1, 1, color=NONURBAN_C, label="non-urban strata (class 0)"),
               plt.Rectangle((0, 0), 1, 1, color=URBAN_C, alpha=0.12, label="urban interquartile range")]
    fig.legend(handles=handles, loc="upper right", frameon=False, ncol=3, labelcolor=INK2)
    fig.suptitle("Safaga 2003 final samples - key features by stratum", x=0.01, ha="left", color=INK,
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    write_bytes_guarded(QL_DIR / "05_feature_boxplots.png", png_bytes(fig), overwrite)


def figure_map(out, step4, grid, full, aoi_mask, overwrite):
    b = grid["bounds"]
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    rgb = np.dstack([np.clip((full[n] - np.percentile(full[n][aoi_mask], 2))
                             / (np.percentile(full[n][aoi_mask], 98) - np.percentile(full[n][aoi_mask], 2)),
                             0, 1) for n in ("SR_B3", "SR_B2", "SR_B1")])
    aoi = gpd.read_file(AOI_GPKG).geometry.iloc[0]
    halo = [pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 11), dpi=150, facecolor=SURFACE)
    for ax in axes:
        ax.imshow(rgb, extent=extent, interpolation="nearest")
        ex, ey = aoi.exterior.xy
        ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=INK, lw=0.6, path_effects=halo)
        ax.set_xlabel("Easting (km, UTM 36N)")
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
    axes[0].set_ylabel("Northing (km)")
    for cls, color, label in ((0, NONURBAN_C, "non-urban (class 0)"), (1, URBAN_C, "urban (class 1)")):
        d = out[out["class"] == cls]
        axes[0].scatter(d["x"] / 1e3, d["y"] / 1e3, s=9, color=color, edgecolors="white",
                        linewidths=0.4, label=f"{label}, n = {len(d)}", zorder=3)
    for name, lo, hi in step4.ZONES:
        if math.isfinite(lo):
            axes[0].axhline(lo / 1e3, color=INK, lw=0.8, ls="--", path_effects=halo)
        mid = (max(lo, b["ymin"]) + min(hi, b["ymax"])) / 2e3
        axes[0].text(extent[0] + 0.15, mid, name, color=INK, fontsize=8, fontweight="bold",
                     path_effects=[pe.withStroke(linewidth=2, foreground="white")])
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.05), frameon=False, labelcolor=INK2)
    axes[0].set_title("Final samples and urban zones", loc="left", color=INK, fontsize=9, fontweight="bold")
    for blk, d in out.groupby("block"):
        bx, by = (int(v[1:]) for v in blk.split("_"))
        axes[1].add_patch(plt.Rectangle((bx, by), 1, 1, fill=False, edgecolor="white", lw=0.8))
        # label at the centre of the part of the block that lies inside the master grid
        lx = (max(bx, extent[0]) + min(bx + 1, extent[1])) / 2
        ly = (max(by, extent[2]) + min(by + 1, extent[3])) / 2
        axes[1].text(lx, ly, str(d["fold"].iloc[0]), ha="center", va="center",
                     color=INK, fontsize=8, fontweight="bold",
                     path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    axes[1].scatter(out["x"] / 1e3, out["y"] / 1e3, s=3, color=INK, zorder=3)
    axes[1].set_title("1-km blocks with samples: fold number", loc="left", color=INK, fontsize=9,
                      fontweight="bold")
    fig.suptitle("Safaga 2003 - final training samples over the true-colour composite "
                 "(line = AOI; samples outside it are sea, training only)", x=0.01, ha="left",
                 color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    write_bytes_guarded(QL_DIR / "05_samples_2003.png", png_bytes(fig), overwrite)


def main():
    parser = argparse.ArgumentParser(description="Step 5: final training samples for 2003.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()

    grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
    shape = (grid["nrows"], grid["ncols"])
    step4 = load_step4()
    try:
        import ee
        ee.Initialize(project=EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        stop(f"Earth Engine initialization failed: {exc}")
    with open(COMPARE_CSV, encoding="utf-8") as fh:
        comp = {r["metric"]: r for r in csv.DictReader(fh)}
    otsu_col = next(c for c in next(iter(comp.values())) if c.startswith("T_otsu"))
    zones_share = {name: float(comp[f"{name}: share of GHSL built-up pixels (%)"][otsu_col])
                   for name, _, _ in step4.ZONES}

    cand, t_alb, overlap = load_candidates(step4)
    for n in step4.FEATURES:
        cand[f"{n}_cand"] = cand[n]
    pools = thin(cand, shape)
    sel, report, targets = select(cand, pools, zones_share, step4.ZONES, shape, overlap)
    tree = cKDTree(np.c_[sel.geometry.x, sel.geometry.y])
    dmin = float(tree.query(np.c_[sel.geometry.x, sel.geometry.y], k=2)[0][:, 1].min())
    print(f"  {'PASS' if dmin >= MIN_DIST_M else 'FAIL'}  minimum distance between any two samples: "
          f"{dmin:.1f} m")
    if dmin < MIN_DIST_M:
        stop("Spacing rule violated.")
    write_bytes_guarded(ALLOC_CSV, csv_bytes(
        ["group", "stratum", "pct_inside_urban_envelope", "thinned_pool", "target", "selected",
         "spacing_conflicts"], report), args.overwrite)

    fold_rows = assign_folds(sel)
    write_bytes_guarded(FOLDS_CSV, csv_bytes(["fold", "blocks", "urban", "non_urban", "total"],
                                             fold_rows), args.overwrite)
    full, aoi_mask = extract_features(sel, step4, grid, args.overwrite)
    out = save_samples(sel, step4, grid, args.overwrite)
    separability(out, args.overwrite)
    print("\n[8/8] Figures")
    figure_boxplots(out, args.overwrite)
    figure_map(out, step4, grid, full, aoi_mask, args.overwrite)
    print("\nSTEP 5 COMPLETE (final samples; no classification).")


if __name__ == "__main__":
    main()
