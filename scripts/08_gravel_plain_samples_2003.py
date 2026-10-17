"""
Step 8 - Gravel-plain non-urban samples for 2003 (new stratum filling the representation gap found on
the provisional map). Samples only; no model is trained here and no model output is used.

Safaga Urban Growth Modeling (MSc thesis).

Definition (CLAUDE.md; the same automatic criteria as the other strata):
  flat (slope <= T_s), not water (MNDWI <= T_w), not vegetation (NDVI <= T_v), above E_sea,
  > 300 m from any GHSL 2000/2005 built cell, inside the City zone, and on the plain the city is built
  on: the 8-connected flat-terrain region (slope <= T_s) that contains the City-zone urban seeds;
  mountain-interior flats are excluded because steep slopes separate them from it.
Quota: the share the Step 5 envelope rule would give the stratum within the 169-sample land budget
  (share of its pixels inside the 95% urban spectral envelope), added on top of the unchanged
  baseline samples.
Thinning: random order (seed 42); a pixel is kept only if >= 90 m from every kept gravel-plain pixel
  and from every baseline sample (non-overlapping 3x3 neighbourhoods).
Folds: blocks that already hold baseline samples keep their fold; new blocks, largest first, go to the
  fold with the fewest gravel-plain samples (ties: fewest class-0 samples, then lowest fold number).

Outputs:
  2003/samples_2003_gravel.gpkg, Tables/08_gravel_samples_2003.csv
  2003/quicklooks/08_gravel_samples_2003.png   (for confirmation with local knowledge)

Run:  C:/Users/DELL/anaconda3/python.exe scripts/08_gravel_plain_samples_2003.py [--overwrite]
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

import ee
import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
import shapely
from scipy.ndimage import label

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402  (backend must be set first)
import matplotlib.pyplot as plt  # noqa: E402

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "Model" / "grid_config.json"
FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
AOI_GPKG = ROOT / "AOI" / "Safaga_AOI_dissolved_32636.gpkg"
SAMPLES_GPKG = ROOT / "2003" / "samples_2003.gpkg"
CAND_GPKG = ROOT / "2003" / "candidates_2003.gpkg"
THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
ALLOC_CSV = ROOT / "Tables" / "05_sample_allocation_2003.csv"
PROVISIONAL_TIF = ROOT / "2003" / "Safaga_Urban_2003_provisional.tif"
OUT_GPKG = ROOT / "2003" / "samples_2003_gravel.gpkg"
OUT_CSV = ROOT / "Tables" / "08_gravel_samples_2003.csv"
QL_PNG = ROOT / "2003" / "quicklooks" / "08_gravel_samples_2003.png"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"

SEED = 42
MIN_DIST_M = 90
PIXEL = 30
FAR_FROM_BUILT_M = 300          # user decision
CITY = ("City", 2956000.0, 2962000.0)
N_FOLDS = 5
SR = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]
SPECTRAL = SR + ["NDVI", "NDBI", "MNDWI", "BSI"]
ENVELOPE_CHI2 = 18.307          # chi2(0.95, 10), as in Step 5
LAND = ("sabkha", "desert_bright", "desert_dark", "rock_mountain")
COLUMNS = ["sample_id", "x", "y", "row", "col", "in_aoi", "class", "stratum", "zone", "block", "fold"]

SURFACE, INK, INK2, MUTED, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
URBAN_C, NEW_C = "#2a78d6", "#eb6834"


def stop(message):
    sys.exit(f"\n[STOP] {message}")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step3 = load("step3", ROOT / "scripts" / "03_composite2003_features.py")
step4 = load("step4", ROOT / "scripts" / "04_urban_seeds_2003.py")
rel, csv_bytes, write_bytes_guarded = step3.rel, step3.csv_bytes, step3.write_bytes_guarded


def main():
    parser = argparse.ArgumentParser(description="Step 8: gravel-plain samples for 2003.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
    aoi = gpd.read_file(AOI_GPKG).geometry.iloc[0]
    with rasterio.open(FEAT_TIF) as src:
        feat, names, nodata = src.read(), list(src.descriptions), src.nodata
    aoi_mask = feat[0] != nodata
    F = {n: feat[i].astype("float64") for i, n in enumerate(names)}
    th = {r["parameter"]: r["value"] for r in csv.DictReader(open(THRESH_CSV, encoding="utf-8"))}
    t_s, t_v, t_w, e_sea = (float(th[k]) for k in ("T_s", "T_v", "T_w", "E_sea"))
    if not CAND_GPKG.exists():
        stop("2003/candidates_2003.gpkg not found (regenerable): run scripts/04_urban_seeds_2003.py first.")
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        stop(f"Earth Engine initialization failed: {exc}")

    # ------------------------------------------------------------------ 1. domain
    print("[1/5] Gravel-plain domain (same automatic criteria as the other strata; no model output)")
    with contextlib.redirect_stdout(io.StringIO()):
        built, window, moll = step4.fetch_ghsl(aoi)
    polys, _ = step4.cell_polygons(window, moll)
    f = {e: built[e] / step4.CELL ** 2 for e in step4.EPOCHS}
    rows, cols = np.nonzero(aoi_mask)
    x = grid["bounds"]["xmin"] + (cols + 0.5) * PIXEL
    y = grid["bounds"]["ymax"] - (rows + 0.5) * PIXEL
    boxes = shapely.box(x - PIXEL / 2, y - PIXEL / 2, x + PIXEL / 2, y + PIXEL / 2)
    pairs, d = shapely.STRtree(polys[(f[step4.EPOCHS[0]] > 0) | (f[step4.EPOCHS[1]] > 0)]).query_nearest(
        boxes, return_distance=True, all_matches=False)
    dist = np.full(rows.size, np.nan)
    dist[pairs[0]] = d
    v = {n: F[n][aoi_mask] for n in names}
    cand = gpd.read_file(CAND_GPKG)
    urban = cand[cand["stratum"] == "urban"]
    city_seeds = urban[(urban.geometry.y >= CITY[1]) & (urban.geometry.y < CITY[2])]
    flat_grid = (F["Slope"] <= t_s) & aoi_mask
    lab, n_comp = label(flat_grid, structure=np.ones((3, 3), bool))
    plain_labels = set(lab[city_seeds["row"].to_numpy(), city_seeds["col"].to_numpy()].tolist()) - {0}
    plain = np.isin(lab, sorted(plain_labels))
    steps = [("City zone", (y >= CITY[1]) & (y < CITY[2])),
             (f"flat (slope <= {t_s:.2f} deg)", v["Slope"] <= t_s),
             (f"not water (MNDWI <= {t_w:.4f})", v["MNDWI"] <= t_w),
             (f"not vegetation (NDVI <= {t_v:.4f})", v["NDVI"] <= t_v),
             (f"above E_sea ({e_sea:.2f} m)", v["Elevation"] > e_sea),
             (f"> {FAR_FROM_BUILT_M} m from any GHSL 2000/2005 built cell", dist > FAR_FROM_BUILT_M),
             ("on the flat plain connected to the City-zone urban seeds", plain[rows, cols])]
    keep = np.ones(rows.size, bool)
    for text, cond in steps:
        keep &= cond
        print(f"  {text:<58}{int(keep.sum()):>8,}")
    print(f"  ({n_comp} flat components; the plain = component(s) {sorted(plain_labels)}, "
          f"{plain.sum() * 900 / 1e6:.1f} km2)")

    # ------------------------------------------------------------------ 2. quota (Step 5 rule)
    print("\n[2/5] Quota from the Step 5 envelope rule")
    u = urban[SPECTRAL].to_numpy()
    mu, inv = u.mean(0), np.linalg.inv(np.cov(u, rowvar=False))
    xs = np.column_stack([v[n][keep] for n in SPECTRAL]) - mu
    w_g = float(np.mean(np.einsum("ij,jk,ik->i", xs, inv, xs) <= ENVELOPE_CHI2))
    alloc = list(csv.DictReader(open(ALLOC_CSV, encoding="utf-8")))
    land = {r["stratum"]: (float(r["pct_inside_urban_envelope"]) / 100, int(r["target"]))
            for r in alloc if r["group"] == "land hard negative"}
    budget = sum(t for _, t in land.values())
    w_land = sum(w for w, _ in land.values())
    quota = round(budget * w_g / (w_land + w_g))
    print(f"  share inside the urban envelope: gravel plain {100 * w_g:.1f}% | land strata "
          + " | ".join(f"{s} {100 * w:.1f}%" for s, (w, _) in land.items()))
    print(f"  quota = round({budget} x {w_g:.3f} / ({w_land:.3f} + {w_g:.3f})) = {quota} "
          "(added on top of the baseline samples)")

    # ------------------------------------------------------------------ 3. thinning
    print(f"\n[3/5] Thinning >= {MIN_DIST_M} m (seed {SEED}), also from every baseline sample")
    base = gpd.read_file(SAMPLES_GPKG)
    r = int(math.ceil(MIN_DIST_M / PIXEL)) - 1
    blocked = np.zeros(aoi_mask.shape, bool)
    for br, bc in zip(base["row"], base["col"]):
        blocked[max(br - r, 0):br + r + 1, max(bc - r, 0):bc + r + 1] = True
    idx = np.flatnonzero(keep)
    pool = []
    for i in idx[np.random.default_rng(SEED).permutation(idx.size)]:
        if not blocked[rows[i], cols[i]]:
            pool.append(i)
            blocked[max(rows[i] - r, 0):rows[i] + r + 1, max(cols[i] - r, 0):cols[i] + r + 1] = True
    chosen = np.array(pool[:quota])
    print(f"  domain {idx.size:,} -> thinned pool {len(pool)} -> selected {len(chosen)} (quota {quota})")
    if len(chosen) < quota:
        print(f"  shortfall: {quota - len(chosen)} (pool exhausted)")

    # ------------------------------------------------------------------ 4. folds and table
    print("\n[4/5] Blocks and folds")
    gx, gy = x[chosen], y[chosen]
    blocks = [f"E{int(a // 1000)}_N{int(b // 1000)}" for a, b in zip(gx, gy)]
    fold_of = dict(zip(base["block"], base["fold"]))
    old_blocks = set(fold_of)
    count0 = {k: int(((base["fold"] == k) & (base["class"] == 0)).sum()) for k in range(1, N_FOLDS + 1)}
    gravel = {k: sum(fold_of.get(b) == k for b in blocks) for k in range(1, N_FOLDS + 1)}
    for blk, n in sorted(((b, blocks.count(b)) for b in set(blocks) - old_blocks),
                         key=lambda t: (-t[1], t[0])):
        k = min(gravel, key=lambda k: (gravel[k], count0[k], k))
        fold_of[blk] = k
        gravel[k] += n
    folds = [fold_of[b] for b in blocks]
    print(f"  {len(set(blocks))} blocks ({len(set(blocks) & old_blocks)} already hold baseline "
          f"samples and keep their fold; {len(set(blocks) - old_blocks)} new blocks assigned)")
    print("  gravel-plain samples per fold: " + " | ".join(
        f"{k}: {folds.count(k)}" for k in range(1, N_FOLDS + 1)))
    prov = None
    if PROVISIONAL_TIF.exists():
        with rasterio.open(PROVISIONAL_TIF) as src:
            prov = src.read(1)[rows[chosen], cols[chosen]]
        print(f"  for information only (not used in the selection): {int((prov == 1).sum())} of "
              f"{len(chosen)} selected pixels ({100 * np.mean(prov == 1):.0f}%) were mapped urban by the "
              "provisional model")
    table = gpd.GeoDataFrame({
        "sample_id": np.arange(int(base["sample_id"].max()) + 1,
                               int(base["sample_id"].max()) + 1 + len(chosen)),
        "x": gx, "y": gy, "row": rows[chosen], "col": cols[chosen], "in_aoi": 1, "class": 0,
        "stratum": "gravel_plain", "zone": CITY[0], "block": blocks, "fold": folds,
        **{n: np.round(v[n][chosen], 6) for n in names}},
        geometry=gpd.points_from_xy(gx, gy), crs=grid["crs"])
    write_bytes_guarded(OUT_CSV, csv_bytes(COLUMNS + names, table[COLUMNS + names].itertuples(index=False)),
                        args.overwrite)
    same = False
    if OUT_GPKG.exists():
        old = gpd.read_file(OUT_GPKG)
        same = len(old) == len(table) and all(np.array_equal(old[c].to_numpy(), table[c].to_numpy())
                                              for c in COLUMNS + names)
        if same:
            print(f"  unchanged (identical samples exist): {rel(OUT_GPKG)}")
        elif not args.overwrite:
            stop(f"{rel(OUT_GPKG)} exists and differs; NOT overwritten (use --overwrite).")
        else:
            OUT_GPKG.unlink()
    if not same:
        table.to_file(OUT_GPKG, layer="samples_2003_gravel", driver="GPKG")
        print(f"  saved: {rel(OUT_GPKG)} ({len(table)} points)")

    # ------------------------------------------------------------------ 5. quicklook
    print("\n[5/5] Quicklook for confirmation")
    b = grid["bounds"]
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    rgb = []
    for band in ("SR_B3", "SR_B2", "SR_B1"):
        lo, hi = np.percentile(F[band][aoi_mask], (2, 98))
        rgb.append(np.clip((F[band] - lo) / (hi - lo), 0, 1))
    rgba = np.dstack(rgb + [aoi_mask.astype(float)])
    domain = np.zeros(aoi_mask.shape, bool)
    domain[rows[keep], cols[keep]] = True
    halo = [pe.withStroke(linewidth=2, foreground="white")]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.2), dpi=150, facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [0.42, 1]})
    for ax, (xl, yl) in zip(axes, ((extent[:2], extent[2:]), ((587.5, 595.3), (2955.6, 2962.4)))):
        ax.imshow(rgba, extent=extent, interpolation="nearest")
        ax.imshow(np.ma.masked_where(~domain, np.ones(domain.shape)), extent=extent,
                  cmap=matplotlib.colors.ListedColormap([NEW_C]), alpha=0.25, interpolation="nearest")
        bu = base[base["class"] == 1]
        bn = base[(base["class"] == 0) & (base["in_aoi"] == 1)]
        ax.scatter(bu.geometry.x / 1e3, bu.geometry.y / 1e3, s=8, color=URBAN_C, edgecolors="white",
                   linewidths=0.3, label=f"baseline urban samples ({len(bu)})")
        ax.scatter(bn.geometry.x / 1e3, bn.geometry.y / 1e3, s=8, color=MUTED, edgecolors="white",
                   linewidths=0.3, label=f"baseline non-urban samples in AOI ({len(bn)})")
        ax.scatter(gx / 1e3, gy / 1e3, s=22, color=NEW_C, edgecolors=INK, linewidths=0.5,
                   label=f"NEW gravel-plain samples ({len(chosen)})")
        for yy in (CITY[1], CITY[2]):
            ax.axhline(yy / 1e3, color=INK, lw=0.7, ls="--")
        ex, ey = aoi.exterior.xy
        ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=INK, lw=0.6)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.tick_params(labelsize=7, colors=MUTED)
    axes[0].set_title("Overview (dashed = City zone)", loc="left", color=INK, fontsize=9,
                      fontweight="bold")
    axes[1].set_title("City zone: gravel-plain domain (shaded) and new samples", loc="left", color=INK,
                      fontsize=9, fontweight="bold")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0, -0.06), frameon=False, ncol=3, labelcolor=INK2)
    fig.suptitle("Safaga 2003 - new gravel-plain samples for confirmation (flat, > 300 m from GHSL "
                 "built, on the plain connected to the city; no model output used)", x=0.01, ha="left",
                 color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    QL_PNG.parent.mkdir(exist_ok=True)
    write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 8 COMPLETE (gravel-plain samples; nothing trained).")


if __name__ == "__main__":
    main()
