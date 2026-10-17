"""
Step 7 - Provisional 2003 urban map (NOT final). No model changes.

Safaga Urban Growth Modeling (MSc thesis).

  1. AOI pixels (exact pixel-centre rule, pixel-aligned region) and the baseline classifier:
     ee.Classifier.smileRandomForest (700 trees, minLeafPopulation 2, bagFraction 0.7, seed 42) trained
     in Earth Engine on all samples (2003/samples_2003.gpkg) with the 11 baseline features (no
     Elevation; CLAUDE.md).
  2. The 2003 composite (Step 3 functions, same scenes) is classified: hard majority vote of the
     trees -> urban (1) / non-urban (0), as in the CV. The RF urban probability (soft vote: mean of
     the trees' leaf class probabilities) is exported as a diagnostic only; no probability threshold
     is applied. Hard and soft votes can disagree near the decision boundary.
  3. Export on the master grid with the automatic grid check:
       2003/Safaga_Urban_2003_provisional.tif      uint8, 1 = urban, 0 = non-urban, 255 = outside AOI
       2003/Safaga_UrbanProb_2003_provisional.tif  float32 probability, -9999 outside the AOI
  4. Urban area: pixel count x 900 m2 (primary, planar EPSG:32636) and ee.Image.pixelArea()
     (cross-check). Sanity reference only (not accuracy): GHSL 2000/2005 built-up in the AOI.
  5. Candidate false alarms: urban pixels > 300 m from any GHSL cell built in 2000 or 2005. Also the
     share of the Step 4 high-confidence candidates of each stratum mapped urban (a consistency check
     on pixels that are not an independent sample, not an accuracy estimate).
  6. Quicklooks over the 2003 true-colour composite: the full AOI and zooms (old city, north resorts,
     south, northern sabkha).

Outputs:
  2003/Safaga_Urban_2003_provisional.tif, 2003/Safaga_UrbanProb_2003_provisional.tif
  Tables/07_urban_area_2003_provisional.csv, Tables/07_map_diagnostics_2003_provisional.csv
  2003/quicklooks/07_provisional_map_2003.png, 2003/quicklooks/07_provisional_zooms_2003.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/07_provisional_map_2003.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import sys
from pathlib import Path

import ee
import geopandas as gpd
import matplotlib
import numpy as np
import pyproj
import rasterio
import shapely

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402  (backend must be set first)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "Model" / "grid_config.json"
FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
AOI_GPKG = ROOT / "AOI" / "Safaga_AOI_dissolved_32636.gpkg"
SAMPLES_GPKG = ROOT / "2003" / "samples_2003.gpkg"
CAND_GPKG = ROOT / "2003" / "candidates_2003.gpkg"
SCENES_CSV = ROOT / "Tables" / "03_composite2003_scenes.csv"
THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
URBAN_TIF = ROOT / "2003" / "Safaga_Urban_2003_provisional.tif"
PROB_TIF = ROOT / "2003" / "Safaga_UrbanProb_2003_provisional.tif"
AREA_CSV = ROOT / "Tables" / "07_urban_area_2003_provisional.csv"
DIAG_CSV = ROOT / "Tables" / "07_map_diagnostics_2003_provisional.csv"
QL_DIR = ROOT / "2003" / "quicklooks"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"
PIXEL_AREA = 900.0
URBAN_NODATA, PROB_NODATA = 255, -9999.0
FA_DIST_M = 300   # user-defined: mapped urban farther than this from any GHSL built cell is flagged
# Zoom windows (UTM km: xmin, xmax, ymin, ymax) around the built-up clusters of each zone and the
# northern sabkha flats seen on the Step 4/5 maps - display only.
ZOOMS = [("A", "Old city", (591.6, 594.9, 2956.0, 2961.8)),
         ("B", "North resorts", (592.6, 595.3, 2962.4, 2966.2)),
         ("C", "South", (591.0, 594.3, 2951.1, 2956.0)),
         ("D", "Northern sabkha", (592.6, 595.3, 2965.8, 2969.8))]

# Display (dataviz reference palette): two categories -> slots 1 (blue) and 2 (orange); probability
# -> one-hue sequential blue ramp (steps 100-700).
SURFACE, INK, INK2, MUTED, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
URBAN_C, FA_C = "#2a78d6", "#eb6834"
PROB_CMAP = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def stop(message):
    sys.exit(f"\n[STOP] {message}")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step3 = load("step3", ROOT / "scripts" / "03_composite2003_features.py")
step4 = load("step4", ROOT / "scripts" / "04_urban_seeds_2003.py")
step6 = load("step6", ROOT / "scripts" / "06_spatialcv_2003.py")
FEATURES = step6.FEATURE_SETS["noElevation"]     # baseline model (CLAUDE.md)
RF_PARAMS = step6.RF_PARAMS
rel, csv_bytes, write_bytes_guarded = step3.rel, step3.csv_bytes, step3.write_bytes_guarded


# ----------------------------------------------------------------------------- 1. classifier
def train_classifier():
    print("[1/7] Baseline classifier trained in Earth Engine on all samples")
    samples = gpd.read_file(SAMPLES_GPKG)
    fc = step6.to_fc(samples)
    clf = ee.Classifier.smileRandomForest(**RF_PARAMS).train(
        features=fc, classProperty="class", inputProperties=FEATURES)
    prob_clf = clf.setOutputMode("MULTIPROBABILITY")
    # Which element of the probability array is the urban class? Checked against the class output.
    rows = (fc.classify(clf, "pred").classify(prob_clf, "prob")
            .reduceColumns(ee.Reducer.toList(2), ["pred", "prob"]).get("list").getInfo())
    pred = np.array([r[0] for r in rows])
    prob = np.array([r[1] for r in rows], dtype=float)
    # The class output is the hard majority vote of the trees; the probability output is the soft
    # vote (mean of the trees' leaf class probabilities; leaves hold >= 2 samples and may be mixed).
    # They can disagree only near the decision boundary, so the urban element is the one that agrees
    # with the hard vote for the large majority of samples.
    agree = {i: int(np.sum((prob[:, i] > 0.5) == (pred == 1))) for i in range(prob.shape[1])}
    idx = max(agree, key=agree.get)
    diff = (prob[:, idx] > 0.5) != (pred == 1)
    print(f"  {len(samples)} samples, {len(FEATURES)} features ({', '.join(FEATURES)})")
    print(f"  RF {RF_PARAMS}; urban probability = array element {idx}: agrees with the hard vote for "
          f"{agree[idx]}/{len(rows)} samples; the other {int(diff.sum())} have soft-vote probabilities "
          f"{sorted(np.round(prob[diff, idx], 3).tolist())}")
    if agree[idx] < 0.9 * len(rows):
        stop("Cannot identify the urban element of the probability output.")
    return clf, prob_clf, idx


# ----------------------------------------------------------------------------- 2-3. map and export
def classify_and_export(clf, prob_clf, idx, region_ee, grid, aoi_mask, overwrite):
    print("\n[2/7] Classification of the 2003 composite and export on the master grid")
    groups = {}
    with open(SCENES_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            groups.setdefault(r["date"], []).append((int(r["mosaic_priority"]), r["scene_id"]))
    dates = [(d, [s for _, s in sorted(v, reverse=True)]) for d, v in sorted(groups.items())]
    b = grid["bounds"]
    rect = ee.Geometry.Rectangle([b["xmin"], b["ymin"], b["xmax"], b["ymax"]], grid["crs"], False)
    with contextlib.redirect_stdout(io.StringIO()):   # Step 3's own progress lines
        feat_img, _ = step3.build_stack(dates, rect)
    stack = feat_img.select(FEATURES)
    urban = stack.classify(clf).clip(region_ee)
    prob = stack.classify(prob_clf).arrayGet([idx]).rename("urban_probability").clip(region_ee)
    tags = {"SOURCE": "2003 composite (scripts/03); samples 2003/samples_2003.gpkg",
            "MODEL": f"ee.Classifier.smileRandomForest {RF_PARAMS}; features: {', '.join(FEATURES)}",
            "STATUS": "PROVISIONAL - not the final map", "SCRIPT": "scripts/07_provisional_map_2003.py"}
    step3.write_raster_guarded(URBAN_TIF, step3.fetch_on_grid(
        urban.unmask(URBAN_NODATA, False).toUint8(), grid), ["urban"], "uint8", URBAN_NODATA, grid,
        {**tags, "VALUES": "1 = urban, 0 = non-urban, 255 = NoData outside the AOI"}, overwrite)
    step3.write_raster_guarded(PROB_TIF, step3.fetch_on_grid(
        prob.unmask(PROB_NODATA, False).toFloat(), grid), ["urban_probability"], "float32",
        PROB_NODATA, grid, {**tags, "VALUES": "soft-vote urban probability: mean of the trees' leaf "
                                              "class probabilities (diagnostic only)"}, overwrite)

    print("\n[3/7] Automatic grid check (files on disk vs Model/grid_config.json)")
    u = step3.check_export(URBAN_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
    p = step3.check_export(PROB_TIF, ["urban_probability"], "float32", PROB_NODATA, grid, aoi_mask)[0]
    values = set(np.unique(u[aoi_mask]).tolist())
    in_range = bool(((p[aoi_mask] >= 0) & (p[aoi_mask] <= 1)).all())
    checks = [(values <= {0, 1}, f"urban map values inside the AOI: {sorted(values)} (only 0/1)"),
              (in_range, "probability within [0, 1]")]
    for ok, text in checks:
        print(f"    {'PASS' if ok else 'FAIL'}  {text}")
    if not all(ok for ok, _ in checks):
        stop("Map checks failed.")
    differ = (u[aoi_mask] == 1) != (p[aoi_mask] > 0.5)
    if differ.any():
        print(f"    info  hard vote (map) differs from soft vote > 0.5 for {int(differ.sum())} AOI pixels "
              f"(soft-vote probability {p[aoi_mask][differ].min():.3f}-{p[aoi_mask][differ].max():.3f})")
    return urban, u, p


# ----------------------------------------------------------------------------- 4. area
def urban_area(urban, u, region_ee, grid, aoi_mask, f, in_aoi_cells, overwrite):
    print("\n[4/7] Urban area (pixel count x 900 m2 = primary; ee.Image.pixelArea() = cross-check)")
    n_urban, n_aoi = int((u[aoi_mask] == 1).sum()), int(aoi_mask.sum())
    sums = ee.Image.pixelArea().addBands(ee.Image.pixelArea().updateMask(urban.eq(1)).rename("urban")) \
        .reduceRegion(reducer=ee.Reducer.sum().unweighted(), geometry=region_ee, crs=grid["crs"],
                      crsTransform=grid["crsTransform"], maxPixels=1e8).getInfo()
    rows = [["urban", n_urban, n_urban * PIXEL_AREA, n_urban * PIXEL_AREA / 1e6, sums["urban"],
             sums["urban"] / 1e6, 100 * n_urban / n_aoi],
            ["AOI", n_aoi, n_aoi * PIXEL_AREA, n_aoi * PIXEL_AREA / 1e6, sums["area"],
             sums["area"] / 1e6, 100.0]]
    print(f"  {'':<8}{'pixels':>9}{'count x 900 (km2)':>19}{'pixelArea (km2)':>17}{'difference':>12}"
          f"{'% of AOI':>10}")
    for r in rows:
        print(f"  {r[0]:<8}{r[1]:>9,}{r[3]:>19.4f}{r[5]:>17.4f}{100 * (r[4] - r[2]) / r[2]:>+11.2f}%"
              f"{r[6]:>10.2f}")
    t_ghsl = next(float(r["value"]) for r in csv.DictReader(open(THRESH_CSV, encoding="utf-8"))
                  if r["parameter"] == "T_ghsl")
    print("  sanity reference only (not accuracy) - GHSL inside the AOI (cells with centre in the AOI):")
    ref = []
    for e in step4.EPOCHS:
        fe = f[e][in_aoi_cells]
        ref += [[f"GHSL {e} building surface (sum of built_surface)", fe.sum() * 1e4 / 1e6],
                [f"GHSL {e} extent of cells with any building", (fe > 0).sum() * 1e4 / 1e6]]
    persistent = np.minimum(f[step4.EPOCHS[0]], f[step4.EPOCHS[1]])[in_aoi_cells]
    ref.append([f"GHSL 2000-2005 extent of persistent cells >= T_ghsl ({t_ghsl})",
                (persistent >= t_ghsl).sum() * 1e4 / 1e6])
    for name, km2 in ref:
        print(f"    {name:<62}{km2:>9.3f} km2")
    print(f"    {'provisional 2003 map: urban (buildings + paved surfaces)':<62}{rows[0][3]:>9.3f} km2")
    out = [["area", r[0], r[1], round(r[2], 1), round(r[3], 4), round(r[4], 1), round(r[5], 4),
            round(r[6], 3)] for r in rows]
    out += [["ghsl_reference", name, "", "", round(km2, 4), "", "", ""] for name, km2 in ref]
    write_bytes_guarded(AREA_CSV, csv_bytes(["section", "item", "pixels", "count_x900_m2",
                                             "count_x900_km2", "pixelArea_m2", "pixelArea_km2",
                                             "pct_of_AOI"], out), overwrite)
    return n_urban


# ----------------------------------------------------------------------------- 5. false alarms
def false_alarms(u, grid, aoi_mask, f, polys, n_urban, overwrite):
    print(f"\n[5/7] Candidate false alarms: urban pixels > {FA_DIST_M} m from any GHSL cell built in "
          f"{' or '.join(step4.EPOCHS)}")
    rows_, cols_ = np.nonzero((u == 1) & aoi_mask)
    x = grid["bounds"]["xmin"] + (cols_ + 0.5) * 30
    y = grid["bounds"]["ymax"] - (rows_ + 0.5) * 30
    boxes = shapely.box(x - 15, y - 15, x + 15, y + 15)
    built_any = (f[step4.EPOCHS[0]] > 0) | (f[step4.EPOCHS[1]] > 0)
    pairs, d = shapely.STRtree(polys[built_any]).query_nearest(boxes, return_distance=True,
                                                               all_matches=False)
    dist = np.full(rows_.size, np.nan)
    dist[pairs[0]] = d
    far = dist > FA_DIST_M
    fa_mask = np.zeros(aoi_mask.shape, bool)
    fa_mask[rows_[far], cols_[far]] = True
    print(f"  {int(far.sum()):,} pixels = {far.sum() * PIXEL_AREA / 1e6:.4f} km2 = "
          f"{100 * far.sum() / n_urban:.1f}% of the mapped urban area")
    diag = [["false_alarm_candidates", f"> {FA_DIST_M} m from GHSL built", int(far.sum()),
             round(far.sum() * PIXEL_AREA / 1e6, 4), round(100 * far.sum() / n_urban, 2)]]
    for name, lo, hi in step4.ZONES:
        z = (y >= lo) & (y < hi)
        print(f"    {name:<16} {int((far & z).sum()):>6,} of {int(z.sum()):>6,} urban pixels "
              f"({100 * (far & z).sum() / max(z.sum(), 1):.1f}%)")
        diag.append(["false_alarm_candidates_by_zone", name, int((far & z).sum()),
                     round((far & z).sum() * PIXEL_AREA / 1e6, 4),
                     round(100 * (far & z).sum() / max(z.sum(), 1), 2)])

    print("\n  Step 4 high-confidence candidates mapped as urban (consistency check, not accuracy):")
    if not CAND_GPKG.exists():
        print("    candidates_2003.gpkg not found (regenerable, not versioned) - skipped")
    else:
        cand = gpd.read_file(CAND_GPKG)
        cand = cand[cand["in_aoi"] == 1].copy()
        desert = cand["stratum"] == "desert_bare"
        albedo = cand.loc[desert, ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]].mean(axis=1)
        t_alb = step4.otsu(albedo.to_numpy())   # same split as Step 5
        cand.loc[desert, "stratum"] = np.where(albedo >= t_alb, "desert_bright", "desert_dark")
        cand["mapped_urban"] = u[cand["row"].to_numpy(), cand["col"].to_numpy()] == 1
        for st, dd in cand.groupby("stratum"):
            k = int(dd["mapped_urban"].sum())
            print(f"    {st:<20} {k:>6,} of {len(dd):>6,} = {100 * k / len(dd):5.1f}%")
            diag.append(["candidates_mapped_urban", st, k, round(k * PIXEL_AREA / 1e6, 4),
                         round(100 * k / len(dd), 2)])
    write_bytes_guarded(DIAG_CSV, csv_bytes(["section", "item", "pixels", "km2", "percent"], diag),
                        overwrite)
    return fa_mask


# ----------------------------------------------------------------------------- 6-7. figures
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8,
                     "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK2})


def png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()


def figures(feat, aoi_mask, u, p, fa_mask, aoi, grid, overwrite):
    print("\n[6/7] Quicklook: full AOI")
    b = grid["bounds"]
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    rgb = []
    for i in (2, 1, 0):   # SR_B3, SR_B2, SR_B1 with the AOI 2-98% stretch (as in Step 3)
        lo, hi = np.percentile(feat[i][aoi_mask], (2, 98))
        rgb.append(np.clip((feat[i] - lo) / (hi - lo), 0, 1))
    rgba = np.dstack(rgb + [aoi_mask.astype(float)])
    overlay = np.zeros(aoi_mask.shape + (4,))
    near = (u == 1) & aoi_mask & ~fa_mask
    overlay[near] = matplotlib.colors.to_rgba(URBAN_C, 0.6)
    overlay[fa_mask] = matplotlib.colors.to_rgba(FA_C, 0.9)
    legend = [Patch(color=URBAN_C, alpha=0.6, label=f"urban, within {FA_DIST_M} m of GHSL built "
                                                     f"({near.sum():,} px)"),
              Patch(color=FA_C, alpha=0.9, label=f"urban, > {FA_DIST_M} m from GHSL built: candidate "
                                                 f"false alarm ({fa_mask.sum():,} px)")]
    halo = [pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()]

    def outline(ax):
        ex, ey = aoi.exterior.xy
        ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=INK, lw=0.6, path_effects=halo)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 11.5), dpi=150, facecolor=SURFACE)
    axes[0].imshow(rgba, extent=extent, interpolation="nearest")
    axes[0].imshow(overlay, extent=extent, interpolation="nearest")
    for key, name, (x0, x1, y0, y1) in ZOOMS:
        axes[0].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=INK, lw=0.9,
                                    path_effects=halo))
        axes[0].text(x0 + 0.08, y1 - 0.1, key, color=INK, fontsize=9, fontweight="bold", va="top",
                     path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    axes[0].legend(handles=legend, loc="upper left", bbox_to_anchor=(0, -0.05), frameon=False,
                   labelcolor=INK2)
    axes[0].set_title("Provisional urban map 2003 (boxes A-D = zooms)", loc="left", color=INK,
                      fontsize=9, fontweight="bold")
    im = axes[1].imshow(np.ma.masked_where(~aoi_mask, p), extent=extent, interpolation="nearest",
                        cmap=PROB_CMAP.with_extremes(bad=(0, 0, 0, 0)), vmin=0, vmax=1)
    cb = fig.colorbar(im, ax=axes[1], orientation="horizontal", fraction=0.035, pad=0.06)
    cb.outline.set_edgecolor(AXIS)
    cb.set_label("RF soft-vote urban probability (mean leaf probability; diagnostic only)", color=INK2)
    axes[1].set_title("Urban probability", loc="left", color=INK, fontsize=9, fontweight="bold")
    for ax in axes:
        outline(ax)
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_xlabel("Easting (km, UTM 36N)")
    axes[0].set_ylabel("Northing (km)")
    fig.suptitle("Safaga 2003 - PROVISIONAL classification (baseline RF, 11 features) over the "
                 "true-colour composite", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    write_bytes_guarded(QL_DIR / "07_provisional_map_2003.png", png_bytes(fig), overwrite)

    print("\n[7/7] Quicklook: zooms")
    fig, axes = plt.subplots(len(ZOOMS), 2, figsize=(9, 5.2 * len(ZOOMS)), dpi=130, facecolor=SURFACE)
    for row, (key, name, (x0, x1, y0, y1)) in zip(axes, ZOOMS):
        for ax, with_map in zip(row, (False, True)):
            ax.imshow(rgba, extent=extent, interpolation="nearest")
            if with_map:
                ax.imshow(overlay, extent=extent, interpolation="nearest")
            outline(ax)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_title(f"{key}  {name} - {'provisional urban map' if with_map else 'true colour 2003'}",
                         loc="left", color=INK, fontsize=8.5, fontweight="bold")
            ax.tick_params(labelsize=7)
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.02, -0.01), frameon=False,
               labelcolor=INK2, ncol=1)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    write_bytes_guarded(QL_DIR / "07_provisional_zooms_2003.png", png_bytes(fig), overwrite)


def main():
    parser = argparse.ArgumentParser(description="Step 7: provisional 2003 urban map.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()

    grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
    aoi = gpd.read_file(AOI_GPKG).geometry.iloc[0]
    with rasterio.open(FEAT_TIF) as src:
        feat = src.read()
        aoi_mask_file = feat[0] != src.nodata
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        stop(f"Earth Engine initialization failed: {exc}")
    with contextlib.redirect_stdout(io.StringIO()):
        aoi_mask, region_ee = step3.aoi_pixels(aoi, grid)   # stops itself if EE != local
    if not np.array_equal(aoi_mask, aoi_mask_file):
        stop("AOI pixel mask differs from the NoData mask of Safaga_feat2003.tif.")

    clf, prob_clf, idx = train_classifier()
    urban, u, p = classify_and_export(clf, prob_clf, idx, region_ee, grid, aoi_mask, args.overwrite)
    with contextlib.redirect_stdout(io.StringIO()):   # Step 4's own progress lines
        built, window, moll = step4.fetch_ghsl(aoi)
    polys, to_utm = step4.cell_polygons(window, moll)
    x0, y1, ncol, nrow = window
    cx, cy = np.meshgrid(x0 + (np.arange(ncol) + 0.5) * step4.CELL, y1 - (np.arange(nrow) + 0.5) * step4.CELL)
    in_aoi_cells = shapely.contains_xy(aoi, *to_utm.transform(cx, cy))
    f = {e: built[e] / step4.CELL ** 2 for e in step4.EPOCHS}
    n_urban = urban_area(urban, u, region_ee, grid, aoi_mask, f, in_aoi_cells, args.overwrite)
    fa_mask = false_alarms(u, grid, aoi_mask, f, polys, n_urban, args.overwrite)
    QL_DIR.mkdir(exist_ok=True)
    figures(feat, aoi_mask, u, p, fa_mask, aoi, grid, args.overwrite)
    print("\nSTEP 7 COMPLETE (PROVISIONAL map; no model changes).")


if __name__ == "__main__":
    main()
