"""
Step 12 - Blind expert review of training points (2003): the east strip of the grey-plain window and
the urban samples from low-fraction GHSL cells. Prepares the review sheet only: no label is changed
here and no model is run.

Safaga Urban Growth Modeling (MSc thesis).

Why: Step 11 found GHSL-derived urban training samples (Step 5) next to grey-plain points that the
author labelled N, in the east strip of the grey-plain labelling window. Author's local knowledge
(CLAUDE.md): in 2003 the only built-up area in or near this strip was the small neighbourhood "Zarzara",
slightly west of the main road, opposite Safaga El-Balad in the south; the rest of the strip was not
built-up. Extension (author, 2026-10-13): GHS_BUILT_S measures building footprint only (not paved
surfaces), so the urban samples from the cells with the lowest built fraction are the least reliable
for the 30 m majority rule.

Review set (rules fixed before any review label; no label and no model output used):
  (1) east strip (geographic rule): every training point of any source and class (Step 5 samples,
      Step 8 gravel-plain samples) and every grey-plain point (N or X) whose pixel centre lies in
      x 592.2-593.3 km, y 2956.0-2959.4 km (the east strip of the window from its grid column at
      x = 592.2 km, plus 300 m - the grid spacing - east of the window edge);
  (2) low GHSL fraction: every Step 5 urban sample whose GHSL source cell (the 100 m cell holding the
      pixel centre) has a persistent built fraction min(f2000, f2005) < 0.3 (0.203-0.3, the lowest
      bin; selection by GHSL fraction only). Urban samples from cells >= 0.3 outside the east strip
      stay unchanged.
  The set is the union of (1) and (2) without duplicates.
Blinding: shuffled order (seed 42) and neutral codes C01, C02, ... The sheet shows no coordinates, no
  source, no previous label, no other point and no model output. The key (code -> source, id, previous
  label, selection) is a separate file that the author does not open before labelling.
Sheet (one row per code): 630 x 630 m chips of the 2003 composite, true colour (B3-B2-B1) and false
  colour (B7-B4-B2), target pixel framed; display stretch = min-max over the Step 10 plain pixels and
  all target pixels (no target pixel clipped). Locator: a 3.8 x 3.8 km window centred on the point
  (2003 true colour, AOI 2-98% stretch) with the point and the chip footprint (the points span all
  zones, so one fixed window cannot show them).

Outputs (regenerated; the earlier 85-point sheet with codes B01-B85 is superseded, see git history):
  2003/labelling/east_strip_review_chips_2003.pdf
  2003/labelling/east_strip_review_labels_2003.csv   code, label, basis (blank; filled by the author)
  2003/labelling/east_strip_review_KEY_2003.csv      code -> source, id, x, y, previous label,
                                                    selection, GHSL fraction (not opened before labelling)

Run:  C:/Users/DELL/anaconda3/python.exe scripts/12_east_strip_review_2003.py [--overwrite]
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path

import ee
import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
import shapely
from scipy.ndimage import label

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402  (backend must be set first)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "Model" / "grid_config.json"
FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
AOI_GPKG = ROOT / "AOI" / "Safaga_AOI_dissolved_32636.gpkg"
SAMPLES = {"step5": ROOT / "2003" / "samples_2003.gpkg", "step8": ROOT / "2003" / "samples_2003_gravel.gpkg"}
GREY_CSV = ROOT / "2003" / "labelling" / "grey_plain_labels_2003.csv"
SUBSET_CSV = ROOT / "2003" / "labelling" / "grey_plain_intrarater_subset_2003.csv"
CAND_GPKG = ROOT / "2003" / "candidates_2003.gpkg"
THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
OUT_DIR = ROOT / "2003" / "labelling"
PDF_PATH = OUT_DIR / "east_strip_review_chips_2003.pdf"
LABELS_PATH = OUT_DIR / "east_strip_review_labels_2003.csv"
KEY_PATH = OUT_DIR / "east_strip_review_KEY_2003.csv"
EE_PROJECT = "project-a14348e5-614d-4ca5-904"

BAND = (592200.0, 593300.0, 2956000.0, 2959400.0)     # (1) east-strip review band
WINDOW = (590400.0, 593000.0, 2956000.0, 2959400.0)   # grey-plain labelling window (Step 10)
LOW_FRACTION_MAX = 0.3                                # (2) author's decision (lowest fraction bin)
CITY_ZONE = (2956000.0, 2962000.0)
LOCATOR_M = 3800.0
PIXEL = 30
CHIP_PX = 21
SEED = 42
CODE_PREFIX = "C"
ROWS_PER_PAGE = 4

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step3 = load("step3", ROOT / "scripts" / "03_composite2003_features.py")
step4 = load("step4", ROOT / "scripts" / "04_urban_seeds_2003.py")
rel, csv_bytes, write_bytes_guarded = step3.rel, step3.csv_bytes, step3.write_bytes_guarded


def in_band(x, y):
    return (x >= BAND[0]) & (x <= BAND[1]) & (y >= BAND[2]) & (y <= BAND[3])


def ghsl_fraction(x, y, aoi):
    """Persistent built fraction min(f2000, f2005) of the GHSL cell holding each point."""
    with contextlib.redirect_stdout(io.StringIO()):
        built, window, moll = step4.fetch_ghsl(aoi)
    polys, _ = step4.cell_polygons(window, moll)
    f0, f1 = (built[e].ravel() / step4.CELL ** 2 for e in step4.EPOCHS)
    pi, ci = shapely.STRtree(polys.ravel()).query(shapely.points(x, y), predicate="within")
    cell = np.full(len(x), -1)
    cell[pi] = ci
    if (cell < 0).any():
        step3.stop("A sample lies outside every GHSL cell.")
    return np.minimum(f0[cell], f1[cell])


def review_set(grid, aoi):
    """Union of (1) the east-strip points and (2) the low-fraction urban samples, in a canonical order."""
    b = grid["bounds"]
    parts = []
    for step, path in SAMPLES.items():
        s = gpd.read_file(path)
        frac = np.full(len(s), np.nan)
        urban = (s["class"] == 1).to_numpy()
        if urban.any():
            frac[urban] = ghsl_fraction(s.loc[urban, "x"].to_numpy(), s.loc[urban, "y"].to_numpy(), aoi)
        strip = in_band(s["x"], s["y"]).to_numpy()
        low = urban & (frac < LOW_FRACTION_MAX)
        keep = strip | low
        parts.append(pd.DataFrame({
            "source": [f"{step}_{st}" for st in s["stratum"][keep]], "id": s["sample_id"][keep].astype(int),
            "x": s["x"][keep], "y": s["y"][keep], "previous": np.where(s["class"][keep] == 1, "U", "N"),
            "zone": s["zone"][keep],
            "selection": np.select([strip[keep] & low[keep], strip[keep]], ["east_strip+low_ghsl", "east_strip"],
                                   "low_ghsl"),
            "ghsl_fraction": np.round(frac[keep], 4)}))
    g = pd.DataFrame(list(csv.DictReader(open(GREY_CSV, encoding="utf-8-sig"))))
    g["x"], g["y"] = g["x"].astype(float), g["y"].astype(float)
    g = g[in_band(g["x"], g["y"]) & g["label"].isin(["N", "X"])]
    parts.append(pd.DataFrame({"source": "grey_plain", "id": g["id"].astype(int), "x": g["x"], "y": g["y"],
                               "previous": g["label"], "zone": "City", "selection": "east_strip",
                               "ghsl_fraction": np.nan}))
    rs = pd.concat(parts, ignore_index=True).sort_values(["source", "id"], ignore_index=True)
    rs["col"] = ((rs["x"] - b["xmin"]) / PIXEL - 0.5).round().astype(int)
    rs["row"] = ((b["ymax"] - rs["y"]) / PIXEL - 0.5).round().astype(int)
    rs = rs.iloc[np.random.default_rng(SEED).permutation(len(rs))].reset_index(drop=True)
    rs.insert(0, "code", [f"{CODE_PREFIX}{k + 1:03d}" if len(rs) > 99 else f"{CODE_PREFIX}{k + 1:02d}"
                          for k in range(len(rs))])
    return rs


def plain_mask(F, aoi_mask, grid):
    """Step 10 plain: flat (slope <= T_s) region connected to the City-zone urban seeds, in the window."""
    t_s = next(float(r["value"]) for r in csv.DictReader(open(THRESH_CSV, encoding="utf-8"))
               if r["parameter"] == "T_s")
    cand = gpd.read_file(CAND_GPKG)
    seeds = cand[(cand["stratum"] == "urban") & (cand.geometry.y >= CITY_ZONE[0]) & (cand.geometry.y < CITY_ZONE[1])]
    lab, _ = label((F["Slope"] <= t_s) & aoi_mask, structure=np.ones((3, 3), bool))
    plain = np.isin(lab, sorted(set(lab[seeds["row"], seeds["col"]].tolist()) - {0}))
    b = grid["bounds"]
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    return (px >= WINDOW[0]) & (px <= WINDOW[1]) & (py >= WINDOW[2]) & (py <= WINDOW[3]) & plain & aoi_mask


def rgb(F, bands, lohi, aoi_mask):
    out = [np.clip((F[bnd] - lo) / (hi - lo), 0, 1) for bnd, (lo, hi) in zip(bands, lohi)]
    img = np.dstack(out)
    img[~aoi_mask] = 1.0
    return img


def main():
    parser = argparse.ArgumentParser(description="Step 12: blind review sheet (2003).")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs (never once the labels are filled)")
    args = parser.parse_args()
    grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    aoi = gpd.read_file(AOI_GPKG).geometry.iloc[0]
    with rasterio.open(FEAT_TIF) as src:
        feat, names, nodata = src.read(), list(src.descriptions), src.nodata
    aoi_mask = feat[0] != nodata
    F = {n: feat[i].astype("float64") for i, n in enumerate(names)}
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        step3.stop(f"Earth Engine initialization failed: {exc}")

    # ------------------------------------------------------------------ 1. review set
    print("[1/3] Review set (geographic rule + GHSL fraction; no label or model output used)")
    rs = review_set(grid, aoi)
    if not aoi_mask[rs["row"], rs["col"]].all():
        step3.stop("A review point lies outside the AOI.")
    strip = rs["selection"].str.startswith("east_strip")
    low = rs["selection"].str.endswith("low_ghsl")
    print(f"  (1) east strip x {BAND[0] / 1e3:.1f}-{BAND[1] / 1e3:.1f} km, y {BAND[2] / 1e3:.1f}-{BAND[3] / 1e3:.1f} km: "
          f"{int(strip.sum())} points")
    for (src_name, prev), n in rs[strip].groupby(["source", "previous"]).size().items():
        print(f"      {src_name:<22} previous {prev}: {n}")
    print(f"  (2) Step 5 urban samples from GHSL cells with persistent fraction < {LOW_FRACTION_MAX}: "
          f"{int(low.sum())} (" + ", ".join(f"{z} {int((low & (rs['zone'] == z)).sum())}"
                                           for z in ("South", "City", "North-resorts")) + ")")
    print(f"      already in (1): {int((strip & low).sum())} | added: {int((low & ~strip).sum())}")
    print(f"  union: {len(rs)} points to label | outside the east strip (all low-fraction urban samples): "
          f"{int((~strip).sum())}")
    sub = {int(r["id"]) for r in csv.DictReader(open(SUBSET_CSV, encoding="utf-8"))}
    n_overlap = int(((rs["source"] == "grey_plain") & rs["id"].isin(sub)).sum())
    print(f"  intra-rater subset points in the review set: {n_overlap} of {len(sub)} (IDs not printed)")

    # ------------------------------------------------------------------ 2. blank labels and key
    print("\n[2/3] Blank labelling sheet and key (mapping not printed)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_bytes_guarded(LABELS_PATH, csv_bytes(["code", "label", "basis"], [[c, "", ""] for c in rs["code"]]),
                        args.overwrite)
    key_cols = ["code", "source", "id", "x", "y", "previous", "selection", "ghsl_fraction"]
    write_bytes_guarded(KEY_PATH, csv_bytes(key_cols, [["" if isinstance(v, float) and np.isnan(v) else v for v in r]
                                                       for r in rs[key_cols].itertuples(index=False)]),
                        args.overwrite)

    # ------------------------------------------------------------------ 3. chips PDF
    print("\n[3/3] Blind chips with locator")
    ref = plain_mask(F, aoi_mask, grid)
    plain_range = {k: (F[k][ref].min(), F[k][ref].max()) for k in ("SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B7")}
    ref[rs["row"], rs["col"]] = True
    stretch = {k: (F[k][ref].min(), F[k][ref].max()) for k in plain_range}
    print("  display stretch (plain only -> plain + all targets): " + " | ".join(
        f"{k} {plain_range[k][0]:.3f}-{plain_range[k][1]:.3f} -> {stretch[k][0]:.3f}-{stretch[k][1]:.3f}"
        for k in stretch))
    half = CHIP_PX // 2
    # Padded with white (= no data, as outside the AOI) so that chips near the grid edge keep their size.
    tc, fc = (np.pad(rgb(F, bands, [stretch[k] for k in bands], aoi_mask), ((half, half), (half, half), (0, 0)),
                     constant_values=1.0)
              for bands in (("SR_B3", "SR_B2", "SR_B1"), ("SR_B7", "SR_B4", "SR_B2")))
    loc = rgb(F, ("SR_B3", "SR_B2", "SR_B1"), [tuple(np.percentile(F[k][aoi_mask], (2, 98)))
                                              for k in ("SR_B3", "SR_B2", "SR_B1")], aoi_mask)
    full_extent = (b["xmin"], b["xmax"], b["ymin"], b["ymax"])
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    page_w, page_h, size, left, gap, top, row_h = 8.27, 11.69, 2.1, 0.45, 0.28, 1.15, 2.6
    lim = half * PIXEL + PIXEL / 2
    tick = [((0, 0), (lim - 2 * PIXEL, lim)), ((0, 0), (-lim, -lim + 2 * PIXEL)),
            ((lim - 2 * PIXEL, lim), (0, 0)), ((-lim, -lim + 2 * PIXEL), (0, 0))]
    buf = io.BytesIO()
    n_pages = 0
    with PdfPages(buf, metadata={"CreationDate": None, "Creator": None}) as pdf:
        for start in range(0, len(rs), ROWS_PER_PAGE):
            page = rs.iloc[start:start + ROWS_PER_PAGE]
            first, last = page["code"].iloc[0], page["code"].iloc[-1]
            fig = plt.figure(figsize=(page_w, page_h), facecolor=SURFACE)
            fig.text(left / page_w, 1 - 0.32 / page_h,
                     f"Blind review 2003 - {'code ' + first if first == last else f'codes {first}-{last}'}. "
                     "Label U / N / X (U = built-up + paved > 50% of the 30 m pixel; X = unsure).",
                     fontsize=9, color=INK, va="center")
            fig.text(left / page_w, 1 - 0.52 / page_h,
                     "Chips 630 x 630 m, framed = the pixel to label. Locator 3.8 x 3.8 km centred on the point: "
                     "circle = point, square = chip footprint. 2003 Landsat composite only.",
                     fontsize=8, color=INK2, va="center")
            for k, (_, p) in enumerate(page.iterrows()):
                bottom = page_h - top - k * row_h - size
                fig.text(left / page_w, (bottom + size + 0.3) / page_h,
                         f"{p['code']}      label:  U  /  N  /  X", fontsize=10, color=INK, fontweight="bold",
                         va="center")
                win = (slice(p["row"], p["row"] + CHIP_PX), slice(p["col"], p["col"] + CHIP_PX))   # padded arrays
                for j, (img, name) in enumerate(((tc, "true colour B3-B2-B1"), (fc, "false colour B7-B4-B2"))):
                    ax = fig.add_axes(((left + j * (size + gap)) / page_w, bottom / page_h, size / page_w, size / page_h))
                    ax.imshow(img[win], extent=(-lim, lim, -lim, lim), interpolation="nearest")
                    for lw, col in ((2.2, "white"), (1.0, INK)):
                        ax.add_patch(Rectangle((-PIXEL / 2 - 5, -PIXEL / 2 - 5), PIXEL + 10, PIXEL + 10,
                                               fill=False, edgecolor=col, lw=lw))
                    for a, c in tick:
                        ax.plot(a, c, color="white", lw=2.2, solid_capstyle="butt")
                        ax.plot(a, c, color=INK, lw=1.0, solid_capstyle="butt")
                    ax.plot([-300, -200], [-290, -290], color="white", lw=3, solid_capstyle="butt")
                    ax.plot([-300, -200], [-290, -290], color=INK, lw=1.2, solid_capstyle="butt")
                    ax.text(-250, -272, "100 m", ha="center", fontsize=6.5, color=INK, path_effects=halo)
                    ax.set_xlim(-lim, lim)
                    ax.set_ylim(-lim, lim)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.set_title(name, loc="left", fontsize=7.5, color=INK2, pad=3)
                lx0, ly0 = p["x"] - LOCATOR_M / 2, p["y"] - LOCATOR_M / 2
                ax = fig.add_axes(((left + 2 * (size + gap)) / page_w, bottom / page_h, size / page_w, size / page_h))
                ax.set_facecolor("white")
                ax.imshow(loc, extent=full_extent, interpolation="nearest")
                for lw, col in ((2.4, "white"), (1.0, INK)):
                    ax.add_patch(Rectangle((p["x"] - lim, p["y"] - lim), 2 * lim, 2 * lim, fill=False,
                                           edgecolor=col, lw=lw))
                    ax.add_patch(Circle((p["x"], p["y"]), 70, fill=False, edgecolor=col, lw=lw))
                ax.plot([lx0 + 150, lx0 + 1150], [ly0 + 180, ly0 + 180], color="white", lw=3, solid_capstyle="butt")
                ax.plot([lx0 + 150, lx0 + 1150], [ly0 + 180, ly0 + 180], color=INK, lw=1.2, solid_capstyle="butt")
                ax.text(lx0 + 650, ly0 + 260, "1 km", ha="center", fontsize=6.5, color=INK, path_effects=halo)
                ax.set_xlim(lx0, lx0 + LOCATOR_M)
                ax.set_ylim(ly0, ly0 + LOCATOR_M)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title("locator 3.8 x 3.8 km, true colour (north up)", loc="left", fontsize=7.5,
                             color=INK2, pad=3)
            pdf.savefig(fig, facecolor=SURFACE, dpi=150)
            plt.close(fig)
            n_pages += 1
    write_bytes_guarded(PDF_PATH, buf.getvalue(), args.overwrite)
    print(f"  {len(rs)} codes on {n_pages} pages")
    print("\nSTEP 12 SHEET READY - waiting for the author's blind labels (U / N / X).")


if __name__ == "__main__":
    main()
