"""
Step 10 - Grey-plain labelling chips for 2003 (expert labelling; training only). No model and no
model output is used.

Safaga Urban Growth Modeling (MSc thesis).

Protocol (CLAUDE.md, fixed and committed before any point was generated):
  - a systematic grid of about 60 candidate points (spacing >= 90 m: the multiple of 30 m whose grid
    gives the count closest to 60) inside the grey plain south-west of the city (UTM x 590.4-593.0 km,
    y 2956.0-2959.4 km; flat plain connected to the city), using only this geographic extent; points
    closer than 90 m to an existing sample (baseline or gravel plain) are dropped;
  - per point a ~600 x 600 m chip (21 x 21 pixels = 630 m) of the 2003 composite in true colour
    (B3-B2-B1) and false colour (B7-B4-B2), the pixel marked; all chips numbered in one PDF;
    display only: one common linear stretch per band between the minimum and maximum of the plain
    pixels of the extent, identical for every chip (colours comparable between points; no plain pixel,
    hence no target pixel, is clipped; about 1.3x the contrast of the AOI 2-98% quicklook stretch,
    whose 2-98% plain version would clip 6-7 of the 57 target pixels);
  - the author labels each point U (urban, built-up + paved > 50% of the pixel), N (non-urban) or
    X (unsure, discarded); the labels are used only for training, never for accuracy assessment.

Outputs:
  2003/labelling/grey_plain_chips_2003.pdf     overview map + numbered chips
  2003/labelling/grey_plain_labels_2003.csv    id, x, y, label (label blank, filled by the author)

Run:  C:/Users/DELL/anaconda3/python.exe scripts/10_grey_plain_chips_2003.py [--overwrite]
"""

import argparse
import csv
import importlib.util
import io
import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from scipy.ndimage import label

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402  (backend must be set first)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "Model" / "grid_config.json"
FEAT_TIF = ROOT / "2003" / "Safaga_feat2003.tif"
SAMPLES = [ROOT / "2003" / "samples_2003.gpkg", ROOT / "2003" / "samples_2003_gravel.gpkg"]
CAND_GPKG = ROOT / "2003" / "candidates_2003.gpkg"
THRESH_CSV = ROOT / "Tables" / "04_seed_thresholds.csv"
OUT_DIR = ROOT / "2003" / "labelling"
PDF_PATH = OUT_DIR / "grey_plain_chips_2003.pdf"
CSV_PATH = OUT_DIR / "grey_plain_labels_2003.csv"

EXTENT_KM = (590.4, 593.0, 2956.0, 2959.4)     # grey plain south-west of the city (protocol)
CITY_ZONE = (2956000.0, 2962000.0)
PIXEL = 30
MIN_DIST_M = 90
TARGET_POINTS = 60
CHIP_PX = 21                                    # 21 x 21 pixels = 630 m, target pixel in the centre
POINTS_PER_PAGE = 4

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
POINT_C = "#eb6834"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step3 = load("step3", ROOT / "scripts" / "03_composite2003_features.py")
rel, csv_bytes, write_bytes_guarded = step3.rel, step3.csv_bytes, step3.write_bytes_guarded


def stretched(F, bands, ref_mask, aoi_mask):
    """RGB with one linear min-max stretch per band over ref_mask (display only; no ref pixel clipped)."""
    out = []
    for b in bands:
        lo, hi = F[b][ref_mask].min(), F[b][ref_mask].max()
        out.append(np.clip((F[b] - lo) / (hi - lo), 0, 1))
    rgb = np.dstack(out)
    rgb[~aoi_mask] = 1.0
    return rgb


def main():
    parser = argparse.ArgumentParser(description="Step 10: grey-plain labelling chips for 2003.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs (never use once labels are filled)")
    args = parser.parse_args()
    grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
    xmin, ymax = grid["bounds"]["xmin"], grid["bounds"]["ymax"]
    with rasterio.open(FEAT_TIF) as src:
        feat, names, nodata = src.read(), list(src.descriptions), src.nodata
    aoi_mask = feat[0] != nodata
    F = {n: feat[i].astype("float64") for i, n in enumerate(names)}
    t_s = next(float(r["value"]) for r in csv.DictReader(open(THRESH_CSV, encoding="utf-8"))
               if r["parameter"] == "T_s")

    # ------------------------------------------------------------------ 1. the plain (geography only)
    print("[1/3] Grey-plain extent (geography only; no model output)")
    cand = gpd.read_file(CAND_GPKG)
    seeds = cand[(cand["stratum"] == "urban") & (cand.geometry.y >= CITY_ZONE[0])
                 & (cand.geometry.y < CITY_ZONE[1])]
    lab, _ = label((F["Slope"] <= t_s) & aoi_mask, structure=np.ones((3, 3), bool))
    plain = np.isin(lab, sorted(set(lab[seeds["row"], seeds["col"]].tolist()) - {0}))
    x0, x1, y0, y1 = (v * 1000 for v in EXTENT_KM)
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = xmin + (cc + 0.5) * PIXEL, ymax - (rr + 0.5) * PIXEL
    inside = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1) & plain & aoi_mask
    r = int(math.ceil(MIN_DIST_M / PIXEL)) - 1
    blocked = np.zeros(aoi_mask.shape, bool)
    n_existing = 0
    for path in SAMPLES:
        s = gpd.read_file(path)
        n_existing += len(s)
        for sr, sc in zip(s["row"], s["col"]):
            blocked[max(sr - r, 0):sr + r + 1, max(sc - r, 0):sc + r + 1] = True
    print(f"  extent x {EXTENT_KM[0]}-{EXTENT_KM[1]} km, y {EXTENT_KM[2]}-{EXTENT_KM[3]} km: "
          f"{int(inside.sum()):,} plain pixels ({inside.sum() * 900 / 1e6:.2f} km2); "
          f"{n_existing} existing samples block their 90 m neighbourhood")

    # ------------------------------------------------------------------ 2. systematic grid
    print("\n[2/3] Systematic grid (spacing = multiple of 30 m giving the count closest to 60)")
    rows_in, cols_in = np.nonzero(inside)
    r0, c0 = rows_in.min(), cols_in.min()          # anchor: first plain pixel row/col in the extent
    options = []
    for step in range(MIN_DIST_M // PIXEL, 41):
        g = np.zeros(aoi_mask.shape, bool)
        g[r0::step, c0::step] = True
        pts = g & inside & ~blocked
        options.append((abs(int(pts.sum()) - TARGET_POINTS), -step, step, int(pts.sum())))
        if pts.sum() < TARGET_POINTS / 2:
            break
    print("  spacing (m) -> points: " + " | ".join(f"{s * PIXEL}: {n}" for _, _, s, n in options))
    _, _, step, n = min(options)
    g = np.zeros(aoi_mask.shape, bool)
    g[r0::step, c0::step] = True
    pr, pc = np.nonzero(g & inside & ~blocked)      # row-major: north -> south, west -> east
    dropped = int((g & inside & blocked).sum())
    pts = [{"id": i + 1, "row": int(a), "col": int(b), "x": xmin + (b + 0.5) * PIXEL,
            "y": ymax - (a + 0.5) * PIXEL} for i, (a, b) in enumerate(zip(pr, pc))]
    print(f"  chosen spacing {step * PIXEL} m -> {len(pts)} points "
          f"({dropped} grid points dropped: < 90 m from an existing sample)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_bytes_guarded(CSV_PATH, csv_bytes(["id", "x", "y", "label"],
                                            [[p["id"], round(p["x"], 1), round(p["y"], 1), ""] for p in pts]),
                        args.overwrite)

    # ------------------------------------------------------------------ 3. chips PDF
    print("\n[3/3] Image chips (2003 composite; true colour B3-B2-B1, false colour B7-B4-B2)")
    tc = stretched(F, ("SR_B3", "SR_B2", "SR_B1"), inside, aoi_mask)
    fc = stretched(F, ("SR_B7", "SR_B4", "SR_B2"), inside, aoi_mask)
    extent = (xmin / 1e3, (xmin + aoi_mask.shape[1] * PIXEL) / 1e3,
              (ymax - aoi_mask.shape[0] * PIXEL) / 1e3, ymax / 1e3)
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    buf = io.BytesIO()
    with PdfPages(buf, metadata={"CreationDate": None, "Creator": None}) as pdf:
        fig, ax = plt.subplots(figsize=(8.27, 11.69), facecolor=SURFACE)
        ax.imshow(tc, extent=extent, interpolation="nearest")
        ax.add_patch(Rectangle((EXTENT_KM[0], EXTENT_KM[2]), EXTENT_KM[1] - EXTENT_KM[0],
                               EXTENT_KM[3] - EXTENT_KM[2], fill=False, edgecolor=INK, lw=1,
                               path_effects=[pe.Stroke(linewidth=2.5, foreground="white"), pe.Normal()]))
        for p in pts:
            ax.plot(p["x"] / 1e3, p["y"] / 1e3, "o", ms=4, color=POINT_C, mec=INK, mew=0.5)
            ax.text(p["x"] / 1e3 + 0.03, p["y"] / 1e3 + 0.03, str(p["id"]), fontsize=6.5, color=INK,
                    path_effects=halo)
        ax.set_xlim(EXTENT_KM[0] - 0.5, EXTENT_KM[1] + 0.5)
        ax.set_ylim(EXTENT_KM[2] - 0.5, EXTENT_KM[3] + 0.5)
        ax.set_xlabel("Easting (km, UTM 36N)")
        ax.set_ylabel("Northing (km)")
        ax.set_title(f"Grey plain south-west of the city: {len(pts)} candidate points (systematic grid, "
                     f"{step * PIXEL} m)\n2003 composite, true colour (common min-max stretch over the plain, "
                     "as in the chips).\nLabel each point in grey_plain_labels_2003.csv: U = built-up + "
                     "paved > 50% of the 30 m pixel,\nN = non-urban, X = unsure (discarded). Use the 2003 "
                     "chips and local knowledge only\n(no modern imagery). The labels are used for "
                     "training only.", loc="left", fontsize=8.5, color=INK)
        fig.tight_layout()
        pdf.savefig(fig, facecolor=SURFACE)
        plt.close(fig)

        # Fixed page geometry (inches): identical on every chip page.
        page_w, page_h, size, left, gap, top, row_h = 8.27, 11.69, 2.25, 0.6, 0.35, 0.75, 2.7
        half = CHIP_PX // 2
        lim = half * PIXEL + PIXEL / 2
        tick = [((0, 0), (lim - 2 * PIXEL, lim)), ((0, 0), (-lim, -lim + 2 * PIXEL)),
                ((lim - 2 * PIXEL, lim), (0, 0)), ((-lim, -lim + 2 * PIXEL), (0, 0))]
        for start in range(0, len(pts), POINTS_PER_PAGE):
            page = pts[start:start + POINTS_PER_PAGE]
            fig = plt.figure(figsize=(page_w, page_h), facecolor=SURFACE)
            fig.text(left / page_w, 1 - 0.3 / page_h,
                     f"Grey-plain chips, IDs {page[0]['id']:02d}-{page[-1]['id']:02d}  (630 x 630 m; framed "
                     "= the 30 m pixel to label; common min-max stretch over the plain)",
                     fontsize=9, color=INK, va="center")
            for k, p in enumerate(page):
                bottom = page_h - top - k * row_h - size
                win = (slice(p["row"] - half, p["row"] + half + 1), slice(p["col"] - half, p["col"] + half + 1))
                for j, (img, name) in enumerate(((tc, "true colour B3-B2-B1"), (fc, "false colour B7-B4-B2"))):
                    ax = fig.add_axes(((left + j * (size + gap)) / page_w, bottom / page_h,
                                       size / page_w, size / page_h))
                    ax.imshow(img[win], extent=(-lim, lim, -lim, lim), interpolation="nearest")
                    # frame drawn just outside the target pixel so the pixel itself stays visible
                    for lw, col in ((2.2, "white"), (1.0, INK)):
                        ax.add_patch(Rectangle((-PIXEL / 2 - 5, -PIXEL / 2 - 5), PIXEL + 10, PIXEL + 10,
                                               fill=False, edgecolor=col, lw=lw))
                    for a, b in tick:   # edge ticks on the target row and column
                        ax.plot(a, b, color="white", lw=2.2, solid_capstyle="butt")
                        ax.plot(a, b, color=INK, lw=1.0, solid_capstyle="butt")
                    ax.plot([-300, -200], [-290, -290], color="white", lw=3, solid_capstyle="butt")
                    ax.plot([-300, -200], [-290, -290], color=INK, lw=1.2, solid_capstyle="butt")
                    ax.text(-250, -272, "100 m", ha="center", fontsize=6.5, color=INK, path_effects=halo)
                    ax.set_xlim(-lim, lim)
                    ax.set_ylim(-lim, lim)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.set_title(f"ID {p['id']:02d}  -  {name}", loc="left", fontsize=9, color=INK,
                                 fontweight="bold")
                fig.text((left + 2 * size + gap + 0.25) / page_w, (bottom + size / 2) / page_h,
                         f"ID {p['id']:02d}\nx = {p['x']:.0f}\ny = {p['y']:.0f}\n\nlabel:  U  /  N  /  X",
                         fontsize=9, color=INK2, va="center")
            pdf.savefig(fig, facecolor=SURFACE, dpi=150)
            plt.close(fig)
    write_bytes_guarded(PDF_PATH, buf.getvalue(), args.overwrite)
    print(f"  {len(pts)} points, {math.ceil(len(pts) / POINTS_PER_PAGE)} chip pages + 1 overview page")
    print("\nSTEP 10 READY - waiting for the author's labels (U / N / X).")


if __name__ == "__main__":
    main()
