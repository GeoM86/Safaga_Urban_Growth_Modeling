"""
Step 21 - Blind review sheet for 2014 (one review iteration; same protocol as Step 12).

Safaga Urban Growth Modeling (MSc thesis).

Review set (rules fixed before any 2014 label; no label of 2014 and no model output used), union of:
  (1) the same 57 grey-plain points as in 2003 (systematic grid; labelled for 2014 from 2014 chips only);
  (2) east strip: every 2014 training point of any source and class with its pixel centre in
      x 592.2-593.3 km, y 2956.0-2959.4 km (as in 2003);
  (3) every 2014 urban sample from a GHSL cell (the 100 m cell holding the pixel centre) with persistent
      built fraction min(f2010, f2015) < 0.3;
  (4) every 2014 urban sample inside the northern road grids: x 591.3-593.2 km, y 2963.0-2968.0 km.
Blinding: shuffled order (seed 42), codes D001...; no coordinates, source, previous label, other points or
  model output on the sheet; the key is a separate file not opened before labelling.
Sheet: 630 x 630 m chips of the 2014 composite (true colour, false colour B7-B4-B2; min-max stretch over
  the 2014 grey-plain pixels and all target pixels), and a 3.8 x 3.8 km locator centred on each point
  (2014 true colour). Labels U / N / X with the 30 m majority rule; planned road grids / subdivided
  plots without buildings are N (CLAUDE.md).
Application (CLAUDE.md, as in 2003): grey-plain points take the blind label; Step 20 samples are kept if
  the review confirms their class and removed otherwise (opposite label or X), never converted.

Outputs:
  2014/labelling/review_2014_chips.pdf
  2014/labelling/review_2014_labels.csv    code, label, basis (blank; filled by the author)
  2014/labelling/review_2014_KEY.csv       code -> source, id, x, y, previous, selection, GHSL fraction

Run:  C:/Users/DELL/anaconda3/python.exe scripts/21_review_sheet_2014.py [--overwrite]
"""

import argparse
import csv
import importlib.util
import io
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402  (backend must be set first)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s12 = load("review2003", ROOT / "scripts" / "12_east_strip_review_2003.py")
YEAR = "2014"
FEAT_TIF = ROOT / YEAR / "Safaga_feat2014.tif"
s12.CAND_GPKG = ROOT / YEAR / "candidates_2014.gpkg"          # 2014 plain (City seeds, T_s 2014)
s12.THRESH_CSV = ROOT / "Tables" / "19_seed_thresholds_2014.csv"
SAMPLES = {"step20": ROOT / YEAR / "samples_2014.gpkg", "step20gravel": ROOT / YEAR / "samples_2014_gravel.gpkg"}
GREY_POINTS = ROOT / "2003" / "labelling" / "grey_plain_labels_2003.csv"     # coordinates only
OUT_DIR = ROOT / YEAR / "labelling"
PDF_PATH = OUT_DIR / "review_2014_chips.pdf"
LABELS_PATH = OUT_DIR / "review_2014_labels.csv"
KEY_PATH = OUT_DIR / "review_2014_KEY.csv"
BAND = (592200.0, 593300.0, 2956000.0, 2959400.0)
GRIDS = (591300.0, 593200.0, 2963000.0, 2968000.0)
LOW_FRACTION_MAX = 0.3
LOCATOR_M = 3800.0
PIXEL, CHIP_PX, SEED, ROWS_PER_PAGE = 30, 21, 42, 4
SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"


def inside(x, y, box):
    return (x >= box[0]) & (x <= box[1]) & (y >= box[2]) & (y <= box[3])


def review_set(grid):
    b = grid["bounds"]
    cand = gpd.read_file(s12.CAND_GPKG)
    frac = {(int(r), int(c)): min(a, d) for r, c, a, d in
            zip(cand["row"], cand["col"], cand["ghsl_f2010"], cand["ghsl_f2015"]) if np.isfinite(a)}
    parts = []
    for src_name, path in SAMPLES.items():
        s = gpd.read_file(path)
        urban = (s["class"] == 1).to_numpy()
        f = np.array([frac.get((int(r), int(c)), np.nan) for r, c in zip(s["row"], s["col"])])
        sel_strip = inside(s["x"], s["y"], BAND).to_numpy()
        sel_low = urban & (f < LOW_FRACTION_MAX)
        sel_grid = urban & inside(s["x"], s["y"], GRIDS).to_numpy()
        keep = sel_strip | sel_low | sel_grid
        why = ["+".join(n for n, flag in (("east_strip", a), ("low_ghsl", lo), ("north_grids", gr)) if flag)
               for a, lo, gr in zip(sel_strip[keep], sel_low[keep], sel_grid[keep])]
        parts.append(pd.DataFrame({"source": [f"{src_name}_{st}" for st in s["stratum"][keep]],
                                   "id": s["sample_id"][keep].astype(int), "x": s["x"][keep], "y": s["y"][keep],
                                   "previous": np.where(s["class"][keep] == 1, "U", "N"), "selection": why,
                                   "ghsl_fraction": np.round(f[keep], 4)}))
    g = pd.DataFrame(list(csv.DictReader(open(GREY_POINTS, encoding="utf-8-sig"))))
    parts.append(pd.DataFrame({"source": "grey_plain", "id": g["id"].astype(int), "x": g["x"].astype(float),
                               "y": g["y"].astype(float), "previous": "", "selection": "grey_plain",
                               "ghsl_fraction": np.nan}))
    rs = pd.concat(parts, ignore_index=True).sort_values(["source", "id"], ignore_index=True)
    rs["col"] = ((rs["x"] - b["xmin"]) / PIXEL - 0.5).round().astype(int)
    rs["row"] = ((b["ymax"] - rs["y"]) / PIXEL - 0.5).round().astype(int)
    rs = rs.iloc[np.random.default_rng(SEED).permutation(len(rs))].reset_index(drop=True)
    rs.insert(0, "code", [f"D{k + 1:03d}" for k in range(len(rs))])
    return rs


def main():
    parser = argparse.ArgumentParser(description="Step 21: blind review sheet for 2014.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs (never once the labels are filled)")
    args = parser.parse_args()
    grid = json.loads(s12.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    with rasterio.open(FEAT_TIF) as src:
        feat, names, nodata = src.read(), list(src.descriptions), src.nodata
    aoi_mask = feat[0] != nodata
    F = {n: feat[i].astype("float64") for i, n in enumerate(names)}

    print("[1/3] Review set (geographic and GHSL rules; no 2014 label, no model output)")
    rs = review_set(grid)
    if not aoi_mask[rs["row"], rs["col"]].all():
        s12.step3.stop("A review point lies outside the AOI.")
    print(f"  {len(rs)} points to label:")
    for (src_name, prev), n in rs.groupby(["source", "previous"]).size().items():
        print(f"    {src_name:<32} previous {prev or '-'}: {n}")
    for key in ("grey_plain", "east_strip", "low_ghsl", "north_grids"):
        print(f"    selected by {key:<12}: {int(rs['selection'].str.contains(key).sum())}")

    print("\n[2/3] Blank labelling sheet and key (mapping not printed)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s12.write_bytes_guarded(LABELS_PATH, s12.csv_bytes(["code", "label", "basis"], [[c, "", ""] for c in rs["code"]]),
                            args.overwrite)
    key_cols = ["code", "source", "id", "x", "y", "previous", "selection", "ghsl_fraction"]
    s12.write_bytes_guarded(KEY_PATH, s12.csv_bytes(key_cols, [["" if isinstance(v, float) and np.isnan(v) else v
                                                                for v in r] for r in rs[key_cols].itertuples(index=False)]),
                            args.overwrite)

    print("\n[3/3] Blind chips with locator (2014 composite)")
    ref = s12.plain_mask(F, aoi_mask, grid)
    ref[rs["row"], rs["col"]] = True
    stretch = {k: (F[k][ref].min(), F[k][ref].max()) for k in ("SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B7")}
    half = CHIP_PX // 2
    tc, fc = (np.pad(s12.rgb(F, bands, [stretch[k] for k in bands], aoi_mask), ((half, half), (half, half), (0, 0)),
                     constant_values=1.0) for bands in (("SR_B3", "SR_B2", "SR_B1"), ("SR_B7", "SR_B4", "SR_B2")))
    loc = s12.rgb(F, ("SR_B3", "SR_B2", "SR_B1"), [tuple(np.percentile(F[k][aoi_mask], (2, 98)))
                                                  for k in ("SR_B3", "SR_B2", "SR_B1")], aoi_mask)
    full_extent = (b["xmin"], b["xmax"], b["ymin"], b["ymax"])
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    page_w, page_h, size, left, gap, top, row_h = 8.27, 11.69, 2.1, 0.45, 0.28, 1.15, 2.6
    lim = half * PIXEL + PIXEL / 2
    tick = [((0, 0), (lim - 2 * PIXEL, lim)), ((0, 0), (-lim, -lim + 2 * PIXEL)),
            ((lim - 2 * PIXEL, lim), (0, 0)), ((-lim, -lim + 2 * PIXEL), (0, 0))]
    buf, n_pages = io.BytesIO(), 0
    with PdfPages(buf, metadata={"CreationDate": None, "Creator": None}) as pdf:
        for start in range(0, len(rs), ROWS_PER_PAGE):
            page = rs.iloc[start:start + ROWS_PER_PAGE]
            first, last = page["code"].iloc[0], page["code"].iloc[-1]
            fig = plt.figure(figsize=(page_w, page_h), facecolor=SURFACE)
            fig.text(left / page_w, 1 - 0.32 / page_h,
                     f"Blind review {YEAR} - {'code ' + first if first == last else f'codes {first}-{last}'}. "
                     "Label U / N / X (U = built-up + paved > 50% of the 30 m pixel; X = unsure).",
                     fontsize=9, color=INK, va="center")
            fig.text(left / page_w, 1 - 0.52 / page_h,
                     "2014 Landsat composite only. Road grids / subdivided plots without buildings = N. Locator "
                     "3.8 x 3.8 km centred on the point: circle = point, square = chip.", fontsize=8, color=INK2,
                     va="center")
            for k, (_, p) in enumerate(page.iterrows()):
                bottom = page_h - top - k * row_h - size
                fig.text(left / page_w, (bottom + size + 0.3) / page_h, f"{p['code']}      label:  U  /  N  /  X",
                         fontsize=10, color=INK, fontweight="bold", va="center")
                win = (slice(p["row"], p["row"] + CHIP_PX), slice(p["col"], p["col"] + CHIP_PX))   # padded arrays
                for j, (img, name) in enumerate(((tc, "true colour B3-B2-B1"), (fc, "false colour B7-B4-B2"))):
                    ax = fig.add_axes(((left + j * (size + gap)) / page_w, bottom / page_h, size / page_w, size / page_h))
                    ax.imshow(img[win], extent=(-lim, lim, -lim, lim), interpolation="nearest")
                    for lw, col in ((2.2, "white"), (1.0, INK)):
                        ax.add_patch(Rectangle((-PIXEL / 2 - 5, -PIXEL / 2 - 5), PIXEL + 10, PIXEL + 10, fill=False,
                                               edgecolor=col, lw=lw))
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
                    ax.add_patch(Rectangle((p["x"] - lim, p["y"] - lim), 2 * lim, 2 * lim, fill=False, edgecolor=col, lw=lw))
                    ax.add_patch(Circle((p["x"], p["y"]), 70, fill=False, edgecolor=col, lw=lw))
                ax.plot([lx0 + 150, lx0 + 1150], [ly0 + 180, ly0 + 180], color="white", lw=3, solid_capstyle="butt")
                ax.plot([lx0 + 150, lx0 + 1150], [ly0 + 180, ly0 + 180], color=INK, lw=1.2, solid_capstyle="butt")
                ax.text(lx0 + 650, ly0 + 260, "1 km", ha="center", fontsize=6.5, color=INK, path_effects=halo)
                ax.set_xlim(lx0, lx0 + LOCATOR_M)
                ax.set_ylim(ly0, ly0 + LOCATOR_M)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title("locator 3.8 x 3.8 km, true colour (north up)", loc="left", fontsize=7.5, color=INK2, pad=3)
            pdf.savefig(fig, facecolor=SURFACE, dpi=150)
            plt.close(fig)
            n_pages += 1
    s12.write_bytes_guarded(PDF_PATH, buf.getvalue(), args.overwrite)
    print(f"  {len(rs)} codes on {n_pages} pages")
    print("\nSTEP 21 SHEET READY - waiting for the author's blind labels (U / N / X).")


if __name__ == "__main__":
    main()
