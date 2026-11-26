"""
Step R1 (reclassification) - Image inventory 2003 / 2014 / 2025 and the 2003 source decision.

Safaga Urban Growth Modeling (MSc thesis). Protocol: Revision_Reclassification/00_protocol.md, section 2
(committed 2761e74 before this script was run). Inventory only: no composite export, no samples, no classification.

Candidates (same-year images only):
  L5_2003    LANDSAT/LT05/C02/T1_L2                          2003-06-01 to 2003-11-01  (2003 base)
  L7_2003    LANDSAT/LE07/C02/T1_L2                          2003-01-01 to 2003-05-31  (fallback, SLC-on; information
                                                                                          unless L5 fails)
  L8_2014    LANDSAT/LC08/C02/T1_L2                          2014-06-01 to 2014-11-01
  L89_2025   LANDSAT/LC08/C02/T1_L2 + LANDSAT/LC09/C02/T1_L2 2025-06-01 to 2025-11-01
QA mask (Steps 3 / 18): data in all six reflective bands, QA_PIXEL bits 1, 3, 4 not set, QA_RADSAT == 0. One
observation per acquisition date: same-date scenes mosaicked, larger AOI coverage on top (ties: lower row).

Criteria (protocol section 2):
  C1  >= 5 acquisition dates with >= 90% of the AOI clear
  C2  every AOI pixel has >= 3 clear observations
  C3  automatic part: every acquisition date covers 100% of the AOI with data (no scan-line gaps) and every AOI
      pixel has >= 1 clear observation; visual part: the author checks the per-date quicklooks (no striping)
  C4  every acquisition date lies inside the season window

Outputs (Revision_Reclassification/R1_Inventory/):
  R1_scenes.csv, R1_dates.csv, R1_criteria.csv
  R1_clearobs_<candidate>.tif     clear observations per AOI pixel (uint8, 255 outside the AOI; master grid)
  R1_quicklooks_<candidate>.png   per-date true colour + the median (display only)

Run:  C:/Users/DELL/anaconda3/python.exe scripts/52_reclass_inventory.py [--overwrite]
"""

import argparse
import importlib.util
import io
import json
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c3 = load("comp2003", ROOT / "scripts" / "03_composite2003_features.py")   # helpers + the TM / ETM+ prepare()
plt = c3.plt
from matplotlib.patches import Patch  # noqa: E402

OUT = ROOT / "Revision_Reclassification" / "R1_Inventory"
TM_SR = c3.SR_BANDS                                       # TM and ETM+: SR_B1-B5, SR_B7 (no renaming)
OLI_SR = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
CANDIDATES = [
    # name, collections, start, end (exclusive), sensor, role
    ("L5_2003", ["LANDSAT/LT05/C02/T1_L2"], "2003-06-01", "2003-11-01", "TM", "2003 base"),
    ("L7_2003", ["LANDSAT/LE07/C02/T1_L2"], "2003-01-01", "2003-05-31", "ETM+", "2003 fallback (SLC-on)"),
    ("L8_2014", ["LANDSAT/LC08/C02/T1_L2"], "2014-06-01", "2014-11-01", "OLI", "2014"),
    ("L89_2025", ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"], "2025-06-01", "2025-11-01", "OLI", "2025"),
]
MIN_DATES, MIN_CLEAR_PCT, MIN_OBS = 5, 90.0, 3            # C1, C2
NODATA_F, CLEAR_NODATA = -9999.0, 255

# Display tokens (dataviz reference palette, as in Step 3): neutral inks; QA-masked pixels in mid gray; pixels
# without any data (scan-line gaps) in the critical red so that a gap cannot be mistaken for a dark surface.
SURFACE, INK, INK2, MUTED = c3.SURFACE, c3.INK, c3.INK2, c3.MUTED
MASKED_RGB, NODATA_RGB = (0x89 / 255, 0x87 / 255, 0x81 / 255), (0xe3 / 255, 0x49 / 255, 0x48 / 255)


def sr_names(sensor):
    return OLI_SR if sensor == "OLI" else TM_SR


def prepare(img, sensor):
    """Scaled SR under the TM feature names, masked to clear observations (Step 3 / Step 18 definition)."""
    qa = img.select("QA_PIXEL")
    sr = img.select(sr_names(sensor), TM_SR).multiply(c3.SR_SCALE).add(c3.SR_OFFSET)
    valid = (sr.mask().reduce(ee.Reducer.min()).gt(0)
             .And(qa.bitwiseAnd(c3.QA_FILL).eq(0))
             .And(qa.bitwiseAnd(c3.QA_MASK).eq(0))
             .And(img.select("QA_RADSAT").eq(0)))
    return sr.updateMask(valid)


def data_layer(img, sensor):
    """1 where the scene has data in all six reflective bands (QA fill bit not set), 0 elsewhere."""
    return (img.select(sr_names(sensor)).mask().reduce(ee.Reducer.min()).gt(0)
            .And(img.select("QA_PIXEL").bitwiseAnd(c3.QA_FILL).eq(0))
            .rename("data").unmask(0, False))


# ----------------------------------------------------------------------------- scenes
def scene_table(cand, aoi_ee, region_ee, grid, n_aoi):
    name, collections, start, end, sensor, _ = cand
    rows = []
    for coll in collections:
        col = ee.ImageCollection(coll).filterBounds(aoi_ee).filterDate(start, end)

        def per_scene(img):
            clear = prepare(img, sensor).select("SR_B1").mask().gt(0).unmask(0, False).rename("clear")
            sums = c3.reduce_aoi(ee.Image.cat([data_layer(img, sensor), clear]), ee.Reducer.sum(), region_ee, grid)
            return ee.Feature(None, sums).set({
                "asset": img.get("system:id"), "date": img.get("DATE_ACQUIRED"), "path": img.get("WRS_PATH"),
                "row": img.get("WRS_ROW"), "cloud_cover": img.get("CLOUD_COVER"),
                "cloud_cover_land": img.get("CLOUD_COVER_LAND"), "sun_elevation": img.get("SUN_ELEVATION")})

        rows += [f["properties"] for f in ee.FeatureCollection(col.map(per_scene)).getInfo()["features"]]
    if not rows:
        c3.stop(f"{name}: no scenes found.")
    for r in rows:
        r["candidate"], r["scene_id"] = name, r["asset"].split("/")[-1]
        r["aoi_covered_pct"], r["aoi_clear_pct"] = 100 * r["data"] / n_aoi, 100 * r["clear"] / n_aoi
    return sorted(rows, key=lambda r: (r["date"], r["row"]))


# ----------------------------------------------------------------------------- per-date mosaics
def date_arrays(cand, scenes, grid):
    """Per acquisition date: data (any scene), clear, and the clear true-colour SR (B3, B2, B1) on the master grid."""
    sensor = cand[4]
    groups = {}
    for s in scenes:
        groups.setdefault(s["date"], []).append(s)
    out = []
    for date in sorted(groups):
        ranked = sorted(groups[date], key=lambda s: (-s["data"], s["row"]))      # priority 1 = top
        imgs = [ee.Image(s["asset"]) for s in reversed(ranked)]                     # mosaic(): last on top
        sr = ee.ImageCollection([prepare(i, sensor) for i in imgs]).mosaic()
        data = ee.ImageCollection([data_layer(i, sensor) for i in imgs]).max()
        stack = ee.Image.cat([sr.select(["SR_B3", "SR_B2", "SR_B1"]).toFloat().unmask(NODATA_F, False),
                              data.toFloat().rename("data"),
                              sr.select("SR_B1").mask().gt(0).unmask(0, False).toFloat().rename("clear")])
        arr = c3.fetch_on_grid(stack, grid)
        out.append({"date": date, "scenes": [s["scene_id"] for s in ranked],
                    "rgb": arr[:3], "data": arr[3] > 0, "clear": arr[4] > 0})
        print(f"    {date}: {' > '.join(s['scene_id'] for s in ranked)}")
    return out


# ----------------------------------------------------------------------------- quicklooks
def quicklook_png(cand, dates, aoi_mask, grid, aoi):
    name, _, start, end, sensor, role = cand
    clear_vals = np.concatenate([np.where(d["clear"] & aoi_mask, 1, 0)[None] for d in dates]).astype(bool)
    rgb_all = np.stack([d["rgb"] for d in dates])                                   # date, band, row, col
    valid = np.broadcast_to(clear_vals[:, None], rgb_all.shape)
    lo_hi = [np.percentile(rgb_all[:, b][valid[:, b]], (2, 98)) for b in range(3)]  # pooled over this candidate
    med = np.where(valid, rgb_all, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(med, axis=0)

    def to_rgb(bands, clear, data):
        img = np.dstack([np.clip((bands[b] - lo) / (hi - lo), 0, 1) for b, (lo, hi) in enumerate(lo_hi)])
        img[~clear & data] = MASKED_RGB
        img[~data] = NODATA_RGB
        img[~aoi_mask] = 1.0                                                      # outside the AOI: surface
        return img

    panels = [(f"{d['date']}\nclear {100 * (d['clear'] & aoi_mask).sum() / aoi_mask.sum():.1f}%",
               to_rgb(d["rgb"], d["clear"], d["data"])) for d in dates]
    any_clear = clear_vals.any(axis=0)
    panels.append(("median\n(display)", to_rgb(np.nan_to_num(med), any_clear, np.ones_like(any_clear))))
    ncol = min(len(panels), 10)
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.45 * ncol, 3.55 * nrow + 0.9), dpi=150, facecolor=SURFACE,
                             squeeze=False)
    b = grid["bounds"]
    extent = (b["xmin"], b["xmax"], b["ymin"], b["ymax"])
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (title, img) in zip(axes.flat, panels):
        ax.imshow(img, extent=extent, interpolation="nearest")
        for poly in getattr(aoi, "geoms", [aoi]):
            x, y = poly.exterior.xy
            ax.plot(x, y, color=INK2, lw=0.4)
        ax.set_title(title, fontsize=6.5, color=INK, pad=3)
    stretch = " | ".join(f"{c}: {lo:.3f}-{hi:.3f}" for c, (lo, hi) in zip(("R=B3", "G=B2", "B=B1"), lo_hi))
    fig.suptitle(f"{name} ({role}) - {sensor}, {start} to {end} (excl.): true colour per acquisition date",
                 x=0.01, ha="left", fontsize=8.5, color=INK, fontweight="bold")
    fig.text(0.01, 0.005, f"Linear 2-98% stretch pooled over the clear AOI pixels of all dates ({stretch}; "
             "TM band names). Display only.", fontsize=6, color=INK2)
    fig.legend(handles=[Patch(facecolor=MASKED_RGB, label="QA-masked (cloud / shadow / saturated)"),
                        Patch(facecolor=NODATA_RGB, label="no data (scan-line gap / outside scene)")],
               loc="upper right", fontsize=6, frameon=False, labelcolor=INK2, ncol=2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Step R1: image inventory and 2003 source decision.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    aoi_gdf = gpd.read_file(c3.AOI_GPKG)
    if grid["crs"] != "EPSG:32636" or aoi_gdf.crs is None or aoi_gdf.crs.to_epsg() != 32636:
        c3.stop("Grid or AOI is not in EPSG:32636.")
    aoi = aoi_gdf.geometry.iloc[0]
    try:
        ee.Initialize(project=c3.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        c3.stop(f"Earth Engine initialization failed: {exc}")
    aoi_ee = ee.Geometry(json.loads(json.dumps(mapping(aoi))), grid["crs"], False)
    aoi_mask, region_ee = c3.aoi_pixels(aoi, grid)
    n_aoi = int(aoi_mask.sum())

    scene_rows, date_rows, crit_rows = [], [], []
    for cand in CANDIDATES:
        name, _, start, end, sensor, role = cand
        print(f"\n=== {name} ({role}): {' + '.join(cand[1])}, {start} to {end} (exclusive)")
        scenes = scene_table(cand, aoi_ee, region_ee, grid, n_aoi)
        print(f"  {len(scenes)} scenes")
        for s in scenes:
            scene_rows.append([name, s["scene_id"], s["date"], s["path"], s["row"], round(s["cloud_cover"], 2),
                               round(s["cloud_cover_land"], 2), round(s["sun_elevation"], 2),
                               round(s["aoi_covered_pct"], 2), round(s["aoi_clear_pct"], 2)])
        print("  per-date mosaics (top first):")
        dates = date_arrays(cand, scenes, grid)

        clear_obs = np.sum([d["clear"] for d in dates], axis=0)
        obs = clear_obs[aoi_mask]
        n_good = 0
        for d in dates:
            cov = 100 * (d["data"] & aoi_mask).sum() / n_aoi
            clr = 100 * (d["clear"] & aoi_mask).sum() / n_aoi
            n_good += clr >= MIN_CLEAR_PCT
            date_rows.append([name, d["date"], "+".join(d["scenes"]), round(cov, 2), round(clr, 2)])
        full_cover = all((d["data"] | ~aoi_mask).all() for d in dates)
        in_window = all(start <= d["date"] < end for d in dates)
        c1, c2 = n_good >= MIN_DATES, int(obs.min()) >= MIN_OBS
        c3_auto = full_cover and int(obs.min()) >= 1
        crit_rows.append([name, role, len(scenes), len(dates), dates[0]["date"], dates[-1]["date"],
                          n_good, "PASS" if c1 else "FAIL", int(obs.min()), round(float(obs.mean()), 2),
                          int(obs.max()), "PASS" if c2 else "FAIL",
                          "PASS" if c3_auto else "FAIL", "pending (author)", "PASS" if in_window else "FAIL"])
        print(f"  C1 dates >= {MIN_CLEAR_PCT:.0f}% clear: {n_good} ({'PASS' if c1 else 'FAIL'}) | "
              f"C2 clear obs min {obs.min()} mean {obs.mean():.2f} max {obs.max()} ({'PASS' if c2 else 'FAIL'}) | "
              f"C3 auto full cover every date + >= 1 obs: {'PASS' if c3_auto else 'FAIL'} | "
              f"C4 window: {'PASS' if in_window else 'FAIL'}")

        arr = np.where(aoi_mask, clear_obs, CLEAR_NODATA).astype("uint8")[None]
        path = OUT / f"R1_clearobs_{name}.tif"
        tags = {"SOURCE": f"{' + '.join(cand[1])}, {start} to {end} (exclusive)",
                "METHOD": "clear observations per acquisition date (QA_PIXEL bits 1, 3, 4; QA_RADSAT == 0)",
                "SCRIPT": "scripts/52_reclass_inventory.py"}
        c3.write_raster_guarded(path, arr, ["clear_obs"], "uint8", CLEAR_NODATA, grid, tags, args.overwrite)
        c3.check_export(path, ["clear_obs"], "uint8", CLEAR_NODATA, grid, aoi_mask)
        c3.write_bytes_guarded(OUT / f"R1_quicklooks_{name}.png",
                               quicklook_png(cand, dates, aoi_mask, grid, aoi), args.overwrite)

    print("\nSaving tables")
    c3.write_bytes_guarded(OUT / "R1_scenes.csv", c3.csv_bytes(
        ["candidate", "scene_id", "date", "wrs_path", "wrs_row", "cloud_cover", "cloud_cover_land", "sun_elevation",
         "aoi_covered_pct", "aoi_clear_pct"], scene_rows), args.overwrite)
    c3.write_bytes_guarded(OUT / "R1_dates.csv", c3.csv_bytes(
        ["candidate", "date", "scenes_top_first", "aoi_covered_pct", "aoi_clear_pct"], date_rows), args.overwrite)
    c3.write_bytes_guarded(OUT / "R1_criteria.csv", c3.csv_bytes(
        ["candidate", "role", "n_scenes", "n_dates", "first_date", "last_date", "dates_ge90_clear", "C1",
         "clear_obs_min", "clear_obs_mean", "clear_obs_max", "C2", "C3_automatic", "C3_visual", "C4"], crit_rows),
        args.overwrite)

    l5 = next(r for r in crit_rows if r[0] == "L5_2003")
    auto_ok = all(v == "PASS" for v in (l5[7], l5[11], l5[12], l5[14]))
    print(f"\n2003 source (protocol section 2): Landsat 5 automatic criteria "
          f"{'ALL PASS' if auto_ok else 'NOT ALL PASS'}; C3 visual check by the author pending.")
    print("STEP R1 COMPLETE (inventory only).")


if __name__ == "__main__":
    main()
