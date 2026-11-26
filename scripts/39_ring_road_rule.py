"""
Step 39 - Ring-road rule (extension of the terrain rule of Step 38) and re-run of the analysis chain (Steps 24-35).

Safaga Urban Growth Modeling (MSc thesis).

  Why: the visual review of the chapter figures (author, 2026-10-19) found urban pixels of the frozen maps around the
  ring road west of the main road junction (the curved desert road and the plain inside / below it) in 2014 (scattered
  pixels and road lines) and 2025 (a compact patch of ~1.4 km2), although imagery and local knowledge show an empty
  desert plain there. In 2003 the same area holds scattered pixels and a road line.
  Rule (author, 2026-10-19; POST-HOC - added after the 2025 validation and after the terrain rule of Step 38; to be
  disclosed in the thesis): urban pixels of the frozen maps inside the ring-road box, and road-rule pixels inside it,
  are treated as non-urban commission in every analysis step (the same logic as the terrain rule).
  Ring-road box (pixel centres, EPSG:32636): x 587.6-590.7 km, y 2958.8-2961.8 km. The buildings and facilities at the
  junction itself and east of x 590.7 km are NOT touched. The box was fixed once by visual match with the 2025
  composite and Esri World Imagery (display only); never tuned on an accuracy metric. It does not touch the restricted
  special-use area. The frozen maps, the road layers and the civilian domain are NOT modified.
  Mask used by the chain = terrain mask (massif | hills, Step 38) | ring-road box.

  This script loads scripts/38_terrain_rule_revision.py as a module (its rules are reused unchanged) and runs its
  chain once with the extended mask. With --check38 it first runs the chain with the terrain mask only and verifies
  that it reproduces the rasters already written by Step 38 (Revision_TerrainRule/), i.e. that this wrapper adds
  nothing else.

Outputs (new folder; nothing existing is modified):
  Revision_RingRoad/Safaga_TerrainRingMask.tif                    1 massif, 2 hills, 3 ring-road box, 0 other, 255 outside AOI
  Revision_RingRoad/Safaga_Growth_2003_2014_ring.tif              civilian growth (1), 0, 255 outside AOI
  Revision_RingRoad/Safaga_Growth_2014_2025_ring.tif              observed growth in the validation domain
  Revision_RingRoad/Safaga_Predicted_2025_ring.tif                RF-CA prediction (urban 2025 = 1)
  Revision_RingRoad/Safaga_Predicted_2025_PRFonly_ring.tif        P_RF-only reference
  Revision_RingRoad/Safaga_Urban_2035_{BAU,Compact,Planned}_ring.tif
  Revision_RingRoad/Safaga_Urban_{2003,2014,2025}_civilian_ring.tif   frozen map minus mask (civilian domain, 1 / 0 / 255)
  Revision_RingRoad/39_ring_road_numbers.json                     every number used in the revised chapter
  Revision_RingRoad/39_ring_road_summary.csv                      key results: original / terrain rule / terrain + ring-road rule
  Revision_RingRoad/39_ring_road_box_counts.csv                   pixels inside the box (frozen, removed, predicted, scenarios)

Run:  C:/Users/DELL/anaconda3/python.exe scripts/39_ring_road_rule.py [--overwrite] [--check38]
"""

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR_NAME = "Revision_RingRoad"
RING_BOX = (587600.0, 590700.0, 2958800.0, 2961800.0)       # x0, x1, y0, y1 (pixel centres)


def load38():
    spec = importlib.util.spec_from_file_location("s38", ROOT / "scripts" / "38_terrain_rule_revision.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s38 = load38()
AOI, CIVIL, PX, PY = s38.AOI, s38.CIVIL, s38.PX, s38.PY


def ring_mask():
    x0, x1, y0, y1 = RING_BOX
    return AOI & (PX >= x0) & (PX <= x1) & (PY >= y0) & (PY <= y1)


def masks():
    """(massif, hills, ring) boolean masks; ring excludes pixels already in massif | hills."""
    massif, hills = s38.terrain_mask()
    ring = ring_mask() & ~massif & ~hills
    return massif, hills, ring


def run_all(log=print, with_ring=True):
    """Step 38 chain with the terrain mask (+ the ring-road box). Returns the chain result dict R."""
    massif, hills, ring = masks()
    M = massif | hills | (ring if with_ring else np.zeros_like(ring))
    if (M & ~CIVIL).any():
        raise SystemExit("mask overlaps the restricted area - check the rule")
    R = s38.run(M, log=log)
    R["massif"], R["hills"], R["ring"] = massif, hills, ring
    R["M_terrain"] = massif | hills
    return R


def box_counts(R):
    """Pixels inside the ring-road box: frozen maps, pixels removed by the rule, and model outputs."""
    ring, Mt = R["ring"], R["M_terrain"]
    box = ring_mask()
    px = lambda m: int(np.sum(m))                      # noqa: E731
    rows = []
    for y in ("03", "14", "25"):
        F = R["F" + y]
        rows.append((f"frozen urban 20{y} in box (civilian, after terrain rule)", px(F & ring & R["D"])))
        rows.append((f"remaining urban 20{y} in box after ring-road rule", px(R["U" + y] & box)))
    rows.append(("observed growth 2014-2025 in box (validation)", px(R["obs2"] & box)))
    rows.append(("RF-CA predicted 2025 growth in box", px(R["new_pred"] & box)))
    for r, nm in zip(R["sc_rows"], ("BAU", "Compact", "Planned")):
        rows.append((f"2035 {nm} new urban in box", px(R["maps35"][nm] & ~R["U25"] & box)))
    rows.append(("box area in AOI (px)", px(box)))
    rows.append(("box area overlapping terrain mask (px)", px(box & Mt)))
    return rows


def three_col_summary(N, out):
    """Rows: item, original, terrain rule (from Step 38 numbers), terrain + ring-road rule."""
    rows_ring = s38.summary_rows(N)
    j38 = json.loads((ROOT / "Revision_TerrainRule" / "38_terrain_rule_numbers.json").read_text(encoding="utf-8"))
    rows_t = s38.summary_rows(j38)
    orig = {}
    p = ROOT / "Revision_TerrainRule" / "38_terrain_rule_summary.csv"
    for r in csv.DictReader(open(p, encoding="utf-8")):
        orig[r["item"]] = r.get("original (no rule)", "")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "original (no rule)", "terrain rule (Step 38)", "terrain + ring-road rule (Step 39)"])
        for (k, a), (k2, b) in zip(rows_t, rows_ring):
            assert k == k2
            w.writerow([k, orig.get(k, ""), a, b])
    return rows_ring, rows_t


def check38(R_terrain):
    """The chain with the terrain mask only must reproduce the rasters written by Step 38."""
    d = ROOT / "Revision_TerrainRule"
    bad = 0
    pairs = [("Growth 2003-2014", R_terrain["growth1"], "Safaga_Growth_2003_2014_terrain.tif"),
             ("Growth 2014-2025", R_terrain["obs2"], "Safaga_Growth_2014_2025_terrain.tif"),
             ("Predicted 2025 RF-CA", R_terrain["u_pred"], "Safaga_Predicted_2025_terrain.tif"),
             ("Predicted 2025 P_RF only", R_terrain["u_ref"], "Safaga_Predicted_2025_PRFonly_terrain.tif")]
    for nm in ("BAU", "Compact", "Planned"):
        pairs.append((f"2035 {nm}", R_terrain["maps35"][nm], f"Safaga_Urban_2035_{nm}_terrain.tif"))
    for nm, a, fn in pairs:
        b = s38.rd(f"Revision_TerrainRule/{fn}") == 1
        ok = np.array_equal(a & AOI, b)
        bad += not ok
        print(f"  {nm:28s} {'PASS' if ok else 'FAIL'} ({int(((a & AOI) != b).sum())} px differ)")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--check38", action="store_true",
                    help="first run the chain with the terrain mask only and compare with the Step 38 rasters")
    args = ap.parse_args()
    out = ROOT / OUT_DIR_NAME
    out.mkdir(exist_ok=True)
    massif, hills, ring = masks()
    print(f"Terrain mask {(massif | hills).sum() * 900 / 1e6:.2f} km2 + ring-road box (extra) "
          f"{ring.sum() * 900 / 1e6:.2f} km2 = {(massif | hills | ring).sum() * 900 / 1e6:.2f} km2 "
          f"(box in AOI {ring_mask().sum() * 900 / 1e6:.2f} km2)")
    if args.check38:
        print("\n--check38: chain with the terrain mask only (must reproduce the Step 38 rasters)")
        R0 = run_all(with_ring=False)
        if check38(R0):
            raise SystemExit("reproduction check failed - this machine does not reproduce Step 38")
    print("\nChain with the terrain + ring-road rule")
    R = run_all()
    N = s38.numbers(R)
    N["ring_road_rule"] = {"box_utm36n_m": RING_BOX, "ring_extra_px": int(ring.sum()),
                           "terrain_px": int((massif | hills).sum())}
    N["box_counts"] = dict(box_counts(R))

    code = np.where(AOI, 0, 255).astype("uint8")
    code[ring] = 3
    code[massif] = 1
    code[hills] = 2
    ow = args.overwrite
    s38.write_u8(out / "Safaga_TerrainRingMask.tif", code,
                 "Mask: 1 massif, 2 hills, 3 ring-road box (Steps 38-39)", ow)

    def bin_map(m):
        return np.where(AOI, m.astype("uint8"), 255)
    s38.write_u8(out / "Safaga_Growth_2003_2014_ring.tif", bin_map(R["growth1"]),
                 "Civilian growth 2003-2014, terrain + ring-road rule", ow)
    s38.write_u8(out / "Safaga_Growth_2014_2025_ring.tif", bin_map(R["obs2"]),
                 "Observed growth 2014-2025 in the validation domain, terrain + ring-road rule", ow)
    s38.write_u8(out / "Safaga_Predicted_2025_ring.tif", bin_map(R["u_pred"]),
                 "RF-CA predicted 2025, terrain + ring-road rule", ow)
    s38.write_u8(out / "Safaga_Predicted_2025_PRFonly_ring.tif", bin_map(R["u_ref"]),
                 "P_RF only 2025, terrain + ring-road rule", ow)
    for nm in ("BAU", "Compact", "Planned"):
        s38.write_u8(out / f"Safaga_Urban_2035_{nm}_ring.tif", bin_map(R["maps35"][nm]),
                     f"Urban 2035 {nm} scenario, terrain + ring-road rule", ow)
    for y in ("03", "14", "25"):
        s38.write_u8(out / f"Safaga_Urban_20{y}_civilian_ring.tif", bin_map(R["U" + y] & R["D"]),
                     f"Frozen 20{y} urban map minus terrain + ring-road mask, civilian domain", ow)

    jpath = out / "39_ring_road_numbers.json"
    if jpath.exists() and not ow:
        raise SystemExit(f"{jpath} exists - use --overwrite")
    jpath.write_text(json.dumps(N, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                     encoding="utf-8")
    rows, _ = three_col_summary(N, out / "39_ring_road_summary.csv")
    with open(out / "39_ring_road_box_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "pixels", "km2"])
        for k, v in box_counts(R):
            w.writerow([k, v, round(v * 0.0009, 3)])
    for k, val in rows:
        print(f"  {k:58s} {val}")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
