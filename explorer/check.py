"""Verify published numerical results and the embedded atlas, using only Python 3."""
import csv
import json
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def area(cells):
    return (Decimal(cells) * Decimal("0.0009")).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP)


def verify():
    page = (ROOT / "docs/explorer.html").read_text(encoding="utf8")
    payload = json.loads(re.search(r"^const data=(\{.*\});$", page, re.M)[1])
    maps = payload["maps"]
    check(len(maps) == 9, "Expected 3 historical and 6 projection maps")
    hist = json.loads((ROOT / "Revision_TerrainRule/38_terrain_rule_numbers.json").read_text())
    for year in (2003, 2014, 2025):
        cells = hist[f"civil_{year}"]
        check(cells == maps[str(year)]["cells"], f"Check {year} area")
        print(year, cells, "civilian cells,", area(cells), "km²")
    for i in range(3):
        path = ROOT / f"Revision_TerrainDrivers/63_numbers_M{i}.json"
        model = json.loads(path.read_text())
        v = model["validation"]["full|RF-CA"]
        fom = v["hits"] / (v["hits"] + v["false_alarms"] + v["misses"])
        check(abs(fom - payload["scores"][i]) < 1e-10, f"Check M{i} FoM")
        print(f"M{i} 2025 FoM = {fom:.4f}")
    check(payload["importance"] == [model["rf1"]["importance"], model["rf2"]["importance"]],
          "Check driver importance")
    check(v == payload["validation"], "Check M2 validation")
    for year in (2035, 2045):
        path = ROOT / str(year) / f"{year}_scenarios_M2_final.csv"
        with path.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        check({r["scenario"] for r in rows} == {"BAU", "Compact", "Planned"}, "Scenario list")
        for row in rows:
            key = str(year) + row["scenario"]
            record = maps[key]
            prev = "2025" if year == 2035 else "2035" + row["scenario"]
            check(record["cells"] == maps[prev]["cells"] + record["growth"], key)
            check(area(record["cells"]) == Decimal(row["civilian_km2"]), key)
            fields = dict(net="net_demand_civilian_km2", cells="civilian_px",
                          growth="new_growth_px", wadi="growth_in_wadi_zone_px",
                          coast="growth_in_200m_shore_setback_px",
                          slope="growth_on_slope_gt_8.08deg_px", patches="new_patches",
                          infill="infill_pct")
            for k, col in fields.items():
                check(record[k] == float(row[col]), f"{key} {k}")
            check(record["zones"] == [float(row[z+"_km2"]) for z in
                                      ("South", "City", "North_resorts")], key)
            print(key, area(record["cells"]), "km²,", record["wadi"], "wadi cells")
    print("Atlas results match the repository tables.")


if __name__ == "__main__":
    verify()
