"""
Step 44 (ArcGIS Pro version) - show ONE year per map: Map = 2003, Map1 = 2014, Map2 = 2025.

Why: when the three *_final layers are checked together in the same map, 2025 (on top) covers 2003 and 2014, so every map looks
identical. Run INSIDE ArcGIS Pro (Python window: paste the whole file). Layers are only removed from the maps (files stay on disk).
"""

import os

import arcpy

ROOT = r"D:\Research\Safaga_Urban_Modeling"
LAY = os.path.join(ROOT, "Revision_Cleanup", "ArcGIS_Layers")
MAP_YEAR = {"Map": "2003", "Map1": "2014", "Map2": "2025"}     # map name -> year
SUFFIX = "_final"                                              # the layers made by Step 43
REMOVE_OTHERS = True                                           # take every other Fig04_Urban_* layer out of the map

aprx = arcpy.mp.ArcGISProject("CURRENT")
for m in aprx.listMaps():
    year = MAP_YEAR.get(m.name)
    if year is None:
        continue
    want = os.path.join(LAY, f"Fig04_Urban_{year}{SUFFIX}.tif").lower()
    found = False
    for lyr in m.listLayers():
        if not lyr.isRasterLayer or not lyr.name.startswith("Fig04_Urban_"):
            continue
        src = (lyr.dataSource or "").lower()
        if src == want and not found:
            found = True
            lyr.visible = True
        elif REMOVE_OTHERS:
            m.removeLayer(lyr)
        else:
            lyr.visible = False
    if not found:
        m.addDataFromPath(os.path.join(LAY, f"Fig04_Urban_{year}{SUFFIX}.tif"))
    print(f"{m.name}: showing {year}")
