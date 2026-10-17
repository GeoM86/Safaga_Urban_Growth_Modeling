"""ArcGIS Pro layers for the chapter maps (v3, terrain rule): GeoTIFF with embedded colour tables and raster
attribute tables (.tif.vat.dbf), the terrain-mask polygons (shapefile) and the 2025 true-colour background.
Civilian domain only: the restricted special-use area is never shown (NoData in every display layer).

Run from the project root:
    python thesis_figures/build_arcgis_layers.py [output_folder]
Default output: Revision_TerrainRule/ArcGIS_Layers (see README_ArcGIS.md there).
"""
import os
import sys

import numpy as np

from _chain import AOI, B, PIXEL, ROOT, chain_results, truecolor
from gis_lib import (write_geotiff, write_vat, trace_rings, signed_area, write_polygon_shapefile,
                     read_polygon_shapefile)

REF = str(ROOT / 'Final_Products' / 'Safaga_Urban_2003_Final.tif')      # georeferencing source (master grid)
OUT = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'Revision_TerrainRule' / 'ArcGIS_Layers')
os.makedirs(OUT, exist_ok=True)
R = chain_results()
D = R['D']
ND = 255
C = dict(URBAN='#2a78d6', URBAN_LIGHT='#86b6ef', NEW='#eb6834', AMBER='#eda100', GREY14='#c9c8c3',
         HIT='#2a78d6', MISS='#eb6834', FA='#1baf7a', CON='#afe3d0')
PROB = ['#cde2fb', '#9ec5f4', '#5598e7', '#256abf', '#0d366b']
log = []


def layer(name, classes, desc):
    """classes: list of (value, mask, label, colour); later classes overwrite earlier ones (as in the figures)."""
    arr = np.full(AOI.shape, ND, np.uint8)
    for v, m, _, _ in classes:
        arr[m & AOI] = v
    path = os.path.join(OUT, name + '.tif')
    write_geotiff(path, arr, REF, ND, colors={v: col for v, _, _, col in classes}, description=desc)
    recs = write_vat(path, arr, {v: lab for v, _, lab, _ in classes}, ND)
    log.append((name, recs))
    return arr


# Figure 4 - civilian urban after the terrain rule
for y, U in (('2003', R['U03']), ('2014', R['U14']), ('2025', R['U25'])):
    layer(f'Fig04_Urban_{y}', [(1, U & D, f'Urban {y} (civilian)', C['URBAN'])],
          f'Figure 4: civilian urban {y}, terrain rule applied (Step 38). 1 = urban; NoData = other')

# Figure 6 - growth maps
layer('Fig06_Growth_2003_2014', [(1, R['U03'] & D, 'Urban at start of period (2003)', C['URBAN_LIGHT']),
                                 (2, R['growth1'], 'Urban growth 2003-2014', C['NEW'])],
      'Figure 6a: 1 = urban 2003 (civilian), 2 = growth 2003-2014 (roads and terrain-mask pixels excluded)')
layer('Fig06_Growth_2014_2025', [(1, R['U14'] & D, 'Urban at start of period (2014)', C['URBAN_LIGHT']),
                                 (2, R['obs2'], 'Urban growth 2014-2025', C['NEW'])],
      'Figure 6b: 1 = urban 2014 (civilian), 2 = observed growth 2014-2025 (validation domain)')

# Figure 8 - growth probability 2003-2014 and predicted 2025
prob = R['rf1']['prob'].astype('float32')
prob_out = np.where(AOI, prob, np.float32(-9999.0)).astype('float32')
write_geotiff(os.path.join(OUT, 'Fig08a_GrowthProbability_2003_2014.tif'), prob_out, REF, -9999,
              description='Figure 8a: RF growth probability 2003-2014 (0-1, rank use only), NoData -9999')
cls = np.full(AOI.shape, 0, np.uint8)
for k, (lo, hi) in enumerate(((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0001))):
    cls[(prob >= lo) & (prob < hi)] = k + 1
layer('Fig08a_GrowthProbability_classes',
      [(k + 1, AOI & (cls == k + 1), lab, PROB[k]) for k, lab in
       enumerate(('0.0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1.0'))],
      'Figure 8a: growth probability 2003-2014 in 5 classes (1 = 0-0.2 ... 5 = 0.8-1.0)')
layer('Fig08a_Urban_2003', [(1, R['U03'] & D, 'Urban 2003', C['AMBER'])],
      'Figure 8a overlay: civilian urban 2003 (terrain rule)')
layer('Fig08b_Predicted_2025', [(1, R['U14'] & D, 'Urban 2014', C['URBAN_LIGHT']),
                                (2, R['new_pred'], 'Predicted growth 2014-2025 (RF-CA)', C['NEW'])],
      'Figure 8b: 1 = urban 2014 (civilian), 2 = RF-CA predicted growth 2014-2025')

# Figure 9 - validation 2025
sim = R['new_pred'] & R['dom2']
obs = R['obs2']
hits, misses, fas = sim & obs, obs & ~sim, sim & ~obs
a9 = layer('Fig09_Validation_2025', [(1, R['U14'] & D, 'Urban 2014', C['GREY14']), (2, hits, 'Hits', C['HIT']),
                                     (3, misses, 'Misses', C['MISS']), (4, fas, 'False alarms', C['FA'])],
           'Figure 9: 1 = urban 2014, 2 = hits, 3 = misses, 4 = false alarms (RF-CA 2025 vs observed)')

# Figure 11 - 2035 scenarios and constraints
for nm in ('BAU', 'Compact', 'Planned'):
    new = R['maps35'][nm] & ~R['U25'] & AOI
    layer(f'Fig11_Scenario2035_{nm}', [(1, R['U25'] & D, 'Urban 2025', C['URBAN_LIGHT']),
                                       (2, new, f'New urban 2025-2035 ({nm})', C['NEW'])],
          f'Figure 11: 1 = urban 2025 (civilian), 2 = new urban 2025-2035, {nm} scenario')
flood, coast = R['c_flood'] & AOI, R['c_coast'] & AOI
layer('Fig11_Constraints', [(1, flood & ~coast, 'Wadi / flood screening zone', C['CON']),
                            (2, coast & ~flood, 'Coastal setback 200 m', C['CON']),
                            (3, flood & coast, 'Wadi / flood zone + coastal setback', C['CON'])],
      'Figure 11: planned-scenario constraint zones (1 wadi/flood, 2 coastal setback, 3 both)')

# Background: 2025 true colour (2-98 % stretch, as the figures)
tc = truecolor('2025', alpha_out=False)
rgb = np.clip(np.round(tc * 254) + 1, 1, 255).astype(np.uint8)
rgb[~AOI] = 0
write_geotiff(os.path.join(OUT, 'Background_2025_TrueColour.tif'), rgb, REF, 0,
              description='Landsat 2025 composite, true colour (SR_B3, SR_B2, SR_B1), 2-98% stretch; 0 = NoData')

# Terrain mask polygons (outline of Figure 4)
recs = []
for part, m in (('massif', R['massif']), ('hills', R['hills'])):
    rings = trace_rings(m, B['xmin'], B['ymax'], PIXEL)
    area = sum(-signed_area(r) for r in rings) / 1e6        # outer rings CW (negative) and holes CCW
    recs.append((rings, (part, round(area, 3), 'Terrain rule mask (Step 38)')))
    print(part, 'rings', len(rings), 'area km2', round(area, 4), 'pixels km2', m.sum() * 900 / 1e6)
write_polygon_shapefile(os.path.join(OUT, 'Fig04_TerrainMask'), recs,
                        [('part', 'C', 10, 0), ('area_km2', 'N', 10, 3), ('rule', 'C', 40, 0)])
back = read_polygon_shapefile(os.path.join(OUT, 'Fig04_TerrainMask'))
print('shapefile records', len(back), [len(r) for r in back])
for n, r in log:
    print(n, r)
