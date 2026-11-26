"""Step 65 - Sensitivity of the 2035 / 2045 projections (model M2) to the demand definition: net change of civilian
urban area 2014-2025 (3,752 px -> 3,411 px per decade) instead of gross growth (6,480 px). Added 2026-11-25 AFTER the
projections were seen (Amendment B); the main results are unchanged.
Run: python scripts/65_net_demand_sensitivity.py  -> Revision_TerrainDrivers/65_net_demand_sensitivity.json"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import importlib.util, numpy as np, json
spec=importlib.util.spec_from_file_location('s63',str(ROOT / 'scripts' / '63_terrain_drivers_chain.py')); s=importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
s38=s.s38; massif,hills=s38.terrain_mask(); M=massif|hills
terr,_=s.terrain_drivers(); geo=s.geology_driver()
D=s38.CIVIL; A=s38.AOI
U14=(s38.rd('Final_Products/Safaga_Urban_2014_Final.tif')==1)&A&~M
U25=(s38.rd('Final_Products/Safaga_Urban_2025_Observed.tif')==1)&A&~M
net=int((U25&D).sum()-(U14&D).sum()); dem=round(net*10/11)
print('civil px 2014',int((U14&D).sum()),'2025',int((U25&D).sum()),'net',net,'demand/decade',dem)
R=s.run(M,{**terr,**geo},print,demand_override=dem)
out={y:{sc:{k:R[y][sc][k] for k in ('civil_px','South','City','North-resorts','flood_px','coast_px')} for sc in R[y]} for y in ('ind35','ind45')}
out['demand']=dem
json.dump(out,open(str(ROOT / 'Revision_TerrainDrivers' / '65_net_demand_sensitivity.json'),'w'),indent=1)
