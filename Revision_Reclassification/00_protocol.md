# Reclassification protocol 2003 / 2014 / 2025 (R0, pre-registered)

Safaga Urban Growth Modeling (MSc thesis). Author's decision 2026-10-23; protocol written 2026-10-23 and
committed BEFORE any new image is processed, any point is generated or any label is made. Nothing in this file is
changed after a result is seen; any later change is a dated amendment at the end, with its reason.

## 0. Why

The frozen urban maps (2003 Final, 2014 Final, 2025 Observed) contain systematic commission: urban pixels on desert
roads, dark rock and low hills, the gravel / grey plain, sabkha and the ring-road plain west of the junction. Steps
38-41 removed these with post-hoc masks. The read-only review (2026-10-23) found that the image processing was
not the cause:
- the OLI -> TM band renaming is correct (scripts/18, 29b);
- the 2003 map used Landsat 5 TM only, so Landsat 7 SLC-off gaps are not present;
- the composites have >= 5 clear observations per pixel (2003), about 10 (2014) and 17-19 (2025).

The cause is the reference data:
- urban samples derived from GHSL building-footprint cells (92% from cells with building fraction < 0.5);
- no desert-road stratum and very few samples on the confusers (2003: gravel 23, grey plain 24, sabkha 5,
  gardens 2);
- 142-192 samples per class;
- accuracy only from spatial CV on the same high-confidence samples, with no independent validation.

The reclassification therefore keeps the image pipeline and replaces the reference data: manual labels from
same-year high-resolution imagery, many more points on the confusers, and a separate validation set.

## 1. General rules

- Output folder: `Revision_Reclassification/` (subfolders `R1_Inventory/`, `2003/`, `2014/`, `2025/`,
  `Samples/`, `Validation/`, `Tables/`, `Figures/`, `Chapter5/`). The old maps, tables and figures are never
  modified or overwritten. Scripts: `scripts/52_...` onward, one per step.
- Grid: `Model/grid_config.json` (EPSG:32636, 30 m, 258 x 628, origin 587565 / 2969835). Every export uses
  crs + crsTransform + dimensions (computePixels) and is followed by the automatic check (CRS, pixel size,
  size, origin; urban maps only {0, 1} + NoData outside the AOI). Any failure -> stop and report.
- AOI: `AOI/Safaga_AOI_dissolved_32636.gpkg`, exact pixel-centre rule (as in Step 3).
- Same-year rule: every image used for year t (composite or labelling) is acquired in calendar year t. SRTM
  (slope) is static terrain and is not an image of a year.
- No GHSL in the reclassification (no seeds, strata or checks).
- Earth Engine project `project-a14348e5-614d-4ca5-904`. Seeds are fixed (42 unless stated otherwise).
- Review limit (CLAUDE.md pragmatic rule): one visual-review iteration per year.
- Each step stops for the author's approval and is committed after approval.

## 2. R1 - Image inventory and 2003 source

- 2014: LANDSAT/LC08/C02/T1_L2, 2014-06-01 to 2014-11-01.
- 2025: LANDSAT/LC08/C02/T1_L2 + LANDSAT/LC09/C02/T1_L2, 2025-06-01 to 2025-11-01.
- 2003 base: LANDSAT/LT05/C02/T1_L2, 2003-06-01 to 2003-11-01.
- 2003 fallback, used ONLY if Landsat 5 fails a criterion: LANDSAT/LE07/C02/T1_L2, 2003-01-01 to
  2003-05-31 (all before the SLC failure of 31 May 2003). Its different season is recorded as a limitation.
- Criteria (all must hold for the 2003 source; also reported for 2014 / 2025):
  - C1: >= 5 acquisition dates with >= 90% of the AOI clear (QA mask below).
  - C2: every AOI pixel has >= 3 clear observations, so the median can reject one bad value.
  - C3: the AOI is fully covered by the composite, and the author sees no scan-line gaps or striping in the
    per-date true-colour quicklooks or in the median.
  - C4: all dates fall inside the season window above.
- Output: a per-scene and per-date table (cover, clear %, sun elevation, QA shares), per-date quicklooks and
  the PASS / FAIL decision.

## 3. R2 - Composites, features, true colour

- Same method as Steps 3 / 18 / 29b:
  - QA_PIXEL bits 1, 3, 4 masked and QA_RADSAT != 0 masked; no cirrus mask;
  - DN * 0.0000275 - 0.2;
  - one observation per date (same-date scenes mosaicked, larger AOI coverage on top);
  - per-pixel median;
  - OLI B2-B7 renamed to SR_B1, SR_B2, SR_B3, SR_B4, SR_B5, SR_B7. TM and ETM+ keep their names, so no
    renaming is applied to Landsat 5 / 7;
  - no cross-sensor coefficients.
- Features F11: SR_B1, SR_B2, SR_B3, SR_B4, SR_B5, SR_B7, NDVI, NDBI, MNDWI, BSI, Slope (SRTM; no
  Elevation).
- Texture candidates (for the test in section 6): SR_B4_sd3, SR_B5_sd3, SR_B7_sd3 = the focal standard
  deviation of SR_B4 / SR_B5 / SR_B7 in a 3 x 3 window (90 m) on the master grid.
- The stack is exported over the full master grid. Water strata may use the sea outside the AOI; the
  classification, accuracy and all statistics are AOI-only.
- Reproduction check: where the source is the same as before (2014, 2025, and 2003 if Landsat 5 is kept), F11
  inside the AOI must equal the old feat stacks. Differences are reported, not hidden.
- True colour for every year: R/G/B = SR_B3 / SR_B2 / SR_B1, one common linear stretch.
  - Per-channel lo / hi = the 2nd / 98th percentile of the pooled AOI pixels of the three composites,
    computed once and written to `Tables/R2_truecolor_stretch.csv`.
  - 8-bit value = round(1 + 254 * clip((v - lo) / (hi - lo), 0, 1)); 0 = NoData outside the AOI.
  - Outputs: `<t>/Safaga_TrueColor_<t>.tif` (3-band uint8, master grid), and a KMZ ground overlay (an
    EPSG:4326 display copy, nearest neighbour) for labelling fallback in Google Earth Pro.

## 4. R3 - Training points (per year t)

### 4.1 Strata

Strata partition the area. Each pixel takes the FIRST matching stratum. The layers are used only to place
points; labels come only from the imagery.

| code | stratum | definition (pixel centres) | quota |
|---|---|---|---|
| - | excluded | restricted special-use area (`RESTRICTED_BOXES` of scripts/24, internal only) | 0 |
| W | water | MNDWI > T_w(t) and SRTM elevation <= E_sea(t), anywhere on the master grid | 20 |
| Q | phosphate quay | <= 500 m from the southern quay (593450, 2953400) | 30 |
| RB | ring-road box | x 587.6-590.7 km, y 2958.8-2961.8 km (contains the west junction box) | 40 |
| GP | grey plain | x 590.4-593.0 km, y 2956.0-2959.4 km | 40 |
| KC | known commission | road-rule pixels `Drivers/Safaga_roads_<t>.tif`, OR year-t desert-road removed pixels (`Revision_DesertRoads/Safaga_DesertRoadRemoved.tif`), OR year-t clean-up removed pixels (`Revision_Cleanup/Safaga_CleanupRemoved.tif`) | 40 |
| TR | terrain | `Revision_TerrainRule/Safaga_TerrainMask.tif` in {1, 2} (massifs + low hills) | 40 |
| VG | vegetation | NDVI > T_v(t) | 40 |
| SB | sabkha / coastal flat | SRTM elevation <= E_sea(t) | 40 |
| US | old urban South | old frozen map of year t = 1, y < 2956 km | 90 |
| UC | old urban City | old frozen map = 1, 2956 <= y < 2962 km | 270 |
| UN | old urban North-resorts | old frozen map = 1, y >= 2962 km | 90 |
| OT | other | the rest of the AOI (desert, gravel plain, ...) | 110 |
| | | **total per year** | **850** |

- Old frozen maps: 2003/Safaga_Urban_2003_Final.tif, 2014/Safaga_Urban_2014_Final.tif and
  2025/Safaga_Urban_2025_Observed.tif.
- T_w, T_v, E_sea are the per-year values of Tables/04, 19 and 29c. If the 2003 source changes, they are
  recomputed for 2003 by the Step 4 definitions.
- All strata except W are AOI-only.
- The 2025 old map is used here only to place 2025 training points. The 2025 validation of the growth model
  is finalised (CLAUDE.md rule 3), and the 2003-2014 growth calibration never uses 2025 data.

### 4.2 Sampling

- One random generator per year (numpy default_rng(42)).
- Strata are processed in the order W, Q, RB, GP, KC, TR, VG, SB, US, UN, UC, OT (rare strata first).
- In each stratum: random permutation of its pixels. A pixel is accepted if its centre is >= 90 m (Chebyshev
  >= 3 pixels) from every point already accepted in that year, until the quota is reached.
- A shortfall is reported and NOT filled from another stratum.

### 4.3 Delivery (blind)

- **Shuffling across strata.** All points of one sheet (all strata together) are put in ONE list, shuffled
  with seed 42, and numbered in that shuffled order.
- **Codes carry no stratum.** The code is only the year, the stage and a sequence number: T03-0001 ...
  T03-0850 for the 2003 training sheet (T14-..., T25-...); V03-001 ... for validation. It contains no stratum
  letter, no coordinate and no sampling order.
- **KML.** `Samples/training_<t>_R3a.kml` has one placemark per code, made of a point at the pixel centre and
  the 30 x 30 m pixel footprint as an outline. Placemarks are in code order. Only the code is shown: no stratum,
  no description, no style that differs by stratum, no map.
- **CSV.** `Samples/training_<t>_R3a_labels.csv` has the columns code, label, image_source, image_date, notes,
  in code order. The code column is pre-filled and the rest is blank.
- **Key.** The key (code -> stratum, x, y, row, col) is kept in `Samples/keys/` and is not opened by the author
  before the labels are submitted.
- **Batches that reveal their origin.** An R3b top-up batch (old-urban strata only) and R4b points (inside
  boxes the author drew) are separate sheets, so their origin is known from the batch itself. This is reported
  as partial blinding.

### 4.4 Labelling guide (author, by hand, in Google Earth Pro)

**Unit and rule.**
- The unit is the 30 x 30 m square drawn in the KML (the Landsat pixel footprint on the master grid).
- 30 m majority rule: the point is **U** if built-up + paved surfaces cover **more than 50%** of the square;
  otherwise it is **N**.
- Only the square is judged, not the surroundings. Google Earth imagery may be offset by a few metres from
  the Landsat grid; the square is labelled as drawn.

**Counts as built-up + paved (towards U):**
- Buildings of any type: houses, apartment blocks, hotels and resort buildings, mosques, schools, shops,
  factories, warehouses, sheds, port and industrial buildings.
- Storage tanks, swimming pools, concrete slabs, building frames and standing walls under construction.
- Paved surfaces: asphalt or concrete streets, parking lots, plazas, paved yards and courtyards, paved sports
  courts, port quays and aprons.

**Does not count (towards N):**
- Sand and desert, gravel plain, rock and mountain, wadi beds, sabkha and salt flats, beach.
- Vegetation: gardens, lawns, farms, palm groves and tree lines, even inside the city or a resort.
- Water: sea, lagoons, ponds.
- Bare and graded land, foundation trenches without structures, unpaved tracks, unpaved yards and car parks,
  boundary walls around empty plots, stockpiles (e.g. phosphate) on unpaved ground.

**Frequent cases.**
- A desert road (paved width usually 8-15 m) inside a 30 m square stays below 50% -> **N**, unless road +
  buildings exceed 50%.
- Streets inside the built-up mass usually give U together with the buildings around them.
- Subdivided land and road grids without buildings -> **N**, unless paved streets alone exceed 50% of the
  square.
- Resort: buildings + pools + paved paths count; lawns, gardens and beach do not.
- Construction: U if slabs, frames or walls already cover more than 50%; graded or excavated land only -> N.

**X (unsure, excluded from training and from the accuracy estimate).**
- The share is close to 50% (about 40-60%) and cannot be decided.
- The image is unclear (blur, haze, cloud or an image seam inside the square).
- No same-year Google Earth image exists and the Landsat composite is not decisive.

**Procedure for each point.**
1. Turn off every layer except the KML (in particular any old map or road layer).
2. Set the historical-imagery slider to an image dated within calendar year t. If several exist, take the
   clearest one at the point.
3. Never move the slider outside year t for that point.
4. Judge the square.
5. Fill the CSV:
   - label;
   - image_source = **GE** with image_date = the date shown in Google Earth (YYYY-MM-DD); or, if there is no
     year-t Google Earth image at the point, open the year-t Landsat true-colour KMZ, label from it and write
     image_source = **Landsat**, image_date = "composite";
   - notes (optional).

**Import checks.**
- The script stops and lists every error: a label not in {U, N, X}; a source not in {GE, Landsat}; a GE date
  outside year t or malformed; a missing or extra code.
- It adds landsat_fallback = 1 for every Landsat point.
- **Reporting:** after every import the landsat_fallback share (count and %) is reported per year and per
  stage (R3a, R3b, R4b, R6, intra-rater). The training sheets also report it per stratum (internal). The
  thesis gets the per-year, per-stage table.

### 4.5 One top-up (R3b), only if needed

- If the year-t labels give fewer than 300 U, ONE extra batch is drawn from US / UC / UN in proportion
  1 : 3 : 1 (largest remainder).
- Batch size n_add = ceil((300 - n_U) / p_U), capped at 200, where p_U = the U share among the labelled US /
  UC / UN points.
- Generator default_rng(43); the same spacing rule against all existing points; codes continue the year's
  sequence; same KML / CSV protocol.
- The same rule applies to N with stratum OT if N < 300.
- If a class is still below 300 after the top-up, the work continues and the shortfall is reported.

### 4.6 Intra-rater check (label consistency)

- **Sheets checked:** the R3a training sheet and the R6 validation sheet of each year. The R3b / R4b batches
  are not checked: they are small and optional.
- **Subset:** a random 10% of the codes labelled U, N or X, drawn with seed 42.
  - Training: 85 of 850.
  - Validation: 38 of the 380 civilian points; restricted-area points are not included.
- **Blind sheet:** the subset gets new shuffled codes (RT03-01 ..., RV03-01 ...), in a separate KML / CSV
  that shows only the new codes. The original labels and codes are not shown.
- **Timing and rules:** the author re-labels the subset blind **at least 3 days** after submitting the
  original sheet, with the same guide (section 4.4) and the same same-year image rule; image source and date
  are recorded again.
- **Metrics:**
  - agreement % with X counted as a label (primary), with a Wilson 95% CI;
  - Cohen's kappa;
  - agreement % on the points labelled U or N both times;
  - the confusion table original vs repeat.
- **Use:** reporting only. The original labels are used; no label is changed because of the check.

## 5. R4 - Classification

- Training set of year t = all U (class 1) and N (class 0) labels of R3a + R3b (+ R4b). The feature values are
  sampled at the pixel centre from the year-t stack.

### 5.1 Class imbalance rule (fixed before any label or result)

- **Expected ratio.** The design aims at >= 300 U and >= 300 N per year (sections 4.1 and 4.5). With 450
  points in the old-urban strata, the expected ratio is about N : U = 1.5 : 1.
- **Rule:**
  - If the ratio between the larger and the smaller class is <= 2 : 1, all labelled points are used: no
    subsampling, no oversampling, no weights.
  - If it is > 2 : 1 after the R3b top-up, the larger class is randomly subsampled (seed 42) to exactly twice
    the smaller class.
  - Subsampling N: the confuser strata W, Q, RB, GP, KC, TR, VG and SB are kept complete, and the points are
    removed only from OT, US, UC and UN, in proportion to their counts (largest remainder, >= 1 left per
    stratum).
  - Subsampling U: points are removed from all strata in proportion.
  - In the spatial CV, the subsampling is applied inside each training fold only. The held-out fold always
    keeps all of its labelled points.
- **Reason:**
  1. Under strong imbalance a Random Forest majority vote is biased towards the larger class (Chen, Liaw &
     Breiman 2004). A moderate imbalance (<= 2 : 1) has only a small effect, and a mild non-urban majority
     matches both the landscape (urban about 12-17% of the AOI) and the main error of the old maps
     (commission).
  2. Forcing 1 : 1 failed twice before:
     - A3b subsampling cut the hard-negative strata (e.g. the gardens from 5 to 2), against the Step 5
       allocation;
     - A3c oversampling duplicated urban points and lowered the CV F1.
     Keeping the confuser strata complete keeps the hard negatives, which are the reason for this revision.
- **Reporting:** the class ratio and any subsampling are reported. This replaces the old A3b balancing and
  the "100-250 per class" target for this revision.
- Classifier: ee.Classifier.smileRandomForest(numberOfTrees=700, minLeafPopulation=2, bagFraction=0.7,
  seed=42), class output (majority vote). No probability threshold.
- No post-processing: no filters, no masks, and the Step 38-41 rules are NOT applied. The restricted area is
  classified normally; civilian figures use the scripts/24 mask.
- Spatial CV:
  - 1-km UTM blocks; 5 folds by StratifiedGroupKFold (seed 42); fold k is predicted by the model trained
    outside fold k.
  - Metrics: OA, Kappa, urban precision, recall, F1, IoU (mean +/- SD), plus commission per training stratum.
  - The spatial CV is used for model selection only.
- Provisional maps: `<t>/Safaga_Urban_<t>_Reclass_provisional.tif`.
- Visual review by the author, one iteration per year. If the author finds a gross error:
  - the author draws box(es) around the error zone(s);
  - R4b adds at most 100 training points per year inside the boxes (default_rng(44), same spacing, KML /
    CSV and labelling rules) and the model is retrained once;
  - nothing else changes, and there are no manual map edits.

## 6. Texture test (single, pre-registered)

- Models:
  - B0 = F11.
  - TX = F11 + SR_B4_sd3 + SR_B5_sd3 + SR_B7_sd3.
- Both are evaluated on the same R3a + R3b training labels and the same folds of each year, by the section 5
  spatial CV only. Validation points (section 8) are never used.
- Decision, made once for all three years so that the feature set is the same every year:
  - **adopt TX** if (mean over the three years of dF1) >= +0.02 AND dF1 >= -0.01 in every year, where
    dF1 = mean urban F1(TX) - mean urban F1(B0);
  - otherwise **keep B0**.
- The test runs before the provisional maps. No other feature set is tried.

## 7. R5 - Freeze

- After the author's approval: `<t>/Safaga_Urban_<t>_Reclass.tif` plus a SHA-256.
- Area table:
  - urban area = pixel count x 900 m2, with ee.Image.pixelArea() as a cross-check;
  - total and civilian;
  - by zone.
- The frozen maps are never changed afterwards.

## 8. R6 - Independent validation (per year t, after R5)

### 8.1 Strata

Strata partition the AOI; each pixel takes the FIRST matching stratum. "New map" = the frozen R5 map of year t.

| code | stratum | definition | n |
|---|---|---|---|
| V1 | restricted area | `RESTRICTED_BOXES` (points internal only, never shown in thesis maps) | 20 |
| V2 | ring-road box | as RB | 30 |
| V3 | grey plain | as GP | 30 |
| V4 | narrow mapped urban | new-map urban pixels removed by a 3 x 3 binary opening (features < 90 m wide: roads, thin fragments) | 40 |
| V5 | vegetation | NDVI > T_v(t) | 20 |
| V6 | mapped urban | the rest of the new-map urban | 120 |
| V7 | mapped non-urban | the rest of the new-map non-urban | 140 |
| | | **total per year** | **400** |

### 8.2 Sampling

- Simple random sampling inside each stratum (default_rng(42)).
- Every validation point is >= 90 m (Chebyshev >= 3 pixels) from every other validation point and from every
  training point of year t (R3a, R3b, R4b).
- If a stratum has fewer eligible pixels than n, all of them are taken and the shortfall is reported.

### 8.3 Labelling and use

- Labelled blind with the section 4.3 / 4.4 protocol. All 400 points are shuffled together and coded
  V03-001 ... V03-400, etc.
- **Two sheet pairs:**
  - the 380 civilian points go to the main sheet `Validation/validation_<t>.kml` + `_labels.csv`;
  - the 20 V1 points go to `Validation/internal/validation_<t>_internal.kml` + `_labels.csv`, with codes from
    the same shuffled sequence.
- The validation labels are loaded only by the accuracy script. They are never used to train, tune or select
  anything, and the maps are not changed after the validation.

### 8.3a Restricted special-use area (internal only)

- V1 points, their labels and every result that uses them stay in `Validation/internal/`.
- They never appear in any thesis figure, map, table or text. This includes point counts: the thesis reports
  380 validation points per year, in the civilian domain.
- Thesis accuracy and error-adjusted areas are computed for the civilian domain. It is partitioned exactly by
  V2-V7, because V1 has the first priority. AOI-wide estimates that include V1 are internal only.
- No thesis figure script reads `Validation/internal/`.

### 8.4 Estimation

- Stratified estimators for strata that differ from the map classes (Stehman 2014), in the Olofsson et al.
  (2014) reporting framework:
  - error matrix in area proportions;
  - OA;
  - user's and producer's accuracy of both classes;
  - urban F1;
  - error-adjusted civilian urban area with 95% CI.
- X labels are excluded and their number per stratum is reported.
- The landsat_fallback share of the validation labels is reported per year (count and %). The accuracy is
  also reported for the GE-labelled points alone, as a description.
- Sample size, assuming user's accuracy 0.75 (urban) and 0.95 (non-urban) with urban at about 12% of the AOI:
  - Olofsson et al. (2014, eq. 13) gives n of about 265 for a standard error of OA of 0.015;
  - 400 per year, with this allocation, gives a standard error of about 0.013.

## 9. R7 - Comparison

- Old vs new maps per year: area, overlap, and the change matrices 2003 -> 2014 -> 2025.
- The share of urban(t) mapped non-urban at t+1, as the indicator of between-year inconsistency.
- Reporting only.

## 10. R8 - Growth model and Chapter 5 (only after the author approves R5-R7)

- Re-run of the pre-registered Steps 24-35 design without change, on the new frozen maps: road rule, drivers,
  RF, CA grid and selection rule, demand, 2025 validation, recalibration, 2035 BAU and scenarios.
- No post-hoc masks (Steps 38-41 are not applied). Nothing is tuned to raise the FoM.
- Outputs go to `Revision_Reclassification/Chapter5/`.

## 11. Number of points (exact)

| stage | 2003 | 2014 | 2025 | total |
|---|---|---|---|---|
| R3a training (fixed) | 850 | 850 | 850 | 2,550 |
| R3b top-up (only if U or N < 300) | 0-200 | 0-200 | 0-200 | 0-600 |
| R4b review points (only after a gross error) | 0-100 | 0-100 | 0-100 | 0-300 |
| R6 validation, civilian (fixed, after the freeze) | 380 | 380 | 380 | 1,140 |
| R6 validation, restricted area (internal only) | 20 | 20 | 20 | 60 |
| **fixed total of new points** | **1,250** | **1,250** | **1,250** | **3,750** |
| intra-rater re-labels (same points, new codes): training | 85 | 85 | 85 | 255 |
| intra-rater re-labels: validation | 38 | 38 | 38 | 114 |

- Stratum shortfalls (section 4.2 / 8.2) can lower the fixed numbers; the exact counts are reported when the
  KML files are made.
- The intra-rater counts are 10% of the sheets as labelled; X points are included.
- The restricted-area row is internal and does not appear in the thesis.

## 12. Disclosure and limitations (thesis)

- The reclassification was decided after the 2025 validation results were known. The growth-model design is
  kept as pre-registered, and its outcome must not be read as a tuned improvement.
- Partial blinding:
  - point locations reveal the likely class (the old-urban strata lie in the built-up area);
  - the author had seen the old maps and will see the provisional maps (R4) before labelling the validation
    points.
- Same-year Google Earth imagery may be missing at some points, especially in 2003. These points carry the
  landsat_fallback flag, and their share is reported per year and stage. Google Earth labels may come from a
  different season than the Landsat composite.
- Intra-rater agreement measures the consistency of one rater, not the correctness of the labels. There is no
  second rater.
- No cross-sensor harmonisation (TM vs OLI), as before.

## Amendments

(none)
