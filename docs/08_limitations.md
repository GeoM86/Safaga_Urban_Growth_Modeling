<div dir="ltr">

# Limitations and sources of uncertainty

The original 2025 forecast was frozen before the 2025 imagery was retrieved. The terrain correction and selection of M2 used information available after this comparison. The M2 result therefore describes performance on a model-selection year. Its generalization to a new period remains untested.

## 1. Built-up map accuracy

| Limitation | Evidence | Interpretation |
|---|---|---|
| No independent accuracy assessment | The proposed stratified random sample for all three years included the grey plain, desert roads, gardens and the western junction. Time constraints prevented implementation. | The study reports areas without error adjustment or confidence intervals. |
| Spatial cross-validation | The folds contain high-confidence samples rather than a representative probability sample. | Use OA, Kappa, F1 and IoU to compare classifiers. They do not provide unbiased accuracy estimates for the entire map. |
| Practical accuracy targets | F1 (0.771–0.783) and IoU (0.639–0.648) approached targets of 0.80 and 0.65. Kappa (0.636–0.666) fell below 0.80. The model was not tuned to reach these targets. | Performance varied spatially. In 2025, fold-specific F1 ranged from 0.649 to 0.835. |
| Sensitivity to sample composition | Tested models yielded 2003 estimates ranging from 6.50 to 14.86 km² despite similar F1 scores (0.727–0.778). | Cross-validation alone cannot establish the accuracy of area estimates. |

## 2. Training samples and labels

- **GHSL seeds:** GHS-BUILT-S measures building footprints only. Its built-up fraction does not directly represent the 30 m cell majority rule.
- **Single interpreter:** One interpreter reviewed labels (the researcher) with AI-assisted preliminary readings of blind-review sheets, reviewed and confirmed by the researcher.
- **Intra-observer consistency:** 81.8% (9 of 11 points) based on a small sample relabeled after a short interval. Kappa is uninformative because every initial label was N. Six of eleven points also appeared in the eastern strip review.
- **Partial blinding:** Blinding was incomplete for some points (43 low built-up fraction points outside the eastern strip in 2003).
- **Southern underrepresentation:** Few southern built-up samples because seeds were scarce (only 4 of the 8 samples from 2003 remained after blind review).

## 3. Known classification errors in frozen maps

Maps remained unchanged after freezing. Documented rules address errors or record them below:

| Error | Date | Approximate magnitude | Processing |
|---|---|---|---|
| Grey plain overclassification as built-up | 2003 | 1.73 km² within the plain window (8.85 km²), and 0.65 km² north of the eastern strip | recorded as a limitation |
| Some gardens classified as built-up | 2003 | 14 of 21 garden cores (approximately 0.013 km²) | recorded as a limitation |
| Desert roads and planned networks north of the city | 2014 and 2025 | — | Road rule (Step 24) where its definition applies |
| Partial commission at the western junction (buildings only along both sides of the road) | 2025 | 1,223 second-period growth cells | results reported with and without the area |
| Scattered cells on mountain massifs and low northwestern hills | 2003 and 2014 and 2025 | 0.57 and 1.08 and 0.44 km² within the civilian zone | Terrain rule (Step 38) |
| Phosphate stockpiles on the southern pier | — | — | recorded as a limitation |
| Special-use area classified as contiguous development | — | — | excluded from civilian estimates (growth constraint) |

## 4. Classification inconsistency

Cells mapped as built-up initially and non-built-up at the end covered 3.76 km² in the period 2003–2014 and 3.33 km² in the period 2014–2025. The study treats these cells as classification inconsistencies and excludes them from calibration and validation. This helps explain why net change is smaller than gross growth.

## 5. Post-validation terrain rule

- The rule followed validation of the prediction for 2025 and visual review of chapter figures, so it was not preregistered.
- Its parameters were set once by visual comparison with composites, without tuning to accuracy metrics. Validation FoM increased from 0.217 to 0.223.
- Northern hill boundaries reflect visual interpretation and field knowledge, because the resolution of SRTM cannot distinguish them.
- The mask may incorrectly include or omit a few cells at mountain margins.
- The rule changed second-period driver rankings (Slope previously ranked first), illustrating the sensitivity of driver importance to classification errors.

## 5b. Physical drivers and demand (November 2026)

- The geological layer derives from a printed figure at scale 1:500,000, with displacement up to approximately 150 m. The analysis grouped eleven units into four classes and assigned cells outside the figure (12.7% of the study area) to the closest unit.
- Selection of M2 followed validation. FoM varied little across the three models (0.2234–0.2285).
- Gross demand (648 cells per year) was nearly twice net change (341). Both assumptions are reported. The 2045 simulation starts from the corresponding 2035 scenario.

## 6. Imagery and composites

- **Sensor differences:** TM in 2003 and OLI (and OLI-2 in 2025) for the other two years, without inter-sensor conversion coefficients. Independent classifiers and training samples for each year reduced this effect.
- **Composite depth:** Acquisition date counts varied (7, 10 and 19). Each cell still had at least five valid observations even in 2003.
- **Cirrus clouds:** The cirrus bit was omitted (Cirrus) from imagery for OLI to maintain masking consistency with TM. Its impact is limited under dry summer conditions (Mean valid observation share approximately 96% in 2003, and more than 99% in 2014 and 2025).

## 7. Model and scenarios

The performance metrics in this section describe the Step 38 analysis. See the [M2 comparison](06_results.md#9-adopted-results-with-terrain-and-geology-step-63) for the subsequent model revision.

- **Leapfrog growth:** The model fails to reproduce growth detached from existing development. The neighborhood minimum (ε) had no effect, despite roughly one tenth of observed growth being detached (11.7% in the second period with a window of 7 × 7). This contributes to weaker performance in North and resorts (FoM = 0.161).
- **Probability alone in sample:** The probability-only model outperformed RF–CA in-sample (0.305 versus 0.287 during calibration, and 0.340 versus 0.287 during recalibration), but underperformed in independent validation (0.191 versus 0.223), because in-sample evaluation uses the growth data used for training.
- **Spatial precision of predictions:** Resolution of agreement between 90 and 150 m, indicating predictive skill at neighborhood scale rather than individual cells, allocation disagreement (6.31%) greater than quantity disagreement (2.03%).
- **Linear demand:** assumes continuation of the recent rate (2014–2025), potential overestimate of up to approximately 1,112 cells due to the western junction.
- **Drivers remain fixed:** excluding proposed projects or roads after 2025.
- **Extrapolation:** Very few eligible cells have values outside the training range (at most 0.13% for any driver in the two projections for 2025 and 2035).
- **Wadi and flood constraint:** preliminary screening layer derived from MERIT Hydro at approximately 90 m, not an official flood hazard map.
- **Scenario interpretation:** Plausible alternative growth patterns and locations, without claiming certainty about future outcomes.

## 8. Repository reproducibility limitations

- **Large datasets excluded:** Regenerate composites, maps, drivers and model layers with the scripts or request them from the researcher (see [Data sources](01_data.md)).
- **Dependence on Google Earth Engine:** Rerunning steps in Earth Engine assumes the same collections remain available (Landsat Collection 2, and GHSL R2023A, and SRTM, and MERIT Hydro) without reprocessing, and the classifier implementation remains consistent `smileRandomForest` on the server. Frozen maps and their checksums serve as the reference in `Final_Products/checksums.csv`.
- **Library versions:** Substantially different versions of scikit-learn or NumPy may produce different trees or rankings. The workflow was reproduced for Steps 24–35 cell for cell with versions listed in [Environment](02_environment.md).
- **Arabic charts:** rendered using browser Chromium via Playwright and font DejaVu Sans. Changes in font or browser version may cause small pixel differences.
- **Special-use area mask:** approximate internal mask used only in calculations, never displayed or exported as a layer.

</div>
