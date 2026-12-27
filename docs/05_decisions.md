<div dir="ltr">

# Preregistered rules and decision log

Each rule was recorded and committed to Git before its corresponding test, then applied regardless of the outcome, unless explicitly stated otherwise.

## 1. Preventing data leakage

1. The observed map for 2025 was never used to train or calibrate its prediction model, only the validation script loaded it before acceptance (Step 32). Steps 33–38 used it only after acceptance.
2. Drivers for 2003–2014 based on 2003 only (existing built-up land and roads in 2003).
3. Data from 2025 entered recalibration only after validation results were accepted.
4. The GHSL layer was used only to derive training seeds, never as a final map or validation reference.

## 2. Classification rules (2003, same procedure later applied in 2014 and 2025)

| Step | Rule | Result | Decision |
|---|---|---|---|
| 04 | Adopt the stricter threshold for GHSL (0.3) only if it retains 90% of the blocks | 77% (2003), 69% (2014), 76% (2025) | Otsu threshold |
| 06 | Exclude elevation unless removing it reduces mean F1 by more than 0.03 | decrease of 0.0248 | 11 predictors |
| 09 | select B (Texture) if false alarms decrease 30% without reducing F1 by more than 0.03 | +5.3% | model A |
| 12–13 | Blind review: Grey plain points receive the reviewed label, for GHSL samples, discard conflicting labels without reversing them | 64 changes out of 128 | model A3 |
| 14 | A3b if F1 falls no more than 0.03 below A3 | 0.771 versus 0.744 | A3b |
| 15 | A3c if F1 falls no more than 0.03 below A3b and visual review passes | 0.727 (−0.044) | A3b frozen |

Notes from the decision log:

- The researcher chose option (b) after Step 14 because random undersampling in A3b altered the predetermined sample distribution (reduced garden samples from 5 to 2) and the map failed visual review. The preregistered rule nevertheless retained A3b. The result was reported without revising the rule again.
- The garden polygon alternative was not applied (Option A) to A3b because the garden rule was registered for model A3c, affected area approximately 0.013 km².
- Maps frozen for 2014 and 2025 without manual edits (researcher's decision "a"), known errors documented as limitations.

## 3. Urban change rules

| Rule | Registration time | Details |
|---|---|---|
| Urban persistence | Before growth calculations | built-up land remains built-up, Cells built up only at the first date indicate inconsistency |
| Desert roads | Before computing drivers or simulating growth, with one final correction | morphological opening 3 × 3, component diameter ≥ 300 m, and built-up share ≤ 30% in 7 × 7 |
| Civilian zone | Before calibration | Exclude the special-use zone from growth, calibration and validation (growth constraint) |
| Terrain | **After validation** (Step 38) | see section 6 |

## 4. Modeling and validation rules

- **Selecting CA parameters:** highest mean FoM rounded to four decimal places, break ties by smaller neighborhood, then α = 0 then ε = 0.
- **Single refinement round (27b):** Use regional demand if it increases FoM by at least 0.03 → criterion unmet, so pooled demand was retained.
- **Freezing predictions (28):** Record the checksum SHA-256 for both predictions and commit them to Git before requesting imagery for 2025.
- **Validation rules (32):** Recorded and committed with the script before any comparison: Definition of observed growth, evaluation domain, three models, metrics, and one sensitivity test (western junction).
- **Recalibration and scenarios (33–35):** same design, recorded before execution.

## 5. Decisions based on the researcher's field knowledge

- Main port location: enclosed harbor basin northeast of the city (in place before 2003), the southern pier was excluded because it serves mining operations.
- special-use area: growth constraint, excluded from civilian totals, its name and boundary never appear on maps.
- Western junction in 2025: known partial commission error (buildings only along both sides of the road), report results with and without this area.
- Visual interpretation key for each year, blind-review labels.

## 6. Terrain rule (disclosed retrospective addition)

- **Timing and rationale:** Introduced on 16 October 2026, after completing validation of the prediction for 2025, when inspection of the chapter figures revealed spurious development on mountain massifs and northwestern hills. The researcher confirmed that the southern intermontane basin contains only mountains and wadis.
- **Parameter selection:** Parameters (slope threshold for 2025, closing window 5 × 5, minimum area 0.5 km², and two hill rectangles) fixed once by visual comparison with the composites, without tuning to accuracy metrics.
- **Impact:** increased FoM for validation from 0.217 to 0.223, Slope ceased to rank first among second-period drivers, Future demand changed from 6,687 to 6,480 cells. All results in chapter version v3 reflect this rule.

## Decision log for physical drivers and Step 2045 (November 2026)

| Date | Rule | Timing | Result |
|---|---|---|---|
| 2026-11-14 | Step 2045 in the sequential simulation: Start from 2035 for each scenario, and unchanged demand (6,480 cells), with identical constraints | Before execution | applied |
| 2026-11-25 | Exclude any new physical driver with correlation reaching |ρ| ≥ 0.90 | Before running M1 and M2 | Maximum correlation 0.88 ← none excluded |
| 2026-11-25 | Select the candidate with the highest FoM for the prediction of 2025 if it exceeds M0 (0.2234) | **post-validation (disclosed)** | selected M2 (0.2285) |
| 2026-11-25 | Amendment (A): Encode geology into four groups, assign cells outside the figure (2-2) to the nearest unit | After creating the layer and before running M2 | implemented |
| 2026-11-25 | Amendment (B): Net-demand sensitivity while retaining gross demand as baseline | **After reviewing projections (disclosed)** | 18.04–20.81 km² (2035) and 21.11–26.64 km² (2045) |

Full text in `Revision_TerrainDrivers/preregistration_terrain_drivers.md` and `2045/preregistration_2045.md`.

</div>
