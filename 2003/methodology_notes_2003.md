# Methodology notes - 2003 urban map (decision sequence)

All rules below were written in CLAUDE.md before the run they govern. Cross-validation (spatial
5-fold, 1-km blocks) is used for model selection only; the unbiased accuracy of the frozen map comes
from the joint 2003/2014/2025 accuracy assessment (Olofsson et al. 2014), never used for tuning.

## Decision sequence

| Step | Model / change | Rule (fixed before the run) | Result | Decision |
|---|---|---|---|---|
| 6 | Baseline: 398 samples, 12 features | drop Elevation if mean F1 falls <= 0.03 | F1 0.900 -> 0.875 (-0.025) | 11 features (no Elevation) |
| 7 | Provisional map (baseline) | diagnostic only | 24.85 km2; gravel plains over-classified | add a gravel-plain stratum |
| 8-9 | **A** = + 47 gravel-plain samples; B = A + texture | B only if false alarms -30% and F1 drop <= 0.03 | B: false alarms +5.3% | **A** adopted |
| 10-11 | **A2** = A + 56 grey-plain expert labels (N) | grey-plain protocol (training only) | grey-plain commission 48% -> 14%; conflict with 33 GHSL urban samples in the east strip | diagnostic; A2 not adopted |
| 12-13 | **A3** = blind expert review applied (128 points) | blind label replaces the previous label; contradicted or X Step 5 samples removed | 57 urban samples removed (49 X, 8 N); 142 urban / 295 non-urban; recall 0.67 | imbalance outside the standard |
| 14 | **A3b** = A3 balanced by stratified undersampling | A3b unless F1 lower than A3 by > 0.03 | F1 0.771 vs 0.744 | A3b selected; visual review: grey-plain commission, gardens 14/21 |
| 15 | **A3c** = A3 balanced by urban oversampling (author's option (b)) | A3c if F1 not lower than A3b by > 0.03 AND visual review passed | F1 0.727 (A3b - A3c = 0.044) | **A3b kept** |
| 16 | Freeze | - | Safaga_Urban_2003_Final.tif = A3b | frozen |

All five models evaluated on the same 437 reviewed samples: `Tables/15_sensitivity_2003.csv`
(appendix table).

## Decisions and justifications (author)

- **Option (b), Step 15.** The undersampling of A3b contradicted the Step 5 rule that the hard-negative
  strata allocation is fixed (it halved the expert strata and cut the gardens from 5 to 2), and A3b
  failed the visual review. A3c corrected this implementation inconsistency; it was not a search for
  better scores.
- **Contradiction, reported as is.** The A3c-vs-A3b rule, designed by us, kept A3b although option (b)
  had criticised its sampling. The pre-registered result is followed and the rule is not changed again
  (no further forking).
- **Gardens.** Option A (garden polygons) is not applied: the garden rule was pre-registered for A3c,
  not A3b; the affected garden candidates in A3b are 14 pixels (~0.013 km2, ~0.1% of the urban area),
  far below the map uncertainty. Known limitation; gardens are a stratum of the joint assessment.

## Known limitations of the frozen 2003 map

- CV of A3b (437 reviewed samples): OA 0.847, Kappa 0.657, F1 0.771, IoU 0.639 - below the practical
  targets (OA 0.85, Kappa 0.80, F1 0.80, IoU 0.65).
- Grey-plain commission: 1.73 km2 mapped urban in the 8.85 km2 grey-plain window, 0.65 km2 in the north
  of the east strip, where the author's knowledge says not built-up in 2003.
- Gardens: 14 of 21 garden-core candidates mapped urban.
- Restricted special-use area: mapped as a contiguous urban patch although it held scattered buildings
  in open ground (it is a growth constraint in RF-CA; excluded from the civilian urban area).
- GHSL seeds: GHS_BUILT_S measures building footprint only, so the GHSL fraction is not a 30 m
  majority measure; few urban samples remain in the South (4) and North-resorts (25) zones.
- Expert labels: single interpreter; blind-review labels from an AI-assisted pre-reading (blind PDF
  only, with general project context), reviewed and confirmed by the researcher; partial blinding of
  the 43 low-GHSL-fraction points outside the east strip.

## Limitation recorded at the close of the technical phase (2026-10-14)

The joint independent stratified-random accuracy assessment of the 2003, 2014 and 2025 maps (Olofsson et al. 2014; strata for the grey plain, the restricted special-use area, gardens, desert roads and the west junction area) was NOT carried out for lack of time. Map accuracy is supported only by the spatial cross-validation of the reviewed training samples (used for model selection, not an unbiased accuracy estimate) and by the visual reviews. The design is documented in CLAUDE.md and kept ready for later work.
