# Proposed independent assessment

**Status — design only.** No new labels have been collected. This document describes future work and does not change the thesis results or constitute a preregistration.

## Map accuracy

**Question.** How well do the 2003, 2014 and 2025 maps represent built-up area across the civilian study domain?

1. Archive the exact version of each map, eligible population, cell size and class definitions. Specify whether the target is the frozen classification or the terrain-adjusted area estimate. Evaluate them separately.
2. Define mutually exclusive strata covering the population. Cross mapped class with known sources of confusion such as the grey plain, roads, gardens and western junction. Resolve overlapping strata by a documented priority order.
3. Choose target precision, anticipated stratum variance and annotation budget before sampling. Draw a probability sample with a recorded seed and retain each cell's inclusion probability. Keep validation labels separate from training and parameter selection.
4. Have two interpreters independently label same-year high-resolution imagery without seeing model outputs. Document image dates, disagreement, adjudication and unavailable imagery. Prespecify how uncertain cases and missing imagery will affect estimates.
5. Estimate an area-weighted error matrix, producer's and user's accuracy, overall accuracy, corrected built-up area and design-based 95% confidence intervals. Report raw and adjusted estimates side by side.

## Predictive performance

**Question.** Does the fixed M2 specification improve spatial allocation beyond M0 and the probability-only baseline in a period that did not inform model selection?

- Specify a new evaluation period or independent external study site before obtaining outcomes. Freeze candidate models, allocation rules, demand assumptions, masks and metrics.
- Keep calibration data and evaluation data separate. Record what information was available at forecast time. Do not use observed future growth as a demand input for the primary forecast.
- Report hits, misses, false alarms, figure of merit, quantity and allocation disagreement, and neighborhood-scale agreement. Include all prespecified baselines and explain any deviations.
- Report the western junction sensitivity separately. Do not select the better result retrospectively.

An aerial interpretation exercise can evaluate map accuracy. It cannot supply a new temporal test for the growth model. Until new evidence is available, report the 2025 M2 comparison as a model-selection result.

[Existing limitations](08_limitations.md) · [Decision history](05_decisions.md) · [Methodological references](11_references.md)
