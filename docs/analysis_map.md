# Analysis and output map

The release separates local input preparation, statistical estimation and numerical exports. It keeps the primary, subgroup and sensitivity task definitions used for the manuscript.

| Script | Role and principal outputs |
|---|---|
| `reproduce.py` | Run the workflow by stage, with input-path configuration and worker count. |
| `analysis/input_paths.py` | Resolve the four authorised provider-derived CSV files. |
| `analysis/build_enriched_from_raw.py` | Read selected source columns and align prior, report/control and next core waves. Write private enriched risk sets. |
| `analysis/prepare_verified_cache.py` | Prepare marital-status, care-completeness and connected-household variables. Write private verified caches. |
| `analysis/design_helpers.py` | Covariate design, restricted cubic splines, weighted percentiles, effective sample sizes and standardised differences. |
| `analysis/run_analysis.py` | Define eligibility and the 50 core tasks, estimate state probabilities and survivor outcomes, and run connected-household bootstrap resampling. |
| `analysis/aggregate_context_tables.py` | Produce covariate, source-availability, prior-function and target-population summaries. |
| `analysis/export_observed_descriptives.py` | Produce observed-outcome and descriptive summaries with their own denominators. |
| `analysis/enrich_observation_counts.py` | Attach observed, missing, death-not-applicable and unknown-status counts to numerical outputs. |
| `analysis/qa_results.py` | Check task completion, valid replicate counts, probability closure and contrast identities. |
| `analysis/export_public_results.py` | Export aggregate records and resampling values, checking reconstructed percentile intervals against completed core results. |
| `analysis/additional_checks.py` | Calculate fixed-weight stroke/cancer bounds and the HRS preceding-ADL-limited bounds and tipping line. Prepare and bootstrap the ELSA measured-BMI window. |

## Relation to the manuscript

- Main mortality, limitation-free survival and limited-survival comparisons, including preceding-ADL strata and disease domains, come from the corresponding tasks in `frozen_flat.csv`.
- Secondary ADL, wealth and care summaries and pointwise ADL profiles are included in the primary composite tasks and associated aggregate exports.
- Age, history, proxy, complete-item ADL, IADL, SHARE interval and survey-base-weight specifications are separate core tasks. Primary missing-outcome and alternative-weight calculations are retained in the core evaluation routine.
- The ELSA primary window uses index waves 2–4 and outcome waves 3–5. Its extended-window task adds index wave 5 and outcome wave 6.
- The HRS limited-stratum state bounds use the shared-support preceding-ADL target, restrict to prior ADL count at least one, and refit that stratum's overlap model. They are written to `additional/hrs_prior_adl_limited_state_bounds.csv`.
- Stroke and cancer marginal bounds are written to `additional/domain_state_identification_bounds.csv`.
- The ELSA measured-BMI check restricts the primary eligible target to prior wave 2, index wave 3 and outcome wave 4. Its bootstrap results are written to `additional/elsa_bmi_window_results.csv`.

Bounds hold fitted analysis-specific overlap weights fixed. Each state's marginal endpoints are calculated separately and need not be jointly attainable. They do not include sampling confidence intervals. The adjacent MAR intervals are the completed core bootstrap intervals, checked for 2,000 valid replicates.

This map identifies numerical analyses, not a promise to recreate the exact typography or placement of manuscript figures and tables.
