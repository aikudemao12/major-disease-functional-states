# Mortality and functional states after major-disease reports

Analysis code for **Mortality and Functional States After Reported Stroke, Heart Attack or Cancer by Preceding Functional Status: A Three-Cohort Study**.

The study compares next-core-wave probabilities of death and survival with or without basic activities of daily living (ADL) limitations in HRS, ELSA and SHARE. Comparisons use cohort-specific overlap weights, conditional missing-at-random completion and connected-household bootstrap resampling.

## What is included

- Extraction and wave alignment of the four provider-derived input files.
- Eligibility, exposure and control definitions, household linkage and covariate preparation.
- The primary, preceding-ADL, disease-domain and sensitivity analyses.
- The HRS preceding-ADL-limited missing-state bounds, stroke/cancer bounds, and ELSA measured-BMI-window analysis.
- Aggregate numerical exports and checks of state-probability closure, contrasts and bootstrap completion.

This release contains the statistical workflow. Manuscript generation, exact figure layout and internal review files are outside its scope. It contains no participant-level data, private caches or provider-controlled source files.

## Data access and inputs

Obtain the source data under the providers' registration and use conditions:

- HRS and RAND HRS: https://hrsdata.isr.umich.edu/
- Harmonized HRS Version D and other Gateway resources: https://g2aging.org/harmonized-data/get-data
- Harmonized ELSA Version G.3, with the underlying ELSA data accessed through UK Data Service study 5050: https://www.elsa-project.ac.uk/accessing-elsa-data
- Harmonized SHARE Version F.2 and SHARE access conditions: https://share-eric.eu/data/data-access

The analysis expects CSV exports with the original harmonised variable names. The historical source versions are RAND HRS Longitudinal File 2020 V2, Harmonized HRS D, Harmonized ELSA G.3 and Harmonized SHARE F.2. A later dataset release is not an interchangeable input.

Place the four exports in a local directory and edit `config/input_files.json` to match their filenames. Entries may be relative paths within that directory or absolute local paths. Do not commit a configuration containing private paths or credentials.

| Configuration key | Input |
|---|---|
| `RAND` | RAND HRS Longitudinal File 2020 V2 |
| `HRS_GW` | Harmonized HRS D |
| `ELSA` | Harmonized ELSA G.3 |
| `SHARE` | Harmonized SHARE F.2 |

## Installation and execution

The reference environment is Python 3.14.6. Exact analysis-package versions are in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py all --data-root /path/to/authorised/exports --jobs 4
```

The same workflow can be run in stages:

```bash
python reproduce.py prepare --data-root /path/to/authorised/exports
python reproduce.py analysis --jobs 4
python reproduce.py additional --jobs 4
```

`prepare` reconstructs private risk-set caches. `analysis` fits point estimates, runs the core bootstrap tasks, and produces the aggregate exports. `additional` requires the completed core outputs, calculates the reported fixed-weight bounds and runs the 1,000-replicate BMI-window check. Use `--input-config /path/to/config.json` to keep a machine-specific input configuration outside this repository.

For point-estimate inspection without the full bootstrap, use `python reproduce.py points`. Those outputs do not replace the inferential results. `python reproduce.py additional --points-only` prepares additional bounds and BMI point estimates when completed core outputs already exist.

## Computation and outputs

The core workflow has 50 tasks: 24 with 2,000 valid bootstrap replicates, 23 with 1,000 and three point-estimate-only analyses, for 71,000 valid replicates. The BMI-window check adds 1,000. Full execution can take substantial time and memory; choose `--jobs` for the available machine. One numerical-library thread is used per worker.

The primary outputs are written under `analysis/results/`:

- `frozen_flat.csv` and `frozen_results.json`: core numerical results.
- `task_completion_audit.csv` and `qa_final.json`: completion and identity checks.
- `aggregate_bootstrap/`: aggregate resampling estimates.
- `additional/`: HRS and disease-domain bounds, BMI-window results and additional-check validation.

`analysis/cache/`, `analysis/raw_rebuild/` and `analysis/checkpoint/` contain private intermediate data or execution checkpoints and are excluded from Git. An aggregate export should still be reviewed before being shared.

The bootstrap seeds are determined by the retained task definitions. To resume a core bootstrap without rebuilding point estimates, run `python analysis/run_analysis.py run --jobs 4`. The additional bootstrap resumes with `python analysis/additional_checks.py bootstrap --jobs 4`. Use a fresh checkout or clean output directories when changing data or model specifications, and do not run concurrent writers for one task. Do not reuse the smoke-test outputs as study results.

## Checks and interpretation

```bash
python -m unittest discover -s tests -v
```

The tests use synthetic records only. They check the input mapping, household linkage, eligibility window, coherent state probabilities and missing-state bounds. They do not establish access to the provider data or replace a complete analysis rerun.

Identification bounds describe compatible values for unobserved states; they are not confidence intervals. The secondary ADL, wealth and care outcomes describe the relevant observed-survivor subsets. Survey-base-weight checks are not full design-based survey inference.

See `docs/analysis_map.md` for the script-to-output map and `docs/provenance.json` for source and refactoring provenance. Release validation is recorded in `docs/validation.json`; it distinguishes code and point-estimate checks from a full bootstrap rerun.

## Version and license

The submitted code version is tagged `v1.0.0`. GitHub release tags identify this source version; no archival DOI is claimed.

The code is distributed under the MIT License. That license does not grant access to, or permission to redistribute, HRS, ELSA, SHARE or Gateway participant-level data.
