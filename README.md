# Analysis code

Core statistical analysis code for **Mortality and Functional States After Reported Stroke, Heart Attack or Cancer by Preceding Functional Status: A Three-Cohort Study**.

## Data

The inputs are RAND HRS Longitudinal File 2020 V2, Harmonized HRS D, Harmonized ELSA G.3 and Harmonized SHARE F.2. Participant-level data are not included.

Data access: [HRS](https://hrsdata.isr.umich.edu/), [Gateway](https://g2aging.org/harmonized-data/get-data), [ELSA](https://www.elsa-project.ac.uk/accessing-elsa-data) and [SHARE](https://share-eric.eu/data/data-access). Access is subject to the providers' conditions.

Export the four inputs as CSV files with their original variable names, and set their filenames in `config/input_files.json`.

## Run

Reference environment: Python 3.14.6. Package versions are listed in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py all --data-root /path/to/data --jobs 4
```

The workflow prepares the data, runs the core and additional analyses, and writes numerical outputs to `analysis/results/`. The stages `prepare`, `analysis` and `additional` can also be run separately with the same entry point. Full bootstrap execution can take substantial time; adjust `--jobs` to suit the machine.

## Files

- `analysis/`: preparation, statistical analyses and numerical exports.
- `config/input_files.json`: input filenames.
- `reproduce.py`: workflow entry point.

## Version and license

The submission uses the fixed release [v1.0.0](https://github.com/aikudemao12/major-disease-functional-states/releases/tag/v1.0.0).

Code is licensed under MIT. This license does not cover the source data.
