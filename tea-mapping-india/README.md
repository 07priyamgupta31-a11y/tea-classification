# Tea / non-tea mapping from satellite data (pilot: Dibrugarh, Darjeeling, Nilgiris)

Can a single model separate tea from non-tea across India using Sentinel-2, Sentinel-1, canopy height and harmonic time-series features?
This repo holds the Earth Engine (GEE) scripts, the exported data, the Python analysis code and the written results of the pilot.

**Status: pilot.** A combined model trained on three regions reaches a balanced accuracy of about 0.90 on held-out 5 km blocks.
It has not been tested in a region it has no polygons from, and hard-negative mining is set up but not yet run (it needs a human review step).
See [`docs/results.md`](docs/results.md) for every number and [`docs/methods.md`](docs/methods.md) for what each number does and does not mean.

## Repo layout
```
gee/        Earth Engine scripts (JavaScript, run in the Code Editor), numbered in the order they are used
src/tea_mapping/   Python package: feature lists, split logic, parsers for GEE outputs, offline models, mining helpers
tests/      pytest (parsers, splits, mining helpers; one test reproduces a reported number from data/raw)
data/       raw GEE exports (data/raw), label GeoJSON (data/labels, see below), review files (data/review); data/README.md = dictionary
results/    tables regenerated from data/raw by the Makefile
docs/       methods, results, hard-negative-mining protocol
reports/    the progress-report deck (v9)
```

## Quick start (no Earth Engine needed)
```bash
python -m venv .venv && source .venv/bin/activate
make install            # pip install -r requirements.txt && pip install -e .
make test               # 12 tests
make summaries          # rebuild results/polygon_test_summary.csv from data/raw
make problem-areas      # where the classifier still calls non-tea land tea
```
Offline model runs (train random forests, minutes): `make offline-eval`, `make offline-select`.

## Reproduce from scratch (needs an Earth Engine account and the label assets)
Edit `ROOT` at the top of each script to your asset folder. The scripts are standalone (copy-paste into the Code Editor).

| Step | Script | Output |
|---|---|---|
| 0 | `02_export_labels.js` | label polygons -> `data/labels/*.geojson` |
| 1 | `01_build_pool.js` | feature pool asset (`tea_pool_v3`); `00_export_pool_csv.js` exports it as CSV |
| 2 | `03_lulc_v4_check.js` | where tea polygons fall in CoRE stack LULC v4 |
| 3 | `04_combined_model.js` (`check` -> `evaluate` -> `select`) | combined model per region; GEE feature selection |
| 4 | `05_feature_removal_light.js` | lighter feature-removal run, one seed per task |
| 5 | `06_hard_neg_pool.js` -> `07_hard_negative_test.js` | features and tea probability for the hard-negative polygons |
| 6 | `08_all_datasets_polygon_test.js` | polygon-wise train-test on all four datasets |
| 7 | `09_mine_candidates.js` -> review -> `06` -> `10_mining_retrain_eval.js` | hard-negative mining, see `docs/hard_negative_mining.md` |

Python then reads the exported CSVs: `python -m tea_mapping.gee_outputs ...`, `tea_mapping.mining ...`, `tea_mapping.mining_eval ...`.

## Honest notes on reproducibility
- **Labels are not in the repo yet.** They live as Earth Engine assets; run `gee/02_export_labels.js` and commit the GeoJSON (`data/labels/`).
- **Some reported numbers came from Python code that is not here.** The offline "own 20 vs 52 features" tables (`data/raw/offline_checks/`) were produced in a separate analysis session.
  `src/tea_mapping/evaluate.py` and `select_features.py` re-implement that design but have only been syntax-checked, not run on the data, so expect small differences until they are.
- **The all-years pool (2021 to 2023)** is not included; `tea_pool_v3.csv` is 2023 only.
- Earth Engine random forests and scikit-learn forests differ, and Earth Engine collections change over time, so re-runs will not match to the last digit.
- The district-area check is not in the repo (it was preliminary and used a WorldCover mask).

## Data sources
Sentinel-2 SR Harmonized and Cloud Score+ (Copernicus / Google), Sentinel-1 GRD, ETH Global Canopy Height 2020 (Lang et al.),
CoRE Stack LULC v4 (`projects/corestack-datasets/assets/datasets/lulc_v4/pan_india/`), ESA WorldCover (district check only).
Tea area references (Tea Board, ITA, Assam DES) are listed in the deck notes.

## Licence
Not chosen yet. Add one before making the repo public.
