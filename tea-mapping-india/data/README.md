# Data dictionary

All files in `data/raw/` are **exports from Earth Engine** (Drive CSVs) produced by the scripts in `../gee/`.
The label polygons are not stored as files yet: they live as Earth Engine assets
(`projects/tea-classification-517910/assets/`). Run `gee/02_export_labels.js` and put the GeoJSON in `data/labels/`.

| File | Made by | What it is |
|---|---|---|
| `tea_pool_v3.csv` | `01_build_pool.js` + `00_export_pool_csv.js` | 8,632 sample points (2023), 303 of 310 polygons, 53 features. One row per point. |
| `combined_evaluate.csv` | `04_combined_model.js` (evaluate) | Earlier GEE run: 53 features, per seed and region (balanced accuracy, recalls, counts). |
| `removal_seed1.csv` | `05_feature_removal_light.js` | Feature-removal curve, seed 1 only (counts per region, set, class, prediction). |
| `lulc_v4_by_polygon.csv` | `03_lulc_v4_check.js` | LULC v4 class histogram inside each labelled polygon. |
| `hard_negative_points.csv` | `07_hard_negative_test.js` | First hard-negative test (54 polygons + 10 known-tea control): tea probability per point. |
| `hard_neg_points.csv` | `07_hard_negative_test.js` | Same test on the updated polygons (71 polygons; ids 55-71 are coffee, cell 75_12). |
| `all_datasets_polygon_test_seeds_1_to_10.csv` | `08_all_datasets_polygon_test.js` | Polygon-wise train-test on all four datasets, 10 seeds, 20 and 53 features (count tables). |
| `offline_checks/*.csv` | Python analysis in a separate chat (code not in this repo) | Paired comparisons of own-20 vs 52 features, both-class blocks, year hold-out. |

## `tea_pool_v3.csv` columns
- `class` 1 = tea, 0 = non-tea; `region` dibrugarh / darjeeling / nilgiris; `year` 2023
- `poly_id` polygon feature index; `uid` = region + poly_id (unique polygon key); `block` = 0.05 degree cell of the polygon centroid (about 5 km)
- 53 model features (`src/tea_mapping/features.py`) and `NDVI_nobs` (a diagnostic, not a feature)
- No coordinates are exported; `block` is the only spatial grouping available offline.
- Known gap: 7 polygons have no points (Dibrugarh non-tea ids 62, 63, 65; Darjeeling non-tea 8, 71, tea 16, 17) and 44 polygons have fewer than 30 points. Cause not yet found.

## Count tables (`counts` column)
Strings like `{dibrugarh|1|7=123.0, ...}` = dataset | true class | probability bin (bin b = [b/10, (b+1)/10)).
`tea_mapping.gee_outputs.parse_counts` reads them.

## Not in the repo
- The all-years pool (2021-2023, 25,896 rows) and the code that produced the offline numbers in `offline_checks/`.
