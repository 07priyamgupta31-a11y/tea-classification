# Results so far (all from files in `data/raw/`; regenerate with `make summaries problem-areas`)

## Combined model on held-out 5 km blocks (offline, 20 splits, 2021-2023 pooled)
| | 52 features | own 20 (chosen without test blocks) |
|---|---|---|
| All regions | 0.903 | 0.902 |
| Dibrugarh | 0.941 | 0.937 |
| Darjeeling | 0.886 | 0.876 |
| Nilgiris | 0.891 | 0.892 |
Source: `data/raw/offline_checks/` (code for these numbers is not in this repo).

## Feature groups (paired against 52 features, balanced accuracy, 20 splits)
No canopy height -0.011, no Sentinel-1 -0.010 (Nilgiris +0.013), no harmonics -0.008; NDVI percentiles vs monthly medians: no difference (<0.001).

## Polygon-wise train-test on all four datasets (10 seeds, `results/polygon_test_summary.csv`)
| Threshold 0.5 | balanced accuracy (20 / 53 features) | false-tea rate (20 / 53) |
|---|---|---|
| All four datasets | 0.920 / 0.922 | 5.3% / 5.2% |
| Dibrugarh | 0.924 / 0.925 | |
| Darjeeling | 0.894 / 0.895 | |
| Nilgiris | 0.926 / 0.927 | |
| Coffee (test polygons) | | 5.8% / 4.7% |
| Other non-tea (test polygons) | | 2.9% / 2.1% |
At 0.8, tea recall falls from 0.89 to 0.66 (all four, 20 features). This split is optimistic (see methods).

## Hard-negative test with the whole polygons held out (`hard_neg_points.csv`)
17 coffee polygons: 8.7% of points called tea (20 features), 7.3% (53). 54 other non-tea polygons: 17.7% / 18.1%.
Known tea (in training): 99.7% called tea.

## LULC v4 (`lulc_v4_by_polygon.csv`)
Share of tea-polygon pixels in plantation (class 13): 0% in all three regions. Trees 67 / 85 / 52%, crops 33 / 10 / 11%,
shrubs 0.1 / 4.7 / 37% (Dibrugarh / Darjeeling / Nilgiris). A crop + tree + plantation mask keeps 99 / 95 / 64% of tea pixels.

## Not done yet
- Hard-negative mining (protocol and scripts are ready; needs the human review step).
- A new tea region with no training polygons; paddy and shrubs next to tea; a second coffee area.
- The district-area check with a LULC v4 mask.
