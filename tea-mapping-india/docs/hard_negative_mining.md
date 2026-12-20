# Hard-negative mining protocol

**Goal:** lower the false-tea rate by adding non-tea examples from the places where the classifier is still wrong.

**What can and cannot be automated.** The classifier can *find* suspicious places. It cannot *label* them:
in tea districts, a high tea probability outside a labelled polygon is often real, unlabelled tea. Adding such points as non-tea would
teach the model the wrong thing. So every candidate in a tea region needs a human verdict.

## 1. Where is the model wrong now?
```
make problem-areas        # -> results/problem_areas_by_polygon.csv, results/problem_areas_by_cell.csv
```
From `hard_neg_points.csv` (71 polygons, model trained without them): 4 cells hold the worst polygons
(`74_33`, `85_21`, `76_31`, `75_30`: 15 polygons, mean share of points called tea 0.27 to 0.93). The proposed split:

- **MINE_CELLS** = `74_33, 85_21, 76_31, 75_30` (mine here, then train on the reviewed results).
- **TEST_CELLS** = all other cells including coffee `75_12` (never mined, never trained on: the honest test).

Before using a cell for mining, confirm that no tea grows in it (Himachal has some tea around Kangra, cell `76_32`, which is kept as a test cell).
Within the three labelled regions the largest in-region error is Darjeeling (false-tea rate about 10% in the polygon test); its location is found by in-region mining.

## 2. Mine candidates (GEE)
`gee/09_mine_candidates.js` trains on the tea pool + hard negatives outside TEST_CELLS, scores random vegetated pixels (LULC v4
classes 5, 6, 8-13) in each zone, excludes all labelled polygons, and exports points with p >= 0.6, one CSV per zone:
- `no_tea` zones = the MINE_CELLS (still glance at them).
- `in_region` zones = each labelled region plus 10 km (**review is mandatory**).

## 3. Make the review file
```
python -m tea_mapping.mining make-review data/review/mining_points_*.csv --per-zone 60 --min-dist-m 500
```
Writes `data/review/candidates.geojson`: 100 m circles of the highest-probability points, at least 500 m apart, `verdict` empty.

## 4. Review (human step)
Open the GeoJSON in QGIS on recent high-resolution imagery. Set `verdict` to:
- `nontea` — you are sure there is no tea (forest, orchard, paddy, shrub, plantation of another crop, built-up edge...)
- `tea` — it is tea after all (a missing positive; it can be added as tea later)
- `unsure` — leave it out. Never guess.
```
python -m tea_mapping.mining summarise-review data/review/candidates.geojson
```
Suggested budget: 60 candidates per zone, about 420 in total. Write down who reviewed and when.

## 5. Build the pool and compare
1. Upload the reviewed GeoJSON as an Earth Engine asset (`mined_candidates`).
2. `gee/06_hard_neg_pool.js` with `HARD_NEG = .../mined_candidates`, `ID_FIELD = 'cand_id'`, `VERDICT_FILTER = 'nontea'`, `OUT_ASSET = .../mined_pool`.
3. `gee/10_mining_retrain_eval.js`: baseline vs mined arm, 10 seeds, same test set.
4. `python -m tea_mapping.mining_eval <csv>`.

## 6. Decision rule (set before running)
Mining helped if, over the 10 paired seeds, (a) false-tea on `hn_test_other` and `hn_test_coffee` falls, and (b) balanced accuracy on the three tea regions
does not fall by more than 0.005. Report both even if mining does not help.

## Leakage rules
- Test cells are excluded from mining and from training. Mined rows that fall in a held-out block are dropped (never trained on, never tested on).
- Mined candidates are selected by a model that saw the tea regions' labels, so mining slightly favours the held-out blocks of those regions; keep the tea-region test as a check, not as the headline.
- Do not re-mine after seeing test results; if you do, create a new, untouched test set.
