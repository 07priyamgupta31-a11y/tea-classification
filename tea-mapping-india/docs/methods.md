# Methods

## Task and data
Binary tea / non-tea classification at 10 m from Sentinel-2 (Cloud Score+ mask, cs_cdf >= 0.6), Sentinel-1 (IW, VV and VH),
ETH canopy height (2020) and harmonic fits. Labels are polygons hand-drawn in QGIS in three regions:
Dibrugarh (Assam valley), Darjeeling (hills, with nearby areas) and Nilgiris / Munnar / Anamalai (Western Ghats).

| Region | non-tea / tea polygons |
|---|---|
| Dibrugarh | 50 / 56 |
| Darjeeling | 49 / 50 |
| Nilgiris | 53 / 52 |
| Hard negatives (non-tea only) | 71 (17 coffee in Coorg, cell 75_12) |

## Features (53 candidates, 20 selected)
32 set-B features (Sentinel-2 medians and indices, NDVI percentiles and bimonthly medians, B8 texture, Sentinel-1 statistics,
canopy height) + 21 harmonic coefficients (2-harmonic fit of NDVI, VH, VV per pixel: c, a1, b1, a2, b2, amp1, rmse).
`NDVI_p50` equals `NDVI`, so 52 are distinct. The 20 selected features are in `src/tea_mapping/features.py`.
No elevation, slope or embeddings (terrain acted as a region shortcut; embeddings did not help in the first test).

## Sampling and model
About 30 random points per polygon (fixed seed 42, so points are identical across years). Random Forest, 200 trees
(Earth Engine `smileRandomForest`, or scikit-learn offline). Probability output; a point is called tea at probability >= 0.5 unless stated.

## Splits (the part that decides how much to trust a number)
- **Blocks (default, strict):** whole ~5 km blocks held out, about 30% per region; all years of a block stay together; a draw is repeated if a region's test set lacks a class.
- **Polygons (optimistic):** whole polygons held out, stratified by region x class. Neighbouring polygons can fall on both sides, so scores are higher (about +0.01 to +0.03).
- **Cells (hard negatives):** whole 1-degree cells held out for the mining experiment.
- A polygon or block is never in both train and test.

## Metric
Balanced accuracy = mean of tea recall and non-tea recall. F1 is not used because the test tea share varies.
Hard-negative polygons have no tea class, so only the false-tea rate (non-tea points called tea) is defined for them.

## Known limits
- Most 5 km blocks contain a single class (Dibrugarh 37 of 41, Nilgiris 21 of 29), so block scores partly measure whether an area looks like tea-type land. In test blocks that hold both classes, balanced accuracy is about 0.88.
- Darjeeling has 8 blocks; each block split tests 2 of them.
- Features are for 2023 (the multi-year pool was used offline). The selected 20 features are not a unique set: two splits' own selections overlap by a Jaccard of 0.69.
- Tea does not transfer to a region with no local polygons (earlier test: balanced accuracy 0.51 to 0.79 without local data).
- The district-area check (classified vs reported tea area) over-called tea 2.5x and 5.9x at p >= 0.5 and used an ESA WorldCover mask, not LULC v4; it was not redone.
