.PHONY: install test summaries problem-areas offline-eval offline-select
install:
	pip install -r requirements.txt && pip install -e .
test:
	python -m pytest -q
# regenerate the tables in results/ from the exported Earth Engine CSVs (no model training)
summaries:
	python -m tea_mapping.gee_outputs polygon-test data/raw/all_datasets_polygon_test_seeds_1_to_10.csv --out results
problem-areas:
	python -m tea_mapping.gee_outputs problem-areas data/raw/hard_neg_points.csv --out results
# offline replications (train models; take minutes)
offline-eval:
	python -m tea_mapping.evaluate --pool data/raw/tea_pool_v3.csv --features selected20 --n-splits 20
offline-select:
	python -m tea_mapping.select_features --pool data/raw/tea_pool_v3.csv --n-splits 20
