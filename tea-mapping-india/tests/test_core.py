import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tea_mapping import features, gee_outputs, mining
from tea_mapping.metrics import balanced_accuracy
from tea_mapping.splits import block_splits, polygon_splits

ROOT = Path(__file__).resolve().parents[1]


def toy_pool(n_blocks=12, per_block=20, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for region in ("a", "b", "c"):
        for b in range(n_blocks):
            for j in range(per_block):
                rows.append(dict(region=region, block=f"{b}_{b}", uid=f"{region}_{b}_{j // 5}",
                                 year=2023, **{"class": int(rng.rand() < 0.5)}))
    return pd.DataFrame(rows)


def test_feature_lists():
    assert len(features.ALL_53) == 53 and len(features.ALL_52) == 52
    assert set(features.SELECTED_20) <= set(features.ALL_52)


def test_balanced_accuracy():
    assert balanced_accuracy([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.75)
    assert np.isnan(balanced_accuracy([1, 1], [1, 1]))


def test_block_splits_keep_blocks_together_and_both_classes():
    df = toy_pool()
    for tr, te, _ in block_splits(df, n_splits=5):
        assert set(tr).isdisjoint(te) and len(tr) + len(te) == len(df)
        key = df.region + "_" + df.block
        assert set(key[tr]).isdisjoint(set(key[te]))
        for r in ("a", "b", "c"):
            assert df.loc[te][df.loc[te].region == r]["class"].nunique() == 2


def test_block_splits_all_years_stay_together():
    df = pd.concat([toy_pool().assign(year=y) for y in (2021, 2022, 2023)], ignore_index=True)
    for tr, te, _ in block_splits(df, n_splits=3):
        key = df.region + "_" + df.block
        assert set(key[tr]).isdisjoint(set(key[te]))


def test_polygon_splits_no_polygon_in_both():
    df = toy_pool()
    for tr, te in polygon_splits(df, n_splits=5):
        assert set(df.uid[tr]).isdisjoint(set(df.uid[te]))


def test_parse_counts():
    c = gee_outputs.parse_counts("{dibrugarh|1|7=10.0, hardneg_coffee|0|2=5.0}")
    assert c[("dibrugarh", "1", "7")] == 10.0 and c[("hardneg_coffee", "0", "2")] == 5.0


def test_threshold_tally():
    c = {("x", "0", "4"): 6.0, ("x", "0", "5"): 3.0, ("x", "0", "9"): 1.0}
    assert gee_outputs._tally(c, ["x"], 0, 0.5) == (4.0, 10.0)
    assert gee_outputs._tally(c, ["x"], 0, 0.8) == (1.0, 10.0)


def test_thin_and_circle():
    df = pd.DataFrame({"zone": ["z"] * 4, "mode": "no_tea", "p": [0.9, 0.85, 0.8, 0.7],
                       "lon": [76.0, 76.0001, 76.1, 76.2], "lat": [31.0] * 4, "lulc": 6})
    out = mining.thin(df, per_zone=10, min_dist_m=500)
    assert len(out) == 3 and out.iloc[0].p == 0.9      # second point is ~10 m from the first
    ring = mining.circle(76.0, 31.0, 100)[0]
    assert ring[0] == ring[-1] and len(ring) == 25
    d = mining.haversine_m(76.0, 31.0, ring[3][0], ring[3][1])
    assert 95 < d < 105


def test_review_summary(tmp_path):
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"cand_id": "c1", "zone": "z", "mode": "m", "verdict": "nontea"}, "geometry": None},
        {"type": "Feature", "properties": {"cand_id": "c2", "zone": "z", "mode": "m", "verdict": ""}, "geometry": None}]}
    p = tmp_path / "r.geojson"; json.dump(gj, open(p, "w"))
    t = mining.summarise_review(p)
    assert t.loc[("z", "m"), "nontea"] == 1 and t.loc[("z", "m"), "unreviewed"] == 1


def test_reproduces_reported_polygon_test_numbers():
    o = gee_outputs.summarise_polygon_test(ROOT / "data/raw/all_datasets_polygon_test_seeds_1_to_10.csv")
    a = gee_outputs.aggregate(o)
    row = a[(a.threshold == 0.5) & (a.dataset == "all_four") & (a.arm == "f20")].iloc[0]
    assert row.balanced_acc == pytest.approx(0.920, abs=0.001)
    row = a[(a.threshold == 0.8) & (a.dataset == "all_four") & (a.arm == "f20")].iloc[0]
    assert row.tea_recall == pytest.approx(0.661, abs=0.002)


def test_pool_columns_match_feature_list():
    cols = pd.read_csv(ROOT / "data/raw/tea_pool_v3.csv", nrows=2).columns
    assert set(features.ALL_53) <= set(cols)
    assert not set(features.ALL_53) & {"class", "region", "block", "uid"}


def test_mining_eval_paired_comparison(tmp_path):
    from tea_mapping import mining_eval
    rows = []
    for seed in (1, 2):
        for arm, fp in (("baseline", 6), ("mined", 2)):
            counts = ("{dibrugarh|1|9=90.0, dibrugarh|1|2=10.0, dibrugarh|0|1=95.0, dibrugarh|0|8=5.0, "
                      f"hn_test_other|0|1={100 - fp}.0, hn_test_other|0|7={fp}.0}}")
            rows.append(dict(seed=seed, arm=arm, train_rows=1, test_rows=1, counts=counts))
    p = tmp_path / "x.csv"; pd.DataFrame(rows).to_csv(p, index=False)
    s = mining_eval.compare(mining_eval.per_seed(p))
    r = s[(s.threshold == 0.5) & (s.dataset == "hn_test_other")].iloc[0]
    assert r.false_tea_baseline == pytest.approx(0.06) and r.false_tea_mined == pytest.approx(0.02)
    assert r.false_tea_seeds_mined_better == 2
