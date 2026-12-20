"""Offline combined-model evaluation on an exported pool CSV (Python replication of gee/04).

python -m tea_mapping.evaluate --pool data/raw/tea_pool_v3.csv --features selected20 --n-splits 20
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .features import ALL_52, ALL_53, SELECTED_20
from .metrics import balanced_accuracy, recalls
from .splits import block_splits

FEATURE_SETS = {"all53": ALL_53, "all52": ALL_52, "selected20": SELECTED_20}


def run(pool_csv, feature_set="selected20", n_splits=20, trees=200, threshold=0.5, seed0=1):
    df = pd.read_csv(pool_csv).dropna(subset=FEATURE_SETS[feature_set]).reset_index(drop=True)
    feats = FEATURE_SETS[feature_set]
    rows = []
    for i, (tr, te, tries) in enumerate(block_splits(df, n_splits=n_splits, seed0=seed0)):
        clf = RandomForestClassifier(n_estimators=trees, random_state=42, n_jobs=-1)
        clf.fit(df.loc[tr, feats], df.loc[tr, "class"])
        proba = clf.predict_proba(df.loc[te, feats])[:, 1]
        t = df.loc[te].assign(pred=(proba >= threshold).astype(int))
        for scope, sub in [("all", t)] + [(r, g) for r, g in t.groupby("region")]:
            tea, non = recalls(sub["class"], sub["pred"])
            rows.append(dict(split=i + 1, redraws=tries - 1, features=feature_set, scope=scope,
                             balanced_acc=balanced_accuracy(sub["class"], sub["pred"]),
                             tea_recall=tea, nontea_recall=non, test_points=len(sub),
                             test_blocks=sub["block"].nunique()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="selected20")
    ap.add_argument("--n-splits", type=int, default=20)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--out", default="results/combined_offline.csv")
    a = ap.parse_args()
    res = run(a.pool, a.features, a.n_splits, a.trees)
    Path(a.out).parent.mkdir(exist_ok=True, parents=True)
    res.to_csv(a.out, index=False)
    print(res.groupby("scope").balanced_acc.agg(["mean", "std", "min", "max"]).round(3))


if __name__ == "__main__":
    main()
