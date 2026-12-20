"""Backward feature elimination with nested block splits (Python replication of the offline analysis).

Per outer split: hold out test blocks (never used for choosing); split the rest into train and
validation blocks; rank features by forest importance, refit and drop the least important one at a
time; score chosen sizes on the validation blocks with 200 trees. Then apply the one-standard-error
rule to pick the smallest size within one SE of the best.

python -m tea_mapping.select_features --pool data/raw/tea_pool_v3.csv --n-splits 20
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .features import ALL_52
from .metrics import balanced_accuracy
from .splits import block_splits

SIZES = [52, 44, 38, 29, 23, 20, 17, 14, 10, 8, 6, 2]


def _fit(df, idx, feats, trees):
    clf = RandomForestClassifier(n_estimators=trees, random_state=42, n_jobs=-1)
    clf.fit(df.loc[idx, feats], df.loc[idx, "class"])
    return clf


def eliminate(df, train_idx, feats, rank_trees=100, rank_frac=0.2, seed=0):
    """Return {size: feature list}. Importance is recomputed after every drop (on a row subsample)."""
    rng = np.random.RandomState(seed)
    sub = rng.choice(train_idx, size=max(200, int(len(train_idx) * rank_frac)), replace=False)
    kept, sets = list(feats), {}
    while len(kept) >= min(SIZES):
        if len(kept) in SIZES:
            sets[len(kept)] = list(kept)
        imp = _fit(df, sub, kept, rank_trees).feature_importances_
        kept.pop(int(np.argmin(imp)))
    return sets


def curve(pool_csv, n_splits=20, trees=200, test_frac=0.3, val_frac=0.3):
    df = pd.read_csv(pool_csv).dropna(subset=ALL_52).reset_index(drop=True)
    rows, sets_out = [], []
    for i, (dev, test, _) in enumerate(block_splits(df, n_splits=n_splits, test_frac=test_frac, seed0=1)):
        dev_df = df.loc[dev].reset_index(drop=False)           # keep original index in column 'index'
        tr_i, va_i, _ = next(block_splits(dev_df, n_splits=1, test_frac=val_frac, seed0=100 + i))
        tr, va = dev_df.loc[tr_i, "index"].to_numpy(), dev_df.loc[va_i, "index"].to_numpy()
        sets = eliminate(df, tr, ALL_52, seed=i)
        for k, feats in sets.items():
            clf = _fit(df, tr, feats, trees)
            for part, idx in (("validation", va), ("test", test)):
                pred = clf.predict(df.loc[idx, feats])
                t = df.loc[idx].assign(pred=pred)
                for scope, g in [("all", t)] + list(t.groupby("region")):
                    rows.append(dict(split=i + 1, size=k, part=part, scope=scope,
                                     balanced_acc=balanced_accuracy(g["class"], g["pred"])))
            sets_out.append(dict(split=i + 1, size=k, features=" ".join(feats)))
    return pd.DataFrame(rows), pd.DataFrame(sets_out)


def one_se_choice(curve_df, scopes=("dibrugarh", "nilgiris"), part="validation"):
    """Smallest size within one SE of the best mean validation BA (largest over the given scopes)."""
    chosen = {}
    for sc in scopes:
        g = (curve_df[(curve_df.part == part) & (curve_df.scope == sc)]
             .groupby("size").balanced_acc.agg(["mean", "sem"]).sort_index())
        best = g["mean"].idxmax()
        cutoff = g.loc[best, "mean"] - g.loc[best, "sem"]
        chosen[sc] = int(g[g["mean"] >= cutoff].index.min())
    return chosen, max(chosen.values())


def consensus(sets_df, size, top=None):
    """Features chosen most often over splits at a given size."""
    s = sets_df[sets_df["size"] == size]
    counts = pd.Series(" ".join(s.features).split()).value_counts()
    return counts.head(top or size)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--n-splits", type=int, default=20)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    c, s = curve(a.pool, a.n_splits)
    c.to_csv(out / "elimination_curve_per_split.csv", index=False)
    s.to_csv(out / "elimination_sets_per_split.csv", index=False)
    chosen, size = one_se_choice(c)
    print("one-SE size per scope:", chosen, "-> use", size)
    print(consensus(s, size).to_string())


if __name__ == "__main__":
    main()
