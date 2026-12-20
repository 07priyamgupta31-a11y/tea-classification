"""Train/test splits that keep whole blocks (or whole polygons) together."""
import numpy as np
import pandas as pd


def group_key(df, region_col="region", block_col="block"):
    return df[region_col].astype(str) + "_" + df[block_col].astype(str)


def block_splits(df, n_splits=20, test_frac=0.3, seed0=1, region_col="region",
                 block_col="block", label_col="class", max_tries=200):
    """Yield (train_idx, test_idx, tries). ~test_frac of the blocks in EACH region are held out.
    All rows (all years) of a block stay together. A draw is repeated if any region's test
    set lacks tea or non-tea, so balanced accuracy is always defined."""
    keys = group_key(df, region_col, block_col).to_numpy()
    regions = df[region_col].to_numpy()
    labels = df[label_col].to_numpy()
    blocks = {r: np.unique(keys[regions == r]) for r in np.unique(regions)}
    for i in range(n_splits):
        for tries in range(1, max_tries + 1):
            rng = np.random.RandomState(seed0 + i + 1000 * (tries - 1))
            test_blocks = []
            for r, b in blocks.items():
                n = max(1, int(round(len(b) * test_frac)))
                test_blocks += list(rng.permutation(b)[:n])
            is_test = np.isin(keys, test_blocks)
            ok = all(len(np.unique(labels[is_test & (regions == r)])) == 2 for r in blocks)
            if ok:
                break
        yield np.where(~is_test)[0], np.where(is_test)[0], tries


def polygon_splits(df, n_splits=10, train_frac=0.7, seed0=1, uid_col="uid",
                   strat_cols=("region", "class")):
    """Whole-polygon split, stratified by region x class (more optimistic than block splits)."""
    strat = df[list(strat_cols)].astype(str).agg("_".join, axis=1)
    for i in range(n_splits):
        rng = np.random.RandomState(seed0 + i)
        train_uids = []
        for g in np.unique(strat):
            u = np.unique(df.loc[strat == g, uid_col])
            n = int(round(len(u) * train_frac))
            train_uids += list(rng.permutation(u)[:n])
        is_train = df[uid_col].isin(train_uids).to_numpy()
        yield np.where(is_train)[0], np.where(~is_train)[0]
