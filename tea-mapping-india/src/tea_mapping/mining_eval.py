"""Summarise gee/10_mining_retrain_eval.js: did hard-negative mining help, and at what cost?

python -m tea_mapping.mining_eval data/raw/mining_retrain_eval_seeds_1_to_10.csv
"""
import argparse

import numpy as np
import pandas as pd

from .gee_outputs import _tally, parse_counts

TEA_REGIONS = ["dibrugarh", "darjeeling", "nilgiris"]
HN_SETS = {"hn_test_coffee": ["hn_test_coffee"], "hn_test_other": ["hn_test_other"],
           "hn_test_all": ["hn_test_coffee", "hn_test_other"]}


def per_seed(path, thresholds=(0.5, 0.8)):
    d = pd.read_csv(path)
    rows = []
    for _, r in d.iterrows():
        c = parse_counts(r["counts"])
        for thr in thresholds:
            for name, ds in {"three_regions": TEA_REGIONS, **{k: [k] for k in TEA_REGIONS}}.items():
                tc, tt = _tally(c, ds, 1, thr); fc, ft = _tally(c, ds, 0, thr)
                tea, non = (tc / tt if tt else np.nan), (1 - fc / ft if ft else np.nan)
                rows.append(dict(seed=r.seed, arm=r.arm, threshold=thr, dataset=name,
                                 balanced_acc=(tea + non) / 2, tea_recall=tea, false_tea=1 - non))
            for name, ds in HN_SETS.items():
                fc, ft = _tally(c, ds, 0, thr)
                rows.append(dict(seed=r.seed, arm=r.arm, threshold=thr, dataset=name,
                                 balanced_acc=np.nan, tea_recall=np.nan, false_tea=fc / ft if ft else np.nan))
    return pd.DataFrame(rows)


def compare(o):
    """Paired (same seed) difference mined - baseline; negative false_tea = improvement."""
    out = []
    for (thr, ds), g in o.groupby(["threshold", "dataset"]):
        p = g.pivot(index="seed", columns="arm", values=["balanced_acc", "tea_recall", "false_tea"])
        row = dict(threshold=thr, dataset=ds)
        for m in ("balanced_acc", "tea_recall", "false_tea"):
            if p[m].notna().all().all():
                diff = p[m]["mined"] - p[m]["baseline"]
                row.update({f"{m}_baseline": p[m]["baseline"].mean(), f"{m}_mined": p[m]["mined"].mean(),
                            f"{m}_diff": diff.mean(), f"{m}_diff_sem": diff.sem(),
                            f"{m}_seeds_mined_better": int((diff < 0).sum() if m == "false_tea" else (diff > 0).sum())})
        out.append(row)
    return pd.DataFrame(out).round(4)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv"); ap.add_argument("--out", default="results/mining_eval_summary.csv")
    a = ap.parse_args()
    s = compare(per_seed(a.csv))
    s.to_csv(a.out, index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
