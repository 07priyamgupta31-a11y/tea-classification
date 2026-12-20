"""Parse and summarise CSVs exported from the Earth Engine scripts in gee/.

The count tables look like  {dibrugarh|1|7=123.0, nilgiris|0|2=45.0, ...}
(dataset | true class | probability bin 0-9).  Bin b means probability in [b/10, (b+1)/10).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

_PAIR = re.compile(r"([^{},=]+)=([-+\d.eE]+)")


def parse_counts(text):
    """'{a|0|3=5.0, b|1|9=2.0}' -> {('a','0','3'): 5.0, ('b','1','9'): 2.0}"""
    return {tuple(k.strip().split("|")): float(v) for k, v in _PAIR.findall(str(text))}


def _tally(counts, datasets, true_class, threshold):
    """(points called tea, total points) for a set of datasets and a true class."""
    b = int(round(threshold * 10))
    called = total = 0.0
    for (ds, cls, bn), v in counts.items():
        if ds in datasets and int(cls) == true_class:
            total += v
            if int(bn) >= b:
                called += v
    return called, total


DATASETS = ["dibrugarh", "darjeeling", "nilgiris", "hardneg_coffee", "hardneg_other"]
REPORT_SETS = {
    "all_four": DATASETS,
    "three_regions": ["dibrugarh", "darjeeling", "nilgiris"],
    "dibrugarh": ["dibrugarh"], "darjeeling": ["darjeeling"], "nilgiris": ["nilgiris"],
    "coffee": ["hardneg_coffee"], "other_nontea": ["hardneg_other"],
    "hardneg_all": ["hardneg_coffee", "hardneg_other"],
}


def summarise_polygon_test(path, thresholds=(0.5, 0.8)):
    """Per seed, arm, threshold and dataset-set: balanced accuracy, recalls, false-tea rate."""
    d = pd.read_csv(path)
    rows = []
    for _, r in d.iterrows():
        c = parse_counts(r["counts"])
        for thr in thresholds:
            for name, ds in REPORT_SETS.items():
                tc, tt = _tally(c, ds, 1, thr)
                fc, ft = _tally(c, ds, 0, thr)
                rows.append(dict(seed=r["seed"], arm=r["arm"], threshold=thr, dataset=name,
                                 tea_recall=tc / tt if tt else np.nan,
                                 nontea_recall=1 - fc / ft if ft else np.nan,
                                 n_tea=tt, n_nontea=ft))
    o = pd.DataFrame(rows)
    o["balanced_acc"] = (o.tea_recall + o.nontea_recall) / 2
    o["false_tea"] = 1 - o.nontea_recall
    return o


def aggregate(o):
    return (o.groupby(["threshold", "dataset", "arm"])
              .agg(balanced_acc=("balanced_acc", "mean"), ba_sd=("balanced_acc", "std"),
                   tea_recall=("tea_recall", "mean"), nontea_recall=("nontea_recall", "mean"),
                   false_tea=("false_tea", "mean"), test_tea_pts=("n_tea", "mean"),
                   test_nontea_pts=("n_nontea", "mean"))
              .round(4).reset_index())


def problem_areas(path, coffee_cell="75_12", thr=0.5):
    """Per-polygon false-tea table from hard_neg_points.csv (one row per sampled point)."""
    d = pd.read_csv(path)
    h = d[d["group"] == "hard_negative"].copy()
    g = h.groupby("hn_id")
    t = g.agg(cell=("cell", "first"), points=("p20", "size"),
              mean_p20=("p20", "mean"), share_tea20=("p20", lambda x: (x >= thr).mean()),
              share_tea20_ge08=("p20", lambda x: (x >= 0.8).mean()),
              mean_p53=("p53", "mean"), share_tea53=("p53", lambda x: (x >= thr).mean()))
    t["is_coffee_cell"] = t["cell"] == coffee_cell
    return t.sort_values("share_tea20", ascending=False).reset_index().round(3)


def cell_table(poly_table):
    c = (poly_table.groupby("cell")
         .agg(polygons=("hn_id", "size"), mean_share_tea20=("share_tea20", "mean"),
              polygons_ge_half=("share_tea20", lambda x: (x >= 0.5).sum()),
              mean_p20=("mean_p20", "mean")).round(3))
    return c.sort_values("mean_share_tea20", ascending=False).reset_index()


def propose_cells(cell_df, coffee_cell="75_12", mine_threshold=0.25):
    """Mining cells = where the classifier is clearly wrong; all other cells (and coffee) stay as a clean test."""
    mine = cell_df[(cell_df.mean_share_tea20 >= mine_threshold) & (cell_df.cell != coffee_cell)].cell.tolist()
    test = [c for c in cell_df.cell if c not in mine]
    return mine, test


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("polygon-test"); a.add_argument("csv"); a.add_argument("--out", default="results")
    b = sub.add_parser("problem-areas"); b.add_argument("csv"); b.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True, parents=True)
    if args.cmd == "polygon-test":
        o = summarise_polygon_test(args.csv)
        o.to_csv(out / "polygon_test_per_seed.csv", index=False)
        agg = aggregate(o); agg.to_csv(out / "polygon_test_summary.csv", index=False)
        print(agg.to_string(index=False))
    else:
        t = problem_areas(args.csv); t.to_csv(out / "problem_areas_by_polygon.csv", index=False)
        c = cell_table(t); c.to_csv(out / "problem_areas_by_cell.csv", index=False)
        mine, test = propose_cells(c)
        print(c.to_string(index=False)); print("\nproposed MINE_CELLS:", mine); print("proposed TEST_CELLS:", test)


if __name__ == "__main__":
    main()
