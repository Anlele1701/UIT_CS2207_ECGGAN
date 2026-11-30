import os
import glob
import json
import argparse

import pandas as pd

from eval_utils import safe_auc
from per_disease_analysis import METHOD_ORDER

METRICS = ["test_precision", "test_recall", "test_f1", "test_auc"]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="./results")
    args = parser.parse_args()

    rows = []
    for path in glob.glob(os.path.join(args.results_dir, "*", "fold_*", "summary.json")):
        with open(path) as f:
            selected = json.load(f)["selected"]
        rows.append(dict(method=path.split(os.sep)[-3], fold=path.split(os.sep)[-2],
                         **{m: selected[m] for m in METRICS}))
    per_fold = pd.DataFrame(rows).sort_values(["method", "fold"])
    per_fold.to_csv(os.path.join(args.results_dir, "overall_per_fold.csv"), index=False)

    # pooled AUC over all test predictions; scores of different folds are not calibrated against each other,
    # so the per-fold mean is the main number and the pooled value is only a sanity check
    pooled = {}
    for path in glob.glob(os.path.join(args.results_dir, "*", "fold_*", "predictions.csv")):
        df = pd.read_csv(path)
        pooled.setdefault(path.split(os.sep)[-3], []).append(df[df.split == "test"])
    pooled_auc = {m: safe_auc(pd.concat(v).label, pd.concat(v).score) for m, v in pooled.items()}

    summary = per_fold.groupby("method")[METRICS].agg(["mean", "std"])
    table = pd.DataFrame(index=summary.index)
    for m in METRICS:
        table[m.replace("test_", "")] = ["{:.3f} ± {:.3f}".format(a, b if b == b else 0.0)
                                         for a, b in zip(summary[(m, "mean")], summary[(m, "std")])]
    table["folds"] = per_fold.groupby("method").size()
    table["pooled_auc"] = [round(pooled_auc.get(m, float("nan")), 3) for m in table.index]
    table = table.reindex([m for m in METHOD_ORDER if m in table.index])

    table.to_csv(os.path.join(args.results_dir, "overall_table.csv"))
    with open(os.path.join(args.results_dir, "overall_table.md"), "w") as f:
        f.write("Test metrics (abnormal = positive class, threshold tuned on val F1), mean ± std over folds\n\n")
        f.write(table.to_markdown() + "\n")
    print(table.to_string())
