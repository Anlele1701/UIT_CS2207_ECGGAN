import os
import glob
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.contingency_tables import mcnemar

DISEASES = {2: "AF", 3: "I-AVB", 4: "LBBB", 5: "RBBB", 6: "PAC", 7: "PVC", 8: "STD", 9: "STE"}
METHOD_ORDER = ["ECGGAN-12", "ECGGAN-1", "Recon-1", "CNN1D-1", "Recon-12"]
COMPARISONS = [("ECGGAN-12", "ECGGAN-1"), ("ECGGAN-1", "CNN1D-1"), ("ECGGAN-1", "Recon-1")]


def load_predictions(results_dir):
    frames = []
    for path in glob.glob(os.path.join(results_dir, "*", "fold_*", "predictions.csv")):
        df = pd.read_csv(path)
        df["method"] = path.split(os.sep)[-3]
        df["fold"] = path.split(os.sep)[-2]
        frames.append(df)
    if not frames:
        raise SystemExit("no predictions found in " + results_dir)
    return pd.concat(frames, ignore_index=True)


def screen_test_set(df, specificity):
    # Per method and fold: the threshold lets `specificity` of the val normals through, then it is applied to test.
    rows = []
    for (method, fold), g in df.groupby(["method", "fold"]):
        val_normal = g[(g.split == "val") & (g.label == 0)].score.values
        thr = np.quantile(val_normal, specificity)
        test = g[g.split == "test"].copy()
        test["flagged"] = (test.score > thr).astype(int)
        test["threshold"] = thr
        rows.append(test)
    return pd.concat(rows, ignore_index=True)


def wilson(k, n):
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return lo, hi


def per_method_table(test):
    rows = []
    for method, g in test.groupby("method"):
        normal = g[g.label == 0]
        k, n = int((normal.flagged == 0).sum()), len(normal)
        lo, hi = wilson(k, n)
        rows.append({"method": method, "group": "Normal (specificity)", "n": n, "hits": k, "rate": k / n,
                     "ci_low": lo, "ci_high": hi})
        for class_id, name in DISEASES.items():
            d = g[g.class_id == class_id]
            k, n = int(d.flagged.sum()), len(d)
            if n == 0:
                continue
            lo, hi = wilson(k, n)
            rows.append({"method": method, "group": name, "n": n, "hits": k, "rate": k / n, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def paired_test(test, method_a, method_b, class_id):
    a = test[(test.method == method_a) & (test.class_id == class_id)].set_index("file_id").flagged
    b = test[(test.method == method_b) & (test.class_id == class_id)].set_index("file_id").flagged
    both = a.to_frame("a").join(b.to_frame("b"), how="inner")
    table = [[int(((both.a == 1) & (both.b == 1)).sum()), int(((both.a == 1) & (both.b == 0)).sum())],
             [int(((both.a == 0) & (both.b == 1)).sum()), int(((both.a == 0) & (both.b == 0)).sum())]]
    p = mcnemar(table, exact=True).pvalue if table[0][1] + table[1][0] > 0 else 1.0
    return len(both), both.a.mean(), both.b.mean(), table[0][1], table[1][0], p


def screening_verdict(sens_12, sens_1, p, good):
    if sens_1 >= good and not (p < 0.05 and sens_12 > sens_1):
        return "screenable with lead I"
    if p < 0.05 and sens_12 > sens_1 and sens_12 >= good:
        return "needs 12-lead"
    return "inconclusive"


def comparison_table(test, good):
    rows = []
    methods = set(test.method)
    for method_a, method_b in COMPARISONS:
        if method_a not in methods or method_b not in methods:
            continue
        for class_id, name in DISEASES.items():
            n, sens_a, sens_b, only_a, only_b, p = paired_test(test, method_a, method_b, class_id)
            if n == 0:
                continue
            row = {"comparison": "A={} vs B={}".format(method_a, method_b), "disease": name, "n": n,
                   "sens_A": sens_a, "sens_B": sens_b, "drop_A_minus_B": sens_a - sens_b,
                   "only_A_flags": only_a, "only_B_flags": only_b, "mcnemar_p": p, "verdict": ""}
            if (method_a, method_b) == ("ECGGAN-12", "ECGGAN-1"):
                row["verdict"] = screening_verdict(sens_a, sens_b, p, good)
            rows.append(row)
    return pd.DataFrame(rows)


def forest_plot(table, path, specificity):
    methods = [m for m in METHOD_ORDER if m in set(table.method)]
    groups = list(DISEASES.values())
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(groups) + 1.5))
    offsets = np.linspace(-0.3, 0.3, len(methods)) if len(methods) > 1 else [0]
    for offset, method in zip(offsets, methods):
        t = table[table.method == method].set_index("group").reindex(groups)
        y = np.arange(len(groups)) + offset
        ax.errorbar(t.rate, y, xerr=[t.rate - t.ci_low, t.ci_high - t.rate], fmt="o", capsize=3, label=method)
    ax.axvline(1 - specificity, color="grey", linestyle=":", label="false-alarm rate on normals")
    ax.set_yticks(np.arange(len(groups)))
    ax.set_yticklabels(groups)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Sensitivity at {:.0%} specificity (95% Wilson CI)".format(specificity))
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--specificity", type=float, default=0.9)
    parser.add_argument("--good", type=float, default=0.8)  # sensitivity that counts as "detects well"
    args = parser.parse_args()

    df = load_predictions(args.results_dir)
    test = screen_test_set(df, args.specificity)

    # keep only ECGs that every method scored (ecgClassifierModel skips ECGs whose beats cannot be cut)
    common = set.intersection(*[set(g.file_id) for _, g in test.groupby("method")])
    test = test[test.file_id.isin(common)]
    folds = test.groupby("method").fold.nunique().to_dict()
    print("test ECGs scored by every method:", len(common), "| folds per method:", folds)

    sens = per_method_table(test)
    comp = comparison_table(test, args.good)

    sens.to_csv(os.path.join(args.results_dir, "per_disease_sensitivity.csv"), index=False)
    comp.to_csv(os.path.join(args.results_dir, "per_disease_comparison.csv"), index=False)
    forest_plot(sens, os.path.join(args.results_dir, "per_disease_forest.png"), args.specificity)

    wide = sens.assign(cell=sens.apply(lambda r: "{:.2f} [{:.2f}, {:.2f}]".format(r.rate, r.ci_low, r.ci_high), axis=1))
    wide = wide.pivot(index="group", columns="method", values="cell")
    wide = wide.reindex(["Normal (specificity)"] + list(DISEASES.values()))
    wide = wide[[m for m in METHOD_ORDER if m in wide.columns]]
    with open(os.path.join(args.results_dir, "per_disease_tables.md"), "w") as f:
        f.write("Sensitivity per disease at {:.0%} specificity on val normals, pooled over test folds ({} ECGs)\n\n"
                .format(args.specificity, len(common)))
        f.write(wide.to_markdown() + "\n\n")
        f.write(comp.to_markdown(index=False, floatfmt=".3f") + "\n")
    print(wide.to_string())
    print(comp.to_string(index=False))
