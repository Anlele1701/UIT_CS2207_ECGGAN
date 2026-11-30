import os
import csv

import numpy as np
from sklearn import metrics

# Convention for every method in the extension: label 1 = abnormal (the class to screen for),
# score = higher means more abnormal. The raw data stores Y[:, 0] = 1 for normal ECGs.

PREDICTION_COLUMNS = ["file_id", "class_id", "label", "score", "split"]


def to_abnormal_label(normal_flag):
    return 1 - np.asarray(normal_flag).astype(int)


def best_f1_threshold(y, score):
    precs, recs, thrs = metrics.precision_recall_curve(y, score)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1s = 2 * precs * recs / (precs + recs)
    f1s = np.nan_to_num(f1s[:-1])
    best = int(np.argmax(f1s))
    return float(thrs[best]), float(f1s[best])


def metrics_at_threshold(y, score, thr):
    y = np.asarray(y)
    pred = (np.asarray(score) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return prec, rec, f1


def safe_auc(y, score):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(metrics.roc_auc_score(y, score))


def evaluate_val_test(val, test):
    # val/test: dict with "label" and "score". Threshold is tuned on val (best F1) and applied to test.
    thr, val_f1 = best_f1_threshold(val["label"], val["score"])
    prec, rec, f1 = metrics_at_threshold(test["label"], test["score"], thr)
    return {
        "val_auc": safe_auc(val["label"], val["score"]),
        "val_f1": val_f1,
        "threshold": thr,
        "test_auc": safe_auc(test["label"], test["score"]),
        "test_precision": prec,
        "test_recall": rec,
        "test_f1": f1,
    }


def write_predictions(path, splits):
    # splits: {"val": {"file_id", "class_id", "label", "score"}, "test": {...}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".part"
    with open(tmp_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(PREDICTION_COLUMNS)
        for split, data in splits.items():
            for file_id, class_id, label, score in zip(data["file_id"], data["class_id"], data["label"], data["score"]):
                writer.writerow([int(file_id), int(class_id), int(label), float(score), split])
    os.replace(tmp_path, path)


def fold_name(val_fold, test_fold):
    return "fold_val={}_test={}".format(val_fold, test_fold)


def predictions_path(results_dir, method, val_fold, test_fold):
    return os.path.join(results_dir, method, fold_name(val_fold, test_fold), "predictions.csv")
