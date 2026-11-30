import os
import json
import argparse

import numpy as np

from eval_utils import to_abnormal_label, evaluate_val_test, write_predictions, predictions_path


def residual_matrix_path(gan_folder, dataset, split, checkpoint_epoch, beat_gen_normalize_mode):
    generator_name = "epoch_{}_Generator_model".format(checkpoint_epoch)
    return os.path.join(gan_folder, "{}_{}_ECG_matrix_{{}}_path_5000_{}_gen_{}.npy".format(
        dataset, split, generator_name, beat_gen_normalize_mode))


def load_split(gan_folder, dataset, split, checkpoint_epoch, beat_gen_normalize_mode):
    template = residual_matrix_path(gan_folder, dataset, split, checkpoint_epoch, beat_gen_normalize_mode)
    X = np.load(template.format("X"))
    Y = np.load(template.format("Y"))
    # Anomaly score without the detection module: mean squared residual over leads and time
    score = np.mean(np.square(X.reshape(X.shape[0], -1)), axis=1)
    return {"score": score, "label": to_abnormal_label(Y[:, 0]), "class_id": Y[:, 1], "file_id": Y[:, 2]}


def eval_recon_only(gan_folder, ECG_opt, val_fold, test_fold, results_dir, method, checkpoint_epoch):
    val = load_split(gan_folder, ECG_opt.dataset, "val", checkpoint_epoch, ECG_opt.beat_gen_normalize_mode)
    test = load_split(gan_folder, ECG_opt.dataset, "test", checkpoint_epoch, ECG_opt.beat_gen_normalize_mode)
    result = evaluate_val_test(val, test)

    out_path = predictions_path(results_dir, method, val_fold, test_fold)
    write_predictions(out_path, {"val": val, "test": test})
    with open(os.path.join(os.path.dirname(out_path), "summary.json"), "w") as f:
        json.dump({"selected": result}, f, indent=1)
    print(method, result)
    return result


if __name__ == '__main__':
    from ECG_options import ECG_Options
    from options import Options
    from main import gan_log_folder

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="CPSC")
    parser.add_argument("--num_leads", type=int, default=12)
    parser.add_argument("--val_fold", type=int, required=True)
    parser.add_argument("--test_fold", type=int, required=True)
    parser.add_argument("--checkpoint_epoch", type=int, default=100)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--results_dir", type=str, default="./results")
    args = parser.parse_args()

    opt, ECG_opt = Options(), ECG_Options()
    dataset = args.dataset + ("_leadI" if args.num_leads == 1 and not args.dataset.endswith("_leadI") else "")
    for o in (opt, ECG_opt):
        o.dataset = dataset
        if args.tag is not None:
            o.experiment_date = args.tag
    eval_recon_only(gan_log_folder(opt, args.val_fold, args.test_fold), ECG_opt, args.val_fold, args.test_fold,
                    args.results_dir, "Recon-{}".format(args.num_leads), args.checkpoint_epoch)
