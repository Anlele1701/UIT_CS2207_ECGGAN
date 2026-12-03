import os
import glob
import json
import argparse

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

from eval_utils import fold_name
from per_disease_analysis import DISEASES

# Localization of the reconstruction residual (gen - ori)^2, the signal the ECGGAN heatmap shows.
# CPSC has no wave-level annotations, so localization is measured indirectly: where in the cardiac cycle
# (phase windows around the R peak) and in which lead the residual of each disease exceeds that of normal ECGs.

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
# samples at 500 Hz relative to the R peak, clipped to the beat: P -220..-60 ms, QRS -50..+60 ms,
# ST +60..+200 ms, T +200..+400 ms (fixed windows, so only an approximation of the true wave boundaries)
PHASES = {"P": (-110, -30), "QRS": (-25, 30), "ST": (30, 100), "T": (100, 200)}
CLASS_NAMES = {1: "Normal", **DISEASES}


def load_generator(num_leads, val_fold, test_fold, checkpoint_epoch, tag, dataset="CPSC"):
    from options import Options
    from model import MyGAN
    from main import gan_log_folder

    opt = Options()
    opt.dataset = dataset + ("_leadI" if num_leads == 1 else "")
    opt.num_leads = num_leads
    if tag is not None:
        opt.experiment_date = tag
    folder = gan_log_folder(opt, val_fold, test_fold)
    model_path_G = os.path.join(folder, "epoch_{}_Generator_model.pkl".format(checkpoint_epoch))
    model_path_D = os.path.join(folder, "epoch_{}_Discriminator_model.pkl".format(checkpoint_epoch))
    return MyGAN(opt, mode="ECG gen", model_path_G=model_path_G, model_path_D=model_path_D), opt.dataset


def reconstruct(gen_model, ecg, normal_flag, beat_gen_normalize_mode):
    # Same call as the detection module (ecgClassifierModel), so the residual is the one the classifier sees.
    from preProcess import get_index_from_recording_12_lead

    split, _, ecg_ll, _ = get_index_from_recording_12_lead(ecg.copy())
    with torch.no_grad():
        ori, gen, *_ = gen_model.gen_ECG_item([ecg.copy(), normal_flag, 0], de_baseline=True,
                                              beat_gen_normalize_mode=beat_gen_normalize_mode)
    length = min(len(ori[0]), len(gen[0]))
    ori = np.stack([np.asarray(x[:length], dtype=np.float32) for x in ori])
    gen = np.stack([np.asarray(x[:length], dtype=np.float32) for x in gen])

    # beats are contiguous and each one ends beat_right samples after its R peak; the first beat is never shifted,
    # so its length is the average beat length used by get_beat_from_recording
    beat_length = split[0][1] - split[0][0]
    beat_right = beat_length - beat_length // 2
    beats = [(ll - ecg_ll, rr - ecg_ll, rr - beat_right - ecg_ll) for ll, rr in split]
    return ori, gen, beats


def phase_means(residual, beats):
    # residual: leads x time; returns leads x phases (mean residual inside each phase window over all beats)
    out = np.full((residual.shape[0], len(PHASES)), np.nan)
    for k, (lo, hi) in enumerate(PHASES.values()):
        idx = [np.arange(max(ll, r + lo), min(rr, r + hi)) for ll, rr, r in beats]
        idx = np.concatenate([i for i in idx if len(i)] or [np.array([], dtype=int)])
        idx = idx[(idx >= 0) & (idx < residual.shape[1])]
        if len(idx):
            out[:, k] = residual[:, idx].mean(axis=1)
    return out


def analyze_fold(args):
    from ECG_options import ECG_Options

    torch.manual_seed(2022)
    gen_model, dataset = load_generator(args.num_leads, args.val_fold, args.test_fold, args.checkpoint_epoch, args.tag)
    data_folder = "./experiment/{}/dataset_val={}_test={}".format(dataset, args.val_fold, args.test_fold)
    X = np.load(os.path.join(data_folder, "raw_data_X_test.npy"))
    Y = np.load(os.path.join(data_folder, "raw_data_Y_test.npy"))
    mode = ECG_Options().beat_gen_normalize_mode

    method = "ECGGAN-{}".format(args.num_leads)
    out_dir = os.path.join(args.results_dir, "localization", method, fold_name(args.val_fold, args.test_fold))
    os.makedirs(out_dir, exist_ok=True)
    lead_names = LEAD_NAMES[:args.num_leads] if args.num_leads == 12 else ["I"]

    rows, strips = [], {}
    for ecg, y in zip(X, Y):
        try:
            ori, gen, beats = reconstruct(gen_model, ecg, int(y[0]), mode)
        except Exception as e:
            # the detection module skips the same ECGs (beats cannot be cut)
            print("skip", y, e)
            continue
        residual = np.square(gen - ori)
        phases = phase_means(residual, beats)
        for li, lead in enumerate(lead_names):
            row = {"file_id": int(y[2]), "class_id": int(y[1]), "lead": lead, "all": float(residual[li].mean())}
            row.update({p: float(phases[li, k]) for k, p in enumerate(PHASES)})
            rows.append(row)
        if args.save_strips:
            strips[str(int(y[2]))] = {"ori": ori, "gen": gen, "r_peaks": np.array([b[2] for b in beats])}

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "phase_stats.csv"), index=False)
    if args.save_strips:
        np.save(os.path.join(out_dir, "strips.npy"), strips, allow_pickle=True)
    print("saved", out_dir, len(rows) // len(lead_names), "ECGs")


def load_stats(results_dir, method):
    paths = glob.glob(os.path.join(results_dir, "localization", method, "fold_*", "phase_stats.csv"))
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True) if paths else None


def enrichment(stats, columns, by="phase"):
    # median residual of each disease divided by the median residual of normal ECGs, with a one-sided
    # Mann-Whitney test (disease residual > normal residual)
    rows = []
    normal = stats[stats.class_id == 1]
    for class_id, name in DISEASES.items():
        d = stats[stats.class_id == class_id]
        if d.empty:
            continue
        for c in columns:
            a, b = d[c].dropna(), normal[c].dropna()
            rows.append({"disease": name, by: c, "n": len(a), "ratio": a.median() / b.median(),
                         "p": mannwhitneyu(a, b, alternative="greater").pvalue})
    return pd.DataFrame(rows)


def lead_enrichment(stats):
    rows = []
    for lead in LEAD_NAMES:
        e = enrichment(stats[stats.lead == lead], ["all"], by="col")
        e["lead"] = lead
        rows.append(e.drop(columns="col"))
    return pd.concat(rows, ignore_index=True)


def ratio_heatmap(table, index, columns, title, path):
    ratio = table.pivot(index="disease", columns=columns, values="ratio").reindex(index=index)
    pval = table.pivot(index="disease", columns=columns, values="p").reindex(index=index)
    ratio, pval = ratio[[c for c in table[columns].unique()]], pval[[c for c in table[columns].unique()]]
    fig, ax = plt.subplots(figsize=(0.75 * ratio.shape[1] + 2.5, 0.45 * ratio.shape[0] + 1.5))
    im = ax.imshow(np.log2(ratio.values), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    for i in range(ratio.shape[0]):
        for j in range(ratio.shape[1]):
            star = "*" if pval.values[i, j] < 0.05 / ratio.size else ""
            ax.text(j, i, "{:.1f}{}".format(ratio.values[i, j], star), ha="center", va="center", fontsize=8)
    ax.set_xticks(range(ratio.shape[1]))
    ax.set_xticklabels(ratio.columns)
    ax.set_yticks(range(ratio.shape[0]))
    ax.set_yticklabels(ratio.index)
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, label="log2(disease / normal median residual)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def flagged_ids(results_dir, method, fold):
    folder = os.path.join(results_dir, method, fold)
    pred = pd.read_csv(os.path.join(folder, "predictions.csv"))
    with open(os.path.join(folder, "summary.json")) as f:
        thr = json.load(f)["selected"]["threshold"]
    test = pred[pred.split == "test"].set_index("file_id")
    return test, thr


def pick_examples(results_dir, fold, strips1, strips12):
    # per class: an ECG flagged by both models (highest ECGGAN-1 score); for Normal the lowest-scored normal ECG
    test1, thr1 = flagged_ids(results_dir, "ECGGAN-1", fold)
    test12, thr12 = flagged_ids(results_dir, "ECGGAN-12", fold)
    common = test1.index.intersection(test12.index)
    common = [i for i in common if str(i) in strips1 and str(i) in strips12]
    t1, t12 = test1.loc[common], test12.loc[common]
    picks = {}
    for class_id in CLASS_NAMES:
        c = t1[t1.class_id == class_id]
        if c.empty:
            continue
        if class_id == 1:
            picks[class_id] = (int(c.score.idxmin()), "true negative")
            continue
        both = c[(c.score >= thr1) & (t12.loc[c.index].score >= thr12)]
        pool, note = (both, "flagged by both") if not both.empty else (c, "not flagged by both")
        picks[class_id] = (int(pool.score.idxmax()), note)
    return picks


def draw_strip(ax_sig, ax_heat, ori, gen, vmax, show_time=False):
    t = np.arange(len(ori)) / 500.0
    ax_sig.plot(t, ori, "k-", lw=0.7, label="original")
    ax_sig.plot(t, gen, "r-", lw=0.7, alpha=0.8, label="reconstructed")
    ax_sig.set_xlim(0, t[-1])
    ax_sig.set_xticks([])
    ax_heat.imshow(np.square(gen - ori)[None, :], cmap="jet", aspect="auto", vmin=0, vmax=vmax,
                   extent=[0, t[-1], 0, 1])
    ax_heat.set_yticks([])
    if show_time:
        ax_heat.set_xlabel("time (s)")
    else:
        ax_heat.set_xticks([])


def example_figures(results_dir, out_dir):
    fold_dirs = glob.glob(os.path.join(results_dir, "localization", "ECGGAN-1", "fold_*", "strips.npy"))
    if not fold_dirs:
        return
    fold = fold_dirs[0].split(os.sep)[-2]
    path12 = os.path.join(results_dir, "localization", "ECGGAN-12", fold, "strips.npy")
    if not os.path.exists(path12):
        return
    strips1 = np.load(fold_dirs[0], allow_pickle=True).item()
    strips12 = np.load(path12, allow_pickle=True).item()
    picks = pick_examples(results_dir, fold, strips1, strips12)

    # Lead I of the same ECG, reconstructed by ECGGAN-12 (left) and ECGGAN-1 (right); shared color scale per column
    vmax = {m: np.percentile(np.concatenate([np.square(s[k]["gen"][0] - s[k]["ori"][0])
                                             for k in map(str, (p[0] for p in picks.values()))]), 99)
            for m, s in (("ECGGAN-12", strips12), ("ECGGAN-1", strips1))}
    fig = plt.figure(figsize=(16, 1.6 * len(picks)))
    grid = fig.add_gridspec(2 * len(picks), 2, height_ratios=[4, 1] * len(picks), hspace=0.15, wspace=0.05)
    for row, (class_id, (file_id, note)) in enumerate(picks.items()):
        for col, (method, strips) in enumerate((("ECGGAN-12", strips12), ("ECGGAN-1", strips1))):
            s = strips[str(file_id)]
            ax_sig, ax_heat = fig.add_subplot(grid[2 * row, col]), fig.add_subplot(grid[2 * row + 1, col])
            draw_strip(ax_sig, ax_heat, s["ori"][0], s["gen"][0], vmax[method], show_time=row == len(picks) - 1)
            if row == 0:
                ax_sig.set_title("{} (lead I)".format(method))
            if col == 0:
                ax_sig.set_ylabel("{}\nA{:04d}".format(CLASS_NAMES[class_id], file_id), fontsize=8)
    fig.savefig(os.path.join(out_dir, "examples_leadI.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    # all 12 leads of each example, as reconstructed by ECGGAN-12
    for class_id, (file_id, note) in picks.items():
        s = strips12[str(file_id)]
        v = np.percentile(np.square(s["gen"] - s["ori"]), 99)
        fig = plt.figure(figsize=(14, 14))
        grid = fig.add_gridspec(24, 1, height_ratios=[4, 1] * 12, hspace=0.1)
        for li, lead in enumerate(LEAD_NAMES):
            ax_sig, ax_heat = fig.add_subplot(grid[2 * li]), fig.add_subplot(grid[2 * li + 1])
            draw_strip(ax_sig, ax_heat, s["ori"][li], s["gen"][li], v, show_time=li == len(LEAD_NAMES) - 1)
            ax_sig.set_ylabel(lead, rotation=0, labelpad=15)
        fig.suptitle("ECGGAN-12: {} (A{:04d}, {})".format(CLASS_NAMES[class_id], file_id, note))
        fig.savefig(os.path.join(out_dir, "example_12lead_{}.png".format(CLASS_NAMES[class_id])), dpi=100,
                    bbox_inches="tight")
        plt.close(fig)
    print("examples:", {CLASS_NAMES[k]: v for k, v in picks.items()})


def aggregate(args):
    out_dir = os.path.join(args.results_dir, "localization")
    diseases = list(DISEASES.values())
    md = ["Reconstruction residual relative to normal ECGs (median ratio, test sets pooled over folds; "
          "* = one-sided Mann-Whitney p < 0.05 / number of cells)\n"]
    for method in ("ECGGAN-12", "ECGGAN-1"):
        stats = load_stats(args.results_dir, method)
        if stats is None:
            continue
        lead_i = stats[stats.lead == "I"]
        table = enrichment(lead_i, list(PHASES))
        table.to_csv(os.path.join(out_dir, "phase_enrichment_{}.csv".format(method)), index=False)
        ratio_heatmap(table, diseases, "phase", "{}: lead I residual by beat phase / normal".format(method),
                      os.path.join(out_dir, "phase_enrichment_{}.png".format(method)))
        md.append("\n## {}: lead I, by beat phase\n\n".format(method))
        md.append(table.pivot(index="disease", columns="phase", values="ratio").reindex(diseases)[list(PHASES)]
                  .to_markdown(floatfmt=".2f") + "\n")
        if method == "ECGGAN-12":
            leads = lead_enrichment(stats)
            leads.to_csv(os.path.join(out_dir, "lead_enrichment_ECGGAN-12.csv"), index=False)
            ratio_heatmap(leads, diseases, "lead", "ECGGAN-12: residual by lead / normal",
                          os.path.join(out_dir, "lead_enrichment_ECGGAN-12.png"))
            md.append("\n## ECGGAN-12: whole-beat residual by lead\n\n")
            md.append(leads.pivot(index="disease", columns="lead", values="ratio").reindex(diseases)[LEAD_NAMES]
                      .to_markdown(floatfmt=".2f") + "\n")
    with open(os.path.join(out_dir, "localization_tables.md"), "w") as f:
        f.writelines(md)
    print("".join(md))
    example_figures(args.results_dir, out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--num_leads", type=int, default=12)
    parser.add_argument("--val_fold", type=int)
    parser.add_argument("--test_fold", type=int)
    parser.add_argument("--checkpoint_epoch", type=int, default=100)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--results_dir", type=str, default="./results_loc")
    parser.add_argument("--save_strips", action="store_true")  # keep the waveforms of this fold for the figures
    args = parser.parse_args()

    if args.aggregate:
        aggregate(args)
    else:
        analyze_fold(args)
