import os
import sys
import json
import argparse
import numpy as np

from ECG_options import ECG_Options
from ecgClassifierModel import ecgClassifier
from model import MyGAN
from options import Options
from preProcess import get_Beat_Generate_dataset_Extract_beat_and_lead_label_from_npdata
from eval_utils import write_predictions, predictions_path


def gan_log_folder(opt, val_fold, test_fold):
    # 与MyGAN.create_log_folder的命名保持一致
    dataset_folder = "./experiment/{}/dataset_val={}_test={}".format(opt.dataset, val_fold, test_fold)
    log_file_name = "Experiment_{}".format(opt.dataset) \
                    + "_label={}_gen={}_feature={}".format(opt.G_label_loss_weight, opt.G_gen_loss_weight, opt.G_feature_loss_weight) \
                    + "_{}_batchsize={}_drop={}_normal_{}".format(opt.experiment_date, opt.batch_size, opt.dropout_ratio, opt.isNormalization)
    return os.path.join(dataset_folder, "ECGGAN_log", log_file_name)


def train_CGAN_model_item(opt, val_fold, test_fold):
    opt.dataset_folder = "./experiment/{}/dataset_val={}_test={}".format(opt.dataset, val_fold, test_fold)
    opt.log_save_path = os.path.join(opt.dataset_folder, "ECGGAN_log")

    opt.normal_data_TrainSetBeat_GAN_X = os.path.join(opt.dataset_folder, "normal_beat_Generate_lead_list_X.npy")
    opt.normal_data_TrainSetBeat_GAN_Y = os.path.join(opt.dataset_folder, "normal_beat_Generate_lead_list_Y.npy")
    opt.abnormal_data_TrainSetBeat_GAN_X = os.path.join(opt.dataset_folder, "abnormal_beat_Generate_lead_list_X.npy")
    opt.abnormal_data_TrainSetBeat_GAN_Y = os.path.join(opt.dataset_folder, "abnormal_beat_Generate_lead_list_Y.npy")

    if not os.path.exists(opt.normal_data_TrainSetBeat_GAN_X):
        get_Beat_Generate_dataset_Extract_beat_and_lead_label_from_npdata(dataset_folder=opt.dataset_folder)

    if os.path.exists(os.path.join(gan_log_folder(opt, val_fold, test_fold),
                                   "epoch_{}_Generator_model.pkl".format(opt.checkpoint_epoch))):
        print("reconstruction model exists, skip training")
        return

    mymodel = MyGAN(opt, mode="train")
    mymodel.train_beat_12_lead(isSave=True)


def train_test_detect_module_item(ECG_opt, opt, val_fold, test_fold, results_dir, method):
    print("test_GAN_item", val_fold, test_fold)
    ECG_opt.val_fold = val_fold
    ECG_opt.test_fold = test_fold
    log_folder = gan_log_folder(opt, val_fold, test_fold)
    model_path_G = os.path.join(log_folder, "epoch_{}_Generator_model.pkl".format(opt.checkpoint_epoch))
    model_path_D = os.path.join(log_folder, "epoch_{}_Discriminator_model.pkl".format(opt.checkpoint_epoch))

    print(model_path_G)

    ECG_gen_model = MyGAN(opt, mode='ECG gen', model_path_G=model_path_G, model_path_D=model_path_D)

    ECG_classifier_model = ecgClassifier(ECG_opt, mode='ECG matrix train', ECG_gen_model=ECG_gen_model,
                                         Generator_model_path=model_path_G)

    best, val, test, history = ECG_classifier_model.train_ECG_Matrix_Classifier_Model(isSave=False)

    out_path = predictions_path(results_dir, method, val_fold, test_fold)
    write_predictions(out_path, {"val": val, "test": test})
    with open(os.path.join(os.path.dirname(out_path), "summary.json"), "w") as f:
        json.dump({"selected": best, "history": history}, f, indent=1)
    print("selected epoch:", best)
    print("saved:", out_path)
    return ECG_classifier_model.data_save_folder


def load_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, default="train_CGAN") # reconstruction_model, anomaly_detection_module, ECGGAN
    parser.add_argument("--dataset", type=str, required=True, default="CPSC") # CPSC, AIWIN, Mixed-set
    parser.add_argument("--val_fold", type=int, required=True, default=9) # val=[9, 10, 1, 2, 3, 4, 5, 6, 7, 8], test = (val % 10) + 1
    parser.add_argument("--test_fold", type=int, required=True, default=10)
    parser.add_argument("--num_leads", type=int, default=12)  # 1: only lead I (experiment/<dataset>_leadI)
    parser.add_argument("--gan_epochs", type=int, default=None)
    parser.add_argument("--checkpoint_epoch", type=int, default=None)
    parser.add_argument("--cls_epochs", type=int, default=None)
    parser.add_argument("--tag", type=str, default=None)  # experiment_date, separates log folders
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--method", type=str, default=None)  # default: ECGGAN-<num_leads>
    args = vars(parser.parse_args())
    return args


if __name__ == '__main__':
    args = load_argparse()
    print(args)

    opt = Options()
    ECG_opt = ECG_Options()

    dataset = args['dataset']
    if args['num_leads'] == 1 and not dataset.endswith("_leadI"):
        dataset += "_leadI"
    for o in (opt, ECG_opt):
        o.dataset = dataset
        o.num_leads = args['num_leads']
        if args['tag'] is not None:
            o.experiment_date = args['tag']
    if args['gan_epochs'] is not None:
        opt.num_epochs = args['gan_epochs']
    if args['checkpoint_epoch'] is not None:
        opt.checkpoint_epoch = args['checkpoint_epoch']
    if args['cls_epochs'] is not None:
        ECG_opt.num_epochs = args['cls_epochs']
    if opt.checkpoint_epoch >= opt.num_epochs:
        sys.exit("checkpoint_epoch must be < gan_epochs")

    method = args['method'] or "ECGGAN-{}".format(args['num_leads'])

    if args['mode'] == "reconstruction_model" or args['mode'] == "ECGGAN":
        # 指定val & test
        train_CGAN_model_item(opt, args['val_fold'], args['test_fold'])

    if args['mode'] == "anomaly_detection_module" or args['mode'] == "ECGGAN":
        # 指定val & test
        train_test_detect_module_item(ECG_opt, opt, args['val_fold'], args['test_fold'], args['results_dir'], method)

        from eval_recon_only import eval_recon_only
        eval_recon_only(gan_log_folder(opt, args['val_fold'], args['test_fold']), ECG_opt, args['val_fold'],
                        args['test_fold'], args['results_dir'], "Recon-{}".format(args['num_leads']),
                        opt.checkpoint_epoch)
