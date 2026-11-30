import os
import argparse
import numpy as np

# CPSC lead order: I, II, III, aVR, aVL, aVF, V1-V6
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="CPSC")
    parser.add_argument("--lead", type=str, default="I")
    args = parser.parse_args()

    lead_index = LEAD_NAMES.index(args.lead)
    src_root = "./experiment/{}".format(args.dataset)
    dst_root = "./experiment/{}_lead{}".format(args.dataset, args.lead)

    for fold_folder in sorted(os.listdir(src_root)):
        if not fold_folder.startswith("dataset_val="):
            continue
        src = os.path.join(src_root, fold_folder)
        dst = os.path.join(dst_root, fold_folder)
        os.makedirs(dst, exist_ok=True)
        for split in ["train", "val", "test"]:
            X = np.load(os.path.join(src, "raw_data_X_{}.npy".format(split)))
            Y = np.load(os.path.join(src, "raw_data_Y_{}.npy".format(split)))
            np.save(os.path.join(dst, "raw_data_X_{}.npy".format(split)), X[:, [lead_index], :])
            np.save(os.path.join(dst, "raw_data_Y_{}.npy".format(split)), Y)
        print(dst, X[:, [lead_index], :].shape)
