import os
import json
import time
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, TensorDataset

from options import get_device
from preProcess import wave_filtering_high
from eval_utils import to_abnormal_label, evaluate_val_test, write_predictions, predictions_path


class CNN1D(nn.Module):
    def __init__(self, in_channels=1, dropout_ratio=0.3):
        super(CNN1D, self).__init__()

        def block(c_in, c_out, k):
            return nn.Sequential(
                nn.Conv1d(c_in, c_out, k, padding=k // 2, bias=False),
                nn.BatchNorm1d(c_out),
                nn.ReLU(True),
                nn.MaxPool1d(2),
            )

        self.features = nn.Sequential(
            # input 1 * 5000
            block(in_channels, 32, 15),   # 32 * 2500
            block(32, 64, 9),             # 64 * 1250
            block(64, 128, 9),            # 128 * 625
            block(128, 128, 7),           # 128 * 312
            block(128, 256, 5),           # 256 * 156
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout_ratio),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def preprocess(X):
    # same band-pass filter as the ECGGAN beat cutting, then per-recording z-score
    out = np.empty_like(X, dtype=np.float32)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            sig = wave_filtering_high(X[i, j])
            out[i, j] = (sig - sig.mean()) / (sig.std() + 1e-6)
    return out


def load_split(folder, split):
    X = np.load(os.path.join(folder, "raw_data_X_{}.npy".format(split)))
    Y = np.load(os.path.join(folder, "raw_data_Y_{}.npy".format(split)))
    return preprocess(X), Y


def predict(model, loader, device):
    model.eval()
    scores, Ys = [], []
    with torch.no_grad():
        for X, Y in loader:
            prob = torch.softmax(model(X.to(device)), dim=1)[:, 1]
            scores.append(prob.cpu().numpy())
            Ys.append(Y.numpy())
    Y = np.concatenate(Ys)
    return {"score": np.concatenate(scores), "label": to_abnormal_label(Y[:, 0]), "class_id": Y[:, 1], "file_id": Y[:, 2]}


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()

    folder = "./experiment/{}/dataset_val={}_test={}".format(args.dataset, args.val_fold, args.test_fold)
    data = {split: load_split(folder, split) for split in ["train", "val", "test"]}
    num_leads = data["train"][0].shape[1]
    print("data:", {k: v[0].shape for k, v in data.items()}, "device:", device)

    def loader(split, shuffle):
        X, Y = data[split]
        return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(Y)), batch_size=args.batch_size,
                          shuffle=shuffle)

    train_loader, val_loader, test_loader = loader("train", True), loader("val", False), loader("test", False)

    model = CNN1D(in_channels=num_leads).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best, history = None, []
    for epoch in range(args.epochs):
        start = time.time()
        model.train()
        running_loss = 0.0
        for X, Y in train_loader:
            target = torch.as_tensor(to_abnormal_label(Y[:, 0].numpy()), dtype=torch.long, device=device)
            loss = criterion(model(X.to(device)), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        val, test = predict(model, val_loader, device), predict(model, test_loader, device)
        result = evaluate_val_test(val, test)
        result["epoch"] = epoch
        result["loss"] = running_loss / len(train_loader)
        history.append(result)
        if best is None or (result["val_f1"], result["val_auc"]) > (best[0]["val_f1"], best[0]["val_auc"]):
            best = (result, val, test)
        print("Epoch {}: {:.1f}s loss {:.4f} val auc {:.4f} f1 {:.4f} | test auc {:.4f} f1 {:.4f} | selected {}".format(
            epoch, time.time() - start, result["loss"], result["val_auc"], result["val_f1"], result["test_auc"],
            result["test_f1"], best[0]["epoch"]))

    out_path = predictions_path(args.results_dir, args.method, args.val_fold, args.test_fold)
    write_predictions(out_path, {"val": best[1], "test": best[2]})
    with open(os.path.join(os.path.dirname(out_path), "summary.json"), "w") as f:
        json.dump({"selected": best[0], "history": history}, f, indent=1)
    print("selected epoch:", best[0])
    print("saved:", out_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="CPSC_leadI")
    parser.add_argument("--val_fold", type=int, required=True)
    parser.add_argument("--test_fold", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--method", type=str, default="CNN1D-1")
    run(parser.parse_args())
