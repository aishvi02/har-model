"""
Test the fine-tuned HARNet5 model on the gyro_acc_ppg 24-subject treadmill
dataset (../scratch_gyro_acc_ppg/Subject_*.mat), the same out-of-distribution
sanity check used for the CNN+SE+LSTM baseline
(../scratch_gyro_acc_ppg/test_gyro_acc_ppg.py), so results are comparable.

Units: sigAcc is raw ADC counts with an unsigned 16-bit offset (-32768, per
the CNN script). There's no documented counts-per-g for this device, so the
scale is calibrated empirically: magnitude during the labelled "standing"
segments (first/last 60s of the 840s protocol) should read ~1g at rest.
That comes out to ~4197 counts/g and is consistent within +-3% across all 24
subjects (checked separately), so it's used as a fixed scale factor.

Usage:
    python test_harnet_gyro_acc_ppg.py --model harnet5_finetuned.pt
"""

import argparse
import sys
import numpy as np
import scipy.io as sio
import pandas as pd
import torch
from pathlib import Path
from scipy.signal import resample
from sklearn.metrics import classification_report, confusion_matrix, f1_score

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR   = Path(r"D:\har project(RAEH)\scratch_gyro_acc_ppg")
SOURCE_HZ  = 50
TARGET_HZ  = 30
# WINDOW_SEC / WINDOW_LEN / model name are read from the checkpoint's
# "window_sec" field in load_model() so this works for harnet5 or harnet10
# checkpoints without editing constants here.
COUNTS_PER_G = 4196.8                   # empirically calibrated, see docstring
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# (start_sec, end_sec, label) — from the dataset's protocol, same as the
# CNN baseline's test_gyro_acc_ppg.py
PROTOCOL = [
    (0,   60,  "standing"),
    (60,  180, "walking"),
    (180, 360, "running"),
    (360, 480, "walking"),
    (480, 660, "running"),
    (660, 780, "walking"),
    (780, 840, "standing"),
]


def true_label_for(t):
    for start, end, label in PROTOCOL:
        if start <= t < end:
            return label
    return "unknown"


def load_model(model_path):
    checkpoint = torch.load(model_path, map_location="cpu")
    labels = checkpoint["labels"]
    window_sec = checkpoint.get("window_sec", 5)
    model_name = {5: "harnet5", 10: "harnet10", 30: "harnet30"}[window_sec]
    print(f"Checkpoint labels ({len(labels)}): {labels}")
    print(f"Checkpoint window_sec: {window_sec} -> {model_name}")
    model = torch.hub.load(
        "OxWearables/ssl-wearables", model_name,
        class_num=len(labels), pretrained=False, trust_repo=True,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model.to(DEVICE), labels, window_sec


@torch.no_grad()
def predict(model, X, batch_size=64):
    preds = []
    for i in range(0, len(X), batch_size):
        batch = torch.from_numpy(X[i:i + batch_size]).to(DEVICE)
        logits = model(batch)
        preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


def main(args):
    model, labels, window_sec = load_model(args.model)
    label2idx = {l: i for i, l in enumerate(labels)}
    idx2label = {i: l for l, i in label2idx.items()}
    window_len = window_sec * TARGET_HZ
    stride = window_len // 2

    all_true, all_pred, all_subj = [], [], []
    per_subject_acc = {}

    for i in range(1, 25):
        m = sio.loadmat(DATA_DIR / f"Subject_{i}.mat")
        acc = m["sigAcc"].astype(np.float64).T - 32768.0     # (42000, 3) raw counts
        acc_g = (acc / COUNTS_PER_G).astype(np.float32)      # -> g

        n = len(acc_g)
        t_sec = np.arange(n) / SOURCE_HZ

        n_out = int(round(n * TARGET_HZ / SOURCE_HZ))
        acc30 = resample(acc_g, n_out, axis=0).astype(np.float32)
        t30 = np.linspace(0, t_sec[-1], n_out)

        X, y_true = [], []
        for start in range(0, len(acc30) - window_len + 1, stride):
            end = start + window_len
            window = acc30[start:end]
            mid_t = t30[(start + end) // 2]
            lbl = true_label_for(mid_t)
            if lbl not in label2idx:
                continue
            X.append(window.T)          # (3, WINDOW_LEN)
            y_true.append(label2idx[lbl])

        if not X:
            continue
        X = np.stack(X).astype(np.float32)
        y_true = np.array(y_true)
        y_pred = predict(model, X)

        acc_i = (y_true == y_pred).mean()
        per_subject_acc[i] = acc_i
        all_true.extend(y_true.tolist())
        all_pred.extend(y_pred.tolist())
        all_subj.extend([i] * len(y_true))
        print(f"Subject {i:2d}: n_windows={len(y_true):4d}  accuracy={acc_i:.1%}")

    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    present = sorted(np.unique(np.concatenate([all_true, all_pred])))
    names = [idx2label[p] for p in present]

    overall_acc = (all_true == all_pred).mean()
    macro_f1 = f1_score(all_true, all_pred, average="macro", labels=present, zero_division=0)

    print("\n" + "=" * 60)
    print(f"OVERALL accuracy across 24 subjects: {overall_acc:.1%}  (n={len(all_true)} windows)")
    print(f"OVERALL macro F1: {macro_f1:.4f}")

    print("\nPer true-class accuracy:")
    for lbl in ["standing", "walking", "running"]:
        idx = label2idx.get(lbl)
        if idx is None:
            continue
        mask = all_true == idx
        if mask.sum() == 0:
            continue
        print(f"  {lbl:10s}: {(all_pred[mask] == idx).mean():.1%}  (n={mask.sum()})")

    print("\nClassification report:")
    print(classification_report(all_true, all_pred, labels=present,
                                 target_names=names, zero_division=0))

    print("Confusion matrix (rows=true, cols=predicted):")
    print("Labels:", names)
    print(confusion_matrix(all_true, all_pred, labels=present))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="harnet5_finetuned.pt")
    args = parser.parse_args()
    main(args)
