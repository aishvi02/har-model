"""
Test a fine-tuned (or pretrained) HARNet on your recorded accel.csv.

Your CSV format:
    timestamp, x, y, z   (raw int16, 50 Hz, 1 subject, ~5 min)

Label map (from your recording notes):
    18:00 – 18:01  →  sitting
    18:01 – 18:02  →  walking
    18:02 – 18:03  →  stairs
    18:03 – 18:04  →  sitting
    18:04 – 18:05  →  walking

Usage:
    # With fine-tuned weights:
    python testing_ssl_finetune.py --csv accel.csv --model harnet_finetuned.pt

    # With pretrained weights only (zero-shot):
    python testing_ssl_finetune.py --csv accel.csv --pretrained
"""

import argparse
import sys
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from collections import Counter

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

# ──────────────────────────────────────────────────────────────
# Config — must match training
# ──────────────────────────────────────────────────────────────
# WINDOW_SEC is no longer hardcoded here: it's read from the checkpoint
# (saved by finetune_ssl_wearable.py as "window_sec") in load_model(), so
# this script works unmodified whether you pass a harnet5 or harnet10
# checkpoint instead of silently windowing at the wrong length.
TARGET_HZ   = 30                      # HARNet pretrained at 30 Hz
SOURCE_HZ   = 50                      # your accel.csv is 50 Hz
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

# Your recording's ground-truth segments (from your notes)
# Format: (start_minute, end_minute, label)
RECORDING_SEGMENTS = [
    (0, 1, "sitting"),
    (1, 2, "walking"),
    (2, 3, "stairs"),
    (3, 4, "sitting"),
    (4, 5, "walking"),
]


# ──────────────────────────────────────────────────────────────
# Step 1: Load & preprocess CSV
# ──────────────────────────────────────────────────────────────
def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    raw = df[["x", "y", "z"]].astype(np.float32).values

    # ── FIX: auto-detect scale ──────────────────────────────
    # If values are in raw int16 range (±1000s), divide by 1000
    # If already in g-force range (±20), leave as-is
    max_abs = np.abs(raw).max()
    if max_abs > 50:
        print(f"  Raw values look like int16 (max={max_abs:.0f}), dividing by 1000 → g-force")
        raw = raw / 1000.0
    else:
        print(f"  Raw values look like g-force already (max={max_abs:.2f}), no scaling")

    df["x"] = raw[:, 0]
    df["y"] = raw[:, 1]
    df["z"] = raw[:, 2]

    print(f"Loaded {len(df):,} rows  |  {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(f"  After scaling — x: [{df['x'].min():.2f}, {df['x'].max():.2f}]  "
          f"y: [{df['y'].min():.2f}, {df['y'].max():.2f}]  "
          f"z: [{df['z'].min():.2f}, {df['z'].max():.2f}]")
    return df


# ──────────────────────────────────────────────────────────────
# Step 2: Assign ground-truth labels from your recording notes
# ──────────────────────────────────────────────────────────────
def assign_labels(df: pd.DataFrame) -> pd.DataFrame:
    t0 = df["timestamp"].min()
    df["elapsed_min"] = (df["timestamp"] - t0).dt.total_seconds() / 60.0

    df["label"] = "unknown"
    for (start, end, lbl) in RECORDING_SEGMENTS:
        mask = (df["elapsed_min"] >= start) & (df["elapsed_min"] < end)
        df.loc[mask, "label"] = lbl

    counts = df["label"].value_counts()
    print("\nGround-truth label distribution:")
    print(counts.to_string())
    return df


# ──────────────────────────────────────────────────────────────
# Step 3: Resample from SOURCE_HZ to TARGET_HZ
# ──────────────────────────────────────────────────────────────
def resample_to_30hz(df: pd.DataFrame) -> pd.DataFrame:
    total_seconds = (df["timestamp"].max() - df["timestamp"].min()).total_seconds()
    n_target      = int(total_seconds * TARGET_HZ)

    x_r = resample(df["x"].values, n_target)
    y_r = resample(df["y"].values, n_target)
    z_r = resample(df["z"].values, n_target)

    label_idx = np.linspace(0, len(df) - 1, n_target).astype(int)
    labels_r  = df["label"].values[label_idx]

    out = pd.DataFrame({"x": x_r, "y": y_r, "z": z_r, "label": labels_r})
    print(f"\nResampled: {len(df):,} samples @{SOURCE_HZ}Hz → {len(out):,} samples @{TARGET_HZ}Hz")
    return out


# ──────────────────────────────────────────────────────────────
# Step 4: Sliding window
# ──────────────────────────────────────────────────────────────
def make_windows(df: pd.DataFrame, label2idx: dict, window_len: int, stride: int):
    acc    = df[["x", "y", "z"]].values.astype(np.float32)
    labels = df["label"].values

    X, y_true = [], []
    for start in range(0, len(acc) - window_len + 1, stride):
        end     = start + window_len
        window  = acc[start:end]
        wlabels = labels[start:end]

        majority = Counter(wlabels).most_common(1)[0][0]
        if majority not in label2idx:
            continue                      # skip "unknown" windows

        X.append(window.T)               # → (3, window_len)
        y_true.append(label2idx[majority])

    X      = np.stack(X).astype(np.float32)
    y_true = np.array(y_true)
    print(f"Windows: {len(X):,}  shape={X.shape[1:]}")
    return X, y_true


# ──────────────────────────────────────────────────────────────
# Step 5: Load model
# ──────────────────────────────────────────────────────────────
def load_model(args):
    if args.pretrained:
        window_sec = args.window_sec
        model_name = {5: "harnet5", 10: "harnet10", 30: "harnet30"}[window_sec]
        # ── FIX: use the standard 7-class label list for pretrained ──
        labels = sorted([
            "jogging", "lying_down", "running", "sitting",
            "stairs", "standing", "walking"
        ])
        print(f"\nLoading pretrained {model_name} (zero-shot) …")
        model = torch.hub.load(
            "OxWearables/ssl-wearables",
            model_name,
            class_num=len(labels),
            pretrained=True,
            trust_repo=True,
        )
    else:
        print(f"\nLoading fine-tuned weights from {args.model} …")
        checkpoint = torch.load(args.model, map_location="cpu")

        # ── FIX: always load labels FROM the checkpoint ──────────────
        labels = checkpoint["labels"]
        print(f"  Checkpoint labels ({len(labels)}): {labels}")

        # window_sec FROM the checkpoint, not a hardcoded constant — a
        # harnet10 checkpoint windowed at 150 samples instead of 300 would
        # silently shape-mismatch or feed the model truncated context.
        window_sec = checkpoint.get("window_sec", 5)
        model_name = {5: "harnet5", 10: "harnet10", 30: "harnet30"}[window_sec]
        print(f"  Checkpoint window_sec: {window_sec} -> {model_name}")

        model = torch.hub.load(
            "OxWearables/ssl-wearables",
            model_name,
            class_num=len(labels),   # use checkpoint's class count, not a hardcoded value
            pretrained=False,
            trust_repo=True,
        )
        model.load_state_dict(checkpoint["model_state"])

    model.eval()
    return model.to(DEVICE), labels, window_sec


# ──────────────────────────────────────────────────────────────
# Step 6: Inference
# ──────────────────────────────────────────────────────────────
# NOTE: no per-window z-scoring here. finetune_ssl_wearable.py's AccelDataset
# feeds the model raw g-scaled values (mean ~1g at rest, not 0), and HARNet's
# pretrained feature_extractor expects that same convention. Z-scoring a
# window at inference time subtracts out the gravity DC offset the model
# relies on to tell orientation-dependent classes (sitting/standing/lying)
# apart, which doesn't match how the model was trained/fine-tuned.
@torch.no_grad()
def predict(model, X: np.ndarray, batch_size: int = 64):
    preds = []
    for i in range(0, len(X), batch_size):
        batch = torch.from_numpy(X[i:i+batch_size]).to(DEVICE)  # (B, 3, 150), raw g
        logits = model(batch)
        preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


# ──────────────────────────────────────────────────────────────
# Step 7: Report
# ──────────────────────────────────────────────────────────────
def print_report(y_true, y_pred, idx2label: dict):
    present = sorted(np.unique(np.concatenate([y_true, y_pred])))
    names   = [idx2label[i] for i in present]

    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=present, zero_division=0)

    print("\n══════════ Results on accel.csv ══════════")
    print(f"Macro F1 : {macro_f1:.4f}")
    print()
    print(classification_report(
        y_true, y_pred,
        labels=present,
        target_names=names,
        zero_division=0,
    ))

    print("Confusion matrix (rows=true, cols=pred):")
    print("Labels:", names)
    print(confusion_matrix(y_true, y_pred, labels=present))

    # ── Extra debug info ─────────────────────────────────────
    print("\nUnique true labels:", [idx2label[i] for i in np.unique(y_true)])
    print("Unique pred labels:", [idx2label[i] for i in np.unique(y_pred)])
    pred_counts = Counter(y_pred.tolist())
    print("Prediction counts: ", {idx2label[k]: v for k, v in pred_counts.items()})


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main(args):
    df        = load_csv(args.csv)
    df        = assign_labels(df)
    df_30hz   = resample_to_30hz(df)

    # ── FIX: load model first to get the correct label mapping ──
    model, labels, window_sec = load_model(args)
    label2idx     = {l: i for i, l in enumerate(labels)}
    idx2label     = {i: l for l, i in label2idx.items()}

    window_len = window_sec * TARGET_HZ
    stride     = window_len // 2
    X, y_true = make_windows(df_30hz, label2idx, window_len, stride)
    y_pred    = predict(model, X)

    print_report(y_true, y_pred, idx2label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",        required=True,  help="Path to accel.csv")
    parser.add_argument("--model",      default="harnet_finetuned.pt",
                        help="Fine-tuned .pt checkpoint (ignored if --pretrained)")
    parser.add_argument("--pretrained", action="store_true",
                        help="Use pretrained weights only (zero-shot)")
    parser.add_argument("--window_sec", type=int, default=5, choices=[5, 10, 30],
                        help="Only used with --pretrained (fine-tuned checkpoints "
                             "carry their own window_sec)")
    args = parser.parse_args()
    main(args)