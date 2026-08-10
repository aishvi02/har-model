"""
HAR Pipeline — PyTorch version
Reads master_dataset_50hz.parquet (already combined + resampled to 50 Hz).
Replicates all preprocessing, feature engineering, balancing, and the
CNN + SE-Attention + LSTM model from the Colab notebook.

Requirements:
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    pip install pandas pyarrow scikit-learn scipy numpy matplotlib seaborn

Usage:
    python har_pytorch.py --parquet path/to/master_dataset_50hz.parquet
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

# Windows redirects stdout to the system codepage (cp1252) instead of UTF-8 when it's not
# a live terminal (e.g. `python har_torch.py > log.txt`), which crashes on the arrow
# characters used throughout this script's progress prints. Force UTF-8 unconditionally.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import butter, filtfilt
from scipy.stats import skew
from scipy.interpolate import interp1d
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

# balance_dataset()'s undersampling/augmentation and torch's weight init/dropout/shuffling
# are otherwise unseeded, which makes results non-reproducible run-to-run (observed swinging
# lying_down recall from 87% to 33% between two runs of identical code). Fix a seed so
# re-running this script is deterministic.
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


# =============================================================================
# CONFIGURATION
# =============================================================================

TARGET_HZ   = 50
WINDOW_SEC  = 2.5
OVERLAP     = 0.5
WINDOW_SAMP = int(WINDOW_SEC * TARGET_HZ)   # 200 samples (4.0s @ 50Hz)

BIDIRECTIONAL_LSTM = False   # isolation-testing toggle for window-size vs. LSTM direction

BATCH_SIZE  = 64
EPOCHS      = 80
NUM_CLASSES = 7

UNIFIED_LABELS = [
    "sitting", "standing", "walking", "jogging",
    "running", "lying_down", "stairs",
]
LABEL2IDX = {l: i for i, l in enumerate(UNIFIED_LABELS)}

# stairs_up/stairs_down are merged into a single "stairs" class: several sources
# (mHealth, WISDM's "C") can't reliably distinguish direction, and up/down were
# frequently confused with each other anyway (see stairs_up<->stairs_down being the
# single biggest error pair in the 8-class confusion matrix).
MERGE_LABELS = {"stairs_up": "stairs", "stairs_down": "stairs"}

# Dataset-source code used by the domain channel
DATASET_NAMES  = ["mhealth", "pamap2", "wisdm", "hhar", "realworld", "wristppg"]
DATASET_DOMAIN = {name: val for name, val in zip(DATASET_NAMES,
                  np.linspace(0.0, 1.0, len(DATASET_NAMES)))}

# Subject-id offset bands (mirrors the Colab notebook)
DATASET_BANDS = {
    "mhealth":   (0,   99),
    "pamap2":    (100, 199),
    "wisdm":     (200, 299),
    "hhar":      (300, 399),
    "realworld": (400, 499),
    "wristppg":  (500, 599),
}

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")


# =============================================================================
# 1. LOAD PARQUET
# =============================================================================

def load_parquet(path: str):
    """
    Load the master parquet and convert to numpy arrays:
      acc   — (N, 3)  float32
      lbl   — (N,)    int  (index into UNIFIED_LABELS, -1 = unknown/dropped)
      sub   — (N,)    int  (numeric subject id with dataset offset)
      ds    — (N,)    str  (dataset name, e.g. "wisdm")
    """
    print(f"\nLoading parquet: {path}")
    df = pd.read_parquet(path)
    print(f"  Raw rows: {len(df):,}  |  columns: {df.columns.tolist()}")

    # Merge stairs_up/stairs_down -> stairs (see MERGE_LABELS)
    df["unified_label"] = df["unified_label"].replace(MERGE_LABELS)

    # Label → int  (rows whose label is not in UNIFIED_LABELS get -1)
    df["_lbl"] = df["unified_label"].map(LABEL2IDX).fillna(-1).astype(int)

    # Map string subject_id → compact integer with dataset offset
    # subject_id looks like "wisdm_1615", "hhar_a", "mhealth_1", etc.
    df["_sub"] = _encode_subject_ids(df)

    acc = df[["accel_x", "accel_y", "accel_z"]].values.astype(np.float32)
    lbl = df["_lbl"].values.astype(int)
    sub = df["_sub"].values.astype(int)
    ds  = df["dataset"].values           # keep for domain feature

    print(f"  Label distribution:")
    for name, idx in LABEL2IDX.items():
        n = int((lbl == idx).sum())
        print(f"    {name:15s}: {n:7,}")
    dropped = int((lbl == -1).sum())
    if dropped:
        print(f"    {'<dropped>':15s}: {dropped:7,}")

    return acc, lbl, sub, ds


def _encode_subject_ids(df: pd.DataFrame) -> np.ndarray:
    """
    Converts string subject_id → integer with per-dataset offset so they
    stay within the same bands the notebook uses (0-99, 100-199, …).
    """
    result = np.zeros(len(df), dtype=int)
    for ds_name, (lo, _) in DATASET_BANDS.items():
        mask  = df["dataset"] == ds_name
        if not mask.any():
            continue
        raw   = df.loc[mask, "subject_id"].astype(str)
        uniq  = sorted(raw.unique())
        s_map = {s: lo + i for i, s in enumerate(uniq)}
        result[mask.values] = raw.map(s_map).values
    return result


# =============================================================================
# 2. SIGNAL PREPROCESSING
# =============================================================================

def butter_bandpass(data, lowcut=0.3, highcut=20.0, fs=TARGET_HZ, order=4):
    nyq  = fs / 2
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, data, axis=0).astype(np.float32)


def butter_lowpass(data, cutoff=0.3, fs=TARGET_HZ, order=4):
    nyq  = fs / 2
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, data, axis=0).astype(np.float32)


def sliding_windows(acc, lbl, sub, window=WINDOW_SAMP, overlap=OVERLAP):
    """
    Returns X (W, window, 3), y (W,), groups (W,).
    Drops transition windows (< 80 % single label) and unlabelled rows.
    """
    step   = int(window * (1 - overlap))
    Xs, ys, gs = [], [], []
    for start in range(0, len(acc) - window + 1, step):
        end        = start + window
        seg_lbl    = lbl[start:end]
        vals, cnts = np.unique(seg_lbl, return_counts=True)
        maj        = vals[np.argmax(cnts)]
        if np.max(cnts) / window < 0.8 or maj == -1:
            continue
        Xs.append(acc[start:end])
        ys.append(maj)
        gs.append(sub[start])
    return (np.array(Xs, dtype=np.float32),
            np.array(ys, dtype=int),
            np.array(gs, dtype=int))


# =============================================================================
# 3. FEATURE ENGINEERING  (mirrors notebook exactly)
# =============================================================================

def normalize_per_subject(X, groups):
    """
    Z-score each SUBJECT's own windows using that subject's own mean/std, rather than a
    whole dataset's. This is what actually matters for real-world inference: at inference
    time on an unseen device, there is no "dataset" to normalize against — only a single
    recording (one subject, one session). Training must use the same granularity so the
    model learns features that survive per-recording self-normalization, instead of relying
    on fixed per-dataset statistics that don't exist for a brand-new device.
    """
    X_norm = X.copy()
    subjects = np.unique(groups)
    for g in subjects:
        mask = groups == g
        mean = X[mask].mean(axis=(0, 1), keepdims=True)
        std  = X[mask].std(axis=(0, 1),  keepdims=True) + 1e-8
        X_norm[mask] = (X[mask] - mean) / std
    print(f"  {len(subjects)} subjects normalised individually")
    return X_norm


def add_magnitude_channel(X):
    mag = np.sqrt((X[:, :, :3] ** 2).sum(axis=2, keepdims=True))
    return np.concatenate([X, mag], axis=-1).astype(np.float32)


def add_directional_features(X):
    dynamic = X[:, :, :3]
    gravity = X[:, :, 3:6]
    N, T, _ = dynamic.shape

    grav_mean = np.tile(gravity.mean(axis=1, keepdims=True), (1, T, 1))
    vert      = dynamic[:, :, 2]
    skew_vals = skew(vert, axis=1)
    skew_vals = np.nan_to_num(skew_vals, nan=0.0)   # flat windows → 0
    skew_ch   = np.tile(skew_vals[:, None, None], (1, T, 1))
    pos_ch    = np.tile(np.where(vert > 0, vert, 0).mean(axis=1)[:, None, None], (1, T, 1))
    neg_ch    = np.tile(np.where(vert < 0, vert, 0).mean(axis=1)[:, None, None], (1, T, 1))

    return np.concatenate([X, grav_mean, skew_ch, pos_ch, neg_ch],
                          axis=-1).astype(np.float32)


def add_domain_feature(X, groups):
    dom_val = np.array(
        [DATASET_DOMAIN[DATASET_NAMES[b]] for b in _get_domain_bucket(groups)],
        dtype=np.float32,
    )
    dom_ch = np.tile(dom_val[:, None, None], (1, X.shape[1], 1))
    return np.concatenate([X, dom_ch], axis=-1)


# =============================================================================
# 4. BALANCING  (dataset-stratified cap + augmentation)
# =============================================================================

def augment_window(window):
    choice = np.random.randint(0, 3)
    n_ch   = window.shape[1]
    if choice == 0:                                          # jitter
        return (window + np.random.normal(0, 0.01 * window.std(), window.shape)).astype(np.float32)
    elif choice == 1:                                        # scale
        return (window * np.random.uniform(0.85, 1.15, (1, n_ch))).astype(np.float32)
    else:                                                    # time-warp
        T      = window.shape[0]
        factor = np.random.uniform(0.95, 1.05)
        new_len = max(int(T * factor), T + 1)
        old_t, new_t = np.linspace(0, 1, T), np.linspace(0, 1, new_len)
        warped = np.zeros((new_len, n_ch), dtype=np.float32)
        for ch in range(n_ch):
            warped[:, ch] = interp1d(old_t, window[:, ch])(new_t)
        if new_len >= T:
            s = np.random.randint(0, new_len - T + 1)
            return warped[s:s + T]
        return np.vstack([warped, np.zeros((T - new_len, n_ch), dtype=np.float32)])


def _get_domain_bucket(groups):
    bucket = np.full(groups.shape, len(DATASET_NAMES) - 1, dtype=int)
    for i, name in enumerate(DATASET_NAMES):
        lo, hi = DATASET_BANDS[name]
        bucket[(groups >= lo) & (groups <= hi)] = i
    return bucket


def balance_dataset(X, y, groups, target_per_class=8000, target_overrides=None):
    """
    target_overrides: optional {label_name: target} to use a different cap for specific
    classes (e.g. classes that are still data-scarce and shouldn't be inflated with as much
    synthetic augmentation as the well-populated classes).
    """
    target_overrides = target_overrides or {}
    domain = _get_domain_bucket(groups)
    X_bal, y_bal = [], []

    for cls in range(NUM_CLASSES):
        cls_name = UNIFIED_LABELS[cls]
        target   = target_overrides.get(cls_name, target_per_class)

        idx = np.where(y == cls)[0]
        n   = len(idx)
        if n == 0:
            print(f"  Warning: {cls_name} has 0 windows — skipping")
            continue

        cls_domains     = domain[idx]
        present_domains = np.unique(cls_domains)
        per_dom_cnt     = {int(d): int((cls_domains == d).sum()) for d in present_domains}
        mix = ", ".join(f"{DATASET_NAMES[d]}:{per_dom_cnt[d]}" for d in present_domains)

        if n >= target:
            # Stratified undersample
            chosen_parts = []
            for d in present_domains:
                d_idx = idx[cls_domains == d]
                share = max(1, int(round(target * len(d_idx) / n)))
                share = min(share, len(d_idx))
                chosen_parts.append(np.random.choice(d_idx, share, replace=False))
            chosen = np.concatenate(chosen_parts)
            if len(chosen) > target:
                chosen = np.random.choice(chosen, target, replace=False)
            elif len(chosen) < target:
                leftover = np.setdiff1d(idx, chosen)
                extra_n  = min(target - len(chosen), len(leftover))
                if extra_n > 0:
                    chosen = np.concatenate(
                        [chosen, np.random.choice(leftover, extra_n, replace=False)])
            X_bal.append(X[chosen]); y_bal.append(y[chosen])
            print(f"  {cls_name:15s}: {n:6d} → {len(chosen):6d}  (target={target})  [{mix}]")
        else:
            # Keep all real + augment shortfall
            X_bal.append(X[idx]); y_bal.append(y[idx])
            needed = target - n
            seeds  = np.random.choice(idx, needed, replace=True)
            aug_X  = np.array([augment_window(X[s]) for s in seeds], dtype=np.float32)
            X_bal.append(aug_X); y_bal.append(np.full(needed, cls, dtype=int))
            print(f"  {cls_name:15s}: {n:6d} → {target:6d}  "
                  f"(+{needed} aug, target={target}) [{mix}]")

    X_bal = np.concatenate(X_bal)
    y_bal = np.concatenate(y_bal)
    perm  = np.random.permutation(len(X_bal))
    return X_bal[perm], y_bal[perm]


def normalize_split(X_train, X_val, X_test):
    """
    Final global (all-channel) z-score, fit on the balanced training set. mean/std are
    returned so they can be saved into the checkpoint and reapplied identically at
    inference time — this is the second half of the train/inference normalization
    consistency fix (the first half is normalize_per_subject).
    """
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std  = X_train.std(axis=(0, 1),  keepdims=True) + 1e-8
    return (X_train - mean) / std, (X_val - mean) / std, (X_test - mean) / std, mean, std


# =============================================================================
# 5. PYTORCH DATASET + DATALOADER
# =============================================================================

class HARDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        # X: (N, T, C)  → PyTorch Conv1d expects (N, C, T)
        self.X = torch.from_numpy(X.transpose(0, 2, 1))   # (N, C, T)
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# =============================================================================
# 6. MODEL: CNN + SE-ATTENTION + LSTM
# =============================================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention (operates on (N, C, T))."""
    def __init__(self, channels, ratio=8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc   = nn.Sequential(
            nn.Linear(channels, max(channels // ratio, 1)),
            nn.ReLU(),
            nn.Linear(max(channels // ratio, 1), channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        s = self.pool(x).squeeze(-1)   # (N, C)
        s = self.fc(s).unsqueeze(-1)   # (N, C, 1)
        return x * s


class ConvSEBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, se_ratio=8, dropout=0.3):
        super().__init__()
        pad  = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.Conv1d(out_ch, out_ch, kernel, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
        )
        self.se      = SEBlock(out_ch, se_ratio)
        self.pool    = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.net(x)
        x = self.se(x)
        x = self.pool(x)
        return self.dropout(x)


class ConvSEBlockNoPool(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, se_ratio=8, dropout=0.3):
        super().__init__()
        pad  = kernel // 2
        self.conv    = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
        )
        self.se      = SEBlock(out_ch, se_ratio)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.conv(x)
        x = self.se(x)
        return self.dropout(x)


class HARCNN_SE_LSTM(nn.Module):
    def __init__(self, n_channels, num_classes=NUM_CLASSES):
        super().__init__()
        # Conv block 1 — local waveform shapes
        self.block1 = ConvSEBlock(n_channels,  64, kernel=5)
        # Conv block 2 — mid-level motion patterns
        self.block2 = ConvSEBlock(64,           96, kernel=3)
        # Conv block 3 — high-level motion units (no pooling)
        self.block3 = ConvSEBlockNoPool(96,    128, kernel=3)

        # LSTM expects (N, T, C) → permute before passing. Bidirectional: each layer's
        # output is the forward/backward hidden states concatenated (2x hidden_size),
        # so lstm2's input width doubles accordingly.
        self.bidirectional = BIDIRECTIONAL_LSTM
        mult = 2 if self.bidirectional else 1
        self.lstm1  = nn.LSTM(128, 96,  batch_first=True, bidirectional=self.bidirectional)
        self.lstm2  = nn.LSTM(96 * mult, 64, batch_first=True, bidirectional=self.bidirectional)

        self.head = nn.Sequential(
            nn.Linear(64 * mult, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)                    # (N, 64, T/2)
        x = self.block2(x)                    # (N, 96, T/4)
        x = self.block3(x)                    # (N, 128, T/4)
        x = x.permute(0, 2, 1)               # (N, T/4, 128)
        x, _ = self.lstm1(x)                  # (N, T/4, 96*mult)
        x, _ = self.lstm2(x)                  # (N, T/4, 64*mult)
        if self.bidirectional:
            # Bidirectional final representation: forward direction has seen the whole
            # sequence by the LAST step; backward direction has seen the whole sequence by
            # the FIRST step (it reads right-to-left). Naively taking x[:, -1, :] would pair
            # a full-sequence forward summary with a backward summary that has only seen one
            # timestep, so the two halves are read at their respective "fully-seen" positions.
            fwd_last  = x[:, -1, :64]
            bwd_first = x[:, 0, 64:]
            x = torch.cat([fwd_last, bwd_first], dim=1)   # (N, 128)
        else:
            x = x[:, -1, :]                    # last time-step
        return self.head(x)                   # (N, num_classes)




# =============================================================================
# 7. TRAINING + EVALUATION
# =============================================================================

def compute_class_weights(y_train):
    counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(float)
    weights = np.where(counts > 0,
                       len(y_train) / (NUM_CLASSES * counts),
                       1.0)
    return torch.tensor(weights, dtype=torch.float32).to(DEVICE)


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()    
        total_loss += loss.item() * len(y_batch)
        correct    += (logits.argmax(1) == y_batch).sum().item()
        total      += len(y_batch)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_trues = [], []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        preds       = logits.argmax(1)
        correct    += (preds == y_batch).sum().item()
        total      += len(y_batch)
        all_preds.extend(preds.cpu().numpy())
        all_trues.extend(y_batch.cpu().numpy())
    return total_loss / total, correct / total, np.array(all_preds), np.array(all_trues)


def train(model, train_loader, val_loader, class_weights,
          epochs=EPOCHS, patience=15, lr=1e-3):
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=0.1,
    )
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.3, patience=8, min_lr=1e-6
    )

    best_val_loss = float("inf")
    best_state    = None
    wait          = 0
    history       = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        vl_loss, vl_acc, _, _ = evaluate(model, val_loader, criterion)
        scheduler.step(vl_loss)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        print(f"Epoch {epoch:3d}/{epochs}  "
              f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
              f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}")

        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}
            wait          = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    model.load_state_dict(best_state)
    return model, history


def plot_history(history, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"],   label="val")
    axes[0].set_title("Loss"); axes[0].legend()
    axes[1].plot(history["train_acc"], label="train")
    axes[1].plot(history["val_acc"],   label="val")
    axes[1].set_title("Accuracy"); axes[1].legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved training curves → {save_path}")
    plt.close(fig)


def plot_confusion(y_true, y_pred, save_path=None):
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=UNIFIED_LABELS, yticklabels=UNIFIED_LABELS, ax=axes[0])
    axes[0].set_title("Confusion matrix (counts)")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=UNIFIED_LABELS, yticklabels=UNIFIED_LABELS, ax=axes[1])
    axes[1].set_title("Confusion matrix (row-normalised)")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved confusion matrix → {save_path}")
    plt.close(fig)

    # Print biggest confusions
    off_diag = [(cm_norm[i, j], UNIFIED_LABELS[i], UNIFIED_LABELS[j])
                for i in range(NUM_CLASSES) for j in range(NUM_CLASSES)
                if i != j and cm_norm[i, j] > 0.05]
    off_diag.sort(reverse=True)
    if off_diag:
        print("\nBiggest confusions (>5 % of true class misclassified as another):")
        for frac, true_l, pred_l in off_diag:
            print(f"  {true_l:15s} → {pred_l:15s} : {frac:.1%}")


# =============================================================================
# 8. MAIN PIPELINE
# =============================================================================

def build_windows_from_parquet(parquet_path: str):
    """Full pipeline: load → bandpass/gravity → sliding windows → 15-channel features."""

    # ── Load ────────────────────────────────────────────────────────────────
    acc, lbl, sub, ds = load_parquet(parquet_path)

    # ── Bandpass filtered windows ────────────────────────────────────────────
    print("\nApplying bandpass filter …")
    acc_bp = butter_bandpass(acc)

    print("Creating sliding windows (bandpass) …")
    X_bp, y, groups = sliding_windows(acc_bp, lbl, sub)
    print(f"  Windows: {X_bp.shape}")

    # ── Gravity component windows ────────────────────────────────────────────
    print("Applying lowpass (gravity) filter …")
    acc_grav = butter_lowpass(acc)
    print("Creating sliding windows (gravity) …")
    X_grav, _, _ = sliding_windows(acc_grav, lbl, sub)
    print(f"  Windows: {X_grav.shape}")

    # ── Combine bandpass (3 ch) + gravity (3 ch) = 6 ch ─────────────────────
    X6 = np.concatenate([X_bp, X_grav], axis=-1)
    print(f"Combined (6 ch): {X6.shape}")

    # ── Feature engineering ──────────────────────────────────────────────────
    print("\nStep 1: per-subject normalisation")
    X_norm = normalize_per_subject(X6, groups)

    print("\nStep 2: magnitude channel")
    X_mag  = add_magnitude_channel(X_norm)          # 7 ch
    print(f"  {X_mag.shape}")

    print("\nStep 3: directional features")
    X_dir  = add_directional_features(X_mag)        # 14 ch  (3 grav_mean + skew + pos + neg)
    print(f"  {X_dir.shape}")

    print("\nStep 4: domain channel")
    X_dom  = add_domain_feature(X_dir, groups)      # 15 ch
    print(f"  {X_dom.shape}")

    X_dom = np.nan_to_num(X_dom, nan=0.0, posinf=0.0, neginf=0.0)
    
    return X_dom, y, groups


def run(parquet_path: str, save_dir: str = "."):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── Build windows ────────────────────────────────────────────────────────
    X, y, groups = build_windows_from_parquet(parquet_path)

    # ── Subject-stratified split  70 / 15 / 15 ───────────────────────────────
    print("\nStep 5: subject-stratified split")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(gss.split(X, y, groups))
    X_train, y_train = X[train_idx], y[train_idx]
    g_train          = groups[train_idx]
    X_temp,  y_temp  = X[temp_idx],  y[temp_idx]
    g_temp           = groups[temp_idx]

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, test_idx = next(gss2.split(X_temp, y_temp, g_temp))
    X_val,  y_val  = X_temp[val_idx],  y_temp[val_idx]
    X_test, y_test = X_temp[test_idx], y_temp[test_idx]

    print(f"  Before aug → Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # ── Balance training set ─────────────────────────────────────────────────
    print("\nStep 6: balancing training set (target 8000/class, 4000 for lying_down/running, dataset-stratified)")
    X_train, y_train = balance_dataset(
        X_train, y_train, g_train, target_per_class=8000,
        target_overrides={"lying_down": 4000, "running": 4000},
    )

    # ── Final normalisation ───────────────────────────────────────────────────
    X_train, X_val, X_test, norm_mean, norm_std = normalize_split(X_train, X_val, X_test)

    print(f"\nFinal shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_val  : {X_val.shape}")
    print(f"  X_test : {X_test.shape}")
    print(f"  Channels: {X_train.shape[2]}")

    # ── DataLoaders ──────────────────────────────────────────────────────────
    train_ds = HARDataset(X_train, y_train)
    val_ds   = HARDataset(X_val,   y_val)
    test_ds  = HARDataset(X_test,  y_test)

    # pin_memory + num_workers speed things up on a local GPU
    loader_kw = dict(batch_size=BATCH_SIZE,
                     pin_memory=(DEVICE.type == "cuda"),
                     num_workers=4)
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kw)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kw)

    # ── Build model ───────────────────────────────────────────────────────────
    n_channels = X_train.shape[2]   # 15
    print(f"\nBuilding model — input shape ({WINDOW_SAMP}, {n_channels})")
    model = HARCNN_SE_LSTM(n_channels=n_channels).to(DEVICE)
    print(model)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    class_weights = compute_class_weights(y_train)

    # ── Train ─────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60 + "\nTraining\n" + "=" * 60)
    print(f"X_train NaN: {np.isnan(X_train).any()}, Inf: {np.isinf(X_train).any()}")
    print(f"X_val   NaN: {np.isnan(X_val).any()},   Inf: {np.isinf(X_val).any()}")
    print(f"X_train min: {X_train.min():.4f}, max: {X_train.max():.4f}")
    print(f"y_train unique: {np.unique(y_train)}")  
    model, history = train(model, train_loader, val_loader, class_weights)

    # ── Save checkpoint ───────────────────────────────────────────────────────
    ckpt_path = save_dir / "har_model.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "n_channels": n_channels,
        "label_names": UNIFIED_LABELS,
        # Saved so inference can apply the identical global normalization instead of
        # inventing its own from a single small recording (see normalize_split).
        "norm_mean": norm_mean,
        "norm_std": norm_std,
    }, ckpt_path)
    print(f"\nCheckpoint saved → {ckpt_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_history(history, save_path=str(save_dir / "training_curves.png"))

    # ── Test evaluation ────────────────────────────────────────────────────────
    print("\n" + "=" * 60 + "\nTest-set evaluation\n" + "=" * 60)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    test_loss, test_acc, y_pred, y_true = evaluate(model, test_loader, criterion)
    print(f"Test accuracy : {test_acc:.4f}")
    print(f"Test loss     : {test_loss:.4f}")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=UNIFIED_LABELS, digits=3))
    plot_confusion(y_true, y_pred, save_path=str(save_dir / "confusion_matrix.png"))


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    DEFAULT_PARQUET  = Path(__file__).parent / "dataset_6_50hz_proper.parquet"
    DEFAULT_SAVE_DIR = Path(__file__).parent / "har_output_v6"

    parser = argparse.ArgumentParser(description="HAR PyTorch pipeline")
    parser.add_argument("--parquet", default=str(DEFAULT_PARQUET),
                        help=f"Path to the training parquet (default: {DEFAULT_PARQUET.name})")
    parser.add_argument("--save_dir", default=str(DEFAULT_SAVE_DIR),
                        help=f"Directory for checkpoints and plots (default: {DEFAULT_SAVE_DIR.name}/, "
                             "resolved next to this script)")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help=f"Max epochs (default: {EPOCHS})")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE,
                        help=f"Batch size (default: {BATCH_SIZE})")
    args = parser.parse_args()

    EPOCHS     = args.epochs
    BATCH_SIZE = args.batch_size

    run(parquet_path=args.parquet, save_dir=args.save_dir)