"""
Fine-tune OxWearables SSL-HARNet on your 4-dataset accelerometer parquet.

Requirements:
    pip install torch pandas pyarrow numpy scikit-learn tqdm

Usage:
    python finetune_ssl_wearables.py --parquet path/to/datasets_4_acc.parquet
"""

import argparse
import datetime
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm
from collections import Counter

# Windows' default console codepage (cp1252) can't encode the unicode
# checkmarks/arrows used in the prints below — force utf-8 so this doesn't
# crash before training even starts.
if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


class _Tee:
    """Duplicates writes to multiple streams (e.g. console + log file)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def _next_log_path(stem: str = "finetune_log") -> Path:
    """finetune_log.txt, finetune_log2.txt, ... — never overwrites a past run,
    same numbering convention as cnn+se+lstm model/har_output_v6/train_log*.txt."""
    out_dir = Path(__file__).resolve().parent
    path = out_dir / f"{stem}.txt"
    n = 2
    while path.exists():
        path = out_dir / f"{stem}{n}.txt"
        n += 1
    return path

# ──────────────────────────────────────────────────────────────
# 1. Config
# ──────────────────────────────────────────────────────────────
WINDOW_SEC   = 5         # 5 / 10 / 30
HZ           = 30
WINDOW_LEN   = WINDOW_SEC * HZ   # 300 for 10 s
STRIDE       = WINDOW_LEN // 2   # 50 % overlap
BATCH_SIZE   = 64
EPOCHS       = 35        # upper cap — early stopping (PATIENCE) decides actual length
PATIENCE     = 6         # stop if val_macro_F1 hasn't improved in this many epochs
LR           = 1e-3
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
SEED         = 42
G_MS2        = 9.80665   # for the parquet-units sanity check below

LABELS = sorted([
    "jogging", "lying_down", "running", "sitting",
    "stairs", "standing", "walking"
])
LABEL2IDX = {l: i for i, l in enumerate(LABELS)}
NUM_CLASSES = len(LABELS)


# ──────────────────────────────────────────────────────────────
# 2. Windowing
# ──────────────────────────────────────────────────────────────
def make_windows(df: pd.DataFrame):
    """
    Convert continuous time-series into fixed-length windows.
    Returns X (N, 3, T), y (N,), subject_ids (N,)

    Windows are drawn only from contiguous (subject_id, unified_label) runs,
    so a window never straddles two different activities — a subject's rows
    commonly contain several back-to-back activities (e.g. standing then
    sitting then walking), and windowing by subject_id alone would silently
    blend two activities into one training example at each boundary.
    """
    X, y, subjects = [], [], []

    for (subj, _), g in df.groupby(["subject_id", "unified_label"], sort=False):
        g = g.sort_index()                       # keep temporal order
        acc = g[["accel_x", "accel_y", "accel_z"]].values.astype(np.float32)
        lab = g["unified_label"].values

        for start in range(0, len(acc) - WINDOW_LEN + 1, STRIDE):
            end = start + WINDOW_LEN
            window = acc[start:end]              # (T, 3)
            window_labels = lab[start:end]

            # majority vote for the window label (all rows share one label
            # here since we already grouped by unified_label, but kept for
            # safety/clarity)
            majority = Counter(window_labels).most_common(1)[0][0]
            if majority not in LABEL2IDX:
                continue

            X.append(window.T)                   # → (3, T)
            y.append(LABEL2IDX[majority])
            subjects.append(subj)

    X = np.stack(X)          # (N, 3, T)
    y = np.array(y)
    subjects = np.array(subjects)
    print(f"Created {len(X):,} windows of shape {X.shape[1:]}")
    return X, y, subjects


def check_units_are_g(df: pd.DataFrame) -> None:
    """
    HARNet's pretrained feature_extractor expects accelerometer values in g
    (resting magnitude ≈1.0). Source datasets ship raw m/s^2 (resting
    magnitude ≈9.8) — if dataset_4_pretrain_.py's /G_MS2 conversion wasn't
    applied, silently training here would produce garbage. Fail loudly
    instead.
    """
    sample = df[["accel_x", "accel_y", "accel_z"]].sample(
        n=min(50_000, len(df)), random_state=SEED
    ).values
    median_mag = float(np.median(np.linalg.norm(sample, axis=1)))
    if median_mag > 3.0:
        raise ValueError(
            f"Median accel magnitude is {median_mag:.2f} — this looks like m/s^2, "
            f"not g (expected ≈1.0). Re-export the parquet with dataset_4_pretrain_.py's "
            f"/G_MS2 conversion applied before fine-tuning, or HARNet's pretrained "
            f"feature_extractor will see badly out-of-distribution input."
        )
    print(f"  ✓ units check passed (median resting magnitude ≈{median_mag:.3f}g)")


# ──────────────────────────────────────────────────────────────
# 3. Dataset
# ──────────────────────────────────────────────────────────────
class AccelDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ──────────────────────────────────────────────────────────────
# 4. Model loading (torch.hub)
# ──────────────────────────────────────────────────────────────
def load_pretrained_model():
    """
    Loads harnet10 with pretrained feature extractor.
    Classifier head is randomly initialised → we will train it.
    """
    repo = "OxWearables/ssl-wearables"
    model_name = {5: "harnet5", 10: "harnet10", 30: "harnet30"}[WINDOW_SEC]

    print(f"Loading {model_name} (pretrained feature extractor) …")
    model = torch.hub.load(
        repo,
        model_name,
        class_num=NUM_CLASSES,   # 7 classes
        pretrained=True,
        trust_repo=True,
    )
    model = model.to(DEVICE)
    return model


# ──────────────────────────────────────────────────────────────
# 5. Training / evaluation helpers
# ──────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_true = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        logits = model(x)
        preds = logits.argmax(1).cpu().numpy()
        all_preds.append(preds)
        all_true.append(y.numpy())
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_preds)
    f1 = f1_score(y_true, y_pred, average="macro")
    return y_true, y_pred, f1


# ──────────────────────────────────────────────────────────────
# 6. Main
# ──────────────────────────────────────────────────────────────
def main(args):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    if args.data_dir:
        # ── fast path: use already-exported, already g-corrected windows ──
        print(f"Loading precomputed windows from {args.data_dir} …")
        X = np.load(os.path.join(args.data_dir, "X.npy"))
        y = np.load(os.path.join(args.data_dir, "Y.npy"))
        subjects = np.load(os.path.join(args.data_dir, "pid.npy"), allow_pickle=True)
        label_map = np.load(os.path.join(args.data_dir, "label_map.npy"), allow_pickle=True).item()

        expected_labels = [label_map[i] for i in range(len(label_map))]
        assert expected_labels == LABELS, (
            f"label_map.npy order {expected_labels} doesn't match this script's "
            f"LABELS {LABELS} — index/label mismatch would silently corrupt training."
        )
        assert X.shape[1:] == (3, WINDOW_LEN), (
            f"X.npy window length {X.shape[-1]} != expected {WINDOW_LEN} for "
            f"WINDOW_SEC={WINDOW_SEC}. Re-export with matching HARNET_WINLEN."
        )
        median_mag = float(np.median(np.linalg.norm(X, axis=1)))
        if median_mag > 3.0:
            raise ValueError(
                f"X.npy median magnitude is {median_mag:.2f} — expected ≈1.0g. "
                f"This looks like it wasn't converted from m/s^2 to g."
            )
        print(f"  ✓ units check passed (median resting magnitude ≈{median_mag:.3f}g)")
        print(f"Loaded {len(X):,} windows of shape {X.shape[1:]}")
    else:
        # ── load data ────────────────────────────────────────────
        print("Reading parquet …")
        df = pd.read_parquet(args.parquet)
        print(f"Raw rows: {len(df):,} | subjects: {df['subject_id'].nunique()}")
        check_units_are_g(df)

        # optional: keep only the 7 target labels (already the case)
        df = df[df["unified_label"].isin(LABELS)].reset_index(drop=True)

        # ── windowing ────────────────────────────────────────────
        X, y, subjects = make_windows(df)

    # ── subject-wise split, stratified by source dataset ─────
    # subjects are "<dataset>_<id>" (e.g. "pamap2_101"); splitting on the raw
    # subject list without stratifying by dataset can leave a split with zero
    # subjects from some source datasets (e.g. all of pamap2/hhar landing in
    # train+test but not val) since some datasets have as few as 7-10
    # subjects total. That makes val an unreliable proxy for test and can
    # pick a "best" checkpoint that doesn't actually generalize. Splitting
    # within each dataset first guarantees every split sees every source.
    unique_subjects = np.unique(subjects)
    subj_dataset = np.array([s.split("_")[0] for s in unique_subjects])

    train_subj, val_subj, test_subj = [], [], []
    for ds in np.unique(subj_dataset):
        ds_subj = unique_subjects[subj_dataset == ds]
        if len(ds_subj) < 5:
            # too few subjects to split 3 ways without an empty split —
            # put them all in train rather than silently dropping a split.
            train_subj.extend(ds_subj)
            continue
        ds_train, ds_test = train_test_split(ds_subj, test_size=0.2, random_state=SEED)
        ds_train, ds_val = train_test_split(ds_train, test_size=0.15, random_state=SEED)
        train_subj.extend(ds_train)
        val_subj.extend(ds_val)
        test_subj.extend(ds_test)

    train_subj = np.array(train_subj)
    val_subj   = np.array(val_subj)
    test_subj  = np.array(test_subj)

    print("Split subject counts per dataset:")
    for ds in np.unique(subj_dataset):
        n_tr = sum(1 for s in train_subj if s.split("_")[0] == ds)
        n_va = sum(1 for s in val_subj if s.split("_")[0] == ds)
        n_te = sum(1 for s in test_subj if s.split("_")[0] == ds)
        print(f"  {ds:12s} train={n_tr:2d}  val={n_va:2d}  test={n_te:2d}")

    def mask(subj_list):
        return np.isin(subjects, subj_list)

    X_train, y_train = X[mask(train_subj)], y[mask(train_subj)]
    X_val,   y_val   = X[mask(val_subj)],   y[mask(val_subj)]
    X_test,  y_test  = X[mask(test_subj)],  y[mask(test_subj)]

    print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    train_loader = DataLoader(AccelDataset(X_train, y_train),
                              batch_size=BATCH_SIZE, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(AccelDataset(X_val,   y_val),
                              batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    test_loader  = DataLoader(AccelDataset(X_test,  y_test),
                              batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # ── model ────────────────────────────────────────────────
    model = load_pretrained_model()

    # Freeze feature extractor for the first few epochs (optional but recommended)
    for name, param in model.named_parameters():
        if "classifier" not in name:
            param.requires_grad = False
    print("Feature extractor frozen – training classifier head only for first epochs")

    if args.class_weight:
        # Class-weighted loss: same "balanced" formula as the CNN+LSTM+SE
        # baseline (weight_c = N / (num_classes * count_c)) so under-
        # represented classes (e.g. lying_down at 2,735 windows vs. walking
        # at 8,365) contribute as much to the gradient, on average, as
        # over-represented ones. NOTE: this measurably improves the
        # in-distribution held-out macro F1 (+0.008) but was found to hurt
        # out-of-distribution generalization on real external recordings
        # (accel.csv macro F1 0.305 -> 0.000, gyro_acc_ppg 0.254 -> 0.232) —
        # it shifts decision boundaries in a way that only pays off on this
        # training distribution. Use --no_class_weight for a checkpoint
        # meant to generalize to new devices/subjects.
        class_counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(np.float32)
        class_weights = len(y_train) / (NUM_CLASSES * class_counts)
        class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
        print("Class weights:", {LABELS[i]: round(float(w), 3) for i, w in enumerate(class_weights)})
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        print("Class weights: disabled (--no_class_weight)")
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR
    )

    best_val_f1 = 0.0
    best_state  = None
    epochs_since_improvement = 0

    # ── training loop ────────────────────────────────────────
    # EPOCHS is an upper cap, not a target — transfer learning on a pretrained
    # backbone converges fast, and once the backbone unfreezes (epoch 6) the
    # model can overfit within a handful of epochs on a dataset this size.
    # Early stopping on val macro F1 (patience-based, same idea as the
    # CNN+LSTM+SE baseline's early stopping) lets training run only as long
    # as it's actually still generalizing, instead of guessing a fixed count.
    for epoch in range(1, EPOCHS + 1):
        # unfreeze everything after epoch 5
        if epoch == 6:
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.Adam(model.parameters(), lr=LR / 5)
            print("→ Unfroze entire network, lowered LR")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        _, _, val_f1 = evaluate(model, val_loader)

        print(f"Epoch {epoch:02d} | loss {train_loss:.4f} | "
              f"train_acc {train_acc:.3f} | val_macro_F1 {val_f1:.3f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
            if epoch >= 6 and epochs_since_improvement >= PATIENCE:
                print(f"→ No val_macro_F1 improvement for {PATIENCE} epochs, "
                      f"stopping early at epoch {epoch}.")
                break

    # ── final test ───────────────────────────────────────────
    model.load_state_dict(best_state)
    y_true, y_pred, test_f1 = evaluate(model, test_loader)

    print("\n══════════ Test results ══════════")
    print(f"Macro F1: {test_f1:.4f}")
    print(classification_report(y_true, y_pred))

    # save
    torch.save({
        "model_state": best_state,
        "labels": LABELS,
        "window_sec": WINDOW_SEC,
        "hz": HZ,
    }, args.out)
    print(f"\nSaved best model → {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default=None,
                        help="Path to datasets_4_acc.parquet (windowed fresh from raw rows)")
    parser.add_argument("--data_dir", default=None,
                        help="Folder containing precomputed X.npy/Y.npy/pid.npy/label_map.npy "
                             "(skips windowing entirely — use this if you already ran "
                             "export_harnet_windows())")
    parser.add_argument("--out", default="harnet5_finetuned.pt",
                        help="Where to save the fine-tuned weights")
    parser.add_argument("--no_class_weight", dest="class_weight", action="store_false",
                        help="Disable balanced class weighting in the loss. Found to "
                             "generalize better to out-of-distribution data (a new "
                             "device/subject) at a small cost to in-distribution held-out F1.")
    parser.set_defaults(class_weight=True)
    args = parser.parse_args()
    if not args.parquet and not args.data_dir:
        parser.error("Provide either --parquet or --data_dir")

    log_path = _next_log_path()
    log_file = open(log_path, "w", encoding="utf-8")
    console_stdout = sys.stdout
    sys.stdout = _Tee(console_stdout, log_file)
    print(f"Log file: {log_path}")
    print(f"Started: {datetime.datetime.now().isoformat(timespec='seconds')}")
    print(f"Config: WINDOW_SEC={WINDOW_SEC} EPOCHS={EPOCHS} PATIENCE={PATIENCE} "
          f"BATCH_SIZE={BATCH_SIZE} LR={LR} args={vars(args)}")
    try:
        main(args)
    finally:
        print(f"Finished: {datetime.datetime.now().isoformat(timespec='seconds')}")
        sys.stdout = console_stdout   # restore before closing so later
        log_file.close()              # shutdown flushes don't hit a closed file