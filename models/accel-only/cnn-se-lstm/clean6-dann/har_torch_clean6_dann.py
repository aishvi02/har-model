# -*- coding: utf-8 -*-
"""
CNN+SE+LSTM on clean_dataset_6 (dataset_6_clean_windowed.parquet), with
domain-adversarial training (DANN) replacing the passive domain-ID
channel used by har_torch.py's default recipe.

Reuses har_torch.py's feature-engineering pipeline (bandpass/gravity
split, magnitude channel, directional features, per-subject
normalization, augmentation-balancing) almost unchanged -- the two real
differences from har_torch.py:

  1. Windows come from the already-built, already-cleaned, merged-stairs
     clean_dataset_6 parquet (150 samples @ 50Hz) instead of being
     re-derived from the raw continuous stream. Since we only have
     pre-cut windows here (not the continuous per-subject signal),
     bandpass/lowpass filtering runs per-window instead of per-continuous
     -recording -- same tradeoff already made for BioPM's build_dataset.py
     (each window is far longer than the filtfilt padlen needed for a
     stable order-4 Butterworth, so edge effects are negligible).
  2. har_torch.py's `add_domain_feature` gives the model an oracle
     "which of 6 known sources is this" channel -- not available for a
     genuinely new device at inference time. This script drops that
     channel and instead adds a DANN domain-adversarial head (gradient
     reversal layer) on the pooled LSTM feature, so the shared
     representation is pushed toward domain-invariance instead of being
     told the answer directly.

clean_dataset_6's own subject-wise train/val/test split is used as-is
(same split BioPM's clean6 experiments used), so results are directly
comparable across model architectures.

Usage:
    python har_torch_clean6_dann.py
    python har_torch_clean6_dann.py --no-domain-adversarial   # ablation
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).parent))
from har_torch import (  # noqa: E402  (reuse the existing, working pipeline)
    butter_bandpass, butter_lowpass, add_magnitude_channel, add_directional_features,
    normalize_per_subject, normalize_split, balance_dataset, compute_class_weights,
    HARDataset, HARCNN_SE_LSTM, evaluate as _unused_evaluate, DEVICE,
    UNIFIED_LABELS, NUM_CLASSES, LABEL2IDX, _encode_subject_ids,
    DATASET_NAMES, plot_confusion,
)

ROOT = Path(__file__).parent
CLEAN6_PARQUET = Path(r"D:\har project(RAEH)\clean_dataset_6\dataset_6_clean_windowed.parquet")
SAVE_DIR = ROOT / "har_output_clean6_dann"
DOMAIN_MAP = {name: i for i, name in enumerate(DATASET_NAMES)}
N_DOMAINS = len(DATASET_NAMES)


# ---------------------------------------------------------------------------
# Domain-adversarial head (mirrors bio_pm_model/model.py's DANN mechanism)
# ---------------------------------------------------------------------------
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd):
    return GradientReversal.apply(x, lambd)


class DomainHead(nn.Module):
    def __init__(self, feat_dim, n_domains, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_domains),
        )

    def forward(self, feat, lambd):
        return self.net(grad_reverse(feat, lambd))


def domain_lambda_schedule(progress: float, lambda_max: float) -> float:
    return lambda_max * (2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0)


class HARCNN_SE_LSTM_DANN(HARCNN_SE_LSTM):
    """Same backbone as HARCNN_SE_LSTM, plus a DANN domain head that shares
    the pooled pre-classifier feature. forward() now returns (logits, feat)."""

    def __init__(self, n_channels, num_classes, n_domains, domain_hidden=64, dropout=0.3):
        super().__init__(n_channels, num_classes)
        feat_dim = 64 * (2 if self.bidirectional else 1)
        self.domain_head = DomainHead(feat_dim, n_domains, hidden=domain_hidden, dropout=dropout)

    def forward_feat(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        if self.bidirectional:
            fwd_last = x[:, -1, :64]
            bwd_first = x[:, 0, 64:]
            feat = torch.cat([fwd_last, bwd_first], dim=1)
        else:
            feat = x[:, -1, :]
        return feat

    def forward(self, x):
        feat = self.forward_feat(x)
        return self.head(feat), feat


# ---------------------------------------------------------------------------
# Data loading: clean_dataset_6 -> same 15->14ch feature pipeline as har_torch.py
# ---------------------------------------------------------------------------
def load_clean6_split(df: pd.DataFrame, split: str):
    d = df[df["split"] == split].reset_index(drop=True)
    xcols = [f"accel_x_t{t:03d}" for t in range(150)]
    ycols = [f"accel_y_t{t:03d}" for t in range(150)]
    zcols = [f"accel_z_t{t:03d}" for t in range(150)]
    acc = np.stack([d[xcols].to_numpy(), d[ycols].to_numpy(), d[zcols].to_numpy()],
                   axis=-1).astype(np.float32)                      # (N, 150, 3) m/s^2
    lbl = d["label"].map(LABEL2IDX).to_numpy().astype(int)
    sub = _encode_subject_ids(d)
    domain_id = d["dataset"].map(DOMAIN_MAP).to_numpy().astype(int)
    return acc, lbl, sub, domain_id


def per_window_bandpass_gravity(acc: np.ndarray) -> np.ndarray:
    """(N, 150, 3) -> (N, 150, 6) [bandpass(3) | lowpass/gravity(3)], filtered
    independently per window (see module docstring)."""
    bp = np.stack([butter_bandpass(w) for w in acc])
    grav = np.stack([butter_lowpass(w) for w in acc])
    return np.concatenate([bp, grav], axis=-1)


def build_features(df: pd.DataFrame, split: str):
    print(f"\n[{split}] loading + filtering ...")
    acc, lbl, sub, domain_id = load_clean6_split(df, split)
    X6 = per_window_bandpass_gravity(acc)
    print(f"  [{split}] bandpass+gravity: {X6.shape}")
    X_norm = normalize_per_subject(X6, sub)
    X_mag = add_magnitude_channel(X_norm)
    X_dir = add_directional_features(X_mag)      # 14 ch total (no domain oracle channel)
    X_dir = np.nan_to_num(X_dir, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  [{split}] final features: {X_dir.shape}")
    return X_dir, lbl, sub, domain_id


def train_dann(model, train_loader, val_loader, class_weights, domain_weights,
               use_domain, epochs, patience, lr, domain_lambda_max, domain_loss_weight,
               grad_clip):
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    domain_criterion = nn.CrossEntropyLoss(weight=domain_weights) if use_domain else None
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.3,
                                                      patience=8, min_lr=1e-6)

    best_val_f1, best_state, wait = -1.0, None, 0
    steps_per_epoch = len(train_loader)
    total_steps = max(1, steps_per_epoch * epochs)
    global_step = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_cls, total_dom, correct, total = 0.0, 0.0, 0.0, 0, 0
        for X_batch, y_batch, d_batch in train_loader:
            X_batch, y_batch, d_batch = X_batch.to(DEVICE), y_batch.to(DEVICE), d_batch.to(DEVICE)
            optimizer.zero_grad()
            logits, feat = model(X_batch)
            cls_loss = criterion(logits, y_batch)
            loss = cls_loss
            if use_domain:
                progress = global_step / total_steps
                lambd = domain_lambda_schedule(progress, domain_lambda_max)
                dom_logits = model.domain_head(feat, lambd)
                dom_loss = domain_criterion(dom_logits, d_batch)
                loss = loss + domain_loss_weight * dom_loss
                total_dom += dom_loss.item() * len(y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            total_loss += loss.item() * len(y_batch)
            total_cls += cls_loss.item() * len(y_batch)
            correct += (logits.argmax(1) == y_batch).sum().item()
            total += len(y_batch)
            global_step += 1

        tr_loss, tr_acc = total_loss / total, correct / total

        model.eval()
        vl_loss, vl_correct, vl_total = 0.0, 0, 0
        all_pred, all_true = [], []
        with torch.no_grad():
            for X_batch, y_batch, d_batch in val_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                logits, _feat = model(X_batch)
                loss = criterion(logits, y_batch)
                vl_loss += loss.item() * len(y_batch)
                preds = logits.argmax(1)
                vl_correct += (preds == y_batch).sum().item()
                vl_total += len(y_batch)
                all_pred.extend(preds.cpu().numpy())
                all_true.extend(y_batch.cpu().numpy())
        vl_loss /= vl_total
        vl_acc = vl_correct / vl_total
        vl_f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)
        scheduler.step(vl_loss)

        history["train_loss"].append(tr_loss); history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc); history["val_acc"].append(vl_acc)
        history["val_f1"].append(vl_f1)

        dom_str = f" | dom_loss={total_dom/total:.4f}" if use_domain else ""
        print(f"Epoch {epoch:3d}/{epochs}  train_loss={tr_loss:.4f}(cls={total_cls/total:.4f}{dom_str})  "
              f"train_acc={tr_acc:.4f}  val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}  val_macroF1={vl_f1:.4f}")

        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    model.load_state_dict(best_state)
    return model, history, best_val_f1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--no-domain-adversarial", action="store_true")
    p.add_argument("--domain-lambda-max", type=float, default=1.0)
    p.add_argument("--domain-loss-weight", type=float, default=1.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    args = p.parse_args()

    use_domain = not args.no_domain_adversarial
    tag = "dann" if use_domain else "nodann"
    save_dir = ROOT / f"har_output_clean6_{tag}"
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {DEVICE}")
    df = pd.read_parquet(CLEAN6_PARQUET)
    print(f"clean_dataset_6: {len(df):,} rows, labels={sorted(df['label'].unique())}, "
          f"datasets={sorted(df['dataset'].unique())}")

    X_train, y_train, g_train, d_train = build_features(df, "train")
    X_val, y_val, g_val, d_val = build_features(df, "val")
    X_test, y_test, g_test, d_test = build_features(df, "test")

    print("\nBalancing training set (target 8000/class, 4000 for lying_down/running)")
    # balance_dataset only returns (X, y); re-derive matching domain ids by re-running the
    # same stratified selection is unnecessary here -- resample domain ids alongside X/y by
    # passing indices through a light wrapper.
    from har_torch import _get_domain_bucket
    rng = np.random.RandomState(42)

    def balance_with_domain(X, y, groups, domain, target_per_class=8000, overrides=None):
        overrides = overrides or {}
        bucket = _get_domain_bucket(groups)
        X_bal, y_bal, d_bal = [], [], []
        for cls in range(NUM_CLASSES):
            cls_name = UNIFIED_LABELS[cls]
            target = overrides.get(cls_name, target_per_class)
            idx = np.where(y == cls)[0]
            n = len(idx)
            if n == 0:
                continue
            if n >= target:
                chosen = rng.choice(idx, target, replace=False)
            else:
                extra = rng.choice(idx, target - n, replace=True)
                chosen = np.concatenate([idx, extra])
            X_bal.append(X[chosen]); y_bal.append(y[chosen]); d_bal.append(domain[chosen])
        X_bal, y_bal, d_bal = np.concatenate(X_bal), np.concatenate(y_bal), np.concatenate(d_bal)
        perm = rng.permutation(len(X_bal))
        return X_bal[perm], y_bal[perm], d_bal[perm]

    X_train, y_train, d_train = balance_with_domain(
        X_train, y_train, g_train, d_train, target_per_class=8000,
        overrides={"lying_down": 4000, "running": 4000})

    X_train, X_val, X_test, norm_mean, norm_std = normalize_split(X_train, X_val, X_test)
    print(f"\nFinal shapes: train={X_train.shape} val={X_val.shape} test={X_test.shape}")

    class DomainDataset(torch.utils.data.Dataset):
        def __init__(self, X, y, d):
            self.X = torch.from_numpy(X.transpose(0, 2, 1))
            self.y = torch.from_numpy(y.astype(np.int64))
            self.d = torch.from_numpy(d.astype(np.int64))

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            return self.X[i], self.y[i], self.d[i]

    loader_kw = dict(batch_size=args.batch_size, pin_memory=(DEVICE.type == "cuda"), num_workers=0)
    train_loader = DataLoader(DomainDataset(X_train, y_train, d_train), shuffle=True, **loader_kw)
    val_loader = DataLoader(DomainDataset(X_val, y_val, d_val), shuffle=False, **loader_kw)
    test_loader = DataLoader(DomainDataset(X_test, y_test, d_test), shuffle=False, **loader_kw)

    n_channels = X_train.shape[2]
    model = HARCNN_SE_LSTM_DANN(n_channels, NUM_CLASSES, N_DOMAINS).to(DEVICE)
    print(f"Channels: {n_channels}, domain-adversarial: {use_domain}")
    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    class_weights = compute_class_weights(y_train)
    domain_weights = None
    if use_domain:
        dom_counts = np.bincount(d_train, minlength=N_DOMAINS).astype(float)
        domain_weights = torch.tensor(
            np.where(dom_counts > 0, len(d_train) / (N_DOMAINS * dom_counts), 1.0),
            dtype=torch.float32).to(DEVICE)

    model, history, best_val_f1 = train_dann(
        model, train_loader, val_loader, class_weights, domain_weights, use_domain,
        epochs=args.epochs, patience=args.patience, lr=args.lr,
        domain_lambda_max=args.domain_lambda_max, domain_loss_weight=args.domain_loss_weight,
        grad_clip=args.grad_clip)

    ckpt_path = save_dir / "har_model_clean6.pt"
    torch.save({
        "model_state_dict": model.state_dict(), "n_channels": n_channels,
        "n_domains": N_DOMAINS, "use_domain": use_domain,
        "label_names": UNIFIED_LABELS, "domain_names": DATASET_NAMES,
        "norm_mean": norm_mean, "norm_std": norm_std, "val_macro_f1": best_val_f1,
    }, ckpt_path)
    print(f"\nCheckpoint saved -> {ckpt_path}")

    print("\n" + "=" * 60 + "\nTest-set evaluation\n" + "=" * 60)
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for X_batch, y_batch, _d in test_loader:
            logits, _feat = model(X_batch.to(DEVICE))
            all_pred.extend(logits.argmax(1).cpu().numpy())
            all_true.extend(y_batch.numpy())
    all_pred, all_true = np.array(all_pred), np.array(all_true)
    test_acc = (all_pred == all_true).mean()
    test_f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)
    print(f"Test accuracy : {test_acc:.4f}")
    print(f"Test macro-F1 : {test_f1:.4f}")
    print(classification_report(all_true, all_pred, target_names=UNIFIED_LABELS, digits=3))
    plot_confusion(all_true, all_pred, save_path=str(save_dir / "confusion_matrix.png"))


if __name__ == "__main__":
    main()
