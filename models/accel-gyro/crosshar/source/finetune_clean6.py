"""
Finetune CrossHAR's pretrained masked-reconstruction encoder on
clean_dataset_6, with domain-adversarial training (DANN).

Format bridge: clean_dataset_6 windows are 150 samples @ 50Hz, accel-only
(3ch); CrossHAR's encoder was pretrained on 120 samples @ 50Hz (2.4s),
6ch (accel+gyro), with a fixed-size learned positional embedding table
(``nn.Embedding(cfg.seq_len=120, cfg.hidden)`` in models.py's
``Embeddings``) -- feeding a longer sequence would index out of that
table. So each window is:
  1. cropped to its first 120 of 150 samples (same 50Hz rate, just a
     shorter slice -- not resampled, so no distortion of the signal's
     time-density),
  2. accel converted to g via /9.8 (matching build_dataset.py's own
     convention for this project's CrossHAR corpus, not the 9.80665
     convention used elsewhere),
  3. gyro zero-filled -- clean_dataset_6 is accel-only, and this is
     the exact strategy build_dataset.py already uses for its
     "realworld" source (also accel-only): "the model relies on the
     other 5 sources to learn the accel-only case robustly".

``IMUWindowDataset`` (data_utils.py) already per-window instance-norms
every input, so no separate per-subject normalization step is added here
-- it would be redundant with (and finer-grained than) instance norm.

Usage:
    python finetune_clean6_dann.py
    python finetune_clean6_dann.py --no-domain-adversarial   # ablation
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from models import ModelConfig, MaskedModel4Pretrain, ClassifierHead
from data_utils import IMUWindowDataset, set_seeds, get_device

ROOT = Path(__file__).parent
SAVED_DIR = ROOT / "saved"
OUT_DIR = ROOT / "output_clean6"
CLEAN6_PARQUET = Path(r"D:\har project(RAEH)\clean_dataset_6\dataset_6_clean_windowed.parquet")

CROP_LEN = 120     # crosshar's fixed positional-embedding length
G = 9.8            # matches build_dataset.py's own accel normalization convention
DATASET_NAMES = ["hhar", "mhealth", "pamap2", "realworld", "wisdm", "wristppg"]
DOMAIN_MAP = {name: i for i, name in enumerate(DATASET_NAMES)}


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
    def __init__(self, hidden, n_domains, head_hidden=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, head_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(head_hidden, n_domains),
        )

    def forward(self, feat, lambd):
        return self.net(grad_reverse(feat, lambd))


def domain_lambda_schedule(progress: float, lambda_max: float) -> float:
    return lambda_max * (2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0)


class CrossHARClassifierDANN(nn.Module):
    """Same encoder + ClassifierHead as CrossHARClassifier, plus a DANN
    domain head sharing the mean-pooled encoder representation."""

    def __init__(self, model_cfg, num_classes, n_domains, domain_hidden=64, dropout=0.1):
        super().__init__()
        self.encoder = MaskedModel4Pretrain(model_cfg, output_embed=True)
        self.head = ClassifierHead(model_cfg.hidden, num_classes, dropout=dropout)
        self.domain_head = DomainHead(model_cfg.hidden, n_domains, dropout=dropout)

    def forward(self, x):
        rep = self.encoder(x)              # (B, L, hidden)
        pooled = rep.mean(dim=1)           # (B, hidden) -- same pooling ClassifierHead does internally
        logits = self.head.fc(self.head.dropout(pooled))
        return logits, pooled


def load_clean6_split(df: pd.DataFrame, split: str):
    d = df[df["split"] == split].reset_index(drop=True)
    xcols = [f"accel_x_t{t:03d}" for t in range(CROP_LEN)]   # first 120 of 150 timesteps
    ycols = [f"accel_y_t{t:03d}" for t in range(CROP_LEN)]
    zcols = [f"accel_z_t{t:03d}" for t in range(CROP_LEN)]
    acc = np.stack([d[xcols].to_numpy(), d[ycols].to_numpy(), d[zcols].to_numpy()],
                   axis=-1).astype(np.float32) / G           # (N, 120, 3) -> g units
    gyro_zero = np.zeros_like(acc)
    x6 = np.concatenate([acc, gyro_zero], axis=-1)            # (N, 120, 6)

    labels_sorted = sorted(df["label"].unique())
    label_to_id = {l: i for i, l in enumerate(labels_sorted)}
    lbl = d["label"].map(label_to_id).to_numpy().astype(int)
    domain_id = d["dataset"].map(DOMAIN_MAP).to_numpy().astype(int)
    return x6, lbl, domain_id, labels_sorted


def evaluate(model, dl, device):
    model.eval()
    all_pred, all_true, all_dom_pred, all_dom_true = [], [], [], []
    with torch.no_grad():
        for x, y, d in dl:
            x, y = x.to(device), y.to(device)
            logits, feat = model(x)
            all_pred.append(logits.argmax(1).cpu().numpy())
            all_true.append(y.cpu().numpy())
            dom_logits = model.domain_head(feat, lambd=0.0)
            all_dom_pred.append(dom_logits.argmax(1).cpu().numpy())
            all_dom_true.append(d.numpy())
    dom_acc = (np.concatenate(all_dom_true) == np.concatenate(all_dom_pred)).mean()
    return np.concatenate(all_true), np.concatenate(all_pred), dom_acc


class DomainIMUDataset(torch.utils.data.Dataset):
    """Wraps IMUWindowDataset's instance-norm'd data, also yielding domain id."""

    def __init__(self, x6, labels, domain_ids):
        base = IMUWindowDataset(x6, labels, feature_len=6, normalize=True)
        self.data = base.data
        self.labels = base.labels
        self.domain_ids = domain_ids

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return (torch.from_numpy(self.data[i]).float(), torch.tensor(self.labels[i]).long(),
                torch.tensor(self.domain_ids[i]).long())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=3431)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--from-scratch", action="store_true")
    p.add_argument("--no-domain-adversarial", action="store_true")
    p.add_argument("--domain-lambda-max", type=float, default=1.0)
    p.add_argument("--domain-loss-weight", type=float, default=1.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    args = p.parse_args()

    set_seeds(args.seed)
    device = get_device(None)
    use_domain = not args.no_domain_adversarial
    tag = "dann" if use_domain else "nodann"
    print(f"device: {device}, domain-adversarial: {use_domain}")

    df = pd.read_parquet(CLEAN6_PARQUET)
    x_train, y_train, d_train, label_names = load_clean6_split(df, "train")
    x_val, y_val, d_val, _ = load_clean6_split(df, "val")
    x_test, y_test, d_test, _ = load_clean6_split(df, "test")
    num_classes = len(label_names)
    n_domains = len(DATASET_NAMES)
    print(f"classes ({num_classes}): {label_names}")
    print(f"windows: train={len(y_train)} val={len(y_val)} test={len(y_test)}")

    ds_train = DomainIMUDataset(x_train, y_train, d_train)
    ds_val = DomainIMUDataset(x_val, y_val, d_val)
    ds_test = DomainIMUDataset(x_test, y_test, d_test)
    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, drop_last=True)
    dl_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False)
    dl_test = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False)

    model_cfg = ModelConfig(feature_num=6, hidden=72, hidden_ff=144, n_layers=4, n_heads=4, seq_len=CROP_LEN)
    model = CrossHARClassifierDANN(model_cfg, num_classes=num_classes, n_domains=n_domains).to(device)

    masked_ckpt = SAVED_DIR / "model_masked.pt"
    if not args.from_scratch and masked_ckpt.exists():
        state = torch.load(masked_ckpt, map_location=device)
        model.encoder.load_state_dict(state, strict=True)
        print(f"Loaded pretrained encoder from {masked_ckpt}")
    else:
        print("WARNING: training encoder from random init")

    class_counts = np.bincount(y_train, minlength=num_classes)
    class_weights = torch.tensor(1.0 / np.maximum(class_counts, 1), dtype=torch.float32)
    class_weights = (class_weights / class_weights.sum() * num_classes).to(device)
    print("class counts (train):", dict(zip(label_names, class_counts.tolist())))
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    domain_criterion = None
    if use_domain:
        dom_counts = np.bincount(d_train, minlength=n_domains).astype(float)
        domain_weights = torch.tensor(
            np.where(dom_counts > 0, len(d_train) / (n_domains * dom_counts), 1.0),
            dtype=torch.float32).to(device)
        domain_criterion = nn.CrossEntropyLoss(weight=domain_weights)
        print("domain counts (train):", dict(zip(DATASET_NAMES, dom_counts.astype(int).tolist())))

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = OUT_DIR / f"crosshar_clean6_{tag}.pt"
    best_val_f1 = -1.0
    epochs_no_improve = 0
    steps_per_epoch = len(dl_train)
    total_steps = max(1, steps_per_epoch * args.n_epochs)
    global_step = 0

    for epoch in range(args.n_epochs):
        model.train()
        total_loss, total_cls, total_dom, n_batches = 0.0, 0.0, 0.0, 0
        for x, y, d in dl_train:
            x, y, d = x.to(device), y.to(device), d.to(device)
            optimizer.zero_grad()
            logits, feat = model(x)
            cls_loss = criterion(logits, y)
            loss = cls_loss
            if use_domain:
                progress = global_step / total_steps
                lambd = domain_lambda_schedule(progress, args.domain_lambda_max)
                dom_logits = model.domain_head(feat, lambd)
                dom_loss = domain_criterion(dom_logits, d)
                loss = loss + args.domain_loss_weight * dom_loss
                total_dom += dom_loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()
            total_loss += loss.item(); total_cls += cls_loss.item(); n_batches += 1
            global_step += 1

        y_true, y_pred, val_dom_acc = evaluate(model, dl_val, device)
        val_acc = (y_true == y_pred).mean()
        val_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        dom_str = f" | val domain-acc {val_dom_acc:.3f} (chance={1/n_domains:.3f})" if use_domain else ""
        print(f"epoch {epoch+1}/{args.n_epochs} | loss {total_loss/n_batches:.4f} "
              f"(cls {total_cls/n_batches:.4f}) | val acc {val_acc:.3f} | val macro-F1 {val_f1:.3f}{dom_str}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(), "model_cfg": model_cfg.__dict__,
                "label_names": label_names, "domain_names": DATASET_NAMES,
                "use_domain": use_domain, "val_acc": float(val_acc), "val_macro_f1": float(val_f1),
            }, best_path)
            print(f"  -> saved new best (val macro-F1 {val_f1:.3f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping (no val improvement for {args.patience} epochs)")
                break

    print(f"\nLoading best checkpoint (val macro-F1 {best_val_f1:.3f}) for final test evaluation")
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    y_true, y_pred, test_dom_acc = evaluate(model, dl_test, device)
    test_acc = (y_true == y_pred).mean()
    test_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"\nTEST accuracy: {test_acc:.3f} | TEST macro-F1: {test_f1:.3f}")
    if use_domain:
        print(f"TEST domain-classification accuracy: {test_dom_acc:.3f} (chance={1/n_domains:.3f})")
    print(classification_report(y_true, y_pred, target_names=label_names, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)
    np.savetxt(OUT_DIR / f"confusion_matrix_{tag}.csv", cm, fmt="%d", delimiter=",")
    print(f"Best model saved -> {best_path}")


if __name__ == "__main__":
    main()
