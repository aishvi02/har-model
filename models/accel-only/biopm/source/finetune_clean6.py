"""
Finetune BioPM on clean_dataset_6 (6-source, accel-only, per-subject
standardized) with domain-adversarial training (DANN) on top of the same
pretrained-encoder + sequential-GRU pooling recipe as finetune.py.

Two things this adds beyond finetune.py's wrist_har_dataset recipe:

  1. Per-subject standardization already happened in build_dataset_clean6.py
     (each subject z-scored on their own raw accel before BioPM's own
     bandpass/lowpass/zero-crossing pipeline runs) -- this script just
     consumes the result.

  2. Domain-adversarial training: a small classifier predicts which of the
     6 source datasets a window came from, from the same pooled feature the
     activity head sees, through a gradient-reversal layer (model.py's
     ``DomainAdversarialHead`` / ``GradientReversal``). The GRL strength
     ramps 0 -> ``--domain-lambda-max`` over training using the standard
     DANN schedule (Ganin & Lempitsky 2015: lambda_p = 2/(1+e^-10p) - 1),
     so early training (when features are still garbage/random) isn't
     dominated by adversarial noise.

Domain-classification accuracy on val/test is printed each epoch as a
diagnostic only (not used for model selection): if adaptation is working,
it should drift down toward chance (1/6 ~= 16.7%) even as activity
accuracy goes up -- i.e. the representation is becoming less predictive of
*which sensor/source* a window came from while staying predictive of
*what activity* it shows.

Usage:
    python finetune_clean6.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
from model import BioPMClassifier

ROOT = Path(__file__).parent
PREPROC_DIR = ROOT / "preprocessed_clean6"
CKPT_DIR = ROOT / "checkpoints"
OUT_DIR = ROOT / "output"


def set_seeds(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Clean6Dataset(Dataset):
    def __init__(self, npz_path: Path):
        d = np.load(npz_path, allow_pickle=True)
        self.patches = torch.from_numpy(d["patches"]).float()
        self.pos_info = torch.from_numpy(d["pos_info"]).float()
        self.additional_embedding = torch.from_numpy(d["additional_embedding"]).float()
        self.gravity = torch.from_numpy(d["gravity"]).float()
        self.labels = d["labels"].astype(np.int64)
        self.domain_ids = d["domain_ids"].astype(np.int64)
        self.subject_ids = d["subject_ids"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (self.patches[idx], self.labels[idx], self.subject_ids[idx],
                self.gravity[idx], self.pos_info[idx], self.additional_embedding[idx],
                self.domain_ids[idx])


def domain_lambda_schedule(progress: float, lambda_max: float) -> float:
    """Ganin & Lempitsky (2015) ramp: 0 at progress=0, -> lambda_max as progress -> 1."""
    return lambda_max * (2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0)


def evaluate(model, dl, device):
    model.eval()
    all_pred, all_true, all_dom_pred, all_dom_true = [], [], [], []
    with torch.no_grad():
        for patches, label, _sid, grav, pos, addemb, domain in dl:
            patches, grav = patches.to(device), grav.to(device)
            pos, addemb = pos.to(device), addemb.to(device)
            logits, feat = model(patches, pos, addemb, grav)
            all_pred.append(logits.argmax(1).cpu().numpy())
            all_true.append(label.numpy())
            if model.n_domains:
                dom_logits = model.domain_head(feat, lambd=0.0)
                all_dom_pred.append(dom_logits.argmax(1).cpu().numpy())
                all_dom_true.append(domain.numpy())
    out = (np.concatenate(all_true), np.concatenate(all_pred))
    if model.n_domains:
        dom_acc = (np.concatenate(all_dom_true) == np.concatenate(all_dom_pred)).mean()
        return out + (dom_acc,)
    return out + (None,)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--masking-rate", type=float, default=0.5, choices=[0.25, 0.5, 0.75])
    p.add_argument("--pooling", type=str, default="sequential", choices=["sequential", "meanstd"])
    p.add_argument("--gru-hidden", type=int, default=96)
    p.add_argument("--n-epochs", type=int, default=30)
    p.add_argument("--freeze-epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-encoder", type=float, default=2e-5)
    p.add_argument("--lr-domain", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--from-scratch", action="store_true")
    p.add_argument("--no-domain-adversarial", action="store_true",
                    help="ablation: same pipeline/data, but without the DANN domain head")
    p.add_argument("--domain-lambda-max", type=float, default=1.0)
    p.add_argument("--domain-loss-weight", type=float, default=1.0)
    args = p.parse_args()

    set_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    with open(PREPROC_DIR / "meta.json") as f:
        meta = json.load(f)
    label_names = meta["label_names"]
    domain_map = meta["domain_map"]
    domain_names = [None] * len(domain_map)
    for name, idx in domain_map.items():
        domain_names[idx] = name
    num_classes = len(label_names)
    n_domains = len(domain_map)
    print(f"classes ({num_classes}): {label_names}")
    print(f"domains ({n_domains}): {domain_names}")

    print("Loading preprocessed clean6 ME data ...")
    ds_train = Clean6Dataset(PREPROC_DIR / "train.npz")
    ds_val = Clean6Dataset(PREPROC_DIR / "val.npz")
    ds_test = Clean6Dataset(PREPROC_DIR / "test.npz")
    print(f"windows: train={len(ds_train)} val={len(ds_val)} test={len(ds_test)}")

    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, drop_last=True)
    dl_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False)
    dl_test = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False)

    use_domain = not args.no_domain_adversarial
    model = BioPMClassifier(
        num_classes=num_classes, pooling=args.pooling, gru_hidden=args.gru_hidden,
        dropout=args.dropout, n_domains=(n_domains if use_domain else None),
    ).to(device)
    print(f"feature dim: {model.feat_dim}, domain-adversarial: {use_domain}")

    ckpt_path = CKPT_DIR / f"biopm_{int(args.masking_rate * 100)}mr.pt"
    if not args.from_scratch:
        model.load_pretrained(str(ckpt_path), verbose=True)
        print(f"Loaded pretrained BioPM encoder from {ckpt_path}")
    else:
        print("WARNING: training encoder from random init (--from-scratch)")

    train_labels = ds_train.labels
    class_counts = np.bincount(train_labels, minlength=num_classes)
    class_weights = torch.tensor(1.0 / np.maximum(class_counts, 1), dtype=torch.float32)
    class_weights = class_weights / class_weights.sum() * num_classes
    print("class counts (train):", dict(zip(label_names, class_counts.tolist())))
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    if use_domain:
        domain_counts = np.bincount(ds_train.domain_ids, minlength=n_domains)
        domain_weights = torch.tensor(1.0 / np.maximum(domain_counts, 1), dtype=torch.float32)
        domain_weights = domain_weights / domain_weights.sum() * n_domains
        print("domain counts (train):", dict(zip(domain_names, domain_counts.tolist())))
        domain_criterion = nn.CrossEntropyLoss(weight=domain_weights.to(device))

    model.set_encoder_trainable(False)

    def make_optimizer(unfrozen: bool):
        groups = [{"params": model.head_parameters(), "lr": args.lr_head}]
        if unfrozen:
            groups.append({"params": model.encoder_parameters(), "lr": args.lr_encoder})
        if use_domain:
            groups.append({"params": model.domain_parameters(), "lr": args.lr_domain})
        return torch.optim.AdamW(groups, weight_decay=args.weight_decay)

    optimizer = make_optimizer(unfrozen=False)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "clean6_dann" if use_domain else "clean6_nodann"
    best_path = OUT_DIR / f"bio_pm_har_model_{tag}.pt"
    best_val_f1 = -1.0
    epochs_no_improve = 0
    unfrozen = False

    steps_per_epoch = len(dl_train)
    total_steps = max(1, steps_per_epoch * args.n_epochs)
    global_step = 0

    for epoch in range(args.n_epochs):
        if epoch == args.freeze_epochs and not unfrozen:
            print(f"-- epoch {epoch + 1}: unfreezing encoder (discriminative LR) --")
            model.set_encoder_trainable(True)
            optimizer = make_optimizer(unfrozen=True)
            unfrozen = True

        model.train()
        total_loss, total_cls_loss, total_dom_loss, n_batches = 0.0, 0.0, 0.0, 0
        for patches, label, _sid, grav, pos, addemb, domain in dl_train:
            patches, grav = patches.to(device), grav.to(device)
            pos, addemb = pos.to(device), addemb.to(device)
            label = label.to(device)

            optimizer.zero_grad()
            logits, feat = model(patches, pos, addemb, grav)
            cls_loss = criterion(logits, label)
            loss = cls_loss

            if use_domain:
                domain = domain.to(device)
                progress = global_step / total_steps
                lambd = domain_lambda_schedule(progress, args.domain_lambda_max)
                domain_logits = model.domain_head(feat, lambd)
                dom_loss = domain_criterion(domain_logits, domain)
                loss = loss + args.domain_loss_weight * dom_loss
                total_dom_loss += dom_loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()

            total_loss += loss.item()
            total_cls_loss += cls_loss.item()
            n_batches += 1
            global_step += 1

        y_true, y_pred, val_dom_acc = evaluate(model, dl_val, device)
        val_acc = (y_true == y_pred).mean()
        val_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        dom_str = f" | val domain-acc {val_dom_acc:.3f} (chance={1/n_domains:.3f}) | lambda {lambd:.3f}" \
            if use_domain else ""
        print(f"epoch {epoch + 1}/{args.n_epochs} | train loss {total_loss / n_batches:.4f} "
              f"(cls {total_cls_loss / n_batches:.4f}"
              + (f", dom {total_dom_loss / n_batches:.4f})" if use_domain else ")")
              + f" | val acc {val_acc:.3f} | val macro-F1 {val_f1:.3f}"
              + dom_str
              + ("  [encoder frozen]" if not unfrozen else ""))

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "num_classes": num_classes,
                "n_domains": n_domains if use_domain else None,
                "pooling": args.pooling,
                "feat_dim": model.feat_dim,
                "label_names": label_names,
                "domain_names": domain_names,
                "masking_rate": args.masking_rate,
                "val_acc": float(val_acc),
                "val_macro_f1": float(val_f1),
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
        print(f"TEST domain-classification accuracy: {test_dom_acc:.3f} "
              f"(chance level = {1/n_domains:.3f}; lower = more domain-invariant representation)")
    print(classification_report(y_true, y_pred, target_names=label_names, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)

    np.savetxt(OUT_DIR / f"confusion_matrix_{tag}.csv", cm, fmt="%d", delimiter=",")
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(num_classes)); ax.set_xticklabels(label_names, rotation=45, ha="right")
        ax.set_yticks(range(num_classes)); ax.set_yticklabels(label_names)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        title = f"BIO_PM HAR model ({tag}) - test confusion matrix (acc {test_acc:.3f}, F1 {test_f1:.3f})"
        if use_domain:
            title += f"\ndomain-acc {test_dom_acc:.3f} (chance {1/n_domains:.3f})"
        ax.set_title(title)
        for i in range(num_classes):
            for j in range(num_classes):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"confusion_matrix_{tag}.png", dpi=150)
        print(f"Saved confusion matrix plot -> {OUT_DIR / f'confusion_matrix_{tag}.png'}")
    except ImportError:
        pass

    print(f"Best model saved -> {best_path}")


if __name__ == "__main__":
    main()
