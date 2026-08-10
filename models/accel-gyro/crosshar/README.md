# CrossHAR (self-trained BERT-style Transformer)

A from-scratch reimplementation of [CrossHAR](https://github.com/kingdomrush2/CrossHAR)
— a BERT-style factorized-embedding Transformer encoder — pretrained by this
project via masked-reconstruction + time-contrastive learning (the official
repo ships no pretrained weights) and finetuned as a classifier.

**This is the only model in the repo that uses accelerometer + gyroscope
(6 channels)** — every other model here is accelerometer-only. Where a
source dataset had no gyroscope (e.g. RealWorld HAR), those channels are
zero-filled rather than dropped, so the model always sees a fixed 6-channel
input.

```
Raw window ──▶ Factorized Transformer encoder ──▶ Mean-pool ──▶ Classifier head ──▶ softmax (7 classes)
(2.4s @ 50Hz,    (hidden=72, 4 layers x 4 heads,                  + DANN domain head
 6ch acc+gyro)    masked-recon + NT-Xent pretrained)               (optional)
```

## Checkpoint picked: `clean6 — no-DANN`

Same selection rule as the rest of this repo — best worst-case OOD accuracy.
CrossHAR is the one model family where this **doesn't** land on the DANN
variant:

| Checkpoint | Held-out Acc | accel.csv Acc (OOD) | gyro_acc_ppg Acc (OOD) | min(OOD, OOD) |
|---|---|---|---|---|
| 8-class (older pipeline, WISDM-style) | 61.0% | 14.2% | 36.0% | 14.2% |
| clean6 — DANN | 67.4% | 21.5% | 46.5% | 21.5% |
| **clean6 — no-DANN (picked)** | **70.3%** | **24.2%** | 43.7% | **24.2%** |

Unlike CNN+SE+LSTM and BioPM (where DANN wins both held-out-adjusted OOD
sets), here **no-DANN wins held-out accuracy, accel.csv, and worst-case
robustness** — DANN only pulls ahead on `gyro_acc_ppg` (46.5% vs. 43.7%). See
the top-level README for the full cross-model trade-off discussion.

## Specs

| | |
|---|---|
| Active encoder params | ≈178K (+ 584-param classifier head) |
| Pretraining | Self-trained (no public weights exist): masked-reconstruction + NT-Xent time-contrastive, 2-phase schedule, on 115 subjects / 6 sources / 152,182 windows (with rotation-augmentation) |
| Architecture | `hidden=72, hidden_ff=144, n_layers=4, n_heads=4` — each of the 4 layers independently parameterized (a deliberate deviation from the original repo's single shared block, for more capacity on a larger 6-dataset corpus) |
| Input | 120 samples @ 50Hz = **2.4s** window, 6 channels (accel+gyro, gyro zero-filled where unavailable), instance-normalized |
| DANN | Gradient-reversal domain head, 6-way source-dataset classifier |
| Loss | CrossEntropy, class-weighted |
| Optimizer | Adam, lr=5e-4, batch=256, grad-clip 1.0 |
| Training data | `clean_dataset_6`, 65/14/14 subject split (same split as CNN+SE+LSTM and BioPM's clean6 checkpoints — directly comparable) |
| Windows | 48,364 train / 9,688 val / 8,069 test |
| Epochs | 21/40 cap, early-stopped (best @ epoch 11, patience 10) |

> **Window-length note:** `models.py`'s docstring says "6 seconds @ 20Hz" —
> that's stale. The actual pipeline (`meta.json`, the `data_50_120.npy`
> naming convention, and this finetune script's own header comment) runs
> 120 samples @ 50Hz = 2.4s. Use 2.4s/50Hz, not 6s/20Hz.

## Results (clean6 — no-DANN)

**Held-out test** (8,069 windows): 70.3% accuracy, 0.700 macro-F1.

**Out-of-distribution:**

| Test set | Accuracy |
|---|---|
| `accel.csv` (personal recording, sitting/walking/stairs) | 24.2% (n=186) |
| `gyro_acc_ppg` (24-subject treadmill, standing/walking/running) | 43.7% (n=13,416) — standing 26.3%, walking 49.5%, running 43.7% |

Both clean6 checkpoints (DANN and no-DANN) far outperform the older 8-class
checkpoint on OOD (up to +19pp on `gyro_acc_ppg`) — the shared 6-source
training data matters more here than the DANN mechanism itself.

## Contents

```
checkpoint/crosshar_clean6_nodann.pt    trained weights
source/models.py                        base Transformer encoder + CrossHARClassifier
source/loss.py                          NT-Xent contrastive loss (pretraining)
source/data_utils.py                    windowing / instance-norm utilities
source/finetune_clean6.py               finetune_clean6_dann.py — CrossHARClassifierDANN + training/eval loop (as run)
logs/training_log.txt                   full training log (held-out results at the end)
logs/ood_eval_log.txt                   accel.csv + gyro_acc_ppg eval, both DANN and no-DANN for comparison
figures/confusion_matrix.csv            held-out test confusion matrix (no PNG was generated for this run)
```

> Pretrained encoder weights (`saved/model_masked.pt` / `model_contrastive.pt`)
> that this checkpoint was finetuned from are not included here — the
> finetuned checkpoint in `checkpoint/` already contains the full encoder
> state and loads standalone.

## Loading the checkpoint

```python
import torch
from source.finetune_clean6 import CrossHARClassifierDANN
from source.models import ModelConfig

model_cfg = ModelConfig(feature_num=6, hidden=72, hidden_ff=144,
                         n_layers=4, n_heads=4, seq_len=120)
model = CrossHARClassifierDANN(model_cfg, num_classes=7, n_domains=6)
state = torch.load("checkpoint/crosshar_clean6_nodann.pt", map_location="cpu")
model.load_state_dict(state["model_state_dict"])
model.eval()
```
