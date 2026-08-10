# BioPM (ICML 2026 movement-element Transformer)

Finetunes [BioPM](https://prithvitarale.github.io/biopm-site/) — a pretrained
movement-element (ME) Transformer for wrist-worn accelerometer data
([paper](https://openreview.net/forum?id=o4TAPjQnI6),
[repo](https://github.com/Prithvitarale/biopm), MIT-licensed, vendored
under `source/biopm/`) — end-to-end, instead of the original repo's
frozen-features-only protocol.

```
Raw accel window ──▶ ME tokenizer ──▶ pretrained BioPM encoder ──▶ pooling ──▶ MLP head ──▶ softmax (7 classes)
(3s @ 50Hz→30Hz)      (zero-crossing      (1.42M params,           (sequential          + optional DANN
                        segmentation)       masked-ME pretraining)   BiGRU)                domain head
```

## Checkpoint picked: `clean6 — DANN`

Four checkpoints exist in the full project (two datasets x pooling/DANN
variants). Same selection rule as the rest of this repo — best worst-case
OOD accuracy:

| Checkpoint | Held-out Acc | accel.csv Acc (OOD) | gyro_acc_ppg Acc (OOD) | min(OOD, OOD) |
|---|---|---|---|---|
| meanstd (wrist_har_dataset) | 67.5% | 16.7% | 42.8% | 16.7% |
| sequential (wrist_har_dataset) | 69.6% | 21.5% | 35.7% | 21.5% |
| clean6 — no-DANN | 78.6% | 44.6% | 35.9% | 35.9% |
| **clean6 — DANN (picked)** | 72.6% | **61.8%** | **42.4%** | **42.4%** |

DANN strictly dominates no-DANN on *both* OOD sets here (not just worst-case)
at a cost of 6.0pp held-out accuracy — the cleanest DANN trade-off of the
three architectures in this repo that have a DANN ablation.

## Specs

| | |
|---|---|
| Encoder params | 1,418,464 (`encoder_acc`, a pretrained TimeSeriesTransformer) |
| Pretraining | Self-supervised masked-movement-element reconstruction, 50% masking rate (`checkpoints/biopm_50mr.pt`, not re-hosted here — see [upstream repo](https://github.com/Prithvitarale/biopm)) |
| Input | 3s window (150 samples) @ 50Hz → resampled 30Hz, 3 channels, accelerometer-only (BioPM's "gravity stream" is the low-pass component of the same accel signal, not a separate sensor) |
| Pooling | Sequential — a BiGRU (hidden=96) over movement-elements in true chronological order, feat dim 288 |
| DANN | Gradient-reversal domain head, 6-way source-dataset classifier on the pooled feature |
| Loss | CrossEntropy, class-weighted |
| Optimizer | AdamW, weight decay 1e-4, discriminative LR: head 1e-3 / encoder 2e-5 (after a 4-epoch frozen warmup) |
| Training data | `clean_dataset_6`, 65/14/14 subject split |
| Windows | 48,364 train / 9,688 val / 8,069 test |
| Key bugfix | Upstream pooling code used `std = var.sqrt()` — infinite gradient at `var=0`, common with short windows. Patched to `(var + 1e-8).sqrt()` in `source/biopm/features.py` to allow true end-to-end finetuning (the paper's own protocol never backprops through this op). |

## Results (clean6 — DANN)

**Held-out test** (8,069 windows): 72.6% accuracy, 0.722 macro-F1. Domain-classification accuracy 45.7% (chance = 16.7%) — DANN reduces but doesn't eliminate domain signal in the shared feature.

**Out-of-distribution:**

| Test set | Accuracy |
|---|---|
| `accel.csv` (personal recording, sitting/walking/stairs) | 61.8% (n=186) — sitting 82.5%, walking 57.6%, stairs 27.5% |
| `gyro_acc_ppg` (24-subject treadmill, standing/walking/running) | 42.4% (n=13,416) — standing 56.0%, walking 45.4%, running 35.0% |

Biggest held-out confusions: `stairs → walking` (23%), `running → jogging`.

## Contents

```
checkpoint/biopm_clean6_dann.pt         trained weights
source/model.py                         BioPMClassifier wrapper (this project's code)
source/biopm/                           vendored BioPM encoder (Prithvitarale/biopm, MIT — features.py has the bugfix)
source/finetune_clean6.py               training/eval loop (as run)
source/LICENSE_biopm_upstream.txt       upstream BioPM MIT license
logs/training_log.txt                   full training log (held-out results at the end)
logs/ood_eval_accel_csv_log.txt         accel.csv eval, all 4 checkpoints for comparison
logs/ood_eval_gyro_acc_ppg_log.txt      gyro_acc_ppg eval, all 4 checkpoints for comparison
figures/confusion_matrix.png            held-out test confusion matrix
```

> Note: `checkpoints/biopm_*mr.pt` (the pretrained BioPM encoder weights this
> checkpoint was finetuned from) are not included here — fetch them from the
> [upstream repo](https://github.com/Prithvitarale/biopm) if reproducing
> pretraining from scratch. The finetuned weights in `checkpoint/` already
> contain the full encoder, so they load standalone.

## Loading the checkpoint

```python
import torch
from source.model import BioPMClassifier

model = BioPMClassifier(num_classes=7, pooling="sequential", n_domains=6)
state = torch.load("checkpoint/biopm_clean6_dann.pt", map_location="cpu")
model.load_state_dict(state["model_state_dict"])
model.eval()
```
