# SSL HARNet5 (OxWearables pretrained backbone)

Finetunes [OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables)'s
HARNet5 — a ResNet-18-style encoder self-supervised on UK Biobank
accelerometry — with a linear classifier head on top.

```
Raw accel window ──▶ OxWearables HARNet5 backbone ──▶ Linear head ──▶ softmax (7 classes)
(5s @ 30Hz, 3ch)      (frozen epochs 1-5, unfrozen after)
```

## Checkpoint picked: `unweighted loss`

Three HARNet checkpoints exist in the full project (HARNet5 unweighted,
HARNet5 class-weighted, HARNet10 class-weighted). Same selection rule as the
rest of this repo — best worst-case OOD accuracy:

| Checkpoint | Held-out Macro F1 | accel.csv Acc (OOD) | gyro_acc_ppg Acc (OOD) | min(OOD, OOD) |
|---|---|---|---|---|
| **HARNet5, unweighted (picked)** | 0.7712 | **54.0%** | **53.3%** | **53.3%** |
| HARNet5, class-weighted | 0.7790 | 0.0% (collapse) | 52.4% | 0.0% |
| HARNet10, class-weighted | 0.8021 | 31.0% | 51.8% | 31.0% |

Class-weighting the loss improves held-out F1 by less than a point but
**completely collapses** the class-weighted checkpoint on `accel.csv` (every
window misclassified). The unweighted checkpoint gives up almost nothing
in-distribution and is the only one that stays reasonable on both unseen
test sets — this is the one to deploy.

## Specs

| | |
|---|---|
| Trainable params | 4,494,151 (18x the CNN baseline) |
| Backbone | `torch.hub.load("OxWearables/ssl-wearables", "harnet5", pretrained=True)` — self-supervised on UK Biobank accelerometry |
| Input | 5s window (150 samples) @ 30Hz, 3 channels (raw xyz, g-scaled), resampled from the source 50Hz data |
| Loss | CrossEntropy, unweighted |
| Optimizer | Adam, lr=1e-3 (frozen backbone, epochs 1-5) → lr=2e-4 (unfrozen, epochs 6+) |
| Training data | `clean_dataset_6`, re-exported at 5s windows, 93 subjects stratified per source dataset |
| Windows | 23,520 train / 7,198 val / 8,788 test |
| Epochs | 17/35 cap, early-stopped (best @ epoch 11, patience 6) |

## Results

**Held-out test** (8,788 windows): 78% accuracy, 0.7712 macro-F1.

**Out-of-distribution:**

| Test set | Accuracy | Macro F1 |
|---|---|---|
| `accel.csv` (personal recording) | 54.0% | 0.3046 |
| `gyro_acc_ppg` (24-subject treadmill) | 53.3% | 0.254 |

> These two numbers were originally captured from console output during
> evaluation (`source_eval_accel_csv.py` / `source_eval_gyro_acc_ppg.py`)
> rather than a saved log file — they're recorded in
> [`../../../docs/model_comparison.xlsx`](../../../docs/model_comparison.xlsx),
> which is the source of record for this table. Re-run the eval scripts
> below against the checkpoint to reproduce them.

## Contents

```
checkpoint/harnet5_unweighted.pt        trained weights (classifier head + finetuned backbone)
source_finetune.py                      finetune_ssl_wearable.py — training loop, loads backbone via torch.hub
source_eval_accel_csv.py                testing_ssl_finetune.py — OOD eval on a personal recording
source_eval_gyro_acc_ppg.py             test_harnet_gyro_acc_ppg.py — OOD eval on the 24-subject treadmill set
logs/training_log.txt                   full training log (held-out results at the end)
```

## Loading the checkpoint

```python
import torch

# Requires internet access on first call (fetches the architecture
# definition from the OxWearables/ssl-wearables hub repo); weights below
# are already finetuned, so pretrained=False avoids re-downloading them.
model = torch.hub.load("OxWearables/ssl-wearables", "harnet5",
                        class_num=7, pretrained=False, trust_repo=True)
state = torch.load("checkpoint/harnet5_unweighted.pt", map_location="cpu")
model.load_state_dict(state["model_state"])   # checkpoint dict also carries "labels", "window_sec", "hz"
model.eval()
```
