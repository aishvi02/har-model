# SSL HARNet (OxWearables pretrained backbone)

Finetunes [OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables)'s
HARNet — a ResNet-18-style encoder self-supervised on UK Biobank
accelerometry — with a linear classifier head on top. Comes in two sizes,
HARNet5 (5s window) and HARNet10 (10s window, more params).

```
Raw accel window ──▶ OxWearables HARNet backbone ──▶ Linear head ──▶ softmax (7 classes)
(5s or 10s @ 30Hz)    (frozen epochs 1-5, unfrozen after)
```

## Two checkpoints, kept separately — there's no single "best"

| Checkpoint | Held-out Acc | Held-out Macro F1 | `accel_sample.csv` Acc (OOD) | `gyro_acc_ppg` Acc (OOD) |
|---|---|---|---|---|
| **[`harnet5-unweighted/`](harnet5-unweighted)** | 78% | 0.7712 | **54.0%** | **53.3%** |
| **[`harnet10-classweighted/`](harnet10-classweighted)** | **81%** | **0.8021** | 31.0% | 51.8% |

- **`harnet5-unweighted`** wins both OOD tests and gives up almost nothing
  in held-out accuracy — this is the one used to represent this
  architecture in the top-level repo comparison.
- **`harnet10-classweighted`** has the best held-out accuracy/F1 of any
  HARNet checkpoint (the larger 10s-window model, class-weighted loss), but
  is noticeably weaker on both OOD sets. A third variant, HARNet5 with
  class-weighted loss, is documented but not included as a file — it
  improves held-out F1 by less than a point over `harnet5-unweighted` but
  **completely collapses on `accel_sample.csv` (0.0%)**, the clearest
  class-weighting-overfits-to-training-distribution result in this project.
  See [`docs/model_comparison.xlsx`](../../../docs/model_comparison.xlsx)
  for its numbers.

Same pattern as CNN+SE+LSTM's two checkpoints: the higher held-out score
doesn't carry over to real-world generalization here either.

## Specs

| | harnet5-unweighted | harnet10-classweighted |
|---|---|---|
| Params | 4,494,151 (18x the CNN baseline) | 10,985,799 (44x the CNN baseline) |
| Backbone | `torch.hub.load("OxWearables/ssl-wearables", "harnet5", pretrained=True)` | same, `"harnet10"` |
| Input | 5s window (150 samples) @ 30Hz, 3ch (raw xyz, g-scaled), resampled from 50Hz | 10s window (300 samples) @ 30Hz, 3ch |
| Loss | CrossEntropy, unweighted | CrossEntropy, class-weighted |
| Optimizer | Adam, lr=1e-3 (frozen epochs 1-5) → lr=2e-4 (unfrozen, epochs 6+) | same schedule |
| Training data | `clean_dataset_6`, re-exported at 5s windows, 93 subjects stratified per source | same pool, re-exported at 10s windows (fewer windows total — each one is 2x longer) |
| Windows | 23,520 / 7,198 / 8,788 | 11,618 / 3,568 / 4,341 |
| Epochs | 17/35 cap, early-stopped (best @ epoch 11, patience 6) | 15/35 cap, early-stopped (best @ epoch 9, patience 6) |

Both checkpoints train on the *same* `clean_dataset_6` pool as CNN's
`clean6-dann`/`clean6-no-DANN` and BioPM's `clean6` checkpoints — only the
window length differs (5s/10s here vs. 3.0s there), because HARNet's
pretrained backbone was itself pretrained at these window lengths.

## Results

**Held-out test:**

| | harnet5-unweighted (8,788 windows) | harnet10-classweighted (4,341 windows) |
|---|---|---|
| Accuracy | 78% | 81% |
| Macro F1 | 0.7712 | 0.8021 |

**Out-of-distribution:**

| Test set | harnet5-unweighted | harnet10-classweighted |
|---|---|---|
| `accel_sample.csv` | 54.0% acc / 0.3046 F1 | 31.0% acc / 0.1214 F1 |
| `gyro_acc_ppg` | 53.3% acc / 0.254 F1 | 51.8% acc / 0.26 F1 |

> These OOD numbers were originally captured from console output during
> evaluation (`source_eval_accel_csv.py` / `source_eval_gyro_acc_ppg.py`)
> rather than a saved log file — they're recorded in
> [`../../../docs/model_comparison.xlsx`](../../../docs/model_comparison.xlsx),
> which is the source of record for this table. Re-run the eval scripts
> below against each checkpoint to reproduce them.

## Contents

```
source_finetune.py                      finetune_ssl_wearable.py — training loop, loads either backbone via torch.hub
source_eval_accel_csv.py                testing_ssl_finetune.py — OOD eval on a personal recording (works with either checkpoint)
source_eval_gyro_acc_ppg.py             test_harnet_gyro_acc_ppg.py — OOD eval on the 24-subject treadmill set (works with either checkpoint)
harnet5-unweighted/
├── checkpoint/harnet5_unweighted.pt
└── logs/training_log.txt               held-out results at the end
harnet10-classweighted/
├── checkpoint/harnet10_classweighted.pt
└── logs/training_log.txt               held-out results at the end
```

## Loading a checkpoint

```python
import torch

# Requires internet access on first call (fetches the architecture
# definition from the OxWearables/ssl-wearables hub repo); weights below
# are already finetuned, so pretrained=False avoids re-downloading them.
model = torch.hub.load("OxWearables/ssl-wearables", "harnet5",   # or "harnet10"
                        class_num=7, pretrained=False, trust_repo=True)
state = torch.load("harnet5-unweighted/checkpoint/harnet5_unweighted.pt", map_location="cpu")
model.load_state_dict(state["model_state"])   # checkpoint dict also carries "labels", "window_sec", "hz"
model.eval()
```
