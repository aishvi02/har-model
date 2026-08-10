# CNN + SE + LSTM (from-scratch baseline)

A 1D-CNN with Squeeze-Excitation blocks feeding a 2-layer LSTM, trained **from
scratch** (no pretrained backbone) on hand-engineered accelerometer features.
This is the only model in the repo that isn't built on a pretrained encoder —
it's the "how far can pure feature engineering get you" baseline.

```
Input window ──▶ 3x [Conv1D + Squeeze-Excite] ──▶ 2-layer LSTM ──▶ FC head ──▶ softmax (7 classes)
(2.5s @ 50Hz)                                      (unidirectional)
```

## Two checkpoints, kept separately — there's no single "best"

This model has the widest spread of results in the repo, so **both
checkpoints are included** instead of picking one:

| Checkpoint | Held-out Acc | Held-out Macro F1 | `accel_sample.csv` Acc (OOD) | `gyro_acc_ppg` Acc (OOD) |
|---|---|---|---|---|
| **[`v6-baseline/`](v6-baseline)** | **87.0%** | **0.880** | 20.9% | **63.6%** |
| **[`clean6-dann/`](clean6-dann)** | 74.0% | 0.7255 | **50.5%** | 30.8% |

- **`v6-baseline`** has the highest held-out accuracy and by far the best
  `gyro_acc_ppg` score of *any* checkpoint in this repo — but it collapses on
  `accel_sample.csv` (20.9%, the single worst OOD score in the whole
  project). It uses 14 hand-engineered input channels (bandpass accel +
  gravity accel + magnitude + directional features + a domain-ID flag) and
  heavy per-class balancing, trained on the earlier `dataset_6_50hz_proper.parquet`
  pool (93 subjects, not subject-stratified across sources).
- **`clean6-dann`** trades held-out accuracy for a much more even spread
  across both OOD sets (domain-adversarial training on the later, more
  carefully subject-stratified `clean_dataset_6` pool, 13 channels — no
  domain-ID flag, since a real new device can't supply one).

Which one you want depends on whether your deployment target looks more like
the training mix (favor `v6-baseline`) or is a genuinely new,
unseen recording setup (favor `clean6-dann`, which is what the rest of
this repo's cross-model comparison uses to represent this architecture).

## Specs

| | v6-baseline | clean6-dann |
|---|---|---|
| Trainable params | 249,867 | 254,097 |
| Input channels | 14 (adds a 6-way domain-ID flag) | 13 (no domain flag) |
| Training data | `dataset_6_50hz_proper.parquet`, 93 subjects, GroupShuffleSplit 70/15/15 (not stratified by source) | `clean_dataset_6`, 65/14/14 subject split, stratified across all 6 sources in every split |
| Windows | 54,412 / 14,859 / 11,008 (train rebalanced to 8,000/class) | 48,364 / 9,688 / 8,069 (train rebalanced to 8,000/class) |
| Loss / optimizer | CrossEntropy (class-weighted, label smoothing 0.1) / Adam lr=1e-3, ReduceLROnPlateau | same |
| Epochs | 18/80 cap, early-stopped | 13/60 cap, early-stopped |

Shared: 2.5s window (125 samples) @ 50Hz.

## Contents

```
har_torch.py                            base model (HARCNN_SE_LSTM), dataset & feature pipeline — trains v6-baseline directly
v6-baseline/
├── checkpoint/cnn_se_lstm_v6_baseline.pt
├── logs/training_log.txt               held-out results at the end
├── logs/ood_eval_accel_csv_log.txt     regenerated for this repo (see note below)
├── logs/ood_eval_gyro_acc_ppg_log.txt  scratch_gyro_acc_ppg/test_log6.txt
├── source_eval_accel_csv.py            testing.py — runs the model on a raw accel.csv recording (self-contained, no import from har_torch.py)
├── source_score_accel_csv.py           compare_predictions.py — scores predictions against ground truth
└── figures/confusion_matrix.png, training_curves.png
clean6-dann/
├── checkpoint/cnn_se_lstm_clean6_dann.pt
├── har_torch.py                        copy of the root har_torch.py, kept alongside so the import below resolves
├── har_torch_clean6_dann.py            DANN subclass (`from har_torch import ...`), training/eval loop (as run)
├── logs/training_log.txt               held-out results at the end
├── logs/ood_eval_log.txt               accel.csv + gyro_acc_ppg, both DANN and no-DANN for comparison
└── figures/confusion_matrix.png
```

> **Note on `v6-baseline`'s `accel_sample.csv` result:** the original
> project only ever printed this to the console (via
> `source_score_accel_csv.py`), it was never saved to a log file. For this
> repo it was re-run and captured fresh — 20.9% accuracy, 0.15 macro-F1 over
> the 3 ground-truth classes (sitting/walking/stairs). This differs slightly
> from a macro-F1 of 0.111 quoted for this checkpoint in
> [`../../../docs/model_comparison.xlsx`](../../../docs/model_comparison.xlsx),
> which was computed a different way during the original session — trust the
> regenerated log in this repo (`ood_eval_accel_csv_log.txt`), it's
> reproducible from `source_score_accel_csv.py` against the included
> checkpoint's saved predictions.

The no-DANN clean6 variant (79.4% held-out / 32.8% accel_sample.csv / 27.7%
gyro_acc_ppg) is documented but not included as a file here — see
[`docs/model_comparison.xlsx`](../../../docs/model_comparison.xlsx) for its
full numbers.

## Loading a checkpoint

```python
import torch
from har_torch import HARCNN_SE_LSTM

# v6-baseline
model = HARCNN_SE_LSTM(n_channels=14, num_classes=7)
state = torch.load("v6-baseline/checkpoint/cnn_se_lstm_v6_baseline.pt", map_location="cpu")
model.load_state_dict(state["model_state_dict"])
model.eval()
```

```python
# from inside clean6-dann/ (har_torch.py is duplicated there so this import resolves)
import torch
from har_torch_clean6_dann import HARCNN_SE_LSTM_DANN

model = HARCNN_SE_LSTM_DANN(n_channels=13, num_classes=7, n_domains=6)
state = torch.load("checkpoint/cnn_se_lstm_clean6_dann.pt", map_location="cpu")
model.load_state_dict(state["model_state_dict"])
model.eval()
```

> Preprocessing (per-window bandpass/gravity split, magnitude + directional
> channels, per-subject z-scoring) must match `har_torch.py`'s feature
> pipeline before a raw window reaches either model.
