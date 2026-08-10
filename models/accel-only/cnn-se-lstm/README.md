# CNN + SE + LSTM (from-scratch baseline)

A 1D-CNN with Squeeze-Excitation blocks feeding a 2-layer LSTM, trained **from
scratch** (no pretrained backbone) on hand-engineered accelerometer features.
This is the only model in the repo that isn't built on a pretrained encoder —
it's the "how far can pure feature engineering get you" baseline.

```
Input window ──▶ 3x [Conv1D + Squeeze-Excite] ──▶ 2-layer LSTM ──▶ FC head ──▶ softmax (7 classes)
                                                    (unidirectional)
```

## Two checkpoints, kept separately — there's no single "best"

This model has the widest spread of results in the repo, so **both
checkpoints are included** instead of picking one:

| Checkpoint | Held-out Acc | Held-out Macro F1 | `accel_sample.csv` Acc (OOD) | `gyro_acc_ppg` Acc (OOD) |
|---|---|---|---|---|
| **[`v6-baseline/`](v6-baseline)** | **87.0%** | **0.880** | 20.9% | **63.6%** |
| **[`clean6-dann/`](clean6-dann)** | 74.0% | 0.7255 | **50.5%** | 30.8% |

Which one you want depends on whether your deployment target looks more like
the training mix (favor `v6-baseline`) or is a genuinely new,
unseen recording setup (favor `clean6-dann`, which is what the rest of
this repo's cross-model comparison uses to represent this architecture).

## `v6-baseline`'s dataset vs. `clean6`'s dataset

These two checkpoints are trained on **two different datasets that are not
the same size, split, or feature set** — not just two runs of the same
data. The `clean_dataset_6` pool is itself built *from* `v6-baseline`'s
dataset, as a cleanup pass on top of it:

| | `v6-baseline` — `dataset_6_50hz_proper.parquet` | `clean6-dann` — `clean_dataset_6` (`dataset_6_clean_windowed.parquet`) |
|---|---|---|
| Relationship | The original, raw-continuous-stream source | Built **from** the file at left: re-windowed + cleaned + re-split |
| Window | 2.5s / **125 samples** @ 50Hz, windowed on the fly from the continuous per-subject stream | 3.0s / **150 samples** @ 50Hz, pre-cut windows (50% overlap), never spanning a subject/activity/source boundary |
| Data-quality fixes | Unit/label/wrist-column corrections (upstream) | + drops saturation/corrupt sensor spikes and dead/zero-variance windows on top of the above |
| Orientation handling | Raw x/y/z only | + adds gravity-aligned, orientation-invariant channels (vertical-along-gravity, horizontal-plane magnitude), since raw axes aren't comparable across devices/straps |
| Train/val/test split | `GroupShuffleSplit` on subject_id, 70/15/15 — **not** stratified by source dataset (a split could end up thin on one of the 6 sources) | Subject-level split done **per source dataset**, so every split has all 6 sources represented |
| Subjects | 93 total | 93 total (65/14/14) — same subject pool, different split assignment |
| Input channels | 14 — adds a 6-way domain-ID flag (which of the 6 known sources this window came from) | 13 — **no domain flag**, since a genuinely new/unseen device can't supply an oracle answer to "which of my 6 training sources are you" |
| Windows (train/val/test) | 54,412 / 14,859 / 11,008 (train rebalanced to 8,000/class) | 48,364 / 9,688 / 8,069 (train rebalanced to 8,000/class) |

**The DANN vs. no-DANN choice is a separate axis from this** — both
`clean6-dann` and the (not-included) `clean6-no-DANN` checkpoint train on
the *exact same* `clean_dataset_6` data and split; the only difference
between them is whether a domain-adversarial loss is added during training
(see [Specs](#specs) below). `v6-baseline` is the only checkpoint here on a
genuinely different dataset.

## Specs

| | v6-baseline | clean6-dann |
|---|---|---|
| Trainable params | 249,867 | 254,097 |
| Loss / optimizer | CrossEntropy (class-weighted, label smoothing 0.1) / Adam lr=1e-3, ReduceLROnPlateau | same, plus a gradient-reversal 6-way domain-classification loss on the pooled LSTM feature |
| Epochs | 18/80 cap, early-stopped | 13/60 cap, early-stopped |

See the dataset comparison above for window length, channels, and split —
they differ between the two checkpoints and aren't restated here.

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
