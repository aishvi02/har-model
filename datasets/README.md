# Datasets

All four models predict the same 7-class activity taxonomy
(`label_map.json`), but they don't all see the same *sensors*. This project
splits cleanly into two tracks:

| | Sensors used | Models |
|---|---|---|
| **[`models/accel-only/`](../models/accel-only)** | Accelerometer only | CNN+SE+LSTM, SSL HARNet5, BioPM |
| **[`models/accel-gyro/`](../models/accel-gyro)** | Accelerometer + gyroscope | CrossHAR |

## Label taxonomy (`label_map.json`)

7 classes, shared by every model:

```
jogging, lying_down, running, sitting, stairs, standing, walking
```

`stairs` merges the source datasets' separate `stairs_up` / `stairs_down`
labels. CrossHAR's pretraining corpus (not its clean6 finetune) uses the
pre-merge 8-class scheme instead — see its model README for the class list
that applies there.

## Training pool: 6 public HAR datasets

Every model's `clean6` checkpoint is trained on the same subject-wise
65/14/14 train/val/test split of a merged, cleaned corpus built from:

| Dataset | Provides |
|---|---|
| WISDM (Wireless Sensor Data Mining Lab) | Accelerometer, phone + watch |
| HHAR (Heterogeneity Human Activity Recognition) | Accelerometer + gyroscope, multiple device models |
| PAMAP2 (Physical Activity Monitoring) | Accelerometer + gyroscope, IMU + heart rate |
| RealWorld HAR (University of Mannheim) | Accelerometer only |
| mHealth | Accelerometer + gyroscope, chest/wrist/ankle |
| wrist-ppg-during-exercise | Accelerometer + PPG, treadmill protocol |

**This raw/merged data is not redistributed in this repo** — the combined
parquet file is ~280MB and the individual datasets carry their own
third-party licenses/usage terms. If you need to rebuild it, each model's
`source/` folder includes the build script that consumes it
(`build_dataset*.py` in the original project), and `label_map.json` here
gives you the exact class scheme to target.

Where a source dataset lacks a gyroscope (e.g. RealWorld HAR), CrossHAR
zero-fills those channels rather than dropping the sample, so its input is
always a fixed 6-channel (3-axis accel + 3-axis gyro) window; the three
accel-only models simply never look at gyro channels for any source.

## Out-of-distribution test sets

Two independent test sets, seen by **no model during training**, used to
check real-world generalization beyond the training pool:

### `accel_sample.csv` — personal recording

A single ~5-minute wrist accelerometer recording (50Hz, raw x/y/z), included
in this repo since it's the author's own data. Ground truth is restricted to
three activities that were actually performed and timestamped during
recording: `sitting`, `walking`, `stairs`.

### `gyro_acc_ppg` — 24-subject treadmill dataset

A 24-subject external dataset with accelerometer, gyroscope, and PPG channels,
recorded under a fixed standing/walking/running treadmill protocol. **Not
redistributed here** (third-party data, ~16MB of per-subject `.mat` files) —
see each model's `logs/ood_eval_log.txt` for the evaluation code's
data-loading assumptions if you have access to the original files.

## Why two OOD sets matter

A model that's only checked against one held-out test set can look great and
still fail on real hardware. Every result reported in this repo is checked
against *two* independent OOD sets precisely because several checkpoints
here look excellent on one and collapse on the other (see the top-level
README's comparison table) — a single number is not enough to call a
checkpoint "production ready."
