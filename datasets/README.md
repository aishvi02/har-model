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

Every `clean6` checkpoint in this repo (all of BioPM, CrossHAR, and CNN's
`clean6-dann`) is trained on the same subject-wise 65/14/14 train/val/test
split of one merged, cleaned corpus (`clean_dataset_6`) built from:

| Dataset | Provides | Source |
|---|---|---|
| WISDM (Wireless Sensor Data Mining Lab) | Accelerometer, phone + watch | Kwapisz et al. 2011, *Activity Recognition using Cell Phone Accelerometers*. [Fordham WISDM lab](https://www.cis.fordham.edu/wisdm/dataset.php) |
| HHAR (Heterogeneity Human Activity Recognition) | Accelerometer + gyroscope, multiple device models | Stisen et al. 2015, *Smart Devices are Different* (ACM SenSys). [UCI ML Repository](https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition) |
| PAMAP2 (Physical Activity Monitoring) | Accelerometer + gyroscope, IMU + heart rate | Reiss & Stricker 2012, *Introducing a New Benchmarked Dataset for Activity Monitoring* (IEEE ISWC). [UCI ML Repository](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) |
| RealWorld HAR | Accelerometer only | Sztyler & Stuckenschmidt 2016, *On-body Localization of Wearable Devices* (IEEE PerCom). [University of Mannheim, DWS group](https://www.uni-mannheim.de/dws/research/projects/activity-recognition/) |
| mHealth | Accelerometer + gyroscope, chest/wrist/ankle | Banos et al. 2014, *mHealthDroid* (IWAAL). [UCI ML Repository](https://archive.ics.uci.edu/dataset/319/mhealth+dataset) |
| wrist-ppg-during-exercise | Accelerometer + PPG, treadmill protocol | Jarchi & Casson 2017, *Description of a Database Containing Wrist PPG Signals Recorded during Physical Exercise* (Data journal). [PhysioNet](https://physionet.org/content/wrist/1.0.0/) |

> All 6 links above were checked and confirmed live while writing this
> (Aug 2026). This is also, not coincidentally, the same 6-dataset
> combination used by [CrossHAR](https://github.com/kingdomrush2/CrossHAR)'s
> own evaluation, which this project's CrossHAR reimplementation follows.

**This raw/merged data is not redistributed in this repo** — the combined
parquet file is ~280MB and the individual datasets carry their own
third-party licenses/usage terms. If you need to rebuild it, each model's
`source/` folder includes the build script that consumes it
(`build_dataset*.py` in the original project), and `label_map.json` here
gives you the exact class scheme to target.

**One exception:** CNN+SE+LSTM's `v6-baseline` checkpoint (see
[`models/accel-only/cnn-se-lstm/`](../models/accel-only/cnn-se-lstm)) is
trained on an earlier, different dataset —
`dataset_6_50hz_proper.parquet`, the same 6 sources above but windowed and
split differently, and in fact the direct precursor that `clean_dataset_6`
was cleaned and re-split *from*. It's not part of the shared `clean6` pool
that every other checkpoint here uses. See that model's README for the full
dataset-by-dataset comparison — the short version is that `clean_dataset_6`
fixes a non-stratified train/val/test split, adds orientation-correcting
channels, and drops corrupt sensor readings that the older pool didn't.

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
