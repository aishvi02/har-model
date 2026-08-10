# HAR Model Zoo

Four wrist-wearable Human Activity Recognition (HAR) architectures — one
trained from scratch, three built on pretrained backbones — sharing a common
7-class label taxonomy and evaluated on the same two independent,
out-of-distribution (OOD) test sets. This repo holds each architecture's
**best-generalizing checkpoint**, its training/eval logs, and the code
needed to load it.

## Repo layout

```
models/
├── accel-only/            models trained on accelerometer channels only
│   ├── cnn-se-lstm/        from-scratch CNN + Squeeze-Excite + LSTM
│   ├── ssl-harnet/         OxWearables HARNet5/10, self-supervised pretraining
│   └── biopm/              ICML 2026 movement-element Transformer
└── accel-gyro/             models trained on accelerometer + gyroscope
    └── crosshar/            self-trained BERT-style Transformer

datasets/                  label taxonomy, dataset provenance, OOD test sets
docs/                      supporting spreadsheet (full experiment log, incl. variants not shown here)
```

Each model directory has its own README with full specs, results, and a
ready-to-run "how to load this checkpoint" snippet.

## Results at a glance

| Model | Sensors | Held-out Acc | `accel_sample.csv` Acc (OOD) | `gyro_acc_ppg` Acc (OOD) |
|---|---|---|---|---|
| [CNN+SE+LSTM](models/accel-only/cnn-se-lstm) — clean6 DANN | accel | 74.0% | 50.5% | 30.8% |
| [CNN+SE+LSTM](models/accel-only/cnn-se-lstm) — **v6-baseline*** | accel | **87.0%** | 20.9% | **63.6%** |
| [SSL HARNet5](models/accel-only/ssl-harnet) — unweighted | accel | 78% | **54.0%** | **53.3%** |
| [SSL HARNet10](models/accel-only/ssl-harnet) — class-weighted | accel | 81% | 31.0% | 51.8% |
| [BioPM](models/accel-only/biopm) — clean6 DANN | accel | 72.6% | 61.8% | 42.4% |
| [CrossHAR](models/accel-gyro/crosshar) — clean6 no-DANN | accel+gyro | 70.3% | 24.2% | 43.7% |

**87.0% held-out and 63.6% on `gyro_acc_ppg` are the best scores anywhere in
this project** — better than every other model/checkpoint above. That row
is also the odd one out in two ways: **it's trained on a different dataset**
than every other row (`dataset_6_50hz_proper.parquet`, 93 subjects, not
subject-stratified — vs. everything else here, which shares one
`clean_dataset_6` pool with a subject-stratified split), and it collapses on
`accel_sample.csv` (20.9%, the single worst OOD score in the project). It's
included for the numbers, not as an apples-to-apples entry — see
[How "best" was picked](#how-best-was-picked) below and that model's own
README before comparing it directly to the other rows.

**SSL HARNet10** is a second, larger checkpoint of the same architecture
(10s window vs. HARNet5's 5s, 44x the CNN baseline's params) — it has the
best held-out score of any HARNet variant, but is weaker on both OOD sets
than HARNet5-unweighted, so HARNet5 is what represents this architecture in
the "how best was picked" comparison below.

Every row except `v6-baseline` shares one `clean_dataset_6` training pool
and is tested on the same two OOD sets — see [`datasets/README.md`](datasets)
for what's in that pool and why it's not redistributed here.

## How "best" was picked

Three of the four architectures (CNN+SE+LSTM, BioPM, CrossHAR) were trained
in two versions — with and without domain-adversarial training (DANN) — and
**there is no checkpoint that wins every test**. Rather than upload every
experimental variant, this repo picks one checkpoint per architecture using
a single, explicit rule:

> **Best worst-case accuracy across both OOD test sets** — i.e., whichever
> checkpoint doesn't collapse on either unseen dataset, not just whichever
> has the single highest number on one benchmark.

This mostly favors DANN (it sweeps both OOD sets for CNN+SE+LSTM and BioPM),
but not always — CrossHAR's no-DANN checkpoint is actually more robust
overall. The full trade-off numbers (including the checkpoints *not* picked)
are documented in each model's own README, so nothing is hidden by the
selection rule.

Note this optimizes for **real-world robustness**, not peak benchmark score
— which is exactly why CNN+SE+LSTM's `v6-baseline` is kept in this repo
despite failing that rule (see the table above): its headline numbers are
too good to leave out, but they come from a different, non-stratified
dataset and don't reflect real-device robustness the way the other rows do.
`clean6-dann` is what represents CNN+SE+LSTM in the table's apples-to-apples
comparison. [`docs/model_comparison.xlsx`](docs/model_comparison.xlsx) has
every variant trained during development, DANN and non-DANN alike.

## Accelerometer-only vs. accelerometer+gyroscope

Three architectures (CNN+SE+LSTM, SSL HARNet5, BioPM) use **accelerometer
channels only** — this is a deliberate design choice in each, not a
limitation of the data (BioPM's "gravity stream" is a filtered view of the
same accel signal, and OxWearables' HARNet backbone is accel-only by
design). CrossHAR is the one architecture here that consumes **6 channels
(3-axis accel + 3-axis gyro)**, with gyro zero-filled for source recordings
that lack it. See [`datasets/README.md`](datasets) for the full breakdown.

## Attribution

- **BioPM**: [Prithvitarale/biopm](https://github.com/Prithvitarale/biopm) (ICML 2026), MIT-licensed, vendored under `models/accel-only/biopm/source/biopm/` with one bugfix (see that model's README). This repo's `finetune_clean6.py` and classifier wrapper are original code built on top of it.
- **SSL HARNet**: architecture and pretrained weights from [OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables), loaded via `torch.hub` — not vendored, fetched at load time. See the upstream repo for its license terms.
- **CrossHAR**: architecture reimplemented from [kingdomrush2/CrossHAR](https://github.com/kingdomrush2/CrossHAR) with one structural change (independently parameterized transformer layers, see that model's README); pretrained from scratch in this project since the original repo ships no weights.
- **Training datasets**: WISDM, HHAR, PAMAP2, RealWorld HAR, mHealth, and a wrist-PPG-during-exercise dataset — each under its own third-party terms; not redistributed here (see `datasets/README.md`).

The training/evaluation scripts, dataset-merging pipeline, and DANN ablations
in this repo are original work, released under the [MIT license](LICENSE)
(see individual `source/` folders for vendored third-party code and its own
license terms).

## Requirements

Each model's README lists its exact dependencies. In general: `torch`,
`numpy`, `pandas`, `scikit-learn`; SSL HARNet additionally needs internet
access on first load (`torch.hub.load("OxWearables/ssl-wearables", ...)`
fetches the architecture definition from GitHub).
