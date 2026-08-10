"""
Dataset/masking utilities, ported from CrossHAR's utils.py and trimmed down
to what this project's simpler (N, 120, 6) windowed-array format needs.
"""
import random
from itertools import permutations

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import special_ortho_group
from torch.utils.data import Dataset

from augmentations import data_transform


def augument_dataset(data, labels, method="rotation_random", aug_num=1, seed=None):
    """Dataset-level augmentation ("sensor data generation principle" in the
    CrossHAR paper) applied once, before pretraining, to diversify device
    orientation/placement in the corpus -- distinct from the weak/strong
    per-batch views used for the contrastive objective. Ported from
    CrossHAR's utils.py::augument_dataset, adapted for (N, seq_len, 6)
    windows + (N, 4) per-window labels (vs. the original's per-timestep
    label arrays).

    channel_aug: all 6 permutations of the xyz axis order, applied
        identically to the accel and gyro triplets (fixed 6x expansion).
    rotation_random: `aug_num` random 3D rotations applied identically to
        the accel and gyro triplets, plus the untouched original
        ((aug_num + 1)x expansion). Directly targets orientation/placement
        sensitivity (e.g. a wrist device mounted at a different angle).
    """
    if seed is not None:
        np.random.seed(seed)
    print(f"augmenting dataset: method={method}, base size={len(data):,}")

    if method == "channel_aug":
        parts_d, parts_l = [], []
        for perm in permutations([0, 1, 2]):
            perm = list(perm)
            cols = perm + [i + 3 for i in perm]
            parts_d.append(data[:, :, cols])
            parts_l.append(labels)
        data_res, label_res = np.concatenate(parts_d, axis=0), np.concatenate(parts_l, axis=0)

    elif method == "rotation_random":
        parts_d, parts_l = [data], [labels]
        for _ in range(aug_num):
            rot = special_ortho_group.rvs(3).astype(np.float32)
            acc_rot = data[:, :, :3] @ rot
            gyro_rot = data[:, :, 3:6] @ rot
            parts_d.append(np.concatenate([acc_rot, gyro_rot], axis=-1))
            parts_l.append(labels)
        data_res, label_res = np.concatenate(parts_d, axis=0), np.concatenate(parts_l, axis=0)

    else:
        raise ValueError(f"unknown augmentation method: {method}")

    print(f"augmented dataset size: {len(data_res):,}")
    return data_res.astype(np.float32), label_res


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(gpu=None):
    if gpu is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    print(f"{device} ({torch.cuda.device_count()} GPUs)")
    return device


def span_mask(seq_len, max_gram=10, p=0.2, goal_num_predict=15):
    ngrams = np.arange(1, max_gram + 1, dtype=np.int64)
    pvals = p * np.power(1 - p, np.arange(max_gram))
    pvals /= pvals.sum(keepdims=True)
    mask_pos = set()
    while len(mask_pos) < goal_num_predict:
        n = np.random.choice(ngrams, p=pvals)
        n = min(n, goal_num_predict - len(mask_pos))
        anchor = np.random.randint(seq_len)
        if anchor in mask_pos:
            continue
        for i in range(anchor, min(anchor + n, seq_len - 1)):
            mask_pos.add(i)
    return list(mask_pos)


class Preprocess4Mask:
    """Span-masks a fraction (mask_ratio) of timesteps in a window, replacing
    them with zeros (mask_prob) or random noise (replace_prob), and returns
    the masked window + the positions + the true values at those positions
    (the reconstruction target)."""
    def __init__(self, mask_ratio=0.15, max_gram=10, mask_prob=0.8, replace_prob=0.0):
        self.mask_ratio = mask_ratio
        self.max_gram = max_gram
        self.mask_prob = mask_prob
        self.replace_prob = replace_prob

    def __call__(self, instance):
        shape = instance.shape  # (seq_len, feature)
        n_pred = max(1, int(round(shape[0] * self.mask_ratio)))
        mask_pos = span_mask(shape[0], self.max_gram, goal_num_predict=n_pred)

        instance_mask = instance.copy()
        roll = np.random.rand()
        if roll < self.mask_prob:
            instance_mask[mask_pos, :] = 0.0
        elif roll < self.mask_prob + self.replace_prob:
            instance_mask[mask_pos, :] = np.random.random((len(mask_pos), shape[1]))

        seq = instance[mask_pos, :]
        return instance_mask, np.array(mask_pos), np.array(seq)


def _instance_norm(x_bcl_or_blc, feature_len, from_blc=True):
    """x: (B, L, C) if from_blc else (B, C, L). Normalizes each (batch, channel)
    row over the time axis (matches nn.InstanceNorm1d(feature_len))."""
    norm = nn.InstanceNorm1d(feature_len)
    t = torch.tensor(x_bcl_or_blc)
    if from_blc:
        t = t.transpose(1, 2)
    t = norm(t)
    if from_blc:
        t = t.transpose(1, 2)
    return t.numpy()


class Dataset4PretrainSSL(Dataset):
    """Self-supervised pretraining dataset: builds a weak-augmented and a
    strong-augmented view of every window, instance-normalizes each, then
    span-masks each view independently. __getitem__ returns both masked
    views + their reconstruction targets, for the dual masked-LM + NT-Xent
    contrastive objective."""
    def __init__(self, data, feature_len=6, mask_cfg=None):
        self.feature_len = feature_len
        mask_cfg = mask_cfg or {}
        self.mask_proc = Preprocess4Mask(**mask_cfg)

        aug1, aug2 = data_transform(data)  # weak, strong
        self.aug1 = _instance_norm(aug1, feature_len)
        self.aug2 = _instance_norm(aug2, feature_len)

    def __getitem__(self, index):
        mask_seq_1, masked_pos_1, seq_1 = self.mask_proc(self.aug1[index])
        mask_seq_2, masked_pos_2, seq_2 = self.mask_proc(self.aug2[index])
        return (torch.from_numpy(mask_seq_1).float(), torch.from_numpy(masked_pos_1).long(), torch.from_numpy(seq_1).float(),
                torch.from_numpy(mask_seq_2).float(), torch.from_numpy(masked_pos_2).long(), torch.from_numpy(seq_2).float())

    def __len__(self):
        return len(self.aug1)


class IMUWindowDataset(Dataset):
    """Supervised fine-tuning dataset: raw (N, 120, 6) windows + integer
    activity labels. Instance-normalizes each window the same way the
    pretraining views were normalized, so the encoder sees a matching input
    distribution at fine-tune time."""
    def __init__(self, data, labels, feature_len=6, normalize=True):
        self.data = _instance_norm(data, feature_len) if normalize else data
        self.labels = labels

    def __getitem__(self, index):
        return torch.from_numpy(self.data[index]).float(), torch.tensor(self.labels[index]).long()

    def __len__(self):
        return len(self.data)
