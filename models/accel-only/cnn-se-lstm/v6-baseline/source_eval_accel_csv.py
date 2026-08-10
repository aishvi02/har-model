import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt
from scipy.stats import skew
from collections import Counter
import matplotlib.pyplot as plt

# ===================== PATHS =====================
# Paths made relative to this repo's layout (run this script from the
# v6-baseline/ directory it lives in). Originally hardcoded absolute paths
# in the source project.
CKPT_PATH  = "checkpoint/cnn_se_lstm_v6_baseline.pt"
ACCEL_CSV  = "../../../datasets/accel_sample.csv"
OUT_DIR    = "."

# ===================== EXACT MODEL FROM TRAINING CODE =====================
class SEBlock(nn.Module):
    def __init__(self, channels, ratio=8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // ratio, 1)),
            nn.ReLU(),
            nn.Linear(max(channels // ratio, 1), channels),
            nn.Sigmoid(),
        )
    def forward(self, x):
        s = self.pool(x).squeeze(-1)
        s = self.fc(s).unsqueeze(-1)
        return x * s

class ConvSEBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, se_ratio=8, dropout=0.3):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.Conv1d(out_ch, out_ch, kernel, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
        )
        self.se = SEBlock(out_ch, se_ratio)
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        x = self.net(x)
        x = self.se(x)
        x = self.pool(x)
        return self.dropout(x)

class ConvSEBlockNoPool(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, se_ratio=8, dropout=0.3):
        super().__init__()
        pad = kernel // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
        )
        self.se = SEBlock(out_ch, se_ratio)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        x = self.conv(x)
        x = self.se(x)
        return self.dropout(x)

class HARCNN_SE_LSTM(nn.Module):
    def __init__(self, n_channels, num_classes=8):
        super().__init__()
        self.block1 = ConvSEBlock(n_channels, 64, kernel=5)
        self.block2 = ConvSEBlock(64, 96, kernel=3)
        self.block3 = ConvSEBlockNoPool(96, 128, kernel=3)
        self.lstm1 = nn.LSTM(128, 96, batch_first=True)
        self.lstm2 = nn.LSTM(96, 64, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = x[:, -1, :]
        return self.head(x)

# ===================== LOAD MODEL =====================
ckpt = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)
label_names = ckpt['label_names']
print('n_channels in ckpt:', ckpt['n_channels'])
print('labels:', label_names)

model = HARCNN_SE_LSTM(n_channels=ckpt['n_channels'], num_classes=len(label_names))
try:
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    print('STRICT load SUCCESS')
except Exception as e:
    print('Strict failed:', e)
    missing, unexpected = model.load_state_dict(ckpt['model_state_dict'], strict=False)
    print('Missing:', missing)
    print('Unexpected:', unexpected)
model.eval()

# ===================== FILTERS (exact, mirrors har_torch.py) =====================
TARGET_HZ   = 50
WINDOW_SEC  = 2.5
OVERLAP     = 0.5
WINDOW_SAMP = int(WINDOW_SEC * TARGET_HZ)   # 125 samples (2.5s @ 50Hz)

def butter_bandpass(data, lowcut=0.3, highcut=20.0, fs=TARGET_HZ, order=4):
    nyq = fs / 2
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, data, axis=0).astype(np.float32)

def butter_lowpass(data, cutoff=0.3, fs=TARGET_HZ, order=4):
    nyq = fs / 2
    b, a = butter(order, cutoff / nyq, btype='low')
    return filtfilt(b, a, data, axis=0).astype(np.float32)

def add_magnitude_channel(X):
    mag = np.sqrt((X[:, :, :3] ** 2).sum(axis=2, keepdims=True))
    return np.concatenate([X, mag], axis=-1).astype(np.float32)

def add_directional_features(X):
    dynamic = X[:, :, :3]
    gravity = X[:, :, 3:6]
    N, T, _ = dynamic.shape

    grav_mean = np.tile(gravity.mean(axis=1, keepdims=True), (1, T, 1))
    vert      = dynamic[:, :, 2]
    skew_vals = skew(vert, axis=1)
    skew_vals = np.nan_to_num(skew_vals, nan=0.0)
    skew_ch   = np.tile(skew_vals[:, None, None], (1, T, 1))
    pos_ch    = np.tile(np.where(vert > 0, vert, 0).mean(axis=1)[:, None, None], (1, T, 1))
    neg_ch    = np.tile(np.where(vert < 0, vert, 0).mean(axis=1)[:, None, None], (1, T, 1))

    return np.concatenate([X, grav_mean, skew_ch, pos_ch, neg_ch],
                          axis=-1).astype(np.float32)

def add_domain_feature(X, domain_value=1.00):
    dom_ch = np.full((X.shape[0], X.shape[1], 1), domain_value, dtype=np.float32)
    return np.concatenate([X, dom_ch], axis=-1)

# ===================== LOAD ACC =====================
acc_df = pd.read_csv(ACCEL_CSV)
acc_df['ts'] = pd.to_datetime(acc_df['timestamp'])
t0 = acc_df['ts'].iloc[0]
acc_df['t_sec'] = (acc_df['ts'] - t0).dt.total_seconds().values
raw = acc_df[['x', 'y', 'z']].values.astype(np.float32)
print('Raw ACC shape:', raw.shape, 'duration:', acc_df['t_sec'].iloc[-1])

# ===================== WINDOWING + FEATURES (mirrors har_torch.py) =====================
print('\nApplying bandpass / gravity filters ...')
acc_bp   = butter_bandpass(raw)
acc_grav = butter_lowpass(raw)

step = int(WINDOW_SAMP * (1 - OVERLAP))
starts = list(range(0, len(raw) - WINDOW_SAMP + 1, step))
X_bp   = np.stack([acc_bp[s:s + WINDOW_SAMP]   for s in starts]).astype(np.float32)
X_grav = np.stack([acc_grav[s:s + WINDOW_SAMP] for s in starts]).astype(np.float32)
X6     = np.concatenate([X_bp, X_grav], axis=-1)
window_start_sec = np.array([acc_df['t_sec'].iloc[s] for s in starts])
print(f'Windows: {X6.shape}')

print('Step 1: per-recording normalisation (matches training\'s per-subject normalisation)')
mean = X6.mean(axis=(0, 1), keepdims=True)
std  = X6.std(axis=(0, 1), keepdims=True) + 1e-8
X_norm = (X6 - mean) / std

print('Step 2: magnitude channel')
X_mag = add_magnitude_channel(X_norm)          # 7 ch

print('Step 3: directional features')
X_dir = add_directional_features(X_mag)        # 13 ch

print('Step 4: domain channel (treated as unseen/"realworld"-like = 1.00)')
X_dom = add_domain_feature(X_dir, domain_value=1.00)   # 14 ch
X_dom = np.nan_to_num(X_dom, nan=0.0, posinf=0.0, neginf=0.0)

if 'norm_mean' in ckpt and 'norm_std' in ckpt:
    print('Step 5: applying checkpoint\'s saved global normalization (matches training exactly)')
    X_dom = (X_dom - ckpt['norm_mean']) / ckpt['norm_std']
else:
    print('Step 5: SKIPPED - checkpoint has no saved norm_mean/norm_std (older model); '
          'predictions may be less reliable since this stage won\'t match training.')

print(f'Final feature shape: {X_dom.shape}')

assert X_dom.shape[-1] == ckpt['n_channels'], \
    f"Channel mismatch: built {X_dom.shape[-1]}, checkpoint expects {ckpt['n_channels']}"

# ===================== INFERENCE =====================
X_tensor = torch.from_numpy(X_dom.transpose(0, 2, 1))  # (N, C, T)

preds = []
probs_all = []
with torch.no_grad():
    for i in range(0, len(X_tensor), 64):
        batch = X_tensor[i:i + 64]
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)
        preds.extend(logits.argmax(1).numpy())
        probs_all.append(probs.numpy())

preds = np.array(preds)
probs_all = np.concatenate(probs_all, axis=0)
pred_labels = [label_names[p] for p in preds]

# ===================== REPORT =====================
counts = Counter(pred_labels)
print('\n================ Predicted activity distribution ================')
for lbl, cnt in counts.most_common():
    print(f'  {lbl:15s}: {cnt:4d} windows  ({cnt / len(preds) * 100:5.1f}%)')

print('\n================ Timeline (window start sec -> predicted label) ================')
for t, lbl, p in zip(window_start_sec, pred_labels, probs_all.max(axis=1)):
    print(f'  {t:7.1f}s  {lbl:15s}  (conf={p:.2f})')

# Save results to CSV
out_csv = f'{OUT_DIR}\\accel_predictions.csv'
pd.DataFrame({
    'window_start_sec': window_start_sec,
    'predicted_label': pred_labels,
    'confidence': probs_all.max(axis=1),
}).to_csv(out_csv, index=False)
print(f'\nSaved per-window predictions -> {out_csv}')

# Plot predicted activity over time
fig, ax = plt.subplots(figsize=(14, 4))
label_to_y = {l: i for i, l in enumerate(label_names)}
ys = [label_to_y[l] for l in pred_labels]
ax.step(window_start_sec, ys, where='post')
ax.set_yticks(range(len(label_names)))
ax.set_yticklabels(label_names)
ax.set_xlabel('Time (s)')
ax.set_title('Predicted activity over time — accel.csv')
plt.tight_layout()
out_png = f'{OUT_DIR}\\accel_inference_timeline.png'
plt.savefig(out_png, dpi=150)
print(f'Saved timeline plot -> {out_png}')
plt.show()
