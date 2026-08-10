import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import confusion_matrix, accuracy_score

# Paths made relative to this repo's layout (run from the v6-baseline/
# directory, after source_eval_accel_csv.py has produced accel_predictions.csv here).
PRED_CSV = "accel_predictions.csv"
OUT_DIR  = "."

# ===================== GROUND TRUTH (from recording notes) =====================
# (start_sec, end_sec, true_label, starting_HR, clock_time)
SEGMENTS = [
    (0,   60,  "sitting", 80, "6:00 pm"),
    (60,  120, "walking", 66, "6:01 pm"),
    (120, 180, "stairs",  75, "6:02 pm"),
    (180, 240, "sitting", 97, "6:03 pm"),
    (240, 300, "walking", 83, "6:04 pm"),
]

TRUE_CLASSES = ["sitting", "walking", "stairs"]

# Model now predicts "stairs" directly (stairs_up/stairs_down were merged), so no
# collapsing is needed for this v6 model - predicted_label is used as-is.
COLLAPSE_MAP = {}


def true_label_for(t):
    for start, end, label, hr, clock in SEGMENTS:
        if start <= t < end:
            return label
    return "unknown"


def main():
    df = pd.read_csv(PRED_CSV)
    df["true_label"] = df["window_start_sec"].apply(true_label_for)
    df = df[df["true_label"] != "unknown"].reset_index(drop=True)

    df["pred_collapsed"] = df["predicted_label"].replace(COLLAPSE_MAP)

    acc = accuracy_score(df["true_label"], df["pred_collapsed"])
    print(f"Overall accuracy: {acc:.1%}")
    print(f"Windows compared: {len(df)}\n")

    print("Per true-activity accuracy:")
    for lbl in TRUE_CLASSES:
        sub = df[df["true_label"] == lbl]
        if len(sub) == 0:
            continue
        sub_acc = accuracy_score(sub["true_label"], sub["pred_collapsed"])
        print(f"  {lbl:10s}: {sub_acc:.1%}  ({len(sub)} windows)")

    # ===================== CONFUSION MATRIX (fine-grained predictions) =====================
    pred_classes = sorted(df["predicted_label"].unique())
    cm = confusion_matrix(df["true_label"], df["predicted_label"],
                           labels=TRUE_CLASSES)
    cm_full = pd.crosstab(df["true_label"], df["predicted_label"]) \
                .reindex(index=TRUE_CLASSES, columns=pred_classes, fill_value=0)
    print("\nConfusion matrix (rows=true, cols=predicted):")
    print(cm_full)

    # ===================== FIGURE: 3-panel comparison =====================
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 1, height_ratios=[2, 2, 1.6], hspace=0.5)

    # --- Panel 1: Ground-truth timeline ---
    ax1 = fig.add_subplot(gs[0])
    colors = {"sitting": "#4C72B0", "walking": "#55A868", "stairs": "#C44E52"}
    for start, end, label, hr, clock in SEGMENTS:
        ax1.axvspan(start, min(end, df["window_start_sec"].max() + 2.5),
                    color=colors[label], alpha=0.6)
        mid = (start + min(end, df["window_start_sec"].max() + 2.5)) / 2
        ax1.text(mid, 0.5, f"{label}\nHR~{hr}\n{clock}", ha="center", va="center",
                  fontsize=9, fontweight="bold")
    ax1.set_xlim(0, df["window_start_sec"].max() + 2.5)
    ax1.set_ylim(0, 1)
    ax1.set_yticks([])
    ax1.set_title("Ground truth (from recording notes)")
    ax1.set_xlabel("Time (s)")

    # --- Panel 2: Predicted timeline (fine-grained, all 8 classes) ---
    ax2 = fig.add_subplot(gs[1])
    all_labels = ["sitting", "standing", "walking", "jogging", "running",
                  "lying_down", "stairs"]
    label_to_y = {l: i for i, l in enumerate(all_labels)}
    ys = df["predicted_label"].map(label_to_y)
    ax2.step(df["window_start_sec"], ys, where="post", color="black", linewidth=1)
    correct = df["true_label"] == df["pred_collapsed"]
    ax2.scatter(df.loc[correct, "window_start_sec"], ys[correct],
                color="green", s=18, zorder=3, label="matches ground truth")
    ax2.scatter(df.loc[~correct, "window_start_sec"], ys[~correct],
                color="red", s=18, zorder=3, label="mismatch")
    ax2.set_yticks(range(len(all_labels)))
    ax2.set_yticklabels(all_labels)
    ax2.set_xlim(0, df["window_start_sec"].max() + 2.5)
    ax2.set_title("har_torch model prediction (per 2.5s window)")
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc="upper right", fontsize=8)

    # --- Panel 3: Confusion matrix heatmap ---
    ax3 = fig.add_subplot(gs[2])
    im = ax3.imshow(cm_full.values, cmap="Blues", aspect="auto")
    ax3.set_xticks(range(len(pred_classes)))
    ax3.set_xticklabels(pred_classes, rotation=45, ha="right")
    ax3.set_yticks(range(len(TRUE_CLASSES)))
    ax3.set_yticklabels(TRUE_CLASSES)
    ax3.set_xlabel("Predicted")
    ax3.set_ylabel("True")
    ax3.set_title(f"Confusion matrix — overall accuracy {acc:.1%}")
    for i in range(cm_full.shape[0]):
        for j in range(cm_full.shape[1]):
            v = cm_full.values[i, j]
            if v > 0:
                ax3.text(j, i, str(v), ha="center", va="center",
                          color="white" if v > cm_full.values.max() / 2 else "black",
                          fontsize=8)

    fig.suptitle("accel.csv — Ground truth vs har_torch (CNN+SE+LSTM) predictions",
                 fontsize=13, fontweight="bold")
    out_png = f"{OUT_DIR}\\ground_truth_vs_prediction.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"\nSaved comparison figure -> {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    main()
