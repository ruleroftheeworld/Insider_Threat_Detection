"""
evaluate.py
===========
Evaluation Module — Graph-Based Insider Threat Detection
Pipeline Step 6: Measure precision, recall, FPR before & after refinement

Outputs:
  - evaluation_report.csv
  - evaluation_summary.json
  - plots/eval_metrics_comparison.png
  - plots/eval_confusion_matrices.png
  - plots/eval_roc_pr_curves.png
  - plots/eval_threshold_analysis.png
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from datetime import datetime
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_curve, auc, precision_recall_curve,
    average_precision_score
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BEFORE_FILE   = "anomalies_before.csv"
AFTER_FILE    = "anomalies_after.csv"
PLOTS_DIR     = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

COLORS = {
    "before":  "#E74C3C",
    "after":   "#2ECC71",
    "neutral": "#7F8C8D",
    "accent":  "#3498DB",
    "warn":    "#F39C12",
    "bg":      "#1A1A2E",
    "grid":    "#2D2D44",
}

plt.rcParams.update({
    "figure.facecolor":  "#1A1A2E",
    "axes.facecolor":    "#16213E",
    "axes.edgecolor":    "#2D2D44",
    "axes.labelcolor":   "#ECF0F1",
    "xtick.color":       "#95A5A6",
    "ytick.color":       "#95A5A6",
    "text.color":        "#ECF0F1",
    "grid.color":        "#2D2D44",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
})


def section(title):
    print(f"\n{'═'*60}\n  {title}\n{'═'*60} - evaluate.py:66")


# ─────────────────────────────────────────────
# DATA LOADING & GROUND TRUTH SIMULATION
# ─────────────────────────────────────────────
def load_data():
    section("STEP 1 · Loading Data")

    def _load_or_synth(path, label):
        if os.path.exists(path):
            df = pd.read_csv(path)
            df.columns = [c.lower().strip() for c in df.columns]
            print(f"Loaded '{path}': {len(df):,} records - evaluate.py:79")
            return df
        print(f"[DEMO] '{path}' not found  generating synthetic data - evaluate.py:81")
        return _synthetic(label)

    before = _load_or_synth(BEFORE_FILE, "before")
    after  = _load_or_synth(AFTER_FILE,  "after")
    return before, after


def _synthetic(tag):
    """Realistic synthetic data with ground-truth labels."""
    np.random.seed(42 if tag == "before" else 7)
    n = 400 if tag == "before" else 180
    users  = [f"U{i:04d}" for i in np.random.randint(1, 100, n)]
    roles  = np.random.choice(["engineer","finance","hr","it","manager"], n)
    scores = np.clip(np.random.normal(0.62, 0.20, n), 0.05, 1.0)
    # ground truth: ~20% are actual threats
    true_label = (scores > 0.75).astype(int)
    # predicted: anomaly_score > 0.50 → flagged
    pred_label = (scores > 0.50).astype(int)
    conf = np.clip(scores + np.random.normal(0, 0.05, n), 0, 1)
    return pd.DataFrame({
        "user":           users,
        "role":           roles,
        "anomaly_score":  scores,
        "confidence":     conf,
        "true_label":     true_label,
        "is_true_threat": pred_label.astype(bool),
        "cluster_label":  np.random.choice([-1,0,1,2], n),
    })


def ensure_ground_truth(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    """
    In production use your labelled ground truth.
    Here we derive a simulated ground truth from anomaly_score > 0.75
    if 'true_label' column is absent.
    """
    if "true_label" not in df.columns:
        if "anomaly_score" in df.columns:
            df["true_label"] = (df["anomaly_score"] > 0.75).astype(int)
        else:
            df["true_label"] = np.random.choice([0, 1], len(df), p=[0.80, 0.20])
        print(f"[{tag}] 'true_label' derived from anomaly_score (>0.75 = threat) - evaluate.py:123")

    if "is_true_threat" not in df.columns:
        if "confidence" in df.columns:
            df["is_true_threat"] = df["confidence"] >= 0.40
        else:
            df["is_true_threat"] = df["anomaly_score"] >= 0.50
        print(f"[{tag}] 'is_true_threat' derived from confidence/score threshold - evaluate.py:130")

    if "confidence" not in df.columns:
        df["confidence"] = df.get("anomaly_score", pd.Series(np.random.uniform(0.3, 0.9, len(df))))

    return df


# ─────────────────────────────────────────────
# CORE METRICS
# ─────────────────────────────────────────────
def compute_metrics(df: pd.DataFrame, tag: str) -> dict:
    y_true = df["true_label"].astype(int)
    y_pred = df["is_true_threat"].astype(int)
    y_prob = df["confidence"].clip(0, 1)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    f1        = f1_score(y_true, y_pred, zero_division=0)
    fpr_val   = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr_val   = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    accuracy  = (tp + tn) / len(y_true)

    fpr_arr, tpr_arr, roc_thresh = roc_curve(y_true, y_prob)
    roc_auc   = auc(fpr_arr, tpr_arr)
    prec_arr, rec_arr, pr_thresh = precision_recall_curve(y_true, y_prob)
    avg_prec  = average_precision_score(y_true, y_prob)

    metrics = dict(
        tag=tag, total=len(df),
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        fpr=round(fpr_val, 4),
        fnr=round(fnr_val, 4),
        accuracy=round(accuracy, 4),
        roc_auc=round(roc_auc, 4),
        avg_precision=round(avg_prec, 4),
        # curves (not JSON-serializable, handled separately)
        _fpr_arr=fpr_arr, _tpr_arr=tpr_arr,
        _prec_arr=prec_arr, _rec_arr=rec_arr,
    )

    print(f"\n  ── {tag.upper()} REFINEMENT ────────────────── - evaluate.py:176")
    print(f"Total records  : {len(df):,} - evaluate.py:177")
    print(f"TP={tp}  FP={fp}  TN={tn}  FN={fn} - evaluate.py:178")
    print(f"Precision      : {precision:.4f} - evaluate.py:179")
    print(f"Recall         : {recall:.4f} - evaluate.py:180")
    print(f"F1Score       : {f1:.4f} - evaluate.py:181")
    print(f"False Pos Rate : {fpr_val:.4f} - evaluate.py:182")
    print(f"ROCAUC        : {roc_auc:.4f} - evaluate.py:183")
    return metrics


# ─────────────────────────────────────────────
# SAVE REPORT
# ─────────────────────────────────────────────
def save_report(m_before: dict, m_after: dict):
    section("STEP 3 · Saving Evaluation Report")

    safe_keys = [k for k in m_before if not k.startswith("_")]
    rows = [{k: m[k] for k in safe_keys} for m in [m_before, m_after]]
    df_report = pd.DataFrame(rows)
    df_report.to_csv("evaluation_report.csv", index=False)
    print("Saved: evaluation_report.csv - evaluate.py:197")

    summary = {
        "generated_at": datetime.now().isoformat(),
        "before": {k: m_before[k] for k in safe_keys},
        "after":  {k: m_after[k]  for k in safe_keys},
        "improvement": {
            "precision_delta": round(m_after["precision"] - m_before["precision"], 4),
            "recall_delta":    round(m_after["recall"]    - m_before["recall"],    4),
            "fpr_delta":       round(m_after["fpr"]       - m_before["fpr"],       4),
            "f1_delta":        round(m_after["f1"]        - m_before["f1"],        4),
            "fp_removed":      m_before["fp"] - m_after["fp"],
            "fp_reduction_pct":round((m_before["fp"] - m_after["fp"]) /
                                      max(m_before["fp"], 1) * 100, 1),
        }
    }
    with open("evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved: evaluation_summary.json - evaluate.py:215")
    return summary


# ─────────────────────────────────────────────
# PLOT A — Metrics Comparison Bar Chart
# ─────────────────────────────────────────────
def plot_metrics_comparison(m_before: dict, m_after: dict):
    metrics_keys   = ["precision", "recall", "f1", "fpr", "accuracy", "roc_auc"]
    metrics_labels = ["Precision", "Recall", "F1-Score",
                      "False Pos Rate", "Accuracy", "ROC-AUC"]

    vals_before = [m_before[k] for k in metrics_keys]
    vals_after  = [m_after[k]  for k in metrics_keys]

    x    = np.arange(len(metrics_keys))
    w    = 0.35
    fig, ax = plt.subplots(figsize=(13, 6))
    fig.patch.set_facecolor(COLORS["bg"])

    bars_b = ax.bar(x - w/2, vals_before, w, label="Before Refinement",
                    color=COLORS["before"], alpha=0.85, edgecolor="none")
    bars_a = ax.bar(x + w/2, vals_after,  w, label="After Refinement",
                    color=COLORS["after"],  alpha=0.85, edgecolor="none")

    for bar in bars_b:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8.5,
                color=COLORS["before"])
    for bar in bars_a:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8.5,
                color=COLORS["after"])

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels, fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_title("Evaluation Metrics — Before vs After Refinement",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[:].set_visible(False)

    # Delta annotations
    for i, (vb, va, lbl) in enumerate(zip(vals_before, vals_after, metrics_keys)):
        delta = va - vb
        sign  = "+" if delta >= 0 else ""
        color = COLORS["after"] if (lbl != "fpr" and delta >= 0) or \
                                   (lbl == "fpr" and delta <= 0) else COLORS["before"]
        ax.text(i, max(vb, va) + 0.05, f"{sign}{delta:.3f}",
                ha="center", fontsize=8, color=color, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "eval_metrics_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"Plot saved: {path} - evaluate.py:272")


# ─────────────────────────────────────────────
# PLOT B — Confusion Matrices (side by side)
# ─────────────────────────────────────────────
def plot_confusion_matrices(before_df: pd.DataFrame, after_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(COLORS["bg"])
    fig.suptitle("Confusion Matrices — Before vs After Refinement",
                 fontsize=13, fontweight="bold", color="white")

    for ax, df, label, color in zip(
        axes,
        [before_df, after_df],
        ["Before Refinement", "After Refinement"],
        [COLORS["before"], COLORS["after"]]
    ):
        y_true = df["true_label"].astype(int)
        y_pred = df["is_true_threat"].astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

        cmap = sns.light_palette(color, as_cmap=True)
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap,
                    xticklabels=["Predicted\nNormal", "Predicted\nThreat"],
                    yticklabels=["Actual\nNormal", "Actual\nThreat"],
                    linewidths=1, linecolor="#1A1A2E",
                    annot_kws={"size": 14, "weight": "bold"},
                    ax=ax, cbar=False)
        ax.set_title(label, fontsize=11, color=color, pad=8)
        ax.tick_params(colors="white", labelsize=9)

        tn, fp, fn, tp = cm.ravel()
        ax.text(0.5, -0.18,
                f"TP={tp}  FP={fp}  TN={tn}  FN={fn}",
                ha="center", transform=ax.transAxes,
                fontsize=9, color="#95A5A6")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "eval_confusion_matrices.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"Plot saved: {path} - evaluate.py:314")


# ─────────────────────────────────────────────
# PLOT C — ROC + PR Curves
# ─────────────────────────────────────────────
def plot_roc_pr(m_before: dict, m_after: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(COLORS["bg"])

    # ROC
    ax = axes[0]
    ax.plot(m_before["_fpr_arr"], m_before["_tpr_arr"],
            color=COLORS["before"], lw=2,
            label=f"Before (AUC={m_before['roc_auc']:.3f})")
    ax.plot(m_after["_fpr_arr"],  m_after["_tpr_arr"],
            color=COLORS["after"],  lw=2,
            label=f"After  (AUC={m_after['roc_auc']:.3f})")
    ax.plot([0,1],[0,1], color=COLORS["neutral"], lw=1, linestyle="--",
            label="Random")
    ax.fill_between(m_after["_fpr_arr"], m_after["_tpr_arr"], alpha=0.08,
                    color=COLORS["after"])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title("ROC Curve", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    ax.spines[:].set_visible(False)

    # PR
    ax2 = axes[1]
    ax2.plot(m_before["_rec_arr"], m_before["_prec_arr"],
             color=COLORS["before"], lw=2,
             label=f"Before (AP={m_before['avg_precision']:.3f})")
    ax2.plot(m_after["_rec_arr"],  m_after["_prec_arr"],
             color=COLORS["after"],  lw=2,
             label=f"After  (AP={m_after['avg_precision']:.3f})")
    ax2.fill_between(m_after["_rec_arr"], m_after["_prec_arr"], alpha=0.08,
                     color=COLORS["after"])
    ax2.set_xlabel("Recall",    fontsize=11)
    ax2.set_ylabel("Precision", fontsize=11)
    ax2.set_title("Precision-Recall Curve", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.2)
    ax2.spines[:].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "eval_roc_pr_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"Plot saved: {path} - evaluate.py:364")


# ─────────────────────────────────────────────
# PLOT D — Threshold Analysis
# ─────────────────────────────────────────────
def plot_threshold_analysis(after_df: pd.DataFrame):
    y_true = after_df["true_label"].astype(int)
    y_prob = after_df["confidence"].clip(0, 1)

    thresholds = np.linspace(0.1, 0.9, 80)
    precisions, recalls, fprs, f1s = [], [], [], []

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2*p*r / (p + r) if (p + r) > 0 else 0
        fpr_ = fp / (fp + tn) if (fp + tn) > 0 else 0
        precisions.append(p); recalls.append(r)
        f1s.append(f); fprs.append(fpr_)

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor(COLORS["bg"])
    ax.plot(thresholds, precisions, color=COLORS["accent"], lw=2, label="Precision")
    ax.plot(thresholds, recalls,    color=COLORS["warn"],   lw=2, label="Recall")
    ax.plot(thresholds, f1s,        color=COLORS["after"],  lw=2.5, label="F1-Score")
    ax.plot(thresholds, fprs,       color=COLORS["before"], lw=2, linestyle="--",
            label="FP Rate")

    best_t = thresholds[np.argmax(f1s)]
    ax.axvline(best_t, color="white", lw=1.5, linestyle=":",
               label=f"Best threshold = {best_t:.2f}")

    ax.set_xlabel("Confidence Threshold", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Threshold vs Metrics Analysis (After Refinement)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    ax.spines[:].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "eval_threshold_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"Plot saved: {path} - evaluate.py:411")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n - evaluate.py:418" + "▓"*60)
    print("INSIDER THREAT DETECTION  EVALUATION - evaluate.py:419")
    print("| - evaluate.py:420" + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("▓ - evaluate.py:421"*60)

    before_df, after_df = load_data()
    before_df = ensure_ground_truth(before_df, "before")
    after_df  = ensure_ground_truth(after_df,  "after")

    section("STEP 2 · Computing Metrics")
    m_before = compute_metrics(before_df, "before")
    m_after  = compute_metrics(after_df,  "after")

    summary = save_report(m_before, m_after)

    impr = summary["improvement"]
    section("KEY IMPROVEMENTS")
    print(f"Precision  : {m_before['precision']:.4f} → {m_after['precision']:.4f} - evaluate.py:435"
          f"({'+' if impr['precision_delta']>=0 else ''}{impr['precision_delta']:.4f})")
    print(f"Recall     : {m_before['recall']:.4f} → {m_after['recall']:.4f} - evaluate.py:437"
          f"({'+' if impr['recall_delta']>=0 else ''}{impr['recall_delta']:.4f})")
    print(f"FP Rate    : {m_before['fpr']:.4f} → {m_after['fpr']:.4f} - evaluate.py:439"
          f"({'+' if impr['fpr_delta']>=0 else ''}{impr['fpr_delta']:.4f})")
    print(f"F1Score   : {m_before['f1']:.4f} → {m_after['f1']:.4f} - evaluate.py:441"
          f"({'+' if impr['f1_delta']>=0 else ''}{impr['f1_delta']:.4f})")
    print(f"FP removed : {impr['fp_removed']}  ({impr['fp_reduction_pct']}% reduction) - evaluate.py:443")

    section("STEP 4 · Generating Evaluation Plots")
    plot_metrics_comparison(m_before, m_after)
    plot_confusion_matrices(before_df, after_df)
    plot_roc_pr(m_before, m_after)
    plot_threshold_analysis(after_df)

    section("DONE")
    print("Output files: - evaluate.py:452")
    print("✔ evaluation_report.csv - evaluate.py:453")
    print("✔ evaluation_summary.json - evaluate.py:454")
    print("✔ plots/eval_metrics_comparison.png - evaluate.py:455")
    print("✔ plots/eval_confusion_matrices.png - evaluate.py:456")
    print("✔ plots/eval_roc_pr_curves.png - evaluate.py:457")
    print("✔ plots/eval_threshold_analysis.png - evaluate.py:458")
    print()


if __name__ == "__main__":
    main()
    