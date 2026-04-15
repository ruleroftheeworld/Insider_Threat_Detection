"""
refinement.py
=============
False Positive Reduction for Insider Threat Detection
Pipeline Step 5: Refine anomalies detected by clustering

Techniques used:
  1. Temporal Consistency   — one-time spikes vs sustained anomalies
  2. Role-Based Similarity  — anomaly score vs peer group (same role)
  3. Repeat Anomaly Boost   — users flagged multiple times are more suspicious
  4. Confidence Scoring     — weighted composite score to rank true threats

Outputs:
  - anomalies_after.csv
  - plots/refinement_before_vs_after.png
  - plots/refinement_confidence_distribution.png
  - plots/refinement_step_by_step.png
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from datetime import datetime

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE  = os.path.join(BASE_DIR, "outputs", "anomalies_before.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "outputs", "anomalies_after.csv")
PLOTS_DIR         = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# Thresholds (tune these per your dataset)
TEMPORAL_MIN_DAYS         = 2      # flag only if anomaly spans >= N days
ROLE_ZSCORE_THRESHOLD     = 1.5    # how far above role-peer mean to keep
REPEAT_MIN_COUNT          = 2      # minimum times flagged to get repeat boost
CONFIDENCE_THRESHOLD      = 0.40   # final cut-off: keep if score >= this

# Confidence weight breakdown (must sum to 1.0)
W_TEMPORAL   = 0.30
W_ROLE       = 0.35
W_REPEAT     = 0.20
W_CLUSTER    = 0.15   # raw cluster anomaly signal passed through

COLORS = {
    "before":  "#E74C3C",
    "after":   "#2ECC71",
    "neutral": "#95A5A6",
    "accent":  "#3498DB",
    "warn":    "#F39C12",
}

# ─────────────────────────────────────────────
# HELPER — pretty section headers
# ─────────────────────────────────────────────
def section(title: str):
    print(f"\n{'═'*60} - refinement.py:64")
    print(f"{title} - refinement.py:65")
    print(f"{'═'*60} - refinement.py:66")


# ─────────────────────────────────────────────
# STEP 0 — Load data
# ─────────────────────────────────────────────
def load_anomalies(path: str) -> pd.DataFrame:
    section("STEP 0 · Loading anomalies_before.csv")

    if not os.path.exists(path):
        print(f"[DEMO MODE] '{path}' not found  generating synthetic data for illustration. - refinement.py:76")
        df = _generate_synthetic_data()
    else:
        df = pd.read_csv(path)
        print(f"Loaded {len(df):,} anomaly records from '{path}' - refinement.py:80")

    # Normalise column names to lowercase
    df.columns = [c.lower().strip() for c in df.columns]

    # Ensure required columns exist with safe defaults
    required = {
        "user":          lambda: [f"U{i:04d}" for i in range(len(df))],
        "date":          lambda: pd.date_range("2024-01-01", periods=len(df), freq="D").astype(str),
        "role":          lambda: np.random.choice(["engineer","finance","hr","it","manager"], len(df)),
        "anomaly_score": lambda: np.random.uniform(0.5, 1.0, len(df)),
        "cluster_label": lambda: np.random.choice([-1, 0, 1], len(df)),
    }
    for col, default_fn in required.items():
        if col not in df.columns:
            print(f"[WARN] Column '{col}' missing  filling with synthetic values. - refinement.py:95")
            df[col] = default_fn()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["anomaly_score"] = pd.to_numeric(df["anomaly_score"], errors="coerce").fillna(0.5)
    print(f"Columns available: {list(df.columns)} - refinement.py:100")
    print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()} - refinement.py:101")
    print(f"Unique users flagged: {df['user'].nunique():,} - refinement.py:102")
    return df


def _generate_synthetic_data(n=300) -> pd.DataFrame:
    """Generate realistic-looking synthetic anomaly data when real file is absent."""
    np.random.seed(42)
    users   = [f"U{i:04d}" for i in np.random.randint(1, 80, n)]
    roles   = np.random.choice(["engineer","finance","hr","it","manager"], n,
                                p=[0.30, 0.20, 0.15, 0.25, 0.10])
    dates   = pd.date_range("2024-01-01", periods=n, freq="8h")[:n]
    scores  = np.clip(np.random.normal(0.65, 0.18, n), 0.1, 1.0)
    labels  = np.random.choice([-1, 0, 1, 2], n, p=[0.40, 0.30, 0.20, 0.10])
    return pd.DataFrame({"user": users, "date": dates, "role": roles,
                          "anomaly_score": scores, "cluster_label": labels})


# ─────────────────────────────────────────────
# STEP 1 — Temporal Consistency Filter
# ─────────────────────────────────────────────
def temporal_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-time anomaly spikes (single day) are likely noise.
    Keep users who appear anomalous across >= TEMPORAL_MIN_DAYS distinct dates.
    Adds column: temporal_days (int), temporal_pass (bool)
    """
    section("STEP 1 · Temporal Consistency Filter")
    print(f"Logic  : Keep users flagged on ≥ {TEMPORAL_MIN_DAYS} distinct dates - refinement.py:129")

    day_counts = (df.groupby("user")["date"]
                    .apply(lambda x: x.dt.date.nunique())
                    .rename("temporal_days")
                    .reset_index())

    df = df.merge(day_counts, on="user", how="left")
    df["temporal_pass"] = df["temporal_days"] >= TEMPORAL_MIN_DAYS

    kept    = df["temporal_pass"].sum()
    removed = (df["temporal_pass"] == False).sum()
    print(f"Before : {len(df):,} anomaly records - refinement.py:141")
    print(f"Kept   : {kept:,}  ({kept/len(df)*100:.1f}%) - refinement.py:142")
    print(f"Removed: {removed:,}   onetime spikes (likely false positives) - refinement.py:143")
    return df


# ─────────────────────────────────────────────
# STEP 2 — Role-Based Similarity Filter
# ─────────────────────────────────────────────
def role_based_similarity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare each user's anomaly score against peers in the same role.
    Anomalies close to the role mean are likely legitimate behaviour.
    Adds column: role_zscore (float), role_pass (bool)
    """
    section("STEP 2 · Role-Based Similarity Filter")
    print(f"Logic  : Keep if |zscore vs role peers| ≥ {ROLE_ZSCORE_THRESHOLD} - refinement.py:157")

    role_stats = (df.groupby("role")["anomaly_score"]
                    .agg(role_mean="mean", role_std="std")
                    .reset_index())
    role_stats["role_std"] = role_stats["role_std"].fillna(0.01)   # avoid div/0

    df = df.merge(role_stats, on="role", how="left")
    df["role_zscore"] = (df["anomaly_score"] - df["role_mean"]) / df["role_std"]
    df["role_pass"]   = df["role_zscore"] >= ROLE_ZSCORE_THRESHOLD

    kept    = df["role_pass"].sum()
    removed = (df["role_pass"] == False).sum()
    print(f"Role stats (mean anomaly score per role): - refinement.py:170")
    for _, row in role_stats.iterrows():
        print(f"{row['role']:12s}  mean={row['role_mean']:.3f}  std={row['role_std']:.3f} - refinement.py:172")
    print(f"Kept   : {kept:,}  ({kept/len(df)*100:.1f}%) - refinement.py:173")
    print(f"Removed: {removed:,}   within normal range for their role - refinement.py:174")
    return df


# ─────────────────────────────────────────────
# STEP 3 — Repeat Anomaly Boost
# ─────────────────────────────────────────────
def repeat_anomaly_boost(df: pd.DataFrame) -> pd.DataFrame:
    """
    Users flagged repeatedly are more likely to be genuine threats.
    Adds column: flag_count (int), repeat_boost (float 0-1), repeat_pass (bool)
    """
    section("STEP 3 · Repeat Anomaly Boost")
    print(f"Logic  : Users flagged ≥ {REPEAT_MIN_COUNT} times get a confidence boost - refinement.py:187")

    counts = (df.groupby("user").size()
                .rename("flag_count")
                .reset_index())
    df = df.merge(counts, on="user", how="left")

    # Normalise flag_count to 0-1 boost
    max_count = df["flag_count"].max() or 1
    df["repeat_boost"] = (df["flag_count"] / max_count).clip(0, 1)
    df["repeat_pass"]  = df["flag_count"] >= REPEAT_MIN_COUNT

    top = (df[["user","flag_count"]].drop_duplicates()
             .sort_values("flag_count", ascending=False).head(5))
    print(f"Top 5 mostflagged users: - refinement.py:201")
    for _, row in top.iterrows():
        print(f"{row['user']}  flagged {int(row['flag_count'])} times - refinement.py:203")

    kept = df["repeat_pass"].sum()
    print(f"Kept   : {kept:,}  ({kept/len(df)*100:.1f}%) - refinement.py:206")
    return df


# ─────────────────────────────────────────────
# STEP 4 — Confidence Scoring
# ─────────────────────────────────────────────
def compute_confidence(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine all signals into a single confidence score [0, 1].
    confidence = w_temporal * temporal_signal
               + w_role     * role_signal
               + w_repeat   * repeat_boost
               + w_cluster  * cluster_signal
    Adds column: confidence (float), is_true_threat (bool)
    """
    section("STEP 4 · Confidence Scoring")
    print(f"Weights: temporal={W_TEMPORAL}, role={W_ROLE}, - refinement.py:223"
          f"repeat={W_REPEAT}, cluster={W_CLUSTER}")
    print(f"Threshold: confidence ≥ {CONFIDENCE_THRESHOLD} → kept as TRUE THREAT - refinement.py:225")

    # Normalise each signal to [0, 1]
    temporal_signal = df["temporal_pass"].astype(float)

    role_sig_raw    = df["role_zscore"].clip(lower=0)
    role_signal     = role_sig_raw / (role_sig_raw.max() or 1)

    repeat_signal   = df["repeat_boost"]

    # cluster_label = -1 (noise) → low signal; others → high signal
    cluster_signal  = (df["cluster_label"] != -1).astype(float)
    # Also scale by raw anomaly_score
    cluster_signal  = cluster_signal * df["anomaly_score"]

    df["confidence"] = (W_TEMPORAL * temporal_signal
                      + W_ROLE     * role_signal
                      + W_REPEAT   * repeat_signal
                      + W_CLUSTER  * cluster_signal)

    df["confidence"]      = df["confidence"].clip(0, 1)
    df["is_true_threat"]  = df["confidence"] >= CONFIDENCE_THRESHOLD

    kept    = df["is_true_threat"].sum()
    removed = (df["is_true_threat"] == False).sum()
    print(f"\n  ┌─────────────────────────────────────┐ - refinement.py:250")
    print(f"│  BEFORE refinement : {len(df):>6,} anomalies │ - refinement.py:251")
    print(f"│  AFTER  refinement : {kept:>6,} anomalies │ - refinement.py:252")
    print(f"│  False positives removed : {removed:>5,}    │ - refinement.py:253")
    print(f"│  Reduction : {removed/len(df)*100:>5.1f}%                  │ - refinement.py:254")
    print(f"└─────────────────────────────────────┘ - refinement.py:255")
    return df


# ─────────────────────────────────────────────
# STEP 5 — Save outputs
# ─────────────────────────────────────────────
def save_outputs(df: pd.DataFrame):
    section("STEP 5 · Saving Outputs")

    # Full enriched data (all records, confidence scores attached)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved  : {OUTPUT_FILE}  ({len(df):,} rows, all records with scores) - refinement.py:267")

    # Confirmed threats only
    threats = df[df["is_true_threat"]]
    threats_file = "true_threats.csv"
    threats.to_csv(threats_file, index=False)
    print(f"Saved  : {threats_file}  ({len(threats):,} confirmed threat records) - refinement.py:273")

    # Per-user summary
    user_summary = (df.groupby("user")
                      .agg(
                          role          = ("role",          "first"),
                          flag_count    = ("flag_count",    "first"),
                          avg_score     = ("anomaly_score", "mean"),
                          max_score     = ("anomaly_score", "max"),
                          confidence    = ("confidence",    "max"),
                          is_true_threat= ("is_true_threat","any"),
                          temporal_days = ("temporal_days", "first"),
                      )
                      .reset_index()
                      .sort_values("confidence", ascending=False))
    user_summary.to_csv("user_threat_summary.csv", index=False)
    print(f"Saved  : user_threat_summary.csv  ({len(user_summary):,} unique users) - refinement.py:289")


# ─────────────────────────────────────────────
# VISUALISATION A — Before vs After bar chart
# ─────────────────────────────────────────────
def plot_before_after(df: pd.DataFrame):
    before  = len(df)
    after   = df["is_true_threat"].sum()
    removed = before - after

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("False Positive Reduction — Before vs After Refinement",
                 fontsize=14, fontweight="bold", y=1.02)

    # ── Left: counts bar ──
    ax = axes[0]
    bars = ax.bar(["Before\nRefinement", "After\nRefinement", "Removed\n(FP)"],
                  [before, after, removed],
                  color=[COLORS["before"], COLORS["after"], COLORS["neutral"]],
                  width=0.5, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, [before, after, removed]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(before*0.01, 1),
                f"{val:,}", ha="center", va="bottom", fontweight="bold", fontsize=11)
    ax.set_ylabel("Number of Anomaly Records", fontsize=11)
    ax.set_title("Anomaly Count", fontsize=12)
    ax.set_ylim(0, before * 1.15)
    ax.spines[["top","right"]].set_visible(False)

    # ── Right: pie chart ──
    ax2 = axes[1]
    ax2.pie([after, removed],
            labels=["True Threats\n(Kept)", "False Positives\n(Removed)"],
            colors=[COLORS["after"], COLORS["neutral"]],
            autopct="%1.1f%%", startangle=90,
            wedgeprops={"edgecolor":"white","linewidth":2},
            textprops={"fontsize":11})
    ax2.set_title(f"Composition After Refinement\n"
                  f"({removed/before*100:.1f}% reduction achieved)", fontsize=12)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "refinement_before_vs_after.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {path} - refinement.py:333")


# ─────────────────────────────────────────────
# VISUALISATION B — Confidence score distribution
# ─────────────────────────────────────────────
def plot_confidence_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5))

    true_conf  = df.loc[ df["is_true_threat"], "confidence"]
    false_conf = df.loc[df["is_true_threat"] == False, "confidence"]

    ax.hist(false_conf, bins=30, color=COLORS["neutral"], alpha=0.7,
            label="False Positives (removed)", edgecolor="white")
    ax.hist(true_conf,  bins=30, color=COLORS["after"],   alpha=0.8,
            label="True Threats (kept)",        edgecolor="white")
    ax.axvline(CONFIDENCE_THRESHOLD, color=COLORS["before"],
               linestyle="--", linewidth=2,
               label=f"Threshold = {CONFIDENCE_THRESHOLD}")

    ax.set_xlabel("Confidence Score", fontsize=12)
    ax.set_ylabel("Number of Records", fontsize=12)
    ax.set_title("Confidence Score Distribution\n"
                 "(How the threshold separates threats from noise)", fontsize=13)
    ax.legend(fontsize=10)
    ax.spines[["top","right"]].set_visible(False)

    path = os.path.join(PLOTS_DIR, "refinement_confidence_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {path} - refinement.py:363")


# ─────────────────────────────────────────────
# VISUALISATION C — Step-by-step funnel
# ─────────────────────────────────────────────
def plot_step_funnel(df: pd.DataFrame):
    total    = len(df)
    s1_pass  = df["temporal_pass"].sum()
    s2_pass  = (df["temporal_pass"] & df["role_pass"]).sum()
    s3_pass  = (df["temporal_pass"] & df["role_pass"] & df["repeat_pass"]).sum()
    s4_pass  = df["is_true_threat"].sum()

    steps  = ["Initial\nAnomalies", "After\nTemporal\nFilter",
              "After\nRole-Based\nFilter", "After\nRepeat\nBoost",
              "After\nConfidence\nScore"]
    values = [total, s1_pass, s2_pass, s3_pass, s4_pass]
    step_colors = [COLORS["before"], COLORS["warn"], COLORS["accent"],
                   COLORS["accent"], COLORS["after"]]

    fig, ax = plt.subplots(figsize=(13, 6))
    bars = ax.bar(steps, values, color=step_colors,
                  width=0.55, edgecolor="white", linewidth=1.5)

    for bar, val, prev in zip(bars, values, [None] + values[:-1]):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + total * 0.01,
                f"{val:,}", ha="center", va="bottom",
                fontweight="bold", fontsize=10)
        if prev is not None:
            removed = prev - val
            pct     = removed / total * 100
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() / 2,
                    f"−{removed:,}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color="white", fontsize=9, fontweight="bold")

    # Arrows between bars
    for i in range(len(bars)-1):
        x1 = bars[i].get_x()   + bars[i].get_width()
        x2 = bars[i+1].get_x()
        xm = (x1 + x2) / 2
        ax.annotate("", xy=(x2, values[i+1]/2),
                    xytext=(x1, values[i]/2),
                    arrowprops=dict(arrowstyle="->", color="grey", lw=1.5))

    ax.set_ylabel("Anomaly Records Remaining", fontsize=11)
    ax.set_title("Step-by-Step False Positive Reduction Funnel",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, total * 1.18)
    ax.spines[["top","right"]].set_visible(False)

    total_removed = total - s4_pass
    ax.text(0.98, 0.97,
            f"Total FP removed: {total_removed:,}  "
            f"({total_removed/total*100:.1f}%)",
            transform=ax.transAxes,
            ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", fc=COLORS["after"],
                      alpha=0.15, ec=COLORS["after"]))

    path = os.path.join(PLOTS_DIR, "refinement_step_by_step.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {path} - refinement.py:428")


# ─────────────────────────────────────────────
# VISUALISATION D — Role-level threat heatmap
# ─────────────────────────────────────────────
def plot_role_heatmap(df: pd.DataFrame):
    pivot = (df.groupby(["role","is_true_threat"])
               .size()
               .unstack(fill_value=0)
               .rename(columns={False:"False Positives", True:"True Threats"}))

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="RdYlGn",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Count"})
    ax.set_title("Threat Distribution by Role\n(True Threats vs False Positives)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Role", fontsize=11)
    plt.tight_layout()

    path = os.path.join(PLOTS_DIR, "refinement_role_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {path} - refinement.py:452")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n - refinement.py:459" + "▓"*60)
    print("INSIDER THREAT DETECTION  FALSE POSITIVE REDUCTION - refinement.py:460")
    print("| - refinement.py:461" + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("▓ - refinement.py:462"*60)

    # Load
    df = load_anomalies(INPUT_FILE)
    initial_count = len(df)

    # Pipeline
    df = temporal_consistency(df)
    df = role_based_similarity(df)
    df = repeat_anomaly_boost(df)
    df = compute_confidence(df)

    # Save
    save_outputs(df)

    # Visualise
    section("STEP 6 · Generating Visualizations")
    plot_before_after(df)
    plot_confidence_distribution(df)
    plot_step_funnel(df)
    plot_role_heatmap(df)

    # Final summary
    section("SUMMARY")
    final_count  = df["is_true_threat"].sum()
    fp_removed   = initial_count - final_count
    print(f"Initial anomalies   : {initial_count:,} - refinement.py:488")
    print(f"True threats kept   : {final_count:,} - refinement.py:489")
    print(f"False positives cut : {fp_removed:,}  ({fp_removed/initial_count*100:.1f}%) - refinement.py:490")
    print(f"\n  Output files: - refinement.py:491")
    print(f"✔ {OUTPUT_FILE} - refinement.py:492")
    print(f"✔ true_threats.csv - refinement.py:493")
    print(f"✔ user_threat_summary.csv - refinement.py:494")
    print(f"✔ plots/refinement_before_vs_after.png - refinement.py:495")
    print(f"✔ plots/refinement_confidence_distribution.png - refinement.py:496")
    print(f"✔ plots/refinement_step_by_step.png - refinement.py:497")
    print(f"✔ plots/refinement_role_heatmap.png - refinement.py:498")
    print()


if __name__ == "__main__":
    main()