"""
clustering.py
-------------
Step 4: HDBSCAN Clustering + Anomaly Detection (BEFORE Refinement)
- Loads embeddings.csv
- Reduces dims with UMAP (or PCA fallback)
- Runs HDBSCAN
- Labels outliers (cluster == -1) as anomalies
- Saves anomalies_before.csv
- Plots cluster map with anomalies highlighted
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import hdbscan
import warnings
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
EMBEDDINGS_CSV       = "outputs/embeddings.csv"
ANOMALIES_BEFORE_CSV = "outputs/anomalies_before.csv"
CLUSTER_PLOT_PATH    = "outputs/plot_clusters_before.png"
ALL_LABELS_CSV       = "outputs/cluster_labels.csv"

os.makedirs("outputs", exist_ok=True)

# ── HDBSCAN Hyperparameters ───────────────────────────────────────────────────
MIN_CLUSTER_SIZE  = 5     # Min points to form a cluster
MIN_SAMPLES       = 3     # Controls outlier sensitivity (lower → more outliers)
METRIC            = "euclidean"
CLUSTER_METHOD    = "eom"   # 'eom' (excess of mass) or 'leaf'

# ── Dim-reduction before clustering ──────────────────────────────────────────
REDUCE_DIMS       = 10    # PCA dims fed into HDBSCAN (speeds up + denoises)


# ── 1. Load Embeddings ────────────────────────────────────────────────────────
def load_embeddings(path: str):
    print(f"[1/4] Loading embeddings from '{path}' ... - clustering.py:45")
    df = pd.read_csv(path)
    node_ids = df["node_id"].values
    feat_cols = [c for c in df.columns if c.startswith("dim_")]
    X = df[feat_cols].values
    print(f"{len(node_ids):,} nodes  ×  {X.shape[1]} dims - clustering.py:50")
    return node_ids, X


# ── 2. Preprocess: scale + PCA ────────────────────────────────────────────────
def reduce(X: np.ndarray, n_components: int) -> np.ndarray:
    print(f"[2/4] Scaling + PCA → {n_components} components ... - clustering.py:56")
    X_scaled = StandardScaler().fit_transform(X)
    n = min(n_components, X.shape[1], X.shape[0] - 1)
    pca = PCA(n_components=n, random_state=42)
    X_reduced = pca.fit_transform(X_scaled)
    var = pca.explained_variance_ratio_.sum() * 100
    print(f"Variance retained: {var:.1f}% - clustering.py:62")
    return X_reduced


# ── 3. HDBSCAN Clustering ─────────────────────────────────────────────────────
def run_hdbscan(X_reduced: np.ndarray):
    print(f"[3/4] Running HDBSCAN - clustering.py:68"
          f"(min_cluster_size={MIN_CLUSTER_SIZE}, "
          f"min_samples={MIN_SAMPLES}) ...")

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=MIN_CLUSTER_SIZE,
        min_samples=MIN_SAMPLES,
        metric=METRIC,
        cluster_selection_method=CLUSTER_METHOD,
        prediction_data=True,
    )
    clusterer.fit(X_reduced)

    labels      = clusterer.labels_           # -1 = outlier/anomaly
    probs       = clusterer.probabilities_    # membership confidence
    outlier_scores = clusterer.outlier_scores_  # higher = more anomalous

    n_clusters  = len(set(labels)) - (1 if -1 in labels else 0)
    n_anomalies = int((labels == -1).sum())
    n_total     = len(labels)

    print(f"\n  ┌─────────────────────────────────────┐ - clustering.py:89")
    print(f"│  Clusters found        : {n_clusters:>6}      │ - clustering.py:90")
    print(f"│  Total nodes           : {n_total:>6}      │ - clustering.py:91")
    print(f"│  Anomalies BEFORE ref. : {n_anomalies:>6}      │ - clustering.py:92")
    print(f"│  Anomaly rate          : {n_anomalies/n_total*100:>5.1f} %    │ - clustering.py:93")
    print(f"└─────────────────────────────────────┘\n - clustering.py:94")

    return labels, probs, outlier_scores, n_clusters, n_anomalies


# ── 4. Save Outputs ───────────────────────────────────────────────────────────
def save_outputs(node_ids, X, labels, probs, outlier_scores):
    # Full label table
    df_all = pd.DataFrame({
        "node_id"       : node_ids,
        "cluster"       : labels,
        "membership_prob": probs,
        "outlier_score" : outlier_scores,
        "is_anomaly"    : (labels == -1).astype(int),
    })
    df_all.to_csv(ALL_LABELS_CSV, index=False)
    print(f"Cluster labels → {ALL_LABELS_CSV} - clustering.py:110")

    # Anomalies only
    df_anom = df_all[df_all["is_anomaly"] == 1].copy()
    df_anom = df_anom.sort_values("outlier_score", ascending=False)
    df_anom.to_csv(ANOMALIES_BEFORE_CSV, index=False)
    print(f"Anomalies (before) → {ANOMALIES_BEFORE_CSV}  ({len(df_anom):,} rows) - clustering.py:116")
    return df_all


# ── 5. Visualise ──────────────────────────────────────────────────────────────
def visualise(X_reduced: np.ndarray, labels: np.ndarray, n_clusters: int):
    print(f"[4/4] Generating cluster plot ... - clustering.py:122")

    # 2-D projection for plotting
    if X_reduced.shape[1] > 2:
        pca2 = PCA(n_components=2, random_state=42)
        coords = pca2.fit_transform(X_reduced)
    else:
        coords = X_reduced

    x, y     = coords[:, 0], coords[:, 1]
    is_anom  = labels == -1

    # ── colour palette for clusters ──────────────────────────────────────────
    palette  = plt.cm.tab20.colors
    n_colors = max(n_clusters, 1)

    fig, ax = plt.subplots(figsize=(10, 7), facecolor="#0f0f14")
    ax.set_facecolor("#0f0f14")

    # Normal cluster points
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        mask = labels == cid
        color = palette[cid % len(palette)]
        ax.scatter(
            x[mask], y[mask],
            c=[color], s=18, alpha=0.65,
            linewidths=0, label=f"Cluster {cid}",
        )

    # Anomaly points — bright red with glow effect
    if is_anom.any():
        # Glow layer
        ax.scatter(
            x[is_anom], y[is_anom],
            c="#ff2222", s=120, alpha=0.15,
            linewidths=0,
        )
        # Core dot
        ax.scatter(
            x[is_anom], y[is_anom],
            c="#ff4444", s=28, alpha=0.95,
            edgecolors="#ff0000", linewidths=0.4,
            zorder=5, label=f"Anomaly (n={is_anom.sum():,})",
        )

    # Legend
    handles, lbls = ax.get_legend_handles_labels()
    # Cap cluster legend entries to avoid clutter
    max_show = 12
    if len(handles) > max_show + 1:
        handles = handles[:max_show] + handles[-1:]
        lbls    = lbls[:max_show] + [f"… + {n_clusters - max_show} more clusters"]
    legend = ax.legend(
        handles, lbls,
        loc="upper right", fontsize=7,
        framealpha=0.25, facecolor="#1a1a2e",
        edgecolor="#444", labelcolor="#ddd",
        markerscale=1.4,
    )

    # Titles & labels
    ax.set_title(
        "HDBSCAN Clustering — Anomalies BEFORE Refinement",
        fontsize=14, fontweight="bold", color="#f0f0f0", pad=14,
    )
    ax.set_xlabel("PCA dim 1", fontsize=9, color="#888")
    ax.set_ylabel("PCA dim 2", fontsize=9, color="#888")
    ax.tick_params(colors="#555", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a3e")

    # Stats annotation box
    n_tot  = len(labels)
    n_anom = int(is_anom.sum())
    stats_txt = (
        f"Nodes      : {n_tot:,}\n"
        f"Clusters   : {n_clusters}\n"
        f"Anomalies  : {n_anom:,}  ({n_anom/n_tot*100:.1f}%)"
    )
    ax.text(
        0.02, 0.97, stats_txt,
        transform=ax.transAxes,
        fontsize=8, color="#cccccc",
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#1a1a2e",
                  edgecolor="#333", alpha=0.8),
        fontfamily="monospace",
    )

    plt.tight_layout()
    plt.savefig(CLUSTER_PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Cluster plot → {CLUSTER_PLOT_PATH} - clustering.py:216")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("= - clustering.py:221" * 55)
    print("STEP 4  HDBSCAN Clustering (Before Refinement) - clustering.py:222")
    print("= - clustering.py:223" * 55)

    node_ids, X           = load_embeddings(EMBEDDINGS_CSV)
    X_reduced             = reduce(X, REDUCE_DIMS)
    labels, probs, o_scores, n_clusters, n_anomalies = run_hdbscan(X_reduced)
    df_all                = save_outputs(node_ids, X, labels, probs, o_scores)
    visualise(X_reduced, labels, n_clusters)

    print("\n✅  Clustering complete. - clustering.py:231")
    print(f"Cluster labels  : {ALL_LABELS_CSV} - clustering.py:232")
    print(f"Anomalies before: {ANOMALIES_BEFORE_CSV}  ({n_anomalies:,} nodes) - clustering.py:233")
    print(f"Cluster plot    : {CLUSTER_PLOT_PATH} - clustering.py:234")
    print("= - clustering.py:235" * 55)
    print(f"\n>>> ANOMALIES BEFORE REFINEMENT : {n_anomalies:,} nodes <<<\n - clustering.py:236")