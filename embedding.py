"""
embedding.py
------------
Step 3: Node2Vec Graph Embedding
- Loads graph.gpickle
- Trains Node2Vec to generate per-node embeddings
- Saves embeddings.csv
- Visualizes with PCA and t-SNE
"""



import os
import pickle
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from node2vec import Node2Vec
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import warnings

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GRAPH_PATH = os.path.join(BASE_DIR, "outputs", "graph.gpickle")
OUTPUT_CSV      = "embeddings.csv"
PLOT_PCA_PATH   = "plot_embeddings_pca.png"
PLOT_TSNE_PATH  = "plot_embeddings_tsne.png"
OUTPUT_DIR      = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Node2Vec Hyperparameters ──────────────────────────────────────────────────
DIMENSIONS   = 64    # Embedding size
WALK_LENGTH  = 30    # Steps per random walk
NUM_WALKS    = 200   # Walks per node
WORKERS      = 4     # Parallel workers
WINDOW       = 10    # Skip-gram context window
P            = 1     # Return parameter  (BFS-like if p<q)
Q            = 1     # In-out parameter  (DFS-like if q>p)
EPOCHS       = 5     # Training epochs


# ── 1. Load Graph ─────────────────────────────────────────────────────────────
def load_graph(path: str) -> nx.Graph:
    print(f"[1/4] Loading graph from '{path}' ... - embedding.py:51")
    with open(path, "rb") as f:
        G = pickle.load(f)
    print(f"Nodes: {G.number_of_nodes():,}  |  Edges: {G.number_of_edges():,} - embedding.py:54")
    return G


# ── 2. Train Node2Vec ─────────────────────────────────────────────────────────
def train_node2vec(G: nx.Graph):
    print(f"[2/4] Running Node2Vec  (dim={DIMENSIONS}, walks={NUM_WALKS}, - embedding.py:60"
          f"length={WALK_LENGTH}, p={P}, q={Q}) ...")

    # Node2Vec requires an undirected graph; convert if directed
    if G.is_directed():
        G = G.to_undirected()

    node2vec = Node2Vec(
        G,
        dimensions=DIMENSIONS,
        walk_length=WALK_LENGTH,
        num_walks=NUM_WALKS,
        workers=WORKERS,
        p=P,
        q=Q,
        quiet=False,
    )

    model = node2vec.fit(
        window=WINDOW,
        min_count=1,
        batch_words=4,
        epochs=EPOCHS,
    )

    # Build embedding matrix aligned to sorted node list
    nodes = sorted(G.nodes())
    vectors = np.array([model.wv[str(n)] for n in nodes])
    print(f"Embedding matrix: {vectors.shape} - embedding.py:88")
    return nodes, vectors


# ── 3. Save Embeddings ────────────────────────────────────────────────────────
def save_embeddings(nodes, vectors, path: str):
    print(f"[3/4] Saving embeddings to '{path}' ... - embedding.py:94")
    cols = [f"dim_{i}" for i in range(vectors.shape[1])]
    df = pd.DataFrame(vectors, columns=cols)
    df.insert(0, "node_id", nodes)
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} rows × {vectors.shape[1]} dims - embedding.py:99")
    return df


# ── 4. Visualise ──────────────────────────────────────────────────────────────
def _scatter(ax, coords, title, xlabel, ylabel):
    """Generic 2-D scatter with density-based coloring."""
    x, y = coords[:, 0], coords[:, 1]
    # Color by local density (euclidean norm as proxy)
    density = np.sqrt(x**2 + y**2)
    sc = ax.scatter(x, y, c=density, cmap="plasma", s=8, alpha=0.7, linewidths=0)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=7)
    plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, label="L2 norm")


def visualise_embeddings(vectors: np.ndarray):
    print("[4/4] Generating PCA and tSNE plots ... - embedding.py:118")

    scaler = StandardScaler()
    X = scaler.fit_transform(vectors)

    # ── PCA ──────────────────────────────────────────────────────────────────
    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(X)
    var_explained = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(7, 6), facecolor="#0d0d0d")
    ax.set_facecolor("#0d0d0d")
    _scatter(
        ax, pca_coords,
        title="Node2Vec Embeddings — PCA",
        xlabel=f"PC1 ({var_explained[0]:.1f}% var)",
        ylabel=f"PC2 ({var_explained[1]:.1f}% var)",
    )
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.tick_params(colors="#aaa")
    ax.xaxis.label.set_color("#aaa")
    ax.yaxis.label.set_color("#aaa")
    ax.title.set_color("#eee")
    plt.tight_layout()
    pca_out = os.path.join(OUTPUT_DIR, PLOT_PCA_PATH)
    plt.savefig(pca_out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"PCA plot  → {pca_out} - embedding.py:146")

    # ── t-SNE ─────────────────────────────────────────────────────────────────
    # Use PCA pre-reduction to 30 dims before t-SNE for speed on large graphs
    n_pre = min(30, X.shape[1], X.shape[0] - 1)
    X_pre = PCA(n_components=n_pre, random_state=42).fit_transform(X)

    perp = min(30, max(5, len(vectors) // 10))
    tsne = TSNE(
        n_components=2,
        perplexity=perp,
        learning_rate="auto",
        init="pca",
        max_iter=1000,
        random_state=42,
        n_jobs=-1,
    )
    tsne_coords = tsne.fit_transform(X_pre)

    fig, ax = plt.subplots(figsize=(7, 6), facecolor="#0d0d0d")
    ax.set_facecolor("#0d0d0d")
    _scatter(
        ax, tsne_coords,
        title=f"Node2Vec Embeddings — t-SNE  (perplexity={perp})",
        xlabel="t-SNE dim 1",
        ylabel="t-SNE dim 2",
    )
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.tick_params(colors="#aaa")
    ax.xaxis.label.set_color("#aaa")
    ax.yaxis.label.set_color("#aaa")
    ax.title.set_color("#eee")
    plt.tight_layout()
    tsne_out = os.path.join(OUTPUT_DIR, PLOT_TSNE_PATH)
    plt.savefig(tsne_out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"tSNE plot → {tsne_out} - embedding.py:183")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("= - embedding.py:188" * 55)
    print("STEP 3  Node2Vec Embedding - embedding.py:189")
    print("= - embedding.py:190" * 55)

    G = load_graph(GRAPH_PATH)
    nodes, vectors = train_node2vec(G)

    csv_out = os.path.join(OUTPUT_DIR, OUTPUT_CSV)
    df = save_embeddings(nodes, vectors, csv_out)

    visualise_embeddings(vectors)

    print("\n✅  Embedding complete. - embedding.py:200")
    print(f"CSV   : {csv_out} - embedding.py:201")
    print(f"PCA   : {os.path.join(OUTPUT_DIR, PLOT_PCA_PATH)} - embedding.py:202")
    print(f"tSNE : {os.path.join(OUTPUT_DIR, PLOT_TSNE_PATH)} - embedding.py:203")
    print("= - embedding.py:204" * 55)