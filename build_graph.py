"""
build_graph.py
==============
CERT Insider Threat — Graph Construction Module
Builds a heterogeneous user-entity interaction graph using NetworkX.

Node types : user | file | device | email_domain | pc
Edge types : logon | file_access | device_use | email_sent
Outputs    : outputs/graph.gpickle
Plots      : outputs/plots/graph_*.png
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = "data"
OUTPUT_DIR = "outputs"
PLOTS_DIR  = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Visual style per node type
NODE_STYLE = {
    "user":         {"color": "#4C72B0", "size": 320, "marker": "o"},
    "device":       {"color": "#DD8452", "size": 200, "marker": "s"},
    "file":         {"color": "#55A868", "size": 160, "marker": "D"},
    "email_domain": {"color": "#C44E52", "size": 180, "marker": "^"},
    "pc":           {"color": "#8172B3", "size": 160, "marker": "P"},
}

EDGE_COLORS = {
    "logon":        "#4C72B0",
    "file_access":  "#55A868",
    "device_use":   "#DD8452",
    "email_sent":   "#C44E52",
}


# ── 1. Loaders ────────────────────────────────────────────────────────────────

def _load(filename, cols):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        print(f"[WARN] {filename} not found  skipping. - build_graph.py:54")
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path, low_memory=False)
    df["date"] = pd.to_datetime(df.get("date", pd.NaT), errors="coerce")
    return df


def load_all():
    return {
        "logon":  _load("logon.csv",  ["user", "date", "pc", "activity"]),
        "file":   _load("file.csv",   ["user", "date", "filename"]),
        "device": _load("device.csv", ["user", "date", "pc"]),
        "email":  _load("email.csv",  ["user", "date", "to"]),
    }


# ── 2. Graph builder ──────────────────────────────────────────────────────────

def build_graph(logs: dict[str, pd.DataFrame]) -> nx.Graph:
    """
    Construct a weighted heterogeneous graph.

    Nodes carry:  type, label
    Edges carry:  type, weight (interaction count), last_seen (most recent date)
    """
    G = nx.Graph()
    edge_weights: dict[tuple, dict] = defaultdict(lambda: {"weight": 0, "last_seen": None, "type": ""})

    def add_node(nid: str, ntype: str):
        if nid not in G:
            G.add_node(nid, type=ntype, label=nid)

    def add_edge(u: str, v: str, etype: str, date=None):
        key = (u, v) if u <= v else (v, u)
        edge_weights[key]["weight"] += 1
        edge_weights[key]["type"] = etype
        if date is not None and not pd.isna(date):
            prev = edge_weights[key]["last_seen"]
            if prev is None or date > prev:
                edge_weights[key]["last_seen"] = date

    # ── Logon edges: user ↔ pc ───────────────────────────────────────────────
    logon = logs["logon"]
    if not logon.empty and "pc" in logon.columns:
        for _, row in logon.dropna(subset=["user"]).iterrows():
            uid = f"user:{row['user']}"
            add_node(uid, "user")
            if pd.notna(row.get("pc")):
                pcid = f"pc:{row['pc']}"
                add_node(pcid, "pc")
                add_edge(uid, pcid, "logon", row.get("date"))

    # ── File edges: user ↔ file ──────────────────────────────────────────────
    file_df = logs["file"]
    if not file_df.empty and "file_name" in file_df.columns:
        print("[INFO] Reducing file nodes (top 1000 by frequency)... - build_graph.py:109")

        file_counts = file_df["file_name"].value_counts()

        # Keep top 1000 most frequent files
        top_files = set(file_counts.head(1000).index)

        original_count = len(file_df)
        file_df = file_df[file_df["file_name"].isin(top_files)]
        reduced_count = len(file_df)

        print(f"[OK] File rows reduced: {original_count} → {reduced_count} - build_graph.py:120")

    # ── Device edges: user ↔ device ──────────────────────────────────────────
    device_df = logs["device"]
    if not device_df.empty and "pc" in device_df.columns:
        for _, row in device_df.dropna(subset=["user"]).iterrows():
            uid = f"user:{row['user']}"
            add_node(uid, "user")
            did = f"device:{row['pc']}"
            add_node(did, "device")
            add_edge(uid, did, "device_use", row.get("date"))

    # ── Email edges: user ↔ email_domain ─────────────────────────────────────
    email_df = logs["email"]
    if not email_df.empty and "to" in email_df.columns:
        email_df = email_df.copy()
        email_df["domain"] = (
            email_df["to"].astype(str).str.extract(r"@([\w.\-]+)")[0]
        )
        for _, row in email_df.dropna(subset=["user", "domain"]).iterrows():
            uid = f"user:{row['user']}"
            add_node(uid, "user")
            eid = f"email_domain:{row['domain']}"
            add_node(eid, "email_domain")
            add_edge(uid, eid, "email_sent", row.get("date"))

    # ── Commit edges with weights ─────────────────────────────────────────────
    for (u, v), attrs in edge_weights.items():
        if G.has_node(u) and G.has_node(v):
            G.add_edge(u, v, **attrs)

    # ── Summary ──────────────────────────────────────────────────────────────
    type_counts = defaultdict(int)
    for _, d in G.nodes(data=True):
        type_counts[d.get("type", "?")] += 1

    print(f"[OK] Graph: {G.number_of_nodes()} nodes | {G.number_of_edges()} edges - build_graph.py:156")
    for t, c in sorted(type_counts.items()):
        print(f"└─ {t:15s}: {c} - build_graph.py:158")

    return G


# ── 3. Save / Load ────────────────────────────────────────────────────────────

def save_graph(G: nx.Graph, path: str = None):
    path = path or os.path.join(OUTPUT_DIR, "graph.gpickle")
    with open(path, "wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[SAVED] graph.gpickle → {path} - build_graph.py:169")


def load_graph(path: str = None) -> nx.Graph:
    path = path or os.path.join(OUTPUT_DIR, "graph.gpickle")
    with open(path, "rb") as f:
        return pickle.load(f)


# ── 4. Visualizations ─────────────────────────────────────────────────────────

def _extract_subgraph(G: nx.Graph, max_users: int = 30) -> nx.Graph:
    """
    Return a readable subgraph: top-N users by degree + their 1-hop neighbors.
    """
    user_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "user"]
    if len(user_nodes) > max_users:
        by_degree = sorted(user_nodes, key=lambda n: G.degree(n), reverse=True)
        top_users = set(by_degree[:max_users])
    else:
        top_users = set(user_nodes)

    neighbors = set()
    for u in top_users:
        neighbors.update(G.neighbors(u))

    sub_nodes = top_users | neighbors
    return G.subgraph(sub_nodes).copy()


def plot_sample_graph(G: nx.Graph, max_users: int = 30):
    """Draw a sample subgraph colored by node type."""
    sub = _extract_subgraph(G, max_users)

    # layout: spring with higher k for spacing
    pos = nx.spring_layout(sub, k=2.2, seed=42, iterations=60)

    node_types = nx.get_node_attributes(sub, "type")
    colors, sizes = [], []
    for n in sub.nodes():
        ntype = node_types.get(n, "user")
        style = NODE_STYLE.get(ntype, NODE_STYLE["user"])
        colors.append(style["color"])
        sizes.append(style["size"])

    edge_colors_list = []
    edge_widths = []
    for u, v, d in sub.edges(data=True):
        etype = d.get("type", "logon")
        edge_colors_list.append(EDGE_COLORS.get(etype, "#aaaaaa"))
        w = d.get("weight", 1)
        edge_widths.append(0.3 + min(w / 10, 3.0))

    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_facecolor("#0f0f1a")
    fig.patch.set_facecolor("#0f0f1a")

    nx.draw_networkx_edges(
        sub, pos, ax=ax,
        edge_color=edge_colors_list, width=edge_widths, alpha=0.45
    )
    nx.draw_networkx_nodes(
        sub, pos, ax=ax,
        node_color=colors, node_size=sizes, alpha=0.92, linewidths=0.3,
        edgecolors="white"
    )

    # label only user nodes
    user_labels = {n: n.split(":")[-1] for n, d in sub.nodes(data=True)
                   if d.get("type") == "user"}
    nx.draw_networkx_labels(
        sub, pos, labels=user_labels, ax=ax,
        font_size=6.5, font_color="white", font_weight="bold"
    )

    # legend
    legend_handles = [
        mpatches.Patch(color=s["color"], label=ntype.replace("_", " ").title())
        for ntype, s in NODE_STYLE.items()
    ] + [
        mpatches.Patch(color=c, label=f"{et.replace('_', ' ').title()} edge")
        for et, c in EDGE_COLORS.items()
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8,
              framealpha=0.25, labelcolor="white", facecolor="#1a1a2e")

    ax.set_title(
        f"User–Entity Interaction Graph  "
        f"(top-{max_users} users by degree + 1-hop neighbors)\n"
        f"{sub.number_of_nodes()} nodes · {sub.number_of_edges()} edges shown",
        color="white", fontsize=12, pad=14
    )
    ax.axis("off")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "graph_sample.png")
    plt.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"[PLOT] Saved → {path} - build_graph.py:266")


def plot_degree_distribution(G: nx.Graph):
    """Degree distribution split by node type."""
    type_degrees: dict[str, list] = defaultdict(list)
    for n, d in G.nodes(data=True):
        ntype = d.get("type", "unknown")
        type_degrees[ntype].append(G.degree(n))

    n_types = len(type_degrees)
    fig, axes = plt.subplots(1, n_types, figsize=(4 * n_types, 4), sharey=False)
    if n_types == 1:
        axes = [axes]

    for ax, (ntype, degrees) in zip(axes, type_degrees.items()):
        color = NODE_STYLE.get(ntype, {}).get("color", "#888888")
        ax.hist(degrees, bins=30, color=color, edgecolor="white", linewidth=0.4)
        ax.set_title(f"{ntype.replace('_',' ').title()}", fontsize=11)
        ax.set_xlabel("Degree")
        ax.set_ylabel("Count")
        ax.axvline(np.mean(degrees), color="black", linestyle="--",
                   linewidth=1, label=f"mean={np.mean(degrees):.1f}")
        ax.legend(fontsize=8)

    fig.suptitle("Degree Distribution by Node Type", fontsize=13, y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "graph_degree_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved → {path} - build_graph.py:296")


def plot_edge_weight_heatmap(G: nx.Graph, top_n: int = 25):
    """
    Adjacency heatmap: top-N users vs top-N users (shared-entity weight).
    Weight = number of entities two users share (co-access).
    """
    user_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "user"]
    by_degree = sorted(user_nodes, key=lambda n: G.degree(n), reverse=True)
    top_users = by_degree[:top_n]

    # co-neighbor matrix
    mat = np.zeros((len(top_users), len(top_users)))
    for i, u in enumerate(top_users):
        u_nbrs = set(G.neighbors(u))
        for j, v in enumerate(top_users):
            if i != j:
                v_nbrs = set(G.neighbors(v))
                mat[i, j] = len(u_nbrs & v_nbrs)

    labels = [n.split(":")[-1] for n in top_users]
    fig, ax = plt.subplots(figsize=(11, 9))
    import seaborn as sns
    sns.heatmap(
        mat, ax=ax,
        xticklabels=labels, yticklabels=labels,
        cmap="Blues", linewidths=0.2, linecolor="white",
        cbar_kws={"label": "Shared entities"}
    )
    ax.set_title(f"User Co-Access Heatmap (top-{top_n} users)", fontsize=13, pad=12)
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", rotation=0,  labelsize=7)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "graph_user_coaccess.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] Saved → {path} - build_graph.py:333")


def plot_graph_stats(G: nx.Graph):
    """Bar chart of node/edge type counts for a quick summary."""
    node_type_counts = defaultdict(int)
    for _, d in G.nodes(data=True):
        node_type_counts[d.get("type", "?")] += 1

    edge_type_counts = defaultdict(int)
    for _, _, d in G.edges(data=True):
        edge_type_counts[d.get("type", "?")] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    colors_n = [NODE_STYLE.get(t, {}).get("color", "#888") for t in node_type_counts]
    ax1.bar(node_type_counts.keys(), node_type_counts.values(), color=colors_n, edgecolor="white")
    ax1.set_title("Node counts by type", fontsize=12)
    ax1.set_ylabel("Count")
    ax1.tick_params(axis="x", rotation=20)

    colors_e = [EDGE_COLORS.get(t, "#888") for t in edge_type_counts]
    ax2.bar(edge_type_counts.keys(), edge_type_counts.values(), color=colors_e, edgecolor="white")
    ax2.set_title("Edge counts by type", fontsize=12)
    ax2.set_ylabel("Count")
    ax2.tick_params(axis="x", rotation=20)

    fig.suptitle("Graph Composition Summary", fontsize=13)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "graph_stats.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] Saved → {path} - build_graph.py:364")


# ── 5. Synthetic data (for testing) ───────────────────────────────────────────

def generate_synthetic_logs(n_users=150, seed=42):
    rng = np.random.default_rng(seed)
    users = [f"USER{i:04d}" for i in range(1, n_users + 1)]
    base  = pd.Timestamp("2010-01-01")

    def rdates(n):
        return [base + pd.Timedelta(seconds=int(s))
                for s in rng.integers(0, 365*24*3600, n)]

    n_log = n_users * 25
    logon = pd.DataFrame({
        "user": rng.choice(users, n_log),
        "date": rdates(n_log),
        "pc":   rng.choice([f"PC{i:03d}" for i in range(1, 40)], n_log),
        "activity": rng.choice(["Logon", "Logoff"], n_log),
    })
    n_file = n_users * 15
    file_df = pd.DataFrame({
        "user": rng.choice(users, n_file),
        "date": rdates(n_file),
        "filename": rng.choice([f"/docs/report_{i}.pdf" for i in range(60)], n_file),
    })
    n_dev = n_users * 6
    device_df = pd.DataFrame({
        "user": rng.choice(users, n_dev),
        "date": rdates(n_dev),
        "pc":   rng.choice([f"PC{i:03d}" for i in range(1, 40)], n_dev),
    })
    n_email = n_users * 12
    domains = ["dtaa.com"]*7 + ["gmail.com", "yahoo.com", "protonmail.com"]
    email_df = pd.DataFrame({
        "user": rng.choice(users, n_email),
        "date": rdates(n_email),
        "to":   [f"x@{rng.choice(domains)}" for _ in range(n_email)],
    })
    return {"logon": logon, "file": file_df, "device": device_df, "email": email_df}


# ── 6. Main ───────────────────────────────────────────────────────────────────

def run(use_synthetic: bool = False) -> nx.Graph:
    print("\n===   Graph Construction ===\n - build_graph.py:410")

    if use_synthetic:
        print("[MODE] Synthetic logs - build_graph.py:413")
        logs = generate_synthetic_logs()
    else:
        print("[MODE] Real CERT CSV files from ./data/ - build_graph.py:416")
        logs = load_all()

    print("\n[STEP 1] Building graph... - build_graph.py:419")
    G = build_graph(logs)

    print("\n[STEP 2] Saving graph... - build_graph.py:422")
    save_graph(G)

    print("\n[STEP 3] Generating visualizations... - build_graph.py:425")
    plot_graph_stats(G)
    plot_sample_graph(G, max_users=30)
    plot_degree_distribution(G)
    plot_edge_weight_heatmap(G, top_n=25)

    print("\n=== Graph construction complete === - build_graph.py:431")
    print(f"Graph  → {OUTPUT_DIR}/graph.gpickle - build_graph.py:432")
    print(f"Plots  → {PLOTS_DIR}/graph_*.png\n - build_graph.py:433")
    return G


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CERT Insider Threat — Graph Construction")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic data instead of real CERT CSVs")
    args = parser.parse_args()
    run(use_synthetic=args.synthetic)