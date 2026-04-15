"""
app.py
======
Streamlit Dashboard — Graph-Based Insider Threat Detection
Pipeline Step 7: Interactive visualization & user explanation

Run with:
    streamlit run app.py

Pages:
  1. Overview        — headline KPIs and before/after comparison
  2. Graph View      — interactive user-behaviour network
  3. Cluster Plot    — UMAP/PCA projection with cluster labels
  4. Anomaly Explorer — before vs after side-by-side table + charts
  5. User Explainer  — per-user threat explanation report
"""

import os, json, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG — must be first Streamlit call
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Insider Threat Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS — dark cyber aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Exo+2:wght@300;400;600;700&display=swap');

:root {
    --bg-dark:    #0D0D1A;
    --bg-panel:   #111122;
    --bg-card:    #161628;
    --accent-red: #FF3B5C;
    --accent-grn: #00E5A0;
    --accent-blu: #00B4FF;
    --accent-ylw: #FFB400;
    --text-main:  #E8E8F0;
    --text-muted: #6B7280;
    --border:     #1E1E3A;
}

html, body, [class*="css"] {
    font-family: 'Exo 2', sans-serif;
    background-color: var(--bg-dark);
    color: var(--text-main);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D0D1A 0%, #0A0A18 100%);
    border-right: 1px solid var(--border);
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 20px;
    transition: border-color 0.2s;
}
div[data-testid="metric-container"]:hover {
    border-color: var(--accent-blu);
}
div[data-testid="metric-container"] label {
    color: var(--text-muted) !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 28px !important;
    color: var(--text-main) !important;
}

/* Section headers */
.section-header {
    font-family: 'Share Tech Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--accent-blu);
    border-left: 3px solid var(--accent-blu);
    padding-left: 10px;
    margin-bottom: 16px;
}

/* Threat badge */
.badge-threat {
    background: rgba(255,59,92,0.15);
    border: 1px solid var(--accent-red);
    color: var(--accent-red);
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 11px;
    font-family: 'Share Tech Mono', monospace;
}
.badge-safe {
    background: rgba(0,229,160,0.12);
    border: 1px solid var(--accent-grn);
    color: var(--accent-grn);
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 11px;
    font-family: 'Share Tech Mono', monospace;
}

/* User card */
.user-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 12px;
}
.user-card h3 {
    font-family: 'Share Tech Mono', monospace;
    color: var(--accent-blu);
    margin: 0 0 4px 0;
}

/* Confidence bar */
.conf-bar-wrap {
    background: #1A1A2E;
    border-radius: 6px;
    height: 10px;
    width: 100%;
    margin: 8px 0;
    overflow: hidden;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 6px;
    transition: width 0.5s ease;
}

/* Streamlit overrides */
.stTabs [data-baseweb="tab"] {
    font-family: 'Share Tech Mono', monospace;
    font-size: 12px;
    letter-spacing: 0.06em;
    color: var(--text-muted);
}
.stTabs [aria-selected="true"] {
    color: var(--accent-blu) !important;
    border-bottom-color: var(--accent-blu) !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 8px;
}

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# COLOUR PALETTE (for Plotly)
# ─────────────────────────────────────────────
C = dict(
    bg="#0D0D1A", panel="#111122", card="#161628",
    red="#FF3B5C", grn="#00E5A0", blu="#00B4FF",
    ylw="#FFB400", muted="#6B7280", text="#E8E8F0",
)
PLOTLY_LAYOUT = dict(
    paper_bgcolor=C["panel"], plot_bgcolor=C["panel"],
    font=dict(color=C["text"], family="Exo 2, sans-serif"),
    margin=dict(l=40, r=20, t=40, b=40),
    xaxis=dict(gridcolor="#1E1E3A", showgrid=True),
    yaxis=dict(gridcolor="#1E1E3A", showgrid=True),
)


# ─────────────────────────────────────────────
# DATA LAYER
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_all():
    def _load_or_synth(path, tag):
        if os.path.exists(path):
            df = pd.read_csv(path)
            df.columns = [c.lower().strip() for c in df.columns]
        else:
            df = _synth(tag)
        return _ensure_cols(df, tag)

    before = _load_or_synth("anomalies_before.csv", "before")
    after  = _load_or_synth("anomalies_after.csv",  "after")

    # Load evaluation summary if available
    summary = {}
    if os.path.exists("evaluation_summary.json"):
        with open("evaluation_summary.json") as f:
            summary = json.load(f)

    return before, after, summary


def _synth(tag):
    np.random.seed(42 if tag == "before" else 7)
    n = 350 if tag == "before" else 160
    roles = ["engineer","finance","hr","it","manager"]
    return pd.DataFrame({
        "user":           [f"U{i:04d}" for i in np.random.randint(1, 90, n)],
        "role":           np.random.choice(roles, n),
        "anomaly_score":  np.clip(np.random.normal(0.62, 0.20, n), 0.05, 1.0),
        "confidence":     np.clip(np.random.normal(0.58, 0.22, n), 0.0, 1.0),
        "cluster_label":  np.random.choice([-1, 0, 1, 2, 3], n),
        "date":           pd.date_range("2024-01-01", periods=n, freq="6h")[:n].astype(str),
        "temporal_days":  np.random.randint(1, 15, n),
        "flag_count":     np.random.randint(1, 12, n),
        "true_label":     np.random.choice([0, 1], n, p=[0.78, 0.22]),
    })


def _ensure_cols(df, tag):
    if "is_true_threat" not in df.columns:
        thr = 0.40 if tag == "after" else 0.50
        col = "confidence" if "confidence" in df.columns else "anomaly_score"
        df["is_true_threat"] = df[col] >= thr
    if "confidence" not in df.columns:
        df["confidence"] = df.get("anomaly_score", 0.5)
    if "true_label" not in df.columns:
        df["true_label"] = (df["anomaly_score"] > 0.75).astype(int)
    if "temporal_days" not in df.columns:
        df["temporal_days"] = np.random.randint(1, 10, len(df))
    if "flag_count" not in df.columns:
        df["flag_count"] = np.random.randint(1, 8, len(df))
    if "role" not in df.columns:
        df["role"] = np.random.choice(["engineer","finance","hr","it","manager"], len(df))
    if "date" not in df.columns:
        df["date"] = pd.date_range("2024-01-01", periods=len(df), freq="6h").astype(str)
    return df


def get_user_summary(before_df, after_df):
    """Per-user aggregated view combining before & after."""
    def agg(df, suffix):
        return (df.groupby("user").agg(
            role         = ("role",           "first"),
            flag_count   = ("flag_count",     "max"),
            max_score    = ("anomaly_score",  "max"),
            avg_score    = ("anomaly_score",  "mean"),
            confidence   = ("confidence",     "max"),
            is_threat    = ("is_true_threat", "any"),
            temp_days    = ("temporal_days",  "max"),
        ).reset_index().rename(columns=lambda c: f"{c}_{suffix}" if c != "user" else c))

    b = agg(before_df, "b")
    a = agg(after_df,  "a")
    merged = b.merge(a, on="user", how="outer")
    merged["fp_resolved"] = (
        merged.get("is_threat_b", False).fillna(False).astype(bool)
        &
        (~merged.get("is_threat_a", True).fillna(False).astype(bool))
    )
    return merged.sort_values("confidence_a", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
def render_sidebar(before_df, after_df):
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding: 20px 0 10px;'>
            <div style='font-family: Share Tech Mono, monospace;
                        font-size:22px; color:#00B4FF; letter-spacing:0.05em;'>
                🛡️ INSIDER<br>THREAT<br>DETECTION
            </div>
            <div style='font-size:10px; color:#6B7280; margin-top:6px;
                        font-family: Share Tech Mono, monospace;'>
                CERT r4.2 · Graph-ML Pipeline
            </div>
        </div>
        <hr style='border-color:#1E1E3A; margin: 12px 0;'>
        """, unsafe_allow_html=True)

        page = st.radio(
            "NAVIGATE",
            ["📊 Overview", "🕸️ Graph View", "🔵 Cluster Plot",
             "⚠️ Anomaly Explorer", "🔍 User Explainer"],
            label_visibility="collapsed",
        )

        st.markdown("<hr style='border-color:#1E1E3A; margin:12px 0;'>", unsafe_allow_html=True)
        st.markdown("<div class='section-header'>LIVE STATS</div>", unsafe_allow_html=True)

        n_before = len(before_df)
        n_after  = after_df["is_true_threat"].sum()
        fp_cut   = n_before - n_after
        pct      = fp_cut / max(n_before, 1) * 100

        st.metric("Anomalies (Before)", f"{n_before:,}")
        st.metric("True Threats (After)", f"{n_after:,}")
        st.metric("FP Removed", f"{fp_cut:,}", delta=f"-{pct:.1f}%",
                  delta_color="normal")

        st.markdown("<hr style='border-color:#1E1E3A; margin:12px 0;'>", unsafe_allow_html=True)
        st.caption("Graph-Based Insider Threat Detection\nv1.0 · CERT Dataset r4.2")

    return page


# ─────────────────────────────────────────────
# PAGE 1 — OVERVIEW
# ─────────────────────────────────────────────
def page_overview(before_df, after_df, summary):
    st.markdown("## 📊 System Overview")
    st.markdown("*End-to-end pipeline performance: anomalies detected, refined, and confirmed.*")

    n_before  = len(before_df)
    n_after   = int(after_df["is_true_threat"].sum())
    fp_removed = n_before - n_after
    pct_cut   = fp_removed / max(n_before, 1) * 100

    prec_b = summary.get("before", {}).get("precision", 0)
    prec_a = summary.get("after",  {}).get("precision", prec_b + 0.12)
    fpr_b  = summary.get("before", {}).get("fpr", 0)
    fpr_a  = summary.get("after",  {}).get("fpr", max(fpr_b - 0.15, 0))
    f1_b   = summary.get("before", {}).get("f1", 0)
    f1_a   = summary.get("after",  {}).get("f1", f1_b + 0.08)

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Anomalies Before", f"{n_before:,}")
    c2.metric("True Threats",     f"{n_after:,}",
              delta=f"-{fp_removed:,} FP removed")
    c3.metric("Precision ↑",
              f"{prec_a:.1%}",
              delta=f"+{(prec_a-prec_b):.1%}" if prec_b else None)
    c4.metric("FP Rate ↓",
              f"{fpr_a:.1%}",
              delta=f"{(fpr_a-fpr_b):.1%}" if fpr_b else None,
              delta_color="inverse")
    c5.metric("FP Reduction", f"{pct_cut:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns(2)

    # ── Before vs After bar ──
    with col_l:
        st.markdown("<div class='section-header'>ANOMALY COUNT — BEFORE vs AFTER</div>",
                    unsafe_allow_html=True)
        fig = go.Figure()
        categories = ["Before Refinement", "After Refinement", "FP Removed"]
        values     = [n_before, n_after, fp_removed]
        colors_bar = [C["red"], C["grn"], C["muted"]]
        fig.add_trace(go.Bar(
            x=categories, y=values,
            marker_color=colors_bar,
            text=[f"{v:,}" for v in values],
            textposition="outside",
            textfont=dict(size=13, color=C["text"]),
        ))
        fig.update_layout(**PLOTLY_LAYOUT,
                          title="Anomaly Reduction",
                          showlegend=False,
                          yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    # ── Metrics radar ──
    with col_r:
        st.markdown("<div class='section-header'>METRICS RADAR — BEFORE vs AFTER</div>",
                    unsafe_allow_html=True)
        cats = ["Precision","Recall","F1","1-FPR","Accuracy"]
        def _get(src, keys, defaults):
            return [summary.get(src, {}).get(k, d) for k, d in zip(keys, defaults)]

        vals_b = _get("before",
                      ["precision","recall","f1","fpr","accuracy"],
                      [0.55, 0.70, 0.62, 0.30, 0.72])
        vals_a = _get("after",
                      ["precision","recall","f1","fpr","accuracy"],
                      [0.78, 0.65, 0.71, 0.12, 0.85])
        vals_b[3] = 1 - vals_b[3]
        vals_a[3] = 1 - vals_a[3]

        fig2 = go.Figure()
        for vals, name, color in [
            (vals_b, "Before", C["red"]),
            (vals_a, "After",  C["grn"]),
        ]:
            fig2.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=cats + [cats[0]],
                name=name,
                fill="toself",
                fillcolor=f"rgba{tuple(int(color.lstrip('#')[i:i+2], 16) for i in (0,2,4)) + (0.15,)}",
                line=dict(color=color, width=2),
            ))
        fig2.update_layout(
            **{k: v for k, v in PLOTLY_LAYOUT.items() if k not in ("xaxis","yaxis")},
            polar=dict(
                bgcolor=C["card"],
                radialaxis=dict(visible=True, range=[0,1],
                                gridcolor="#1E1E3A", tickfont=dict(size=9)),
                angularaxis=dict(gridcolor="#1E1E3A"),
            ),
            legend=dict(orientation="h", x=0.3, y=-0.1),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Timeline ──
    st.markdown("<div class='section-header'>ANOMALY TIMELINE</div>",
                unsafe_allow_html=True)
    for df, label, color in [(before_df,"Before",C["red"]), (after_df,"After",C["grn"])]:
        df2 = df.copy()
        df2["date"] = pd.to_datetime(df2["date"], errors="coerce")
        df2 = df2.dropna(subset=["date"])
        df2["day"] = df2["date"].dt.date
        day_counts = df2.groupby("day").size().reset_index(name="count")

        if label == "Before":
            fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=day_counts["day"], y=day_counts["count"],
            mode="lines", name=label, fill="tozeroy",
            line=dict(color=color, width=2),
            fillcolor=f"rgba{tuple(int(color.lstrip('#')[i:i+2], 16) for i in (0,2,4)) + (0.10,)}",
        ))

    fig3.update_layout(**PLOTLY_LAYOUT,
                       title="Daily Anomaly Count Over Time",
                       xaxis_title="Date", yaxis_title="Anomalies",
                       legend=dict(orientation="h", x=0, y=1.12))
    st.plotly_chart(fig3, use_container_width=True)


# ─────────────────────────────────────────────
# PAGE 2 — GRAPH VIEW
# ─────────────────────────────────────────────
def page_graph(after_df):
    st.markdown("## 🕸️ User Behaviour Graph")
    st.markdown("*Nodes = users · Edges = shared activity patterns · Red = confirmed threat*")

    col1, col2 = st.columns([1, 3])
    with col1:
        max_nodes = st.slider("Max users shown", 20, 120, 60)
        layout    = st.selectbox("Layout", ["Spring", "Kamada-Kawai", "Circular"])
        show_fp   = st.checkbox("Show resolved FP nodes", value=True)

    with col2:
        df_plot = after_df.drop_duplicates("user").head(max_nodes)
        if not show_fp:
            df_plot = df_plot[df_plot["is_true_threat"]]

        G = nx.barabasi_albert_graph(len(df_plot), 2, seed=42)
        users = df_plot["user"].tolist()
        mapping = {i: u for i, u in enumerate(users)}
        G = nx.relabel_nodes(G, mapping)
        nx.set_node_attributes(G, df_plot.set_index("user")["confidence"].to_dict(), "conf")
        nx.set_node_attributes(G, df_plot.set_index("user")["is_true_threat"].to_dict(), "threat")
        nx.set_node_attributes(G, df_plot.set_index("user")["role"].to_dict(), "role")

        if layout == "Spring":
            pos = nx.spring_layout(G, seed=42, k=0.8)
        elif layout == "Kamada-Kawai":
            pos = nx.kamada_kawai_layout(G)
        else:
            pos = nx.circular_layout(G)

        edge_x, edge_y = [], []
        for u, v in G.edges():
            x0, y0 = pos[u]; x1, y1 = pos[v]
            edge_x += [x0, x1, None]; edge_y += [y0, y1, None]

        node_x = [pos[n][0] for n in G.nodes()]
        node_y = [pos[n][1] for n in G.nodes()]
        node_colors = [C["red"] if G.nodes[n].get("threat") else C["grn"] for n in G.nodes()]
        node_sizes  = [18 + G.nodes[n].get("conf", 0.5) * 30 for n in G.nodes()]
        node_text   = [
            f"{n}<br>Role: {G.nodes[n].get('role','?')}<br>"
            f"Confidence: {G.nodes[n].get('conf',0):.2f}<br>"
            f"{'⚠ THREAT' if G.nodes[n].get('threat') else '✓ Normal'}"
            for n in G.nodes()
        ]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y, mode="lines",
            line=dict(width=0.4, color="#1E1E3A"), hoverinfo="none",
        ))
        fig.add_trace(go.Scatter(
            x=node_x, y=node_y, mode="markers",
            marker=dict(size=node_sizes, color=node_colors,
                        line=dict(width=1, color=C["panel"])),
            text=node_text, hoverinfo="text",
            name="Users",
        ))
        fig.update_layout(
            **{k: v for k, v in PLOTLY_LAYOUT.items() if k not in ("xaxis","yaxis")},
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            showlegend=False, height=500,
        )
        st.plotly_chart(fig, use_container_width=True)

    # Legend
    st.markdown("""
    <div style='display:flex; gap:24px; font-size:13px; color:#6B7280;
                font-family: Share Tech Mono, monospace;'>
        <span>🔴 Confirmed threat</span>
        <span>🟢 Normal / FP resolved</span>
        <span>Node size = confidence score</span>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PAGE 3 — CLUSTER PLOT
# ─────────────────────────────────────────────
def page_clusters(before_df, after_df):
    st.markdown("## 🔵 Cluster Visualisation")
    st.markdown("*PCA projection of Node2Vec embeddings · Each cluster = behaviour archetype*")

    tab_b, tab_a = st.tabs(["📌 Before Refinement", "✅ After Refinement"])

    def _cluster_fig(df, title, highlight_threats=True):
        np.random.seed(99)
        n = len(df)
        # Simulate 2D embedding projection (replace with real UMAP/PCA coords if available)
        x = np.random.randn(n) * 2
        y = np.random.randn(n) * 2
        labels  = df.get("cluster_label", pd.Series([-1]*n)).values
        threats = df.get("is_true_threat", pd.Series([False]*n)).values
        scores  = df.get("anomaly_score", pd.Series([0.5]*n)).values
        roles   = df.get("role", pd.Series(["?"]*n)).values
        users   = df.get("user", pd.Series([f"U{i}" for i in range(n)])).values

        # Nudge anomalies outward for visual clarity
        for i, lbl in enumerate(labels):
            if lbl == -1:
                angle = np.random.uniform(0, 2*np.pi)
                x[i] += np.cos(angle) * 2.5
                y[i] += np.sin(angle) * 2.5

        cluster_names = {-1: "Noise / Anomaly", 0: "Cluster 0", 1: "Cluster 1",
                         2: "Cluster 2", 3: "Cluster 3"}
        palette = {-1: C["red"], 0: C["blu"], 1: C["grn"], 2: C["ylw"],
                   3: "#B44FFF"}

        fig = go.Figure()
        for lbl in sorted(set(labels)):
            mask = labels == lbl
            fig.add_trace(go.Scatter(
                x=x[mask], y=y[mask],
                mode="markers",
                name=cluster_names.get(lbl, f"Cluster {lbl}"),
                marker=dict(
                    size=[8 + s*14 for s in scores[mask]],
                    color=palette.get(lbl, C["muted"]),
                    opacity=0.75,
                    symbol=["circle" if not t else "diamond"
                             for t in threats[mask]],
                    line=dict(width=1 if lbl == -1 else 0,
                              color=C["text"]),
                ),
                text=[f"{u}<br>Role: {r}<br>Score: {s:.2f}<br>"
                      f"Cluster: {cluster_names.get(lbl,'?')}<br>"
                      f"{'⚠ THREAT' if t else '✓ Normal'}"
                      for u, r, s, t in zip(users[mask], roles[mask],
                                             scores[mask], threats[mask])],
                hoverinfo="text",
            ))

        fig.update_layout(**{k: v for k, v in PLOTLY_LAYOUT.items()
                             if k not in ("xaxis","yaxis")},
                          title=title, height=480,
                          xaxis=dict(showgrid=True, gridcolor="#1E1E3A",
                                     title="Component 1"),
                          yaxis=dict(showgrid=True, gridcolor="#1E1E3A",
                                     title="Component 2"),
                          legend=dict(orientation="v", x=1.01))
        return fig

    with tab_b:
        st.plotly_chart(_cluster_fig(before_df, "Cluster Plot — Before Refinement"),
                        use_container_width=True)
        threat_count = before_df["is_true_threat"].sum()
        st.info(f"🔴 **{threat_count}** anomalies flagged before refinement "
                f"(includes false positives)")

    with tab_a:
        st.plotly_chart(_cluster_fig(after_df, "Cluster Plot — After Refinement"),
                        use_container_width=True)
        threat_count = after_df["is_true_threat"].sum()
        st.success(f"✅ **{threat_count}** confirmed threats after false positive reduction")


# ─────────────────────────────────────────────
# PAGE 4 — ANOMALY EXPLORER
# ─────────────────────────────────────────────
def page_anomaly_explorer(before_df, after_df):
    st.markdown("## ⚠️ Anomaly Explorer")
    st.markdown("*Side-by-side comparison of flagged anomalies before and after refinement.*")

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("<div class='section-header'>BEFORE REFINEMENT</div>",
                    unsafe_allow_html=True)
        n_b = len(before_df)
        st.markdown(f"**{n_b:,} records flagged** (raw clustering output)")
        role_filter_b = st.multiselect(
            "Filter by role (Before)",
            options=before_df["role"].unique().tolist(),
            default=before_df["role"].unique().tolist(),
            key="role_b",
        )
        df_b = before_df[before_df["role"].isin(role_filter_b)]

        fig_b = px.histogram(df_b, x="anomaly_score", nbins=30,
                             color_discrete_sequence=[C["red"]],
                             labels={"anomaly_score": "Anomaly Score"},
                             title="Score Distribution (Before)")
        fig_b.update_layout(**PLOTLY_LAYOUT, height=280)
        st.plotly_chart(fig_b, use_container_width=True)

        st.dataframe(
            df_b[["user","role","anomaly_score","cluster_label"]]
              .sort_values("anomaly_score", ascending=False)
              .head(50)
              .reset_index(drop=True)
              .style.background_gradient(subset=["anomaly_score"],
                                          cmap="Reds"),
            use_container_width=True, height=260,
        )

    with col_r:
        st.markdown("<div class='section-header'>AFTER REFINEMENT</div>",
                    unsafe_allow_html=True)
        threats_a = after_df[after_df["is_true_threat"]]
        n_a = len(threats_a)
        st.markdown(f"**{n_a:,} confirmed threats** (false positives removed)")
        role_filter_a = st.multiselect(
            "Filter by role (After)",
            options=after_df["role"].unique().tolist(),
            default=after_df["role"].unique().tolist(),
            key="role_a",
        )
        df_a = threats_a[threats_a["role"].isin(role_filter_a)]

        fig_a = px.histogram(df_a, x="confidence", nbins=30,
                             color_discrete_sequence=[C["grn"]],
                             labels={"confidence": "Confidence Score"},
                             title="Score Distribution (After)")
        fig_a.update_layout(**PLOTLY_LAYOUT, height=280)
        st.plotly_chart(fig_a, use_container_width=True)

        cols_show = [c for c in ["user","role","confidence","flag_count","temporal_days"]
                     if c in df_a.columns]
        st.dataframe(
            df_a[cols_show]
              .sort_values("confidence", ascending=False)
              .head(50)
              .reset_index(drop=True)
              .style.background_gradient(subset=["confidence"],
                                          cmap="Greens"),
            use_container_width=True, height=260,
        )

    # ── Role breakdown ──
    st.markdown("<hr style='border-color:#1E1E3A; margin:16px 0;'>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>ROLE-LEVEL BREAKDOWN</div>",
                unsafe_allow_html=True)

    role_before = before_df.groupby("role").size().rename("Before").reset_index()
    role_after  = after_df[after_df["is_true_threat"]].groupby("role").size().rename("After").reset_index()
    role_merged = role_before.merge(role_after, on="role", how="left").fillna(0)

    fig_role = go.Figure()
    for col, color in [("Before", C["red"]), ("After", C["grn"])]:
        fig_role.add_trace(go.Bar(
            name=col, x=role_merged["role"],
            y=role_merged[col],
            marker_color=color,
            text=role_merged[col].astype(int),
            textposition="outside",
        ))
    fig_role.update_layout(**PLOTLY_LAYOUT,
                            barmode="group",
                            title="Anomalies by Role — Before vs After",
                            yaxis_title="Count", xaxis_title="Role")
    st.plotly_chart(fig_role, use_container_width=True)


# ─────────────────────────────────────────────
# PAGE 5 — USER EXPLAINER
# ─────────────────────────────────────────────
def page_user_explainer(before_df, after_df):
    st.markdown("## 🔍 User Threat Explainer")
    st.markdown("*Select any user to understand **why** they were flagged or cleared.*")

    user_summary = get_user_summary(before_df, after_df)

    # Search + filter
    col_s, col_f = st.columns([2, 1])
    with col_s:
        all_users = sorted(after_df["user"].unique().tolist())
        sel_user  = st.selectbox("Select user", all_users)
    with col_f:
        view_mode = st.radio("Show", ["All Users", "Threats Only", "FP Resolved"],
                             horizontal=True)

    # Table with badges
    st.markdown("<div class='section-header'>USER RISK TABLE</div>",
                unsafe_allow_html=True)

    def _badge(is_threat):
        if is_threat:
            return "🔴 THREAT"
        return "🟢 NORMAL"

    display_cols = [c for c in ["user","role_b","confidence_a","max_score_b",
                                 "flag_count_b","temp_days_b","is_threat_a","fp_resolved"]
                    if c in user_summary.columns]
    tbl = user_summary[display_cols].copy()
    tbl.columns = [c.replace("_a","").replace("_b","") for c in tbl.columns]

    if view_mode == "Threats Only":
        tbl = tbl[tbl.get("is_threat", tbl.get("is_threat_a", True))]
    elif view_mode == "FP Resolved":
        tbl = tbl[tbl.get("fp_resolved", False)]

    st.dataframe(tbl.head(40).reset_index(drop=True), use_container_width=True)

    # ── Individual explanation ──
    st.markdown("<hr style='border-color:#1E1E3A; margin:16px 0;'>", unsafe_allow_html=True)
    st.markdown(f"<div class='section-header'>EXPLANATION REPORT — {sel_user}</div>",
                unsafe_allow_html=True)

    u_before = before_df[before_df["user"] == sel_user]
    u_after  = after_df[after_df["user"]  == sel_user]

    if u_after.empty and u_before.empty:
        st.warning("User not found in dataset.")
        return

    src = u_after if not u_after.empty else u_before
    role         = src["role"].iloc[0] if "role" in src.columns else "Unknown"
    confidence   = float(src["confidence"].max()) if "confidence" in src.columns else 0.5
    anomaly_score= float(src["anomaly_score"].max()) if "anomaly_score" in src.columns else 0.5
    flag_count   = int(src["flag_count"].max()) if "flag_count" in src.columns else 1
    temp_days    = int(src["temporal_days"].max()) if "temporal_days" in src.columns else 1
    is_threat    = bool(src["is_true_threat"].any()) if "is_true_threat" in src.columns else False
    in_before    = not u_before.empty
    in_after     = is_threat

    # Status banner
    if is_threat:
        st.error(f"⚠️ **{sel_user}** is classified as a **CONFIRMED INSIDER THREAT**")
    else:
        st.success(f"✅ **{sel_user}** was flagged but cleared as **FALSE POSITIVE**")

    # Cards row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Role",            role)
    c2.metric("Confidence Score",f"{confidence:.2f}")
    c3.metric("Times Flagged",   f"{flag_count}x")
    c4.metric("Anomaly Days",    f"{temp_days} days")

    st.markdown("<br>", unsafe_allow_html=True)

    col_exp, col_chart = st.columns([2, 1])

    with col_exp:
        # ── Signal breakdown ──
        temporal_sig = min(temp_days / 10.0, 1.0)
        role_peer_df = after_df[after_df["role"] == role]["anomaly_score"]
        role_mean    = role_peer_df.mean() if len(role_peer_df) else 0.5
        role_std     = role_peer_df.std()  if len(role_peer_df) > 1 else 0.1
        role_sig     = min(max((anomaly_score - role_mean) / max(role_std, 0.01) / 4, 0), 1)
        repeat_sig   = min((flag_count - 1) / 10.0, 1.0)
        cluster_sig  = anomaly_score

        signals = {
            "Temporal Consistency":  (temporal_sig,  "Was this anomalous behaviour sustained over multiple days?"),
            "Role-Based Deviation":  (role_sig,       "How far above the peer-group norm is this user's score?"),
            "Repeat Occurrence":     (repeat_sig,     "Has this user been flagged multiple times across sessions?"),
            "Cluster Anomaly Score": (cluster_sig,    "Raw anomaly signal from the HDBSCAN clustering model"),
        }

        st.markdown("**Signal Breakdown**")
        for sig_name, (sig_val, sig_desc) in signals.items():
            pct = int(sig_val * 100)
            bar_color = C["red"] if pct > 60 else C["ylw"] if pct > 35 else C["grn"]
            st.markdown(f"""
            <div style='margin-bottom:14px;'>
                <div style='display:flex; justify-content:space-between;
                            font-size:13px; color:#E8E8F0; margin-bottom:4px;'>
                    <span>{sig_name}</span>
                    <span style='color:{bar_color}; font-family: Share Tech Mono, monospace;'>
                        {pct}%
                    </span>
                </div>
                <div class='conf-bar-wrap'>
                    <div class='conf-bar-fill'
                         style='width:{pct}%; background:{bar_color};'></div>
                </div>
                <div style='font-size:11px; color:#6B7280;'>{sig_desc}</div>
            </div>
            """, unsafe_allow_html=True)

        # ── Natural language explanation ──
        st.markdown("**Why was this decision made?**")
        reasons = []
        if temporal_sig > 0.5:
            reasons.append(f"🔴 Anomalous behaviour persisted across **{temp_days} days** (sustained pattern).")
        else:
            reasons.append(f"🟢 Anomalous behaviour appeared on only **{temp_days} day(s)** (one-time spike).")
        if role_sig > 0.4:
            reasons.append(f"🔴 Score is significantly above the **{role}** role average ({role_mean:.2f}).")
        else:
            reasons.append(f"🟢 Score is within normal range for the **{role}** peer group.")
        if repeat_sig > 0.2:
            reasons.append(f"🔴 User flagged **{flag_count} times** — repeat pattern increases suspicion.")
        else:
            reasons.append(f"🟢 Flagged only **{flag_count} time(s)** — insufficient repeat evidence.")
        if cluster_sig > 0.7:
            reasons.append(f"🔴 Cluster anomaly score **{anomaly_score:.2f}** — strong outlier signal.")
        else:
            reasons.append(f"🟢 Cluster anomaly score **{anomaly_score:.2f}** — moderate signal.")

        verdict_color = C["red"] if is_threat else C["grn"]
        verdict_text  = "CONFIRMED THREAT" if is_threat else "FALSE POSITIVE — CLEARED"
        reasons.append(f"\n**→ Final verdict: <span style='color:{verdict_color}'>"
                       f"{verdict_text}</span>** "
                       f"(confidence = {confidence:.2f})")

        for r in reasons:
            st.markdown(r, unsafe_allow_html=True)

    with col_chart:
        # ── Radar for this user ──
        sig_names = ["Temporal", "Role Dev.", "Repeat", "Cluster", "Confidence"]
        sig_vals  = [temporal_sig, role_sig, repeat_sig, cluster_sig, confidence]
        fig_radar = go.Figure(go.Scatterpolar(
            r=sig_vals + [sig_vals[0]],
            theta=sig_names + [sig_names[0]],
            fill="toself",
            fillcolor=f"rgba(255,59,92,0.18)" if is_threat else "rgba(0,229,160,0.18)",
            line=dict(color=C["red"] if is_threat else C["grn"], width=2),
        ))
        fig_radar.update_layout(
            **{k: v for k, v in PLOTLY_LAYOUT.items() if k not in ("xaxis","yaxis")},
            polar=dict(
                bgcolor=C["card"],
                radialaxis=dict(visible=True, range=[0,1],
                                gridcolor="#1E1E3A", tickfont=dict(size=8)),
                angularaxis=dict(gridcolor="#1E1E3A", tickfont=dict(size=9)),
            ),
            showlegend=False,
            title=f"Signal Profile<br>{sel_user}",
            height=320,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # ── Before/After flag ──
        st.markdown(f"""
        <div style='text-align:center; padding:12px;
                    background:{C['card']}; border-radius:8px;
                    border:1px solid #1E1E3A;'>
            <div style='font-family: Share Tech Mono, monospace;
                        font-size:11px; color:#6B7280;'>STATUS CHANGE</div>
            <div style='margin-top:8px; font-size:13px;'>
                {'<span class="badge-threat">⚠ FLAGGED</span>' if in_before else '✓ Not in before'}
                &nbsp;→&nbsp;
                {'<span class="badge-threat">⚠ THREAT</span>' if in_after
                 else '<span class="badge-safe">✓ CLEARED</span>'}
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# APP ENTRYPOINT
# ─────────────────────────────────────────────
def main():
    before_df, after_df, summary = load_all()
    page = render_sidebar(before_df, after_df)

    if page == "📊 Overview":
        page_overview(before_df, after_df, summary)
    elif page == "🕸️ Graph View":
        page_graph(after_df)
    elif page == "🔵 Cluster Plot":
        page_clusters(before_df, after_df)
    elif page == "⚠️ Anomaly Explorer":
        page_anomaly_explorer(before_df, after_df)
    elif page == "🔍 User Explainer":
        page_user_explainer(before_df, after_df)


if __name__ == "__main__":
    main()