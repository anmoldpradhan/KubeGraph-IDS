import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go

from utils.constants   import PURPLE, RED, GREEN, ORANGE, TEAL, DARK_BG, BORDER, TEXT
from utils.data_loader import load_graph_index, load_graph, get_graph_pair
from utils.classifier  import extract_features, train_classifier, predict, FEATURE_COLS
from components.graph_viz import plot_graph, get_anomaly_nodes, anomaly_legend

st.set_page_config(page_title="Graph Comparison", page_icon="⚖️", layout="wide")

# ── Load shared state ──────────────────────────────────────────────────────
if "df" not in st.session_state:
    df = load_graph_index()
    X, y = extract_features(df)
    clf, clf_metrics = train_classifier(X, y)
    st.session_state.update(df=df, X=X, y=y, clf=clf, clf_metrics=clf_metrics)

df  = st.session_state["df"]
clf = st.session_state["clf"]

st.title("⚖️ Benign vs Attack Graph Comparison")
st.markdown("Side-by-side structural and feature comparison of a benign and an attack graph.")

# ── Controls ────────────────────────────────────────────────────────────────
c1, c2, c3 = st.columns([2, 2, 1])
with c1:
    benign_options = df[df["label"] == 0]["filename"].tolist()
    sel_benign = st.selectbox("Benign graph", benign_options,
                              index=st.session_state.get("cmp_benign_idx", 0),
                              key="cmp_benign")
with c2:
    attack_options = df[df["label"] == 1]["filename"].tolist()
    sel_attack = st.selectbox("Attack graph", attack_options,
                              index=st.session_state.get("cmp_attack_idx", 0),
                              key="cmp_attack")
with c3:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🎲 Random Pair", use_container_width=True):
        (br, _), (ar, _) = get_graph_pair(df)
        st.session_state["cmp_benign_idx"] = benign_options.index(br["filename"]) if br["filename"] in benign_options else 0
        st.session_state["cmp_attack_idx"] = attack_options.index(ar["filename"]) if ar["filename"] in attack_options else 0
        st.rerun()

highlight = st.toggle("Anomaly Highlight", value=True)

# ── Load graphs ─────────────────────────────────────────────────────────────
b_row = df[df["filename"] == sel_benign].iloc[0]
a_row = df[df["filename"] == sel_attack].iloc[0]
G_b   = load_graph(b_row["pickle_path"])
G_a   = load_graph(a_row["pickle_path"])

pred_b = predict(clf, G_b)
pred_a = predict(clf, G_a)

st.markdown("---")

# ── Prediction banners ──────────────────────────────────────────────────────
bc1, bc2, bc3, bc4 = st.columns(4)
bc1.metric("Benign Graph — Attack Prob.", f"{pred_b['attack_prob']*100:.1f}%",
           delta="Correct ✅" if pred_b["prediction"] == 0 else "Wrong ❌",
           delta_color="normal" if pred_b["prediction"] == 0 else "inverse")
bc2.metric("Benign Graph — Nodes / Edges",
           f"{G_b.number_of_nodes()} / {G_b.number_of_edges()}")
bc3.metric("Attack Graph — Attack Prob.", f"{pred_a['attack_prob']*100:.1f}%",
           delta="Correct ✅" if pred_a["prediction"] == 1 else "Wrong ❌",
           delta_color="normal" if pred_a["prediction"] == 1 else "inverse")
bc4.metric("Attack Graph — Nodes / Edges",
           f"{G_a.number_of_nodes()} / {G_a.number_of_edges()}")

st.markdown("---")

# ── Side-by-side graph visualisations ──────────────────────────────────────
if highlight:
    st.plotly_chart(anomaly_legend(), use_container_width=True)

col_b, col_a = st.columns(2)
with col_b:
    st.markdown(f"<h4 style='color:{GREEN}'>✔ Benign: {sel_benign}</h4>", unsafe_allow_html=True)
    anom_b = get_anomaly_nodes(G_b)
    st.caption(f"{G_b.number_of_nodes()} nodes · {G_b.number_of_edges()} edges · {len(anom_b)} anomalous nodes")
    fig_b = plot_graph(G_b, highlight_anomalies=highlight, max_nodes=70, height=400)
    st.plotly_chart(fig_b, use_container_width=True)

with col_a:
    st.markdown(f"<h4 style='color:{RED}'>⚠ Attack: {sel_attack}</h4>", unsafe_allow_html=True)
    anom_a = get_anomaly_nodes(G_a)
    st.caption(f"{G_a.number_of_nodes()} nodes · {G_a.number_of_edges()} edges · {len(anom_a)} anomalous nodes")
    fig_a = plot_graph(G_a, highlight_anomalies=highlight, max_nodes=70, height=400)
    st.plotly_chart(fig_a, use_container_width=True)

st.markdown("---")

# ── Feature diff table ──────────────────────────────────────────────────────
st.markdown("**Feature Comparison**")

from utils.classifier import _graph_to_features
feat_b = _graph_to_features(G_b)
feat_a = _graph_to_features(G_a)

readable = {
    "num_nodes":    "Num Nodes",
    "num_edges":    "Num Edges",
    "density":      "Graph Density",
    "avg_cpu":      "Avg CPU Usage",
    "max_cpu":      "Max CPU Usage",
    "avg_mem":      "Avg Memory (raw)",
    "max_mem":      "Max Memory (raw)",
    "avg_rx":       "Avg Net RX",
    "max_rx":       "Max Net RX",
    "avg_tx":       "Avg Net TX",
    "max_tx":       "Max Net TX",
    "avg_restarts": "Avg Restarts",
    "max_restarts": "Max Restarts",
    "n_pod":        "Pod Nodes",
    "n_container":  "Container Nodes",
    "n_k8s_node":   "K8s Node Entities",
    "n_service":    "Service Nodes",
}

diff_rows = []
for col_name, fb, fa in zip(FEATURE_COLS, feat_b, feat_a):
    delta = fa - fb
    pct   = (delta / abs(fb) * 100) if fb != 0 else float("inf")
    diff_rows.append({
        "Feature":      readable.get(col_name, col_name),
        "Benign":       round(fb, 3),
        "Attack":       round(fa, 3),
        "Δ (A–B)":     round(delta, 3),
        "Δ %":         f"+{pct:.0f}%" if delta > 0 else (f"{pct:.0f}%" if fa != fb else "—"),
    })

fdf = pd.DataFrame(diff_rows)
st.dataframe(fdf, use_container_width=True, hide_index=True)

# ── Delta bar chart ─────────────────────────────────────────────────────────
st.markdown("**Feature Delta Chart (Attack − Benign)**")
delta_vals = [fa - fb for fb, fa in zip(feat_b, feat_a)]
bar_colors = [RED if d > 0 else GREEN for d in delta_vals]

fig_delta = go.Figure(go.Bar(
    x=list(readable.values()),
    y=delta_vals,
    marker_color=bar_colors,
    text=[f"{d:+.2f}" for d in delta_vals],
    textposition="outside",
))
fig_delta.update_layout(
    paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
    font=dict(color=TEXT), height=320,
    xaxis_tickangle=-40,
    yaxis_title="Delta (Attack − Benign)",
    margin=dict(l=0, r=0, t=10, b=100),
)
st.plotly_chart(fig_delta, use_container_width=True)

# ── Anomaly node tables ──────────────────────────────────────────────────────
if highlight:
    st.markdown("---")
    col_anb, col_ana = st.columns(2)
    with col_anb:
        st.markdown(f"**Anomalous Nodes — Benign Graph ({len(anom_b)} flagged)**")
        if anom_b:
            st.dataframe(pd.DataFrame(anom_b), use_container_width=True, hide_index=True)
        else:
            st.success("No anomalous nodes detected.")
    with col_ana:
        st.markdown(f"**Anomalous Nodes — Attack Graph ({len(anom_a)} flagged)**")
        if anom_a:
            st.dataframe(pd.DataFrame(anom_a), use_container_width=True, hide_index=True)
        else:
            st.info("No nodes exceed threshold.")
