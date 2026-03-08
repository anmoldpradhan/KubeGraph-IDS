import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from utils.constants   import RED, GREEN, ORANGE, PURPLE, TEAL, DARK_BG, BORDER, TEXT
from utils.data_loader import load_graph_index
from utils.classifier  import extract_features, train_classifier, FEATURE_COLS

st.set_page_config(page_title="Dataset Explorer", page_icon="🗂", layout="wide")

# ── Load shared state ──────────────────────────────────────────────────────
if "df" not in st.session_state:
    df = load_graph_index()
    X, y = extract_features(df)
    clf, clf_metrics = train_classifier(X, y)
    st.session_state.update(df=df, X=X, y=y, clf=clf, clf_metrics=clf_metrics)

df = st.session_state["df"]
X  = st.session_state["X"]
y  = st.session_state["y"]

COLOR_MAP = {"Benign": GREEN, "Attack": RED}

st.title("🗂 Dataset Explorer")
st.markdown(f"**{len(df):,} knowledge graphs** — 7-node Kubernetes cluster · Dec 19–22, 2025")

# ════════════════════════════════════════════════════════════════════════════
# Row 1 — Class distribution + node count histogram
# ════════════════════════════════════════════════════════════════════════════
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Class Distribution**")
    cnt = df["label_name"].value_counts()
    fig_pie = go.Figure(go.Pie(
        labels=cnt.index, values=cnt.values,
        marker=dict(colors=[GREEN, RED]),
        textinfo="label+percent+value", hole=0.38,
        pull=[0.03, 0.03],
    ))
    fig_pie.update_layout(
        paper_bgcolor=DARK_BG, font=dict(color=TEXT),
        height=280, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with c2:
    st.markdown("**Node Count Distribution by Class**")
    fig_hist = px.histogram(
        df, x="nodes", color="label_name",
        color_discrete_map=COLOR_MAP,
        nbins=40, barmode="overlay", opacity=0.75,
        labels={"nodes": "Nodes per Graph", "label_name": "Class"},
    )
    fig_hist.update_layout(
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG, font=dict(color=TEXT),
        height=280, margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(bgcolor="#181825"),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

st.markdown("---")

# ════════════════════════════════════════════════════════════════════════════
# Row 2 — Temporal timeline (KEY MISSING PIECE)
# ════════════════════════════════════════════════════════════════════════════
st.markdown("**Temporal Detection Timeline**")
st.caption("Each dot is one graph. Red = attack, green = benign. Shows when attack simulations ran.")

# Resample to 5-minute buckets for the area chart
df_sorted = df.sort_values("timestamp")
df_benign = df_sorted[df_sorted["label"] == 0].set_index("timestamp")
df_attack = df_sorted[df_sorted["label"] == 1].set_index("timestamp")

benign_ts = df_benign.resample("5min").size().reset_index(name="count")
attack_ts = df_attack.resample("5min").size().reset_index(name="count")

fig_timeline = go.Figure()
fig_timeline.add_trace(go.Scatter(
    x=benign_ts["timestamp"], y=benign_ts["count"], mode="lines",
    name="Benign",fill="tozeroy", fillcolor="rgba(166,227,161,0.20)",
    line=dict(color=GREEN, width=2),
))
fig_timeline.add_trace(go.Scatter(
    x=attack_ts["timestamp"], y=attack_ts["count"], mode="lines",
    name="Attack", fill="tozeroy", fillcolor="rgba(243,139,168,0.25)",
    line=dict(color=RED, width=2),
))

# Mark attack windows as vertical bands (approx)
attack_windows = [
    ("2025-12-20 04:50", "2025-12-20 06:30", "T1046 Scanning"),
    ("2025-12-20 11:00", "2025-12-20 12:30", "Priv Escalation"),
    ("2025-12-20 18:00", "2025-12-20 19:30", "Lateral Move"),
    ("2025-12-21 09:00", "2025-12-21 10:30", "Exfiltration"),
    ("2025-12-21 15:00", "2025-12-21 16:30", "Cryptomining"),
    ("2025-12-22 10:00", "2025-12-22 15:50", "Supply Chain"),
]
for start, end, label in attack_windows:
    fig_timeline.add_vrect(
        x0=start, x1=end,
        fillcolor="rgba(243,139,168,0.10)",
        layer="below", line_width=0,
        annotation_text=label, annotation_position="top left",
        annotation_font_color=RED, annotation_font_size=9,
    )

fig_timeline.update_layout(
    paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG, font=dict(color=TEXT),
    height=300,
    xaxis_title="Timestamp",
    yaxis_title="Graphs per 5 min",
    legend=dict(bgcolor="#181825", bordercolor=BORDER),
    margin=dict(l=0, r=0, t=10, b=0),
)
st.plotly_chart(fig_timeline, use_container_width=True)

# Individual event scatter (sampled for performance)
st.markdown("**Individual Graph Events** (sampled — hover for details)")
df_sample = df.sample(min(600, len(df)), random_state=42).sort_values("timestamp")
fig_scatter = px.scatter(
    df_sample, x="timestamp", y="nodes",
    color="label_name", color_discrete_map=COLOR_MAP,
    symbol="label_name", symbol_map={"Benign": "circle", "Attack": "x"},
    size_max=8, opacity=0.7,
    hover_data=["filename", "edges", "attack_type"],
    labels={"timestamp": "Time", "nodes": "Nodes", "label_name": "Class"},
)
fig_scatter.update_layout(
    paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG, font=dict(color=TEXT),
    height=280, margin=dict(l=0, r=0, t=10, b=0),
    legend=dict(bgcolor="#181825"),
)
st.plotly_chart(fig_scatter, use_container_width=True)

st.markdown("---")

# ════════════════════════════════════════════════════════════════════════════
# Row 3 — Feature box plots
# ════════════════════════════════════════════════════════════════════════════
st.markdown("**Feature Distributions (Benign vs Attack)**")

feat_df = X.copy()
feat_df["Class"] = y.map({0: "Benign", 1: "Attack"})

PLOT_FEATS = [
    ("avg_cpu",       "Avg CPU Usage"),
    ("avg_mem",       "Avg Memory (raw)"),
    ("max_rx",        "Max Net RX"),
    ("avg_restarts",  "Avg Restarts"),
    ("num_nodes",     "Num Nodes"),
    ("density",       "Graph Density"),
]
plot_cols = st.columns(3)
for i, (fc, fl) in enumerate(PLOT_FEATS):
    with plot_cols[i % 3]:
        fig_box = px.box(
            feat_df, x="Class", y=fc, color="Class",
            color_discrete_map={"Benign": GREEN, "Attack": RED},
            title=fl, points="outliers",
        )
        fig_box.update_layout(
            paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG, font=dict(color=TEXT),
            height=250, margin=dict(l=0, r=0, t=35, b=0), showlegend=False,
        )
        st.plotly_chart(fig_box, use_container_width=True)

st.markdown("---")

# ════════════════════════════════════════════════════════════════════════════
# Row 4 — Attack type breakdown over time
# ════════════════════════════════════════════════════════════════════════════
st.markdown("**Attack Type Distribution Over Collection Period**")
attack_df = df[df["label"] == 1].copy()
attack_df["attack_short"] = attack_df["attack_type"].apply(
    lambda x: x.split(":")[0] if ":" in str(x) else str(x)
)
atk_daily = attack_df.groupby([
    attack_df["timestamp"].dt.date, "attack_short"
]).size().reset_index(name="count")
atk_daily.columns = ["date", "attack_type", "count"]

fig_stk = px.bar(
    atk_daily, x="date", y="count", color="attack_type",
    title="Attack Graphs by Day",
    labels={"date": "Date", "count": "Graphs", "attack_type": "Type"},
)
fig_stk.update_layout(
    paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG, font=dict(color=TEXT),
    height=280, margin=dict(l=0, r=0, t=40, b=0),
    legend=dict(bgcolor="#181825"),
)
st.plotly_chart(fig_stk, use_container_width=True)

st.markdown("---")

# ════════════════════════════════════════════════════════════════════════════
# Row 5 — Searchable table + download
# ════════════════════════════════════════════════════════════════════════════
st.markdown("**Graph Index**")
col_search, col_rand, _ = st.columns([3, 1, 2])
with col_search:
    search = st.text_input("Search filename / attack type", "", label_visibility="collapsed",
                           placeholder="Search filename or attack type…")
with col_rand:
    if st.button("🎲 Random", use_container_width=True):
        st.session_state["explore_search"] = df.sample(1).iloc[0]["filename"]
        st.rerun()

display_df = df[["filename", "timestamp", "nodes", "edges", "label_name", "attack_type"]].copy()
search_term = search or st.session_state.get("explore_search", "")
if search_term:
    mask = (
        display_df["filename"].str.contains(search_term, case=False, na=False) |
        display_df["attack_type"].astype(str).str.contains(search_term, case=False, na=False)
    )
    display_df = display_df[mask]

st.dataframe(display_df, use_container_width=True, hide_index=True, height=380)
st.caption(f"Showing {len(display_df):,} of {len(df):,} graphs.")

# Download index as CSV
csv_data = display_df.to_csv(index=False)
st.download_button(
    "⬇ Download Index CSV", data=csv_data,
    file_name="graph_index.csv", mime="text/csv",
)
