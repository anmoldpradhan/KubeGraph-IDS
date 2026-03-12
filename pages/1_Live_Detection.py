import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import json
import streamlit as st
import pandas as pd

from utils.constants  import MITRE_ATTACKS, GNN_RESULTS, ORANGE, RED, GREEN, PURPLE, DARK_BG
from utils.data_loader import load_graph_index, load_graph, get_random_row
from utils.classifier  import extract_features, train_classifier, predict
from components.graph_viz    import plot_graph, get_anomaly_nodes, anomaly_legend
from components.report_export import build_report, to_json_str, to_html_str

st.set_page_config(page_title="Live Detection", page_icon="🔍", layout="wide")

# ── Load shared state ──────────────────────────────────────────────────────
if "df" not in st.session_state:
    from utils.classifier import load_gat_model
    df = load_graph_index()
    X, y = extract_features(df)
    clf, clf_metrics = train_classifier(X, y)
    _, gat_active = load_gat_model()
    st.session_state.update(df=df, X=X, y=y, clf=clf,
                            clf_metrics=clf_metrics, gat_active=gat_active)

df         = st.session_state["df"]
clf        = st.session_state["clf"]
gat_active = st.session_state.get("gat_active", False)

# ── Model status banner ─────────────────────────────────────────────────────
if gat_active:
    st.success(
        f"✅ **Real GAT model active** — F1 {GNN_RESULTS['f1']*100:.1f}% · "
        f"ROC-AUC {GNN_RESULTS['roc_auc']*100:.1f}% · ~12.3 ms per graph"
    )
else:
    st.markdown(f"""
<div style="background:#2a2020;border:1px solid {ORANGE};border-radius:6px;
            padding:10px 14px;font-size:0.85rem;color:#fab387;margin-bottom:12px">
⚠️ <b>Fallback mode:</b> GAT checkpoint not loaded — using RandomForest on extracted features.
Actual GAT: F1&nbsp;=&nbsp;{GNN_RESULTS['f1']*100:.1f}%, ROC-AUC&nbsp;=&nbsp;{GNN_RESULTS['roc_auc']*100:.1f}%
</div>
""", unsafe_allow_html=True)

st.title("🔍 Live Threat Detection")

# ── Controls row ────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns([3, 1.2, 1.2, 1.2])
with c1:
    filter_type = st.selectbox("Filter", ["All", "Benign Only", "Attack Only"], label_visibility="collapsed")
with c2:
    threshold = st.slider("Threshold", 0.1, 0.9, 0.5, 0.05, label_visibility="visible")
with c3:
    highlight = st.toggle("Anomaly Highlight", value=True)
with c4:
    random_btn = st.button("🎲 Random Sample", use_container_width=True)

# Graph selector
fdf = df.copy()
if filter_type == "Benign Only":  fdf = df[df["label"] == 0]
if filter_type == "Attack Only":  fdf = df[df["label"] == 1]

# Random sample button
if random_btn:
    st.session_state["selected_graph"] = get_random_row(fdf)["filename"]

selected_name = st.selectbox(
    "Select graph snapshot",
    fdf["filename"].tolist(),
    index=fdf["filename"].tolist().index(st.session_state.get("selected_graph", fdf.iloc[0]["filename"]))
    if st.session_state.get("selected_graph") in fdf["filename"].tolist()
    else 0,
    label_visibility="collapsed",
)

# ── Load graph & predict ────────────────────────────────────────────────────
row = df[df["filename"] == selected_name].iloc[0]
G   = load_graph(row["pickle_path"])

t0   = time.perf_counter()
pred = predict(clf, G, threshold=threshold)
inf_ms = (time.perf_counter() - t0) * 1000

true_label = int(row["label"])
correct    = pred["prediction"] == true_label

st.markdown("---")

# ── Result banner ──────────────────────────────────────────────────────────
r1, r2, r3, r4, r5 = st.columns(5)
badge_pred  = f'<span style="background:{RED};color:#1e1e2e;padding:3px 12px;border-radius:20px;font-weight:700">⚠ ATTACK</span>'   if pred["prediction"] == 1 else f'<span style="background:{GREEN};color:#1e1e2e;padding:3px 12px;border-radius:20px;font-weight:700">✔ BENIGN</span>'
badge_truth = f'<span style="background:{RED};color:#1e1e2e;padding:3px 12px;border-radius:20px;font-weight:700">⚠ ATTACK</span>'   if true_label == 1 else f'<span style="background:{GREEN};color:#1e1e2e;padding:3px 12px;border-radius:20px;font-weight:700">✔ BENIGN</span>'

model_label = "🧠 GAT" if pred.get("gat_active") else "🌲 RF"
r1.markdown(f"**Prediction** {model_label}<br>{badge_pred}", unsafe_allow_html=True)
r2.metric("Attack Prob.",  f"{pred['attack_prob']*100:.1f}%")
r3.metric("Confidence",    f"{pred['confidence']*100:.1f}%")
r4.markdown(f"**Ground Truth**<br>{badge_truth} {'✅' if correct else '❌'}", unsafe_allow_html=True)
r5.metric("Inference Time", f"{inf_ms:.2f} ms")

st.markdown("---")

# ── Gauge + graph side by side ─────────────────────────────────────────────
col_left, col_right = st.columns([1, 2])

with col_left:
    import plotly.graph_objects as go
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pred["attack_prob"] * 100,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Attack Probability (%)", "font": {"color": "#cdd6f4"}},
        number={"suffix": "%", "font": {"color": "#cdd6f4"}},
        gauge={
            "axis":  {"range": [0, 100], "tickcolor": "#cdd6f4"},
            "bar":   {"color": RED if pred["attack_prob"] > threshold else GREEN},
            "bgcolor": "#313244",
            "borderwidth": 2, "bordercolor": "#45475a",
            "steps": [
                {"range": [0,  threshold*100],  "color": "#1e1e2e"},
                {"range": [threshold*100, 100], "color": "#2e1e2e"},
            ],
            "threshold": {
                "line": {"color": PURPLE, "width": 3},
                "thickness": 0.75,
                "value": threshold * 100,
            },
        },
    ))
    fig_gauge.update_layout(
        paper_bgcolor=DARK_BG, font=dict(color="#cdd6f4"),
        height=270, margin=dict(l=20, r=20, t=40, b=10),
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown("**Graph Info**")
    st.dataframe(pd.DataFrame({
        "": ["Nodes", "Edges", "Timestamp", "True Label"],
        "Value": [G.number_of_nodes(), G.number_of_edges(),
                  str(row["timestamp"])[:19],
                  "Attack" if true_label == 1 else "Benign"],
    }), hide_index=True, use_container_width=True)

with col_right:
    n_show = min(G.number_of_nodes(), 80)
    caption = f"Showing {n_show} of {G.number_of_nodes()} nodes."
    if highlight:
        caption += "  Node size & colour = anomaly score (green→orange→red)."
    st.caption(caption)
    if highlight:
        st.plotly_chart(anomaly_legend(), use_container_width=True)
    fig_g = plot_graph(G, highlight_anomalies=highlight, max_nodes=80)
    st.plotly_chart(fig_g, use_container_width=True)

# ── Anomaly nodes table ─────────────────────────────────────────────────────
if highlight:
    anomalies = get_anomaly_nodes(G, threshold=0.60)
    st.markdown("---")
    if anomalies:
        st.markdown(f"**⚠️ Anomalous Nodes ({len(anomalies)} flagged)**")
        adf = pd.DataFrame(anomalies)
        adf["node_id"] = adf["node_id"].str[:60]
        adf["mem_mb"]  = adf["mem_mb"].round(1)
        adf["rx_kb"]   = adf["rx_kb"].round(1)
        adf["tx_kb"]   = adf["tx_kb"].round(1)
        st.dataframe(adf, use_container_width=True, hide_index=True)
    else:
        st.success("No nodes exceed anomaly threshold (0.60) in this graph.")

# ── Node feature table ──────────────────────────────────────────────────────
st.markdown("---")
with st.expander("Node Feature Detail (first 20 nodes)"):
    rows = []
    for nid, nd in list(G.nodes(data=True))[:20]:
        rows.append({
            "Node ID":     nid[:55],
            "Type":        nd.get("type", ""),
            "CPU":         round(nd.get("cpu_usage",    0), 2),
            "Memory MB":   round(nd.get("memory_usage", 0) / 1e6, 1),
            "Net RX KB":   round(nd.get("network_rx",   0) / 1e3, 1),
            "Net TX KB":   round(nd.get("network_tx",   0) / 1e3, 1),
            "Restarts":    nd.get("restarts", 0),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ── MITRE ATT&CK ────────────────────────────────────────────────────────────
if pred["prediction"] == 1:
    st.markdown("---")
    st.markdown("**MITRE ATT&CK Techniques Covered by This Model**")
    cols = st.columns(3)
    for i, m in enumerate(MITRE_ATTACKS):
        with cols[i % 3]:
            st.warning(f"**{m['id']}** · {m['name']}\n\n*{m['tactic']}* — Recall: {m['recall']:.0%}")

# ── Export report ───────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("**Download Detection Report**")
report = build_report(selected_name, G, pred, true_label,
                      str(row["timestamp"])[:19], threshold)
col_j, col_h, _ = st.columns([1, 1, 3])
col_j.download_button(
    "⬇ JSON Report", data=to_json_str(report),
    file_name=f"report_{selected_name}.json", mime="application/json",
    use_container_width=True,
)
col_h.download_button(
    "⬇ HTML Report", data=to_html_str(report),
    file_name=f"report_{selected_name}.html", mime="text/html",
    use_container_width=True,
)
