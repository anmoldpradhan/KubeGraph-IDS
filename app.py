"""
GNN-Based Kubernetes Threat Detection — Demo
Run with:  streamlit run demo/app.py
"""
import sys
from pathlib import Path

# Ensure demo/ is on the import path so components/utils are importable
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
from utils.constants import GNN_RESULTS, DARK_BG, TEXT, PURPLE, GREEN, RED, ORANGE, TEAL
from utils.data_loader import load_graph_index
from utils.classifier  import extract_features, train_classifier

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="K8s GNN Threat Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
  /* sidebar */
  section[data-testid="stSidebar"] {{
    background: #181825;
    border-right: 1px solid #313244;
  }}
  /* metric cards */
  .kpi-card {{
    background: #181825;
    border: 1px solid #313244;
    border-radius: 8px;
    padding: 18px 14px;
    text-align: center;
  }}
  .kpi-val   {{ font-size: 1.9rem; font-weight: 700; color: {PURPLE}; }}
  .kpi-label {{ font-size: 0.8rem; color: #a6adc8; margin-top: 4px; }}
  /* attack / benign badges */
  .badge-attack  {{ background: {RED};   color: #1e1e2e; padding: 3px 12px; border-radius: 20px; font-weight: 700; }}
  .badge-benign  {{ background: {GREEN}; color: #1e1e2e; padding: 3px 12px; border-radius: 20px; font-weight: 700; }}
  /* section headers */
  .sec-hdr {{ border-left: 4px solid {PURPLE}; padding-left: 10px; margin-bottom: 12px; }}
  /* disclaimer */
  .disclaimer {{
    background: #2a2020; border: 1px solid {ORANGE}; border-radius: 6px;
    padding: 10px 14px; font-size: 0.85rem; color: #fab387;
  }}
</style>
""", unsafe_allow_html=True)

# ── Pre-load shared data once (cached across all pages) ────────────────────
with st.spinner("Loading graph dataset (1,340 graphs)…"):
    df = load_graph_index()

with st.spinner("Extracting features…"):
    X, y = extract_features(df)

with st.spinner("Training baseline classifier…"):
    clf, clf_metrics = train_classifier(X, y)

with st.spinner("Loading GAT model…"):
    from utils.classifier import load_gat_model
    _gat_model, gat_active = load_gat_model()

# Store in session state so pages can access without re-loading
st.session_state["df"]          = df
st.session_state["X"]           = X
st.session_state["y"]           = y
st.session_state["clf"]         = clf
st.session_state["clf_metrics"] = clf_metrics
st.session_state["gat_active"]  = gat_active

# ── Home page ──────────────────────────────────────────────────────────────
st.title("🛡️ GNN-Based Kubernetes Threat Detection")
st.markdown(
    "Real-time intrusion detection using **Graph Attention Networks (GAT)** "
    "on multi-source observability knowledge graphs from a 7-node Kubernetes cluster."
)
st.markdown("---")

# KPI row
r = GNN_RESULTS
kpis = [
    (f"{r['total_graphs']:,}",  "Total Graphs"),
    (f"{r['benign_graphs']:,}", "Benign Graphs"),
    (f"{r['attack_graphs']:,}", "Attack Graphs"),
    ("6",                       "MITRE Techniques"),
    (f"{r['f1']*100:.1f}%",     "GNN F1-Score"),
    (f"{r['roc_auc']*100:.1f}%","GNN ROC-AUC"),
    (f"{r['inference_ms']}ms",  "Inference Time"),
    (f"{r['fp_reduction_pct']}%","FP Reduction"),
]
cols = st.columns(len(kpis))
for col, (val, lbl) in zip(cols, kpis):
    col.markdown(
        f'<div class="kpi-card"><div class="kpi-val">{val}</div>'
        f'<div class="kpi-label">{lbl}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("---")

# Nav cards
st.markdown("### Navigate to a page using the sidebar  ←")
c1, c2, c3, c4, c5 = st.columns(5)
nav_cards = [
    ("🔍", "Live Detection",    "Select any graph, run inference, see anomaly-highlighted nodes and MITRE mapping."),
    ("⚖️", "Graph Comparison",  "Side-by-side benign vs attack visualisation with feature diff table."),
    ("🚨", "SOC Simulation",    "Auto-cycle simulation with a live alert feed, counters, and detection timeline."),
    ("📊", "Model Performance", "Confusion matrix, ROC, PR curve, threshold tuning, training history, baselines."),
    ("🗂", "Dataset Explorer",  "Temporal timeline, class distribution, feature box plots, searchable index."),
]
for col, (icon, name, desc) in zip([c1, c2, c3, c4, c5], nav_cards):
    with col:
        st.markdown(
            f"<div style='background:#181825;border:1px solid #313244;border-radius:8px;"
            f"padding:16px;min-height:140px'>"
            f"<div style='font-size:1.6rem'>{icon}</div>"
            f"<div style='font-weight:700;color:#cba6f7;margin:6px 0'>{name}</div>"
            f"<div style='font-size:0.78rem;color:#a6adc8'>{desc}</div></div>",
            unsafe_allow_html=True,
        )

st.markdown("---")

# Architecture
col_arch, col_pipe = st.columns(2)
with col_arch:
    st.markdown("**System Architecture**")
    st.code("""
  Prometheus     Elasticsearch    Jaeger Tracing
  (Metrics)         (Logs)         (Traces)
      └──────────────┬──────────────┘
                     ▼
         Knowledge Graph Builder
         nodes: pod · container · node
         edges: runs_on · contains · communicates
                     ▼
         GAT Model  (3-layer, 8→4→1 heads)
         BatchNorm · Dropout 0.6 · GlobalMeanPool
                     ▼
         BENIGN / ATTACK  +  confidence score
         → MITRE ATT&CK mapping
    """, language="text")

with col_pipe:
    st.markdown("**Three-Pillar Observability**")
    st.info("📈 **Prometheus** — Node CPU/memory, container resources, pod restart counts, K8s state metrics (47 metric types)")
    st.info("📋 **Elasticsearch** — System kernel events, container logs, Falco runtime alerts, privilege audit logs")
    st.info("🔗 **Jaeger** — Distributed traces, inter-service request flows, latency patterns")
    if gat_active:
        st.success(
            f"✅ **Real GAT model loaded** — F1 {r['f1']*100:.1f}% · "
            f"ROC-AUC {r['roc_auc']*100:.1f}% · Inference ~12.3 ms"
        )
    else:
        st.markdown(f"""
        <div class="disclaimer">
        ⚠️ <b>Demo note:</b> GAT checkpoint could not be loaded.
        Inference falls back to a RandomForest on extracted graph features.
        Actual GNN results — F1&nbsp;=&nbsp;{r['f1']*100:.1f}%,
        ROC-AUC&nbsp;=&nbsp;{r['roc_auc']*100:.1f}% — are shown on the performance pages.
        </div>
        """, unsafe_allow_html=True)
