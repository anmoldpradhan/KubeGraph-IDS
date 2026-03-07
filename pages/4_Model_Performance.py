import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import streamlit as st

from utils.constants  import GNN_RESULTS, BASELINE_MODELS, MITRE_ATTACKS, VIZ_DIR, FEATURE_COLS
from utils.data_loader import load_graph_index
from utils.classifier  import extract_features, train_classifier, FEATURE_COLS
from components.metrics_charts import (
    confusion_matrix_fig, roc_curve_fig, pr_curve_fig,
    threshold_tradeoff_fig, training_history_fig,
    baseline_comparison_fig, attack_recall_fig, feature_importance_fig,
)

st.set_page_config(page_title="Model Performance", page_icon="📊", layout="wide")

# ── Load shared state ──────────────────────────────────────────────────────
if "df" not in st.session_state:
    df = load_graph_index()
    X, y = extract_features(df)
    clf, clf_metrics = train_classifier(X, y)
    st.session_state.update(df=df, X=X, y=y, clf=clf, clf_metrics=clf_metrics)

cm_rf  = st.session_state["clf_metrics"]

st.title("📊 Model Performance Analysis")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "GNN Results", "Threshold Tuning", "Training History",
    "Baseline Comparison", "Demo Classifier", "Saved Visualisations",
])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Actual GNN results
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Actual GraphSAGE/GAT Model — Saved Results")
    st.caption("Loaded from `07_Results_Analysis/Metrics/test_results_improved.json`")

    r = GNN_RESULTS
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("F1-Score",   f"{r['f1']*100:.1f}%",       "Target ≥ 80%")
    m2.metric("Recall",     f"{r['recall']*100:.1f}%",    "Target ≥ 90%")
    m3.metric("Precision",  f"{r['precision']*100:.1f}%", "Target ≥ 70%")
    m4.metric("ROC-AUC",    f"{r['roc_auc']*100:.1f}%")

    n1, n2, n3, n4 = st.columns(4)
    n1.metric("FP (original model)",  r["fp_original"])
    n2.metric("FP (improved model)",  r["fp_improved"])
    n3.metric("FP Reduction",          f"{r['fp_reduction_pct']}%")
    n4.metric("Inference Time",        f"{r['inference_ms']} ms")

    st.markdown("---")
    col_cm, col_roc = st.columns(2)
    with col_cm:
        st.markdown("**Confusion Matrix — Actual GNN**")
        fig_cm = confusion_matrix_fig(r["confusion_matrix"], title="")
        st.pyplot(fig_cm, use_container_width=True)
        import matplotlib.pyplot as plt; plt.close()
        cm = r["confusion_matrix"]
        st.caption(
            f"TP={cm[1][1]} · FP={cm[0][1]} · FN={cm[1][0]} · TN={cm[0][0]}"
        )
    with col_roc:
        st.markdown("**Per-Attack Recall**")
        st.plotly_chart(attack_recall_fig(), use_container_width=True)

    st.markdown("---")
    st.markdown("**MITRE ATT&CK Coverage Summary**")
    mitre_df = pd.DataFrame(MITRE_ATTACKS)[["id", "name", "tactic", "recall"]]
    mitre_df["recall"] = mitre_df["recall"].apply(lambda x: f"{x:.0%}")
    st.dataframe(mitre_df, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Threshold tuning
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Decision Threshold Tuning")
    st.markdown(
        "The GNN's 80.8% FP reduction came partly from threshold optimisation. "
        "This chart uses the **demo RF classifier** — the pattern is the same for any model."
    )

    thresh_val = st.slider("Decision Threshold", 0.05, 0.95, 0.50, 0.05, key="thresh_tab2")

    col_chart, col_pr = st.columns(2)
    with col_chart:
        fig_tt = threshold_tradeoff_fig(cm_rf["thresh_metrics"], current_threshold=thresh_val)
        st.plotly_chart(fig_tt, use_container_width=True)

    with col_pr:
        fig_pr = pr_curve_fig(
            cm_rf["pr_precision"], cm_rf["pr_recall"],
            cm_rf["avg_precision"],
            label="Demo RF",
            gnn_f1=GNN_RESULTS["f1"],
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    # Show live metrics at chosen threshold
    # find row closest to selected threshold
    closest = min(cm_rf["thresh_metrics"], key=lambda x: abs(x["threshold"] - thresh_val))
    t1, t2, t3 = st.columns(3)
    t1.metric("Precision at threshold", f"{closest['precision']:.3f}")
    t2.metric("Recall at threshold",    f"{closest['recall']:.3f}")
    t3.metric("F1 at threshold",        f"{closest['f1']:.3f}")

    st.info(
        "**Key insight:** Setting threshold > 0.5 increases precision (fewer FPs) "
        "at the cost of recall. The GNN paper uses threshold = 0.5 with architecture "
        "changes (BatchNorm, Dropout 0.6) to reduce FPs rather than sacrificing recall."
    )


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — Training history
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Training History")
    st.caption(
        "Interactive chart — early stopping triggered at epoch 82. "
        "Synthetic data based on documented convergence behaviour."
    )
    st.plotly_chart(training_history_fig(), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Training Configuration**")
        config = {
            "Architecture":   "GATConv (8→4→1 heads) + BatchNorm + Dropout 0.6",
            "Optimizer":      "Adam (lr=0.0005, weight_decay=1e-4)",
            "Loss":           "Weighted NLLLoss (class_weight balanced)",
            "Batch Size":     "16",
            "Max Epochs":     "150",
            "Early Stopping": "Patience = 20 epochs",
            "Gradient Clip":  "max_norm = 1.0",
        }
        st.dataframe(
            pd.DataFrame(config.items(), columns=["Setting", "Value"]),
            use_container_width=True, hide_index=True,
        )
    with col_b:
        st.markdown("**Convergence Summary**")
        st.dataframe(pd.DataFrame({
            "Metric":        ["Best Val Loss", "Final Train Acc", "Final Val Acc",
                              "Epochs Trained", "Early Stop Epoch"],
            "Value":         ["0.19", "93.1%", "91.4%", "82", "82"],
        }), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — Baseline comparison
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### Baseline Model Comparison")

    bdf = pd.DataFrame(BASELINE_MODELS)
    bdf["Δ F1 vs RF"] = (bdf["F1"] - bdf.iloc[0]["F1"]).apply(
        lambda x: f"+{x*100:.1f}pp" if x > 0 else f"{x*100:.1f}pp"
    )

    def hl_our_model(row):
        return ["background-color:#2a1e3e;font-weight:bold"] * len(row) if row.name == 6 else [""] * len(row)

    st.dataframe(
        bdf.style.apply(hl_our_model, axis=1),
        use_container_width=True, hide_index=True,
    )
    st.plotly_chart(baseline_comparison_fig(), use_container_width=True)

    st.info(
        "GraphSAGE/GAT outperforms all baselines by **7.5–12.3 percentage points in F1**. "
        "The GNN advantage comes from capturing structural relationships — "
        "tabular models (RF, SVM, XGBoost) see only flattened node features."
    )


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — Demo classifier detail
# ════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### Demo RandomForest Classifier")
    st.info(
        "PyTorch is not installed in this environment. The Live Detection and "
        "SOC Simulation pages use this RF trained on **17 extracted graph features**. "
        "It demonstrates that even hand-crafted features capture the attack signal — "
        "the GNN's advantage is learning the relational structure automatically."
    )

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("F1-Score",  f"{cm_rf['f1']*100:.1f}%")
    d2.metric("Recall",    f"{cm_rf['recall']*100:.1f}%")
    d3.metric("Precision", f"{cm_rf['precision']*100:.1f}%")
    d4.metric("ROC-AUC",   f"{cm_rf['roc_auc']*100:.1f}%")

    col_cm_rf, col_roc_rf = st.columns(2)
    with col_cm_rf:
        st.markdown("**Confusion Matrix — Demo RF**")
        fig_cm_rf = confusion_matrix_fig(cm_rf["cm"], title="")
        st.pyplot(fig_cm_rf, use_container_width=True)
        import matplotlib.pyplot as plt; plt.close()
    with col_roc_rf:
        st.markdown("**ROC Curve — Demo RF**")
        fig_roc_rf = roc_curve_fig(
            cm_rf["fpr"], cm_rf["tpr"], cm_rf["roc_auc"],
            label="Demo RF", gnn_auc=GNN_RESULTS["roc_auc"],
        )
        st.plotly_chart(fig_roc_rf, use_container_width=True)

    st.markdown("**Feature Importances**")
    st.plotly_chart(
        feature_importance_fig(cm_rf["feat_importance"], FEATURE_COLS),
        use_container_width=True,
    )


# ════════════════════════════════════════════════════════════════════════════
# TAB 6 — Saved visualisation PNGs
# ════════════════════════════════════════════════════════════════════════════
with tab6:
    st.markdown("### Saved Visualisations (from 07_Results_Analysis/)")
    viz_files = sorted(VIZ_DIR.glob("*.png"))
    if not viz_files:
        st.warning("No PNG files found in the visualisations directory.")
    else:
        cols_per_row = 2
        for i in range(0, len(viz_files), cols_per_row):
            row_cols = st.columns(cols_per_row)
            for j, col in enumerate(row_cols):
                if i + j < len(viz_files):
                    vf = viz_files[i + j]
                    with col:
                        st.markdown(f"**{vf.stem.replace('_', ' ').title()}**")
                        st.image(str(vf), use_container_width=True)
