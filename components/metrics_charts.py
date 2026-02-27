"""
Reusable Plotly / Matplotlib chart builders for metrics pages.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px

from utils.constants import (
    DARK_BG, CARD_BG, BORDER, TEXT, SUBTEXT,
    PURPLE, RED, GREEN, ORANGE, TEAL,
    GNN_RESULTS, BASELINE_MODELS, TRAINING_HISTORY, MITRE_ATTACKS,
)


# ── Shared layout defaults ─────────────────────────────────────────────────
def _dark_layout(**kw) -> go.Layout:
    defaults = dict(
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
        font=dict(color=TEXT),
        legend=dict(bgcolor=CARD_BG, bordercolor=BORDER, borderwidth=1),
        margin=dict(l=0, r=0, t=30, b=0),
    )
    defaults.update(kw)
    return go.Layout(**defaults)


# ── Confusion matrix (matplotlib) ─────────────────────────────────────────
def confusion_matrix_fig(cm: list, title: str = "Confusion Matrix"):
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)
    sns.heatmap(
        cm_arr, annot=True, fmt="d", cmap="Purples",
        xticklabels=["Benign", "Attack"],
        yticklabels=["Benign", "Attack"],
        ax=ax, linewidths=0.5,
        annot_kws={"size": 14, "color": "white"},
    )
    ax.set_xlabel("Predicted", color=TEXT, fontsize=11)
    ax.set_ylabel("Actual",    color=TEXT, fontsize=11)
    ax.set_title(title,        color=TEXT, fontsize=12)
    plt.setp(ax.get_xticklabels(), color=TEXT)
    plt.setp(ax.get_yticklabels(), color=TEXT)
    plt.tight_layout()
    return fig


# ── ROC curve ─────────────────────────────────────────────────────────────
def roc_curve_fig(fpr, tpr, auc: float, label: str = "Demo RF", gnn_auc: float | None = None) -> go.Figure:
    fig = go.Figure(layout=_dark_layout(height=360, title="ROC Curve"))
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr, mode="lines",
        name=f"{label} (AUC={auc:.3f})",
        line=dict(color=PURPLE, width=2),
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(dash="dash", color="#45475a"),
        name="Random", showlegend=True,
    ))
    if gnn_auc is not None:
        fig.add_annotation(
            x=0.65, y=0.12,
            text=f"Actual GNN AUC = {gnn_auc:.3f}",
            showarrow=False,
            font=dict(color=RED, size=13),
            bgcolor=DARK_BG, bordercolor=RED, borderwidth=1,
        )
    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
    )
    return fig


# ── Precision-Recall curve ────────────────────────────────────────────────
def pr_curve_fig(precision, recall, ap: float, label: str = "Demo RF", gnn_f1: float | None = None) -> go.Figure:
    fig = go.Figure(layout=_dark_layout(height=360, title="Precision–Recall Curve"))
    fig.add_trace(go.Scatter(
        x=recall, y=precision, mode="lines",
        name=f"{label} (AP={ap:.3f})",
        line=dict(color=TEAL, width=2),
        fill="tozeroy", fillcolor="rgba(137,220,235,0.10)",
    ))
    if gnn_f1 is not None:
        fig.add_annotation(
            x=0.5, y=0.12,
            text=f"Actual GNN F1 = {gnn_f1:.3f}",
            showarrow=False,
            font=dict(color=GREEN, size=13),
            bgcolor=DARK_BG, bordercolor=GREEN, borderwidth=1,
        )
    fig.update_layout(
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.05]),
    )
    return fig


# ── Threshold tradeoff ────────────────────────────────────────────────────
def threshold_tradeoff_fig(thresh_metrics: list, current_threshold: float = 0.5) -> go.Figure:
    df = pd.DataFrame(thresh_metrics)
    fig = go.Figure(layout=_dark_layout(height=360, title="Precision / Recall / F1 vs Threshold"))
    for col, color, name in [
        ("precision", PURPLE, "Precision"),
        ("recall",    GREEN,  "Recall"),
        ("f1",        ORANGE, "F1-Score"),
    ]:
        fig.add_trace(go.Scatter(
            x=df["threshold"], y=df[col], mode="lines+markers",
            name=name, line=dict(color=color, width=2),
            marker=dict(size=5),
        ))
    fig.add_vline(
        x=current_threshold,
        line=dict(color=RED, dash="dash", width=2),
        annotation_text=f"Current: {current_threshold:.2f}",
        annotation_font_color=RED,
    )
    fig.update_layout(
        xaxis_title="Decision Threshold",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1.05]),
    )
    return fig


# ── Training history ──────────────────────────────────────────────────────
def training_history_fig() -> go.Figure:
    h  = TRAINING_HISTORY
    ep = h["epochs"]
    es = h["early_stop_epoch"]

    fig = go.Figure(layout=_dark_layout(height=380, title="Training History (Loss & Accuracy)"))
    # loss traces
    fig.add_trace(go.Scatter(x=ep, y=h["train_loss"], mode="lines", name="Train Loss",
                             line=dict(color=PURPLE, width=2)))
    fig.add_trace(go.Scatter(x=ep, y=h["val_loss"],   mode="lines", name="Val Loss",
                             line=dict(color=RED,    width=2)))
    # accuracy (scaled to loss axis for same plot)
    fig.add_trace(go.Scatter(x=ep, y=h["train_acc"], mode="lines", name="Train Acc",
                             line=dict(color=GREEN,  width=2, dash="dot"),
                             yaxis="y2"))
    fig.add_trace(go.Scatter(x=ep, y=h["val_acc"],   mode="lines", name="Val Acc",
                             line=dict(color=TEAL,   width=2, dash="dot"),
                             yaxis="y2"))
    fig.add_vline(
        x=es, line=dict(color=ORANGE, dash="dash", width=1.5),
        annotation_text="Early stop", annotation_font_color=ORANGE,
    )
    fig.update_layout(
        xaxis_title="Epoch",
        yaxis=dict(title="Loss", side="left"),
        yaxis2=dict(title="Accuracy", side="right", overlaying="y",
                    range=[0.5, 1.0], showgrid=False),
        legend=dict(orientation="h", x=0, y=-0.2),
        margin=dict(b=60),
    )
    return fig


# ── Baseline comparison ────────────────────────────────────────────────────
def baseline_comparison_fig() -> go.Figure:
    df  = pd.DataFrame(BASELINE_MODELS)
    fig = go.Figure(layout=_dark_layout(height=380, title="Model Comparison"))
    colors_map = {"F1": PURPLE, "Recall": GREEN, "Precision": TEAL, "ROC_AUC": ORANGE}
    for col, color in colors_map.items():
        fig.add_trace(go.Bar(
            name=col, x=df["Model"], y=df[col],
            marker_color=color, opacity=0.85,
        ))
    fig.update_layout(
        barmode="group",
        xaxis_tickangle=-30,
        yaxis=dict(range=[0.60, 1.0]),
        margin=dict(b=90),
    )
    return fig


# ── Per-attack recall bar ──────────────────────────────────────────────────
def attack_recall_fig() -> go.Figure:
    df = pd.DataFrame(MITRE_ATTACKS)
    fig = px.bar(
        df, x="name", y="recall",
        color="recall", color_continuous_scale="Purples",
        text=df["recall"].apply(lambda v: f"{v*100:.0f}%"),
        range_y=[0.80, 1.0],
        labels={"name": "Attack Type", "recall": "Recall"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
        font=dict(color=TEXT), height=320,
        coloraxis_showscale=False,
        title="Per-Attack Recall (Actual GNN)",
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


# ── Feature importance bar ────────────────────────────────────────────────
def feature_importance_fig(importances: list, feature_cols: list) -> go.Figure:
    df = pd.DataFrame({"Feature": feature_cols, "Importance": importances})
    df = df.sort_values("Importance")
    fig = px.bar(
        df, x="Importance", y="Feature", orientation="h",
        color="Importance", color_continuous_scale="Purples",
        title="Demo RF Feature Importances",
    )
    fig.update_layout(
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
        font=dict(color=TEXT), height=460,
        coloraxis_showscale=False,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig
