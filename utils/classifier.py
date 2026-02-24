import pickle
import numpy as np
import pandas as pd
import networkx as nx
import streamlit as st
from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    precision_recall_curve, average_precision_score,
)

FEATURE_COLS = [
    "num_nodes", "num_edges", "density",
    "avg_cpu", "max_cpu",
    "avg_mem", "max_mem",
    "avg_rx",  "max_rx",
    "avg_tx",  "max_tx",
    "avg_restarts", "max_restarts",
    "n_pod", "n_container", "n_k8s_node", "n_service",
]


def _graph_to_features(G) -> list:
    cpu = [nd.get("cpu_usage",    0) for _, nd in G.nodes(data=True)]
    mem = [nd.get("memory_usage", 0) for _, nd in G.nodes(data=True)]
    rx  = [nd.get("network_rx",   0) for _, nd in G.nodes(data=True)]
    tx  = [nd.get("network_tx",   0) for _, nd in G.nodes(data=True)]
    rst = [nd.get("restarts",     0) for _, nd in G.nodes(data=True)]
    tid = [nd.get("type_id",      0) for _, nd in G.nodes(data=True)]
    tc  = Counter(tid)

    def safe(fn, lst): return fn(lst) if lst else 0.0

    return [
        G.number_of_nodes(), G.number_of_edges(), nx.density(G),
        safe(np.mean, cpu), safe(np.max, cpu),
        safe(np.mean, mem), safe(np.max, mem),
        safe(np.mean, rx),  safe(np.max, rx),
        safe(np.mean, tx),  safe(np.max, tx),
        safe(np.mean, rst), safe(np.max, rst),
        tc.get(0, 0), tc.get(1, 0), tc.get(2, 0), tc.get(3, 0),
    ]


@st.cache_data(show_spinner=False)
def extract_features(df: pd.DataFrame):
    """Extract feature matrix from all graphs in the index DataFrame."""
    rows, labels = [], []
    for _, row in df.iterrows():
        try:
            G = pickle.load(open(row["pickle_path"], "rb"))
            rows.append(_graph_to_features(G))
            labels.append(int(row["label"]))
        except Exception:
            pass
    X = pd.DataFrame(rows, columns=FEATURE_COLS)
    y = pd.Series(labels, name="label")
    return X, y


@st.cache_resource(show_spinner=False)
def train_classifier(_X, _y):
    """Train RandomForest and return (clf, metrics_dict)."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        _X, _y, test_size=0.2, random_state=42, stratify=_y
    )
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=12,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]

    fpr, tpr, _ = roc_curve(y_te, y_prob)
    prec_arr, rec_arr, _ = precision_recall_curve(y_te, y_prob)

    # threshold sweep for tradeoff chart
    thresholds = np.arange(0.05, 0.96, 0.05)
    thresh_rows = []
    for t in thresholds:
        p = (y_prob >= t).astype(int)
        thresh_rows.append({
            "threshold": round(float(t), 2),
            "precision": precision_score(y_te, p, zero_division=0),
            "recall":    recall_score(y_te, p, zero_division=0),
            "f1":        f1_score(y_te, p, zero_division=0),
        })

    return clf, {
        "precision":       precision_score(y_te, y_pred),
        "recall":          recall_score(y_te, y_pred),
        "f1":              f1_score(y_te, y_pred),
        "roc_auc":         roc_auc_score(y_te, y_prob),
        "avg_precision":   average_precision_score(y_te, y_prob),
        "cm":              confusion_matrix(y_te, y_pred).tolist(),
        "fpr":             fpr.tolist(),
        "tpr":             tpr.tolist(),
        "pr_precision":    prec_arr.tolist(),
        "pr_recall":       rec_arr.tolist(),
        "thresh_metrics":  thresh_rows,
        "feat_importance": clf.feature_importances_.tolist(),
        "y_te":            y_te.tolist(),
        "y_prob":          y_prob.tolist(),
    }


def predict(clf, G, threshold: float = 0.5) -> dict:
    """Run inference on a single NetworkX graph."""
    feat = np.array([_graph_to_features(G)])
    prob = clf.predict_proba(feat)[0]
    attack_prob = float(prob[1])
    pred = int(attack_prob >= threshold)
    return {
        "prediction":       pred,
        "label":            "ATTACK" if pred else "BENIGN",
        "attack_prob":      attack_prob,
        "benign_prob":      float(prob[0]),
        "confidence":       attack_prob if pred == 1 else float(prob[0]),
    }
