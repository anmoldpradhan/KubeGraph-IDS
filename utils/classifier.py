import pickle
import numpy as np
import pandas as pd
import networkx as nx
import streamlit as st
from collections import Counter
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    precision_recall_curve, average_precision_score,
)

CHECKPOINT_PATH = Path(__file__).parent.parent.parent / \
    "05_Model_Development" / "Checkpoints" / "best_model_improved.pt"

FEATURE_COLS = [
    "num_nodes", "num_edges", "density",
    "avg_cpu", "max_cpu",
    "avg_mem", "max_mem",
    "avg_rx",  "max_rx",
    "avg_tx",  "max_tx",
    "avg_restarts", "max_restarts",
    "n_pod", "n_container", "n_k8s_node", "n_service",
]


# ── GAT model definition (matches saved checkpoint exactly) ───────────────

def _build_gat_model():
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import GATConv, global_mean_pool

    class _GAT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = GATConv(6,   64, heads=8, concat=True)
            self.bn1   = torch.nn.BatchNorm1d(512)
            self.conv2 = GATConv(512, 32, heads=4, concat=True)
            self.bn2   = torch.nn.BatchNorm1d(128)
            self.conv3 = GATConv(128, 16, heads=1, concat=False)
            self.bn3   = torch.nn.BatchNorm1d(16)
            self.fc1   = torch.nn.Linear(16, 32)
            self.fc2   = torch.nn.Linear(32, 2)
            self.drop  = torch.nn.Dropout(0.6)

        def forward(self, x, edge_index, batch):
            x = F.relu(self.bn1(self.conv1(x, edge_index))); x = self.drop(x)
            x = F.relu(self.bn2(self.conv2(x, edge_index))); x = self.drop(x)
            x = F.relu(self.bn3(self.conv3(x, edge_index)))
            x = global_mean_pool(x, batch)
            x = F.relu(self.fc1(x)); x = self.drop(x)
            return self.fc2(x)

    return _GAT()


@st.cache_resource(show_spinner=False)
def load_gat_model():
    """Load real GAT model from checkpoint. Returns (model, True) or (None, False)."""
    try:
        import torch
        model = _build_gat_model()
        state = torch.load(str(CHECKPOINT_PATH), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        return model, True
    except Exception as e:
        return None, False


def _graph_to_pyg(G):
    """Convert NetworkX graph to PyG tensors (x, edge_index, batch)."""
    import torch
    node_feats, mapping = [], {}
    for i, (nid, nd) in enumerate(G.nodes(data=True)):
        mapping[nid] = i
        node_feats.append([
            float(nd.get("type_id",      0)),
            float(nd.get("cpu_usage",    0)),
            float(nd.get("memory_usage", 0)),
            float(nd.get("network_rx",   0)),
            float(nd.get("network_tx",   0)),
            float(nd.get("restarts",     0)),
        ])
    x = torch.tensor(node_feats, dtype=torch.float)
    edges = [[mapping[u], mapping[v]] for u, v in G.edges() if u in mapping and v in mapping]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() \
        if edges else torch.empty((2, 0), dtype=torch.long)
    batch = torch.zeros(x.size(0), dtype=torch.long)
    return x, edge_index, batch


# ── Feature extraction (for RF fallback + Model Performance tab) ──────────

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
    rows, labels = [], []
    for _, row in df.iterrows():
        try:
            G = pickle.load(open(row["pickle_path"], "rb"))
            rows.append(_graph_to_features(G))
            labels.append(int(row["label"]))
        except Exception:
            pass
    return pd.DataFrame(rows, columns=FEATURE_COLS), pd.Series(labels, name="label")


@st.cache_resource(show_spinner=False)
def train_classifier(_X, _y):
    """Train RandomForest (used for Model Performance comparison tab)."""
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
    fpr, tpr, _      = roc_curve(y_te, y_prob)
    prec_arr, rec_arr, _ = precision_recall_curve(y_te, y_prob)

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


# ── Unified predict — GAT first, RF fallback ──────────────────────────────

def predict(clf, G, threshold: float = 0.5) -> dict:
    """
    Run inference on a single NetworkX graph.
    Uses real GAT model if checkpoint is available, else falls back to RandomForest.
    """
    gat_model, gat_ok = load_gat_model()

    if gat_ok:
        import torch
        import torch.nn.functional as F
        x, edge_index, batch = _graph_to_pyg(G)
        with torch.no_grad():
            logits = gat_model(x, edge_index, batch)
            probs  = F.softmax(logits, dim=1)[0]
        attack_prob = float(probs[1])
        model_name  = "GAT (real model)"
    else:
        feat        = np.array([_graph_to_features(G)])
        proba       = clf.predict_proba(feat)[0]
        attack_prob = float(proba[1])
        model_name  = "RandomForest (fallback)"

    pred = int(attack_prob >= threshold)
    return {
        "prediction":  pred,
        "label":       "ATTACK" if pred else "BENIGN",
        "attack_prob": attack_prob,
        "benign_prob": 1.0 - attack_prob,
        "confidence":  attack_prob if pred == 1 else (1.0 - attack_prob),
        "model":       model_name,
        "gat_active":  gat_ok,
    }
