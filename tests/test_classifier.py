"""
Tests for the demo classifier and feature extraction utilities.
"""
import pytest
import numpy as np
import networkx as nx
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.classifier import _graph_to_features, FEATURE_COLS


# ── Helpers ────────────────────────────────────────────────────────────────

def make_simple_graph(n_pods: int = 3, add_attack_indicators: bool = False) -> nx.DiGraph:
    G = nx.DiGraph()
    for i in range(n_pods):
        pod_id = f"pod:default:app-{i}"
        container_id = f"container:default:app-{i}:python"
        G.add_node(pod_id,
                   type="pod", type_id=0,
                   cpu_usage=10.0 + i,
                   memory_usage=500_000_000.0,
                   network_rx=1_000.0,
                   network_tx=1_000.0,
                   restarts=5 if add_attack_indicators else 0)
        G.add_node(container_id,
                   type="container", type_id=1,
                   cpu_usage=5.0 + i,
                   memory_usage=200_000_000.0,
                   network_rx=500.0,
                   network_tx=500.0,
                   restarts=0)
        G.add_edge(pod_id, container_id, type="contains", type_id=1)
    return G


# ── Tests ──────────────────────────────────────────────────────────────────

class TestFeatureExtraction:
    def test_returns_correct_length(self):
        G = make_simple_graph(3)
        feats = _graph_to_features(G)
        assert len(feats) == len(FEATURE_COLS)

    def test_feature_cols_match(self):
        assert len(FEATURE_COLS) == 17

    def test_num_nodes_correct(self):
        G = make_simple_graph(3)
        feats = _graph_to_features(G)
        idx = FEATURE_COLS.index("num_nodes")
        assert feats[idx] == G.number_of_nodes()

    def test_num_edges_correct(self):
        G = make_simple_graph(3)
        feats = _graph_to_features(G)
        idx = FEATURE_COLS.index("num_edges")
        assert feats[idx] == G.number_of_edges()

    def test_density_in_range(self):
        G = make_simple_graph(4)
        feats = _graph_to_features(G)
        idx = FEATURE_COLS.index("density")
        assert 0.0 <= feats[idx] <= 1.0

    def test_avg_restarts_non_negative(self):
        G = make_simple_graph(3)
        feats = _graph_to_features(G)
        idx = FEATURE_COLS.index("avg_restarts")
        assert feats[idx] >= 0.0

    def test_attack_graph_higher_restarts(self):
        G_benign = make_simple_graph(3, add_attack_indicators=False)
        G_attack  = make_simple_graph(3, add_attack_indicators=True)
        feats_b = _graph_to_features(G_benign)
        feats_a = _graph_to_features(G_attack)
        idx_rst = FEATURE_COLS.index("avg_restarts")
        assert feats_a[idx_rst] > feats_b[idx_rst]

    def test_empty_graph_does_not_crash(self):
        G = nx.DiGraph()
        feats = _graph_to_features(G)
        assert len(feats) == len(FEATURE_COLS)
        assert all(f == 0 or f == 0.0 for f in feats)

    def test_node_type_counts(self):
        G = make_simple_graph(3)
        feats = _graph_to_features(G)
        n_pod       = FEATURE_COLS.index("n_pod")
        n_container = FEATURE_COLS.index("n_container")
        assert feats[n_pod] == 3
        assert feats[n_container] == 3

    def test_features_are_numeric(self):
        G = make_simple_graph(5)
        feats = _graph_to_features(G)
        for f in feats:
            assert isinstance(f, (int, float, np.integer, np.floating))


class TestPredict:
    @pytest.fixture(autouse=True)
    def setup(self):
        """Build a tiny trained classifier for testing."""
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        from utils.classifier import FEATURE_COLS

        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.random((50, len(FEATURE_COLS))), columns=FEATURE_COLS)
        y = pd.Series([0] * 25 + [1] * 25)
        self.clf = RandomForestClassifier(n_estimators=10, random_state=42)
        self.clf.fit(X, y)

    def test_predict_returns_dict(self):
        from utils.classifier import predict
        G = make_simple_graph(3)
        result = predict(self.clf, G)
        assert isinstance(result, dict)

    def test_predict_has_required_keys(self):
        from utils.classifier import predict
        G = make_simple_graph(3)
        result = predict(self.clf, G)
        for key in ("prediction", "label", "attack_prob", "confidence"):
            assert key in result

    def test_predict_prob_in_range(self):
        from utils.classifier import predict
        G = make_simple_graph(3)
        result = predict(self.clf, G)
        assert 0.0 <= result["attack_prob"] <= 1.0

    def test_predict_label_is_string(self):
        from utils.classifier import predict
        G = make_simple_graph(3)
        result = predict(self.clf, G)
        assert result["label"] in ("BENIGN", "ATTACK")

    def test_threshold_affects_prediction(self):
        from utils.classifier import predict
        G = make_simple_graph(3)
        result_low  = predict(self.clf, G, threshold=0.01)
        result_high = predict(self.clf, G, threshold=0.99)
        assert result_low["prediction"]  == 1
        assert result_high["prediction"] == 0
