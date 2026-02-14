"""
Tests for knowledge graph construction pipeline.
"""
import pytest
import networkx as nx
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def minimal_snapshot():
    return {
        "metadata": {"timestamp": "2025-12-19T20:00:00.000000"},
        "metrics": {
            "node_metrics": {
                "node_cpu_seconds": {
                    "data": [
                        {"metric": {"instance": "10.0.0.1:9100"}, "value": [0, "45.2"]},
                        {"metric": {"instance": "10.0.0.2:9100"}, "value": [0, "32.1"]},
                    ]
                },
                "node_memory_used": {"data": []},
                "node_network_receive_bytes": {"data": []},
                "node_network_transmit_bytes": {"data": []},
            },
            "container_metrics": {"container_cpu_usage": {"data": []}},
            "kubernetes_metrics": {
                "pods": [],
                "events": [],
                "kube_pod_container_status_restarts": {"data": []},
            },
        },
        "pod_list": {
            "pods": [
                {
                    "name": "api-backend-abc123",
                    "namespace": "default",
                    "node": "10.0.0.1:9100",
                    "phase": "Running",
                    "ip": "10.1.0.10",
                    "containers": ["python"],
                    "labels": {},
                }
            ]
        },
        "kubernetes_events": {"events": []},
    }


@pytest.fixture
def attack_snapshot(minimal_snapshot):
    """Snapshot with an attack pod in the attack-sim namespace."""
    snap = dict(minimal_snapshot)
    snap["pod_list"] = {
        "pods": [
            {
                "name": "network-scanner-xyz",
                "namespace": "attack-sim",
                "node": "10.0.0.1:9100",
                "phase": "Running",
                "ip": "10.1.0.99",
                "containers": ["kali"],
                "labels": {"attack": "T1046", "mitre": "T1046"},
            }
        ]
    }
    return snap


# ── Tests ──────────────────────────────────────────────────────────────────


class TestGraphBuilder:
    def test_import(self):
        from graph_builder import KubernetesGraphBuilder
        assert KubernetesGraphBuilder is not None

    def test_graph_has_nodes(self, minimal_snapshot, tmp_path):
        from graph_builder import KubernetesGraphBuilder
        builder = KubernetesGraphBuilder(output_dir=str(tmp_path))
        G = builder.build_graph_from_snapshot(minimal_snapshot)
        assert G.number_of_nodes() > 0

    def test_graph_is_directed(self, minimal_snapshot, tmp_path):
        from graph_builder import KubernetesGraphBuilder
        builder = KubernetesGraphBuilder(output_dir=str(tmp_path))
        G = builder.build_graph_from_snapshot(minimal_snapshot)
        assert isinstance(G, nx.DiGraph)

    def test_node_types_present(self, minimal_snapshot, tmp_path):
        from graph_builder import KubernetesGraphBuilder
        builder = KubernetesGraphBuilder(output_dir=str(tmp_path))
        G = builder.build_graph_from_snapshot(minimal_snapshot)
        types = {G.nodes[n]["type"] for n in G.nodes()}
        assert "node" in types or "pod" in types or "container" in types

    def test_benign_detection(self, minimal_snapshot, tmp_path):
        from graph_builder import KubernetesGraphBuilder
        builder = KubernetesGraphBuilder(output_dir=str(tmp_path))
        label, attack_type = builder._detect_attack(minimal_snapshot)
        assert label == 0
        assert attack_type == "benign"

    def test_attack_detection(self, attack_snapshot, tmp_path):
        from graph_builder import KubernetesGraphBuilder
        builder = KubernetesGraphBuilder(output_dir=str(tmp_path))
        label, attack_type = builder._detect_attack(attack_snapshot)
        assert label == 1
        assert "attack" in attack_type.lower()

    def test_pyg_conversion(self, minimal_snapshot, tmp_path):
        """Graph converts to PyG Data without error (requires torch_geometric)."""
        pytest.importorskip("torch_geometric")
        from graph_builder import KubernetesGraphBuilder
        builder = KubernetesGraphBuilder(output_dir=str(tmp_path))
        G = builder.build_graph_from_snapshot(minimal_snapshot)
        data, mapping = builder.convert_to_pyg(G)
        assert data.num_nodes == G.number_of_nodes()
        assert data.x.shape[1] == 6  # 6 node features

    def test_empty_snapshot_does_not_crash(self, tmp_path):
        from graph_builder import KubernetesGraphBuilder
        builder = KubernetesGraphBuilder(output_dir=str(tmp_path))
        empty = {
            "metadata": {"timestamp": "2025-12-19T20:00:00"},
            "metrics": {"node_metrics": {}, "container_metrics": {}, "kubernetes_metrics": {"pods": [], "events": []}},
            "pod_list": {"pods": []},
            "kubernetes_events": {"events": []},
        }
        G = builder.build_graph_from_snapshot(empty)
        assert isinstance(G, nx.DiGraph)
