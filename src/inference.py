#!/usr/bin/env python3
"""
Real-time GNN Threat Detection Inference
Loads the trained model and predicts threats from Kubernetes observability data
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, global_mean_pool
import networkx as nx
import pickle
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging
from loguru import logger

# ==========================================
# MODEL ARCHITECTURE (matches training)
# ==========================================

class ImprovedGraphSAGE(torch.nn.Module):
    """
    Improved GraphSAGE with batch normalization and dropout
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64, output_dim: int = 2):
        super(ImprovedGraphSAGE, self).__init__()

        # Reduce hidden dim to prevent overfitting
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.bn1 = torch.nn.BatchNorm1d(hidden_dim)

        self.conv2 = SAGEConv(hidden_dim, hidden_dim // 2)
        self.bn2 = torch.nn.BatchNorm1d(hidden_dim // 2)

        self.conv3 = SAGEConv(hidden_dim // 2, hidden_dim // 4)
        self.bn3 = torch.nn.BatchNorm1d(hidden_dim // 4)

        # Classifier with stronger regularization
        self.fc1 = torch.nn.Linear(hidden_dim // 4, 32)
        self.dropout = torch.nn.Dropout(0.5)
        self.fc2 = torch.nn.Linear(32, output_dim)

    def forward(self, x, edge_index, batch):
        # First GraphSAGE layer
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)

        # Second GraphSAGE layer
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)

        # Third GraphSAGE layer
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)

        # Global pooling
        x = global_mean_pool(x, batch)

        # Classifier
        x = self.dropout(x)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

# ==========================================
# INFERENCE ENGINE
# ==========================================

class ThreatDetector:
    """
    Real-time threat detection using trained GNN model
    """

    def __init__(self, model_path: str = "./models/best_model_improved.pt",
                 threshold: float = 0.5, device: str = "cpu"):
        self.device = torch.device(device)
        self.threshold = threshold

        # Load model
        self.model = ImprovedGraphSAGE(input_dim=6, hidden_dim=64, output_dim=2)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

        logger.info(f"Loaded threat detection model from {model_path}")
        logger.info(f"Using device: {self.device}, threshold: {self.threshold}")

    def _convert_graph_to_pyg(self, G: nx.Graph) -> torch.Tensor:
        """
        Convert NetworkX graph to PyTorch Geometric format
        """
        from torch_geometric.data import Data

        node_features = []
        node_mapping = {}
        edges = []

        # Extract node features and build mapping
        for idx, (node_id, node_data) in enumerate(G.nodes(data=True)):
            node_mapping[node_id] = idx

            features = [
                float(node_data.get('type_id', 0)),
                float(node_data.get('cpu_usage', 0.0)),
                float(node_data.get('memory_usage', 0.0)),
                float(node_data.get('network_rx', 0.0)),
                float(node_data.get('network_tx', 0.0)),
                float(node_data.get('restarts', 0))
            ]
            node_features.append(features)

        # Extract edges
        for u, v in G.edges():
            if u in node_mapping and v in node_mapping:
                edges.append([node_mapping[u], node_mapping[v]])

        if not edges:
            # Handle graphs with no edges
            edge_index = torch.empty(2, 0, dtype=torch.long)
        else:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

        x = torch.tensor(node_features, dtype=torch.float)
        data = Data(x=x, edge_index=edge_index)

        return data

    def predict_from_graph(self, graph_path: str) -> Dict[str, Any]:
        """
        Predict threat from a single graph file
        """
        try:
            # Load graph
            with open(graph_path, 'rb') as f:
                G = pickle.load(f)

            # Convert to PyG format
            data = self._convert_graph_to_pyg(G)
            data = data.to(self.device)

            # Make prediction
            with torch.no_grad():
                logits = self.model(data.x, data.edge_index, torch.zeros(data.x.size(0), dtype=torch.long, device=self.device))
                probs = F.softmax(logits, dim=1)
                attack_prob = probs[0, 1].item()

            # Apply threshold
            prediction = 1 if attack_prob >= self.threshold else 0
            confidence = attack_prob if prediction == 1 else (1 - attack_prob)

            result = {
                "graph_path": graph_path,
                "prediction": "ATTACK" if prediction == 1 else "BENIGN",
                "attack_probability": attack_prob,
                "confidence": confidence,
                "threshold": self.threshold,
                "graph_stats": {
                    "nodes": len(G.nodes),
                    "edges": len(G.edges)
                }
            }

            return result

        except Exception as e:
            logger.error(f"Failed to predict from {graph_path}: {e}")
            return {
                "graph_path": graph_path,
                "error": str(e),
                "prediction": "UNKNOWN"
            }

    def predict_from_snapshot(self, snapshot_path: str) -> Dict[str, Any]:
        """
        Predict threat from a raw Kubernetes snapshot (build graph first)
        """
        try:
            from graph_builder import GraphBuilder

            # Load snapshot
            with open(snapshot_path) as f:
                snapshot = json.load(f)

            # Build graph
            builder = GraphBuilder()
            G = builder.build_graph(snapshot)

            # Save temporary graph for prediction
            temp_graph_path = f"/tmp/temp_graph_{Path(snapshot_path).stem}.gpickle"
            with open(temp_graph_path, 'wb') as f:
                pickle.dump(G, f)

            # Predict
            result = self.predict_from_graph(temp_graph_path)

            # Clean up
            Path(temp_graph_path).unlink(missing_ok=True)

            # Add snapshot info
            result["snapshot_path"] = snapshot_path
            result["attack_detected"] = builder._detect_attack(snapshot)

            return result

        except Exception as e:
            logger.error(f"Failed to predict from snapshot {snapshot_path}: {e}")
            return {
                "snapshot_path": snapshot_path,
                "error": str(e),
                "prediction": "UNKNOWN"
            }

    def batch_predict(self, graph_dir: str, output_file: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Predict threats from all graphs in a directory
        """
        graph_dir = Path(graph_dir)
        results = []

        logger.info(f"Starting batch prediction on {graph_dir}")

        for graph_file in sorted(graph_dir.glob("*.gpickle")):
            result = self.predict_from_graph(str(graph_file))
            results.append(result)

            # Log progress
            if len(results) % 50 == 0:
                logger.info(f"Processed {len(results)} graphs...")

        logger.info(f"Batch prediction complete: {len(results)} graphs processed")

        # Save results if requested
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
            logger.info(f"Results saved to {output_file}")

        return results

# ==========================================
# COMMAND LINE INTERFACE
# ==========================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="GNN Threat Detection Inference")
    parser.add_argument("--model", default="./models/best_model_improved.pt",
                       help="Path to trained model")
    parser.add_argument("--threshold", type=float, default=0.5,
                       help="Detection threshold (0-1)")
    parser.add_argument("--graph", help="Path to single graph file (.gpickle)")
    parser.add_argument("--snapshot", help="Path to Kubernetes snapshot (.json)")
    parser.add_argument("--batch-dir", help="Directory with graphs for batch prediction")
    parser.add_argument("--output", help="Output file for batch results")
    parser.add_argument("--device", default="cpu", help="Device (cpu/cuda)")

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(level=logging.INFO)

    # Initialize detector
    detector = ThreatDetector(
        model_path=args.model,
        threshold=args.threshold,
        device=args.device
    )

    if args.graph:
        # Single graph prediction
        result = detector.predict_from_graph(args.graph)
        print(json.dumps(result, indent=2))

    elif args.snapshot:
        # Snapshot prediction
        result = detector.predict_from_snapshot(args.snapshot)
        print(json.dumps(result, indent=2))

    elif args.batch_dir:
        # Batch prediction
        results = detector.batch_predict(args.batch_dir, args.output)

        # Summary
        attacks = sum(1 for r in results if r.get("prediction") == "ATTACK")
        total = len(results)
        print(f"\nBatch Prediction Summary:")
        print(f"Total graphs: {total}")
        print(f"Detected attacks: {attacks}")
        print(f"Attack rate: {attacks/total*100:.1f}%")

    else:
        parser.print_help()

if __name__ == "__main__":
    main()