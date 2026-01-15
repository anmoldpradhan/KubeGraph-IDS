#!/usr/bin/env python3
"""
Graph Construction Pipeline for GNN-based Threat Detection

Converts observability data (metrics, logs, events) into knowledge graphs
Implements methodology from Research Proposal Section 5.3
"""

import json
import networkx as nx
import torch
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any
from loguru import logger
import numpy as np
import pandas as pd
import pickle


class KubernetesGraphBuilder:
    """
    Builds knowledge graphs from Kubernetes observability data
    
    Graph Structure (as per proposal):
    - Nodes: Containers, Processes, Network Endpoints, Services, Nodes
    - Edges: spawns, communicates, accesses, deploys
    - Features: CPU, memory, network metrics
    """
    
    def __init__(self, output_dir: str = "./data/graphs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.add("logs/graph_construction.log", rotation="50 MB")
        logger.info("Graph Builder initialized")
        
        # Node type encoding
        self.node_types = {
            'pod': 0,
            'container': 1,
            'node': 2,
            'service': 3,
            'deployment': 4,
            'process': 5
        }
        
        # Edge type encoding
        self.edge_types = {
            'runs_on': 0,        # pod runs on node
            'contains': 1,       # pod contains container
            'communicates': 2,   # pod/service communication
            'exposes': 3,        # service exposes deployment
            'manages': 4,        # deployment manages pod
            'spawns': 5          # process spawns process
        }
    
    # ==========================================
    # MAIN GRAPH CONSTRUCTION
    # ==========================================
    
    def build_graph_from_snapshot(self, snapshot: Dict[str, Any]) -> nx.DiGraph:
        """
        Build complete knowledge graph from observability snapshot
        """
        logger.info("Building knowledge graph from snapshot...")
        
        G = nx.DiGraph()
        
        # Extract timestamp for temporal tracking
        timestamp = snapshot['metadata']['timestamp']
        
        # Build graph components
        self._add_node_entities(G, snapshot, timestamp)
        self._add_pod_entities(G, snapshot, timestamp)
        self._add_relationships(G, snapshot, timestamp)
        self._add_metrics_as_features(G, snapshot)
        
        # Add graph-level metadata
        G.graph['timestamp'] = timestamp
        G.graph['node_count'] = G.number_of_nodes()
        G.graph['edge_count'] = G.number_of_edges()
        
        logger.info(f"Graph constructed: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        
        return G
    
    def _detect_attack(self, snapshot: Dict[str, Any]) -> tuple[int, str]:
        """
        Detect if snapshot contains attack indicators
        Returns: (label, attack_type)
        """
        attack_indicators = []
        
        # Check kubernetes_metrics pods
        kubernetes_metrics = snapshot.get('metrics', {}).get('kubernetes_metrics', {})
        pods = kubernetes_metrics.get('pods', [])
        logger.info(f"Checking kubernetes_metrics.pods: {len(pods)} pods found")
        
        for pod in pods:
            namespace = pod.get('namespace', '')
            pod_name = pod.get('name', '')
            
            # Check for attack namespace
            if namespace == 'attack-sim':
                attack_indicators.append(f"attack-namespace:{namespace}")
                logger.info(f"Detected attack pod: {pod_name} in namespace {namespace}")
            
            # Check for attack pod names
            attack_pod_patterns = [
                '-attack', 'cryptominer', 'dos-attack', 'escape-attack', 
                'exfil-attack', 'lateral-attack', 'privileged-attack'
            ]
            
            for pattern in attack_pod_patterns:
                if pattern in pod_name:
                    attack_indicators.append(f"attack-pod:{pod_name}")
                    logger.info(f"Detected attack pod pattern: {pattern} in {pod_name}")
        
        # Check pod_list (this is where attack pods are stored)
        pod_list = snapshot.get('pod_list', {}).get('pods', [])
        logger.info(f"Checking pod_list.pods: {len(pod_list)} pods found")
        
        for pod in pod_list:
            namespace = pod.get('namespace', '')
            pod_name = pod.get('name', '')
            labels = pod.get('labels', {})
            
            logger.debug(f"Checking pod: {pod_name} in namespace {namespace} with labels {labels}")
            
            # Check for attack namespace
            if namespace in ['attack-sim', 'attack-lab']:
                attack_indicators.append(f"attack-namespace:{namespace}")
                logger.info(f"Detected attack pod in pod_list: {pod_name} in namespace {namespace}")
            
            # Check for attack labels
            if 'attack' in labels:
                attack_type = labels.get('attack', 'unknown')
                attack_indicators.append(f"attack-label:{attack_type}")
                logger.info(f"Detected attack pod by label: {pod_name} has attack={attack_type}")
            
            # Check for MITRE labels (indicates attack)
            if 'mitre' in labels:
                mitre_id = labels.get('mitre', 'unknown')
                attack_indicators.append(f"mitre-attack:{mitre_id}")
                logger.info(f"Detected attack pod by MITRE: {pod_name} has mitre={mitre_id}")
            
            # Check for attack pod names
            attack_pod_patterns = [
                '-attack', 'cryptominer', 'dos-attack', 'escape-attack', 
                'exfil-attack', 'lateral-attack', 'privileged-attack',
                'exploitation', 'network-scanner'  # Add specific attack pod names
            ]
            
            for pattern in attack_pod_patterns:
                if pattern in pod_name:
                    attack_indicators.append(f"attack-pod:{pod_name}")
                    logger.info(f"Detected attack pod pattern in pod_list: {pattern} in {pod_name}")
        
        # Check for attack events
        events = kubernetes_metrics.get('events', [])
        logger.info(f"Checking events: {len(events)} events found")
        for event in events:
            message = event.get('message', '').lower()
            involved_object = event.get('involvedObject', {})
            pod_name = involved_object.get('name', '')
            namespace = involved_object.get('namespace', '')
            
            # Attack-related event messages
            attack_keywords = ['attack', 'malicious', 'suspicious', 'intrusion', 'breach']
            if any(keyword in message for keyword in attack_keywords):
                attack_indicators.append(f"attack-event:{message[:50]}...")
                logger.info(f"Detected attack event: {message[:50]}...")
            
            # Attack pod events
            if namespace == 'attack-sim' or any(pattern in pod_name for pattern in ['-attack', 'cryptominer']):
                attack_indicators.append(f"attack-pod-event:{pod_name}")
                logger.info(f"Detected attack pod event: {pod_name} in {namespace}")
        
        logger.info(f"Attack indicators found: {len(attack_indicators)} - {attack_indicators}")
        
        if attack_indicators:
            attack_type = attack_indicators[0]  # Use first indicator as type
            logger.info(f"Snapshot classified as ATTACK: {attack_type}")
            return 1, attack_type
        
        logger.info("Snapshot classified as BENIGN")
        return 0, "benign"
    
    def _add_node_entities(self, G: nx.DiGraph, snapshot: Dict, timestamp: str):
        """Add Kubernetes nodes as graph nodes"""
        
        # Extract node info from metrics
        node_metrics = snapshot.get('metrics', {}).get('node_metrics', {})
        
        if not node_metrics:
            logger.warning("No node metrics found")
            return
        
        # Get unique node instances
        nodes_seen = set()
        
        for metric_name, metric_data in node_metrics.items():
            if not isinstance(metric_data, dict) or 'data' not in metric_data:
                continue
            
            for data_point in metric_data['data']:
                metric_labels = data_point.get('metric', {})
                instance = metric_labels.get('instance', '')
                
                if instance and instance not in nodes_seen:
                    node_id = f"node:{instance}"
                    
                    G.add_node(
                        node_id,
                        type='node',
                        type_id=self.node_types['node'],
                        instance=instance,
                        timestamp=timestamp,
                        # Initialize feature placeholders
                        cpu_usage=0.0,
                        memory_usage=0.0,
                        network_rx=0.0,
                        network_tx=0.0
                    )
                    
                    nodes_seen.add(instance)
        
        logger.info(f"  Added {len(nodes_seen)} Kubernetes nodes")
    
    def _add_pod_entities(self, G: nx.DiGraph, snapshot: Dict, timestamp: str):
        """Add pods, containers, and deployments"""
        
        pod_list = snapshot.get('pod_list', {}).get('pods', [])
        
        for pod in pod_list:
            pod_name = pod.get('name')
            namespace = pod.get('namespace', 'default')
            node_name = pod.get('node')
            phase = pod.get('phase', 'Unknown')
            pod_ip = pod.get('ip', 'unknown')
            
            if not pod_name:
                continue
            
            pod_id = f"pod:{namespace}:{pod_name}"
            
            # Add pod node
            G.add_node(
                pod_id,
                type='pod',
                type_id=self.node_types['pod'],
                name=pod_name,
                namespace=namespace,
                phase=phase,
                ip=pod_ip,
                timestamp=timestamp,
                # Feature placeholders
                cpu_usage=0.0,
                memory_usage=0.0,
                restarts=0
            )
            
            # Add edge: pod runs on node
            if node_name:
                node_id = self._find_node_id(G, node_name)
                if node_id:
                    G.add_edge(
                        pod_id,
                        node_id,
                        type='runs_on',
                        type_id=self.edge_types['runs_on'],
                        timestamp=timestamp
                    )
            
            # Add containers
            containers = pod.get('containers', [])
            for container_name in containers:
                container_id = f"container:{namespace}:{pod_name}:{container_name}"
                
                G.add_node(
                    container_id,
                    type='container',
                    type_id=self.node_types['container'],
                    name=container_name,
                    pod=pod_name,
                    namespace=namespace,
                    timestamp=timestamp,
                    cpu_usage=0.0,
                    memory_usage=0.0
                )
                
                # Edge: pod contains container
                G.add_edge(
                    pod_id,
                    container_id,
                    type='contains',
                    type_id=self.edge_types['contains'],
                    timestamp=timestamp
                )
        
        logger.info(f"  Added {len(pod_list)} pods with containers")
    
    def _add_relationships(self, G: nx.DiGraph, snapshot: Dict, timestamp: str):
        """Add communication edges between pods/services"""
        
        k8s_events = snapshot.get('kubernetes_events', {}).get('events', [])
        
        # Parse events for relationships
        for event in k8s_events:
            involved_obj = event.get('involvedObject', {})
            obj_kind = involved_obj.get('kind')
            obj_name = involved_obj.get('name')
            namespace = involved_obj.get('namespace', 'default')
            
            if obj_kind == 'Pod':
                pod_id = f"pod:{namespace}:{obj_name}"
                
                # Check if this is a communication event
                message = event.get('message', '').lower()
                
                # Example: detect pod-to-pod communication
                if 'connect' in message or 'communication' in message:
                    # Parse target from message (simplified - enhance with regex)
                    # This is a placeholder - real implementation would parse logs
                    pass
        
        logger.info(f"  Added relationship edges from events")
    
    def _add_metrics_as_features(self, G: nx.DiGraph, snapshot: Dict):
        """
        Populate node features with metric values
        This is CRITICAL for GNN training
        """
        
        metrics = snapshot.get('metrics', {})
        
        # Update node features from node metrics
        node_metrics = metrics.get('node_metrics', {})
        self._update_node_features_from_metrics(G, node_metrics)
        
        # Update container features from container metrics
        container_metrics = metrics.get('container_metrics', {})
        self._update_container_features_from_metrics(G, container_metrics)
        
        # Update pod features from Kubernetes metrics
        k8s_metrics = metrics.get('kubernetes_metrics', {})
        self._update_pod_features_from_k8s_metrics(G, k8s_metrics)
        
        logger.info("  Features populated from metrics")
    
    def _update_node_features_from_metrics(self, G: nx.DiGraph, node_metrics: Dict):
        """Update node features with actual metric values"""
        
        # CPU usage
        cpu_data = node_metrics.get('node_cpu_seconds', {}).get('data', [])
        for data_point in cpu_data:
            instance = data_point['metric'].get('instance', '')
            value = float(data_point['value'][1])
            
            node_id = f"node:{instance}"
            if G.has_node(node_id):
                G.nodes[node_id]['cpu_usage'] = value
        
        # Memory usage
        memory_data = node_metrics.get('node_memory_used', {}).get('data', [])
        for data_point in memory_data:
            instance = data_point['metric'].get('instance', '')
            value = float(data_point['value'][1])
            
            node_id = f"node:{instance}"
            if G.has_node(node_id):
                G.nodes[node_id]['memory_usage'] = value
        
        # Network RX
        net_rx_data = node_metrics.get('node_network_receive_bytes', {}).get('data', [])
        for data_point in net_rx_data:
            instance = data_point['metric'].get('instance', '')
            value = float(data_point['value'][1])
            
            node_id = f"node:{instance}"
            if G.has_node(node_id):
                G.nodes[node_id]['network_rx'] = value
        
        # Network TX
        net_tx_data = node_metrics.get('node_network_transmit_bytes', {}).get('data', [])
        for data_point in net_tx_data:
            instance = data_point['metric'].get('instance', '')
            value = float(data_point['value'][1])
            
            node_id = f"node:{instance}"
            if G.has_node(node_id):
                G.nodes[node_id]['network_tx'] = value
    
    def _update_container_features_from_metrics(self, G: nx.DiGraph, container_metrics: Dict):
        """Update container features"""
        
        cpu_data = container_metrics.get('container_cpu_usage', {}).get('data', [])
        
        for data_point in cpu_data:
            metric_labels = data_point.get('metric', {})
            namespace = metric_labels.get('namespace', '')
            pod_name = metric_labels.get('pod', '')
            container_name = metric_labels.get('name', '')
            value = float(data_point['value'][1])
            
            if namespace and pod_name and container_name:
                container_id = f"container:{namespace}:{pod_name}:{container_name}"
                if G.has_node(container_id):
                    G.nodes[container_id]['cpu_usage'] = value
    
    def _update_pod_features_from_k8s_metrics(self, G: nx.DiGraph, k8s_metrics: Dict):
        """Update pod features from kube-state-metrics"""
        
        restart_data = k8s_metrics.get('kube_pod_container_status_restarts', {}).get('data', [])
        
        for data_point in restart_data:
            metric_labels = data_point.get('metric', {})
            namespace = metric_labels.get('namespace', '')
            pod_name = metric_labels.get('pod', '')
            restarts = int(float(data_point['value'][1]))
            
            if namespace and pod_name:
                pod_id = f"pod:{namespace}:{pod_name}"
                if G.has_node(pod_id):
                    G.nodes[pod_id]['restarts'] = restarts
    
    def _find_node_id(self, G: nx.DiGraph, node_name: str) -> str:
        """Find node ID containing node_name"""
        for node_id in G.nodes():
            if G.nodes[node_id].get('type') == 'node':
                instance = G.nodes[node_id].get('instance', '')
                if node_name in instance or instance in node_name:
                    return node_id
        return None
    
    # ==========================================
    # CONVERT TO PYTORCH GEOMETRIC
    # ==========================================
    
    def convert_to_pyg(self, G: nx.DiGraph) -> Data:
        """
        Convert NetworkX graph to PyTorch Geometric Data object
        This is what your GNN model will consume
        """
        logger.info("Converting graph to PyTorch Geometric format...")
        
        # Create node feature matrix
        node_features = []
        node_mapping = {}
        
        for idx, (node_id, node_data) in enumerate(G.nodes(data=True)):
            node_mapping[node_id] = idx
            
            # Extract features (customize based on node type)
            features = [
                node_data.get('type_id', 0),
                node_data.get('cpu_usage', 0.0),
                node_data.get('memory_usage', 0.0),
                node_data.get('network_rx', 0.0),
                node_data.get('network_tx', 0.0),
                node_data.get('restarts', 0)
            ]
            
            node_features.append(features)
        
        # Convert to tensor
        x = torch.tensor(node_features, dtype=torch.float)
        
        # Create edge index and edge attributes
        edge_list = []
        edge_attrs = []
        
        for source, target, edge_data in G.edges(data=True):
            source_idx = node_mapping[source]
            target_idx = node_mapping[target]
            
            edge_list.append([source_idx, target_idx])
            edge_attrs.append(edge_data.get('type_id', 0))
        
        if edge_list:
            edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.long)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0,), dtype=torch.long)
        
        # Create PyG Data object
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            num_nodes=len(node_mapping)
        )
        
        logger.info(f"PyG Data: {data.num_nodes} nodes, {data.num_edges} edges, {x.shape[1]} features")
        
        return data, node_mapping
    
    # ==========================================
    # SAVE & LOAD
    # ==========================================
    
    def save_graph(self, G: nx.DiGraph, filename: str, snapshot: Dict[str, Any]):
        """Save graph in multiple formats"""
        base_path = self.output_dir / filename
        
        # Clean graph for GraphML serialization (convert all attributes to strings)
        G_clean = G.copy()
        for node_id, node_data in G_clean.nodes(data=True):
            for key, value in list(node_data.items()):
                if value is None:
                    G_clean.nodes[node_id][key] = "None"
                elif not isinstance(value, (str, int, float, bool)):
                    G_clean.nodes[node_id][key] = str(value)
        
        for u, v, edge_data in G_clean.edges(data=True):
            for key, value in list(edge_data.items()):
                if value is None:
                    G_clean.edges[u, v][key] = "None"
                elif not isinstance(value, (str, int, float, bool)):
                    G_clean.edges[u, v][key] = str(value)
        
        # Save as GraphML (human-readable)
        nx.write_graphml(G_clean, f"{base_path}.graphml")
        
        # Save as pickle (fast loading) - use original graph
        with open(f"{base_path}.gpickle", 'wb') as f:
            pickle.dump(G, f)
        
        # Build node/edge type counts and convert numpy types to native Python ints
        node_type_counts = pd.Series([G.nodes[n]['type'] for n in G.nodes()]).value_counts().to_dict()
        edge_type_counts = pd.Series([G.edges[e]['type'] for e in G.edges()]).value_counts().to_dict()

        # Ensure all counts are native Python ints for JSON serialization
        node_type_counts = {str(k): int(v) for k, v in node_type_counts.items()}
        edge_type_counts = {str(k): int(v) for k, v in edge_type_counts.items()}

        # Detect attacks
        label, attack_type = self._detect_attack(snapshot)
        
        stats = {
            'timestamp': G.graph.get('timestamp'),
            'nodes': int(G.number_of_nodes()),
            'edges': int(G.number_of_edges()),
            'node_types': node_type_counts,
            'edge_types': edge_type_counts,
            'label': label,  # 0=benign, 1=attack
            'attack_type': attack_type
        }
        
        with open(f"{base_path}_stats.json", 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info(f"Graph saved: {base_path}")
    
    def load_graph(self, filename: str) -> nx.DiGraph:
        """Load graph from pickle"""
        path = self.output_dir / f"{filename}.gpickle"
        with open(path, 'rb') as f:
            G = pickle.load(f)
        logger.info(f"Graph loaded successfully from {path}")
        return G
    
    # ==========================================
    # BATCH PROCESSING
    # ==========================================
    
    def process_snapshot_directory(self, snapshot_dir: str, max_snapshots: int = None):
        """
        Process all snapshots in a directory and build graphs
        """
        snapshot_dir = Path(snapshot_dir)
        snapshot_files = sorted(snapshot_dir.glob("snapshot_*.json"))
        
        if max_snapshots:
            snapshot_files = snapshot_files[:max_snapshots]
        
        logger.info(f"Processing {len(snapshot_files)} snapshots...")
        
        graphs = []
        
        for snapshot_file in snapshot_files:
            logger.info(f"Processing {snapshot_file.name}...")
            
            with open(snapshot_file) as f:
                snapshot = json.load(f)
            
            # Build graph
            G = self.build_graph_from_snapshot(snapshot)
            
            # Save graph
            timestamp = datetime.fromisoformat(snapshot['metadata']['timestamp'])
            filename = f"graph_{timestamp.strftime('%Y%m%d_%H%M%S')}"
            self.save_graph(G, filename, snapshot)
            
            graphs.append(G)
        
        logger.info(f"Processed {len(graphs)} graphs successfully")
        
        return graphs


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():
    """Process collected snapshots into graphs"""
    
    print("=" * 60)
    print("Knowledge Graph Construction Pipeline")
    print("=" * 60)
    
    # Initialize builder
    builder = KubernetesGraphBuilder(output_dir="./data/graphs")
    
    # Process snapshots
    snapshot_dir = "./data/fixed"  # or "./data/observability"
    
    print(f"\nProcessing snapshots from: {snapshot_dir}")
    print("This will create graph files for GNN training")
    print()
    
    graphs = builder.process_snapshot_directory(snapshot_dir, max_snapshots=None)
    
    print()
    print("=" * 60)
    print("Graph Construction Complete!")
    print("=" * 60)
    print(f"Created {len(graphs)} knowledge graphs")
    print(f"Output directory: ./data/graphs")
    print()
    print("Next steps:")
    print("  1. Visualize graphs: python scripts/visualize_graph.py")
    print("  2. Train GNN model: python scripts/train_gnn.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
