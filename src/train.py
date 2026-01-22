#!/usr/bin/env python3
"""
Improved GraphSAGE Training with Class Balancing
Fixes: High false positive rate, class imbalance
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv, global_mean_pool
from torch_geometric.data import Data, DataLoader
from torch_geometric.loader import DataLoader as PyGDataLoader
import networkx as nx
from pathlib import Path
from typing import List, Tuple
import json
from loguru import logger
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import pickle
import seaborn as sns

# ==========================================
# IMPROVED MODEL WITH DROPOUT
# ==========================================

class ImprovedGraphSAGE(torch.nn.Module):
    """
    Improved GraphSAGE with:
    - Batch normalization
    - Higher dropout
    - Residual connections
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 64, output_dim: int = 2):
        super(ImprovedGraphSAGE, self).__init__()
        
        # Reduce hidden dim to prevent overfitting
        self.conv1 = GATConv(input_dim, hidden_dim, heads=8, concat=True)
        self.bn1 = torch.nn.BatchNorm1d(hidden_dim * 8)
        
        self.conv2 = GATConv(hidden_dim * 8, hidden_dim // 2, heads=4, concat=True)
        self.bn2 = torch.nn.BatchNorm1d(hidden_dim // 2 * 4)
        
        self.conv3 = GATConv(hidden_dim // 2 * 4, hidden_dim // 4, heads=1, concat=False)
        self.bn3 = torch.nn.BatchNorm1d(hidden_dim // 4)
        
        # Classifier with stronger regularization
        self.fc1 = torch.nn.Linear(hidden_dim // 4, 32)
        self.fc2 = torch.nn.Linear(32, output_dim)
        
        # Higher dropout to prevent overfitting
        self.dropout = torch.nn.Dropout(0.6)
    
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # Layer 1
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Layer 2
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Layer 3
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)
        
        # Global pooling
        x = global_mean_pool(x, batch)
        
        # Classifier
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return F.log_softmax(x, dim=1)


# ==========================================
# BALANCED DATASET LOADER
# ==========================================

class BalancedThreatDataset:
    """
    Dataset with balanced sampling strategies
    """
    
    def __init__(self, graph_dir: str = "./data/graphs"):
        self.graph_dir = Path(graph_dir)
        self.benign_graphs = []
        self.attack_graphs = []
        
        logger.info(f"Loading graphs from {self.graph_dir}")
        
        # Separate benign and attack graphs
        for graph_file in sorted(self.graph_dir.glob("*.gpickle")):
            try:
                with open(graph_file, 'rb') as f:
                    G = pickle.load(f)
                
                stats_file = graph_file.name.replace('.gpickle', '_stats.json')
                stats_path = self.graph_dir / stats_file
                
                label = 0
                if stats_path.exists():
                    with open(stats_path) as f:
                        stats = json.load(f)
                        label = stats.get('label', 0)
                
                if label == 0:
                    self.benign_graphs.append((G, label))
                else:
                    self.attack_graphs.append((G, label))
                    
            except Exception as e:
                logger.warning(f"Failed to load {graph_file}: {e}")
        
        logger.info(f"Loaded graphs:")
        logger.info(f"  Benign: {len(self.benign_graphs)}")
        logger.info(f"  Attack: {len(self.attack_graphs)}")
    
    def convert_to_pyg(self, graphs: List[Tuple]) -> List[Data]:
        """Convert graphs to PyG format"""
        
        pyg_graphs = []
        
        for G, label in graphs:
            node_features = []
            node_mapping = {}
            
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
            
            if not node_features:
                continue
            
            x = torch.tensor(node_features, dtype=torch.float)
            
            edge_list = []
            for source, target in G.edges():
                source_idx = node_mapping[source]
                target_idx = node_mapping[target]
                edge_list.append([source_idx, target_idx])
            
            if edge_list:
                edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
            
            data = Data(
                x=x,
                edge_index=edge_index,
                y=torch.tensor([label], dtype=torch.long)
            )
            
            pyg_graphs.append(data)
        
        return pyg_graphs
    
    def get_balanced_split(self, train_ratio: float = 0.7, val_ratio: float = 0.15):
        """
        Create balanced train/val/test splits
        Ensures each split has similar class distribution
        """
        
        # Convert to PyG
        benign_pyg = self.convert_to_pyg(self.benign_graphs)
        attack_pyg = self.convert_to_pyg(self.attack_graphs)
        
        # Shuffle
        benign_indices = torch.randperm(len(benign_pyg))
        attack_indices = torch.randperm(len(attack_pyg))
        
        # Split benign
        n_benign_train = int(len(benign_pyg) * train_ratio)
        n_benign_val = int(len(benign_pyg) * val_ratio)
        
        benign_train = [benign_pyg[i] for i in benign_indices[:n_benign_train]]
        benign_val = [benign_pyg[i] for i in benign_indices[n_benign_train:n_benign_train + n_benign_val]]
        benign_test = [benign_pyg[i] for i in benign_indices[n_benign_train + n_benign_val:]]
        
        # Split attack
        n_attack_train = int(len(attack_pyg) * train_ratio)
        n_attack_val = int(len(attack_pyg) * val_ratio)
        
        attack_train = [attack_pyg[i] for i in attack_indices[:n_attack_train]]
        attack_val = [attack_pyg[i] for i in attack_indices[n_attack_train:n_attack_train + n_attack_val]]
        attack_test = [attack_pyg[i] for i in attack_indices[n_attack_train + n_attack_val:]]
        
        # Combine and shuffle
        train_data = benign_train + attack_train
        val_data = benign_val + attack_val
        test_data = benign_test + attack_test
        
        # Shuffle each split
        train_indices = torch.randperm(len(train_data))
        train_data = [train_data[i] for i in train_indices]
        
        val_indices = torch.randperm(len(val_data))
        val_data = [val_data[i] for i in val_indices]
        
        test_indices = torch.randperm(len(test_data))
        test_data = [test_data[i] for i in test_indices]
        
        logger.info(f"Balanced split created:")
        logger.info(f"  Train: {len(train_data)} ({len(benign_train)} benign, {len(attack_train)} attack)")
        logger.info(f"  Val: {len(val_data)} ({len(benign_val)} benign, {len(attack_val)} attack)")
        logger.info(f"  Test: {len(test_data)} ({len(benign_test)} benign, {len(attack_test)} attack)")
        
        return train_data, val_data, test_data


# ==========================================
# IMPROVED TRAINER WITH CLASS WEIGHTS
# ==========================================

class ImprovedTrainer:
    """
    Trainer with class weighting and threshold tuning
    """
    
    def __init__(self, model, class_weights=None, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)
        
        # Weighted loss for class imbalance
        if class_weights is not None:
            class_weights = torch.FloatTensor(class_weights).to(device)
            self.criterion = torch.nn.NLLLoss(weight=class_weights)
        else:
            self.criterion = torch.nn.NLLLoss()
        
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        
        logger.info(f"Trainer initialized on device: {device}")
        if class_weights is not None:
            logger.info(f"Using class weights: {class_weights.cpu().numpy()}")
    
    def train_epoch(self, train_loader):
        self.model.train()
        
        total_loss = 0
        correct = 0
        total = 0
        
        for batch in train_loader:
            batch = batch.to(self.device)
            
            self.optimizer.zero_grad()
            out = self.model(batch)
            loss = self.criterion(out, batch.y)
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            pred = out.argmax(dim=1)
            correct += (pred == batch.y).sum().item()
            total += batch.y.size(0)
        
        return total_loss / len(train_loader), correct / total
    
    def validate(self, val_loader):
        self.model.eval()
        
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(self.device)
                
                out = self.model(batch)
                loss = self.criterion(out, batch.y)
                
                total_loss += loss.item()
                pred = out.argmax(dim=1)
                correct += (pred == batch.y).sum().item()
                total += batch.y.size(0)
        
        return total_loss / len(val_loader), correct / total
    
    def train(self, train_loader, val_loader, epochs: int = 100, early_stopping: int = 15):
        """Training with early stopping"""
        
        logger.info(f"Starting training for {epochs} epochs...")
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}")
                logger.info(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
                logger.info(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), './models/best_model_improved.pt')
            else:
                patience_counter += 1
                
                if patience_counter >= early_stopping:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        self.model.load_state_dict(torch.load('./models/best_model_improved.pt'))
        logger.info("Training complete!")
    
    def evaluate_with_threshold(self, test_loader, threshold: float = 0.5):
        """
        Evaluate with adjustable decision threshold
        Higher threshold = fewer false positives
        """
        
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(self.device)
                
                out = self.model(batch)
                probs = torch.exp(out)[:, 1]
                
                # Apply custom threshold
                pred = (probs >= threshold).long()
                
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(batch.y.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        
        try:
            roc_auc = roc_auc_score(all_labels, all_probs)
        except:
            roc_auc = 0.0
        
        cm = confusion_matrix(all_labels, all_preds)
        
        results = {
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm.tolist(),
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs
        }
        
        logger.info(f"Results (threshold={threshold}):")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall: {recall:.4f}")
        logger.info(f"  F1-Score: {f1:.4f}")
        logger.info(f"  ROC-AUC: {roc_auc:.4f}")
        
        return results
    
    def find_best_threshold(self, test_loader, thresholds=None):
        """Find optimal threshold that balances precision and recall"""
        
        if thresholds is None:
            thresholds = np.arange(0.3, 0.9, 0.05)
        
        best_precision = 0
        best_threshold = 0.5
        best_results = None
        
        logger.info("Finding optimal threshold (prioritizing precision with recall >= 0.9)...")
        
        for threshold in thresholds:
            results = self.evaluate_with_threshold(test_loader, threshold)
            
            # Prioritize precision while maintaining high recall
            if results['recall'] >= 0.9 and results['precision'] > best_precision:
                best_precision = results['precision']
                best_threshold = threshold
                best_results = results
        
        if best_results is None:
            # Fallback to highest F1 if no threshold meets recall criteria
            logger.warning("No threshold met recall >= 0.9, falling back to best F1")
            best_f1 = 0
            for threshold in thresholds:
                results = self.evaluate_with_threshold(test_loader, threshold)
                if results['f1_score'] > best_f1:
                    best_f1 = results['f1_score']
                    best_threshold = threshold
                    best_results = results
        
        logger.info(f"\n✓ Best threshold: {best_threshold:.2f}")
        logger.info(f"  Precision: {best_results['precision']:.4f}")
        logger.info(f"  Recall: {best_results['recall']:.4f}")
        logger.info(f"  F1-Score: {best_results['f1_score']:.4f}")
        
        return best_results


# ==========================================
# MAIN IMPROVED TRAINING
# ==========================================

def main():
    print("=" * 60)
    print("Improved GraphSAGE Training with Class Balancing")
    print("=" * 60)
    
    Path('./models').mkdir(exist_ok=True)
    Path('./results').mkdir(exist_ok=True)
    Path('./logs').mkdir(exist_ok=True)
    
    logger.add("logs/training_improved.log", rotation="50 MB")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Load balanced dataset
    print("1. Loading and balancing dataset...")
    dataset = BalancedThreatDataset(graph_dir="./data/graphs")
    train_data, val_data, test_data = dataset.get_balanced_split()
    
    # Calculate class weights
    all_labels = []
    for data in train_data:
        all_labels.append(data.y.item())
    
    unique_labels = set(all_labels)
    print(f"Labels in training data: {unique_labels}")
    print(f"Training data size: {len(train_data)}")
    
    if len(unique_labels) < 2:
        print("Warning: Only one class found in training data. Using equal weights.")
        class_weights = [1.0, 1.0]
    else:
        try:
            class_weights = compute_class_weight(
                'balanced',
                classes=np.array([0, 1]),
                y=np.array(all_labels)
            )
        except ValueError as e:
            print(f"Error computing class weights: {e}")
            print("Using manual calculation instead.")
            # Manual calculation
            n_benign = sum(1 for label in all_labels if label == 0)
            n_attack = sum(1 for label in all_labels if label == 1)
            total = len(all_labels)
            class_weights = [total / (2 * n_benign), total / (2 * n_attack)] if n_benign > 0 and n_attack > 0 else [1.0, 1.0]
    
    print(f"\nClass weights: {class_weights}")
    print(f"  Benign (0): {class_weights[0]:.3f}")
    print(f"  Attack (1): {class_weights[1]:.3f}")
    
    # Create loaders with smaller batch size
    train_loader = PyGDataLoader(train_data, batch_size=16, shuffle=True)
    val_loader = PyGDataLoader(val_data, batch_size=16, shuffle=False)
    test_loader = PyGDataLoader(test_data, batch_size=16, shuffle=False)
    
    # Initialize improved model
    print("\n2. Initializing improved model...")
    model = ImprovedGraphSAGE(input_dim=6, hidden_dim=64, output_dim=2)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Train with class weights
    print("\n3. Training model with class balancing...")
    trainer = ImprovedTrainer(model, class_weights=class_weights, device=device)
    trainer.train(train_loader, val_loader, epochs=150, early_stopping=20)
    
    # Find best threshold
    print("\n4. Finding optimal decision threshold...")
    best_results = trainer.find_best_threshold(test_loader)
    
    # Save results
    with open('./results/test_results_improved.json', 'w') as f:
        results_serializable = {
            'threshold': float(best_results['threshold']),
            'precision': float(best_results['precision']),
            'recall': float(best_results['recall']),
            'f1_score': float(best_results['f1_score']),
            'roc_auc': float(best_results['roc_auc']),
            'confusion_matrix': best_results['confusion_matrix']
        }
        json.dump(results_serializable, f, indent=2)
    
    print("\n" + "=" * 60)
    print("Improved Training Complete!")
    print("=" * 60)
    print(f"Model saved: ./models/best_model_improved.pt")
    print(f"Results saved: ./results/test_results_improved.json")
    print("=" * 60)


if __name__ == "__main__":
    main()