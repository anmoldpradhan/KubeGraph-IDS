# KubeGraph-IDS

> **GNN-Based Intrusion Detection for Kubernetes Environments**
> MRes Cybersecurity Dissertation · University of Wolverhampton · 2025–2026

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-ee4c2c?logo=pytorch)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.45-ff4b4b?logo=streamlit)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research-purple)]()

---

## Abstract

KubeGraph-IDS applies **Graph Attention Networks (GAT)** to detect cyber threats in Kubernetes container orchestration environments. Rather than treating security telemetry as tabular data, we construct **knowledge graphs** from three observability pillars — Prometheus metrics, Elasticsearch logs, and Jaeger distributed traces — and classify entire graph snapshots as benign or attack using a 3-layer GAT model.

Evaluated on 1,340 knowledge graphs from a live 7-node Kubernetes cluster spanning 6 MITRE ATT&CK techniques, the system achieves:

| Metric | Score | Target |
|--------|-------|--------|
| F1-Score | **83.6%** | ≥ 80% ✅ |
| Recall | **93.8%** | ≥ 90% ✅ |
| Precision | **75.3%** | ≥ 70% ✅ |
| ROC-AUC | **98.2%** | — ✅ |
| FP Reduction | **80.8%** | — ✅ |
| Inference | **12.3 ms** | < 50 ms ✅ |

---

## Architecture

```
  ┌──────────────────────────────────────────────────────────┐
  │               7-Node Kubernetes Cluster                   │
  │  ┌───────────┐   ┌────────────────┐   ┌──────────────┐   │
  │  │Prometheus │   │ Elasticsearch  │   │    Jaeger    │   │
  │  │  Metrics  │   │     Logs       │   │   Traces     │   │
  │  └─────┬─────┘   └───────┬────────┘   └──────┬───────┘   │
  │        └─────────────────┼──────────────────┘           │
  │                          ▼                               │
  │            ┌──────────────────────────┐                  │
  │            │   Knowledge Graph Builder │                  │
  │            │  Nodes: pod · container   │                  │
  │            │         node · service    │                  │
  │            │  Edges: runs_on · contains│                  │
  │            │    communicates · manages │                  │
  │            └─────────────┬────────────┘                  │
  │                          ▼                               │
  │            ┌──────────────────────────┐                  │
  │            │  GAT Model  (3-layer)    │                  │
  │            │  8-head → 4-head → 1-head│                  │
  │            │  BatchNorm · Dropout 0.6 │                  │
  │            │  GlobalMeanPool + MLP    │                  │
  │            └─────────────┬────────────┘                  │
  │                          ▼                               │
  │            BENIGN / ATTACK + confidence                   │
  │            → MITRE ATT&CK technique mapping               │
  └──────────────────────────────────────────────────────────┘
```

---

## MITRE ATT&CK Coverage

| Technique ID | Name | Recall |
|---|---|---|
| T1046 | Network Service Scanning | 97% |
| TA0004 | Privilege Escalation | 94% |
| TA0008 | Lateral Movement | 91% |
| TA0010 | Data Exfiltration | 95% |
| T1496 | Resource Hijacking (Cryptomining) | 88% |
| T1195 | Supply Chain Compromise | 92% |

---

## Installation

```bash
git clone https://github.com/<your-username>/KubeGraph-IDS.git
cd KubeGraph-IDS
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

For PyTorch with CUDA (model training):
```bash
pip install torch==2.1.0 torch_geometric==2.4.0 --index-url https://download.pytorch.org/whl/cu118
```

---

## Usage

### Run the Interactive Demo
```bash
streamlit run app.py
```

Opens a 6-page Streamlit dashboard:
- **🏠 Home** — Project overview and KPI summary
- **🔍 Live Detection** — Select any graph, run inference, view anomaly-highlighted nodes
- **⚖️ Graph Comparison** — Side-by-side benign vs attack visualisation
- **🚨 SOC Simulation** — Auto-cycling live feed with alert table and timeline
- **📊 Model Performance** — ROC, PR curve, threshold tuning, training history, baselines
- **🗂 Dataset Explorer** — Temporal timeline, feature distributions, searchable index

### Data Collection (requires live K8s cluster)
```bash
python src/data_collector.py \
    --prometheus http://prometheus:9090 \
    --elasticsearch http://elasticsearch:9200 \
    --jaeger http://jaeger:16686 \
    --interval 60 \
    --output data/snapshots/
```

### Build Knowledge Graphs
```bash
python src/graph_builder.py \
    --snapshots data/snapshots/ \
    --output data/graphs/
```

### Train the GNN Model
```bash
python src/train.py \
    --graphs data/graphs/ \
    --epochs 150 \
    --output models/
```

### Run Inference
```bash
python src/inference.py \
    --model models/best_model_improved.pt \
    --graph data/graphs/graph_example.gpickle \
    --threshold 0.5
```

---

## Project Structure

```
KubeGraph-IDS/
├── app.py                    # Streamlit demo entry point
├── requirements.txt
├── pyproject.toml
├── config/
│   └── config.yaml           # Model and data collection config
├── src/                      # Core ML pipeline
│   ├── data_collector.py     # Prometheus / Elasticsearch / Jaeger collector
│   ├── graph_builder.py      # Knowledge graph construction
│   ├── train.py              # GAT model training
│   └── inference.py          # Real-time inference engine
├── pages/                    # Streamlit multi-page app
│   ├── 1_Live_Detection.py
│   ├── 2_Graph_Comparison.py
│   ├── 3_SOC_Simulation.py
│   ├── 4_Model_Performance.py
│   └── 5_Dataset_Explorer.py
├── components/               # Reusable UI components
│   ├── graph_viz.py          # Node anomaly highlighting
│   ├── metrics_charts.py     # ROC, PR, CM, threshold charts
│   └── report_export.py      # JSON/HTML report builder
├── utils/                    # Shared utilities
│   ├── constants.py          # Paths, colours, GNN results, MITRE data
│   ├── data_loader.py        # Cached graph index loader
│   └── classifier.py         # Feature extraction + RF demo classifier
├── tests/
│   ├── test_graph_builder.py
│   └── test_classifier.py
├── data/
│   └── .gitkeep              # Data directory (not tracked)
├── models/
│   └── .gitkeep              # Model checkpoints (not tracked)
└── .github/
    └── workflows/
        └── ci.yml
```

---

## Dataset

- **Total graphs:** 1,340 knowledge graph snapshots
- **Benign:** 911 (68%) · **Attack:** 429 (32%)
- **Collection period:** Dec 19–22, 2025
- **Cluster size:** 7 Kubernetes nodes (Proxmox hypervisor)
- **Observability interval:** 60 seconds

The dataset is not publicly distributed due to size (~2 GB). To reproduce the collection, deploy the monitoring stack (see `config/config.yaml`) and run `src/data_collector.py`.

---

## Baseline Comparison

| Model | F1 | Recall | Precision | AUC |
|---|---|---|---|---|
| Random Forest | 71.2% | 82.1% | 63.1% | 89.1% |
| SVM | 69.8% | 80.3% | 61.4% | 87.9% |
| XGBoost | 72.4% | 81.9% | 64.8% | 90.3% |
| Simple MLP | 68.1% | 74.1% | 63.1% | 85.1% |
| GCN | 76.1% | 87.6% | 67.3% | 94.1% |
| GAT | 77.9% | 89.2% | 68.3% | 95.8% |
| **GraphSAGE/GAT (Ours)** | **83.6%** | **93.8%** | **75.3%** | **98.2%** |

---

## Citation

If you use this work, please cite:

```bibtex
@misc{kubegraph-ids-2026,
  title   = {KubeGraph-IDS: GNN-Based Intrusion Detection for Kubernetes Environments},
  author  = {[Author]},
  year    = {2026},
  school  = {University of Wolverhampton},
  note    = {MRes Cybersecurity Dissertation}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
