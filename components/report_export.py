"""
Detection report generator — produces downloadable JSON or HTML.
"""
import json
import datetime
import networkx as nx
from collections import Counter
from utils.constants import MITRE_ATTACKS


def build_report(
    graph_name: str,
    G,
    pred: dict,
    true_label: int,
    timestamp: str = "",
    threshold: float = 0.5,
) -> dict:
    """Build a structured detection report as a dict (JSON-serialisable)."""
    type_counts = Counter(nd.get("type", "unknown") for _, nd in G.nodes(data=True))
    edge_types  = Counter(ed.get("type", "unknown") for _, _, ed in G.edges(data=True))

    cpu_vals  = [nd.get("cpu_usage",    0) for _, nd in G.nodes(data=True)]
    mem_vals  = [nd.get("memory_usage", 0) for _, nd in G.nodes(data=True)]
    rx_vals   = [nd.get("network_rx",   0) for _, nd in G.nodes(data=True)]
    rst_vals  = [nd.get("restarts",     0) for _, nd in G.nodes(data=True)]

    def safe_mean(lst): return round(sum(lst) / len(lst), 4) if lst else 0
    def safe_max(lst):  return round(max(lst), 4) if lst else 0

    mitre = MITRE_ATTACKS if pred["prediction"] == 1 else []

    return {
        "report_generated": datetime.datetime.now().isoformat(),
        "graph": {
            "name":         graph_name,
            "timestamp":    timestamp,
            "num_nodes":    G.number_of_nodes(),
            "num_edges":    G.number_of_edges(),
            "node_types":   dict(type_counts),
            "edge_types":   dict(edge_types),
        },
        "detection": {
            "model":            "RandomForest (Demo) — GNN not loaded",
            "prediction":       pred["label"],
            "attack_probability": round(pred["attack_prob"],  4),
            "benign_probability": round(pred["benign_prob"],  4),
            "confidence":       round(pred["confidence"],     4),
            "threshold":        threshold,
        },
        "ground_truth": {
            "label":   "Attack" if true_label == 1 else "Benign",
            "correct": pred["prediction"] == true_label,
        },
        "graph_features": {
            "avg_cpu_usage":     safe_mean(cpu_vals),
            "max_cpu_usage":     safe_max(cpu_vals),
            "avg_memory_mb":     round(safe_mean(mem_vals) / 1e6, 2),
            "max_memory_mb":     round(safe_max(mem_vals)  / 1e6, 2),
            "avg_network_rx_kb": round(safe_mean(rx_vals)  / 1e3, 2),
            "avg_restarts":      safe_mean(rst_vals),
            "max_restarts":      safe_max(rst_vals),
        },
        "mitre_att&ck_coverage": [
            {"id": m["id"], "name": m["name"], "tactic": m["tactic"], "model_recall": m["recall"]}
            for m in mitre
        ],
    }


def to_json_str(report: dict) -> str:
    return json.dumps(report, indent=2)


def to_html_str(report: dict) -> str:
    det   = report["detection"]
    graph = report["graph"]
    truth = report["ground_truth"]
    feats = report["graph_features"]
    mitre = report["mitre_att&ck_coverage"]

    color = "#f38ba8" if det["prediction"] == "ATTACK" else "#a6e3a1"
    rows_feat = "".join(
        f"<tr><td>{k.replace('_',' ').title()}</td><td>{v}</td></tr>"
        for k, v in feats.items()
    )
    rows_mitre = "".join(
        f"<tr><td>{m['id']}</td><td>{m['name']}</td><td>{m['tactic']}</td>"
        f"<td>{m['model_recall']:.0%}</td></tr>"
        for m in mitre
    ) if mitre else "<tr><td colspan='4'>No MITRE mapping — Benign prediction</td></tr>"

    return f"""<!DOCTYPE html>
<html><head><meta charset='utf-8'>
<style>
  body{{font-family:monospace;background:#1e1e2e;color:#cdd6f4;padding:20px}}
  h1{{color:#cba6f7}} h2{{color:#89dceb;border-bottom:1px solid #313244;padding-bottom:4px}}
  table{{border-collapse:collapse;width:100%;margin-bottom:20px}}
  th{{background:#313244;color:#cdd6f4;padding:8px;text-align:left}}
  td{{padding:6px 8px;border-bottom:1px solid #313244}}
  .badge{{padding:4px 12px;border-radius:20px;font-weight:bold;background:{color};color:#1e1e2e}}
</style>
</head><body>
<h1>GNN Threat Detection Report</h1>
<p>Generated: {report['report_generated']}</p>

<h2>Detection Result</h2>
<table>
  <tr><th>Prediction</th><td><span class="badge">{det['prediction']}</span></td></tr>
  <tr><th>Attack Probability</th><td>{det['attack_probability']:.1%}</td></tr>
  <tr><th>Confidence</th><td>{det['confidence']:.1%}</td></tr>
  <tr><th>Ground Truth</th><td>{truth['label']} — {'✅ Correct' if truth['correct'] else '❌ Wrong'}</td></tr>
</table>

<h2>Graph: {graph['name']}</h2>
<table>
  <tr><th>Timestamp</th><td>{graph['timestamp']}</td></tr>
  <tr><th>Nodes</th><td>{graph['num_nodes']}</td></tr>
  <tr><th>Edges</th><td>{graph['num_edges']}</td></tr>
  <tr><th>Node Types</th><td>{graph['node_types']}</td></tr>
</table>

<h2>Graph Features</h2>
<table><tr><th>Feature</th><th>Value</th></tr>{rows_feat}</table>

<h2>MITRE ATT&CK Mapping</h2>
<table>
  <tr><th>ID</th><th>Technique</th><th>Tactic</th><th>Model Recall</th></tr>
  {rows_mitre}
</table>
</body></html>"""
