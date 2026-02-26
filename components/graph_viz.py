"""
Graph visualisation with node-level anomaly highlighting.
"""
import numpy as np
import networkx as nx
import plotly.graph_objects as go
from utils.constants import NODE_COLORS, DARK_BG, BORDER, TEXT, RED, ORANGE, GREEN


# ── Anomaly scoring ────────────────────────────────────────────────────────

def _global_stats(G) -> dict:
    stats = {}
    for feat in ("cpu_usage", "memory_usage", "network_rx", "network_tx"):
        vals = [nd.get(feat, 0) for _, nd in G.nodes(data=True)]
        stats[f"{feat}_mean"] = np.mean(vals) if vals else 0.0
        stats[f"{feat}_std"]  = np.std(vals)  if vals else 1.0
    return stats


def anomaly_score(node_data: dict, gs: dict) -> float:
    """Return a 0–1 anomaly score for a single node."""
    score, n = 0.0, 0
    for feat in ("cpu_usage", "memory_usage", "network_rx", "network_tx"):
        val  = node_data.get(feat, 0)
        mean = gs.get(f"{feat}_mean", 0)
        std  = gs.get(f"{feat}_std",  1) or 1
        z    = abs(val - mean) / std
        score += min(z / 3.0, 1.0)
        n += 1
    restarts = node_data.get("restarts", 0)
    if restarts > 0:
        score += min(restarts / 5.0, 1.0)
        n += 1
    return score / max(n, 1)


def _anomaly_color(score: float) -> str:
    if score < 0.30:   return GREEN   # normal
    elif score < 0.60: return ORANGE  # suspicious
    else:              return RED     # anomalous


def get_anomaly_nodes(G, threshold: float = 0.60) -> list[dict]:
    """Return list of nodes whose anomaly score exceeds threshold."""
    gs = _global_stats(G)
    results = []
    for nid, nd in G.nodes(data=True):
        s = anomaly_score(nd, gs)
        if s >= threshold:
            results.append({
                "node_id":   nid,
                "type":      nd.get("type", ""),
                "score":     round(s, 3),
                "cpu":       nd.get("cpu_usage",    0),
                "mem_mb":    nd.get("memory_usage", 0) / 1e6,
                "rx_kb":     nd.get("network_rx",   0) / 1e3,
                "tx_kb":     nd.get("network_tx",   0) / 1e3,
                "restarts":  nd.get("restarts",     0),
            })
    return sorted(results, key=lambda x: x["score"], reverse=True)


# ── Main plot function ─────────────────────────────────────────────────────

def plot_graph(
    G,
    highlight_anomalies: bool = True,
    max_nodes: int = 80,
    title: str = "",
    height: int = 420,
) -> go.Figure:
    """
    Render a NetworkX graph as an interactive Plotly figure.
    When highlight_anomalies=True nodes are coloured by anomaly score
    (green → orange → red) and sized proportionally.
    Otherwise nodes are coloured by entity type.
    """
    nodes_to_show = list(G.nodes())[:max_nodes]
    sub = G.subgraph(nodes_to_show)
    pos = nx.spring_layout(sub, seed=42, k=1.5)

    gs = _global_stats(sub) if highlight_anomalies else {}

    # ── edges ──
    ex, ey = [], []
    for u, v in sub.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        ex += [x0, x1, None]; ey += [y0, y1, None]

    edge_trace = go.Scatter(
        x=ex, y=ey, mode="lines",
        line=dict(width=0.7, color="#45475a"),
        hoverinfo="none",
    )

    # ── nodes ──
    nx_, ny_, colors, sizes, hovers = [], [], [], [], []
    for nid in sub.nodes():
        nd  = sub.nodes[nid]
        x, y = pos[nid]
        nx_.append(x); ny_.append(y)
        ntype = nd.get("type", "pod")
        if highlight_anomalies:
            sc    = anomaly_score(nd, gs)
            color = _anomaly_color(sc)
            size  = 10 + sc * 14
        else:
            sc    = 0.0
            color = NODE_COLORS.get(ntype, "#cdd6f4")
            size  = 12
        colors.append(color); sizes.append(size)
        hover = (
            f"<b>{nid[:55]}</b><br>"
            f"Type: {ntype}<br>"
            f"CPU: {nd.get('cpu_usage',0):.2f}<br>"
            f"Memory: {nd.get('memory_usage',0)/1e6:.1f} MB<br>"
            f"Net RX: {nd.get('network_rx',0)/1e3:.1f} KB<br>"
            f"Net TX: {nd.get('network_tx',0)/1e3:.1f} KB<br>"
            f"Restarts: {nd.get('restarts',0)}"
        )
        if highlight_anomalies:
            hover += f"<br><b>Anomaly: {sc:.2f}</b>"
        hovers.append(hover)

    node_trace = go.Scatter(
        x=nx_, y=ny_, mode="markers",
        hoverinfo="text", hovertext=hovers,
        marker=dict(
            size=sizes, color=colors,
            line=dict(width=1, color=BORDER),
        ),
    )

    layout_args = dict(
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
        font=dict(color=TEXT),
        showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=0, r=0, t=30 if title else 4, b=4),
        hovermode="closest",
        height=height,
    )
    if title:
        layout_args["title"] = dict(text=title, font=dict(color=TEXT, size=13))

    return go.Figure(data=[edge_trace, node_trace], layout=go.Layout(**layout_args))


# ── Legend figure (standalone) ────────────────────────────────────────────

def anomaly_legend() -> go.Figure:
    """Small legend showing anomaly colour scale."""
    items = [("Normal (< 0.30)", GREEN), ("Suspicious (0.30–0.60)", ORANGE), ("Anomalous (≥ 0.60)", RED)]
    fig = go.Figure()
    for lbl, col in items:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(size=12, color=col),
            name=lbl, showlegend=True,
        ))
    fig.update_layout(
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
        font=dict(color=TEXT, size=11),
        legend=dict(bgcolor="#181825", bordercolor=BORDER, borderwidth=1,
                    orientation="h", x=0, y=1),
        height=50, margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig
